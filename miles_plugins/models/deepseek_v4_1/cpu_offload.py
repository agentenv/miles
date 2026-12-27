"""CUDA checkpoint offload for DeepSeek V4.1. One pinned host pool per trainer rank."""

import ctypes
import gc
import logging
import mmap
import os
import threading
import weakref
from collections import deque

import torch

logger = logging.getLogger(__name__)
_MIB = 1024**2


def _unregister_host_buffer(mapping, ptr):
    # The finalizer owns the mapping until CUDA has stopped using its pages.
    torch.cuda.check_error(torch.cuda.cudart().cudaHostUnregister(ptr))


def _allocate_pinned(bucket):
    # PyTorch's caching host allocator rounds even explicitly sized requests to powers
    # of two. Use dedicated page-aligned mappings so eviction also returns the pages.
    mapping = mmap.mmap(-1, bucket, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
    buf = torch.frombuffer(mapping, dtype=torch.uint8)
    # cudaHostRegisterPortable allows a rank's per-device streams to share this pool.
    torch.cuda.check_error(torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), bucket, 1))
    weakref.finalize(buf, _unregister_host_buffer, mapping, buf.data_ptr()).atexit = False
    return buf


def _copy_and_record(dst, src, stream):
    # These pages are registered outside the PyTorch allocator. Even if event
    # creation fails, a submitted transfer must finish before release or eviction.
    try:
        dst.copy_(src, non_blocking=True)
        return stream.record_event()
    except BaseException:
        stream.synchronize()
        raise


class _D2HQueue:
    def __init__(self, device, limit):
        self.stream = torch.cuda.Stream(device=device)
        self.inflight = deque(maxlen=limit)

    def copy(self, dst, src, compute):
        if len(self.inflight) == self.inflight.maxlen:
            # A stream-only wait lets the host allocate arbitrarily far ahead of the
            # device. Bound the lifetime of blocks held by record_stream as well.
            self.inflight[0].synchronize()
            self.inflight.popleft()
        self.stream.wait_stream(compute)
        with torch.cuda.stream(self.stream):
            src.record_stream(self.stream)
            done = _copy_and_record(dst, src, self.stream)
        self.inflight.append(done)
        return done

    def quiesce(self):
        if self.inflight:
            self.inflight[-1].synchronize()
            self.inflight.clear()


class _ReusableCpuOffloadPool:
    def __init__(self):
        self._alignment = int(os.environ.get("MILES_DSV41_CPU_OFFLOAD_BUCKET_MB", "32")) * _MIB
        self._max_bytes = int(float(os.environ.get("MILES_DSV41_CPU_OFFLOAD_MAX_POOL_GB", "48.0")) * 1024**3)
        self._async = os.environ.get("MILES_DSV41_CPU_OFFLOAD_ASYNC_D2H", "1") == "1"
        self._limit = int(os.environ.get("MILES_DSV41_CPU_OFFLOAD_MAX_INFLIGHT", "2"))
        if self._alignment <= 0 or self._limit <= 0:
            raise ValueError("V4.1 CPU offload bucket size and in-flight limit must be positive")
        self._lock = threading.RLock()
        self._free = {}
        self._queues = {}
        self._compute_events = {}
        self._total_bytes = 0
        self._generation = 0
        self.pinned_acquires = self.pageable_fallbacks = self.evicted_slabs = self.peak_pinned_bytes = 0

    def _bucket(self, nbytes):
        if nbytes < self._alignment:
            return 1 << (max(nbytes, 1) - 1).bit_length()
        return ((nbytes + self._alignment - 1) // self._alignment) * self._alignment

    def _evict(self, needed):
        # Prefer idle pages. If all remaining free slabs are still being read, wait
        # only for the ones needed to make room for this microbatch's geometry.
        for wait in (False, True):
            for size in sorted(self._free, reverse=True):
                entries = self._free[size]
                for i in reversed(range(len(entries))):
                    event = entries[i][1]
                    if event is not None and not event.query():
                        if not wait:
                            continue
                        event.synchronize()
                    del entries[i]
                    if not entries:
                        del self._free[size]
                    self._total_bytes -= size
                    self.evicted_slabs += 1
                    if self._total_bytes + needed <= self._max_bytes:
                        return

    def acquire(self, nbytes, pin_mem):
        bucket = self._bucket(nbytes)
        with self._lock:
            if pin_mem and bucket <= self._max_bytes:
                if self._free.get(bucket):
                    # The earliest returned slab is the most likely to be ready.
                    buf, event = self._free[bucket].pop(0)
                    if not self._free[bucket]:
                        del self._free[bucket]
                    if event is not None and not event.query():
                        event.synchronize()
                    self.pinned_acquires += 1
                    return buf, bucket, True, self._generation
                if self._total_bytes + bucket > self._max_bytes:
                    self._evict(bucket)
                if self._total_bytes + bucket <= self._max_bytes:
                    try:
                        buf = _allocate_pinned(bucket)
                    except (OSError, MemoryError, RuntimeError):
                        logger.warning("V4.1 could not pin %d bytes", bucket, exc_info=True)
                    else:
                        self._total_bytes += bucket
                        self.peak_pinned_bytes = max(self.peak_pinned_bytes, self._total_bytes)
                        self.pinned_acquires += 1
                        return buf, bucket, True, self._generation
            self.pageable_fallbacks += 1
            return torch.empty(nbytes, dtype=torch.uint8, device="cpu"), nbytes, False, self._generation

    def copy_to_host(self, dst, src):
        compute = torch.cuda.current_stream(src.device)
        if not self._async:
            return self.copy_on_compute(dst, src, compute)
        with self._lock:
            if src.device not in self._queues:
                self._queues[src.device] = _D2HQueue(src.device, self._limit)
            return self._queues[src.device].copy(dst, src, compute)

    def copy_on_compute(self, dst, src, stream):
        with self._lock:
            event = _copy_and_record(dst, src, stream)
            # A retained graph can still own a slab when the step quiesces.
            self._compute_events[stream] = event
            return event

    def release(self, buf, bucket, event, generation):
        with self._lock:
            if generation == self._generation:
                self._free.setdefault(bucket, []).append((buf, event))
            elif event is not None:
                event.synchronize()

    def quiesce(self):
        with self._lock:
            for queue in self._queues.values():
                queue.quiesce()
            for event in self._compute_events.values():
                event.synchronize()
            self._compute_events.clear()
            for entries in self._free.values():
                for i, (buf, event) in enumerate(entries):
                    if event is not None:
                        event.synchronize()
                        entries[i] = (buf, None)
            logger.info(
                "V4.1 CPU offload pinned_acquires=%d pageable_fallbacks=%d evicted_slabs=%d "
                "peak_pinned_bytes=%d pinned_bytes=%d",
                self.pinned_acquires,
                self.pageable_fallbacks,
                self.evicted_slabs,
                self.peak_pinned_bytes,
                self._total_bytes,
            )
            return self._total_bytes

    def drain(self):
        with self._lock:
            drained = self.quiesce()
            self._free.clear()
            self._queues.clear()
            self._generation += 1
            self._total_bytes = 0
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
            torch._C._host_emptyCache()
        try:
            ctypes.CDLL(None).malloc_trim(0)
        except (AttributeError, OSError):
            pass
        return drained


_DSV41_CPU_OFFLOAD_POOL = _ReusableCpuOffloadPool()


class _OffloadedSavedTensor:
    def __init__(self, t, pin_mem):
        self.pool = _DSV41_CPU_OFFLOAD_POOL
        self.shape, self.dtype, self.device = t.shape, t.dtype, t.device
        self.nbytes = t.numel() * t.element_size()
        self.pinned = False
        self.d2h_ev = self.last_ev = None
        self.buf, self.bucket, self.pinned, self.gen = self.pool.acquire(self.nbytes, pin_mem and t.is_cuda)
        if self.pinned:
            self.d2h_ev = self.pool.copy_to_host(self._view(), t)
        else:
            self._view().copy_(t)

    def _view(self):
        return self.buf[: self.nbytes].view(self.dtype).view(self.shape)

    def restore(self):
        restored = torch.empty(self.shape, device=self.device, dtype=self.dtype)
        if self.pinned:
            stream = torch.cuda.current_stream(self.device)
            # Chain repeated reads too, so the last event protects all H2D copies.
            stream.wait_event(self.last_ev or self.d2h_ev)
            self.last_ev = self.pool.copy_on_compute(restored, self._view(), stream)
        else:
            restored.copy_(self._view())
        return restored

    def __del__(self):
        if self.pinned:
            self.pool.release(self.buf, self.bucket, self.last_ev or self.d2h_ev, self.gen)


def quiesce_cpu_offload_pool():
    return _DSV41_CPU_OFFLOAD_POOL.quiesce()


def drain_cpu_offload_pool():
    return _DSV41_CPU_OFFLOAD_POOL.drain()
