"""Checkpoint storage and simulated CUDA stream ordering on CPU."""

import gc
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from miles_plugins.models.deepseek_v4_1 import cpu_offload as offload
from miles_plugins.models.deepseek_v4_1.deepseek_v4_1 import _checkpoint_offload_hooks

MIB = 1024**2


class Event:
    def __init__(self, earlier=()):
        self.done = False
        self.earlier = earlier

    def synchronize(self):
        for event in self.earlier:
            event.done = True
        self.done = True

    def query(self):
        return self.done


class Stream:
    def __init__(self):
        self.waits = []
        self.events = []

    def wait_stream(self, stream):
        self.waits.append(stream)

    def wait_event(self, event):
        self.waits.append(event)

    def record_event(self):
        event = Event(self.events.copy())
        self.events.append(event)
        return event


@pytest.fixture
def pool(monkeypatch):
    for suffix in ("MAX_POOL_GB", "BUCKET_MB", "ASYNC_D2H", "MAX_INFLIGHT"):
        monkeypatch.delenv("MILES_DSV41_CPU_OFFLOAD_" + suffix, raising=False)
    pool = offload._ReusableCpuOffloadPool()
    monkeypatch.setattr(offload, "_DSV41_CPU_OFFLOAD_POOL", pool)
    # Account for real production sizes without committing tens of GiB on a CI worker.
    monkeypatch.setattr(offload, "_allocate_pinned", lambda n: torch.empty(min(n, 4096), dtype=torch.uint8))
    return pool


def test_pool_real_lengths_and_warm_quiesce(pool, monkeypatch):
    assert pool._max_bytes == 48 * 1024**3
    assert [pool._bucket(n * MIB) // MIB for n in (1, 31, 32, 520, 768, 900)] == [1, 32, 32, 544, 768, 928]
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_BUCKET_MB", "16")
    assert offload._ReusableCpuOffloadPool()._bucket(520 * MIB) == 528 * MIB

    for size in (520, 900, 690, 900):
        slabs = [pool.acquire(size * MIB, True) for _ in range(40)]
        events = []
        for buf, bucket, pinned, generation in slabs:
            assert pinned
            events.append(Event())
            pool.release(buf, bucket, events[-1], generation)
        assert offload.quiesce_cpu_offload_pool() == pool._total_bytes <= pool._max_bytes
        assert all(event.done for event in events)
        assert pool._free[bucket][-1][0] is buf
    assert pool.evicted_slabs > 0
    assert pool.pinned_acquires == 160 and pool.pageable_fallbacks == 0
    assert 40 * 928 * MIB <= pool.peak_pinned_bytes <= pool._max_bytes
    assert offload.drain_cpu_offload_pool() > 0
    assert not pool._free and pool._total_bytes == 0


def test_busy_slabs_and_late_release_after_drain(pool):
    pool._max_bytes = 128
    a, b = pool.acquire(64, True), pool.acquire(64, True)
    assert pool.acquire(31, True)[1:3] == (31, False)
    busy = Event()
    pool.release(a[0], a[1], busy, a[3])
    pool.release(b[0], b[1], None, b[3])
    slab, size, pinned, gen = pool.acquire(32, True)
    assert pinned and not busy.done and pool.evicted_slabs == 1
    pool.release(slab, size, None, gen)
    buf, size, pinned, gen = pool.acquire(128, True)
    assert busy.done and pinned and pool.evicted_slabs == 3
    assert pool.pageable_fallbacks == 1
    assert offload.drain_cpu_offload_pool() == 128
    late = Event()
    pool.release(buf, size, late, gen)
    assert late.done and not pool._free and pool._total_bytes == 0


def test_registered_mapping_lifetime(monkeypatch):
    calls = []
    runtime = SimpleNamespace(
        cudaHostRegister=lambda ptr, size, flags: calls.append(("register", ptr, size, flags)),
        cudaHostUnregister=lambda ptr: calls.append(("unregister", ptr)),
    )
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(torch.cuda, "check_error", lambda result: None)
    buf = offload._allocate_pinned(4096)
    addr = buf.data_ptr()
    assert calls == [("register", addr, 4096, 1)]
    assert addr % 4096 == 0
    del buf
    assert calls[-1] == ("unregister", addr)


@pytest.fixture
def streams(monkeypatch):
    compute, copy = Stream(), Stream()
    recorded = []
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: copy)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: compute)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: recorded.append(stream))
    return compute, copy, recorded


def test_bounded_copy_and_restore_fences(pool, streams):
    compute, copy, recorded = streams
    x = torch.arange(12).reshape(3, 4).t()
    saved = [offload._OffloadedSavedTensor(x, True) for _ in range(5)]
    assert recorded == [copy] * 5 and copy.waits == [compute] * 5
    assert [event.done for event in copy.events] == [True, True, True, False, False]
    assert torch.equal(saved[-1].restore(), x)
    assert torch.equal(saved[-1].restore(), x)
    assert compute.waits == [copy.events[-1], compute.events[0]]
    buf = saved[-1].buf
    del saved[-1]
    assert not compute.events[-1].done
    assert pool.acquire(x.numel() * x.element_size(), True)[0] is buf
    assert compute.events[-1].done
    saved[0].restore()
    assert not compute.events[-1].done
    offload.quiesce_cpu_offload_pool()
    assert all(event.done for event in copy.events + compute.events)


@pytest.mark.parametrize("asynchronous", [True, False])
def test_cpu_saved_hooks_checkpoint_parity(pool, streams, asynchronous, monkeypatch):
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_CHECKPOINTS", "1")
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_MIN_BYTES", "1")
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_PIN_MEMORY", "1")
    monkeypatch.delenv("MILES_DSV41_CPU_OFFLOAD_TRIGGER_GB", raising=False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 76 * 1024**3)
    pool._async = asynchronous
    compute, copy, recorded = streams
    calls = []

    def layer(x):
        calls.append(torch.is_grad_enabled())
        return x.sin() * x

    x = torch.linspace(-1, 1, 17, requires_grad=True)
    expected = layer(x)
    expected.sum().backward()
    actual = x.detach().clone().requires_grad_()
    calls.clear()
    with _checkpoint_offload_hooks():
        out = checkpoint(layer, actual, use_reentrant=True)
    out.sum().backward()
    assert calls == [False, True]
    assert torch.equal(out, expected) and torch.equal(actual.grad, x.grad)
    assert pool.pinned_acquires == 1 and pool.pageable_fallbacks == 0
    assert recorded == ([copy] if asynchronous else [])
    assert compute.waits == [(copy if asynchronous else compute).events[0]]
    gc.collect()
    assert pool._free


def test_trigger_boundary(pool, streams, monkeypatch):
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_CHECKPOINTS", "1")
    monkeypatch.setenv("MILES_DSV41_CPU_OFFLOAD_MIN_BYTES", "1")
    monkeypatch.delenv("MILES_DSV41_CPU_OFFLOAD_TRIGGER_GB", raising=False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 76 * 1024**3 - 1)
    x = torch.arange(5.0, requires_grad=True)
    with _checkpoint_offload_hooks():
        out = checkpoint(torch.square, x, use_reentrant=True)
    out.sum().backward()
    assert torch.equal(x.grad, 2 * x) and not pool.pinned_acquires
