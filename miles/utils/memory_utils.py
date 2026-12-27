import gc
import logging

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def clear_memory(clear_host_memory: bool = False):
    if not torch.accelerator.is_available():
        return
    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.empty_cache()
    if clear_host_memory:
        torch._C._host_emptyCache()


def _safe_byte_to_gb(n) -> float | None:
    if isinstance(n, (int, float)) and not isinstance(n, bool):
        return _byte_to_gb(n)
    return None


def available_memory():
    device = torch.accelerator.current_device_index()
    free, total = torch.accelerator.get_memory_info(device)
    try:
        max_alloc_bytes = torch.accelerator.max_memory_allocated(device)
        max_res_bytes = torch.accelerator.max_memory_reserved(device)
    except (AttributeError, RuntimeError):
        # Some accelerator allocators expose only current usage.
        max_alloc_bytes = max_res_bytes = None
    return {
        "gpu": str(device),
        "total_GB": _byte_to_gb(total),
        "free_GB": _byte_to_gb(free),
        "used_GB": _byte_to_gb(total - free),
        "allocated_GB": _byte_to_gb(torch.accelerator.memory_allocated(device)),
        "reserved_GB": _byte_to_gb(torch.accelerator.memory_reserved(device)),
        "max_allocated_GB": _safe_byte_to_gb(max_alloc_bytes),
        "max_reserved_GB": _safe_byte_to_gb(max_res_bytes),
    }


def _byte_to_gb(n: int):
    return round(n / (1024**3), 2)


def print_memory(msg, clear_before_print: bool = False, reset_peak: bool = False):
    if not torch.accelerator.is_available():
        return {}
    if clear_before_print:
        clear_memory()

    memory_info = available_memory()
    rank = dist.get_rank() if dist.is_initialized() else 0
    # Need to print for all ranks, b/c different rank can have different behaviors
    logger.info(
        f"[Rank {rank}] Memory-Usage {msg}{' (cleared before print)' if clear_before_print else ''}: {memory_info}"
    )
    if reset_peak:
        try:
            torch.accelerator.reset_peak_memory_stats()
        except (AttributeError, RuntimeError):
            logger.debug("Peak memory reset unavailable", exc_info=True)
    return memory_info
