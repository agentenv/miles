import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class PortAllocator:
    # --worker-dynamic-port-start: co-resident runs on one host need disjoint ranges, or two of
    # them can probe the same free port. None keeps each node's own service port range.
    range_start: int | None = None
    _next_port_of_ip: dict[str, int] = field(default_factory=dict)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    async def alloc(
        self,
        probe_free_port_block: Callable[..., Awaitable[int]],
        *,
        node_ip: str,
        consecutive: int = 1,
        hold: bool = False,
    ) -> int:
        """Probe a block on the worker's node and optionally hold it there until released."""
        async with self._lock:
            # An unset range leaves the node's own service range in effect, including on wraparound.
            options = {}
            if self.range_start is not None:
                options["range_start"] = self.range_start
            if hold:
                options["hold"] = True
            port = await probe_free_port_block(
                start_port=self._next_port_of_ip.get(node_ip), count=consecutive, **options
            )
            self._next_port_of_ip[node_ip] = port + consecutive
            return port
