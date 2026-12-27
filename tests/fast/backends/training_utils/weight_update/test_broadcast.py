import asyncio
import threading
import time
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from miles.backends.training_utils.weight_update.protocols.broadcast import (
    RolloutEngineJoinError,
    UpdateWeightFromDistributed,
    connect_rollout_engines_from_distributed,
    disconnect_rollout_engines_from_distributed,
    update_weights_from_distributed,
)
from miles.utils import async_utils

_BROADCAST_MODULE = "miles.backends.training_utils.weight_update.protocols.broadcast"

_BASE_NAMED_TENSORS = [
    ("model.layers.0.mlp.gate_proj.weight", torch.zeros(2, 3)),
    ("model.layers.0.mlp.up_proj.weight", torch.arange(6, dtype=torch.float32).reshape(2, 3).t()),
]


class _GatedEngine:
    def __init__(self, started: threading.Semaphore, release: threading.Event) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []
        self._started = started
        self._release = release

    def __getattr__(self, name: str):
        async def method(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            self._started.release()
            released = await asyncio.get_running_loop().run_in_executor(None, self._release.wait, 5)
            if not released:
                raise AssertionError("the caller waited for an engine before reaching the collective")
            return {"success": True}

        return method


class _AcceptingEngine:
    async def init_weights_update_group(self, *args, **kwargs) -> dict:
        return {"success": True}


class _RefusingEngine:
    async def init_weights_update_group(self, *args, **kwargs) -> None:
        raise RuntimeError("engine refused the group")


class _SlowTeardownEngine:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.finished = False

    async def destroy_weights_update_group(self, group_name: str) -> dict:
        self.calls.append(("destroy_weights_update_group", group_name))
        await asyncio.sleep(0.05)
        self.finished = True
        return {"success": True}


class _RecordingHandle:
    def __init__(self) -> None:
        self.waited = False

    def wait(self) -> None:
        self.waited = True


class TestConnectRolloutEnginesFromDistributed:
    def test_join_thread_binds_the_sending_ranks_device_before_rendezvous(self, monkeypatch):
        caller = threading.current_thread()
        bound = threading.local()

        def current_device():
            assert threading.current_thread() is caller
            return 3

        def join(**kwargs):
            assert threading.current_thread() is not caller
            assert bound.device == torch.device("cuda:3")

        monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
        monkeypatch.setattr(torch.accelerator, "current_device_index", current_device)
        monkeypatch.setattr(torch.cuda, "set_device", lambda device: setattr(bound, "device", torch.device(device)))
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", side_effect=join) as init,
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "127.0.0.1"
            connect_rollout_engines_from_distributed("miles-pp_0", [_AcceptingEngine()], engine_gpu_counts=[1])
        init.assert_called_once()

    def test_group_init_starts_all_engines_before_local_join_with_heterogeneous_offsets(self) -> None:
        """Every engine is asked to join, at its own rank offset, before rank zero blocks on the handshake."""
        started = threading.Semaphore(0)
        release = threading.Event()
        engines = [_GatedEngine(started, release) for _ in range(3)]
        group = MagicMock(name="nccl_group")

        def join(**kwargs):
            for _ in engines:
                assert started.acquire(timeout=30), "an engine had not been asked before the local join"
            release.set()
            return group

        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", side_effect=join) as init_process_group,
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            result = connect_rollout_engines_from_distributed(
                "miles-pp_0",
                engines,
                engine_gpu_counts=[2, 4, 1],
            )

        assert result is group
        master_port = engines[0].calls[0][1][1]
        assert [engine.calls for engine in engines] == [
            [("init_weights_update_group", ("10.0.0.1", master_port, 1, 8, "miles-pp_0"), {"backend": "nccl"})],
            [("init_weights_update_group", ("10.0.0.1", master_port, 3, 8, "miles-pp_0"), {"backend": "nccl"})],
            [("init_weights_update_group", ("10.0.0.1", master_port, 7, 8, "miles-pp_0"), {"backend": "nccl"})],
        ]
        assert init_process_group.call_args.kwargs == {
            "backend": "nccl",
            "init_method": f"tcp://10.0.0.1:{master_port}",
            "world_size": 8,
            "rank": 0,
            "group_name": "miles-pp_0",
        }

    def test_missing_gpu_counts_are_rejected_before_any_engine_is_asked(self) -> None:
        """The inference controller always reports per-engine GPU counts, so a caller without them is a bug."""
        engines = [MagicMock(spec=_AcceptingEngine) for _ in range(2)]

        with (
            patch(f"{_BROADCAST_MODULE}.init_process_group") as init_process_group,
            pytest.raises(AssertionError),
        ):
            connect_rollout_engines_from_distributed("miles-pp_0", engines)

        init_process_group.assert_not_called()
        for engine in engines:
            engine.init_weights_update_group.assert_not_called()

    def test_an_engine_that_refuses_the_group_fails_the_connect(self) -> None:
        """The submitted joins are awaited, so a refusing engine surfaces instead of being dropped."""
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", return_value=MagicMock(name="nccl_group")),
            patch(f"{_BROADCAST_MODULE}.dist.destroy_process_group"),
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            with pytest.raises(RolloutEngineJoinError, match="engine refused the group"):
                connect_rollout_engines_from_distributed(
                    "miles-pp_0",
                    [_AcceptingEngine(), _AcceptingEngine(), _RefusingEngine()],
                    engine_gpu_counts=[2, 2, 2],
                )


class _DyingEngine:
    """An engine whose join request fails after ``delay`` seconds (its process died)."""

    def __init__(self, delay: float = 0.05) -> None:
        self.delay = delay

    async def init_weights_update_group(self, *args, **kwargs) -> None:
        await asyncio.sleep(self.delay)
        raise ConnectionError("engine process died")


class _HangingEngine:
    """An engine whose HTTP server is up but whose scheduler never answers the join request."""

    async def init_weights_update_group(self, *args, **kwargs) -> None:
        await asyncio.sleep(3600)


class _RecordingEngine:
    def __init__(self) -> None:
        self.kwargs: dict | None = None

    async def init_weights_update_group(self, *args, **kwargs) -> dict:
        self.kwargs = kwargs
        return {"success": True}


def _rendezvous_waiting_for_a_dead_rank(blocked: threading.Event, released: threading.Event):
    def join(**kwargs):
        blocked.set()
        released.wait(30)
        raise TimeoutError("rendezvous timed out")

    return join


class TestConnectDoesNotWaitForADeadEngine:
    """An engine killed during a publish never joins; rank 0's rendezvous would wait for it until the pg
    timeout (30 min default) with the inference controller lock held."""

    def test_a_join_request_failure_aborts_the_connect_while_rank_zero_still_waits(self) -> None:
        """The connect fails as soon as the dead engine's request fails, not when the rendezvous times out."""
        blocked, released = threading.Event(), threading.Event()
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(
                f"{_BROADCAST_MODULE}.init_process_group",
                side_effect=_rendezvous_waiting_for_a_dead_rank(blocked, released),
            ),
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            started = time.monotonic()
            with pytest.raises(RolloutEngineJoinError, match=r"engine 1 failed to join .*engine process died"):
                connect_rollout_engines_from_distributed(
                    "miles-pp_0", [_AcceptingEngine(), _DyingEngine()], engine_gpu_counts=[1, 1]
                )
            elapsed = time.monotonic() - started
        released.set()
        assert blocked.is_set(), "rank 0 had started its rendezvous"
        assert elapsed < 5.0, f"the connect waited {elapsed:.1f}s for the rendezvous instead of failing fast"

    def test_a_late_engine_failure_releases_the_completed_local_group(self) -> None:
        group = MagicMock()
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", return_value=group),
            patch(f"{_BROADCAST_MODULE}.dist.destroy_process_group") as destroy,
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            with pytest.raises(RolloutEngineJoinError, match="engine process died"):
                connect_rollout_engines_from_distributed("miles-pp_0", [_DyingEngine()], engine_gpu_counts=[1])
            destroy.assert_called_once_with(group)

    def test_the_engine_request_timeout_bounds_a_join_that_never_answers(self) -> None:
        """--update-weight-engine-request-timeout covers the join request like every other engine request."""
        blocked, released = threading.Event(), threading.Event()
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(
                f"{_BROADCAST_MODULE}.init_process_group",
                side_effect=_rendezvous_waiting_for_a_dead_rank(blocked, released),
            ),
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            started = time.monotonic()
            with pytest.raises(RolloutEngineJoinError, match="TimeoutError"):
                connect_rollout_engines_from_distributed(
                    "miles-pp_0", [_HangingEngine()], engine_gpu_counts=[1], request_timeout=0.2
                )
            elapsed = time.monotonic() - started
        released.set()
        assert elapsed < 5.0

    def test_a_join_error_is_an_external_failure(self) -> None:
        """The trainer cell must survive it: the fault lies with the engine, not with the trainer ranks."""
        from miles.utils.workers.worker_handle import ExternalFailureError

        assert issubclass(RolloutEngineJoinError, ExternalFailureError)
        assert issubclass(RolloutEngineJoinError, RuntimeError)

    def test_a_rendezvous_timeout_surfaces_as_the_connect_error(self) -> None:
        """A trainer-side rendezvous failure is not reclassified as an engine failure."""
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", side_effect=TimeoutError("rendezvous timed out")),
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            with pytest.raises(TimeoutError, match="rendezvous timed out"):
                connect_rollout_engines_from_distributed("miles-pp_0", [_AcceptingEngine()], engine_gpu_counts=[1])

    def test_without_a_timeout_the_request_and_the_rendezvous_are_unchanged(self) -> None:
        """No request timeout and torch's own pg timeout: the existing tests pin the exact kwargs."""
        engine = _RecordingEngine()
        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", return_value=MagicMock(name="g")) as init_pg,
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            connect_rollout_engines_from_distributed("miles-pp_0", [engine], engine_gpu_counts=[1])
        assert "timeout" not in init_pg.call_args.kwargs
        assert engine.kwargs == {"backend": "nccl"}


class TestAnAbandonedRendezvousIsIsolated:
    """The join thread left behind by a fail-fast abort blocks nothing and the next connect uses a fresh
    port; the abandoned thread's late outcome changes nothing."""

    def test_the_next_connect_proceeds_while_the_old_join_still_waits_and_its_late_result_is_ignored(self) -> None:
        """A reconnect after an aborted one is not serialized behind the abandoned rendezvous."""
        first_release = threading.Event()
        joins: list[dict] = []
        results: list = []

        def join(**kwargs):
            joins.append(kwargs)
            if len(joins) == 1:  # the abandoned rendezvous: still waiting for the dead rank
                first_release.wait(30)
                results.append("late")
                raise TimeoutError("late rendezvous timed out")
            return MagicMock(name="fresh_group")

        with (
            patch(f"{_BROADCAST_MODULE}.ray") as ray_mock,
            patch(f"{_BROADCAST_MODULE}.init_process_group", side_effect=join),
        ):
            ray_mock._private.services.get_node_ip_address.return_value = "10.0.0.1"
            with pytest.raises(RolloutEngineJoinError, match="engine process died"):
                connect_rollout_engines_from_distributed("miles-pp_0", [_DyingEngine()], engine_gpu_counts=[1])
            started = time.monotonic()
            group = connect_rollout_engines_from_distributed("miles-pp_0", [_RecordingEngine()], engine_gpu_counts=[1])
            elapsed = time.monotonic() - started
        assert group._mock_name == "fresh_group"
        assert elapsed < 5.0, "the second connect waited on the abandoned rendezvous"
        assert len(joins) == 2 and joins[0]["init_method"] != joins[1]["init_method"], "a fresh port per attempt"
        assert results == [], "the abandoned join has not finished yet and nothing waited for it"
        first_release.set()
        deadline = time.monotonic() + 5
        while not results and time.monotonic() < deadline:
            time.sleep(0.01)
        assert results == ["late"], "the abandoned thread finishes on its own"
        assert all(
            not t.is_alive() or t.daemon for t in threading.enumerate() if t.name.startswith("weight-update-join-")
        ), "join threads are daemons: they never block exit"


class TestUpdateWeightFromDistributedConnect:
    def test_the_protocol_forwards_discovered_gpu_counts_to_the_group_builder(self) -> None:
        """The protocol must not replace heterogeneous discovered counts with the uniform fallback."""
        initial_parallel_state = SimpleNamespace(
            pp=SimpleNamespace(size=1, rank=0),
            tp=SimpleNamespace(rank=0),
            intra_dp_cp=SimpleNamespace(rank=0),
        )
        with patch(f"{_BROADCAST_MODULE}.get_parallel_state", return_value=initial_parallel_state):
            protocol = UpdateWeightFromDistributed(
                Namespace(check_weight_update_equal=False, update_weight_engine_request_timeout=300.0)
            )

        engines = [MagicMock(name="prefill"), MagicMock(name="decode")]
        parallel_state = SimpleNamespace(pp=SimpleNamespace(rank=0))
        with (
            patch(f"{_BROADCAST_MODULE}.get_data_replica_rank_and_size", return_value=(0, 1)),
            patch(f"{_BROADCAST_MODULE}.disconnect_rollout_engines_from_distributed"),
            patch(f"{_BROADCAST_MODULE}.connect_rollout_engines_from_distributed") as connect,
        ):
            protocol.connect(
                engines,
                engine_gpu_counts=[2, 4],
                engine_gpu_offsets=[0, 2],
                engine_cell_ids=["cell-0", "cell-1"],
                parallel_state=parallel_state,
                placement=SimpleNamespace(gather_pp=False),
                selector="all",
            )

        connect.assert_called_once_with(
            "miles-pp_0",
            engines,
            engine_gpu_counts=[2, 4],
            request_timeout=300.0,
        )

    def test_a_failed_connect_leaves_no_old_group_to_destroy_twice(self) -> None:
        """The old group is destroyed before the connect; a failed connect must not leave its handle behind."""
        parallel_state = SimpleNamespace(
            pp=SimpleNamespace(size=1, rank=0), tp=SimpleNamespace(rank=0), intra_dp_cp=SimpleNamespace(rank=0)
        )
        with patch(f"{_BROADCAST_MODULE}.get_parallel_state", return_value=parallel_state):
            protocol = UpdateWeightFromDistributed(
                Namespace(check_weight_update_equal=False, update_weight_engine_request_timeout=300.0)
            )
        protocol._model_update_groups = MagicMock(name="old_group")
        with (
            patch(f"{_BROADCAST_MODULE}.get_data_replica_rank_and_size", return_value=(0, 1)),
            patch(f"{_BROADCAST_MODULE}.disconnect_rollout_engines_from_distributed"),
            patch(
                f"{_BROADCAST_MODULE}.connect_rollout_engines_from_distributed",
                side_effect=RolloutEngineJoinError("engine 0 failed to join"),
            ),
            pytest.raises(RolloutEngineJoinError),
        ):
            protocol.connect(
                [MagicMock()],
                engine_gpu_counts=[1],
                engine_gpu_offsets=[0],
                engine_cell_ids=["cell-0"],
                parallel_state=SimpleNamespace(pp=SimpleNamespace(rank=0)),
                placement=SimpleNamespace(gather_pp=False),
                selector="all",
            )

        assert protocol._model_update_groups is None


class TestDisconnectRolloutEnginesFromDistributed:
    def test_disconnect_awaits_engine_cleanup_when_local_destroy_fails(self) -> None:
        """A failed local teardown still surfaces, and it must not abandon the engine-side teardown."""
        engines = [_SlowTeardownEngine(), _SlowTeardownEngine()]

        with patch(f"{_BROADCAST_MODULE}.dist") as dist_mock:
            dist_mock.destroy_process_group.side_effect = RuntimeError("nccl teardown failed")
            with pytest.raises(RuntimeError, match="nccl teardown failed"):
                disconnect_rollout_engines_from_distributed(
                    "miles-pp_0",
                    MagicMock(name="nccl_group"),
                    engines,
                )

        assert [engine.calls for engine in engines] == [
            [("destroy_weights_update_group", "miles-pp_0")],
            [("destroy_weights_update_group", "miles-pp_0")],
        ]
        assert [engine.finished for engine in engines] == [True, True]


class TestUpdateWeightsFromDistributed:
    def test_base_metadata_is_in_flight_before_broadcast_and_all_handles_finish(self) -> None:
        """No engine is still unasked when the first tensor goes out, every tensor is staged contiguously, and no handle is left unwaited."""
        started = threading.Semaphore(0)
        release = threading.Event()
        engines = [_GatedEngine(started, release) for _ in range(3)]
        handles: list[_RecordingHandle] = []
        broadcast_tensors: list[torch.Tensor] = []

        def broadcast(tensor, src, group=None, async_op=False):
            broadcast_tensors.append(tensor)
            if len(broadcast_tensors) == 1:
                for _ in engines:
                    assert started.acquire(timeout=30), "an engine had not been asked before the first broadcast"
                release.set()
            handles.append(_RecordingHandle())
            return handles[-1]

        with patch(f"{_BROADCAST_MODULE}.dist") as dist_mock:
            dist_mock.broadcast.side_effect = broadcast
            futures = update_weights_from_distributed(
                "miles-pp_0",
                MagicMock(name="nccl_group"),
                engines,
                _BASE_NAMED_TENSORS,
                selector="target",
            )
            async_utils.wait_futures(futures)

        assert [len(engine.calls) for engine in engines] == [1, 1, 1]
        assert engines[0].calls[0][2]["names"] == [name for name, _ in _BASE_NAMED_TENSORS]
        assert engines[0].calls[0][2]["selector"] == "target"
        assert [handle.waited for handle in handles] == [True, True]
        assert [tensor.is_contiguous() for tensor in broadcast_tensors] == [True, True]
        assert torch.equal(broadcast_tensors[1], _BASE_NAMED_TENSORS[1][1])


class TestUpdateWeightFromDistributedLoraBaseResync:
    @pytest.mark.parametrize("checker", [True, False])
    def test_the_weight_checker_forces_a_base_resync(self, checker: bool) -> None:
        """The checker scrambles the engine base before the first sync, so a LoRA sync must resend it."""
        parallel_state = SimpleNamespace(
            pp=SimpleNamespace(size=1, rank=0),
            tp=SimpleNamespace(rank=0),
            intra_dp_cp=SimpleNamespace(rank=0),
        )
        with patch(f"{_BROADCAST_MODULE}.get_parallel_state", return_value=parallel_state):
            protocol = UpdateWeightFromDistributed(Namespace(check_weight_update_equal=checker))

        assert protocol.needs_base_resync_for_lora is checker
