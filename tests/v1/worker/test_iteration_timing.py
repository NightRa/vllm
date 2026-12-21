# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import vllm.config.vllm as vllm_config_module
import vllm.v1.worker.iteration_timing as iteration_timing
from vllm.config import ObservabilityConfig, VllmConfig
from vllm.v1.core.sched.output import IterationDetails
from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.metrics import loggers
from vllm.v1.metrics.stats import SchedulerIterationDetails, SchedulerStats
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
from vllm.v1.worker.iteration_timing import (
    IterationJoiner,
    IterationTimer,
    build_iteration_details,
    finish_iteration_timing,
    make_iteration_timer,
    start_iteration_timing,
    time_dummy_batch,
)

pytestmark = pytest.mark.cpu_test


class FakeGpu:
    """A CUDA stream whose progress the test controls."""

    def __init__(self):
        self.now_ms = 0.0
        self.events: list[FakeEvent] = []

    def run(self, ms: float = 1.0):
        """Complete everything recorded so far, one event every `ms`."""
        for event in self.events:
            self.now_ms += ms
            event.completed_ms = self.now_ms
        self.events.clear()

    def run_through(self, target: "FakeEvent", ms: float = 1.0):
        """Complete events up to and including `target`."""
        remaining: list[FakeEvent] = []
        done = False
        for event in self.events:
            if not done:
                self.now_ms += ms
                event.completed_ms = self.now_ms
                if event is target:
                    done = True
            else:
                remaining.append(event)
        self.events = remaining


class FakeEvent:
    gpu: FakeGpu

    def __init__(self, enable_timing=False):
        self.completed_ms = None

    def record(self):
        self.gpu.events.append(self)

    def query(self):
        return self.completed_ms is not None

    def synchronize(self):
        if self.completed_ms is None:
            self.gpu.run_through(self)

    def elapsed_time(self, end):
        if self.completed_ms is None or end.completed_ms is None:
            raise RuntimeError("Both events must be completed")
        return end.completed_ms - self.completed_ms


class FakeAsyncOutput(AsyncModelRunnerOutput):
    def __init__(self, on_get_output=None):
        self._on_get_output = on_get_output

    def get_output(self):
        if self._on_get_output is not None:
            self._on_get_output()
        return ModelRunnerOutput(req_ids=[])

    def get_kv_connector_output(self):
        return "kv output"


class FakeWorker:
    def __init__(self, on_get_output=None):
        self.iteration_timer = IterationTimer()
        self.fail_next_step = False
        self.on_get_output = on_get_output

    @start_iteration_timing
    def execute_model(self, scheduler_output):
        return None

    @finish_iteration_timing
    def sample_tokens(self):
        if self.fail_next_step:
            self.fail_next_step = False
            return None  # as when execute_model failed
        return FakeAsyncOutput(on_get_output=self.on_get_output)

    @time_dummy_batch
    def execute_dummy_batch(self):
        pass

    def step(self, num_tokens=1, timed=True):
        """Run one iteration and return its ModelRunnerOutput (or None)."""
        details = IterationDetails(num_decode_tokens=num_tokens) if timed else None
        self.execute_model(
            SimpleNamespace(
                iteration_details=details, total_num_scheduled_tokens=num_tokens
            )
        )
        output = self.sample_tokens()
        return output and output.get_output()

    def completed(self):
        """Let the GPU catch up and return the timings ready on the worker."""
        FakeEvent.gpu.run()
        return self.iteration_timer.take_ready()


@pytest.fixture
def gpu(monkeypatch):
    gpu = FakeEvent.gpu = FakeGpu()
    monkeypatch.setattr(iteration_timing, "torch", SimpleNamespace(Event=FakeEvent))
    return gpu


def test_timings_drain_after_copy_event_sync_in_get_output(gpu):
    # Simulate copy_event.synchronize() advancing the GPU inside get_output().
    worker = FakeWorker(on_get_output=lambda: gpu.run(ms=4.0))

    output = worker.step(num_tokens=3)
    assert output.iteration_index == 0
    assert output.iteration_timings == [(0, 4.0)]


def test_pending_timings_ride_a_later_output_once_gpu_completes(gpu):
    worker = FakeWorker()

    out0 = worker.step(num_tokens=3)
    out1 = worker.step(num_tokens=5)
    assert (out0.iteration_index, out0.iteration_timings) == (0, [])
    assert (out1.iteration_index, out1.iteration_timings) == (1, [])

    gpu.run(ms=4.0)
    out2 = worker.step(num_tokens=1)
    assert out2.iteration_index == 2
    assert out2.iteration_timings == [(0, 4.0), (1, 4.0)]


def test_flush_synchronizes_and_drains_remaining_timings(gpu):
    worker = FakeWorker()
    worker.step(num_tokens=2)
    worker.step(num_tokens=4)

    assert worker.iteration_timer.flush() == [(0, 1.0), (1, 1.0)]
    assert worker.iteration_timer.flush() == []


def test_dummy_batches_return_index_and_ready_timings(gpu):
    worker = FakeWorker()

    out0 = worker.step(num_tokens=3)
    assert (out0.iteration_index, out0.iteration_timings) == (0, [])
    assert worker.execute_dummy_batch() == (1, [])

    gpu.run(ms=2.5)
    assert worker.execute_dummy_batch() == (2, [(0, 2.5), (1, 2.5)])
    assert worker.execute_dummy_batch() == (3, [])


def test_only_nonzero_steps_with_snapshot_that_finish_are_timed(gpu):
    worker = FakeWorker()

    worker.fail_next_step = True
    assert worker.step() is None  # execute_model failed
    # Startup/warmup steps have no scheduling snapshot (iteration_details=None).
    out_untimed = worker.step(num_tokens=4, timed=False)
    assert (out_untimed.iteration_index, out_untimed.iteration_timings) == (None, [])
    # A 0-token step is not timed.
    worker.execute_model(
        SimpleNamespace(
            iteration_details=IterationDetails(), total_num_scheduled_tokens=0
        )
    )
    assert worker.completed() == []

    # None of these stops later iterations from being timed.
    out = worker.step(num_tokens=2)
    assert out.iteration_index == 0
    assert worker.completed() == [(0, 1.0)]


def test_failed_timing_read_drops_the_record_not_the_step(gpu, monkeypatch):
    worker = FakeWorker()
    worker.step()
    gpu.run()

    def broken_read(self, end):
        raise RuntimeError("CUDA error")

    with monkeypatch.context() as patch:
        patch.setattr(FakeEvent, "elapsed_time", broken_read)
        out = worker.step()
        assert (out.iteration_index, out.iteration_timings) == (1, [])

    # Later records are unaffected.
    assert worker.completed() == [(1, 1.0)]


def test_failed_event_recording_drops_the_record_not_the_step(gpu, monkeypatch):
    def broken_event_call(self):
        raise RuntimeError("CUDA error")

    worker = FakeWorker()
    warning = Mock()
    monkeypatch.setattr(iteration_timing.logger, "warning_once", warning)
    scheduler_output = SimpleNamespace(
        iteration_details=IterationDetails(), total_num_scheduled_tokens=1
    )

    with monkeypatch.context() as patch:
        patch.setattr(FakeEvent, "record", broken_event_call)
        worker.execute_model(scheduler_output)  # no start event
    assert worker.sample_tokens().get_output().iteration_index == 0

    worker.execute_model(scheduler_output)
    with monkeypatch.context() as patch:
        patch.setattr(FakeEvent, "record", broken_event_call)
        assert worker.sample_tokens().get_output().iteration_index == 1  # no end event
        assert worker.execute_dummy_batch() == (2, [])  # neither event
    assert worker.completed() == []

    # Later iterations are timed again; the three dropped ones keep their index.
    assert warning.called
    out = worker.step(num_tokens=2)
    assert out.iteration_index == 3
    assert worker.completed() == [(3, 1.0)]


def test_untimed_worker_is_untouched():
    worker = FakeWorker()
    worker.iteration_timer = None

    assert isinstance(worker.sample_tokens(), FakeAsyncOutput)
    assert worker.execute_dummy_batch() is None


def test_output_carrying_timing_keeps_its_kv_connector_output(gpu):
    worker = FakeWorker()
    worker.execute_model(
        SimpleNamespace(
            iteration_details=IterationDetails(), total_num_scheduled_tokens=1
        )
    )

    assert worker.sample_tokens().get_kv_connector_output() == "kv output"


def test_iteration_joiner_matches_both_arrival_orders_and_bounds_pending():
    joiner = IterationJoiner(max_pending=2)
    d0 = build_iteration_details(0, IterationDetails(num_decode_tokens=3), start_ts=1.0)
    d1 = build_iteration_details(1, IterationDetails(num_decode_tokens=5), start_ts=2.0)

    # Details first, then timing.
    assert joiner.add_details(0, d0) is None
    assert joiner.has_pending
    (completed0,) = joiner.add_timings([(0, 4.5)])
    assert completed0 is d0 and completed0.elapsed_ms == 4.5
    assert not joiner.has_pending

    # Timing first, then details.
    assert joiner.add_timings([(1, 2.25)]) == []
    assert joiner.has_pending
    completed1 = joiner.add_details(1, d1)
    assert completed1 is d1 and completed1.elapsed_ms == 2.25
    assert not joiner.has_pending

    # Bounded eviction drops oldest unmatched entry (e.g. failed CUDA event).
    for idx in (10, 11, 12):
        assert joiner.add_details(idx, build_iteration_details(idx, None)) is None
    assert joiner.add_timings([(10, 1.0), (11, 2.0), (12, 3.0)]) == [
        SchedulerIterationDetails(11, 0, 0, 0, 0, elapsed_ms=2.0, is_dummy=True),
        SchedulerIterationDetails(12, 0, 0, 0, 0, elapsed_ms=3.0, is_dummy=True),
    ]
    joiner.clear()
    assert not joiner.has_pending


def test_only_the_output_rank_times_iterations():
    parallel_config = SimpleNamespace(
        world_size=8, tensor_parallel_size=2, prefill_context_parallel_size=1
    )
    config = SimpleNamespace(gpu_iteration_timing=True, parallel_config=parallel_config)
    executor = SimpleNamespace(world_size=8, parallel_config=parallel_config)
    output_rank = MultiprocExecutor._get_output_rank(executor)

    timed = [rank for rank in range(8) if make_iteration_timer(config, rank)]
    assert timed == [output_rank]

    config.gpu_iteration_timing = False
    assert make_iteration_timer(config, output_rank) is None


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({}, True),
        ({"flag": False}, False),
        ({"flag": False, "stats_flag": True}, True),
        ({"device_type": "cpu"}, False),
        ({"runner_type": "pooling"}, False),
        ({"is_mm_encoder_only": True}, False),
        ({"backend": "uni"}, True),
        ({"backend": "ray"}, False),
        ({"api_servers": 2}, False),  # the frontend then logs no iteration details
        # The in-process engine does not publish the records of dummy batches.
        ({"multiprocessing": False}, False),
    ],
)
def test_gpu_iteration_timing_conditions(change, expected, monkeypatch):
    case = {
        "flag": True,
        "stats_flag": False,
        "device_type": "cuda",
        "runner_type": "generate",
        "is_mm_encoder_only": False,
        "backend": "mp",
        "api_servers": 1,
        "multiprocessing": True,
    } | change
    # Not through the environment: an engine created earlier in this process
    # may have cached it.
    monkeypatch.setattr(
        vllm_config_module,
        "envs",
        SimpleNamespace(VLLM_ENABLE_V1_MULTIPROCESSING=case["multiprocessing"]),
    )
    config = SimpleNamespace(
        observability_config=ObservabilityConfig(
            enable_iteration_stats=case["stats_flag"],
            enable_logging_iteration_details=case["flag"],
        ),
        device_config=SimpleNamespace(device_type=case["device_type"]),
        model_config=SimpleNamespace(runner_type=case["runner_type"]),
        is_mm_encoder_only=case["is_mm_encoder_only"],
        parallel_config=SimpleNamespace(
            distributed_executor_backend=case["backend"],
            _api_process_count=case["api_servers"],
        ),
    )

    assert VllmConfig.gpu_iteration_timing.fget(config) is expected  # type: ignore[attr-defined]  # property


def test_logger_logs_every_iteration_record(monkeypatch):
    records = [
        build_iteration_details(0, IterationDetails(num_decode_tokens=3), elapsed_ms=1),
        build_iteration_details(1, IterationDetails(num_decode_tokens=5), elapsed_ms=2),
    ]
    stats = SchedulerStats(iteration_records=records)
    info = Mock()
    monkeypatch.setattr(loggers.logger, "info", info)
    stat_logger = SimpleNamespace(
        kv_cache_device="GPU", _log_prefix_for_engine=lambda engine_idx: ""
    )
    stat_logger._log_iteration = lambda *args: loggers.LoggingStatLogger._log_iteration(
        stat_logger, *args
    )

    loggers.LoggingStatLogger._log_iteration_details(stat_logger, stats, 0)

    assert [call.args[2:7] for call in info.call_args_list] == [
        (0, 0, 0, 0, 3),
        (1, 0, 0, 0, 5),
    ]
