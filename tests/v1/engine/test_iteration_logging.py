# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
from types import SimpleNamespace
from typing import Any

import pytest

from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.config import ObservabilityConfig
from vllm.v1.core.sched.output import IterationDetails
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.engine.core import EngineCore, EngineCoreProc
from vllm.v1.metrics.iteration_workload import ScheduledWorkload
from vllm.v1.metrics.stats import SchedulerIterationDetails, SchedulerStats
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.spec_decode.metrics import SpecDecodingStats
from vllm.v1.worker.iteration_timing import IterationJoiner


class FakeEngineCore:
    def __init__(
        self,
        *,
        collect_stats: bool = True,
        gpu_iteration_timing: bool = False,
        enable_details: bool = True,
    ):
        self.collect_stats = collect_stats
        self.vllm_config = SimpleNamespace(
            observability_config=ObservabilityConfig(
                enable_iteration_stats=enable_details,
            ),
            gpu_iteration_timing=gpu_iteration_timing,
        )
        self.scheduler = SimpleNamespace(make_stats=SchedulerStats)
        self._iteration_joiner = IterationJoiner() if gpu_iteration_timing else None
        self.output_queue: queue.Queue = queue.Queue()
        self._reported_idle = False
        self.model_executor = SimpleNamespace(
            execute_dummy_batch=lambda: None,
            flush_iteration_timings=lambda: [],
        )

    _next_iteration_index: Any = EngineCore._next_iteration_index
    _collects_iteration_details: Any = EngineCore._collects_iteration_details
    _make_iteration_records_stats: Any = EngineCore._make_iteration_records_stats
    _attach_iteration_records: Any = EngineCore._attach_iteration_records
    _record_iteration: Any = EngineCore._record_iteration
    _record_untimed_dummy_iteration: Any = EngineCore._record_untimed_dummy_iteration


def test_iteration_details_getstate_omits_engine_local_fields():
    workload = ScheduledWorkload(sum_decode_kv_tokens=7)
    details = IterationDetails(1, 8, 2, 3, 4, 5, workload, start_ts=123.5)

    restored = IterationDetails()
    restored.__setstate__(details.__getstate__())
    assert (
        restored.num_prefill_requests,
        restored.num_prefill_tokens,
        restored.num_decode_requests,
        restored.num_decode_tokens,
        restored.num_encoder_inputs,
        restored.num_encoder_output_tokens,
    ) == (1, 8, 2, 3, 4, 5)
    assert restored.scheduled_workload is None
    assert restored.start_ts is None


def test_untimed_iteration_details_disabled_without_log_stats():
    engine = FakeEngineCore(collect_stats=False)

    assert engine._record_untimed_dummy_iteration(start_ts=1.0) is None
    assert not hasattr(engine, "_iteration_index")


def test_untimed_dummy_iteration_has_no_elapsed_time():
    engine = FakeEngineCore()

    first = engine._record_untimed_dummy_iteration(start_ts=123.5)
    second = engine._record_untimed_dummy_iteration(start_ts=124.0)

    assert first is not None and second is not None
    assert (first.iteration_index, second.iteration_index) == (0, 1)
    assert first.elapsed_ms is None
    assert first.is_dummy
    assert first.start_ts == 123.5


def test_untimed_record_iteration_attaches_counts_workload_and_step_stats():
    engine = FakeEngineCore()
    workload = ScheduledWorkload(sum_decode_kv_tokens=7)
    cg_stats = CUDAGraphStat(
        num_unpadded_tokens=11,
        num_padded_tokens=16,
        num_paddings=5,
        runtime_mode="FULL",
    )
    spec_stats = SpecDecodingStats.new(2)
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=11,
        iteration_details=IterationDetails(1, 8, 2, 3, 4, 5, workload, start_ts=456.25),
    )
    outputs = {
        2: EngineCoreOutputs(
            scheduler_stats=SchedulerStats(
                cudagraph_stats=cg_stats, spec_decoding_stats=spec_stats
            )
        ),
        1: EngineCoreOutputs(scheduler_stats=SchedulerStats()),
    }

    engine._record_iteration(outputs, scheduler_output, ModelRunnerOutput(req_ids=[]))

    assert 0 not in outputs
    assert outputs[2].scheduler_stats is not None
    assert outputs[2].scheduler_stats.cudagraph_stats is cg_stats
    assert outputs[2].scheduler_stats.spec_decoding_stats is spec_stats
    assert outputs[2].scheduler_stats.iteration_records == [
        SchedulerIterationDetails(
            0,
            1,
            8,
            2,
            3,
            num_encoder_inputs=4,
            num_encoder_output_tokens=5,
            scheduled_workload=workload,
            start_ts=456.25,
            cudagraph_stats=cg_stats,
            spec_decoding_stats=spec_stats,
        )
    ]
    assert outputs[1].scheduler_stats is not None
    assert outputs[1].scheduler_stats.iteration_records == []


def test_attach_iteration_records_falls_back_to_client_zero_without_outputs():
    engine = FakeEngineCore()
    record = SchedulerIterationDetails(1, 2, 3, 4, 5, elapsed_ms=6.7)
    outputs: dict[int, EngineCoreOutputs] = {}

    engine._attach_iteration_records(outputs, [record])

    assert set(outputs) == {0}
    assert outputs[0].scheduler_stats is not None
    assert outputs[0].scheduler_stats.iteration_records == [record]


def test_gpu_timed_record_iteration_joins_delayed_timings_with_step_stats():
    engine = FakeEngineCore(gpu_iteration_timing=True)
    cg0 = CUDAGraphStat(10, 12, 2, "PIECEWISE")
    cg1 = CUDAGraphStat(1, 4, 3, "FULL")
    so0 = SimpleNamespace(
        total_num_scheduled_tokens=10,
        iteration_details=IterationDetails(1, 10, 0, 0, start_ts=100.0),
    )
    so1 = SimpleNamespace(
        total_num_scheduled_tokens=1,
        iteration_details=IterationDetails(0, 0, 1, 1, start_ts=100.5),
    )

    # Step 0 arrives with no completed timing yet.
    out0 = {0: EngineCoreOutputs(scheduler_stats=SchedulerStats(cudagraph_stats=cg0))}
    engine._record_iteration(
        out0, so0, ModelRunnerOutput(req_ids=[], iteration_index=0)
    )
    assert out0[0].scheduler_stats is not None
    assert out0[0].scheduler_stats.iteration_records == []

    # Step 1 arrives with both timings (0 and 1) drained after copy sync.
    out1 = {0: EngineCoreOutputs(scheduler_stats=SchedulerStats(cudagraph_stats=cg1))}
    engine._record_iteration(
        out1,
        so1,
        ModelRunnerOutput(
            req_ids=[], iteration_index=1, iteration_timings=[(0, 4.2), (1, 1.3)]
        ),
    )
    assert out1[0].scheduler_stats is not None
    rec0, rec1 = out1[0].scheduler_stats.iteration_records
    assert (rec0.iteration_index, rec0.elapsed_ms, rec0.start_ts) == (0, 4.2, 100.0)
    assert rec0.cudagraph_stats is cg0
    assert (rec1.iteration_index, rec1.elapsed_ms, rec1.start_ts) == (1, 1.3, 100.5)
    assert rec1.cudagraph_stats is cg1
    assert engine._iteration_joiner is not None
    assert not engine._iteration_joiner.has_pending


def test_dummy_batch_joins_earlier_step_and_records_dummy_start_ts():
    engine = FakeEngineCore(gpu_iteration_timing=True)
    so0 = SimpleNamespace(
        total_num_scheduled_tokens=2,
        iteration_details=IterationDetails(0, 0, 1, 2, start_ts=50.0),
    )
    out0 = {0: EngineCoreOutputs(scheduler_stats=SchedulerStats())}
    engine._record_iteration(
        out0, so0, ModelRunnerOutput(req_ids=[], iteration_index=0)
    )

    # First dummy batch returns index=1 and drains step 0's timing.
    engine.model_executor.execute_dummy_batch = lambda: (1, [(0, 3.0)])
    EngineCoreProc.execute_dummy_batch(engine, start_ts=51.0)

    client_index, outputs = engine.output_queue.get_nowait()
    assert client_index == 0
    (rec0,) = outputs.scheduler_stats.iteration_records
    assert (rec0.iteration_index, rec0.elapsed_ms, rec0.start_ts, rec0.is_dummy) == (
        0,
        3.0,
        50.0,
        False,
    )

    # Idle flush drains dummy index=1 with its recorded start_ts.
    engine.model_executor.flush_iteration_timings = lambda: [(1, 0.5)]
    EngineCoreProc._report_idle(engine, True)

    client_index, idle_outputs = engine.output_queue.get_nowait()
    assert client_index == 0
    assert idle_outputs.scheduler_stats.engine_idle is True
    (rec1,) = idle_outputs.scheduler_stats.iteration_records
    assert (rec1.iteration_index, rec1.elapsed_ms, rec1.start_ts, rec1.is_dummy) == (
        1,
        0.5,
        51.0,
        True,
    )
    assert engine._iteration_joiner is not None
    assert not engine._iteration_joiner.has_pending


@pytest.mark.parametrize(
    ("result", "stats"),
    [
        ((0, []), SchedulerStats()),  # nothing has completed yet
        (None, SchedulerStats()),  # the worker does not time iterations
        ((0, [(0, 1.0)]), None),  # stats are disabled
    ],
)
def test_dummy_batch_publishes_nothing_without_completed_timings_or_stats(
    result, stats
):
    engine = FakeEngineCore(gpu_iteration_timing=result is not None)
    engine.model_executor.execute_dummy_batch = lambda: result
    engine.scheduler = SimpleNamespace(make_stats=lambda: stats)

    EngineCoreProc.execute_dummy_batch(engine, start_ts=10.0)

    assert engine.output_queue.empty()


def test_idle_flush_clears_orphaned_entries_and_skips_rpc_when_empty():
    engine = FakeEngineCore(gpu_iteration_timing=True)
    flush_calls = 0

    def fake_flush():
        nonlocal flush_calls
        flush_calls += 1
        return []

    engine.model_executor.flush_iteration_timings = fake_flush

    # Startup idle with nothing pending: does not issue an RPC.
    EngineCoreProc._report_idle(engine, True)
    assert flush_calls == 0

    # Resume, record a step whose CUDA timing was dropped, then go idle.
    EngineCoreProc._report_idle(engine, False)
    so = SimpleNamespace(
        total_num_scheduled_tokens=1,
        iteration_details=IterationDetails(0, 0, 1, 1, start_ts=1.0),
    )
    engine._record_iteration(
        {0: EngineCoreOutputs(scheduler_stats=SchedulerStats())},
        so,
        ModelRunnerOutput(req_ids=[], iteration_index=0),
    )
    assert engine._iteration_joiner is not None
    assert engine._iteration_joiner.has_pending

    EngineCoreProc._report_idle(engine, True)
    assert flush_calls == 1
    assert not engine._iteration_joiner.has_pending


def test_idle_state_is_reported_once_per_change():
    engine = FakeEngineCore()

    for idle in (True, True, False, False, True):
        EngineCoreProc._report_idle(engine, idle)

    sent = [outputs for _, outputs in engine.output_queue.queue]
    assert [o.scheduler_stats.engine_idle for o in sent] == [True, False, True]
