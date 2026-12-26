# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Non-blocking GPU timing of engine iterations.

An iteration is timed between two CUDA events recorded on the output worker's
stream: one before `execute_model`, one after `sample_tokens` returns. The
interval covers the model forward pass, sampling and speculative drafting,
including host submission gaps.

The output worker records only `(index, elapsed_ms)` pairs and drains completed
timings right after `AsyncModelRunnerOutput.get_output()` waits on the async
token copy event. `EngineCore` joins timings with scheduling and execution
metadata in `IterationJoiner`, and flushes any remaining pending event when the
engine transitions to idle.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from itertools import count
from typing import TYPE_CHECKING, TypeAlias

import torch

from vllm.logger import init_logger
from vllm.v1.metrics.stats import SchedulerIterationDetails
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

if TYPE_CHECKING:
    from vllm.compilation.cuda_graph import CUDAGraphStat
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import IterationDetails, SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.spec_decode.metrics import SpecDecodingStats

logger = init_logger(__name__)

IterationTiming: TypeAlias = tuple[int, float]
DummyBatchTimings: TypeAlias = tuple[int, list[IterationTiming]]


@contextmanager
def _drop_on_cuda_error() -> Generator[None]:
    """Timing must never fail a step: a CUDA error drops the affected record."""
    try:
        yield
    except RuntimeError as error:
        # The timer lives on one worker per engine, whatever its local rank.
        logger.warning_once(
            "Dropping a GPU iteration timing: %s", str(error), scope="process"
        )


def _record_event() -> torch.Event | None:
    with _drop_on_cuda_error():
        event = torch.Event(enable_timing=True)
        event.record()
        return event
    return None


@dataclass(slots=True)
class _TimedIteration:
    index: int
    start: torch.Event
    end: torch.Event

    def read(self) -> IterationTiming:
        """Read the elapsed time. Both events must have completed."""
        return (self.index, self.start.elapsed_time(self.end))


class IterationTimer:
    """Times iterations on the calling thread's CUDA stream.

    The worker's main thread records events; `take_ready` may run on the
    executor's background output thread right after `copy_event.synchronize()`.
    """

    def __init__(self) -> None:
        self._indices = count()
        self._started = False
        self._start_event: torch.Event | None = None
        self._pending: deque[_TimedIteration] = deque()
        self._lock = threading.Lock()

    def start(self, enabled: bool = True) -> None:
        """Begin an iteration, dropping any that never finished."""
        self._started = enabled
        self._start_event = _record_event() if enabled else None

    def finish(self) -> int | None:
        if not self._started:
            return None
        self._started = False
        start, self._start_event = self._start_event, None
        # An iteration whose timing failed keeps its index, so the gap shows.
        index, end = next(self._indices), _record_event()
        if start is not None and end is not None:
            with self._lock:
                self._pending.append(_TimedIteration(index, start, end))
        return index

    def take_ready(self) -> list[IterationTiming]:
        """Pop the oldest iterations whose GPU work has completed."""
        timings: list[IterationTiming] = []
        with self._lock:
            while self._pending:
                with _drop_on_cuda_error():
                    if not self._pending[0].end.query():
                        break
                    timings.append(self._pending[0].read())
                self._pending.popleft()
        return timings

    def flush(self) -> list[IterationTiming]:
        """Synchronize and drain all pending timings. Called only on idle."""
        with self._lock:
            pending = list(self._pending)
            self._pending.clear()
        timings: list[IterationTiming] = []
        for item in pending:
            with _drop_on_cuda_error():
                item.end.synchronize()
                timings.append(item.read())
        return timings


def build_iteration_details(
    iteration_index: int,
    details: IterationDetails | None,
    *,
    start_ts: float | None = None,
    cudagraph_stats: CUDAGraphStat | None = None,
    spec_decoding_stats: SpecDecodingStats | None = None,
    elapsed_ms: float | None = None,
) -> SchedulerIterationDetails:
    """Build one `SchedulerIterationDetails` from scheduler output or dummy."""
    if details is None:
        return SchedulerIterationDetails(
            iteration_index=iteration_index,
            num_ctx_requests=0,
            num_ctx_tokens=0,
            num_generation_requests=0,
            num_generation_tokens=0,
            elapsed_ms=elapsed_ms,
            is_dummy=True,
            start_ts=start_ts,
        )
    return SchedulerIterationDetails(
        iteration_index=iteration_index,
        num_ctx_requests=details.num_ctx_requests,
        num_ctx_tokens=details.num_ctx_tokens,
        num_generation_requests=details.num_generation_requests,
        num_generation_tokens=details.num_generation_tokens,
        elapsed_ms=elapsed_ms,
        num_encoder_inputs=details.num_encoder_inputs,
        num_encoder_output_tokens=details.num_encoder_output_tokens,
        scheduled_workload=details.scheduled_workload,
        start_ts=details.start_ts if start_ts is None else start_ts,
        cudagraph_stats=cudagraph_stats,
        spec_decoding_stats=spec_decoding_stats,
    )


class IterationJoiner:
    """Matches `EngineCore` iteration metadata with worker GPU timings.

    Symmetric lookup handles any arrival order (async scheduling, speculative
    decoding lag, interleaved DP dummy batches), while bounded capacity evicts
    orphaned entries if a CUDA event fails.
    """

    def __init__(self, max_pending: int = 64) -> None:
        self._max_pending = max_pending
        self._details: dict[int, SchedulerIterationDetails] = {}
        self._timings: dict[int, float] = {}

    @property
    def has_pending(self) -> bool:
        return bool(self._details or self._timings)

    def add_details(
        self, index: int, details: SchedulerIterationDetails
    ) -> SchedulerIterationDetails | None:
        if (elapsed_ms := self._timings.pop(index, None)) is not None:
            details.elapsed_ms = elapsed_ms
            return details
        self._details[index] = details
        if len(self._details) > self._max_pending:
            del self._details[next(iter(self._details))]
        return None

    def add_timings(
        self, timings: Iterable[IterationTiming]
    ) -> list[SchedulerIterationDetails]:
        ready: list[SchedulerIterationDetails] = []
        for index, elapsed_ms in timings:
            if (details := self._details.pop(index, None)) is not None:
                details.elapsed_ms = elapsed_ms
                ready.append(details)
            else:
                self._timings[index] = elapsed_ms
                if len(self._timings) > self._max_pending:
                    del self._timings[next(iter(self._timings))]
        return ready

    def clear(self) -> None:
        self._details.clear()
        self._timings.clear()


class _WithIterationTiming(AsyncModelRunnerOutput):
    """Drains ready GPU timings after the wrapped output's copy-event sync."""

    def __init__(
        self,
        output: AsyncModelRunnerOutput,
        timer: IterationTimer,
        iteration_index: int,
    ) -> None:
        self._output = output
        self._timer = timer
        self._iteration_index = iteration_index

    def get_output(self) -> ModelRunnerOutput:
        output = self._output.get_output()
        output.iteration_index = self._iteration_index
        output.iteration_timings = self._timer.take_ready()
        return output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self._output.get_kv_connector_output()


def start_iteration_timing(execute_model: Callable) -> Callable:
    """Decorates `Worker.execute_model` to record the iteration's start."""

    @wraps(execute_model)
    def wrapper(self, scheduler_output: SchedulerOutput, *args, **kwargs):
        if self.iteration_timer is not None:
            self.iteration_timer.start(
                scheduler_output.iteration_details is not None
                and scheduler_output.total_num_scheduled_tokens > 0
            )
        return execute_model(self, scheduler_output, *args, **kwargs)

    return wrapper


def finish_iteration_timing(sample_tokens: Callable) -> Callable:
    """Decorates `Worker.sample_tokens` to record the iteration's end.

    The wrapped output drains completed timings right after its D2H copy sync.
    """

    @wraps(sample_tokens)
    def wrapper(self, *args, **kwargs):
        output = sample_tokens(self, *args, **kwargs)
        timer = self.iteration_timer
        # Only a deferred output ends a timed iteration: sample_tokens returns
        # None when its execute_model failed.
        if timer is None or not isinstance(output, AsyncModelRunnerOutput):
            return output
        iteration_index = timer.finish()
        if iteration_index is not None:
            return _WithIterationTiming(output, timer, iteration_index)
        return output

    return wrapper


def time_dummy_batch(execute_dummy_batch: Callable) -> Callable:
    """Decorates `Worker.execute_dummy_batch` to time the dummy iteration.

    Returns `(dummy_index, ready_timings)` non-blockingly when timed.
    """

    @wraps(execute_dummy_batch)
    def wrapper(self) -> DummyBatchTimings | None:
        timer = self.iteration_timer
        if timer is None:
            return execute_dummy_batch(self)
        timer.start()
        execute_dummy_batch(self)
        dummy_index = timer.finish()
        assert dummy_index is not None
        return (dummy_index, timer.take_ready())

    return wrapper


def make_iteration_timer(vllm_config: VllmConfig, rank: int) -> IterationTimer | None:
    """Only the worker whose output the engine reads times iterations."""
    parallel_config = vllm_config.parallel_config
    output_rank = parallel_config.world_size - (
        parallel_config.tensor_parallel_size
        * parallel_config.prefill_context_parallel_size
    )
    if vllm_config.gpu_iteration_timing and rank == output_rank:
        return IterationTimer()
    return None
