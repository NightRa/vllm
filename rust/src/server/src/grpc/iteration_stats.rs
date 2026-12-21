// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::pin::Pin;
use std::sync::Arc;

use asynk_strim_attr::{TryYielder, try_stream};
use futures::stream::{self, Stream, StreamExt as _};
use thiserror_ext::AsReport as _;
use tokio::sync::broadcast::{self, error::RecvError};
use tokio_util::sync::CancellationToken;
use tonic::{Request, Response, Status};
use tracing::warn;
use vllm_engine_core_client::Error as EngineCoreError;
use vllm_engine_core_client::iteration_stats::IterationStatsEvent;
use vllm_engine_core_client::protocol::stats::{
    CudagraphStats, PrefixCacheStats, QueuedWorkload, ScheduledWorkload, SchedulerIterationDetails,
    SpecDecodingStats,
};
use vllm_metrics::CudagraphRuntimeMode;

use super::{IterationStatsServer, pb};
use crate::state::AppState;

pub(crate) type IterationStatsGrpcService = IterationStatsServer<IterationStatsServiceImpl>;

/// gRPC iteration statistics service: streams per-iteration execution records
/// and live scheduler congestion snapshots emitted by EngineCore.
pub struct IterationStatsServiceImpl {
    state: Arc<AppState>,
    /// Ends active streams cleanly so graceful shutdown is not blocked.
    shutdown: CancellationToken,
}

impl IterationStatsServiceImpl {
    pub fn new(state: Arc<AppState>, shutdown: CancellationToken) -> Self {
        Self { state, shutdown }
    }
}

#[tonic::async_trait]
impl pb::iteration_stats_server::IterationStats for IterationStatsServiceImpl {
    type SubscribeIterationStatsStream =
        Pin<Box<dyn Stream<Item = Result<pb::SubscribeIterationStatsResponse, Status>> + Send>>;

    async fn subscribe_iteration_stats(
        &self,
        request: Request<pb::SubscribeIterationStatsRequest>,
    ) -> Result<Response<Self::SubscribeIterationStatsStream>, Status> {
        let rank = request.into_inner().data_parallel_rank;
        let receivers = self
            .state
            .engine_core_client()
            .subscribe_iteration_stats(rank)
            .map_err(subscribe_status)?;

        Ok(Response::new(Box::pin(iteration_stats_responses(
            receivers,
            self.shutdown.clone(),
        ))))
    }
}

fn subscribe_status(error: EngineCoreError) -> Status {
    match error {
        EngineCoreError::InvalidDataParallelRank { .. } => {
            Status::invalid_argument(error.to_report_string())
        }
        EngineCoreError::IterationStatsNotEnabled => Status::failed_precondition(
            "iteration stats collection is not enabled; enable with \
             --enable-iteration-stats or --enable-logging-iteration-details \
             (without --disable-log-stats)",
        ),
        error => Status::unavailable(error.as_report().to_string()),
    }
}

fn rank_stream(
    rank: u32,
    rx: broadcast::Receiver<Arc<IterationStatsEvent>>,
) -> Pin<Box<dyn Stream<Item = (u32, Result<Arc<IterationStatsEvent>, RecvError>)> + Send>> {
    Box::pin(stream::unfold(rx, move |mut rx| async move {
        let item = rx.recv().await;
        Some(((rank, item), rx))
    }))
}

#[try_stream]
async fn iteration_stats_responses(
    receivers: Vec<(u32, broadcast::Receiver<Arc<IterationStatsEvent>>)>,
    shutdown: CancellationToken,
    mut y: TryYielder<pb::SubscribeIterationStatsResponse, Status>,
) -> Result<(), Status> {
    let mut merged =
        stream::select_all(receivers.into_iter().map(|(rank, rx)| rank_stream(rank, rx)));

    loop {
        let next = tokio::select! {
            _ = shutdown.cancelled() => {
                return Err(Status::unavailable("the server is shutting down"));
            }
            next = merged.next() => next,
        };
        let Some((data_parallel_rank, item)) = next else {
            return Err(Status::unavailable(
                "the engine-core output dispatcher stopped",
            ));
        };
        let event = match item {
            Ok(event) => Arc::unwrap_or_clone(event),
            // The subscriber sees skipped frames as a gap in per-rank sequence numbers.
            Err(RecvError::Lagged(skipped)) => {
                warn!(
                    data_parallel_rank,
                    skipped, "iteration stats subscriber lagged"
                );
                continue;
            }
            Err(RecvError::Closed) => {
                return Err(Status::unavailable(
                    "the engine-core output dispatcher stopped",
                ));
            }
        };
        y.yield_ok(event_to_proto(event)).await;
    }
}

fn event_to_proto(event: IterationStatsEvent) -> pb::SubscribeIterationStatsResponse {
    let stats = event.stats;
    pb::SubscribeIterationStatsResponse {
        data_parallel_rank: event.data_parallel_rank,
        sequence_number: event.sequence_number,
        ts: event.ts,
        iteration_records: stats
            .iteration_records
            .into_iter()
            .map(iteration_details_to_proto)
            .collect(),
        num_running_reqs: stats.num_running_reqs,
        num_waiting_reqs: stats.num_waiting_reqs,
        num_skipped_waiting_reqs: stats.num_skipped_waiting_reqs,
        num_preempted_reqs: stats.num_preempted_reqs,
        kv_cache_usage: stats.kv_cache_usage,
        queued_workload: Some(queued_workload_to_proto(
            stats.queued_workload.unwrap_or_default(),
        )),
        prefix_cache_stats: Some(prefix_cache_to_proto(stats.prefix_cache_stats)),
        engine_idle: stats.engine_idle,
    }
}

fn iteration_details_to_proto(record: SchedulerIterationDetails) -> pb::SchedulerIterationDetails {
    pb::SchedulerIterationDetails {
        iteration_index: record.iteration_index,
        start_ts: record.start_ts.unwrap_or(0.0),
        num_ctx_requests: record.num_ctx_requests,
        num_ctx_tokens: record.num_ctx_tokens,
        num_generation_requests: record.num_generation_requests,
        num_generation_tokens: record.num_generation_tokens,
        elapsed_ms: record.elapsed_ms,
        num_encoder_inputs: record.num_encoder_inputs,
        num_encoder_output_tokens: record.num_encoder_output_tokens,
        is_dummy: record.is_dummy,
        scheduled_workload: record.scheduled_workload.map(scheduled_workload_to_proto),
        cudagraph_stats: record.cudagraph_stats.map(cudagraph_to_proto),
        spec_decoding_stats: record.spec_decoding_stats.map(spec_decoding_to_proto),
    }
}

fn scheduled_workload_to_proto(workload: ScheduledWorkload) -> pb::ScheduledWorkload {
    pb::ScheduledWorkload {
        sum_prefill_kv_tokens: workload.sum_prefill_kv_tokens,
        var_prefill_length: workload.var_prefill_length,
        sum_decode_kv_tokens: workload.sum_decode_kv_tokens,
        var_decode_kv_tokens: workload.var_decode_kv_tokens,
    }
}

fn queued_workload_to_proto(workload: QueuedWorkload) -> pb::QueuedWorkload {
    pb::QueuedWorkload {
        num_prefill_requests: workload.num_prefill_requests,
        sum_prefill_tokens: workload.sum_prefill_tokens,
        var_prefill_length: workload.var_prefill_length,
        num_decode_requests: workload.num_decode_requests,
        sum_decode_kv_tokens: workload.sum_decode_kv_tokens,
        var_decode_kv_tokens: workload.var_decode_kv_tokens,
    }
}

fn prefix_cache_to_proto(stats: PrefixCacheStats) -> pb::PrefixCacheStats {
    pb::PrefixCacheStats {
        reset: stats.base.reset,
        requests: stats.base.requests,
        queries: stats.base.queries,
        hits: stats.base.hits,
        preempted_requests: stats.preempted_requests,
        preempted_queries: stats.preempted_queries,
        preempted_hits: stats.preempted_hits,
    }
}

fn cudagraph_to_proto(stats: CudagraphStats) -> pb::CudagraphStats {
    let runtime_mode = match stats.runtime_mode {
        CudagraphRuntimeMode::None => pb::CudagraphRuntimeMode::None,
        CudagraphRuntimeMode::Piecewise => pb::CudagraphRuntimeMode::Piecewise,
        CudagraphRuntimeMode::Full => pb::CudagraphRuntimeMode::Full,
        CudagraphRuntimeMode::Other(_) => pb::CudagraphRuntimeMode::Unspecified,
    } as i32;
    pb::CudagraphStats {
        num_unpadded_tokens: stats.num_unpadded_tokens,
        num_paddings: stats.num_paddings,
        runtime_mode,
        is_decode: stats.is_decode,
    }
}

fn spec_decoding_to_proto(stats: SpecDecodingStats) -> pb::SpecDecodingStats {
    pb::SpecDecodingStats {
        num_spec_tokens: stats.num_spec_tokens,
        num_drafts: stats.num_drafts,
        num_draft_tokens: stats.num_draft_tokens,
        num_accepted_tokens: stats.num_accepted_tokens,
        num_accepted_tokens_per_pos: stats.num_accepted_tokens_per_pos,
        num_draft_tokens_per_pos: stats.num_draft_tokens_per_pos,
        num_verified_tokens: stats.num_verified_tokens,
        num_verified_tokens_per_pos: stats.num_verified_tokens_per_pos,
    }
}
