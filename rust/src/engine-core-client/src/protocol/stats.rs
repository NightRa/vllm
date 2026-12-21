// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use serde::{Deserialize, Serialize};
// The parts of `SchedulerStats` that only metrics read are defined next to
// the metric families they feed.
pub use vllm_metrics::{
    BaseCacheStats, CachedTokensBySource, CudagraphStats, DebugPerfStats, Hf3fsStats,
    HiSparseStats, KvCacheEvictionEvent, KvConnectorStats, KvFetchReqsByStage, MooncakeRecord,
    MooncakeStats, MooncakeTransferStats, MultiConnectorStats, NixlStats, OffloadingSample,
    OffloadingStats, PerfStats, PrefixCacheStats, SimpleCpuOffloadData, SimpleCpuOffloadStats,
    SpecDecodingStats, UmbpOperationCounts, UmbpStats,
};

use super::OpaqueValue;

/// Breakdown of a scheduled prefill computation.
///
/// Python models this as a plain `@dataclass`, so it is serialized by msgspec
/// as a map (named fields) rather than in the array-like form used by
/// `EngineCoreOutput` itself.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/d3af8c18317c0dc008d42e4367fbb9045cfb7bf6/vllm/v1/metrics/stats.py#L242-L273>
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrefillStats {
    /// Total number of tokens to be prefilled.
    #[serde(default)]
    pub num_prompt_tokens: u32,
    /// Tokens to be prefilled locally (actual compute work).
    #[serde(default)]
    pub num_computed_tokens: u32,
    /// Tokens to be prefilled without actual compute work.
    #[serde(default)]
    pub num_cached_tokens: u32,
    /// Tokens to be prefilled from local prefix cache.
    #[serde(default)]
    pub num_local_cached_tokens: u32,
    /// Tokens to be prefilled from external KV transfer.
    #[serde(default)]
    pub num_external_cached_tokens: u32,
    /// Prompt tokens newly admitted into the local prefix cache.
    #[serde(default)]
    pub num_cache_creation_tokens: u32,
}

/// KV context lengths of the requests scheduled in one iteration.
///
/// Original Python definition: `vllm/v1/metrics/iteration_workload.py`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ScheduledWorkload {
    #[serde(default)]
    pub sum_prefill_kv_tokens: u64,
    #[serde(default)]
    pub var_prefill_length: f64,
    #[serde(default)]
    pub sum_decode_kv_tokens: u64,
    #[serde(default)]
    pub var_decode_kv_tokens: f64,
}

/// Summary of the requests waiting in the scheduler queues when stats were made.
///
/// Original Python definition: `vllm/v1/metrics/iteration_workload.py`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QueuedWorkload {
    #[serde(default)]
    pub num_prefill_requests: u64,
    #[serde(default)]
    pub sum_prefill_tokens: u64,
    #[serde(default)]
    pub var_prefill_length: f64,
    #[serde(default)]
    pub num_decode_requests: u64,
    #[serde(default)]
    pub sum_decode_kv_tokens: u64,
    #[serde(default)]
    pub var_decode_kv_tokens: f64,
}

/// Scheduler-side details for one engine iteration.
///
/// Original Python definition: `vllm/v1/metrics/stats.py`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SchedulerIterationDetails {
    pub iteration_index: u64,
    pub num_ctx_requests: u64,
    pub num_ctx_tokens: u64,
    pub num_generation_requests: u64,
    pub num_generation_tokens: u64,
    /// GPU time, measured by the output worker; `None` where it does not time.
    #[serde(default)]
    pub elapsed_ms: Option<f64>,
    #[serde(default)]
    pub num_encoder_inputs: u64,
    #[serde(default)]
    pub num_encoder_output_tokens: u64,
    #[serde(default)]
    pub is_dummy: bool,
    /// KV context workload summary; `None` for dummy iterations.
    #[serde(default)]
    pub scheduled_workload: Option<ScheduledWorkload>,
    /// Wall-clock Unix seconds when the iteration was scheduled (or started
    /// for dummy iterations).
    #[serde(default)]
    pub start_ts: Option<f64>,
    /// CUDA graph stats for this exact iteration, when active.
    #[serde(default)]
    pub cudagraph_stats: Option<CudagraphStats>,
    /// Speculative decoding stats for this exact iteration, when active.
    #[serde(default)]
    pub spec_decoding_stats: Option<SpecDecodingStats>,
}

/// Stats associated with the scheduler.
///
/// Original Python definition:
/// <https://github.com/vllm-project/vllm/blob/906a8c15d0beded2cca8b357877266c631340f74/vllm/v1/metrics/stats.py#L170-L196>
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SchedulerStats {
    /// Number of requests in model execution batches.
    pub num_running_reqs: u64,
    /// Number of waiting requests not deferred.
    pub num_waiting_reqs: u64,
    /// Number of waiting requests deferred by transient constraints or a blocked status.
    #[serde(default)]
    pub num_skipped_waiting_reqs: u64,
    /// Requests preempted since the previous stats, counted at preemption time.
    #[serde(default)]
    pub num_preempted_reqs: u64,
    /// Waiting requests with an async KV load, by load stage.
    #[serde(default)]
    pub num_kv_fetch_reqs_by_stage: KvFetchReqsByStage,
    /// Internal DP load-balancing step counter.
    pub step_counter: u64,
    /// Internal DP load-balancing wave number.
    pub current_wave: u64,
    /// KV-cache usage. `1.0` means 100% usage.
    pub kv_cache_usage: f64,
    /// Local prefix cache statistics.
    pub prefix_cache_stats: PrefixCacheStats,
    /// External connector prefix cache statistics, when configured.
    pub connector_prefix_cache_stats: Option<PrefixCacheStats>,
    /// Sampled KV cache eviction events for residency metrics.
    pub kv_cache_eviction_events: Vec<KvCacheEvictionEvent>,
    /// Speculative decoding scheduler stats, when enabled.
    pub spec_decoding_stats: Option<SpecDecodingStats>,
    /// Connector-specific KV transfer stats.
    pub kv_connector_stats: Option<KvConnectorStats>,
    /// Connector-specific encoder cache transfer stats, passed through as the
    /// engine's connector reports them.
    #[serde(default)]
    pub ec_connector_stats: Option<OpaqueValue>,
    /// Iterations to report, with `--enable-iteration-stats` or
    /// `--enable-logging-iteration-details`: timed on the GPU by the output
    /// worker, or untimed from EngineCore.
    #[serde(default)]
    pub iteration_records: Vec<SchedulerIterationDetails>,
    /// Summary of waiting requests when these stats were made.
    #[serde(default)]
    pub queued_workload: Option<QueuedWorkload>,
    /// `Some(true)` when EngineCore stopped stepping, `Some(false)` when it
    /// resumed, `None` on normal steps.
    #[serde(default)]
    pub engine_idle: Option<bool>,
    /// CUDA graph mode and padding of the step's forward, when it ran one.
    pub cudagraph_stats: Option<CudagraphStats>,
    /// Estimated MFU/performance stats, when enabled.
    pub perf_stats: Option<PerfStats>,
}

#[cfg(test)]
mod tests {
    use vllm_metrics::CudagraphRuntimeMode;

    use super::{
        CudagraphStats, KvFetchReqsByStage, QueuedWorkload, ScheduledWorkload,
        SchedulerIterationDetails, SchedulerStats, SpecDecodingStats,
    };

    #[test]
    fn scheduler_stats_kv_fetch_reqs_by_stage_defaults_and_decodes() {
        let mut payload = serde_json::json!({
            "num_running_reqs": 1, "num_waiting_reqs": 2,
            "step_counter": 0, "current_wave": 0, "kv_cache_usage": 0.5,
            "prefix_cache_stats": {
                "reset": false, "requests": 0, "queries": 0, "hits": 0,
                "preempted_requests": 0, "preempted_queries": 0, "preempted_hits": 0
            },
            "kv_cache_eviction_events": []
        });

        // Engines before vllm-project/vllm#58874 omit the field entirely.
        let wire = rmp_serde::to_vec_named(&payload).unwrap();
        let stats: SchedulerStats = rmp_serde::from_slice(&wire).unwrap();
        assert_eq!(
            stats.num_kv_fetch_reqs_by_stage,
            KvFetchReqsByStage::default()
        );

        payload["num_kv_fetch_reqs_by_stage"] =
            serde_json::json!({"waiting_to_start": 3, "in_progress": 1});
        let wire = rmp_serde::to_vec_named(&payload).unwrap();
        let stats: SchedulerStats = rmp_serde::from_slice(&wire).unwrap();
        assert_eq!(stats.num_kv_fetch_reqs_by_stage.counts(), [3, 1, 0]);
    }

    #[test]
    fn scheduler_stats_decodes_iteration_records() {
        let payload = serde_json::json!({
            "num_running_reqs": 1, "num_waiting_reqs": 0,
            "step_counter": 0, "current_wave": 0, "kv_cache_usage": 0.25,
            "prefix_cache_stats": {
                "reset": false, "requests": 0, "queries": 0, "hits": 0,
                "preempted_requests": 0, "preempted_queries": 0, "preempted_hits": 0
            },
            "kv_cache_eviction_events": [],
            "iteration_records": [
                {
                    "iteration_index": 7, "num_ctx_requests": 1, "num_ctx_tokens": 8,
                    "num_generation_requests": 2, "num_generation_tokens": 2,
                    "elapsed_ms": 1.5, "num_encoder_inputs": 1,
                    "num_encoder_output_tokens": 64, "is_dummy": false,
                    "scheduled_workload": {
                        "sum_prefill_kv_tokens": 16, "var_prefill_length": 4.0,
                        "sum_decode_kv_tokens": 32, "var_decode_kv_tokens": 1.5
                    },
                    "start_ts": 1700000000.25,
                    "cudagraph_stats": {
                        "num_unpadded_tokens": 10, "num_padded_tokens": 16,
                        "num_paddings": 6, "runtime_mode": "FULL", "is_decode": true
                    },
                    "spec_decoding_stats": {
                        "num_spec_tokens": 2, "num_drafts": 1, "num_draft_tokens": 2,
                        "num_accepted_tokens": 1, "num_accepted_tokens_per_pos": [1, 0],
                        "num_draft_tokens_per_pos": [1, 1], "num_verified_tokens": 2,
                        "num_verified_tokens_per_pos": [1, 1]
                    }
                },
                {
                    "iteration_index": 8, "num_ctx_requests": 0, "num_ctx_tokens": 0,
                    "num_generation_requests": 0, "num_generation_tokens": 0,
                    "elapsed_ms": null, "num_encoder_inputs": 0,
                    "num_encoder_output_tokens": 0, "is_dummy": true,
                    "scheduled_workload": null, "start_ts": 1700000001.0
                }
            ],
            "queued_workload": {
                "num_prefill_requests": 1, "sum_prefill_tokens": 3,
                "var_prefill_length": 0.0, "num_decode_requests": 2,
                "sum_decode_kv_tokens": 64, "var_decode_kv_tokens": 2.25
            },
            "engine_idle": false
        });

        let wire = rmp_serde::to_vec_named(&payload).unwrap();
        let stats: SchedulerStats = rmp_serde::from_slice(&wire).unwrap();
        assert_eq!(stats.engine_idle, Some(false));
        assert_eq!(
            stats.queued_workload,
            Some(QueuedWorkload {
                num_prefill_requests: 1,
                sum_prefill_tokens: 3,
                var_prefill_length: 0.0,
                num_decode_requests: 2,
                sum_decode_kv_tokens: 64,
                var_decode_kv_tokens: 2.25,
            })
        );
        assert_eq!(
            stats.iteration_records,
            [
                SchedulerIterationDetails {
                    iteration_index: 7,
                    num_ctx_requests: 1,
                    num_ctx_tokens: 8,
                    num_generation_requests: 2,
                    num_generation_tokens: 2,
                    elapsed_ms: Some(1.5),
                    num_encoder_inputs: 1,
                    num_encoder_output_tokens: 64,
                    is_dummy: false,
                    scheduled_workload: Some(ScheduledWorkload {
                        sum_prefill_kv_tokens: 16,
                        var_prefill_length: 4.0,
                        sum_decode_kv_tokens: 32,
                        var_decode_kv_tokens: 1.5,
                    }),
                    start_ts: Some(1700000000.25),
                    cudagraph_stats: Some(CudagraphStats {
                        num_unpadded_tokens: 10,
                        num_paddings: 6,
                        runtime_mode: CudagraphRuntimeMode::Full,
                        is_decode: true,
                    }),
                    spec_decoding_stats: Some(SpecDecodingStats {
                        num_spec_tokens: 2,
                        num_drafts: 1,
                        num_draft_tokens: 2,
                        num_accepted_tokens: 1,
                        num_accepted_tokens_per_pos: vec![1, 0],
                        num_draft_tokens_per_pos: vec![1, 1],
                        num_verified_tokens: 2,
                        num_verified_tokens_per_pos: vec![1, 1],
                    }),
                },
                SchedulerIterationDetails {
                    iteration_index: 8,
                    is_dummy: true,
                    start_ts: Some(1700000001.0),
                    ..Default::default()
                },
            ]
        );
    }
}
