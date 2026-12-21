// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

//! Live per-DP-rank broadcast of `SchedulerStats` ticks for gRPC and
//! in-process Rust subscribers.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwapOption;
use tokio::sync::broadcast;

use crate::error::{Error, Result};
use crate::protocol::stats::SchedulerStats;
use crate::transport::ConnectedEngine;

/// Live frames a subscriber may fall behind by before it skips ahead.
const LIVE_CAPACITY: usize = 1024;

/// One sequenced `SchedulerStats` tick emitted by a data-parallel rank.
#[derive(Debug, Clone, PartialEq)]
pub struct IterationStatsEvent {
    pub data_parallel_rank: u32,
    pub sequence_number: u64,
    /// Wall-clock Unix seconds when the frontend received this stats tick.
    pub ts: f64,
    pub stats: SchedulerStats,
}

struct RankChannel {
    collect_iteration_details: bool,
    next_sequence_number: AtomicU64,
    /// Dropped on dispatcher exit so active subscribers observe closure.
    tx: ArcSwapOption<broadcast::Sender<Arc<IterationStatsEvent>>>,
}

impl RankChannel {
    fn new(collect_iteration_details: bool) -> Self {
        let (tx, _) = broadcast::channel(LIVE_CAPACITY);
        Self {
            collect_iteration_details,
            next_sequence_number: AtomicU64::new(0),
            tx: ArcSwapOption::from(Some(Arc::new(tx))),
        }
    }
}

/// Per-rank bounded broadcast hub owned by [`crate::client::imp::ClientInner`].
pub(crate) struct IterationStatsHub {
    engine_stats_enabled: bool,
    ranks: BTreeMap<u32, RankChannel>,
}

impl IterationStatsHub {
    pub(crate) fn new(engine_stats_enabled: bool, engines: &[ConnectedEngine]) -> Self {
        let ranks = engines
            .iter()
            .map(|engine| {
                let rank = engine
                    .engine_id
                    .engine_index()
                    .unwrap_or(engine.ready_response.data_parallel_rank);
                (
                    rank,
                    RankChannel::new(engine.ready_response.collect_iteration_details),
                )
            })
            .collect();
        Self {
            engine_stats_enabled,
            ranks,
        }
    }

    /// Publish one `SchedulerStats` tick for `rank`.
    ///
    /// Skips cloning and timestamping when no subscriber is attached.
    pub(crate) fn publish(&self, rank: u32, stats: &SchedulerStats) {
        if !self.engine_stats_enabled {
            return;
        }
        let Some(channel) = self.ranks.get(&rank) else {
            return;
        };
        if !channel.collect_iteration_details {
            return;
        }
        let sequence_number = channel.next_sequence_number.fetch_add(1, Ordering::Relaxed);
        let guard = channel.tx.load();
        let Some(tx) = guard.as_deref() else {
            return;
        };
        if tx.receiver_count() == 0 {
            return;
        }
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let _ = tx.send(Arc::new(IterationStatsEvent {
            data_parallel_rank: rank,
            sequence_number,
            ts,
            stats: stats.clone(),
        }));
    }

    /// Subscribe to live iteration stats for `rank`, or all connected ranks
    /// when `rank` is `None`.
    pub(crate) fn subscribe(
        &self,
        rank: Option<u32>,
    ) -> Result<Vec<(u32, broadcast::Receiver<Arc<IterationStatsEvent>>)>> {
        if let Some(rank) = rank {
            let channel = self.ranks.get(&rank).ok_or_else(|| Error::InvalidDataParallelRank {
                rank,
                connected_ranks: self.ranks.keys().copied().collect(),
            })?;
            if !self.engine_stats_enabled || !channel.collect_iteration_details {
                return Err(Error::IterationStatsNotEnabled);
            }
            let guard = channel.tx.load();
            let tx = guard.as_deref().ok_or_else(|| Error::DispatcherClosed {
                message: "iteration stats hub closed".to_string(),
            })?;
            return Ok(vec![(rank, tx.subscribe())]);
        }

        if !self.engine_stats_enabled || !self.ranks.values().any(|ch| ch.collect_iteration_details)
        {
            return Err(Error::IterationStatsNotEnabled);
        }

        let mut receivers = Vec::with_capacity(self.ranks.len());
        for (&rank, channel) in &self.ranks {
            if !channel.collect_iteration_details {
                continue;
            }
            let guard = channel.tx.load();
            let tx = guard.as_deref().ok_or_else(|| Error::DispatcherClosed {
                message: "iteration stats hub closed".to_string(),
            })?;
            receivers.push((rank, tx.subscribe()));
        }
        Ok(receivers)
    }

    /// Drop every rank's sender so active subscribers immediately see closure.
    pub(crate) fn close(&self) {
        for channel in self.ranks.values() {
            channel.tx.store(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use tokio::sync::broadcast::error::RecvError;

    use super::{IterationStatsHub, LIVE_CAPACITY};
    use crate::error::Error;
    use crate::mock_engine::default_ready_response;
    use crate::protocol::handshake::EngineCoreReadyResponse;
    use crate::protocol::stats::SchedulerStats;
    use crate::transport::{ConnectedEngine, EngineId};

    fn engine(rank: u16, collect_iteration_details: bool) -> ConnectedEngine {
        ConnectedEngine {
            engine_id: EngineId::from_engine_index(rank),
            ready_response: EngineCoreReadyResponse {
                data_parallel_rank: u32::from(rank),
                collect_iteration_details,
                ..default_ready_response()
            },
        }
    }

    #[test]
    fn subscribe_validates_rank_and_enablement() {
        let disabled = IterationStatsHub::new(true, &[engine(0, false)]);
        assert!(matches!(
            disabled.subscribe(None),
            Err(Error::IterationStatsNotEnabled)
        ));
        assert!(matches!(
            disabled.subscribe(Some(0)),
            Err(Error::IterationStatsNotEnabled)
        ));
        assert!(matches!(
            disabled.subscribe(Some(9)),
            Err(Error::InvalidDataParallelRank { rank: 9, .. })
        ));

        let no_stats = IterationStatsHub::new(false, &[engine(0, true)]);
        assert!(matches!(
            no_stats.subscribe(None),
            Err(Error::IterationStatsNotEnabled)
        ));
    }

    #[tokio::test]
    async fn publish_sequences_per_rank_and_close_ends_receivers() {
        let hub = IterationStatsHub::new(true, &[engine(0, true), engine(1, true)]);

        // Tick before subscription advances sequence_number without cloning.
        hub.publish(0, &SchedulerStats::default());

        let mut all = hub.subscribe(None).unwrap();
        assert_eq!(all.len(), 2);

        hub.publish(
            0,
            &SchedulerStats {
                num_running_reqs: 4,
                ..Default::default()
            },
        );
        hub.publish(
            1,
            &SchedulerStats {
                num_waiting_reqs: 2,
                ..Default::default()
            },
        );

        let ev0 = all[0].1.recv().await.unwrap();
        assert_eq!(
            (
                ev0.data_parallel_rank,
                ev0.sequence_number,
                ev0.stats.num_running_reqs
            ),
            (0, 1, 4)
        );
        assert!(ev0.ts > 0.0);

        let ev1 = all[1].1.recv().await.unwrap();
        assert_eq!(
            (
                ev1.data_parallel_rank,
                ev1.sequence_number,
                ev1.stats.num_waiting_reqs
            ),
            (1, 0, 2)
        );

        hub.close();
        assert!(matches!(all[0].1.recv().await, Err(RecvError::Closed)));
        assert!(matches!(
            hub.subscribe(Some(0)),
            Err(Error::DispatcherClosed { .. })
        ));
    }

    #[tokio::test]
    async fn slow_subscriber_detects_lag_via_sequence_number_gaps() {
        let hub = IterationStatsHub::new(true, &[engine(0, true)]);
        let mut rx = hub.subscribe(Some(0)).unwrap().pop().unwrap().1;

        for _ in 0..(LIVE_CAPACITY + 5) {
            hub.publish(0, &SchedulerStats::default());
        }

        assert!(matches!(rx.recv().await, Err(RecvError::Lagged(5))));
        let next = rx.recv().await.unwrap();
        assert_eq!(next.sequence_number, 5);
    }
}
