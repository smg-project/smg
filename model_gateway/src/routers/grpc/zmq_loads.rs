//! Load records from direct-ZMQ reports, retaining their receipt times.

use std::{collections::VecDeque, time::Instant};

use futures::stream;
use smg_grpc_client::common_proto::{EngineLoad, KvEventBatch};
use smg_worker::connection::engine::LoadRecordStream;
use tokio::sync::watch;

use super::zmq_client::ZmqEngineClient;

struct ZmqLoads {
    client: ZmqEngineClient,
    updates: watch::Receiver<()>,
    ranks: Vec<(i32, u32)>,
    seen: Vec<Option<Instant>>,
    pending: VecDeque<KvEventBatch>,
    sample: u64,
}

impl ZmqLoads {
    async fn next(&mut self) -> Option<KvEventBatch> {
        loop {
            if let Some(batch) = self.pending.pop_front() {
                return Some(batch);
            }
            if !self.client.is_alive() {
                return None;
            }
            self.updates.borrow_and_update();
            for (slot, &(rank, index)) in self.ranks.iter().enumerate() {
                let Some((load, received_at)) = self.client.engine_load_observation(index) else {
                    continue;
                };
                if self.seen[slot] == Some(received_at) {
                    continue;
                }
                self.seen[slot] = Some(received_at);
                self.sample += 1;
                self.pending.push_back(KvEventBatch {
                    sequence_number: 0,
                    timestamp: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
                    dp_rank: Some(rank),
                    load: Some(EngineLoad {
                        running_requests: u32::try_from(load.num_running).unwrap_or(u32::MAX),
                        waiting_requests: u32::try_from(load.num_waiting).unwrap_or(u32::MAX),
                        waiting_uncached_tokens: load
                            .num_waiting_uncached_tokens
                            .map(|tokens| u32::try_from(tokens).unwrap_or(u32::MAX)),
                        token_usage: load.kv_cache_usage,
                        active_token_usage: load.active_kv_usage,
                        dp_rank_count: u32::try_from(self.client.engine_count()).ok(),
                        num_resident_tokens: load.num_resident_tokens,
                        estimated_running_prefill_tokens: load.estimated_running_prefill_tokens,
                        estimated_prefill_token_rate: load.estimated_prefill_token_rate,
                        age_ms: u32::try_from(received_at.elapsed().as_millis())
                            .unwrap_or(u32::MAX),
                        engine_silence_ms: self
                            .client
                            .output_silence()
                            .map(|d| u32::try_from(d.as_millis()).unwrap_or(u32::MAX)),
                        engine_reports_steps: Some(self.client.reports_steps()),
                        prefill_pending_tokens: Some(
                            u32::try_from(self.client.prefill_pending_tokens()).unwrap_or(u32::MAX),
                        ),
                        sample: self.sample,
                        load_only: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                });
            }
            if !self.pending.is_empty() {
                continue;
            }
            if self.updates.changed().await.is_err() {
                return None;
            }
        }
    }
}

pub(super) fn records(client: ZmqEngineClient, dp_rank: Option<usize>) -> LoadRecordStream {
    let ranks = client.load_rank_indices(dp_rank);
    let updates = client.load_updates();
    let seen = vec![None; ranks.len()];
    let state = ZmqLoads {
        client,
        updates,
        ranks,
        seen,
        pending: VecDeque::new(),
        sample: 0,
    };
    Box::pin(stream::unfold(state, |mut state| async move {
        state.next().await.map(|batch| (Ok(batch), state))
    }))
}
