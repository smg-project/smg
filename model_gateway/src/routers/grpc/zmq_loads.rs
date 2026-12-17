//! Load records from direct-ZMQ reports, retaining their receipt times.

use std::collections::VecDeque;

use engine_zmq_client::protocol::EngineLoad as NativeLoad;
use futures::stream;
use smg_grpc_client::common_proto::{EngineLoad, KvEventBatch};
use smg_worker::connection::engine::{LoadObservation, LoadObservationStream};
use tokio::sync::watch;
use tonic::Status;

use super::zmq_client::ZmqEngineClient;

struct ZmqLoads {
    client: ZmqEngineClient,
    updates: watch::Receiver<()>,
    ranks: Vec<(i32, u32)>,
    seen: Vec<Option<LoadObservation>>,
    pending: VecDeque<(i32, NativeLoad, LoadObservation)>,
    sample: u64,
}

fn closed() -> Status {
    Status::unavailable("ZMQ engine connection is closed")
}

pub(super) fn ensure_alive(client: &ZmqEngineClient) -> Result<(), Status> {
    if client.is_alive() {
        Ok(())
    } else {
        Err(closed())
    }
}

impl ZmqLoads {
    async fn next(&mut self) -> Result<(KvEventBatch, Option<LoadObservation>), Status> {
        loop {
            // Mark the version before checking liveness so a concurrent
            // shutdown wakes changed(). Only consume updates for a new scan.
            if self.pending.is_empty() {
                self.updates.borrow_and_update();
            }
            ensure_alive(&self.client)?;
            if let Some((rank, load, observation)) = self.pending.pop_front() {
                let received_at = observation.sampled_at;
                self.sample += 1;
                let batch = KvEventBatch {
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
                        engine_silence_ms: self
                            .client
                            .output_silence()
                            .map(|d| u32::try_from(d.as_millis()).unwrap_or(u32::MAX)),
                        engine_reports_steps: Some(self.client.reports_steps()),
                        prefill_pending_tokens: Some(
                            u32::try_from(self.client.prefill_pending_tokens()).unwrap_or(u32::MAX),
                        ),
                        // Include time in the queue and round up to avoid dating the sample too late.
                        age_ms: u32::try_from(received_at.elapsed().as_nanos().div_ceil(1_000_000))
                            .unwrap_or(u32::MAX),
                        sample: self.sample,
                        load_only: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                return Ok((batch, Some(observation)));
            }
            for (slot, &(rank, index)) in self.ranks.iter().enumerate() {
                let Some((load, sampled_at, revision)) = self.client.engine_load_revision(index)
                else {
                    continue;
                };
                let observation = LoadObservation {
                    sampled_at,
                    revision,
                };
                if self.seen[slot] == Some(observation) {
                    continue;
                }
                self.seen[slot] = Some(observation);
                self.pending.push_back((rank, load, observation));
            }
            if self.pending.is_empty() {
                self.updates.changed().await.map_err(|_| closed())?;
            }
        }
    }
}

pub(super) fn records(
    client: &ZmqEngineClient,
    dp_rank: Option<usize>,
) -> Result<LoadObservationStream, Status> {
    ensure_alive(client)?;
    if !client.has_load_heartbeat() {
        return Err(Status::unimplemented(
            "ZMQ engine has no idle load heartbeat",
        ));
    }
    let ranks = client.load_rank_indices(dp_rank);
    let updates = client.load_updates();
    let seen = vec![None; ranks.len()];
    let state = ZmqLoads {
        client: client.clone(),
        updates,
        ranks,
        seen,
        pending: VecDeque::new(),
        sample: 0,
    };
    Ok(Box::pin(stream::try_unfold(
        state,
        |mut state| async move {
            let batch = state.next().await?;
            Ok(Some((batch, state)))
        },
    )))
}
