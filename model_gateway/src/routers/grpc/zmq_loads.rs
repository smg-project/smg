use std::{collections::VecDeque, time::Instant};

use engine_zmq_client::protocol::EngineLoad as NativeLoad;
use futures::stream;
use smg_grpc_client::common_proto::{EngineLoad, KvEventBatch};
use smg_worker::connection::engine::LoadRecordStream;
use tokio::sync::watch;
use tonic::Status;

use super::zmq_client::ZmqEngineClient;

struct ZmqLoads {
    client: ZmqEngineClient,
    updates: watch::Receiver<()>,
    ranks: Vec<(i32, u32)>,
    dp_rank_mask: Option<u64>,
    seen: Vec<Option<Instant>>,
    pending: VecDeque<(i32, NativeLoad, Instant)>,
    sample: u64,
}

fn closed() -> Status {
    Status::unavailable("ZMQ engine connection is closed")
}

#[inline]
fn now_std() -> Instant {
    if tokio::runtime::Handle::try_current().is_ok() {
        tokio::time::Instant::now().into_std()
    } else {
        Instant::now()
    }
}

fn age_ms_since(received_at: Instant) -> u32 {
    let elapsed = now_std().saturating_duration_since(received_at);
    u32::try_from(elapsed.as_nanos().div_ceil(1_000_000)).unwrap_or(u32::MAX)
}

pub(super) fn ensure_alive(client: &ZmqEngineClient) -> Result<(), Status> {
    if client.is_alive() {
        Ok(())
    } else {
        Err(closed())
    }
}

impl ZmqLoads {
    async fn next(&mut self) -> Result<KvEventBatch, Status> {
        loop {
            // Mark the version before checking liveness so a concurrent
            // shutdown wakes changed(). Only consume updates for a new scan.
            if self.pending.is_empty() {
                self.updates.borrow_and_update();
            }
            ensure_alive(&self.client)?;
            if let Some((rank, load, received_at)) = self.pending.pop_front() {
                self.sample += 1;
                return Ok(KvEventBatch {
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
                        dp_rank_mask: self.dp_rank_mask,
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
                        age_ms: age_ms_since(received_at),
                        sample: self.sample,
                        load_only: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                });
            }
            for (slot, &(rank, index)) in self.ranks.iter().enumerate() {
                let Some((load, received_at)) = self.client.engine_load_observation(index) else {
                    continue;
                };
                if self.seen[slot] == Some(received_at) {
                    continue;
                }
                self.seen[slot] = Some(received_at);
                self.pending.push_back((rank, load, received_at));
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
) -> Result<LoadRecordStream, Status> {
    ensure_alive(client)?;
    if !client.has_load_heartbeat() {
        return Err(Status::unimplemented(
            "ZMQ engine has no idle load heartbeat",
        ));
    }
    let dp_rank_mask = smg_grpc_client::engine_load::dp_rank_mask_of(
        client
            .load_rank_indices(None)
            .into_iter()
            .map(|(rank, _)| rank),
    );
    let ranks = client.load_rank_indices(dp_rank);
    let updates = client.load_updates();
    let seen = vec![None; ranks.len()];
    let state = ZmqLoads {
        client: client.clone(),
        updates,
        ranks,
        dp_rank_mask,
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

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use engine_zmq_client::{
        codec::encode_msgpack,
        mock_engine::{connect_to_frontend, default_ready_response},
        protocol::{handshake::EngineCoreReadyResponse, tokenspeed::output::BatchTokenIDOutSlim},
        EngineId,
    };
    use futures::StreamExt;
    use smg_worker::worker::RuntimeType;

    use super::*;
    use crate::routers::grpc::zmq_client::EosTokenIds;

    #[tokio::test]
    async fn direct_zmq_load_records_stamp_full_connection_dp_rank_mask_even_when_pinned() {
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let ranks = (0_u32..2).map(|i| {
            connect_to_frontend(
                &hs,
                EngineId::from_engine_index(i),
                EngineCoreReadyResponse {
                    data_parallel_size: 2,
                    data_parallel_rank: i,
                    ..default_ready_response()
                },
            )
        });
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                2,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            ),
            futures::future::join_all(ranks),
        );
        let client = client.expect("connect");
        let mut engines: Vec<_> = engines.into_iter().map(Result::unwrap).collect();
        let msg = BatchTokenIDOutSlim {
            engine_index: 1,
            kv_total_pages: 1,
            ..Default::default()
        };
        engines[1]
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&msg).unwrap())])
            .await
            .unwrap();
        for pin in [None, Some(1)] {
            let mut stream = records(&client, pin).expect("load stream");
            let batch = tokio::time::timeout(Duration::from_secs(5), stream.next())
                .await
                .expect("batch arrives")
                .expect("stream item")
                .expect("ok batch");
            let load = batch.load.expect("EngineLoad");
            assert_eq!(batch.dp_rank, Some(1));
            assert_eq!(load.dp_rank_count, Some(2));
            assert_eq!(load.dp_rank_mask, Some(0b11));
        }
    }

    #[tokio::test(start_paused = true)]
    async fn direct_zmq_load_age_ms_advances_with_paused_tokio_clock() {
        let dir = tempfile::tempdir().unwrap();
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (client, engine) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                1,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::TokenSpeed,
                Duration::from_secs(10),
            ),
            connect_to_frontend(
                &hs,
                EngineId::from_engine_index(0),
                EngineCoreReadyResponse {
                    data_parallel_size: 1,
                    data_parallel_rank: 0,
                    ..default_ready_response()
                },
            ),
        );
        let client = client.expect("connect");
        let mut engine = engine.expect("engine");
        let mut updates = client.load_updates();

        let msg = BatchTokenIDOutSlim {
            engine_index: 0,
            kv_total_pages: 1,
            ..Default::default()
        };
        engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&msg).unwrap())])
            .await
            .unwrap();
        updates.changed().await.expect("first load update");

        let (_, received_at) = client
            .engine_load_observation(0)
            .expect("recorded load observation");
        tokio::time::advance(Duration::from_micros(250_100)).await;
        let expected_age = u32::try_from(
            tokio::time::Instant::now()
                .into_std()
                .saturating_duration_since(received_at)
                .as_nanos()
                .div_ceil(1_000_000),
        )
        .unwrap_or(u32::MAX);
        assert!(expected_age >= 251);

        let mut stream = records(&client, None).expect("load stream");
        let batch = stream
            .next()
            .await
            .expect("first batch")
            .expect("ok first batch");
        assert!(batch.timestamp > 1_000_000_000.0 && batch.timestamp < 10_000_000_000.0);
        let load = batch.load.expect("EngineLoad");
        assert_eq!(load.sample, 1);
        assert_eq!(load.age_ms, expected_age);

        tokio::time::advance(Duration::from_millis(5)).await;
        engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&msg).unwrap())])
            .await
            .unwrap();
        let second = stream
            .next()
            .await
            .expect("second batch")
            .expect("ok second batch");
        assert_eq!(second.load.expect("second EngineLoad").sample, 2);
    }

    #[test]
    fn age_ms_since_works_synchronously_outside_tokio_runtime() {
        std::thread::spawn(|| {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .start_paused(true)
                .build()
                .expect("paused runtime");
            rt.block_on(async {
                tokio::time::advance(Duration::from_secs(10)).await;
            });
        })
        .join()
        .expect("paused thread");

        let past = Instant::now() - Duration::from_micros(1_500);
        let age = age_ms_since(past);
        assert!((2..60_000).contains(&age), "unexpected sync age_ms={age}");
    }
}
