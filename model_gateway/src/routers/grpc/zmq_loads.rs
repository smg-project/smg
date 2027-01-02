use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use engine_zmq_client::{protocol::EngineLoad as NativeLoad, LoadSignal};
use futures::stream;
use smg_grpc_client::common_proto::{EngineLoad, KvEventBatch, NamedValue};
use smg_worker::{connection::engine::LoadRecordStream, worker::KV_TOKENS_USED};
use tokio::{sync::watch, time::Instant as TInstant};
use tonic::Status;

use super::zmq_client::{ZmqDialect, ZmqEngineClient};
use crate::middleware::request_start::clock_now;

const HEARTBEAT: [Duration; 2] = [Duration::from_secs(1), Duration::from_secs(5)];
type Stamp = (
    [i32; 2],
    [bool; 4],
    [Option<u64>; 2],
    [f64; 2],
    Option<Instant>,
);
type Meta = (
    u32,
    [Option<i32>; 2],
    Option<u32>,
    [bool; 2],
    Duration,
    TInstant,
);
fn stamp_changed(a: Stamp, b: Stamp) -> bool {
    let near = |x: f64, y: f64| (!x.is_finite() && !y.is_finite()) || (x - y).abs() <= 0.005;
    (a.0, a.1, a.2, a.4) != (b.0, b.1, b.2, b.4) || !near(a.3[0], b.3[0]) || !near(a.3[1], b.3[1])
}

struct VllmHeartbeat {
    signal: LoadSignal,
    closed: watch::Receiver<bool>,
    clocks: Vec<(Option<Stamp>, Option<TInstant>, u32, u64)>,
    last_read: Option<(TInstant, u64)>,
    wake_at: Option<TInstant>,
}

struct ZmqLoads {
    client: ZmqEngineClient,
    updates: watch::Receiver<()>,
    ranks: Vec<(i32, u32)>,
    dp_rank_mask: Option<u64>,
    seen: Vec<Option<Instant>>,
    pending: VecDeque<(i32, NativeLoad, Option<Meta>, Instant)>,
    heartbeat: Option<VllmHeartbeat>,
    sample: u64,
}

fn closed() -> Status {
    Status::unavailable("ZMQ engine connection is closed")
}

fn age_ms_dur(d: Duration) -> u32 {
    u32::try_from(d.as_nanos().div_ceil(1_000_000)).unwrap_or(u32::MAX)
}

fn age_ms_since(received_at: Instant, now: Instant) -> u32 {
    age_ms_dur(now.saturating_duration_since(received_at))
}

pub(super) fn ensure_alive(client: &ZmqEngineClient) -> Result<(), Status> {
    if client.is_alive() {
        Ok(())
    } else {
        Err(closed())
    }
}

impl ZmqLoads {
    async fn scan_vllm(&mut self) -> Result<(), Status> {
        let Some(hb) = self.heartbeat.as_mut() else {
            return Ok(());
        };
        if let Some((read_at, seen)) = hb.last_read {
            let earliest = read_at + Duration::from_millis(20);
            let wait = async {
                tokio::time::sleep_until(earliest).await;
                tokio::select! {
                    () = hb.signal.changed(seen) => {}
                    () = tokio::time::sleep_until(hb.wake_at.unwrap_or(earliest)), if hb.wake_at.is_some() => {}
                }
            };
            tokio::select! {
                biased;
                _ = hb.closed.wait_for(|&dead| dead) => return Err(closed()),
                () = wait => {}
            }
        }
        let seen = hb.signal.version();
        ensure_alive(&self.client)?;
        let (c, now) = (&self.client, TInstant::now());
        hb.last_read = Some((now, seen));
        let (s, p) = (c.output_silence(), c.prefill_pending_tokens());
        let (sil, pp) = (s.map(|d| d.as_secs()), (c.engine_count() == 1).then_some(p));
        let sil_at = s.map(|d| now + Duration::from_millis(1_000 - u64::from(d.subsec_millis())));
        let mut wake_at = None::<TInstant>;
        let step = |n: u32| HEARTBEAT[usize::from(n >= 2)];
        for (slot, &(rank, index)) in self.ranks.iter().enumerate() {
            let sample = c.rank_load_sample_by_rank(index);
            let (last, sent_at, idle, seen_gen) = &mut hb.clocks[slot];
            if sample.is_none() && last.is_none() && s.is_none() && p == 0 {
                continue;
            }
            let (ph, kf, kv_at, age, at) = match &sample {
                Some(x) => (false, x.kv_fresh, x.kv_measured_at, x.age, x.measured_at),
                None => (true, false, None, Duration::ZERO, now),
            };
            let snap = sample.map_or_else(|| c.vllm_placeholder(index), |x| x.snapshot);
            let (r, w, a) = (
                snap.num_running_reqs,
                snap.num_waiting_reqs,
                snap.active_token_usage,
            );
            let u = if snap.kv_unmeasured {
                f64::NAN
            } else {
                snap.token_usage
            };
            let f = [ph, a.is_some(), c.reports_steps(), kf];
            let k = (!kf).then_some(kv_at).flatten();
            let stamp = ([r, w], f, [sil, pp], [u, a.unwrap_or(u)], k);
            let changed = last.is_none_or(|prev| stamp_changed(stamp, prev));
            if changed || sent_at.is_none_or(|t| now.saturating_duration_since(t) >= step(*idle)) {
                *idle = if changed { 0 } else { idle.saturating_add(1) };
                (*last, *sent_at) = (Some(stamp), Some(now));
                let g = c.rank_output_generation(index);
                let replayed = std::mem::replace(seen_gen, g) == g;
                let cap = (snap.max_total_num_tokens > 0).then_some(snap.max_total_num_tokens);
                let used = cap.filter(|_| !ph).map(|_| snap.num_used_tokens);
                let at_std = at.into_std();
                let b = at_std.checked_sub(age).unwrap_or(at_std);
                let ua = used.filter(|_| !kf).and(kv_at).map(|m| age_ms_since(m, b));
                let win = snap.max_running_requests.max(0) as u32;
                let meta = (win, [cap, used], ua, [ph, replayed], age, at);
                let mut l = NativeLoad::default();
                (l.num_running, l.num_waiting) = (r.max(0) as u64, w.max(0) as u64);
                (l.kv_cache_usage, l.active_kv_usage) = (u, a);
                self.pending.push_back((rank, l, Some(meta), clock_now()));
            }
            for at in sent_at.map(|t| t + step(*idle)).into_iter().chain(sil_at) {
                wake_at = Some(wake_at.map_or(at, |p| p.min(at)));
            }
        }
        hb.wake_at = wake_at;
        Ok(())
    }
    async fn next(&mut self) -> Result<KvEventBatch, Status> {
        loop {
            // Mark the version before checking liveness so a concurrent
            // shutdown wakes changed(). Only consume updates for a new scan.
            if self.pending.is_empty() && self.heartbeat.is_none() {
                self.updates.borrow_and_update();
            }
            ensure_alive(&self.client)?;
            if let Some((rank, load, meta, received_at)) = self.pending.pop_front() {
                let (win, [cap, used], ua, [ph, replayed], age_ms) = match meta {
                    Some((w, t, ua, f, age, at)) => (w, t, ua, f, age_ms_dur(age + at.elapsed())),
                    None => (
                        0,
                        [None; 2],
                        None,
                        [false; 2],
                        age_ms_since(received_at, clock_now()),
                    ),
                };
                let nv = |(n, ms)| NamedValue {
                    name: KV_TOKENS_USED.into(),
                    unit: "tokens".into(),
                    value: f64::from(n),
                    age_ms: Some(ms),
                };
                let values: Vec<_> = used.zip(ua).map(nv).into_iter().collect();
                let n = u32::try_from(self.client.engine_count()).ok();
                let dp_rank_count = if ph { Some(0) } else { n };
                self.sample += 1;
                return Ok(KvEventBatch {
                    sequence_number: 0,
                    timestamp: chrono::Utc::now().timestamp_millis() as f64 / 1000.0,
                    dp_rank: Some(rank),
                    replayed,
                    load: Some(EngineLoad {
                        running_requests: u32::try_from(load.num_running).unwrap_or(u32::MAX),
                        waiting_requests: u32::try_from(load.num_waiting).unwrap_or(u32::MAX),
                        waiting_uncached_tokens: load
                            .num_waiting_uncached_tokens
                            .map(|tokens| u32::try_from(tokens).unwrap_or(u32::MAX)),
                        token_usage: load.kv_cache_usage,
                        active_token_usage: load.active_kv_usage,
                        max_running_requests: win,
                        num_used_tokens: used,
                        max_total_num_tokens: cap,
                        values,
                        dp_rank_count,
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
                        age_ms,
                        sample: self.sample,
                        load_only: true,
                        ..Default::default()
                    }),
                    ..Default::default()
                });
            }
            if self.heartbeat.is_some() {
                self.scan_vllm().await?;
                continue;
            }
            for (slot, &(rank, index)) in self.ranks.iter().enumerate() {
                let Some((load, received_at)) = self.client.engine_load_observation(index) else {
                    continue;
                };
                if self.seen[slot] == Some(received_at) {
                    continue;
                }
                self.seen[slot] = Some(received_at);
                self.pending.push_back((rank, load, None, received_at));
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
    if !client.has_load_heartbeat() && client.dialect() != ZmqDialect::Vllm {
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
    let slot = |&(_, i)| (None, None, 0, client.rank_output_generation(i));
    let heartbeat = (!client.has_load_heartbeat()).then(|| VllmHeartbeat {
        signal: client.load_signal(),
        closed: client.closed(),
        clocks: ranks.iter().map(slot).collect(),
        last_read: None,
        wake_at: None,
    });
    let state = ZmqLoads {
        client: client.clone(),
        updates,
        ranks,
        dp_rank_mask,
        seen,
        pending: VecDeque::new(),
        heartbeat,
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

    async fn connect_vllm_ranks(
        dir: &std::path::Path,
        ready: Vec<EngineCoreReadyResponse>,
    ) -> (
        ZmqEngineClient,
        Vec<engine_zmq_client::mock_engine::MockEngine>,
    ) {
        let ep = |name: &str| format!("ipc://{}", dir.join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let count = ready.len();
        let ranks = ready.into_iter().enumerate().map(|(i, ready)| {
            connect_to_frontend(&hs, EngineId::from_engine_index(i as u32), ready)
        });
        let (client, engines) = tokio::join!(
            ZmqEngineClient::connect(
                &hs,
                &inp,
                &out,
                count,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::Vllm,
                Duration::from_secs(10),
            ),
            futures::future::join_all(ranks),
        );
        (
            client.expect("vllm connect"),
            engines.into_iter().map(Result::unwrap).collect(),
        )
    }

    async fn send_vllm_stats(
        engine: &mut engine_zmq_client::mock_engine::MockEngine,
        engine_index: u32,
        running: u64,
        waiting: u64,
        usage: f64,
    ) {
        use engine_zmq_client::protocol::vllm::{
            output::{EngineCoreOutputs, RequestBatchOutputs},
            stats::SchedulerStats,
        };

        let batch = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index,
            scheduler_stats: Some(SchedulerStats {
                num_running_reqs: running,
                num_waiting_reqs: waiting,
                kv_cache_usage: usage,
                ..Default::default()
            }),
            ..Default::default()
        });
        engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&batch).unwrap())])
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn direct_zmq_vllm_load_stream_pushes_capacity_unread_tokens_and_activates_auto_bound() {
        use std::sync::Arc;

        use engine_zmq_client::{
            protocol::vllm::output::{EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs},
            ENGINE_CORE_DEAD_SENTINEL,
        };
        use openai_protocol::{
            model_card::ModelCard,
            worker::{ConnectionMode, LoadReportSource, WorkerStatus, WorkerType},
        };
        use smg_grpc_client::vllm_proto::{self as vllm, generate_request::Input};
        use smg_worker::{
            identity::basic::Worker,
            load::monitor::WorkerMonitor,
            registry::WorkerRegistry,
            test_support::{no_health_check, LoadReaders},
        };
        use tonic::Code;

        use crate::{
            middleware::{concurrency::AutoAdmissionBound, TokenBucket},
            routers::grpc::backend_client::BasicWorkerBuilder,
        };

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connect_vllm_ranks(
            dir.path(),
            vec![EngineCoreReadyResponse {
                max_num_seqs: 128,
                kv_cache_size_tokens: Some(100_000),
                ..default_ready_response()
            }],
        )
        .await;
        let mut stream = records(&client, None).expect("vLLM direct-ZMQ load stream");
        assert!(futures::poll!(stream.next()).is_pending());

        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = {
            let built = BasicWorkerBuilder::new("ipc:///tmp/vllm-zmq-o5.sock")
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::Vllm)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("test-model"))
                .health_config(no_health_check())
                .build();
            built.set_status(WorkerStatus::Ready);
            Arc::new(built)
        };
        registry.register(Arc::clone(&worker)).expect("register");
        let bucket = Arc::new(TokenBucket::new(4096, 0));
        let bound = AutoAdmissionBound::new(Arc::clone(&bucket), 4096);
        bound.watch_workers(Arc::clone(&registry));
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        assert_eq!(bucket.available_tokens(), 4096.0);

        send_vllm_stats(&mut engines[0], 0, 0, 0, 0.0).await;
        let first = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("first batch")
            .expect("stream item")
            .expect("ok batch");
        let load = first.load.expect("EngineLoad");
        assert_eq!(first.dp_rank, Some(0));
        assert_eq!(load.dp_rank_count, Some(1));
        assert_eq!(load.dp_rank_mask, Some(0b1));
        assert_eq!(load.max_running_requests, 128);
        assert_eq!(load.max_total_num_tokens, Some(100_000));
        assert_eq!(load.num_used_tokens, Some(0));
        assert_eq!(load.prefill_pending_tokens, Some(0));
        assert!(
            load.age_ms <= 5_000,
            "unexpected idle age_ms={}",
            load.age_ms
        );

        monitor.apply_pushed_load(&worker, 0, &load, Instant::now());
        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        let published = snap.get(worker.url()).expect("published load");
        assert_eq!(published.source, LoadReportSource::Events);
        assert!(snap.has_unread_for_model("test-model"));
        assert_eq!(snap.unread_for(worker.as_ref()), Some((0, 0)));
        assert_eq!(worker.max_running_requests(), Some(128));
        tokio::time::timeout(Duration::from_secs(5), async {
            while (bucket.available_tokens() - 115.0).abs() > f64::EPSILON {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("auto-bound tightened to floor(128 * 0.9) = 115");

        let req = vllm::GenerateRequest {
            request_id: "o5-unread".to_string(),
            input: Some(Input::Tokenized(vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1; 4_096],
            })),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let _gen = client.generate_vllm(req).await.expect("submit vllm");
        let _inbound = engines[0].recv_request().await.expect("engine recv");

        let pending_batch = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("prefill pending push")
            .expect("stream item")
            .expect("ok batch");
        let pending_load = pending_batch.load.expect("EngineLoad");
        assert_eq!(pending_load.prefill_pending_tokens, Some(4_096));
        monitor.apply_pushed_load(&worker, 0, &pending_load, Instant::now());
        monitor.flush_pushed_for_test();
        assert_eq!(
            monitor.load_snapshot().unread_for(worker.as_ref()),
            Some((4_096, 0))
        );

        let tok = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "o5-unread".into(),
                new_token_ids: vec![42],
                ..Default::default()
            }],
            ..Default::default()
        });
        engines[0]
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&tok).unwrap())])
            .await
            .unwrap();
        let cleared = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("prefill cleared push")
            .expect("stream item")
            .expect("ok batch");
        assert_eq!(cleared.load.expect("load").prefill_pending_tokens, Some(0));

        engines[0]
            .send_output(vec![bytes::Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
            .unwrap();
        let err = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("disconnect wakes stream")
            .expect("stream item")
            .unwrap_err();
        assert_eq!(err.code(), Code::Unavailable);
        assert_eq!(
            records(&client, None).err().unwrap().code(),
            Code::Unavailable
        );
    }

    #[tokio::test]
    async fn direct_zmq_vllm_idle_heartbeat_backs_off_from_1s_to_5s_and_resets_on_change() {
        use std::task::Poll;

        use engine_zmq_client::ENGINE_CORE_DEAD_SENTINEL;
        use tonic::Code;

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connect_vllm_ranks(
            dir.path(),
            vec![EngineCoreReadyResponse {
                max_num_seqs: 64,
                kv_cache_size_tokens: Some(100_000),
                ..default_ready_response()
            }],
        )
        .await;
        let mut stream = records(&client, None).expect("vLLM load stream");
        send_vllm_stats(&mut engines[0], 0, 0, 0, 0.0).await;
        let first = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("initial batch")
            .expect("item")
            .expect("ok");
        assert!(!first.replayed);
        assert_eq!(first.load.as_ref().unwrap().sample, 1);

        tokio::time::pause();
        {
            let mut next = std::pin::pin!(stream.next());
            let hb1 = match futures::poll!(next.as_mut()) {
                Poll::Ready(item) => item,
                Poll::Pending => {
                    tokio::time::advance(Duration::from_millis(1_002)).await;
                    match futures::poll!(next.as_mut()) {
                        Poll::Ready(item) => item,
                        Poll::Pending => panic!("hb1 did not fire within 1s"),
                    }
                }
            }
            .expect("hb1")
            .expect("ok");
            assert!(hb1.replayed);
            assert_eq!(hb1.load.as_ref().unwrap().sample, 2);
            assert_eq!(hb1.load.as_ref().unwrap().age_ms, 0);
        }
        {
            let mut next = std::pin::pin!(stream.next());
            assert!(futures::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(999)).await;
            assert!(futures::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(2)).await;
            let Poll::Ready(Some(Ok(hb2))) = futures::poll!(next.as_mut()) else {
                panic!("hb2 must fire at 1s");
            };
            assert!(hb2.replayed);
            assert_eq!(hb2.load.as_ref().unwrap().sample, 3);
            assert_eq!(hb2.load.as_ref().unwrap().age_ms, 0);
        }
        {
            let mut next = std::pin::pin!(stream.next());
            assert!(futures::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(4_999)).await;
            assert!(
                futures::poll!(next.as_mut()).is_pending(),
                "third idle heartbeat must back off to 5s"
            );
            tokio::time::advance(Duration::from_millis(2)).await;
            let Poll::Ready(Some(Ok(hb3))) = futures::poll!(next.as_mut()) else {
                panic!("hb3 must fire at 5s");
            };
            assert!(hb3.replayed);
            assert_eq!(hb3.load.as_ref().unwrap().sample, 4);
            assert_eq!(hb3.load.as_ref().unwrap().age_ms, 0);
        }

        tokio::time::resume();
        send_vllm_stats(&mut engines[0], 0, 3, 1, 0.5).await;
        let changed = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("changed batch arrives immediately")
            .expect("item")
            .expect("ok");
        assert!(!changed.replayed);
        let load = changed.load.expect("EngineLoad");
        assert_eq!(load.running_requests, 3);
        assert_eq!(load.waiting_requests, 1);
        assert_eq!(load.num_used_tokens, Some(50_000));

        tokio::time::pause();
        {
            let mut next = std::pin::pin!(stream.next());
            let reset_hb = match futures::poll!(next.as_mut()) {
                Poll::Ready(item) => item,
                Poll::Pending => {
                    tokio::time::advance(Duration::from_millis(1_002)).await;
                    match futures::poll!(next.as_mut()) {
                        Poll::Ready(item) => item,
                        Poll::Pending => panic!("backoff did not reset to 1s after change"),
                    }
                }
            }
            .expect("backoff reset to 1s")
            .expect("ok");
            assert!(reset_hb.replayed);
            assert_eq!(reset_hb.load.as_ref().unwrap().running_requests, 3);
        }

        tokio::time::resume();
        engines[0]
            .send_output(vec![bytes::Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
            .unwrap();
        let err = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("dead sentinel wakes stream")
            .expect("item")
            .unwrap_err();
        assert_eq!(err.code(), Code::Unavailable);
    }

    #[tokio::test]
    async fn direct_zmq_sglang_load_stream_stays_unimplemented_and_shared_vllm_dp_ranks_both_wake()
    {
        use engine_zmq_client::{mock_engine::sglang_ready_response, ENGINE_CORE_DEAD_SENTINEL};
        use tonic::Code;

        let sg_dir = tempfile::tempdir().unwrap();
        let sg_ep = |name: &str| format!("ipc://{}", sg_dir.path().join(name).display());
        let (sg_hs, sg_in, sg_out) = (sg_ep("hs.sock"), sg_ep("in.sock"), sg_ep("out.sock"));
        let (sg_client, sg_engine) = tokio::join!(
            ZmqEngineClient::connect(
                &sg_hs,
                &sg_in,
                &sg_out,
                1,
                "test-model".into(),
                EosTokenIds::default(),
                RuntimeType::Sglang,
                Duration::from_secs(10),
            ),
            connect_to_frontend(
                &sg_hs,
                EngineId::from_engine_index(0),
                sglang_ready_response()
            ),
        );
        let sg_client = sg_client.expect("sglang connect");
        let _sg_engine = sg_engine.expect("sglang mock");
        assert_eq!(
            records(&sg_client, None).err().unwrap().code(),
            Code::Unimplemented
        );

        let dp_dir = tempfile::tempdir().unwrap();
        let (dp_client, mut dp_engines) = connect_vllm_ranks(
            dp_dir.path(),
            vec![
                EngineCoreReadyResponse {
                    data_parallel_size: 2,
                    data_parallel_rank: 0,
                    max_num_seqs: 64,
                    kv_cache_size_tokens: Some(80_000),
                    ..default_ready_response()
                },
                EngineCoreReadyResponse {
                    data_parallel_size: 2,
                    data_parallel_rank: 1,
                    max_num_seqs: 96,
                    kv_cache_size_tokens: None,
                    ..default_ready_response()
                },
            ],
        )
        .await;
        let mut s0 = records(&dp_client, Some(0)).expect("rank 0 stream");
        let mut s1 = records(&dp_client, Some(1)).expect("rank 1 stream");
        send_vllm_stats(&mut dp_engines[0], 0, 2, 0, 0.25).await;
        send_vllm_stats(&mut dp_engines[1], 1, 5, 1, 0.5).await;
        let (b0, b1) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(s0.next(), s1.next())
        })
        .await
        .expect("both pinned rank streams wake on shared LoadSignal");
        let b0 = b0.expect("item 0").expect("ok 0");
        let b1 = b1.expect("item 1").expect("ok 1");
        let l0 = b0.load.expect("load 0");
        let l1 = b1.load.expect("load 1");
        assert_eq!(
            (
                b0.dp_rank,
                l0.dp_rank_count,
                l0.dp_rank_mask,
                l0.max_running_requests,
                l0.max_total_num_tokens,
                l0.num_used_tokens,
            ),
            (Some(0), Some(2), Some(0b11), 64, Some(80_000), Some(20_000))
        );
        assert_eq!(
            (
                b1.dp_rank,
                l1.dp_rank_count,
                l1.dp_rank_mask,
                l1.max_running_requests,
                l1.max_total_num_tokens,
                l1.num_used_tokens,
            ),
            (Some(1), Some(2), Some(0b11), 96, None, None)
        );

        dp_engines[0]
            .send_output(vec![bytes::Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
            .unwrap();
        let (e0, e1) = tokio::time::timeout(Duration::from_secs(10), async {
            tokio::join!(s0.next(), s1.next())
        })
        .await
        .expect("both streams wake on disconnect");
        assert_eq!(e0.expect("e0").unwrap_err().code(), Code::Unavailable);
        assert_eq!(e1.expect("e1").unwrap_err().code(), Code::Unavailable);
    }

    #[tokio::test]
    async fn direct_zmq_vllm_throttles_unchanged_steps_paces_min_gap_and_gates_multi_rank_pp() {
        use std::task::Poll;

        use smg_grpc_client::vllm_proto::{self as vllm, generate_request::Input};

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connect_vllm_ranks(
            dir.path(),
            vec![EngineCoreReadyResponse {
                max_num_seqs: 64,
                kv_cache_size_tokens: Some(100_000),
                ..default_ready_response()
            }],
        )
        .await;
        let mut updates = client.load_updates();
        let mut stream = records(&client, None).expect("vLLM load stream");
        send_vllm_stats(&mut engines[0], 0, 4, 0, 0.500).await;
        let first = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("first batch")
            .expect("item")
            .expect("ok");
        assert_eq!(first.load.as_ref().unwrap().running_requests, 4);

        for usage in [0.501, 0.502, 0.503, 0.504, 0.502] {
            send_vllm_stats(&mut engines[0], 0, 4, 0, usage).await;
            tokio::time::timeout(Duration::from_secs(5), async {
                while client
                    .engine_load(0)
                    .is_none_or(|l| (l.kv_cache_usage - usage).abs() > 1e-9)
                {
                    updates.changed().await.unwrap();
                }
            })
            .await
            .expect("deadband batch recorded");
        }
        tokio::time::pause();
        {
            let mut next = std::pin::pin!(stream.next());
            assert!(futures::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(50)).await;
            assert!(
                futures::poll!(next.as_mut()).is_pending(),
                "unchanged steps within 0.005 usage deadband must not emit"
            );
        }

        tokio::time::resume();
        send_vllm_stats(&mut engines[0], 0, 5, 0, 0.60).await;
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.engine_load(0).is_none_or(|l| l.num_running != 5) {
                updates.changed().await.unwrap();
            }
        })
        .await
        .expect("b5 recorded");
        tokio::time::pause();
        {
            let mut next = std::pin::pin!(stream.next());
            let b5 = match futures::poll!(next.as_mut()) {
                Poll::Ready(item) => item,
                Poll::Pending => {
                    tokio::time::advance(Duration::from_millis(25)).await;
                    match futures::poll!(next.as_mut()) {
                        Poll::Ready(item) => item,
                        Poll::Pending => panic!("b5 must arrive after MIN_GAP"),
                    }
                }
            }
            .expect("item")
            .expect("ok");
            assert_eq!(b5.load.as_ref().unwrap().running_requests, 5);
        }

        // No timer is active here, so the paused clock stays frozen at b5's instant while IPC lands.
        send_vllm_stats(&mut engines[0], 0, 6, 0, 0.70).await;
        while client.engine_load(0).is_none_or(|l| l.num_running != 6) {
            updates.changed().await.unwrap();
        }
        {
            let mut next = std::pin::pin!(stream.next());
            assert!(
                futures::poll!(next.as_mut()).is_pending(),
                "must pace rapid changes by MIN_GAP"
            );
            tokio::time::advance(Duration::from_millis(10)).await;
            assert!(
                futures::poll!(next.as_mut()).is_pending(),
                "must still wait before 20ms MIN_GAP elapses"
            );
            tokio::time::advance(Duration::from_millis(11)).await;
            let Poll::Ready(Some(Ok(b6))) = futures::poll!(next.as_mut()) else {
                panic!("b6 must emit once MIN_GAP elapses");
            };
            assert_eq!(b6.load.as_ref().unwrap().running_requests, 6);
        }

        tokio::time::resume();
        let dp_dir = tempfile::tempdir().unwrap();
        let (dp_client, mut dp_engines) = connect_vllm_ranks(
            dp_dir.path(),
            vec![
                EngineCoreReadyResponse {
                    data_parallel_size: 2,
                    data_parallel_rank: 0,
                    max_num_seqs: 64,
                    kv_cache_size_tokens: Some(100_000),
                    ..default_ready_response()
                },
                EngineCoreReadyResponse {
                    data_parallel_size: 2,
                    data_parallel_rank: 1,
                    max_num_seqs: 64,
                    kv_cache_size_tokens: Some(100_000),
                    ..default_ready_response()
                },
            ],
        )
        .await;
        let mut dp_stream = records(&dp_client, None).expect("dp load stream");
        send_vllm_stats(&mut dp_engines[0], 0, 1, 0, 0.25).await;
        send_vllm_stats(&mut dp_engines[1], 1, 1, 0, 0.25).await;
        for _ in 0..2 {
            tokio::time::timeout(Duration::from_secs(10), dp_stream.next())
                .await
                .expect("dp initial batch")
                .expect("item")
                .expect("ok");
        }
        let make_req = |id: &str, tokens: usize| vllm::GenerateRequest {
            request_id: id.to_string(),
            input: Some(Input::Tokenized(vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1; tokens],
            })),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let _gen1 = dp_client
            .generate_vllm(make_req("dp-sil-arm", 16))
            .await
            .expect("submit dp 1");
        // Drain the None -> Some(0s) output_silence transition so only prefill_pending changes next.
        for _ in 0..2 {
            tokio::time::timeout(Duration::from_secs(10), dp_stream.next())
                .await
                .expect("dp silence transition")
                .expect("item")
                .expect("ok");
        }
        let _gen2 = dp_client
            .generate_vllm(make_req("dp-pp-suppress", 4_096))
            .await
            .expect("submit dp 2");
        assert_eq!(dp_client.prefill_pending_tokens(), 4_112);
        tokio::time::pause();
        {
            let mut next = std::pin::pin!(dp_stream.next());
            assert!(futures::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(50)).await;
            assert!(
                futures::poll!(next.as_mut()).is_pending(),
                "multi-rank prefill_pending change must not trigger spurious pushes"
            );
        }
    }

    #[tokio::test]
    async fn direct_zmq_vllm_non_finite_and_overflow_usage_preserves_valid_used_tokens() {
        use std::sync::Arc;

        use openai_protocol::{
            model_card::ModelCard,
            worker::{ConnectionMode, WorkerStatus, WorkerType},
        };
        use smg_worker::{
            health::overload::OverloadThresholds,
            identity::basic::Worker,
            load::monitor::WorkerMonitor,
            test_support::{no_health_check, LoadReaders},
        };

        use crate::routers::{
            common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder,
        };

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connect_vllm_ranks(
            dir.path(),
            vec![EngineCoreReadyResponse {
                max_num_seqs: 64,
                kv_cache_size_tokens: Some(100_000),
                ..default_ready_response()
            }],
        )
        .await;
        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = {
            let built = BasicWorkerBuilder::new("ipc:///tmp/vllm-zmq-o5-nan.sock")
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::Vllm)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("test-model"))
                .health_config(no_health_check())
                .build();
            built.set_status(WorkerStatus::Ready);
            Arc::new(built)
        };
        registry.register(Arc::clone(&worker)).expect("register");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let mut stream = records(&client, None).expect("vLLM load stream");

        send_vllm_stats(&mut engines[0], 0, 2, 0, 0.4).await;
        let valid = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("valid")
            .expect("item")
            .expect("ok")
            .load
            .expect("load");
        assert_eq!(valid.num_used_tokens, Some(40_000));
        monitor.apply_pushed_load(&worker, 0, &valid, Instant::now());
        monitor.flush_pushed_for_test();
        assert_eq!(
            monitor.load_snapshot().get(worker.url()).unwrap().loads[0].num_used_tokens,
            40_000
        );

        send_vllm_stats(&mut engines[0], 0, 3, 0, 1.5).await;
        let overflow = tokio::time::timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("overflow")
            .expect("item")
            .expect("ok")
            .load
            .expect("load");
        assert_eq!(overflow.max_total_num_tokens, Some(100_000));
        assert_eq!(overflow.num_used_tokens, Some(100_000));
        monitor.apply_pushed_load(&worker, 0, &overflow, Instant::now());
        monitor.flush_pushed_for_test();
        assert_eq!(
            monitor.load_snapshot().get(worker.url()).unwrap().loads[0].num_used_tokens,
            100_000
        );

        for bad in [f64::NAN, f64::INFINITY] {
            let running = if bad.is_nan() { 4 } else { 5 };
            send_vllm_stats(&mut engines[0], 0, running, 0, bad).await;
            let pushed = tokio::time::timeout(Duration::from_secs(10), stream.next())
                .await
                .expect("non-finite")
                .expect("item")
                .expect("ok")
                .load
                .expect("load");
            assert_eq!(pushed.max_total_num_tokens, Some(100_000));
            assert_eq!(pushed.num_used_tokens, Some(100_000));
            assert!(
                pushed
                    .values
                    .iter()
                    .any(|v| v.name == KV_TOKENS_USED && v.age_ms.is_some()),
                "substituted KV ratio must carry aged kv_tokens_used"
            );
            assert!(
                (pushed.token_usage - 1.0).abs() < 1e-9,
                "non-finite usage must preserve prior finite pressure, got {}",
                pushed.token_usage
            );
            monitor.apply_pushed_load(&worker, 0, &pushed, Instant::now());
            monitor.flush_pushed_for_test();
            let snap = monitor.load_snapshot();
            let published = snap.get(worker.url()).unwrap();
            assert_eq!(published.loads[0].num_used_tokens, 100_000);
            let overload = OverloadThresholds {
                waiting_requests: None,
                token_usage: Some(0.90),
            };
            assert!(
                overload.is_overloaded(published),
                "non-finite usage must not clear overload veto"
            );
        }
    }

    #[tokio::test]
    async fn direct_zmq_vllm_cold_dispatch_emits_placeholder_and_marks_synthetic_replayed() {
        use std::task::Poll;

        use engine_zmq_client::protocol::vllm::output::{
            EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        };
        use smg_grpc_client::vllm_proto::{self as vllm, generate_request::Input};

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connect_vllm_ranks(
            dir.path(),
            vec![EngineCoreReadyResponse {
                max_num_seqs: 64,
                kv_cache_size_tokens: Some(100_000),
                ..default_ready_response()
            }],
        )
        .await;
        let mut stream = records(&client, None).expect("vLLM load stream");
        assert!(futures::poll!(stream.next()).is_pending());

        let req = vllm::GenerateRequest {
            request_id: "cold-o5".to_string(),
            input: Some(Input::Tokenized(vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1; 4_096],
            })),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        };
        let _gen = client.generate_vllm(req).await.expect("submit cold vllm");
        let _inbound = engines[0].recv_request().await.expect("engine recv");

        let ph = tokio::time::timeout(Duration::from_secs(2), stream.next())
            .await
            .expect("placeholder emitted before any scheduler_stats")
            .expect("item")
            .expect("ok");
        assert!(ph.replayed, "cold dispatch placeholder is local telemetry");
        let load = ph.load.expect("EngineLoad");
        assert_eq!(ph.dp_rank, Some(0));
        assert_eq!(load.dp_rank_count, Some(0));
        assert_eq!(load.dp_rank_mask, Some(0b1));
        assert_eq!(load.max_running_requests, 64);
        assert_eq!(load.max_total_num_tokens, Some(100_000));
        assert_eq!(load.num_used_tokens, None);
        assert_eq!(load.prefill_pending_tokens, Some(4_096));
        assert!(load.engine_silence_ms.is_some());

        tokio::time::pause();
        {
            let mut next = std::pin::pin!(stream.next());
            assert!(futures::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(1_050)).await;
            let Poll::Ready(Some(Ok(tick))) = futures::poll!(next.as_mut()) else {
                panic!("cold silence tick must fire at 1s");
            };
            assert!(tick.replayed, "local silence tick is not engine contact");
            let tick_load = tick.load.expect("tick load");
            assert_eq!(tick_load.dp_rank_count, Some(0));
            assert!(tick_load.engine_silence_ms.is_some_and(|ms| ms >= 1_000));
        }

        tokio::time::resume();
        let tok = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "cold-o5".into(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            ..Default::default()
        });
        engines[0]
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&tok).unwrap())])
            .await
            .unwrap();
        let cleared = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("token output clears placeholder prefill_pending")
            .expect("item")
            .expect("ok");
        assert!(!cleared.replayed, "token output is genuine engine contact");
        let cleared_load = cleared.load.expect("cleared load");
        assert_eq!(cleared_load.dp_rank_count, Some(0));
        assert_eq!(cleared_load.prefill_pending_tokens, Some(0));

        // Unchanged-stamp token between ticks still makes the next heartbeat genuine contact.
        let tok2 = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "cold-o5".into(),
                new_token_ids: vec![8],
                ..Default::default()
            }],
            ..Default::default()
        });
        let before_tok2 = client.last_output_at();
        engines[0]
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&tok2).unwrap())])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.last_output_at() <= before_tok2 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("second token processed");
        tokio::time::pause();
        {
            let mut next = std::pin::pin!(stream.next());
            let hb = match futures::poll!(next.as_mut()) {
                Poll::Ready(item) => item,
                Poll::Pending => {
                    tokio::time::advance(Duration::from_millis(1_050)).await;
                    match futures::poll!(next.as_mut()) {
                        Poll::Ready(item) => item,
                        Poll::Pending => panic!("heartbeat after mid-interval token must fire"),
                    }
                }
            }
            .expect("hb")
            .expect("ok");
            assert!(
                !hb.replayed,
                "heartbeat carrying unseen token output must count as genuine contact"
            );
        }

        tokio::time::resume();
        send_vllm_stats(&mut engines[0], 0, 0, 0, 0.0).await;
        let verified = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("first stats promotes placeholder")
            .expect("item")
            .expect("ok");
        assert!(!verified.replayed, "new stats batch is genuine contact");
        assert_eq!(verified.load.expect("verified").dp_rank_count, Some(1));

        let mut reopened = records(&client, None).expect("reopen vllm stream");
        let cached = tokio::time::timeout(Duration::from_secs(5), reopened.next())
            .await
            .expect("reopened stream replays cached sample")
            .expect("item")
            .expect("ok");
        assert!(
            cached.replayed,
            "reopened stream must mark cached replay as replayed"
        );
    }

    #[tokio::test]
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
        let mut engine = engine.expect("mock engine");
        let mut updates = client.load_updates();
        updates.borrow_and_update();

        tokio::time::pause();

        let msg = BatchTokenIDOutSlim {
            engine_index: 0,
            kv_total_pages: 1,
            ..Default::default()
        };
        engine
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&msg).unwrap())])
            .await
            .unwrap();
        updates.changed().await.unwrap();

        let (_, received_at) = client.engine_load_observation(0).expect("load observed");
        assert_eq!(received_at, clock_now());

        let mut stream = records(&client, None).expect("load stream");
        tokio::time::advance(Duration::from_micros(250_100)).await;
        let batch = stream.next().await.expect("stream item").expect("ok batch");
        let load = batch.load.expect("EngineLoad");
        assert_eq!(load.age_ms, 251);
    }

    #[test]
    fn age_ms_since_rounds_up_and_saturates_on_reversed_instants() {
        let base = clock_now();
        assert_eq!(age_ms_since(base + Duration::from_millis(5), base), 0);
        assert_eq!(age_ms_since(base, base), 0);
        assert_eq!(age_ms_since(base, base + Duration::from_nanos(1)), 1);
        assert_eq!(age_ms_since(base, base + Duration::from_nanos(999_999)), 1);
        assert_eq!(age_ms_since(base, base + Duration::from_millis(1)), 1);
        assert_eq!(
            age_ms_since(base, base + Duration::from_nanos(1_000_001)),
            2
        );
        assert_eq!(age_ms_since(base, base + Duration::from_millis(250)), 250);
        assert_eq!(
            age_ms_since(base, base + Duration::from_micros(250_100)),
            251
        );
        assert_eq!(
            age_ms_since(base, base + Duration::from_millis(u64::from(u32::MAX))),
            u32::MAX
        );
        assert_eq!(
            age_ms_since(
                base,
                base + Duration::from_millis(u64::from(u32::MAX)) + Duration::from_nanos(1),
            ),
            u32::MAX
        );
        assert_eq!(
            age_ms_since(base, base + Duration::from_millis(u64::from(u32::MAX) + 1)),
            u32::MAX
        );
    }

    #[tokio::test]
    async fn direct_zmq_vllm_pinned_output_on_one_rank_preserves_other_ranks_unreachable() {
        use std::task::Poll;

        use engine_zmq_client::protocol::vllm::output::{
            EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        };

        let dir = tempfile::tempdir().unwrap();
        let ready = |rank: u32| EngineCoreReadyResponse {
            data_parallel_size: 2,
            data_parallel_rank: rank,
            max_num_seqs: 64,
            kv_cache_size_tokens: Some(100_000),
            ..default_ready_response()
        };
        let (client, mut engines) = connect_vllm_ranks(dir.path(), vec![ready(0), ready(1)]).await;
        send_vllm_stats(&mut engines[0], 0, 1, 0, 0.25).await;
        send_vllm_stats(&mut engines[1], 1, 1, 0, 0.25).await;
        tokio::time::timeout(Duration::from_secs(5), async {
            while client.rank_load_sample_by_rank(0).is_none()
                || client.rank_load_sample_by_rank(1).is_none()
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("both ranks reported");

        let mut s0 = records(&client, Some(0)).expect("rank 0 stream");
        let mut s1 = records(&client, Some(1)).expect("rank 1 stream");
        let init0 = tokio::time::timeout(Duration::from_secs(5), s0.next())
            .await
            .expect("init0")
            .expect("item")
            .expect("ok");
        let init1 = tokio::time::timeout(Duration::from_secs(5), s1.next())
            .await
            .expect("init1")
            .expect("item")
            .expect("ok");
        assert!(init0.replayed && init1.replayed);

        let sig = client.load_signal();
        let ver = sig.version();
        let tok0 = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: "r0-tok".into(),
                new_token_ids: vec![7],
                ..Default::default()
            }],
            ..Default::default()
        });
        engines[0]
            .send_output(vec![bytes::Bytes::from(encode_msgpack(&tok0).unwrap())])
            .await
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), sig.changed(ver))
            .await
            .expect("rank 0 token batch processed");

        tokio::time::pause();
        {
            let mut n0 = std::pin::pin!(s0.next());
            let mut n1 = std::pin::pin!(s1.next());
            let _ = futures::poll!(n0.as_mut());
            let _ = futures::poll!(n1.as_mut());
            tokio::time::advance(Duration::from_millis(1_050)).await;
            let Poll::Ready(Some(Ok(b0))) = futures::poll!(n0.as_mut()) else {
                panic!("rank 0 heartbeat must fire");
            };
            let Poll::Ready(Some(Ok(b1))) = futures::poll!(n1.as_mut()) else {
                panic!("rank 1 heartbeat must fire");
            };
            assert!(
                !b0.replayed,
                "rank 0 token-only batch must mark rank 0 stream as genuine contact"
            );
            assert!(
                b1.replayed,
                "rank 0 output must NOT mark silent rank 1 stream as genuine contact"
            );
        }

        tokio::time::resume();
        send_vllm_stats(&mut engines[0], 0, 2, 0, 0.4).await;
        let b0_stats = tokio::time::timeout(Duration::from_secs(5), s0.next())
            .await
            .expect("rank 0 stats")
            .expect("item")
            .expect("ok");
        assert!(!b0_stats.replayed);

        tokio::time::pause();
        {
            let mut n1 = std::pin::pin!(s1.next());
            let _ = futures::poll!(n1.as_mut());
            tokio::time::advance(Duration::from_millis(1_050)).await;
            let Poll::Ready(Some(Ok(b1))) = futures::poll!(n1.as_mut()) else {
                panic!("rank 1 heartbeat must fire after rank 0 stats");
            };
            assert!(
                b1.replayed,
                "rank 0 stats must NOT mark silent rank 1 stream as genuine contact"
            );
        }
    }

    #[tokio::test]
    async fn direct_zmq_vllm_cold_placeholder_does_not_dilute_sibling_overload_veto() {
        use std::sync::Arc;

        use openai_protocol::{
            model_card::ModelCard,
            worker::{ConnectionMode, OverloadUpdate, WorkerStatus, WorkerType},
        };
        use smg_grpc_client::vllm_proto::{self as vllm, generate_request::Input};
        use smg_worker::{
            identity::basic::Worker,
            load::monitor::WorkerMonitor,
            test_support::{no_health_check, LoadReaders},
        };

        use crate::routers::{
            common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder,
        };

        let dir = tempfile::tempdir().unwrap();
        let ready = |rank: u32| EngineCoreReadyResponse {
            data_parallel_size: 2,
            data_parallel_rank: rank,
            max_num_seqs: 64,
            kv_cache_size_tokens: Some(100_000),
            ..default_ready_response()
        };
        let (client, mut engines) = connect_vllm_ranks(dir.path(), vec![ready(0), ready(1)]).await;
        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = {
            let built = BasicWorkerBuilder::new("ipc:///tmp/vllm-zmq-ph-overload.sock")
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::Vllm)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("test-model"))
                .overload(OverloadUpdate {
                    waiting_requests: None,
                    token_usage: Some(0.90),
                })
                .health_config(no_health_check())
                .build();
            built.set_status(WorkerStatus::Ready);
            Arc::new(built)
        };
        registry.register(Arc::clone(&worker)).expect("register");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let mut stream = records(&client, None).expect("vLLM load stream");

        send_vllm_stats(&mut engines[0], 0, 2, 0, 0.95).await;
        let b0 = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("rank 0 sample")
            .expect("item")
            .expect("ok");
        assert_eq!(b0.dp_rank, Some(0));
        let t0 = Instant::now();
        monitor.apply_pushed_load(&worker, 0, &b0.load.expect("load 0"), t0);
        monitor.flush_pushed_for_test();
        assert!(worker.is_overloaded());

        let req = vllm::GenerateRequest {
            request_id: "ph-overload".to_string(),
            input: Some(Input::Tokenized(vllm::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1; 512],
            })),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(4),
                ..Default::default()
            }),
            data_parallel_rank: Some(0),
            stream: true,
            ..Default::default()
        };
        let _gen = client.generate_vllm(req).await.expect("dispatch on rank 0");
        let _inbound = engines[0].recv_request().await.expect("engine 0 recv");

        let ph = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let batch = stream.next().await.expect("item").expect("ok");
                if batch.dp_rank == Some(1) {
                    break batch;
                }
            }
        })
        .await
        .expect("rank 1 cold placeholder emitted");
        let ph_load = ph.load.expect("placeholder load");
        assert_eq!(ph_load.dp_rank_count, Some(0));
        assert!(ph_load.engine_silence_ms.is_some());

        monitor.apply_pushed_load(&worker, 1, &ph_load, t0 + Duration::from_secs(1));
        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        let published = snap.get(worker.url()).expect("published");
        assert_eq!(published.loads.len(), 2);
        assert!(published.loads[1].is_placeholder);
        assert!(
            (published.effective_kv_pressure() - 0.95).abs() < 1e-9,
            "cold placeholder must not dilute KV pressure, got {}",
            published.effective_kv_pressure()
        );
        assert!(
            worker.is_overloaded(),
            "cold placeholder on unreported rank must not clear sibling overload veto"
        );
    }

    #[tokio::test]
    async fn direct_zmq_vllm_substituted_non_finite_kv_preserves_monitor_token_age() {
        use std::sync::Arc;

        use openai_protocol::{
            model_card::ModelCard,
            worker::{ConnectionMode, WorkerStatus, WorkerType},
        };
        use smg_worker::{
            health::overload::OverloadThresholds,
            identity::basic::Worker,
            load::monitor::WorkerMonitor,
            test_support::{no_health_check, LoadReaders},
        };

        use crate::routers::{
            common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder,
        };

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connect_vllm_ranks(
            dir.path(),
            vec![EngineCoreReadyResponse {
                max_num_seqs: 64,
                kv_cache_size_tokens: Some(100_000),
                ..default_ready_response()
            }],
        )
        .await;
        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = {
            let built = BasicWorkerBuilder::new("ipc:///tmp/vllm-zmq-stale-age.sock")
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::Vllm)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("test-model"))
                .health_config(no_health_check())
                .build();
            built.set_status(WorkerStatus::Ready);
            Arc::new(built)
        };
        registry.register(Arc::clone(&worker)).expect("register");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let mut stream = records(&client, None).expect("vLLM load stream");
        let t0 = Instant::now();

        send_vllm_stats(&mut engines[0], 0, 2, 0, 0.95).await;
        let valid = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("valid")
            .expect("item")
            .expect("ok")
            .load
            .expect("load");
        assert_eq!(valid.num_used_tokens, Some(95_000));
        monitor.apply_pushed_load(&worker, 0, &valid, t0);
        monitor.flush_pushed_for_test();
        assert_eq!(
            monitor.load_snapshot().get(worker.url()).unwrap().loads[0].kept_used_tokens_age_ms,
            None
        );

        let overload = OverloadThresholds {
            waiting_requests: None,
            token_usage: Some(0.90),
        };
        tokio::time::pause();
        let mut updates = client.load_updates();
        for (running, bad, secs) in [(3_u64, f64::NAN, 5_u64), (4, f64::INFINITY, 10)] {
            tokio::time::advance(Duration::from_secs(5)).await;
            send_vllm_stats(&mut engines[0], 0, running, 0, bad).await;
            while client
                .engine_load(0)
                .is_none_or(|l| l.num_running != running)
            {
                updates.changed().await.unwrap();
            }
            let pushed = stream
                .next()
                .await
                .expect("item")
                .expect("ok")
                .load
                .expect("load");
            assert_eq!(pushed.num_used_tokens, Some(95_000));
            let stated_age = pushed
                .values
                .iter()
                .find(|v| v.name == KV_TOKENS_USED)
                .and_then(|v| v.age_ms)
                .expect("substituted KV ratio must carry aged kv_tokens_used");
            assert!(stated_age >= (secs * 1_000) as u32, "got {stated_age}");
            assert!((pushed.token_usage - 0.95).abs() < 1e-9);
            monitor.apply_pushed_load(&worker, 0, &pushed, t0 + Duration::from_secs(secs));
            monitor.flush_pushed_for_test();
            let snap = monitor.load_snapshot();
            let published = snap.get(worker.url()).unwrap();
            let row = &published.loads[0];
            assert_eq!(row.num_used_tokens, 95_000);
            assert_eq!(row.kept_used_tokens_age_ms, Some(stated_age));
            let kv_val = row
                .named_values()
                .find(|v| v.name.as_ref() == KV_TOKENS_USED)
                .expect("kept kv_tokens_used offered with age");
            assert_eq!(kv_val.value, 95_000.0);
            assert_eq!(kv_val.age_ms, Some(stated_age));
            assert!(overload.is_overloaded(published));
        }
        tokio::time::resume();

        send_vllm_stats(&mut engines[0], 0, 5, 0, 0.5).await;
        let fresh = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("fresh")
            .expect("item")
            .expect("ok")
            .load
            .expect("load");
        assert_eq!(fresh.num_used_tokens, Some(50_000));
        monitor.apply_pushed_load(&worker, 0, &fresh, t0 + Duration::from_secs(12));
        monitor.flush_pushed_for_test();
        let snap = monitor.load_snapshot();
        let row = &snap.get(worker.url()).unwrap().loads[0];
        assert_eq!(row.num_used_tokens, 50_000);
        assert_eq!(row.kept_used_tokens_age_ms, None);
    }

    #[tokio::test]
    async fn direct_zmq_vllm_coalesced_valid_and_nan_publishes_latest_aged_token_count() {
        use std::{sync::Arc, task::Poll};

        use openai_protocol::{
            model_card::ModelCard,
            worker::{ConnectionMode, WorkerStatus, WorkerType},
        };
        use smg_worker::{
            identity::basic::Worker,
            load::monitor::WorkerMonitor,
            test_support::{no_health_check, LoadReaders},
        };

        use crate::routers::{
            common::snapshot::WorkerRegistry, grpc::backend_client::BasicWorkerBuilder,
        };

        let dir = tempfile::tempdir().unwrap();
        let (client, mut engines) = connect_vllm_ranks(
            dir.path(),
            vec![EngineCoreReadyResponse {
                max_num_seqs: 64,
                kv_cache_size_tokens: Some(100_000),
                ..default_ready_response()
            }],
        )
        .await;
        let registry = Arc::new(WorkerRegistry::new());
        let worker: Arc<dyn Worker> = {
            let built = BasicWorkerBuilder::new("ipc:///tmp/vllm-zmq-coalesce-nan.sock")
                .connection_mode(ConnectionMode::Zmq)
                .runtime_type(RuntimeType::Vllm)
                .worker_type(WorkerType::Regular)
                .model(ModelCard::new("test-model"))
                .health_config(no_health_check())
                .build();
            built.set_status(WorkerStatus::Ready);
            Arc::new(built)
        };
        registry.register(Arc::clone(&worker)).expect("register");
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Blind),
            1,
            false,
            false,
        ));
        let mut stream = records(&client, None).expect("vLLM load stream");
        let mut updates = client.load_updates();

        send_vllm_stats(&mut engines[0], 0, 1, 0, 0.10).await;
        let init = tokio::time::timeout(Duration::from_secs(5), stream.next())
            .await
            .expect("initial 10%")
            .expect("item")
            .expect("ok")
            .load
            .expect("load");
        assert_eq!(init.num_used_tokens, Some(10_000));
        let t0 = Instant::now();
        monitor.apply_pushed_load(&worker, 0, &init, t0);
        monitor.flush_pushed_for_test();
        assert_eq!(
            monitor.load_snapshot().get(worker.url()).unwrap().loads[0].num_used_tokens,
            10_000
        );

        tokio::time::pause();
        {
            let mut next = std::pin::pin!(stream.next());
            assert!(futures::poll!(next.as_mut()).is_pending());

            tokio::time::advance(Duration::from_millis(5)).await;
            send_vllm_stats(&mut engines[0], 0, 2, 0, 0.95).await;
            while client.engine_load(0).is_none_or(|l| l.num_running != 2) {
                updates.changed().await.unwrap();
            }

            tokio::time::advance(Duration::from_millis(5)).await;
            send_vllm_stats(&mut engines[0], 0, 3, 0, f64::NAN).await;
            while client.engine_load(0).is_none_or(|l| l.num_running != 3) {
                updates.changed().await.unwrap();
            }

            assert!(futures::poll!(next.as_mut()).is_pending());
            tokio::time::advance(Duration::from_millis(12)).await;
            let Poll::Ready(Some(Ok(batch))) = futures::poll!(next.as_mut()) else {
                panic!("coalesced batch must emit once 20ms gap elapses");
            };
            let coalesced = batch.load.expect("coalesced load");
            assert!((coalesced.token_usage - 0.95).abs() < 1e-9);
            monitor.apply_pushed_load(&worker, 0, &coalesced, t0 + Duration::from_millis(22));
            monitor.flush_pushed_for_test();
            let snap = monitor.load_snapshot();
            let row = &snap.get(worker.url()).unwrap().loads[0];
            assert_eq!(
                row.num_used_tokens, 95_000,
                "coalesced valid+NaN must update monitor token count from 10_000 to 95_000"
            );
            let kv_val = row
                .named_values()
                .find(|v| v.name.as_ref() == KV_TOKENS_USED)
                .expect("aged kv_tokens_used offered");
            assert_eq!(kv_val.value, 95_000.0);
            assert!(
                kv_val.age_ms.is_some_and(|ms| ms >= 5),
                "aged kv_tokens_used must carry age since valid 95% reading, got {:?}",
                kv_val.age_ms
            );
        }
    }
}
