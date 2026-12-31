use std::{
    collections::HashMap,
    future::Future,
    pin::{pin, Pin},
    sync::{atomic::Ordering, Arc},
};

use bytes::Bytes;
use engine_zmq_client::{
    codec::{decode_msgpack, dtype::ModelDtype, encode_msgpack, FrameStr},
    mock_engine::{
        default_ready_response, hello_in_group, wait_for_endpoint, MockEngine, MockEngineOutput,
    },
    protocol::{
        handshake::EngineCoreReadyResponse,
        tokenspeed::{
            output::BatchTokenIDOutSlim,
            request::{TokenSpeedRequestType, TokenizedGenerateReqInput},
        },
    },
    EngineId, Error, ENGINE_CORE_DEAD_SENTINEL,
};
use tokio::{
    sync::{mpsc, watch},
    task::{AbortHandle, JoinSet},
};

use crate::{
    config::Config,
    drain::InFlight,
    kv_zmq,
    zmq::{
        close_kv, register_live_rank, register_output_counts, retire_live_rank, wait_dead,
        OutputCounts, DIAL_ROUNDS, OUTPUT_LINGER,
    },
};

const WIRE_VERSION: &str = "tokenspeed-0.1.1";
const OUTPUT_CHANNEL_CAPACITY: usize = 64;

enum Inbound {
    Add(Box<TokenizedGenerateReqInput>),
    Abort(Vec<String>),
}

fn reported_pages(p: &crate::engine::EngineParams) -> u64 {
    if p.kv_capacity_tokens > 0 {
        p.capacity_blocks()
    } else {
        0
    }
}

fn ready_response(cfg: &Config, idx: u32, name: &str) -> EngineCoreReadyResponse {
    let p = cfg.engine_params_for(name);
    let dp = u64::from(cfg.zmq_count.max(1));
    let has_kv = p.kv_capacity_tokens > 0;
    EngineCoreReadyResponse {
        vllm_version: WIRE_VERSION.into(),
        dtype: ModelDtype::BFloat16,
        max_model_len: u64::from(cfg.context_length),
        block_size: u64::from(p.block_size),
        max_num_seqs: u64::try_from(p.max_running).unwrap_or(u64::MAX),
        max_num_batched_tokens: i64::from(p.max_batched_tokens),
        instance_id: cfg.model_id.clone(),
        world_size: dp,
        data_parallel_size: dp,
        data_parallel_rank: idx.saturating_sub(cfg.zmq_start_index),
        num_gpu_blocks: reported_pages(&p),
        kv_cache_size_tokens: has_kv.then_some(p.kv_capacity_tokens),
        ..default_ready_response()
    }
}

struct Row<'a> {
    rid: &'a str,
    tok: Option<u32>,
    reason: &'a str,
    prompt: u32,
    comp: u32,
    cached: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BatchLoad {
    num_running: u64,
    num_waiting: u64,
    kv_active_pages: u64,
    kv_total_pages: u64,
}

#[derive(Clone, Copy)]
enum LoadView {
    Current,
    Running { req_tokens: u32 },
    Finishing { req_tokens: u32 },
}

#[derive(Clone, Copy)]
struct RankLimits {
    block_size: u64,
    max_running: u64,
    kv_total_pages: u64,
}

fn batch_load_from_snapshot(
    view: LoadView,
    snap_running_reqs: i32,
    snap_waiting_reqs: i32,
    snap_used_tokens: i32,
    limits: RankLimits,
) -> BatchLoad {
    if limits.kv_total_pages == 0 {
        return BatchLoad::default();
    }
    let snap_running = u64::try_from(snap_running_reqs).unwrap_or(0);
    let num_waiting = u64::try_from(snap_waiting_reqs).unwrap_or(0);
    let snap_active = u64::try_from(snap_used_tokens)
        .unwrap_or(0)
        .div_ceil(limits.block_size);
    let cap_running = limits.max_running.max(1);
    let (num_running, kv_active_pages) = match view {
        LoadView::Current => (snap_running, snap_active),
        LoadView::Running { req_tokens } => {
            let own_pages = u64::from(req_tokens).div_ceil(limits.block_size);
            (snap_running.max(1), snap_active.max(own_pages))
        }
        LoadView::Finishing { req_tokens } => {
            // Engine retires finished requests before publishing LoadSnapshot;
            // restore TokenSpeed's pre-dispatch view.
            let own_pages = u64::from(req_tokens).div_ceil(limits.block_size);
            (
                snap_running.saturating_add(1).min(cap_running),
                snap_active.saturating_add(own_pages),
            )
        }
    };
    BatchLoad {
        num_running,
        num_waiting,
        kv_active_pages: kv_active_pages.min(limits.kv_total_pages),
        kv_total_pages: limits.kv_total_pages,
    }
}

#[derive(Clone)]
struct RealisticRank {
    engine: crate::engine::Engine,
    limits: RankLimits,
}

impl RealisticRank {
    fn new(cfg: &Config, name: &str) -> Self {
        let params = cfg.engine_for(name);
        let limits = RankLimits {
            block_size: u64::from(params.block_size.max(1)),
            max_running: u64::try_from(params.max_running).unwrap_or(u64::MAX),
            kv_total_pages: reported_pages(&params),
        };
        // Oracle-only: joins arrival oracle and /admin/reset, not fault/fleet hooks.
        let engine = crate::engine::Engine::spawn_oracle_only(params, name.to_string());
        Self { engine, limits }
    }

    fn load(&self, view: LoadView) -> BatchLoad {
        let snap = self.engine.load();
        batch_load_from_snapshot(
            view,
            snap.num_running_reqs,
            snap.num_waiting_reqs,
            snap.num_used_tokens,
            self.limits,
        )
    }

    fn submit(
        &self,
        request_id: String,
        prompt_token_ids: Vec<u32>,
        max_new: u32,
        events: mpsc::UnboundedSender<crate::engine::GenEvent>,
    ) {
        self.engine.submit(crate::engine::NewRequest {
            request_id,
            prompt_token_ids,
            max_new,
            choice: 0,
            events,
        });
    }

    fn abort(&self, rid: &str) {
        self.engine.abort(rid.to_string());
    }

    fn retire(&self) {
        self.engine.retire_from_oracle();
    }
}

struct OracleGuard(RealisticRank);

impl Drop for OracleGuard {
    fn drop(&mut self) {
        self.0.retire();
    }
}

struct Job {
    idx: u32,
    seq: u64,
    rid: String,
    prompt: u32,
    max_new: u32,
}

fn slim_batch(idx: u32, row: Row<'_>, load: BatchLoad) -> BatchTokenIDOutSlim {
    // `kv_total_pages == 0` makes TokenSpeedProtocol::decode_batch report `load: None`.
    BatchTokenIDOutSlim {
        rids: vec![FrameStr::from(row.rid.to_string())],
        output_ids: vec![row.tok.into_iter().collect()],
        finished_reasons: vec![row.reason.into()],
        prompt_tokens: vec![row.prompt],
        completion_tokens: vec![row.comp],
        cached_tokens: vec![row.cached],
        output_token_logprobs_val: vec![Vec::new()],
        output_token_logprobs_idx: vec![Vec::new()],
        engine_index: idx,
        num_running: load.num_running,
        num_waiting: load.num_waiting,
        kv_active_pages: load.kv_active_pages,
        kv_total_pages: load.kv_total_pages,
        ..BatchTokenIDOutSlim::default()
    }
}

async fn forward_canned(
    job: Job,
    cfg: Arc<Config>,
    tx: mpsc::Sender<(u64, BatchTokenIDOutSlim)>,
    _guard: InFlight,
) -> Option<(String, u64)> {
    let load = BatchLoad::default();
    for i in 0..job.max_new {
        if !cfg.gen_delay.is_zero() {
            tokio::time::sleep(cfg.gen_delay).await;
        }
        let tok = cfg
            .engine
            .output_prefix
            .get(i as usize)
            .copied()
            .unwrap_or(100 + i);
        let row = Row {
            rid: &job.rid,
            tok: Some(tok),
            reason: "",
            prompt: job.prompt,
            comp: i + 1,
            cached: 0,
        };
        if tx
            .send((job.seq, slim_batch(job.idx, row, load)))
            .await
            .is_err()
        {
            return None;
        }
    }
    let done = Row {
        rid: &job.rid,
        tok: None,
        reason: "stop",
        prompt: job.prompt,
        comp: job.max_new,
        cached: 0,
    };
    let _ = tx.send((job.seq, slim_batch(job.idx, done, load))).await;
    None
}

async fn forward_realistic(
    job: Job,
    rank: RealisticRank,
    mut gen_rx: mpsc::UnboundedReceiver<crate::engine::GenEvent>,
    tx: mpsc::Sender<(u64, BatchTokenIDOutSlim)>,
    _guard: InFlight,
) -> Option<(String, u64)> {
    use crate::engine::GenEvent;

    let mut emitted = 0u32;
    while let Some(ev) = gen_rx.recv().await {
        match ev {
            GenEvent::Token {
                token_id,
                prompt_tokens,
                cached_tokens,
                ..
            } => {
                emitted = emitted.saturating_add(1);
                let req_tokens = prompt_tokens.saturating_add(emitted);
                let view = if emitted >= job.max_new {
                    LoadView::Finishing { req_tokens }
                } else {
                    LoadView::Running { req_tokens }
                };
                let row = Row {
                    rid: &job.rid,
                    tok: Some(token_id),
                    reason: "",
                    prompt: prompt_tokens,
                    comp: emitted,
                    cached: cached_tokens,
                };
                if tx
                    .send((job.seq, slim_batch(job.idx, row, rank.load(view))))
                    .await
                    .is_err()
                {
                    return None;
                }
            }
            GenEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                ..
            } => {
                if finish_reason == "abort" {
                    return None;
                }
                let req_tokens = prompt_tokens.saturating_add(completion_tokens);
                let row = Row {
                    rid: &job.rid,
                    tok: None,
                    reason: finish_reason,
                    prompt: prompt_tokens,
                    comp: completion_tokens,
                    cached: cached_tokens,
                };
                let load = rank.load(LoadView::Finishing { req_tokens });
                let _ = tx.send((job.seq, slim_batch(job.idx, row, load))).await;
                return None;
            }
        }
    }
    Some((job.rid, job.seq))
}

fn live_engine_eof(
    joined: Result<Option<(String, u64)>, tokio::task::JoinError>,
    live: &HashMap<String, u64>,
) -> Option<String> {
    let Ok(Some((rid, seq))) = joined else {
        return None;
    };
    (live.get(&rid) == Some(&seq)).then_some(rid)
}

fn decode_inbound(idx: u32, frames: &[Bytes]) -> Option<Inbound> {
    let Some((ty, body)) = frames.first().zip(frames.get(1)) else {
        tracing::warn!(
            "zmq tokenspeed {idx}: dropping short message ({} frames)",
            frames.len()
        );
        return None;
    };
    match TokenSpeedRequestType::from_frame(ty) {
        Some(TokenSpeedRequestType::Add) => match decode_msgpack::<TokenizedGenerateReqInput>(body)
        {
            Ok(req) => Some(Inbound::Add(Box::new(req))),
            Err(error) => {
                tracing::warn!(
                    "zmq tokenspeed {idx}: dropping malformed add ({} bytes)",
                    body.len()
                );
                tracing::debug!(%error, "zmq tokenspeed {idx}: malformed add decode error");
                None
            }
        },
        Some(TokenSpeedRequestType::Abort) => match decode_msgpack::<Vec<String>>(body) {
            Ok(rids) => Some(Inbound::Abort(rids)),
            Err(error) => {
                tracing::warn!(
                    "zmq tokenspeed {idx}: dropping malformed abort ({} bytes)",
                    body.len()
                );
                tracing::debug!(%error, "zmq tokenspeed {idx}: malformed abort decode error");
                None
            }
        },
        other => {
            tracing::warn!(
                "zmq tokenspeed {idx}: dropping unsupported frame {other:?} (type frame of {} bytes: {:?})",
                ty.len(),
                &ty[..ty.len().min(8)]
            );
            None
        }
    }
}

fn cancel_live(
    rid: &str,
    live: &mut HashMap<String, u64>,
    inflight: &mut HashMap<String, AbortHandle>,
    realistic: Option<&RealisticRank>,
) {
    live.remove(rid);
    if let Some(handle) = inflight.remove(rid) {
        handle.abort();
    }
    if let Some(rank) = realistic {
        rank.abort(rid);
    }
}

async fn push_batch(
    idx: u32,
    output: &mut MockEngineOutput,
    counts: &OutputCounts,
    batch: &BatchTokenIDOutSlim,
) -> bool {
    let bytes = match encode_msgpack(batch) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!("zmq tokenspeed {idx}: output encode failed: {error}");
            return false;
        }
    };
    if let Err(error) = output.send_frames(vec![Bytes::from(bytes)]).await {
        tracing::warn!("zmq tokenspeed {idx}: output send failed: {error}");
        return false;
    }
    counts.batch_messages.fetch_add(1, Ordering::Relaxed);
    counts
        .outputs
        .fetch_add(batch.rids.len() as u64, Ordering::Relaxed);
    true
}

pub(crate) fn run_rank_until(
    cfg: Arc<Config>,
    hs: String,
    idx: u32,
    kv: Option<kv_zmq::Bound>,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Pin<Box<dyn Future<Output = ()> + Send + 'static>> {
    // Boxed so the vLLM rank future in `zmq.rs` stays under clippy's size threshold.
    Box::pin(async move {
        let name = format!("zmq:{idx}");
        let refused = if u16::try_from(idx).is_err() {
            Err("engine_index exceeds u16::MAX".to_string())
        } else if cfg.context_length == 0 {
            Err("--context-length must be at least 1".to_string())
        } else if cfg.engine_params_for(&name).block_size == 0 {
            Err("--block-size must be at least 1".to_string())
        } else if kv.is_some() {
            Err("a pre-bound KV-event publisher is not served on --zmq-wire tokenspeed".to_string())
        } else {
            cfg.check_tokenspeed_zmq_rank()
        };
        if let Err(why) = refused {
            tracing::error!("zmq tokenspeed {idx}: {why}");
            close_kv(kv).await;
            return;
        }
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let mut shutdown = pin!(shutdown);
        for round in 1..=DIAL_ROUNDS {
            let ok = tokio::select! {
                w = wait_for_endpoint(&hs) => w.is_ok(),
                () = &mut shutdown => { retire_live_rank(&name, die_rx); return; }
            };
            if ok {
                break;
            }
            if round == DIAL_ROUNDS {
                tracing::error!("zmq tokenspeed {idx}: dial failed");
                retire_live_rank(&name, die_rx);
                return;
            }
        }
        let ready = ready_response(&cfg, idx, &name);
        let id = EngineId::from_engine_index(idx);
        let mock = tokio::select! {
            biased;
            () = &mut shutdown => { retire_live_rank(&name, die_rx); return; }
            res = async { hello_in_group(&hs, id, None).await?.ready(ready).await } => match res {
                Ok(m) => m,
                Err(e) => {
                    tracing::error!("zmq tokenspeed {idx}: handshake failed: {e}");
                    retire_live_rank(&name, die_rx);
                    return;
                }
            },
        };
        serve_connected(cfg, idx, &name, mock, die_rx, shutdown).await;
    })
}

async fn serve_connected(
    cfg: Arc<Config>,
    idx: u32,
    name: &str,
    mock: MockEngine,
    mut die_rx: watch::Receiver<bool>,
    mut shutdown: Pin<&mut impl Future<Output = ()>>,
) {
    let (mut input, mut output) = mock.split();
    let counts = register_output_counts(name);
    let (out_tx, mut out_rx) = mpsc::channel::<(u64, BatchTokenIDOutSlim)>(OUTPUT_CHANNEL_CAPACITY);
    let (mut stopped, mut next_seq, mut dead, mut closed) = (false, 0u64, false, false);
    let (mut forwarders, mut inflight) = (JoinSet::new(), HashMap::<String, AbortHandle>::new());
    let mut live: HashMap<String, u64> = HashMap::new();
    let realistic = cfg.realistic.then(|| RealisticRank::new(&cfg, name));
    let _oracle_guard = realistic.as_ref().map(|r| OracleGuard(r.clone()));

    loop {
        if *die_rx.borrow() {
            dead = true;
            break;
        }
        tokio::select! {
            biased;
            () = wait_dead(&mut die_rx) => { dead = true; break; }
            () = &mut shutdown, if !stopped => stopped = true,
            received = input.recv_frames() => match received {
                Err(Error::HandshakeTimeout { .. }) => {}
                Err(error) => {
                    tracing::info!("zmq tokenspeed {idx}: input closed: {error}");
                    closed = true;
                    break;
                }
                Ok(frames) => match decode_inbound(idx, &frames) {
                    Some(Inbound::Add(req)) => {
                        let prompt = u32::try_from(req.input_ids.len()).unwrap_or(u32::MAX);
                        if stopped || req.sampling_params.n != 1 {
                            cancel_live(&req.rid, &mut live, &mut inflight, realistic.as_ref());
                            let load = realistic
                                .as_ref()
                                .map_or_else(BatchLoad::default, |r| r.load(LoadView::Current));
                            let row = Row {
                                rid: &req.rid,
                                tok: None,
                                reason: "abort",
                                prompt,
                                comp: 0,
                                cached: 0,
                            };
                            let b = slim_batch(idx, row, load);
                            if !push_batch(idx, &mut output, &counts, &b).await {
                                closed = true;
                                break;
                            }
                            continue;
                        }
                        inflight.retain(|_, h| !h.is_finished());
                        let (seq, rid) = (next_seq, req.rid);
                        next_seq = next_seq.wrapping_add(1);
                        let max_new = req.sampling_params.max_new_tokens.unwrap_or(cfg.output_tokens);
                        if live.contains_key(&rid) || inflight.contains_key(&rid) {
                            cancel_live(&rid, &mut live, &mut inflight, realistic.as_ref());
                        }
                        live.insert(rid.clone(), seq);
                        let job = Job {
                            idx,
                            seq,
                            rid: rid.clone(),
                            prompt,
                            max_new,
                        };
                        let guard = InFlight::enter();
                        let h = if let Some(rank) = &realistic {
                            let (gen_tx, gen_rx) = mpsc::unbounded_channel();
                            rank.submit(rid.clone(), req.input_ids, max_new, gen_tx);
                            forwarders.spawn(forward_realistic(
                                job,
                                rank.clone(),
                                gen_rx,
                                out_tx.clone(),
                                guard,
                            ))
                        } else {
                            forwarders.spawn(forward_canned(
                                job,
                                Arc::clone(&cfg),
                                out_tx.clone(),
                                guard,
                            ))
                        };
                        inflight.insert(rid, h);
                    }
                    Some(Inbound::Abort(rids)) => {
                        for rid in rids {
                            cancel_live(&rid, &mut live, &mut inflight, realistic.as_ref());
                        }
                    }
                    None => {}
                },
            },
            Some((seq, batch)) = out_rx.recv() => {
                let rid = batch.rids.first().map_or("", FrameStr::as_str);
                if live.get(rid) == Some(&seq) {
                    if batch.finished_reasons.first().is_some_and(|r| !r.is_empty()) {
                        live.remove(rid);
                    }
                    if !push_batch(idx, &mut output, &counts, &batch).await {
                        closed = true;
                        break;
                    }
                }
            }
            joined = forwarders.join_next(), if stopped || !forwarders.is_empty() => match joined {
                None => break,
                Some(res) => {
                    if let Some(rid) = live_engine_eof(res, &live) {
                        tracing::error!(
                            "zmq tokenspeed {idx}: realistic engine exited with live request {rid}"
                        );
                        dead = true;
                        break;
                    }
                }
            }
        }
    }

    if retire_live_rank(name, die_rx) {
        dead = true;
    }
    if dead {
        forwarders.abort_all();
        while forwarders.join_next().await.is_some() {}
        if let Some(rank) = &realistic {
            for rid in inflight.drain().map(|(id, _)| id) {
                rank.abort(&rid);
            }
            rank.retire();
        }
        if let Err(error) = output
            .send_frames(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
        {
            tracing::warn!("zmq tokenspeed {idx}: dead-frame send failed: {error}");
        }
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else if !closed {
        drop(out_tx);
        while let Some((seq, batch)) = out_rx.recv().await {
            let rid = batch.rids.first().map_or("", FrameStr::as_str);
            if live.get(rid) == Some(&seq) {
                if batch
                    .finished_reasons
                    .first()
                    .is_some_and(|r| !r.is_empty())
                {
                    live.remove(rid);
                }
                if !push_batch(idx, &mut output, &counts, &batch).await {
                    break;
                }
            }
        }
        if let Some(rank) = &realistic {
            rank.retire();
        }
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else {
        forwarders.abort_all();
        if let Some(rank) = &realistic {
            for rid in inflight.drain().map(|(id, _)| id) {
                rank.abort(&rid);
            }
            rank.retire();
        }
    }
    drop(output);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_load_zero_kv_pages_returns_all_zeros() {
        let zero_kv = RankLimits {
            block_size: 16,
            max_running: 4,
            kv_total_pages: 0,
        };
        for view in [
            LoadView::Current,
            LoadView::Running { req_tokens: 32 },
            LoadView::Finishing { req_tokens: 32 },
        ] {
            assert_eq!(
                batch_load_from_snapshot(view, 3, 2, 64, zero_kv),
                BatchLoad::default()
            );
        }
    }

    #[test]
    fn batch_load_finishing_caps_running_at_max_running() {
        let limits = RankLimits {
            block_size: 16,
            max_running: 2,
            kv_total_pages: 64,
        };
        assert_eq!(
            batch_load_from_snapshot(LoadView::Finishing { req_tokens: 35 }, 2, 1, 32, limits),
            BatchLoad {
                num_running: 2,
                num_waiting: 1,
                kv_active_pages: 5,
                kv_total_pages: 64,
            }
        );
    }

    #[test]
    fn batch_load_running_floors_zero_snapshot_to_one_and_own_pages() {
        let limits = RankLimits {
            block_size: 16,
            max_running: 4,
            kv_total_pages: 64,
        };
        assert_eq!(
            batch_load_from_snapshot(LoadView::Running { req_tokens: 33 }, 0, 1, 0, limits),
            BatchLoad {
                num_running: 1,
                num_waiting: 1,
                kv_active_pages: 3,
                kv_total_pages: 64,
            }
        );
        assert_eq!(
            batch_load_from_snapshot(LoadView::Current, 0, 0, 0, limits),
            BatchLoad {
                num_running: 0,
                num_waiting: 0,
                kv_active_pages: 0,
                kv_total_pages: 64,
            }
        );
    }

    #[test]
    fn batch_load_finishing_adds_pages_back_and_clamps_to_total() {
        let tight = RankLimits {
            block_size: 16,
            max_running: 4,
            kv_total_pages: 4,
        };
        assert_eq!(
            batch_load_from_snapshot(LoadView::Finishing { req_tokens: 35 }, 1, 0, 48, tight),
            BatchLoad {
                num_running: 2,
                num_waiting: 0,
                kv_active_pages: 4,
                kv_total_pages: 4,
            }
        );
        let roomy = RankLimits {
            kv_total_pages: 64,
            ..tight
        };
        assert_eq!(
            batch_load_from_snapshot(LoadView::Finishing { req_tokens: 35 }, 0, 0, 0, roomy),
            BatchLoad {
                num_running: 1,
                num_waiting: 0,
                kv_active_pages: 3,
                kv_total_pages: 64,
            }
        );
    }

    #[tokio::test]
    async fn cancel_live_aborts_waiting_request_in_engine_immediately() {
        let cfg = Config {
            realistic: true,
            ..Config::default()
        };
        let rank = RealisticRank::new(&cfg, "zmq:unit-abort");
        rank.engine.pause();

        let (gen_tx, mut gen_rx) = mpsc::unbounded_channel();
        rank.submit("queued".into(), vec![1, 2, 3], 4, gen_tx);
        let mut forwarders = JoinSet::new();
        let handle = forwarders.spawn(async move { while gen_rx.recv().await.is_some() {} });
        let mut live = HashMap::from([("queued".to_string(), 1u64)]);
        let mut inflight = HashMap::from([("queued".to_string(), handle)]);

        let _ = rank.engine.reset_prefix_cache(false).await;
        assert_eq!(rank.engine.in_flight(), 1);

        cancel_live("queued", &mut live, &mut inflight, Some(&rank));
        while forwarders.join_next().await.is_some() {}
        let _ = rank.engine.reset_prefix_cache(false).await;

        assert_eq!(rank.engine.in_flight(), 0);
        assert_eq!(rank.engine.load().num_waiting_reqs, 0);
        rank.retire();
    }

    #[tokio::test]
    async fn forward_realistic_signals_premature_eof_for_live_request_only() {
        let cfg = Config {
            realistic: true,
            ..Config::default()
        };
        let rank = RealisticRank::new(&cfg, "zmq:unit-eof");
        let (out_tx, mut out_rx) = mpsc::channel(4);

        let (gen_tx, gen_rx) = mpsc::unbounded_channel();
        drop(gen_tx);
        let eof_job = Job {
            idx: 1,
            seq: 7,
            rid: "stranded".into(),
            prompt: 4,
            max_new: 2,
        };
        let res = forward_realistic(
            eof_job,
            rank.clone(),
            gen_rx,
            out_tx.clone(),
            InFlight::enter(),
        )
        .await;
        assert_eq!(res, Some(("stranded".into(), 7)));
        let live = HashMap::from([("stranded".to_string(), 7u64)]);
        assert_eq!(
            live_engine_eof(Ok(res.clone()), &live),
            Some("stranded".into())
        );
        let superseded = HashMap::from([("stranded".to_string(), 8u64)]);
        assert_eq!(live_engine_eof(Ok(res), &superseded), None);

        let (done_tx, done_rx) = mpsc::unbounded_channel();
        let _ = done_tx.send(crate::engine::GenEvent::Done {
            finish_reason: "length",
            prompt_tokens: 4,
            completion_tokens: 0,
            cached_tokens: 0,
            scheduling: Vec::new(),
        });
        drop(done_tx);
        let ok_job = Job {
            idx: 1,
            seq: 9,
            rid: "finished".into(),
            prompt: 4,
            max_new: 0,
        };
        let done_res =
            forward_realistic(ok_job, rank.clone(), done_rx, out_tx, InFlight::enter()).await;
        assert_eq!(done_res, None);
        assert!(out_rx.recv().await.is_some());
        rank.retire();
    }

    #[tokio::test]
    async fn premature_engine_eof_sends_engine_core_dead_sentinel() {
        use std::time::Duration;

        use engine_zmq_client::{
            connect_handshake,
            protocol::{
                tokenspeed::{
                    output::SlimOutputLayout, request::TokenizedGenerateReqInput,
                    sampling::SamplingParams as TokenSpeedSamplingParams, TokenSpeedProtocol,
                },
                EngineProtocol,
            },
            transport::send_message,
        };
        use tempfile::TempDir;
        use tokio::{sync::oneshot, time::timeout};
        use zeromq::SocketRecv;

        const HANDSHAKE_BOUND: Duration = Duration::from_secs(15);
        const DEAD_BOUND: Duration = Duration::from_secs(5);

        let dir = TempDir::new().expect("tempdir");
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let idx = 297u32;
        let name = format!("zmq:{idx}");
        let cfg = Arc::new(Config {
            realistic: true,
            zmq_wire: crate::config::ZmqWire::TokenSpeed,
            zmq_count: 1,
            zmq_start_index: idx,
            context_length: 4096,
            output_tokens: 4,
            model_id: "mock-ts-eof".into(),
            engine: crate::engine::EngineParams {
                block_size: 16,
                kv_capacity_tokens: 16 * 64,
                max_running: 4,
                pass_time_scale: 0.05,
                ..crate::engine::EngineParams::default()
            },
            ..Config::default()
        });
        let (_stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns one rank and awaits it before returning"
        )]
        let rank = tokio::spawn(run_rank_until(cfg, hs.clone(), idx, None, async move {
            let _ = stop_rx.await;
        }));

        let mut transport = timeout(
            HANDSHAKE_BOUND,
            connect_handshake(&hs, 1, &inp, &out, HANDSHAKE_BOUND),
        )
        .await
        .expect("handshake timeout")
        .expect("handshake ok");
        let engine_id = transport.engines[0].engine_id.clone();
        let layout = SlimOutputLayout::default();

        let mut sampling_params = TokenSpeedSamplingParams {
            max_new_tokens: Some(200_000),
            ..TokenSpeedSamplingParams::default()
        };
        sampling_params.normalize();
        let req = TokenizedGenerateReqInput {
            rid: "stranded".into(),
            input_ids: vec![1, 2, 3, 4],
            sampling_params,
            stream: true,
            ..TokenizedGenerateReqInput::default()
        };
        let (payload, aux) = TokenSpeedProtocol::encode_add(&req, &layout).expect("encode add");
        send_message(
            &mut transport.input_send,
            &engine_id,
            TokenSpeedProtocol::add_frame(),
            Bytes::from(payload),
            aux,
        )
        .await
        .expect("send add");

        let first_msg = timeout(HANDSHAKE_BOUND, transport.output_socket.recv())
            .await
            .expect("first token timeout")
            .expect("first token ok")
            .into_vec();
        let first = TokenSpeedProtocol::decode_batch(&first_msg, &layout).expect("decode first");
        assert_eq!(first.outputs[0].request_id.as_str(), "stranded");

        let engine = crate::engine::oracle_only_engines()
            .into_iter()
            .find(|e| e.name() == name)
            .expect("rank oracle-only engine");
        engine.stop_for_test();

        timeout(DEAD_BOUND, async {
            loop {
                let msg = transport
                    .output_socket
                    .recv()
                    .await
                    .expect("recv")
                    .into_vec();
                if msg.len() == 1 && msg[0].as_ref() == ENGINE_CORE_DEAD_SENTINEL {
                    return;
                }
            }
        })
        .await
        .expect(
            "rank must send ENGINE_CORE_DEAD on premature engine EOF instead of staying silent \
             and stranding the live request",
        );

        timeout(DEAD_BOUND, rank)
            .await
            .expect("rank must exit after ENGINE_CORE_DEAD")
            .expect("rank join");
    }

    #[tokio::test]
    async fn cancelled_rank_task_retires_from_oracle_and_list() {
        use std::time::Duration;

        use engine_zmq_client::{
            connect_handshake,
            protocol::tokenspeed::{
                request::TokenizedGenerateReqInput,
                sampling::SamplingParams as TokenSpeedSamplingParams,
            },
            TokenSpeedClient,
        };
        use futures::StreamExt;
        use tempfile::TempDir;
        use tokio::{sync::oneshot, time::timeout};

        const BOUND: Duration = Duration::from_secs(15);

        let dir0 = TempDir::new().expect("tempdir0");
        let dir1 = TempDir::new().expect("tempdir1");
        let ep = |d: &TempDir, name: &str| format!("ipc://{}", d.path().join(name).display());
        let (hs0, inp0, out0) = (
            ep(&dir0, "hs.sock"),
            ep(&dir0, "in.sock"),
            ep(&dir0, "out.sock"),
        );
        let (hs1, inp1, out1) = (
            ep(&dir1, "hs.sock"),
            ep(&dir1, "in.sock"),
            ep(&dir1, "out.sock"),
        );
        let (idx0, idx1) = (298u32, 299u32);
        let mk_cfg = |idx| {
            Arc::new(Config {
                realistic: true,
                zmq_wire: crate::config::ZmqWire::TokenSpeed,
                zmq_count: 1,
                zmq_start_index: idx,
                context_length: 4096,
                output_tokens: 4,
                model_id: "mock-ts-cancel".into(),
                engine: crate::engine::EngineParams {
                    block_size: 16,
                    kv_capacity_tokens: 16 * 64,
                    max_running: 4,
                    pass_time_scale: 0.05,
                    global_l3_blocks: 0,
                    ..crate::engine::EngineParams::default()
                },
                ..Config::default()
            })
        };

        let (_stop0_tx, stop0_rx) = oneshot::channel::<()>();
        let (stop1_tx, stop1_rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns two ranks and aborts/joins both before returning"
        )]
        let rank0 = tokio::spawn(run_rank_until(
            mk_cfg(idx0),
            hs0.clone(),
            idx0,
            None,
            async move {
                let _ = stop0_rx.await;
            },
        ));
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns two ranks and aborts/joins both before returning"
        )]
        let rank1 = tokio::spawn(run_rank_until(
            mk_cfg(idx1),
            hs1.clone(),
            idx1,
            None,
            async move {
                let _ = stop1_rx.await;
            },
        ));

        let t0 = timeout(BOUND, connect_handshake(&hs0, 1, &inp0, &out0, BOUND))
            .await
            .expect("hs0")
            .expect("hs0 ok");
        let t1 = timeout(BOUND, connect_handshake(&hs1, 1, &inp1, &out1, BOUND))
            .await
            .expect("hs1")
            .expect("hs1 ok");
        let c0 = TokenSpeedClient::new(t0);
        let c1 = TokenSpeedClient::new(t1);

        async fn run_one(client: &TokenSpeedClient, rid: &str, prompt: Vec<u32>) {
            let mut sp = TokenSpeedSamplingParams {
                max_new_tokens: Some(1),
                ..TokenSpeedSamplingParams::default()
            };
            sp.normalize();
            let req = TokenizedGenerateReqInput {
                rid: rid.into(),
                input_ids: prompt,
                sampling_params: sp,
                stream: true,
                ..TokenizedGenerateReqInput::default()
            };
            let mut s = client.submit(req).await.expect("submit");
            let mut finish = None;
            timeout(BOUND, async {
                while let Some(item) = s.next().await {
                    let out = item.expect("output ok");
                    if let Some(r) = out.finish_reason {
                        finish = Some(r);
                        break;
                    }
                }
            })
            .await
            .expect("stream timeout");
            assert_eq!(finish.as_deref(), Some("length"));
        }

        let prompt: Vec<u32> = (93_001..=93_017).collect();
        run_one(&c0, "cancel-warm", prompt.clone()).await;
        let name0 = format!("zmq:{idx0}");
        assert!(
            crate::engine::oracle_only_engines()
                .iter()
                .any(|e| e.name() == name0),
            "warmed rank0 must be listed in oracle_only_engines before cancellation"
        );

        rank0.abort();
        assert!(
            rank0.await.is_err_and(|err| err.is_cancelled()),
            "rank0 must be cancelled cleanly, not panic during teardown"
        );

        assert!(
            crate::engine::oracle_only_engines()
                .iter()
                .all(|e| e.name() != name0),
            "cancelled rank0 must be removed from oracle_only_engines by drop guard"
        );

        run_one(&c1, "cancel-peer-cold", prompt).await;
        let name1 = format!("zmq:{idx1}");
        let rec = crate::engine::records_since(0, usize::MAX)
            .into_iter()
            .find(|r| r.worker == name1 && r.request_id == "cancel-peer-cold")
            .expect("peer admission record");
        assert_eq!(rec.cached_tokens, 0);
        assert_eq!(
            rec.oracle_tokens, 0,
            "cancelled rank0 must no longer contribute cached prefixes to peer oracle_tokens"
        );

        let _ = stop1_tx.send(());
        timeout(BOUND, rank1)
            .await
            .expect("rank1 stop")
            .expect("rank1 join");
    }
}
