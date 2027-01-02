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
        default_ready_response, hello_in_group, wait_for_endpoint, MockEngineInput,
        MockEngineOutput,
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
    engine::{GenEvent, PassBatch, PassLease, PassLoad, PassReceiver},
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
        num_gpu_blocks: p.reported_kv_pages(),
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

fn current_load_from_snapshot(
    snap_running_reqs: i32,
    snap_waiting_reqs: i32,
    snap_used_tokens: i32,
    block_size: u64,
    kv_total_pages: u64,
) -> PassLoad {
    if kv_total_pages == 0 {
        return PassLoad::default();
    }
    PassLoad {
        num_running: u64::try_from(snap_running_reqs).unwrap_or(0),
        num_waiting: u64::try_from(snap_waiting_reqs).unwrap_or(0),
        kv_active_pages: u64::try_from(snap_used_tokens)
            .unwrap_or(0)
            .div_ceil(block_size)
            .min(kv_total_pages),
        kv_total_pages,
    }
}

#[derive(Clone)]
struct RealisticRank {
    engine: crate::engine::Engine,
    block_size: u64,
    kv_total_pages: u64,
}

impl RealisticRank {
    fn new(cfg: &Config, name: &str) -> (Self, PassReceiver) {
        let params = cfg.engine_for(name);
        let block_size = u64::from(params.block_size.max(1));
        let kv_total_pages = params.reported_kv_pages();
        // Oracle-only: joins arrival oracle and /admin/reset, not fault/fleet hooks.
        let (engine, pass_rx) =
            crate::engine::Engine::spawn_oracle_only_for_pass(params, name.to_string());
        (
            Self {
                engine,
                block_size,
                kv_total_pages,
            },
            pass_rx,
        )
    }

    fn current_load(&self) -> PassLoad {
        let snap = self.engine.load();
        current_load_from_snapshot(
            snap.num_running_reqs,
            snap.num_waiting_reqs,
            snap.num_used_tokens,
            self.block_size,
            self.kv_total_pages,
        )
    }

    fn submit(
        &self,
        request_id: String,
        prompt_token_ids: Vec<u32>,
        max_new: u32,
        seq: u64,
        pass_rx: &PassReceiver,
    ) -> PassLease {
        self.engine
            .submit_for_pass(request_id, prompt_token_ids, max_new, seq, pass_rx)
    }

    fn abort(&self, rid: &str) {
        self.engine.abort(rid.to_string());
    }

    fn retire(&self) {
        self.engine.retire_from_oracle();
    }
}

struct LiveRealistic {
    rid: String,
    emitted: u32,
    _lease: PassLease,
    _guard: InFlight,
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

fn slim_batch_rows(idx: u32, rows: &[Row<'_>], load: PassLoad) -> BatchTokenIDOutSlim {
    // `kv_total_pages == 0` makes TokenSpeedProtocol::decode_batch report `load: None`.
    let n = rows.len();
    let mut rids = Vec::with_capacity(n);
    let mut output_ids = Vec::with_capacity(n);
    let mut finished_reasons = Vec::with_capacity(n);
    let mut prompt_tokens = Vec::with_capacity(n);
    let mut completion_tokens = Vec::with_capacity(n);
    let mut cached_tokens = Vec::with_capacity(n);
    for row in rows {
        rids.push(FrameStr::from(row.rid.to_string()));
        output_ids.push(row.tok.into_iter().collect());
        finished_reasons.push(row.reason.into());
        prompt_tokens.push(row.prompt);
        completion_tokens.push(row.comp);
        cached_tokens.push(row.cached);
    }
    BatchTokenIDOutSlim {
        rids,
        output_ids,
        finished_reasons,
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        output_token_logprobs_val: vec![Vec::new(); n],
        output_token_logprobs_idx: vec![Vec::new(); n],
        engine_index: idx,
        num_running: load.num_running,
        num_waiting: load.num_waiting,
        kv_active_pages: load.kv_active_pages,
        kv_total_pages: load.kv_total_pages,
        ..BatchTokenIDOutSlim::default()
    }
}

fn slim_batch(idx: u32, row: Row<'_>, load: PassLoad) -> BatchTokenIDOutSlim {
    slim_batch_rows(idx, &[row], load)
}

async fn forward_canned(
    job: Job,
    cfg: Arc<Config>,
    tx: mpsc::Sender<(u64, BatchTokenIDOutSlim)>,
    _guard: InFlight,
) {
    let load = PassLoad::default();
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
            return;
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
}

struct OwnedRow {
    rid: String,
    tok: Option<u32>,
    reason: &'static str,
    prompt: u32,
    comp: u32,
    cached: u32,
}

fn build_pass_batch(
    idx: u32,
    batch: PassBatch,
    live: &mut HashMap<String, u64>,
    realistic_live: &mut HashMap<u64, LiveRealistic>,
) -> Option<BatchTokenIDOutSlim> {
    let mut rows: Vec<OwnedRow> = Vec::with_capacity(batch.events.len());
    let mut row_by_seq: HashMap<u64, usize> = HashMap::with_capacity(batch.events.len());
    for (seq, ev) in batch.events {
        let Some(entry) = realistic_live.get_mut(&seq) else {
            continue;
        };
        match ev {
            GenEvent::Token {
                token_id,
                prompt_tokens,
                cached_tokens,
                ..
            } => {
                entry.emitted = entry.emitted.saturating_add(1);
                row_by_seq.insert(seq, rows.len());
                rows.push(OwnedRow {
                    rid: entry.rid.clone(),
                    tok: Some(token_id),
                    reason: "",
                    prompt: prompt_tokens,
                    comp: entry.emitted,
                    cached: cached_tokens,
                });
            }
            GenEvent::Done {
                finish_reason,
                prompt_tokens,
                completion_tokens,
                cached_tokens,
                ..
            } => {
                if let Some(entry) = realistic_live.remove(&seq) {
                    if live.get(&entry.rid) == Some(&seq) {
                        live.remove(&entry.rid);
                    }
                    if finish_reason == "abort" {
                        continue;
                    }
                    // Join a finishing request's final token and finish_reason into one row,
                    // matching TokenSpeed v0.1.1 generation_output_processor.py:1252-1277.
                    if let Some(&pos) = row_by_seq.get(&seq) {
                        let existing = &mut rows[pos];
                        existing.reason = finish_reason;
                        existing.prompt = prompt_tokens;
                        existing.comp = completion_tokens;
                        existing.cached = cached_tokens;
                    } else {
                        rows.push(OwnedRow {
                            rid: entry.rid,
                            tok: None,
                            reason: finish_reason,
                            prompt: prompt_tokens,
                            comp: completion_tokens,
                            cached: cached_tokens,
                        });
                    }
                }
            }
        }
    }
    if rows.is_empty() {
        return None;
    }
    let borrowed: Vec<Row<'_>> = rows
        .iter()
        .map(|r| Row {
            rid: &r.rid,
            tok: r.tok,
            reason: r.reason,
            prompt: r.prompt,
            comp: r.comp,
            cached: r.cached,
        })
        .collect();
    Some(slim_batch_rows(idx, &borrowed, batch.pass_load))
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
    realistic_live: &mut HashMap<u64, LiveRealistic>,
    realistic: Option<&RealisticRank>,
) {
    if let Some(seq) = live.remove(rid) {
        realistic_live.remove(&seq);
    }
    if let Some(handle) = inflight.remove(rid) {
        handle.abort();
    }
    if let Some(rank) = realistic {
        rank.abort(rid);
    }
}

trait RankInput {
    fn recv_frames(&mut self)
        -> impl Future<Output = engine_zmq_client::Result<Vec<Bytes>>> + Send;
}

trait RankOutput {
    fn send_frames(
        &mut self,
        frames: Vec<Bytes>,
    ) -> impl Future<Output = engine_zmq_client::Result<()>> + Send;
}

impl RankInput for MockEngineInput {
    fn recv_frames(
        &mut self,
    ) -> impl Future<Output = engine_zmq_client::Result<Vec<Bytes>>> + Send {
        MockEngineInput::recv_frames(self)
    }
}

impl RankOutput for MockEngineOutput {
    fn send_frames(
        &mut self,
        frames: Vec<Bytes>,
    ) -> impl Future<Output = engine_zmq_client::Result<()>> + Send {
        MockEngineOutput::send_frames(self, frames)
    }
}

async fn push_batch(
    idx: u32,
    output: &mut impl RankOutput,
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
        let (input, output) = mock.split();
        serve_connected(cfg, idx, &name, input, output, die_rx, shutdown).await;
    })
}

async fn serve_connected(
    cfg: Arc<Config>,
    idx: u32,
    name: &str,
    mut input: impl RankInput,
    mut output: impl RankOutput,
    mut die_rx: watch::Receiver<bool>,
    mut shutdown: Pin<&mut impl Future<Output = ()>>,
) {
    let counts = register_output_counts(name);
    let (out_tx, mut out_rx) = mpsc::channel::<(u64, BatchTokenIDOutSlim)>(OUTPUT_CHANNEL_CAPACITY);
    let (mut stopped, mut next_seq, mut dead, mut closed) = (false, 0u64, false, false);
    let (mut forwarders, mut inflight) = (JoinSet::new(), HashMap::<String, AbortHandle>::new());
    let mut live: HashMap<String, u64> = HashMap::new();
    let mut realistic_live: HashMap<u64, LiveRealistic> = HashMap::new();
    let (realistic, mut pass_rx) = if cfg.realistic {
        let (rank, rx) = RealisticRank::new(&cfg, name);
        (Some(rank), Some(rx))
    } else {
        (None, None)
    };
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
                            cancel_live(
                                &req.rid,
                                &mut live,
                                &mut inflight,
                                &mut realistic_live,
                                realistic.as_ref(),
                            );
                            let load = realistic
                                .as_ref()
                                .map_or_else(PassLoad::default, RealisticRank::current_load);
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
                            cancel_live(
                                &rid,
                                &mut live,
                                &mut inflight,
                                &mut realistic_live,
                                realistic.as_ref(),
                            );
                        }
                        live.insert(rid.clone(), seq);
                        let guard = InFlight::enter();
                        if let (Some(rank), Some(rx)) = (&realistic, &pass_rx) {
                            let lease = rank.submit(rid.clone(), req.input_ids, max_new, seq, rx);
                            realistic_live.insert(
                                seq,
                                LiveRealistic {
                                    rid,
                                    emitted: 0,
                                    _lease: lease,
                                    _guard: guard,
                                },
                            );
                        } else {
                            let job = Job {
                                idx,
                                seq,
                                rid: rid.clone(),
                                prompt,
                                max_new,
                            };
                            let h = forwarders.spawn(forward_canned(
                                job,
                                Arc::clone(&cfg),
                                out_tx.clone(),
                                guard,
                            ));
                            inflight.insert(rid, h);
                        }
                    }
                    Some(Inbound::Abort(rids)) => {
                        for rid in rids {
                            cancel_live(
                                &rid,
                                &mut live,
                                &mut inflight,
                                &mut realistic_live,
                                realistic.as_ref(),
                            );
                        }
                    }
                    None => {}
                },
            },
            pass = async {
                match pass_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            }, if pass_rx.is_some() => match pass {
                Some(batch) => {
                    if let Some(slim) = build_pass_batch(idx, batch, &mut live, &mut realistic_live) {
                        if !push_batch(idx, &mut output, &counts, &slim).await {
                            closed = true;
                            break;
                        }
                    }
                }
                None => {
                    // `RealisticRank` keeps the `Engine` handle alive for the whole loop, so
                    // `pass_rx` closing here is always a premature engine exit.
                    tracing::error!(
                        "zmq tokenspeed {idx}: realistic engine exited with {} live request(s)",
                        realistic_live.len()
                    );
                    dead = true;
                    break;
                }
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
            joined = forwarders.join_next(), if realistic.is_none() && (stopped || !forwarders.is_empty()) => {
                if joined.is_none() {
                    break;
                }
            }
            () = std::future::ready(()), if stopped && realistic.is_some() && realistic_live.is_empty() => {
                break;
            }
        }
    }

    if retire_live_rank(name, die_rx) {
        dead = true;
    }
    if dead {
        forwarders.abort_all();
        while forwarders.join_next().await.is_some() {}
        realistic_live.clear();
        drop(pass_rx);
        if let Some(rank) = &realistic {
            for rid in live.drain().map(|(id, _)| id) {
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
        drop(pass_rx);
        if let Some(rank) = &realistic {
            rank.retire();
        }
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else {
        forwarders.abort_all();
        realistic_live.clear();
        drop(pass_rx);
        if let Some(rank) = &realistic {
            for rid in live.drain().map(|(id, _)| id) {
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
    fn current_load_zero_kv_pages_returns_all_zeros() {
        assert_eq!(
            current_load_from_snapshot(3, 2, 64, 16, 0),
            PassLoad::default()
        );
    }

    #[test]
    fn current_load_reports_snapshot_pages_and_clamps_to_total() {
        assert_eq!(
            current_load_from_snapshot(0, 0, 0, 16, 64),
            PassLoad {
                num_running: 0,
                num_waiting: 0,
                kv_active_pages: 0,
                kv_total_pages: 64,
            }
        );
        assert_eq!(
            current_load_from_snapshot(1, 2, 80, 16, 4),
            PassLoad {
                num_running: 1,
                num_waiting: 2,
                kv_active_pages: 4,
                kv_total_pages: 4,
            }
        );
    }

    #[tokio::test]
    async fn cancel_live_aborts_waiting_request_in_engine_immediately() {
        let cfg = Config {
            realistic: true,
            ..Config::default()
        };
        let (rank, _pass_rx) = RealisticRank::new(&cfg, "zmq:unit-abort");
        rank.engine.pause();

        let lease = rank.submit("queued".into(), vec![1, 2, 3], 4, 1, &_pass_rx);
        let mut live = HashMap::from([("queued".to_string(), 1u64)]);
        let mut inflight = HashMap::new();
        let mut realistic_live = HashMap::from([(
            1u64,
            LiveRealistic {
                rid: "queued".into(),
                emitted: 0,
                _lease: lease,
                _guard: InFlight::enter(),
            },
        )]);

        let _ = rank.engine.reset_prefix_cache(false).await;
        assert_eq!(rank.engine.in_flight(), 1);

        cancel_live(
            "queued",
            &mut live,
            &mut inflight,
            &mut realistic_live,
            Some(&rank),
        );
        let _ = rank.engine.reset_prefix_cache(false).await;

        assert!(live.is_empty() && realistic_live.is_empty());
        assert_eq!(rank.engine.in_flight(), 0);
        assert_eq!(rank.engine.load().num_waiting_reqs, 0);
        rank.retire();
    }

    #[test]
    fn build_pass_batch_joins_finishing_rows_skips_dropped_and_drops_abort_done() {
        let mut live = HashMap::from([
            ("fin".to_string(), 1u64),
            ("cont".to_string(), 2u64),
            ("zero".to_string(), 3u64),
            ("aborted".to_string(), 4u64),
        ]);
        let dummy_lease = PassLease::dummy_for_test;
        let mut realistic_live = HashMap::from([
            (
                1u64,
                LiveRealistic {
                    rid: "fin".into(),
                    emitted: 0,
                    _lease: dummy_lease(),
                    _guard: InFlight::enter(),
                },
            ),
            (
                2u64,
                LiveRealistic {
                    rid: "cont".into(),
                    emitted: 1,
                    _lease: dummy_lease(),
                    _guard: InFlight::enter(),
                },
            ),
            (
                3u64,
                LiveRealistic {
                    rid: "zero".into(),
                    emitted: 0,
                    _lease: dummy_lease(),
                    _guard: InFlight::enter(),
                },
            ),
            (
                4u64,
                LiveRealistic {
                    rid: "aborted".into(),
                    emitted: 0,
                    _lease: dummy_lease(),
                    _guard: InFlight::enter(),
                },
            ),
        ]);
        let load = PassLoad {
            num_running: 3,
            num_waiting: 1,
            kv_active_pages: 5,
            kv_total_pages: 64,
        };
        let batch = PassBatch {
            events: vec![
                // Dropped/stale seq 99 is skipped silently.
                (
                    99,
                    GenEvent::Token {
                        token_id: 999,
                        prompt_tokens: 4,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    1,
                    GenEvent::Token {
                        token_id: 101,
                        prompt_tokens: 4,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    2,
                    GenEvent::Token {
                        token_id: 202,
                        prompt_tokens: 6,
                        cached_tokens: 2,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    1,
                    GenEvent::Done {
                        finish_reason: "length",
                        prompt_tokens: 4,
                        completion_tokens: 1,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    3,
                    GenEvent::Done {
                        finish_reason: "length",
                        prompt_tokens: 5,
                        completion_tokens: 0,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    4,
                    GenEvent::Done {
                        finish_reason: "abort",
                        prompt_tokens: 4,
                        completion_tokens: 1,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
            ],
            pass_load: load,
        };

        let slim = build_pass_batch(7, batch, &mut live, &mut realistic_live)
            .expect("live pass must emit one batch");
        assert_eq!(slim.engine_index, 7);
        assert_eq!(
            (
                slim.num_running,
                slim.num_waiting,
                slim.kv_active_pages,
                slim.kv_total_pages,
            ),
            (3, 1, 5, 64)
        );
        let rids: Vec<&str> = slim.rids.iter().map(FrameStr::as_str).collect();
        assert_eq!(rids, vec!["fin", "cont", "zero"]);
        assert_eq!(slim.output_ids, vec![vec![101], vec![202], vec![]]);
        assert_eq!(slim.finished_reasons, vec!["length", "", "length"]);
        assert_eq!(slim.prompt_tokens, vec![4, 6, 5]);
        assert_eq!(slim.completion_tokens, vec![1, 2, 0]);
        assert_eq!(slim.cached_tokens, vec![0, 2, 0]);
        assert!(live.contains_key("cont") && live.len() == 1);
        assert!(realistic_live.contains_key(&2) && realistic_live.len() == 1);

        // Pass whose events all belong to dropped requests sends nothing.
        let dropped_only = PassBatch {
            events: vec![(
                99,
                GenEvent::Token {
                    token_id: 1,
                    prompt_tokens: 4,
                    cached_tokens: 0,
                    scheduling: Vec::new(),
                },
            )],
            pass_load: load,
        };
        assert!(build_pass_batch(7, dropped_only, &mut live, &mut realistic_live).is_none());

        // Pass containing only an abort Done sends nothing.
        live.insert("ab2".into(), 5);
        realistic_live.insert(
            5,
            LiveRealistic {
                rid: "ab2".into(),
                emitted: 0,
                _lease: dummy_lease(),
                _guard: InFlight::enter(),
            },
        );
        let abort_only = PassBatch {
            events: vec![(
                5,
                GenEvent::Done {
                    finish_reason: "abort",
                    prompt_tokens: 4,
                    completion_tokens: 0,
                    cached_tokens: 0,
                    scheduling: Vec::new(),
                },
            )],
            pass_load: load,
        };
        assert!(build_pass_batch(7, abort_only, &mut live, &mut realistic_live).is_none());
        assert!(!live.contains_key("ab2") && !realistic_live.contains_key(&5));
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

    use engine_zmq_client::protocol::tokenspeed::output::SlimOutputLayout;
    use tokio::sync::oneshot;

    const WIRE_BOUND: std::time::Duration = std::time::Duration::from_secs(15);

    struct WireTestRank {
        _dir: tempfile::TempDir,
        t: engine_zmq_client::transport::ConnectedTransport,
        eid: EngineId,
        layout: SlimOutputLayout,
        engine: crate::engine::Engine,
        stop_tx: oneshot::Sender<()>,
        rank: tokio::task::JoinHandle<()>,
    }

    fn ts_test_req(rid: &str, ids: Vec<u32>, max_new: u32) -> TokenizedGenerateReqInput {
        use engine_zmq_client::protocol::tokenspeed::sampling::SamplingParams;
        let mut sp = SamplingParams {
            max_new_tokens: Some(max_new),
            ..SamplingParams::default()
        };
        sp.normalize();
        TokenizedGenerateReqInput {
            rid: rid.into(),
            input_ids: ids,
            sampling_params: sp,
            stream: true,
            ..TokenizedGenerateReqInput::default()
        }
    }

    fn wire_test_cfg(
        idx: u32,
        max_running: usize,
        kv_pages: u64,
        prefix_cache: bool,
    ) -> Arc<Config> {
        Arc::new(Config {
            realistic: true,
            zmq_wire: crate::config::ZmqWire::TokenSpeed,
            zmq_count: 1,
            zmq_start_index: idx,
            context_length: 4096,
            output_tokens: 4,
            model_id: "mock-ts-pass-load".into(),
            engine: crate::engine::EngineParams {
                block_size: 16,
                kv_capacity_tokens: 16 * kv_pages,
                max_running,
                max_batched_tokens: 256,
                prefix_cache,
                pass_time_scale: 0.05,
                global_l3_blocks: 0,
                ..crate::engine::EngineParams::default()
            },
            ..Config::default()
        })
    }

    impl WireTestRank {
        #[expect(
            clippy::disallowed_methods,
            reason = "test helper spawns one rank and awaits it in stop()"
        )]
        async fn start(idx: u32, cfg: Arc<Config>) -> Self {
            use engine_zmq_client::{
                connect_handshake, protocol::tokenspeed::output::SlimOutputLayout,
            };
            use tokio::{sync::oneshot, time::timeout};

            let dir = tempfile::TempDir::new().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            let rank = tokio::spawn(run_rank_until(cfg, hs.clone(), idx, None, async move {
                let _ = stop_rx.await;
            }));
            let t = timeout(
                WIRE_BOUND,
                connect_handshake(&hs, 1, &inp, &out, WIRE_BOUND),
            )
            .await
            .expect("hs timeout")
            .expect("hs ok");
            let eid = t.engines[0].engine_id.clone();
            let name = format!("zmq:{idx}");
            let engine = timeout(WIRE_BOUND, async {
                loop {
                    if let Some(e) = crate::engine::oracle_only_engines()
                        .into_iter()
                        .find(|e| e.name() == name)
                    {
                        return e;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("oracle-only engine registered");
            Self {
                _dir: dir,
                t,
                eid,
                layout: SlimOutputLayout::default(),
                engine,
                stop_tx,
                rank,
            }
        }

        async fn add(&mut self, rid: &str, ids: Vec<u32>, max_new: u32) {
            use engine_zmq_client::{
                protocol::{tokenspeed::TokenSpeedProtocol, EngineProtocol},
                transport::send_message,
            };
            use tokio::time::timeout;
            let (p, a) =
                TokenSpeedProtocol::encode_add(&ts_test_req(rid, ids, max_new), &self.layout)
                    .expect("encode add");
            timeout(
                WIRE_BOUND,
                send_message(
                    &mut self.t.input_send,
                    &self.eid,
                    TokenSpeedProtocol::add_frame(),
                    Bytes::from(p),
                    a,
                ),
            )
            .await
            .expect("send add timeout")
            .expect("send add");
        }

        async fn abort(&mut self, rid: &str) {
            use engine_zmq_client::{
                protocol::{tokenspeed::TokenSpeedProtocol, EngineProtocol},
                transport::send_message,
            };
            use tokio::time::timeout;
            let p = TokenSpeedProtocol::encode_abort(rid).expect("encode abort");
            timeout(
                WIRE_BOUND,
                send_message(
                    &mut self.t.input_send,
                    &self.eid,
                    TokenSpeedProtocol::abort_frame(),
                    Bytes::from(p),
                    Vec::new(),
                ),
            )
            .await
            .expect("send abort timeout")
            .expect("send abort");
        }

        async fn wait_in_flight(&self, want: usize) {
            use tokio::time::timeout;
            timeout(WIRE_BOUND, async {
                loop {
                    let _ = self.engine.reset_prefix_cache(false).await;
                    if self.engine.in_flight() == want {
                        return;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("engine in_flight fence");
        }

        async fn recv_raw_batch(
            &mut self,
        ) -> (Vec<(String, usize, u32, String)>, (u64, u64, u64, u64)) {
            use tokio::time::timeout;
            use zeromq::SocketRecv;
            let msg = timeout(WIRE_BOUND, self.t.output_socket.recv())
                .await
                .expect("recv timeout")
                .expect("recv ok")
                .into_vec();
            let raw: rmpv::Value = rmp_serde::from_slice(&msg[0]).expect("raw msgpack");
            let arr = raw.as_array().expect("positional array");
            use std::collections::HashSet;

            let rids = arr[1].as_array().expect("rids");
            let out_ids = arr[2].as_array().expect("output_ids");
            let reasons = arr[3].as_array().expect("reasons");
            let comps = arr[5].as_array().expect("comps");
            let mut seen_rids = HashSet::with_capacity(rids.len());
            let rows = (0..rids.len())
                .map(|i| {
                    let rid = rids[i].as_str().expect("rid").to_string();
                    assert!(
                        seen_rids.insert(rid.clone()),
                        "duplicate request id {rid} in a single BatchTokenIDOutSlim"
                    );
                    (
                        rid,
                        out_ids[i].as_array().expect("toks").len(),
                        comps[i].as_u64().expect("comp") as u32,
                        reasons[i].as_str().expect("reason").to_string(),
                    )
                })
                .collect();
            let tail = (
                arr[10].as_u64().expect("num_running"),
                arr[11].as_u64().expect("num_waiting"),
                arr[12].as_u64().expect("kv_active_pages"),
                arr[13].as_u64().expect("kv_total_pages"),
            );
            (rows, tail)
        }

        async fn stop(self) {
            use tokio::time::timeout;
            let _ = self.stop_tx.send(());
            timeout(WIRE_BOUND, self.rank)
                .await
                .expect("rank stop")
                .expect("rank join");
        }
    }

    #[tokio::test]
    async fn paused_wire_shared_prefix_multi_finish_packs_one_message_per_pass() {
        let mut r = WireTestRank::start(300, wire_test_cfg(300, 2, 64, true)).await;
        r.engine.pause();
        let mut pa: Vec<u32> = (1..=16).collect();
        pa.extend(101..=114);
        let mut pb: Vec<u32> = (1..=16).collect();
        pb.extend(201..=214);
        r.add("sp-a", pa, 2).await;
        r.add("sp-b", pb, 2).await;
        r.wait_in_flight(2).await;
        r.engine.resume();

        let (rows1, tail1) = r.recv_raw_batch().await;
        assert_eq!(tail1, (2, 0, 3, 64));
        assert_eq!(
            rows1,
            vec![
                ("sp-a".into(), 1, 1, String::new()),
                ("sp-b".into(), 1, 1, String::new()),
            ]
        );
        let (rows2, tail2) = r.recv_raw_batch().await;
        assert_eq!(tail2, (2, 0, 3, 64));
        assert_eq!(
            rows2,
            vec![
                ("sp-a".into(), 1, 2, "length".into()),
                ("sp-b".into(), 1, 2, "length".into()),
            ]
        );
        r.stop().await;
    }

    #[tokio::test]
    async fn paused_wire_shared_passes_count_messages_and_rows_exactly() {
        let idx = 314u32;
        let name = format!("zmq:{idx}");
        let mut r = WireTestRank::start(idx, wire_test_cfg(idx, 2, 64, false)).await;
        r.engine.pause();
        r.add("cnt-a", (1..=14).collect(), 2).await;
        r.add("cnt-b", (101..=114).collect(), 2).await;
        r.wait_in_flight(2).await;
        // Request updates `in_flight` without publishing `load()`; reset forces a fresh snapshot.
        assert!(r.engine.reset_prefix_cache(false).await);
        let pre = r.engine.load();
        assert_eq!(
            (
                r.engine.in_flight(),
                pre.num_running_reqs,
                pre.num_waiting_reqs,
            ),
            (2, 0, 2),
            "both requests must be queued in the paused engine before resume"
        );
        let counts = crate::zmq::rank_output_counts(&name).expect("rank output counts");
        assert_eq!(
            counts.read(),
            (0, 0),
            "no batch may be pushed while the engine is paused"
        );
        r.engine.resume();

        let (mut a_done, mut b_done) = (false, false);
        tokio::time::timeout(WIRE_BOUND, async {
            while !(a_done && b_done) {
                let (rows, _) = r.recv_raw_batch().await;
                for (rid, _, _, reason) in rows {
                    match (rid.as_str(), reason.as_str()) {
                        ("cnt-a", "") | ("cnt-b", "") => {}
                        ("cnt-a", "length") => {
                            assert!(!a_done, "duplicate finish for cnt-a");
                            a_done = true;
                        }
                        ("cnt-b", "length") => {
                            assert!(!b_done, "duplicate finish for cnt-b");
                            b_done = true;
                        }
                        (other_rid, other_reason) => {
                            panic!("unexpected row (rid={other_rid}, reason={other_reason:?})")
                        }
                    }
                }
            }
        })
        .await
        .expect("both requests must finish within WIRE_BOUND");

        r.stop().await;
        assert_eq!(
            counts.read(),
            (2, 4),
            "two shared passes of two rows each must record 2 batch messages and 4 output rows"
        );
    }

    #[tokio::test]
    async fn paused_wire_finish_with_queued_waiter_reports_waiting_then_zero() {
        let mut r = WireTestRank::start(301, wire_test_cfg(301, 1, 64, false)).await;
        r.engine.pause();
        r.add("w-a", (1..=14).collect(), 1).await;
        r.wait_in_flight(1).await;
        r.add("w-b", (101..=114).collect(), 1).await;
        r.wait_in_flight(2).await;
        r.engine.resume();

        let (rows1, tail1) = r.recv_raw_batch().await;
        assert_eq!(rows1, vec![("w-a".into(), 1, 1, "length".into())]);
        assert_eq!(tail1, (1, 1, 1, 64));
        let (rows2, tail2) = r.recv_raw_batch().await;
        assert_eq!(rows2, vec![("w-b".into(), 1, 1, "length".into())]);
        assert_eq!(tail2, (1, 0, 1, 64));
        r.stop().await;
    }

    #[tokio::test]
    async fn paused_wire_preemption_reports_evicted_waiter_per_pass() {
        let mut r = WireTestRank::start(302, wire_test_cfg(302, 2, 2, false)).await;
        r.engine.pause();
        r.add("p-a", (1..=14).collect(), 3).await;
        r.wait_in_flight(1).await;
        r.add("p-b", (101..=114).collect(), 3).await;
        r.wait_in_flight(2).await;
        r.engine.resume();

        // Passes 1 & 2: both run in one 2-row message -> (2, 0, 2, 2).
        let (rows1, tail1) = r.recv_raw_batch().await;
        assert_eq!(tail1, (2, 0, 2, 2));
        assert_eq!(
            rows1,
            vec![
                ("p-a".into(), 1, 1, String::new()),
                ("p-b".into(), 1, 1, String::new()),
            ]
        );
        let (rows2, tail2) = r.recv_raw_batch().await;
        assert_eq!(tail2, (2, 0, 2, 2));
        assert_eq!(
            rows2,
            vec![
                ("p-a".into(), 1, 2, String::new()),
                ("p-b".into(), 1, 2, String::new()),
            ]
        );
        // Pass 3: p-a grows to 17 tokens, preempts p-b, and finishes -> (1, 1, 2, 2).
        let (rows3, tail3) = r.recv_raw_batch().await;
        assert_eq!(rows3, vec![("p-a".into(), 1, 3, "length".into())]);
        assert_eq!(tail3, (1, 1, 2, 2));
        // Pass 4: p-b resumes and finishes alone -> (1, 0, 2, 2).
        let (rows4, tail4) = r.recv_raw_batch().await;
        assert_eq!(rows4, vec![("p-b".into(), 1, 3, "length".into())]);
        assert_eq!(tail4, (1, 0, 2, 2));
        r.stop().await;
    }

    #[tokio::test]
    async fn paused_wire_force_reserve_clamps_active_pages_to_total() {
        let mut r = WireTestRank::start(303, wire_test_cfg(303, 1, 1, false)).await;
        r.add("clamp", (1..=14).collect(), 3).await;
        let mut passes = Vec::new();
        for _ in 0..3 {
            passes.push(r.recv_raw_batch().await);
        }
        assert_eq!(
            passes,
            vec![
                (vec![("clamp".into(), 1, 1, String::new())], (1, 0, 1, 1)),
                (vec![("clamp".into(), 1, 2, String::new())], (1, 0, 1, 1)),
                (vec![("clamp".into(), 1, 3, "length".into())], (1, 0, 1, 1)),
            ]
        );
        r.stop().await;
    }

    #[tokio::test]
    async fn paused_wire_running_abort_is_silent_and_frees_peer_load() {
        let mut r = WireTestRank::start(304, wire_test_cfg(304, 2, 64, false)).await;
        r.engine.pause();
        r.add("ab-a", (1..=14).collect(), 50_000).await;
        r.add("ab-b", (101..=114).collect(), 2).await;
        r.wait_in_flight(2).await;
        r.engine.resume();

        let mut rows_b = Vec::new();
        tokio::time::timeout(WIRE_BOUND, async {
            while rows_b.len() < 2 {
                let (rows, tail) = r.recv_raw_batch().await;
                if let Some((_, toks, comp, reason)) =
                    rows.into_iter().find(|(id, ..)| id == "ab-b")
                {
                    rows_b.push((toks, comp, reason, tail));
                }
            }
        })
        .await
        .expect("ab-b must produce two rows within WIRE_BOUND");
        assert_eq!(
            rows_b,
            vec![
                (1, 1, String::new(), (2, 0, 2, 64)),
                (1, 2, "length".into(), (2, 0, 2, 64)),
            ]
        );

        r.engine.pause();
        r.add("ab-c", (201..=214).collect(), 2).await;
        r.wait_in_flight(2).await;
        r.abort("ab-a").await;
        r.wait_in_flight(1).await;
        r.engine.resume();

        let mut rows_c = Vec::new();
        tokio::time::timeout(WIRE_BOUND, async {
            while rows_c.len() < 2 {
                let (rows, tail) = r.recv_raw_batch().await;
                for (rid, toks, comp, reason) in rows {
                    assert_ne!(
                        reason, "abort",
                        "client Abort on TokenSpeed must emit no abort row (got rid={rid})"
                    );
                    if rid == "ab-c" {
                        rows_c.push((toks, comp, reason, tail));
                    }
                }
            }
        })
        .await
        .expect("ab-c must produce two rows within WIRE_BOUND");
        assert_eq!(
            rows_c,
            vec![
                (1, 1, String::new(), (1, 0, 1, 64)),
                (1, 2, "length".into(), (1, 0, 1, 64)),
            ]
        );
        r.stop().await;
    }

    #[tokio::test]
    async fn tokenspeed_client_reconciles_simultaneous_finishes_and_silent_aborts() {
        use std::time::Duration;

        use engine_zmq_client::{connect_handshake, connector::IdleAging, TokenSpeedClient};
        use futures::StreamExt;
        use tokio::{sync::oneshot, time::timeout};

        async fn start_client_rank(
            idx: u32,
            decode_base_ms: f64,
        ) -> (
            tempfile::TempDir,
            TokenSpeedClient,
            EngineId,
            crate::engine::Engine,
            oneshot::Sender<()>,
            tokio::task::JoinHandle<()>,
        ) {
            let dir = tempfile::TempDir::new().expect("tempdir");
            let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
            let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
            let cfg = Arc::new(Config {
                realistic: true,
                zmq_wire: crate::config::ZmqWire::TokenSpeed,
                zmq_count: 1,
                zmq_start_index: idx,
                context_length: 4096,
                output_tokens: 4,
                model_id: "mock-ts-reconcile".into(),
                engine: crate::engine::EngineParams {
                    block_size: 16,
                    kv_capacity_tokens: 16 * 64,
                    max_running: 4,
                    max_batched_tokens: 256,
                    timing: crate::engine::TimingModel::Linear {
                        prefill_tps: 1e9,
                        decode_base_ms,
                        decode_per_req_ms: 0.0,
                    },
                    ..crate::engine::EngineParams::default()
                },
                ..Config::default()
            });
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            #[expect(
                clippy::disallowed_methods,
                reason = "test spawns one rank per case and awaits it before returning"
            )]
            let rank = tokio::spawn(run_rank_until(cfg, hs.clone(), idx, None, async move {
                let _ = stop_rx.await;
            }));
            let transport = timeout(
                WIRE_BOUND,
                connect_handshake(&hs, 1, &inp, &out, WIRE_BOUND),
            )
            .await
            .expect("hs timeout")
            .expect("hs ok");
            let eid = transport.engines[0].engine_id.clone();
            let client = TokenSpeedClient::new(transport);
            let name = format!("zmq:{idx}");
            let engine = timeout(WIRE_BOUND, async {
                loop {
                    if let Some(e) = crate::engine::oracle_only_engines()
                        .into_iter()
                        .find(|e| e.name() == name)
                    {
                        return e;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("oracle engine");
            (dir, client, eid, engine, stop_tx, rank)
        }

        async fn fence_in_flight(engine: &crate::engine::Engine, want: usize) {
            timeout(WIRE_BOUND, async {
                loop {
                    let _ = engine.reset_prefix_cache(false).await;
                    if engine.in_flight() == want {
                        return;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("in_flight fence");
        }

        // Case 1 (a): two requests finish in the same pass (no prior abort).
        {
            let idx = 305u32;
            let (_dir, client, _eid, engine, stop_tx, rank) = start_client_rank(idx, 5.0).await;
            engine.pause();
            let mut s1 = client
                .submit(ts_test_req("a1", vec![1, 2, 3, 4], 1))
                .await
                .expect("a1");
            let mut s2 = client
                .submit(ts_test_req("a2", vec![5, 6, 7, 8], 1))
                .await
                .expect("a2");
            fence_in_flight(&engine, 2).await;
            engine.resume();
            while let Some(item) = timeout(WIRE_BOUND, s1.next()).await.expect("a1 next") {
                item.expect("a1 ok");
            }
            while let Some(item) = timeout(WIRE_BOUND, s2.next()).await.expect("a2 next") {
                item.expect("a2 ok");
            }
            let sample = client
                .engine_load_sample(idx, IdleAging::ZeroWhileIdle)
                .expect("sample a");
            assert_eq!(sample.load.num_running, 0);
            assert_eq!(sample.load.num_waiting, 0);
            assert!((sample.load.kv_cache_usage - 2.0 / 64.0).abs() < 1e-9);
            assert_eq!(sample.load.active_kv_usage, Some(0.0));
            assert_eq!(sample.age, Duration::ZERO);
            let _ = stop_tx.send(());
            timeout(WIRE_BOUND, rank)
                .await
                .expect("stop")
                .expect("join");
        }

        // Case 2 (b): one request finishes in pass 1 while another continues.
        {
            let idx = 306u32;
            let (_dir, client, eid, engine, stop_tx, rank) = start_client_rank(idx, 5000.0).await;
            engine.pause();
            let mut s_short = client
                .submit(ts_test_req("b-short", vec![1, 2, 3, 4], 1))
                .await
                .expect("short");
            let mut s_long = client
                .submit(ts_test_req("b-long", vec![5, 6, 7, 8], 2))
                .await
                .expect("long");
            fence_in_flight(&engine, 2).await;
            engine.resume();
            while let Some(item) = timeout(WIRE_BOUND, s_short.next())
                .await
                .expect("short next")
            {
                item.expect("short ok");
            }
            let tok1 = timeout(WIRE_BOUND, s_long.next())
                .await
                .expect("long tok1 timeout")
                .expect("long tok1 item")
                .expect("long tok1 ok");
            assert_eq!(tok1.output_ids.len(), 1);
            let sample = client
                .engine_load_sample(idx, IdleAging::ZeroWhileIdle)
                .expect("sample b");
            assert_eq!(sample.load.num_running, 2);
            assert_eq!(sample.load.num_waiting, 0);
            assert!((sample.load.kv_cache_usage - 2.0 / 64.0).abs() < 1e-9);
            assert_eq!(sample.load.active_kv_usage, None);
            client.abort(&eid, "b-long").await.expect("abort long");
            drop(s_long);
            fence_in_flight(&engine, 0).await;
            let _ = stop_tx.send(());
            timeout(WIRE_BOUND, rank)
                .await
                .expect("stop")
                .expect("join");
        }

        // Case 3 (c1): silent abort A, then one request B finishes.
        {
            let idx = 307u32;
            let (_dir, client, eid, engine, stop_tx, rank) = start_client_rank(idx, 5000.0).await;
            let mut sa = client
                .submit(ts_test_req("c1-abort", vec![1, 2, 3, 4], 20))
                .await
                .expect("sa");
            let _ = timeout(WIRE_BOUND, sa.next())
                .await
                .expect("sa tok")
                .expect("sa item")
                .expect("sa ok");
            client.abort(&eid, "c1-abort").await.expect("abort a");
            drop(sa);
            fence_in_flight(&engine, 0).await;

            let mut sb = client
                .submit(ts_test_req("c1-finish", vec![5, 6, 7, 8], 1))
                .await
                .expect("sb");
            while let Some(item) = timeout(WIRE_BOUND, sb.next()).await.expect("sb next") {
                item.expect("sb ok");
            }
            let sample = client
                .engine_load_sample(idx, IdleAging::ZeroWhileIdle)
                .expect("sample c1");
            assert_eq!(sample.load.num_running, 0);
            assert_eq!(sample.load.num_waiting, 0);
            assert!((sample.load.kv_cache_usage - 1.0 / 64.0).abs() < 1e-9);
            assert_eq!(sample.load.active_kv_usage, Some(0.0));
            assert_eq!(sample.age, Duration::ZERO);
            let _ = stop_tx.send(());
            timeout(WIRE_BOUND, rank)
                .await
                .expect("stop")
                .expect("join");
        }

        // Case 4 (c2): silent abort A, then two requests B and C finish in the same pass.
        // One multi-row message lets connector.rs reconcile A (allowed_raw = 2 >= num_running = 2)
        // and confirm Idle (active_kv_usage = Some(0.0), age = ZERO).
        {
            let idx = 308u32;
            let (_dir, client, eid, engine, stop_tx, rank) = start_client_rank(idx, 5000.0).await;
            let mut sa = client
                .submit(ts_test_req("c2-abort", vec![1, 2, 3, 4], 20))
                .await
                .expect("sa");
            let _ = timeout(WIRE_BOUND, sa.next())
                .await
                .expect("sa tok")
                .expect("sa item")
                .expect("sa ok");
            client.abort(&eid, "c2-abort").await.expect("abort a");
            drop(sa);
            fence_in_flight(&engine, 0).await;

            engine.pause();
            let mut sb = client
                .submit(ts_test_req("c2-b", vec![5, 6, 7, 8], 1))
                .await
                .expect("sb");
            let mut sc = client
                .submit(ts_test_req("c2-c", vec![9, 10, 11, 12], 1))
                .await
                .expect("sc");
            fence_in_flight(&engine, 2).await;
            engine.resume();
            while let Some(item) = timeout(WIRE_BOUND, sb.next()).await.expect("sb next") {
                item.expect("sb ok");
            }
            while let Some(item) = timeout(WIRE_BOUND, sc.next()).await.expect("sc next") {
                item.expect("sc ok");
            }
            let sample = client
                .engine_load_sample(idx, IdleAging::ZeroWhileIdle)
                .expect("sample c2");
            assert_eq!(sample.load.num_running, 0);
            assert_eq!(sample.load.num_waiting, 0);
            assert!((sample.load.kv_cache_usage - 2.0 / 64.0).abs() < 1e-9);
            assert_eq!(
                sample.load.active_kv_usage,
                Some(0.0),
                "two simultaneous finishes after a silent abort must travel in one message so \
                 connector reconciles the pending abort and confirms idle"
            );
            assert_eq!(sample.age, Duration::ZERO);
            let _ = stop_tx.send(());
            timeout(WIRE_BOUND, rank)
                .await
                .expect("stop")
                .expect("join");
        }

        // Case 5 (c3): abort A beside an already-running request B that finishes later.
        {
            let idx = 309u32;
            let (_dir, client, eid, engine, stop_tx, rank) = start_client_rank(idx, 50.0).await;
            engine.pause();
            let mut sa = client
                .submit(ts_test_req("c3-abort", vec![1, 2, 3, 4], 200))
                .await
                .expect("sa");
            let mut sb = client
                .submit(ts_test_req("c3-finish", vec![5, 6, 7, 8], 6))
                .await
                .expect("sb");
            fence_in_flight(&engine, 2).await;
            engine.resume();
            let _ = timeout(WIRE_BOUND, sa.next())
                .await
                .expect("sa tok")
                .expect("sa item")
                .expect("sa ok");
            engine.pause();
            client.abort(&eid, "c3-abort").await.expect("abort a");
            drop(sa);
            fence_in_flight(&engine, 1).await;
            engine.resume();
            while let Some(item) = timeout(WIRE_BOUND, sb.next()).await.expect("sb next") {
                item.expect("sb ok");
            }
            let sample = client
                .engine_load_sample(idx, IdleAging::ZeroWhileIdle)
                .expect("sample c3");
            assert_eq!(sample.load.num_running, 0);
            assert_eq!(sample.load.num_waiting, 0);
            assert!((sample.load.kv_cache_usage - 1.0 / 64.0).abs() < 1e-9);
            assert_eq!(sample.load.active_kv_usage, None);
            let _ = stop_tx.send(());
            timeout(WIRE_BOUND, rank)
                .await
                .expect("stop")
                .expect("join");
        }
    }

    struct TestInput(mpsc::UnboundedReceiver<Vec<Bytes>>);

    impl RankInput for TestInput {
        async fn recv_frames(&mut self) -> engine_zmq_client::Result<Vec<Bytes>> {
            self.0.recv().await.ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "test input closed",
                ))
            })
        }
    }

    type SendHook = Box<dyn FnMut(&[Bytes]) + Send>;

    struct TestOutput {
        tx: mpsc::UnboundedSender<Vec<Bytes>>,
        on_send: Option<SendHook>,
    }

    impl TestOutput {
        fn new(tx: mpsc::UnboundedSender<Vec<Bytes>>) -> Self {
            Self { tx, on_send: None }
        }

        fn with_hook(
            tx: mpsc::UnboundedSender<Vec<Bytes>>,
            on_send: impl FnMut(&[Bytes]) + Send + 'static,
        ) -> Self {
            Self {
                tx,
                on_send: Some(Box::new(on_send)),
            }
        }
    }

    impl RankOutput for TestOutput {
        async fn send_frames(&mut self, frames: Vec<Bytes>) -> engine_zmq_client::Result<()> {
            if let Some(hook) = &mut self.on_send {
                hook(&frames);
            }
            self.tx.send(frames).map_err(|_| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "test output closed",
                ))
            })
        }
    }

    fn encode_add_frames(rid: &str, ids: Vec<u32>, max_new: u32) -> Vec<Bytes> {
        use engine_zmq_client::protocol::{tokenspeed::TokenSpeedProtocol, EngineProtocol};
        let layout = SlimOutputLayout::default();
        let (payload, aux) =
            TokenSpeedProtocol::encode_add(&ts_test_req(rid, ids, max_new), &layout)
                .expect("encode add");
        let mut frames = Vec::with_capacity(2 + aux.len());
        frames.push(TokenSpeedProtocol::add_frame());
        frames.push(Bytes::from(payload));
        frames.extend(aux);
        frames
    }

    #[tokio::test(start_paused = true)]
    async fn realistic_idle_shutdown_aborts_ready_add_before_exit() {
        use engine_zmq_client::protocol::{tokenspeed::TokenSpeedProtocol, EngineProtocol};

        let idx = 310u32;
        let name = format!("zmq:{idx}");
        let cfg = wire_test_cfg(idx, 4, 64, false);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);

        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        in_tx
            .send(encode_add_frames("idle-late", vec![10, 20, 30, 40, 50], 2))
            .expect("queue add");

        tokio::time::timeout(
            WIRE_BOUND,
            serve_connected(
                cfg,
                idx,
                &name,
                TestInput(in_rx),
                TestOutput::new(out_tx),
                die_rx,
                pin!(std::future::ready(())),
            ),
        )
        .await
        .expect("stopped idle rank must exit within WIRE_BOUND");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs.len(),
            1,
            "idle realistic rank must answer a ready Add with one abort row before exiting"
        );
        let layout = SlimOutputLayout::default();
        let batch = TokenSpeedProtocol::decode_batch(&msgs[0], &layout).expect("decode abort");
        assert_eq!(batch.outputs.len(), 1);
        let row = &batch.outputs[0];
        assert_eq!(row.request_id.as_str(), "idle-late");
        assert!(row.output_ids.is_empty());
        assert_eq!(row.finish_reason.as_deref(), Some("abort"));
        assert_eq!(row.prompt_tokens, 5);
        assert_eq!(row.completion_tokens, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn realistic_last_finish_aborts_queued_post_stop_add_before_exit() {
        use engine_zmq_client::protocol::{tokenspeed::TokenSpeedProtocol, EngineProtocol};

        let idx = 311u32;
        let name = format!("zmq:{idx}");
        let cfg = wire_test_cfg(idx, 4, 64, false);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);

        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        in_tx
            .send(encode_add_frames("live", vec![1, 2, 3, 4], 2))
            .expect("queue live");

        let mut stop_tx = Some(stop_tx);
        let late_in_tx = in_tx.clone();
        let mut sent_late = false;
        let output = TestOutput::with_hook(out_tx, move |frames| {
            let layout = SlimOutputLayout::default();
            let batch = TokenSpeedProtocol::decode_batch(frames, &layout).expect("decode hook");
            if let Some(row) = batch
                .outputs
                .iter()
                .find(|o| o.request_id.as_str() == "live")
            {
                if row.finish_reason.is_none() {
                    if let Some(tx) = stop_tx.take() {
                        let _ = tx.send(());
                    }
                } else if !sent_late {
                    sent_late = true;
                    let _ = late_in_tx.send(encode_add_frames("post-stop", vec![7, 8, 9], 1));
                }
            }
        });

        tokio::time::timeout(
            WIRE_BOUND,
            serve_connected(
                cfg,
                idx,
                &name,
                TestInput(in_rx),
                output,
                die_rx,
                pin!(async move {
                    let _ = stop_rx.await;
                }),
            ),
        )
        .await
        .expect("stopped rank must finish last live request and exit within WIRE_BOUND");
        drop(in_tx);

        let layout = SlimOutputLayout::default();
        let mut live_tokens = 0usize;
        let mut live_finish_idx = None;
        let mut post_stop_rows = Vec::new();
        let mut flat_idx = 0usize;
        while let Some(frames) = out_rx.recv().await {
            let batch = TokenSpeedProtocol::decode_batch(&frames, &layout).expect("decode batch");
            for row in batch.outputs {
                match row.request_id.as_str() {
                    "live" => {
                        live_tokens += row.output_ids.len();
                        assert_eq!(row.prompt_tokens, 4);
                        if row.finish_reason.is_some() {
                            assert_eq!(row.finish_reason.as_deref(), Some("length"));
                            assert_eq!(row.completion_tokens, 2);
                            assert!(live_finish_idx.replace(flat_idx).is_none());
                        }
                    }
                    "post-stop" => {
                        post_stop_rows.push((
                            flat_idx,
                            row.output_ids.len(),
                            row.finish_reason,
                            row.prompt_tokens,
                            row.completion_tokens,
                        ));
                    }
                    other => panic!("unexpected request id {other}"),
                }
                flat_idx += 1;
            }
        }
        let finish_idx = live_finish_idx.expect("live request must finish before exit");
        assert_eq!(live_tokens, 2);
        assert_eq!(
            post_stop_rows,
            vec![(finish_idx + 1, 0, Some("abort".to_string()), 3, 0)],
            "post-stop Add queued as the last live request finishes must get one abort row"
        );
    }

    #[tokio::test]
    async fn premature_engine_eof_when_idle_sends_engine_core_dead_sentinel() {
        let idx = 312u32;
        let name = format!("zmq:{idx}");
        let cfg = wire_test_cfg(idx, 4, 64, false);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);

        let (_in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let shutdown = pin!(std::future::pending::<()>());

        let kill_name = name.clone();
        tokio::time::timeout(WIRE_BOUND, async {
            tokio::join!(
                serve_connected(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    shutdown,
                ),
                async move {
                    loop {
                        if let Some(engine) = crate::engine::oracle_only_engines()
                            .into_iter()
                            .find(|e| e.name() == kill_name)
                        {
                            engine.stop_for_test();
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                    }
                }
            );
        })
        .await
        .expect("idle rank must exit on premature engine EOF within WIRE_BOUND");

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs,
            vec![vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]],
            "premature engine EOF while idle must still emit ENGINE_CORE_DEAD"
        );
    }

    #[tokio::test]
    async fn premature_engine_eof_when_stopped_and_drained_sends_engine_core_dead_sentinel() {
        let idx = 313u32;
        let name = format!("zmq:{idx}");
        let cfg = wire_test_cfg(idx, 4, 64, false);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);

        let (_in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        // Stop the engine task and wait for its command channel to drop before resolving
        // `shutdown`: iteration 1 takes `shutdown` (`stopped = true`), and iteration 2 sees
        // `pass_rx` already closed ahead of the drained-rank exit branch.
        let kill_name = name.clone();
        let shutdown = pin!(async move {
            let engine = loop {
                if let Some(e) = crate::engine::oracle_only_engines()
                    .into_iter()
                    .find(|e| e.name() == kill_name)
                {
                    break e;
                }
                tokio::time::sleep(std::time::Duration::from_millis(1)).await;
            };
            engine.stop_for_test();
            // FIFO behind `StopForTest`: returns `false` once `Engine::run` exits and drops `pass_tx`.
            assert!(!engine.reset_prefix_cache(false).await);
        });

        tokio::time::timeout(
            WIRE_BOUND,
            serve_connected(
                cfg,
                idx,
                &name,
                TestInput(in_rx),
                TestOutput::new(out_tx),
                die_rx,
                shutdown,
            ),
        )
        .await
        .expect("stopped drained rank must exit on premature engine EOF within WIRE_BOUND");

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs,
            vec![vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]],
            "premature engine EOF on a stopped, drained rank must still emit ENGINE_CORE_DEAD"
        );
    }

    #[tokio::test]
    async fn premature_engine_eof_with_delayed_batch_sends_engine_core_dead_before_overhead() {
        use std::time::Duration;

        use tokio::time::timeout;
        use zeromq::SocketRecv;

        let idx = 315u32;
        let mut cfg = (*wire_test_cfg(idx, 1, 64, false)).clone();
        cfg.engine.request_overhead_ms = 60_000.0;
        let mut r = WireTestRank::start(idx, Arc::new(cfg)).await;

        r.add("a", vec![1, 2, 3, 4], 200).await;
        r.add("b", vec![5, 6, 7, 8], 4).await;
        timeout(WIRE_BOUND, async {
            loop {
                let load = r.engine.load();
                if load.num_running_reqs == 1 && load.num_waiting_reqs == 1 {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("A must queue a delayed pass while B waits behind max_running = 1");

        let counts =
            crate::zmq::rank_output_counts(&format!("zmq:{idx}")).expect("rank output counts");
        assert!(
            r.engine.is_live(),
            "engine must still be live before explicit stop"
        );
        assert!(
            !r.rank.is_finished(),
            "rank task must still be running before explicit stop"
        );
        assert_eq!(r.engine.in_flight(), 2);
        assert_eq!(
            counts.read(),
            (0, 0),
            "delayed pass batch must not have been pushed before explicit stop"
        );

        r.engine.stop_for_test();
        let msg = timeout(WIRE_BOUND, r.t.output_socket.recv())
            .await
            .expect("rank must emit ENGINE_CORE_DEAD long before 60s overhead deadline")
            .expect("recv dead frame ok")
            .into_vec();
        assert_eq!(
            msg,
            vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)],
            "ended engine with delayed batch must emit only ENGINE_CORE_DEAD"
        );
        timeout(WIRE_BOUND, r.rank)
            .await
            .expect("rank must exit after ENGINE_CORE_DEAD")
            .expect("rank join");
        assert_eq!(
            counts.read(),
            (0, 0),
            "ended engine must emit only ENGINE_CORE_DEAD with zero batch messages"
        );
    }

    #[tokio::test]
    async fn tokenspeed_zmq_live_rank_takes_no_stated_load() {
        use engine_zmq_client::protocol::{
            tokenspeed::TokenSpeedProtocol, EngineLoad, EngineProtocol,
        };
        use tokio::time::timeout;
        use zeromq::SocketRecv;

        async fn run_one(r: &mut WireTestRank, rid: &str) -> EngineLoad {
            r.add(rid, (1..=14).collect(), 1).await;
            let frames = timeout(WIRE_BOUND, r.t.output_socket.recv())
                .await
                .expect("recv timeout")
                .expect("recv ok")
                .into_vec();
            let decoded =
                TokenSpeedProtocol::decode_batch(&frames, &r.layout).expect("decode batch");
            assert_eq!(decoded.outputs.len(), 1);
            let out = &decoded.outputs[0];
            assert_eq!(out.request_id.as_str(), rid);
            assert_eq!(
                out.finish_reason.as_deref(),
                Some("length"),
                "{rid}: expected normal length finish, not abort"
            );
            assert_eq!(
                out.output_ids.len(),
                1,
                "{rid}: expected 1 generated token before accepting load"
            );
            decoded.load.expect("realistic TokenSpeed load")
        }

        let idx = 6_003u32;
        let name = format!("zmq:{idx}");
        let mut r = WireTestRank::start(idx, wire_test_cfg(idx, 4, 64, false)).await;

        let before = run_one(&mut r, "ts-before").await;
        assert_eq!(
            (
                before.num_running,
                before.num_waiting,
                before.num_skipped_waiting
            ),
            (1, 0, 0)
        );
        assert!((before.kv_cache_usage - 1.0 / 64.0).abs() < 1e-9);

        // Live TokenSpeed ZMQ ranks do not register in stated_load, so POST /admin/load/{name}
        // answers 404 ("unknown worker") and the rank's emitted load does not change.
        assert_eq!(
            crate::stated_load::replace(
                &name,
                Some(serde_json::json!({
                    "num_waiting_reqs": 9,
                    "num_skipped_waiting_reqs": 4,
                })),
            ),
            Ok(None),
            "live TokenSpeed ZMQ rank {name} must not register in stated_load"
        );

        let after = run_one(&mut r, "ts-after").await;
        assert_eq!(after, before);
        r.stop().await;
    }
}
