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
        num_gpu_blocks: if has_kv { p.capacity_blocks() } else { 0 },
        kv_cache_size_tokens: has_kv.then_some(p.kv_capacity_tokens),
        ..default_ready_response()
    }
}

fn slim_batch(
    idx: u32,
    rid: &str,
    tok: Option<u32>,
    reason: &str,
    prompt: u32,
    comp: u32,
) -> BatchTokenIDOutSlim {
    // `kv_total_pages == 0` makes TokenSpeedProtocol::decode_batch report `load: None`.
    BatchTokenIDOutSlim {
        rids: vec![FrameStr::from(rid.to_string())],
        output_ids: vec![tok.into_iter().collect()],
        finished_reasons: vec![reason.into()],
        prompt_tokens: vec![prompt],
        completion_tokens: vec![comp],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![Vec::new()],
        output_token_logprobs_idx: vec![Vec::new()],
        engine_index: idx,
        ..BatchTokenIDOutSlim::default()
    }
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
) {
    live.remove(rid);
    if let Some(handle) = inflight.remove(rid) {
        handle.abort();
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
                            cancel_live(&req.rid, &mut live, &mut inflight);
                            let b = slim_batch(idx, &req.rid, None, "abort", prompt, 0);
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
                        live.insert(rid.clone(), seq);
                        let (guard, c, tx, r) = (InFlight::enter(), Arc::clone(&cfg), out_tx.clone(), rid.clone());
                        let h = forwarders.spawn(async move {
                            let _guard = guard;
                            for i in 0..max_new {
                                if !c.gen_delay.is_zero() {
                                    tokio::time::sleep(c.gen_delay).await;
                                }
                                let tok = c.engine.output_prefix.get(i as usize).copied().unwrap_or(100 + i);
                                let b = slim_batch(idx, &r, Some(tok), "", prompt, i + 1);
                                if tx.send((seq, b)).await.is_err() {
                                    return;
                                }
                            }
                            let _ = tx.send((seq, slim_batch(idx, &r, None, "stop", prompt, max_new))).await;
                        });
                        if let Some(old) = inflight.insert(rid, h) {
                            old.abort();
                        }
                    }
                    Some(Inbound::Abort(rids)) => {
                        for rid in rids {
                            cancel_live(&rid, &mut live, &mut inflight);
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
            joined = forwarders.join_next(), if stopped || !forwarders.is_empty() => {
                if joined.is_none() {
                    break;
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
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else {
        forwarders.abort_all();
    }
    drop(output);
}
