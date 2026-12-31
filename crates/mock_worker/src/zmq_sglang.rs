use std::{
    collections::{BTreeMap, HashMap},
    future::Future,
    pin::{pin, Pin},
    sync::{atomic::Ordering, Arc},
};

use bytes::Bytes;
use engine_zmq_client::{
    codec::{decode_msgpack, dtype::ModelDtype, encode_msgpack, FrameStr, OpaqueValue},
    mock_engine::{
        default_ready_response, hello_in_group, wait_for_endpoint, MockEngine, MockEngineOutput,
    },
    protocol::{
        handshake::EngineCoreReadyResponse,
        sglang::{
            output::{BatchTokenIDSlimOutput, ControlReplySlim},
            request::{
                SglangRequestType, TokenizedGenerateReqInput, ENCODER_DISPATCH_ERROR_REQ_TAG,
                TOKENIZED_EMBEDDING_REQ_INPUT_TAG,
            },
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

const WIRE_VERSION: &str = "sglang-0.5.21";
const OUTPUT_CHANNEL_CAPACITY: usize = 64;

// Field orders of SGLang v0.5.21's six decoded positional structs, declaration
// order with base-class fields first (`zmq_msgpack.py::request_layouts`).
const LAYOUTS_0_5_21: &[(&str, &str)] = &[
    (
        "TokenizedGenerateReqInput",
        "rid http_worker_ipc input_text input_ids input_embeds mm_inputs token_type_ids \
         sampling_params return_logprob logprob_start_len top_logprobs_num token_ids_logprob \
         stream return_sampling_mask return_flat_raw_top_logprobs return_hidden_states \
         return_routed_experts routed_experts_start_len return_indexer_topk session_id \
         session_params lora_id custom_logit_processor positional_embed_overrides bootstrap_host \
         bootstrap_port bootstrap_room bootstrap_pair_key decode_tp_size routed_dp_rank \
         disagg_prefill_dp_rank routing_key require_reasoning priority extra_key no_logs \
         return_bytes return_entropy need_wait_for_mm_inputs num_items_assigned encoder_urls \
         multi_item_delimiter_indices token_indices_to_pool time_stats cache_salt kv_hints \
         pp_prefetch_ticketed sampling_logprobs_mode",
    ),
    (
        "TokenizedEmbeddingReqInput",
        "rid http_worker_ipc input_text input_ids mm_inputs token_type_ids sampling_params \
         lora_id positional_embed_overrides routed_dp_rank priority dimensions \
         return_pooled_hidden_states multi_item_delimiter_indices token_indices_to_pool time_stats",
    ),
    (
        "EncoderDispatchErrorReq",
        "rid http_worker_ipc error_msg error_code",
    ),
    (
        "SamplingParams",
        "max_new_tokens stop stop_token_ids stop_regex temperature top_p top_k min_p \
         frequency_penalty presence_penalty repetition_penalty min_new_tokens n beam_width \
         json_schema regex ebnf structural_tag ignore_eos skip_special_tokens \
         spaces_between_special_tokens no_stop_trim stream_interval logit_bias sampling_seed \
         custom_params stop_strs stop_regex_strs stop_str_max_len stop_regex_max_len \
         is_normalized ebnf_full_assistant",
    ),
    (
        "MultimodalProcessorOutput",
        "mm_items input_ids padded_input_ids im_token_id im_start_id im_end_id slice_start_id \
         slice_end_id video_token_id audio_token_id audio_start_id audio_end_id mrope_positions \
         mrope_position_delta vision_position_ids media_nums_per_sample visible_frame_counts \
         token_type_ids",
    ),
    (
        "MultimodalDataItem",
        "modality hash pad_value offsets format feature precomputed_embeddings \
         keep_device_embedding model_specific_data",
    ),
];

enum Inbound {
    Add(Box<TokenizedGenerateReqInput>),
    Reject {
        rid: String,
        message: String,
        status: Option<u16>,
    },
    Abort(Vec<String>),
    Control {
        call_id: i64,
        method: String,
    },
}

struct Row<'a> {
    rid: &'a str,
    tok: Option<u32>,
    reason: &'a str,
    message: Option<String>,
    status: Option<u16>,
    prompt: u32,
    comp: u32,
}

struct Job {
    idx: u32,
    seq: u64,
    rid: String,
    prompt: u32,
    max_new: u32,
    finish_reason: &'static str,
}

fn v0_5_21_layouts() -> BTreeMap<String, Vec<String>> {
    LAYOUTS_0_5_21
        .iter()
        .map(|(name, fields)| {
            (
                (*name).to_string(),
                fields.split_whitespace().map(str::to_string).collect(),
            )
        })
        .collect()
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
        positional_layouts: v0_5_21_layouts(),
        tensor_aux_frames: true,
        ..default_ready_response()
    }
}

fn slim_batch(idx: u32, row: Row<'_>) -> BatchTokenIDSlimOutput {
    // `kv_total_tokens == 0` makes SglangProtocol::decode_batch report `load: None`.
    BatchTokenIDSlimOutput {
        rids: vec![FrameStr::from(row.rid.to_string())],
        output_ids: vec![row.tok.into_iter().collect()],
        finished_reasons: vec![row.reason.into()],
        finished_messages: vec![row.message],
        finished_matched: vec![None],
        prompt_tokens: vec![row.prompt],
        completion_tokens: vec![row.comp],
        cached_tokens: vec![0],
        output_token_logprobs_val: vec![Vec::new()],
        output_token_logprobs_idx: vec![Vec::new()],
        engine_index: idx,
        finished_status: vec![row.status],
        ..BatchTokenIDSlimOutput::default()
    }
}

fn abort_batch(
    idx: u32,
    rid: &str,
    message: String,
    status: Option<u16>,
    prompt: u32,
) -> BatchTokenIDSlimOutput {
    slim_batch(
        idx,
        Row {
            rid,
            tok: None,
            reason: "abort",
            message: Some(message),
            status,
            prompt,
            comp: 0,
        },
    )
}

async fn forward_canned(
    job: Job,
    cfg: Arc<Config>,
    tx: mpsc::Sender<(u64, BatchTokenIDSlimOutput)>,
    _guard: InFlight,
) {
    if job.max_new == 0 {
        let done = Row {
            rid: &job.rid,
            tok: None,
            reason: job.finish_reason,
            message: None,
            status: None,
            prompt: job.prompt,
            comp: 0,
        };
        let _ = tx.send((job.seq, slim_batch(job.idx, done))).await;
        return;
    }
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
        let is_last = i + 1 == job.max_new;
        let row = Row {
            rid: &job.rid,
            tok: Some(tok),
            reason: if is_last { job.finish_reason } else { "" },
            message: None,
            status: None,
            prompt: job.prompt,
            comp: i + 1,
        };
        if tx.send((job.seq, slim_batch(job.idx, row))).await.is_err() {
            return;
        }
    }
}

fn classify_unparsed_add(idx: u32, body: &[u8], error: &Error) -> Option<Inbound> {
    if let Ok(rmpv::Value::Array(arr)) = decode_msgpack::<rmpv::Value>(body) {
        let tag = arr.first().and_then(rmpv::Value::as_str);
        if tag == Some(ENCODER_DISPATCH_ERROR_REQ_TAG) {
            tracing::debug!("zmq sglang {idx}: ignoring {ENCODER_DISPATCH_ERROR_REQ_TAG}");
            return None;
        }
        if let Some(rid) = arr.get(1).and_then(rmpv::Value::as_str) {
            let message = if tag == Some(TOKENIZED_EMBEDDING_REQ_INPUT_TAG) {
                "embeddings are not served yet on canned --zmq-wire sglang".to_string()
            } else {
                tracing::warn!(
                    "zmq sglang {idx}: rejecting malformed add for {rid} ({} bytes)",
                    body.len()
                );
                tracing::debug!(%error, "zmq sglang {idx}: malformed add decode error");
                "the scheduler could not decode the request".to_string()
            };
            return Some(Inbound::Reject {
                rid: rid.to_string(),
                message,
                status: Some(400),
            });
        }
    }
    tracing::warn!(
        "zmq sglang {idx}: dropping malformed add ({} bytes)",
        body.len()
    );
    tracing::debug!(%error, "zmq sglang {idx}: malformed add decode error");
    None
}

fn decode_inbound(idx: u32, frames: &[Bytes]) -> Option<Inbound> {
    let Some((ty, body)) = frames.first().zip(frames.get(1)) else {
        tracing::warn!(
            "zmq sglang {idx}: dropping short message ({} frames)",
            frames.len()
        );
        return None;
    };
    match SglangRequestType::from_frame(ty) {
        Some(SglangRequestType::Add) => match decode_msgpack::<TokenizedGenerateReqInput>(body) {
            Ok(req) => Some(Inbound::Add(Box::new(req))),
            Err(error) => classify_unparsed_add(idx, body, &error),
        },
        Some(SglangRequestType::Abort) => match decode_msgpack::<Vec<String>>(body) {
            Ok(rids) => Some(Inbound::Abort(rids)),
            Err(error) => {
                tracing::warn!(
                    "zmq sglang {idx}: dropping malformed abort ({} bytes)",
                    body.len()
                );
                tracing::debug!(%error, "zmq sglang {idx}: malformed abort decode error");
                None
            }
        },
        Some(SglangRequestType::Control) => {
            match decode_msgpack::<(i64, String, Vec<OpaqueValue>)>(body) {
                Ok((call_id, method, _args)) => Some(Inbound::Control { call_id, method }),
                Err(error) => {
                    tracing::warn!(
                        "zmq sglang {idx}: dropping malformed control ({} bytes)",
                        body.len()
                    );
                    tracing::debug!(%error, "zmq sglang {idx}: malformed control decode error");
                    None
                }
            }
        }
        None => {
            tracing::warn!(
                "zmq sglang {idx}: dropping unsupported frame (type frame of {} bytes: {:?})",
                ty.len(),
                &ty[..ty.len().min(8)]
            );
            None
        }
    }
}

fn control_reply(idx: u32, call_id: i64, method: &str, live_count: usize) -> ControlReplySlim {
    let (success, message) = match method {
        "flush_cache" if live_count == 0 => (true, None),
        "flush_cache" => (
            false,
            Some(format!(
                "Cache not flushed because there are pending requests. \
                 #queue-req: 0, #running-req: {live_count}"
            )),
        ),
        "start_profile" | "stop_profile" => (
            false,
            Some(format!(
                "{method} is not served on canned --zmq-wire sglang"
            )),
        ),
        _ => (false, Some(format!("unknown control method '{method}'"))),
    };
    ControlReplySlim {
        call_id,
        success,
        message,
        engine_index: idx,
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
    batch: &BatchTokenIDSlimOutput,
) -> bool {
    let bytes = match encode_msgpack(batch) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!("zmq sglang {idx}: output encode failed: {error}");
            return false;
        }
    };
    if let Err(error) = output.send_frames(vec![Bytes::from(bytes)]).await {
        tracing::warn!("zmq sglang {idx}: output send failed: {error}");
        return false;
    }
    counts.batch_messages.fetch_add(1, Ordering::Relaxed);
    counts
        .outputs
        .fetch_add(batch.rids.len() as u64, Ordering::Relaxed);
    true
}

async fn push_control_reply(
    idx: u32,
    output: &mut MockEngineOutput,
    reply: &ControlReplySlim,
) -> bool {
    let bytes = match encode_msgpack(reply) {
        Ok(bytes) => bytes,
        Err(error) => {
            tracing::warn!("zmq sglang {idx}: control reply encode failed: {error}");
            return false;
        }
    };
    if let Err(error) = output.send_frames(vec![Bytes::from(bytes)]).await {
        tracing::warn!("zmq sglang {idx}: control reply send failed: {error}");
        return false;
    }
    true
}

struct RankState<'a> {
    cfg: &'a Arc<Config>,
    idx: u32,
    output: &'a mut MockEngineOutput,
    counts: &'a OutputCounts,
    out_tx: &'a mpsc::Sender<(u64, BatchTokenIDSlimOutput)>,
    stopped: bool,
    next_seq: u64,
    forwarders: JoinSet<()>,
    inflight: HashMap<String, AbortHandle>,
    live: HashMap<String, u64>,
}

impl RankState<'_> {
    async fn handle_add(&mut self, req: TokenizedGenerateReqInput) -> bool {
        let prompt = u32::try_from(req.input_ids.len()).unwrap_or(u32::MAX);
        let rejection = if self.stopped {
            Some(("rank is shutting down".to_string(), None))
        } else if req.sampling_params.n != 1 {
            Some((
                format!(
                    "n={} is not served on this wire; SMG fans out n > 1 itself",
                    req.sampling_params.n
                ),
                Some(400),
            ))
        } else if req.input_ids.is_empty() {
            Some(("input_ids are required on this wire".to_string(), Some(400)))
        } else {
            None
        };
        if let Some((message, status)) = rejection {
            cancel_live(&req.rid, &mut self.live, &mut self.inflight);
            let batch = abort_batch(self.idx, &req.rid, message, status, prompt);
            return push_batch(self.idx, self.output, self.counts, &batch).await;
        }
        self.inflight.retain(|_, h| !h.is_finished());
        let (seq, rid) = (self.next_seq, req.rid);
        self.next_seq = self.next_seq.wrapping_add(1);
        let (max_new, finish_reason) = match req.sampling_params.max_new_tokens {
            Some(limit) => (limit, "length"),
            None => (self.cfg.output_tokens, "stop"),
        };
        cancel_live(&rid, &mut self.live, &mut self.inflight);
        self.live.insert(rid.clone(), seq);
        let job = Job {
            idx: self.idx,
            seq,
            rid: rid.clone(),
            prompt,
            max_new,
            finish_reason,
        };
        let handle = self.forwarders.spawn(forward_canned(
            job,
            Arc::clone(self.cfg),
            self.out_tx.clone(),
            InFlight::enter(),
        ));
        self.inflight.insert(rid, handle);
        true
    }

    async fn handle_inbound(&mut self, inbound: Inbound) -> bool {
        match inbound {
            Inbound::Add(req) => self.handle_add(*req).await,
            Inbound::Reject {
                rid,
                message,
                status,
            } => {
                cancel_live(&rid, &mut self.live, &mut self.inflight);
                let batch = abort_batch(self.idx, &rid, message, status, 0);
                push_batch(self.idx, self.output, self.counts, &batch).await
            }
            Inbound::Abort(prefixes) => {
                // SGLang's scheduler matches AbortReq by `rid.startswith(prefix)` and
                // answers each matched request with a terminal `"abort"` row (status None).
                for prefix in prefixes {
                    let mut matched: Vec<String> = self
                        .live
                        .keys()
                        .filter(|id| id.starts_with(prefix.as_str()))
                        .cloned()
                        .collect();
                    matched.sort();
                    for rid in matched {
                        cancel_live(&rid, &mut self.live, &mut self.inflight);
                        let batch = abort_batch(self.idx, &rid, "Aborted".into(), None, 0);
                        if !push_batch(self.idx, self.output, self.counts, &batch).await {
                            return false;
                        }
                    }
                }
                true
            }
            Inbound::Control { call_id, method } => {
                let reply = control_reply(self.idx, call_id, &method, self.live.len());
                push_control_reply(self.idx, self.output, &reply).await
            }
        }
    }

    async fn flush_live_batch(&mut self, seq: u64, batch: &BatchTokenIDSlimOutput) -> bool {
        let rid = batch.rids.first().map_or("", FrameStr::as_str);
        if self.live.get(rid) != Some(&seq) {
            return true;
        }
        if batch
            .finished_reasons
            .first()
            .is_some_and(|r| !r.is_empty())
        {
            self.live.remove(rid);
        }
        push_batch(self.idx, self.output, self.counts, batch).await
    }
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
            Err("a pre-bound KV-event publisher is not served on --zmq-wire sglang".to_string())
        } else {
            cfg.check_sglang_zmq_rank()
        };
        if let Err(why) = refused {
            tracing::error!("zmq sglang {idx}: {why}");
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
                tracing::error!("zmq sglang {idx}: dial failed");
                retire_live_rank(&name, die_rx);
                return;
            }
        }
        let ready = ready_response(&cfg, idx, &name);
        let id = EngineId::from_engine_index(idx);
        let engine_count = Some(usize::from(cfg.zmq_count.max(1)));
        let mock = tokio::select! {
            biased;
            () = &mut shutdown => { retire_live_rank(&name, die_rx); return; }
            res = async { hello_in_group(&hs, id, engine_count).await?.ready(ready).await } => match res {
                Ok(m) => m,
                Err(e) => {
                    tracing::error!("zmq sglang {idx}: handshake failed: {e}");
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
    let (out_tx, mut out_rx) =
        mpsc::channel::<(u64, BatchTokenIDSlimOutput)>(OUTPUT_CHANNEL_CAPACITY);
    let (mut dead, mut closed) = (false, false);
    let mut state = RankState {
        cfg: &cfg,
        idx,
        output: &mut output,
        counts: &counts,
        out_tx: &out_tx,
        stopped: false,
        next_seq: 0,
        forwarders: JoinSet::new(),
        inflight: HashMap::new(),
        live: HashMap::new(),
    };

    loop {
        if *die_rx.borrow() {
            dead = true;
            break;
        }
        tokio::select! {
            biased;
            () = wait_dead(&mut die_rx) => { dead = true; break; }
            () = &mut shutdown, if !state.stopped => state.stopped = true,
            received = input.recv_frames() => match received {
                Err(Error::HandshakeTimeout { .. }) => {}
                Err(error) => {
                    tracing::info!("zmq sglang {idx}: input closed: {error}");
                    closed = true;
                    break;
                }
                Ok(frames) => {
                    if let Some(inbound) = decode_inbound(idx, &frames) {
                        if !state.handle_inbound(inbound).await {
                            closed = true;
                            break;
                        }
                    }
                }
            },
            Some((seq, batch)) = out_rx.recv() => {
                if !state.flush_live_batch(seq, &batch).await {
                    closed = true;
                    break;
                }
            }
            joined = state.forwarders.join_next(), if state.stopped || !state.forwarders.is_empty() => {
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
        state.forwarders.abort_all();
        while state.forwarders.join_next().await.is_some() {}
        if let Err(error) = state
            .output
            .send_frames(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
        {
            tracing::warn!("zmq sglang {idx}: dead-frame send failed: {error}");
        }
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else if !closed {
        // Biased select drains out_rx ahead of join_next(), so every joined
        // forwarder's queued rows were already flushed before the loop broke.
        drop(state);
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else {
        state.forwarders.abort_all();
        drop(state);
    }
    drop(output);
}
