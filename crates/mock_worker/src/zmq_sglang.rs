use std::{
    collections::{BTreeMap, HashMap},
    future::Future,
    pin::{pin, Pin},
    sync::{atomic::Ordering, Arc},
    time::Duration,
};

use bytes::Bytes;
use engine_zmq_client::{
    codec::{decode_msgpack, dtype::ModelDtype, encode_msgpack, FrameStr, OpaqueValue},
    mock_engine::{
        default_ready_response, hello_in_group, wait_for_endpoint, MockEngineInput,
        MockEngineOutput,
    },
    protocol::{
        handshake::EngineCoreReadyResponse,
        sglang::{
            output::{BatchTokenIDSlimOutput, ControlReplySlim},
            request::{
                EncoderDispatchErrorReq, SglangRequestType, TokenizedGenerateReqInput,
                ENCODER_DISPATCH_ERROR_REQ_TAG, TOKENIZED_EMBEDDING_REQ_INPUT_TAG,
            },
        },
    },
    EngineId, Error, ENGINE_CORE_DEAD_SENTINEL,
};
use tokio::{
    sync::{mpsc, watch},
    task::{AbortHandle, JoinSet},
    time::Instant,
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
    DispatchError(EncoderDispatchErrorReq),
    Reject {
        rid: String,
        message: String,
        status: Option<u16>,
    },
    Abort(Vec<String>),
    Control {
        call_id: i64,
        method: String,
        args: Vec<OpaqueValue>,
    },
}

#[derive(Clone, Copy)]
struct LiveEntry {
    seq: u64,
    prompt: u32,
    waiting_for_mm_inputs: bool,
}

enum Work {
    Input(Result<Vec<Bytes>, Error>),
    Output(u64, Box<BatchTokenIDSlimOutput>),
    Joined,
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
            return match decode_msgpack::<EncoderDispatchErrorReq>(body) {
                Ok(notice) => Some(Inbound::DispatchError(notice)),
                Err(err) => {
                    tracing::warn!(
                        "zmq sglang {idx}: dropping malformed {ENCODER_DISPATCH_ERROR_REQ_TAG} ({} bytes)",
                        body.len()
                    );
                    tracing::debug!(error = %err, "zmq sglang {idx}: malformed dispatch error");
                    None
                }
            };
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
                Ok((call_id, method, args)) => Some(Inbound::Control {
                    call_id,
                    method,
                    args,
                }),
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

fn parse_flush_timeout(args: &[OpaqueValue]) -> Result<f64, String> {
    let Some(first) = args.first() else {
        return Ok(0.0);
    };
    if first.is_nil() {
        return Ok(0.0);
    }
    let Some(secs) = first.as_f64() else {
        return Err("flush_cache: timeout_s must be a number".to_string());
    };
    if !secs.is_finite() {
        return Err("flush_cache: timeout_s must be finite".to_string());
    }
    Ok(secs)
}

fn cancel_live(
    rid: &str,
    live: &mut HashMap<String, LiveEntry>,
    inflight: &mut HashMap<String, AbortHandle>,
) -> Option<LiveEntry> {
    let entry = live.remove(rid);
    if let Some(handle) = inflight.remove(rid) {
        handle.abort();
    }
    entry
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
    output: &mut impl RankOutput,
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

struct RankState<'a, O: RankOutput> {
    cfg: &'a Arc<Config>,
    idx: u32,
    output: &'a mut O,
    counts: &'a OutputCounts,
    out_tx: &'a mpsc::Sender<(u64, BatchTokenIDSlimOutput)>,
    next_seq: u64,
    inflight: HashMap<String, AbortHandle>,
    live: HashMap<String, LiveEntry>,
    pending_flush: Option<(i64, Instant)>,
}

impl<O: RankOutput> RankState<'_, O> {
    async fn send_control(&mut self, call_id: i64, success: bool, message: Option<String>) -> bool {
        let reply = ControlReplySlim {
            call_id,
            success,
            message,
            engine_index: self.idx,
        };
        push_control_reply(self.idx, self.output, &reply).await
    }

    async fn check_pending_flush(&mut self) -> bool {
        if !self.live.is_empty() {
            return true;
        }
        let Some((call_id, _)) = self.pending_flush.take() else {
            return true;
        };
        self.send_control(call_id, true, None).await
    }

    async fn expire_pending_flush(&mut self) -> bool {
        let Some((call_id, _)) = self.pending_flush.take() else {
            return true;
        };
        let (success, message) = if self.live.is_empty() {
            (true, None)
        } else {
            (false, Some("Timed out waiting for idle state.".to_string()))
        };
        self.send_control(call_id, success, message).await
    }

    async fn handle_flush_cache(&mut self, call_id: i64, args: &[OpaqueValue]) -> bool {
        let timeout_s = match parse_flush_timeout(args) {
            Ok(secs) => secs,
            Err(message) => return self.send_control(call_id, false, Some(message)).await,
        };
        if self.pending_flush.is_some() {
            return self
                .send_control(
                    call_id,
                    false,
                    Some("Another flush_cache is already in progress.".to_string()),
                )
                .await;
        }
        if self.live.is_empty() {
            return self.send_control(call_id, true, None).await;
        }
        if timeout_s <= 0.0 {
            return self
                .send_control(
                    call_id,
                    false,
                    Some(format!(
                        "Cache not flushed because there are pending requests. \
                         #queue-req: 0, #running-req: {}",
                        self.live.len()
                    )),
                )
                .await;
        }
        let wait =
            Duration::try_from_secs_f64(timeout_s).unwrap_or(Duration::from_secs(365 * 86_400));
        let deadline = Instant::now()
            .checked_add(wait)
            .unwrap_or_else(|| Instant::now() + Duration::from_secs(365 * 86_400));
        self.pending_flush = Some((call_id, deadline));
        true
    }

    async fn handle_add(
        &mut self,
        req: TokenizedGenerateReqInput,
        stopped: bool,
        forwarders: &mut JoinSet<()>,
    ) -> bool {
        let rejection = if stopped {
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
            // Plugin rejections route through `send_terminal_abort`, which writes prompt_tokens=[0].
            let batch = abort_batch(self.idx, &req.rid, message, status, 0);
            if !push_batch(self.idx, self.output, self.counts, &batch).await {
                return false;
            }
            return self.check_pending_flush().await;
        }
        let prompt = u32::try_from(req.input_ids.len()).unwrap_or(u32::MAX);
        self.inflight.retain(|_, h| !h.is_finished());
        let (seq, rid) = (self.next_seq, req.rid);
        self.next_seq = self.next_seq.wrapping_add(1);
        let (max_new, finish_reason) = match req.sampling_params.max_new_tokens {
            Some(limit) => (limit, "length"),
            None => (self.cfg.output_tokens, "stop"),
        };
        let waiting_for_mm_inputs = req.need_wait_for_mm_inputs == Some(true);
        cancel_live(&rid, &mut self.live, &mut self.inflight);
        self.live.insert(
            rid.clone(),
            LiveEntry {
                seq,
                prompt,
                waiting_for_mm_inputs,
            },
        );
        let job = Job {
            idx: self.idx,
            seq,
            rid: rid.clone(),
            prompt,
            max_new,
            finish_reason,
        };
        let handle = forwarders.spawn(forward_canned(
            job,
            Arc::clone(self.cfg),
            self.out_tx.clone(),
            InFlight::enter(),
        ));
        self.inflight.insert(rid, handle);
        true
    }

    async fn handle_inbound(
        &mut self,
        inbound: Inbound,
        stopped: bool,
        forwarders: &mut JoinSet<()>,
    ) -> bool {
        match inbound {
            Inbound::Add(req) => self.handle_add(*req, stopped, forwarders).await,
            Inbound::DispatchError(err) => {
                // Mirrors receiver.py:2315-2331, 2358, request_receiver.py:240-249, schedule_batch.py:318-331.
                if !self
                    .live
                    .get(&err.rid)
                    .is_some_and(|e| e.waiting_for_mm_inputs)
                {
                    tracing::debug!(
                        "zmq sglang {}: ignoring {ENCODER_DISPATCH_ERROR_REQ_TAG} for inactive {}",
                        self.idx,
                        err.rid
                    );
                    return true;
                }
                let Some(entry) = cancel_live(&err.rid, &mut self.live, &mut self.inflight) else {
                    return true;
                };
                let message = if err.error_msg.is_empty() {
                    "Aborted".to_string()
                } else {
                    err.error_msg
                };
                let batch = abort_batch(
                    self.idx,
                    &err.rid,
                    message,
                    Some(err.error_code),
                    entry.prompt,
                );
                if !push_batch(self.idx, self.output, self.counts, &batch).await {
                    return false;
                }
                self.check_pending_flush().await
            }
            Inbound::Reject {
                rid,
                message,
                status,
            } => {
                cancel_live(&rid, &mut self.live, &mut self.inflight);
                let batch = abort_batch(self.idx, &rid, message, status, 0);
                if !push_batch(self.idx, self.output, self.counts, &batch).await {
                    return false;
                }
                self.check_pending_flush().await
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
                self.check_pending_flush().await
            }
            Inbound::Control {
                call_id,
                method,
                args,
            } => {
                if method == "flush_cache" {
                    return self.handle_flush_cache(call_id, &args).await;
                }
                let message = match method.as_str() {
                    "start_profile" | "stop_profile" => {
                        format!("{method} is not served on canned --zmq-wire sglang")
                    }
                    _ => format!("unknown control method '{method}'"),
                };
                self.send_control(call_id, false, Some(message)).await
            }
        }
    }

    async fn flush_live_batch(&mut self, seq: u64, batch: &BatchTokenIDSlimOutput) -> bool {
        let rid = batch.rids.first().map_or("", FrameStr::as_str);
        if self.live.get(rid).map(|e| e.seq) != Some(seq) {
            return true;
        }
        let finished = batch
            .finished_reasons
            .first()
            .is_some_and(|r| !r.is_empty());
        if finished {
            self.live.remove(rid);
        }
        if !push_batch(self.idx, self.output, self.counts, batch).await {
            return false;
        }
        if finished {
            return self.check_pending_flush().await;
        }
        true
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
    let (out_tx, mut out_rx) =
        mpsc::channel::<(u64, BatchTokenIDSlimOutput)>(OUTPUT_CHANNEL_CAPACITY);
    let (mut dead, mut closed, mut stopped) = (false, false, false);
    let mut forwarders = JoinSet::new();
    let mut state = RankState {
        cfg: &cfg,
        idx,
        output: &mut output,
        counts: &counts,
        out_tx: &out_tx,
        next_seq: 0,
        inflight: HashMap::new(),
        live: HashMap::new(),
        pending_flush: None,
    };

    const SHUTDOWN_INPUT_DRAIN_LIMIT: usize = 64;

    loop {
        if stopped && out_rx.is_empty() && forwarders.is_empty() {
            // Last read before closing so buffered late Adds receive their shutdown abort; the
            // bound stops steady input from holding the rank open.
            for _ in 0..SHUTDOWN_INPUT_DRAIN_LIMIT {
                let received = tokio::select! {
                    biased;
                    () = wait_dead(&mut die_rx) => { dead = true; break; }
                    r = input.recv_frames() => r,
                    () = tokio::task::yield_now() => break,
                };
                match received {
                    Err(Error::HandshakeTimeout { .. }) => {}
                    Err(error) => {
                        tracing::info!("zmq sglang {idx}: input closed: {error}");
                        closed = true;
                        break;
                    }
                    Ok(frames) => {
                        if let Some(inbound) = decode_inbound(idx, &frames) {
                            if !state.handle_inbound(inbound, true, &mut forwarders).await {
                                closed = true;
                                break;
                            }
                        }
                    }
                }
            }
            break;
        }
        let flush_deadline = state.pending_flush.map(|(_, at)| at);
        let flush_due = async {
            match flush_deadline {
                Some(at) => tokio::time::sleep_until(at).await,
                None => std::future::pending().await,
            }
        };
        let work = tokio::select! {
            biased;
            () = wait_dead(&mut die_rx) => { dead = true; break; }
            () = &mut shutdown, if !stopped => { stopped = true; continue; }
            () = flush_due, if flush_deadline.is_some() => {
                if !state.expire_pending_flush().await {
                    closed = true;
                    break;
                }
                continue;
            }
            work = async {
                tokio::select! {
                    received = input.recv_frames() => Work::Input(received),
                    Some((seq, batch)) = out_rx.recv() => Work::Output(seq, Box::new(batch)),
                    Some(_) = forwarders.join_next() => Work::Joined,
                }
            } => work,
        };
        match work {
            Work::Input(Err(Error::HandshakeTimeout { .. })) => {}
            Work::Input(Err(error)) => {
                tracing::info!("zmq sglang {idx}: input closed: {error}");
                closed = true;
                break;
            }
            Work::Input(Ok(frames)) => {
                if let Some(inbound) = decode_inbound(idx, &frames) {
                    if !state
                        .handle_inbound(inbound, stopped, &mut forwarders)
                        .await
                    {
                        closed = true;
                        break;
                    }
                }
            }
            Work::Output(seq, batch) => {
                if !state.flush_live_batch(seq, &batch).await {
                    closed = true;
                    break;
                }
            }
            Work::Joined => {}
        }
    }

    if retire_live_rank(name, die_rx) {
        dead = true;
    }
    if dead {
        forwarders.abort_all();
        while forwarders.join_next().await.is_some() {}
        if let Err(error) = state
            .output
            .send_frames(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
        {
            tracing::warn!("zmq sglang {idx}: dead-frame send failed: {error}");
        }
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else if !closed {
        // The clean exit path only runs once `stopped && out_rx.is_empty()` and
        // `forwarders` is empty, so every queued row was already flushed before exiting.
        drop(state);
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else {
        forwarders.abort_all();
        drop(state);
    }
    drop(output);
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use engine_zmq_client::{
        connect_handshake,
        mock_engine::MockEngine,
        protocol::{
            sglang::{
                request::SglangRequest, sampling::SamplingParams, SglangLayout, SglangProtocol,
            },
            EngineProtocol,
        },
        transport::{send_message, ConnectedTransport},
    };
    use tempfile::TempDir;
    use tokio::time::timeout;
    use zeromq::SocketRecv;

    use super::*;
    use crate::{
        config::ZmqWire,
        engine::EngineParams,
        zmq::{rank_output_counts, send_engine_dead},
    };

    const TEST_LATE_ADDS: usize = 16;
    const TEST_TIMEOUT: Duration = Duration::from_secs(5);

    struct BufferedRankSetup {
        _dir: TempDir,
        cfg: Arc<Config>,
        name: String,
        t: ConnectedTransport,
        mock: MockEngine,
        die_rx: watch::Receiver<bool>,
        layout: SglangLayout,
    }

    fn sglang_unit_cfg(idx: u32) -> Arc<Config> {
        Arc::new(Config {
            zmq_wire: ZmqWire::Sglang,
            zmq_count: 1,
            zmq_start_index: idx,
            context_length: 4096,
            output_tokens: 5,
            model_id: "mock-sglang".into(),
            engine: EngineParams {
                block_size: 16,
                kv_capacity_tokens: 16 * 128,
                ..EngineParams::default()
            },
            ..Config::default()
        })
    }

    async fn setup_buffered_late_adds(idx: u32) -> BufferedRankSetup {
        let dir = TempDir::new().expect("tempdir");
        let ep = |name: &str| format!("ipc://{}", dir.path().join(name).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let name = format!("zmq:{idx}");
        let cfg = sglang_unit_cfg(idx);

        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);

        let hs_rank = hs.clone();
        let ready = ready_response(&cfg, idx, &name);
        let (mut t, mock) = timeout(TEST_TIMEOUT, async {
            let client = connect_handshake(&hs, 1, &inp, &out, TEST_TIMEOUT);
            let server = async {
                let id = EngineId::from_engine_index(idx);
                hello_in_group(&hs_rank, id, Some(1))
                    .await
                    .expect("hello")
                    .ready(ready)
                    .await
                    .expect("ready")
            };
            let (t, mock) = tokio::join!(client, server);
            (t.expect("connect_handshake"), mock)
        })
        .await
        .expect("handshake timeout");

        let eid = t.engines[0].engine_id.clone();
        let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

        // Buffer TEST_LATE_ADDS Add frames in the rank's DEALER receive queue before
        // `serve_connected` starts.
        for i in 0..TEST_LATE_ADDS {
            let req = TokenizedGenerateReqInput {
                rid: format!("late-{i:02}"),
                input_ids: vec![7, 8],
                sampling_params: SamplingParams {
                    max_new_tokens: Some(2),
                    ..SamplingParams::default()
                },
                stream: true,
                ..TokenizedGenerateReqInput::default()
            };
            let (p, a) =
                SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc");
            send_message(
                &mut t.input_send,
                &eid,
                SglangProtocol::add_frame(),
                Bytes::from(p),
                a,
            )
            .await
            .expect("send late");
        }
        // Multiple short sleeps + yields ensure IPC delivery into the DEALER queue even if two
        // whole-process SIGSTOP freezes elapse part of the sleeps.
        for _ in 0..5 {
            tokio::time::sleep(Duration::from_millis(5)).await;
            tokio::task::yield_now().await;
        }

        BufferedRankSetup {
            _dir: dir,
            cfg,
            name,
            t,
            mock,
            die_rx,
            layout,
        }
    }

    #[tokio::test]
    async fn serve_connected_drains_buffered_late_adds_on_idle_shutdown() {
        let idx = 342u32;
        let mut s = setup_buffered_late_adds(idx).await;

        let shutdown = pin!(std::future::ready(()));
        let (input, output) = s.mock.split();
        serve_connected(s.cfg, idx, &s.name, input, output, s.die_rx, shutdown).await;

        let mut aborted = HashSet::new();
        timeout(TEST_TIMEOUT, async {
            while aborted.len() < TEST_LATE_ADDS {
                let m = s.t.output_socket.recv().await.expect("recv").into_vec();
                let b = SglangProtocol::decode_batch(&m, &s.layout).expect("dec");
                assert!(b.utility.is_none());
                assert_eq!(b.outputs.len(), 1);
                let o = &b.outputs[0];
                assert!(o.output_ids.is_empty());
                assert_eq!(o.prompt_tokens, 0);
                assert_eq!(o.completion_tokens, 0);
                assert_eq!(o.finish_reason.as_deref(), Some("abort"));
                assert_eq!(o.finish_status, None);
                assert_eq!(o.finish_message.as_deref(), Some("rank is shutting down"));
                assert!(aborted.insert(o.request_id.as_str().to_string()));
            }
        })
        .await
        .expect("all buffered late Adds must receive shutdown aborts before rank exits");
        let expected: HashSet<String> = (0..TEST_LATE_ADDS)
            .map(|i| format!("late-{i:02}"))
            .collect();
        assert_eq!(aborted, expected);
    }

    #[tokio::test]
    async fn serve_connected_already_dead_on_idle_shutdown_sends_only_sentinel() {
        let idx = 343u32;
        let mut s = setup_buffered_late_adds(idx).await;

        // Fire engine-dead right as shutdown resolves so iteration 2 enters with `stopped == true`,
        // `forwarders` empty, 16 buffered Adds queued, and `*die_rx.borrow() == true`.
        let name_for_stop = s.name.clone();
        let shutdown = pin!(std::future::poll_fn(move |_| {
            assert!(send_engine_dead(&name_for_stop));
            std::task::Poll::Ready(())
        }));
        let (input, output) = s.mock.split();
        serve_connected(s.cfg, idx, &s.name, input, output, s.die_rx, shutdown).await;

        let first = timeout(TEST_TIMEOUT, s.t.output_socket.recv())
            .await
            .expect("sentinel recv")
            .expect("sentinel ok")
            .into_vec();
        assert_eq!(
            first,
            vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)],
            "dead rank on idle shutdown must emit only ENGINE_CORE_DEAD, not abort buffered Adds"
        );
        let counts = rank_output_counts(&s.name).expect("output counts");
        assert_eq!(
            (
                counts.batch_messages.load(Ordering::Relaxed),
                counts.outputs.load(Ordering::Relaxed),
            ),
            (0, 0),
            "no abort batch may be pushed when dead"
        );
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

    fn encode_test_add_frames(rid: &str, layout: SglangLayout) -> Vec<Bytes> {
        let req = TokenizedGenerateReqInput {
            rid: rid.into(),
            input_ids: vec![7, 8],
            sampling_params: SamplingParams {
                max_new_tokens: Some(2),
                ..SamplingParams::default()
            },
            stream: true,
            ..TokenizedGenerateReqInput::default()
        };
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc add");
        let mut frames = Vec::with_capacity(2 + a.len());
        frames.push(SglangProtocol::add_frame());
        frames.push(Bytes::from(p));
        frames.extend(a);
        frames
    }

    fn encode_test_flush_frames(call_id: i64) -> Vec<Bytes> {
        let (type_frame, payload) =
            SglangProtocol::encode_utility(call_id, "flush_cache", &[OpaqueValue::F64(0.0)])
                .expect("enc flush")
                .expect("ctrl flush");
        vec![type_frame, Bytes::from(payload)]
    }

    #[tokio::test]
    async fn serve_connected_drain_stops_on_engine_dead_between_buffered_frames() {
        let idx = 344u32;
        let name = format!("zmq:{idx}");
        let cfg = sglang_unit_cfg(idx);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);

        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        in_tx
            .send(encode_test_add_frames("late-before-dead", layout))
            .expect("queue late add");
        in_tx
            .send(encode_test_flush_frames(77))
            .expect("queue flush_cache");

        // Fire engine-dead synchronously while frame 1's shutdown-abort batch is sent, so turn 2
        // of the drain sees death before reading the buffered flush_cache.
        let kill_name = name.clone();
        let mut fired = false;
        let output = TestOutput::with_hook(out_tx, move |_| {
            if !fired {
                fired = true;
                assert!(send_engine_dead(&kill_name));
            }
        });

        timeout(
            TEST_TIMEOUT,
            serve_connected(
                cfg,
                idx,
                &name,
                TestInput(in_rx),
                output,
                die_rx,
                pin!(std::future::ready(())),
            ),
        )
        .await
        .expect("drain must exit within TEST_TIMEOUT after engine-dead");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs.len(),
            2,
            "buffered flush_cache after death must not be answered (got {} frames)",
            msgs.len()
        );
        let first = SglangProtocol::decode_batch(&msgs[0], &layout).expect("decode first abort");
        assert!(first.utility.is_none());
        assert_eq!(first.outputs.len(), 1);
        assert_eq!(first.outputs[0].request_id.as_str(), "late-before-dead");
        assert!(first.outputs[0].output_ids.is_empty());
        assert_eq!(first.outputs[0].prompt_tokens, 0);
        assert_eq!(first.outputs[0].completion_tokens, 0);
        assert_eq!(first.outputs[0].finish_reason.as_deref(), Some("abort"));
        assert_eq!(first.outputs[0].finish_status, None);
        assert_eq!(
            first.outputs[0].finish_message.as_deref(),
            Some("rank is shutting down")
        );
        assert_eq!(
            msgs[1],
            vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)],
            "ENGINE_CORE_DEAD must follow without answering the buffered flush_cache"
        );
    }

    #[tokio::test]
    async fn serve_connected_drain_without_death_answers_buffered_add_and_flush_cache() {
        let idx = 345u32;
        let name = format!("zmq:{idx}");
        let cfg = sglang_unit_cfg(idx);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);

        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        in_tx
            .send(encode_test_add_frames("late-ok", layout))
            .expect("queue late add");
        in_tx
            .send(encode_test_flush_frames(78))
            .expect("queue flush_cache");

        timeout(
            TEST_TIMEOUT,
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
        .expect("clean drain must exit within TEST_TIMEOUT");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs.len(),
            2,
            "clean drain must answer both the late Add and the buffered flush_cache"
        );
        let first = SglangProtocol::decode_batch(&msgs[0], &layout).expect("decode first abort");
        assert!(first.utility.is_none());
        assert_eq!(first.outputs.len(), 1);
        assert_eq!(first.outputs[0].request_id.as_str(), "late-ok");
        assert!(first.outputs[0].output_ids.is_empty());
        assert_eq!(first.outputs[0].prompt_tokens, 0);
        assert_eq!(first.outputs[0].completion_tokens, 0);
        assert_eq!(first.outputs[0].finish_reason.as_deref(), Some("abort"));
        assert_eq!(first.outputs[0].finish_status, None);
        assert_eq!(
            first.outputs[0].finish_message.as_deref(),
            Some("rank is shutting down")
        );
        let second = SglangProtocol::decode_batch(&msgs[1], &layout).expect("decode flush reply");
        assert!(second.outputs.is_empty());
        let util = second.utility.expect("flush_cache control reply");
        assert_eq!(util.call_id, 78);
        let outcome = util.outcome.expect("flush_cache outcome");
        let entries = outcome.as_map().expect("flush_cache outcome map");
        let ok = entries
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("success"))
            .and_then(|(_, v)| v.as_bool());
        assert_eq!(ok, Some(true), "flush_cache must succeed when idle");
    }

    #[tokio::test]
    async fn sglang_zmq_live_rank_takes_no_stated_load() {
        use engine_zmq_client::protocol::EngineLoad;
        use tokio::sync::oneshot;

        let idx = 6_004u32;
        let name = format!("zmq:{idx}");
        let dir = TempDir::new().expect("tempdir");
        let ep = |n: &str| format!("ipc://{}", dir.path().join(n).display());
        let (hs, inp, out) = (ep("hs.sock"), ep("in.sock"), ep("out.sock"));
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        #[expect(
            clippy::disallowed_methods,
            reason = "test spawns one SGLang rank and awaits it before returning"
        )]
        let rank = tokio::spawn(run_rank_until(
            sglang_unit_cfg(idx),
            hs.clone(),
            idx,
            None,
            async move {
                let _ = stop_rx.await;
            },
        ));
        let mut t = timeout(
            TEST_TIMEOUT,
            connect_handshake(&hs, 1, &inp, &out, TEST_TIMEOUT),
        )
        .await
        .expect("hs timeout")
        .expect("hs ok");
        let eid = t.engines[0].engine_id.clone();
        let layout = SglangProtocol::read_layout(&t.engines[0].ready_response);

        async fn run_one(
            t: &mut ConnectedTransport,
            eid: &EngineId,
            layout: &SglangLayout,
            rid: &str,
        ) -> Vec<Option<EngineLoad>> {
            let req = TokenizedGenerateReqInput {
                rid: rid.into(),
                input_ids: vec![7, 8],
                sampling_params: SamplingParams {
                    max_new_tokens: Some(1),
                    ..SamplingParams::default()
                },
                stream: true,
                ..TokenizedGenerateReqInput::default()
            };
            let (payload, aux) = SglangProtocol::encode_add(&SglangRequest::Generate(req), layout)
                .expect("encode add");
            timeout(
                TEST_TIMEOUT,
                send_message(
                    &mut t.input_send,
                    eid,
                    SglangProtocol::add_frame(),
                    Bytes::from(payload),
                    aux,
                ),
            )
            .await
            .expect("send add timeout")
            .expect("send add");

            let mut loads = Vec::new();
            let mut generated = 0usize;
            loop {
                let frames = timeout(TEST_TIMEOUT, t.output_socket.recv())
                    .await
                    .expect("recv timeout")
                    .expect("recv ok")
                    .into_vec();
                let batch = SglangProtocol::decode_batch(&frames, layout).expect("decode batch");
                let mut done = false;
                for out in &batch.outputs {
                    if out.request_id.as_str() == rid {
                        generated += out.output_ids.len();
                        if out.finish_reason.is_some() {
                            assert_eq!(
                                out.finish_reason.as_deref(),
                                Some("length"),
                                "{rid}: expected normal length finish, not abort"
                            );
                            assert_eq!(
                                generated, 1,
                                "{rid}: expected 1 generated token before accepting load"
                            );
                            done = true;
                        }
                    }
                }
                loads.push(batch.load);
                if done {
                    return loads;
                }
            }
        }

        let before = run_one(&mut t, &eid, &layout, "sg-before").await;
        assert_eq!(before, vec![None]);

        // Live SGLang ZMQ ranks do not register in stated_load, so POST /admin/load/{name}
        // answers 404 ("unknown worker") and the rank's emitted batches stay unchanged.
        assert_eq!(
            crate::stated_load::replace(
                &name,
                Some(serde_json::json!({
                    "num_waiting_reqs": 9,
                    "num_skipped_waiting_reqs": 4,
                })),
            ),
            Ok(None),
            "live SGLang ZMQ rank {name} must not register in stated_load"
        );

        let after = run_one(&mut t, &eid, &layout, "sg-after").await;
        assert_eq!(after, before);

        let _ = stop_tx.send(());
        timeout(TEST_TIMEOUT, rank)
            .await
            .expect("rank stop")
            .expect("rank join");
    }
}
