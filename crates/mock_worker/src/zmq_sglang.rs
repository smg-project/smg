use std::{
    collections::{BTreeMap, HashMap, VecDeque},
    fmt::Write as _,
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
use sha2::{Digest, Sha256};
use tokio::{
    sync::{mpsc, oneshot, watch},
    task::{AbortHandle, JoinSet},
    time::Instant,
};

use crate::{
    config::Config,
    drain::InFlight,
    engine::{
        AdapterNamespace, Engine, GenEvent, LoadSnapshot, PassBatch, PassLease, PassLoad,
        PassReceiver, RequestNamespace,
    },
    kv_zmq,
    zmq::{
        close_kv, register_live_rank, register_output_counts, retire_live_rank, wait_dead,
        OutputCounts, DIAL_ROUNDS, OUTPUT_LINGER,
    },
};

const WIRE_VERSION: &str = "sglang-0.5.21";
const OUTPUT_CHANNEL_CAPACITY: usize = 64;
// Mirrors `zmq_msgpack.py::LOAD_TAIL_REFRESH_S = 0.05`.
const LOAD_TAIL_REFRESH: Duration = Duration::from_millis(50);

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
    Pass(Option<(PassBatch, u64)>),
    Reset(i64, Result<bool, oneshot::error::RecvError>),
    Joined,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WireLoad {
    num_running: u64,
    num_waiting: u64,
    kv_used_tokens: u64,
    kv_total_tokens: u64,
}

#[derive(Default)]
struct LoadTailCache {
    cached: Option<(Instant, WireLoad)>,
}

impl LoadTailCache {
    fn sample(&mut self, now: Instant, fresh: impl FnOnce() -> WireLoad) -> WireLoad {
        if let Some((at, tail)) = self.cached {
            if now.saturating_duration_since(at) < LOAD_TAIL_REFRESH {
                return tail;
            }
        }
        let tail = fresh();
        self.cached = Some((now, tail));
        tail
    }
}

#[derive(Clone)]
struct RealisticRank {
    engine: Engine,
    kv_capacity_tokens: u64,
}

impl RealisticRank {
    fn new(cfg: &Config, name: &str) -> (Self, PassReceiver) {
        let params = cfg.engine_for(name);
        let kv_capacity_tokens = params.kv_capacity_tokens;
        let (engine, pass_rx) = Engine::spawn_oracle_only_for_pass(params, name.to_string());
        (
            Self {
                engine,
                kv_capacity_tokens,
            },
            pass_rx,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "forwards request partition fields alongside pass sequence and receiver lease"
    )]
    fn submit(
        &self,
        rid: String,
        input_ids: Vec<u32>,
        max_new: u32,
        seq: u64,
        cache_salt: Option<String>,
        namespace: Option<Arc<RequestNamespace>>,
        pass_rx: &PassReceiver,
    ) -> PassLease {
        self.engine.submit_for_pass_partitioned(
            rid, input_ids, max_new, seq, cache_salt, namespace, pass_rx,
        )
    }

    fn abort(&self, rid: &str) {
        self.engine.abort(rid.to_string());
    }

    fn send_reset_prefix_cache(&self) -> oneshot::Receiver<bool> {
        self.engine.send_reset_prefix_cache(false)
    }

    fn retire(&self) {
        self.engine.retire_from_oracle();
    }
}

/// Builds the engine's cache partition (v0.5.21 `Req.__init__` / `RadixKey`): empty `cache_salt`
/// normalizes to `None`, while empty `extra_key`/`lora_id` stays distinct from absent (`lora_id`
/// appends onto `extra_key`; the gateway adapter strips empty strings, so only direct wire clients send one).
fn sglang_cache_partition(
    cache_salt: Option<&str>,
    extra_key: Option<&str>,
    lora_id: Option<&str>,
) -> (Option<String>, Option<Arc<RequestNamespace>>) {
    let salt = cache_salt.filter(|s| !s.is_empty()).map(str::to_string);
    let hasher = match (extra_key, lora_id) {
        (Some(ek), Some(l)) => {
            let mut h = Sha256::new();
            h.update(ek.as_bytes());
            h.update(l.as_bytes());
            Some(h)
        }
        (Some(ek), None) => {
            let mut h = Sha256::new();
            h.update(ek.as_bytes());
            Some(h)
        }
        (None, Some(l)) => {
            let mut h = Sha256::new();
            h.update(l.as_bytes());
            Some(h)
        }
        (None, None) => None,
    };
    // Fixed-size SHA-256 digest keeps empty keys non-empty for `RequestNamespace::adapter` and
    // prevents copying arbitrary-length raw keys onto every cached block.
    let namespace = hasher.map(|h| {
        let mut name = String::with_capacity(66);
        name.push_str("k:");
        for byte in h.finalize() {
            let _ = write!(name, "{byte:02x}");
        }
        Arc::new(RequestNamespace {
            lora: Some(AdapterNamespace { id: None, name }),
            media: Vec::new(),
        })
    });
    (salt, namespace)
}

struct LiveRealistic {
    rid: String,
    finish_reason: &'static str,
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

struct Row<'a> {
    rid: &'a str,
    tok: Option<u32>,
    reason: &'a str,
    message: Option<String>,
    status: Option<u16>,
    prompt: u32,
    comp: u32,
    cached: u32,
}

struct OwnedRow {
    rid: String,
    tok: Option<u32>,
    reason: &'static str,
    prompt: u32,
    comp: u32,
    cached: u32,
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

/// Converts pre-retirement active (non-evictable) tokens to SGLang's wire load tail, clamping
/// once in token units (`PoolStatsObserver._get_token_info`: `max_total_num_tokens - (available_size + evictable_size)`).
fn wire_load_from_pass(load: PassLoad, active_tokens: u64, kv_capacity_tokens: u64) -> WireLoad {
    if kv_capacity_tokens == 0 || load.kv_total_pages == 0 {
        return WireLoad::default();
    }
    WireLoad {
        num_running: load.num_running,
        num_waiting: load.num_waiting,
        kv_used_tokens: active_tokens.min(kv_capacity_tokens),
        kv_total_tokens: kv_capacity_tokens,
    }
}

fn current_wire_load(snap: &LoadSnapshot, kv_capacity_tokens: u64) -> WireLoad {
    if kv_capacity_tokens == 0 {
        return WireLoad::default();
    }
    let used = u64::try_from(snap.num_used_tokens.max(0)).unwrap_or(0);
    WireLoad {
        num_running: u64::try_from(snap.num_running_reqs.max(0)).unwrap_or(0),
        num_waiting: u64::try_from(snap.num_waiting_reqs.max(0)).unwrap_or(0),
        kv_used_tokens: used.min(kv_capacity_tokens),
        kv_total_tokens: kv_capacity_tokens,
    }
}

fn slim_batch_rows(idx: u32, rows: &[Row<'_>], load: WireLoad) -> BatchTokenIDSlimOutput {
    // `kv_total_tokens == 0` makes SglangProtocol::decode_batch report `load: None`.
    let n = rows.len();
    let mut rids = Vec::with_capacity(n);
    let mut output_ids = Vec::with_capacity(n);
    let mut finished_reasons = Vec::with_capacity(n);
    let mut finished_messages = Vec::with_capacity(n);
    let mut prompt_tokens = Vec::with_capacity(n);
    let mut completion_tokens = Vec::with_capacity(n);
    let mut cached_tokens = Vec::with_capacity(n);
    let mut finished_status = Vec::with_capacity(n);
    for row in rows {
        rids.push(FrameStr::from(row.rid.to_string()));
        output_ids.push(row.tok.into_iter().collect());
        finished_reasons.push(row.reason.into());
        finished_messages.push(row.message.clone());
        prompt_tokens.push(row.prompt);
        completion_tokens.push(row.comp);
        cached_tokens.push(row.cached);
        finished_status.push(row.status);
    }
    BatchTokenIDSlimOutput {
        rids,
        output_ids,
        finished_reasons,
        finished_messages,
        finished_matched: vec![None; n],
        prompt_tokens,
        completion_tokens,
        cached_tokens,
        output_token_logprobs_val: vec![Vec::new(); n],
        output_token_logprobs_idx: vec![Vec::new(); n],
        engine_index: idx,
        num_running: load.num_running,
        num_waiting: load.num_waiting,
        kv_used_tokens: load.kv_used_tokens,
        kv_total_tokens: load.kv_total_tokens,
        finished_status,
        ..BatchTokenIDSlimOutput::default()
    }
}

fn slim_batch(idx: u32, row: Row<'_>, load: WireLoad) -> BatchTokenIDSlimOutput {
    slim_batch_rows(idx, &[row], load)
}

fn abort_batch(
    idx: u32,
    rid: &str,
    message: String,
    status: Option<u16>,
    prompt: u32,
    load: WireLoad,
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
            cached: 0,
        },
        load,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "pure helper kept free of RankState so unit tests can drive pass batching directly"
)]
fn build_pass_batch(
    idx: u32,
    batch: PassBatch,
    active_tokens: u64,
    kv_capacity_tokens: u64,
    live: &mut HashMap<String, LiveEntry>,
    realistic_live: &mut HashMap<u64, LiveRealistic>,
    load_cache: &mut LoadTailCache,
    now: Instant,
) -> Option<(BatchTokenIDSlimOutput, bool)> {
    let mut rows: Vec<OwnedRow> = Vec::with_capacity(batch.events.len());
    let mut row_by_seq: HashMap<u64, usize> = HashMap::with_capacity(batch.events.len());
    let mut any_finished = false;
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
                    if live.get(&entry.rid).map(|e| e.seq) == Some(seq) {
                        live.remove(&entry.rid);
                        any_finished = true;
                    }
                    if finish_reason == "abort" {
                        continue;
                    }
                    let reason = if finish_reason == "length" {
                        entry.finish_reason
                    } else {
                        finish_reason
                    };
                    // Join final token and finish_reason (`_GenerationStreamAccumulator.accept`);
                    // `RunningReq.prompt_tokens`/`cached_tokens` stay identical in `emit_token` and `step_pass`.
                    if let Some(&pos) = row_by_seq.get(&seq) {
                        let existing = &mut rows[pos];
                        existing.reason = reason;
                        existing.comp = completion_tokens;
                    } else {
                        rows.push(OwnedRow {
                            rid: entry.rid,
                            tok: None,
                            reason,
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
    let load = load_cache.sample(now, || {
        wire_load_from_pass(batch.pass_load, active_tokens, kv_capacity_tokens)
    });
    let borrowed: Vec<Row<'_>> = rows
        .iter()
        .map(|r| Row {
            rid: &r.rid,
            tok: r.tok,
            reason: r.reason,
            message: None,
            status: None,
            prompt: r.prompt,
            comp: r.comp,
            cached: r.cached,
        })
        .collect();
    Some((slim_batch_rows(idx, &borrowed, load), any_finished))
}

async fn forward_canned(
    job: Job,
    cfg: Arc<Config>,
    tx: mpsc::Sender<(u64, BatchTokenIDSlimOutput)>,
    _guard: InFlight,
) {
    let no_load = WireLoad::default();
    if job.max_new == 0 {
        let done = Row {
            rid: &job.rid,
            tok: None,
            reason: job.finish_reason,
            message: None,
            status: None,
            prompt: job.prompt,
            comp: 0,
            cached: 0,
        };
        let _ = tx.send((job.seq, slim_batch(job.idx, done, no_load))).await;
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
            cached: 0,
        };
        if tx
            .send((job.seq, slim_batch(job.idx, row, no_load)))
            .await
            .is_err()
        {
            return;
        }
    }
}

fn classify_unparsed_add(idx: u32, body: &[u8], error: &Error, realistic: bool) -> Option<Inbound> {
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
                if realistic {
                    "embeddings are not served yet on --zmq-wire sglang".to_string()
                } else {
                    "embeddings are not served yet on canned --zmq-wire sglang".to_string()
                }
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

fn decode_inbound(idx: u32, frames: &[Bytes], realistic: bool) -> Option<Inbound> {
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
            Err(error) => classify_unparsed_add(idx, body, &error, realistic),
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
    realistic_live: &mut HashMap<u64, LiveRealistic>,
    realistic: Option<&RealisticRank>,
) -> Option<LiveEntry> {
    let entry = live.remove(rid);
    if let Some(entry) = entry {
        realistic_live.remove(&entry.seq);
    }
    if let Some(handle) = inflight.remove(rid) {
        handle.abort();
    }
    if let (Some(rank), Some(_)) = (realistic, entry) {
        rank.abort(rid);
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
    realistic: Option<&'a RealisticRank>,
    next_seq: u64,
    inflight: HashMap<String, AbortHandle>,
    live: HashMap<String, LiveEntry>,
    realistic_live: HashMap<u64, LiveRealistic>,
    load_cache: LoadTailCache,
    dead_engine: bool,
    pending_flush: Option<(i64, Instant)>,
    pending_resets: VecDeque<(i64, oneshot::Receiver<bool>)>,
}

impl<O: RankOutput> RankState<'_, O> {
    fn sample_current_load(&mut self) -> WireLoad {
        let Some(rank) = self.realistic else {
            return WireLoad::default();
        };
        self.load_cache.sample(Instant::now(), || {
            current_wire_load(&rank.engine.load(), rank.kv_capacity_tokens)
        })
    }

    fn busy_flush_message(&self) -> String {
        let (waiting, running) = match self.realistic {
            Some(rank) => {
                let snap = rank.engine.load();
                let w = usize::try_from(snap.num_waiting_reqs.max(0)).unwrap_or(0);
                let r = usize::try_from(snap.num_running_reqs.max(0)).unwrap_or(0);
                // Unfinished live requests not yet reflected in the published snapshot are queued;
                // finished requests awaiting delayed delivery are excluded.
                let active_live = self
                    .realistic_live
                    .values()
                    .filter(|entry| !entry._lease.is_finished())
                    .count();
                let unreflected = active_live.saturating_sub(w.saturating_add(r));
                (w.saturating_add(unreflected), r)
            }
            None => (0, self.live.len()),
        };
        format!(
            "Cache not flushed because there are pending requests. \
             #queue-req: {waiting}, #running-req: {running}"
        )
    }

    async fn send_control(&mut self, call_id: i64, success: bool, message: Option<String>) -> bool {
        let reply = ControlReplySlim {
            call_id,
            success,
            message,
            engine_index: self.idx,
        };
        push_control_reply(self.idx, self.output, &reply).await
    }

    async fn start_idle_flush(&mut self, call_id: i64) -> bool {
        if let Some(rank) = self.realistic {
            let ack = rank.send_reset_prefix_cache();
            self.pending_resets.push_back((call_id, ack));
            return true;
        }
        self.send_control(call_id, true, None).await
    }

    async fn finish_pending_reset(
        &mut self,
        call_id: i64,
        result: Result<bool, oneshot::error::RecvError>,
    ) -> bool {
        match result {
            Ok(true) => self.send_control(call_id, true, None).await,
            Ok(false) => {
                let msg = self.busy_flush_message();
                self.send_control(call_id, false, Some(msg)).await
            }
            Err(error) => {
                tracing::error!(
                    "zmq sglang {}: realistic engine exited before flush_cache {call_id} reset ack: {error}",
                    self.idx
                );
                self.dead_engine = true;
                false
            }
        }
    }

    async fn check_pending_flush(&mut self) -> bool {
        if !self.live.is_empty() {
            return true;
        }
        let Some((call_id, _)) = self.pending_flush.take() else {
            return true;
        };
        self.start_idle_flush(call_id).await
    }

    async fn expire_pending_flush(&mut self) -> bool {
        let Some((call_id, _)) = self.pending_flush.take() else {
            return true;
        };
        if self.live.is_empty() {
            return self.start_idle_flush(call_id).await;
        }
        self.send_control(
            call_id,
            false,
            Some("Timed out waiting for idle state.".to_string()),
        )
        .await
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
            return self.start_idle_flush(call_id).await;
        }
        if timeout_s <= 0.0 {
            let msg = self.busy_flush_message();
            return self.send_control(call_id, false, Some(msg)).await;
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
        pass_rx: Option<&PassReceiver>,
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
            cancel_live(
                &req.rid,
                &mut self.live,
                &mut self.inflight,
                &mut self.realistic_live,
                self.realistic,
            );
            // Plugin rejections route through `send_terminal_abort`, which writes prompt_tokens=[0].
            let load = self.sample_current_load();
            let batch = abort_batch(self.idx, &req.rid, message, status, 0, load);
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
        cancel_live(
            &rid,
            &mut self.live,
            &mut self.inflight,
            &mut self.realistic_live,
            self.realistic,
        );
        self.live.insert(
            rid.clone(),
            LiveEntry {
                seq,
                prompt,
                waiting_for_mm_inputs,
            },
        );
        if let Some(rank) = self.realistic {
            let Some(rx) = pass_rx else {
                return false;
            };
            let (cache_salt, namespace) = sglang_cache_partition(
                req.cache_salt.as_deref(),
                req.extra_key.as_deref(),
                req.lora_id.as_deref(),
            );
            let lease = rank.submit(
                rid.clone(),
                req.input_ids,
                max_new,
                seq,
                cache_salt,
                namespace,
                rx,
            );
            self.realistic_live.insert(
                seq,
                LiveRealistic {
                    rid,
                    finish_reason,
                    emitted: 0,
                    _lease: lease,
                    _guard: InFlight::enter(),
                },
            );
        } else {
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
        }
        true
    }

    async fn handle_inbound(
        &mut self,
        inbound: Inbound,
        stopped: bool,
        forwarders: &mut JoinSet<()>,
        pass_rx: Option<&PassReceiver>,
    ) -> bool {
        match inbound {
            Inbound::Add(req) => self.handle_add(*req, stopped, forwarders, pass_rx).await,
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
                let Some(entry) = cancel_live(
                    &err.rid,
                    &mut self.live,
                    &mut self.inflight,
                    &mut self.realistic_live,
                    self.realistic,
                ) else {
                    return true;
                };
                let message = if err.error_msg.is_empty() {
                    "Aborted".to_string()
                } else {
                    err.error_msg
                };
                let load = self.sample_current_load();
                let batch = abort_batch(
                    self.idx,
                    &err.rid,
                    message,
                    Some(err.error_code),
                    entry.prompt,
                    load,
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
                cancel_live(
                    &rid,
                    &mut self.live,
                    &mut self.inflight,
                    &mut self.realistic_live,
                    self.realistic,
                );
                let load = self.sample_current_load();
                let batch = abort_batch(self.idx, &rid, message, status, 0, load);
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
                        cancel_live(
                            &rid,
                            &mut self.live,
                            &mut self.inflight,
                            &mut self.realistic_live,
                            self.realistic,
                        );
                        let load = self.sample_current_load();
                        let batch = abort_batch(self.idx, &rid, "Aborted".into(), None, 0, load);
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
                        if self.realistic.is_some() {
                            format!("{method} is not served on --zmq-wire sglang")
                        } else {
                            format!("{method} is not served on canned --zmq-wire sglang")
                        }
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

    async fn flush_pass_batch(&mut self, batch: PassBatch, active_tokens: u64) -> bool {
        let Some(rank) = self.realistic else {
            return true;
        };
        let Some((slim, any_finished)) = build_pass_batch(
            self.idx,
            batch,
            active_tokens,
            rank.kv_capacity_tokens,
            &mut self.live,
            &mut self.realistic_live,
            &mut self.load_cache,
            Instant::now(),
        ) else {
            return true;
        };
        if !push_batch(self.idx, self.output, self.counts, &slim).await {
            return false;
        }
        if any_finished {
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

async fn recv_pass(rx: &mut Option<PassReceiver>) -> Option<(PassBatch, u64)> {
    match rx {
        Some(rx) => rx.recv_with_active_tokens().await,
        None => std::future::pending().await,
    }
}

async fn recv_reset(
    pending: &mut VecDeque<(i64, oneshot::Receiver<bool>)>,
) -> (i64, Result<bool, oneshot::error::RecvError>) {
    match pending.front_mut() {
        Some((call_id, rx)) => (*call_id, rx.await),
        None => std::future::pending().await,
    }
}

async fn serve_connected(
    cfg: Arc<Config>,
    idx: u32,
    name: &str,
    input: impl RankInput,
    output: impl RankOutput,
    die_rx: watch::Receiver<bool>,
    shutdown: Pin<&mut impl Future<Output = ()>>,
) {
    let realistic = if cfg.realistic {
        Some(RealisticRank::new(&cfg, name))
    } else {
        None
    };
    serve_connected_with_realistic(cfg, idx, name, input, output, die_rx, shutdown, realistic)
        .await;
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal seam letting paused-clock tests inject an Engine and PassReceiver directly"
)]
async fn serve_connected_with_realistic(
    cfg: Arc<Config>,
    idx: u32,
    name: &str,
    mut input: impl RankInput,
    mut output: impl RankOutput,
    mut die_rx: watch::Receiver<bool>,
    mut shutdown: Pin<&mut impl Future<Output = ()>>,
    realistic_pair: Option<(RealisticRank, PassReceiver)>,
) {
    let counts = register_output_counts(name);
    let (out_tx, mut out_rx) =
        mpsc::channel::<(u64, BatchTokenIDSlimOutput)>(OUTPUT_CHANNEL_CAPACITY);
    let (realistic, mut pass_rx) = match realistic_pair {
        Some((rank, rx)) => (Some(rank), Some(rx)),
        None => (None, None),
    };
    let _oracle_guard = realistic.as_ref().map(|r| OracleGuard(r.clone()));
    let is_realistic = realistic.is_some();
    let (mut dead, mut closed, mut stopped) = (false, false, false);
    let mut forwarders = JoinSet::new();
    let mut state = RankState {
        cfg: &cfg,
        idx,
        output: &mut output,
        counts: &counts,
        out_tx: &out_tx,
        realistic: realistic.as_ref(),
        next_seq: 0,
        inflight: HashMap::new(),
        live: HashMap::new(),
        realistic_live: HashMap::new(),
        load_cache: LoadTailCache::default(),
        dead_engine: false,
        pending_flush: None,
        pending_resets: VecDeque::new(),
    };

    const SHUTDOWN_INPUT_DRAIN_LIMIT: usize = 64;

    loop {
        let drained = if is_realistic {
            state.live.is_empty()
        } else {
            out_rx.is_empty() && forwarders.is_empty()
        };
        if stopped && drained {
            // Last read before closing so buffered late Adds receive their shutdown abort; only
            // inbound frames count against the limit so stale pass batches cannot starve them.
            let mut input_drained = 0usize;
            while input_drained < SHUTDOWN_INPUT_DRAIN_LIMIT {
                let received = tokio::select! {
                    biased;
                    () = wait_dead(&mut die_rx) => { dead = true; break; }
                    (call_id, res) = recv_reset(&mut state.pending_resets), if !state.pending_resets.is_empty() => {
                        let _ = state.pending_resets.pop_front();
                        if !state.finish_pending_reset(call_id, res).await {
                            closed = true;
                            break;
                        }
                        continue;
                    }
                    pass = recv_pass(&mut pass_rx), if pass_rx.is_some() => match pass {
                        None => {
                            tracing::error!(
                                "zmq sglang {idx}: realistic engine exited with {} live request(s)",
                                state.live.len()
                            );
                            dead = true;
                            break;
                        }
                        Some((batch, active_tokens)) => {
                            if !state.flush_pass_batch(batch, active_tokens).await {
                                closed = true;
                                break;
                            }
                            continue;
                        }
                    },
                    r = input.recv_frames() => r,
                    () = tokio::task::yield_now(), if state.pending_resets.is_empty() => break,
                };
                match received {
                    Err(Error::HandshakeTimeout { .. }) => {}
                    Err(error) => {
                        tracing::info!("zmq sglang {idx}: input closed: {error}");
                        closed = true;
                        break;
                    }
                    Ok(frames) => {
                        input_drained += 1;
                        if let Some(inbound) = decode_inbound(idx, &frames, is_realistic) {
                            if !state
                                .handle_inbound(inbound, true, &mut forwarders, pass_rx.as_ref())
                                .await
                            {
                                closed = true;
                                break;
                            }
                        }
                    }
                }
            }
            while !dead && !closed && !state.pending_resets.is_empty() {
                tokio::select! {
                    biased;
                    () = wait_dead(&mut die_rx) => { dead = true; break; }
                    (call_id, res) = recv_reset(&mut state.pending_resets) => {
                        let _ = state.pending_resets.pop_front();
                        if !state.finish_pending_reset(call_id, res).await {
                            closed = true;
                            break;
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
                    pass = recv_pass(&mut pass_rx), if pass_rx.is_some() => Work::Pass(pass),
                    (call_id, res) = recv_reset(&mut state.pending_resets), if !state.pending_resets.is_empty() => {
                        Work::Reset(call_id, res)
                    }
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
                if let Some(inbound) = decode_inbound(idx, &frames, is_realistic) {
                    if !state
                        .handle_inbound(inbound, stopped, &mut forwarders, pass_rx.as_ref())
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
            Work::Pass(Some((batch, active_tokens))) => {
                if !state.flush_pass_batch(batch, active_tokens).await {
                    closed = true;
                    break;
                }
            }
            Work::Pass(None) => {
                tracing::error!(
                    "zmq sglang {idx}: realistic engine exited with {} live request(s)",
                    state.live.len()
                );
                dead = true;
                break;
            }
            Work::Reset(call_id, res) => {
                let _ = state.pending_resets.pop_front();
                if !state.finish_pending_reset(call_id, res).await {
                    closed = true;
                    break;
                }
            }
            Work::Joined => {}
        }
    }

    if retire_live_rank(name, die_rx) || state.dead_engine {
        dead = true;
    }
    if dead {
        forwarders.abort_all();
        while forwarders.join_next().await.is_some() {}
        state.pending_resets.clear();
        state.pending_flush = None;
        state.realistic_live.clear();
        drop(pass_rx);
        if let Some(rank) = &realistic {
            for rid in state.live.drain().map(|(id, _)| id) {
                rank.abort(&rid);
            }
            rank.retire();
        }
        if let Err(error) = state
            .output
            .send_frames(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
            .await
        {
            tracing::warn!("zmq sglang {idx}: dead-frame send failed: {error}");
        }
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else if !closed {
        // The clean exit path only runs once `stopped` and drained, so every queued row and
        // pending flush reset was already answered before exiting.
        drop(state);
        drop(pass_rx);
        if let Some(rank) = &realistic {
            rank.retire();
        }
        tokio::time::sleep(OUTPUT_LINGER).await;
    } else {
        forwarders.abort_all();
        state.pending_resets.clear();
        state.pending_flush = None;
        state.realistic_live.clear();
        drop(pass_rx);
        if let Some(rank) = &realistic {
            for rid in state.live.drain().map(|(id, _)| id) {
                rank.abort(&rid);
            }
            rank.retire();
        }
        drop(state);
    }
    drop(output);
}

#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        io::{sink as io_sink, Result as IoResult, Write},
        sync::{atomic::AtomicBool, Mutex, OnceLock, PoisonError},
    };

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
    use tokio::{task::JoinHandle, time::timeout};
    use tracing::instrument::WithSubscriber as _;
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

    #[expect(
        clippy::disallowed_methods,
        reason = "test spawns one rank per case and awaits it before returning"
    )]
    fn spawn_test_rank(fut: impl Future<Output = ()> + Send + 'static) -> JoinHandle<()> {
        tokio::spawn(fut)
    }

    #[expect(
        clippy::field_reassign_with_default,
        reason = "avoid external crate struct literal in test helper"
    )]
    fn encode_add_with_tokens(
        rid: &str,
        input_ids: Vec<u32>,
        max_new_tokens: Option<u32>,
        layout: SglangLayout,
    ) -> Vec<Bytes> {
        let mut req = TokenizedGenerateReqInput::default();
        req.rid = rid.into();
        req.input_ids = input_ids;
        req.sampling_params.max_new_tokens = max_new_tokens;
        req.stream = true;
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc add");
        let mut frames = Vec::with_capacity(2 + a.len());
        frames.push(SglangProtocol::add_frame());
        frames.push(Bytes::from(p));
        frames.extend(a);
        frames
    }

    fn realistic_unit_cfg(
        idx: u32,
        max_running: usize,
        kv_blocks: u64,
        decode_base_ms: f64,
        request_overhead_ms: f64,
    ) -> Arc<Config> {
        let mut cfg = (*sglang_unit_cfg(idx)).clone();
        cfg.realistic = true;
        cfg.output_tokens = 2;
        cfg.engine.block_size = 16;
        cfg.engine.kv_capacity_tokens = 16 * kv_blocks;
        cfg.engine.max_running = max_running;
        cfg.engine.max_batched_tokens = 256;
        cfg.engine.prefix_cache = true;
        cfg.engine.timing = crate::engine::TimingModel::Linear {
            prefill_tps: 100_000.0,
            decode_base_ms,
            decode_per_req_ms: 0.0,
        };
        cfg.engine.request_overhead_ms = request_overhead_ms;
        Arc::new(cfg)
    }

    fn encode_test_flush_with_timeout(call_id: i64, timeout_s: f64) -> Vec<Bytes> {
        let (type_frame, payload) =
            SglangProtocol::encode_utility(call_id, "flush_cache", &[OpaqueValue::F64(timeout_s)])
                .expect("enc flush")
                .expect("ctrl flush");
        vec![type_frame, Bytes::from(payload)]
    }

    fn decode_flush_success(frames: &[Bytes], layout: SglangLayout, want_call_id: i64) -> bool {
        let batch = SglangProtocol::decode_batch(frames, &layout).expect("decode flush reply");
        assert!(batch.outputs.is_empty());
        assert!(batch.load.is_none());
        let util = batch.utility.expect("flush_cache control reply");
        assert_eq!(util.call_id, want_call_id);
        let outcome = util.outcome.expect("flush_cache outcome");
        let entries = outcome.as_map().expect("flush_cache outcome map");
        entries
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("success"))
            .and_then(|(_, v)| v.as_bool())
            .expect("flush_cache success bool")
    }

    #[test]
    fn wire_load_from_pass_scales_active_pages_and_clamps_to_capacity() {
        let zero_cap = wire_load_from_pass(
            PassLoad {
                num_running: 2,
                num_waiting: 1,
                kv_active_pages: 3,
                kv_total_pages: 64,
            },
            48,
            0,
        );
        assert_eq!(zero_cap, WireLoad::default());

        let zero_pages = wire_load_from_pass(PassLoad::default(), 16, 1024);
        assert_eq!(zero_pages, WireLoad::default());

        let normal = wire_load_from_pass(
            PassLoad {
                num_running: 2,
                num_waiting: 3,
                kv_active_pages: 5,
                kv_total_pages: 64,
            },
            80,
            16 * 64,
        );
        assert_eq!(
            normal,
            WireLoad {
                num_running: 2,
                num_waiting: 3,
                kv_used_tokens: 80,
                kv_total_tokens: 1024,
            }
        );

        // Non-block-aligned capacity (24 with 2 referenced 16-token blocks -> 32 active tokens,
        // clamped once in token units to 24/24 even though kv_total_pages == 1).
        let unaligned = wire_load_from_pass(
            PassLoad {
                num_running: 1,
                num_waiting: 0,
                kv_active_pages: 1,
                kv_total_pages: 1,
            },
            32,
            24,
        );
        assert_eq!(
            unaligned,
            WireLoad {
                num_running: 1,
                num_waiting: 0,
                kv_used_tokens: 24,
                kv_total_tokens: 24,
            }
        );

        // Sub-block capacity (8 < 16) clamps active tokens to kv_capacity_tokens.
        let sub_block = wire_load_from_pass(
            PassLoad {
                num_running: 1,
                num_waiting: 0,
                kv_active_pages: 1,
                kv_total_pages: 1,
            },
            16,
            8,
        );
        assert_eq!(
            sub_block,
            WireLoad {
                num_running: 1,
                num_waiting: 0,
                kv_used_tokens: 8,
                kv_total_tokens: 8,
            }
        );
    }

    #[test]
    fn current_wire_load_uses_active_tokens_not_idle_cached_blocks() {
        let mut snap = LoadSnapshot {
            num_running_reqs: 1,
            num_waiting_reqs: 2,
            num_used_tokens: 32,
            num_cached_blocks: 10,
            ..LoadSnapshot::default()
        };
        assert_eq!(current_wire_load(&snap, 0), WireLoad::default());
        assert_eq!(
            current_wire_load(&snap, 1024),
            WireLoad {
                num_running: 1,
                num_waiting: 2,
                kv_used_tokens: 32,
                kv_total_tokens: 1024,
            }
        );
        // Idle cached blocks alone with zero active tokens report 0 used tokens.
        snap.num_running_reqs = 0;
        snap.num_waiting_reqs = 0;
        snap.num_used_tokens = 0;
        assert_eq!(
            current_wire_load(&snap, 1024),
            WireLoad {
                num_running: 0,
                num_waiting: 0,
                kv_used_tokens: 0,
                kv_total_tokens: 1024,
            }
        );
        // Over-capacity active tokens clamp to kv_capacity_tokens.
        snap.num_used_tokens = 2048;
        assert_eq!(current_wire_load(&snap, 1024).kv_used_tokens, 1024);
    }

    #[tokio::test(start_paused = true)]
    async fn load_tail_cache_reuses_sample_within_50ms_and_refreshes_at_boundary() {
        let mut cache = LoadTailCache::default();
        let mut calls = 0u32;
        let t0 = Instant::now();
        let first = WireLoad {
            num_running: 1,
            num_waiting: 2,
            kv_used_tokens: 32,
            kv_total_tokens: 1024,
        };
        let second = WireLoad {
            num_running: 2,
            num_waiting: 0,
            kv_used_tokens: 64,
            kv_total_tokens: 1024,
        };
        let third = WireLoad {
            num_running: 0,
            num_waiting: 0,
            kv_used_tokens: 0,
            kv_total_tokens: 1024,
        };

        assert_eq!(
            cache.sample(t0, || {
                calls += 1;
                first
            }),
            first
        );
        assert_eq!(calls, 1);

        tokio::time::advance(Duration::from_millis(49)).await;
        assert_eq!(
            cache.sample(Instant::now(), || {
                calls += 1;
                second
            }),
            first,
            "within 50ms window must reuse cached load without invoking fresh"
        );
        assert_eq!(calls, 1);

        tokio::time::advance(Duration::from_millis(1)).await;
        assert_eq!(
            cache.sample(Instant::now(), || {
                calls += 1;
                second
            }),
            second,
            "at exact 50ms boundary must refresh load"
        );
        assert_eq!(calls, 2);

        tokio::time::advance(Duration::from_millis(49)).await;
        assert_eq!(
            cache.sample(Instant::now(), || {
                calls += 1;
                third
            }),
            second,
            "49ms after refresh must reuse refreshed load"
        );
        assert_eq!(calls, 2);
    }

    #[test]
    fn slim_batch_rows_encodes_multi_row_load_and_decodes_via_sglang_protocol() {
        let cfg = sglang_unit_cfg(350);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, 350, "zmq:350"));
        let rows = [
            Row {
                rid: "r-a",
                tok: Some(11),
                reason: "",
                message: None,
                status: None,
                prompt: 16,
                comp: 1,
                cached: 16,
            },
            Row {
                rid: "r-b",
                tok: Some(22),
                reason: "length",
                message: None,
                status: None,
                prompt: 14,
                comp: 2,
                cached: 0,
            },
        ];
        let load = WireLoad {
            num_running: 2,
            num_waiting: 1,
            kv_used_tokens: 48,
            kv_total_tokens: 1024,
        };
        let encoded = encode_msgpack(&slim_batch_rows(350, &rows, load)).expect("encode");
        let decoded =
            SglangProtocol::decode_batch(&[Bytes::from(encoded)], &layout).expect("decode");
        assert!(decoded.utility.is_none());
        assert_eq!(decoded.engine_index, 350);
        assert_eq!(decoded.outputs.len(), 2);
        assert_eq!(decoded.outputs[0].request_id.as_str(), "r-a");
        assert_eq!(decoded.outputs[0].output_ids, vec![11]);
        assert_eq!(decoded.outputs[0].finish_reason, None);
        assert_eq!(decoded.outputs[0].cached_tokens, 16);
        assert_eq!(decoded.outputs[1].request_id.as_str(), "r-b");
        assert_eq!(decoded.outputs[1].output_ids, vec![22]);
        assert_eq!(decoded.outputs[1].finish_reason.as_deref(), Some("length"));
        assert_eq!(decoded.outputs[1].completion_tokens, 2);
        let dec_load = decoded.load.expect("non-zero kv_total_tokens decodes load");
        assert_eq!((dec_load.num_running, dec_load.num_waiting), (2, 1));
        assert!((dec_load.kv_cache_usage - 48.0 / 1024.0).abs() < 1e-12);

        let no_load = encode_msgpack(&slim_batch_rows(350, &rows[..1], WireLoad::default()))
            .expect("encode zero");
        let dec_zero =
            SglangProtocol::decode_batch(&[Bytes::from(no_load)], &layout).expect("decode zero");
        assert!(dec_zero.load.is_none());
    }

    #[tokio::test(start_paused = true)]
    async fn build_pass_batch_joins_finishes_maps_stop_skips_dropped_and_respects_50ms_cache() {
        let mut live = HashMap::from([
            (
                "r-stop".to_string(),
                LiveEntry {
                    seq: 1,
                    prompt: 16,
                    waiting_for_mm_inputs: false,
                },
            ),
            (
                "r-len".to_string(),
                LiveEntry {
                    seq: 2,
                    prompt: 14,
                    waiting_for_mm_inputs: false,
                },
            ),
            (
                "r-abort".to_string(),
                LiveEntry {
                    seq: 3,
                    prompt: 8,
                    waiting_for_mm_inputs: false,
                },
            ),
            (
                "r-zero".to_string(),
                LiveEntry {
                    seq: 4,
                    prompt: 16,
                    waiting_for_mm_inputs: false,
                },
            ),
            (
                "r-dup".to_string(),
                LiveEntry {
                    seq: 20,
                    prompt: 12,
                    waiting_for_mm_inputs: false,
                },
            ),
        ]);
        let mut realistic_live = HashMap::from([
            (
                1,
                LiveRealistic {
                    rid: "r-stop".into(),
                    finish_reason: "stop",
                    emitted: 0,
                    _lease: PassLease::dummy_for_test(),
                    _guard: InFlight::enter(),
                },
            ),
            (
                2,
                LiveRealistic {
                    rid: "r-len".into(),
                    finish_reason: "length",
                    emitted: 0,
                    _lease: PassLease::dummy_for_test(),
                    _guard: InFlight::enter(),
                },
            ),
            (
                3,
                LiveRealistic {
                    rid: "r-abort".into(),
                    finish_reason: "length",
                    emitted: 0,
                    _lease: PassLease::dummy_for_test(),
                    _guard: InFlight::enter(),
                },
            ),
            (
                4,
                LiveRealistic {
                    rid: "r-zero".into(),
                    finish_reason: "length",
                    emitted: 0,
                    _lease: PassLease::dummy_for_test(),
                    _guard: InFlight::enter(),
                },
            ),
            (
                10,
                LiveRealistic {
                    rid: "r-dup".into(),
                    finish_reason: "length",
                    emitted: 0,
                    _lease: PassLease::dummy_for_test(),
                    _guard: InFlight::enter(),
                },
            ),
        ]);
        let mut cache = LoadTailCache::default();

        // Empty/unknown/abort-only pass returns None without priming load_cache.
        let empty = PassBatch {
            events: vec![
                (
                    99,
                    GenEvent::Token {
                        token_id: 1,
                        prompt_tokens: 4,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    3,
                    GenEvent::Done {
                        finish_reason: "abort",
                        prompt_tokens: 8,
                        completion_tokens: 0,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
            ],
            pass_load: PassLoad {
                num_running: 9,
                num_waiting: 9,
                kv_active_pages: 9,
                kv_total_pages: 64,
            },
        };
        assert!(build_pass_batch(
            351,
            empty,
            144,
            1024,
            &mut live,
            &mut realistic_live,
            &mut cache,
            Instant::now(),
        )
        .is_none());
        assert!(
            cache.cached.is_none(),
            "empty pass must not prime load cache"
        );
        assert!(!live.contains_key("r-abort"));

        // Pass 1: r-stop finishes (mapped to "stop"), r-len emits non-terminal token 1 with cached=8,
        // r-zero emits a finish-only Done (no token in pass) with cached=16, and stale seq=10 for
        // superseded r-dup must not remove live["r-dup"] (seq=20).
        let p1 = PassBatch {
            events: vec![
                (
                    1,
                    GenEvent::Token {
                        token_id: 101,
                        prompt_tokens: 16,
                        cached_tokens: 16,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    2,
                    GenEvent::Token {
                        token_id: 201,
                        prompt_tokens: 14,
                        cached_tokens: 8,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    1,
                    GenEvent::Done {
                        finish_reason: "length",
                        prompt_tokens: 16,
                        completion_tokens: 1,
                        cached_tokens: 16,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    4,
                    GenEvent::Done {
                        finish_reason: "length",
                        prompt_tokens: 16,
                        completion_tokens: 0,
                        cached_tokens: 16,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    10,
                    GenEvent::Done {
                        finish_reason: "length",
                        prompt_tokens: 12,
                        completion_tokens: 0,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
            ],
            pass_load: PassLoad {
                num_running: 2,
                num_waiting: 1,
                kv_active_pages: 3,
                kv_total_pages: 64,
            },
        };
        let (b1, fin1) = build_pass_batch(
            351,
            p1,
            48,
            1024,
            &mut live,
            &mut realistic_live,
            &mut cache,
            Instant::now(),
        )
        .expect("pass 1 batch");
        assert!(fin1);
        assert_eq!(b1.rids, vec!["r-stop", "r-len", "r-zero", "r-dup"]);
        assert_eq!(b1.output_ids, vec![vec![101], vec![201], vec![], vec![]]);
        assert_eq!(b1.finished_reasons, vec!["stop", "", "length", "length"]);
        assert_eq!(b1.prompt_tokens, vec![16, 14, 16, 12]);
        assert_eq!(b1.completion_tokens, vec![1, 1, 0, 0]);
        assert_eq!(b1.cached_tokens, vec![16, 8, 16, 0]);
        assert_eq!(
            (
                b1.num_running,
                b1.num_waiting,
                b1.kv_used_tokens,
                b1.kv_total_tokens
            ),
            (2, 1, 48, 1024)
        );
        assert!(!live.contains_key("r-stop") && !live.contains_key("r-zero"));
        assert_eq!(live.get("r-len").map(|e| e.seq), Some(2));
        assert_eq!(
            live.get("r-dup").map(|e| e.seq),
            Some(20),
            "stale seq=10 Done must not remove superseded live entry seq=20"
        );
        live.remove("r-dup");

        // Pass 2 at +20ms (< 50ms) keeps pass 1's cached load tail; finish joins r-len as "length".
        tokio::time::advance(Duration::from_millis(20)).await;
        let p2 = PassBatch {
            events: vec![
                (
                    2,
                    GenEvent::Token {
                        token_id: 202,
                        prompt_tokens: 14,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
                (
                    2,
                    GenEvent::Done {
                        finish_reason: "length",
                        prompt_tokens: 14,
                        completion_tokens: 2,
                        cached_tokens: 0,
                        scheduling: Vec::new(),
                    },
                ),
            ],
            pass_load: PassLoad {
                num_running: 1,
                num_waiting: 0,
                kv_active_pages: 1,
                kv_total_pages: 64,
            },
        };
        let (b2, fin2) = build_pass_batch(
            351,
            p2,
            16,
            1024,
            &mut live,
            &mut realistic_live,
            &mut cache,
            Instant::now(),
        )
        .expect("pass 2 batch");
        assert!(fin2);
        assert_eq!(b2.rids, vec!["r-len"]);
        assert_eq!(b2.finished_reasons, vec!["length"]);
        assert_eq!(b2.completion_tokens, vec![2]);
        assert_eq!(
            (
                b2.num_running,
                b2.num_waiting,
                b2.kv_used_tokens,
                b2.kv_total_tokens
            ),
            (2, 1, 48, 1024),
            "pass within 50ms must reuse pass 1 cached load tail"
        );
        assert!(live.is_empty() && realistic_live.is_empty());
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_refreshes_load_tail_at_50ms_boundary_and_reports_active_only_kv(
    ) {
        let idx = 352u32;
        let name = format!("zmq:{idx}");
        // decode_base_ms = 20ms (< 50ms refresh window), max_running = 1, 64 blocks (1024 tokens).
        let cfg = realistic_unit_cfg(idx, 1, 64, 20.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let engine = rank_handle.engine.clone();
        engine.pause();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async move {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // Must be oracle-only (not in fleet_engines, so /admin/fault/zmq:<idx>/* stays 404).
        assert!(crate::engine::fleet_engines()
            .iter()
            .all(|e| e.name() != name));
        assert!(crate::engine::oracle_only_engines()
            .iter()
            .any(|e| e.name() == name));

        // Queue req A (16 tokens, 2 output tokens -> finishes at t≈20ms) and req B (14 tokens,
        // 1 output token -> waits behind max_running=1, then runs at t≈20ms with num_waiting=0,
        // still inside the 50ms cache window from pass 1 at t≈0ms).
        in_tx
            .send(encode_add_with_tokens(
                "ra",
                (1..=16).collect(),
                Some(2),
                layout,
            ))
            .expect("send ra");
        in_tx
            .send(encode_add_with_tokens(
                "rb",
                (101..=114).collect(),
                Some(1),
                layout,
            ))
            .expect("send rb");
        timeout(TEST_TIMEOUT, async {
            while engine.in_flight() < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("both queued while paused");
        engine.resume();

        // Collect all 3 output batches (2 for ra, 1 for rb).
        let mut batches = Vec::new();
        timeout(TEST_TIMEOUT, async {
            while batches.len() < 3 {
                let frames = out_rx.recv().await.expect("out frame");
                batches.push(SglangProtocol::decode_batch(&frames, &layout).expect("decode"));
            }
        })
        .await
        .expect("all 3 passes delivered");

        // Pass 1 (t≈0ms, fresh): ra running (2 active blocks = 32 tokens), rb waiting (1).
        let l0 = batches[0].load.expect("load 0");
        assert_eq!((l0.num_running, l0.num_waiting), (1, 1));
        assert!((l0.kv_cache_usage - 32.0 / 1024.0).abs() < 1e-12);
        assert_eq!(batches[0].outputs[0].request_id.as_str(), "ra");
        assert_eq!(batches[0].outputs[0].finish_reason, None);

        // Pass 2 (ra finishes at t≈20ms) and Pass 3 (rb runs at t≈20ms with engine num_waiting=0,
        // 1 active block): both are < 50ms after t=0 so the plugin's 50ms cache returns (1, 1, 32).
        assert_eq!(batches[1].outputs[0].request_id.as_str(), "ra");
        assert_eq!(
            batches[1].outputs[0].finish_reason.as_deref(),
            Some("length")
        );
        assert_eq!(batches[2].outputs[0].request_id.as_str(), "rb");
        assert_eq!(
            batches[2].outputs[0].finish_reason.as_deref(),
            Some("length")
        );
        let l2 = batches[2].load.expect("cached load on rb");
        assert_eq!(
            (l2.num_running, l2.num_waiting),
            (1, 1),
            "rb pass within 50ms window must reuse pass 1 cached tail rather than fresh (1, 0)"
        );
        assert!((l2.kv_cache_usage - 32.0 / 1024.0).abs() < 1e-12);

        // Advance past 50ms cache window, then send rc (8 tokens -> 1 active block = 16 tokens).
        // ra's finished 16-token block is cached in the pool (idle, evictable), NOT active!
        tokio::time::sleep(Duration::from_millis(60)).await;
        in_tx
            .send(encode_add_with_tokens(
                "rc",
                (201..=208).collect(),
                Some(1),
                layout,
            ))
            .expect("send rc");
        let frames_c = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("rc recv")
            .expect("rc frame");
        let bc = SglangProtocol::decode_batch(&frames_c, &layout).expect("decode rc");
        assert_eq!(bc.outputs[0].request_id.as_str(), "rc");
        assert_eq!(bc.outputs[0].cached_tokens, 0);
        let lc = bc.load.expect("load rc");
        assert_eq!((lc.num_running, lc.num_waiting), (1, 0));
        assert!(
            (lc.kv_cache_usage - 16.0 / 1024.0).abs() < 1e-12,
            "idle cached block from ra must not inflate active kv_used_tokens (got {})",
            lc.kv_cache_usage
        );
        assert!(
            engine.load().num_cached_blocks >= 1,
            "prefix cache must hold idle cached blocks while active kv_used_tokens excludes them"
        );

        stop_tx.send(()).expect("rank still running");
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits")
            .expect("rank join");
        assert!(
            crate::engine::oracle_only_engines()
                .iter()
                .all(|e| e.name() != name),
            "OracleGuard must retire engine on rank exit"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_prefix_cache_hit_and_flush_cache_clears_engine_pool() {
        let idx = 353u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async move {
                        let _ = stop_rx.await;
                    }),
                )
                .await;
            }
        });

        let shared_prompt: Vec<u32> = (1..=20).collect();

        // Request 1 warms one full 16-token prefix block.
        in_tx
            .send(encode_add_with_tokens(
                "warm",
                shared_prompt.clone(),
                Some(1),
                layout,
            ))
            .expect("send warm");
        let f1 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("warm recv")
            .expect("warm frame");
        let b1 = SglangProtocol::decode_batch(&f1, &layout).expect("decode warm");
        assert_eq!(b1.outputs[0].request_id.as_str(), "warm");
        assert_eq!(b1.outputs[0].cached_tokens, 0);
        assert_eq!(b1.outputs[0].finish_reason.as_deref(), Some("length"));

        // Request 2 hits the cached 16-token block.
        in_tx
            .send(encode_add_with_tokens(
                "hit",
                shared_prompt.clone(),
                Some(1),
                layout,
            ))
            .expect("send hit");
        let f2 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("hit recv")
            .expect("hit frame");
        let b2 = SglangProtocol::decode_batch(&f2, &layout).expect("decode hit");
        assert_eq!(b2.outputs[0].request_id.as_str(), "hit");
        assert_eq!(b2.outputs[0].cached_tokens, 16);

        // Idle flush_cache clears Engine's prefix cache and answers success = true.
        in_tx
            .send(encode_test_flush_frames(90))
            .expect("send flush");
        let ff = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("flush recv")
            .expect("flush frame");
        assert!(decode_flush_success(&ff, layout, 90));

        // Request 3 after flush_cache sees cached_tokens == 0.
        in_tx
            .send(encode_add_with_tokens(
                "cold",
                shared_prompt,
                Some(1),
                layout,
            ))
            .expect("send cold");
        let f3 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("cold recv")
            .expect("cold frame");
        let b3 = SglangProtocol::decode_batch(&f3, &layout).expect("decode cold");
        assert_eq!(b3.outputs[0].request_id.as_str(), "cold");
        assert_eq!(b3.outputs[0].cached_tokens, 0);

        stop_tx.send(()).expect("rank still running");
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_premature_engine_eof_with_delayed_overhead_emits_only_dead_and_drops_flush(
    ) {
        let idx = 354u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 1, 64, 60.0, 60_000.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let engine = rank_handle.engine.clone();
        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(std::future::pending::<()>()),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        in_tx
            .send(encode_add_with_tokens(
                "a",
                vec![1, 2, 3, 4],
                Some(20),
                layout,
            ))
            .expect("send a");
        in_tx
            .send(encode_add_with_tokens(
                "b",
                vec![5, 6, 7, 8],
                Some(2),
                layout,
            ))
            .expect("send b");
        in_tx
            .send(encode_test_flush_with_timeout(91, 30.0))
            .expect("send waiting flush");

        // Wait until A has executed a pass (delayed 60s in deliver) and B waits behind max_running=1.
        timeout(TEST_TIMEOUT, async {
            loop {
                let snap = engine.load();
                if snap.num_running_reqs == 1 && snap.num_waiting_reqs == 1 {
                    return;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("a running and b waiting");

        let counts = rank_output_counts(&name).expect("output counts");
        assert!(engine.is_live(), "engine must be live before explicit stop");
        assert!(
            !task.is_finished(),
            "rank must be running before explicit stop"
        );
        assert_eq!(engine.in_flight(), 2);
        assert_eq!(counts.read(), (0, 0), "no delayed batch pushed before stop");
        match out_rx.try_recv() {
            Err(mpsc::error::TryRecvError::Empty) => {}
            Err(mpsc::error::TryRecvError::Disconnected) => {
                panic!("output closed before explicit stop")
            }
            Ok(_) => panic!("no batch or flush reply may be emitted before stop"),
        }

        engine.stop_for_test();
        let msg = timeout(Duration::from_secs(1), out_rx.recv())
            .await
            .expect("rank must emit ENGINE_CORE_DEAD long before 60s overhead deadline")
            .expect("sentinel frame");
        assert_eq!(
            msg,
            vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)],
            "premature engine EOF must emit only ENGINE_CORE_DEAD and drop pending flush"
        );
        timeout(Duration::from_secs(2), task)
            .await
            .expect("rank must exit after ENGINE_CORE_DEAD")
            .expect("rank join");
        assert_eq!(counts.read(), (0, 0));
        match out_rx.try_recv() {
            Err(mpsc::error::TryRecvError::Disconnected) => {}
            Err(mpsc::error::TryRecvError::Empty) => panic!("output sender must drop on rank exit"),
            Ok(_) => panic!("no extra frame allowed after ENGINE_CORE_DEAD"),
        }
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_shutdown_drain_aborts_late_add_with_load_and_flushes_cache()
    {
        let idx = 355u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        in_tx
            .send(encode_add_with_tokens(
                "late-real",
                vec![7, 8],
                Some(2),
                layout,
            ))
            .expect("queue late add");
        in_tx
            .send(encode_test_flush_frames(92))
            .expect("queue flush");

        timeout(
            TEST_TIMEOUT,
            serve_connected_with_realistic(
                cfg,
                idx,
                &name,
                TestInput(in_rx),
                TestOutput::new(out_tx),
                die_rx,
                pin!(std::future::ready(())),
                Some((rank_handle, pass_rx)),
            ),
        )
        .await
        .expect("realistic shutdown drain exits");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(msgs.len(), 2);
        let first = SglangProtocol::decode_batch(&msgs[0], &layout).expect("decode late abort");
        assert!(first.utility.is_none());
        assert_eq!(first.outputs.len(), 1);
        assert_eq!(first.outputs[0].request_id.as_str(), "late-real");
        assert_eq!(first.outputs[0].finish_reason.as_deref(), Some("abort"));
        assert_eq!(
            first.outputs[0].finish_message.as_deref(),
            Some("rank is shutting down")
        );
        let load = first
            .load
            .expect("realistic shutdown abort carries load tail");
        assert_eq!((load.num_running, load.num_waiting), (0, 0));
        assert!((load.kv_cache_usage - 0.0).abs() < 1e-12);
        assert!(decode_flush_success(&msgs[1], layout, 92));
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_premature_engine_eof_when_stopped_and_drained_sends_dead() {
        let idx = 356u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let engine = rank_handle.engine.clone();

        // Stop the engine before serve_connected enters the stopped-and-drained path.
        engine.stop_for_test();
        timeout(Duration::from_secs(1), async {
            while engine.is_live() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("engine stopped");

        timeout(
            TEST_TIMEOUT,
            serve_connected_with_realistic(
                cfg,
                idx,
                &name,
                TestInput(in_rx),
                TestOutput::new(out_tx),
                die_rx,
                pin!(std::future::ready(())),
                Some((rank_handle, pass_rx)),
            ),
        )
        .await
        .expect("stopped drained rank with dead engine exits");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs,
            vec![vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]],
            "premature engine EOF on stopped drained realistic rank must emit ENGINE_CORE_DEAD"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_shared_pass_multi_row_preemption_and_busy_flush_counts() {
        // 1. Two concurrent requests share both passes -> 2 batch messages, 4 total output rows.
        {
            let idx = 357u32;
            let name = format!("zmq:{idx}");
            let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
            let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
            let (die_tx, die_rx) = watch::channel(false);
            register_live_rank(&name, die_tx);
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            let (in_tx, in_rx) = mpsc::unbounded_channel();
            let (out_tx, mut out_rx) = mpsc::unbounded_channel();
            let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
            let engine = rank_handle.engine.clone();
            engine.pause();

            let task = spawn_test_rank({
                let cfg = Arc::clone(&cfg);
                let name = name.clone();
                async move {
                    serve_connected_with_realistic(
                        cfg,
                        idx,
                        &name,
                        TestInput(in_rx),
                        TestOutput::new(out_tx),
                        die_rx,
                        pin!(async move {
                            let _ = stop_rx.await;
                        }),
                        Some((rank_handle, pass_rx)),
                    )
                    .await;
                }
            });

            in_tx
                .send(encode_add_with_tokens(
                    "sa",
                    (1..=14).collect(),
                    Some(2),
                    layout,
                ))
                .expect("send sa");
            in_tx
                .send(encode_add_with_tokens(
                    "sb",
                    (101..=114).collect(),
                    Some(2),
                    layout,
                ))
                .expect("send sb");
            timeout(TEST_TIMEOUT, async {
                while engine.in_flight() < 2 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("both queued");
            assert!(engine.reset_prefix_cache(false).await);

            // Busy flush_cache(0.0) reports exact waiting=2, running=0 while paused.
            in_tx
                .send(encode_test_flush_frames(93))
                .expect("send busy flush");
            let bf = timeout(TEST_TIMEOUT, out_rx.recv())
                .await
                .expect("busy flush recv")
                .expect("busy flush frame");
            let util = SglangProtocol::decode_batch(&bf, &layout)
                .expect("dec busy flush")
                .utility
                .expect("utility");
            assert_eq!(util.call_id, 93);
            let entries = util
                .outcome
                .expect("outcome")
                .as_map()
                .expect("map")
                .to_vec();
            let ok = entries
                .iter()
                .find(|(k, _)| *k == OpaqueValue::from("success"))
                .and_then(|(_, v)| v.as_bool());
            let msg = entries
                .iter()
                .find(|(k, _)| *k == OpaqueValue::from("message"))
                .and_then(|(_, v)| v.as_str())
                .expect("busy message");
            assert_eq!(ok, Some(false));
            assert!(
                msg.contains("#queue-req: 2, #running-req: 0"),
                "expected exact paused queue/running counts, got {msg:?}"
            );

            let counts = rank_output_counts(&name).expect("counts");
            assert_eq!(counts.read(), (0, 0));
            engine.resume();

            let f1 = timeout(TEST_TIMEOUT, out_rx.recv())
                .await
                .expect("p1")
                .expect("p1 frame");
            let f2 = timeout(TEST_TIMEOUT, out_rx.recv())
                .await
                .expect("p2")
                .expect("p2 frame");
            let b1 = SglangProtocol::decode_batch(&f1, &layout).expect("dec p1");
            let b2 = SglangProtocol::decode_batch(&f2, &layout).expect("dec p2");
            assert_eq!(b1.outputs.len(), 2);
            assert_eq!(b2.outputs.len(), 2);
            for o in &b1.outputs {
                assert_eq!(o.finish_reason, None);
                assert_eq!(o.completion_tokens, 1);
            }
            for o in &b2.outputs {
                assert_eq!(o.finish_reason.as_deref(), Some("length"));
                assert_eq!(o.completion_tokens, 2);
            }
            let l2 = b2.load.expect("p2 load");
            assert_eq!((l2.num_running, l2.num_waiting), (2, 0));
            assert!((l2.kv_cache_usage - 32.0 / 1024.0).abs() < 1e-12);

            stop_tx.send(()).expect("rank still running");
            timeout(TEST_TIMEOUT, task)
                .await
                .expect("stop")
                .expect("join");
            assert_eq!(counts.read(), (2, 4));
        }

        // 2. Tight 2-block KV pool (32 tokens) triggers preemption on pass 3 -> (running=1, waiting=1, usage=1.0).
        {
            let idx = 358u32;
            let name = format!("zmq:{idx}");
            let mut cfg = (*realistic_unit_cfg(idx, 2, 2, 60.0, 0.0)).clone();
            cfg.engine.prefix_cache = false;
            let cfg = Arc::new(cfg);
            let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
            let (die_tx, die_rx) = watch::channel(false);
            register_live_rank(&name, die_tx);
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            let (in_tx, in_rx) = mpsc::unbounded_channel();
            let (out_tx, mut out_rx) = mpsc::unbounded_channel();
            let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
            let engine = rank_handle.engine.clone();
            engine.pause();

            let task = spawn_test_rank({
                let cfg = Arc::clone(&cfg);
                let name = name.clone();
                async move {
                    serve_connected_with_realistic(
                        cfg,
                        idx,
                        &name,
                        TestInput(in_rx),
                        TestOutput::new(out_tx),
                        die_rx,
                        pin!(async move {
                            let _ = stop_rx.await;
                        }),
                        Some((rank_handle, pass_rx)),
                    )
                    .await;
                }
            });

            in_tx
                .send(encode_add_with_tokens(
                    "pa",
                    (1..=14).collect(),
                    Some(3),
                    layout,
                ))
                .expect("send pa");
            in_tx
                .send(encode_add_with_tokens(
                    "pb",
                    (101..=114).collect(),
                    Some(3),
                    layout,
                ))
                .expect("send pb");
            timeout(TEST_TIMEOUT, async {
                while engine.in_flight() < 2 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("both queued");
            engine.resume();

            let mut saw_preempted_load = false;
            let mut finished = HashSet::new();
            timeout(TEST_TIMEOUT, async {
                while finished.len() < 2 {
                    let f = out_rx.recv().await.expect("frame");
                    let b = SglangProtocol::decode_batch(&f, &layout).expect("dec");
                    let l = b.load.expect("load");
                    if l.num_running == 1
                        && l.num_waiting == 1
                        && (l.kv_cache_usage - 1.0).abs() < 1e-12
                    {
                        saw_preempted_load = true;
                    }
                    for o in &b.outputs {
                        if o.finish_reason.as_deref() == Some("length") {
                            assert!(finished.insert(o.request_id.as_str().to_string()));
                        }
                    }
                }
            })
            .await
            .expect("both finish after preemption");
            assert!(
                saw_preempted_load,
                "preemption pass must report (running=1, waiting=1, kv_cache_usage=1.0)"
            );
            assert_eq!(
                finished,
                HashSet::from(["pa".to_string(), "pb".to_string()])
            );

            stop_tx.send(()).expect("rank still running");
            timeout(TEST_TIMEOUT, task)
                .await
                .expect("stop")
                .expect("join");
        }
    }

    struct HookedInput {
        rx: mpsc::UnboundedReceiver<Vec<Bytes>>,
        on_recv: Option<Box<dyn FnOnce() + Send>>,
    }

    impl RankInput for HookedInput {
        async fn recv_frames(&mut self) -> engine_zmq_client::Result<Vec<Bytes>> {
            let frames = self.rx.recv().await.ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "hooked input closed",
                ))
            })?;
            if let Some(hook) = self.on_recv.take() {
                hook();
            }
            Ok(frames)
        }
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_flush_cache_when_engine_gone_emits_only_dead() {
        let idx = 359u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let stop_engine = rank_handle.engine.clone();

        // Ready shutdown enters the biased drain select (`recv_reset` before `recv_pass`), so
        // StopForTest ahead of ResetPrefixCache deterministically sets `state.dead_engine = true`.
        in_tx
            .send(encode_test_flush_frames(94))
            .expect("queue flush");
        let input = HookedInput {
            rx: in_rx,
            on_recv: Some(Box::new(move || stop_engine.stop_for_test())),
        };
        let retired_before_sentinel = Arc::new(AtomicBool::new(false));
        let retired_flag = Arc::clone(&retired_before_sentinel);
        let check_name = name.clone();
        let output = TestOutput::with_hook(out_tx, move |frames| {
            if frames.len() == 1 && frames[0].as_ref() == ENGINE_CORE_DEAD_SENTINEL {
                retired_flag.store(!send_engine_dead(&check_name), Ordering::SeqCst);
            }
        });

        timeout(
            TEST_TIMEOUT,
            serve_connected_with_realistic(
                cfg,
                idx,
                &name,
                input,
                output,
                die_rx,
                pin!(std::future::ready(())),
                Some((rank_handle, pass_rx)),
            ),
        )
        .await
        .expect("rank must exit after engine dies during flush_cache reset");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs,
            vec![vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]],
            "engine dying during idle flush_cache reset must emit only ENGINE_CORE_DEAD"
        );
        assert!(
            retired_before_sentinel.load(Ordering::SeqCst),
            "dead_engine exit must call retire_live_rank before sending ENGINE_CORE_DEAD"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_clean_shutdown_drains_running_request_before_exit() {
        let idx = 370u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async move {
                        let _ = stop_rx.await;
                    }),
                )
                .await;
            }
        });

        in_tx
            .send(encode_add_with_tokens(
                "r-drain",
                (1..=14).collect(),
                Some(3),
                layout,
            ))
            .expect("send r-drain");

        // Receive token 1 while r-drain still has 2 tokens to generate, then trigger shutdown.
        let f1 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok1 recv")
            .expect("tok1 frame");
        let b1 = SglangProtocol::decode_batch(&f1, &layout).expect("dec tok1");
        assert_eq!(b1.outputs.len(), 1);
        assert_eq!(b1.outputs[0].request_id.as_str(), "r-drain");
        assert_eq!(b1.outputs[0].completion_tokens, 1);
        assert_eq!(b1.outputs[0].finish_reason, None);

        stop_tx.send(()).expect("rank still running");

        let f2 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok2 recv")
            .expect("tok2 frame must arrive before shutdown exit");
        let b2 = SglangProtocol::decode_batch(&f2, &layout).expect("dec tok2");
        assert_eq!(b2.outputs[0].request_id.as_str(), "r-drain");
        assert_eq!(b2.outputs[0].completion_tokens, 2);
        assert_eq!(b2.outputs[0].finish_reason, None);

        let f3 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok3 recv")
            .expect("tok3 frame must arrive before shutdown exit");
        let b3 = SglangProtocol::decode_batch(&f3, &layout).expect("dec tok3");
        assert_eq!(b3.outputs[0].request_id.as_str(), "r-drain");
        assert_eq!(b3.outputs[0].completion_tokens, 3);
        assert_eq!(b3.outputs[0].finish_reason.as_deref(), Some("length"));

        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits cleanly after draining")
            .expect("rank join");
        let counts = rank_output_counts(&name).expect("counts");
        assert_eq!(counts.read(), (3, 3));
        match out_rx.try_recv() {
            Err(mpsc::error::TryRecvError::Disconnected) => {}
            other => panic!("expected closed output channel after clean drain, got {other:?}"),
        }
    }

    #[expect(
        clippy::field_reassign_with_default,
        reason = "avoid external crate struct literal in test helper"
    )]
    fn encode_partitioned_add(
        rid: &str,
        input_ids: Vec<u32>,
        max_new_tokens: Option<u32>,
        cache_salt: Option<&str>,
        extra_key: Option<&str>,
        lora_id: Option<&str>,
        layout: SglangLayout,
    ) -> Vec<Bytes> {
        let mut req = TokenizedGenerateReqInput::default();
        req.rid = rid.into();
        req.input_ids = input_ids;
        req.sampling_params.max_new_tokens = max_new_tokens;
        req.stream = true;
        req.cache_salt = cache_salt.map(str::to_string);
        req.extra_key = extra_key.map(str::to_string);
        req.lora_id = lora_id.map(str::to_string);
        let (p, a) =
            SglangProtocol::encode_add(&SglangRequest::Generate(req), &layout).expect("enc add");
        let mut frames = Vec::with_capacity(2 + a.len());
        frames.push(SglangProtocol::add_frame());
        frames.push(Bytes::from(p));
        frames.extend(a);
        frames
    }

    fn encode_abort_frames(rid: &str) -> Vec<Bytes> {
        let body = SglangProtocol::encode_abort(rid).expect("enc abort");
        vec![SglangProtocol::abort_frame(), Bytes::from(body)]
    }

    #[test]
    fn sglang_cache_partition_normalizes_and_separates_salt_extra_key_and_lora() {
        const EMPTY_DIGEST: &str =
            "k:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let ns_name = |ns: Option<Arc<RequestNamespace>>| {
            ns.and_then(|n| n.lora.as_ref().map(|a| a.name.clone()))
        };

        // Absent vs empty table for cache_salt, extra_key, lora_id.
        assert_eq!(sglang_cache_partition(None, None, None), (None, None));
        assert_eq!(sglang_cache_partition(Some(""), None, None), (None, None));

        for (salt, ek, lora) in [
            (None, Some(""), None),
            (None, None, Some("")),
            (Some(""), Some(""), Some("")),
        ] {
            let (got_salt, got_ns) = sglang_cache_partition(salt, ek, lora);
            assert_eq!(got_salt, None, "salt for ({salt:?}, {ek:?}, {lora:?})");
            assert_eq!(
                ns_name(got_ns).as_deref(),
                Some(EMPTY_DIGEST),
                "empty key digest for ({salt:?}, {ek:?}, {lora:?})"
            );
        }
        assert_ne!(
            sglang_cache_partition(None, None, None),
            sglang_cache_partition(None, Some(""), None)
        );

        let (salt, ns) = sglang_cache_partition(Some("s1"), None, None);
        assert_eq!(salt.as_deref(), Some("s1"));
        assert!(ns.is_none());

        // Concatenation equivalence: ("ek", None) == ("ek", Some("")), ("a", "b") == ("ab", None).
        assert_eq!(
            sglang_cache_partition(None, Some("ek"), None),
            sglang_cache_partition(None, Some("ek"), Some(""))
        );
        assert_eq!(
            sglang_cache_partition(None, None, Some("lora-a")),
            sglang_cache_partition(None, Some(""), Some("lora-a"))
        );
        assert_eq!(
            sglang_cache_partition(None, Some("a"), Some("b")),
            sglang_cache_partition(None, Some("ab"), None)
        );
        assert_ne!(
            sglang_cache_partition(None, Some("ek"), None),
            sglang_cache_partition(None, Some("ek"), Some("lora-a"))
        );

        let (s_triple, ns_triple) = sglang_cache_partition(Some("s1"), Some("ek"), Some("lora-a"));
        assert_eq!(s_triple.as_deref(), Some("s1"));
        assert_eq!(
            ns_triple,
            sglang_cache_partition(None, Some("eklora-a"), None).1
        );

        // Digest length stays constant (66 bytes) for 1 MiB keys and distinguishes the last byte.
        let mut big_a = "x".repeat(1 << 20);
        let mut big_b = big_a.clone();
        big_a.push('a');
        big_b.push('b');
        let name_a = ns_name(sglang_cache_partition(None, Some(&big_a), None).1).expect("name a");
        let name_b = ns_name(sglang_cache_partition(None, Some(&big_b), None).1).expect("name b");
        assert_eq!(name_a.len(), 66);
        assert_eq!(name_b.len(), 66);
        assert_ne!(name_a, name_b);
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_cache_partition_isolates_salt_extra_key_and_lora() {
        let idx = 371u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async move {
                        let _ = stop_rx.await;
                    }),
                )
                .await;
            }
        });

        let prompt: Vec<u32> = (1..=20).collect();
        type PartitionCase<'a> = (
            &'a str,
            Option<&'a str>,
            Option<&'a str>,
            Option<&'a str>,
            u32,
        );
        let long_a = format!("{}a", "x".repeat(4096));
        let long_b = format!("{}b", "x".repeat(4096));
        let cases: &[PartitionCase<'_>] = &[
            ("base-warm", None, None, None, 0),
            ("base-empty-salt-hit", Some(""), None, None, 16),
            ("empty-ek-miss", None, Some(""), None, 0),
            ("empty-lora-hit", None, None, Some(""), 16),
            ("empty-all-hit", Some(""), Some(""), Some(""), 16),
            ("concat-warm", None, Some("a"), Some("b"), 0),
            ("concat-hit", None, Some("ab"), None, 16),
            ("long-a-warm", None, Some(&long_a), None, 0),
            ("long-a-hit", None, Some(&long_a), None, 16),
            ("long-b-miss", None, Some(&long_b), None, 0),
            ("salt-a-warm", Some("salt-a"), None, None, 0),
            ("salt-a-hit", Some("salt-a"), None, None, 16),
            ("salt-b-miss", Some("salt-b"), None, None, 0),
            ("ek-a-warm", None, Some("salt-a"), None, 0),
            ("ek-a-hit", None, Some("salt-a"), None, 16),
            ("ek-b-miss", None, Some("ek-b"), None, 0),
            ("lora-1-warm", None, None, Some("lora-1"), 0),
            ("lora-1-hit", None, None, Some("lora-1"), 16),
            ("lora-2-miss", None, None, Some("lora-2"), 0),
            ("pair-1-warm", Some("bc"), Some("a"), None, 0),
            ("pair-1-hit", Some("bc"), Some("a"), None, 16),
            ("pair-2-miss", Some("c"), Some("ab"), None, 0),
            ("triple-1-warm", Some("s1"), Some("ek"), Some("l1"), 0),
            ("triple-1-hit", Some("s1"), Some("ek"), Some("l1"), 16),
            ("triple-2-miss", Some("s1"), Some("ek"), Some("l2"), 0),
        ];

        for &(rid, salt, ek, lora, want_cached) in cases {
            in_tx
                .send(encode_partitioned_add(
                    rid,
                    prompt.clone(),
                    Some(1),
                    salt,
                    ek,
                    lora,
                    layout,
                ))
                .expect("send req");
            let frames = timeout(TEST_TIMEOUT, out_rx.recv())
                .await
                .expect("recv timeout")
                .expect("recv frame");
            let batch = SglangProtocol::decode_batch(&frames, &layout).expect("decode");
            assert_eq!(batch.outputs.len(), 1, "{rid}");
            assert_eq!(batch.outputs[0].request_id.as_str(), rid);
            assert_eq!(
                batch.outputs[0].cached_tokens, want_cached,
                "case {rid} (salt={salt:?}, ek={ek:?}, lora={lora:?})"
            );
        }

        stop_tx.send(()).expect("rank still running");
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_pending_reset_races_engine_dead_serves_input_and_completes()
    {
        // (a) Engine-dead while reset waits on a long pass: only ENGINE_CORE_DEAD is sent (no
        // flush reply), rank retires from LIVE_RANKS, and oracle_only_engines() is cleared before
        // sending ENGINE_CORE_DEAD (before OUTPUT_LINGER sleeps).
        {
            let idx = 372u32;
            let name = format!("zmq:{idx}");
            let cfg = realistic_unit_cfg(idx, 1, 64, 5_000.0, 0.0);
            let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
            let (die_tx, die_rx) = watch::channel(false);
            register_live_rank(&name, die_tx);
            let (in_tx, in_rx) = mpsc::unbounded_channel();
            let (out_tx, mut out_rx) = mpsc::unbounded_channel();
            let oracle_clear_before_sentinel = Arc::new(AtomicBool::new(false));
            let flag = Arc::clone(&oracle_clear_before_sentinel);
            let check_name = name.clone();
            let output = TestOutput::with_hook(out_tx, move |frames| {
                if frames == [Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)] {
                    let retired = crate::engine::oracle_only_engines()
                        .iter()
                        .all(|e| e.name() != check_name);
                    flag.store(retired, Ordering::Release);
                }
            });

            let task = spawn_test_rank({
                let cfg = Arc::clone(&cfg);
                let name = name.clone();
                async move {
                    serve_connected(
                        cfg,
                        idx,
                        &name,
                        TestInput(in_rx),
                        output,
                        die_rx,
                        pin!(std::future::pending::<()>()),
                    )
                    .await;
                }
            });

            in_tx
                .send(encode_add_with_tokens(
                    "long-a",
                    (1..=14).collect(),
                    Some(4),
                    layout,
                ))
                .expect("send long-a");
            // Wait for token 1; Engine::run now sleeps 5s in decode pass 2.
            let f1 = timeout(TEST_TIMEOUT, out_rx.recv())
                .await
                .expect("tok1")
                .expect("tok1 frame");
            assert_eq!(
                SglangProtocol::decode_batch(&f1, &layout)
                    .expect("dec1")
                    .outputs[0]
                    .request_id
                    .as_str(),
                "long-a"
            );

            // Park flush_cache(30.0), abort long-a -> rank enqueues ResetPrefixCache which waits
            // on the 5s pass, then fire engine-dead at +10ms.
            in_tx
                .send(encode_test_flush_with_timeout(101, 30.0))
                .expect("send flush");
            in_tx
                .send(encode_abort_frames("long-a"))
                .expect("send abort");
            let fa = timeout(TEST_TIMEOUT, out_rx.recv())
                .await
                .expect("abort row")
                .expect("abort frame");
            assert_eq!(
                SglangProtocol::decode_batch(&fa, &layout)
                    .expect("dec abort")
                    .outputs[0]
                    .finish_reason
                    .as_deref(),
                Some("abort")
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
            assert!(send_engine_dead(&name));

            let dead_frame = timeout(Duration::from_secs(1), out_rx.recv())
                .await
                .expect("sentinel must arrive immediately during 5s pass")
                .expect("sentinel frame");
            assert_eq!(
                dead_frame,
                vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)],
                "engine-dead during pending reset must emit only ENGINE_CORE_DEAD with no flush reply"
            );
            timeout(Duration::from_secs(2), task)
                .await
                .expect("rank exits")
                .expect("rank join");
            assert!(
                oracle_clear_before_sentinel.load(Ordering::Acquire),
                "engine must retire from oracle before sending ENGINE_CORE_DEAD"
            );
            assert!(
                !send_engine_dead(&name),
                "dead rank must be removed from LIVE_RANKS"
            );
            match out_rx.try_recv() {
                Err(mpsc::error::TryRecvError::Disconnected) => {}
                other => panic!("no flush reply or extra frame allowed after sentinel: {other:?}"),
            }
        }

        // (b) & (c) While flush 102 waits for idle, flush 103 is refused; once long-b aborts and
        // 102 waits on the 5s reset, idle flush 104 queues behind 102 and a new Add is accepted,
        // completing in call order [102, 104] with the new Add seeing a cleared cache.
        {
            let idx = 373u32;
            let name = format!("zmq:{idx}");
            let cfg = realistic_unit_cfg(idx, 1, 64, 5_000.0, 0.0);
            let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
            let (die_tx, die_rx) = watch::channel(false);
            register_live_rank(&name, die_tx);
            let (stop_tx, stop_rx) = oneshot::channel::<()>();
            let (in_tx, in_rx) = mpsc::unbounded_channel();
            let (out_tx, mut out_rx) = mpsc::unbounded_channel();

            let task = spawn_test_rank({
                let cfg = Arc::clone(&cfg);
                let name = name.clone();
                async move {
                    serve_connected(
                        cfg,
                        idx,
                        &name,
                        TestInput(in_rx),
                        TestOutput::new(out_tx),
                        die_rx,
                        pin!(async move {
                            let _ = stop_rx.await;
                        }),
                    )
                    .await;
                }
            });

            let prompt: Vec<u32> = (1..=20).collect();
            in_tx
                .send(encode_add_with_tokens(
                    "long-b",
                    prompt.clone(),
                    Some(4),
                    layout,
                ))
                .expect("send long-b");
            let f1 = timeout(TEST_TIMEOUT, out_rx.recv())
                .await
                .expect("tok1")
                .expect("tok1 frame");
            assert_eq!(
                SglangProtocol::decode_batch(&f1, &layout)
                    .expect("dec1")
                    .outputs[0]
                    .request_id
                    .as_str(),
                "long-b"
            );

            // Flush 102 waits for idle (`pending_flush`); concurrent flush 103 is refused.
            in_tx
                .send(encode_test_flush_with_timeout(102, 30.0))
                .expect("send flush1");
            in_tx
                .send(encode_test_flush_frames(103))
                .expect("send dup while waiting");
            let f_dup = timeout(Duration::from_secs(1), out_rx.recv())
                .await
                .expect("second flush refused while first waits for idle")
                .expect("dup flush frame");
            let dup_batch = SglangProtocol::decode_batch(&f_dup, &layout).expect("dec dup");
            let util = dup_batch.utility.expect("dup utility");
            assert_eq!(util.call_id, 103);
            let entries = util
                .outcome
                .expect("outcome")
                .as_map()
                .expect("map")
                .to_vec();
            let ok = entries
                .iter()
                .find(|(k, _)| *k == OpaqueValue::from("success"))
                .and_then(|(_, v)| v.as_bool());
            let msg = entries
                .iter()
                .find(|(k, _)| *k == OpaqueValue::from("message"))
                .and_then(|(_, v)| v.as_str());
            assert_eq!(ok, Some(false));
            assert_eq!(msg, Some("Another flush_cache is already in progress."));

            // Abort long-b so 102 moves into pending_resets, then queue idle flush 104 behind it.
            in_tx
                .send(encode_abort_frames("long-b"))
                .expect("send abort");
            let fa = timeout(TEST_TIMEOUT, out_rx.recv())
                .await
                .expect("abort row")
                .expect("abort frame");
            assert_eq!(
                SglangProtocol::decode_batch(&fa, &layout)
                    .expect("dec abort")
                    .outputs[0]
                    .finish_reason
                    .as_deref(),
                Some("abort")
            );
            in_tx
                .send(encode_test_flush_frames(104))
                .expect("send second idle flush");

            // New Add queued during the reset wait runs after both resets clear the prefix cache.
            in_tx
                .send(encode_add_with_tokens(
                    "after-reset",
                    prompt,
                    Some(1),
                    layout,
                ))
                .expect("send after-reset");

            let mut flush_order = Vec::new();
            let mut saw_after_reset = false;
            timeout(Duration::from_secs(10), async {
                while !(flush_order.len() == 2 && saw_after_reset) {
                    let f = out_rx.recv().await.expect("frame");
                    let b = SglangProtocol::decode_batch(&f, &layout).expect("dec");
                    if let Some(util) = b.utility {
                        let ok = util
                            .outcome
                            .expect("outcome")
                            .as_map()
                            .expect("map")
                            .iter()
                            .find(|(k, _)| *k == OpaqueValue::from("success"))
                            .and_then(|(_, v)| v.as_bool());
                        assert_eq!(ok, Some(true), "idle flush {} must succeed", util.call_id);
                        flush_order.push(util.call_id);
                    } else {
                        assert_eq!(b.outputs.len(), 1);
                        assert_eq!(b.outputs[0].request_id.as_str(), "after-reset");
                        assert_eq!(b.outputs[0].cached_tokens, 0);
                        assert_eq!(b.outputs[0].finish_reason.as_deref(), Some("length"));
                        saw_after_reset = true;
                    }
                }
            })
            .await
            .expect("both idle flushes complete in order and queued Add runs on cleared cache");
            assert_eq!(
                flush_order,
                vec![102, 104],
                "queued idle flushes must be answered in FIFO call order"
            );

            stop_tx.send(()).expect("rank still running");
            timeout(TEST_TIMEOUT, task)
                .await
                .expect("rank exits")
                .expect("rank join");
        }
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_uses_local_tokenizer_output_table() {
        let idx = 375u32;
        let name = format!("zmq:{idx}");
        let dir = TempDir::new().expect("tempdir");
        let vocab: Vec<String> = (0..300).map(|id| format!(r#""w{id}":{id}"#)).collect();
        let special = r#"{"id":300,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#;
        let model = format!(
            r#"{{"type":"WordLevel","vocab":{{{}}},"unk_token":"w0"}}"#,
            vocab.join(",")
        );
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{special}],"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":null,"model":{model}}}"#
        );
        std::fs::write(dir.path().join("tokenizer.json"), &json).expect("write tokenizer.json");

        let mut cfg = (*realistic_unit_cfg(idx, 2, 64, 60.0, 0.0)).clone();
        cfg.tokenizer_path = dir.path().display().to_string();
        let cfg = Arc::new(cfg);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async move {
                        let _ = stop_rx.await;
                    }),
                )
                .await;
            }
        });

        in_tx
            .send(encode_add_with_tokens(
                "tok-check",
                vec![1, 2, 3, 4],
                Some(12),
                layout,
            ))
            .expect("send tok-check");

        let mut emitted = Vec::new();
        timeout(TEST_TIMEOUT, async {
            loop {
                let f = out_rx.recv().await.expect("frame");
                let b = SglangProtocol::decode_batch(&f, &layout).expect("dec");
                emitted.extend_from_slice(&b.outputs[0].output_ids);
                if b.outputs[0].finish_reason.is_some() {
                    break;
                }
            }
        })
        .await
        .expect("tok-check completes");
        assert_eq!(emitted.len(), 12);
        assert!(
            emitted.iter().all(|id| (100..300).contains(id)),
            "all generated token ids must come from local tokenizer non-special vocab (100..300), got {emitted:?}"
        );

        stop_tx.send(()).expect("rank still running");
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_non_block_aligned_kv_capacity_clamps_active_tokens_once() {
        let idx = 376u32;
        let name = format!("zmq:{idx}");
        let mut cfg = (*realistic_unit_cfg(idx, 1, 1, 60.0, 0.0)).clone();
        cfg.engine.block_size = 16;
        cfg.engine.kv_capacity_tokens = 24;
        let cfg = Arc::new(cfg);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async move {
                        let _ = stop_rx.await;
                    }),
                )
                .await;
            }
        });

        // 17-token prompt reserves 2 blocks (32 active tokens) against 24-token capacity -> 24/24
        // on both the pass-load path and the current-load path (rejected n=2 Add while live).
        in_tx
            .send(encode_add_with_tokens(
                "unaligned",
                (1..=17).collect(),
                Some(2),
                layout,
            ))
            .expect("send unaligned");
        let f = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("recv")
            .expect("frame");
        let b = SglangProtocol::decode_batch(&f, &layout).expect("dec");
        assert_eq!(b.outputs[0].request_id.as_str(), "unaligned");
        assert_eq!(b.outputs[0].finish_reason, None);
        let l = b.load.expect("decoded pass load");
        assert_eq!((l.num_running, l.num_waiting), (1, 0));
        assert!(
            (l.kv_cache_usage - 1.0).abs() < 1e-12,
            "pass path: 2 active 16-token blocks against 24-token capacity must report 24/24 (1.0), got {}",
            l.kv_cache_usage
        );

        // Advance past the 50ms cache window (still inside a 500ms second pass would be safer;
        // check current_wire_load directly at +55ms while unaligned is still running in pass 2).
        // With decode_base_ms=60ms, at +55ms pass 2 has not retired yet and cache has expired.
        tokio::time::sleep(Duration::from_millis(55)).await;
        #[expect(
            clippy::field_reassign_with_default,
            reason = "avoid external crate struct literal in test"
        )]
        let bad_req = {
            let mut r = TokenizedGenerateReqInput::default();
            r.rid = "bad-n2".into();
            r.input_ids = vec![1, 2];
            r.sampling_params.n = 2;
            r
        };
        let (bp, ba) = SglangProtocol::encode_add(&SglangRequest::Generate(bad_req), &layout)
            .expect("enc bad-n2");
        let mut bad_frames = Vec::with_capacity(2 + ba.len());
        bad_frames.push(SglangProtocol::add_frame());
        bad_frames.push(Bytes::from(bp));
        bad_frames.extend(ba);
        in_tx.send(bad_frames).expect("send bad-n2");

        let fc = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("recv bad-n2")
            .expect("frame bad-n2");
        let bc = SglangProtocol::decode_batch(&fc, &layout).expect("dec bad-n2");
        assert_eq!(bc.outputs[0].request_id.as_str(), "bad-n2");
        assert_eq!(bc.outputs[0].finish_reason.as_deref(), Some("abort"));
        let lc = bc.load.expect("decoded current load");
        assert_eq!((lc.num_running, lc.num_waiting), (1, 0));
        assert!(
            (lc.kv_cache_usage - 1.0).abs() < 1e-12,
            "current-load path: same 2 active blocks against 24-token capacity must report 24/24 (1.0), got {}",
            lc.kv_cache_usage
        );

        // Drain final token of unaligned before shutdown.
        let f2 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("recv tok2")
            .expect("frame tok2");
        assert_eq!(
            SglangProtocol::decode_batch(&f2, &layout)
                .expect("dec tok2")
                .outputs[0]
                .finish_reason
                .as_deref(),
            Some("length")
        );

        stop_tx.send(()).expect("rank still running");
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_dead_path_releases_engine_and_oracle_before_linger() {
        let idx = 374u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 10.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let rank_engine = rank_handle.engine.clone();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(std::future::pending::<()>()),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // 1. Warm a unique 16-token prefix block on zmq:374 so a peer rank's oracle sees it.
        let unique_prompt: Vec<u32> = (70_001..=70_020).collect();
        in_tx
            .send(encode_add_with_tokens(
                "warm-374",
                unique_prompt.clone(),
                Some(1),
                layout,
            ))
            .expect("send warm-374");
        let fw = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("warm recv")
            .expect("warm frame");
        assert_eq!(
            SglangProtocol::decode_batch(&fw, &layout)
                .expect("dec warm")
                .outputs[0]
                .finish_reason
                .as_deref(),
            Some("length")
        );

        let query_fresh_peer = |peer_name: &str, id: &str| {
            let peer = Engine::spawn_named(cfg.engine_for(peer_name), peer_name.to_string(), false);
            let prompt = unique_prompt.clone();
            let id = id.to_string();
            async move {
                let (tx, mut rx) = mpsc::unbounded_channel();
                peer.submit(crate::engine::NewRequest {
                    request_id: id.clone(),
                    prompt_token_ids: prompt,
                    max_new: 1,
                    choice: 0,
                    events: tx,
                });
                while let Some(ev) = timeout(TEST_TIMEOUT, rx.recv()).await.expect("peer recv") {
                    if matches!(ev, GenEvent::Done { .. }) {
                        break;
                    }
                }
                crate::engine::records_since(0, usize::MAX)
                    .into_iter()
                    .find(|r| r.request_id == id)
                    .expect("peer record")
                    .oracle_tokens
            }
        };
        assert_eq!(
            query_fresh_peer("peer-374-before", "peer-before-dead-374").await,
            16,
            "peer arrival oracle must see zmq:374's cached prefix before death"
        );

        // 2. Start a live long request on zmq:374, then trigger engine-dead while it is running.
        in_tx
            .send(encode_add_with_tokens(
                "live-374",
                vec![80_001, 80_002, 80_003, 80_004],
                Some(200),
                layout,
            ))
            .expect("send live-374");
        let fl = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("live tok1")
            .expect("live frame");
        assert_eq!(
            SglangProtocol::decode_batch(&fl, &layout)
                .expect("dec live")
                .outputs[0]
                .request_id
                .as_str(),
            "live-374"
        );
        assert_eq!(rank_engine.in_flight(), 1);
        assert!(send_engine_dead(&name));

        // 3. Receive ENGINE_CORE_DEAD while serve_connected is still sleeping in OUTPUT_LINGER!
        let mut saw_dead = false;
        timeout(Duration::from_millis(500), async {
            while let Some(frames) = out_rx.recv().await {
                if frames == [Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)] {
                    saw_dead = true;
                    break;
                }
            }
        })
        .await
        .expect("ENGINE_CORE_DEAD must arrive immediately");
        assert!(saw_dead);
        assert!(
            !task.is_finished(),
            "rank must still be inside OUTPUT_LINGER right after sending ENGINE_CORE_DEAD"
        );
        assert!(
            crate::engine::oracle_only_engines()
                .iter()
                .all(|e| e.name() != name),
            "zmq:374 must retire from oracle_only_engines before OUTPUT_LINGER"
        );
        // Peer oracle must no longer see zmq:374's cached prefix while OUTPUT_LINGER runs.
        assert_eq!(
            query_fresh_peer("peer-374-after", "peer-after-dead-374").await,
            0,
            "peer oracle must not see dead rank's cached prefix during OUTPUT_LINGER"
        );
        // Engine must abort live-374 and drain to 0 in_flight before OUTPUT_LINGER ends.
        timeout(Duration::from_millis(200), async {
            while rank_engine.in_flight() > 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("dead rank's engine must drop to 0 in_flight during OUTPUT_LINGER");
        assert!(
            !task.is_finished(),
            "cleanup must have completed well before 1s OUTPUT_LINGER finished"
        );

        timeout(Duration::from_secs(2), task)
            .await
            .expect("rank finishes linger")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_stale_pass_batches_do_not_exhaust_shutdown_input_drain() {
        let idx = 377u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 1, 64, 1.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        // Pre-fill pass_rx with 70 stale PassBatches (> SHUTDOWN_INPUT_DRAIN_LIMIT = 64) for a
        // sequence that serve_connected has no live entry for.
        let _lease = rank_handle.submit(
            "stale-70".into(),
            vec![1, 2, 3, 4],
            70,
            999,
            None,
            None,
            &pass_rx,
        );
        tokio::time::sleep(Duration::from_secs(2)).await;
        assert_eq!(rank_handle.engine.in_flight(), 0);

        // Queue one buffered late Add before shutdown drain runs.
        in_tx
            .send(encode_add_with_tokens(
                "late-after-stale",
                vec![7, 8],
                Some(2),
                layout,
            ))
            .expect("queue late add");

        timeout(
            TEST_TIMEOUT,
            serve_connected_with_realistic(
                cfg,
                idx,
                &name,
                TestInput(in_rx),
                TestOutput::new(out_tx),
                die_rx,
                pin!(std::future::ready(())),
                Some((rank_handle, pass_rx)),
            ),
        )
        .await
        .expect("shutdown drain must exit after answering late add");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(msgs.len(), 1);
        let b = SglangProtocol::decode_batch(&msgs[0], &layout).expect("dec late abort");
        assert_eq!(b.outputs.len(), 1);
        assert_eq!(b.outputs[0].request_id.as_str(), "late-after-stale");
        assert_eq!(b.outputs[0].finish_reason.as_deref(), Some("abort"));
        assert_eq!(
            b.outputs[0].finish_message.as_deref(),
            Some("rank is shutting down")
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_immediate_busy_flush_without_published_snapshot_counts_queued(
    ) {
        let idx = 378u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 1, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let engine = rank_handle.engine.clone();
        engine.pause();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async move {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // Two Adds with max_running=1 and immediate flush_cache(0.0) without forcing a snapshot
        // publication: unreflected live requests must count as queued, never > max_running.
        in_tx
            .send(encode_add_with_tokens(
                "q1",
                (1..=14).collect(),
                Some(1),
                layout,
            ))
            .expect("send q1");
        in_tx
            .send(encode_add_with_tokens(
                "q2",
                (101..=114).collect(),
                Some(1),
                layout,
            ))
            .expect("send q2");
        in_tx
            .send(encode_test_flush_frames(95))
            .expect("send busy flush");

        let bf = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("busy flush")
            .expect("busy flush frame");
        let util = SglangProtocol::decode_batch(&bf, &layout)
            .expect("dec busy flush")
            .utility
            .expect("utility");
        assert_eq!(util.call_id, 95);
        let entries = util
            .outcome
            .expect("outcome")
            .as_map()
            .expect("map")
            .to_vec();
        let ok = entries
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("success"))
            .and_then(|(_, v)| v.as_bool());
        let msg = entries
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("message"))
            .and_then(|(_, v)| v.as_str())
            .expect("busy message");
        assert_eq!(ok, Some(false));
        assert!(
            msg.contains("#queue-req: 2, #running-req: 0"),
            "unreflected Adds must report #queue-req: 2, #running-req: 0, got {msg:?}"
        );

        engine.resume();
        let mut done = HashSet::new();
        timeout(TEST_TIMEOUT, async {
            while done.len() < 2 {
                let f = out_rx.recv().await.expect("frame");
                let b = SglangProtocol::decode_batch(&f, &layout).expect("dec");
                for o in b.outputs {
                    if o.finish_reason.as_deref() == Some("length") {
                        assert!(done.insert(o.request_id.as_str().to_string()));
                    }
                }
            }
        })
        .await
        .expect("both finish");
        assert_eq!(done, HashSet::from(["q1".to_string(), "q2".to_string()]));

        stop_tx.send(()).expect("rank still running");
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_waiting_flush_wakes_on_normal_pass_completion() {
        let idx = 379u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        let prompt: Vec<u32> = (1..=20).collect();
        in_tx
            .send(encode_add_with_tokens(
                "wake-1",
                prompt.clone(),
                Some(3),
                layout,
            ))
            .expect("send wake-1");
        let first = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok 1")
            .expect("tok 1 frame");
        assert_eq!(
            SglangProtocol::decode_batch(&first, &layout)
                .expect("dec tok 1")
                .outputs[0]
                .finish_reason,
            None
        );

        let flush_sent = Instant::now();
        in_tx
            .send(encode_test_flush_with_timeout(109, 30.0))
            .expect("send waiting flush");

        let mut saw_finish = false;
        let mut flush_reply_at = None;
        timeout(Duration::from_secs(2), async {
            while flush_reply_at.is_none() {
                let f = out_rx.recv().await.expect("frame");
                let b = SglangProtocol::decode_batch(&f, &layout).expect("dec");
                if b.outputs
                    .iter()
                    .any(|o| o.request_id.as_str() == "wake-1" && o.finish_reason.is_some())
                {
                    saw_finish = true;
                }
                if let Some(util) = b.utility {
                    assert_eq!(util.call_id, 109);
                    let ok = util
                        .outcome
                        .expect("outcome")
                        .as_map()
                        .expect("map")
                        .iter()
                        .find(|(k, _)| *k == OpaqueValue::from("success"))
                        .and_then(|(_, v)| v.as_bool());
                    assert_eq!(ok, Some(true));
                    flush_reply_at = Some(Instant::now());
                }
            }
        })
        .await
        .expect("waiting flush must wake on normal completion well before 30s timeout");
        assert!(saw_finish);
        assert!(
            flush_reply_at
                .expect("reply time")
                .duration_since(flush_sent)
                < Duration::from_secs(1),
            "flush_cache(30.0) must wake on final pass, not at deadline expiry"
        );

        in_tx
            .send(encode_add_with_tokens("wake-2", prompt, Some(1), layout))
            .expect("send wake-2");
        let after = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("wake-2")
            .expect("wake-2 frame");
        let out2 = SglangProtocol::decode_batch(&after, &layout)
            .expect("dec wake-2")
            .outputs
            .into_iter()
            .next()
            .expect("wake-2 row");
        assert_eq!(out2.request_id.as_str(), "wake-2");
        assert_eq!(
            out2.cached_tokens, 0,
            "woken flush_cache must clear engine prefix cache"
        );

        stop_tx.send(()).expect("rank still running");
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits")
            .expect("rank join");
    }

    #[derive(Clone, Default)]
    struct Logged(Arc<Mutex<Vec<u8>>>);

    impl Write for Logged {
        fn write(&mut self, bytes: &[u8]) -> IoResult<usize> {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .write(bytes)
        }

        fn flush(&mut self) -> IoResult<()> {
            Ok(())
        }
    }

    impl Logged {
        fn text(&self) -> String {
            let bytes = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            String::from_utf8_lossy(&bytes).into_owned()
        }
    }

    fn with_captured_errors<F: Future>(fut: F) -> (impl Future<Output = F::Output>, Logged) {
        // Keep one ERROR-level dispatcher alive for the process so tracing-core does not cache
        // Interest::never() when an unsubscribed parallel test hits a callsite first.
        static KEEP_CALLSITES_ENABLED: OnceLock<tracing::Dispatch> = OnceLock::new();
        KEEP_CALLSITES_ENABLED.get_or_init(|| {
            tracing::Dispatch::new(
                tracing_subscriber::fmt()
                    .with_max_level(tracing::Level::ERROR)
                    .with_writer(io_sink)
                    .finish(),
            )
        });

        let logged = Logged::default();
        let writer = logged.clone();
        let dispatch = tracing::Dispatch::new(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::ERROR)
                .with_ansi(false)
                .without_time()
                .with_writer(move || writer.clone())
                .finish(),
        );
        let wrapped = async move {
            tracing::callsite::rebuild_interest_cache();
            fut.await
        }
        .with_subscriber(dispatch);
        (wrapped, logged)
    }

    type DropHook = Box<dyn FnOnce() + Send>;

    struct DropHookOutput {
        inner: TestOutput,
        on_drop: Option<DropHook>,
    }

    impl DropHookOutput {
        fn new(inner: TestOutput, on_drop: impl FnOnce() + Send + 'static) -> Self {
            Self {
                inner,
                on_drop: Some(Box::new(on_drop)),
            }
        }
    }

    impl RankOutput for DropHookOutput {
        async fn send_frames(&mut self, frames: Vec<Bytes>) -> engine_zmq_client::Result<()> {
            self.inner.send_frames(frames).await
        }
    }

    impl Drop for DropHookOutput {
        fn drop(&mut self) {
            if let Some(hook) = self.on_drop.take() {
                hook();
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn cancel_live_aborts_only_tracked_live_requests() {
        let idx = 380u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let (rank, pass_rx) = RealisticRank::new(&cfg, &name);
        rank.engine.pause();

        let lease = rank.submit(
            "untracked".into(),
            vec![1, 2, 3],
            4,
            1,
            None,
            None,
            &pass_rx,
        );
        assert!(rank.engine.reset_prefix_cache(false).await);
        assert_eq!(rank.engine.in_flight(), 1);

        let mut live: HashMap<String, LiveEntry> = HashMap::new();
        let mut inflight: HashMap<String, AbortHandle> = HashMap::new();
        let mut realistic_live: HashMap<u64, LiveRealistic> = HashMap::new();

        // Untracked id is absent from `live`, so cancel_live must not send EngineMsg::Abort.
        assert!(cancel_live(
            "untracked",
            &mut live,
            &mut inflight,
            &mut realistic_live,
            Some(&rank),
        )
        .is_none());
        assert!(rank.engine.reset_prefix_cache(false).await);
        assert_eq!(
            rank.engine.in_flight(),
            1,
            "cancel_live must not abort an engine request absent from live"
        );

        // Once tracked in `live`, cancel_live aborts it on the paused engine immediately.
        live.insert(
            "untracked".into(),
            LiveEntry {
                seq: 1,
                prompt: 3,
                waiting_for_mm_inputs: false,
            },
        );
        realistic_live.insert(
            1,
            LiveRealistic {
                rid: "untracked".into(),
                finish_reason: "length",
                emitted: 0,
                _lease: lease,
                _guard: InFlight::enter(),
            },
        );
        assert!(cancel_live(
            "untracked",
            &mut live,
            &mut inflight,
            &mut realistic_live,
            Some(&rank),
        )
        .is_some());
        assert!(rank.engine.reset_prefix_cache(false).await);
        assert_eq!(
            rank.engine.in_flight(),
            0,
            "cancel_live must abort a tracked live request"
        );
        rank.retire();
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_logs_error_on_main_loop_premature_engine_exit() {
        let idx = 381u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let stop_engine = rank_handle.engine.clone();

        in_tx
            .send(encode_add_with_tokens(
                "live-381",
                (1..=16).collect(),
                Some(10),
                layout,
            ))
            .expect("send live-381");
        let stopped_once = Arc::new(AtomicBool::new(false));
        let output = TestOutput::with_hook(out_tx, move |_| {
            if !stopped_once.swap(true, Ordering::SeqCst) {
                stop_engine.stop_for_test();
            }
        });

        let shutdown = pin!(std::future::pending::<()>());
        let (run, logged) = with_captured_errors(serve_connected_with_realistic(
            cfg,
            idx,
            &name,
            TestInput(in_rx),
            output,
            die_rx,
            shutdown,
            Some((rank_handle, pass_rx)),
        ));
        timeout(TEST_TIMEOUT, run)
            .await
            .expect("rank exits after main-loop premature engine exit");
        drop(in_tx);

        let mut last = None;
        while let Some(frames) = out_rx.recv().await {
            last = Some(frames);
        }
        assert_eq!(
            last,
            Some(vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)])
        );
        let text = logged.text();
        assert!(
            text.contains("zmq sglang 381: realistic engine exited with 1 live request(s)"),
            "expected main-loop premature-exit error log, got: {text:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_logs_error_on_shutdown_drain_premature_engine_exit() {
        let idx = 382u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (_in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let engine = rank_handle.engine.clone();

        engine.stop_for_test();
        timeout(Duration::from_secs(1), async {
            while engine.is_live() {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("engine stopped");

        let shutdown = pin!(std::future::ready(()));
        let (run, logged) = with_captured_errors(serve_connected_with_realistic(
            cfg,
            idx,
            &name,
            TestInput(in_rx),
            TestOutput::new(out_tx),
            die_rx,
            shutdown,
            Some((rank_handle, pass_rx)),
        ));
        timeout(TEST_TIMEOUT, run)
            .await
            .expect("rank exits after shutdown-drain premature engine exit");

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs,
            vec![vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]]
        );
        let text = logged.text();
        assert!(
            text.contains("zmq sglang 382: realistic engine exited with 0 live request(s)"),
            "expected shutdown-drain premature-exit error log, got: {text:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_logs_error_on_flush_reset_engine_exit() {
        let idx = 383u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let stop_engine = rank_handle.engine.clone();

        in_tx
            .send(encode_test_flush_frames(383))
            .expect("queue flush");
        let input = HookedInput {
            rx: in_rx,
            on_recv: Some(Box::new(move || stop_engine.stop_for_test())),
        };

        let shutdown = pin!(std::future::ready(()));
        let (run, logged) = with_captured_errors(serve_connected_with_realistic(
            cfg,
            idx,
            &name,
            input,
            TestOutput::new(out_tx),
            die_rx,
            shutdown,
            Some((rank_handle, pass_rx)),
        ));
        timeout(TEST_TIMEOUT, run)
            .await
            .expect("rank exits after flush reset engine exit");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs,
            vec![vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]]
        );
        let text = logged.text();
        assert!(
            text.contains(
                "zmq sglang 383: realistic engine exited before flush_cache 383 reset ack:"
            ),
            "expected flush-reset premature-exit error log with call_id, got: {text:?}"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_closed_exit_aborts_live_and_retires_before_output_drop() {
        let idx = 384u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        drop(out_rx);
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let rank_engine = rank_handle.engine.clone();
        rank_engine.pause();

        let retired_before_output_drop = Arc::new(AtomicBool::new(false));
        let retired_flag = Arc::clone(&retired_before_output_drop);
        let check_name = name.clone();
        let output = DropHookOutput::new(TestOutput::new(out_tx), move || {
            let retired = crate::engine::oracle_only_engines()
                .iter()
                .all(|e| e.name() != check_name);
            retired_flag.store(retired, Ordering::SeqCst);
        });

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    output,
                    die_rx,
                    pin!(std::future::pending::<()>()),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // Wait until the paused engine enqueues the Add before sending a busy flush whose reply
        // hits the closed output channel, so PassLease drop alone cannot remove it from waiting.
        in_tx
            .send(encode_add_with_tokens(
                "closed-384",
                (1..=16).collect(),
                Some(3),
                layout,
            ))
            .expect("send closed-384");
        timeout(TEST_TIMEOUT, async {
            while rank_engine.in_flight() < 1 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("closed-384 enqueued on paused engine");

        in_tx
            .send(encode_test_flush_frames(384))
            .expect("send busy flush");
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits on closed output")
            .expect("rank join");
        drop(in_tx);

        assert!(
            retired_before_output_drop.load(Ordering::SeqCst),
            "closed-output exit must retire rank from arrival oracle before dropping output"
        );
        assert!(rank_engine.reset_prefix_cache(false).await);
        assert_eq!(
            rank_engine.in_flight(),
            0,
            "closed-output exit must abort live requests on the paused engine"
        );
        assert_eq!(rank_engine.load().num_waiting_reqs, 0);
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_clean_exit_drops_pass_rx_and_retires_before_linger() {
        let idx = 385u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (_in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, _out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let rank_engine = rank_handle.engine.clone();
        rank_engine.pause();

        // Submit a direct pass probe tied to `pass_rx` while paused; once clean exit drops
        // `pass_rx` before OUTPUT_LINGER, resuming retires it on its first pass.
        let _probe_lease = rank_engine.submit_for_pass(
            "probe-pass-rx-385".into(),
            vec![1, 2, 3, 4],
            100,
            999,
            &pass_rx,
        );
        assert!(rank_engine.reset_prefix_cache(false).await);
        assert_eq!(rank_engine.in_flight(), 1);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(std::future::ready(())),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !task.is_finished(),
            "rank must still be inside OUTPUT_LINGER at +50ms"
        );
        assert!(
            crate::engine::oracle_only_engines()
                .iter()
                .all(|e| e.name() != name),
            "clean exit must retire rank from arrival oracle before OUTPUT_LINGER"
        );

        rank_engine.resume();
        timeout(Duration::from_millis(250), async {
            while rank_engine.in_flight() > 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("clean exit must drop pass_rx before OUTPUT_LINGER so pass-bound work retires");
        assert!(
            !task.is_finished(),
            "pass_rx drop and probe retirement must finish before 1s OUTPUT_LINGER ends"
        );

        timeout(Duration::from_secs(2), task)
            .await
            .expect("rank finishes linger")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_cancelled_rank_task_retires_from_oracle() {
        let idx = 386u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(std::future::pending::<()>()),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        let prompt: Vec<u32> = (93_861..=93_880).collect();
        in_tx
            .send(encode_add_with_tokens(
                "cancel-386",
                prompt,
                Some(200),
                layout,
            ))
            .expect("send cancel-386");
        let first = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("first tok")
            .expect("first frame");
        assert_eq!(
            SglangProtocol::decode_batch(&first, &layout)
                .expect("dec first")
                .outputs[0]
                .request_id
                .as_str(),
            "cancel-386"
        );
        assert!(
            crate::engine::oracle_only_engines()
                .iter()
                .any(|e| e.name() == name),
            "live rank must be registered in arrival oracle before cancellation"
        );

        task.abort();
        let err = task.await.expect_err("aborted task must fail with cancel");
        assert!(err.is_cancelled());
        drop(in_tx);

        assert!(
            crate::engine::oracle_only_engines()
                .iter()
                .all(|e| e.name() != name),
            "OracleGuard drop must retire cancelled realistic rank from arrival oracle"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_dead_path_aborts_paused_live_request_before_linger() {
        let idx = 387u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let rank_engine = rank_handle.engine.clone();
        rank_engine.pause();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(std::future::pending::<()>()),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        in_tx
            .send(encode_add_with_tokens(
                "paused-dead-387",
                (1..=16).collect(),
                Some(10),
                layout,
            ))
            .expect("send paused-dead-387");
        timeout(TEST_TIMEOUT, async {
            while rank_engine.in_flight() < 1 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("paused-dead-387 enqueued while paused");

        assert!(send_engine_dead(&name));
        let dead_frame = timeout(Duration::from_millis(500), out_rx.recv())
            .await
            .expect("ENGINE_CORE_DEAD arrives immediately")
            .expect("dead frame");
        assert_eq!(
            dead_frame,
            vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]
        );
        assert!(!task.is_finished(), "rank must still be in OUTPUT_LINGER");

        // While paused, PassLease/PassReceiver drops alone do not remove waiting requests;
        // explicit rank.abort(&rid) on the dead path must clear in_flight before linger ends.
        assert!(rank_engine.reset_prefix_cache(false).await);
        assert_eq!(
            rank_engine.in_flight(),
            0,
            "dead path must abort live requests on the paused engine before linger ends"
        );
        assert_eq!(rank_engine.load().num_waiting_reqs, 0);
        assert!(
            !task.is_finished(),
            "abort must finish before 1s OUTPUT_LINGER"
        );

        drop(in_tx);
        timeout(Duration::from_secs(2), task)
            .await
            .expect("rank finishes linger")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_dead_path_drops_pass_rx_before_linger() {
        let idx = 388u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 60.0, 0.0);
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (_in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let rank_engine = rank_handle.engine.clone();
        rank_engine.pause();

        let _probe_lease = rank_engine.submit_for_pass(
            "probe-pass-rx-388".into(),
            vec![1, 2, 3, 4],
            100,
            999,
            &pass_rx,
        );
        assert!(rank_engine.reset_prefix_cache(false).await);
        assert_eq!(rank_engine.in_flight(), 1);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(std::future::pending::<()>()),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        tokio::time::sleep(Duration::from_millis(5)).await;
        assert!(send_engine_dead(&name));
        let dead_frame = timeout(Duration::from_millis(500), out_rx.recv())
            .await
            .expect("ENGINE_CORE_DEAD arrives immediately")
            .expect("dead frame");
        assert_eq!(
            dead_frame,
            vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]
        );
        assert!(!task.is_finished(), "rank must still be in OUTPUT_LINGER");

        rank_engine.resume();
        timeout(Duration::from_millis(250), async {
            while rank_engine.in_flight() > 0 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("dead path must drop pass_rx before OUTPUT_LINGER so pass-bound work retires");
        assert!(
            !task.is_finished(),
            "pass_rx drop must retire probe before 1s OUTPUT_LINGER finishes"
        );

        timeout(Duration::from_secs(2), task)
            .await
            .expect("rank finishes linger")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_shutdown_drain_waits_for_64th_frame_flush_reset() {
        let idx = 389u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 5_000.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // Hold a 5s pass open while `live` is empty so both queued resets wait in the trailing loop.
        in_tx
            .send(encode_add_with_tokens(
                "hold-pass-389",
                (1..=16).collect(),
                Some(2),
                layout,
            ))
            .expect("send hold-pass-389");
        let _ = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok1")
            .expect("tok1 frame");
        in_tx
            .send(encode_abort_frames("hold-pass-389"))
            .expect("abort hold-pass-389");
        let _ = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("abort")
            .expect("abort frame");

        // 62 no-op aborts + two idle flushes spend SHUTDOWN_INPUT_DRAIN_LIMIT with both queued.
        for _ in 0..62 {
            in_tx
                .send(encode_abort_frames("no-such-rid"))
                .expect("queue no-op abort");
        }
        in_tx
            .send(encode_test_flush_frames(3891))
            .expect("queue 63rd-frame flush");
        in_tx
            .send(encode_test_flush_frames(3892))
            .expect("queue 64th-frame flush");
        stop_tx.send(()).expect("trigger shutdown");

        timeout(Duration::from_secs(10), task)
            .await
            .expect("rank finishes drain and trailing reset wait")
            .expect("rank join");
        drop(in_tx);

        let mut replies = Vec::new();
        while let Some(frame) = out_rx.recv().await {
            let util = SglangProtocol::decode_batch(&frame, &layout)
                .expect("dec flush reply")
                .utility
                .expect("utility reply");
            let ok = util
                .outcome
                .expect("outcome")
                .as_map()
                .expect("map")
                .iter()
                .find(|(k, _)| *k == OpaqueValue::from("success"))
                .and_then(|(_, v)| v.as_bool());
            assert_eq!(ok, Some(true));
            replies.push(util.call_id);
        }
        assert_eq!(
            replies,
            vec![3891, 3892],
            "trailing reset wait must answer every queued flush in FIFO call order"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_shutdown_drain_serves_late_add_while_reset_pending() {
        let idx = 391u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 5_000.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // Start a 5s decode pass then abort the request so live is empty while the engine cannot
        // answer ResetPrefixCache until the 5s pass ends.
        in_tx
            .send(encode_add_with_tokens(
                "hold-pass-391",
                (1..=16).collect(),
                Some(2),
                layout,
            ))
            .expect("send hold-pass-391");
        let tok1 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok1")
            .expect("tok1 frame");
        assert_eq!(
            SglangProtocol::decode_batch(&tok1, &layout)
                .expect("dec tok1")
                .outputs[0]
                .finish_reason,
            None
        );
        in_tx
            .send(encode_abort_frames("hold-pass-391"))
            .expect("abort hold-pass-391");
        let ab = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("abort row")
            .expect("abort frame");
        assert_eq!(
            SglangProtocol::decode_batch(&ab, &layout)
                .expect("dec abort")
                .outputs[0]
                .finish_reason
                .as_deref(),
            Some("abort")
        );

        // Enqueue idle flush_cache and trigger shutdown so the rank enters the drain loop with
        // pending_reset open for ~5s, then send a late Add mid-wait.
        in_tx
            .send(encode_test_flush_frames(391))
            .expect("send flush 391");
        tokio::time::sleep(Duration::from_millis(1)).await;
        stop_tx.send(()).expect("trigger shutdown");
        tokio::time::sleep(Duration::from_millis(10)).await;

        in_tx
            .send(encode_add_with_tokens(
                "late-during-reset-391",
                (1..=8).collect(),
                Some(1),
                layout,
            ))
            .expect("send late Add during pending reset");
        let late_frame = timeout(Duration::from_millis(500), out_rx.recv())
            .await
            .expect("drain loop must stay open for late Add while reset is pending")
            .expect("late abort frame");
        let late_out = SglangProtocol::decode_batch(&late_frame, &layout)
            .expect("dec late abort")
            .outputs
            .into_iter()
            .next()
            .expect("late row");
        assert_eq!(late_out.request_id.as_str(), "late-during-reset-391");
        assert_eq!(late_out.finish_reason.as_deref(), Some("abort"));
        assert_eq!(
            late_out.finish_message.as_deref(),
            Some("rank is shutting down")
        );

        let flush_frame = timeout(Duration::from_secs(10), out_rx.recv())
            .await
            .expect("flush completes after 5s pass")
            .expect("flush frame");
        let util = SglangProtocol::decode_batch(&flush_frame, &layout)
            .expect("dec flush")
            .utility
            .expect("utility");
        assert_eq!(util.call_id, 391);
        let ok = util
            .outcome
            .expect("outcome")
            .as_map()
            .expect("map")
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("success"))
            .and_then(|(_, v)| v.as_bool());
        assert_eq!(ok, Some(true));

        drop(in_tx);
        timeout(Duration::from_secs(2), task)
            .await
            .expect("rank exits cleanly")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_trailing_pending_reset_wait_wakes_on_engine_dead() {
        let idx = 392u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 5_000.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // Hold a 5s pass open while `live` is empty so ResetPrefixCache stays pending.
        in_tx
            .send(encode_add_with_tokens(
                "hold-pass-392",
                (1..=16).collect(),
                Some(2),
                layout,
            ))
            .expect("send hold-pass-392");
        let tok1 = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok1")
            .expect("tok1 frame");
        assert_eq!(
            SglangProtocol::decode_batch(&tok1, &layout)
                .expect("dec tok1")
                .outputs[0]
                .finish_reason,
            None
        );
        in_tx
            .send(encode_abort_frames("hold-pass-392"))
            .expect("abort hold-pass-392");
        let ab = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("abort row")
            .expect("abort frame");
        assert_eq!(
            SglangProtocol::decode_batch(&ab, &layout)
                .expect("dec abort")
                .outputs[0]
                .finish_reason
                .as_deref(),
            Some("abort")
        );

        // Start two idle flushes, trigger shutdown, and spend all 64 drain frames with no-op
        // aborts so the rank sits in the trailing pending_resets wait loop with both queued.
        in_tx
            .send(encode_test_flush_frames(3921))
            .expect("send flush 3921");
        in_tx
            .send(encode_test_flush_frames(3922))
            .expect("send flush 3922");
        tokio::time::sleep(Duration::from_millis(1)).await;
        stop_tx.send(()).expect("trigger shutdown");
        for _ in 0..64 {
            in_tx
                .send(encode_abort_frames("no-such-rid"))
                .expect("send no-op abort");
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(
            !task.is_finished(),
            "rank must be parked in trailing pending_resets wait"
        );

        assert!(send_engine_dead(&name));
        let frame = timeout(Duration::from_millis(500), out_rx.recv())
            .await
            .expect("ENGINE_CORE_DEAD must arrive immediately without waiting for 5s reset")
            .expect("dead frame");
        assert_eq!(
            frame,
            vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)],
            "trailing reset wait must emit only ENGINE_CORE_DEAD with no flush reply"
        );
        assert!(
            !task.is_finished(),
            "rank must still be sleeping in OUTPUT_LINGER right after ENGINE_CORE_DEAD"
        );

        drop(in_tx);
        timeout(Duration::from_secs(2), task)
            .await
            .expect("rank finishes linger")
            .expect("rank join");
        assert!(
            out_rx.recv().await.is_none(),
            "dropped flushes must send no reply after ENGINE_CORE_DEAD"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_engine_exit_with_two_queued_resets_emits_only_dead() {
        let idx = 393u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 5_000.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let stop_engine = rank_handle.engine.clone();

        let (run, logged) = with_captured_errors({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });
        let task = spawn_test_rank(run);

        // Hold a 5s pass open, abort the request, queue StopForTest ahead of two idle flushes,
        // and enter the biased shutdown drain so both resets stay queued until the engine exits.
        in_tx
            .send(encode_add_with_tokens(
                "hold-pass-393",
                (1..=16).collect(),
                Some(2),
                layout,
            ))
            .expect("send hold-pass-393");
        let _ = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok1")
            .expect("tok1 frame");
        in_tx
            .send(encode_abort_frames("hold-pass-393"))
            .expect("abort hold-pass-393");
        let _ = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("abort")
            .expect("abort frame");

        stop_engine.stop_for_test();
        in_tx
            .send(encode_test_flush_frames(3931))
            .expect("send flush 3931");
        in_tx
            .send(encode_test_flush_frames(3932))
            .expect("send flush 3932");
        tokio::time::sleep(Duration::from_millis(10)).await;
        stop_tx.send(()).expect("trigger shutdown");

        timeout(Duration::from_secs(10), task)
            .await
            .expect("rank exits after engine dies with two resets queued")
            .expect("rank join");
        drop(in_tx);

        let mut msgs = Vec::new();
        while let Some(frames) = out_rx.recv().await {
            msgs.push(frames);
        }
        assert_eq!(
            msgs,
            vec![vec![Bytes::from_static(ENGINE_CORE_DEAD_SENTINEL)]],
            "engine exit with two queued resets must emit only ENGINE_CORE_DEAD and no flush reply"
        );
        let text = logged.text();
        assert!(
            text.contains(
                "zmq sglang 393: realistic engine exited before flush_cache 3931 reset ack:"
            ),
            "expected error log for first queued reset, got: {text:?}"
        );
        assert!(
            !text.contains("flush_cache 3932"),
            "rank must exit on first reset error without polling the second queued reset: {text:?}"
        );
    }

    struct ResultInput(mpsc::UnboundedReceiver<engine_zmq_client::Result<Vec<Bytes>>>);

    impl RankInput for ResultInput {
        async fn recv_frames(&mut self) -> engine_zmq_client::Result<Vec<Bytes>> {
            match self.0.recv().await {
                Some(item) => item,
                None => Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "test result input closed",
                ))),
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_shutdown_drain_timeouts_do_not_exhaust_input_limit() {
        let idx = 394u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 5_000.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    ResultInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // Hold a 5s pass open so an idle flush stays pending in the shutdown drain loop.
        in_tx
            .send(Ok(encode_add_with_tokens(
                "hold-pass-394",
                (1..=16).collect(),
                Some(2),
                layout,
            )))
            .expect("send hold-pass-394");
        let _ = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok1")
            .expect("tok1 frame");
        in_tx
            .send(Ok(encode_abort_frames("hold-pass-394")))
            .expect("abort hold-pass-394");
        let _ = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("abort")
            .expect("abort frame");

        in_tx
            .send(Ok(encode_test_flush_frames(394)))
            .expect("send flush 394");
        tokio::time::sleep(Duration::from_millis(1)).await;
        stop_tx.send(()).expect("trigger shutdown");
        tokio::time::sleep(Duration::from_millis(10)).await;

        // 70 receive timeouts (> SHUTDOWN_INPUT_DRAIN_LIMIT = 64) must spend 0 drain slots.
        for _ in 0..70 {
            in_tx
                .send(Err(Error::HandshakeTimeout {
                    stage: "recv",
                    timeout: Duration::from_secs(30),
                }))
                .expect("send receive timeout");
        }
        in_tx
            .send(Ok(encode_add_with_tokens(
                "late-after-timeouts-394",
                (1..=8).collect(),
                Some(1),
                layout,
            )))
            .expect("send late Add after timeouts");

        let late_frame = timeout(Duration::from_millis(500), out_rx.recv())
            .await
            .expect("late Add must still be aborted after 70 receive timeouts")
            .expect("late abort frame");
        let late_out = SglangProtocol::decode_batch(&late_frame, &layout)
            .expect("dec late abort")
            .outputs
            .into_iter()
            .next()
            .expect("late row");
        assert_eq!(late_out.request_id.as_str(), "late-after-timeouts-394");
        assert_eq!(late_out.finish_reason.as_deref(), Some("abort"));
        assert_eq!(
            late_out.finish_message.as_deref(),
            Some("rank is shutting down")
        );

        let flush_frame = timeout(Duration::from_secs(10), out_rx.recv())
            .await
            .expect("flush reply after 5s pass")
            .expect("flush frame");
        let util = SglangProtocol::decode_batch(&flush_frame, &layout)
            .expect("dec flush")
            .utility
            .expect("utility");
        assert_eq!(util.call_id, 394);
        let ok = util
            .outcome
            .expect("outcome")
            .as_map()
            .expect("map")
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("success"))
            .and_then(|(_, v)| v.as_bool());
        assert_eq!(ok, Some(true));

        drop(in_tx);
        timeout(Duration::from_secs(2), task)
            .await
            .expect("rank exits cleanly")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_shutdown_drain_stops_reading_after_64_inbound_frames() {
        let idx = 397u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 5_000.0, 0.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // Hold a 5s pass open so an idle flush keeps the drain loop open while 65 late Adds arrive.
        in_tx
            .send(encode_add_with_tokens(
                "hold-pass-397",
                (1..=16).collect(),
                Some(2),
                layout,
            ))
            .expect("send hold-pass-397");
        let _ = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("tok1")
            .expect("tok1 frame");
        in_tx
            .send(encode_abort_frames("hold-pass-397"))
            .expect("abort hold-pass-397");
        let _ = timeout(TEST_TIMEOUT, out_rx.recv())
            .await
            .expect("abort")
            .expect("abort frame");

        in_tx
            .send(encode_test_flush_frames(397))
            .expect("send flush 397");
        tokio::time::sleep(Duration::from_millis(1)).await;
        stop_tx.send(()).expect("trigger shutdown");
        tokio::time::sleep(Duration::from_millis(10)).await;

        for i in 0..65 {
            in_tx
                .send(encode_add_with_tokens(
                    &format!("drain-add-{i}"),
                    (1..=8).collect(),
                    Some(1),
                    layout,
                ))
                .expect("send late Add");
        }

        // Wait up to 10s (virtual) for the 5s pass + 1s linger to finish and close output.
        timeout(Duration::from_secs(10), task)
            .await
            .expect("rank finishes trailing reset wait and exits cleanly")
            .expect("rank join");
        drop(in_tx);

        let mut aborted_rids = Vec::new();
        let mut flush_replies = Vec::new();
        while let Some(frame) = out_rx.recv().await {
            let batch = SglangProtocol::decode_batch(&frame, &layout).expect("decode output");
            if let Some(util) = batch.utility {
                let ok = util
                    .outcome
                    .expect("outcome")
                    .as_map()
                    .expect("map")
                    .iter()
                    .find(|(k, _)| *k == OpaqueValue::from("success"))
                    .and_then(|(_, v)| v.as_bool());
                assert_eq!(ok, Some(true));
                flush_replies.push(util.call_id);
            } else {
                assert_eq!(batch.outputs.len(), 1);
                assert_eq!(batch.outputs[0].finish_reason.as_deref(), Some("abort"));
                assert_eq!(
                    batch.outputs[0].finish_message.as_deref(),
                    Some("rank is shutting down")
                );
                aborted_rids.push(batch.outputs[0].request_id.as_str().to_string());
            }
        }
        let expected_rids: Vec<String> = (0..64).map(|i| format!("drain-add-{i}")).collect();
        assert_eq!(
            aborted_rids, expected_rids,
            "shutdown drain must answer exactly SHUTDOWN_INPUT_DRAIN_LIMIT=64 inbound frames and ignore the 65th"
        );
        assert_eq!(flush_replies, vec![397]);
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_busy_flush_excludes_delayed_completion_beside_running() {
        let idx = 395u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 2, 64, 50.0, 200.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let rank_engine = rank_handle.engine.clone();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        // One max_new=1 request beside one long running request under 200ms request_overhead_ms:
        // pass 1 retires short-395 from the published snapshot at ~50ms while delaying its Done
        // until ~250ms.
        in_tx
            .send(encode_add_with_tokens(
                "short-395",
                (1..=14).collect(),
                Some(1),
                layout,
            ))
            .expect("send short-395");
        in_tx
            .send(encode_add_with_tokens(
                "long-395",
                (101..=114).collect(),
                Some(10),
                layout,
            ))
            .expect("send long-395");
        timeout(Duration::from_millis(150), async {
            loop {
                let s = rank_engine.load();
                if s.num_running_reqs == 1 && s.num_waiting_reqs == 0 {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("pass 1 publishes snapshot with short-395 retired and long-395 running");
        assert!(
            out_rx.try_recv().is_err(),
            "delayed pass 1 output must still be pending delivery"
        );

        in_tx
            .send(encode_test_flush_frames(395))
            .expect("send immediate busy flush");
        let reply_frame = timeout(Duration::from_millis(50), out_rx.recv())
            .await
            .expect("busy flush reply arrives before delayed delivery")
            .expect("busy flush frame");
        let util = SglangProtocol::decode_batch(&reply_frame, &layout)
            .expect("dec busy flush")
            .utility
            .expect("utility");
        assert_eq!(util.call_id, 395);
        let entries = util
            .outcome
            .expect("outcome")
            .as_map()
            .expect("map")
            .to_vec();
        let ok = entries
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("success"))
            .and_then(|(_, v)| v.as_bool());
        let msg = entries
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("message"))
            .and_then(|(_, v)| v.as_str())
            .expect("busy message");
        assert_eq!(ok, Some(false));
        assert_eq!(
            msg,
            "Cache not flushed because there are pending requests. \
             #queue-req: 0, #running-req: 1"
        );

        stop_tx.send(()).expect("trigger shutdown");
        drop(in_tx);
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank drains and exits")
            .expect("rank join");
    }

    #[tokio::test(start_paused = true)]
    async fn serve_connected_realistic_busy_flush_reports_zero_counts_when_only_delayed_completion_remains(
    ) {
        let idx = 396u32;
        let name = format!("zmq:{idx}");
        let cfg = realistic_unit_cfg(idx, 1, 64, 50.0, 200.0);
        let layout = SglangProtocol::read_layout(&ready_response(&cfg, idx, &name));
        let (die_tx, die_rx) = watch::channel(false);
        register_live_rank(&name, die_tx);
        let (stop_tx, stop_rx) = oneshot::channel::<()>();
        let (in_tx, in_rx) = mpsc::unbounded_channel();
        let (out_tx, mut out_rx) = mpsc::unbounded_channel();
        let (rank_handle, pass_rx) = RealisticRank::new(&cfg, &name);
        let rank_engine = rank_handle.engine.clone();

        let task = spawn_test_rank({
            let cfg = Arc::clone(&cfg);
            let name = name.clone();
            async move {
                serve_connected_with_realistic(
                    cfg,
                    idx,
                    &name,
                    TestInput(in_rx),
                    TestOutput::new(out_tx),
                    die_rx,
                    pin!(async {
                        let _ = stop_rx.await;
                    }),
                    Some((rank_handle, pass_rx)),
                )
                .await;
            }
        });

        in_tx
            .send(encode_add_with_tokens(
                "only-396",
                (1..=14).collect(),
                Some(1),
                layout,
            ))
            .expect("send only-396");
        // Advance past the 50ms pass while staying inside the 200ms request_overhead_ms delay.
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert_eq!(rank_engine.in_flight(), 0);
        let snap = rank_engine.load();
        assert_eq!((snap.num_waiting_reqs, snap.num_running_reqs), (0, 0));
        assert!(
            out_rx.try_recv().is_err(),
            "only-396 Done must still wait out request_overhead_ms"
        );

        in_tx
            .send(encode_test_flush_frames(396))
            .expect("send busy flush while only delayed completion remains");
        let reply_frame = timeout(Duration::from_millis(50), out_rx.recv())
            .await
            .expect("busy flush reply arrives before delayed delivery")
            .expect("busy flush frame");
        let util = SglangProtocol::decode_batch(&reply_frame, &layout)
            .expect("dec busy flush")
            .utility
            .expect("utility");
        assert_eq!(util.call_id, 396);
        let entries = util
            .outcome
            .expect("outcome")
            .as_map()
            .expect("map")
            .to_vec();
        let ok = entries
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("success"))
            .and_then(|(_, v)| v.as_bool());
        let msg = entries
            .iter()
            .find(|(k, _)| *k == OpaqueValue::from("message"))
            .and_then(|(_, v)| v.as_str())
            .expect("busy message");
        assert_eq!(ok, Some(false));
        assert_eq!(
            msg,
            "Cache not flushed because there are pending requests. \
             #queue-req: 0, #running-req: 0"
        );

        let done_frame = timeout(Duration::from_secs(1), out_rx.recv())
            .await
            .expect("delayed Done arrives")
            .expect("done frame");
        let done_out = SglangProtocol::decode_batch(&done_frame, &layout)
            .expect("dec done")
            .outputs
            .into_iter()
            .next()
            .expect("done row");
        assert_eq!(done_out.request_id.as_str(), "only-396");
        assert_eq!(done_out.finish_reason.as_deref(), Some("length"));

        stop_tx.send(()).expect("trigger shutdown");
        drop(in_tx);
        timeout(TEST_TIMEOUT, task)
            .await
            .expect("rank exits cleanly")
            .expect("rank join");
    }
}
