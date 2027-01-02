use std::{
    collections::{BTreeSet, HashMap, HashSet},
    num::NonZeroUsize,
    ops::Range,
    sync::OnceLock,
    time::{SystemTime, UNIX_EPOCH},
};

use bytes::Bytes;
use engine_zmq_client::{
    codec::{decode_value, dtype::ModelDtype, OpaqueValue},
    connector::EngineCoreStream,
    protocol::vllm::{
        kv_transfer_json_has_remote_prefill,
        logprobs::TokenLogprob,
        multimodal::MmFeatures,
        output::{
            EngineCoreEventType, EngineCoreFinishReason, EngineCoreOutput, SpecDecodeMetrics,
            StopReason,
        },
        request::{EngineCoreRequest, MmFeaturesPayload, ReasoningParserKwargs},
        sampling::{EngineCoreSamplingParams, RepetitionDetectionParams},
        structured_outputs::{StructuredOutputBackend, StructuredOutputsParams},
    },
};
use futures::Stream;
use regex::Regex;
use smg_grpc_client::vllm_proto as vllm;

use crate::{
    context_window::admit_prompt,
    eos::EosTokenIds,
    fanout::fan_out_n,
    multimodal,
    stream::{finish, poll_mapped, FinishParts, MappedGenerateStream, StreamState},
    structured_outputs::{ConstraintRef, StructuredOutputsBackendConfig, StructuredOutputsSupport},
    vllm_cache_salt::engine_cache_salt,
};

const VALIDATION_ERROR_CODE: &str = "validation_error";

/// Unset or `0` means the sampled (or prompt) token's own logprob only, and `-1` means every
/// candidate the engine returned.
pub(crate) fn ranked_candidate_count(requested: Option<i32>) -> usize {
    match requested {
        Some(n) if n < 0 => usize::MAX,
        Some(n) => n as usize,
        None => 0,
    }
}

/// EngineCore includes the sample before its ranked candidates. Output carries
/// that score in a separate column, so the first entry never counts as a rank.
fn shape_output_top_logprobs(entries: &[TokenLogprob], top_k: usize) -> vllm::TopLogProbs {
    let (token_ids, values) = entries
        .iter()
        .skip(1)
        .take(top_k)
        .map(|entry| (entry.token_id, entry.logprob))
        .unzip();
    vllm::TopLogProbs { token_ids, values }
}

fn shape_prompt_top_logprobs(entries: &[TokenLogprob], top_k: usize) -> vllm::TopLogProbs {
    let mut top = vllm::TopLogProbs::default();
    let Some((sampled, ranked)) = entries.split_first() else {
        return top;
    };
    if top_k == 0 {
        return top;
    }
    top.values.push(sampled.logprob);
    top.token_ids.push(sampled.token_id);
    for entry in ranked
        .iter()
        .filter(|entry| entry.token_id != sampled.token_id)
        .take(top_k - 1)
    {
        top.values.push(entry.logprob);
        top.token_ids.push(entry.token_id);
    }
    top
}

/// Per-choice timestamps in seconds on EngineCore's monotonic clock.
#[derive(Debug, Default)]
pub struct VllmEngineTiming {
    pub queued: Option<f64>,
    pub scheduled: Option<f64>,
    pub first_token: Option<f64>,
    pub last_token: Option<f64>,
}

/// Streaming generate output for one vLLM EngineCore sub-request: chunks, then a complete, as
/// vLLM-proto `GenerateResponse`s tagged with this sub's choice `index`.
pub struct VllmGenerateStream {
    inner: EngineCoreStream,
    state: StreamState,
    index: u32,
    top_logprobs: usize,
    prompt_top_logprobs: usize,
    first_prompt_token: Option<u32>,
    input_logprobs_emitted: bool,
    /// Held back when the finish tick also carried new tokens: streaming frontends decode
    /// text/logprobs from chunks only, so the tick's delta goes out as a `Chunk` first.
    pending: Option<vllm::GenerateResponse>,
    timing: VllmEngineTiming,
    prefill_sample: Option<(u32, f64, f64)>,
    prefill_sampled: bool,
    prefill_preempted: bool,
    prefill_aborted: bool,
}

impl VllmGenerateStream {
    pub(crate) fn new(
        inner: EngineCoreStream,
        index: u32,
        top_logprobs: usize,
        prompt_top_logprobs: usize,
        first_prompt_token: Option<u32>,
        prompt_tokens: u32,
    ) -> Self {
        Self {
            inner,
            state: StreamState {
                prompt_tokens,
                ..StreamState::default()
            },
            index,
            top_logprobs,
            prompt_top_logprobs,
            first_prompt_token,
            input_logprobs_emitted: false,
            pending: None,
            timing: VllmEngineTiming::default(),
            prefill_sample: None,
            prefill_sampled: false,
            prefill_preempted: false,
            prefill_aborted: false,
        }
    }

    /// Initial queueing is excluded; preempted requests have no reliable interval.
    pub fn take_prefill_sample(&mut self) -> Option<(u32, f64, f64)> {
        self.prefill_sample.take()
    }

    /// Whether engine timing already covers or disqualified this choice's prefill.
    pub fn suppresses_prefill_probe(&self) -> bool {
        self.timing.scheduled.is_some() || self.prefill_preempted || self.prefill_aborted
    }

    /// The choice's timing, including the most recent engine output.
    pub fn timing(&self) -> &VllmEngineTiming {
        &self.timing
    }

    /// The choice `index` stamped on this stream's responses.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// The id the caller submitted this choice's request under.
    pub fn request_id(&self) -> &str {
        self.inner.request_id()
    }

    /// The data-parallel rank this choice's engine request went to; `None` for an engine whose
    /// identity names no index.
    pub fn engine_index(&self) -> Option<u32> {
        self.inner.engine_index()
    }

    /// The ZMQ identity of the engine serving this choice.
    pub fn engine_id(&self) -> &engine_zmq_client::EngineId {
        self.inner.engine_id()
    }
}

impl finish::Parts for VllmGenerateStream {
    fn parked(&self) -> Option<&vllm::GenerateResponse> {
        self.pending.as_ref()
    }

    fn finish_parts(&mut self) -> FinishParts<'_> {
        FinishParts {
            state: &mut self.state,
            index: self.index,
            pending: &mut self.pending,
            input_logprobs_emitted: &mut self.input_logprobs_emitted,
        }
    }
}

/// How vLLM's scheduler words a grammar it failed to compile (`RequestError` "validation_error").
const COMPILE_FAILURE_PREFIX: &str = "Invalid structured outputs: ";

/// The prefix with nothing after it is a failed compile too, trailing space trimmed or not; a
/// worker-local compile failure is refused as the request's, as the prefix cannot tell them apart.
fn validation_error_status(message: &str) -> tonic::Status {
    let refused = message.starts_with(COMPILE_FAILURE_PREFIX)
        || message.trim_end() == COMPILE_FAILURE_PREFIX.trim_end();
    let message = sanitize_message(message);
    if refused {
        let head = COMPILE_FAILURE_PREFIX.trim_end();
        let reason = message.strip_prefix(head).unwrap_or(&message).trim_start();
        let words = format!("{head} the grammar failed to compile: {reason}");
        smg_grpc_client::constraint_refused_status(words.trim_end())
    } else {
        tonic::Status::invalid_argument(message)
    }
}

#[expect(
    clippy::expect_used,
    reason = "static patterns; an invalid one is a developer bug"
)]
fn sanitize_message(message: &str) -> String {
    static PATTERNS: OnceLock<[(Regex, &str); 4]> = OnceLock::new();
    let patterns = PATTERNS.get_or_init(|| {
        [
            (r" at 0x[0-9a-fA-F]+>", ">"),
            (r#"\n?\s*File "[^"]+", line \d+, in \S+(\n\s+.*)?"#, ""),
            (
                r"/(?:home|usr|opt|var|tmp|root|lib|mnt|srv)(?:/[\w.\-]+)+",
                "<path>",
            ),
            (r"(?:/[\w\-]+)+/[\w\-]+\.\w+", "<path>"),
        ]
        .map(|(pattern, replacement)| (Regex::new(pattern).expect("a valid pattern"), replacement))
    });
    let mut message = message.to_string();
    for (pattern, replacement) in patterns {
        message = pattern.replace_all(&message, *replacement).into_owned();
    }
    message.trim().to_string()
}

impl MappedGenerateStream for VllmGenerateStream {
    type Output = EngineCoreOutput;
    type Inner = EngineCoreStream;

    fn inner(&mut self) -> &mut Self::Inner {
        &mut self.inner
    }

    fn pending(&mut self) -> &mut Option<vllm::GenerateResponse> {
        &mut self.pending
    }

    /// Scheduling events require vLLM `log_stats`; missing events yield no sample.
    fn map_output(
        &mut self,
        output: EngineCoreOutput,
    ) -> Result<vllm::GenerateResponse, tonic::Status> {
        for event in output.events.iter().flatten() {
            match event.r#type {
                EngineCoreEventType::Queued => self.timing.queued = Some(event.timestamp),
                EngineCoreEventType::Scheduled => {
                    self.timing.scheduled.get_or_insert(event.timestamp);
                }
                EngineCoreEventType::Preempted => self.prefill_preempted = true,
            }
        }
        if matches!(
            output.finish_reason,
            Some(EngineCoreFinishReason::Abort | EngineCoreFinishReason::Error)
        ) {
            self.prefill_aborted = true;
        }
        if !self.prefill_sampled {
            if let Some(stats) = &output.prefill_stats {
                self.prefill_sampled = true;
                if !self.prefill_preempted && !self.prefill_aborted {
                    self.prefill_sample = self
                        .timing
                        .scheduled
                        .zip(output.batch_timestamp)
                        .map(|(start, end)| (stats.num_computed_tokens, start, end));
                }
            }
        }
        let top_k = self.top_logprobs;
        let state = &mut self.state;
        if let Some(stats) = &output.prefill_stats {
            state.prompt_tokens = stats.num_prompt_tokens;
            state.cached_tokens = stats.num_cached_tokens;
        }
        let token_ids = output.new_token_ids;
        if !token_ids.is_empty() {
            // A missing first timestamp must not be replaced by a later token's time.
            if state.completion_tokens == 0 {
                self.timing.first_token = output.batch_timestamp;
            }
            self.timing.last_token = output.batch_timestamp;
        }
        state.completion_tokens += token_ids.len() as u32;
        state.output_ids.extend(token_ids.iter().copied());

        let mut tick_logprobs_val = Vec::new();
        let mut tick_logprobs_idx = Vec::new();
        let mut tick_top_logprobs = Vec::new();
        if let Some(decoded) = &output.new_logprobs {
            for position in &decoded.positions {
                let Some(sampled) = position.entries.first() else {
                    continue;
                };
                tick_logprobs_val.push(sampled.logprob);
                tick_logprobs_idx.push(sampled.token_id);
                if top_k > 0 {
                    tick_top_logprobs.push(shape_output_top_logprobs(&position.entries, top_k));
                }
            }
        }
        let chunk_logprobs = (!tick_logprobs_val.is_empty()).then_some(vllm::OutputLogProbs {
            token_logprobs: tick_logprobs_val,
            token_ids: tick_logprobs_idx,
            top_logprobs: tick_top_logprobs,
        });
        if let Some(tick) = &chunk_logprobs {
            state
                .output_logprobs_val
                .extend_from_slice(&tick.token_logprobs);
            state.output_logprobs_idx.extend_from_slice(&tick.token_ids);
            state
                .output_top_logprobs
                .extend(tick.top_logprobs.iter().cloned());
        }

        // The API contract reports the first prompt token with a null logprob, so seed it once
        // before the first scored position.
        if let Some(decoded) = &output.new_prompt_logprobs_tensors {
            if state.prompt_logprobs.is_empty() && !decoded.positions.is_empty() {
                if let Some(first) = self.first_prompt_token {
                    state
                        .prompt_logprobs
                        .push(vllm::InputTokenLogProb::default());
                    state.prompt_token_ids.push(first);
                    if self.prompt_top_logprobs > 0 {
                        state.prompt_top_logprobs.push(vllm::TopLogProbs::default());
                    }
                }
            }
            for position in &decoded.positions {
                let Some(selected) = position.entries.first() else {
                    continue;
                };
                state.prompt_logprobs.push(vllm::InputTokenLogProb {
                    value: Some(selected.logprob),
                });
                state.prompt_token_ids.push(selected.token_id);
                if self.prompt_top_logprobs > 0 {
                    let top =
                        shape_prompt_top_logprobs(&position.entries, self.prompt_top_logprobs);
                    state.prompt_top_logprobs.push(top);
                }
            }
        }

        // A bare `Error` names no cause and stays the engine's own report, whose status words the
        // router matches; vLLM 0.33 on names `validation_error`, which is the caller's error.
        if matches!(output.finish_reason, Some(EngineCoreFinishReason::Error)) {
            if let Some(cause) = output
                .error
                .as_deref()
                .filter(|cause| cause.code() == VALIDATION_ERROR_CODE)
            {
                return Err(validation_error_status(cause.message()));
            }
            return Err(tonic::Status::internal(
                "engine finished the request with an error (see engine logs)",
            ));
        }
        let finish = output.finish_reason.map(|reason| {
            (
                finish_reason_str(reason).to_string(),
                output.stop_reason.map(map_matched_stop),
            )
        });
        let mut response = state.emit_tick(
            self.index,
            token_ids,
            chunk_logprobs,
            finish,
            &mut self.pending,
        );
        self.state.attach_input_logprobs(
            &mut self.pending,
            &mut self.input_logprobs_emitted,
            &mut response,
        );
        attach_kv_transfer_params(
            &mut response,
            &mut self.pending,
            output.kv_transfer_params.map(|params| *params),
        );
        attach_ec_transfer_params(
            &mut response,
            &mut self.pending,
            output.ec_transfer_params.map(|params| *params),
        );
        attach_spec_decode_counts(
            &mut response,
            &mut self.pending,
            output.spec_decode_metrics.map(|metrics| *metrics),
        );
        Ok(response)
    }
}

fn complete_of<'a>(
    response: &'a mut vllm::GenerateResponse,
    pending: &'a mut Option<vllm::GenerateResponse>,
) -> Option<&'a mut vllm::GenerateComplete> {
    match response.response.as_mut() {
        Some(vllm::generate_response::Response::Complete(complete)) => Some(complete),
        _ => match pending.as_mut().and_then(|parked| parked.response.as_mut()) {
            Some(vllm::generate_response::Response::Complete(complete)) => Some(complete),
            _ => None,
        },
    }
}

fn attach_spec_decode_counts(
    response: &mut vllm::GenerateResponse,
    pending: &mut Option<vllm::GenerateResponse>,
    metrics: Option<SpecDecodeMetrics>,
) {
    let Some(metrics) = metrics else {
        return;
    };
    if let Some(complete) = complete_of(response, pending) {
        complete.spec_accepted_tokens =
            u32::try_from(metrics.accepted_tokens()).unwrap_or(u32::MAX);
        complete.spec_draft_tokens = u32::try_from(metrics.num_draft_tokens).unwrap_or(u32::MAX);
    }
}

fn attach_kv_transfer_params(
    response: &mut vllm::GenerateResponse,
    pending: &mut Option<vllm::GenerateResponse>,
    params: Option<serde_json::Value>,
) {
    let Some(params) = params else {
        return;
    };
    let Some(complete) = complete_of(response, pending) else {
        return;
    };
    complete.kv_transfer_params = params
        .get("remote_host")
        .and_then(serde_json::Value::as_str)
        .filter(|host| !host.is_empty())
        .zip(
            params
                .get("remote_port")
                .and_then(serde_json::Value::as_u64)
                .filter(|port| (1..=65535).contains(port))
                .and_then(|port| u32::try_from(port).ok()),
        )
        .map(|(remote_host, remote_port)| vllm::KvTransferParams {
            remote_host: remote_host.to_string(),
            remote_port,
        });
    complete.kv_transfer_params_json = Some(params.to_string());
}

fn attach_ec_transfer_params(
    response: &mut vllm::GenerateResponse,
    pending: &mut Option<vllm::GenerateResponse>,
    params: Option<serde_json::Value>,
) {
    let Some(params) = params else {
        return;
    };
    if let Some(complete) = complete_of(response, pending) {
        complete.ec_transfer_params_json = Some(params.to_string());
    }
}

impl Stream for VllmGenerateStream {
    type Item = Result<vllm::GenerateResponse, tonic::Status>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        poll_mapped(self.get_mut(), cx)
    }
}

/// An explicit seed becomes `seed + i` per sub so the samples differ; every sub reports the full
/// `prompt_tokens`, which the pipeline de-duplicates.
pub(crate) fn fan_out_requests(
    req: vllm::GenerateRequest,
) -> impl ExactSizeIterator<Item = vllm::GenerateRequest> {
    let n = req.sampling_params.as_ref().map_or(1, |sp| sp.n.max(1));
    fan_out_n(req, n, |sub, i| {
        sub.request_id = format!("{}-{i}", sub.request_id);
        if let Some(sp) = sub.sampling_params.as_mut() {
            sp.n = 1;
            // An explicit seed must still yield distinct samples per sub.
            sp.seed = sp.seed.map(|seed| seed.wrapping_add(i as i32));
        }
    })
}

#[cfg(test)]
pub(crate) fn translate_request(
    req: vllm::GenerateRequest,
    max_model_len: u64,
    model_dtype: ModelDtype,
    eos: &EosTokenIds,
) -> Result<EngineCoreRequest, String> {
    translate_request_with_backend(
        req,
        max_model_len,
        model_dtype,
        eos,
        StructuredOutputsBackendConfig::default(),
    )
}

/// The structured-outputs backend a configured name pins, or `Auto` for a name it does not know.
pub fn structured_outputs_backend_from_config(name: &str) -> StructuredOutputsBackendConfig {
    let name = name.trim();
    let backend = if name.starts_with("xgrammar") {
        StructuredOutputBackend::Xgrammar
    } else if name.starts_with("guidance") {
        StructuredOutputBackend::Guidance
    } else if name == "outlines" {
        StructuredOutputBackend::Outlines
    } else if name == "lm-format-enforcer" {
        StructuredOutputBackend::LmFormatEnforcer
    } else {
        return StructuredOutputsBackendConfig::Auto;
    };
    StructuredOutputsBackendConfig::Pinned(backend)
}

#[derive(Debug, Clone, Default)]
pub(crate) struct TranslatedMedia {
    pub(crate) mm_features: Option<MmFeaturesPayload>,
    pub(crate) aux_frames: Vec<Bytes>,
    pub(crate) cache_salt: Option<String>,
    pub(crate) embed_positions: Vec<Range<usize>>,
    pub(crate) identity_hashes: Vec<String>,
}

/// Media the worker has already processed (the servicer's `media_refs` path), as vLLM-encoded
/// `mm_features` or as per-item batches.
#[derive(Debug, Clone, PartialEq)]
pub enum ProcessedMedia {
    /// `mm_features` as vLLM's own `MsgpackEncoder` wrote them, relayed to the engine as is.
    Encoded {
        mm_features: Option<Bytes>,
        /// The encoder's aux buffers in order: tensors over the zero-copy
        /// threshold, referenced from the primary buffer by index (1-based).
        aux_frames: Vec<Bytes>,
        cache_salt: Option<String>,
    },
    Batches(Vec<vllm::MultimodalInputs>),
}

impl Default for ProcessedMedia {
    fn default() -> Self {
        Self::Encoded {
            mm_features: None,
            aux_frames: Vec::new(),
            cache_salt: None,
        }
    }
}

impl ProcessedMedia {
    /// Whether translating this means casting and splitting tensors, work for a blocking thread.
    pub fn is_batches(&self) -> bool {
        matches!(self, Self::Batches(_))
    }

    fn into_translated(
        self,
        req: &vllm::GenerateRequest,
        model_dtype: ModelDtype,
    ) -> Result<TranslatedMedia, String> {
        match self {
            Self::Encoded {
                mm_features,
                aux_frames,
                cache_salt,
            } => {
                let mm_features = mm_features
                    .map(|bytes| decode_value(&bytes).map(MmFeaturesPayload::Raw))
                    .transpose()
                    .map_err(|error| format!("processed mm_features are not msgpack: {error}"))?;
                let embed_positions = match &mm_features {
                    Some(MmFeaturesPayload::Raw(features)) => {
                        let prompt_len = prompt_token_ids(req).map_or(0, <[u32]>::len);
                        encoded_embed_positions(features, &aux_frames, prompt_len)
                    }
                    _ => Vec::new(),
                };
                Ok(TranslatedMedia {
                    mm_features,
                    aux_frames,
                    cache_salt,
                    embed_positions,
                    identity_hashes: Vec::new(),
                })
            }
            Self::Batches(batches) => translate_batches_for(req, batches, model_dtype),
        }
    }
}

fn translate_batches_for(
    req: &vllm::GenerateRequest,
    batches: Vec<vllm::MultimodalInputs>,
    model_dtype: ModelDtype,
) -> Result<TranslatedMedia, String> {
    if batches.is_empty() {
        return Ok(TranslatedMedia::default());
    }
    let has_remote_transfer =
        kv_transfer_params(req)?.is_some() || ec_transfer_params(req)?.is_some();
    let prompt = prompt_token_ids(req)?;
    let (mm_features, identity_hashes) =
        multimodal::translate_batches(batches, prompt, model_dtype, has_remote_transfer)?;
    // From the features, not the batches: a tensor-less identity batch sends no feature, so the
    // engine reads its positions as text.
    let embed_positions = mm_features
        .as_ref()
        .map(|features| typed_embed_positions(features, prompt.len()))
        .unwrap_or_default();
    Ok(TranslatedMedia {
        mm_features: mm_features.map(MmFeaturesPayload::Typed),
        aux_frames: Vec::new(),
        cache_salt: None,
        embed_positions,
        identity_hashes,
    })
}

fn typed_embed_positions(features: &MmFeatures, prompt_len: usize) -> Vec<Range<usize>> {
    let mut runs = Vec::new();
    for feature in features {
        let position = &feature.mm_position;
        let mask = position
            .is_embed
            .as_ref()
            .filter(|tensor| tensor.dtype == "bool")
            .and_then(|tensor| tensor.data.as_raw_view())
            .map(Bytes::as_ref);
        push_item_runs(
            &mut runs,
            position.offset,
            position.length,
            mask,
            prompt_len,
        );
    }
    merge_runs(runs)
}

fn encoded_embed_positions(
    features: &OpaqueValue,
    aux_frames: &[Bytes],
    prompt_len: usize,
) -> Vec<Range<usize>> {
    fn field<'v>(value: &'v OpaqueValue, key: &str) -> Option<&'v OpaqueValue> {
        value
            .as_map()?
            .iter()
            .find(|(name, _)| name.as_str() == Some(key))
            .map(|(_, value)| value)
    }
    fn bool_mask<'v>(tensor: &'v OpaqueValue, aux_frames: &'v [Bytes]) -> Option<&'v [u8]> {
        let [dtype, _shape, data] = tensor.as_array()?.as_slice() else {
            return None;
        };
        if dtype.as_str() != Some("bool") {
            return None;
        }
        match data {
            OpaqueValue::Ext(3, bytes) => Some(bytes.as_slice()),
            index => {
                let index = usize::try_from(index.as_u64()?).ok()?;
                aux_frames.get(index.checked_sub(1)?).map(Bytes::as_ref)
            }
        }
    }
    let mut runs = Vec::new();
    for item in features.as_array().map(Vec::as_slice).unwrap_or_default() {
        let Some(position) = field(item, "mm_position") else {
            continue;
        };
        let (Some(offset), Some(length)) = (
            field(position, "offset").and_then(OpaqueValue::as_u64),
            field(position, "length").and_then(OpaqueValue::as_u64),
        ) else {
            continue;
        };
        let mask = field(position, "is_embed").and_then(|tensor| bool_mask(tensor, aux_frames));
        push_item_runs(
            &mut runs,
            usize::try_from(offset).unwrap_or(usize::MAX),
            usize::try_from(length).unwrap_or(usize::MAX),
            mask,
            prompt_len,
        );
    }
    merge_runs(runs)
}

/// A mask that is not one byte per position is not trusted and the range counts whole, as vLLM's
/// `None` mask means.
fn push_item_runs(
    runs: &mut Vec<Range<usize>>,
    offset: usize,
    length: usize,
    mask: Option<&[u8]>,
    prompt_len: usize,
) {
    let start = offset.min(prompt_len);
    let end = start.saturating_add(length).min(prompt_len);
    let Some(mask) = mask.filter(|mask| mask.len() == length) else {
        runs.push(start..end);
        return;
    };
    let mut open: Option<usize> = None;
    for (position, &byte) in (start..end).zip(mask) {
        match (byte != 0, open) {
            (true, None) => open = Some(position),
            (false, Some(from)) => {
                runs.push(from..position);
                open = None;
            }
            _ => {}
        }
    }
    if let Some(from) = open {
        runs.push(from..end);
    }
}

fn merge_runs(mut runs: Vec<Range<usize>>) -> Vec<Range<usize>> {
    runs.retain(|run| !run.is_empty());
    runs.sort_unstable_by_key(|run| run.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(runs.len());
    for run in runs {
        match merged.last_mut() {
            Some(last) if run.start <= last.end => last.end = last.end.max(run.end),
            _ => merged.push(run),
        }
    }
    merged
}

pub(crate) fn has_media(req: &vllm::GenerateRequest) -> bool {
    req.mm_inputs.is_some() || !req.extra_mm_inputs.is_empty()
}

fn prompt_token_ids(req: &vllm::GenerateRequest) -> Result<&[u32], String> {
    match &req.input {
        Some(vllm::generate_request::Input::Tokenized(tokenized)) => Ok(&tokenized.input_ids),
        Some(vllm::generate_request::Input::Text(_)) => {
            Err("ZMQ mode requires pre-tokenized input (TokenizedInput)".to_string())
        }
        None => Err("ZMQ mode requires pre-tokenized input; no input provided".to_string()),
    }
}

/// This reads `/dev/shm` payloads once (the file is unlinked) and casts tensors, so a caller on an
/// async runtime runs it off the runtime for requests with media.
pub(crate) fn translate_media(
    req: &mut vllm::GenerateRequest,
    model_dtype: ModelDtype,
) -> Result<TranslatedMedia, String> {
    let batches: Vec<vllm::MultimodalInputs> = req
        .mm_inputs
        .take()
        .into_iter()
        .chain(std::mem::take(&mut req.extra_mm_inputs))
        .collect();
    if batches.is_empty() {
        return Ok(TranslatedMedia::default());
    }
    translate_batches_for(req, batches, model_dtype)
}

pub(crate) fn translated_from_processed(
    req: &vllm::GenerateRequest,
    processed: ProcessedMedia,
    model_dtype: ModelDtype,
) -> Result<TranslatedMedia, String> {
    if has_media(req) {
        return Err(
            "a request with worker-processed media cannot also carry preprocessed \
                    multimodal inputs"
                .to_string(),
        );
    }
    processed.into_translated(req, model_dtype)
}

#[cfg(test)]
pub(crate) fn translate_request_with_backend(
    mut req: vllm::GenerateRequest,
    max_model_len: u64,
    model_dtype: ModelDtype,
    eos: &EosTokenIds,
    structured_backend: StructuredOutputsBackendConfig,
) -> Result<EngineCoreRequest, String> {
    let media = translate_media(&mut req, model_dtype)?;
    let support: StructuredOutputsSupport = structured_backend.into();
    if let Some(sp) = req.sampling_params.as_mut() {
        send_answer_tag_as_schema(sp, support);
        crate::structured_outputs::refuse_unenforceable_constraint(constraint_ref(sp), support)?;
    }
    translate_request_with_media(req, media, max_model_len, eos, support)
}

pub(crate) fn translate_request_with_media(
    req: vllm::GenerateRequest,
    media: TranslatedMedia,
    max_model_len: u64,
    eos: &EosTokenIds,
    support: StructuredOutputsSupport,
) -> Result<EngineCoreRequest, String> {
    let reasoning_parser_kwargs = req
        .chat_template_kwargs_json
        .as_deref()
        .map(|json| {
            serde_json::from_str(json)
                .map(|chat_template_kwargs| ReasoningParserKwargs {
                    chat_template_kwargs,
                })
                .map_err(|error| format!("invalid chat_template_kwargs_json: {error}"))
        })
        .transpose()?;
    let kv_transfer_params = kv_transfer_params(&req)?;
    let ec_transfer_params = ec_transfer_params(&req)?;
    // vLLM's frontend defaults an unset `max_tokens` to the remaining context
    // (`max_model_len - prompt_len`).
    let default_max_tokens = admit_prompt(prompt_token_ids(&req)?.len(), max_model_len)?;
    let prompt_token_ids = match req.input {
        Some(vllm::generate_request::Input::Tokenized(tokenized)) => Some(tokenized.input_ids),
        _ => None,
    };
    let TranslatedMedia {
        mm_features,
        aux_frames: _,
        cache_salt,
        embed_positions: _,
        identity_hashes,
    } = media;
    let cache_salt = engine_cache_salt(req.cache_salt, &identity_hashes)?.or(cache_salt);
    let data_parallel_rank = req
        .data_parallel_rank
        .map(|rank| u32::try_from(rank).map_err(|_| format!("invalid data_parallel_rank: {rank}")))
        .transpose()?;
    if let Some(sp) = req.sampling_params.as_ref() {
        validate_sampling(sp, sp.max_tokens.unwrap_or(default_max_tokens))?;
    }
    // `reasoning_ended = true` is the engine's own switch for the gate behind its reasoning parser
    // being passed.
    let grammar_from_first_token = req
        .sampling_params
        .as_ref()
        .is_some_and(|sp| sp.grammar_from_first_token && sp.constraint.is_some());
    let has_connector_params = kv_transfer_params.is_some() || ec_transfer_params.is_some();
    let sampling_params = match (req.sampling_params, has_connector_params) {
        (None, false) => None,
        (sp, _) => Some(translate_sampling(
            sp.unwrap_or_default(),
            default_max_tokens,
            eos,
            kv_transfer_params,
            ec_transfer_params,
            support.backend,
        )),
    };
    Ok(EngineCoreRequest {
        request_id: req.request_id,
        prompt_token_ids,
        mm_features,
        sampling_params,
        arrival_time: now_secs(),
        data_parallel_rank,
        cache_salt,
        reasoning_ended: grammar_from_first_token.then_some(true),
        reasoning_parser_kwargs,
        ..EngineCoreRequest::default()
    })
}

pub(crate) fn kv_transfer_params(
    req: &vllm::GenerateRequest,
) -> Result<Option<serde_json::Value>, String> {
    if let Some(json) = req.kv_transfer_params_json.as_deref() {
        let params: serde_json::Value = serde_json::from_str(json)
            .map_err(|error| format!("invalid kv_transfer_params_json: {error}"))?;
        if !params.is_object() {
            return Err("kv_transfer_params_json must be a JSON object".to_string());
        }
        return Ok(Some(params));
    }
    if let Some(legacy) = req.kv_transfer_params.as_ref() {
        if legacy.remote_host.is_empty() || !(1..=65535).contains(&legacy.remote_port) {
            return Err(
                "invalid kv_transfer_params: remote_host must be set and remote_port \
                        must be in [1, 65535]"
                    .to_string(),
            );
        }
        return Ok(Some(serde_json::json!({
            "remote_host": legacy.remote_host,
            "remote_port": legacy.remote_port,
        })));
    }
    Ok(None)
}

/// Whether `req`'s sampling parameters can reuse pulled remote-prefill KV (`n <= 1` and no
/// `prompt_logprobs`).
pub fn allows_remote_prefill(req: &vllm::GenerateRequest) -> bool {
    !req.sampling_params
        .as_ref()
        .is_some_and(|sp| sp.n > 1 || sp.prompt_logprobs.is_some())
}

/// The legacy typed host/port pair alone is no claim: vLLM's PD connectors pull only on
/// `do_remote_prefill`, and `n > 1` or `prompt_logprobs` computes the full prompt locally.
pub fn consumes_remote_prefill(req: &vllm::GenerateRequest) -> bool {
    allows_remote_prefill(req)
        && req
            .kv_transfer_params_json
            .as_deref()
            .is_some_and(kv_transfer_json_has_remote_prefill)
}

const DO_REMOTE_PREFILL_CONNECTORS: [&str; 3] =
    ["NixlConnector", "MooncakeConnector", "MoRIIOConnector"];

/// Whether `(kv_connector, kv_role)` is a disaggregated PD connector that pulls remote prefill KV.
pub fn pulls_on_do_remote_prefill(kv_connector: &str, kv_role: &str) -> bool {
    matches!(kv_role, "kv_consumer" | "kv_both")
        && DO_REMOTE_PREFILL_CONNECTORS.contains(&kv_connector)
}

/// Whether an engine can pull on `do_remote_prefill` (includes `MultiConnector` wrappers).
pub fn may_pull_remote_prefill(kv_connector: &str, kv_role: &str) -> bool {
    pulls_on_do_remote_prefill(kv_connector, kv_role)
        || (kv_connector == "MultiConnector" && matches!(kv_role, "kv_consumer" | "kv_both"))
}

pub(crate) fn ec_transfer_params(
    req: &vllm::GenerateRequest,
) -> Result<Option<serde_json::Value>, String> {
    let Some(json) = req
        .ec_transfer_params_json
        .as_deref()
        .filter(|json| !json.is_empty())
    else {
        return Ok(None);
    };
    let params: serde_json::Value = serde_json::from_str(json)
        .map_err(|error| format!("invalid ec_transfer_params_json: {error}"))?;
    if !params.is_object() {
        return Err("ec_transfer_params_json must be a JSON object".to_string());
    }
    Ok(Some(params))
}

fn connector_extra_args(
    kv_transfer_params: Option<serde_json::Value>,
    ec_transfer_params: Option<serde_json::Value>,
) -> Option<HashMap<String, serde_json::Value>> {
    let extra: HashMap<String, serde_json::Value> = [
        ("kv_transfer_params", kv_transfer_params),
        ("ec_transfer_params", ec_transfer_params),
    ]
    .into_iter()
    .filter_map(|(key, params)| params.map(|params| (key.to_string(), params)))
    .collect();
    (!extra.is_empty()).then_some(extra)
}

pub(crate) fn translate_sampling(
    sp: vllm::SamplingParams,
    default_max_tokens: u32,
    eos: &EosTokenIds,
    kv_transfer_params: Option<serde_json::Value>,
    ec_transfer_params: Option<serde_json::Value>,
    structured_backend: StructuredOutputsBackendConfig,
) -> EngineCoreSamplingParams {
    // Stopping at EOS is the frontend's duty here; `_all_stop_token_ids` feeds engine-side
    // `min_tokens` masking and is built regardless of `ignore_eos`.
    let mut stop_token_ids = sp.stop_token_ids;
    if !sp.ignore_eos {
        for id in &eos.extra {
            if !stop_token_ids.contains(id) {
                stop_token_ids.push(*id);
            }
        }
    }
    let mut all_stop_token_ids: BTreeSet<u32> = stop_token_ids.iter().copied().collect();
    all_stop_token_ids.extend(eos.primary);
    all_stop_token_ids.extend(eos.extra.iter().copied());
    let logit_bias = if sp.logit_bias.is_empty() {
        None
    } else {
        Some(
            sp.logit_bias
                .into_iter()
                .filter_map(|(token, bias)| match u32::try_from(token) {
                    Ok(t) => Some((t, bias)),
                    Err(_) => {
                        tracing::warn!("dropping negative logit_bias token id {token}");
                        None
                    }
                })
                .collect::<HashMap<_, _>>(),
        )
    };
    // An unset `top_p`/`repetition_penalty` arrives as 0.0, which the engine rejects, and means
    // "disabled" (1.0).
    let normalize_one = |value: f32| if value == 0.0 { 1.0 } else { value };
    EngineCoreSamplingParams {
        temperature: sp.temperature.unwrap_or(1.0),
        top_p: normalize_one(sp.top_p),
        top_k: sp.top_k,
        min_p: sp.min_p,
        frequency_penalty: sp.frequency_penalty,
        presence_penalty: sp.presence_penalty,
        repetition_penalty: normalize_one(sp.repetition_penalty),
        max_tokens: sp.max_tokens.unwrap_or(default_max_tokens),
        min_tokens: sp.min_tokens,
        stop_token_ids,
        eos_token_id: (!sp.ignore_eos).then_some(eos.primary).flatten(),
        all_stop_token_ids,
        // The engine reads a seed of -1 as "no seed"; the unsigned form is never negative and stays
        // one-to-one, so derived per-sub seeds stay distinct.
        seed: sp.seed.map(|seed| i64::from(seed as u32)),
        logprobs: sp.logprobs,
        prompt_logprobs: sp.prompt_logprobs,
        repetition_detection: sp
            .repetition_detection
            .map(|rule| RepetitionDetectionParams {
                max_pattern_size: rule.max_pattern_size,
                min_pattern_size: rule.min_pattern_size,
                min_count: rule.min_count,
            }),
        logit_bias,
        structured_outputs: sp
            .constraint
            .and_then(translate_constraint)
            .map(|params| params.with_backend(structured_backend.backend())),
        extra_args: connector_extra_args(kv_transfer_params, ec_transfer_params),
        ..EngineCoreSamplingParams::default()
    }
}

/// Over ZMQ the engine deserializes the request on its input thread, where a validation error kills
/// that thread and silently stops the engine reading input; so vLLM's checks run here.
pub(crate) fn refuse_greedy_choices(sp: &vllm::SamplingParams) -> Result<(), String> {
    if sp.temperature.is_some_and(|temperature| temperature < 1e-5) && sp.n > 1 {
        return Err(format!(
            "n must be 1 when using greedy sampling, got {}.",
            sp.n
        ));
    }
    Ok(())
}

pub(crate) fn validate_sampling(sp: &vllm::SamplingParams, max_tokens: u32) -> Result<(), String> {
    if let Some(temperature) = sp.temperature {
        if !temperature.is_finite() || temperature < 0.0 {
            return Err(format!(
                "temperature must be a finite non-negative number, got {temperature}"
            ));
        }
        refuse_greedy_choices(sp)?;
    }
    if sp.top_p != 0.0 && !(sp.top_p > 0.0 && sp.top_p <= 1.0) {
        return Err(format!("top_p must be in (0, 1], got {}", sp.top_p));
    }
    if !(0.0..=1.0).contains(&sp.min_p) {
        return Err(format!("min_p must be in [0, 1], got {}", sp.min_p));
    }
    if !(-2.0..=2.0).contains(&sp.presence_penalty) {
        return Err(format!(
            "presence_penalty must be in [-2, 2], got {}",
            sp.presence_penalty
        ));
    }
    if !(-2.0..=2.0).contains(&sp.frequency_penalty) {
        return Err(format!(
            "frequency_penalty must be in [-2, 2], got {}",
            sp.frequency_penalty
        ));
    }
    if !sp.repetition_penalty.is_finite() || sp.repetition_penalty < 0.0 {
        return Err(format!(
            "repetition_penalty must be a finite positive number, got {}",
            sp.repetition_penalty
        ));
    }
    if max_tokens == 0 {
        return Err("max_tokens must be at least 1, got 0".to_string());
    }
    if sp.min_tokens > max_tokens {
        return Err(format!(
            "min_tokens must be less than or equal to max_tokens ({max_tokens}), got {}",
            sp.min_tokens
        ));
    }
    if let Some(rule) = &sp.repetition_detection {
        if rule.min_pattern_size > rule.max_pattern_size {
            return Err(format!(
                "repetition_detection needs min_pattern_size <= max_pattern_size, got {} and {}",
                rule.min_pattern_size, rule.max_pattern_size
            ));
        }
        if rule.max_pattern_size > 0 && rule.min_count < 2 {
            return Err(format!(
                "repetition_detection.min_count must be >= 2, got {}",
                rule.min_count
            ));
        }
    }
    for (name, value) in [
        ("logprobs", sp.logprobs),
        ("prompt_logprobs", sp.prompt_logprobs),
    ] {
        if let Some(value) = value {
            if value < -1 {
                return Err(format!("{name} must be non-negative or -1, got {value}"));
            }
        }
    }
    Ok(())
}

/// The default of vLLM's `VLLM_MAX_STOP_TOKEN_IDS` from 0.35. The engine does not report it and
/// the gateway may front engines it did not launch, so it never reads its own environment for it.
pub(crate) const MAX_STOP_TOKEN_IDS: usize = 128;

/// The cap merged after 0.34.0 was cut, so a build after it (`0.34.1rc0`) may have it.
const LAST_RELEASE_WITHOUT_STOP_ID_CAP: (u32, u32, u32) = (0, 34, 0);

/// A rank is held unless its release is no later than 0.34.0; a `dev` one, naming none, is held:
/// holding a rank without the cap refuses only what is over it, missing one ends its input thread.
#[derive(Default)]
pub(crate) struct StopIdCaps {
    /// `u32::MAX` for an engine whose identity names none; `None` where no rank is held.
    highest_held_rank: Option<u32>,
    ranks_before_the_cap: HashSet<u32>,
    set: OnceLock<ServicerCaps>,
}

struct ServicerCaps {
    max: usize,
    local_ranks: Option<u32>,
    unpinned: usize,
}

impl ServicerCaps {
    fn cap_for(&self, rank: Option<u32>) -> usize {
        match rank {
            None => self.unpinned,
            Some(rank) if self.local_ranks.is_none_or(|local| rank < local) => self.max,
            Some(_) => self.max.min(MAX_STOP_TOKEN_IDS),
        }
    }
}

impl StopIdCaps {
    pub(crate) fn declared<'a>(engines: impl Iterator<Item = (Option<u32>, &'a str)>) -> Self {
        let mut caps = Self::default();
        for (rank, version) in engines {
            if release_of(version)
                .is_some_and(|release| release <= LAST_RELEASE_WITHOUT_STOP_ID_CAP)
            {
                caps.ranks_before_the_cap.extend(rank);
            } else {
                caps.highest_held_rank = caps.highest_held_rank.max(rank.or(Some(u32::MAX)));
            }
        }
        caps
    }

    pub(crate) fn some_rank_held(&self) -> bool {
        self.highest_held_rank.is_some()
    }

    pub(crate) fn set_max(&self, max: usize, local_ranks: Option<u32>) {
        let every_held_rank_local = local_ranks
            .zip(self.highest_held_rank)
            .is_none_or(|(local, highest)| highest < local);
        let unpinned = if every_held_rank_local {
            max
        } else {
            max.min(MAX_STOP_TOKEN_IDS)
        };
        if unpinned < max {
            tracing::warn!(
                configured = max,
                held_to = unpinned,
                "VLLM_MAX_STOP_TOKEN_IDS is above vLLM's default, but ranks not launched \
                 here are presumed at the default: a request that may reach one is held to it"
            );
        }
        let _ = self.set.set(ServicerCaps {
            max,
            local_ranks,
            unpinned,
        });
    }

    /// The cap of a request pinned to `rank`, or of one whose rank is picked
    /// only as it is sent; `None` where no rank it may reach is held.
    pub(crate) fn cap_for(&self, rank: Option<u32>) -> Option<usize> {
        let before_the_cap = rank.is_some_and(|rank| self.ranks_before_the_cap.contains(&rank));
        (self.some_rank_held() && !before_the_cap).then(|| {
            self.set
                .get()
                .map_or(MAX_STOP_TOKEN_IDS, |set| set.cap_for(rank))
        })
    }
}

pub(crate) fn release_of(version: &str) -> Option<(u32, u32, u32)> {
    let mut parts = version.splitn(3, '.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.split(|c: char| !c.is_ascii_digit()).next()?;
    Some((major, minor, patch.parse().ok()?))
}

/// The engine applies this cap outside the handler that answers a refusal, so a request over it
/// ends the engine's input thread and the engine takes no later request.
pub(crate) fn refuse_too_many_stop_token_ids(ids: &[u32], max: usize) -> Result<(), String> {
    if ids.len() <= max {
        return Ok(());
    }
    let distinct = ids.iter().collect::<HashSet<_>>().len();
    if distinct > max {
        return Err(format!(
            "Too many stop_token_ids: {distinct}. The max number is {max}. \
             The count includes the model's EOS token ids and single-token stop strings, \
             which are sent as stop_token_ids."
        ));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VocabBounds {
    pub(crate) model: u32,
    /// vLLM's frontend holds every prompt position to this, as some multimodal placeholder tokens
    /// lie past the model's vocabulary; the model's own when the tokenizer is unknown.
    pub(crate) outer: u32,
}

impl VocabBounds {
    pub(crate) fn new(model_vocab_size: u32, tokenizer_max_token_id: Option<u32>) -> Self {
        let tokenizer = tokenizer_max_token_id.map_or(0, |id| id.saturating_add(1));
        Self {
            model: model_vocab_size,
            outer: model_vocab_size.max(tokenizer),
        }
    }
}

/// The engine indexes the embedding table and logits with these ids, so one out-of-range id is a
/// CUDA illegal-address fault that takes down every DP rank of the engine.
/// `handoff_tail` loosens bounds only when `remote_prefill` ([`consumes_remote_prefill`]) holds.
pub(crate) fn validate_token_ids(
    req: &vllm::GenerateRequest,
    embed_positions: &[Range<usize>],
    bounds: VocabBounds,
    handoff_tail: Option<NonZeroUsize>,
    remote_prefill: bool,
) -> Result<(), String> {
    let sampling = req.sampling_params.as_ref();
    if let Some(vllm::generate_request::Input::Tokenized(tokenized)) = &req.input {
        let ids = &tokenized.input_ids;
        let scores_prompt = sampling.is_some_and(|sp| sp.prompt_logprobs.is_some());
        // A pulled prefix takes no embedding row; with `prompt_logprobs` vLLM skips the prefix
        // cache and computes the whole prompt locally, so the ordinary bounds hold.
        let tail = handoff_tail.filter(|_| remote_prefill && !scores_prompt);
        let text_bound = if tail.is_some() {
            bounds.outer
        } else {
            bounds.model
        };
        validate_prompt_ids(ids, embed_positions, text_bound, bounds.outer)?;
        if let Some(tail) = tail {
            let start = ids.len().saturating_sub(tail.get());
            let largest = ids[start..]
                .iter()
                .enumerate()
                .filter(|&(offset, &id)| {
                    id >= bounds.model && !in_runs(embed_positions, start + offset)
                })
                .map(|(_, &id)| id)
                .max();
            if let Some(id) = largest {
                return Err(format!("Token id {id} is out of vocabulary"));
            }
        }
        if scores_prompt {
            refuse_unscorable_prompt_ids(ids, bounds.model)?;
        }
    }
    let Some(sp) = sampling else {
        return Ok(());
    };
    let vocab_size = bounds.model;
    let bad = out_of_vocab(
        sp.stop_token_ids.iter().map(|&id| i64::from(id)),
        vocab_size,
    );
    if !bad.is_empty() {
        return Err(format!(
            "token_id(s) {bad:?} in stop_token_ids contain out-of-vocab token ids. \
             Vocabulary size: {vocab_size}"
        ));
    }
    let bad = out_of_vocab(sp.logit_bias.keys().map(|&id| i64::from(id)), vocab_size);
    if !bad.is_empty() {
        return Err(format!(
            "token_id(s) {bad:?} in logit_bias contain out-of-vocab token ids. \
             Vocabulary size: {vocab_size}"
        ));
    }
    Ok(())
}

fn in_runs(runs: &[Range<usize>], position: usize) -> bool {
    let after = runs.partition_point(|run| run.start <= position);
    after > 0 && runs[after - 1].contains(&position)
}

pub(crate) fn validate_prompt_ids(
    input_ids: &[u32],
    embed_positions: &[Range<usize>],
    text_bound: u32,
    embed_bound: u32,
) -> Result<(), String> {
    let lower = text_bound.min(embed_bound);
    let largest = input_ids
        .iter()
        .enumerate()
        .filter(|&(position, &id)| {
            if id < lower {
                return false;
            }
            let bound = if in_runs(embed_positions, position) {
                embed_bound
            } else {
                text_bound
            };
            id >= bound
        })
        .map(|(_, &id)| id)
        .max();
    match largest {
        Some(id) => Err(format!("Token id {id} is out of vocabulary")),
        None => Ok(()),
    }
}

/// The engine scores each prompt position by gathering the next id's logit from a tensor of
/// `vocab_size` columns, so an id past it would index out of range.
fn refuse_unscorable_prompt_ids(input_ids: &[u32], vocab_size: u32) -> Result<(), String> {
    match input_ids
        .iter()
        .skip(1)
        .copied()
        .filter(|&id| id >= vocab_size)
        .max()
    {
        Some(id) => Err(format!(
            "prompt_logprobs cannot score token id {id}: it lies past the model's \
             vocabulary (size {vocab_size})"
        )),
        None => Ok(()),
    }
}

fn out_of_vocab(ids: impl Iterator<Item = i64>, vocab_size: u32) -> Vec<i64> {
    let vocab = i64::from(vocab_size);
    let mut bad: Vec<i64> = ids.filter(|&id| id < 0 || id >= vocab).collect();
    bad.sort_unstable();
    bad.dedup();
    bad
}

pub(crate) fn constraint_ref(sp: &vllm::SamplingParams) -> Option<ConstraintRef<'_>> {
    use vllm::sampling_params::Constraint;
    match sp.constraint.as_ref()? {
        Constraint::JsonSchema(schema) => Some(ConstraintRef::JsonSchema(schema)),
        Constraint::Regex(regex) => Some(ConstraintRef::Regex(regex)),
        Constraint::Grammar(grammar) => Some(ConstraintRef::Ebnf(grammar)),
        Constraint::StructuralTag(tag) => Some(ConstraintRef::StructuralTag(tag)),
        Constraint::JsonObject(true) => Some(ConstraintRef::JsonObject),
        Constraint::JsonObject(false) => None,
        Constraint::Choice(_) => Some(ConstraintRef::Choice),
    }
}

pub(crate) fn send_answer_tag_as_schema(
    sp: &mut vllm::SamplingParams,
    support: StructuredOutputsSupport,
) {
    let schema =
        crate::structured_outputs::answer_schema_in_place_of_tag(constraint_ref(sp), support);
    if let Some(schema) = schema {
        sp.constraint = Some(vllm::sampling_params::Constraint::JsonSchema(schema));
    }
}

pub(crate) fn translate_constraint(
    constraint: vllm::sampling_params::Constraint,
) -> Option<StructuredOutputsParams> {
    use vllm::sampling_params::Constraint;
    match constraint {
        Constraint::JsonSchema(schema) => Some(StructuredOutputsParams::json(
            serde_json::from_str(&schema).unwrap_or(serde_json::Value::String(schema)),
        )),
        Constraint::Regex(regex) => Some(StructuredOutputsParams::regex(regex)),
        Constraint::Grammar(grammar) => Some(StructuredOutputsParams::grammar(grammar)),
        Constraint::StructuralTag(tag) => Some(StructuredOutputsParams::structural_tag(tag)),
        Constraint::JsonObject(true) => Some(StructuredOutputsParams::json_object()),
        Constraint::JsonObject(false) => None,
        Constraint::Choice(choice) => Some(StructuredOutputsParams::choice(choice.choices)),
    }
}

pub(crate) fn map_matched_stop(reason: StopReason) -> vllm::generate_complete::MatchedStop {
    match reason {
        StopReason::TokenId(id) => vllm::generate_complete::MatchedStop::MatchedTokenId(id),
        StopReason::Text(text) => vllm::generate_complete::MatchedStop::MatchedStopStr(text),
    }
}

pub(crate) fn finish_reason_str(reason: EngineCoreFinishReason) -> &'static str {
    match reason {
        EngineCoreFinishReason::Stop => "stop",
        EngineCoreFinishReason::Repetition => "repetition",
        EngineCoreFinishReason::Length => "length",
        EngineCoreFinishReason::Abort => "abort",
        EngineCoreFinishReason::Error => "error",
    }
}

pub(crate) fn now_secs() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests;
