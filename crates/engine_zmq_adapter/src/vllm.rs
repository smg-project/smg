//! vLLM dialect: proto request → `EngineCoreRequest` translation (with the
//! frontend's sampling defaults and checks) and `EngineCoreOutput` → proto
//! response mapping.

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
        logprobs::TokenLogprob,
        multimodal::MmFeatures,
        output::{
            EngineCoreEventType, EngineCoreFinishReason, EngineCoreOutput, SpecDecodeMetrics,
            StopReason,
        },
        request::{EngineCoreRequest, MmFeaturesPayload, ReasoningParserKwargs},
        sampling::EngineCoreSamplingParams,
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

/// The cause code a vLLM engine (0.33 on) names on the `Error` finish of a
/// request its own validation refused: a constraint whose grammar did not
/// compile, a constraint whose backend is not the one the engine runs, or any
/// other refusal of that validation.
const VALIDATION_ERROR_CODE: &str = "validation_error";

/// Ranked candidates to emit per position for a requested logprob count:
/// unset/`0` means the sampled (or prompt) token's own logprob only, and `-1`
/// means every candidate the engine returned.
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

/// Streaming generate output for one vLLM EngineCore sub-request, mapping each
/// `EngineCoreOutput` to a vLLM-proto `GenerateResponse` (chunks until the
/// terminal output, then a complete), tagged with this sub's choice `index`.
pub struct VllmGenerateStream {
    inner: EngineCoreStream,
    state: StreamState,
    /// Choice index stamped on every chunk/complete (0 for n=1; the fan-out
    /// position for n>1) — the proto field the pipeline demuxes choices by.
    index: u32,
    /// Number of ranked candidates the client requested per position; `0` when
    /// only the sampled logprob (or nothing) was asked for, in which case no
    /// `top_logprobs` are emitted.
    top_logprobs: usize,
    /// Ranked candidates per PROMPT position (`prompt_logprobs`); `0` off.
    prompt_top_logprobs: usize,
    /// First prompt token id; reported with a `null` logprob per the API
    /// contract (nothing precedes it to condition on).
    first_prompt_token: Option<u32>,
    /// Prompt logprobs are attached to the first emitted chunk exactly once.
    input_logprobs_emitted: bool,
    /// Terminal `Complete` held back when the finish tick also carried new
    /// tokens: streaming frontends decode text/logprobs from chunks only, so
    /// the tick's delta goes out as a `Chunk` first.
    pending: Option<vllm::GenerateResponse>,
    scheduled_at: Option<f64>,
    prefill_sample: Option<(u32, f64, f64)>,
    prefill_sampled: bool,
    prefill_preempted: bool,
}

impl VllmGenerateStream {
    /// Start one choice with no observed timing or capacity sample.
    /// `prompt_tokens` is the number of prompt ids the request carries: the
    /// usage's prompt count until the engine's prefill stats report their own
    /// (an engine whose first output carries none would otherwise bill zero
    /// input).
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
            scheduled_at: None,
            prefill_sample: None,
            prefill_sampled: false,
            prefill_preempted: false,
        }
    }

    /// Consume one actual computed-token sample and its engine-clock interval.
    /// Initial queueing is excluded; preempted requests have no reliable interval.
    pub fn take_prefill_sample(&mut self) -> Option<(u32, f64, f64)> {
        self.prefill_sample.take()
    }

    /// The choice `index` stamped on this stream's responses.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// The engine-side id of this choice's request.
    pub fn request_id(&self) -> &str {
        self.inner.request_id()
    }

    /// The data-parallel rank this choice's engine request went to; `None`
    /// for an engine whose identity names no index.
    pub fn engine_index(&self) -> Option<u32> {
        self.inner.engine_index()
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

/// A failed compile's `validation_error` is a refused constraint; any other is `InvalidArgument`.
/// The prefix with nothing after it is a failed compile too, its trailing space trimmed or not
/// (defensive: vLLM's wire keeps the space; only its HTTP frontend's `sanitize_message` trims it).
/// vLLM words every exception of the compile so, a worker-local one too: that is refused as the
/// request's, not replayed elsewhere, as the prefix cannot tell the two apart.
fn validation_error_status(message: &str) -> tonic::Status {
    let refused = message.starts_with(COMPILE_FAILURE_PREFIX)
        || message.trim_end() == COMPILE_FAILURE_PREFIX.trim_end();
    let message = sanitize_message(message);
    if refused {
        let head = COMPILE_FAILURE_PREFIX.trim_end();
        let reason = message.strip_prefix(head).unwrap_or(&message).trim_start();
        // In words saying the grammar failed to compile, not only that the outputs were invalid.
        let words = format!("{head} the grammar failed to compile: {reason}");
        smg_grpc_client::constraint_refused_status(words.trim_end())
    } else {
        tonic::Status::invalid_argument(message)
    }
}

/// vLLM's `sanitize_message`: memory addresses, tracebacks and file paths stripped.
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

    /// Map a step while retaining its first valid prefill timing for the servicer.
    /// Scheduling events require vLLM `log_stats`; missing events yield no sample.
    fn map_output(
        &mut self,
        output: EngineCoreOutput,
    ) -> Result<vllm::GenerateResponse, tonic::Status> {
        for event in output.events.iter().flatten() {
            match event.r#type {
                EngineCoreEventType::Scheduled if self.scheduled_at.is_none() => {
                    self.scheduled_at = Some(event.timestamp);
                }
                EngineCoreEventType::Preempted => self.prefill_preempted = true,
                _ => {}
            }
        }
        if !self.prefill_sampled {
            if let Some(stats) = &output.prefill_stats {
                self.prefill_sampled = true;
                if !self.prefill_preempted
                    && !matches!(
                        output.finish_reason,
                        Some(EngineCoreFinishReason::Abort | EngineCoreFinishReason::Error)
                    )
                {
                    self.prefill_sample = self
                        .scheduled_at
                        .zip(output.batch_timestamp)
                        .map(|(start, end)| (stats.num_computed_tokens, start, end));
                }
            }
        }
        let top_k = self.top_logprobs;
        let state = &mut self.state;
        // The engine's own prompt count replaces the request's; an output
        // without the stats leaves it.
        if let Some(stats) = &output.prefill_stats {
            state.prompt_tokens = stats.num_prompt_tokens;
            state.cached_tokens = stats.num_cached_tokens;
        }
        let token_ids = output.new_token_ids;
        state.completion_tokens += token_ids.len() as u32;
        state.output_ids.extend(token_ids.iter().copied());

        // Sampled-token logprobs (entry 0 per position) plus the requested
        // ranked candidates (`top_logprobs`). Chunks carry this tick's
        // increment; the terminal `Complete` carries the cumulative set, so
        // accumulate into `state` and drain it on finish.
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
                // The entries arrive sampled-first then rank-ordered; shape the
                // requested count so one ranked list lands per sampled token.
                if top_k > 0 {
                    tick_top_logprobs.push(shape_output_top_logprobs(&position.entries, top_k));
                }
            }
        }
        // The tick's columns go into the chunk as they are; the history the
        // terminal `Complete` drains is extended from them.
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

        // Prompt logprobs accumulate the same way (chunked prefill delivers
        // them incrementally); entry 0 per position is the actual prompt
        // token. The API contract reports the first prompt token with a null
        // logprob, so seed it once before the first scored position.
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

        // An engine-side request failure (e.g. grammar compilation) must
        // surface as an error, not as a normal completion with empty output —
        // that would produce a 200 with no content. A bare `Error` names no
        // cause: the same finish ends a request whose grammar rejected a
        // token, a decode side whose KV load failed, an encoder-cache miss
        // and a pre-processing fault, and an `Abort` the frontend did not ask
        // for is a pause or a shutdown aborting every request; so such an
        // `Error` stays the engine's own report (the router retries, charges
        // and probes it as such, and tells it by the words of this status, so
        // they stay) and an `Abort` keeps its shape. A vLLM release from 0.33
        // on names the cause: `validation_error` is the engine's own
        // validation refusing the request (a grammar that does not compile, a
        // backend that is not the one it runs, or another check of that
        // validation), which every worker would refuse alike, so it ends as
        // the caller's error with the engine's words, cleaned as vLLM cleans
        // them; a failed compile is a refused constraint (see
        // `validation_error_status`). Any other cause keeps the engine's own
        // report.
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

/// The terminal `Complete` of this tick, direct or parked behind its chunk.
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

/// Per-request speculative-decoding counts on the `Complete`, as the Python
/// servicer reports them (accepted = histogram-weighted sum; drafted total).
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

/// Put the connector's returned KV-transfer params (a PD prefill's handoff
/// details) on the terminal `Complete`, direct or parked behind this tick's
/// chunk: the JSON field verbatim, plus the legacy typed mirror when they
/// carry a valid host/port, as the Python servicer reports them.
fn attach_kv_transfer_params(
    response: &mut vllm::GenerateResponse,
    pending: &mut Option<vllm::GenerateResponse>,
    params: Option<serde_json::Value>,
) {
    let Some(params) = params else {
        return;
    };
    // vLLM sets them on the finished output only; nothing to carry otherwise.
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

/// Put the connector's returned encoder-cache transfer params (the encoder's
/// handles an encode-prefill-decode prefill side pulls by) on the terminal
/// `Complete`, direct or parked behind this tick's chunk: the JSON field
/// verbatim, as the Python servicer reports them.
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

/// Split an `n > 1` generate request into `n` independent single-sample wire
/// requests (an `n <= 1` request passes through untouched).
///
/// - Rids: sub `i` is `"{request_id}-{i}"` — engine-side rids must be unique,
///   and the pipeline's request id is already unique per request, so the
///   suffixed forms are too. Dropping the merged stream aborts every sub.
/// - Seeds: with no explicit seed each sub keeps `None` — the engine seeds each
///   rid independently, so the samples differ. An explicit seed becomes
///   `seed + i` per sub: a fixed seed with identical params would otherwise
///   make all n samples identical, and deriving distinct per-sample seeds from
///   the request seed is the established engine convention (each of the n
///   sequences gets its own sampler state for exactly this reason) while
///   staying deterministic for repeat runs. The wire carries each seed word
///   in its unsigned form (see the translation), so a derived seed never
///   reaches the engine as `-1`, which it reads as "no seed".
/// - Usage: every sub reports the full `prompt_tokens` on its `Complete` (the
///   subs share one prompt), matching the gRPC engines' n>1 contract — the
///   pipeline de-duplicates (max per prompt), so nothing is counted n times.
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

/// Translate a vLLM-proto generate request into an `EngineCoreRequest`. ZMQ mode
/// requires pre-tokenized input (SMG tokenizes upstream).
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

/// [`StructuredOutputsBackendConfig`] from the configured backend name.
/// vLLM accepts `xgrammar:...`/`guidance:...` option spellings and reads the
/// backend off the prefix; an unknown name is `auto`.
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

/// A request's media translated once, for every choice of the request: the
/// per-item features (built here, or relayed from a worker-side processor
/// with the aux frames its encoder split off), or the media hashes of a
/// tensor-less payload. Cloning shares the tensor bytes.
#[derive(Debug, Clone, Default)]
pub(crate) struct TranslatedMedia {
    pub(crate) mm_features: Option<MmFeaturesPayload>,
    pub(crate) aux_frames: Vec<Bytes>,
    /// The salt a worker-side processor gave. The request salt replaces it.
    pub(crate) cache_salt: Option<String>,
    /// The prompt positions `mm_features` fill with their items' embeddings
    /// (sorted, merged runs), which the out-of-vocab prompt check holds to
    /// the outer bound only ([`validate_token_ids`]); empty without features.
    /// Read by that check, before the request fans out.
    pub(crate) embed_positions: Vec<Range<usize>>,
    /// The media hashes of a tensor-less payload, for the engine's salt.
    pub(crate) identity_hashes: Vec<String>,
}

/// Media processed worker-side (the servicer's `media_refs` path), in the
/// shape the processor's pipeline makes it.
#[derive(Debug, Clone, PartialEq)]
pub enum ProcessedMedia {
    /// vLLM's own input processor ran: the request's `mm_features` as vLLM's
    /// `MsgpackEncoder` wrote them, relayed to the engine as is.
    Encoded {
        /// The encoder's primary buffer; `None` when the processed request
        /// carries no features.
        mm_features: Option<Bytes>,
        /// The encoder's aux buffers in order: tensors over the zero-copy
        /// threshold, referenced from the primary buffer by index (1-based).
        aux_frames: Vec<Bytes>,
        cache_salt: Option<String>,
    },
    /// smg's own pipeline ran: the batches a Router request would carry,
    /// translated for the engine the same way.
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
    /// Whether translating this means casting and splitting tensors, work
    /// for a blocking thread.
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

/// The per-item split and dtype cast of Router-shaped batches, for a request
/// whose prompt already carries the expanded placeholders.
fn translate_batches_for(
    req: &vllm::GenerateRequest,
    batches: Vec<vllm::MultimodalInputs>,
    model_dtype: ModelDtype,
) -> Result<TranslatedMedia, String> {
    if batches.is_empty() {
        return Ok(TranslatedMedia::default());
    }
    // A pixel-less batch is a remote side's: a PD decode side's (remote KV) or
    // an encoder-cache consumer's (the encoder's handles).
    let has_remote_transfer =
        kv_transfer_params(req)?.is_some() || ec_transfer_params(req)?.is_some();
    let prompt = prompt_token_ids(req)?;
    let (mm_features, identity_hashes) =
        multimodal::translate_batches(batches, prompt, model_dtype, has_remote_transfer)?;
    // From the features the engine gets, not the batches: a tensor-less
    // identity batch is dropped into `cache_salt` (alone, or beside batches
    // with tensors), so its placeholders get no embedding and stay text.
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

/// The embed positions of the features this client built
/// ([`multimodal::translate_batches`], which checked each range against the
/// prompt): each item's `mm_position`, narrowed by its `is_embed` mask.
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

/// The embed positions of `mm_features` as vLLM's own encoder wrote them
/// (a list of `MultiModalFeatureSpec` maps): each item's `mm_position` range,
/// narrowed by its `is_embed` mask when that is a readable bool tensor
/// (inline, or in the aux frame it names). An item whose position cannot be
/// read contributes nothing, which leaves its positions to the vocabulary
/// bound.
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
    /// A bool tensor's bytes: `(dtype, shape, ext-3 raw view | aux index)`.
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

/// Push one item's embed positions: its range `offset..offset + length`,
/// clipped to the prompt, narrowed to the `true` (non-zero) bytes of its
/// `is_embed` mask. A mask that is not one byte per position is not trusted
/// and the range counts whole: vLLM's `None` mask means the same, and every
/// position in a feature's range is the media pipeline's expansion, not the
/// caller's text.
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

/// Sort runs by start and merge the overlapping or adjacent ones, dropping
/// the empty ones.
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

/// Whether the request carries multimodal batches to translate.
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

/// Take the request's multimodal batches (`mm_inputs` plus `extra_mm_inputs`)
/// and translate them: the per-item split the Python servicer performs before
/// the engine happens here instead (the ZMQ path bypasses it). This reads
/// `/dev/shm` payloads (once; the file is unlinked) and casts tensors, so a
/// caller on an async runtime runs it off the runtime for requests that carry
/// media ([`has_media`]).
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

/// The media of a request whose `media_refs` a worker-side processor already
/// turned into engine features, in place of translating its batches.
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

/// [`translate_request`] with the grammar backend configured for the engine;
/// the request's media is translated inline.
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
    // The client refuses an unenforceable constraint before it fans the
    // request out (`ZmqEngineClient::generate_vllm_streams`).
    if let Some(sp) = req.sampling_params.as_mut() {
        send_answer_tag_as_schema(sp, support);
        crate::structured_outputs::refuse_unenforceable_constraint(constraint_ref(sp), support)?;
    }
    translate_request_with_media(req, media, max_model_len, eos, support)
}

/// Translate a request whose media was already translated
/// ([`translate_media`]), so the choices of one request share the work.
/// An empty prompt, or one that fills the context window, is refused before
/// it can reach the engine ([`admit_prompt`]).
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
    // Connector params ride `SamplingParams.extra_args`, where vLLM's own
    // frontend puts them, so a request carrying them always gets params.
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
    // A grammar the gateway led with the model's thought for a worker whose
    // grammar starts at the first token starts there whatever reasoning parser
    // the engine runs: `reasoning_ended = true` is the engine's own switch for
    // the gate behind its parser being passed. A request that constrains
    // nothing, or whose grammar the gateway did not shape, says nothing of it,
    // and the engine starts the grammar where it does.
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

/// Connector KV-transfer params for PD disaggregation, read as the Python
/// servicer reads them: the JSON field verbatim (preferred), else the legacy
/// typed host/port pair. The engine's connector interprets them; here they
/// only have to be a JSON object.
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

/// Whether the request claims to be the decode side of a PD pair, whose
/// prompt's KV comes from the prefill side, in the one form vLLM's PD
/// connectors act on: `do_remote_prefill: true` in its connector params, read
/// as [`kv_transfer_params`] resolves them (the JSON field first and alone).
/// Only a single-sample request claims it: the gateway relays no handoff at
/// `n > 1` (each choice's decode side recomputes the prompt itself, and keeps
/// its media to do it), whatever params it carries.
///
/// The legacy typed host/port pair alone is no claim. The scheduler half of
/// every PD connector in vLLM (`NixlConnector`, `MooncakeConnector`,
/// `MoRIIOConnector`, checked in 0.19 and 0.32) pulls only on
/// `do_remote_prefill`, so an engine handed the pair alone computes the
/// prompt itself. Unreadable params say no (the translation refuses them).
///
/// This is what the request claims; whether the engine pulls on it is its
/// connector's business ([`pulls_on_do_remote_prefill`]).
pub(crate) fn consumes_remote_prefill(req: &vllm::GenerateRequest) -> bool {
    if req.sampling_params.as_ref().map_or(1, |sp| sp.n) > 1 {
        return false;
    }
    matches!(
        kv_transfer_params(req),
        Ok(Some(params)) if params.get("do_remote_prefill") == Some(&serde_json::Value::Bool(true))
    )
}

/// The PD connectors whose scheduler pulls a request's prompt KV from the
/// prefill side when, and only when, the request carries
/// `do_remote_prefill: true` ([`consumes_remote_prefill`]).
const DO_REMOTE_PREFILL_CONNECTORS: [&str; 3] =
    ["NixlConnector", "MooncakeConnector", "MoRIIOConnector"];

/// Whether an engine configured with `kv_connector` in `kv_role` pulls a PD
/// decode side's prompt KV on `do_remote_prefill: true`: a consumer
/// (`kv_consumer` or `kv_both`) of one of [`DO_REMOTE_PREFILL_CONNECTORS`].
///
/// `kv_connector` is the connector the servicer reports for PD, which
/// projects a `MultiConnector` onto its one P2P child, so a wrapper around one
/// of these is judged as that child. Anything else says no and keeps the
/// model's bound: no connector, a producer, a store or offloading connector
/// (it serves cached prefixes, not the handoff), an unprojected wrapper, a
/// connector this list does not know.
pub(crate) fn pulls_on_do_remote_prefill(kv_connector: &str, kv_role: &str) -> bool {
    matches!(kv_role, "kv_consumer" | "kv_both")
        && DO_REMOTE_PREFILL_CONNECTORS.contains(&kv_connector)
}

/// Connector encoder-cache transfer params for encode-prefill-decode
/// disaggregation, read as the Python servicer reads them: the JSON field
/// verbatim (the encoder's request names the consumer's destination, the
/// prefill side's the encoder's handles), which has to be a JSON object; the
/// engine's connector interprets it. An empty field is no parameters.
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

/// The connector params as `SamplingParams.extra_args`, where vLLM's own
/// frontend puts them: a PD request's KV-transfer params, an encode-prefill-decode
/// request's encoder-cache params, either or both; `None` without any.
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
    // Stopping at EOS is the frontend's duty here: the primary id rides
    // `_eos_token_id`, extra ids merge into `stop_token_ids`, and the union
    // feeds `_all_stop_token_ids` (engine-side `min_tokens` masking, built
    // regardless of `ignore_eos`).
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
                        // Don't fold negatives onto key 0 (which would silently
                        // drop all but the last); skip them with a warning.
                        tracing::warn!("dropping negative logit_bias token id {token}");
                        None
                    }
                })
                .collect::<HashMap<_, _>>(),
        )
    };
    // Proto defaults the Python servicer also normalizes before vLLM sees
    // them: an unset `top_p`/`repetition_penalty` arrives as 0.0, which the
    // engine rejects, and means "disabled" (1.0).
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
        thinking_token_budget: sp.thinking_token_budget.map(u64::from),
        stop_token_ids,
        eos_token_id: (!sp.ignore_eos).then_some(eos.primary).flatten(),
        all_stop_token_ids,
        // The seed word in its unsigned form: the engine reads a seed of -1 as "no seed", and a
        // word that is never negative never is one, whether it came from the request or was
        // derived per sub by an offset; the form is one-to-one, so distinct words stay distinct.
        seed: sp.seed.map(|seed| i64::from(seed as u32)),
        logprobs: sp.logprobs,
        prompt_logprobs: sp.prompt_logprobs,
        logit_bias,
        structured_outputs: sp
            .constraint
            .and_then(translate_constraint)
            .map(|params| params.with_backend(structured_backend.backend())),
        extra_args: connector_extra_args(kv_transfer_params, ec_transfer_params),
        ..EngineCoreSamplingParams::default()
    }
}

/// vLLM's own `SamplingParams` checks, applied before a request reaches the
/// engine. The Python servicer gets them for free (vLLM validates when it
/// builds the params in the frontend); over ZMQ the engine deserializes the
/// request on its input thread, where a validation error kills that thread
/// and silently stops the engine from reading any further input. So the
/// checks run here, and a bad request is an `invalid_argument` to its caller
/// rather than an outage. Zero `top_p`/`repetition_penalty` are the proto's
/// "unset" and are normalized to 1.0 by the translation, so they pass.
/// vLLM's `_verify_greedy_sampling`: greedy decoding (temperature below its
/// sampling epsilon) cannot yield distinct choices. Checked on the request's
/// own `n`, before the fan-out hands each choice `n = 1`.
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

/// The most distinct `stop_token_ids` a vLLM engine takes from 0.35 on by
/// default: the default of its `VLLM_MAX_STOP_TOKEN_IDS`
/// (vllm-project/vllm#54721). A connection is held to it unless the servicer
/// sets the engine's own value
/// ([`ZmqEngineClient::set_max_stop_token_ids`](crate::ZmqEngineClient::set_max_stop_token_ids)).
/// The engine reports none, and the gateway may front engines it did not
/// launch, so the gateway never reads its own environment for it, and
/// `smg serve` launches it no engine that reads another.
pub(crate) const MAX_STOP_TOKEN_IDS: usize = 128;

/// The last vLLM release without the cap on distinct stop ids: the cap
/// merged after 0.34.0 was cut, so a build after it (`0.34.1rc0`) may have it.
const LAST_RELEASE_WITHOUT_STOP_ID_CAP: (u32, u32, u32) = (0, 34, 0);

/// The caps on distinct stop ids of a connection's vLLM ranks, read once
/// from the releases they reported at their handshakes. A rank is held
/// unless its release is no later than 0.34.0, one that names none (`dev`)
/// too: holding a rank without the cap refuses only what is over it, while
/// missing one with it ends its input thread.
#[derive(Default)]
pub(crate) struct StopIdCaps {
    /// The highest held rank, `u32::MAX` for an engine whose identity names
    /// none; `None` where no rank is held.
    highest_held_rank: Option<u32>,
    ranks_before_the_cap: HashSet<u32>,
    /// The caps the servicer set ([`Self::set_max`]); unset, vLLM's default.
    set: OnceLock<ServicerCaps>,
}

/// The servicer's cap, `max`, on the ranks it launched, which inherit its
/// environment. Any other rank reports none and is held to at most vLLM's
/// default: one set lower on its host is not seen, by vLLM's frontend either.
struct ServicerCaps {
    max: usize,
    /// The ranks below it were launched by the servicer; `None`, every rank.
    local_ranks: Option<u32>,
    /// The strictest cap of the held ranks, for a request whose rank is
    /// picked only as it is sent.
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
    /// The caps of engines given as their rank, where their identity names
    /// one, and the version each reported.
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

    /// Hold the ranks below `local_ranks` (every rank where `None`) to the
    /// servicer's cap, the others to at most vLLM's default
    /// ([`ZmqEngineClient::set_max_stop_token_ids`](crate::ZmqEngineClient::set_max_stop_token_ids)).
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

/// The release `version` names by its first three parts, of the third only
/// its leading digits (`0.34.1rc0` names 0.34.1).
fn release_of(version: &str) -> Option<(u32, u32, u32)> {
    let mut parts = version.splitn(3, '.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.split(|c: char| !c.is_ascii_digit()).next()?;
    Some((major, minor, patch.parse().ok()?))
}

/// vLLM's cap on a request's distinct stop ids (`SamplingParams` from 0.35),
/// `max`, on the `stop_token_ids` the engine is sent. The engine applies it as it
/// decodes the add-request, outside the handler that answers a refusal, so a
/// request over it ends the engine's input thread and the engine takes no
/// later request. The refusal is vLLM's message and then what was counted:
/// a caller's own ids can be under the cap and the ids sent over it.
pub(crate) fn refuse_too_many_stop_token_ids(ids: &[u32], max: usize) -> Result<(), String> {
    // Never more distinct ids than ids: the common request is settled here.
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

/// The vocabulary bounds client-supplied token ids are held to
/// ([`validate_token_ids`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct VocabBounds {
    /// The model's vocabulary: the rows of the logits a sampling id (a stop
    /// id, a `logit_bias` key, a prompt-logprob target) indexes, and of the
    /// embedding table a text position reads.
    pub(crate) model: u32,
    /// The larger of the model's vocabulary and the tokenizer's (its largest
    /// id plus one): the bound vLLM's frontend (`InputProcessor`) holds every
    /// prompt position to, because some multimodal models' placeholder
    /// tokens lie past the model's vocabulary. The model's own when the
    /// tokenizer is unknown, so such a placeholder is then refused.
    pub(crate) outer: u32,
}

impl VocabBounds {
    /// The bounds of a model of `model_vocab_size` rows whose tokenizer's
    /// largest id, added tokens included, is `tokenizer_max_token_id`.
    pub(crate) fn new(model_vocab_size: u32, tokenizer_max_token_id: Option<u32>) -> Self {
        let tokenizer = tokenizer_max_token_id.map_or(0, |id| id.saturating_add(1));
        Self {
            model: model_vocab_size,
            outer: model_vocab_size.max(tokenizer),
        }
    }
}

/// Refuse client-supplied token ids outside the model's vocabulary, as vLLM's
/// frontend does in `InputProcessor` (prompt ids) and `SamplingParams.verify`
/// (`stop_token_ids`, `logit_bias`) — checks the ZMQ path otherwise bypasses.
/// They are not cosmetic: the engine uses these ids as indices into the
/// embedding table and the logits tensor, so one out-of-range id is a CUDA
/// illegal-address fault that takes down every DP rank of the engine.
///
/// Checked before translation folds the engine's EOS ids into the stop set
/// (those are the server's, not the caller's: the client drops any past the
/// vocabulary instead, [`EosTokenIds::within_vocab`]). A caller that derives
/// stop ids of its own before this (the servicer's single-token string stops
/// and EOS backstop) drops any the model cannot sample, so a refusal names
/// the caller's ids.
///
/// Prompt ids are bounded by position. A text position reads a row of the
/// embedding table, so it is held to the model's vocabulary
/// ([`VocabBounds::model`]). A position the request's media fills takes the
/// item's embedding instead, and is held to vLLM's own bound
/// ([`VocabBounds::outer`]): its placeholder token may lie past the model's
/// vocabulary, but never past the tokenizer's. Those are `embed_positions`,
/// read from the features the engine is sent (each item's `mm_position`,
/// narrowed by its `is_embed` mask); a tensor-less identity batch sends no
/// feature and leaves its positions text.
///
/// The decode side of a PD pair is held to vLLM's bound at every position
/// but its local tail: its prompt is the prefill side's expanded one,
/// image-token run included, with the media stripped to an identity batch
/// (or to nothing) because the KV it pulls supplies those positions. The
/// tail keeps the ordinary bounds, because the engine computes it itself
/// after the pull. On a full hit the scheduler recomputes the last token to
/// sample the next (`_update_waiting_for_remote_kv`). NIXL in vLLM 0.31 and
/// later also pulls short of the multi-module MTP drafter's prefill
/// lookahead (`_prefill_backoff`). `handoff_tail` is that tail's length as
/// the servicer reports it for the engine. It applies only when the request
/// claims the handoff in the form the engine's connector pulls on
/// ([`consumes_remote_prefill`], single-sample only), and only when it asks
/// no `prompt_logprobs`. Such a request skips reading any cached prefix
/// (vLLM's default `skip_reading_prefix_cache`), so the scheduler drops the
/// connector's hit and computes the whole prompt locally. `None` says the
/// engine does not pull on the claim ([`pulls_on_do_remote_prefill`]) or
/// its tail is unknown: the engine then computes the prompt itself as far
/// as this check knows, so a forged, mismatched or unmeasured claim gets
/// the ordinary bounds. A decode side whose KV load fails, or which is
/// preempted, and is recomputed reads what vLLM's own frontend would have
/// let through. So does the sliding window a MoRIIO pull replays on a model
/// with bounded replay (DeepSeek-V4.1 in vLLM 0.32): that connector restores
/// no such window, and the reported tail does not cover it.
///
/// An id past the model's vocabulary that a position is allowed to hold is
/// still a target of `prompt_logprobs`, which reads the logits at every
/// prompt id after the first: such a request is refused.
/// `stop_token_ids` and `logit_bias` index the logits on every leg.
pub(crate) fn validate_token_ids(
    req: &vllm::GenerateRequest,
    embed_positions: &[Range<usize>],
    bounds: VocabBounds,
    handoff_tail: Option<NonZeroUsize>,
) -> Result<(), String> {
    let sampling = req.sampling_params.as_ref();
    if let Some(vllm::generate_request::Input::Tokenized(tokenized)) = &req.input {
        let ids = &tokenized.input_ids;
        let scores_prompt = sampling.is_some_and(|sp| sp.prompt_logprobs.is_some());
        let tail = handoff_tail.filter(|_| !scores_prompt && consumes_remote_prefill(req));
        let text_bound = if tail.is_some() {
            bounds.outer
        } else {
            bounds.model
        };
        validate_prompt_ids(ids, embed_positions, text_bound, bounds.outer)?;
        // The decode side computes its local tail itself, KV pulled or not:
        // a text id there reads the embedding table.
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

/// Whether `position` lies in one of `runs` (sorted, disjoint).
fn in_runs(runs: &[Range<usize>], position: usize) -> bool {
    let after = runs.partition_point(|run| run.start <= position);
    after > 0 && runs[after - 1].contains(&position)
}

/// Refuse a prompt id at or past its position's bound, with vLLM's message
/// (`InputProcessor`) naming the largest: `embed_bound` at a position in
/// `embed_positions` (sorted runs), which takes a multimodal item's
/// embedding, `text_bound` elsewhere (see [`validate_token_ids`]). Prompt ids
/// are unsigned, so only the upper bound applies.
pub(crate) fn validate_prompt_ids(
    input_ids: &[u32],
    embed_positions: &[Range<usize>],
    text_bound: u32,
    embed_bound: u32,
) -> Result<(), String> {
    // An id below both bounds, the common one, is settled without a lookup.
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

/// Refuse `prompt_logprobs` on a prompt holding an id past the model's
/// vocabulary after its first position (a multimodal placeholder, or a
/// decode side's): the engine scores each prompt position by gathering the
/// next id's logit from a tensor of `vocab_size` columns, whether or not the
/// position took an item's embedding, so that id would index past it.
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

/// The ids outside `[0, vocab_size)`, sorted and deduplicated so the message
/// is stable (`logit_bias` is a hash map).
fn out_of_vocab(ids: impl Iterator<Item = i64>, vocab_size: u32) -> Vec<i64> {
    let vocab = i64::from(vocab_size);
    let mut bad: Vec<i64> = ids.filter(|&id| id < 0 || id >= vocab).collect();
    bad.sort_unstable();
    bad.dedup();
    bad
}

/// The request's constraint as the shared refusal reads it
/// ([`crate::structured_outputs::refuse_unenforceable_constraint`]): the
/// proto `constraint` one-of by kind, with its text. `json_object = false`
/// is an opt-out, no constraint.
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

/// A structural tag that is a JSON answer's schema alone, swapped for that
/// schema where the engine's backend is not the one the tag is spelled for
/// ([`crate::structured_outputs::answer_schema_in_place_of_tag`]); every
/// other constraint stays as it came.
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

/// Map the proto `constraint` oneof onto typed structured-output params (the
/// backend is pinned by the caller, [`translate_sampling`]);
/// `json_object=false` selects no constraint (the caller opted out), so it
/// maps to `None`.
pub(crate) fn translate_constraint(
    constraint: vllm::sampling_params::Constraint,
) -> Option<StructuredOutputsParams> {
    use vllm::sampling_params::Constraint;
    match constraint {
        Constraint::JsonSchema(schema) => Some(StructuredOutputsParams::json(
            // The engine accepts a JSON schema object or a schema string; parse
            // to preserve object shape, falling back to the raw string.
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
        EngineCoreFinishReason::Stop | EngineCoreFinishReason::Repetition => "stop",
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
