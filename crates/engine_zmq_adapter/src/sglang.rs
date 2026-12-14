//! SGLang dialect: proto request → scheduler request translation and
//! scheduler output → vLLM-proto response mapping.
//!
//! The scheduler side is SGLang's own, unchanged; it joins SMG's transport
//! through the SGLang plugin in `smg_grpc_servicer.sglang` (which performs
//! the handshake inside the scheduler process, normalizes and verifies the
//! sampling params SMG sends, and slices each step's output to the slim
//! batch decoded here).

use std::collections::BTreeMap;

use engine_zmq_client::{
    codec::OpaqueValue,
    connector::SglangStream,
    protocol::sglang::{
        multimodal::{SglangWireMmInputs, SglangWireMmItem, SglangWireModality, SglangWireTensor},
        output::SglangOutput,
        request::{TokenizedEmbeddingReqInput, TokenizedGenerateReqInput},
        sampling::SamplingParams as SglangSamplingParams,
    },
};
use futures::Stream;
use smg_grpc_client::{constraint_failed_status, sglang_proto, vllm_proto as vllm};
use tracing::warn;

use crate::{
    abort_status::engine_abort_status,
    client::ZmqDialect,
    context_window::admit_prompt,
    fanout::fan_out_n,
    pin_yield::PinYieldNote,
    sglang_encode::EncodeMediaRefs,
    sglang_v41_items::PerImageItems,
    stream::{
        finish, map_slim_output, matched_stop_of, poll_mapped, FinishParts, MappedGenerateStream,
        StreamState,
    },
    structured_outputs::{ConstraintRef, StructuredOutputsSupport},
};

/// Streaming generate output for one SGLang sub-request, mapping each
/// [`SglangOutput`] to a vLLM-proto `GenerateResponse` tagged with this sub's
/// choice `index`.
pub struct SglangGenerateStream {
    inner: SglangStream,
    state: StreamState,
    /// Choice index stamped on every chunk/complete (0 for n=1; the fan-out
    /// position for n>1).
    index: u32,
    /// Terminal `Complete` held back when the finish tick also carried new
    /// tokens: the tick's delta goes out as a `Chunk` first.
    pending: Option<vllm::GenerateResponse>,
    /// The scheduler's running count of reasoning tokens for this choice
    /// (hybrid-reasoning models; 0 otherwise). The vLLM-proto intermediate
    /// has no slot for it, so the SGLang-proto mapping reads it from here.
    reasoning_tokens: u32,
    /// Whether the prompt logprobs went out on a chunk already (the proto
    /// carries them in the first token-bearing chunk only).
    input_logprobs_emitted: bool,
    /// Selected candidate rows have no slot in the vLLM-proto intermediate.
    /// Retain both views for the SGLang response: deltas on chunks, cumulative
    /// rows on completion (including prefill-only scores with no output ids).
    selected_logprobs: Vec<sglang_proto::TopLogProbs>,
    selected_logprobs_delta: Vec<sglang_proto::TopLogProbs>,
    /// The final hidden layer's vectors the scheduler reported for this
    /// choice, when the request asked for them: the rows accumulated from
    /// what each tick added (the plugin sends only the new rows: the prompt
    /// positions the prefill computed, then a decode step's rows), and how
    /// many of them the chunks before the current tick carried. The
    /// vLLM-proto intermediate has no slot for them either: the chunk carries
    /// the tick's rows, the completion the whole list with absolute positions.
    hidden_states: Vec<Vec<f32>>,
    hidden_states_sent: usize,
    /// A transport error is not an acknowledgement that native resources exited.
    native_terminal_received: bool,
}

impl SglangGenerateStream {
    pub(crate) fn new(inner: SglangStream, index: u32) -> Self {
        Self {
            inner,
            state: StreamState::default(),
            index,
            pending: None,
            reasoning_tokens: 0,
            input_logprobs_emitted: false,
            selected_logprobs: Vec::new(),
            selected_logprobs_delta: Vec::new(),
            hidden_states: Vec::new(),
            hidden_states_sent: 0,
            native_terminal_received: false,
        }
    }

    /// Reasoning tokens the scheduler has counted for this choice so far.
    pub fn reasoning_tokens(&self) -> u32 {
        self.reasoning_tokens
    }

    /// The choice `index` stamped on this stream's responses.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// The engine-side id of this choice's request.
    pub fn request_id(&self) -> &str {
        self.inner.request_id()
    }

    /// The data-parallel rank this choice's request went to; `None` for an
    /// engine whose identity names no index.
    pub fn engine_index(&self) -> Option<u32> {
        self.inner.engine_index()
    }

    /// True only after a terminal scheduler output, including an acknowledged abort.
    pub fn native_terminal_received(&self) -> bool {
        self.native_terminal_received
    }

    /// Convert a stream item without discarding the SGLang-only rows: the
    /// selected scores and the hidden states.
    pub fn to_sglang_response(
        &self,
        request_id: &str,
        response: vllm::GenerateResponse,
    ) -> sglang_proto::GenerateResponse {
        use sglang_proto::generate_response::Response;
        let mut response = to_sglang_response(request_id, response, self.reasoning_tokens);
        let (logprobs, selected) = match response.response.as_mut() {
            Some(Response::Chunk(chunk)) => {
                (&mut chunk.output_logprobs, &self.selected_logprobs_delta)
            }
            Some(Response::Complete(complete)) => {
                (&mut complete.output_logprobs, &self.selected_logprobs)
            }
            None => return response,
        };
        if !selected.is_empty() {
            logprobs
                .get_or_insert_with(Default::default)
                .token_ids_logprobs
                .clone_from(selected);
        }
        match response.response.as_mut() {
            Some(Response::Chunk(chunk)) => {
                chunk.hidden_states =
                    flat_hidden_states(&self.hidden_states[self.hidden_states_sent..]);
            }
            Some(Response::Complete(complete)) => {
                complete.all_hidden_states = all_hidden_states(
                    &self.hidden_states,
                    first_hidden_position(
                        self.state.prompt_tokens,
                        self.state.completion_tokens,
                        self.hidden_states.len(),
                    ),
                );
            }
            None => {}
        }
        response
    }
}

impl finish::Parts for SglangGenerateStream {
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

/// A vLLM-proto response of an SGLang stream as the SGLang proto the
/// `SglangScheduler` service answers with, under `request_id` (the vLLM proto
/// carries none) and the stream's `reasoning_tokens` (which it has no slot
/// for). The two share the chunk and completion fields this wire fills; the
/// hidden states, which the intermediate has no slot for either, are the
/// stream's own (the method above); what the wire does not carry (speculative
/// counters) stays at the proto defaults, as it does on the Python servicer.
pub fn to_sglang_response(
    request_id: &str,
    response: vllm::GenerateResponse,
    reasoning_tokens: u32,
) -> sglang_proto::GenerateResponse {
    use sglang_proto::generate_response::Response as SgResponse;
    use vllm::generate_response::Response;
    let top = |top: Vec<vllm::TopLogProbs>| -> Vec<sglang_proto::TopLogProbs> {
        top.into_iter()
            .map(|top| sglang_proto::TopLogProbs {
                values: top.values,
                token_ids: top.token_ids,
            })
            .collect()
    };
    let logprobs = |logprobs: Option<vllm::OutputLogProbs>| {
        logprobs.map(|lp| sglang_proto::OutputLogProbs {
            token_logprobs: lp.token_logprobs,
            token_ids: lp.token_ids,
            top_logprobs: top(lp.top_logprobs),
            token_ids_logprobs: Vec::new(),
        })
    };
    let input_logprobs = |logprobs: Option<vllm::InputLogProbs>| {
        logprobs.map(|lp| sglang_proto::InputLogProbs {
            token_logprobs: lp
                .token_logprobs
                .into_iter()
                .map(|entry| sglang_proto::InputTokenLogProb { value: entry.value })
                .collect(),
            token_ids: lp.token_ids,
            top_logprobs: top(lp.top_logprobs),
        })
    };
    let mapped = response.response.map(|inner| match inner {
        Response::Chunk(chunk) => SgResponse::Chunk(sglang_proto::GenerateStreamChunk {
            token_ids: chunk.token_ids,
            prompt_tokens: chunk.prompt_tokens,
            completion_tokens: chunk.completion_tokens,
            cached_tokens: chunk.cached_tokens,
            reasoning_tokens,
            output_logprobs: logprobs(chunk.output_logprobs),
            input_logprobs: input_logprobs(chunk.input_logprobs),
            index: chunk.index,
            ..Default::default()
        }),
        Response::Complete(complete) => {
            use sglang_proto::generate_complete::MatchedStop as SgMatchedStop;
            use vllm::generate_complete::MatchedStop;
            SgResponse::Complete(sglang_proto::GenerateComplete {
                output_ids: complete.output_ids,
                finish_reason: complete.finish_reason,
                prompt_tokens: complete.prompt_tokens,
                completion_tokens: complete.completion_tokens,
                cached_tokens: complete.cached_tokens,
                reasoning_tokens,
                output_logprobs: logprobs(complete.output_logprobs),
                input_logprobs: input_logprobs(complete.input_logprobs),
                matched_stop: complete.matched_stop.map(|matched| match matched {
                    MatchedStop::MatchedTokenId(id) => SgMatchedStop::MatchedTokenId(id),
                    MatchedStop::MatchedStopStr(text) => SgMatchedStop::MatchedStopStr(text),
                }),
                index: complete.index,
                ..Default::default()
            })
        }
    });
    sglang_proto::GenerateResponse {
        request_id: request_id.to_string(),
        response: mapped,
        ..Default::default()
    }
}

/// The layer `GenerateComplete.all_hidden_states` names: the model's final
/// hidden layer, the only one SGLang returns.
const FINAL_HIDDEN_LAYER: i32 = -1;

/// `GenerateStreamChunk.hidden_states`: the rows a tick added, flattened (the
/// client splits them by the hidden size).
fn flat_hidden_states(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

/// The absolute position of the first row a request carries, from the
/// scheduler's own counters: the last row is always the last fed-back token
/// (position `prompt + generated - 2`), whatever prefix the radix cache
/// served without rows, so the first is that position less the rows after
/// it.
fn first_hidden_position(prompt_tokens: u32, completion_tokens: u32, rows: usize) -> i32 {
    let first = i64::from(prompt_tokens) + i64::from(completion_tokens) - 1 - rows as i64;
    i32::try_from(first.max(0)).unwrap_or(i32::MAX)
}

/// `GenerateComplete.all_hidden_states`: one entry per position a forward
/// ran on (the prompt positions the prefill computed, as the engine returns
/// them, then each generated token fed back for the next; the last sampled
/// token has no row), the final hidden layer, the positions absolute from
/// `first_position` ([`first_hidden_position`]).
fn all_hidden_states(rows: &[Vec<f32>], first_position: i32) -> Vec<sglang_proto::HiddenStates> {
    rows.iter()
        .enumerate()
        .map(|(position, values)| sglang_proto::HiddenStates {
            values: values.clone(),
            layer: FINAL_HIDDEN_LAYER,
            position: first_position.saturating_add(i32::try_from(position).unwrap_or(i32::MAX)),
        })
        .collect()
}

impl MappedGenerateStream for SglangGenerateStream {
    type Output = SglangOutput;
    type Inner = SglangStream;

    fn inner(&mut self) -> &mut Self::Inner {
        &mut self.inner
    }

    fn pending(&mut self) -> &mut Option<vllm::GenerateResponse> {
        &mut self.pending
    }

    fn map_output(
        &mut self,
        mut output: SglangOutput,
    ) -> Result<vllm::GenerateResponse, tonic::Status> {
        self.native_terminal_received |= output.finish_reason.is_some();
        if let Some(error) = &output.selected_logprobs_error {
            return Err(tonic::Status::internal(error.clone()));
        }
        self.reasoning_tokens = output.reasoning_tokens;
        // The plugin sends the rows the tick added (the prompt positions the
        // prefill computed, then a decode step's rows): the chunk carries
        // them, the completion the whole list.
        self.hidden_states_sent = self.hidden_states.len();
        self.hidden_states
            .extend(std::mem::take(&mut output.output_hidden_states));
        // Selected candidate rows have no slot in the vLLM-proto intermediate:
        // this tick's as the delta, every tick's for the completion.
        self.selected_logprobs_delta = output
            .output_token_ids_logprobs_val
            .iter()
            .zip(&output.output_token_ids_logprobs_idx)
            .map(|(values, token_ids)| sglang_proto::TopLogProbs {
                values: values.iter().map(|&value| value as f32).collect(),
                token_ids: token_ids.clone(),
            })
            .collect();
        self.selected_logprobs
            .extend(self.selected_logprobs_delta.iter().cloned());

        // SGLang has no separate error finish: a request it could not serve
        // (rejected by the plugin's validation, refused at admission, dropped
        // from a full queue) ends as `abort` with the reason and an HTTP-style
        // status (400 when the request is at fault). The frontend never asked
        // for it (its own aborts drop the stream first), so it is an error to
        // the caller, not an empty success, with the status mapped by the one
        // table the engine's front ends share (`engine_abort_status`). The
        // one abort the scheduler itself attributes to the request's grammar
        // (the plugin's `err_type` stamp on the scheduler's own grammar
        // failure, see `GRAMMAR_REJECTED_ERR_TYPE`) is the constraint failing
        // the request: the constraint-failure status every wire ends such a
        // request with, which a router answers for the constraint and never
        // replays. Every other abort, a status-less one included (the
        // scheduler aborts every running request the same bare way on an
        // abort-all), keeps the table's status: the wire does not say more.
        if output.finish_reason.as_deref() == Some("abort") {
            let message = format!(
                "the scheduler aborted the request: {}",
                output
                    .finish_message
                    .as_deref()
                    .unwrap_or("no reason reported")
            );
            if output.finish_err_type.as_deref() == Some(GRAMMAR_REJECTED_ERR_TYPE) {
                return Err(constraint_failed_status(message));
            }
            return Err(engine_abort_status(output.finish_status, message));
        }
        let finish = output.finish_reason.clone().map(|reason| {
            (
                normalize_finish_reason(&reason).to_string(),
                output.matched_stop.clone().map(matched_stop_of),
            )
        });
        // The columns every slim wire shares, mapped once for all of them.
        Ok(map_slim_output(
            &mut self.state,
            self.index,
            output,
            finish,
            &mut self.pending,
            &mut self.input_logprobs_emitted,
        ))
    }
}

impl Stream for SglangGenerateStream {
    type Item = Result<vllm::GenerateResponse, tonic::Status>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        poll_mapped(self.get_mut(), cx)
    }
}

/// Split an `n > 1` SGLang proto request into `n` single-sample sub-requests
/// (the plugin refuses `n != 1`: the frontend owns the fan-out). The SGLang
/// proto carries no seed, so the samples are independent by construction.
/// The `{rid}-{i}` suffix is the shared fan-out convention; note the scheduler
/// aborts by rid *prefix*, so aborting one sub also aborts the subs whose
/// index extends it (`r-1` covers `r-10..`). The gateway only ever drops a
/// whole fan-out, so that over-match is harmless today.
pub(crate) fn fan_out_sglang_requests(
    req: sglang_proto::GenerateRequest,
) -> impl ExactSizeIterator<Item = sglang_proto::GenerateRequest> {
    let n = req.sampling_params.as_ref().map_or(1, |sp| sp.n.max(1));
    fan_out_n(req, n, |sub, i| {
        sub.request_id = format!("{}-{i}", sub.request_id);
        if let Some(sp) = sub.sampling_params.as_mut() {
            sp.n = 1;
        }
    })
}

/// What the translation of a request reads of its connection: the facts of
/// the handshakes and what the servicer that launched the engine noted.
pub(crate) struct SglangConnection<'a> {
    /// The bound the prompt admission applies ([`admit_prompt`]): the context
    /// window the scheduler reported at the handshake, where an empty prompt,
    /// or one that fills the window, is refused before it reaches the
    /// scheduler; `0` bounds no prompt from above (a scheduler that reported
    /// no window, or one that cuts a long prompt down itself).
    pub(crate) max_model_len: u64,
    /// How many scheduler ranks are connected.
    pub(crate) ranks: usize,
    /// How a request is placed among them ([`RankPlacement`]): by its
    /// data-parallel pin, as the engine's own frontend places it
    /// ([`routed_dp_rank`]), or, on the prefill side of a disaggregated pair,
    /// by its room's residue ([`room_residue_rank`]).
    pub(crate) placement: RankPlacement,
    /// The connection's note of a pin's yield to the room, logged at WARN
    /// once and at DEBUG after.
    pub(crate) yields: &'a PinYieldNote,
    /// What the ranks declared of a batch that goes on as one item an image
    /// ([`PerImageItems`]).
    pub(crate) per_image: PerImageItems,
}

/// The `server_args` entry that names the cache partition fields that
/// `translate_request_sglang` gives to the scheduler. The gateway reads it as
/// a worker label.
pub fn cache_partition_fields_arg() -> (String, prost_types::Value) {
    let fields = ZmqDialect::Sglang
        .cache_partition_fields()
        .unwrap_or_default();
    (
        "cache_partition_fields".to_string(),
        prost_types::Value {
            kind: Some(prost_types::value::Kind::StringValue(fields.to_string())),
        },
    )
}

/// Translate an SGLang proto `GenerateRequest` into the scheduler's
/// `TokenizedGenerateReqInput`, as its `connection` takes it. ZMQ mode
/// requires pre-tokenized input (SMG tokenizes upstream). The slim output
/// carries sampled and prompt logprobs with their ranked and selected
/// candidates, and the hidden states a request asks for. Multimodal inputs
/// become the scheduler's processor output ([`translate_sglang_multimodal`]),
/// and a disaggregated request's bootstrap fields ride the scheduler's own
/// slots, as the Python servicer forwards them.
pub(crate) fn translate_request_sglang(
    req: sglang_proto::GenerateRequest,
    connection: &SglangConnection<'_>,
) -> Result<TokenizedGenerateReqInput, String> {
    let &SglangConnection {
        max_model_len,
        ranks,
        placement,
        yields,
        per_image,
    } = connection;
    let tokenized = req
        .tokenized
        .ok_or_else(|| "ZMQ mode requires pre-tokenized input; no input provided".to_string())?;
    let input_ids = tokenized.input_ids;
    // The scheduler's own bound on the prompt applies only after admission
    // (an abort with its reason; a cut down to the bound for a scheduler
    // started with `--allow-auto-truncate`, whose servicer then passes no
    // window here) and nothing of its own refuses an empty prompt. An unset
    // `max_new_tokens` stays unset: the scheduler caps it at the remaining
    // context itself.
    admit_prompt(input_ids.len(), max_model_len)?;
    // Media by reference (the encoders' input on a language-side worker)
    // leaves the processor-output slot empty and forwards the prompt text:
    // the scheduler's receiver rebuilds the prompt from it once the
    // embeddings arrive, as behind the engine's own frontend, which sends the
    // text it rendered. Preprocessed tensors take the processor-output path.
    let (mm_inputs, input_text) = match req.mm_inputs {
        Some(mm) if names_encode_refs(&mm) => {
            if !req.extra_mm_inputs.is_empty() {
                return Err("SGLang media references cannot carry extra tensor batches".into());
            }
            (
                None,
                (!tokenized.original_text.is_empty()).then_some(tokenized.original_text),
            )
        }
        Some(mm) => (
            Some(translate_sglang_multimodal(
                *mm,
                req.extra_mm_inputs,
                input_ids.len(),
                per_image,
            )?),
            None,
        ),
        None if !req.extra_mm_inputs.is_empty() => {
            return Err("SGLang extra_mm_inputs requires mm_inputs".into())
        }
        None => (None, None),
    };
    // The prefill/decode rendezvous (the prefill side's bootstrap server and
    // the room both sides meet in), forwarded as the Python servicer forwards
    // it: an empty host and a zero port are unset, the room is kept as given
    // (0 is a room: the fake-transfer probe's) whenever the message is
    // present, and an absent message leaves the scheduler's defaults.
    let (bootstrap_host, bootstrap_port, bootstrap_room) = match req.disaggregated_params {
        Some(params) => (
            (!params.bootstrap_host.is_empty()).then_some(params.bootstrap_host),
            (params.bootstrap_port != 0).then_some(params.bootstrap_port),
            Some(i64::from(params.bootstrap_room)),
        ),
        None => (None, None, None),
    };
    let (routed_dp_rank, disagg_prefill_dp_rank) = match (placement, bootstrap_room) {
        (RankPlacement::RoomResidue, Some(room)) => (
            room_residue_rank(room, req.data_parallel_rank, ranks, &req.request_id, yields),
            None,
        ),
        (RankPlacement::ReplicaRoomResidue, Some(room)) => {
            let rank =
                room_residue_rank(room, req.data_parallel_rank, ranks, &req.request_id, yields);
            (rank, rank)
        }
        _ => (routed_dp_rank(req.data_parallel_rank, ranks)?, None),
    };
    let sglang_proto::CachePartition {
        cache_salt,
        extra_key,
    } = req
        .cache_partition
        .map(|partition| *partition)
        .unwrap_or_default();
    Ok(TokenizedGenerateReqInput {
        rid: req.request_id,
        input_text,
        input_ids,
        mm_inputs,
        sampling_params: req
            .sampling_params
            .map(translate_sampling_sglang)
            .unwrap_or_default(),
        return_logprob: req.return_logprob,
        logprob_start_len: req.logprob_start_len,
        top_logprobs_num: u32::try_from(req.top_logprobs_num).unwrap_or(0),
        token_ids_logprob: (!req.token_ids_logprob.is_empty()).then_some(req.token_ids_logprob),
        stream: req.stream,
        // Full capture, the one mode the contract's bool can ask for; the
        // servicer keeps the scheduler's launch-time cap ahead of this.
        return_hidden_states: req.return_hidden_states,
        // Forwarded as the Python servicer forwards them: the scheduler
        // resolves the adapter id and runs the processor it was started with.
        lora_id: (!req.lora_id.is_empty()).then_some(req.lora_id),
        custom_logit_processor: (!req.custom_logit_processor.is_empty())
            .then_some(req.custom_logit_processor),
        bootstrap_host,
        bootstrap_port,
        bootstrap_room,
        routed_dp_rank,
        disagg_prefill_dp_rank,
        require_reasoning: req.require_reasoning,
        // An empty string is unset. SGLang's tokenizer manager applies that
        // rule, and a request on this wire does not pass through it.
        extra_key: extra_key.filter(|value| !value.is_empty()),
        cache_salt: cache_salt.filter(|value| !value.is_empty()),
        ..TokenizedGenerateReqInput::default()
    })
}

/// Whether a payload names media references for the encoders of an
/// encode/prefill-disaggregated deployment: references of any modality
/// without preprocessed tensors (the encoders' input on a language-side
/// worker, see [`crate::sglang_encode`]). A payload carrying tensors takes the
/// processor-output path whatever references ride beside them (the engine's
/// frontend processes such a request locally); one naming nothing is not a
/// dispatch. Nor is a payload whose model tensors lay its images out one by
/// one ([`PerImageItems::claims`]): they describe pixels, and without them
/// the payload takes the tensor path, which refuses it, as the Python
/// servicer does. A borrowing test: the translation's guard, free of copies.
pub(crate) fn names_encode_refs(mm: &sglang_proto::MultimodalInputs) -> bool {
    mm.pixel_values.is_none()
        && !PerImageItems::claims(mm)
        && !(mm.image_urls.is_empty() && mm.video_urls.is_empty() && mm.audio_urls.is_empty())
}

/// The media references a payload names for the encoders, by modality, each
/// list in prompt order ([`names_encode_refs`] says whether there are any):
/// the dispatch's own copy, taken once per choice. Whether the encoders take
/// every modality named is the dispatch's question: it knows the transport.
pub(crate) fn encode_media_refs(mm: &sglang_proto::MultimodalInputs) -> Option<EncodeMediaRefs> {
    names_encode_refs(mm).then(|| EncodeMediaRefs {
        image_urls: mm.image_urls.clone(),
        video_urls: mm.video_urls.clone(),
        audio_urls: mm.audio_urls.clone(),
    })
}

/// Translate a single image or video batch to the scheduler's native
/// processor output. Preserve patch offsets, modality and model tensors;
/// the scheduler derives its hashes, padded prompt and position tensors.
/// Media references must have been resolved by a configured native processor
/// or dispatched to an encoder before reaching this tensor-only boundary.
pub(crate) fn translate_sglang_multimodal(
    mm: sglang_proto::MultimodalInputs,
    extras: Vec<sglang_proto::MultimodalInputs>,
    prompt_len: usize,
    per_image: PerImageItems,
) -> Result<SglangWireMmInputs, String> {
    let mut output = translate_sglang_batch(mm, prompt_len, per_image)?;
    for batch in extras {
        let translated = translate_sglang_batch(batch, prompt_len, per_image)?;
        if output
            .mm_items
            .iter()
            .any(|item| item.modality == translated.mm_items[0].modality)
        {
            return Err("SGLang requires one batch per modality".into());
        }
        if translated.video_token_id.is_some() {
            output.video_token_id = translated.video_token_id;
        } else {
            output.im_token_id = translated.im_token_id;
        }
        output.mm_items.extend(translated.mm_items);
    }
    Ok(output)
}

/// Translate one modality with its own tensor storage and absolute prompt offsets.
/// The batch goes on as one item, or, where its model's scheduler reads one
/// item an image, as those items ([`PerImageItems::cut`]).
fn translate_sglang_batch(
    mm: sglang_proto::MultimodalInputs,
    prompt_len: usize,
    per_image: PerImageItems,
) -> Result<SglangWireMmInputs, String> {
    let modality = if mm.modalities.iter().all(|name| name == "image") {
        // Empty metadata and repeated image labels are accepted by the
        // existing image contract.
        SglangWireModality::Image
    } else if mm.modalities.iter().all(|name| name == "video") {
        SglangWireModality::Video
    } else {
        return Err(format!(
            "unsupported SGLang tensor modalities {:?}",
            mm.modalities
        ));
    };
    if modality == SglangWireModality::Video && mm.im_token_id.is_none() {
        return Err("SGLang video tensors require a placeholder token id".into());
    }
    if mm.pixel_values.is_none()
        && (!mm.image_urls.is_empty() || !mm.video_urls.is_empty() || !mm.audio_urls.is_empty())
    {
        return Err(
            "multimodal payload carries media references but no preprocessed tensors".into(),
        );
    }
    let feature = match mm.pixel_values {
        Some(pixels) => Some(wire_tensor_sglang("pixel_values", pixels)?),
        None if mm.feature_hash.is_some()
            && mm.image_urls.is_empty()
            && mm.video_urls.is_empty()
            && mm.audio_urls.is_empty() =>
        {
            None
        }
        None => {
            return Err("multimodal payload carries no pixel_values or validated identity".into())
        }
    };
    let mut model_specific_data = BTreeMap::new();
    for (key, tensor) in mm.model_specific_tensors {
        let tensor = wire_tensor_sglang(&key, tensor)?;
        model_specific_data.insert(key, tensor);
    }
    let mut offsets = Vec::with_capacity(mm.mm_placeholders.len());
    for range in &mm.mm_placeholders {
        let (start, length) = (u64::from(range.offset), u64::from(range.length));
        if length == 0 {
            return Err(format!(
                "multimodal placeholder at offset {start} has zero length"
            ));
        }
        let end = start + length - 1;
        if end >= prompt_len as u64 {
            return Err(format!(
                "multimodal placeholder {start}..={end} lies outside the prompt of {prompt_len} \
                 tokens"
            ));
        }
        offsets.push((start, end));
    }
    let offsets = if offsets.is_empty() {
        // The Python servicer's warning, word for word in substance.
        warn!(
            "multimodal payload carries no mm_placeholders: the prompt's placeholder expansion \
             may have missed the image token; check that the placeholder token id matches the \
             tokenized image token"
        );
        None
    } else {
        Some(offsets)
    };
    let item = SglangWireMmItem {
        modality,
        hash: mm.feature_hash,
        offsets,
        feature,
        model_specific_data,
    };
    Ok(SglangWireMmInputs {
        mm_items: match per_image.cut(&item, mm.im_token_id)? {
            Some(items) => items,
            None => vec![item],
        },
        im_token_id: mm.im_token_id,
        video_token_id: (modality == SglangWireModality::Video)
            .then_some(mm.im_token_id)
            .flatten(),
    })
}

/// A proto tensor as the wire carries it: the bytes are viewed, not copied;
/// the dtype name and the length are checked as the Python servicer's reader
/// checks them.
fn wire_tensor_sglang(
    name: &str,
    tensor: sglang_proto::TensorData,
) -> Result<SglangWireTensor, String> {
    SglangWireTensor::new(
        tensor.dtype,
        tensor.shape.into_iter().map(u64::from).collect(),
        tensor.data,
    )
    .map_err(|error| format!("multimodal tensor {name:?}: {error}"))
}

/// How a request is placed among the scheduler ranks: by its data-parallel
/// pin, as the engine's own frontend places one (an aggregated engine, and
/// the decode side of a disaggregated pair, whose own placement is free), or
/// by the residue of its rendezvous room, as the prefill side of a
/// disaggregated pair requires: SGLang's prefill side follows the room by
/// default (`load_balance_method` `auto` resolves to `follow_bootstrap_room`
/// there), its KV sender fails a request that runs on another rank than
/// `bootstrap_room % dp_size`, and the decode side looks for the KV on that
/// rank. Among plain data-parallel replicas the request names that rank as
/// well (`disagg_prefill_dp_rank`): each replica is attention-DP rank 0, so
/// the sender fails an unnamed request on every replica but the first. Under
/// attention DP the request stays unnamed: a named one skips the sender's
/// registration of its rank, which a decode side that asks for it waits for.
/// The servicer that launched the engine says which
/// (`ZmqEngineClient::note_engine_places_by_rendezvous_room`,
/// `ZmqEngineClient::note_engine_ranks_are_replicas`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RankPlacement {
    Pin,
    RoomResidue,
    ReplicaRoomResidue,
}

/// The scheduler rank a disaggregated request goes to on a prefill side that
/// follows the room: `bootstrap_room % ranks`, Python's `%` as the engine
/// computes it (a negative room folds the same way); a pin that names
/// another rank yields and is logged on `yields` (at WARN once per
/// connection, at DEBUG after), never refused, since placing by the pin
/// would fail the request at the engine's KV sender. A single rank takes
/// everything.
pub(crate) fn room_residue_rank(
    room: i64,
    pin: Option<i32>,
    ranks: usize,
    request_id: &str,
    yields: &PinYieldNote,
) -> Option<u32> {
    let Ok(ranks) = u32::try_from(ranks) else {
        return None;
    };
    if ranks <= 1 {
        return None;
    }
    let rank = u32::try_from(room.rem_euclid(i64::from(ranks))).unwrap_or(0);
    if let Some(pin) = pin {
        if u32::try_from(pin).ok() != Some(rank) {
            yields.log(request_id, pin, room, ranks);
        }
    }
    Some(rank)
}

/// The scheduler rank a request's data-parallel pin routes it to, by the
/// rule of SGLang's own frontend (`TokenizerManager`, where the API's pin
/// becomes the request's `routed_dp_rank`): no pin leaves the placement to
/// the dispatcher (here the connector's least-loaded selection); on an
/// engine of one rank any non-negative pin is ignored, as the frontend logs
/// and ignores it; a pin among several ranks must name one of them, else it
/// is refused with the frontend's 400 wording. Each scheduler rank dials the connector with its
/// rank as its engine index, so the rank is the engine the request goes to.
fn routed_dp_rank(pin: Option<i32>, ranks: usize) -> Result<Option<u32>, String> {
    let Some(pin) = pin else {
        return Ok(None);
    };
    let out_of_range = || format!("routed_dp_rank={pin} out of range [0, {ranks})");
    let rank = u32::try_from(pin).map_err(|_| out_of_range())?;
    if ranks <= 1 {
        return Ok(None);
    }
    if usize::try_from(rank).is_ok_and(|rank| rank < ranks) {
        Ok(Some(rank))
    } else {
        Err(out_of_range())
    }
}

/// Translate an SGLang proto `EmbedRequest` into the scheduler's
/// `TokenizedEmbeddingReqInput`, as the Python servicer does: the tokenized
/// prompt with `max_new_tokens = 0` (the scheduler pools, nothing samples),
/// token type ids for cross-encoder inputs. A multimodal payload is refused
/// (the Python servicer drops it without a word, which no embedding model it
/// serves depends on).
pub(crate) fn translate_embed_request_sglang(
    req: sglang_proto::EmbedRequest,
) -> Result<TokenizedEmbeddingReqInput, String> {
    if req.request_id.is_empty() {
        return Err("request_id is required".to_string());
    }
    let Some(tokenized) = req.tokenized else {
        return Err("EmbedRequest requires tokenized input".to_string());
    };
    if tokenized.input_ids.is_empty() {
        return Err("the prompt cannot be empty".to_string());
    }
    if req.mm_inputs.is_some() {
        return Err(
            "multimodal inputs on an embedding request are not served over the SGLang ZMQ \
             backend"
                .to_string(),
        );
    }
    let mut sampling_params = req
        .sampling_params
        .map(translate_sampling_sglang)
        .unwrap_or_default();
    sampling_params.max_new_tokens = Some(0);
    Ok(TokenizedEmbeddingReqInput {
        rid: req.request_id,
        input_text: (!tokenized.original_text.is_empty()).then_some(tokenized.original_text),
        input_ids: tokenized.input_ids,
        sampling_params,
        token_type_ids: req.token_type_ids,
        dimensions: None,
    })
}

/// A `StartProfile` request for the scheduler, as the Python servicer builds
/// its `ProfileReq`; `None`s keep the scheduler side's defaults (its
/// `SGLANG_PROFILE_*` environment).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SglangProfileStart {
    pub output_dir: Option<String>,
    pub start_step: Option<i64>,
    pub num_steps: Option<i64>,
    pub activities: Vec<String>,
    pub with_stack: Option<bool>,
    pub record_shapes: Option<bool>,
    pub profile_by_stage: bool,
    pub profile_id: String,
}

impl SglangProfileStart {
    /// The call's one argument: a map of the set options.
    pub(crate) fn into_opaque(self) -> OpaqueValue {
        let mut entries: Vec<(OpaqueValue, OpaqueValue)> = Vec::new();
        let mut put = |key: &str, value: OpaqueValue| {
            entries.push((OpaqueValue::from(key), value));
        };
        if let Some(dir) = self.output_dir {
            put("output_dir", OpaqueValue::from(dir));
        }
        if let Some(step) = self.start_step {
            put("start_step", OpaqueValue::from(step));
        }
        if let Some(steps) = self.num_steps {
            put("num_steps", OpaqueValue::from(steps));
        }
        if !self.activities.is_empty() {
            put(
                "activities",
                OpaqueValue::Array(self.activities.into_iter().map(OpaqueValue::from).collect()),
            );
        }
        if let Some(with_stack) = self.with_stack {
            put("with_stack", OpaqueValue::Boolean(with_stack));
        }
        if let Some(record_shapes) = self.record_shapes {
            put("record_shapes", OpaqueValue::Boolean(record_shapes));
        }
        put(
            "profile_by_stage",
            OpaqueValue::Boolean(self.profile_by_stage),
        );
        put("profile_id", OpaqueValue::from(self.profile_id));
        OpaqueValue::Map(entries)
    }
}

/// A control reply's `success` and `message` (the plugin's
/// `ControlReplySlim` as a utility outcome).
pub(crate) fn control_outcome(value: &OpaqueValue) -> (bool, String) {
    let mut success = false;
    let mut message = String::new();
    for (key, value) in value.as_map().into_iter().flatten() {
        match key.as_str() {
            Some("success") => success = value.as_bool().unwrap_or(false),
            Some("message") => message = value.as_str().unwrap_or_default().to_string(),
            _ => {}
        }
    }
    (success, message)
}

/// Per-rank control replies as one answer, as the Python servicer aggregates
/// its communicator results: every rank must succeed, failures report their
/// messages joined.
pub(crate) fn aggregate_control(results: &[(bool, String)], ok_message: &str) -> (bool, String) {
    if results.is_empty() {
        return (false, "No response from scheduler".to_string());
    }
    let failures: Vec<&str> = results
        .iter()
        .filter(|(success, _)| !success)
        .map(|(_, message)| {
            if message.is_empty() {
                "failed"
            } else {
                message.as_str()
            }
        })
        .collect();
    if failures.is_empty() {
        (true, ok_message.to_string())
    } else {
        (false, failures.join(" | "))
    }
}

/// A proto `Struct` (SGLang's `custom_params`) as the msgpack value the
/// scheduler's `SamplingParams.custom_params` dict decodes from.
fn opaque_fields(value: prost_types::Struct) -> Vec<(OpaqueValue, OpaqueValue)> {
    value
        .fields
        .into_iter()
        .map(|(key, value)| (OpaqueValue::from(key), value_to_opaque(value)))
        .collect()
}

fn value_to_opaque(value: prost_types::Value) -> OpaqueValue {
    use prost_types::value::Kind;
    match value.kind {
        None | Some(Kind::NullValue(_)) => OpaqueValue::Nil,
        Some(Kind::NumberValue(number)) => OpaqueValue::F64(number),
        Some(Kind::StringValue(text)) => OpaqueValue::from(text),
        Some(Kind::BoolValue(flag)) => OpaqueValue::Boolean(flag),
        Some(Kind::StructValue(fields)) => OpaqueValue::Map(opaque_fields(fields)),
        Some(Kind::ListValue(list)) => {
            OpaqueValue::Array(list.values.into_iter().map(value_to_opaque).collect())
        }
    }
}

/// Map the proto sampling params onto SGLang's own struct, in its API-input
/// form: the plugin runs the scheduler's `normalize()`/`verify()` on receipt.
/// String `stop` sequences ride along: the headless scheduler keeps its
/// tokenizer and matches them itself (the gateway's own lane strips them
/// upstream and sends none).
pub(crate) fn translate_sampling_sglang(sp: sglang_proto::SamplingParams) -> SglangSamplingParams {
    use sglang_proto::sampling_params::Constraint;

    let mut custom_params = sp.custom_params.map(opaque_fields);
    if let Some(budget) = sp.thinking_token_budget {
        // A Struct number is a double; SGLang only acts on a Python int here.
        let fields = custom_params.get_or_insert_with(Vec::new);
        let key = OpaqueValue::from("thinking_budget");
        fields.retain(|(k, _)| k != &key);
        fields.push((key, OpaqueValue::from(budget)));
    }
    let mut params = SglangSamplingParams {
        max_new_tokens: sp.max_new_tokens,
        stop: (!sp.stop.is_empty()).then_some(sp.stop),
        stop_token_ids: (!sp.stop_token_ids.is_empty()).then_some(sp.stop_token_ids),
        temperature: f64::from(sp.temperature),
        // proto3 cannot tell an unset scalar from its zero, and the zeros of
        // these three are never meant: top_p 0.0 keeps the top token only,
        // top_k 0 is an empty candidate set, and a repetition factor of 0.0
        // sends a repeated token's positive logit to infinity (the
        // scheduler's `verify()` refuses all three). An unset one means the
        // neutral value: the whole distribution, every token, no penalty.
        top_p: if sp.top_p == 0.0 {
            1.0
        } else {
            f64::from(sp.top_p)
        },
        top_k: if sp.top_k == 0 { -1 } else { sp.top_k },
        min_p: f64::from(sp.min_p),
        frequency_penalty: f64::from(sp.frequency_penalty),
        presence_penalty: f64::from(sp.presence_penalty),
        repetition_penalty: if sp.repetition_penalty == 0.0 {
            1.0
        } else {
            f64::from(sp.repetition_penalty)
        },
        min_new_tokens: sp.min_new_tokens,
        n: sp.n.max(1),
        ignore_eos: sp.ignore_eos,
        skip_special_tokens: sp.skip_special_tokens,
        spaces_between_special_tokens: sp.spaces_between_special_tokens,
        no_stop_trim: sp.no_stop_trim,
        stream_interval: sp.stream_interval.and_then(|v| u32::try_from(v).ok()),
        logit_bias: (!sp.logit_bias.is_empty()).then(|| {
            sp.logit_bias
                .into_iter()
                .map(|(token, bias)| (token, f64::from(bias)))
                .collect()
        }),
        custom_params: custom_params.map(OpaqueValue::Map),
        ..SglangSamplingParams::default()
    };
    match sp.constraint {
        Some(Constraint::JsonSchema(schema)) => params.json_schema = Some(schema),
        Some(Constraint::Regex(regex)) => params.regex = Some(regex),
        Some(Constraint::EbnfGrammar(grammar)) => params.ebnf = Some(grammar),
        Some(Constraint::StructuralTag(tag)) => params.structural_tag = Some(tag),
        None => {}
    }
    params
}

/// The request's constraint as the shared refusal reads it
/// ([`crate::structured_outputs::refuse_unenforceable_constraint`]): the
/// proto `constraint` one-of by kind, with its text.
pub(crate) fn constraint_ref(sp: &sglang_proto::SamplingParams) -> Option<ConstraintRef<'_>> {
    use sglang_proto::sampling_params::Constraint;
    Some(match sp.constraint.as_ref()? {
        Constraint::JsonSchema(schema) => ConstraintRef::JsonSchema(schema),
        Constraint::Regex(regex) => ConstraintRef::Regex(regex),
        Constraint::EbnfGrammar(grammar) => ConstraintRef::Ebnf(grammar),
        Constraint::StructuralTag(tag) => ConstraintRef::StructuralTag(tag),
    })
}

/// A structural tag that is a JSON answer's schema alone, swapped for that
/// schema where the engine's backend is not the one the tag is spelled for
/// ([`crate::structured_outputs::answer_schema_in_place_of_tag`]); every
/// other constraint stays as it came.
pub(crate) fn send_answer_tag_as_schema(
    sp: &mut sglang_proto::SamplingParams,
    support: StructuredOutputsSupport,
) {
    let schema =
        crate::structured_outputs::answer_schema_in_place_of_tag(constraint_ref(sp), support);
    if let Some(schema) = schema {
        sp.constraint = Some(sglang_proto::sampling_params::Constraint::JsonSchema(
            schema,
        ));
    }
}

/// The `err_type` the plugin stamps on the scheduler's abort of a request
/// whose grammar rejected a sampled token (`req.grammar.accept_token` raised
/// in the scheduler's own grammar paths; the scheduler leaves that finish a
/// bare `FINISH_ABORT()` that nothing on the wire tells from an abort-all).
/// One name on both sides of the wire: the plugin's `GRAMMAR_REJECTED_ERR_TYPE`
/// (`smg_grpc_servicer.sglang`) stamps it, this wire reads it.
pub(crate) const GRAMMAR_REJECTED_ERR_TYPE: &str = "GrammarRejectedToken";

/// Normalize a slim record's finish reason into the canonical set the
/// gateway's response layer exact-matches (`stop`, `length`, `abort`).
pub(crate) fn normalize_finish_reason(reason: &str) -> &'static str {
    match reason {
        "stop" => "stop",
        "length" => "length",
        "abort" => "abort",
        other => {
            warn!(
                finish_reason = other,
                "unknown finish_reason on the slim wire; defaulting to \"stop\""
            );
            "stop"
        }
    }
}

#[cfg(test)]
mod tests {

    use engine_zmq_client::{
        codec::{decode_msgpack, encode_msgpack},
        mock_engine::default_ready_response,
        protocol::sglang::{
            output::{BatchTokenIDSlimOutput, MatchedStop},
            request::{SglangRequestType, TokenizedGenerateReqInput as WireRequest},
        },
    };
    use openai_protocol::worker::RuntimeType;

    use super::*;
    use crate::{sglang_encode::EncodeTransport, test_support::connected_pair};

    #[test]
    fn thinking_token_budget_reaches_scheduler_as_an_integer() {
        let sampling = translate_sampling_sglang(sglang_proto::SamplingParams {
            thinking_token_budget: Some(0),
            custom_params: Some(prost_types::Struct {
                fields: [(
                    "another".into(),
                    prost_types::Value {
                        kind: Some(prost_types::value::Kind::BoolValue(true)),
                    },
                )]
                .into(),
            }),
            ..Default::default()
        });
        let decoded: SglangSamplingParams =
            decode_msgpack(&encode_msgpack(&sampling).unwrap()).unwrap();
        assert_eq!(
            decoded.custom_params,
            Some(OpaqueValue::Map(vec![
                (OpaqueValue::from("another"), OpaqueValue::from(true)),
                (
                    OpaqueValue::from("thinking_budget"),
                    OpaqueValue::from(0_u32)
                ),
            ]))
        );
    }

    /// The translation under the mock scheduler's context window, one rank.
    fn translate(req: sglang_proto::GenerateRequest) -> Result<WireRequest, String> {
        translate_request_sglang(
            req,
            &SglangConnection {
                max_model_len: default_ready_response().max_model_len,
                ranks: 1,
                placement: RankPlacement::Pin,
                yields: &PinYieldNote::default(),
                per_image: PerImageItems::default(),
            },
        )
    }

    fn tensor(dtype: &str, shape: Vec<u32>, data: Vec<u8>) -> sglang_proto::TensorData {
        sglang_proto::TensorData {
            data: data.into(),
            shape,
            dtype: dtype.to_string(),
        }
    }

    /// The payload the gateway assembles for this wire: the pixel tensor,
    /// one grid tensor, the placeholder ranges and the image token.
    fn media_payload() -> sglang_proto::MultimodalInputs {
        let pixels: Vec<u8> = (0..8)
            .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
            .collect();
        let grid: Vec<u8> = [1i64, 2, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        sglang_proto::MultimodalInputs {
            modalities: vec!["image".to_string()],
            pixel_values: Some(tensor("float32", vec![2, 4], pixels)),
            model_specific_tensors: [(
                "image_grid_thw".to_string(),
                tensor("int64", vec![1, 3], grid),
            )]
            .into_iter()
            .collect(),
            im_token_id: Some(7),
            mm_placeholders: vec![sglang_proto::PlaceholderRange {
                offset: 1,
                length: 3,
            }],
            ..Default::default()
        }
    }

    /// A payload that carries `vit_grid`, the DeepSeek-V4.1 grid, is never
    /// the encoders' input. With a reference of any modality in place of its
    /// pixels it takes the tensor path, which refuses it; the reference path
    /// would drop the grid and send the request on. The Python servicer
    /// refuses the same payload.
    #[test]
    fn a_v41_grid_beside_a_reference_is_refused_not_dispatched() {
        let url = || vec!["http://example.test/a".to_string()];
        let mut marked = media_payload();
        marked.pixel_values = None;
        let grid: Vec<u8> = [1i64, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        marked
            .model_specific_tensors
            .insert("vit_grid".to_string(), tensor("int64", vec![1, 2], grid));
        let by_image = sglang_proto::MultimodalInputs {
            image_urls: url(),
            ..marked.clone()
        };
        let by_video = sglang_proto::MultimodalInputs {
            video_urls: url(),
            ..marked.clone()
        };
        let by_audio = sglang_proto::MultimodalInputs {
            audio_urls: url(),
            ..marked
        };
        for payload in [by_image, by_video, by_audio] {
            assert!(!names_encode_refs(&payload));
            assert_eq!(encode_media_refs(&payload), None);
            let error = translate(media_request(payload)).unwrap_err();
            assert!(
                error.contains("media references but no preprocessed tensors"),
                "{error:?}"
            );
        }
    }

    #[test]
    /// Preserve item metadata regardless of which modality is the primary batch.
    fn mixed_media_keeps_each_modality_tensor_offsets_and_token_id() {
        let image = media_payload();
        let mut video = media_payload();
        video.modalities = vec!["video".into()];
        video.im_token_id = Some(8);
        video.mm_placeholders[0].offset = 5;
        let grid = video
            .model_specific_tensors
            .remove("image_grid_thw")
            .unwrap();
        video
            .model_specific_tensors
            .insert("video_grid_thw".into(), grid);
        for (first, second) in [
            (image.clone(), video.clone()),
            (video.clone(), image.clone()),
        ] {
            let output =
                translate_sglang_multimodal(first, vec![second], 9, PerImageItems::default())
                    .unwrap();
            assert_eq!(output.im_token_id, Some(7));
            assert_eq!(output.video_token_id, Some(8));
            assert_eq!(output.mm_items.len(), 2);
            for item in output.mm_items {
                let (offset, key) = if item.modality == SglangWireModality::Image {
                    (1, "image_grid_thw")
                } else {
                    (5, "video_grid_thw")
                };
                assert_eq!(item.offsets, Some(vec![(offset, offset + 2)]));
                assert!(item.feature.is_some());
                assert!(item.model_specific_data.contains_key(key));
            }
        }
        assert!(translate_sglang_multimodal(
            image.clone(),
            vec![image],
            9,
            PerImageItems::default()
        )
        .unwrap_err()
        .contains("one batch per modality"));
    }

    fn media_request(mm: sglang_proto::MultimodalInputs) -> sglang_proto::GenerateRequest {
        sglang_proto::GenerateRequest {
            request_id: "mm".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 7, 7, 7, 2],
                original_text: String::new(),
            }),
            mm_inputs: Some(Box::new(mm)),
            ..Default::default()
        }
    }

    /// The gateway's preprocessed media becomes the scheduler's processor
    /// output by the Python servicer's rules: one image item, the pixel
    /// tensor as its feature (bytes viewed, not copied), the grid beside it,
    /// inclusive offsets, the image token id; the hash and pad slots are left
    /// to the scheduler.
    #[test]
    fn multimodal_inputs_become_the_schedulers_processor_output() {
        let payload = media_payload();
        let pixel_ptr = payload.pixel_values.as_ref().unwrap().data.as_ptr();
        let request = translate(media_request(payload)).unwrap();
        let media = request.mm_inputs.expect("the processor output");
        assert_eq!(media.im_token_id, Some(7));
        assert_eq!(media.mm_items.len(), 1);
        let item = &media.mm_items[0];
        assert_eq!(item.modality, SglangWireModality::Image);
        assert_eq!(item.offsets, Some(vec![(1, 3)]));
        let feature = item.feature.as_ref().unwrap();
        assert_eq!(feature.dtype, "float32");
        assert_eq!(feature.shape, vec![2, 4]);
        assert_eq!(
            feature.data.as_raw_view().expect("inline bytes").as_ptr(),
            pixel_ptr,
            "the proto bytes are viewed"
        );
        let grid = &item.model_specific_data["image_grid_thw"];
        assert_eq!(
            (grid.dtype.as_str(), grid.shape.as_slice()),
            ("int64", &[1, 3][..])
        );
        // The prompt is handed over as it came: the scheduler pads it.
        assert_eq!(request.input_ids, vec![1, 7, 7, 7, 2]);
        // No placeholders: the slot is left unset, as the Python servicer
        // leaves it (with its warning).
        let mut bare = media_payload();
        bare.mm_placeholders.clear();
        let request = translate(media_request(bare)).unwrap();
        assert_eq!(request.mm_inputs.unwrap().mm_items[0].offsets, None);
        // A text request carries none.
        let mut text = media_request(media_payload());
        text.mm_inputs = None;
        assert_eq!(translate(text).unwrap().mm_inputs, None);
    }

    #[test]
    /// Preserve video grid and inclusive offsets; reject missing padding token IDs.
    fn video_tensors_preserve_modality_grid_and_offsets() {
        let mut mm = media_payload();
        mm.modalities = vec!["video".to_string()];
        let mut missing_id = mm.clone();
        missing_id.im_token_id = None;
        assert!(
            translate_sglang_multimodal(missing_id, Vec::new(), 5, PerImageItems::default())
                .unwrap_err()
                .contains("placeholder token id")
        );
        let grid = mm.model_specific_tensors.remove("image_grid_thw").unwrap();
        mm.model_specific_tensors
            .insert("video_grid_thw".into(), grid.clone());
        let output =
            translate_sglang_multimodal(mm, Vec::new(), 5, PerImageItems::default()).unwrap();
        let item = &output.mm_items[0];
        assert_eq!(item.modality, SglangWireModality::Video);
        assert_eq!(output.video_token_id, Some(7));
        assert_eq!(item.offsets, Some(vec![(1, 3)]));
        assert_eq!(
            item.model_specific_data["video_grid_thw"]
                .data
                .as_raw_view()
                .expect("inline grid")
                .as_ref(),
            grid.data.as_ref()
        );
        assert!(!item.model_specific_data.contains_key("image_grid_thw"));
    }

    /// What the Python servicer would mis-tag or drop is refused by name:
    /// another modality, references without tensors, a dtype the wire does
    /// not carry, a wrong byte length, a placeholder outside the prompt or
    /// of zero length; and a media payload on an embedding request.
    #[test]
    fn malformed_multimodal_inputs_are_refused_before_the_scheduler() {
        let refused = |mm: sglang_proto::MultimodalInputs, needle: &str| {
            let error = translate(media_request(mm)).unwrap_err();
            assert!(error.contains(needle), "{error}");
        };
        let mut audio = media_payload();
        audio.modalities = vec!["audio".to_string()];
        refused(audio, "unsupported SGLang tensor modalities");
        // References without tensors are the encoders' input, taken before
        // this translation by `encode_media_refs`; handed to the
        // processor-output path anyway, they are refused by name.
        let mut references = media_payload();
        references.pixel_values = None;
        references.image_urls = vec!["http://example.test/a.png".to_string()];
        let error =
            translate_sglang_multimodal(references, Vec::new(), 5, PerImageItems::default())
                .unwrap_err();
        assert!(
            error.contains("media references but no preprocessed tensors"),
            "{error}"
        );
        let mut empty = media_payload();
        empty.pixel_values = None;
        refused(empty, "carries no pixel_values");
        let mut wide = media_payload();
        wide.pixel_values = Some(tensor("float64", vec![1], vec![0; 8]));
        refused(
            wide,
            "multimodal tensor \"pixel_values\": unsupported tensor dtype \"float64\"",
        );
        let mut short = media_payload();
        short.model_specific_tensors.insert(
            "image_grid_thw".to_string(),
            tensor("int64", vec![1, 3], vec![0; 8]),
        );
        refused(
            short,
            "multimodal tensor \"image_grid_thw\": TensorData byte length mismatch",
        );
        let mut outside = media_payload();
        outside.mm_placeholders = vec![sglang_proto::PlaceholderRange {
            offset: 3,
            length: 3,
        }];
        refused(
            outside,
            "placeholder 3..=5 lies outside the prompt of 5 tokens",
        );
        let mut zero = media_payload();
        zero.mm_placeholders = vec![sglang_proto::PlaceholderRange {
            offset: 1,
            length: 0,
        }];
        refused(zero, "placeholder at offset 1 has zero length");
        let embed = sglang_proto::EmbedRequest {
            request_id: "e".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2],
                original_text: String::new(),
            }),
            mm_inputs: Some(media_payload()),
            ..Default::default()
        };
        let error = translate_embed_request_sglang(embed).unwrap_err();
        assert!(error.contains("embedding request"), "{error}");
    }

    /// References without tensors are the encoders' input on a language-side
    /// worker, not the scheduler's processor output: the translation leaves
    /// the media slot empty, carries the unexpanded prompt for the
    /// scheduler's rebuild once the embeddings land, and sets none of the
    /// dispatch's slots (the dispatch does, once it ran). Tensors beside
    /// references take the processor-output path. Video and audio references
    /// are the encoders' input as well, each modality in its own list;
    /// whether the encoders' transport takes them is the dispatch's question.
    #[test]
    fn reference_only_media_is_the_encoders_input_not_the_schedulers() {
        let mut references = media_payload();
        references.pixel_values = None;
        references.image_urls = vec!["http://example.test/a.png".to_string()];
        assert_eq!(
            encode_media_refs(&references),
            Some(EncodeMediaRefs {
                image_urls: vec!["http://example.test/a.png".to_string()],
                ..Default::default()
            })
        );
        assert!(names_encode_refs(&references));
        let mut request = media_request(references.clone());
        request.tokenized.as_mut().unwrap().original_text =
            "<|vision_start|><|image_pad|><|vision_end|>What is this?".to_string();
        let translated = translate(request).unwrap();
        assert_eq!(translated.mm_inputs, None);
        assert_eq!(
            translated.input_text.as_deref(),
            Some("<|vision_start|><|image_pad|><|vision_end|>What is this?")
        );
        assert_eq!(translated.input_ids, vec![1, 7, 7, 7, 2]);
        assert_eq!(
            (
                translated.need_wait_for_mm_inputs,
                translated.num_items_assigned.clone(),
                translated.encoder_urls.clone(),
            ),
            (None, None, None)
        );
        // Without the prompt text the slot stays empty: nothing to rebuild from.
        assert_eq!(
            translate(media_request(references)).unwrap().input_text,
            None
        );
        // Tensors win: references beside them are the frontend's own record.
        let mut both = media_payload();
        both.image_urls = vec!["http://example.test/a.png".to_string()];
        assert!(!names_encode_refs(&both));
        assert_eq!(encode_media_refs(&both), None);
        let translated = translate(media_request(both)).unwrap();
        assert!(translated.mm_inputs.is_some() && translated.input_text.is_none());
        // Nothing at all is nothing to dispatch.
        let mut empty = media_payload();
        empty.pixel_values = None;
        assert!(!names_encode_refs(&empty));
        assert_eq!(encode_media_refs(&empty), None);
        // Every modality by reference, each in its own list: the encoders'
        // input too, translated as the image is; the HTTP transport takes it
        // all, the gRPC transport the images alone.
        let mut every = media_payload();
        every.pixel_values = None;
        every.image_urls = vec!["http://example.test/a.png".to_string()];
        every.video_urls = vec!["http://example.test/a.mp4".to_string()];
        every.audio_urls = vec!["http://example.test/a.wav".to_string()];
        let media = encode_media_refs(&every).expect("the encoders' input");
        assert_eq!(
            media,
            EncodeMediaRefs {
                image_urls: vec!["http://example.test/a.png".to_string()],
                video_urls: vec!["http://example.test/a.mp4".to_string()],
                audio_urls: vec!["http://example.test/a.wav".to_string()],
            }
        );
        assert!(media.names_video_or_audio() && !media.is_empty());
        assert!(EncodeTransport::Http.takes(&media) && !EncodeTransport::Grpc.takes(&media));
        let translated = translate(media_request(every)).unwrap();
        assert!(translated.mm_inputs.is_none() && translated.need_wait_for_mm_inputs.is_none());
        let mut audio = media_payload();
        audio.pixel_values = None;
        audio.audio_urls = vec!["http://example.test/a.wav".to_string()];
        let only_audio = encode_media_refs(&audio).expect("the encoders' input");
        assert!(only_audio.image_urls.is_empty() && !EncodeTransport::Grpc.takes(&only_audio));
        let mut image = media_payload();
        image.pixel_values = None;
        image.image_urls = vec!["http://example.test/a.png".to_string()];
        let only_image = encode_media_refs(&image).expect("the encoders' input");
        assert!(
            EncodeTransport::Grpc.takes(&only_image) && EncodeTransport::Http.takes(&only_image)
        );
    }

    #[test]
    fn sglang_sampling_translation_keeps_the_api_form_and_maps_the_constraint() {
        let params = translate_sampling_sglang(sglang_proto::SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: -1,
            repetition_penalty: 0.0, // proto3 default: never a real factor
            max_new_tokens: Some(16),
            stop: vec!["###".into()],
            stop_token_ids: vec![2],
            n: 0,
            constraint: Some(sglang_proto::sampling_params::Constraint::JsonSchema(
                "{}".into(),
            )),
            logit_bias: [("5".to_string(), 1.5f32)].into_iter().collect(),
            ..Default::default()
        });
        assert_eq!(params.max_new_tokens, Some(16));
        assert_eq!(
            params.stop.as_deref(),
            Some(&["###".to_string()][..]),
            "string stops reach the scheduler, which keeps its tokenizer"
        );
        assert_eq!(params.stop_token_ids, Some(vec![2]));
        assert_eq!(params.top_k, -1, "the scheduler resolves the API sentinel");
        assert_eq!(params.repetition_penalty, 1.0);
        assert_eq!(params.n, 1);
        assert_eq!(params.json_schema.as_deref(), Some("{}"));
        assert_eq!(params.logit_bias.unwrap()["5"], 1.5);
        assert!(params.stop_regex.is_none() && params.custom_params.is_none());
    }

    #[test]
    fn sglang_sampling_translation_reads_an_unset_scalar_as_its_neutral_value() {
        // proto3 serializes an unset scalar as nothing and reads it back as
        // its zero, so the wire cannot carry a zero for these three.
        let unset = translate_sampling_sglang(sglang_proto::SamplingParams::default());
        assert_eq!(unset.top_p, 1.0, "the whole distribution");
        assert_eq!(unset.top_k, -1, "every token (the API sentinel)");
        assert_eq!(unset.repetition_penalty, 1.0, "no penalty");
        assert_eq!(
            unset.temperature, 0.0,
            "a zero the scheduler reads as greedy stays"
        );
        assert_eq!(unset.min_p, 0.0);

        let set = translate_sampling_sglang(sglang_proto::SamplingParams {
            top_p: 0.5,
            top_k: 40,
            repetition_penalty: 1.25,
            ..Default::default()
        });
        assert_eq!(
            (set.top_p, set.top_k, set.repetition_penalty),
            (0.5, 40, 1.25)
        );

        let neutral = translate_sampling_sglang(sglang_proto::SamplingParams {
            top_p: 1.0,
            top_k: -1,
            repetition_penalty: 1.0,
            ..Default::default()
        });
        assert_eq!(
            (neutral.top_p, neutral.top_k, neutral.repetition_penalty),
            (1.0, -1, 1.0)
        );
    }

    /// A chat request's `min_tokens` survives the whole path to the engine:
    /// the gateway's chat builder writes it to the proto, the translation
    /// copies it, and the request decoded from the wire's bytes carries it.
    #[test]
    fn a_chat_requests_min_tokens_survive_the_wire() {
        use openai_protocol::chat::ChatCompletionRequest;
        use smg_grpc_client::sglang_scheduler::SglangSchedulerClient;

        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "min_tokens": 30, "max_tokens": 40
        }))
        .expect("a chat request");
        let proto = SglangSchedulerClient::build_generate_request_from_chat_parts(
            "r1".to_string(),
            &chat,
            "hi".to_string(),
            vec![1, 2, 3],
            Default::default(),
        )
        .expect("the chat builder");
        let wire = translate(proto).expect("the translation");
        let back: WireRequest = decode_msgpack(&encode_msgpack(&wire).unwrap()).unwrap();
        assert_eq!(back.sampling_params.min_new_tokens, 30);
    }

    /// The rows become the proto's shapes: a tick's rows flattened on the
    /// chunk, one `HiddenStates` per position on the completion, the final
    /// layer, the positions absolute from the anchor the scheduler's counters
    /// give (a prefix the radix cache served has no rows).
    #[test]
    fn hidden_state_rows_map_to_the_chunk_and_completion_shapes() {
        let rows = vec![vec![0.5, -0.5], vec![1.0, 2.0], vec![3.0, 4.0]];
        assert_eq!(flat_hidden_states(&rows[1..]), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(flat_hidden_states(&[]).is_empty());
        let all = all_hidden_states(&rows, 0);
        assert_eq!(all.len(), 3);
        assert_eq!(all[2].values, vec![3.0, 4.0]);
        assert!(all
            .iter()
            .enumerate()
            .all(|(i, hs)| hs.layer == -1 && hs.position == i32::try_from(i).unwrap()));
        let anchored = all_hidden_states(&rows, 3);
        assert_eq!(
            anchored.iter().map(|hs| hs.position).collect::<Vec<_>>(),
            vec![3, 4, 5]
        );
        // Three prompt rows and one fed-back token: the first row is position
        // 0; a prompt of five with three served from the cache: position 3.
        assert_eq!(first_hidden_position(3, 2, 4), 0);
        assert_eq!(first_hidden_position(5, 2, 3), 3);
        assert_eq!(first_hidden_position(0, 0, 0), 0);
    }

    #[test]
    fn sglang_request_translation_refuses_what_the_slim_wire_cannot_carry() {
        let base = sglang_proto::GenerateRequest {
            request_id: "r".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2],
                original_text: String::new(),
            }),
            ..Default::default()
        };
        assert!(translate(sglang_proto::GenerateRequest {
            tokenized: None,
            ..base.clone()
        })
        .is_err());
        assert_eq!(
            translate(sglang_proto::GenerateRequest {
                top_logprobs_num: 3,
                ..base.clone()
            })
            .unwrap()
            .top_logprobs_num,
            3
        );
        assert!(
            translate(sglang_proto::GenerateRequest {
                return_hidden_states: true,
                ..base.clone()
            })
            .unwrap()
            .return_hidden_states,
            "hidden states ride the wire"
        );
        // Forwarded as the Python servicer forwards them.
        let forwarded = translate(sglang_proto::GenerateRequest {
            lora_id: "adapter".into(),
            custom_logit_processor: "proc".into(),
            sampling_params: Some(sglang_proto::SamplingParams {
                custom_params: Some(prost_types::Struct {
                    fields: [(
                        "k".to_string(),
                        prost_types::Value {
                            kind: Some(prost_types::value::Kind::NumberValue(2.0)),
                        },
                    )]
                    .into_iter()
                    .collect(),
                }),
                ..Default::default()
            }),
            ..base.clone()
        })
        .unwrap();
        assert_eq!(forwarded.lora_id.as_deref(), Some("adapter"));
        assert_eq!(forwarded.custom_logit_processor.as_deref(), Some("proc"));
        assert_eq!(
            forwarded.sampling_params.custom_params,
            Some(OpaqueValue::Map(vec![(
                OpaqueValue::from("k"),
                OpaqueValue::F64(2.0)
            )]))
        );
        // Prompt logprobs ride the wire now.
        let prompt = translate(sglang_proto::GenerateRequest {
            return_logprob: true,
            logprob_start_len: 0,
            top_logprobs_num: 2,
            ..base.clone()
        })
        .unwrap();
        assert!(prompt.return_logprob && prompt.logprob_start_len == 0);
        // Output logprobs only: `-1` is the builders' "no prompt logprobs"
        // (the proto default of 0 would ask for them from the first token).
        let ok = translate(sglang_proto::GenerateRequest {
            return_logprob: true,
            logprob_start_len: -1,
            stream: true,
            require_reasoning: true,
            ..base
        })
        .unwrap();
        assert_eq!(ok.rid, "r");
        assert!(ok.return_logprob && ok.stream && ok.require_reasoning);
    }

    /// A disaggregated request's bootstrap fields reach the scheduler's own
    /// slots with the Python servicer's rules: an empty host and a zero port
    /// are unset, the room is kept as given (0 included) whenever the message
    /// is present, and no message leaves all three unset.
    #[test]
    fn sglang_translation_forwards_the_pd_bootstrap_as_the_python_servicer_does() {
        let base = sglang_proto::GenerateRequest {
            request_id: "pd".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2],
                original_text: String::new(),
            }),
            ..Default::default()
        };
        let rendezvous = translate(sglang_proto::GenerateRequest {
            disaggregated_params: Some(sglang_proto::DisaggregatedParams {
                bootstrap_host: "10.0.0.7".into(),
                bootstrap_port: 8998,
                bootstrap_room: 41,
            }),
            ..base.clone()
        })
        .unwrap();
        assert_eq!(rendezvous.bootstrap_host.as_deref(), Some("10.0.0.7"));
        assert_eq!(rendezvous.bootstrap_port, Some(8998));
        assert_eq!(rendezvous.bootstrap_room, Some(41));
        // The fake-transfer probe: a host, room 0, no port.
        let probe = translate(sglang_proto::GenerateRequest {
            disaggregated_params: Some(sglang_proto::DisaggregatedParams {
                bootstrap_host: "2.2.2.2".into(),
                bootstrap_port: 0,
                bootstrap_room: 0,
            }),
            ..base.clone()
        })
        .unwrap();
        assert_eq!(probe.bootstrap_host.as_deref(), Some("2.2.2.2"));
        assert_eq!(probe.bootstrap_port, None);
        assert_eq!(probe.bootstrap_room, Some(0));
        // An empty message is present: the room is 0, the rest unset.
        let empty = translate(sglang_proto::GenerateRequest {
            disaggregated_params: Some(sglang_proto::DisaggregatedParams::default()),
            ..base.clone()
        })
        .unwrap();
        assert_eq!(
            (
                empty.bootstrap_host,
                empty.bootstrap_port,
                empty.bootstrap_room
            ),
            (None, None, Some(0))
        );
        let plain = translate(base).unwrap();
        assert_eq!(
            (
                plain.bootstrap_host,
                plain.bootstrap_port,
                plain.bootstrap_room
            ),
            (None, None, None)
        );
    }

    /// The cache partition reaches the scheduler as its two separate fields. An
    /// empty string is unset.
    #[test]
    fn sglang_translation_forwards_the_cache_partition() {
        let forwarded = |cache_partition| {
            let wire = translate(sglang_proto::GenerateRequest {
                request_id: "r".into(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    input_ids: vec![1, 2],
                    original_text: String::new(),
                }),
                cache_partition,
                ..Default::default()
            })
            .unwrap();
            (wire.cache_salt, wire.extra_key)
        };
        assert_eq!(forwarded(None), (None, None));
        for (sent, expected) in [
            ((None, None), (None, None)),
            ((Some(""), Some("")), (None, None)),
            ((Some("salt"), None), (Some("salt"), None)),
            ((Some(""), Some("key")), (None, Some("key"))),
            ((Some("salt"), Some("key")), (Some("salt"), Some("key"))),
        ] {
            let (cache_salt, extra_key) = forwarded(Some(Box::new(sglang_proto::CachePartition {
                cache_salt: sent.0.map(String::from),
                extra_key: sent.1.map(String::from),
            })));
            assert_eq!((cache_salt.as_deref(), extra_key.as_deref()), expected);
        }
    }

    /// The direct-ZMQ lane gives both fields to the scheduler, so its worker
    /// gets the `cache_partition_fields` label.
    #[tokio::test]
    async fn a_direct_zmq_worker_advertises_the_cache_partition_fields() {
        use smg_grpc_client::engine_labels::ServerInfo;

        use crate::client::ZmqServerInfo;

        let (client, _engine, _dir) = connected_pair(RuntimeType::Sglang).await;
        let ZmqServerInfo::Sglang(info) = client.server_info() else {
            panic!("expected SGLang server info");
        };
        let labels = ServerInfo::Sglang(info).to_labels();
        assert_eq!(
            labels.get("cache_partition_fields").map(String::as_str),
            Some("cache_salt,extra_key")
        );
    }

    /// The data-parallel pin is placed as the engine's own frontend places
    /// it: no pin stays unrouted, a pin names a connected rank, a pin on an
    /// engine of one rank is ignored, and a pin past the connected ranks (or
    /// a negative one) is refused with the frontend's 400 wording.
    #[test]
    fn sglang_translation_routes_the_data_parallel_pin_as_the_engine_frontend_does() {
        let pinned = |pin: Option<i32>| sglang_proto::GenerateRequest {
            request_id: "dp".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            }),
            data_parallel_rank: pin,
            ..Default::default()
        };
        let translate_among = |pin: Option<i32>, ranks: usize| {
            translate_request_sglang(
                pinned(pin),
                &SglangConnection {
                    max_model_len: default_ready_response().max_model_len,
                    ranks,
                    placement: RankPlacement::Pin,
                    yields: &PinYieldNote::default(),
                    per_image: PerImageItems::default(),
                },
            )
        };
        assert_eq!(translate_among(None, 2).unwrap().routed_dp_rank, None);
        assert_eq!(translate_among(Some(1), 2).unwrap().routed_dp_rank, Some(1));
        assert_eq!(translate_among(Some(0), 2).unwrap().routed_dp_rank, Some(0));
        assert_eq!(
            translate_among(Some(0), 1).unwrap().routed_dp_rank,
            None,
            "a pin on the only rank is ignored, as the frontend ignores it"
        );
        assert_eq!(
            translate_among(Some(2), 2).unwrap_err(),
            "routed_dp_rank=2 out of range [0, 2)"
        );
        assert_eq!(
            translate_among(Some(1), 1).unwrap().routed_dp_rank,
            None,
            "any non-negative pin on the only rank is ignored"
        );
        assert_eq!(
            translate_among(Some(-1), 2).unwrap_err(),
            "routed_dp_rank=-1 out of range [0, 2)"
        );
        // The routed rank survives the wire (its slot is pinned by the wire's
        // own tests) and is what the protocol's rank hook reads.
        let wire = translate_among(Some(1), 2).unwrap();
        let back: WireRequest = decode_msgpack(&encode_msgpack(&wire).unwrap()).unwrap();
        assert_eq!(back.routed_dp_rank, Some(1));
    }

    /// On the prefill side of a disaggregated pair the room places the
    /// request: `bootstrap_room % ranks` over two and over four ranks, a
    /// negative room folding as the engine's `%` does; a pin that disagrees
    /// yields to the room (and is logged on the connection's note, whose
    /// own test pins the levels); a request without a room, the
    /// decode side and an aggregated engine keep the pin rule; a single rank
    /// takes everything.
    #[test]
    fn sglang_translation_places_a_prefill_sides_request_by_its_rooms_residue() {
        use RankPlacement::{Pin, RoomResidue};

        let disaggregated = |room: Option<i32>, pin: Option<i32>| sglang_proto::GenerateRequest {
            request_id: "pd".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                original_text: String::new(),
                input_ids: vec![1, 2, 3],
            }),
            data_parallel_rank: pin,
            disaggregated_params: room.map(|room| sglang_proto::DisaggregatedParams {
                bootstrap_host: "10.0.0.1".into(),
                bootstrap_port: 8998,
                bootstrap_room: room,
            }),
            ..Default::default()
        };
        let place = |placement: RankPlacement, room: Option<i32>, pin: Option<i32>, ranks| {
            translate_request_sglang(
                disaggregated(room, pin),
                &SglangConnection {
                    max_model_len: default_ready_response().max_model_len,
                    ranks,
                    placement,
                    yields: &PinYieldNote::default(),
                    per_image: PerImageItems::default(),
                },
            )
            .map(|wire| wire.routed_dp_rank)
        };
        assert_eq!(place(RoomResidue, Some(7), None, 2), Ok(Some(1)));
        assert_eq!(place(RoomResidue, Some(8), None, 2), Ok(Some(0)));
        assert_eq!(place(RoomResidue, Some(7), None, 4), Ok(Some(3)));
        assert_eq!(place(RoomResidue, Some(9), None, 4), Ok(Some(1)));
        assert_eq!(
            place(RoomResidue, Some(7), Some(0), 2),
            Ok(Some(1)),
            "the room stays authoritative over the pin"
        );
        assert_eq!(
            place(RoomResidue, Some(7), Some(1), 2),
            Ok(Some(1)),
            "a pin that agrees changes nothing"
        );
        assert_eq!(
            place(RoomResidue, Some(7), Some(5), 2),
            Ok(Some(1)),
            "a pin past the ranks yields too, never refused"
        );
        assert_eq!(
            place(RoomResidue, Some(-3), None, 4),
            Ok(Some(1)),
            "a negative room folds as Python's % does"
        );
        assert_eq!(
            place(RoomResidue, Some(0), Some(3), 4),
            Ok(Some(0)),
            "room 0 (a lone side's stand-in) is a room"
        );
        assert_eq!(
            place(RoomResidue, Some(7), Some(1), 1),
            Ok(None),
            "a single rank takes everything"
        );
        // No room: the pin rule, as on an aggregated engine.
        assert_eq!(place(RoomResidue, None, Some(1), 2), Ok(Some(1)));
        assert_eq!(place(RoomResidue, None, None, 2), Ok(None));
        assert_eq!(
            place(RoomResidue, None, Some(2), 2),
            Err("routed_dp_rank=2 out of range [0, 2)".to_string())
        );
        // The decode side and an aggregated engine: the pin, the room's
        // residue not consulted.
        assert_eq!(place(Pin, Some(7), Some(0), 2), Ok(Some(0)));
        assert_eq!(place(Pin, Some(7), None, 2), Ok(None));
        assert_eq!(
            place(Pin, Some(7), Some(2), 2),
            Err("routed_dp_rank=2 out of range [0, 2)".to_string())
        );
        // The room rides the wire beside the rank it placed the request on.
        let wire = translate_request_sglang(
            disaggregated(Some(7), Some(0)),
            &SglangConnection {
                max_model_len: default_ready_response().max_model_len,
                ranks: 2,
                placement: RoomResidue,
                yields: &PinYieldNote::default(),
                per_image: PerImageItems::default(),
            },
        )
        .unwrap();
        assert_eq!(
            (wire.bootstrap_room, wire.routed_dp_rank),
            (Some(7), Some(1))
        );
    }

    #[test]
    fn sglang_translation_names_the_prefill_rank_among_replicas() {
        use RankPlacement::{Pin, ReplicaRoomResidue, RoomResidue};

        let ranks_of = |placement: RankPlacement, room: Option<i32>, pin: Option<i32>, ranks| {
            let wire = translate_request_sglang(
                sglang_proto::GenerateRequest {
                    request_id: "pd".into(),
                    tokenized: Some(sglang_proto::TokenizedInput {
                        original_text: String::new(),
                        input_ids: vec![1, 2, 3],
                    }),
                    data_parallel_rank: pin,
                    disaggregated_params: room.map(|room| sglang_proto::DisaggregatedParams {
                        bootstrap_host: "10.0.0.1".into(),
                        bootstrap_port: 8998,
                        bootstrap_room: room,
                    }),
                    ..Default::default()
                },
                &SglangConnection {
                    max_model_len: default_ready_response().max_model_len,
                    ranks,
                    placement,
                    yields: &PinYieldNote::default(),
                    per_image: PerImageItems::default(),
                },
            )
            .unwrap();
            (wire.routed_dp_rank, wire.disagg_prefill_dp_rank)
        };
        assert_eq!(
            ranks_of(ReplicaRoomResidue, Some(7), None, 2),
            (Some(1), Some(1))
        );
        assert_eq!(
            ranks_of(ReplicaRoomResidue, Some(8), Some(1), 2),
            (Some(0), Some(0)),
            "the pin yields and the room's rank is the one named"
        );
        assert_eq!(
            ranks_of(ReplicaRoomResidue, Some(7), None, 4),
            (Some(3), Some(3))
        );
        assert_eq!(
            ranks_of(ReplicaRoomResidue, Some(7), None, 1),
            (None, None),
            "a single rank has nothing to name"
        );
        assert_eq!(
            ranks_of(ReplicaRoomResidue, None, Some(1), 2),
            (Some(1), None),
            "no room: the pin rule, nothing named"
        );
        assert_eq!(ranks_of(RoomResidue, Some(7), None, 2), (Some(1), None));
        assert_eq!(ranks_of(Pin, Some(7), Some(1), 2), (Some(1), None));
    }

    /// A pin's yield to the room goes through the note of the connection it
    /// came on (the note's own test pins the WARN-once-then-DEBUG levels): a
    /// conflicting pin marks that note, an agreeing pin marks nothing, and a
    /// second connection's conflicting pin marks the second note.
    #[test]
    fn a_pins_yield_to_the_room_is_noted_on_the_connection() {
        let connection = PinYieldNote::default();
        assert_eq!(
            room_residue_rank(7, Some(1), 2, "agrees", &connection),
            Some(1)
        );
        assert!(!connection.noted(), "an agreeing pin is no yield");
        assert_eq!(
            room_residue_rank(7, Some(0), 2, "yields", &connection),
            Some(1)
        );
        assert!(
            connection.noted(),
            "the conflicting pin yielded on this connection"
        );
        let other = PinYieldNote::default();
        assert_eq!(room_residue_rank(7, Some(0), 2, "other", &other), Some(1));
        assert!(other.noted(), "each connection keeps its own note");
    }

    /// Prompt bounds apply before the scheduler, with or without an output
    /// limit, under the window the handshake reported; the request's own
    /// limit is kept as it is (an unset one stays the scheduler's to cap).
    #[test]
    fn sglang_validates_prompt_length_even_with_explicit_max_new_tokens() {
        let request = |prompt_len: usize, sampling: Option<sglang_proto::SamplingParams>| {
            sglang_proto::GenerateRequest {
                request_id: "r".into(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    input_ids: vec![1; prompt_len],
                    original_text: String::new(),
                }),
                sampling_params: sampling,
                ..Default::default()
            }
        };
        for sampling in [
            None,
            Some(sglang_proto::SamplingParams::default()),
            Some(sglang_proto::SamplingParams {
                max_new_tokens: Some(16_384),
                ..Default::default()
            }),
        ] {
            for (prompt_len, max_model_len, accepted) in [
                (0, 4, false),
                (3, 4, true),
                (4, 4, false),
                (5, 4, false),
                (1_049_692, 1_048_576, false),
                // A scheduler that reported no window bounds nothing but
                // emptiness.
                (1_049_692, 0, true),
                (0, 0, false),
            ] {
                let result = translate_request_sglang(
                    request(prompt_len, sampling.clone()),
                    &SglangConnection {
                        max_model_len,
                        ranks: 1,
                        placement: RankPlacement::Pin,
                        yields: &PinYieldNote::default(),
                        per_image: PerImageItems::default(),
                    },
                );
                assert_eq!(
                    result.is_ok(),
                    accepted,
                    "prompt_len={prompt_len}, max_model_len={max_model_len}, max_new_tokens={:?}",
                    sampling.as_ref().and_then(|sp| sp.max_new_tokens)
                );
                match result {
                    Err(error) => assert!(error.contains("prompt"), "{error}"),
                    Ok(wire) => {
                        if let Some(sp) = sampling.as_ref() {
                            assert_eq!(wire.sampling_params.max_new_tokens, sp.max_new_tokens);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sglang_scoring_request_keeps_selected_ids_without_generating_tokens() {
        let request = translate(sglang_proto::GenerateRequest {
            request_id: "score".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2],
                original_text: String::new(),
            }),
            sampling_params: Some(sglang_proto::SamplingParams {
                max_new_tokens: Some(0),
                ..Default::default()
            }),
            return_logprob: true,
            logprob_start_len: -1,
            token_ids_logprob: vec![5, 42],
            ..Default::default()
        })
        .expect("selected-token scoring is supported");
        assert_eq!(request.token_ids_logprob, Some(vec![5, 42]));
        assert_eq!(request.sampling_params.max_new_tokens, Some(0));
        assert!(request.return_logprob);
        assert_eq!(request.logprob_start_len, -1);
    }

    #[test]
    fn sglang_fan_out_suffixes_rids_and_pins_n() {
        let subs: Vec<_> = fan_out_sglang_requests(sglang_proto::GenerateRequest {
            request_id: "r".into(),
            sampling_params: Some(sglang_proto::SamplingParams {
                n: 3,
                ..Default::default()
            }),
            ..Default::default()
        })
        .collect();
        assert_eq!(
            subs.iter()
                .map(|s| s.request_id.as_str())
                .collect::<Vec<_>>(),
            ["r-0", "r-1", "r-2"]
        );
        assert!(subs
            .iter()
            .all(|s| s.sampling_params.as_ref().unwrap().n == 1));
    }

    /// End-to-end over ipc:// to a scheduler whose plugin declared it
    /// resolves auxiliary frames: a media request's pixel tensor leaves the
    /// payload as the frame behind it (the payload's slot addresses it
    /// one-based), the small grid stays inline, and the metadata frame
    /// closes the message. The same request to a scheduler that declares
    /// nothing is one payload with every tensor inline.
    #[tokio::test]
    async fn media_tensors_ride_as_frames_to_a_scheduler_that_resolves_them() {
        use engine_zmq_client::{
            codec::tensor::{WireArrayData, TENSOR_AUX_MIN_BYTES},
            protocol::handshake::EngineCoreReadyResponse,
        };

        use crate::test_support::connected_pair_declaring;

        let floats = (TENSOR_AUX_MIN_BYTES / 4) as u32;
        let pixels: Vec<u8> = (0..floats)
            .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
            .collect();
        let payload = |pixels: Vec<u8>| sglang_proto::MultimodalInputs {
            pixel_values: Some(tensor("float32", vec![floats], pixels)),
            ..media_payload()
        };
        for (resolves, frames_expected) in [(true, 4usize), (false, 2)] {
            let ready = EngineCoreReadyResponse {
                tensor_aux_frames: resolves,
                ..default_ready_response()
            };
            let (client, engine, _dir) = connected_pair_declaring(RuntimeType::Sglang, ready).await;
            let expected_pixels = pixels.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "engine task ends after reading the request"
            )]
            let engine_task = tokio::spawn(async move {
                let (mut input, output) = engine.split();
                let frames = input.recv_frames().await.unwrap();
                assert_eq!(frames.len(), frames_expected, "resolves={resolves}");
                let request: WireRequest = decode_msgpack(frames[1].as_ref()).unwrap();
                let item = &request.mm_inputs.expect("the processor output").mm_items[0];
                let feature = item.feature.as_ref().expect("the pixel tensor");
                let grid = &item.model_specific_data["image_grid_thw"];
                assert!(grid.data.as_raw_view().is_some(), "the grid stays inline");
                if resolves {
                    assert_eq!(feature.data, WireArrayData::AuxIndex(1));
                    assert_eq!(frames[2].as_ref(), expected_pixels.as_slice());
                    assert_eq!(frames[3].as_ref(), b"\x80", "the metadata frame last");
                } else {
                    assert_eq!(
                        feature.data.as_raw_view().map(|bytes| bytes.as_ref()),
                        Some(expected_pixels.as_slice())
                    );
                }
                (input, output)
            });
            let stream = client
                .generate_sglang(media_request(payload(pixels.clone())))
                .await
                .expect("generate");
            engine_task.await.unwrap();
            drop(stream);
        }
    }

    /// A structural tag that is a JSON answer's schema alone reaches an engine
    /// whose backend is pinned to another name than the tags are spelled for
    /// as that schema, its keys in the order written; a call's tag by its
    /// `structures` and `triggers`, the spelling that backend reads, reaches
    /// it as it came.
    #[tokio::test]
    async fn an_answer_tag_reaches_a_pinned_other_backend_as_its_schema() {
        use sglang_proto::sampling_params::Constraint;

        use crate::test_support::{
            answer_tag, pinned_other_backend, structures_call_tag, ANSWER_SCHEMA,
        };

        let (client, engine, _dir) = connected_pair(RuntimeType::Sglang).await;
        client.set_structured_outputs_support(pinned_other_backend());
        let (mut input, _output) = engine.split();
        let mut streams = Vec::new();
        for (id, tag, schema) in [
            ("answer", answer_tag(), Some(ANSWER_SCHEMA)),
            ("call", structures_call_tag(), None),
        ] {
            let req = sglang_proto::GenerateRequest {
                request_id: id.to_string(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    original_text: String::new(),
                }),
                sampling_params: Some(sglang_proto::SamplingParams {
                    constraint: Some(Constraint::StructuralTag(tag.clone())),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            };
            streams.push(client.generate_sglang_streams(req).await.expect(id));
            let frames = input.recv_frames().await.unwrap();
            let sent: WireRequest = decode_msgpack(frames[1].as_ref()).unwrap();
            assert_eq!(sent.sampling_params.json_schema.as_deref(), schema, "{id}");
            assert_eq!(
                sent.sampling_params.structural_tag,
                schema.is_none().then_some(tag),
                "{id}"
            );
        }
    }

    /// A caller told of its sends hears of none for a request refused here.
    #[tokio::test]
    async fn a_caller_is_told_of_a_sent_request_and_of_no_refused_one() {
        let (client, _engine, _dir) = connected_pair(RuntimeType::Sglang).await;
        let request = |selected| sglang_proto::GenerateRequest {
            request_id: "r".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2],
                original_text: String::new(),
            }),
            token_ids_logprob: selected,
            ..Default::default()
        };
        let mut sends = 0;
        let mut told = || sends += 1;
        let refused = client.generate_sglang_at_send(request(vec![5]), &mut told);
        assert!(refused.await.is_err(), "the merged path refuses it");
        let sent = client.generate_sglang_at_send(request(vec![]), &mut told);
        assert!(sent.await.is_ok(), "the request goes out");
        assert_eq!(sends, 1, "the refused request handed the engine no frame");
    }

    /// A request the client refuses for an id already in flight hears of no send.
    #[tokio::test]
    async fn a_second_request_of_an_id_in_flight_is_told_of_no_send() {
        let (client, _engine, _dir) = connected_pair(RuntimeType::Sglang).await;
        let request = || sglang_proto::GenerateRequest {
            request_id: "r".into(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2],
                original_text: String::new(),
            }),
            ..Default::default()
        };
        let mut sends = 0;
        let mut told = || sends += 1;
        let first = client.generate_sglang_at_send(request(), &mut told).await;
        let first = first.expect("the first request goes out");
        let second = client.generate_sglang_at_send(request(), &mut told).await;
        assert!(second.is_err(), "the client refuses an id in flight");
        drop(first);
        assert_eq!(sends, 1, "only the first request handed the engine a frame");
    }

    /// End-to-end over ipc:// for an SGLang backend: the adapter frames the
    /// scheduler's own `TokenizedGenerateReqInput`, and maps slim batches
    /// back to vLLM-proto responses, matched stop included.
    #[tokio::test]
    async fn generate_e2e_translates_and_streams_sglang() {
        let (client, engine, _dir) = connected_pair(RuntimeType::Sglang).await;

        let unsupported = client
            .generate_sglang(sglang_proto::GenerateRequest {
                token_ids_logprob: vec![5],
                ..Default::default()
            })
            .await
            .err()
            .expect("the merged direct ZMQ path cannot carry selected scores");
        assert_eq!(unsupported.code(), tonic::Code::Unimplemented);
        assert!(unsupported.message().contains("SGLang gRPC servicer"));

        #[expect(
            clippy::disallowed_methods,
            reason = "engine task ends after responding"
        )]
        let engine_task = tokio::spawn(async move {
            let (mut input, mut output) = engine.split();
            let frames = input.recv_frames().await.unwrap();
            assert_eq!(
                SglangRequestType::from_frame(frames[0].as_ref()),
                Some(SglangRequestType::Add)
            );
            let request: WireRequest = decode_msgpack(frames[1].as_ref()).unwrap();
            assert_eq!(request.rid, "r1");
            assert_eq!(request.input_ids, vec![1, 2, 3]);
            assert_eq!(request.sampling_params.max_new_tokens, Some(2));
            assert!(request.return_logprob);

            let chunk = BatchTokenIDSlimOutput {
                rids: vec!["r1".into()],
                output_ids: vec![vec![10]],
                finished_reasons: vec![String::new()],
                finished_messages: vec![None],
                finished_matched: vec![None],
                prompt_tokens: vec![3],
                completion_tokens: vec![1],
                cached_tokens: vec![0],
                output_token_logprobs_val: vec![vec![-0.5]],
                output_token_logprobs_idx: vec![vec![10]],
                ..Default::default()
            };
            let done = BatchTokenIDSlimOutput {
                rids: vec!["r1".into()],
                output_ids: vec![vec![11]],
                finished_reasons: vec!["stop".into()],
                finished_messages: vec![None],
                finished_matched: vec![Some(MatchedStop::TokenId(11))],
                prompt_tokens: vec![3],
                completion_tokens: vec![2],
                cached_tokens: vec![0],
                output_token_logprobs_val: vec![vec![-1.25]],
                output_token_logprobs_idx: vec![vec![11]],
                engine_index: 0,
                num_running: 1,
                num_waiting: 0,
                kv_used_tokens: 5,
                kv_total_tokens: 100,
                finished_status: vec![None],
                output_top_logprobs_val: vec![vec![vec![-1.25, -2.0]]],
                output_top_logprobs_idx: vec![vec![vec![11, 12]]],
                ..Default::default()
            };
            for batch in [chunk, done] {
                output
                    .send_frames(vec![bytes::Bytes::from(encode_msgpack(&batch).unwrap())])
                    .await
                    .unwrap();
            }
            // Keep the peer alive until the frontend has consumed the replies.
            (input, output)
        });

        let req = sglang_proto::GenerateRequest {
            request_id: "r1".to_string(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2, 3],
                original_text: String::new(),
            }),
            sampling_params: Some(sglang_proto::SamplingParams {
                max_new_tokens: Some(2),
                ..Default::default()
            }),
            return_logprob: true,
            logprob_start_len: -1,
            stream: true,
            ..Default::default()
        };
        let mut stream = client.generate_sglang(req).await.expect("generate");

        let first = stream.next().await.expect("chunk item").expect("chunk ok");
        match first.response {
            Some(vllm::generate_response::Response::Chunk(chunk)) => {
                assert_eq!(chunk.token_ids, vec![10]);
                assert_eq!(chunk.prompt_tokens, 3);
                assert_eq!(chunk.output_logprobs.unwrap().token_logprobs, vec![-0.5]);
            }
            other => panic!("expected a chunk, got {other:?}"),
        }
        let mut complete = None;
        while let Some(item) = stream.next().await {
            let response = item.expect("stream ok");
            if let Some(vllm::generate_response::Response::Complete(done)) = response.response {
                complete = Some(done);
            }
        }
        let done = complete.expect("a terminal Complete");
        assert_eq!(done.finish_reason, "stop");
        assert_eq!(done.output_ids, vec![10, 11]);
        assert_eq!(done.completion_tokens, 2);
        assert_eq!(
            done.matched_stop,
            Some(vllm::generate_complete::MatchedStop::MatchedTokenId(11))
        );
        let done_logprobs = done.output_logprobs.unwrap();
        assert_eq!(done_logprobs.token_logprobs, vec![-0.5, -1.25]);
        // Ranked candidates: only the second token asked for them, and the
        // terminal Complete carries the cumulative list.
        assert_eq!(done_logprobs.top_logprobs.len(), 1);
        assert_eq!(done_logprobs.top_logprobs[0].token_ids, vec![11, 12]);
        // The piggybacked load reached the connector: the KV term as reported,
        // the queue counts zeroed once the rank's last request retired (the
        // batch that carried them was sampled before that finish committed).
        let loads = client.get_loads();
        assert_eq!(loads.loads.len(), 1);
        assert_eq!(loads.loads[0].num_running_reqs, 0);
        assert_eq!(loads.loads[0].token_usage, 0.05);
        engine_task.await.unwrap();
    }

    #[test]
    fn sglang_finish_reason_normalizes() {
        assert_eq!(normalize_finish_reason("stop"), "stop");
        assert_eq!(normalize_finish_reason("length"), "length");
        assert_eq!(normalize_finish_reason("abort"), "abort");
        assert_eq!(normalize_finish_reason("mystery"), "stop");
    }

    /// `n = 2` over the SGLang wire: two single-sample sub-requests with
    /// suffixed rids, both finished in one slim batch, demuxed back into two
    /// indexed `Complete`s that each report the shared prompt in full.
    #[tokio::test]
    async fn generate_e2e_fans_out_n2_sglang() {
        let (client, engine, _dir) = connected_pair(RuntimeType::Sglang).await;
        #[expect(
            clippy::disallowed_methods,
            reason = "engine task ends after responding"
        )]
        let engine_task = tokio::spawn(async move {
            let (mut input, mut output) = engine.split();
            let mut rids = Vec::new();
            for _ in 0..2 {
                let frames = input.recv_frames().await.unwrap();
                let request: WireRequest = decode_msgpack(frames[1].as_ref()).unwrap();
                assert_eq!(request.sampling_params.n, 1);
                rids.push(request.rid);
            }
            rids.sort();
            assert_eq!(rids, vec!["r1-0".to_string(), "r1-1".to_string()]);
            let done = BatchTokenIDSlimOutput {
                rids: vec!["r1-0".into(), "r1-1".into()],
                output_ids: vec![vec![10], vec![11]],
                finished_reasons: vec!["stop".into(), "stop".into()],
                finished_messages: vec![None, None],
                finished_matched: vec![None, None],
                prompt_tokens: vec![3, 3],
                completion_tokens: vec![1, 1],
                cached_tokens: vec![0, 0],
                output_token_logprobs_val: vec![vec![], vec![]],
                output_token_logprobs_idx: vec![vec![], vec![]],
                ..Default::default()
            };
            output
                .send_frames(vec![bytes::Bytes::from(encode_msgpack(&done).unwrap())])
                .await
                .unwrap();
            // Keep the peer alive until the frontend has consumed the replies.
            (input, output)
        });
        let req = sglang_proto::GenerateRequest {
            request_id: "r1".to_string(),
            tokenized: Some(sglang_proto::TokenizedInput {
                input_ids: vec![1, 2, 3],
                original_text: String::new(),
            }),
            sampling_params: Some(sglang_proto::SamplingParams {
                n: 2,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut stream = client.generate_sglang(req).await.expect("generate");
        let mut completes = Vec::new();
        while let Some(item) = stream.next().await {
            if let Some(vllm::generate_response::Response::Complete(complete)) =
                item.expect("stream item").response
            {
                completes.push(complete);
            }
        }
        completes.sort_by_key(|complete| complete.index);
        assert_eq!(completes.len(), 2, "one Complete per fanned-out sub");
        assert_eq!(
            (completes[0].index, &completes[0].output_ids),
            (0, &vec![10])
        );
        assert_eq!(
            (completes[1].index, &completes[1].output_ids),
            (1, &vec![11])
        );
        assert!(completes.iter().all(|complete| complete.prompt_tokens == 3));
        engine_task.await.unwrap();
    }

    /// An `abort` finish is the scheduler telling the frontend it could not
    /// serve the request; it surfaces as an error with the reason, and the
    /// scheduler's 400 as the caller's fault.
    #[tokio::test]
    async fn sglang_abort_finish_is_an_error_with_the_scheduler_status() {
        let (client, engine, _dir) = connected_pair(RuntimeType::Sglang).await;
        #[expect(
            clippy::disallowed_methods,
            reason = "engine task ends after responding"
        )]
        let engine_task = tokio::spawn(async move {
            let (mut input, mut output) = engine.split();
            for (rid, status) in [("r2", Some(400)), ("r3", None)] {
                let _ = input.recv_frames().await.unwrap();
                let rejection = BatchTokenIDSlimOutput {
                    rids: vec![rid.into()],
                    output_ids: vec![vec![]],
                    finished_reasons: vec!["abort".into()],
                    finished_messages: vec![Some("input_ids are required on this wire".into())],
                    finished_matched: vec![None],
                    prompt_tokens: vec![0],
                    completion_tokens: vec![0],
                    cached_tokens: vec![0],
                    output_token_logprobs_val: vec![vec![]],
                    output_token_logprobs_idx: vec![vec![]],
                    finished_status: status.into_iter().map(Some).collect(),
                    ..Default::default()
                };
                output
                    .send_frames(vec![bytes::Bytes::from(
                        encode_msgpack(&rejection).unwrap(),
                    )])
                    .await
                    .unwrap();
            }
            // Keep the peer alive until the frontend has consumed the replies.
            (input, output)
        });
        for (rid, code) in [
            ("r2", tonic::Code::InvalidArgument),
            ("r3", tonic::Code::Internal),
        ] {
            let req = sglang_proto::GenerateRequest {
                request_id: rid.to_string(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    input_ids: vec![1],
                    original_text: String::new(),
                }),
                ..Default::default()
            };
            let mut stream = client.generate_sglang(req).await.expect("generate");
            let error = stream.next().await.expect("an item").expect_err("an error");
            assert_eq!(error.code(), code, "{rid}");
            assert!(
                error.message().contains("input_ids are required"),
                "{error}"
            );
        }
        engine_task.await.unwrap();
    }

    /// The scheduler's own attribution decides what an abort of a constrained
    /// request is: the abort the plugin stamped as the grammar's rejection of
    /// a sampled token (`GRAMMAR_REJECTED_ERR_TYPE`, bare as the scheduler's
    /// main grammar paths leave it, or with the 500 its PD decode path adds)
    /// is the constraint-failure status every wire ends such a request with,
    /// the scheduler's words kept. The same bare abort without the stamp (an
    /// abort-all, a session's end, a plugin that predates the column) stays
    /// the internal error it was, and an abort with a status and another name
    /// keeps the status table's entry.
    #[tokio::test]
    async fn only_the_abort_the_scheduler_attributes_to_the_grammar_is_the_constraint_failing() {
        use smg_grpc_client::is_constraint_failure;

        let (client, engine, _dir) = connected_pair(RuntimeType::Sglang).await;
        // (rid, the plugin's err_type column, the status, the message, the code)
        let cases = [
            (
                "r4",
                Some(Some(GRAMMAR_REJECTED_ERR_TYPE)),
                None,
                "the grammar rejected a sampled token",
                tonic::Code::FailedPrecondition,
            ),
            (
                "r5",
                Some(Some(GRAMMAR_REJECTED_ERR_TYPE)),
                Some(500),
                "Grammar accept_token failed for req r5 with token 7: Tokens not accepted: 7",
                tonic::Code::FailedPrecondition,
            ),
            // The bare abort of an abort-all, from a plugin without the column.
            ("r6", None, None, "Aborted", tonic::Code::Internal),
            // The same bare abort, the column present and empty for it.
            ("r7", Some(None), None, "Aborted", tonic::Code::Internal),
            (
                "r8",
                Some(Some("BadRequestError")),
                Some(400),
                "invalid stop_regex",
                tonic::Code::InvalidArgument,
            ),
        ];
        #[expect(
            clippy::disallowed_methods,
            reason = "engine task ends after responding"
        )]
        let engine_task = tokio::spawn(async move {
            let (mut input, mut output) = engine.split();
            for (rid, err_type, status, message, _) in cases {
                let _ = input.recv_frames().await.unwrap();
                let aborted = BatchTokenIDSlimOutput {
                    rids: vec![rid.into()],
                    output_ids: vec![vec![]],
                    finished_reasons: vec!["abort".into()],
                    finished_messages: vec![Some(message.into())],
                    finished_matched: vec![None],
                    prompt_tokens: vec![3],
                    completion_tokens: vec![0],
                    cached_tokens: vec![0],
                    output_token_logprobs_val: vec![vec![]],
                    output_token_logprobs_idx: vec![vec![]],
                    finished_status: vec![status],
                    finished_err_types: err_type
                        .map(|name| vec![name.map(str::to_string)])
                        .unwrap_or_default(),
                    ..Default::default()
                };
                output
                    .send_frames(vec![bytes::Bytes::from(encode_msgpack(&aborted).unwrap())])
                    .await
                    .unwrap();
            }
            // Keep the peer alive until the frontend has consumed the replies.
            (input, output)
        });
        for (rid, _, _, message, code) in cases {
            let req = sglang_proto::GenerateRequest {
                request_id: rid.to_string(),
                tokenized: Some(sglang_proto::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    original_text: String::new(),
                }),
                sampling_params: Some(sglang_proto::SamplingParams {
                    max_new_tokens: Some(8),
                    constraint: Some(sglang_proto::sampling_params::Constraint::JsonSchema(
                        r#"{"type":"object"}"#.to_string(),
                    )),
                    ..Default::default()
                }),
                ..Default::default()
            };
            let mut stream = client.generate_sglang(req).await.expect("generate");
            let error = stream.next().await.expect("an item").expect_err("an error");
            assert_eq!(error.code(), code, "{rid}");
            let constraint = code == tonic::Code::FailedPrecondition;
            assert_eq!(is_constraint_failure(&error), constraint, "{rid}: {error}");
            assert!(
                error
                    .message()
                    .ends_with(&format!("the scheduler aborted the request: {message}")),
                "{rid}: {error}"
            );
            assert_eq!(
                error.message().starts_with(
                    "the engine could not continue the request under its constraint: "
                ),
                constraint,
                "{rid}: {error}"
            );
        }
        engine_task.await.unwrap();
    }
}
