//! TokenSpeed dialect: proto request → scheduler request translation and
//! scheduler output → vLLM-proto response mapping.

use std::{
    collections::BTreeMap,
    time::{SystemTime, UNIX_EPOCH},
};

use engine_zmq_client::{
    codec::tensor::{checked_numel, WireTensor},
    connector::TokenSpeedStream,
    protocol::{
        handshake::{EngineCoreReadyResponse, REQUEST_KIND_ENCODE},
        sglang::output::SglangOutput,
        tokenspeed::{
            multimodal::{
                mm_pad_value, EncodeHandshake, TokenSpeedWireMmInputs, TokenSpeedWireMmItem,
                TokenSpeedWireModality,
            },
            output::{SlimOutputLayout, TokenSpeedOutput},
            request::{TokenSpeedEncodeRequest, TokenizedGenerateReqInput},
            sampling::SamplingParams as TokenSpeedSamplingParams,
            TokenSpeedProtocol,
        },
    },
    ConnectedEngine, EngineId,
};
use futures::Stream;
use openai_protocol::worker::{SchedulerLoadSnapshot, WorkerType};
use smg_grpc_client::{common_proto as common, tokenspeed_proto, vllm_proto as vllm};
use tracing::warn;

use crate::{
    abort_status::engine_abort_status,
    client::declared_worker_type,
    context_window::admit_prompt,
    fanout::fan_out_n,
    pin_yield::PinYieldNote,
    stream::{
        finish, map_slim_output, poll_mapped, FinishParts, MappedGenerateStream, StreamState,
    },
    structured_outputs::{ConstraintRef, StructuredOutputsSupport},
};

mod mrope;
pub(crate) mod session_cache;

use mrope::{flag_set, grid_rows, seconds_per_grid, GridItem, GridKind};
pub use mrope::{qwen35_lineage, MropeLayout, OmniLayout, PositionFacts, PositionRule, RuleFamily};

/// Cache ownership supplied by a trusted gateway on a regular generation.
#[derive(Clone, Copy)]
pub enum TokenSpeedCacheSession<'a> {
    /// Attach the owner to the worker request.
    Tag(&'a str),
    /// Also lower the eviction priority of idle children when their parent returns.
    DemoteIdleChildren {
        id: &'a str,
        parent: Option<&'a str>,
    },
}

/// Streaming generate output for one TokenSpeed sub-request, mapping each
/// `TokenSpeedOutput` to a vLLM-proto `GenerateResponse`, tagged with this
/// sub's choice `index`.
pub struct TokenSpeedGenerateStream {
    inner: TokenSpeedStream,
    session: Option<session_cache::SessionUse>,
    state: StreamState,
    /// Choice index stamped on every chunk/complete (0 for n=1; the fan-out
    /// position for n>1) — the proto field the pipeline demuxes choices by.
    index: u32,
    /// Terminal `Complete` held back when the finish tick also carried new
    /// tokens: streaming frontends decode text/logprobs from chunks only, so
    /// the tick's delta goes out as a `Chunk` first.
    pending: Option<vllm::GenerateResponse>,
    /// Whether the prompt logprobs went out on a chunk already (the proto
    /// carries them on the first token-bearing chunk only).
    input_logprobs_emitted: bool,
}

impl TokenSpeedGenerateStream {
    pub(crate) fn new(
        inner: TokenSpeedStream,
        index: u32,
        session: Option<session_cache::SessionUse>,
    ) -> Self {
        Self {
            inner,
            session,
            state: StreamState::default(),
            index,
            pending: None,
            input_logprobs_emitted: false,
        }
    }

    /// The choice index this stream stamps on its responses.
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
}

impl finish::Parts for TokenSpeedGenerateStream {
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

/// A vLLM-proto response of a TokenSpeed stream as the TokenSpeed proto the
/// `TokenSpeedScheduler` service answers with, under `request_id` (the
/// vLLM proto carries none): the two carry the same chunk and completion
/// fields (TokenSpeed's `OutputLogProbs` has no prompt side, and the ZMQ wire
/// reports no speculative counters).
pub fn to_tokenspeed_response(
    request_id: &str,
    response: vllm::GenerateResponse,
) -> tokenspeed_proto::GenerateResponse {
    use tokenspeed_proto::generate_response::Response as TsResponse;
    use vllm::generate_response::Response;
    let logprobs = |logprobs: Option<vllm::OutputLogProbs>| {
        logprobs.map(|lp| tokenspeed_proto::OutputLogProbs {
            token_logprobs: lp.token_logprobs,
            token_ids: lp.token_ids,
            top_logprobs: lp
                .top_logprobs
                .into_iter()
                .map(|top| tokenspeed_proto::TopLogProbs {
                    values: top.values,
                    token_ids: top.token_ids,
                })
                .collect(),
        })
    };
    let mapped = response.response.map(|inner| match inner {
        Response::Chunk(chunk) => TsResponse::Chunk(tokenspeed_proto::GenerateStreamChunk {
            token_ids: chunk.token_ids,
            prompt_tokens: chunk.prompt_tokens,
            completion_tokens: chunk.completion_tokens,
            cached_tokens: chunk.cached_tokens,
            output_logprobs: logprobs(chunk.output_logprobs),
            weight_version: None,
            index: chunk.index,
        }),
        Response::Complete(complete) => {
            use tokenspeed_proto::generate_complete::MatchedStop as TsMatchedStop;
            use vllm::generate_complete::MatchedStop;
            TsResponse::Complete(tokenspeed_proto::GenerateComplete {
                output_ids: complete.output_ids,
                finish_reason: complete.finish_reason,
                prompt_tokens: complete.prompt_tokens,
                completion_tokens: complete.completion_tokens,
                cached_tokens: complete.cached_tokens,
                output_logprobs: logprobs(complete.output_logprobs),
                matched_stop: complete.matched_stop.map(|matched| match matched {
                    MatchedStop::MatchedTokenId(id) => TsMatchedStop::MatchedTokenId(id),
                    MatchedStop::MatchedStopStr(text) => TsMatchedStop::MatchedStopStr(text),
                }),
                index: complete.index,
                ..Default::default()
            })
        }
    });
    tokenspeed_proto::GenerateResponse {
        request_id: request_id.to_string(),
        response: mapped,
    }
}

impl MappedGenerateStream for TokenSpeedGenerateStream {
    type Output = TokenSpeedOutput;
    type Inner = TokenSpeedStream;

    fn inner(&mut self) -> &mut Self::Inner {
        &mut self.inner
    }

    fn pending(&mut self) -> &mut Option<vllm::GenerateResponse> {
        &mut self.pending
    }

    fn map_output(
        &mut self,
        output: TokenSpeedOutput,
    ) -> Result<vllm::GenerateResponse, tonic::Status> {
        // An engine-side failure must surface as an error, not a normal
        // completion with empty output — mirroring the vLLM stream's guard.
        // An `error` is a transfer or numerical failure. An `abort` is the
        // engine's, never the caller's (the caller's own abort is answered
        // from the parked completion, see `complete_aborted`), and the stream
        // ends as the engine's Python servicer ends the same finish: a status
        // the engine attached (an admission refusal's 400, a full queue's
        // 429) goes through the shared status table with the engine's words,
        // both read off the finish details an engine declares in its layout;
        // an abort without a status is internal, with the words when they
        // travel and a fixed sentence when the engine declares no such
        // column. Before, every engine abort was an empty completion: a
        // success the client could not tell from a served request. The
        // engine has no abort code for its grammar, so the constraint-failure
        // status is raised only by a wire whose engine attributes the failure
        // (see the SGLang stream).
        if output.finish_reason.as_deref() == Some("error") {
            return Err(tonic::Status::internal(
                "engine finished the request with an error (see engine logs)",
            ));
        }
        if output.finish_reason.as_deref() == Some("abort") {
            return Err(engine_abort(output.finish_status, output.finish_message));
        }
        if output.finish_reason.is_some() {
            if let Some(session) = self.session.take() {
                session.complete();
            }
        }
        // No matched_stop on this wire: TokenSpeed reports the finish reason
        // only, and the router-side stop machinery owns string matching.
        let finish = output
            .finish_reason
            .as_deref()
            .map(|reason| (normalize_finish_reason(reason).to_string(), None));
        // The columns TokenSpeed shares with the other slim wires (counts,
        // sampled and ranked logprobs, prompt logprobs) are mapped once for
        // all of them.
        Ok(map_slim_output(
            &mut self.state,
            self.index,
            slim_record(output),
            finish,
            &mut self.pending,
            &mut self.input_logprobs_emitted,
        ))
    }
}

/// A TokenSpeed output as the slim record the wires share: the same per
/// request columns, a prompt position without alternatives (the first)
/// reading as an empty candidate list.
fn slim_record(output: TokenSpeedOutput) -> SglangOutput {
    SglangOutput {
        request_id: output.request_id,
        output_ids: output.output_ids,
        finish_reason: output.finish_reason,
        finish_message: output.finish_message,
        finish_status: output.finish_status,
        prompt_tokens: output.prompt_tokens,
        completion_tokens: output.completion_tokens,
        cached_tokens: output.cached_tokens,
        output_logprobs_val: output.output_logprobs_val,
        output_logprobs_idx: output.output_logprobs_idx,
        output_top_logprobs_val: output.output_top_logprobs_val,
        output_top_logprobs_idx: output.output_top_logprobs_idx,
        input_logprobs_val: output.input_logprobs_val,
        input_logprobs_idx: output.input_logprobs_idx,
        input_top_logprobs_val: output
            .input_top_logprobs_val
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect(),
        input_top_logprobs_idx: output
            .input_top_logprobs_idx
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect(),
        ..SglangOutput::default()
    }
}

impl Stream for TokenSpeedGenerateStream {
    type Item = Result<vllm::GenerateResponse, tonic::Status>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        poll_mapped(self.get_mut(), cx)
    }
}

/// Split an `n > 1` TokenSpeed proto request into `n` single-sample
/// sub-requests, the TokenSpeed analogue of [`fan_out_requests`] (the wire has
/// no per-sample demux, so `generate` fans out here). An `n <= 1` request passes
/// through untouched. Seed handling matches [`fan_out_requests`]: omission
/// delegates independent seed assignment to the engine, while explicit seed
/// `s` derives deterministic per-sample seeds `s + i`.
///
/// [`fan_out_requests`]: crate::vllm::fan_out_requests
pub(crate) fn fan_out_tokenspeed_requests(
    req: tokenspeed_proto::GenerateRequest,
) -> impl ExactSizeIterator<Item = tokenspeed_proto::GenerateRequest> {
    let n = req.sampling_params.as_ref().map_or(1, |sp| sp.n.max(1));
    fan_out_n(req, n, |sub, i| {
        sub.request_id = format!("{}-{i}", sub.request_id);
        if let Some(sp) = sub.sampling_params.as_mut() {
            sp.n = 1;
            sp.sampling_seed = sp.sampling_seed.map(|seed| seed.wrapping_add(u64::from(i)));
        }
    })
}

/// What a multimodal item's `image_grid_thw` / `video_grid_thw` tensors are
/// for the model served: the inputs of an MRoPE position table this
/// translation computes with the engine's own rule for the family, the inputs
/// of one it has no rule for, or the layout of the patches a vision tower
/// reads while the language model keeps 1-D positions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GridTensors {
    /// The grid feeds the MRoPE positions of a family whose rule this
    /// translation has (the Qwen3.5 lineage, Qwen3-Omni), computed as the
    /// engine's input processor computes them on the path this wire bypasses
    /// (the `mrope` module) and shipped in the request's position slots.
    Computed(PositionRule),
    /// A checkpoint of a family with a rule whose launcher shipped no layout
    /// facts: the rule cannot run, and a request of this family must never
    /// reach the engine with empty position slots (its executor would take
    /// 1-D positions without a word), so every multimodal item is refused.
    Unavailable(RuleFamily),
    /// The grid feeds MRoPE positions by a rule this wire does not have
    /// (another MRoPE family, or a model not known either way): an item that
    /// carries one is refused, since a 1-D fallback would silently degrade
    /// grounding.
    Positions,
    /// The grid only describes the patch layout: the language model's rotary
    /// positions are 1-D (Muse Spark's `rope_type: default`), so the item
    /// passes through as the engine expects it.
    PatchLayout,
}

impl GridTensors {
    /// From the facts a TokenSpeed engine declares at its handshake (a subset
    /// of the facts a launcher hands the Rust servicer: the three layout
    /// facts, none of the Omni clock, so a Qwen3-Omni engine's items are
    /// refused by name on this path until the handshake carries the clock);
    /// an engine that declares nothing keeps the conservative reading
    /// ([`Self::Positions`]).
    pub fn declared(ready: &EngineCoreReadyResponse) -> Self {
        Self::for_model(
            &ready.architectures,
            ready.model_type.as_deref().unwrap_or_default(),
            ready.mrope_positions,
            PositionFacts {
                spatial_merge_size: ready.spatial_merge_size,
                image_token_id: ready.image_token_id,
                video_token_id: ready.video_token_id,
                ..PositionFacts::default()
            },
        )
    }

    /// From the launcher's model facts: the checkpoint's `architectures` and
    /// `model_type` (the engine's own dispatch picks the family's rule by
    /// them, [`RuleFamily::of`]), its `mrope_positions` reading of the text
    /// rope config (`Some(false)` is a patch layout; `Some(true)`, and `None`
    /// for a launcher that does not say, keep the conservative reading), and
    /// the `facts` the rule reads (without the ones it needs, a family's
    /// multimodal items are refused outright). The family comes first: a
    /// checkpoint with a rule takes it whatever `mrope_positions` says (a
    /// `Some(false)` there would otherwise ship empty position slots, which
    /// the engine fills with 1-D positions), and the reading decides only the
    /// families without a rule.
    pub fn for_model(
        architectures: &[String],
        model_type: &str,
        mrope_positions: Option<bool>,
        facts: PositionFacts,
    ) -> Self {
        if let Some(family) = RuleFamily::of(architectures, model_type) {
            return family
                .rule(facts)
                .map_or(Self::Unavailable(family), Self::Computed);
        }
        match mrope_positions {
            Some(false) => Self::PatchLayout,
            Some(true) | None => Self::Positions,
        }
    }
}

/// What the translation of a request reads of its connection: the model's
/// reading of a grid, the prompt bound and what the ranks declared at their
/// handshakes.
pub(crate) struct TokenSpeedConnection<'a> {
    /// What a multimodal item's grid tensors are: the inputs of a position
    /// table computed here, of one this wire cannot derive (refused), or a
    /// patch layout that passes ([`GridTensors`]).
    pub(crate) grid_tensors: GridTensors,
    /// The bound the prompt admission applies ([`admit_prompt`]): the context
    /// window the scheduler reported at the handshake, where an empty prompt,
    /// or one that fills the window, is refused before it reaches the
    /// scheduler; `0` bounds no prompt from above (a scheduler that reported
    /// no window, or one that cuts a long prompt down itself).
    pub(crate) max_model_len: u64,
    /// How the connected attention data-parallel ranks are reached
    /// ([`RankIndices`]), which places the request as the engine's own
    /// dispatcher would ([`rendezvous_rank`]).
    pub(crate) ranks: &'a RankIndices,
    /// Which logprob columns every connected rank reports beside the sampled
    /// tokens' ([`LogprobColumns`]): a request for prompt logprobs or top-k
    /// candidates goes on when every rank declares the column and is refused
    /// otherwise, rather than answered short.
    pub(crate) logprobs: LogprobColumns,
    /// The connection's note of a pin's yield to a room, logged at WARN once
    /// and at DEBUG after.
    pub(crate) yields: &'a PinYieldNote,
}

/// Translate a TokenSpeed proto `GenerateRequest` into the wire
/// `TokenizedGenerateReqInput` for the connection it goes out on
/// ([`TokenSpeedConnection`]). ZMQ mode requires pre-tokenized input (SMG
/// tokenizes upstream).
///
/// The disaggregation fields ride as the Python servicer forwards them: the
/// prefill/decode rendezvous (`kv_bootstrap_info`) onto the request's
/// bootstrap slots, an EPD request's per-item encode rendezvous
/// (`encode_bootstrap_info`) onto each named item, and an item without an
/// `encoder_input` keeps its metadata with no feature when its embedding
/// arrives out of band (an encode worker's, or the prefill side's KV).
pub(crate) fn translate_request_tokenspeed_for(
    req: tokenspeed_proto::GenerateRequest,
    connection: &TokenSpeedConnection<'_>,
) -> Result<TokenizedGenerateReqInput, String> {
    // This role has no upstream timestamp on its proto. Start its engine
    // statistics at local translation entry, before admission and dispatch.
    let created_time = unix_seconds(SystemTime::now());
    let &TokenSpeedConnection {
        grid_tensors,
        max_model_len,
        ranks,
        logprobs,
        yields,
    } = connection;
    let mut input_ids = match req.tokenized {
        Some(tokenized) => tokenized.input_ids,
        None => {
            return Err("ZMQ mode requires pre-tokenized input; no input provided".to_string());
        }
    };
    // PD: the gateway sends the same rendezvous to both sides; the engine
    // keys the transfer on the room and reaches the prefill's bootstrap
    // server at host:port. The Python servicer's rule: an empty host is
    // None, the port and the room ride as given.
    let (bootstrap_host, bootstrap_port, bootstrap_room) = match req.kv_bootstrap_info {
        Some(info) => (
            (!info.bootstrap_host.is_empty()).then_some(info.bootstrap_host),
            Some(info.bootstrap_port),
            Some(info.bootstrap_room),
        ),
        None => (None, None, None),
    };
    let data_parallel_rank = match rendezvous_rank(
        bootstrap_room,
        req.data_parallel_rank,
        ranks.len(),
        ranks.is_decode(),
        &req.request_id,
        yields,
    )? {
        Some(rank) => Some(ranks.index_of(rank).ok_or_else(|| {
            format!("no connected attention data-parallel rank {rank} to place the request on")
        })?),
        None => None,
    };
    let (input_ids_unpadded, mut multimodal_inputs) = match req.mm_inputs {
        Some(mm) => {
            let (unpadded, inputs) =
                translate_tokenspeed_multimodal(mm, &mut input_ids, grid_tensors)?;
            (Some(unpadded), Some(inputs))
        }
        None => (None, None),
    };
    // EPD: per-item encode->prefill rendezvous, attached onto its item so it
    // rides with the item through the engine (the gateway splits the media
    // one item per encode request, so `item_index` indexes the items 1:1).
    if let Some(encode) = req.encode_bootstrap_info {
        let Some(mm) = multimodal_inputs.as_mut() else {
            return Err(
                "GenerateRequest.encode_bootstrap_info present but mm_inputs is missing; \
                        bootstrap info describes items that must be in mm_inputs"
                    .to_string(),
            );
        };
        let n_items = mm.mm_items.len();
        for entry in encode.items {
            let Some(item) = usize::try_from(entry.item_index)
                .ok()
                .and_then(|index| mm.mm_items.get_mut(index))
            else {
                return Err(format!(
                    "EPD encode bootstrap item_index {} out of range for {n_items} mm item(s)",
                    entry.item_index
                ));
            };
            item.encode_handshake = Some(EncodeHandshake {
                bootstrap_host: entry.bootstrap_host,
                bootstrap_port: entry.bootstrap_port,
                bootstrap_room: entry.bootstrap_room,
            });
        }
    }
    // An item without a feature is one whose embedding this worker never
    // computes: an EPD prefill's item (the encode worker named by its
    // handshake ships it) or a decode side's item (the KV comes from the
    // prefill, the item's metadata keeps the prompt the same on both
    // sides). The translator cannot tell the prefill side apart (the
    // rendezvous rides on both sides), so a disaggregated request passes the
    // item on either side, as the Python servicer does; the gateway sends the
    // pixel-free clone to the decode side only. An aggregated request has
    // nowhere else to get it from.
    if let Some(mm) = multimodal_inputs.as_ref() {
        for (index, item) in mm.mm_items.iter().enumerate() {
            if item.feature.is_none() && item.encode_handshake.is_none() && bootstrap_room.is_none()
            {
                return Err(format!(
                    "multimodal item {index} carried no encoder_input: an item without one \
                     needs an encode bootstrap entry (its embedding arrives from an encode \
                     worker) or a request with kv_bootstrap_info (its KV arrives from the \
                     prefill side)"
                ));
            }
        }
    }
    // The prompt as the scheduler will hold it (the multimodal translation
    // keeps its length). The engine's own bound on the prompt lives in the
    // frontend this wire bypasses; its scheduler admits any length and clamps
    // the output budget, so the window is judged here as on every wire. An
    // unset `max_new_tokens` stays unset: the scheduler caps it at the
    // remaining context itself.
    admit_prompt(input_ids.len(), max_model_len)?;
    // Beside the sampled token's logprob, TokenSpeed reports top-k candidates
    // (`top_logprobs_num > 1`) and prompt logprobs (`logprob_start_len >=
    // 0`) where its handshake declares their columns; an engine that does not
    // gets neither, and no engine reports selected-token logprobs
    // (`token_ids_logprob`). What cannot be answered is refused rather than
    // returned short. A bare `logprobs: true` (count 0/1) is the plain
    // sampled-token logprob, wired end-to-end via `return_logprob`.
    if req.top_logprobs_num > 1 && !logprobs.top {
        return Err("top_logprobs are not supported over the TokenSpeed ZMQ backend".to_string());
    }
    let logprob_start_len = req.logprob_start_len.unwrap_or(-1);
    if logprob_start_len >= 0 && !logprobs.prompt {
        return Err(
            "prompt logprobs are not supported over the TokenSpeed ZMQ backend".to_string(),
        );
    }
    if !req.token_ids_logprob.is_empty() {
        return Err(
            "selected-token logprobs (token_ids_logprob) are not supported over the TokenSpeed \
             ZMQ backend"
                .to_string(),
        );
    }
    Ok(TokenizedGenerateReqInput {
        rid: req.request_id,
        created_time,
        input_ids,
        sampling_params: req
            .sampling_params
            .map(translate_sampling_tokenspeed)
            .unwrap_or_else(|| {
                let mut params = TokenSpeedSamplingParams::default();
                params.normalize();
                params
            }),
        return_logprob: req.return_logprob,
        logprob_start_len,
        top_logprobs_num: if req.top_logprobs_num > 1 {
            req.top_logprobs_num.unsigned_abs()
        } else {
            0
        },
        stream: req.stream,
        input_ids_unpadded,
        multimodal_inputs,
        bootstrap_host,
        bootstrap_port,
        bootstrap_room,
        data_parallel_rank,
        // Unused fields retain the engine's declared defaults.
        ..TokenizedGenerateReqInput::default()
    })
}

fn unix_seconds(now: SystemTime) -> f64 {
    // Clock failure affects statistics only, never request admission. Zero is
    // the engine's existing sentinel for an unavailable wall-clock origin.
    now.duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

/// Which logprob columns the connected engines report beside the sampled
/// tokens', read off their declared output layouts: every engine must declare
/// a column for the request to ask for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LogprobColumns {
    /// Prompt logprobs.
    pub(crate) prompt: bool,
    /// Each new token's top-k candidates.
    pub(crate) top: bool,
}

impl LogprobColumns {
    /// The columns every one of `engines` declares.
    pub(crate) fn of(engines: &[ConnectedEngine]) -> Self {
        let layouts: Vec<SlimOutputLayout> = engines
            .iter()
            .map(|engine| SlimOutputLayout::declared(&engine.ready_response.positional_layouts))
            .collect();
        Self {
            prompt: !layouts.is_empty()
                && layouts
                    .iter()
                    .all(SlimOutputLayout::carries_prompt_logprobs),
            top: !layouts.is_empty() && layouts.iter().all(SlimOutputLayout::carries_top_logprobs),
        }
    }
}

/// How the attention data-parallel ranks are reached over the direct wire:
/// the engine index (the ZMQ identity the connector pins a request by) of
/// each rank, in rank order, read off the ranks' own handshakes rather than
/// the order they connected in. The decode side's receiver looks the KV up
/// on the prefill rank of the room's residue, so a request placed by
/// residue must reach the rank the engine itself numbers that way; a
/// mismatch would be a silent transfer miss. A group whose handshakes do
/// not declare distinct ranks (an engine that sends none reads 0 on every
/// one) is reached by its indices in order, which the headless launch
/// numbers 0..n in rank order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RankIndices {
    indices: Vec<u32>,
    /// Whether every rank declared itself a decode engine, which takes a
    /// disaggregated request on the rank it is pinned to ([`rendezvous_rank`]).
    decode: bool,
}

impl RankIndices {
    /// The ranks behind `engines`, each read at its handshake.
    pub(crate) fn of(engines: &[ConnectedEngine]) -> Self {
        let decode = !engines.is_empty()
            && engines.iter().all(|engine| {
                declared_worker_type(&engine.ready_response) == Some(WorkerType::Decode)
            });
        let mut declared: Vec<(u32, u32)> = engines
            .iter()
            .filter_map(|engine| {
                Some((
                    engine.ready_response.data_parallel_rank,
                    engine.engine_id.engine_index()?,
                ))
            })
            .collect();
        declared.sort_unstable();
        let permutation = declared.len() == engines.len()
            && declared
                .iter()
                .enumerate()
                .all(|(rank, (declared_rank, _))| u32::try_from(rank) == Ok(*declared_rank));
        if permutation {
            return Self {
                indices: declared.into_iter().map(|(_, index)| index).collect(),
                decode,
            };
        }
        let mut indices: Vec<u32> = engines
            .iter()
            .filter_map(|engine| engine.engine_id.engine_index())
            .collect();
        indices.sort_unstable();
        Self { indices, decode }
    }

    /// The indices in rank order, as given, of an engine that is not a
    /// decode engine.
    #[cfg(test)]
    pub(crate) fn new(indices_by_rank: Vec<u32>) -> Self {
        Self {
            indices: indices_by_rank,
            decode: false,
        }
    }

    /// The indices in rank order, as given, of a decode engine.
    #[cfg(test)]
    pub(crate) fn decode(indices_by_rank: Vec<u32>) -> Self {
        Self {
            indices: indices_by_rank,
            decode: true,
        }
    }

    /// How many ranks there are: the engine's `dp_size` for the residue.
    pub(crate) fn len(&self) -> usize {
        self.indices.len()
    }

    /// Whether the ranks are a decode engine's.
    pub(crate) fn is_decode(&self) -> bool {
        self.decode
    }

    /// The engine index that is rank `rank`, `None` past the last rank.
    pub(crate) fn index_of(&self, rank: u32) -> Option<u32> {
        self.indices.get(usize::try_from(rank).ok()?).copied()
    }
}

/// What the ranks of a connection declared at their handshakes, as its
/// generate path and its load report read it. A handshake is fixed for a
/// connection, so this is read once, when the connection is made.
#[derive(Debug)]
pub(crate) struct TokenSpeedHandshakes {
    pub(crate) can_tag_sessions: bool,
    /// Whether any rank takes generate requests; a disaggregated encode
    /// worker lists `encode` alone and runs no language model.
    pub(crate) takes_generate: bool,
    /// How the ranks are reached ([`RankIndices`]).
    pub(crate) ranks: RankIndices,
    /// Encode destinations in the order a bootstrap room selects them.
    pub(crate) encoders: Vec<EngineId>,
    /// The logprob columns every rank reports ([`LogprobColumns`]).
    pub(crate) logprobs: LogprobColumns,
    /// What a multimodal item's grid tensors are by the facts the first rank
    /// declared ([`GridTensors::declared`]), for a caller without the
    /// launcher's; no rank keeps the conservative reading.
    pub(crate) grid_tensors: GridTensors,
}

impl TokenSpeedHandshakes {
    /// Read off the handshakes of `engines`.
    pub(crate) fn declared(engines: &[ConnectedEngine]) -> Self {
        let ranks = RankIndices::of(engines);
        let takes_encode = |engine: &ConnectedEngine| {
            engine
                .ready_response
                .lists_request_kind(REQUEST_KIND_ENCODE)
        };
        // A registered encoder group consists entirely of encoders. A room
        // minted for a rank must follow its declared rank even if the ZMQ
        // identities are numbered in a different order. A mixed connection
        // still distributes unpinned rooms over its encode-capable engines.
        let encoders = if ranks.len() == engines.len() && engines.iter().all(takes_encode) {
            ranks
                .indices
                .iter()
                .copied()
                .map(EngineId::from_engine_index)
                .collect()
        } else {
            engines
                .iter()
                .filter(|engine| takes_encode(engine))
                .map(|engine| engine.engine_id.clone())
                .collect()
        };
        Self {
            can_tag_sessions: !engines.is_empty()
                && engines.iter().all(|engine| {
                    TokenSpeedProtocol::supports_cache_session_id(&engine.ready_response)
                }),
            takes_generate: engines
                .iter()
                .any(|engine| engine.ready_response.takes_generate()),
            ranks,
            encoders,
            logprobs: LogprobColumns::of(engines),
            grid_tensors: engines.first().map_or(GridTensors::Positions, |engine| {
                GridTensors::declared(&engine.ready_response)
            }),
        }
    }
}

/// The load of each rank of `ranks` that has one, numbered by rank:
/// `load_of` reads an engine's by its index. A rank worker reads its own
/// rank's entry, so the entries carry the number a pin reaches the rank by.
pub(crate) fn loads_by_rank(
    ranks: &RankIndices,
    load_of: impl Fn(u32) -> Option<SchedulerLoadSnapshot>,
) -> Vec<SchedulerLoadSnapshot> {
    (0..ranks.len())
        .filter_map(|rank| {
            let rank = u32::try_from(rank).ok()?;
            let mut load = load_of(ranks.index_of(rank)?)?;
            load.dp_rank = i32::try_from(rank).ok()?;
            Some(load)
        })
        .collect()
}

/// The attention data-parallel rank a request goes to, the engine's own
/// dispatch rule over `ranks` connected ranks (its data-parallel controller
/// and input processor, which the direct wire bypasses). A disaggregated
/// request (one with a `bootstrap_room`) goes to `room % ranks` on a prefill
/// engine, since the decode side's receiver locates the KV on the prefill
/// rank of that residue: a pin that disagrees yields, logged on `yields` (at
/// WARN once per connection, at DEBUG after), never refused. A `decode`
/// engine finds the prefill rank from the room on any of
/// its ranks, so it takes a disaggregated request on its pin, and on the
/// room's residue without one. An in-range pin is otherwise honoured and an
/// out-of-range one refused as the engine refuses it. A single rank takes
/// everything, pin or not, and `None` leaves an unpinned aggregated request
/// to the least-loaded selection.
pub(crate) fn rendezvous_rank(
    bootstrap_room: Option<i64>,
    pin: Option<i32>,
    ranks: usize,
    decode: bool,
    request_id: &str,
    yields: &PinYieldNote,
) -> Result<Option<u32>, String> {
    let Ok(ranks) = u32::try_from(ranks) else {
        return Ok(None);
    };
    if ranks <= 1 {
        return Ok(None);
    }
    let pinned = |pin: i32| match u32::try_from(pin) {
        Ok(rank) if rank < ranks => Ok(Some(rank)),
        _ => Err(format!(
            "data_parallel_rank must be in [0, {ranks}), got {pin}"
        )),
    };
    if let Some(room) = bootstrap_room {
        if let (true, Some(pin)) = (decode, pin) {
            return pinned(pin);
        }
        let rank = u32::try_from(room.rem_euclid(i64::from(ranks))).unwrap_or(0);
        if let Some(pin) = pin {
            if u32::try_from(pin).ok() != Some(rank) {
                yields.log(request_id, pin, room, ranks);
            }
        }
        return Ok(Some(rank));
    }
    match pin {
        None => Ok(None),
        Some(pin) => pinned(pin),
    }
}

/// Map the proto multimodal payload onto the TokenSpeed wire structs, doing
/// the work the engine's `InputProcessor` does on other transports but the
/// msgpack path bypasses: derive each item's pad value from its content hash
/// and substitute it into the placeholder ranges of `input_ids`, and, for a
/// family whose rule this wire has, compute the MRoPE position table from the
/// original ids and the items' grids ([`mrope`]). Returns the original ids
/// (for `input_ids_unpadded`, which detokenization reads) and the wire
/// payload.
pub(crate) fn translate_tokenspeed_multimodal(
    mm: tokenspeed_proto::MultimodalInputs,
    input_ids: &mut [u32],
    grid_tensors: GridTensors,
) -> Result<(Vec<u32>, TokenSpeedWireMmInputs), String> {
    if mm.items.is_empty() {
        return Err("multimodal payload carried no items".to_string());
    }
    let rule = match grid_tensors {
        GridTensors::Computed(rule) => Some(rule),
        GridTensors::Unavailable(family) => {
            return Err(format!(
                "multimodal items of this model need its MRoPE position table, which the \
                 launcher's model facts ({}) did not provide; the engine would take 1-D \
                 positions silently, so the request is refused",
                family.needs()
            ));
        }
        GridTensors::Positions | GridTensors::PatchLayout => None,
    };
    let unpadded = input_ids.to_vec();
    let mut im_token_id = None;
    let mut video_token_id = None;
    let mut mm_items = Vec::with_capacity(mm.items.len());
    let mut rule_inputs = Vec::with_capacity(mm.items.len());
    for item in mm.items {
        // The proto and engine modality enums disagree (proto: AUDIO=2,
        // VIDEO=3; engine: VIDEO=2, AUDIO=3) — translate, never pass through.
        // Unknown values are rejected, mirroring the gRPC servicer's
        // `_modality_from_proto`.
        let (modality, hash, pad_value) = mm_item_identity(&item)?;
        let offsets = mm_item_offsets(&item.placeholders)?;
        for &(start, end) in &offsets {
            let (start, end) = (start as usize, end as usize);
            if end >= input_ids.len() {
                return Err(format!(
                    "multimodal placeholder [{start}, {end}] exceeds the {} prompt tokens",
                    input_ids.len()
                ));
            }
            for id in &mut input_ids[start..=end] {
                *id = pad_value;
            }
        }
        match modality {
            TokenSpeedWireModality::Image => {
                im_token_id = im_token_id.or(item.placeholder_token_id);
            }
            TokenSpeedWireModality::Video => {
                video_token_id = video_token_id.or(item.placeholder_token_id);
            }
            TokenSpeedWireModality::Audio => {}
        }

        // No `encoder_input`: the embedding arrives out of band (the caller
        // checks that it does, once the request's rendezvous fields are read).
        let feature = item.encoder_input.map(wire_tensor_tokenspeed).transpose()?;
        // The position rule reads an item's grid rows, and the Omni rule a
        // video's clock, off the same tensors the engine reads them from,
        // before they join the wire payload.
        let grid = match rule {
            // The Omni rule reads the modality's own grid, as the engine's
            // `_omni_media_segments` does (an image item's `video_grid_thw`
            // is not its grid); the Qwen3.5 rule the first key an item
            // carries, image before video, as the engine's fast path does.
            Some(PositionRule::Qwen3Omni(_)) => match GridKind::of_modality(modality) {
                Some(kind) => item
                    .model_specific_tensors
                    .get(kind.key())
                    .map(|tensor| grid_rows(kind.key(), tensor).map(|rows| (kind, rows)))
                    .transpose()?,
                None => None,
            },
            Some(PositionRule::Qwen35(_)) => GridKind::KEYS
                .iter()
                .find_map(|(key, kind)| {
                    item.model_specific_tensors
                        .get(*key)
                        .map(|tensor| grid_rows(key, tensor).map(|rows| (*kind, rows)))
                })
                .transpose()?,
            None => None,
        };
        let (seconds, audio_in_video) = match rule {
            Some(rule) if rule.reads_video_timing() => (
                item.model_specific_tensors
                    .get("video_second_per_grid")
                    .map(|tensor| seconds_per_grid("video_second_per_grid", tensor))
                    .transpose()?,
                item.model_specific_tensors
                    .get("use_audio_in_video")
                    .map(|tensor| flag_set("use_audio_in_video", tensor))
                    .transpose()?
                    .unwrap_or(false),
            ),
            _ => (None, false),
        };
        rule_inputs.push((grid, seconds, audio_in_video));
        let mut model_specific_data = BTreeMap::new();
        for (name, tensor) in item.model_specific_tensors {
            model_specific_data.insert(name, wire_tensor_tokenspeed(tensor)?);
        }
        // An MRoPE family this translation has no position rule for (the
        // engine's InputProcessor, bypassed here, is the only other place
        // that computes one), where shipping nil silently degrades image
        // grounding to 1-D positions: the grid tensors are the tell; fail
        // loudly rather than succeed wrong. A model whose grid only lays out
        // the patches (`GridTensors::PatchLayout`) keeps 1-D positions, and
        // its items pass.
        for key in ["image_grid_thw", "video_grid_thw"] {
            if grid_tensors == GridTensors::Positions && model_specific_data.contains_key(key) {
                return Err(format!(
                    "multimodal item carries {key:?}: MRoPE position tensors of this model are \
                     not derivable over the TokenSpeed ZMQ wire (the Qwen3.5 lineage's and \
                     Qwen3-Omni's are); use the gRPC transport for this model"
                ));
            }
        }
        mm_items.push(TokenSpeedWireMmItem {
            modality,
            hash,
            pad_value,
            offsets,
            feature,
            model_specific_data,
            encode_handshake: None,
        });
    }
    let (mrope_positions, mrope_position_delta, mrope_position_delta_scalar) = match rule {
        Some(rule) => {
            let items: Vec<GridItem<'_>> = rule_inputs
                .into_iter()
                .zip(&mm_items)
                .map(
                    |((grid, seconds_per_grid, audio_in_video), item)| GridItem {
                        modality: item.modality,
                        grid,
                        offsets: &item.offsets,
                        seconds_per_grid,
                        audio_in_video,
                    },
                )
                .collect();
            let table = rule.positions(&unpadded, &items)?;
            (Some(table.positions), Some(table.delta), Some(table.scalar))
        }
        None => {
            // Surface the position-tensor gap in the gateway's own logs (once
            // per process): a model outside the computed families receives no
            // mrope_positions on this wire.
            static MROPE_POSITIONS_NOTE: std::sync::Once = std::sync::Once::new();
            MROPE_POSITIONS_NOTE.call_once(|| {
                warn!(
                    "TokenSpeed ZMQ multimodal requests of this model carry no mrope_positions; \
                     a model that requires them falls back to 1-D positions engine-side"
                );
            });
            (None, None, None)
        }
    };
    Ok((
        unpadded,
        TokenSpeedWireMmInputs {
            mm_items,
            im_token_id,
            video_token_id,
            mrope_positions,
            mrope_position_delta,
            mrope_position_delta_scalar,
        },
    ))
}

/// A multimodal item's wire identity: its modality (the proto and engine
/// enums disagree, so it is translated, never passed through; an unknown value
/// is refused as the gRPC servicer's `_modality_from_proto` refuses it), its
/// hash (the u64 little-endian fold of the leading content-hash bytes, the
/// fold the gRPC servicer applies with `int.from_bytes(content_hash[:8],
/// "little")`, so an item hashes identically on both transports) and the pad
/// value the engine derives from the hash.
fn mm_item_identity(
    item: &tokenspeed_proto::MultimodalItem,
) -> Result<(TokenSpeedWireModality, u64, u32), String> {
    let modality = match item.modality() {
        common::Modality::Image => TokenSpeedWireModality::Image,
        common::Modality::Video => TokenSpeedWireModality::Video,
        common::Modality::Audio => TokenSpeedWireModality::Audio,
        common::Modality::Unspecified => {
            return Err("multimodal item carried an unspecified modality".to_string());
        }
    };
    if item.content_hash.is_empty() {
        return Err(
            "multimodal item carried no content hash; the engine pad value derives from it"
                .to_string(),
        );
    }
    let mut hash_bytes = [0u8; 8];
    for (dst, src) in hash_bytes.iter_mut().zip(item.content_hash.iter()) {
        *dst = *src;
    }
    let hash = u64::from_le_bytes(hash_bytes);
    Ok((modality, hash, mm_pad_value(modality, hash)))
}

/// An item's placeholder spans as the engine's inclusive `offsets`; an item
/// without placeholders, or a placeholder of length 0, is refused as the gRPC
/// servicer refuses it. The spans are not checked against a prompt here: the
/// generate path checks them against its ids, an encode request has none.
fn mm_item_offsets(
    placeholders: &[tokenspeed_proto::PlaceholderRange],
) -> Result<Vec<(u64, u64)>, String> {
    if placeholders.is_empty() {
        return Err("multimodal item carried no placeholders".to_string());
    }
    placeholders
        .iter()
        .map(|placeholder| {
            if placeholder.length == 0 {
                return Err("multimodal placeholder length must be > 0".to_string());
            }
            let start = u64::from(placeholder.offset);
            Ok((start, start + u64::from(placeholder.length) - 1))
        })
        .collect()
}

/// The encode worker's own rendezvous, which every encode request names: the
/// worker hosts the transfer the prefill side pulls the embedding from, at
/// its host and `--disaggregation-bootstrap-port` (the gRPC servicer fills
/// them the same way, from the launch).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeRendezvous {
    pub bootstrap_host: String,
    pub bootstrap_port: i32,
}

/// Translate an `Encode` RPC into the encode worker's wire request, with the
/// gRPC servicer's rules: `mm_inputs` is required and carries exactly one
/// item with exactly one room assignment (the engine's request names one
/// room), the item's feature is required (the worker runs the tower on it;
/// SHM and remote payloads are refused as on the generate path), its hash,
/// pad value and offsets are the generate path's. An empty request id is
/// refused rather than invented: the id names the request in the worker's
/// log and nothing answers it.
pub fn translate_encode_request(
    req: smg_grpc_client::tokenspeed_encoder_proto::EncodeRequest,
    rendezvous: &EncodeRendezvous,
) -> Result<TokenSpeedEncodeRequest, String> {
    if req.request_id.is_empty() {
        return Err("request_id is required".to_string());
    }
    let Some(mm) = req.mm_inputs else {
        return Err("EncodeRequest.mm_inputs is required".to_string());
    };
    if mm.items.len() != 1 || req.items.len() != 1 {
        return Err(
            "EncodeRequest must contain exactly one mm item and one room assignment".to_string(),
        );
    }
    let bootstrap_room = req.items[0].bootstrap_room;
    let mut items = Vec::with_capacity(1);
    for item in mm.items {
        let (modality, hash, pad_value) = mm_item_identity(&item)?;
        let offsets = mm_item_offsets(&item.placeholders)?;
        let Some(encoder_input) = item.encoder_input else {
            return Err("encode MultimodalItem carried no encoder_input".to_string());
        };
        let feature = Some(wire_tensor_tokenspeed(encoder_input)?);
        let mut model_specific_data = BTreeMap::new();
        for (name, tensor) in item.model_specific_tensors {
            model_specific_data.insert(name, wire_tensor_tokenspeed(tensor)?);
        }
        items.push(TokenSpeedWireMmItem {
            modality,
            hash,
            pad_value,
            offsets,
            feature,
            model_specific_data,
            encode_handshake: None,
        });
    }
    Ok(TokenSpeedEncodeRequest {
        request_id: req.request_id,
        bootstrap_host: rendezvous.bootstrap_host.clone(),
        bootstrap_port: rendezvous.bootstrap_port,
        bootstrap_room,
        items,
    })
}

/// Convert an inline proto tensor to the wire `(dtype, shape, data)` tuple,
/// viewing the request's bytes rather than copying them: a tensor of the
/// auxiliary size then travels to the engine as a frame sharing that view.
/// SHM/remote payloads never reach this translate: ZMQ assembly runs with SHM
/// disabled and RDMA staging off. The mock worker reads a request's tensors
/// through it too, so it refuses exactly the tensors this wire refuses.
pub fn wire_tensor_tokenspeed(tensor: tokenspeed_proto::TensorData) -> Result<WireTensor, String> {
    let bytes = match tensor.payload {
        Some(tokenspeed_proto::tensor_data::Payload::Inline(bytes)) => bytes,
        Some(_) => {
            return Err(
                "ZMQ multimodal requires inline tensor payloads; got a SHM/remote handle"
                    .to_string(),
            );
        }
        None => return Err("multimodal tensor carried no payload".to_string()),
    };
    let shape: Vec<usize> = tensor.shape.iter().map(|&d| d as usize).collect();
    // The engine views raw bytes as the named dtype, and a malformed frame is
    // silently dropped engine-side (no terminal frame back) — so a byte-count
    // mismatch must fail here, where the client still gets an error.
    if let Some(width) = tensor_dtype_width(&tensor.dtype) {
        let numel =
            checked_numel(&shape).ok_or_else(|| "multimodal tensor shape overflows".to_string())?;
        if numel * width != bytes.len() {
            return Err(format!(
                "multimodal tensor byte length {} does not match dtype {:?} shape {:?}",
                bytes.len(),
                tensor.dtype,
                tensor.shape
            ));
        }
    }
    Ok(WireTensor::from_raw_bytes(tensor.dtype, shape, bytes))
}

/// Byte width of the wire dtypes the gateway emits; `None` for dtypes we do
/// not recognize (passed through unvalidated rather than rejected). The mock
/// worker reads an SHM handle's byte length with it.
pub fn tensor_dtype_width(dtype: &str) -> Option<usize> {
    match dtype {
        "float64" | "int64" | "uint64" => Some(8),
        "float32" | "int32" | "uint32" => Some(4),
        "bfloat16" | "float16" | "int16" | "uint16" => Some(2),
        "uint8" | "int8" | "bool" => Some(1),
        _ => None,
    }
}

/// Map TokenSpeed proto sampling params onto the wire `SamplingParams`, in the
/// normalized form: the engine skips its decode-time re-derivation once
/// `is_normalized` is set, so [`TokenSpeedSamplingParams::normalize`] resolves
/// the derived fields (top_k sentinel, greedy collapse) before encoding.
///
/// String `stop` sequences are not forwarded — the token-only engine cannot
/// match them; the router-side stop decoder trims them from the text instead.
pub(crate) fn translate_sampling_tokenspeed(
    sp: tokenspeed_proto::SamplingParams,
) -> TokenSpeedSamplingParams {
    let mut params = TokenSpeedSamplingParams {
        max_new_tokens: sp.max_new_tokens,
        stop_token_ids: (!sp.stop_token_ids.is_empty()).then_some(sp.stop_token_ids),
        temperature: f64::from(sp.temperature.unwrap_or(1.0)),
        top_p: f64::from(sp.top_p.unwrap_or(1.0)),
        // The proto keeps the API convention `-1` = "all tokens" (and unset);
        // `normalize` resolves it to the engine's disabled sentinel.
        top_k: sp.top_k.unwrap_or(-1),
        min_p: f64::from(sp.min_p.unwrap_or(0.0)),
        frequency_penalty: f64::from(sp.frequency_penalty.unwrap_or(0.0)),
        presence_penalty: f64::from(sp.presence_penalty.unwrap_or(0.0)),
        repetition_penalty: f64::from(sp.repetition_penalty.unwrap_or(1.0)),
        min_new_tokens: sp.min_new_tokens,
        ignore_eos: sp.ignore_eos,
        skip_special_tokens: sp.skip_special_tokens,
        spaces_between_special_tokens: sp.spaces_between_special_tokens,
        no_stop_trim: sp.no_stop_trim,
        seed: sp.sampling_seed,
        // Proto `0` means unspecified; TokenSpeed expects at least one sample.
        // n>1 is fanned out before translation, so this is always 1 on the wire.
        n: sp.n.max(1),
        logit_bias: (!sp.logit_bias.is_empty()).then(|| {
            sp.logit_bias
                .into_iter()
                .map(|(token, bias)| (token, f64::from(bias)))
                .collect()
        }),
        ..TokenSpeedSamplingParams::default()
    };
    apply_tokenspeed_constraint(&mut params, sp.constraint);
    params.normalize();
    params
}

/// Map the proto structured-output `constraint` oneof onto the wire's dedicated
/// fields. The oneof is single-valued, so at most one field is set; the rest
/// stay `None`.
pub(crate) fn apply_tokenspeed_constraint(
    params: &mut TokenSpeedSamplingParams,
    constraint: Option<tokenspeed_proto::sampling_params::Constraint>,
) {
    use tokenspeed_proto::sampling_params::Constraint;
    match constraint {
        Some(Constraint::JsonSchema(schema)) => params.json_schema = Some(schema),
        Some(Constraint::Regex(regex)) => params.regex = Some(regex),
        Some(Constraint::EbnfGrammar(grammar)) => params.ebnf = Some(grammar),
        Some(Constraint::StructuralTag(tag)) => params.structural_tag = Some(tag),
        None => {}
    }
}

/// The request's constraint as the shared refusal reads it
/// ([`crate::structured_outputs::refuse_unenforceable_constraint`]): the
/// proto `constraint` one-of by kind, with its text.
pub(crate) fn constraint_ref(sp: &tokenspeed_proto::SamplingParams) -> Option<ConstraintRef<'_>> {
    use tokenspeed_proto::sampling_params::Constraint;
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
    sp: &mut tokenspeed_proto::SamplingParams,
    support: StructuredOutputsSupport,
) {
    let schema =
        crate::structured_outputs::answer_schema_in_place_of_tag(constraint_ref(sp), support);
    if let Some(schema) = schema {
        sp.constraint = Some(tokenspeed_proto::sampling_params::Constraint::JsonSchema(
            schema,
        ));
    }
}

/// The words of an engine abort whose reason does not travel the wire: an
/// engine that declares no finish-detail columns, or an abort the engine
/// published without any.
pub(crate) const BARE_ENGINE_ABORT: &str =
    "the engine aborted the request (its reason stays in the engine's log on this wire)";

/// The status an engine `abort` finish ends the stream with, as the engine's
/// Python servicer answers the same finish: a status the engine attached goes
/// through the shared table with the engine's words; an abort without one is
/// internal, with the engine's words when the wire carries them and
/// [`BARE_ENGINE_ABORT`] when it does not. The caller's own abort never comes
/// this way: it is answered from the parked completion
/// ([`FrontendFinish::complete_aborted`](crate::FrontendFinish::complete_aborted)).
pub(crate) fn engine_abort(status: Option<u16>, message: Option<String>) -> tonic::Status {
    engine_abort_status(
        status,
        message.unwrap_or_else(|| BARE_ENGINE_ABORT.to_string()),
    )
}

/// Normalize a TokenSpeed wire finish-reason string into the canonical set the
/// gateway's response layer exact-matches (`stop`, `length`, `abort`, `error`) —
/// the same set the vLLM path emits via
/// [`finish_reason_str`](crate::vllm::finish_reason_str). TokenSpeed emits
/// `stop`/`length`/`abort`; an unknown value falls back to `stop` with a warning
/// so a non-canonical string never mis-renders downstream.
pub(crate) fn normalize_finish_reason(reason: &str) -> &'static str {
    match reason {
        "stop" => "stop",
        "length" => "length",
        "abort" => "abort",
        "error" => "error",
        other => {
            tracing::warn!(
                finish_reason = other,
                "unknown TokenSpeed finish_reason; defaulting to \"stop\""
            );
            "stop"
        }
    }
}

#[cfg(test)]
mod tests {
    use engine_zmq_client::mock_engine::default_ready_response;
    use openai_protocol::worker::RuntimeType;

    use super::*;
    use crate::test_support::{connected_pair, two_logprob_chunks_then_the_complete};

    fn cache_ready() -> EngineCoreReadyResponse {
        let mut ready = default_ready_response();
        let fields = "rid http_worker_ipc input_text input_ids sampling_params return_logprob logprob_start_len top_logprobs_num token_ids_logprob stream input_embeds session_params custom_logit_processor return_hidden_states created_time bootstrap_host bootstrap_port bootstrap_room input_multi_ids input_extra_infos input_ids_unpadded multimodal_inputs validation_error data_parallel_rank cache_session_id";
        ready.positional_layouts.insert(
            "TokenizedGenerateReqInput".into(),
            fields.split_whitespace().map(str::to_owned).collect(),
        );
        ready.positional_layouts.insert(
            "ControlReplySlim".into(),
            ["call_id", "success", "message", "engine_index"]
                .map(str::to_owned)
                .to_vec(),
        );
        ready
    }

    #[test]
    fn request_clock_uses_fractional_unix_seconds_and_falls_back_to_zero() {
        use std::time::Duration;

        assert_eq!(
            unix_seconds(UNIX_EPOCH + Duration::from_millis(1_234)),
            1.234
        );
        assert_eq!(unix_seconds(UNIX_EPOCH), 0.0);
        assert_eq!(unix_seconds(UNIX_EPOCH - Duration::from_secs(1)), 0.0);
    }

    #[test]
    fn mixed_session_capabilities_keep_ordinary_generation_available() {
        use engine_zmq_client::EngineId;

        let ranks = [default_ready_response(), cache_ready()]
            .into_iter()
            .enumerate()
            .map(|(i, ready_response)| ConnectedEngine {
                engine_id: EngineId::from_engine_index(i as u32),
                ready_response,
            })
            .collect::<Vec<_>>();
        let declared = TokenSpeedHandshakes::declared(&ranks);
        assert!(declared.takes_generate);
        assert!(!declared.can_tag_sessions);
    }

    #[tokio::test]
    async fn parent_add_follows_the_idle_child_hint_without_waiting_for_its_reply() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::tokenspeed::{output::BatchTokenIDOutSlim, request::TokenSpeedRequestType},
        };

        use crate::test_support::connected_pair_declaring;

        let (client, engine, _dir) =
            connected_pair_declaring(RuntimeType::TokenSpeed, cache_ready()).await;
        let (mut input, mut output) = engine.split();
        let child = TokenSpeedCacheSession::DemoteIdleChildren {
            id: "child",
            parent: Some("parent"),
        };
        let parent = TokenSpeedCacheSession::DemoteIdleChildren {
            id: "parent",
            parent: None,
        };
        let mut child_stream = client
            .generate_tokenspeed_with_session(ts_tokenized_req(Default::default()), Some(child))
            .await
            .unwrap();
        let read_add = |frames: &[bytes::Bytes], rid: &str, owner: &str| {
            assert_eq!(
                TokenSpeedRequestType::from_frame(&frames[0]),
                Some(TokenSpeedRequestType::Add)
            );
            let fields = engine_zmq_client::codec::decode_value(&frames[1]).unwrap();
            assert_eq!(fields[1].as_str(), Some(rid));
            assert_eq!(fields[25].as_str(), Some(owner));
        };
        read_add(&input.recv_frames().await.unwrap(), "r1", "child");
        let done = BatchTokenIDOutSlim {
            rids: vec!["r1".into()],
            output_ids: vec![vec![2]],
            finished_reasons: vec!["length".into()],
            prompt_tokens: vec![3],
            completion_tokens: vec![1],
            cached_tokens: vec![0],
            output_token_logprobs_val: vec![vec![]],
            output_token_logprobs_idx: vec![vec![]],
            ..Default::default()
        };
        output
            .send_frames(vec![encode_msgpack(&done).unwrap().into()])
            .await
            .unwrap();
        while let Some(item) = child_stream.next().await {
            item.unwrap();
        }

        // Withhold the control reply: the parent must still reach the input socket.
        let parent_request = tokenspeed_proto::GenerateRequest {
            request_id: "r2".into(),
            ..ts_tokenized_req(Default::default())
        };
        let _parent_stream = tokio::time::timeout(
            std::time::Duration::from_secs(5),
            client.generate_tokenspeed_with_session(parent_request, Some(parent)),
        )
        .await
        .expect("parent submit waited for the control reply")
        .unwrap();
        let hint = input.recv_frames().await.unwrap();
        assert_eq!(
            TokenSpeedRequestType::from_frame(&hint[0]),
            Some(TokenSpeedRequestType::Control)
        );
        let (_, method, args): (i64, String, serde_json::Value) = decode_msgpack(&hint[1]).unwrap();
        assert_eq!(method, "demote_sessions");
        assert_eq!(
            args,
            serde_json::json!([{"session_ids":["child"],"ended":false}])
        );
        read_add(&input.recv_frames().await.unwrap(), "r2", "parent");
    }

    #[tokio::test]
    async fn tagged_admission_requires_a_worker_that_declares_the_field() {
        let (client, _engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;
        let result = client
            .generate_tokenspeed_with_session(
                ts_tokenized_req(Default::default()),
                Some(TokenSpeedCacheSession::Tag("s")),
            )
            .await;
        assert!(matches!(result, Err(status) if status.code() == tonic::Code::FailedPrecondition));
    }

    /// The translation under the mock scheduler's context window, one rank.
    fn translate_for(
        req: tokenspeed_proto::GenerateRequest,
        grid_tensors: GridTensors,
    ) -> Result<TokenizedGenerateReqInput, String> {
        translate_request_tokenspeed_for(
            req,
            &TokenSpeedConnection {
                grid_tensors,
                max_model_len: default_ready_response().max_model_len,
                ranks: &RankIndices::new(vec![0]),
                logprobs: LogprobColumns::default(),
                yields: &PinYieldNote::default(),
            },
        )
    }

    /// End-to-end over ipc:// for a TokenSpeed backend: the adapter frames a
    /// tagged `TokenizedGenerateReqInput`, and maps `BatchTokenIDOutSlim`
    /// batches back to vLLM-proto responses. The mock engine speaks the shared
    /// transport with raw frames (it decodes/encodes the TokenSpeed structs
    /// directly).
    #[tokio::test]
    async fn generate_e2e_translates_and_streams_tokenspeed() {
        use engine_zmq_client::{
            codec::{decode_msgpack, decode_value, encode_msgpack},
            protocol::tokenspeed::{
                output::BatchTokenIDOutSlim,
                request::{TokenSpeedRequestType, TokenizedGenerateReqInput},
            },
        };

        let before = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs_f64();
        let (client, engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;

        #[expect(
            clippy::disallowed_methods,
            reason = "engine task ends after responding"
        )]
        let engine_task = tokio::spawn(async move {
            let (mut input, mut output) = engine.split();
            let frames = input.recv_frames().await.unwrap();
            assert_eq!(
                TokenSpeedRequestType::from_frame(frames[0].as_ref()),
                Some(TokenSpeedRequestType::Add)
            );
            let request: TokenizedGenerateReqInput = decode_msgpack(frames[1].as_ref()).unwrap();
            assert_eq!(request.rid, "r1");
            let raw = decode_value(frames[1].as_ref()).unwrap();
            let created = raw
                .as_array()
                .and_then(|fields| fields.get(15))
                .and_then(|time| time.as_f64())
                .unwrap_or(0.0);
            let received = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs_f64();
            assert!(
                created >= before && created <= received,
                "created_time={created}"
            );
            assert_eq!(request.input_ids, vec![1, 2, 3]);
            assert_eq!(request.sampling_params.max_new_tokens, Some(2));
            // The adapter always emits the normalized sampling form.
            assert!(request.sampling_params.is_normalized);
            // A plain sampled-token logprob request (logprobs=1) sets the flag.
            assert!(request.return_logprob);

            let chunk = BatchTokenIDOutSlim {
                rids: vec!["r1".into()],
                output_ids: vec![vec![10]],
                finished_reasons: vec![String::new()],
                prompt_tokens: vec![3],
                completion_tokens: vec![1],
                cached_tokens: vec![0],
                output_token_logprobs_val: vec![vec![-0.5]],
                output_token_logprobs_idx: vec![vec![10]],
                ..Default::default()
            };
            let done = BatchTokenIDOutSlim {
                rids: vec!["r1".into()],
                output_ids: vec![vec![11]],
                finished_reasons: vec!["length".into()],
                prompt_tokens: vec![3],
                completion_tokens: vec![2],
                cached_tokens: vec![0],
                output_token_logprobs_val: vec![vec![-1.25]],
                output_token_logprobs_idx: vec![vec![11]],
                ..Default::default()
            };
            output
                .send_frames(vec![bytes::Bytes::from(encode_msgpack(&chunk).unwrap())])
                .await
                .unwrap();
            output
                .send_frames(vec![bytes::Bytes::from(encode_msgpack(&done).unwrap())])
                .await
                .unwrap();
            // Keep the peer alive until the frontend has consumed the replies.
            (input, output)
        });

        let req = tokenspeed_proto::GenerateRequest {
            request_id: "r1".to_string(),
            tokenized: Some(tokenspeed_proto::TokenizedInput {
                input_ids: vec![1, 2, 3],
                original_text: String::new(),
            }),
            sampling_params: Some(tokenspeed_proto::SamplingParams {
                max_new_tokens: Some(2),
                ..Default::default()
            }),
            // Plain sampled-token logprob; must be wired through.
            return_logprob: true,
            stream: true,
            ..Default::default()
        };
        let mut stream = client.generate_tokenspeed(req).await.expect("generate");

        let first = two_logprob_chunks_then_the_complete(&mut stream).await;
        assert_eq!(first.prompt_tokens, 3);

        engine_task.await.unwrap();
    }

    /// The proto's `logit_bias` map rides the wire as the engine's record
    /// (token id text to a bias); an empty map rides as `None`.
    #[test]
    fn tokenspeed_sampling_forwards_logit_bias() {
        let mapped = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            logit_bias: [("1".to_string(), -100.0f32), ("2".to_string(), 100.0)].into(),
            ..Default::default()
        });
        let bias = mapped.logit_bias.expect("a bias map");
        assert_eq!(bias["1"], -100.0);
        assert_eq!(bias["2"], 100.0);
        assert_eq!(bias.len(), 2);
        let none = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams::default());
        assert!(none.logit_bias.is_none());
    }

    #[test]
    fn tokenspeed_sampling_maps_top_k_sentinel_and_floors_n() {
        use engine_zmq_client::protocol::tokenspeed::sampling::TOP_K_DISABLED;

        // Unset top_k rides the API convention `-1` ("all tokens") and normalizes
        // to the engine's disabled sentinel; n=0 floors to 1; max_new_tokens
        // forwards.
        let mapped = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            top_k: None,
            sampling_seed: Some(1_234),
            n: 0,
            max_new_tokens: Some(8),
            ..Default::default()
        });
        assert_eq!(mapped.top_k, TOP_K_DISABLED);
        assert_eq!(mapped.seed, Some(1_234));
        assert_eq!(mapped.n, 1);
        assert_eq!(mapped.max_new_tokens, Some(8));
        // The wire form is always normalized (the engine skips re-derivation).
        assert!(mapped.is_normalized);

        // An explicit top_k passes through unchanged.
        let mapped = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            top_k: Some(40),
            ..Default::default()
        });
        assert_eq!(mapped.top_k, 40);

        // A near-zero temperature collapses to greedy on the wire, with the
        // seed pinned to 0 as the engine pins it (a request seed included).
        let mapped = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            temperature: Some(0.0),
            sampling_seed: Some(1_234),
            ..Default::default()
        });
        assert_eq!(mapped.temperature, 1.0);
        assert_eq!(mapped.top_k, 1);
        assert_eq!(mapped.seed, Some(0));

        // Empty stop_token_ids ride as None (the normalized encoding).
        let mapped = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams::default());
        assert_eq!(mapped.stop_token_ids, None);
    }

    /// The sampling values the engine takes from this wire are the ones the
    /// engine's in-process path derived for the same gateway request: the
    /// servicer there forwarded the proto's set fields and the engine's
    /// `SamplingParams.__post_init__` derived the rest (`0 <= temperature <
    /// 1e-6` is greedy: temperature 1.0 and top_k 1; top_k 1 pins the seed to
    /// 0; top_k -1 becomes the disabled sentinel; the stop ids are a set or
    /// None; a negative temperature stays for the range check to refuse).
    /// `engine_derivation` transcribes that path and every case compares the
    /// whole wire struct against it. String stops are no sampling field: the
    /// servicer matches them itself, so no case carries one.
    #[test]
    fn tokenspeed_sampling_equals_the_engine_derivation_of_the_in_process_path() {
        use engine_zmq_client::protocol::tokenspeed::sampling::TOP_K_DISABLED;

        fn engine_derivation(sp: &tokenspeed_proto::SamplingParams) -> TokenSpeedSamplingParams {
            // The set fields as forwarded, the class defaults for the rest.
            let mut params = TokenSpeedSamplingParams {
                max_new_tokens: sp.max_new_tokens,
                temperature: sp.temperature.map_or(1.0, f64::from),
                top_p: sp.top_p.map_or(1.0, f64::from),
                top_k: sp.top_k.unwrap_or(-1),
                min_p: sp.min_p.map_or(0.0, f64::from),
                frequency_penalty: sp.frequency_penalty.map_or(0.0, f64::from),
                presence_penalty: sp.presence_penalty.map_or(0.0, f64::from),
                repetition_penalty: sp.repetition_penalty.map_or(1.0, f64::from),
                min_new_tokens: sp.min_new_tokens,
                ignore_eos: sp.ignore_eos,
                skip_special_tokens: sp.skip_special_tokens,
                spaces_between_special_tokens: sp.spaces_between_special_tokens,
                no_stop_trim: sp.no_stop_trim,
                seed: sp.sampling_seed,
                n: if sp.n == 0 { 1 } else { sp.n },
                logit_bias: (!sp.logit_bias.is_empty()).then(|| {
                    sp.logit_bias
                        .iter()
                        .map(|(token, bias)| (token.clone(), f64::from(*bias)))
                        .collect()
                }),
                ..TokenSpeedSamplingParams::default()
            };
            // `__post_init__`.
            let mut ids = sp.stop_token_ids.clone();
            ids.sort_unstable();
            ids.dedup();
            params.stop_token_ids = (!ids.is_empty()).then_some(ids);
            if (0.0..1e-6).contains(&params.temperature) {
                params.temperature = 1.0;
                params.top_k = 1;
            }
            if params.top_k == 1 {
                params.seed = Some(0);
            }
            if params.top_k == -1 {
                params.top_k = TOP_K_DISABLED;
            }
            // `normalize()`: no stop strings, so an empty list.
            params.stop_strs = Vec::new();
            params.stop_str_max_len = 0;
            params.is_normalized = true;
            params
        }

        let set = |temperature: Option<f32>, top_k: Option<i32>, seed: Option<u64>| {
            tokenspeed_proto::SamplingParams {
                temperature,
                top_p: Some(1.0),
                top_k,
                min_p: Some(0.0),
                frequency_penalty: Some(0.0),
                presence_penalty: Some(0.0),
                repetition_penalty: Some(1.0),
                max_new_tokens: Some(64),
                skip_special_tokens: true,
                spaces_between_special_tokens: true,
                sampling_seed: seed,
                n: 1,
                ..Default::default()
            }
        };
        let cases = [
            ("greedy by temperature 0", set(Some(0.0), Some(-1), None)),
            (
                "greedy by temperature 0 with a request seed",
                set(Some(0.0), Some(-1), Some(1_234)),
            ),
            (
                "greedy by a temperature under the threshold",
                set(Some(5e-7), Some(-1), Some(9)),
            ),
            (
                "greedy by temperature 0 over an explicit top_k",
                set(Some(0.0), Some(40), None),
            ),
            ("greedy by top_k 1", set(Some(0.7), Some(1), Some(3))),
            ("sampled without a seed", set(Some(0.7), Some(-1), None)),
            ("sampled with a seed", set(Some(0.7), Some(40), Some(7))),
            (
                "a negative temperature, for the engine to refuse",
                set(Some(-0.5), Some(-1), Some(7)),
            ),
            (
                "the proto's unset scalars",
                tokenspeed_proto::SamplingParams::default(),
            ),
            (
                "penalties, min_p, a bias, duplicated stop ids, a minimum",
                tokenspeed_proto::SamplingParams {
                    min_p: Some(0.05),
                    frequency_penalty: Some(0.5),
                    presence_penalty: Some(0.3),
                    repetition_penalty: Some(1.1),
                    min_new_tokens: 2,
                    stop_token_ids: vec![13, 7, 13],
                    ignore_eos: true,
                    no_stop_trim: true,
                    logit_bias: [("42".to_string(), -100.0f32)].into(),
                    ..set(Some(0.9), Some(-1), None)
                },
            ),
        ];
        for (name, sp) in cases {
            let mut wire = translate_sampling_tokenspeed(sp.clone());
            // The wire sends the stop ids as the gateway did; the engine
            // reads them as a set, which is what the derivation holds.
            if let Some(ids) = wire.stop_token_ids.as_mut() {
                ids.sort_unstable();
                ids.dedup();
            }
            assert_eq!(wire, engine_derivation(&sp), "{name}");
        }
    }

    /// A chat request's `min_tokens` survives the whole path to the engine:
    /// the gateway's chat builder writes it to the proto, the translation
    /// copies it, and the request decoded from the wire's bytes carries it.
    #[test]
    fn a_chat_requests_min_tokens_survive_the_wire() {
        use engine_zmq_client::codec::{decode_msgpack, encode_msgpack};
        use openai_protocol::chat::ChatCompletionRequest;
        use smg_grpc_client::TokenSpeedSchedulerClient;

        let chat: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "min_tokens": 30, "max_tokens": 40
        }))
        .expect("a chat request");
        let proto = TokenSpeedSchedulerClient::build_generate_request_from_chat(
            "r1".to_string(),
            &chat,
            "hi".to_string(),
            vec![1, 2, 3],
            None,
            Default::default(),
        )
        .expect("the chat builder");
        let wire = translate_for(proto, GridTensors::Positions).expect("the translation");
        let back: TokenizedGenerateReqInput =
            decode_msgpack(&encode_msgpack(&wire).unwrap()).unwrap();
        assert_eq!(back.sampling_params.min_new_tokens, 30);
    }

    fn ts_tokenized_req(
        sampling: tokenspeed_proto::SamplingParams,
    ) -> tokenspeed_proto::GenerateRequest {
        tokenspeed_proto::GenerateRequest {
            request_id: "r1".to_string(),
            tokenized: Some(tokenspeed_proto::TokenizedInput {
                input_ids: vec![1, 2, 3],
                original_text: String::new(),
            }),
            sampling_params: Some(sampling),
            stream: true,
            ..Default::default()
        }
    }

    /// A structural tag that is a JSON answer's schema alone reaches an engine
    /// whose backend is pinned to another name than the tags are spelled for
    /// as that schema, its keys in the order written; a call's tag by its
    /// `structures` and `triggers`, the spelling that backend reads, reaches
    /// it as it came.
    #[tokio::test]
    async fn an_answer_tag_reaches_a_pinned_other_backend_as_its_schema() {
        use engine_zmq_client::codec::decode_msgpack;
        use tokenspeed_proto::sampling_params::Constraint;

        use crate::test_support::{
            answer_tag, pinned_other_backend, structures_call_tag, ANSWER_SCHEMA,
        };

        let (client, engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;
        client.set_structured_outputs_support(pinned_other_backend());
        let (mut input, _output) = engine.split();
        let mut streams = Vec::new();
        for (id, tag, schema) in [
            ("answer", answer_tag(), Some(ANSWER_SCHEMA)),
            ("call", structures_call_tag(), None),
        ] {
            let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams {
                constraint: Some(Constraint::StructuralTag(tag.clone())),
                ..Default::default()
            });
            req.request_id = id.to_string();
            streams.push(client.generate_tokenspeed_streams(req).await.expect(id));
            let frames = input.recv_frames().await.unwrap();
            let sent: TokenizedGenerateReqInput = decode_msgpack(frames[1].as_ref()).unwrap();
            assert_eq!(sent.sampling_params.json_schema.as_deref(), schema, "{id}");
            assert_eq!(
                sent.sampling_params.structural_tag,
                schema.is_none().then_some(tag),
                "{id}"
            );
        }
    }

    #[test]
    fn tokenspeed_return_logprob_flag_passes_through() {
        // The request-level `return_logprob` drives the plain sampled-token
        // logprob (count 0/1 in `top_logprobs_num` is the same case).
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.return_logprob = true;
        let wire = translate_for(req, GridTensors::Positions).expect("return_logprob accepted");
        assert!(wire.return_logprob);

        // Unset -> the flag stays false.
        let wire = translate_for(
            ts_tokenized_req(tokenspeed_proto::SamplingParams::default()),
            GridTensors::Positions,
        )
        .expect("no logprobs accepted");
        assert!(!wire.return_logprob);
    }

    #[test]
    fn tokenspeed_rejects_top_logprobs_and_prompt_logprobs() {
        // Top-k logprobs (count > 1) cannot be honored over the wire.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.top_logprobs_num = 5;
        assert!(translate_for(req, GridTensors::Positions).is_err());

        // Prompt (input) logprobs are not reported by an engine that does not
        // declare their columns.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.logprob_start_len = Some(0);
        assert!(translate_for(req, GridTensors::Positions).is_err());

        // Selected-token logprobs are reported by no TokenSpeed engine.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.token_ids_logprob = vec![1, 2];
        assert!(translate_for(req, GridTensors::Positions).is_err());

        // A bare count of 0/1 is the plain sampled-token case: accepted.
        for count in [0, 1] {
            let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
            req.top_logprobs_num = count;
            assert!(translate_for(req, GridTensors::Positions).is_ok());
        }
    }

    /// An engine that declares the prompt-logprob and top-k columns takes
    /// requests for them, which ride on the wire's own fields; a count of
    /// 0/1 stays the plain sampled-token logprob.
    #[test]
    fn an_engine_declaring_the_columns_takes_top_and_prompt_logprobs() {
        let columns = LogprobColumns {
            prompt: true,
            top: true,
        };
        let translate = |req| {
            translate_request_tokenspeed_for(
                req,
                &TokenSpeedConnection {
                    grid_tensors: GridTensors::Positions,
                    max_model_len: default_ready_response().max_model_len,
                    ranks: &RankIndices::new(vec![0]),
                    logprobs: columns,
                    yields: &PinYieldNote::default(),
                },
            )
        };
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.return_logprob = true;
        req.top_logprobs_num = 5;
        req.logprob_start_len = Some(0);
        let wire = translate(req).expect("both columns declared");
        assert_eq!((wire.top_logprobs_num, wire.logprob_start_len), (5, 0));

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.return_logprob = true;
        req.top_logprobs_num = 1;
        let wire = translate(req).expect("plain logprobs");
        assert_eq!((wire.top_logprobs_num, wire.logprob_start_len), (0, -1));

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.token_ids_logprob = vec![1, 2];
        assert!(translate(req).is_err());
    }

    /// A TokenSpeed engine's prompt logprobs and top-k candidates, read by
    /// its declared column names, reach the stream: the prompt logprobs on
    /// the first token chunk and the `Complete`, the candidates on each chunk
    /// and accumulated on the `Complete`.
    #[tokio::test]
    async fn the_stream_carries_a_tokenspeed_engines_prompt_logprobs_and_candidates() {
        use crate::test_support::connected_pair_declaring;

        const COLUMNS: [&str; 22] = [
            "rids",
            "output_ids",
            "finished_reasons",
            "prompt_tokens",
            "completion_tokens",
            "cached_tokens",
            "output_token_logprobs_val",
            "output_token_logprobs_idx",
            "engine_index",
            "num_running",
            "num_waiting",
            "kv_active_pages",
            "kv_total_pages",
            "finish_reason_details",
            "spec_verify_ct",
            "accept_draft_tokens",
            "input_token_logprobs_val",
            "input_token_logprobs_idx",
            "input_top_logprobs_val",
            "input_top_logprobs_idx",
            "output_top_logprobs_val",
            "output_top_logprobs_idx",
        ];
        let mut ready = default_ready_response();
        ready.positional_layouts.insert(
            "BatchTokenIDOutSlim".to_string(),
            COLUMNS.iter().map(|name| name.to_string()).collect(),
        );
        let (client, engine, _dir) = connected_pair_declaring(RuntimeType::TokenSpeed, ready).await;

        #[expect(
            clippy::disallowed_methods,
            reason = "engine task ends after responding"
        )]
        let engine_task = tokio::spawn(async move {
            let (mut input, mut output) = engine.split();
            let frames = input.recv_frames().await.unwrap();
            let request: TokenizedGenerateReqInput =
                engine_zmq_client::codec::decode_msgpack(frames[1].as_ref()).unwrap();
            assert_eq!(
                (request.logprob_start_len, request.top_logprobs_num),
                (0, 2)
            );
            let prefill = serde_json::json!([
                "BatchTokenIDOutSlim",
                ["r1"],
                [[10]],
                [""],
                [3],
                [1],
                [0],
                [[-0.5]],
                [[10]],
                0,
                1,
                0,
                4,
                100,
                [null],
                [],
                [],
                [[null, -1.25, -2.5]],
                [[1, 2, 3]],
                [[null, [-1.25, -3.0], [-2.5, -2.75]]],
                [[null, [2, 9], [3, 8]]],
                [[[-0.5, -1.5]]],
                [[[10, 4]]],
            ]);
            let done = serde_json::json!([
                "BatchTokenIDOutSlim", ["r1"], [[11]], ["length"], [3], [2], [0],
                [[-0.75]], [[11]], 0, 0, 0, 4, 100, [{"type": "length", "length": 2}], [], [],
                [], [], [], [], [[[-0.75, -2.0]]], [[[11, 5]]],
            ]);
            for batch in [prefill, done] {
                output
                    .send_frames(vec![bytes::Bytes::from(
                        engine_zmq_client::codec::encode_msgpack(&batch).unwrap(),
                    )])
                    .await
                    .unwrap();
            }
            (input, output)
        });

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams {
            max_new_tokens: Some(2),
            ..Default::default()
        });
        req.return_logprob = true;
        req.top_logprobs_num = 2;
        req.logprob_start_len = Some(0);
        let mut stream = client.generate_tokenspeed(req).await.expect("generate");
        let mut responses = Vec::new();
        while let Some(item) = stream.next().await {
            responses.push(item.expect("ok").response.expect("a response"));
        }
        let [vllm::generate_response::Response::Chunk(first), vllm::generate_response::Response::Chunk(second), vllm::generate_response::Response::Complete(complete)] =
            responses.as_slice()
        else {
            panic!("two chunks then the complete, got {responses:?}");
        };
        let prompt = first
            .input_logprobs
            .as_ref()
            .expect("prompt logprobs on the first chunk");
        let values: Vec<_> = prompt.token_logprobs.iter().map(|lp| lp.value).collect();
        assert_eq!(values, [None, Some(-1.25), Some(-2.5)]);
        assert_eq!(prompt.token_ids, [1, 2, 3]);
        assert_eq!(prompt.top_logprobs[1].token_ids, [2, 9]);
        assert!(second.input_logprobs.is_none(), "once, on the first chunk");
        let candidates = &first.output_logprobs.as_ref().unwrap().top_logprobs;
        assert_eq!(candidates[0].token_ids, [10, 4]);
        let all = complete
            .output_logprobs
            .as_ref()
            .expect("cumulative logprobs");
        assert_eq!(all.top_logprobs.len(), 2);
        assert_eq!(all.top_logprobs[1].values, [-0.75, -2.0]);
        assert!(complete.input_logprobs.is_some());
        engine_task.await.unwrap();
    }

    fn kv_bootstrap(host: &str, port: i32, room: i64) -> tokenspeed_proto::KvBootstrapInfo {
        tokenspeed_proto::KvBootstrapInfo {
            bootstrap_host: host.to_string(),
            bootstrap_port: port,
            bootstrap_room: room,
        }
    }

    /// The prefill/decode rendezvous rides onto the request's bootstrap slots
    /// with the Python servicer's rule (an empty host is None, the port and
    /// the room as given, 0 kept); an aggregated request carries none.
    #[test]
    fn tokenspeed_carries_the_kv_bootstrap_rendezvous_as_the_python_servicer_does() {
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.kv_bootstrap_info = Some(kv_bootstrap("10.0.0.7", 8998, 41));
        let wire = translate_for(req, GridTensors::Positions).expect("a disaggregated request");
        assert_eq!(wire.bootstrap_host.as_deref(), Some("10.0.0.7"));
        assert_eq!(wire.bootstrap_port, Some(8998));
        assert_eq!(wire.bootstrap_room, Some(41));

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.kv_bootstrap_info = Some(kv_bootstrap("", 0, 0));
        let wire = translate_for(req, GridTensors::Positions).expect("zeroes ride as given");
        assert_eq!(
            (
                wire.bootstrap_host,
                wire.bootstrap_port,
                wire.bootstrap_room
            ),
            (None, Some(0), Some(0))
        );

        let wire = translate_for(
            ts_tokenized_req(tokenspeed_proto::SamplingParams::default()),
            GridTensors::Positions,
        )
        .expect("an aggregated request");
        assert_eq!(
            (
                wire.bootstrap_host,
                wire.bootstrap_port,
                wire.bootstrap_room
            ),
            (None, None, None)
        );
        assert_eq!(wire.data_parallel_rank, None);
    }

    /// A pin's yield to the room goes through the note of the connection it
    /// came on (the note's own test pins the WARN-once-then-DEBUG levels): a
    /// conflicting pin on a prefill engine marks that note, a pin a decode
    /// engine honours marks nothing, and a second connection's conflicting
    /// pin marks the second note.
    #[test]
    fn a_pins_yield_to_the_room_is_noted_on_the_connection() {
        let connection = PinYieldNote::default();
        assert_eq!(
            rendezvous_rank(Some(7), Some(0), 2, true, "decode", &connection).unwrap(),
            Some(0)
        );
        assert!(
            !connection.noted(),
            "a decode engine's honoured pin is no yield"
        );
        assert_eq!(
            rendezvous_rank(Some(7), Some(0), 2, false, "yields", &connection).unwrap(),
            Some(1)
        );
        assert!(
            connection.noted(),
            "the conflicting pin yielded on this connection"
        );
        let other = PinYieldNote::default();
        assert_eq!(
            rendezvous_rank(Some(7), Some(0), 2, false, "other", &other).unwrap(),
            Some(1)
        );
        assert!(other.noted(), "each connection keeps its own note");
    }

    /// Placement is the engine's own dispatch rule: a disaggregated request
    /// goes to its room's residue on a prefill engine (a disagreeing pin is
    /// ignored) and to its pin on a decode engine, an aggregated one to its
    /// pin when in range (out of range is the engine's refusal), a single
    /// rank takes everything, and an unpinned aggregated request is left to
    /// the least-loaded selection.
    #[test]
    fn tokenspeed_places_a_request_as_the_engines_dispatcher_would() {
        let note = PinYieldNote::default();
        assert_eq!(
            rendezvous_rank(Some(7), None, 2, false, "r", &note).unwrap(),
            Some(1)
        );
        assert_eq!(
            rendezvous_rank(Some(8), None, 2, false, "r", &note).unwrap(),
            Some(0)
        );
        assert_eq!(
            rendezvous_rank(Some(7), Some(0), 2, false, "r", &note).unwrap(),
            Some(1),
            "the room stays authoritative over the pin"
        );
        assert_eq!(
            rendezvous_rank(Some(-3), None, 4, false, "r", &note).unwrap(),
            Some(1),
            "a negative room folds as Python's % does"
        );
        assert_eq!(
            rendezvous_rank(Some(7), Some(1), 1, false, "r", &note).unwrap(),
            None
        );
        assert_eq!(
            rendezvous_rank(None, Some(1), 2, false, "r", &note).unwrap(),
            Some(1)
        );
        assert_eq!(
            rendezvous_rank(None, None, 2, false, "r", &note).unwrap(),
            None
        );
        assert_eq!(
            rendezvous_rank(None, Some(5), 1, false, "r", &note).unwrap(),
            None,
            "without attention DP the pin is meaningless and dropped"
        );
        assert_eq!(
            rendezvous_rank(None, Some(2), 2, false, "r", &note).unwrap_err(),
            "data_parallel_rank must be in [0, 2), got 2"
        );
        assert!(rendezvous_rank(None, Some(-1), 2, false, "r", &note).is_err());

        // A decode engine takes a disaggregated request on its pin (any of
        // its ranks finds the prefill rank from the room), on the room's
        // residue without one, and refuses an out-of-range pin.
        assert_eq!(
            rendezvous_rank(Some(7), Some(0), 2, true, "r", &note).unwrap(),
            Some(0)
        );
        assert_eq!(
            rendezvous_rank(Some(7), None, 2, true, "r", &note).unwrap(),
            Some(1)
        );
        assert_eq!(
            rendezvous_rank(Some(7), Some(2), 2, true, "r", &note).unwrap_err(),
            "data_parallel_rank must be in [0, 2), got 2"
        );

        // Through the translation, over two ranks whose engine indices are
        // the reverse of their ranks (rank 0 dialled in as index 1): the
        // request is pinned to the INDEX of the rank it belongs on.
        let window = default_ready_response().max_model_len;
        let reversed = RankIndices::new(vec![1, 0]);
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.data_parallel_rank = Some(1);
        let wire = translate_request_tokenspeed_for(
            req,
            &TokenSpeedConnection {
                grid_tensors: GridTensors::Positions,
                max_model_len: window,
                ranks: &reversed,
                logprobs: LogprobColumns::default(),
                yields: &PinYieldNote::default(),
            },
        )
        .expect("an in-range pin");
        assert_eq!(wire.data_parallel_rank, Some(0), "rank 1 is index 0");
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.data_parallel_rank = Some(1);
        req.kv_bootstrap_info = Some(kv_bootstrap("10.0.0.7", 8998, 4));
        let wire = translate_request_tokenspeed_for(
            req,
            &TokenSpeedConnection {
                grid_tensors: GridTensors::Positions,
                max_model_len: window,
                ranks: &reversed,
                logprobs: LogprobColumns::default(),
                yields: &PinYieldNote::default(),
            },
        )
        .expect("a disaggregated request");
        assert_eq!(
            wire.data_parallel_rank,
            Some(1),
            "room 4 is rank 0 on two ranks, which is index 1"
        );
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.data_parallel_rank = Some(1);
        req.kv_bootstrap_info = Some(kv_bootstrap("10.0.0.7", 8998, 4));
        let wire = translate_request_tokenspeed_for(
            req,
            &TokenSpeedConnection {
                grid_tensors: GridTensors::Positions,
                max_model_len: window,
                ranks: &RankIndices::decode(vec![1, 0]),
                logprobs: LogprobColumns::default(),
                yields: &PinYieldNote::default(),
            },
        )
        .expect("a pinned decode request");
        assert_eq!(
            wire.data_parallel_rank,
            Some(0),
            "a decode engine takes rank 1, which is index 0, whatever the room"
        );
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.data_parallel_rank = Some(2);
        let error = translate_request_tokenspeed_for(
            req,
            &TokenSpeedConnection {
                grid_tensors: GridTensors::Positions,
                max_model_len: window,
                ranks: &reversed,
                logprobs: LogprobColumns::default(),
                yields: &PinYieldNote::default(),
            },
        )
        .expect_err("an out-of-range pin");
        assert!(
            error.contains("data_parallel_rank must be in [0, 2)"),
            "{error}"
        );
    }

    /// A rank's load is numbered by the rank, not by the index its engine
    /// dialled in at, and a rank that has not reported has no entry.
    #[test]
    fn loads_are_numbered_by_rank_not_by_engine_index() {
        let load_of = |index: u32| {
            (index != 7).then(|| SchedulerLoadSnapshot {
                dp_rank: i32::try_from(index).unwrap(),
                num_running_reqs: i32::try_from(index).unwrap() * 10,
                ..Default::default()
            })
        };
        let running_by_rank = |ranks: RankIndices| -> Vec<(i32, i32)> {
            loads_by_rank(&ranks, load_of)
                .into_iter()
                .map(|load| (load.dp_rank, load.num_running_reqs))
                .collect()
        };
        assert_eq!(
            running_by_rank(RankIndices::new(vec![1, 0])),
            vec![(0, 10), (1, 0)]
        );
        assert_eq!(
            running_by_rank(RankIndices::new(vec![4, 7, 3])),
            vec![(0, 40), (2, 30)]
        );
    }

    /// The ranks are read off the engines' own handshakes: an engine that
    /// dialled in as index 0 but declares rank 1 IS rank 1 (the decode
    /// receiver numbers the prefill ranks as the engine does); a group that
    /// declares no ranks (every handshake reads 0) is reached by its indices
    /// in order; an engine with no index is not a rank.
    #[test]
    fn rank_indices_follow_the_engines_declared_ranks_not_the_connection_order() {
        use engine_zmq_client::{protocol::handshake::EngineCoreReadyResponse, EngineId};

        let engine = |index: u32, declared_rank: u32| ConnectedEngine {
            engine_id: EngineId::from_engine_index(index),
            ready_response: EngineCoreReadyResponse {
                data_parallel_rank: declared_rank,
                ..default_ready_response()
            },
        };
        let mut encoders = [engine(0, 1), engine(1, 0)];
        for encoder in &mut encoders {
            encoder.ready_response.request_types = vec![REQUEST_KIND_ENCODE.to_string()];
        }
        let handshakes = TokenSpeedHandshakes::declared(&encoders);
        assert_eq!(
            handshakes.encoders,
            [
                EngineId::from_engine_index(1),
                EngineId::from_engine_index(0)
            ]
        );
        let swapped = handshakes.ranks;
        assert_eq!(swapped, RankIndices::new(vec![1, 0]));
        assert_eq!(
            (swapped.len(), swapped.index_of(1), swapped.index_of(2)),
            (2, Some(0), None)
        );
        assert_eq!(
            RankIndices::of(&[engine(1, 1), engine(0, 0)]),
            RankIndices::new(vec![0, 1]),
            "connection order does not matter"
        );
        assert_eq!(
            RankIndices::of(&[engine(0, 0), engine(1, 0)]),
            RankIndices::new(vec![0, 1]),
            "no declared ranks: the indices in order"
        );
        assert_eq!(
            RankIndices::of(&[engine(4, 0), engine(3, 1)]),
            RankIndices::new(vec![4, 3]),
            "declared ranks over arbitrary indices"
        );
        assert_eq!(RankIndices::of(&[]).len(), 0);
        assert!(!swapped.is_decode());

        // A group whose every rank declares the decode role is a decode
        // engine's.
        let decode = |index: u32| ConnectedEngine {
            engine_id: EngineId::from_engine_index(index),
            ready_response: EngineCoreReadyResponse {
                data_parallel_rank: index,
                disaggregation_mode: Some("decode".to_string()),
                ..default_ready_response()
            },
        };
        assert!(RankIndices::of(&[decode(0), decode(1)]).is_decode());
        assert!(!RankIndices::of(&[decode(0), engine(1, 1)]).is_decode());
    }

    /// An EPD prefill request: each named item carries its encode rendezvous
    /// and no feature (the encode worker ships the embedding); an item not
    /// named keeps its own; the prompt is padded for both as always.
    #[test]
    fn tokenspeed_attaches_each_items_encode_rendezvous() {
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![10, 20, 30, 40, 50, 60];
        let mut first = ts_mm_item(&1u64.to_le_bytes(), 1, 2);
        first.encoder_input = None;
        let second = ts_mm_item(&2u64.to_le_bytes(), 3, 2);
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![first, second],
        });
        req.encode_bootstrap_info = Some(tokenspeed_proto::EncodeBootstrapInfo {
            items: vec![tokenspeed_proto::EncodeItemBootstrapInfo {
                item_index: 0,
                bootstrap_host: "10.0.0.9".to_string(),
                bootstrap_port: 8998,
                bootstrap_room: 41,
            }],
        });
        let wire = translate_for(req, GridTensors::Positions).expect("an EPD prefill request");
        let pad1 = mm_pad_value(TokenSpeedWireModality::Image, 1);
        let pad2 = mm_pad_value(TokenSpeedWireModality::Image, 2);
        assert_eq!(wire.input_ids, vec![10, pad1, pad1, pad2, pad2, 60]);
        let mm = wire.multimodal_inputs.expect("mm payload");
        assert_eq!(
            mm.mm_items[0].encode_handshake,
            Some(EncodeHandshake {
                bootstrap_host: "10.0.0.9".to_string(),
                bootstrap_port: 8998,
                bootstrap_room: 41,
            })
        );
        assert!(mm.mm_items[0].feature.is_none());
        assert_eq!(
            mm.mm_items[0].model_specific_data["vit_grid"].dtype,
            "uint32"
        );
        assert_eq!(mm.mm_items[1].encode_handshake, None);
        assert!(mm.mm_items[1].feature.is_some());
    }

    /// The two refusals the Python servicer raises, in its words: an encode
    /// rendezvous on a request without items, and one naming an item index
    /// outside the items.
    #[test]
    fn tokenspeed_refuses_an_encode_rendezvous_that_names_no_item() {
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.encode_bootstrap_info = Some(tokenspeed_proto::EncodeBootstrapInfo { items: vec![] });
        let error = translate_for(req, GridTensors::Positions).unwrap_err();
        assert!(
            error.contains("encode_bootstrap_info present but mm_inputs is missing"),
            "{error}"
        );

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![10, 20, 30, 40, 50];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![ts_mm_item(&1u64.to_le_bytes(), 1, 3)],
        });
        req.encode_bootstrap_info = Some(tokenspeed_proto::EncodeBootstrapInfo {
            items: vec![tokenspeed_proto::EncodeItemBootstrapInfo {
                item_index: 1,
                bootstrap_host: "10.0.0.9".to_string(),
                bootstrap_port: 8998,
                bootstrap_room: 41,
            }],
        });
        let error = translate_for(req, GridTensors::Positions).unwrap_err();
        assert_eq!(
            error,
            "EPD encode bootstrap item_index 1 out of range for 1 mm item(s)"
        );
    }

    /// An item without an encoder input passes on a disaggregated side (the
    /// pixel-less decode clone: its KV comes from the prefill) with its
    /// metadata intact, and is refused on an aggregated request, which has
    /// nowhere else to get the embedding from.
    #[test]
    fn tokenspeed_accepts_a_feature_less_item_only_where_its_embedding_arrives_out_of_band() {
        let feature_less = || {
            let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
            req.tokenized.as_mut().unwrap().input_ids = vec![10, 20, 30, 40, 50];
            let mut item = ts_mm_item(&1u64.to_le_bytes(), 1, 3);
            item.encoder_input = None;
            req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
            req
        };
        let error = translate_for(feature_less(), GridTensors::Positions).unwrap_err();
        assert!(error.contains("carried no encoder_input"), "{error}");

        let mut req = feature_less();
        req.kv_bootstrap_info = Some(kv_bootstrap("10.0.0.7", 8998, 41));
        let wire = translate_for(req, GridTensors::Positions).expect("the decode side's clone");
        let pad = mm_pad_value(TokenSpeedWireModality::Image, 1);
        assert_eq!(wire.input_ids, vec![10, pad, pad, pad, 50]);
        let mm = wire.multimodal_inputs.expect("mm payload");
        let item = &mm.mm_items[0];
        assert!(item.feature.is_none() && item.encode_handshake.is_none());
        assert_eq!(item.offsets, vec![(1, 3)]);
        assert_eq!(item.model_specific_data["vit_grid"].dtype, "uint32");
    }

    #[test]
    fn tokenspeed_maps_structured_output_constraints() {
        // The `constraint` oneof maps 1:1 onto the wire's dedicated fields; the
        // oneof is single-valued, so the other three stay unset.
        use tokenspeed_proto::sampling_params::Constraint;

        let json = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            constraint: Some(Constraint::JsonSchema("{\"type\":\"object\"}".into())),
            ..Default::default()
        });
        assert_eq!(json.json_schema.as_deref(), Some("{\"type\":\"object\"}"));
        assert_eq!(json.regex, None);
        assert_eq!(json.ebnf, None);
        assert_eq!(json.structural_tag, None);

        let regex = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            constraint: Some(Constraint::Regex("[0-9]+".into())),
            ..Default::default()
        });
        assert_eq!(regex.regex.as_deref(), Some("[0-9]+"));
        assert_eq!(regex.json_schema, None);

        let ebnf = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            constraint: Some(Constraint::EbnfGrammar("root ::= \"a\"".into())),
            ..Default::default()
        });
        assert_eq!(ebnf.ebnf.as_deref(), Some("root ::= \"a\""));

        let tag = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            constraint: Some(Constraint::StructuralTag("<tag>".into())),
            ..Default::default()
        });
        assert_eq!(tag.structural_tag.as_deref(), Some("<tag>"));

        // No constraint leaves all four structured-output fields unset.
        let none = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams::default());
        assert_eq!(none.json_schema, None);
        assert_eq!(none.regex, None);
        assert_eq!(none.ebnf, None);
        assert_eq!(none.structural_tag, None);
    }

    #[test]
    fn tokenspeed_forwards_stop_token_ids_and_drops_stop_strings() {
        // String stops are resolved upstream; any that reach here are dropped
        // (the token-only engine cannot match them) while stop token ids ride
        // through and the router-side decoder trims residual text.
        let req = translate_for(
            ts_tokenized_req(tokenspeed_proto::SamplingParams {
                stop: vec!["</s>".to_string()],
                stop_token_ids: vec![13],
                ..Default::default()
            }),
            GridTensors::Positions,
        )
        .expect("residual stop strings must not be rejected");
        assert_eq!(req.sampling_params.stop_token_ids, Some(vec![13]));
        assert_eq!(req.sampling_params.stop, None);
    }

    fn ts_mm_item(hash: &[u8], offset: u32, length: u32) -> tokenspeed_proto::MultimodalItem {
        tokenspeed_proto::MultimodalItem {
            modality: common::Modality::Image as i32,
            content_hash: hash.to_vec(),
            encoder_input: Some(tokenspeed_proto::TensorData {
                shape: vec![2, 4],
                dtype: "bfloat16".to_string(),
                payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(
                    vec![0u8; 16].into(),
                )),
            }),
            model_specific_tensors: [(
                "vit_grid".to_string(),
                tokenspeed_proto::TensorData {
                    shape: vec![1, 3],
                    dtype: "uint32".to_string(),
                    payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(
                        vec![0u8; 12].into(),
                    )),
                },
            )]
            .into(),
            placeholders: vec![tokenspeed_proto::PlaceholderRange { offset, length }],
            placeholder_token_id: Some(9),
        }
    }

    #[test]
    fn tokenspeed_translates_multimodal_inputs() {
        // The translate does the engine InputProcessor's job (bypassed on the
        // msgpack path): pad-value substitution into input_ids, unpadded ids
        // preserved, offsets converted to inclusive [start, end] pairs.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![10, 20, 30, 40, 50];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![ts_mm_item(&0xDEAD_BEEFu64.to_le_bytes(), 1, 3)],
        });
        let wire = translate_for(req, GridTensors::Positions).expect("translated");

        let expected_pad = mm_pad_value(TokenSpeedWireModality::Image, 0xDEAD_BEEF);
        assert_eq!(
            wire.input_ids,
            vec![10, expected_pad, expected_pad, expected_pad, 50]
        );
        assert_eq!(wire.input_ids_unpadded, Some(vec![10, 20, 30, 40, 50]));

        let mm = wire.multimodal_inputs.expect("mm payload");
        assert_eq!(mm.im_token_id, Some(9));
        assert_eq!(mm.video_token_id, None);
        assert_eq!(mm.mm_items.len(), 1);
        let item = &mm.mm_items[0];
        assert_eq!(item.modality, TokenSpeedWireModality::Image);
        assert_eq!(item.hash, 0xDEAD_BEEF);
        assert_eq!(item.pad_value, expected_pad);
        assert_eq!(item.offsets, vec![(1, 3)]);
        assert_eq!(item.model_specific_data["vit_grid"].dtype, "uint32");
    }

    /// Prompt bounds apply before the scheduler, with or without an output
    /// limit, under the window the handshake reported; the request's own
    /// limit is kept as it is (an unset one stays the scheduler's to cap).
    #[test]
    fn tokenspeed_validates_prompt_length_even_with_explicit_max_new_tokens() {
        for sampling in [
            None,
            Some(tokenspeed_proto::SamplingParams::default()),
            Some(tokenspeed_proto::SamplingParams {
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
                let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
                req.sampling_params = sampling.clone();
                req.tokenized.as_mut().unwrap().input_ids = vec![1; prompt_len];
                let result = translate_request_tokenspeed_for(
                    req,
                    &TokenSpeedConnection {
                        grid_tensors: GridTensors::Positions,
                        max_model_len,
                        ranks: &RankIndices::new(vec![0]),
                        logprobs: LogprobColumns::default(),
                        yields: &PinYieldNote::default(),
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
                    Ok(wire) => assert_eq!(
                        wire.sampling_params.max_new_tokens,
                        sampling.as_ref().and_then(|sp| sp.max_new_tokens)
                    ),
                }
            }
        }
    }

    /// A multimodal prompt is judged as the scheduler will hold it, after the
    /// pad substitution (which keeps its length): one that fills the window
    /// is refused with its items in order, one position short of it passes.
    #[test]
    fn tokenspeed_judges_a_multimodal_prompt_after_its_translation() {
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![10, 20, 30, 40, 50];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![ts_mm_item(&0xDEAD_BEEFu64.to_le_bytes(), 1, 3)],
        });
        let error = translate_request_tokenspeed_for(
            req.clone(),
            &TokenSpeedConnection {
                grid_tensors: GridTensors::Positions,
                max_model_len: 5,
                ranks: &RankIndices::new(vec![0]),
                logprobs: LogprobColumns::default(),
                yields: &PinYieldNote::default(),
            },
        )
        .expect_err("the prompt fills the window");
        assert!(error.contains("length 5"), "{error}");
        assert!(error.contains("model length of 5"), "{error}");
        let wire = translate_request_tokenspeed_for(
            req,
            &TokenSpeedConnection {
                grid_tensors: GridTensors::Positions,
                max_model_len: 6,
                ranks: &RankIndices::new(vec![0]),
                logprobs: LogprobColumns::default(),
                yields: &PinYieldNote::default(),
            },
        )
        .expect("one position left for output");
        assert_eq!(wire.input_ids.len(), 5);
        assert!(wire.multimodal_inputs.is_some());
    }

    #[test]
    fn tokenspeed_translates_audio_items_as_the_engine_reads_them() {
        // An audio item: the waveform rows travel as they were written
        // (bfloat16 [samples, 1]) with the per-clip row count beside them;
        // the pad value carries the audio tag; no token id is collected.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![1, 7, 100, 100, 100, 8, 2];
        let samples: u32 = 1_920;
        let item = tokenspeed_proto::MultimodalItem {
            modality: common::Modality::Audio as i32,
            content_hash: 0x0123_4567_89AB_CDEFu64.to_le_bytes().to_vec(),
            encoder_input: Some(tokenspeed_proto::TensorData {
                shape: vec![samples, 1],
                dtype: "bfloat16".to_string(),
                payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(
                    vec![0x3Fu8; samples as usize * 2].into(),
                )),
            }),
            model_specific_tensors: [(
                "samples_per_audio".to_string(),
                tokenspeed_proto::TensorData {
                    shape: vec![1],
                    dtype: "int64".to_string(),
                    payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(
                        (samples as i64).to_le_bytes().to_vec().into(),
                    )),
                },
            )]
            .into(),
            placeholders: vec![tokenspeed_proto::PlaceholderRange {
                offset: 2,
                length: 3,
            }],
            placeholder_token_id: Some(100),
        };
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
        let wire = translate_for(req, GridTensors::Positions).expect("translated");

        let expected_pad = mm_pad_value(TokenSpeedWireModality::Audio, 0x0123_4567_89AB_CDEF);
        assert_ne!(
            expected_pad,
            mm_pad_value(TokenSpeedWireModality::Image, 0x0123_4567_89AB_CDEF)
        );
        assert_eq!(
            wire.input_ids,
            vec![1, 7, expected_pad, expected_pad, expected_pad, 8, 2]
        );
        let mm = wire.multimodal_inputs.expect("mm payload");
        assert_eq!(mm.im_token_id, None);
        assert_eq!(mm.video_token_id, None);
        let item = &mm.mm_items[0];
        assert_eq!(item.modality, TokenSpeedWireModality::Audio);
        assert_eq!(item.pad_value, expected_pad);
        assert_eq!(item.offsets, vec![(2, 4)]);
        let feature = item
            .feature
            .as_ref()
            .expect("an audio item carries its samples");
        assert_eq!(feature.dtype, "bfloat16");
        assert_eq!(feature.shape, vec![samples as usize, 1]);
        let rows = &item.model_specific_data["samples_per_audio"];
        assert_eq!(rows.dtype, "int64");
        assert_eq!(rows.shape, vec![1]);
    }

    #[test]
    fn tokenspeed_multimodal_rejects_bad_items() {
        // Out-of-bounds placeholder: prompt has 3 tokens, range needs 4.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![ts_mm_item(b"12345678", 1, 3)],
        });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("exceeds"));

        // Missing content hash: pad value cannot be derived.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![ts_mm_item(b"", 0, 1)],
        });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("content hash"));

        // Byte-length mismatch would be silently dropped engine-side; the
        // translate must catch it while the client can still see an error.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        let mut item = ts_mm_item(b"12345678", 0, 1);
        item.encoder_input.as_mut().unwrap().shape = vec![3, 4];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("byte length"));

        // Unspecified modality is rejected, mirroring the gRPC servicer.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        let mut item = ts_mm_item(b"12345678", 0, 1);
        item.modality = common::Modality::Unspecified as i32;
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("modality"));

        // Known MRoPE families fail loudly: nothing derives mrope_positions
        // on this wire, and 1-D fallback would silently degrade grounding.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        let mut item = ts_mm_item(b"12345678", 0, 1);
        item.model_specific_tensors.insert(
            "image_grid_thw".to_string(),
            tokenspeed_proto::TensorData {
                shape: vec![1, 3],
                dtype: "uint32".to_string(),
                payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(
                    vec![0u8; 12].into(),
                )),
            },
        );
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("MRoPE"));
    }

    #[test]
    fn a_patch_layout_grid_passes_for_a_model_whose_positions_are_one_dimensional() {
        let grid = tokenspeed_proto::TensorData {
            shape: vec![1, 3],
            dtype: "uint32".to_string(),
            payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(
                vec![0u8; 12].into(),
            )),
        };
        let with_grid = || {
            let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
            let mut item = ts_mm_item(b"12345678", 0, 1);
            item.model_specific_tensors
                .insert("image_grid_thw".to_string(), grid.clone());
            req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
            req
        };
        // The model's rope facts decide: a model whose grid only lays out the
        // patches (1-D positions) keeps the tensor on the wire; one that
        // needs MRoPE positions by a rule this wire lacks, or a launcher that
        // does not say, is refused as before.
        let outside = vec!["MuseSparkForConditionalGeneration".to_string()];
        let no_facts = PositionFacts::default();
        assert_eq!(
            GridTensors::for_model(&outside, "muse_spark", Some(false), no_facts),
            GridTensors::PatchLayout
        );
        assert_eq!(
            GridTensors::for_model(&outside, "muse_spark", Some(true), no_facts),
            GridTensors::Positions
        );
        assert_eq!(
            GridTensors::for_model(&outside, "muse_spark", None, no_facts),
            GridTensors::Positions
        );
        let wire = translate_for(with_grid(), GridTensors::PatchLayout)
            .expect("a patch-layout grid passes");
        let items = &wire
            .multimodal_inputs
            .expect("multimodal inputs on the wire")
            .mm_items;
        assert!(items[0].model_specific_data.contains_key("image_grid_thw"));
        assert!(translate_for(with_grid(), GridTensors::Positions)
            .unwrap_err()
            .contains("MRoPE"));
    }

    /// The engine's own test checkpoint facts (`test/runtime/test_multimodal_mrope.py`).
    const QWEN35: MropeLayout = MropeLayout {
        spatial_merge_size: 2,
        image_token_id: 151655,
        video_token_id: 151656,
    };

    /// The same facts as a launcher ships them.
    fn qwen35_facts() -> PositionFacts {
        PositionFacts {
            spatial_merge_size: Some(QWEN35.spatial_merge_size),
            image_token_id: Some(QWEN35.image_token_id),
            video_token_id: Some(QWEN35.video_token_id),
            ..PositionFacts::default()
        }
    }

    /// The engine's own Omni test facts (`test/runtime/models/test_qwen3_omni.py`):
    /// the merge size alone, the clock left to the engine's defaults.
    const OMNI_FACTS: PositionFacts = PositionFacts {
        spatial_merge_size: Some(2),
        image_token_id: None,
        video_token_id: None,
        position_id_per_seconds: Some(13.0),
        seconds_per_chunk: Some(2.0),
    };
    const OMNI_ARCHITECTURE: &str = "Qwen3OmniMoeForConditionalGeneration";

    fn qwen35_grid_item(
        rows: &[[i64; 3]],
        offset: u32,
        length: u32,
    ) -> tokenspeed_proto::MultimodalItem {
        let mut item = ts_mm_item(b"12345678", offset, length);
        item.placeholder_token_id = Some(QWEN35.image_token_id);
        item.model_specific_tensors.insert(
            "image_grid_thw".to_string(),
            tokenspeed_proto::TensorData {
                shape: vec![rows.len() as u32, 3],
                dtype: "int64".to_string(),
                payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(
                    rows.iter()
                        .flatten()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>()
                        .into(),
                )),
            },
        );
        item
    }

    fn i64_values(tensor: &WireTensor) -> Vec<i64> {
        tensor
            .data
            .as_raw_view()
            .expect("inline")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect()
    }

    /// The facts a TokenSpeed engine declares at its handshake pick the same
    /// rule a launcher's facts do: a Qwen3.5 checkpoint with its layout gets
    /// the position table, one that declares only part of the layout gets
    /// none, and an engine that declares nothing keeps the conservative
    /// reading.
    #[test]
    fn the_facts_an_engine_declares_pick_the_position_rule() {
        let mut ready = default_ready_response();
        assert_eq!(GridTensors::declared(&ready), GridTensors::Positions);
        ready.model_type = Some("qwen3_5".to_string());
        ready.architectures = vec!["Qwen3_5ForConditionalGeneration".to_string()];
        ready.mrope_positions = Some(true);
        ready.spatial_merge_size = Some(QWEN35.spatial_merge_size);
        ready.image_token_id = Some(QWEN35.image_token_id);
        assert_eq!(
            GridTensors::declared(&ready),
            GridTensors::Unavailable(RuleFamily::Qwen35)
        );
        ready.video_token_id = Some(QWEN35.video_token_id);
        assert_eq!(
            GridTensors::declared(&ready),
            GridTensors::Computed(PositionRule::Qwen35(QWEN35))
        );
        // A model whose rope config is plain lays out patches only.
        let mut patches = default_ready_response();
        patches.architectures = vec!["Llama4ForConditionalGeneration".to_string()];
        patches.mrope_positions = Some(false);
        assert_eq!(GridTensors::declared(&patches), GridTensors::PatchLayout);
        // A Qwen3-Omni engine: the handshake carries no clock (and, at the
        // pinned engine, no merge size for a thinker checkpoint), so this
        // path refuses the family's items by name rather than run its rule
        // on a guessed clock, with or without the merge size declared.
        let mut omni = default_ready_response();
        omni.model_type = Some("qwen3_omni_moe".to_string());
        omni.architectures = vec![OMNI_ARCHITECTURE.to_string()];
        assert_eq!(
            GridTensors::declared(&omni),
            GridTensors::Unavailable(RuleFamily::Qwen3Omni)
        );
        omni.spatial_merge_size = Some(2);
        assert_eq!(
            GridTensors::declared(&omni),
            GridTensors::Unavailable(RuleFamily::Qwen3Omni)
        );
    }

    /// A Qwen3.5-lineage checkpoint's grid feeds the position table this
    /// translation computes from the ORIGINAL ids (the engine's rule checks
    /// the placeholder spans before the pad values replace them): the
    /// engine's own image case, its table in slot 3, the delta in slot 4 and
    /// as the scalar in slot 5, while the ids on the wire carry the pad value.
    #[test]
    fn a_qwen35_grid_feeds_the_position_table_the_engine_would_compute() {
        let lineage = vec!["Qwen3_5ForConditionalGeneration".to_string()];
        let rule = GridTensors::for_model(&lineage, "qwen3_5", Some(true), qwen35_facts());
        assert_eq!(rule, GridTensors::Computed(PositionRule::Qwen35(QWEN35)));
        // Without the layout facts the lineage's items are refused outright:
        // with or without a grid, never empty position slots for this lineage.
        assert_eq!(
            GridTensors::for_model(&lineage, "qwen3_5", Some(true), PositionFacts::default()),
            GridTensors::Unavailable(RuleFamily::Qwen35)
        );
        // The lineage comes first: a launcher reading `Some(false)` does not
        // send a lineage checkpoint down the patch-layout path.
        assert_eq!(
            GridTensors::for_model(&lineage, "qwen3_5", Some(false), qwen35_facts()),
            GridTensors::Computed(PositionRule::Qwen35(QWEN35))
        );
        assert_eq!(
            GridTensors::for_model(&lineage, "qwen3_5", Some(false), PositionFacts::default()),
            GridTensors::Unavailable(RuleFamily::Qwen35)
        );
        for item in [
            ts_mm_item(b"12345678", 1, 3),
            qwen35_grid_item(&[[1, 4, 6]], 2, 6),
        ] {
            let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
            req.tokenized.as_mut().unwrap().input_ids = vec![QWEN35.image_token_id; 9];
            req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
            let err = translate_for(req, GridTensors::Unavailable(RuleFamily::Qwen35)).unwrap_err();
            assert!(err.contains("did not provide"), "{err}");
            assert!(err.contains("image_token_id"), "{err}");
        }

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        let mut ids = vec![10, 151652];
        ids.extend([QWEN35.image_token_id; 6]);
        ids.push(11);
        req.tokenized.as_mut().unwrap().input_ids = ids.clone();
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![qwen35_grid_item(&[[1, 4, 6]], 2, 6)],
        });
        let wire = translate_for(req, rule).expect("the lineage's grid is served");
        let pad = mm_pad_value(
            TokenSpeedWireModality::Image,
            u64::from_le_bytes(*b"12345678"),
        );
        assert_eq!(&wire.input_ids[2..8], &[pad; 6]);
        assert_eq!(wire.input_ids_unpadded, Some(ids));
        let mm = wire.multimodal_inputs.expect("mm payload");
        assert!(mm.mm_items[0]
            .model_specific_data
            .contains_key("image_grid_thw"));
        let positions = mm.mrope_positions.expect("the table");
        assert_eq!(positions.shape, vec![3, 9]);
        assert_eq!(positions.dtype, "int64");
        assert_eq!(
            i64_values(&positions),
            vec![
                0, 1, 2, 2, 2, 2, 2, 2, 5, // time
                0, 1, 2, 2, 2, 3, 3, 3, 5, // height
                0, 1, 2, 3, 4, 2, 3, 4, 5, // width
            ]
        );
        let delta = mm.mrope_position_delta.expect("the delta");
        assert_eq!(delta.shape, vec![1, 1]);
        assert_eq!(i64_values(&delta), vec![-3]);
        assert_eq!(mm.mrope_position_delta_scalar, Some(-3));

        // A span the engine's rule would not accept (its tokens are not the
        // placeholder id) is a refusal naming it, not a guessed table.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![qwen35_grid_item(&[[1, 4, 6]], 2, 6)],
        });
        let err = translate_for(req, rule).unwrap_err();
        assert!(err.contains("other than the placeholder id"), "{err}");

        // Outside the lineage the same grid is refused as before.
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![QWEN35.image_token_id; 9];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![qwen35_grid_item(&[[1, 4, 6]], 2, 6)],
        });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("MRoPE"));
    }

    /// A multimodal request of the lineage whose item carries no grid gets
    /// what the engine gives such a prompt: linear positions, zero delta.
    #[test]
    fn a_qwen35_item_without_a_grid_gets_linear_positions() {
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![10, 20, 30, 40, 50];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![ts_mm_item(b"12345678", 1, 3)],
        });
        let wire = translate_for(req, GridTensors::Computed(PositionRule::Qwen35(QWEN35)))
            .expect("translated");
        let mm = wire.multimodal_inputs.expect("mm payload");
        assert_eq!(
            i64_values(&mm.mrope_positions.expect("the table")),
            vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
        );
        assert_eq!(mm.mrope_position_delta_scalar, Some(0));
    }

    /// A Qwen3-Omni checkpoint's items feed the table the engine's Omni rule
    /// computes: the engine's own mixed case (an audio run, an image, a
    /// one-second-per-grid video, handed over out of order) lands in the
    /// request's position slots, the video's `video_second_per_grid` read as
    /// the float32 the gateway sends; without the merge size the items are
    /// refused by the fact's name; a video that asks for its audio
    /// interleaved is refused as the engine refuses it.
    #[test]
    fn a_qwen3_omni_request_carries_the_table_the_engines_omni_rule_computes() {
        let omni = vec![OMNI_ARCHITECTURE.to_string()];
        let rule = GridTensors::for_model(&omni, "qwen3_omni_moe", Some(true), OMNI_FACTS);
        let GridTensors::Computed(PositionRule::Qwen3Omni(layout)) = rule else {
            panic!("the Omni rule, got {rule:?}");
        };
        assert_eq!(layout.spatial_merge_size, 2);
        assert_eq!(
            GridTensors::for_model(
                &omni,
                "qwen3_omni_moe",
                Some(true),
                PositionFacts::default()
            ),
            GridTensors::Unavailable(RuleFamily::Qwen3Omni)
        );
        let tensor = |dtype: &str, shape: Vec<u32>, bytes: Vec<u8>| tokenspeed_proto::TensorData {
            shape,
            dtype: dtype.to_string(),
            payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(bytes.into())),
        };
        let grid = |rows: &[[i64; 3]]| {
            tensor(
                "int64",
                vec![rows.len() as u32, 3],
                rows.iter()
                    .flatten()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
            )
        };
        let item = |modality: common::Modality, hash: &[u8; 8], offset: u32, length: u32| {
            let mut item = ts_mm_item(hash, offset, length);
            item.modality = modality as i32;
            item.model_specific_tensors.clear();
            item
        };
        let mut video = item(common::Modality::Video, b"video-01", 15, 8);
        video
            .model_specific_tensors
            .insert("video_grid_thw".to_string(), grid(&[[2, 4, 4]]));
        video.model_specific_tensors.insert(
            "video_second_per_grid".to_string(),
            tensor("float32", vec![1], 1.0f32.to_le_bytes().to_vec()),
        );
        let audio = item(common::Modality::Audio, b"audio-01", 2, 3);
        let mut image = item(common::Modality::Image, b"image-01", 8, 4);
        image
            .model_specific_tensors
            .insert("image_grid_thw".to_string(), grid(&[[1, 4, 4]]));
        let request = |items: Vec<tokenspeed_proto::MultimodalItem>| {
            let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
            req.tokenized.as_mut().unwrap().input_ids = (0..25).collect();
            req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items });
            req
        };
        let wire = translate_for(request(vec![video.clone(), audio, image.clone()]), rule)
            .expect("the Omni rule serves the items");
        let mm = wire.multimodal_inputs.expect("mm payload");
        let positions = mm.mrope_positions.expect("the table");
        assert_eq!(positions.shape, vec![3, 25]);
        let values = i64_values(&positions);
        let (time, rest) = values.split_at(25);
        let (height, width) = rest.split_at(25);
        for axis in [time, height, width] {
            assert_eq!(&axis[..8], &(0..8).collect::<Vec<i64>>()[..]);
            assert_eq!(&axis[12..15], &[10, 11, 12]);
            assert_eq!(&axis[23..], &[27, 28]);
        }
        assert_eq!(&time[8..12], &[8, 8, 8, 8]);
        assert_eq!(&height[8..12], &[8, 8, 9, 9]);
        assert_eq!(&width[8..12], &[8, 9, 8, 9]);
        assert_eq!(&time[15..23], &[13, 13, 13, 13, 26, 26, 26, 26]);
        assert_eq!(&height[15..23], &[13, 13, 14, 14, 13, 13, 14, 14]);
        assert_eq!(&width[15..23], &[13, 14, 13, 14, 13, 14, 13, 14]);
        assert_eq!(
            i64_values(&mm.mrope_position_delta.expect("the delta")),
            vec![4]
        );
        assert_eq!(mm.mrope_position_delta_scalar, Some(4));
        // The side tensors ride to the engine as before.
        assert!(mm.mm_items.iter().any(|item| item
            .model_specific_data
            .contains_key("video_second_per_grid")));

        // The facts without the merge size: refused by the fact's name.
        let err = translate_for(
            request(vec![image]),
            GridTensors::Unavailable(RuleFamily::Qwen3Omni),
        )
        .unwrap_err();
        assert!(
            err.contains("thinker_config.vision_config.spatial_merge_size"),
            "{err}"
        );

        // The grid is the modality's own: a video item carrying only an
        // `image_grid_thw` has no grid to the Omni rule (the engine refuses
        // it naming the missing key), and one carrying both is laid out over
        // its video rows, not the image rows a first-key reading would take.
        let mut mislabelled = video.clone();
        let rows = mislabelled
            .model_specific_tensors
            .remove("video_grid_thw")
            .expect("the video grid");
        mislabelled
            .model_specific_tensors
            .insert("image_grid_thw".to_string(), rows.clone());
        let err = translate_for(request(vec![mislabelled.clone()]), rule).unwrap_err();
        assert!(err.contains("carries no video_grid_thw"), "{err}");
        mislabelled
            .model_specific_tensors
            .insert("image_grid_thw".to_string(), grid(&[[1, 8, 8]]));
        mislabelled
            .model_specific_tensors
            .insert("video_grid_thw".to_string(), rows);
        let wire = translate_for(request(vec![mislabelled]), rule).expect("the video rows");
        let mm = wire.multimodal_inputs.expect("mm payload");
        let values = i64_values(&mm.mrope_positions.expect("the table"));
        assert_eq!(&values[15..23], &[15, 15, 15, 15, 28, 28, 28, 28]);

        // A video that asks for its audio interleaved: the engine's refusal.
        video.model_specific_tensors.insert(
            "use_audio_in_video".to_string(),
            tensor("bool", vec![1], vec![1]),
        );
        let err = translate_for(request(vec![video]), rule).unwrap_err();
        assert!(err.contains("use_audio_in_video"), "{err}");
    }

    #[test]
    fn tokenspeed_fan_out_derives_explicit_sampling_seeds() {
        let subs =
            fan_out_tokenspeed_requests(ts_tokenized_req(tokenspeed_proto::SamplingParams {
                n: 3,
                sampling_seed: Some(7),
                ..Default::default()
            }));

        assert_eq!(subs.len(), 3);
        for (i, sub) in (0_u64..).zip(subs) {
            let sampling = sub.sampling_params.as_ref().expect("sampling params");
            assert_eq!(sub.request_id, format!("r1-{i}"));
            assert_eq!(sampling.n, 1);
            assert_eq!(sampling.sampling_seed, Some(7 + i));
        }

        let subs: Vec<_> =
            fan_out_tokenspeed_requests(ts_tokenized_req(tokenspeed_proto::SamplingParams {
                n: 2,
                ..Default::default()
            }))
            .collect();
        assert!(subs.iter().all(|sub| sub
            .sampling_params
            .as_ref()
            .expect("sampling params")
            .sampling_seed
            .is_none()));
    }

    /// n=2 over TokenSpeed: two engine-side requests with distinct sub-rids
    /// (delivered in one wire batch), two indexed `Complete`s, and the shared
    /// prompt reported in full on each (the pipeline de-duplicates via max, so
    /// prompt tokens are not counted n times).
    #[tokio::test]
    async fn generate_e2e_fans_out_n2_tokenspeed() {
        use engine_zmq_client::{
            codec::{decode_msgpack, encode_msgpack},
            protocol::tokenspeed::{
                output::BatchTokenIDOutSlim,
                request::{TokenSpeedRequestType, TokenizedGenerateReqInput},
            },
        };

        let (client, engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;

        #[expect(
            clippy::disallowed_methods,
            reason = "engine task ends after responding"
        )]
        let engine_task = tokio::spawn(async move {
            let (mut input, mut output) = engine.split();
            let mut rids = Vec::new();
            for _ in 0..2 {
                let frames = input.recv_frames().await.unwrap();
                assert_eq!(
                    TokenSpeedRequestType::from_frame(frames[0].as_ref()),
                    Some(TokenSpeedRequestType::Add)
                );
                let request: TokenizedGenerateReqInput =
                    decode_msgpack(frames[1].as_ref()).unwrap();
                assert_eq!(request.sampling_params.n, 1);
                // TokenSpeed has no seed on the wire; the engine derives one from
                // the (unique) rid so all TP/DP ranks agree.
                assert_eq!(request.sampling_params.seed, None);
                rids.push(request.rid.clone());
            }
            assert_eq!(
                rids,
                vec!["r1-0".to_string(), "r1-1".to_string()],
                "sub-rids must be unique per sub"
            );
            // Both subs finish in one wire batch (the batch demux fans them
            // back out to their sub-streams).
            let done = BatchTokenIDOutSlim {
                rids: vec!["r1-0".into(), "r1-1".into()],
                output_ids: vec![vec![10], vec![11]],
                finished_reasons: vec!["stop".into(), "stop".into()],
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

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams {
            n: 2,
            ..Default::default()
        });
        req.request_id = "r1".to_string();
        let mut stream = client.generate_tokenspeed(req).await.expect("generate");

        let mut completes = Vec::new();
        while let Some(item) = stream.next().await {
            match item.expect("stream item").response {
                Some(vllm::generate_response::Response::Complete(complete)) => {
                    completes.push(complete);
                }
                Some(vllm::generate_response::Response::Chunk(_)) | None => {}
            }
        }
        completes.sort_by_key(|complete| complete.index);
        assert_eq!(completes.len(), 2, "one Complete per fanned-out sub");
        assert_eq!(completes[0].index, 0);
        assert_eq!(completes[0].output_ids, vec![10]);
        assert_eq!(completes[1].index, 1);
        assert_eq!(completes[1].output_ids, vec![11]);
        // Each sub reports the full shared prompt; the pipeline maxes, so
        // usage is not double-counted.
        assert!(completes.iter().all(|complete| complete.prompt_tokens == 3));

        engine_task.await.unwrap();
    }

    #[test]
    fn an_engine_abort_is_the_status_its_attribution_means() {
        let rows = [
            (
                Some(400),
                Some("Invalid request: too long"),
                tonic::Code::InvalidArgument,
                "Invalid request: too long",
            ),
            (
                Some(429),
                None,
                tonic::Code::ResourceExhausted,
                BARE_ENGINE_ABORT,
            ),
            (
                None,
                Some("Unknown error"),
                tonic::Code::Internal,
                "Unknown error",
            ),
            (None, None, tonic::Code::Internal, BARE_ENGINE_ABORT),
        ];
        for (status, words, code, message) in rows {
            let got = engine_abort(status, words.map(str::to_string));
            assert_eq!(
                (got.code(), got.message()),
                (code, message),
                "{status:?} {words:?}"
            );
        }
    }

    #[test]
    fn tokenspeed_finish_reason_normalizes() {
        assert_eq!(normalize_finish_reason("stop"), "stop");
        assert_eq!(normalize_finish_reason("length"), "length");
        assert_eq!(normalize_finish_reason("abort"), "abort");
        assert_eq!(normalize_finish_reason("error"), "error");
        // An unknown wire value falls back to "stop".
        assert_eq!(normalize_finish_reason("garbage"), "stop");
    }

    /// An engine abort ends the stream as the engine's Python servicer ends
    /// the same finish. On an engine that declares the finish-detail columns:
    /// a status goes through the shared table with the engine's words (a 400
    /// at admission is INVALID_ARGUMENT, a full queue's 429
    /// RESOURCE_EXHAUSTED), an abort without a status is INTERNAL with its
    /// words. On an engine that declares no such column the same 400 frame
    /// is INTERNAL with the fixed sentence: the columns are never read by a
    /// pinned position, and the reason did not travel.
    #[tokio::test]
    async fn an_attributed_abort_ends_the_stream_with_the_engines_status_and_words() {
        use engine_zmq_client::{
            codec::encode_msgpack,
            mock_engine::default_ready_response,
            protocol::tokenspeed::output::{
                BatchTokenIDOutSlim, BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG,
                FINISHED_MESSAGES, FINISHED_STATUS_CODES,
            },
        };

        use crate::test_support::connected_pair_declaring;

        const REFUSAL: &str = "Invalid request: the input (8191 tokens) exceeds the engine's \
                               maximum input length (8190 tokens)";
        let mut declaring = default_ready_response();
        declaring.positional_layouts.insert(
            BATCH_TOKEN_ID_OUT_SLIM_TAG.to_string(),
            BASE_COLUMN_NAMES
                .iter()
                .copied()
                .chain([FINISHED_STATUS_CODES, FINISHED_MESSAGES])
                .map(str::to_string)
                .collect(),
        );
        /// One abort frame and what the client reads for it.
        struct Case {
            rid: &'static str,
            status: Option<u16>,
            words: Option<&'static str>,
            /// Whether the engine declares the finish-detail columns.
            declared: bool,
            expected_code: tonic::Code,
            expected_words: &'static str,
        }
        let cases = [
            Case {
                rid: "r1",
                status: Some(400),
                words: Some(REFUSAL),
                declared: true,
                expected_code: tonic::Code::InvalidArgument,
                expected_words: REFUSAL,
            },
            Case {
                rid: "r2",
                status: Some(429),
                words: None,
                declared: true,
                expected_code: tonic::Code::ResourceExhausted,
                expected_words: BARE_ENGINE_ABORT,
            },
            Case {
                rid: "r3",
                status: None,
                words: Some("Unknown error"),
                declared: true,
                expected_code: tonic::Code::Internal,
                expected_words: "Unknown error",
            },
            Case {
                rid: "r4",
                status: Some(400),
                words: Some(REFUSAL),
                declared: false,
                expected_code: tonic::Code::Internal,
                expected_words: BARE_ENGINE_ABORT,
            },
        ];
        for Case {
            rid,
            status,
            words,
            declared,
            expected_code,
            expected_words,
        } in cases
        {
            let ready = if declared {
                declaring.clone()
            } else {
                default_ready_response()
            };
            let (client, engine, _dir) =
                connected_pair_declaring(RuntimeType::TokenSpeed, ready).await;
            #[expect(
                clippy::disallowed_methods,
                reason = "engine task ends after responding"
            )]
            let engine_task = tokio::spawn(async move {
                let (mut input, mut output) = engine.split();
                let _ = input.recv_frames().await.unwrap();
                let done = BatchTokenIDOutSlim {
                    rids: vec![rid.into()],
                    output_ids: vec![vec![]],
                    finished_reasons: vec!["abort".into()],
                    prompt_tokens: vec![8191],
                    completion_tokens: vec![0],
                    cached_tokens: vec![0],
                    output_token_logprobs_val: vec![vec![]],
                    output_token_logprobs_idx: vec![vec![]],
                    finished_status_codes: vec![status],
                    finished_messages: vec![words.map(str::to_string)],
                    ..Default::default()
                };
                output
                    .send_frames(vec![bytes::Bytes::from(encode_msgpack(&done).unwrap())])
                    .await
                    .unwrap();
                (input, output)
            });
            let req = tokenspeed_proto::GenerateRequest {
                request_id: rid.to_string(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    original_text: String::new(),
                }),
                sampling_params: Some(tokenspeed_proto::SamplingParams {
                    max_new_tokens: Some(1),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            };
            let mut stream = client.generate_tokenspeed(req).await.expect("generate");
            let item = stream.next().await.expect("an item");
            let error = item.expect_err("the engine's abort is a status");
            assert_eq!(error.code(), expected_code, "{rid}");
            assert_eq!(error.message(), expected_words, "{rid}");
            drop(stream);
            let _ = engine_task.await.unwrap();
        }
    }

    /// An engine has no abort code for its grammar: an `abort` the engine did
    /// not attribute (no status on the frame, or an engine without the
    /// finish-detail columns) on a constrained request is as often a pause
    /// aborting every request in flight (the finish an RL driver resubmits
    /// on) as anything else, an `error` a transfer or numerical failure. Both
    /// keep the shape every request has, the `abort` the internal status
    /// naming an engine abort and the `error` the engine's own report;
    /// neither is the constraint-failure status, which only an engine's own
    /// attribution raises.
    #[tokio::test]
    async fn an_abort_or_error_finish_of_a_constrained_request_keeps_the_engines_own_shape() {
        use engine_zmq_client::{
            codec::encode_msgpack, protocol::tokenspeed::output::BatchTokenIDOutSlim,
        };
        use smg_grpc_client::is_constraint_failure;

        let (client, engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;
        let cases = [
            ("r1", "abort", true),
            ("r2", "error", true),
            ("r3", "abort", false),
            ("r4", "error", false),
        ];

        #[expect(
            clippy::disallowed_methods,
            reason = "engine task ends after responding"
        )]
        let engine_task = tokio::spawn(async move {
            let (mut input, mut output) = engine.split();
            for (rid, finish, _) in cases {
                let _ = input.recv_frames().await.unwrap();
                let done = BatchTokenIDOutSlim {
                    rids: vec![rid.into()],
                    output_ids: vec![vec![]],
                    finished_reasons: vec![finish.into()],
                    prompt_tokens: vec![3],
                    completion_tokens: vec![0],
                    cached_tokens: vec![0],
                    output_token_logprobs_val: vec![vec![]],
                    output_token_logprobs_idx: vec![vec![]],
                    ..Default::default()
                };
                output
                    .send_frames(vec![bytes::Bytes::from(encode_msgpack(&done).unwrap())])
                    .await
                    .unwrap();
            }
            // Keep the peer alive until the frontend has consumed the replies.
            (input, output)
        });

        for (rid, finish, constrained) in cases {
            let req = tokenspeed_proto::GenerateRequest {
                request_id: rid.to_string(),
                tokenized: Some(tokenspeed_proto::TokenizedInput {
                    input_ids: vec![1, 2, 3],
                    original_text: String::new(),
                }),
                sampling_params: Some(tokenspeed_proto::SamplingParams {
                    max_new_tokens: Some(8),
                    constraint: constrained.then(|| {
                        tokenspeed_proto::sampling_params::Constraint::JsonSchema(
                            r#"{"type":"object"}"#.to_string(),
                        )
                    }),
                    ..Default::default()
                }),
                stream: true,
                ..Default::default()
            };
            let mut stream = client.generate_tokenspeed(req).await.expect("generate");
            let item = stream.next().await.expect("an item");
            if finish == "error" {
                let error = item.expect_err("an error");
                assert_eq!(error.code(), tonic::Code::Internal, "{rid}");
                assert_eq!(
                    error.message(),
                    "engine finished the request with an error (see engine logs)",
                    "{rid}: the engine's own report, word for word"
                );
                assert!(!is_constraint_failure(&error), "{rid}: {error}");
            } else {
                let error = item.expect_err("an engine abort");
                assert_eq!(
                    error.code(),
                    tonic::Code::Internal,
                    "{rid} (constrained: {constrained})"
                );
                assert_eq!(error.message(), BARE_ENGINE_ABORT, "{rid}");
                assert!(!is_constraint_failure(&error), "{rid}: {error}");
            }
        }
        engine_task.await.unwrap();
    }

    fn encode_proto(room: i64) -> smg_grpc_client::tokenspeed_encoder_proto::EncodeRequest {
        use smg_grpc_client::tokenspeed_encoder_proto::{EncodeItemAssignment, EncodeRequest};

        let tensor = |dtype: &str, shape: Vec<u32>, bytes: Vec<u8>| tokenspeed_proto::TensorData {
            dtype: dtype.to_string(),
            shape,
            payload: Some(tokenspeed_proto::tensor_data::Payload::Inline(bytes.into())),
        };
        EncodeRequest {
            request_id: "e1".to_string(),
            mm_inputs: Some(tokenspeed_proto::MultimodalInputs {
                items: vec![tokenspeed_proto::MultimodalItem {
                    modality: common::Modality::Image as i32,
                    content_hash: 0xDEAD_BEEFu64.to_le_bytes().to_vec(),
                    encoder_input: Some(tensor("bfloat16", vec![3, 2], (0u8..12).collect())),
                    model_specific_tensors: [(
                        "vit_grid".to_string(),
                        tensor(
                            "uint32",
                            vec![1, 3],
                            vec![1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0],
                        ),
                    )]
                    .into_iter()
                    .collect(),
                    placeholders: vec![tokenspeed_proto::PlaceholderRange {
                        offset: 1,
                        length: 3,
                    }],
                    placeholder_token_id: Some(9),
                }],
            }),
            items: vec![EncodeItemAssignment {
                bootstrap_room: room,
            }],
        }
    }

    /// An `Encode` translates with the gRPC servicer's rules: the worker's
    /// own rendezvous and the room, the item's identity as the generate path
    /// derives it (the content-hash fold, the pad value, the placeholder
    /// spans as offsets), its feature and model-specific tensors; no
    /// `mm_inputs`, two items, no room, no feature, an empty request id are
    /// refused in the servicer's words.
    #[test]
    fn an_encode_request_translates_with_the_grpc_servicers_rules() {
        let rendezvous = EncodeRendezvous {
            bootstrap_host: "10.0.0.9".to_string(),
            bootstrap_port: 8998,
        };
        let wire = translate_encode_request(encode_proto(41), &rendezvous).expect("translates");
        assert_eq!(wire.request_id, "e1");
        assert_eq!(wire.bootstrap_host, "10.0.0.9");
        assert_eq!(wire.bootstrap_port, 8998);
        assert_eq!(wire.bootstrap_room, 41);
        assert_eq!(wire.items.len(), 1);
        let item = &wire.items[0];
        assert_eq!(item.modality, TokenSpeedWireModality::Image);
        assert_eq!(item.hash, 0xDEAD_BEEF);
        assert_eq!(
            item.pad_value,
            mm_pad_value(TokenSpeedWireModality::Image, 0xDEAD_BEEF)
        );
        assert_eq!(item.offsets, vec![(1, 3)]);
        assert!(item.feature.is_some());
        assert!(item.model_specific_data.contains_key("vit_grid"));
        assert_eq!(item.encode_handshake, None);

        let mut no_inputs = encode_proto(1);
        no_inputs.mm_inputs = None;
        let mut two_items = encode_proto(2);
        let twin = two_items.mm_inputs.as_ref().unwrap().items[0].clone();
        two_items.mm_inputs.as_mut().unwrap().items.push(twin);
        let mut no_room = encode_proto(3);
        no_room.items.clear();
        let mut no_feature = encode_proto(4);
        no_feature.mm_inputs.as_mut().unwrap().items[0].encoder_input = None;
        let mut no_id = encode_proto(5);
        no_id.request_id.clear();
        for (request, words) in [
            (no_inputs, "EncodeRequest.mm_inputs is required"),
            (
                two_items,
                "EncodeRequest must contain exactly one mm item and one room assignment",
            ),
            (
                no_room,
                "EncodeRequest must contain exactly one mm item and one room assignment",
            ),
            (no_feature, "encode MultimodalItem carried no encoder_input"),
            (no_id, "request_id is required"),
        ] {
            assert_eq!(
                translate_encode_request(request, &rendezvous).unwrap_err(),
                words
            );
        }
    }
}
