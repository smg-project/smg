//! TokenSpeed dialect: proto request → scheduler request translation and
//! scheduler output → vLLM-proto response mapping.

use std::collections::BTreeMap;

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
            output::{RequestTiming, SlimOutputLayout, TokenSpeedOutput},
            request::{TokenSpeedEncodeRequest, TokenizedGenerateReqInput},
            sampling::SamplingParams as TokenSpeedSamplingParams,
            TokenSpeedProtocol,
        },
        EngineProtocol,
    },
    ConnectedEngine, EngineId,
};
use futures::Stream;
use openai_protocol::worker::WorkerType;
use smg_grpc_client::{common_proto as common, tokenspeed_proto, vllm_proto as vllm};
use tokio::time::Instant;
use tracing::warn;

use crate::{
    abort_status::engine_abort_status,
    client::{declared_worker_type, ObservedRankLoad},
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
    Tag(&'a str),
    DemoteIdleChildren {
        id: &'a str,
        parent: Option<&'a str>,
    },
}

/// Streaming generate output for one TokenSpeed sub-request, mapping each `TokenSpeedOutput` to a
/// vLLM-proto `GenerateResponse`, tagged with this sub's choice `index`.
pub struct TokenSpeedGenerateStream {
    inner: TokenSpeedStream,
    session: Option<session_cache::SessionUse>,
    state: StreamState,
    requested_ranks: usize,
    /// Choice index stamped on every chunk/complete (0 for n=1; the fan-out
    /// position for n>1) — the proto field the pipeline demuxes choices by.
    index: u32,
    /// Terminal `Complete` held back when the finish tick also carried new tokens: streaming
    /// frontends decode text/logprobs from chunks only, so the delta goes out as a `Chunk` first.
    pending: Option<vllm::GenerateResponse>,
    /// The proto carries prompt logprobs on the first token-bearing chunk only.
    input_logprobs_emitted: bool,
    prefill_sample: Option<(u32, f64, f64, Instant)>,
    prefill_sampled: bool,
}

impl TokenSpeedGenerateStream {
    pub(crate) fn new(
        inner: TokenSpeedStream,
        index: usize,
        requested_ranks: i32,
        session: Option<session_cache::SessionUse>,
    ) -> Self {
        Self {
            inner,
            session,
            state: StreamState::default(),
            requested_ranks: usize::try_from(requested_ranks).unwrap_or(0),
            index: index as u32,
            pending: None,
            input_logprobs_emitted: false,
            prefill_sample: None,
            prefill_sampled: false,
        }
    }

    /// Engine-timed `(computed_tokens, prefill_secs, decode_tail_secs, received_at)`, once.
    pub fn take_prefill_sample(&mut self) -> Option<(u32, f64, f64, Instant)> {
        self.prefill_sample.take()
    }

    /// Monotonic instant captured when this sub-request entered the input queue.
    pub fn submitted_at(&self) -> Instant {
        self.inner.submitted_at()
    }

    /// Batch receipt instant captured on the PULL socket for the last yielded output.
    pub fn last_received_at(&self) -> Option<Instant> {
        self.inner.last_received_at()
    }

    /// The choice index this stream stamps on its responses.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// The engine-side id of this choice's request.
    pub fn request_id(&self) -> &str {
        self.inner.request_id()
    }

    /// The data-parallel rank this choice's request went to; `None` for an engine whose identity
    /// names no index.
    pub fn engine_index(&self) -> Option<u32> {
        self.inner.engine_index()
    }

    /// The ZMQ identity of the engine serving this choice.
    pub fn engine_id(&self) -> &EngineId {
        self.inner.engine_id()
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

/// Convert a vLLM-proto response of a TokenSpeed stream to the TokenSpeed proto, adding the
/// `request_id` the vLLM proto has no slot for.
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
        let timing = output.request_timing;
        // The columns TokenSpeed shares with the other slim wires (counts,
        // sampled and ranked logprobs, prompt logprobs) are mapped once for
        // all of them.
        let response = map_slim_output(
            &mut self.state,
            self.index,
            slim_record(output, self.requested_ranks),
            finish,
            &mut self.pending,
            &mut self.input_logprobs_emitted,
        );
        if !self.prefill_sampled {
            if let Some((prefill, tail)) = timing.and_then(RequestTiming::prefill_timing_secs) {
                self.prefill_sampled = true;
                let state = &self.state;
                let at = self.last_received_at().unwrap_or_else(Instant::now);
                let computed = state.prompt_tokens.saturating_sub(state.cached_tokens);
                self.prefill_sample = Some((computed, prefill, tail, at));
            }
        }
        Ok(response)
    }
}

fn slim_record(output: TokenSpeedOutput, requested_ranks: usize) -> SglangOutput {
    let mut record = SglangOutput {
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
    };
    // Remove scheduler padding before a chunk and its cumulative completion
    // share the row. A row whose ids and scores differ in width pairs nothing.
    let outputs = record
        .output_top_logprobs_idx
        .iter_mut()
        .zip(&mut record.output_top_logprobs_val);
    let inputs = record
        .input_top_logprobs_idx
        .iter_mut()
        .zip(&mut record.input_top_logprobs_val);
    let mut unpaired = 0;
    for (ids, values) in outputs.chain(inputs) {
        let width = if ids.len() == values.len() {
            requested_ranks
        } else {
            unpaired += 1;
            0
        };
        ids.truncate(width);
        values.truncate(width);
    }
    if unpaired > 0 {
        warn!(
            request_id = %record.request_id,
            unpaired, "Dropped ranked logprob rows whose ids and values differ in width"
        );
    }
    record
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

/// What a multimodal item's `image_grid_thw` / `video_grid_thw` tensors mean for the model served:
/// the inputs of an MRoPE position table, or the patch layout a vision tower reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GridTensors {
    Computed(PositionRule),
    /// A request of this family must never reach the engine with empty position slots (its executor
    /// would take 1-D positions silently), so every multimodal item is refused.
    Unavailable(RuleFamily),
    Positions,
    PatchLayout,
}

impl GridTensors {
    /// The reading of the facts a TokenSpeed engine declared at its handshake; an engine that
    /// declares nothing gets [`Self::Positions`].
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

    /// The family comes first: a checkpoint with a rule takes it whatever `mrope_positions` says,
    /// since `Some(false)` would ship empty position slots the engine fills with 1-D positions.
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

pub(crate) struct TokenSpeedConnection<'a> {
    pub(crate) grid_tensors: GridTensors,
    /// `0` bounds no prompt from above; an empty prompt or one that fills the window is refused.
    pub(crate) max_model_len: u64,
    pub(crate) ranks: &'a RankIndices,
    pub(crate) logprobs: LogprobColumns,
    pub(crate) yields: &'a PinYieldNote,
}

pub(crate) fn translate_request_tokenspeed_for(
    req: tokenspeed_proto::GenerateRequest,
    connection: &TokenSpeedConnection<'_>,
) -> Result<TokenizedGenerateReqInput, String> {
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
    let (bootstrap_host, bootstrap_port, bootstrap_room) = match req.kv_bootstrap_info {
        Some(info) => (
            (!info.bootstrap_host.is_empty()).then_some(info.bootstrap_host),
            Some(info.bootstrap_port),
            Some(info.bootstrap_room),
        ),
        None => (None, None, None),
    };
    let (peer_holder, peer_expected_tokens) = req
        .peer_prefix_hint
        .filter(|hint| !hint.holder.is_empty())
        .map(|hint| (hint.holder, hint.expected_tokens))
        .unzip();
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
    // The translator cannot tell the prefill side apart (the rendezvous rides on both), so a
    // disaggregated request passes a feature-less item on either side, as the Python servicer does.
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
    // The engine's prompt bound lives in the frontend this wire bypasses and its scheduler admits
    // any length, so the window is judged here; an unset `max_new_tokens` stays unset.
    let room = admit_prompt(input_ids.len(), max_model_len)?;
    // The smallest ranked row has two entries. Declared columns can be
    // prefill-only, so asking for that row on a decode step can abort generation.
    let budget = req
        .sampling_params
        .as_ref()
        .and_then(|sp| sp.max_new_tokens)
        .map_or(room, |limit| limit.min(room));
    let prefill_only = !ranks.is_decode() && budget == 1;
    let top_logprobs_num = match req.top_logprobs_num {
        1 if req.return_logprob && !req.stream && logprobs.top && prefill_only => 2,
        ..=1 => 0,
        count if logprobs.top => count.unsigned_abs(),
        _ => {
            return Err(
                "top_logprobs are not supported over the TokenSpeed ZMQ backend".to_string(),
            );
        }
    };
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
        top_logprobs_num,
        stream: req.stream,
        input_ids_unpadded,
        multimodal_inputs,
        bootstrap_host,
        bootstrap_port,
        bootstrap_room,
        peer_holder,
        peer_expected_tokens,
        data_parallel_rank,
        // Every other field keeps its neutral default (text requests do not
        // even emit the fields after `stream`; the engine fills them from
        // defaults).
        ..TokenizedGenerateReqInput::default()
    })
}

/// Which logprob columns the connected engines report beside the sampled
/// tokens', read off their declared output layouts: every engine must declare
/// a column for the request to ask for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LogprobColumns {
    pub(crate) prompt: bool,
    /// Each new token's top-k candidates.
    pub(crate) top: bool,
}

impl LogprobColumns {
    pub(crate) fn of(engines: &[ConnectedEngine]) -> (Self, SlimOutputLayout) {
        let layouts: Vec<SlimOutputLayout> = engines
            .iter()
            .map(|engine| TokenSpeedProtocol::read_layout(&engine.ready_response))
            .collect();
        let shared = TokenSpeedProtocol::shared_layout(&layouts);
        let prompt = shared.carries_prompt_logprobs();
        let top = shared.carries_top_logprobs();
        (Self { prompt, top }, shared)
    }
}

/// Indices follow the ranks' declared order, not connection order: the decode receiver looks up KV
/// on the prefill rank of the room's residue, so a mismatch is a silent transfer miss. Outputs
/// arrive on one shared PULL socket without a ZMQ identity, so `batch.engine_index` is the only
/// attribution (engine index for indexed peers, declared rank for opaque encoders).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RankIndices {
    indices: Vec<Option<u32>>,
    rank_by_index: std::collections::HashMap<u32, u32>,
    decode: bool,
}

impl RankIndices {
    fn from_slots(indices: Vec<Option<u32>>, decode: bool) -> Self {
        let mut rank_by_index = std::collections::HashMap::with_capacity(indices.len());
        for (rank, slot) in indices.iter().enumerate() {
            if let (Ok(rank), Some(index)) = (u32::try_from(rank), *slot) {
                rank_by_index.insert(index, rank);
            }
        }
        Self {
            indices,
            rank_by_index,
            decode,
        }
    }

    pub(crate) fn of(engines: &[ConnectedEngine]) -> Self {
        let decode = !engines.is_empty()
            && engines.iter().all(|engine| {
                declared_worker_type(&engine.ready_response) == Some(WorkerType::Decode)
            });
        let mut declared: Vec<(u32, u32)> = engines
            .iter()
            .map(|e| {
                let r = e.ready_response.data_parallel_rank;
                (r, e.engine_id.engine_index().unwrap_or(r))
            })
            .collect();
        declared.sort_unstable();
        if declared
            .iter()
            .enumerate()
            .all(|(rank, (declared_rank, _))| u32::try_from(rank) == Ok(*declared_rank))
        {
            let mut by_key: std::collections::HashMap<u32, Vec<u32>> = Default::default();
            for &(rank, key) in &declared {
                by_key.entry(key).or_default().push(rank);
            }
            for (&wire_key, ranks) in by_key.iter().filter(|(_, r)| r.len() > 1) {
                warn!(
                    wire_key,
                    ?ranks,
                    "TokenSpeed peers share a wire load key; omitting rank loads"
                );
            }
            let slots = declared
                .into_iter()
                .map(|(_, k)| (by_key[&k].len() == 1).then_some(k))
                .collect();
            return Self::from_slots(slots, decode);
        }
        let Some(mut indices) = engines
            .iter()
            .map(|engine| engine.engine_id.engine_index())
            .collect::<Option<Vec<u32>>>()
        else {
            let declared_ranks: Vec<u32> = declared.iter().map(|&(rank, _)| rank).collect();
            warn!(
                peers = engines.len(),
                ?declared_ranks,
                "TokenSpeed peers have an opaque identity without declared ranks 0..n-1; \
                 omitting rank loads"
            );
            return Self::from_slots(Vec::new(), decode);
        };
        indices.sort_unstable();
        Self::from_indices(indices, decode)
    }

    fn from_indices(indices: Vec<u32>, decode: bool) -> Self {
        Self::from_slots(indices.into_iter().map(Some).collect(), decode)
    }

    #[cfg(test)]
    pub(crate) fn new(indices_by_rank: Vec<u32>) -> Self {
        Self::from_indices(indices_by_rank, false)
    }

    #[cfg(test)]
    pub(crate) fn decode(indices_by_rank: Vec<u32>) -> Self {
        Self::from_indices(indices_by_rank, true)
    }

    pub(crate) fn len(&self) -> usize {
        self.indices.len()
    }

    pub(crate) fn is_decode(&self) -> bool {
        self.decode
    }

    pub(crate) fn load_keys(&self) -> std::collections::HashSet<u32> {
        self.rank_by_index.keys().copied().collect()
    }

    pub(crate) fn index_of(&self, rank: u32) -> Option<u32> {
        self.indices.get(usize::try_from(rank).ok()?).copied()?
    }

    pub(crate) fn rank_of_index(&self, index: u32) -> Option<u32> {
        self.rank_by_index.get(&index).copied()
    }
}

#[derive(Debug)]
pub(crate) struct TokenSpeedHandshakes {
    pub(crate) can_tag_sessions: bool,
    pub(crate) takes_peer_holder: bool,
    pub(crate) takes_generate: bool,
    pub(crate) carries_request_timing: bool,
    pub(crate) ranks: RankIndices,
    pub(crate) encoders: Vec<EngineId>,
    pub(crate) logprobs: LogprobColumns,
    pub(crate) grid_tensors: GridTensors,
}

impl TokenSpeedHandshakes {
    pub(crate) fn declared(engines: &[ConnectedEngine]) -> Self {
        let ranks = RankIndices::of(engines);
        let takes_encode = |engine: &ConnectedEngine| {
            engine
                .ready_response
                .lists_request_kind(REQUEST_KIND_ENCODE)
        };
        // A room minted for a rank must follow its declared rank even if the ZMQ identities are
        // numbered in a different order.
        let encoders = if ranks.len() == engines.len()
            && engines
                .iter()
                .all(|e| takes_encode(e) && e.engine_id.engine_index().is_some())
        {
            ranks
                .indices
                .iter()
                .flatten()
                .copied()
                .map(EngineId::from_engine_index)
                .collect()
        } else {
            let mut encoders: Vec<&ConnectedEngine> = engines
                .iter()
                .filter(|engine| takes_encode(engine))
                .collect();
            let mut by_rank = encoders.clone();
            by_rank.sort_by_key(|engine| engine.ready_response.data_parallel_rank);
            if by_rank
                .iter()
                .zip(0..)
                .all(|(engine, rank)| engine.ready_response.data_parallel_rank == rank)
            {
                encoders = by_rank;
            } else if encoders.len() > 1
                && encoders
                    .iter()
                    .any(|engine| engine.engine_id.engine_index().is_none())
            {
                warn!(
                    encoders = encoders.len(),
                    "Encode rooms follow the order of the encoders' identities: their declared \
                     ranks are not 0 to n-1, and an identity is not an engine index"
                );
            }
            encoders
                .into_iter()
                .map(|engine| engine.engine_id.clone())
                .collect()
        };
        let every_engine = |declares: fn(&EngineCoreReadyResponse) -> bool| {
            !engines.is_empty()
                && engines
                    .iter()
                    .all(|engine| declares(&engine.ready_response))
        };
        let (logprobs, shared) = LogprobColumns::of(engines);
        let carries_request_timing = shared.request_timing.is_some()
            && every_engine(|r| r.disaggregation_role() != Some("prefill"));
        Self {
            can_tag_sessions: every_engine(TokenSpeedProtocol::supports_cache_session_id),
            // A decode engine reads from no peer, and a pair sends it a copy of the prefill's
            // request, hint and all.
            takes_peer_holder: !ranks.is_decode()
                && every_engine(TokenSpeedProtocol::supports_peer_holder),
            takes_generate: engines
                .iter()
                .any(|engine| engine.ready_response.takes_generate()),
            carries_request_timing,
            ranks,
            encoders,
            logprobs,
            grid_tensors: engines.first().map_or(GridTensors::Positions, |engine| {
                GridTensors::declared(&engine.ready_response)
            }),
        }
    }
}

/// A rank worker reads its own rank's entry, so the entries carry the number a pin reaches the rank
/// by.
pub(crate) fn loads_by_rank(
    ranks: &RankIndices,
    load_of: impl Fn(u32) -> Option<ObservedRankLoad>,
) -> Vec<ObservedRankLoad> {
    (0..ranks.len())
        .filter_map(|rank| {
            let rank = u32::try_from(rank).ok()?;
            let mut load = load_of(ranks.index_of(rank)?)?;
            load.snapshot.dp_rank = i32::try_from(rank).ok()?;
            Some(load)
        })
        .collect()
}

/// On a prefill engine a disaggregated request goes to `room % ranks`, where the decode receiver
/// finds the KV, so a disagreeing pin yields there and is never refused; a decode engine finds the
/// KV from any rank, so it honours a pin.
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
        // The proto and engine modality enums disagree (proto: AUDIO=2, VIDEO=3; engine: VIDEO=2,
        // AUDIO=3): translate, never pass through.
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
        let grid = match rule {
            // The Omni rule reads the modality's own grid, as the engine's `_omni_media_segments`
            // does; the Qwen3.5 rule the first key an item carries, image before video.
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
        for key in ["image_grid_thw", "video_grid_thw"] {
            if grid_tensors == GridTensors::Positions && model_specific_data.contains_key(key) {
                return Err(format!(
                    "multimodal item carries {key:?}: MRoPE position tensors of this model are \
                     not derivable over the TokenSpeed ZMQ wire (the Qwen3.5 lineage's, \
                     Qwen3-Omni's and GLM-5.4's are); use the gRPC transport for this model"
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

/// The hash is the u64 little-endian fold of the leading content-hash bytes, as the gRPC servicer's
/// `int.from_bytes(content_hash[:8], "little")`, so an item hashes identically on both transports.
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

/// The encode worker's host and `--disaggregation-bootstrap-port`, named by every encode request
/// so the prefill side can pull the embedding from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodeRendezvous {
    pub bootstrap_host: String,
    pub bootstrap_port: i32,
}

/// Translate an `Encode` RPC into the encode worker's wire request; an error unless it carries
/// exactly one multimodal item, with an inline feature, and one room assignment.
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

/// Convert an inline proto tensor to the wire `(dtype, shape, data)` tuple without copying its
/// bytes; an error for a non-inline payload or a byte length that does not fit a known dtype.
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
    // The engine silently drops a malformed frame with no terminal frame back, so a byte-count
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

/// `None` for unrecognized dtypes, which pass through unvalidated rather than rejected.
pub fn tensor_dtype_width(dtype: &str) -> Option<usize> {
    match dtype {
        "float64" | "int64" | "uint64" => Some(8),
        "float32" | "int32" | "uint32" => Some(4),
        "bfloat16" | "float16" | "int16" | "uint16" => Some(2),
        "uint8" | "int8" | "bool" => Some(1),
        _ => None,
    }
}

/// The engine skips its decode-time re-derivation once `is_normalized` is set, so derived fields
/// must be resolved before encoding.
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

pub(crate) fn constraint_ref(sp: &tokenspeed_proto::SamplingParams) -> Option<ConstraintRef<'_>> {
    use tokenspeed_proto::sampling_params::Constraint;
    Some(match sp.constraint.as_ref()? {
        Constraint::JsonSchema(schema) => ConstraintRef::JsonSchema(schema),
        Constraint::Regex(regex) => ConstraintRef::Regex(regex),
        Constraint::EbnfGrammar(grammar) => ConstraintRef::Ebnf(grammar),
        Constraint::StructuralTag(tag) => ConstraintRef::StructuralTag(tag),
    })
}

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

pub(crate) const BARE_ENGINE_ABORT: &str =
    "the engine aborted the request (its reason stays in the engine's log on this wire)";

pub(crate) fn engine_abort(status: Option<u16>, message: Option<String>) -> tonic::Status {
    engine_abort_status(
        status,
        message.unwrap_or_else(|| BARE_ENGINE_ABORT.to_string()),
    )
}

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
pub(crate) mod tests {
    use engine_zmq_client::mock_engine::default_ready_response;
    use openai_protocol::worker::RuntimeType;

    use super::*;
    use crate::test_support::{connected_pair, two_logprob_chunks_then_the_complete};

    mod logprobs;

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
        assert!(!declared.carries_request_timing);
    }

    #[test]
    fn request_timing_capability_follows_layout_and_role() {
        use engine_zmq_client::protocol::tokenspeed::output::{
            BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, REQUEST_TIMING,
        };
        let ready_with = |with_timing: bool, role: Option<&str>| {
            let mut ready = default_ready_response();
            ready.disaggregation_mode = role.map(str::to_owned);
            let mut cols: Vec<String> = BASE_COLUMN_NAMES.iter().map(|s| (*s).to_owned()).collect();
            if with_timing {
                cols.push(REQUEST_TIMING.to_owned());
            }
            ready
                .positional_layouts
                .insert(BATCH_TOKEN_ID_OUT_SLIM_TAG.to_owned(), cols);
            ConnectedEngine {
                engine_id: EngineId::from_engine_index(0),
                ready_response: ready,
            }
        };
        assert!(TokenSpeedHandshakes::declared(&[ready_with(true, None)]).carries_request_timing);
        assert!(
            TokenSpeedHandshakes::declared(&[ready_with(true, Some("decode"))])
                .carries_request_timing
        );
        assert!(
            !TokenSpeedHandshakes::declared(&[ready_with(true, Some("prefill"))])
                .carries_request_timing
        );
        assert!(!TokenSpeedHandshakes::declared(&[ready_with(false, None)]).carries_request_timing);

        let mut shifted = ready_with(false, None);
        shifted.engine_id = EngineId::from_engine_index(1);
        shifted
            .ready_response
            .positional_layouts
            .get_mut(BATCH_TOKEN_ID_OUT_SLIM_TAG)
            .unwrap()
            .extend(["unknown_col".to_owned(), REQUEST_TIMING.to_owned()]);
        assert!(
            !TokenSpeedHandshakes::declared(&[ready_with(true, None), shifted])
                .carries_request_timing
        );
        let mut same_rank1 = ready_with(true, None);
        same_rank1.engine_id = EngineId::from_engine_index(1);
        assert!(
            TokenSpeedHandshakes::declared(&[ready_with(true, None), same_rank1])
                .carries_request_timing
        );
    }

    #[test]
    fn logprob_capabilities_follow_shared_negotiated_layout() {
        use engine_zmq_client::protocol::tokenspeed::output::{
            BASE_COLUMN_NAMES, BATCH_TOKEN_ID_OUT_SLIM_TAG, INPUT_TOKEN_LOGPROBS_IDX,
            INPUT_TOKEN_LOGPROBS_VAL, OUTPUT_TOP_LOGPROBS_IDX, OUTPUT_TOP_LOGPROBS_VAL,
        };
        let rank = |index: u32, extra: &[&str]| {
            let mut ready = default_ready_response();
            let cols: Vec<String> = BASE_COLUMN_NAMES
                .iter()
                .chain(extra.iter())
                .map(|s| (*s).to_owned())
                .collect();
            ready
                .positional_layouts
                .insert(BATCH_TOKEN_ID_OUT_SLIM_TAG.to_owned(), cols);
            ConnectedEngine {
                engine_id: EngineId::from_engine_index(index),
                ready_response: ready,
            }
        };
        let r0 = rank(
            0,
            &[
                INPUT_TOKEN_LOGPROBS_VAL,
                INPUT_TOKEN_LOGPROBS_IDX,
                OUTPUT_TOP_LOGPROBS_VAL,
                OUTPUT_TOP_LOGPROBS_IDX,
            ],
        );
        let r1_shifted_idx = rank(
            1,
            &[
                INPUT_TOKEN_LOGPROBS_VAL,
                "extra_col",
                INPUT_TOKEN_LOGPROBS_IDX,
                OUTPUT_TOP_LOGPROBS_VAL,
                "extra_col_2",
                OUTPUT_TOP_LOGPROBS_IDX,
            ],
        );
        let mixed = TokenSpeedHandshakes::declared(&[r0.clone(), r1_shifted_idx]);
        assert!(
            !mixed.logprobs.prompt && !mixed.logprobs.top,
            "mismatched logprob id positions must disable capabilities: {:?}",
            mixed.logprobs
        );

        let r1_aligned = rank(
            1,
            &[
                INPUT_TOKEN_LOGPROBS_VAL,
                INPUT_TOKEN_LOGPROBS_IDX,
                OUTPUT_TOP_LOGPROBS_VAL,
                OUTPUT_TOP_LOGPROBS_IDX,
            ],
        );
        let aligned = TokenSpeedHandshakes::declared(&[r0, r1_aligned]);
        assert!(aligned.logprobs.prompt && aligned.logprobs.top);
    }

    #[tokio::test]
    async fn tokenspeed_stream_takes_prefill_sample_once_and_skips_errors_and_invalid_timing() {
        let (client, _engine, _dir) = connected_pair(RuntimeType::TokenSpeed).await;
        let timing = |a: Option<u64>, k: Option<u64>| {
            Some(RequestTiming {
                accepted_ns: a,
                kv_ready_ns: k,
                finished_ns: k.map(|v| v + 1_000_000),
            })
        };
        let mut streams = client
            .generate_tokenspeed_streams(ts_tokenized_req(Default::default()))
            .await
            .unwrap();
        let stream = &mut streams[0];
        stream
            .map_output(TokenSpeedOutput {
                request_id: "r1".into(),
                output_ids: vec![10],
                prompt_tokens: 100,
                completion_tokens: 1,
                cached_tokens: 25,
                request_timing: None,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(stream.take_prefill_sample(), None);
        stream
            .map_output(TokenSpeedOutput {
                request_id: "r1".into(),
                output_ids: vec![11],
                finish_reason: Some("stop".into()),
                prompt_tokens: 100,
                completion_tokens: 2,
                cached_tokens: 25,
                request_timing: timing(Some(1_000_000_000), Some(1_050_000_000)),
                ..Default::default()
            })
            .unwrap();
        let sample = stream
            .take_prefill_sample()
            .expect("terminal timing sample");
        assert_eq!((sample.0, sample.1, sample.2), (75, 0.05, 0.001));
        assert_eq!(stream.take_prefill_sample(), None);
        stream
            .map_output(TokenSpeedOutput {
                request_id: "r1".into(),
                output_ids: vec![12],
                prompt_tokens: 100,
                completion_tokens: 3,
                cached_tokens: 25,
                request_timing: timing(Some(2_000_000_000), Some(2_500_000_000)),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(stream.take_prefill_sample(), None);

        let mut aborted = client
            .generate_tokenspeed_streams(tokenspeed_proto::GenerateRequest {
                request_id: "r2".into(),
                ..ts_tokenized_req(Default::default())
            })
            .await
            .unwrap();
        assert!(aborted[0]
            .map_output(TokenSpeedOutput {
                request_id: "r2".into(),
                finish_reason: Some("abort".into()),
                prompt_tokens: 100,
                request_timing: timing(Some(1_000_000_000), Some(1_050_000_000)),
                ..Default::default()
            })
            .is_err());
        assert_eq!(aborted[0].take_prefill_sample(), None);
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
    async fn a_peer_hint_reaches_only_an_engine_that_declares_its_fields() {
        use crate::test_support::connected_pair_declaring;

        let mut peer_ready = cache_ready();
        let fields = peer_ready
            .positional_layouts
            .get_mut("TokenizedGenerateReqInput")
            .unwrap();
        fields.extend(
            "cache_group_id shared_prefix_tokens peer_holder peer_expected_tokens"
                .split_whitespace()
                .map(str::to_owned),
        );
        let hinted = |holder: &str| tokenspeed_proto::GenerateRequest {
            peer_prefix_hint: Some(tokenspeed_proto::PeerPrefixHint {
                holder: holder.into(),
                expected_tokens: 4096,
            }),
            ..ts_tokenized_req(Default::default())
        };
        let decode_ready = EngineCoreReadyResponse {
            disaggregation_mode: Some("decode".into()),
            ..peer_ready.clone()
        };
        for (ready, holder, arity) in [
            (peer_ready.clone(), "10.0.0.2:7100", 30),
            (peer_ready, "", 11),
            (decode_ready, "10.0.0.2:7100", 11),
            (cache_ready(), "10.0.0.2:7100", 11),
            (default_ready_response(), "10.0.0.2:7100", 11),
        ] {
            let (client, engine, _dir) =
                connected_pair_declaring(RuntimeType::TokenSpeed, ready).await;
            let (mut input, _output) = engine.split();
            let _stream = client.generate_tokenspeed(hinted(holder)).await.unwrap();
            let frames = input.recv_frames().await.unwrap();
            let add = engine_zmq_client::codec::decode_value(&frames[1]).unwrap();
            assert_eq!(add.as_array().map(Vec::len), Some(arity), "{holder:?}");
            if arity == 30 {
                assert_eq!(add[28].as_str(), Some(holder));
                assert_eq!(add[29].as_u64(), Some(4096));
            }
        }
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

    #[tokio::test]
    async fn generate_e2e_translates_and_streams_tokenspeed() {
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
            let frames = input.recv_frames().await.unwrap();
            assert_eq!(
                TokenSpeedRequestType::from_frame(frames[0].as_ref()),
                Some(TokenSpeedRequestType::Add)
            );
            let request: TokenizedGenerateReqInput = decode_msgpack(frames[1].as_ref()).unwrap();
            assert_eq!(request.rid, "r1");
            assert_eq!(request.input_ids, vec![1, 2, 3]);
            assert_eq!(request.sampling_params.max_new_tokens, Some(2));
            // The adapter always emits the normalized sampling form.
            assert!(request.sampling_params.is_normalized);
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
            return_logprob: true,
            stream: true,
            ..Default::default()
        };
        let mut stream = client.generate_tokenspeed(req).await.expect("generate");

        let first = two_logprob_chunks_then_the_complete(&mut stream).await;
        assert_eq!(first.prompt_tokens, 3);

        engine_task.await.unwrap();
    }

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
        assert!(mapped.is_normalized);

        let mapped = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            top_k: Some(40),
            ..Default::default()
        });
        assert_eq!(mapped.top_k, 40);

        let mapped = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams {
            temperature: Some(0.0),
            sampling_seed: Some(1_234),
            ..Default::default()
        });
        assert_eq!(mapped.temperature, 1.0);
        assert_eq!(mapped.top_k, 1);
        assert_eq!(mapped.seed, Some(0));

        let mapped = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams::default());
        assert_eq!(mapped.stop_token_ids, None);
    }

    #[test]
    fn tokenspeed_sampling_equals_the_engine_derivation_of_the_in_process_path() {
        use engine_zmq_client::protocol::tokenspeed::sampling::TOP_K_DISABLED;

        fn engine_derivation(sp: &tokenspeed_proto::SamplingParams) -> TokenSpeedSamplingParams {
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
            if let Some(ids) = wire.stop_token_ids.as_mut() {
                ids.sort_unstable();
                ids.dedup();
            }
            assert_eq!(wire, engine_derivation(&sp), "{name}");
        }
    }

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
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.return_logprob = true;
        let wire = translate_for(req, GridTensors::Positions).expect("return_logprob accepted");
        assert!(wire.return_logprob);

        let wire = translate_for(
            ts_tokenized_req(tokenspeed_proto::SamplingParams::default()),
            GridTensors::Positions,
        )
        .expect("no logprobs accepted");
        assert!(!wire.return_logprob);
    }

    #[test]
    fn tokenspeed_rejects_top_logprobs_and_prompt_logprobs() {
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.top_logprobs_num = 5;
        assert!(translate_for(req, GridTensors::Positions).is_err());

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.logprob_start_len = Some(0);
        assert!(translate_for(req, GridTensors::Positions).is_err());

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.token_ids_logprob = vec![1, 2];
        assert!(translate_for(req, GridTensors::Positions).is_err());

        for count in [0, 1] {
            let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
            req.top_logprobs_num = count;
            assert!(translate_for(req, GridTensors::Positions).is_ok());
        }
    }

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

    #[test]
    fn loads_are_numbered_by_rank_not_by_engine_index() {
        use openai_protocol::worker::SchedulerLoadSnapshot;

        let load_of = |index: u32| {
            let waiting = match index {
                0 => None,
                1 => Some(0),
                _ => Some(u64::from(index) * 100),
            };
            (index != 7).then(|| ObservedRankLoad {
                snapshot: SchedulerLoadSnapshot {
                    dp_rank: i32::try_from(index).unwrap(),
                    num_running_reqs: i32::try_from(index).unwrap() * 10,
                    ..Default::default()
                },
                waiting_uncached_tokens: waiting,
            })
        };
        let running_by_rank = |ranks: RankIndices| -> Vec<(i32, i32, Option<u64>)> {
            loads_by_rank(&ranks, load_of)
                .into_iter()
                .map(|load| {
                    (
                        load.snapshot.dp_rank,
                        load.snapshot.num_running_reqs,
                        load.waiting_uncached_tokens,
                    )
                })
                .collect()
        };
        assert_eq!(
            running_by_rank(RankIndices::new(vec![1, 0])),
            vec![(0, 10, Some(0)), (1, 0, None)]
        );
        assert_eq!(
            running_by_rank(RankIndices::new(vec![4, 7, 3])),
            vec![(0, 40, Some(400)), (2, 30, Some(300))]
        );
    }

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
        let arbitrary = RankIndices::new(vec![4, 7, 3]);
        assert_eq!(
            (
                arbitrary.rank_of_index(4),
                arbitrary.rank_of_index(7),
                arbitrary.rank_of_index(3),
                arbitrary.rank_of_index(0),
            ),
            (Some(0), Some(1), Some(2), None)
        );
        assert_eq!(RankIndices::of(&[]).len(), 0);
        assert!(!swapped.is_decode());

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

    #[test]
    fn encoders_with_opaque_identities_follow_their_declared_ranks() {
        use engine_zmq_client::EngineId;

        let a = || EngineId::from(b"enc-a");
        let b = || EngineId::from(b"enc-b");
        let c = || EngineId::from(b"enc-c");
        let indexed = EngineId::from_engine_index;
        let encoders_of = |peers: Vec<(EngineId, u32)>, generates: Option<u32>| {
            let engine = |engine_id, rank, kind: &str| {
                let mut ready_response = default_ready_response();
                ready_response.data_parallel_rank = rank;
                ready_response.request_types = vec![kind.to_string()];
                ConnectedEngine {
                    engine_id,
                    ready_response,
                }
            };
            let engines: Vec<_> = peers
                .into_iter()
                .map(|(id, rank)| engine(id, rank, REQUEST_KIND_ENCODE))
                .chain(generates.map(|rank| engine(indexed(9), rank, "add")))
                .collect();
            TokenSpeedHandshakes::declared(&engines).encoders
        };
        assert_eq!(encoders_of(vec![(a(), 1), (b(), 0)], None), [b(), a()]);
        assert_eq!(
            encoders_of(vec![(a(), 1), (b(), 2), (c(), 0)], None),
            [c(), a(), b()],
            "a rotation, not a swap"
        );
        assert_eq!(
            encoders_of(vec![(indexed(4), 1), (b(), 0)], None),
            [b(), indexed(4)],
            "one opaque identity among indexed ones"
        );
        assert_eq!(
            encoders_of(vec![(indexed(4), 1), (indexed(5), 0)], Some(2)),
            [indexed(5), indexed(4)],
            "beside an engine that takes no encode"
        );
        for ranks in [[0, 0], [1, 1], [2, 0], [2, 1]] {
            assert_eq!(
                encoders_of(vec![(a(), ranks[0]), (b(), ranks[1])], None),
                [a(), b()],
                "{ranks:?} are not the ranks of two encoders: the order of the identities"
            );
        }
    }

    fn encode_peer(engine_id: EngineId, rank: u32) -> ConnectedEngine {
        let mut ready_response = default_ready_response();
        ready_response.data_parallel_rank = rank;
        ready_response.request_types = vec![REQUEST_KIND_ENCODE.to_string()];
        ConnectedEngine {
            engine_id,
            ready_response,
        }
    }

    fn running_by_rank(ranks: &RankIndices) -> Vec<(i32, i32)> {
        use openai_protocol::worker::SchedulerLoadSnapshot;

        loads_by_rank(ranks, |index| {
            Some(ObservedRankLoad {
                snapshot: SchedulerLoadSnapshot {
                    dp_rank: i32::try_from(index).unwrap(),
                    num_running_reqs: i32::try_from(index).unwrap() * 10 + 1,
                    ..Default::default()
                },
                waiting_uncached_tokens: None,
            })
        })
        .into_iter()
        .map(|row| (row.snapshot.dp_rank, row.snapshot.num_running_reqs))
        .collect()
    }

    fn capture_tokenspeed_warnings<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
        use std::{
            fmt::Write as _,
            sync::{Arc, Mutex},
        };

        use tracing::{
            field::{Field, Visit},
            span,
            subscriber::{self, NoSubscriber},
            Dispatch, Event, Metadata, Subscriber,
        };

        struct Capture(Arc<Mutex<Vec<String>>>);
        struct Fields(String);
        impl Visit for Fields {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                write!(self.0, " {}={value:?}", field.name()).unwrap();
            }
        }
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                metadata.target() == "engine_zmq_adapter::tokenspeed"
            }
            fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
                span::Id::from_u64(1)
            }
            fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
            fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut fields = Fields(String::new());
                event.record(&mut fields);
                self.0.lock().unwrap().push(fields.0);
            }
            fn enter(&self, _: &span::Id) {}
            fn exit(&self, _: &span::Id) {}
        }

        let events = Arc::new(Mutex::new(Vec::<String>::new()));
        // Keep a second live dispatcher so tracing-core cannot cache the warn!
        // callsite as disabled on another parallel test thread.
        let _second = Dispatch::new(NoSubscriber::new());
        let out = subscriber::with_default(Capture(Arc::clone(&events)), f);
        let logged = events.lock().unwrap().clone();
        (out, logged)
    }

    #[test]
    fn rank_indices_and_loads_follow_declared_ranks_with_opaque_identities() {
        let mixed = TokenSpeedHandshakes::declared(&[
            encode_peer(EngineId::from_engine_index(4), 1),
            encode_peer(EngineId::from(b"enc-b"), 0),
        ]);
        assert_eq!(
            mixed.encoders,
            [EngineId::from(b"enc-b"), EngineId::from_engine_index(4)],
            "mixed group encoder order"
        );
        assert_eq!(
            (
                mixed.ranks.len(),
                mixed.ranks.index_of(0),
                mixed.ranks.index_of(1),
                mixed.ranks.rank_of_index(0),
                mixed.ranks.rank_of_index(4),
            ),
            (2, Some(0), Some(4), Some(0), Some(1)),
            "mixed group rank mapping"
        );
        assert_eq!(
            running_by_rank(&mixed.ranks),
            vec![(0, 1), (1, 41)],
            "mixed group rank loads"
        );

        let opaque = TokenSpeedHandshakes::declared(&[
            encode_peer(EngineId::from(b"enc-a"), 1),
            encode_peer(EngineId::from(b"enc-b"), 0),
        ]);
        assert_eq!(
            opaque.encoders,
            [EngineId::from(b"enc-b"), EngineId::from(b"enc-a")],
            "all-opaque group encoder order"
        );
        assert_eq!(
            (
                opaque.ranks.len(),
                opaque.ranks.index_of(0),
                opaque.ranks.index_of(1),
            ),
            (2, Some(0), Some(1)),
            "all-opaque group rank mapping"
        );
        assert_eq!(
            running_by_rank(&opaque.ranks),
            vec![(0, 1), (1, 11)],
            "all-opaque group rank loads"
        );

        // Colliding wire key: indexed(0) at rank 1 and opaque enc-b at rank 0 both map to 0.
        let (colliding, logged) = capture_tokenspeed_warnings(|| {
            RankIndices::of(&[
                encode_peer(EngineId::from_engine_index(0), 1),
                encode_peer(EngineId::from(b"enc-b"), 0),
            ])
        });
        assert_eq!(
            (
                colliding.len(),
                colliding.index_of(0),
                colliding.index_of(1),
                colliding.rank_of_index(0),
            ),
            (2, None, None, None)
        );
        assert!(running_by_rank(&colliding).is_empty());
        assert_eq!(
            logged.len(),
            1,
            "expected one collision warning: {logged:?}"
        );
        assert!(
            logged[0].contains("wire_key=0") && logged[0].contains("ranks=[0, 1]"),
            "warning must name shared wire key and colliding ranks: {:?}",
            logged[0]
        );

        let (invalid, invalid_logged) = capture_tokenspeed_warnings(|| {
            RankIndices::of(&[
                encode_peer(EngineId::from(b"enc-a"), 0),
                encode_peer(EngineId::from(b"enc-b"), 0),
            ])
        });
        assert_eq!(invalid.len(), 0, "non-permutation opaque group");
        assert!(
            invalid.load_keys().is_empty(),
            "non-permutation opaque group"
        );
        assert_eq!(
            invalid_logged.len(),
            1,
            "expected one non-permutation warning: {invalid_logged:?}"
        );
        assert!(
            invalid_logged[0].contains("peers=2")
                && invalid_logged[0].contains("declared_ranks=[0, 0]"),
            "warning must name peers and declared_ranks: {:?}",
            invalid_logged[0]
        );
    }

    #[test]
    fn non_permutation_rank_fallback_omits_mixed_opaque_loads_and_keeps_indexed_order() {
        let enc_a = || EngineId::from(b"enc-a");
        let enc_b = || EngineId::from(b"enc-b");
        let idx = EngineId::from_engine_index;

        let exact_indexed =
            TokenSpeedHandshakes::declared(&[encode_peer(idx(4), 1), encode_peer(idx(3), 0)]);
        assert_eq!(
            exact_indexed.encoders,
            [idx(3), idx(4)],
            "exact all-indexed permutation encoders"
        );
        assert_eq!(
            running_by_rank(&exact_indexed.ranks),
            vec![(0, 31), (1, 41)],
            "exact all-indexed permutation loads"
        );

        let single_opaque = TokenSpeedHandshakes::declared(&[encode_peer(enc_a(), 0)]);
        assert_eq!(
            single_opaque.encoders,
            [enc_a()],
            "single opaque rank-0 encoder"
        );
        assert_eq!(
            running_by_rank(&single_opaque.ranks),
            vec![(0, 1)],
            "single opaque rank-0 load"
        );

        let mixed_non_perm_cases = [
            (
                "duplicate rank 0 opaque first",
                vec![(enc_a(), 0), (idx(120), 0)],
                "declared_ranks=[0, 0]",
            ),
            (
                "duplicate rank 0 indexed first",
                vec![(idx(4), 0), (enc_a(), 0)],
                "declared_ranks=[0, 0]",
            ),
            (
                "duplicate rank 0 three peers",
                vec![(enc_a(), 0), (idx(120), 0), (idx(121), 1)],
                "declared_ranks=[0, 0, 1]",
            ),
            (
                "partial missing rank 1",
                vec![(enc_a(), 0), (idx(120), 2)],
                "declared_ranks=[0, 2]",
            ),
            (
                "partial missing rank 0",
                vec![(idx(4), 1), (enc_a(), 2)],
                "declared_ranks=[1, 2]",
            ),
            (
                "out-of-range rank 2",
                vec![(enc_a(), 2), (idx(120), 0)],
                "declared_ranks=[0, 2]",
            ),
            (
                "out-of-range u32::MAX",
                vec![(enc_a(), u32::MAX), (idx(120), 0)],
                "declared_ranks=[0, 4294967295]",
            ),
            (
                "all-opaque missing rank 1",
                vec![(enc_a(), 0), (enc_b(), 2)],
                "declared_ranks=[0, 2]",
            ),
            (
                "single opaque out-of-range rank 2",
                vec![(enc_a(), 2)],
                "declared_ranks=[2]",
            ),
        ];

        for (label, specs, expected_ranks_field) in &mixed_non_perm_cases {
            let engines: Vec<_> = specs
                .iter()
                .map(|(id, rank)| encode_peer(id.clone(), *rank))
                .collect();
            let expected_encoders: Vec<_> = specs.iter().map(|(id, _)| id.clone()).collect();
            let declared = TokenSpeedHandshakes::declared(&engines);
            assert_eq!(declared.encoders, expected_encoders, "{label}: encoders");
            assert_eq!(declared.ranks.len(), 0, "{label}: ranks must be empty");
            assert_eq!(declared.ranks.index_of(0), None, "{label}: index_of(0)");
            assert!(
                declared.ranks.load_keys().is_empty(),
                "{label}: load_keys must be empty"
            );
            assert!(
                running_by_rank(&declared.ranks).is_empty(),
                "{label}: loads_by_rank must be empty"
            );
            for (id, _) in specs {
                if let Some(engine_index) = id.engine_index() {
                    assert_eq!(
                        declared.ranks.rank_of_index(engine_index),
                        None,
                        "{label}: rank_of_index({engine_index})"
                    );
                }
            }
            let (ranks, logged) = capture_tokenspeed_warnings(|| RankIndices::of(&engines));
            assert_eq!(ranks.len(), 0, "{label}: captured ranks len");
            assert_eq!(logged.len(), 1, "{label}: expected one warning: {logged:?}");
            let expected_peers_field = format!("peers={}", engines.len());
            assert!(
                logged[0].contains(&expected_peers_field)
                    && logged[0].contains(expected_ranks_field),
                "{label}: warning must name peers and declared_ranks: {:?}",
                logged[0]
            );
        }

        let indexed_non_perm_cases = [
            (
                "all-indexed duplicate",
                vec![(4u32, 0u32), (3, 0)],
                vec![3, 4],
            ),
            ("all-indexed gap", vec![(4, 0), (3, 2)], vec![3, 4]),
            ("all-indexed out-of-range", vec![(4, 2), (3, 3)], vec![3, 4]),
            ("single indexed out-of-range", vec![(5, 2)], vec![5]),
        ];
        for (label, specs, expected_order) in indexed_non_perm_cases {
            let engines: Vec<_> = specs
                .iter()
                .map(|&(index, rank)| encode_peer(idx(index), rank))
                .collect();
            let declared = TokenSpeedHandshakes::declared(&engines);
            let expected_encoders: Vec<_> = expected_order.iter().copied().map(idx).collect();
            let expected_loads: Vec<_> = expected_order
                .iter()
                .enumerate()
                .map(|(rank, &index)| (rank as i32, index as i32 * 10 + 1))
                .collect();
            assert_eq!(declared.encoders, expected_encoders, "{label}: encoders");
            assert_eq!(
                declared.ranks,
                RankIndices::new(expected_order),
                "{label}: ranks"
            );
            assert_eq!(
                running_by_rank(&declared.ranks),
                expected_loads,
                "{label}: loads_by_rank"
            );
        }
    }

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

        let none = translate_sampling_tokenspeed(tokenspeed_proto::SamplingParams::default());
        assert_eq!(none.json_schema, None);
        assert_eq!(none.regex, None);
        assert_eq!(none.ebnf, None);
        assert_eq!(none.structural_tag, None);
    }

    #[test]
    fn tokenspeed_forwards_stop_token_ids_and_drops_stop_strings() {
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
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![ts_mm_item(b"12345678", 1, 3)],
        });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("exceeds"));

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![ts_mm_item(b"", 0, 1)],
        });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("content hash"));

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        let mut item = ts_mm_item(b"12345678", 0, 1);
        item.encoder_input.as_mut().unwrap().shape = vec![3, 4];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("byte length"));

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        let mut item = ts_mm_item(b"12345678", 0, 1);
        item.modality = common::Modality::Unspecified as i32;
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![item] });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("modality"));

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

    const QWEN35: MropeLayout = MropeLayout {
        spatial_merge_size: 2,
        image_token_id: 151655,
        video_token_id: 151656,
    };

    fn qwen35_facts() -> PositionFacts {
        PositionFacts {
            spatial_merge_size: Some(QWEN35.spatial_merge_size),
            image_token_id: Some(QWEN35.image_token_id),
            video_token_id: Some(QWEN35.video_token_id),
            ..PositionFacts::default()
        }
    }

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
        let mut patches = default_ready_response();
        patches.architectures = vec!["Llama4ForConditionalGeneration".to_string()];
        patches.mrope_positions = Some(false);
        assert_eq!(GridTensors::declared(&patches), GridTensors::PatchLayout);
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
        let mut glm = default_ready_response();
        glm.architectures = vec!["GlmLoopForConditionalGeneration".to_string()];
        assert_eq!(
            GridTensors::declared(&glm),
            GridTensors::Unavailable(RuleFamily::GlmLoop)
        );
        glm.spatial_merge_size = Some(QWEN35.spatial_merge_size);
        glm.image_token_id = Some(QWEN35.image_token_id);
        let glm_rule = GridTensors::declared(&glm);
        assert_eq!(
            glm_rule,
            GridTensors::Computed(PositionRule::Qwen35(MropeLayout {
                video_token_id: QWEN35.image_token_id,
                ..QWEN35
            }))
        );
        let mut video = qwen35_grid_item(&[[1, 4, 4]], 1, 4);
        video.modality = common::Modality::Video as i32;
        let grid = video
            .model_specific_tensors
            .remove("image_grid_thw")
            .unwrap();
        video
            .model_specific_tensors
            .insert("video_grid_thw".to_string(), grid);
        let id = QWEN35.image_token_id;
        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![1, id, id, id, id, 2];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs { items: vec![video] });
        assert!(translate_for(req, glm_rule).is_ok());
    }

    #[test]
    fn a_qwen35_grid_feeds_the_position_table_the_engine_would_compute() {
        let lineage = vec!["Qwen3_5ForConditionalGeneration".to_string()];
        let rule = GridTensors::for_model(&lineage, "qwen3_5", Some(true), qwen35_facts());
        assert_eq!(rule, GridTensors::Computed(PositionRule::Qwen35(QWEN35)));
        assert_eq!(
            GridTensors::for_model(&lineage, "qwen3_5", Some(true), PositionFacts::default()),
            GridTensors::Unavailable(RuleFamily::Qwen35)
        );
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

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![qwen35_grid_item(&[[1, 4, 6]], 2, 6)],
        });
        let err = translate_for(req, rule).unwrap_err();
        assert!(err.contains("other than the placeholder id"), "{err}");

        let mut req = ts_tokenized_req(tokenspeed_proto::SamplingParams::default());
        req.tokenized.as_mut().unwrap().input_ids = vec![QWEN35.image_token_id; 9];
        req.mm_inputs = Some(tokenspeed_proto::MultimodalInputs {
            items: vec![qwen35_grid_item(&[[1, 4, 6]], 2, 6)],
        });
        assert!(translate_for(req, GridTensors::Positions)
            .unwrap_err()
            .contains("MRoPE"));
    }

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
        assert!(mm.mm_items.iter().any(|item| item
            .model_specific_data
            .contains_key("video_second_per_grid")));

        let err = translate_for(
            request(vec![image]),
            GridTensors::Unavailable(RuleFamily::Qwen3Omni),
        )
        .unwrap_err();
        assert!(
            err.contains("thinker_config.vision_config.spatial_merge_size"),
            "{err}"
        );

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
        assert_eq!(normalize_finish_reason("garbage"), "stop");
    }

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
        struct Case {
            rid: &'static str,
            status: Option<u16>,
            words: Option<&'static str>,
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

    pub(crate) fn encode_proto(
        room: i64,
    ) -> smg_grpc_client::tokenspeed_encoder_proto::EncodeRequest {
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
