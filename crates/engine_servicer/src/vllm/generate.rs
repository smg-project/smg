use std::{collections::BTreeMap, sync::Arc};

use engine_zmq_adapter::{
    fold_tokenizer_eos_backstop, kv_transfer_rejection_params, stops::take_vllm_string_stops,
    validate_cache_salt, FrontendFinish, VllmGenerateStream, ZmqEngineClient,
};
use smg_grpc_client::vllm_proto as vllm;
use tokio::time::Instant;
use tonic::Status;

use super::{
    encoder_cache,
    media::{ec_transfer_params_sent, process_media_refs},
    trace::RequestTrace,
    State,
};
use crate::{
    choice::{Plain, Shape, StopMatched},
    load_tracker::{ChoiceLoad, PendingGuard, PrefillProbe, QueuedTokens},
    stop_match::RequestStops,
    stream::{Choices, RequestStream},
    BoxStream,
};

pub(super) async fn generate(
    state: &Arc<State>,
    req: vllm::GenerateRequest,
    trace_headers: Option<BTreeMap<String, String>>,
) -> Result<BoxStream<vllm::GenerateResponse>, Status> {
    let arrival = Instant::now();
    let client = state.shared.engine()?;
    if req.request_id.is_empty() {
        return Err(Status::invalid_argument("request_id is required"));
    }
    log_request_line(&req);
    submit(state, client, req, trace_headers, arrival).await
}

const NO_ENCODER_CACHE: &str = "ec_transfer_params_json sent but this worker runs no \
                                encoder-cache connector; check this worker's \
                                supports_ec_transfer label";

pub(super) const REQUEST_LINE_TARGET: &str = "engine_servicer::request";

pub(super) fn log_request_line(req: &vllm::GenerateRequest) {
    if tracing::enabled!(target: REQUEST_LINE_TARGET, tracing::Level::DEBUG) {
        tracing::debug!(target: REQUEST_LINE_TARGET, "{}", request_line(req));
    }
}

/// Booleans and the absent rank spell as Python does, so the same log readers serve both servicers.
pub(super) fn request_line(req: &vllm::GenerateRequest) -> String {
    let input_type = match req.input {
        Some(vllm::generate_request::Input::Tokenized(_)) => "tokenized",
        Some(vllm::generate_request::Input::Text(_)) => "text",
        None => "None",
    };
    let preprocessed_mm = req
        .mm_inputs
        .iter()
        .chain(req.extra_mm_inputs.iter())
        .any(|batch| batch.pixel_values.is_some() || !batch.model_specific_tensors.is_empty());
    let media_refs = req.media_refs.as_ref().map_or(0, |refs| refs.items.len());
    let dp_rank = req
        .data_parallel_rank
        .map_or_else(|| "None".to_string(), |rank| rank.to_string());
    format!(
        "Generate request {}: input_type={input_type}, stream={}, preprocessed_mm={}, \
         media_refs={media_refs}, dp_rank={dp_rank}",
        req.request_id,
        python_bool(req.stream),
        python_bool(preprocessed_mm),
    )
}

fn python_bool(value: bool) -> &'static str {
    if value {
        "True"
    } else {
        "False"
    }
}

fn queued_tokens(
    req: &vllm::GenerateRequest,
    has_flag: bool,
    prompt: u32,
    model: &super::VllmModelInfo,
) -> QueuedTokens {
    if has_flag
        && engine_zmq_adapter::may_pull_remote_prefill(&model.kv_connector, &model.kv_role)
        && engine_zmq_adapter::allows_remote_prefill(req)
    {
        QueuedTokens::Uncached(prompt.min(model.pd_local_tail.max(1)))
    } else {
        QueuedTokens::Prompt(prompt)
    }
}

/// The first `caller_stop_count` ids are the caller's own, kept for the vocabulary check; a
/// `vocab_size` of 0 (unknown) keeps everything.
fn drop_unsampleable_derived_stops(
    req: &mut vllm::GenerateRequest,
    caller_stop_count: usize,
    vocab_size: u32,
) {
    if vocab_size == 0 {
        return;
    }
    if let Some(params) = req.sampling_params.as_mut() {
        let mut position = 0;
        params.stop_token_ids.retain(|id| {
            let callers = position < caller_stop_count;
            position += 1;
            callers || *id < vocab_size
        });
    }
}

struct RejectionNotice {
    client: ZmqEngineClient,
    request_id: String,
    params: serde_json::Value,
    rank: Option<u32>,
    /// Read off the raw `kv_transfer_config`, including any child a wrapper lists, since a Mooncake
    /// child dies on the notice under any projection.
    withheld: bool,
}

impl RejectionNotice {
    fn owed_by(
        client: &ZmqEngineClient,
        runs_mooncake: bool,
        req: &vllm::GenerateRequest,
    ) -> Option<Self> {
        kv_transfer_rejection_params(req).map(|params| Self {
            client: client.clone(),
            request_id: req.request_id.clone(),
            params,
            rank: req
                .data_parallel_rank
                .and_then(|rank| u32::try_from(rank).ok()),
            withheld: runs_mooncake,
        })
    }

    fn send(self) {
        let Self {
            client,
            request_id,
            params,
            rank,
            withheld,
        } = self;
        if withheld {
            // Remove once upstream fixes it: vLLM 0.31's MooncakeConnector reports the notice's
            // empty pull as `finished_recving` for a freed id, and the EngineCore exits on the
            // assert.
            tracing::warn!(
                request_id,
                "KV-transfer rejection notice withheld on the Mooncake connector: vLLM 0.31's \
                 MooncakeConnector.process_pulling_result reports the notice's empty pull as \
                 finished_recving for an id Scheduler._update_from_kv_xfer_finished no longer \
                 tracks, which kills the decode engine; the prefill side releases the blocks \
                 at the connector's own abort timeout instead"
            );
            return;
        }
        #[expect(
            clippy::disallowed_methods,
            reason = "the notice outlives the refused request's future; it ends once the add is out"
        )]
        tokio::spawn(async move {
            client
                .notify_kv_transfer_rejected(&request_id, params, rank)
                .await;
        });
    }
}

/// Sends the notice it holds when dropped, so a caller that gives up during admission still
/// releases the prefill side's blocks.
struct ArmedNotice(Option<RejectionNotice>);

impl ArmedNotice {
    fn disarm(&mut self) -> Option<RejectionNotice> {
        self.0.take()
    }
}

impl Drop for ArmedNotice {
    fn drop(&mut self) {
        if let Some(notice) = self.0.take() {
            notice.send();
        }
    }
}

async fn submit(
    state: &Arc<State>,
    client: &ZmqEngineClient,
    mut req: vllm::GenerateRequest,
    trace_headers: Option<BTreeMap<String, String>>,
    arrival: Instant,
) -> Result<BoxStream<vllm::GenerateResponse>, Status> {
    let mut notice = ArmedNotice(RejectionNotice::owed_by(
        client,
        state.model.runs_mooncake,
        &req,
    ));
    // vLLM's frontend refuses this before the engine sees it, in these words.
    if !state.model.is_generation {
        return Err(Status::invalid_argument(
            "This model does not support generation",
        ));
    }
    if !state.model.supports_ec_transfer && ec_transfer_params_sent(&req) {
        return Err(Status::invalid_argument(NO_ENCODER_CACHE));
    }
    let ec_params = (state.model.supports_ec_transfer && ec_transfer_params_sent(&req))
        .then(|| {
            req.ec_transfer_params_json
                .as_deref()
                .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok())
        })
        .flatten();
    if let Some(params) = ec_params.as_ref() {
        encoder_cache::check_consumer_handoff(&req, &state.model, params)?;
    }
    let ec_producer_side = ec_params.is_some() && encoder_cache::is_producer(&state.model);
    let request_id: Arc<str> = Arc::from(req.request_id.as_str());
    // Register before anything slow: an `Abort` landing while the media is
    // processed must find the entry, and a duplicate id is refused up front.
    let (registration, cancel) =
        state
            .shared
            .registry
            .register(&request_id)
            .inspect_err(|error| {
                // Only a drain refusal proves admission is closed; otherwise the id may be live and
                // a notice under it would reuse it, freeing the live side's blocks.
                if error.code() != tonic::Code::Unavailable {
                    notice.disarm();
                }
            })?;
    if !state.model.supports_thinking_token_budget
        && req
            .sampling_params
            .as_ref()
            .is_some_and(|params| params.thinking_token_budget.is_some())
    {
        return Err(Status::invalid_argument(
            "thinking_token_budget is unsupported by the configured vLLM sampler",
        ));
    }
    // Refuse a bad salt before the media stage fetches anything, and after
    // the registry, which keeps a live id from getting a notice. The adapter
    // checks the salt again for its direct-ZMQ lane.
    if let Some(salt) = req.cache_salt.as_deref() {
        validate_cache_salt(salt).map_err(Status::invalid_argument)?;
    }
    let (processed_media, media_identity) = match process_media_refs(state, &mut req).await? {
        Some((media, identity)) => (Some(media), identity.map(Arc::new)),
        None => (None, None),
    };
    let media_identity = media_identity.or_else(|| {
        ec_producer_side
            .then(|| encoder_cache::producer_identity(&req, &state.model))
            .flatten()
            .map(Arc::new)
    });
    let streaming = req.stream;
    let skip_special_tokens = req
        .sampling_params
        .as_ref()
        .is_some_and(|sp| sp.skip_special_tokens);
    let min_tokens = req.sampling_params.as_ref().map_or(0, |sp| sp.min_tokens);
    let tokenizer = state.tokenizer();
    let caller_stop_count = req
        .sampling_params
        .as_ref()
        .map_or(0, |params| params.stop_token_ids.len());
    let stops = req
        .sampling_params
        .as_mut()
        .map(|params| take_vllm_string_stops(params, tokenizer))
        .unwrap_or_default();
    client.adopt_tokenizer_eos(tokenizer);
    fold_tokenizer_eos_backstop(&mut req, tokenizer);
    drop_unsampleable_derived_stops(&mut req, caller_stop_count, state.model.vocab_size);
    let stop_rules = RequestStops::new(state.tokenizer(), &stops, skip_special_tokens)?;

    // Past here the engine may hold the request, so a notice under its id must not be sent on drop;
    // a refusal below still owes one.
    let owed = notice.disarm();
    let prompt_tokens = match req.input.as_ref() {
        Some(vllm::generate_request::Input::Tokenized(tokenized)) => {
            u32::try_from(tokenized.input_ids.len()).unwrap_or(u32::MAX)
        }
        _ => 0,
    };
    let queued = queued_tokens(&req, owed.is_some(), prompt_tokens, &state.model);
    let (max_tokens, n) = req
        .sampling_params
        .as_ref()
        .map_or((None, 1), |params| (params.max_tokens, params.n));
    let trace = state
        .trace
        .get()
        .map(|trace| trace.request(&request_id, arrival, trace_headers.as_ref()));
    let subs = match client
        .generate_vllm_streams_with_media(req, processed_media, trace_headers)
        .await
    {
        Ok(subs) => subs,
        Err(status) => {
            if let Some(notice) = owed {
                notice.send();
            }
            return Err(status);
        }
    };
    let probe = if state.model.log_stats == Some(false) {
        PrefillProbe::armed(Instant::now())
    } else {
        PrefillProbe::default()
    };
    let rank = subs
        .iter()
        .find(|sub| sub.index() == 0)
        .or_else(|| subs.first())
        .map_or(0, |sub| {
            state.shared.engine.rank_for_engine(sub.engine_id())
        });
    state
        .shared
        .loads
        .submitted_queued(rank, &request_id, queued);
    let loads = PendingGuard::new(Arc::clone(state), &request_id);
    let metrics = state.shared.metrics.request(
        arrival,
        u32::try_from(rank).ok(),
        prompt_tokens,
        max_tokens,
        n,
    );
    let mut choices = Choices::new();
    for sub in subs {
        let decoder = stop_rules.as_ref().map(RequestStops::decoder);
        // Armed only when engine stats are off; otherwise engine timing supplies the sample.
        let load = ChoiceLoad::new(
            state.shared.engine.rank_for_engine(sub.engine_id()),
            sub.index(),
            probe,
        );
        choices.push(StopMatched::new(
            Plain::new(
                Arc::clone(state),
                Arc::clone(&request_id),
                sub,
                streaming,
                metrics.choice(),
                load,
                VllmShape {
                    media_identity: media_identity.clone(),
                    ec_producer_side,
                    trace: trace.clone(),
                    first_output: None,
                },
            ),
            decoder,
            min_tokens,
        ));
    }
    Ok(Box::pin(
        RequestStream::new(choices, cancel, registration, metrics).holding(loads),
    ))
}

struct VllmShape {
    media_identity: Option<Arc<vllm::MediaIdentity>>,
    ec_producer_side: bool,
    trace: Option<Arc<RequestTrace>>,
    first_output: Option<Instant>,
}

impl Shape for VllmShape {
    type Engine = VllmGenerateStream;
    type State = State;
    type Response = vllm::GenerateResponse;

    fn record_output(&mut self, engine: &mut VllmGenerateStream, item: &vllm::GenerateResponse) {
        use vllm::generate_response::Response::{Chunk, Complete};
        let Some(request) = &self.trace else {
            return;
        };
        if matches!(&item.response, Some(Chunk(c)) if !c.token_ids.is_empty()) {
            self.first_output.get_or_insert_with(Instant::now);
        }
        // A final chunk already has the totals. Its parked Complete can arrive a poll later.
        let (prompt, completion) = match &item.response {
            Some(Chunk(c)) if engine.has_parked_complete() => {
                (c.prompt_tokens, c.completion_tokens)
            }
            Some(Complete(c)) => (c.prompt_tokens, c.completion_tokens),
            _ => return,
        };
        request.finish(engine.timing(), self.first_output, prompt, completion);
        self.trace = None;
    }

    #[inline(always)]
    fn convert(
        &self,
        _request_id: &str,
        _engine: Option<&VllmGenerateStream>,
        mut response: vllm::GenerateResponse,
    ) -> vllm::GenerateResponse {
        if let (Some(identity), Some(vllm::generate_response::Response::Complete(complete))) =
            (self.media_identity.as_deref(), response.response.as_mut())
        {
            complete.media_identity = Some(identity.clone());
        }
        response
    }

    fn completed(&self, state: &State, complete: &vllm::GenerateComplete) -> Result<(), Status> {
        match self.media_identity.as_deref() {
            Some(identity) if self.ec_producer_side => {
                encoder_cache::check_producer_handles(&state.model, identity, complete)
            }
            _ => Ok(()),
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/vllm/generate/tests.rs"]
mod tests;
