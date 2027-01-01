//! The headless scheduler keeps its tokenizer on this wire, so string stops ride the request and
//! the scheduler matches them itself.

use std::{
    collections::BTreeMap,
    sync::{Arc, LazyLock},
};

use engine_zmq_adapter::{to_sglang_response, SglangGenerateStream};
use futures::StreamExt;
use smg_grpc_client::{
    media_identity::{self as media, sglang as contract},
    sglang_proto as sg, vllm_proto as vllm,
};
use tokio::time::Instant;
use tonic::Status;

use super::{hidden_states_cap, HiddenStatesCap, SglangModelInfo, State};
use crate::{
    choice::{Plain, Shape},
    load_tracker::{ChoiceLoad, PendingGuard, PrefillProbe, Submission},
    servicer::RequestOrigin,
    stream::{Choices, RequestStream},
    BoxStream,
};

pub(super) async fn generate(
    state: &Arc<State>,
    mut req: sg::GenerateRequest,
    trace_headers: Option<BTreeMap<String, String>>,
    origin: RequestOrigin,
) -> Result<BoxStream<sg::GenerateResponse>, Status> {
    let arrival = Instant::now();
    // Quarantine applies to the entire prepared worker, including ordinary
    // text requests arriving through a direct caller or stale router health.
    if state.prepared.get().is_some_and(|runtime| !runtime.ready()) {
        return Err(Status::unavailable("prepared runtime is unhealthy"));
    }
    let client = state.shared.engine()?;
    if req.request_id.is_empty() {
        return Err(Status::invalid_argument("request_id is required"));
    }
    client.check_sglang_thinking_budget(&req)?;
    req.lora_id = state.loras.resolve(&req.lora_id)?;
    if req.return_hidden_states {
        refuse_hidden_states_above_cap(&state.model)?;
    }
    let request_id: Arc<str> = Arc::from(req.request_id.as_str());
    // Register before the submit: an `Abort` landing in the gap must find the entry, and a
    // duplicate id is refused up front.
    let (registration, mut cancel) = match origin {
        RequestOrigin::Client => state.shared.registry.register(&request_id)?,
        RequestOrigin::HealthProbe => state.shared.registry.register_uncounted(&request_id)?,
    };
    let wants_identity = req.return_media_identity;
    let prepared_digest = prepared_identity_digest(state, &req);
    let reused = super::media_identity::apply(state, &mut req);
    // Hash fields are only accepted on an internally validated pixel-less hint
    // or on the freshly processed Prefill result below.
    if let Some(mm) = &mut req.mm_inputs {
        if !reused {
            mm.feature_hash = None;
            for batch in &mut req.extra_mm_inputs {
                batch.feature_hash = None;
            }
        }
    }
    if req.mm_inputs.as_ref().is_some_and(|mm| {
        mm.pixel_values.is_none() && (!mm.image_urls.is_empty() || !mm.video_urls.is_empty())
    }) {
        if let Some(processor) = &state.media {
            state.shared.metrics.media_identity("processed");
            req = tokio::select! {
                biased;
                _ = &mut cancel => return Err(Status::cancelled("media request aborted")),
                result = processor.process(req) => result?,
            };
        }
    }
    let mut early_identity = None;
    if wants_identity {
        let mut identity = sg::MediaIdentity::default();
        if let (Some(digest), Some(key), Some(hasher), Some(mm)) = (
            prepared_digest,
            super::media_identity::key(state),
            state.mm_hasher.as_ref(),
            req.mm_inputs.as_mut(),
        ) {
            tokio::select! {
                biased;
                _ = &mut cancel => return Err(Status::cancelled("media identity request aborted")),
                result = hasher.precompute_proto(mm, &req.request_id) => result?,
            };
            let batch: &sg::MultimodalInputs = mm;
            identity = sg::MediaIdentity {
                version: contract::VERSION,
                processor_key: key.to_string(),
                request_digest: Vec::new(),
                input_ids: req
                    .tokenized
                    .as_ref()
                    .map_or_else(Vec::new, |t| t.input_ids.clone()),
                mm_inputs: media::identity(batch),
            };
            if validate_prepared_identity(&mut identity, digest, key) {
                state.shared.metrics.media_identity("prepared");
            } else {
                identity = sg::MediaIdentity::default();
            }
        }
        early_identity = Some(sg::GenerateResponse {
            request_id: req.request_id.clone(),
            media_identity: Some(identity),
            prepared_input: Vec::new(),
            response: None,
        });
    }
    let streaming = req.stream;
    let prompt_tokens = req.tokenized.as_ref().map_or(0, |tokenized| {
        u32::try_from(tokenized.input_ids.len()).unwrap_or(u32::MAX)
    });
    let (max_tokens, n) = req
        .sampling_params
        .as_ref()
        .map_or((None, 1), |params| (params.max_new_tokens, params.n));
    let subs = client
        .generate_sglang_streams_dispatching_with_mm_hasher(
            req,
            trace_headers,
            state.encode.as_ref(),
            state.mm_hasher.as_ref(),
        )
        .await?;
    let (probe, loads, metrics) = match origin {
        RequestOrigin::Client => {
            let at = Instant::now();
            let rank = subs
                .iter()
                .find(|sub| sub.index() == 0)
                .or_else(|| subs.first())
                .map_or(0, |sub| {
                    state.shared.engine.rank_for_engine(sub.engine_id())
                });
            (
                state.shared.loads.submit(Submission {
                    request_id: &request_id,
                    rank,
                    prompt_tokens,
                    at,
                }),
                Some(PendingGuard::new(Arc::clone(state), &request_id)),
                state.shared.metrics.request(
                    arrival,
                    subs.first().and_then(SglangGenerateStream::engine_index),
                    prompt_tokens,
                    max_tokens,
                    n,
                ),
            )
        }
        RequestOrigin::HealthProbe => (
            PrefillProbe::default(),
            None,
            state.shared.metrics.uncounted(),
        ),
    };
    let mut choices = Choices::new();
    for sub in subs {
        let load = match origin {
            RequestOrigin::Client => ChoiceLoad::new(
                state.shared.engine.rank_for_engine(sub.engine_id()),
                sub.index(),
                probe,
            ),
            RequestOrigin::HealthProbe => ChoiceLoad::uncounted(),
        };
        choices.push(Plain::new(
            Arc::clone(state),
            Arc::clone(&request_id),
            sub,
            streaming,
            metrics.choice(),
            load,
            SglangShape,
        ));
    }
    let stream = RequestStream::new(choices, cancel, registration, metrics).holding(loads);
    Ok(Box::pin(
        futures::stream::iter(early_identity.map(Ok)).chain(stream),
    ))
}

/// Refused ahead of the scheduler with the engine frontend's own words; a launcher whose server
/// args name no cap leaves the decision to the scheduler.
fn refuse_hidden_states_above_cap(model: &SglangModelInfo) -> Result<(), Status> {
    const LAUNCH: &str =
        "Please launch with `--return-hidden-states-mode full` to allow return_hidden_states=True.";
    match hidden_states_cap(model) {
        None | Some(HiddenStatesCap::Full) => Ok(()),
        Some(HiddenStatesCap::Last) => Err(Status::invalid_argument(format!(
            "The requested return_hidden_states mode exceeds the server maximum `last`. {LAUNCH}"
        ))),
        Some(HiddenStatesCap::Null) => Err(Status::invalid_argument(format!(
            "The server is not configured to return hidden states. {LAUNCH}"
        ))),
    }
}

struct SglangShape;

impl Shape for SglangShape {
    type Engine = SglangGenerateStream;
    type State = State;
    type Response = sg::GenerateResponse;

    fn convert(
        &self,
        request_id: &str,
        engine: Option<&SglangGenerateStream>,
        response: vllm::GenerateResponse,
    ) -> sg::GenerateResponse {
        match engine {
            Some(inner) => inner.to_sglang_response(request_id, response),
            None => to_sglang_response(request_id, response, 0),
        }
    }
}

fn prepared_identity_digest(state: &State, req: &sg::GenerateRequest) -> Option<Vec<u8>> {
    (req.return_media_identity
        && super::media_identity::mode(state, "prefill")
        && super::media_identity::key(state).is_some()
        && contract::reusable_request(req))
    .then(|| contract::request_digest(req))
}

fn validate_prepared_identity(
    identity: &mut sg::MediaIdentity,
    digest: Vec<u8>,
    key: &str,
) -> bool {
    static STUB: LazyLock<(sg::GenerateRequest, Vec<u8>)> = LazyLock::new(|| {
        let req = sg::GenerateRequest {
            tokenized: Some(sg::TokenizedInput {
                input_ids: vec![0],
                ..Default::default()
            }),
            mm_inputs: Some(Box::new(sg::MultimodalInputs {
                image_urls: vec!["0".to_string()],
                ..Default::default()
            })),
            disaggregated_params: Some(sg::DisaggregatedParams {
                bootstrap_host: "0".to_string(),
                bootstrap_port: 1,
                ..Default::default()
            }),
            ..Default::default()
        };
        let digest = contract::request_digest(&req);
        (req, digest)
    });
    let (stub_req, stub_digest) = &*STUB;
    identity.request_digest.clone_from(stub_digest);
    if !contract::validate(identity, stub_req, key) {
        return false;
    }
    identity.request_digest = digest;
    true
}

#[cfg(test)]
#[path = "../../tests/unit/sglang/generate/tests.rs"]
mod tests;
