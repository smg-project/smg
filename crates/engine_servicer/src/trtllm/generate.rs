use std::{collections::BTreeMap, sync::Arc, time::Instant};

use engine_zmq_adapter::{to_trtllm_response, TrtllmGenerateStream};
use smg_grpc_client::{trtllm_proto as trt, vllm_proto as vllm};
use tonic::Status;

use super::State;
use crate::{
    choice::{Plain, Shape},
    load_tracker::{ChoiceLoad, PendingGuard, Submission},
    stream::{Choices, RequestStream},
    BoxStream,
};

pub(super) async fn generate(
    state: &Arc<State>,
    req: trt::GenerateRequest,
    trace_headers: Option<BTreeMap<String, String>>,
) -> Result<BoxStream<trt::GenerateResponse>, Status> {
    let arrival = Instant::now();
    let client = state.shared.engine()?;
    if req.request_id.is_empty() {
        return Err(Status::invalid_argument("request_id is required"));
    }
    let request_id: Arc<str> = Arc::from(req.request_id.as_str());
    // Register before the submit: an `Abort` landing in the gap must find the
    // entry, and a duplicate id is refused up front.
    let (registration, cancel) = state.shared.registry.register(&request_id)?;
    let streaming = req.streaming;
    let prompt_tokens = req.tokenized.as_ref().map_or(0, |tokenized| {
        u32::try_from(tokenized.input_token_ids.len()).unwrap_or(u32::MAX)
    });
    let max_tokens = (req.max_tokens > 0).then_some(req.max_tokens);
    let n = req
        .sampling_config
        .as_ref()
        .map_or(1, |config| config.num_return_sequences.max(1));
    let subs = client.generate_trtllm_streams(req, trace_headers).await?;
    let at = Instant::now();
    let first_pos = subs.iter().position(|sub| sub.index() == 0).unwrap_or(0);
    let rank = subs.get(first_pos).map_or(0, |sub| {
        state.shared.engine.rank_for_engine(sub.engine_id())
    });
    let probe = state.shared.loads.submit(Submission {
        request_id: &request_id,
        rank,
        prompt_tokens,
        at,
    });
    let loads = PendingGuard::new(Arc::clone(state), &request_id);
    let metrics = state.shared.metrics.request(
        arrival,
        subs.first().and_then(TrtllmGenerateStream::engine_index),
        prompt_tokens,
        max_tokens,
        n,
    );
    let mut choices = Choices::new();
    for (pos, sub) in subs.into_iter().enumerate() {
        let choice_rank = if pos == first_pos {
            rank
        } else {
            state.shared.engine.rank_for_engine(sub.engine_id())
        };
        // Each choice's engine request went to its own rank (an unpinned
        // fan-out is placed per choice): its tokens are credited there.
        let load = ChoiceLoad::new(choice_rank, sub.index(), probe);
        choices.push(Plain::new(
            Arc::clone(state),
            Arc::clone(&request_id),
            sub,
            streaming,
            metrics.choice(),
            load,
            TrtllmShape,
        ));
    }
    let stream = RequestStream::new(choices, cancel, registration, metrics).holding(loads);
    Ok(Box::pin(stream))
}

struct TrtllmShape;

impl Shape for TrtllmShape {
    type Engine = TrtllmGenerateStream;
    type State = State;
    type Response = trt::GenerateResponse;

    fn convert(
        &self,
        request_id: &str,
        _engine: Option<&TrtllmGenerateStream>,
        response: vllm::GenerateResponse,
    ) -> trt::GenerateResponse {
        to_trtllm_response(request_id, response)
    }
}
