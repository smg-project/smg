//! Shared ZMQ stream mapping, token accounting and request deadlines.

use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use engine_zmq_client::protocol::sglang::output::{MatchedStop, SglangOutput};
use futures::{stream::SelectAll, Stream, StreamExt};
use smg_grpc_client::vllm_proto as vllm;
use tokio::time::{Instant, Sleep};
use tracing::warn;

use crate::{
    client::zmq_status, sglang::SglangGenerateStream, tokenspeed::TokenSpeedGenerateStream,
    trtllm::TrtllmGenerateStream, vllm::VllmGenerateStream,
};

/// One engine request per choice, using the dialect selected at connect time.
/// Responses use the vLLM proto and carry the choice index. For `n > 1` they interleave
/// as ready. Normal completion follows every choice's terminal `Complete`.
/// Dropping the stream early tries to abort outstanding requests without an explicit
/// abort or `mark_completed`. A configured request deadline can also end a waiting stream.
pub struct ZmqGenerateStream {
    subs: SubStreams,
    deadline: Option<StreamDeadline>,
}

enum SubStreams {
    Vllm(Subs<VllmGenerateStream>),
    TokenSpeed(Subs<TokenSpeedGenerateStream>),
    Sglang(Subs<SglangGenerateStream>),
    /// TensorRT-LLM uses the shim's slim records.
    Trtllm(Subs<TrtllmGenerateStream>),
}

/// Poll a single stream directly to avoid `SelectAll` allocating a task node and
/// moving the stream on each requeue. Box it once so its roughly 1 KB stays out
/// of the merged stream and its wrappers.
enum Subs<S> {
    One(Option<Box<S>>),
    Many(SelectAll<S>),
}

impl<S: Stream + Unpin> Subs<S> {
    fn new(mut subs: Vec<S>) -> Self {
        if subs.len() == 1 {
            Self::One(subs.pop().map(Box::new))
        } else {
            Self::Many(subs.into_iter().collect())
        }
    }

    /// After all subs end, every further poll must also return `None`.
    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<S::Item>> {
        match self {
            Self::One(sub) => {
                let Some(stream) = sub.as_mut() else {
                    return Poll::Ready(None);
                };
                let next = stream.poll_next_unpin(cx);
                if matches!(next, Poll::Ready(None)) {
                    *sub = None;
                }
                next
            }
            Self::Many(subs) => subs.poll_next_unpin(cx),
        }
    }

    fn ids<'a>(&'a self, id: fn(&'a S) -> &'a str) -> Vec<&'a str> {
        match self {
            Self::One(sub) => sub.as_deref().into_iter().map(id).collect(),
            Self::Many(subs) => subs.iter().map(id).collect(),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::One(sub) => *sub = None,
            Self::Many(subs) => subs.clear(),
        }
    }
}

impl SubStreams {
    fn poll_next(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<vllm::GenerateResponse, tonic::Status>>> {
        match self {
            Self::Vllm(subs) => subs.poll_next(cx),
            Self::TokenSpeed(subs) => subs.poll_next(cx),
            Self::Sglang(subs) => subs.poll_next(cx),
            Self::Trtllm(subs) => subs.poll_next(cx),
        }
    }

    fn request_ids(&self) -> Vec<&str> {
        match self {
            Self::Vllm(subs) => subs.ids(VllmGenerateStream::request_id),
            Self::TokenSpeed(subs) => subs.ids(TokenSpeedGenerateStream::request_id),
            Self::Sglang(subs) => subs.ids(SglangGenerateStream::request_id),
            Self::Trtllm(subs) => subs.ids(TrtllmGenerateStream::request_id),
        }
    }

    fn clear(&mut self) {
        match self {
            Self::Vllm(subs) => subs.clear(),
            Self::TokenSpeed(subs) => subs.clear(),
            Self::Sglang(subs) => subs.clear(),
            Self::Trtllm(subs) => subs.clear(),
        }
    }
}

/// [Request timeout](crate::ZmqEngineClient::set_request_timeout) measured from dispatch.
/// Messages do not reset it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RequestDeadline {
    at: Instant,
    timeout: Duration,
}

impl RequestDeadline {
    /// If the clock would overflow, use a one-year fallback.
    pub(crate) fn after(timeout: Duration) -> Self {
        let now = Instant::now();
        let at = now.checked_add(timeout).unwrap_or_else(|| far_future(now));
        Self { at, timeout }
    }

    /// The gateway handles this frontend timeout like a worker timeout (504 or a stream error).
    fn status(self) -> tonic::Status {
        tonic::Status::deadline_exceeded(format!(
            "request timed out after {:?}: the engine did not finish it within the request timeout",
            self.timeout
        ))
    }
}

fn far_future(now: Instant) -> Instant {
    // Keep the fallback within Tokio's roughly two-year timer range.
    now + Duration::from_secs(365 * 24 * 60 * 60)
}

struct StreamDeadline {
    deadline: RequestDeadline,
    sleep: Pin<Box<Sleep>>,
}

impl ZmqGenerateStream {
    pub(crate) fn vllm(subs: Vec<VllmGenerateStream>) -> Self {
        Self::new(SubStreams::Vllm(Subs::new(subs)))
    }

    pub(crate) fn tokenspeed(subs: Vec<TokenSpeedGenerateStream>) -> Self {
        Self::new(SubStreams::TokenSpeed(Subs::new(subs)))
    }

    pub(crate) fn sglang(subs: Vec<SglangGenerateStream>) -> Self {
        Self::new(SubStreams::Sglang(Subs::new(subs)))
    }

    pub(crate) fn trtllm(subs: Vec<TrtllmGenerateStream>) -> Self {
        Self::new(SubStreams::Trtllm(Subs::new(subs)))
    }

    fn new(subs: SubStreams) -> Self {
        Self {
            subs,
            deadline: None,
        }
    }

    /// `None` leaves the stream unbounded. Ready messages and end-of-stream take priority
    /// over the deadline, as with `tokio::time::timeout`. Only a pending stream times out.
    /// On timeout, drop all open subs to request cancellation while the reader still holds
    /// the stream. Yield `DEADLINE_EXCEEDED` once, then end.
    #[must_use]
    pub(crate) fn with_deadline(mut self, deadline: Option<RequestDeadline>) -> Self {
        self.deadline = deadline.map(|deadline| StreamDeadline {
            deadline,
            sleep: Box::pin(tokio::time::sleep_until(deadline.at)),
        });
        self
    }

    pub async fn next(&mut self) -> Option<Result<vllm::GenerateResponse, tonic::Status>> {
        futures::future::poll_fn(|cx| self.poll_next(cx)).await
    }

    fn poll_next(
        &mut self,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<vllm::GenerateResponse, tonic::Status>>> {
        // Poll the timer to register a wakeup even if the engine stays silent.
        match self.subs.poll_next(cx) {
            Poll::Pending => {}
            ready @ Poll::Ready(_) => {
                if matches!(ready, Poll::Ready(None)) {
                    self.deadline = None;
                }
                return ready;
            }
        }
        let Some(armed) = self.deadline.as_mut() else {
            return Poll::Pending;
        };
        if armed.sleep.as_mut().poll(cx).is_pending() {
            return Poll::Pending;
        }
        let deadline = armed.deadline;
        warn!(
            request_ids = ?self.subs.request_ids(),
            timeout = ?deadline.timeout,
            "Request timed out: the engine did not finish it within the request timeout; aborting it on the engine"
        );
        self.subs.clear();
        self.deadline = None;
        Poll::Ready(Some(Err(deadline.status())))
    }

    /// No-op for tonic API compatibility.
    #[expect(
        clippy::unused_self,
        reason = "kept for API parity with the tonic abort-on-drop streams"
    )]
    pub fn mark_completed(&mut self) {}
}

/// When requested, sampled and per-position ranked logprobs are incremental on chunks
/// and cumulative on the terminal `Complete`.
#[derive(Default)]
pub(crate) struct StreamState {
    pub(crate) output_ids: Vec<u32>,
    pub(crate) completion_tokens: u32,
    /// vLLM prefill stats or a positive slim-record count replace any count seeded
    /// from the sent prompt IDs.
    pub(crate) prompt_tokens: u32,
    pub(crate) cached_tokens: u32,
    pub(crate) output_logprobs_val: Vec<f32>,
    pub(crate) output_logprobs_idx: Vec<u32>,
    pub(crate) prompt_logprobs: Vec<vllm::InputTokenLogProb>,
    pub(crate) prompt_token_ids: Vec<u32>,
    pub(crate) prompt_top_logprobs: Vec<vllm::TopLogProbs>,
    pub(crate) output_top_logprobs: Vec<vllm::TopLogProbs>,
}

impl StreamState {
    /// Drain sampled and ranked logprobs together. Return `None` without sampled values.
    pub(crate) fn take_complete_logprobs(&mut self) -> Option<vllm::OutputLogProbs> {
        (!self.output_logprobs_val.is_empty()).then(|| vllm::OutputLogProbs {
            token_logprobs: std::mem::take(&mut self.output_logprobs_val),
            token_ids: std::mem::take(&mut self.output_logprobs_idx),
            top_logprobs: std::mem::take(&mut self.output_top_logprobs),
        })
    }

    /// Attach accumulated prompt logprobs, if any, to the first token-bearing chunk
    /// and every `Complete`, including one in `pending`. Track the chunk attachment in `emitted`.
    /// Even chunked prefill precedes the first sampled token, so the set is complete then.
    pub(crate) fn attach_input_logprobs(
        &self,
        pending: &mut Option<vllm::GenerateResponse>,
        emitted: &mut bool,
        response: &mut vllm::GenerateResponse,
    ) {
        if self.prompt_logprobs.is_empty() {
            return;
        }
        // Build lazily to avoid cloning prompt data on every later decode tick.
        let build = || vllm::InputLogProbs {
            token_logprobs: self.prompt_logprobs.clone(),
            token_ids: self.prompt_token_ids.clone(),
            top_logprobs: self.prompt_top_logprobs.clone(),
            token_ids_logprobs: Vec::new(),
        };
        if let Some(vllm::generate_response::Response::Complete(parked)) = pending
            .as_mut()
            .and_then(|pending| pending.response.as_mut())
        {
            parked.input_logprobs = Some(build());
        }
        match response.response.as_mut() {
            Some(vllm::generate_response::Response::Chunk(chunk))
                if !*emitted && !chunk.token_ids.is_empty() =>
            {
                chunk.input_logprobs = Some(build());
                *emitted = true;
            }
            Some(vllm::generate_response::Response::Chunk(_)) => {}
            Some(vllm::generate_response::Response::Complete(complete)) => {
                complete.input_logprobs = Some(build());
            }
            None => {}
        }
    }

    /// Non-finish ticks emit a chunk. A finish tick returns `Complete` directly unless it
    /// also carries tokens. In that case emit the chunk first and park `Complete` in
    /// `pending` for the next poll, preserving the dialect's finish reason and matched stop.
    pub(crate) fn emit_tick(
        &mut self,
        index: u32,
        token_ids: Vec<u32>,
        chunk_logprobs: Option<vllm::OutputLogProbs>,
        finish: Option<(String, Option<vllm::generate_complete::MatchedStop>)>,
        pending: &mut Option<vllm::GenerateResponse>,
    ) -> vllm::GenerateResponse {
        let chunk = |state: &Self, token_ids, chunk_logprobs| {
            vllm::generate_response::Response::Chunk(vllm::GenerateStreamChunk {
                token_ids,
                prompt_tokens: state.prompt_tokens,
                completion_tokens: state.completion_tokens,
                cached_tokens: state.cached_tokens,
                output_logprobs: chunk_logprobs,
                index,
                ..Default::default()
            })
        };
        let response = match finish {
            Some((finish_reason, matched_stop)) => {
                let complete = vllm::GenerateResponse {
                    response: Some(vllm::generate_response::Response::Complete(
                        vllm::GenerateComplete {
                            output_ids: std::mem::take(&mut self.output_ids),
                            finish_reason,
                            prompt_tokens: self.prompt_tokens,
                            completion_tokens: self.completion_tokens,
                            cached_tokens: self.cached_tokens,
                            matched_stop,
                            output_logprobs: self.take_complete_logprobs(),
                            index,
                            ..Default::default()
                        },
                    )),
                };
                if token_ids.is_empty() {
                    return complete;
                }
                let chunk = chunk(self, token_ids, chunk_logprobs);
                *pending = Some(complete);
                chunk
            }
            None => chunk(self, token_ids, chunk_logprobs),
        };
        vllm::GenerateResponse {
            response: Some(response),
        }
    }
}

pub(crate) fn matched_stop_of(matched: MatchedStop) -> vllm::generate_complete::MatchedStop {
    match matched {
        MatchedStop::TokenId(id) => vllm::generate_complete::MatchedStop::MatchedTokenId(id),
        MatchedStop::Text(text) => vllm::generate_complete::MatchedStop::MatchedStopStr(text),
    }
}

/// Each dialect must resolve `finish` first and handle aborts without passing them here.
/// Slim records carry cumulative completion counts. When present, output logprobs cover
/// one tick and prompt logprobs cover one request, possibly split across prefill ticks.
pub(crate) fn map_slim_output(
    state: &mut StreamState,
    index: u32,
    output: SglangOutput,
    finish: Option<(String, Option<vllm::generate_complete::MatchedStop>)>,
    pending: &mut Option<vllm::GenerateResponse>,
    input_logprobs_emitted: &mut bool,
) -> vllm::GenerateResponse {
    if output.prompt_tokens > 0 {
        state.prompt_tokens = output.prompt_tokens;
    }
    if output.cached_tokens > 0 {
        state.cached_tokens = output.cached_tokens;
    }
    state.completion_tokens = output.completion_tokens;
    state.output_ids.extend(output.output_ids.iter().copied());
    if !output.input_logprobs_val.is_empty() {
        state
            .prompt_logprobs
            .extend(
                output
                    .input_logprobs_val
                    .iter()
                    .map(|lp| vllm::InputTokenLogProb {
                        value: lp.map(|lp| lp as f32),
                    }),
            );
        state
            .prompt_token_ids
            .extend(output.input_logprobs_idx.iter().copied());
        state.prompt_top_logprobs.extend(
            output
                .input_top_logprobs_val
                .iter()
                .zip(&output.input_top_logprobs_idx)
                .map(|(values, token_ids)| vllm::TopLogProbs {
                    values: values.iter().map(|&lp| lp as f32).collect(),
                    token_ids: token_ids.clone(),
                }),
        );
    }
    let tick_top_logprobs: Vec<vllm::TopLogProbs> = output
        .output_top_logprobs_val
        .iter()
        .zip(&output.output_top_logprobs_idx)
        .map(|(values, token_ids)| vllm::TopLogProbs {
            values: values.iter().map(|&lp| lp as f32).collect(),
            token_ids: token_ids.clone(),
        })
        .collect();
    let chunk_logprobs = (!output.output_logprobs_val.is_empty()).then(|| vllm::OutputLogProbs {
        token_logprobs: output
            .output_logprobs_val
            .iter()
            .map(|&lp| lp as f32)
            .collect(),
        token_ids: output.output_logprobs_idx,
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
    let mut response = state.emit_tick(index, output.output_ids, chunk_logprobs, finish, pending);
    state.attach_input_logprobs(pending, input_logprobs_emitted, &mut response);
    response
}

/// End one choice from the frontend. After either completion method, drop the stream
/// to request cancellation if the engine is still running that choice.
pub trait FrontendFinish {
    /// Whether the engine's `Complete` is parked behind the final token chunk.
    /// If a string stop matches that chunk, use the parked response. Synthesizing
    /// another would lose the state already drained into it.
    fn has_parked_complete(&self) -> bool;

    /// Use the engine's parked `Complete` if present. Otherwise return the `Complete`
    /// the Python servicer yields after an `Abort` RPC (`finish_reason = "abort"`).
    fn complete_aborted(&mut self) -> vllm::GenerateResponse;

    /// When [`Self::has_parked_complete`] is false, finish from accumulated state
    /// as if the engine had reported `stop` with the matched string.
    fn complete_with_matched_stop(&mut self, matched: String) -> vllm::GenerateResponse;
}

/// Public for the `finish::Parts` signature. Only the adapter can construct it.
pub struct FinishParts<'a> {
    pub(crate) state: &'a mut StreamState,
    pub(crate) index: u32,
    pub(crate) pending: &'a mut Option<vllm::GenerateResponse>,
    pub(crate) input_logprobs_emitted: &'a mut bool,
}

/// Implement `finish::Parts` to get [`FrontendFinish`]. The module keeps the blanket
/// implementation's bound private to the crate.
pub(crate) mod finish {
    use smg_grpc_client::vllm_proto as vllm;

    use super::FinishParts;

    pub trait Parts {
        /// The engine's terminal `Complete`, parked for the next poll.
        fn parked(&self) -> Option<&vllm::GenerateResponse>;
        fn finish_parts(&mut self) -> FinishParts<'_>;
    }
}

impl<T: finish::Parts> FrontendFinish for T {
    fn has_parked_complete(&self) -> bool {
        self.parked().is_some()
    }

    fn complete_aborted(&mut self) -> vllm::GenerateResponse {
        if let Some(parked) = self.finish_parts().pending.take() {
            return parked;
        }
        complete_with_finish(self.finish_parts(), "abort".to_string(), None)
    }

    fn complete_with_matched_stop(&mut self, matched: String) -> vllm::GenerateResponse {
        complete_with_finish(
            self.finish_parts(),
            "stop".to_string(),
            Some(vllm::generate_complete::MatchedStop::MatchedStopStr(
                matched,
            )),
        )
    }
}

fn complete_with_finish(
    parts: FinishParts<'_>,
    finish_reason: String,
    matched: Option<vllm::generate_complete::MatchedStop>,
) -> vllm::GenerateResponse {
    let mut parked_nothing = None;
    let mut response = parts.state.emit_tick(
        parts.index,
        Vec::new(),
        None,
        Some((finish_reason, matched)),
        &mut parked_nothing,
    );
    parts
        .state
        .attach_input_logprobs(parts.pending, parts.input_logprobs_emitted, &mut response);
    response
}

/// A dialect supplies its wire stream and response mapping for [`poll_mapped`].
pub(crate) trait MappedGenerateStream {
    type Output;
    type Inner: Stream<Item = Result<Self::Output, engine_zmq_client::Error>> + Unpin;

    fn inner(&mut self) -> &mut Self::Inner;

    /// Hold a finish tick's `Complete` here until its token chunk has gone out.
    fn pending(&mut self) -> &mut Option<vllm::GenerateResponse>;

    fn map_output(&mut self, output: Self::Output)
        -> Result<vllm::GenerateResponse, tonic::Status>;
}

/// Yield any parked `Complete` before polling the wire again.
pub(crate) fn poll_mapped<S: MappedGenerateStream>(
    stream: &mut S,
    cx: &mut Context<'_>,
) -> Poll<Option<Result<vllm::GenerateResponse, tonic::Status>>> {
    if let Some(pending) = stream.pending().take() {
        return Poll::Ready(Some(Ok(pending)));
    }
    match Pin::new(stream.inner()).poll_next(cx) {
        Poll::Ready(Some(Ok(output))) => Poll::Ready(Some(stream.map_output(output))),
        Poll::Ready(Some(Err(error))) => Poll::Ready(Some(Err(zmq_status(error)))),
        Poll::Ready(None) => Poll::Ready(None),
        Poll::Pending => Poll::Pending,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use engine_zmq_client::{
        mock_engine::{EngineInbound, MockEngine, MockEngineInput},
        protocol::vllm::output::{
            EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        },
    };
    use openai_protocol::worker::RuntimeType;
    use tokio::time::Instant;
    use tonic::Code;

    use super::*;
    use crate::{client::ZmqEngineClient, test_support::connected_pair_in};

    fn chunk(token_ids: Vec<u32>) -> vllm::GenerateResponse {
        vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Chunk(
                vllm::GenerateStreamChunk {
                    token_ids,
                    ..Default::default()
                },
            )),
        }
    }

    fn complete() -> vllm::GenerateResponse {
        vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Complete(
                vllm::GenerateComplete::default(),
            )),
        }
    }

    fn input_logprobs_of(response: &vllm::GenerateResponse) -> Option<&vllm::InputLogProbs> {
        match response.response.as_ref()? {
            vllm::generate_response::Response::Chunk(chunk) => chunk.input_logprobs.as_ref(),
            vllm::generate_response::Response::Complete(complete) => {
                complete.input_logprobs.as_ref()
            }
        }
    }

    #[test]
    fn prompt_logprobs_attach_once_to_a_chunk_and_to_every_complete() {
        let state = StreamState {
            prompt_logprobs: vec![vllm::InputTokenLogProb::default()],
            prompt_token_ids: vec![7],
            ..Default::default()
        };
        let mut emitted = false;
        let mut pending = None;

        let mut empty_chunk = chunk(vec![]);
        state.attach_input_logprobs(&mut pending, &mut emitted, &mut empty_chunk);
        assert!(
            input_logprobs_of(&empty_chunk).is_none(),
            "a token-less chunk carries none"
        );
        assert!(!emitted);

        let mut first = chunk(vec![10]);
        state.attach_input_logprobs(&mut pending, &mut emitted, &mut first);
        assert_eq!(
            input_logprobs_of(&first).map(|l| l.token_ids.clone()),
            Some(vec![7])
        );
        assert!(emitted);

        let mut later = chunk(vec![11]);
        state.attach_input_logprobs(&mut pending, &mut emitted, &mut later);
        assert!(
            input_logprobs_of(&later).is_none(),
            "a later chunk never repeats them"
        );

        let mut pending = Some(complete());
        let mut last = complete();
        state.attach_input_logprobs(&mut pending, &mut emitted, &mut last);
        assert!(
            input_logprobs_of(&last).is_some(),
            "every Complete carries them"
        );
        assert!(
            pending.as_ref().and_then(input_logprobs_of).is_some(),
            "a parked Complete carries them too"
        );

        let silent = StreamState::default();
        let mut untouched = chunk(vec![10]);
        let mut emitted = false;
        silent.attach_input_logprobs(&mut None, &mut emitted, &mut untouched);
        assert!(
            input_logprobs_of(&untouched).is_none() && !emitted,
            "nothing accumulated, nothing attached"
        );
    }

    async fn connected(
        dir: &std::path::Path,
        request_timeout: Option<Duration>,
    ) -> (ZmqEngineClient, MockEngine) {
        let (client, engine) = connected_pair_in(dir, RuntimeType::Vllm).await;
        if let Some(timeout) = request_timeout {
            client.set_request_timeout(timeout);
        }
        (client, engine)
    }

    fn tick(
        request_id: &str,
        token: u32,
        finish: Option<EngineCoreFinishReason>,
    ) -> EngineCoreOutputs {
        let finished = finish.map(|_| std::collections::BTreeSet::from([request_id.to_string()]));
        EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: vec![EngineCoreOutput {
                request_id: request_id.into(),
                new_token_ids: vec![token],
                finish_reason: finish,
                ..Default::default()
            }],
            finished_requests: finished,
            ..Default::default()
        })
    }

    fn request(request_id: &str, prompt: Vec<u32>) -> vllm::GenerateRequest {
        vllm::GenerateRequest {
            request_id: request_id.to_string(),
            input: Some(vllm::generate_request::Input::Tokenized(
                vllm::TokenizedInput {
                    original_text: String::new(),
                    input_ids: prompt,
                },
            )),
            sampling_params: Some(vllm::SamplingParams {
                max_tokens: Some(8),
                ..Default::default()
            }),
            stream: true,
            ..Default::default()
        }
    }

    async fn expect_add(input: &mut MockEngineInput, request_id: &str) {
        match input.recv().await.expect("inbound") {
            EngineInbound::Add(add) => assert_eq!(add.request_id, request_id),
            other => panic!("expected the add request, got {other:?}"),
        }
    }

    fn chunk_tokens(item: Option<Result<vllm::GenerateResponse, tonic::Status>>) -> Vec<u32> {
        match item.expect("an item").expect("no error").response {
            Some(vllm::generate_response::Response::Chunk(chunk)) => chunk.token_ids,
            other => panic!("expected a chunk, got {other:?}"),
        }
    }

    async fn expect_nothing(input: &mut MockEngineInput, window: Duration) {
        if let Ok(inbound) = tokio::time::timeout(window, input.recv()).await {
            panic!("the engine received {inbound:?}, expected nothing");
        }
    }

    /// A timeout must release in-flight accounting even while the reader holds the stream.
    #[tokio::test]
    #[expect(
        clippy::print_stderr,
        reason = "the measured cut and abort times are the test's report"
    )]
    async fn a_stream_that_goes_silent_ends_at_the_request_timeout_and_is_aborted() {
        const TIMEOUT: Duration = Duration::from_millis(300);
        let dir = tempfile::tempdir().unwrap();
        let (client, engine) = connected(dir.path(), Some(TIMEOUT)).await;
        let (mut input, mut output) = engine.split();

        let dispatched = Instant::now();
        let mut stream = client
            .generate_vllm(request("r-silent", vec![1, 2, 3]))
            .await
            .expect("generate");
        expect_add(&mut input, "r-silent").await;
        output
            .send_outputs(&tick("r-silent", 10, None))
            .await
            .unwrap();
        output
            .send_outputs(&tick("r-silent", 11, None))
            .await
            .unwrap();
        assert_eq!(chunk_tokens(stream.next().await), vec![10]);
        assert_eq!(chunk_tokens(stream.next().await), vec![11]);

        let status = stream
            .next()
            .await
            .expect("the deadline ends the stream")
            .expect_err("with the deadline's status");
        let cut_after = dispatched.elapsed();
        assert_eq!(status.code(), Code::DeadlineExceeded);
        assert!(
            status
                .message()
                .starts_with("request timed out after 300ms"),
            "{status:?}"
        );
        assert!(
            cut_after >= TIMEOUT && cut_after < TIMEOUT * 4,
            "cut {cut_after:?} after the dispatch, timeout {TIMEOUT:?}"
        );
        let abort_after = Instant::now();
        match input.recv().await.expect("inbound") {
            EngineInbound::Abort(ids) => assert_eq!(ids, vec!["r-silent".to_string()]),
            other => panic!("expected the abort, got {other:?}"),
        }
        assert!(
            abort_after.elapsed() < Duration::from_secs(2),
            "the abort frame took {:?} after the cut",
            abort_after.elapsed()
        );
        eprintln!(
            "silent after two deltas: cut {cut_after:?} after the dispatch, the abort frame at the engine {:?} after the cut",
            abort_after.elapsed()
        );
        output
            .send_outputs(&tick("r-silent", 12, None))
            .await
            .unwrap();
        assert!(stream.next().await.is_none());
        assert!(stream.next().await.is_none());
        assert_eq!(client.prefill_pending_tokens(), 0);
        assert!(client.output_silence().is_none());
        drop(stream);
        expect_nothing(&mut input, Duration::from_millis(200)).await;
    }

    /// On timeout the dispatcher must retire even an unanswered request's pending prefill tokens.
    #[tokio::test]
    #[expect(
        clippy::print_stderr,
        reason = "the measured cut time is the test's report"
    )]
    async fn a_request_the_engine_never_answers_is_cut_at_the_request_timeout() {
        const TIMEOUT: Duration = Duration::from_millis(300);
        let dir = tempfile::tempdir().unwrap();
        let (client, engine) = connected(dir.path(), Some(TIMEOUT)).await;
        let (mut input, _output) = engine.split();

        let dispatched = Instant::now();
        let mut stream = client
            .generate_vllm(request("r-unanswered", vec![1, 2, 3, 4]))
            .await
            .expect("generate");
        expect_add(&mut input, "r-unanswered").await;
        assert_eq!(client.prefill_pending_tokens(), 4);

        let status = stream
            .next()
            .await
            .expect("the deadline ends the stream")
            .expect_err("with the deadline's status");
        assert_eq!(status.code(), Code::DeadlineExceeded);
        let cut_after = dispatched.elapsed();
        assert!(
            cut_after >= TIMEOUT && cut_after < TIMEOUT * 4,
            "cut {cut_after:?} after the dispatch"
        );
        match input.recv().await.expect("inbound") {
            EngineInbound::Abort(ids) => assert_eq!(ids, vec!["r-unanswered".to_string()]),
            other => panic!("expected the abort, got {other:?}"),
        }
        eprintln!("never answered: cut {cut_after:?} after the dispatch, the abort frame received");
        assert!(stream.next().await.is_none());
        let settled = Instant::now() + Duration::from_secs(5);
        while client.prefill_pending_tokens() != 0 {
            assert!(Instant::now() < settled, "the prompt stayed pending");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(client.output_silence().is_none());
    }

    #[tokio::test]
    async fn a_stream_that_finishes_within_the_request_timeout_is_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let (client, engine) = connected(dir.path(), Some(Duration::from_secs(5))).await;
        let (mut input, mut output) = engine.split();

        let mut stream = client
            .generate_vllm(request("r-live", vec![1, 2]))
            .await
            .expect("generate");
        expect_add(&mut input, "r-live").await;
        output
            .send_outputs(&tick("r-live", 10, None))
            .await
            .unwrap();
        output
            .send_outputs(&tick("r-live", 11, Some(EngineCoreFinishReason::Stop)))
            .await
            .unwrap();
        assert_eq!(chunk_tokens(stream.next().await), vec![10]);
        assert_eq!(chunk_tokens(stream.next().await), vec![11]);
        match stream.next().await.expect("complete").expect("ok").response {
            Some(vllm::generate_response::Response::Complete(complete)) => {
                assert_eq!(complete.finish_reason, "stop");
                assert_eq!(complete.output_ids, vec![10, 11]);
            }
            other => panic!("expected the completion, got {other:?}"),
        }
        assert!(stream.next().await.is_none());
        stream.mark_completed();
        drop(stream);
        expect_nothing(&mut input, Duration::from_millis(300)).await;
    }

    #[tokio::test]
    async fn a_stream_that_resumes_before_the_request_timeout_is_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let (client, engine) = connected(dir.path(), Some(Duration::from_secs(2))).await;
        let (mut input, mut output) = engine.split();

        let mut stream = client
            .generate_vllm(request("r-paused", vec![1]))
            .await
            .expect("generate");
        expect_add(&mut input, "r-paused").await;
        output
            .send_outputs(&tick("r-paused", 10, None))
            .await
            .unwrap();
        assert_eq!(chunk_tokens(stream.next().await), vec![10]);
        let ((), next) = tokio::join!(
            async {
                tokio::time::sleep(Duration::from_millis(400)).await;
                output
                    .send_outputs(&tick("r-paused", 11, Some(EngineCoreFinishReason::Length)))
                    .await
                    .unwrap();
            },
            stream.next()
        );
        assert_eq!(chunk_tokens(next), vec![11]);
        match stream.next().await.expect("complete").expect("ok").response {
            Some(vllm::generate_response::Response::Complete(complete)) => {
                assert_eq!(complete.finish_reason, "length");
            }
            other => panic!("expected the completion, got {other:?}"),
        }
        assert!(stream.next().await.is_none());
        drop(stream);
        expect_nothing(&mut input, Duration::from_millis(300)).await;
    }

    #[tokio::test]
    async fn a_deadline_that_passes_after_the_stream_ended_is_a_no_op() {
        const TIMEOUT: Duration = Duration::from_millis(300);
        let dir = tempfile::tempdir().unwrap();
        let (client, engine) = connected(dir.path(), Some(TIMEOUT)).await;
        let (mut input, mut output) = engine.split();

        let mut stream = client
            .generate_vllm(request("r-ended", vec![1]))
            .await
            .expect("generate");
        expect_add(&mut input, "r-ended").await;
        output
            .send_outputs(&tick("r-ended", 10, Some(EngineCoreFinishReason::Stop)))
            .await
            .unwrap();
        assert_eq!(chunk_tokens(stream.next().await), vec![10]);
        match stream.next().await.expect("complete").expect("ok").response {
            Some(vllm::generate_response::Response::Complete(complete)) => {
                assert_eq!(complete.finish_reason, "stop");
            }
            other => panic!("expected the completion, got {other:?}"),
        }
        // The deadline passes before the reader asks for the end.
        tokio::time::sleep(TIMEOUT * 2).await;
        assert!(
            stream.next().await.is_none(),
            "the end of a finished stream, not a timeout"
        );
        assert!(stream.next().await.is_none());
        assert_eq!(client.prefill_pending_tokens(), 0);
        assert!(client.output_silence().is_none());
        drop(stream);
        expect_nothing(&mut input, Duration::from_millis(300)).await;
    }

    #[tokio::test]
    #[expect(
        clippy::print_stderr,
        reason = "the observed wait is the test's report"
    )]
    async fn a_connection_without_a_request_timeout_leaves_a_silent_stream_open() {
        let dir = tempfile::tempdir().unwrap();
        let (client, engine) = connected(dir.path(), None).await;
        let (mut input, mut output) = engine.split();

        let mut stream = client
            .generate_vllm(request("r-unbounded", vec![1]))
            .await
            .expect("generate");
        expect_add(&mut input, "r-unbounded").await;
        output
            .send_outputs(&tick("r-unbounded", 10, None))
            .await
            .unwrap();
        assert_eq!(chunk_tokens(stream.next().await), vec![10]);
        assert!(
            tokio::time::timeout(Duration::from_millis(600), stream.next())
                .await
                .is_err(),
            "an unbounded silent stream yields nothing"
        );
        eprintln!(
            "unbounded connection: the silent stream is still open 600ms after its last delta"
        );
        drop(stream);
        match input.recv().await.expect("inbound") {
            EngineInbound::Abort(ids) => assert_eq!(ids, vec!["r-unbounded".to_string()]),
            other => panic!("expected the drop's abort, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn a_fanned_out_request_merges_its_subs() {
        let dir = tempfile::tempdir().unwrap();
        let (client, engine) = connected(dir.path(), None).await;
        let (mut input, mut output) = engine.split();

        let mut req = request("r-fan", vec![1, 2]);
        req.sampling_params.as_mut().unwrap().n = 2;
        let mut stream = client.generate_vllm(req).await.expect("generate");
        expect_add(&mut input, "r-fan-0").await;
        expect_add(&mut input, "r-fan-1").await;
        output
            .send_outputs(&tick("r-fan-1", 21, Some(EngineCoreFinishReason::Stop)))
            .await
            .unwrap();
        output
            .send_outputs(&tick("r-fan-0", 10, None))
            .await
            .unwrap();
        output
            .send_outputs(&tick("r-fan-0", 11, Some(EngineCoreFinishReason::Stop)))
            .await
            .unwrap();
        let mut chunks = Vec::new();
        let mut completes = Vec::new();
        while let Some(item) = stream.next().await {
            match item.expect("ok").response {
                Some(vllm::generate_response::Response::Chunk(chunk)) => {
                    chunks.push((chunk.index, chunk.token_ids));
                }
                Some(vllm::generate_response::Response::Complete(complete)) => {
                    completes.push((complete.index, complete.output_ids));
                }
                other => panic!("unexpected response {other:?}"),
            }
        }
        chunks.sort();
        completes.sort();
        assert_eq!(chunks, vec![(0, vec![10]), (0, vec![11]), (1, vec![21])]);
        assert_eq!(completes, vec![(0, vec![10, 11]), (1, vec![21])]);
        assert!(stream.next().await.is_none(), "an ended stream stays ended");
        drop(stream);
        expect_nothing(&mut input, Duration::from_millis(300)).await;
    }

    struct Finished {
        state: StreamState,
        pending: Option<vllm::GenerateResponse>,
        input_logprobs_emitted: bool,
    }

    impl finish::Parts for Finished {
        fn parked(&self) -> Option<&vllm::GenerateResponse> {
            self.pending.as_ref()
        }

        fn finish_parts(&mut self) -> FinishParts<'_> {
            FinishParts {
                state: &mut self.state,
                index: 3,
                pending: &mut self.pending,
                input_logprobs_emitted: &mut self.input_logprobs_emitted,
            }
        }
    }

    fn finished(output_ids: Vec<u32>) -> Finished {
        Finished {
            state: StreamState {
                output_ids,
                ..Default::default()
            },
            pending: None,
            input_logprobs_emitted: false,
        }
    }

    fn complete_of(response: vllm::GenerateResponse) -> vllm::GenerateComplete {
        match response.response {
            Some(vllm::generate_response::Response::Complete(complete)) => complete,
            other => panic!("a frontend finish yields a Complete, not {other:?}"),
        }
    }

    #[test]
    fn frontend_finish_yields_the_parked_complete_on_an_abort_after_the_engines_finish() {
        let mut stream = finished(vec![1, 2]);
        stream.pending = Some(complete());
        assert!(stream.has_parked_complete());
        assert_eq!(
            complete_of(stream.complete_aborted()),
            vllm::GenerateComplete::default()
        );
        assert!(
            !stream.has_parked_complete(),
            "the parked terminal is taken once"
        );
    }

    #[test]
    fn frontend_finish_aborts_the_output_so_far_before_the_engines_finish() {
        let mut stream = finished(vec![1, 2]);
        assert!(!stream.has_parked_complete());
        let terminal = complete_of(stream.complete_aborted());
        assert_eq!(terminal.finish_reason, "abort");
        assert_eq!(terminal.output_ids, vec![1, 2]);
        assert!(terminal.matched_stop.is_none());
        assert_eq!(terminal.index, 3);
    }

    #[test]
    fn frontend_finish_ends_a_matched_stop_as_stop_with_the_string() {
        let mut stream = finished(vec![7]);
        let terminal = complete_of(stream.complete_with_matched_stop("END".to_string()));
        assert_eq!(terminal.finish_reason, "stop");
        assert_eq!(
            terminal.matched_stop,
            Some(vllm::generate_complete::MatchedStop::MatchedStopStr(
                "END".to_string()
            ))
        );
        assert_eq!(terminal.output_ids, vec![7]);
    }

    #[test]
    fn frontend_finish_carries_the_prompt_logprobs_not_yet_emitted() {
        let mut stream = finished(Vec::new());
        stream.state.prompt_logprobs = vec![vllm::InputTokenLogProb::default()];
        stream.state.prompt_token_ids = vec![11];
        let terminal = complete_of(stream.complete_aborted());
        assert_eq!(
            terminal.input_logprobs.map(|logprobs| logprobs.token_ids),
            Some(vec![11])
        );
    }
}
