//! The choice streams of `Generate`, written once over the adapter's per-wire engine streams:
//! - [`Plain`] passes the engine's items through as the wire's responses, for wires whose
//!   engine matches string stops itself;
//! - [`StopMatched`] matches string stops on the decoded output, for the token-only wires
//!   whose engine cannot.
//!
//! A wire supplies its conversion, what it stamps and its check of the engine's `Complete`
//! through [`Shape`]. Metrics, load-tracker feed, abort ([`Choice`]), held terminal
//! ([`HeldTerminal`]) and the poll loop are decided here, the same for every wire.

use std::{
    ops::ControlFlow,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Instant,
};

use engine_zmq_adapter::{
    FrontendFinish, SglangGenerateStream, TokenSpeedGenerateStream, TrtllmGenerateStream,
    VllmGenerateStream,
};
use futures::Stream;
use llm_tokenizer::stop::StopSequenceDecoder;
use smg_grpc_client::vllm_proto as vllm;
use tonic::Status;

use crate::{
    load_tracker::ChoiceLoad,
    metrics::{complete_finish_reason, ChoiceMetrics},
    servicer::WireState,
    stop_match::StopMatcher,
    stream::{poll_engine_item, Choice, HeldTerminal},
};

/// A choice's engine stream: it yields proto responses and parks the engine's terminal
/// `Complete` for the poll after its finish tick. The frontend ends it through [`FrontendFinish`].
pub(crate) trait EngineChoice:
    FrontendFinish + Stream<Item = Result<vllm::GenerateResponse, Status>> + Unpin + Send
{
    /// Take one sample of computed tokens and engine start and end times in seconds.
    /// Without engine timing this returns `None`, and the choice times its prefill on the
    /// servicer's clock with the `PrefillProbe` it was armed with.
    fn take_prefill_sample(&mut self) -> Option<(u32, f64, f64)> {
        None
    }
}

/// Token-only streams let the frontend supply the matched string on `Complete`.
pub(crate) trait MatchesStops: EngineChoice {}

impl EngineChoice for VllmGenerateStream {
    fn take_prefill_sample(&mut self) -> Option<(u32, f64, f64)> {
        VllmGenerateStream::take_prefill_sample(self)
    }
}

impl EngineChoice for SglangGenerateStream {}

impl EngineChoice for TokenSpeedGenerateStream {}

impl EngineChoice for TrtllmGenerateStream {}

impl MatchesStops for VllmGenerateStream {}

impl MatchesStops for TokenSpeedGenerateStream {}

/// Wire-specific response conversion and terminal checks.
pub(crate) trait Shape: Send + Unpin {
    type Engine: EngineChoice;
    type State: WireState;
    type Response: Send + 'static;

    /// Convert under `request_id`. Wires that need per-stream rows can read them from
    /// `engine` while the stream is open. Once it ends, `engine` is `None`.
    fn convert(
        &self,
        request_id: &str,
        engine: Option<&Self::Engine>,
        response: vllm::GenerateResponse,
    ) -> Self::Response;

    /// Check the engine's own `Complete` before delivery. An error replaces it and ends
    /// the choice. The default accepts it.
    fn completed(
        &self,
        _state: &Self::State,
        _complete: &vllm::GenerateComplete,
    ) -> Result<(), Status> {
        Ok(())
    }
}

/// The engine's own `Complete` passes through if [`Shape::completed`] accepts it.
pub(crate) struct Plain<S: Shape> {
    /// `None` after a terminal response or error. Dropping the stream before the engine's
    /// terminal output aborts the engine request.
    inner: Option<S::Engine>,
    /// Non-streaming requests receive only the terminal `Complete`.
    streaming: bool,
    metrics: ChoiceMetrics,
    state: Arc<S::State>,
    /// Load tracker key and parent request ID. For `n > 1`, choices share it and differ by index.
    request_id: Arc<str>,
    load: ChoiceLoad,
    shape: S,
}

impl<S: Shape> Plain<S> {
    pub(crate) fn new(
        state: Arc<S::State>,
        request_id: Arc<str>,
        inner: S::Engine,
        streaming: bool,
        metrics: ChoiceMetrics,
        load: ChoiceLoad,
        shape: S,
    ) -> Self {
        Self {
            inner: Some(inner),
            streaming,
            metrics,
            state,
            request_id,
            load,
            shape,
        }
    }

    fn poll_engine(
        &mut self,
        cx: &mut Context<'_>,
    ) -> ControlFlow<Poll<Option<<Self as Stream>::Item>>, vllm::GenerateResponse> {
        poll_engine_item(&mut self.inner, &mut self.metrics, cx)
    }

    /// Feeds `item` to the metrics and the load tracker (with the engine-timed prefill, if the
    /// wire has one) and checks a `Complete` with [`Shape::completed`]; an error fails the choice.
    /// Runs for chunks too when the client asked for the terminal `Complete` alone.
    #[inline]
    fn account(&mut self, item: &vllm::GenerateResponse) -> Result<(), Status> {
        let loads = &self.state.shared().loads;
        if let Some((tokens, start, end)) = self
            .inner
            .as_mut()
            .and_then(EngineChoice::take_prefill_sample)
        {
            loads.prefill_computed(self.load.rank(), tokens, start, end);
        }
        match item.response.as_ref() {
            Some(vllm::generate_response::Response::Chunk(chunk)) => {
                let tokens = u32::try_from(chunk.token_ids.len()).unwrap_or(u32::MAX);
                let at = self
                    .metrics
                    .chunk(tokens, chunk.prompt_tokens, chunk.cached_tokens)
                    .unwrap_or_else(Instant::now);
                self.load.count_prompt(
                    loads,
                    &self.request_id,
                    chunk.prompt_tokens,
                    chunk.cached_tokens,
                    at,
                );
                self.load.generated(loads, tokens, at);
            }
            Some(vllm::generate_response::Response::Complete(complete)) => {
                self.load.count_prompt(
                    loads,
                    &self.request_id,
                    complete.prompt_tokens,
                    complete.cached_tokens,
                    Instant::now(),
                );
                self.metrics.complete(
                    &complete.finish_reason,
                    complete.prompt_tokens,
                    complete.cached_tokens,
                );
                self.shape.completed(&self.state, complete)?;
            }
            _ => {}
        }
        Ok(())
    }

    #[inline(always)]
    fn skipped(&self, item: &vllm::GenerateResponse) -> bool {
        !self.streaming
            && matches!(
                item.response,
                Some(vllm::generate_response::Response::Chunk(_))
            )
    }

    /// Convert before dropping the stream so the wire can read it. Close on `Complete`
    /// so shutdown before the next poll cannot cut the choice. The engine has already
    /// finished, so dropping the stream sends no abort.
    #[inline(always)]
    fn yielded(&mut self, item: vllm::GenerateResponse) -> S::Response {
        let ended = matches!(
            item.response,
            Some(vllm::generate_response::Response::Complete(_))
        );
        let response = self
            .shape
            .convert(&self.request_id, self.inner.as_ref(), item);
        if ended {
            self.inner = None;
        }
        response
    }

    /// End the choice with the engine's parked `Complete` or a synthesized `abort` one, converted
    /// while the stream is still readable. `None` once the choice has ended.
    fn terminal(&mut self) -> Option<S::Response> {
        let complete = self.inner.as_mut()?.complete_aborted();
        if let Some(reason) = complete_finish_reason(&complete) {
            self.metrics.ended(reason);
        }
        let response = self
            .shape
            .convert(&self.request_id, self.inner.as_ref(), complete);
        self.inner = None;
        Some(response)
    }

    /// End the choice with the frontend-synthesized `complete`; dropping the stream aborts
    /// the engine request.
    fn ended_with(&mut self, complete: vllm::GenerateResponse) -> S::Response {
        self.inner = None;
        self.shape.convert(&self.request_id, None, complete)
    }

    fn failed(&mut self, status: Status) -> Status {
        self.inner = None;
        self.metrics.failed(status.code());
        status
    }
}

impl<S: Shape> Plain<S>
where
    S::Engine: MatchesStops,
{
    /// The `Complete` for a stop string matched in the last chunk, with the IDs and logprobs so
    /// far. `None` if the choice ended or the engine parked its own `Complete` on the same tick:
    /// a single-token stop string reaches the engine as a stop ID, so it may finish on the tick
    /// the string matched. The parked one already holds the accumulated data and goes instead.
    fn complete_with_matched_stop(&mut self, matched: String) -> Option<vllm::GenerateResponse> {
        let inner = self.inner.as_mut()?;
        if inner.has_parked_complete() {
            return None;
        }
        let complete = inner.complete_with_matched_stop(matched);
        self.metrics.string_stop();
        Some(complete)
    }
}

impl<S: Shape> Choice for Plain<S> {
    fn abort(&mut self) -> Option<S::Response> {
        self.terminal()
    }
}

impl<S: Shape> HeldTerminal for Plain<S> {
    type Response = S::Response;

    fn finished(&mut self) -> Option<S::Response> {
        if !self.inner.as_ref()?.has_parked_complete() {
            return None;
        }
        self.terminal()
    }

    fn is_open(&self) -> bool {
        self.inner.is_some()
    }
}

impl<S: Shape> Stream for Plain<S> {
    type Item = Result<S::Response, Status>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            let item = match this.poll_engine(cx) {
                ControlFlow::Continue(item) => item,
                ControlFlow::Break(poll) => return poll,
            };
            if let Err(status) = this.account(&item) {
                return Poll::Ready(Some(Err(this.failed(status))));
            }
            if this.skipped(&item) {
                continue;
            }
            return Poll::Ready(Some(Ok(this.yielded(item))));
        }
    }
}

/// Wraps [`Plain`] to synthesize a `Complete` on a string match unless the engine already
/// parked its own.
pub(crate) struct StopMatched<S: Shape> {
    choice: Plain<S>,
    /// Decodes the output incrementally and matches the request's string stops, honouring
    /// `min_tokens`.
    stops: StopMatcher,
    /// A frontend-synthesized terminal `Complete` to yield next.
    pending: Option<vllm::GenerateResponse>,
}

impl<S: Shape> StopMatched<S>
where
    S::Engine: MatchesStops,
{
    pub(crate) fn new(
        choice: Plain<S>,
        decoder: Option<StopSequenceDecoder>,
        min_tokens: u32,
    ) -> Self {
        Self {
            choice,
            stops: StopMatcher::new(decoder, min_tokens),
            pending: None,
        }
    }

    fn take_pending(&mut self) -> Option<S::Response> {
        let complete = self.pending.take()?;
        Some(self.choice.ended_with(complete))
    }
}

impl<S: Shape> Choice for StopMatched<S>
where
    S::Engine: MatchesStops,
{
    fn abort(&mut self) -> Option<S::Response> {
        if let Some(response) = self.take_pending() {
            return Some(response);
        }
        self.choice.terminal()
    }
}

impl<S: Shape> HeldTerminal for StopMatched<S>
where
    S::Engine: MatchesStops,
{
    type Response = S::Response;

    fn finished(&mut self) -> Option<S::Response> {
        if let Some(response) = self.take_pending() {
            return Some(response);
        }
        self.choice.finished()
    }

    fn is_open(&self) -> bool {
        self.pending.is_none() && self.choice.is_open()
    }
}

impl<S: Shape> Stream for StopMatched<S>
where
    S::Engine: MatchesStops,
{
    type Item = Result<S::Response, Status>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        loop {
            if let Some(response) = this.take_pending() {
                return Poll::Ready(Some(Ok(response)));
            }
            let choice = &mut this.choice;
            let item = match choice.poll_engine(cx) {
                ControlFlow::Continue(item) => item,
                ControlFlow::Break(poll) => return poll,
            };
            if let Err(status) = choice.account(&item) {
                return Poll::Ready(Some(Err(choice.failed(status))));
            }
            if let Some(vllm::generate_response::Response::Chunk(chunk)) = item.response.as_ref() {
                let matched = match this.stops.feed(&chunk.token_ids) {
                    Ok(matched) => matched,
                    Err(status) => return Poll::Ready(Some(Err(choice.failed(status)))),
                };
                if let Some(matched) = matched {
                    this.pending = choice.complete_with_matched_stop(matched);
                }
            }
            if choice.skipped(&item) {
                continue;
            }
            // As in the engine frontend, stream the matching chunk first. Yield any pending
            // `Complete` on the next poll.
            return Poll::Ready(Some(Ok(choice.yielded(item))));
        }
    }
}
