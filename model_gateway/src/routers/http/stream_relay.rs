//! Shared HTTP relay for regular responses and the decode side of a prefill/decode pair.

use std::time::Duration;

use axum::{
    body::Body,
    http::{header::CONTENT_LENGTH, HeaderMap, StatusCode},
    response::Response,
};
use bytes::Bytes;
use futures_util::{Stream, StreamExt};
use smg_worker::{health::circuit_breaker::CircuitState, identity::basic::WorkerLoadGuard};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::Instrument;

use super::{
    stream_failure::{mark_head_success_recorded, note_sent, RelaySource, SentTail, UpstreamCut},
    usage::StreamUsageObserver,
};
use crate::routers::common::{
    placement::RequestEnd,
    sse::SSE_CHANNEL_BUFFER,
    sse_rechunk::{FlushTimer, NoopObserver, SseRechunker},
    stream::GuardedStream,
};

/// `last` ends the relay after this step's output.
pub(crate) struct ChunkStep {
    pub(crate) bytes: Bytes,
    /// Send these buffers in order after `bytes` so a hook can share them across steps
    /// without copying. Empty if none are shared.
    pub(crate) rest: Vec<Bytes>,
    pub(crate) last: bool,
}

/// A decode hook can hold an incomplete frame across chunks. Closures have no tail to flush.
pub(crate) trait ChunkHook: Send {
    fn step(&mut self, chunk: Bytes) -> ChunkStep;

    /// Return any bytes held at upstream EOF or error. The relay sends them before closing
    /// or sending an error event. Defaults to no bytes.
    fn finish(&mut self) -> Bytes {
        Bytes::new()
    }
}

impl<F: FnMut(Bytes) -> ChunkStep + Send> ChunkHook for F {
    fn step(&mut self, chunk: Bytes) -> ChunkStep {
        self(chunk)
    }
}

/// Keep the modes exclusive so a hook cannot end the stream with text in the re-chunker.
/// The regular router can re-chunk SSE deltas per the requested model's wire settings.
/// The decode hook can merge prefill log probabilities and stops when it detects `[DONE]`.
pub(crate) enum ChunkMode {
    Plain,
    Rechunk(Box<SseRechunker<NoopObserver>>),
    Hook(Box<dyn ChunkHook>),
}

impl ChunkMode {
    fn stopped(&self) -> bool {
        matches!(self, Self::Rechunk(rechunker) if rechunker.stopped().is_some())
    }

    fn arm(&self, flush: &mut FlushTimer, timer: std::pin::Pin<&mut tokio::time::Sleep>) {
        if let Self::Rechunk(rechunker) = self {
            flush.arm(rechunker, timer);
        }
    }

    fn finish(&mut self) -> Bytes {
        match self {
            Self::Rechunk(rechunker) => rechunker.finish(),
            Self::Hook(hook) => hook.finish(),
            Self::Plain => Bytes::new(),
        }
    }
}

pub(crate) struct Relay {
    pub(crate) status: StatusCode,
    /// Use the worker's content type. A successful stream with none defaults to SSE.
    pub(crate) upstream_sse: bool,
    pub(crate) source: RelaySource,
    /// The body holds the load guard until it drops at stream end or client disconnect.
    pub(crate) guard: WorkerLoadGuard,
    /// Routes that report request ends to Grand Central pass [`RequestEnd::of`] for `guard`.
    /// Other routes pass an empty handle to suppress reporting.
    pub(crate) end: RequestEnd,
    /// Caller-prepared headers. The relay strips `Content-Length` when `upstream_sse` is set.
    pub(crate) headers: HeaderMap,
    pub(crate) mode: ChunkMode,
    /// One scan of successful SSE for tenant metrics, the request end or both.
    /// [`StreamUsageObserver::read`] filters out usage frames requested by the gateway.
    pub(crate) usage: Option<StreamUsageObserver>,
}

/// Return the upstream status. Callers must record failed heads (via the attempt ledger
/// on typed routes) and report them. The relay does not account for their bodies.
/// After a successful head the relay handles end reporting. If the end tracks usage,
/// add reported tokens before reporting success, even when a hook ends the stream.
///
/// Mark successful heads with `HeadSuccessRecorded`. Charge subsequent cuts to the worker.
/// - If the breaker is closed at the head, defer success to the end. A cut is then the
///   only sample. A success at each head would reset the failure streak between cuts.
/// - Otherwise, a trial needs the head's answer even for a request already in flight.
///   Record success before spawning the task. A later success could erase a failure
///   if the task immediately reads a buffered body error.
pub(crate) fn relay_streaming_body<S>(stream: S, relay: Relay) -> Response
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let Relay {
        status,
        upstream_sse,
        source,
        guard,
        end,
        mut headers,
        mut mode,
        usage,
    } = relay;
    // Re-chunking, decode hooks and terminal error events can all change the SSE body length.
    if upstream_sse {
        headers.remove(CONTENT_LENGTH);
    }
    // A full channel makes the relay wait for the client instead of buffering the whole body.
    let (tx, rx) = mpsc::channel(SSE_CHANNEL_BUFFER);

    // Either state read can move an open breaker past its timeout to half-open.
    // A head can start a trial this way. The next selection can publish that
    // transition in the routing state metrics.
    let good_head = status.is_success();
    let sampled_at_end =
        good_head && source.worker().circuit_breaker_state() == CircuitState::Closed;
    if good_head && !sampled_at_end {
        source.worker().record_outcome(status.as_u16());
    }
    // Release a failed head's handle so the caller's report need not wait for the task.
    // A client disconnect alone gets no end report.
    let end = if good_head {
        end
    } else {
        drop(end);
        RequestEnd::default()
    };
    let mut usage = if good_head { usage } else { None };

    let span = tracing::Span::current();
    #[expect(
        clippy::disallowed_methods,
        reason = "fire-and-forget stream relay; gateway shutdown need not wait for individual stream forwarding"
    )]
    tokio::spawn(
        async move {
            let mut stream = std::pin::pin!(stream);
            let mut relayed: u64 = 0;
            let mut sent_tail = SentTail::default();
            // Reuse one timer across tokens. `FlushTiming` determines when the wait starts.
            let mut flush = FlushTimer::default();
            let timer = tokio::time::sleep(Duration::ZERO);
            tokio::pin!(timer);
            // Keep one waiter registered instead of registering and dropping one per chunk.
            let client_gone = tx.closed();
            tokio::pin!(client_gone);
            let mut owes_success = sampled_at_end;
            let mut ended_cleanly = false;
            loop {
                tokio::select! {
                    chunk = stream.next() => {
                        match chunk {
                            // Avoid empty h2 DATA frames. Even an empty chunk
                            // restarts an idle wait but leaves a deadline in place.
                            Some(Ok(bytes)) if bytes.is_empty() => {
                                mode.arm(&mut flush, timer.as_mut());
                            }
                            Some(Ok(mut bytes)) => {
                                if upstream_sse {
                                    if let Some(observer) = usage.as_mut() {
                                        // A requested usage frame may be hidden. Any open
                                        // event still held at EOF follows the mode's tail.
                                        let Some(read) = observer.read(bytes) else {
                                            mode.arm(&mut flush, timer.as_mut());
                                            continue;
                                        };
                                        bytes = read;
                                    }
                                }
                                let (bytes, rest, last) = match &mut mode {
                                    ChunkMode::Plain => (bytes, Vec::new(), false),
                                    ChunkMode::Rechunk(rechunker) => {
                                        (rechunker.feed(bytes), Vec::new(), false)
                                    }
                                    ChunkMode::Hook(hook) => {
                                        let step = hook.step(bytes);
                                        (step.bytes, step.rest, step.last)
                                    }
                                };
                                mode.arm(&mut flush, timer.as_mut());
                                let mut client_left = false;
                                for bytes in std::iter::once(bytes).chain(rest) {
                                    if bytes.is_empty() {
                                        continue;
                                    }
                                    relayed += bytes.len() as u64;
                                    note_sent(&mut sent_tail, &bytes);
                                    if tx.send(Ok(bytes)).await.is_err() {
                                        client_left = true;
                                        break;
                                    }
                                }
                                if client_left {
                                    break;
                                }
                                // Drop the upstream so the engine can cancel work after
                                // the hook's sentinel or the re-chunker's final error event.
                                if last || mode.stopped() {
                                    if last {
                                        if let Some(observer) = &usage {
                                            observer.state(&end);
                                        }
                                        end.report(status.as_u16(), || true);
                                    }
                                    ended_cleanly = last && !mode.stopped();
                                    break;
                                }
                            }
                            Some(Err(e)) => {
                                let mut tail = mode.finish();
                                if let Some(observer) = usage.as_mut() {
                                    tail = observer.behind(tail);
                                }
                                if !tail.is_empty() {
                                    note_sent(&mut sent_tail, &tail);
                                    let _ = tx.send(Ok(tail)).await;
                                }
                                // If the re-chunker's tail ends in its observer's error event,
                                // keep it last. Still charge the worker after a successful head.
                                if mode.stopped() {
                                    if status.is_success() {
                                        let cut = UpstreamCut::of(&e);
                                        source.account(&cut, relayed);
                                        owes_success = false;
                                        end.report(cut.status().as_u16(), || false);
                                    }
                                    break;
                                }
                                // With no observer stop, a cut after a failed head
                                // aborts the transfer even for SSE.
                                if status.is_success() {
                                    let cut = UpstreamCut::of(&e);
                                    source.account(&cut, relayed);
                                    owes_success = false;
                                    end.report(cut.status().as_u16(), || false);
                                    if upstream_sse {
                                        let event =
                                            source.error_event_on_its_own_frame(&cut, sent_tail.as_slice());
                                        let _ = tx.send(Ok(event)).await;
                                        break;
                                    }
                                }
                                let _ = tx.send(Err(format!("Stream error: {e}"))).await;
                                break;
                            }
                            None => {
                                let mut tail = mode.finish();
                                if let Some(observer) = usage.as_mut() {
                                    observer.state(&end);
                                    tail = observer.behind(tail);
                                }
                                let tail_sent =
                                    tail.is_empty() || tx.send(Ok(tail)).await.is_ok();
                                end.report(status.as_u16(), || true);
                                ended_cleanly = tail_sent && !mode.stopped();
                                break;
                            }
                        }
                    },
                    () = &mut timer, if flush.armed() => {
                        if let ChunkMode::Rechunk(rechunker) = &mut mode {
                            let tail = rechunker.flush_due();
                            if !tail.is_empty() && tx.send(Ok(tail)).await.is_err() {
                                break;
                            }
                        }
                        mode.arm(&mut flush, timer.as_mut());
                        if mode.stopped() {
                            break;
                        }
                    }
                    // Drop the upstream even during long prefill or a stall so the engine
                    // can abort generation without waiting for another chunk.
                    () = &mut client_gone => break,
                }
            }
            if let Some(observer) = usage {
                if ended_cleanly {
                    observer.finish_clean();
                } else {
                    observer.finish_interrupted();
                }
            }
            // With no cut and both reads closed, even a hook or observer stop or a client
            // disconnect counts as success. An intervening trip and recovery go unseen.
            // Skip success if the end reads open or half-open to avoid crediting a later trial.
            if owes_success && source.worker().circuit_breaker_state() == CircuitState::Closed {
                source.worker().record_outcome(status.as_u16());
            }
        }
        .instrument(span),
    );

    let body = Body::from_stream(GuardedStream::new(ReceiverStream::new(rx), guard));

    let mut response = Response::new(body);
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    if good_head {
        mark_head_success_recorded(&mut response);
    }
    response
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/stream_relay/tests.rs"]
mod tests;
