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
    placement::{on_relay_commit, relay_evicted, scope_relay_outcome, RequestEnd},
    sse::SSE_CHANNEL_BUFFER,
    sse_rechunk::{FlushTimer, NoopObserver, SseRechunker},
    stream::GuardedStream,
};

pub(crate) struct ChunkStep {
    pub(crate) bytes: Bytes,
    pub(crate) rest: Vec<Bytes>,
    pub(crate) last: bool,
}

pub(crate) trait ChunkHook: Send {
    fn step(&mut self, chunk: Bytes) -> ChunkStep;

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
    pub(crate) upstream_sse: bool,
    pub(crate) source: RelaySource,
    pub(crate) guard: WorkerLoadGuard,
    /// Routes that report request ends to Grand Central pass [`RequestEnd::of`] for `guard`.
    /// Other routes pass an empty handle to suppress reporting.
    pub(crate) end: RequestEnd,
    pub(crate) headers: HeaderMap,
    pub(crate) mode: ChunkMode,
    pub(crate) usage: Option<StreamUsageObserver>,
}

/// Callers must record and report failed heads. A successful head is recorded at the body's end
/// while the breaker is closed, else before the task spawns, so a later success cannot erase a cut
/// the task reads at once.
pub(crate) fn relay_streaming_body<S>(stream: S, relay: Relay) -> Response
where
    S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
{
    let Relay {
        status,
        upstream_sse,
        mut source,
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
    let (tx, rx) = mpsc::channel(SSE_CHANNEL_BUFFER);

    // Either state read can move an open breaker past its timeout to half-open, so a head can start
    // a trial.
    let good_head = status.is_success();
    let sampled_at_end =
        good_head && source.worker().circuit_breaker_state() == CircuitState::Closed;
    if good_head && !sampled_at_end {
        source.worker().record_outcome(status.as_u16());
    }
    // Release a failed head's handle so the caller's report need not wait for the task.
    let end = if good_head {
        end
    } else {
        source.end_mirror("error");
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
        scope_relay_outcome(async move {
            let mut stream = std::pin::pin!(stream);
            let mut relayed: u64 = 0;
            let mut sent_tail = SentTail::default();
            let mut flush = FlushTimer::default();
            let timer = tokio::time::sleep(Duration::ZERO);
            tokio::pin!(timer);
            let client_gone = tx.closed();
            tokio::pin!(client_gone);
            let mut owes_success = sampled_at_end;
            let mut ended_cleanly = false;
            let mut client_cut = false;
            loop {
                tokio::select! {
                    chunk = stream.next() => {
                        match chunk {
                            _ if relay_evicted() => break,
                            // Avoid empty h2 DATA frames.
                            Some(Ok(bytes)) if bytes.is_empty() => {
                                mode.arm(&mut flush, timer.as_mut());
                            }
                            Some(Ok(mut bytes)) => {
                                if upstream_sse {
                                    if let Some(times) = source.times.as_mut() {
                                        times.read(&bytes);
                                    }
                                    if let Some(observer) = usage.as_mut() {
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
                                    client_cut = true;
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
                                source.cool_down_if_disconnected(&e);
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
                                client_cut = !tail_sent;
                                ended_cleanly = tail_sent && !mode.stopped();
                                break;
                            }
                        }
                    },
                    () = &mut timer, if flush.armed() => {
                        if let ChunkMode::Rechunk(rechunker) = &mut mode {
                            let tail = rechunker.flush_due();
                            if !tail.is_empty() && tx.send(Ok(tail)).await.is_err() {
                                client_cut = true;
                                break;
                            }
                        }
                        mode.arm(&mut flush, timer.as_mut());
                        if mode.stopped() {
                            break;
                        }
                    }
                    // Also with no chunk in flight, so the upstream drops and the engine can abort
                    // a long prefill or a stall.
                    () = &mut client_gone => { client_cut = true; break; }
                }
            }
            drop(end);
            if !good_head {
                return;
            }
            if let Some(t) = source.times.as_mut().filter(|_| upstream_sse && ended_cleanly) {
                t.stop();
            }
            let mirror = if ended_cleanly { "ok" } else { "error" };
            on_relay_commit(move || {
                if upstream_sse && ended_cleanly {
                    source.record_times(|| usage.as_ref()?.reported());
                }
                if !client_cut {
                    source.end_mirror(mirror);
                }
                if let Some(observer) = usage {
                    if ended_cleanly {
                        observer.finish_clean();
                    } else {
                        observer.finish_interrupted();
                    }
                }
                // Skip success if the end reads open or half-open to avoid crediting a later trial.
                if owes_success && source.worker().circuit_breaker_state() == CircuitState::Closed {
                    source.worker().record_outcome(status.as_u16());
                }
            });
        })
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
