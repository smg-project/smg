//! [`DrivenBody`] polls the response stage's [`Reading`] in the task that polls the body. If a
//! panic escapes the poll, never resume that reading.

use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

use axum::response::Response;
use bytes::Bytes;
use futures::Stream;
use tokio::sync::mpsc::{self, error::TryRecvError};

use super::streaming::build_sse_response_from_stream;
use crate::{
    middleware::edge_body::BodyFailure,
    routers::common::{
        placement,
        sse::{SseReceiver, SseSender},
        stream::GuardedStream,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReadingEnd {
    Complete,
    Aborted,
    Failed,
}

impl ReadingEnd {
    pub(crate) fn of<T, E>(result: &Result<T, E>) -> Self {
        match result {
            Ok(_) => Self::Complete,
            Err(_) => Self::Failed,
        }
    }
}

pub(crate) type Reading = Pin<Box<dyn Future<Output = ReadingEnd> + Send + 'static>>;

/// Await every send inside the reading, never before the body exists. With one slot, a send parks
/// until the body took the frame before.
pub(crate) fn driven_channel() -> (SseSender, SseReceiver) {
    mpsc::channel(1)
}

pub(crate) struct DrivenBody {
    reading: Option<Reading>,
    rx: SseReceiver,
    failure: BodyFailure,
    first_frame_out: bool,
    /// Yield once after the first frame so the connection writes it before the reading resumes.
    yield_once: bool,
    relay_slot: Option<placement::RelaySlot>,
}

impl DrivenBody {
    pub(crate) fn new(reading: Reading, rx: SseReceiver) -> Self {
        let relay_slot = placement::relay_slot();
        let reading = match relay_slot.clone() {
            Some(slot) => Box::pin(placement::in_relay_slot(slot, reading)),
            None => reading,
        };
        Self {
            reading: Some(reading),
            rx,
            failure: BodyFailure::default(),
            first_frame_out: false,
            yield_once: false,
            relay_slot,
        }
    }

    pub(crate) fn failure(&self) -> &BodyFailure {
        &self.failure
    }

    fn hand_out(
        &mut self,
        frame: Result<Bytes, std::io::Error>,
    ) -> Poll<Option<Result<Bytes, std::io::Error>>> {
        if !self.first_frame_out {
            self.first_frame_out = true;
            self.yield_once = true;
        }
        Poll::Ready(Some(frame))
    }
}

impl Stream for DrivenBody {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.yield_once {
            this.yield_once = false;
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        loop {
            // Hand out queued frames before polling the reading for more.
            match this.rx.try_recv() {
                Ok(frame) => return this.hand_out(frame),
                Err(TryRecvError::Disconnected) => return Poll::Ready(None),
                Err(TryRecvError::Empty) => {}
            }
            let Some(mut reading) = this.reading.take() else {
                return this.rx.poll_recv(cx);
            };
            // Keep the slot empty while polling. An unwind drops the reading, its engine
            // stream, guards and sender, leaving nothing for `Drop` to spawn.
            match reading.as_mut().poll(cx) {
                Poll::Ready(end) => {
                    if end == ReadingEnd::Failed {
                        this.failure.tell();
                    } else if end == ReadingEnd::Aborted {
                        this.failure.tell_aborted();
                    }
                }
                // Only the body's first frame gets a yield; to flush a later frame before resuming,
                // yield twice.
                Poll::Pending => {
                    this.reading = Some(reading);
                    return match this.rx.try_recv() {
                        Ok(frame) => this.hand_out(frame),
                        Err(TryRecvError::Disconnected) => Poll::Ready(None),
                        Err(TryRecvError::Empty) => Poll::Pending,
                    };
                }
            }
        }
    }
}

impl Drop for DrivenBody {
    fn drop(&mut self) {
        let Some(reading) = self.reading.take() else {
            return;
        };
        // Spawn rather than drop the reading, so it still settles usage and records metrics.
        self.rx.close();
        if self.relay_slot.as_ref().is_some_and(|s| s.is_requeued()) {
            return;
        }
        if let Ok(runtime) = tokio::runtime::Handle::try_current() {
            runtime.spawn(reading);
        }
    }
}

pub(crate) fn build_sse_response_driven<G>(reading: Reading, rx: SseReceiver, guards: G) -> Response
where
    G: Send + Unpin + 'static,
{
    build_sse_response_driven_with(reading, rx, guards, build_sse_response_from_stream)
}

pub(crate) fn build_sse_response_driven_with<G, F>(
    reading: Reading,
    rx: SseReceiver,
    guards: G,
    respond: F,
) -> Response
where
    G: Send + Unpin + 'static,
    F: FnOnce(GuardedStream<DrivenBody, G>) -> Response,
{
    let body = DrivenBody::new(reading, rx);
    let failure = body.failure().clone();
    let mut response = respond(GuardedStream::new(body, guards));
    failure.carry(&mut response);
    response
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/common/responses/driven/tests.rs"]
mod tests;
