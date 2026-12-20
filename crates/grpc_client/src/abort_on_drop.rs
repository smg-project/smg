//! Dropping a generate stream early may leave the engine scheduling work.
//! [`AbortOnDropStream`] uses the engine's [`AbortOnDropClient`] to request an explicit abort.
//! Cleanup drains the stream alongside the abort so the worker can close it without a reset.

use std::{
    future::Future,
    marker::PhantomData,
    pin::Pin,
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll},
    time::Duration,
};

use tokio::time::Sleep;
use tonic::{Response, Streaming};
use tracing::{debug, warn};

use crate::request_deadline::RequestDeadline;

/// Version 1 puts only ranked candidates in vLLM output rows, even short ones.
pub const RANKED_LOGPROBS_HEADER: &str = "smg-vllm-ranked-logprobs";

/// Maximum wait for the first stream item before attempting an abort, even without a response.
pub const DEFERRED_ABORT_MAX_WAIT: Duration = Duration::from_secs(30);

/// A worker that accepts the abort normally ends the stream by its next scheduling step.
/// Bound the drain so a stuck worker cannot hold the local stream open indefinitely.
const RELEASE_DRAIN_MAX_WAIT: Duration = Duration::from_secs(30);

/// Clients in this crate whose `abort_request` takes a reason can use
/// `impl_abort_for_drop_with_reason`. The trtllm client implements the hook directly.
pub trait AbortOnDropClient: Clone + Send + Sync + 'static {
    /// The detached cleanup task awaits this future. Engines may attach a reason
    /// or omit it when the wire format lacks one.
    fn abort_for_drop(
        self,
        request_id: String,
    ) -> Pin<Box<dyn Future<Output = Result<(), tonic::Status>> + Send>>;
}

/// Requests an abort on drop unless [`Self::mark_completed`] suppressed it or a deadline
/// already claimed it. Keep all state in one allocation so passing the stream through
/// request contexts and engine enums moves just one pointer.
pub struct AbortOnDropStream<T: Send + 'static, C: AbortOnDropClient> {
    state: Box<StreamState<T, C>>,
}

struct StreamState<T: Send + 'static, C: AbortOnDropClient> {
    inner: Option<Streaming<T>>,
    request_id: String,
    client: C,
    /// True for both successful completion and a claimed abort.
    aborted: AtomicBool,
    defer_abort_until_first_item: bool,
    deferred_abort_bound: Duration,
    saw_item: bool,
    ranked_output_logprobs: bool,
    release_drain_bound: Duration,
    deadline: Option<(RequestDeadline, Pin<Box<Sleep>>)>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: Send + 'static, C: AbortOnDropClient> AbortOnDropStream<T, C> {
    /// Starts without a deadline or abort deferral.
    pub fn new(response: impl Into<Response<Streaming<T>>>, request_id: String, client: C) -> Self {
        debug!("Created AbortOnDropStream for request {}", request_id);
        let response = response.into();
        let ranked_output_logprobs = response
            .metadata()
            .get(RANKED_LOGPROBS_HEADER)
            .is_some_and(|version| version == "1");
        Self {
            state: Box::new(StreamState {
                inner: Some(response.into_inner()),
                request_id,
                client,
                aborted: AtomicBool::new(false),
                defer_abort_until_first_item: false,
                deferred_abort_bound: DEFERRED_ABORT_MAX_WAIT,
                saw_item: false,
                ranked_output_logprobs,
                release_drain_bound: RELEASE_DRAIN_MAX_WAIT,
                deadline: None,
                _marker: PhantomData,
            }),
        }
    }

    /// Whether the servicer explicitly marks its candidate rows as rank-only.
    pub fn has_ranked_output_logprobs(&self) -> bool {
        self.state.ranked_output_logprobs
    }

    /// Until [`Self::mark_completed`], a poll at or past the deadline takes precedence over
    /// even a ready worker message. The reader gets [`RequestDeadline::status`] once, then
    /// end of stream. Cleanup follows the same deferral and drain rules as a drop.
    #[must_use]
    pub fn with_deadline(mut self, deadline: RequestDeadline) -> Self {
        self.set_deadline(deadline);
        self
    }

    /// Apply [`Self::with_deadline`] in place so wrappers can keep their existing boxes.
    pub fn set_deadline(&mut self, deadline: RequestDeadline) {
        self.state.deadline = Some((deadline, Box::pin(tokio::time::sleep_until(deadline.at()))));
    }

    /// Limit the drain that runs alongside the abort to `bound` (default 30 s).
    /// Dropping a still-open stream after the wait resets it.
    #[must_use]
    pub fn with_release_drain_bound(mut self, bound: Duration) -> Self {
        self.state.release_drain_bound = bound;
        self
    }

    /// By default, drop requests an immediate abort. With deferral, dropping before
    /// the first item delays the abort until data, an error, stream end or timeout.
    /// The background wait defaults to [`DEFERRED_ABORT_MAX_WAIT`].
    /// [`Self::mark_completed`] suppresses the abort in either mode.
    ///
    /// An early abort can interrupt a prefill peer writing KV state to a decode worker.
    /// The first generated item confirms the handoff finished.
    #[must_use]
    pub fn defer_abort_until_first_item(mut self) -> Self {
        self.state.defer_abort_until_first_item = true;
        self
    }

    /// Like [`Self::defer_abort_until_first_item`], with the wait limited to the smaller of
    /// `bound` and [`DEFERRED_ABORT_MAX_WAIT`]. This bounds the wait before aborting,
    /// leaving a live reader's stream deadline unchanged.
    ///
    /// For non-streaming generation, the first item is the whole answer. To avoid holding
    /// the worker until then or the cap, the gateway uses the pair's decode bound as a
    /// handoff estimate when available. It accepts a shorter protection window for that
    /// case and keeps the full cap when it can wait for a first token.
    #[must_use]
    pub fn defer_abort_within(mut self, bound: Duration) -> Self {
        self.state.defer_abort_until_first_item = true;
        self.state.deferred_abort_bound = bound.min(DEFERRED_ABORT_MAX_WAIT);
        self
    }

    /// Call after successful completion to suppress the abort and ignore any later deadline.
    pub fn mark_completed(&self) {
        // Pair with the acquire in `release` so it sees completion before starting cleanup.
        self.state.aborted.store(true, Ordering::Release);
        debug!("Request {} marked as completed", self.state.request_id);
    }
}

impl<T: Send + 'static, C: AbortOnDropClient> Drop for AbortOnDropStream<T, C> {
    fn drop(&mut self) {
        self.state.release();
    }
}

impl<T: Send + 'static, C: AbortOnDropClient> StreamState<T, C> {
    /// Drop and deadline expiry share one cleanup task. Only the first release can claim it,
    /// and a prior `mark_completed` prevents either from doing so.
    fn release(&mut self) {
        if self
            .aborted
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let request_id = self.request_id.clone();
        let client = self.client.clone();
        let defer = self.defer_abort_until_first_item && !self.saw_item;
        let defer_bound = self.deferred_abort_bound;
        let release_bound = self.release_drain_bound;
        // Dropping an open stream here would reset it before the worker could finish.
        let stream = self.inner.take();

        #[expect(
            clippy::disallowed_methods,
            reason = "fire-and-forget abort on Drop is intentional"
        )]
        tokio::spawn(async move {
            let mut stream = stream;
            if defer {
                if let Some(stream) = stream.as_mut() {
                    debug!(
                        "Stream dropped before first item for request {}, draining before abort",
                        request_id
                    );
                    let first_item = tokio::time::timeout(defer_bound, async {
                        let _ = stream.message().await;
                    })
                    .await;
                    if first_item.is_err() {
                        if defer_bound < DEFERRED_ABORT_MAX_WAIT {
                            // Reaching a caller's shorter bound is expected after a disconnect.
                            debug!(
                                "Deferred abort for request {} reached its bound ({:?}) before the first item",
                                request_id, defer_bound
                            );
                        } else {
                            warn!(
                                "Deferred abort for request {} timed out waiting for the first item",
                                request_id
                            );
                        }
                    }
                }
            }
            futures::future::join(
                abort_with_deadline(client, request_id.clone()),
                release_by_draining(stream, release_bound, &request_id),
            )
            .await;
        });
    }
}

/// Read until end, error or timeout. Drop resets only a still-open stream.
/// h2 remembers up to 50 local resets for one second. A later frame on a forgotten
/// stream triggers an internal reset. Exceeding 1024 internal resets sends GOAWAY
/// (`ENHANCE_YOUR_CALM`, `too_many_internal_resets`) and fails all in-flight calls
/// on the connection.
async fn release_by_draining<T>(stream: Option<Streaming<T>>, bound: Duration, request_id: &str) {
    let Some(mut stream) = stream else {
        return;
    };
    let ended = tokio::time::timeout(bound, async {
        while let Ok(Some(_)) = stream.message().await {}
    })
    .await;
    if ended.is_err() {
        debug!(
            "Dropped stream for request {} still open after {:?}; releasing it with a reset",
            request_id, bound
        );
    }
}

/// A worker can answer pings while its abort handler hangs. Callers cannot cancel
/// detached aborts, so [`crate::ABORT_RPC_DEADLINE`] keeps them from accumulating
/// indefinitely when many clients disconnect.
async fn abort_with_deadline<C: AbortOnDropClient>(client: C, request_id: String) {
    abort_within(crate::ABORT_RPC_DEADLINE, client, request_id).await;
}

async fn abort_within<C: AbortOnDropClient>(deadline: Duration, client: C, request_id: String) {
    debug!(
        "Stream dropped without completion for request {}, sending abort",
        request_id
    );
    match tokio::time::timeout(deadline, client.abort_for_drop(request_id.clone())).await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => warn!(
            "Failed to send abort on drop for request {}: {}",
            request_id, e
        ),
        Err(_elapsed) => warn!(
            "Abort-on-drop RPC for request {} timed out after {:?}; giving up",
            request_id, deadline
        ),
    }
}

impl<T: Send + 'static, C: AbortOnDropClient> futures::Stream for AbortOnDropStream<T, C> {
    type Item = Result<T, tonic::Status>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // The box and `Streaming<T>` are `Unpin` for any `T`, so no pin projection is needed.
        let this = &mut *self.state;
        // Deadline expiry took the stream on the poll that returned its status.
        if this.inner.is_none() {
            return Poll::Ready(None);
        }
        // The timer goes first so a due deadline beats a ready message, and wakes us if no
        // message comes.
        let completed = this.aborted.load(Ordering::Acquire);
        if let Some((deadline, sleep)) = this.deadline.as_mut().filter(|_| !completed) {
            if sleep.as_mut().poll(cx).is_ready() {
                let status = deadline.status();
                warn!(
                    request_id = %this.request_id,
                    timeout = ?deadline.timeout(),
                    "Request timed out: the worker did not finish it within the request timeout; aborting it on the worker"
                );
                this.release();
                return Poll::Ready(Some(Err(status)));
            }
        }
        let Some(inner) = this.inner.as_mut() else {
            return Poll::Ready(None);
        };
        let polled = Pin::new(inner).poll_next(cx);
        if matches!(polled, Poll::Ready(Some(_))) {
            this.saw_item = true;
        }
        polled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Engine integration tests exercise drop and polling against a real gRPC server.
    #[test]
    fn trait_is_implementable_by_simple_client() {
        #[derive(Clone)]
        struct DummyClient;

        impl AbortOnDropClient for DummyClient {
            fn abort_for_drop(
                self,
                _request_id: String,
            ) -> Pin<Box<dyn Future<Output = Result<(), tonic::Status>> + Send>> {
                Box::pin(async { Ok(()) })
            }
        }

        // The function pointer in `PhantomData` adds no `Send` or `Sync` requirement on `T`.
        fn assert_send_sync<X: Send + Sync>() {}
        assert_send_sync::<AbortOnDropStream<(), DummyClient>>();

        assert_eq!(
            size_of::<AbortOnDropStream<(), DummyClient>>(),
            size_of::<usize>()
        );
    }

    /// Only the timeout can finish this call. An unbounded await would hang the test.
    #[tokio::test]
    async fn abort_within_gives_up_on_a_hung_backend() {
        #[derive(Clone)]
        struct HangingClient;

        impl AbortOnDropClient for HangingClient {
            fn abort_for_drop(
                self,
                _request_id: String,
            ) -> Pin<Box<dyn Future<Output = Result<(), tonic::Status>> + Send>> {
                Box::pin(async {
                    std::future::pending::<()>().await;
                    Ok(())
                })
            }
        }

        abort_within(
            Duration::from_millis(10),
            HangingClient,
            "req-1".to_string(),
        )
        .await;
    }
}
