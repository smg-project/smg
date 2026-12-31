//! Dropping a generate stream early may leave the engine scheduling work, so cleanup sends an abort
//! and drains the stream so the worker can close it without a reset.

use std::{
    any::Any,
    future::Future,
    marker::PhantomData,
    pin::Pin,
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll},
    time::Duration,
};

use tokio::{runtime::Handle, time::Sleep};
use tonic::{Response, Streaming};
use tracing::{debug, warn};

use crate::request_deadline::RequestDeadline;

/// Version 1 puts only ranked candidates in vLLM output rows, even short ones.
pub const RANKED_LOGPROBS_HEADER: &str = "smg-vllm-ranked-logprobs";

/// The longest a deferred abort waits for the stream's first item before it aborts anyway.
pub const DEFERRED_ABORT_MAX_WAIT: Duration = Duration::from_secs(30);

const RELEASE_DRAIN_MAX_WAIT: Duration = Duration::from_secs(30);

/// A client that aborts a request by id, which a dropped [`AbortOnDropStream`] calls to cancel its
/// request.
pub trait AbortOnDropClient: Clone + Send + Sync + 'static {
    /// Abort `request_id` on the worker; a dropped stream's detached cleanup task awaits it.
    fn abort_for_drop(
        self,
        request_id: String,
    ) -> Pin<Box<dyn Future<Output = Result<(), tonic::Status>> + Send>>;
}

/// Keep all state in one allocation so moving the stream through request contexts and engine enums
/// moves just one pointer.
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
    held: Option<Box<dyn Any + Send + Sync>>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: Send + 'static, C: AbortOnDropClient> AbortOnDropStream<T, C> {
    /// Wrap `response` so that dropping it before completion aborts `request_id` through `client`;
    /// it starts without a deadline or abort deferral.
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
                held: None,
                _marker: PhantomData,
            }),
        }
    }

    /// Keep `value` alive until the stream ends and any detached abort-cleanup task finishes.
    /// Calling `hold` more than once retains every previously held value alongside the new one.
    pub fn hold(&mut self, value: Box<dyn Any + Send + Sync>) {
        self.state.held = Some(match self.state.held.take() {
            None => value,
            Some(prev) => Box::new((prev, value)),
        });
    }

    /// Whether the servicer explicitly marks its candidate rows as rank-only.
    pub fn has_ranked_output_logprobs(&self) -> bool {
        self.state.ranked_output_logprobs
    }

    /// Until [`Self::mark_completed`], a poll at or past the deadline takes precedence over even a
    /// ready worker message.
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
    #[must_use]
    pub fn with_release_drain_bound(mut self, bound: Duration) -> Self {
        self.state.release_drain_bound = bound;
        self
    }

    /// An early abort can interrupt a prefill peer writing KV state to a decode worker; the first
    /// generated item confirms the handoff finished.
    #[must_use]
    pub fn defer_abort_until_first_item(mut self) -> Self {
        self.state.defer_abort_until_first_item = true;
        self
    }

    /// Like [`Self::defer_abort_until_first_item`], with the wait limited to the smaller of `bound`
    /// and [`DEFERRED_ABORT_MAX_WAIT`].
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
    fn release(&mut self) {
        if self
            .aborted
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let stream = self.inner.take();
        let Ok(handle) = Handle::try_current() else {
            warn!(
                request_id = %self.request_id,
                "AbortOnDropStream released without a Tokio runtime; skipping detached abort"
            );
            return;
        };

        let request_id = self.request_id.clone();
        let client = self.client.clone();
        let defer = self.defer_abort_until_first_item && !self.saw_item;
        let defer_bound = self.deferred_abort_bound;
        let release_bound = self.release_drain_bound;
        let held = self.held.take();

        // Hand the open stream to the drain task so dropping here does not reset it early.
        handle.spawn(async move {
            let _held = held;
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

/// Drop resets a still-open stream. h2 remembers up to 50 local resets for one second, a later
/// frame on a forgotten one is an internal reset, and over 1024 of those send GOAWAY
/// (`ENHANCE_YOUR_CALM`), failing all in-flight calls on the connection.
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

/// A worker can answer pings while its abort handler hangs, so [`crate::ABORT_RPC_DEADLINE`] keeps
/// detached aborts from accumulating.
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
        let this = &mut *self.state;
        if this.inner.is_none() {
            return Poll::Ready(None);
        }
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

        fn assert_send_sync<X: Send + Sync>() {}
        assert_send_sync::<AbortOnDropStream<(), DummyClient>>();

        assert_eq!(
            size_of::<AbortOnDropStream<(), DummyClient>>(),
            size_of::<usize>()
        );
    }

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

    #[tokio::test]
    async fn hold_drops_on_completed_drop_and_survives_until_abort_cleanup_finishes() {
        use std::sync::Arc;

        use tokio::sync::Notify;

        #[derive(Clone)]
        struct GatedClient {
            entered: Arc<Notify>,
            release: Arc<Notify>,
        }

        impl AbortOnDropClient for GatedClient {
            fn abort_for_drop(
                self,
                _request_id: String,
            ) -> Pin<Box<dyn Future<Output = Result<(), tonic::Status>> + Send>> {
                Box::pin(async move {
                    self.entered.notify_one();
                    self.release.notified().await;
                    Ok(())
                })
            }
        }

        struct DropSignal(Arc<AtomicBool>, Arc<Notify>);
        impl Drop for DropSignal {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
                self.1.notify_one();
            }
        }

        let make = |client: GatedClient| AbortOnDropStream::<(), GatedClient> {
            state: Box::new(StreamState {
                inner: None,
                request_id: "req-hold".to_string(),
                client,
                aborted: AtomicBool::new(false),
                defer_abort_until_first_item: false,
                deferred_abort_bound: DEFERRED_ABORT_MAX_WAIT,
                saw_item: false,
                ranked_output_logprobs: false,
                release_drain_bound: RELEASE_DRAIN_MAX_WAIT,
                deadline: None,
                held: None,
                _marker: PhantomData,
            }),
        };

        // Completed drop releases held immediately.
        let (dropped, notify) = (Arc::new(AtomicBool::new(false)), Arc::new(Notify::new()));
        let mut s = make(GatedClient {
            entered: Arc::new(Notify::new()),
            release: Arc::new(Notify::new()),
        });
        s.hold(Box::new(DropSignal(
            Arc::clone(&dropped),
            Arc::clone(&notify),
        )));
        s.mark_completed();
        assert!(!dropped.load(Ordering::SeqCst));
        drop(s);
        assert!(
            dropped.load(Ordering::SeqCst),
            "completed stream must release held value on drop"
        );

        // Early drop keeps multiple held values alive until detached abort cleanup completes.
        let (entered, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        let (d1, n1) = (Arc::new(AtomicBool::new(false)), Arc::new(Notify::new()));
        let (d2, n2) = (Arc::new(AtomicBool::new(false)), Arc::new(Notify::new()));
        let mut s = make(GatedClient {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
        });
        s.hold(Box::new(DropSignal(Arc::clone(&d1), Arc::clone(&n1))));
        s.hold(Box::new(DropSignal(Arc::clone(&d2), Arc::clone(&n2))));
        assert!(
            !d1.load(Ordering::SeqCst) && !d2.load(Ordering::SeqCst),
            "second hold must not drop first held value"
        );
        drop(s);
        tokio::time::timeout(Duration::from_secs(5), entered.notified())
            .await
            .expect("abort task started");
        assert!(
            !d1.load(Ordering::SeqCst) && !d2.load(Ordering::SeqCst),
            "all held values must survive while detached abort cleanup is running"
        );
        release.notify_one();
        tokio::time::timeout(Duration::from_secs(5), async {
            n1.notified().await;
            n2.notified().await;
        })
        .await
        .expect("all held values dropped after abort finished");
        assert!(d1.load(Ordering::SeqCst) && d2.load(Ordering::SeqCst));
    }
}
