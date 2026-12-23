use std::{
    io,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    task::{Context, Poll},
    time::Duration,
};

use bytes::Bytes;
use futures_util::Stream;
use tokio::{sync::Notify, time::Instant};

const NOT_WAITING: u64 = u64::MAX;
/// Skip latency sampling only when cumulative client wait reaches both 5 ms and 20% of elapsed
/// time, keeping worst-case wait inflation (1.25x) below the 1.35x tie band without dropping fast
/// multi-chunk uploads under scheduling load.
const MIN_MATERIAL_CLIENT_WAIT_US: u64 = 5_000;
const MATERIAL_WAIT_SHARE_DIVISOR: u64 = 5;

/// Worker backpressure leaves the body unpolled and must not count as a client stall.
pub(crate) struct StreamProgress {
    started: Instant,
    /// Wait start in microseconds since `started`, or `NOT_WAITING` when no wait is active.
    waiting_since_us: AtomicU64,
    wait_started: Notify,
    client_wait_us: AtomicU64,
    body_complete: AtomicBool,
    limit_exceeded: AtomicBool,
    inbound_error: AtomicBool,
}

impl StreamProgress {
    pub(crate) fn new() -> Self {
        Self {
            started: Instant::now(),
            waiting_since_us: AtomicU64::new(NOT_WAITING),
            wait_started: Notify::new(),
            client_wait_us: AtomicU64::new(0),
            body_complete: AtomicBool::new(false),
            limit_exceeded: AtomicBool::new(false),
            inbound_error: AtomicBool::new(false),
        }
    }

    fn elapsed_micros(&self) -> u64 {
        u64::try_from(self.started.elapsed().as_micros())
            .unwrap_or(NOT_WAITING - 1)
            .min(NOT_WAITING - 1)
    }

    fn client_pending(&self) {
        if self.waiting_since_us.load(Ordering::Relaxed) != NOT_WAITING {
            return;
        }
        let elapsed = self.elapsed_micros();
        self.waiting_since_us.store(elapsed, Ordering::Relaxed);
        self.wait_started.notify_one();
    }

    fn client_progress(&self) {
        let since = self.waiting_since_us.swap(NOT_WAITING, Ordering::Relaxed);
        if since != NOT_WAITING {
            let waited = self.elapsed_micros().saturating_sub(since);
            self.client_wait_us.fetch_add(waited, Ordering::Relaxed);
        }
    }

    fn over_limit(&self) {
        self.limit_exceeded.store(true, Ordering::Relaxed);
    }

    fn inbound_failed(&self) {
        self.inbound_error.store(true, Ordering::Relaxed);
    }

    fn body_completed(&self) {
        self.client_progress();
        self.body_complete.store(true, Ordering::Relaxed);
    }

    pub(crate) fn limit_exceeded(&self) -> bool {
        self.limit_exceeded.load(Ordering::Relaxed)
    }

    /// Treat non-limit inbound stream errors as client aborts, never as worker failures.
    pub(crate) fn inbound_error(&self) -> bool {
        self.inbound_error.load(Ordering::Relaxed)
    }

    pub(crate) fn client_wait(&self) -> Duration {
        let mut total = self.client_wait_us.load(Ordering::Relaxed);
        let since = self.waiting_since_us.load(Ordering::Relaxed);
        if since != NOT_WAITING {
            total = total.saturating_add(self.elapsed_micros().saturating_sub(since));
        }
        Duration::from_micros(total)
    }

    pub(crate) fn upload_wait_material(&self) -> bool {
        let waited = u64::try_from(self.client_wait().as_micros()).unwrap_or(u64::MAX);
        let elapsed = self.elapsed_micros();
        waited >= MIN_MATERIAL_CLIENT_WAIT_US
            && waited.saturating_mul(MATERIAL_WAIT_SHARE_DIVISOR) >= elapsed
    }

    pub(crate) async fn stalled(&self, idle: Option<Duration>) {
        let Some(idle) = idle else {
            return std::future::pending().await;
        };
        loop {
            if self.body_complete.load(Ordering::Relaxed) {
                std::future::pending::<()>().await;
            }
            let seen = self.waiting_since_us.load(Ordering::Relaxed);
            if seen == NOT_WAITING {
                // `notify_one` saves a permit if a wait starts between the load and this await.
                self.wait_started.notified().await;
                continue;
            }
            match Duration::from_micros(seen)
                .checked_add(idle)
                .and_then(|window| self.started.checked_add(window))
            {
                None => std::future::pending::<()>().await,
                Some(deadline) => tokio::time::sleep_until(deadline).await,
            }
            if self.body_complete.load(Ordering::Relaxed) {
                continue;
            }
            if self.waiting_since_us.load(Ordering::Relaxed) == seen {
                return;
            }
        }
    }
}

/// The dispatcher maps a failed send with the limit flag set to 413.
pub(crate) struct CappedBodyStream<S> {
    inner: S,
    progress: Arc<StreamProgress>,
    limit: usize,
    forwarded: usize,
    done: bool,
}

impl<S> CappedBodyStream<S> {
    pub(crate) fn new(inner: S, limit: usize, progress: Arc<StreamProgress>) -> Self {
        Self {
            inner,
            progress,
            limit,
            forwarded: 0,
            done: false,
        }
    }
}

impl<S, E> Stream for CappedBodyStream<S>
where
    S: Stream<Item = Result<Bytes, E>> + Unpin,
    E: std::error::Error + Send + Sync + 'static,
{
    type Item = Result<Bytes, io::Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.done {
            return Poll::Ready(None);
        }
        match Pin::new(&mut this.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                this.progress.client_progress();
                this.forwarded = this.forwarded.saturating_add(chunk.len());
                if this.forwarded > this.limit {
                    this.done = true;
                    this.progress.over_limit();
                    return Poll::Ready(Some(Err(io::Error::other(
                        "request body exceeded the payload limit",
                    ))));
                }
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(e))) => {
                this.done = true;
                this.progress.client_progress();
                if is_length_limit_error(&e) {
                    this.progress.over_limit();
                } else {
                    this.progress.inbound_failed();
                }
                Poll::Ready(Some(Err(io::Error::other(e))))
            }
            Poll::Ready(None) => {
                this.done = true;
                this.progress.client_progress();
                this.progress.body_completed();
                Poll::Ready(None)
            }
            Poll::Pending => {
                this.progress.client_pending();
                Poll::Pending
            }
        }
    }
}

fn is_length_limit_error(err: &(dyn std::error::Error + 'static)) -> bool {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(err);
    while let Some(err) = current {
        if err.is::<http_body_util::LengthLimitError>() {
            return true;
        }
        current = err.source();
    }
    false
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/request_stream/tests.rs"]
mod tests;
