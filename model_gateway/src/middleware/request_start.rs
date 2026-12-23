//! Tenant acceptance and the request-body deadline need their own timestamps, not this edge entry
//! stamp, because admission can involve a permit wait.

use std::{
    cell::Cell,
    future::Future,
    time::{Duration, Instant},
};

use tokio::task::futures::TaskLocalFuture;

tokio::task_local! {
    static STARTED: Cell<RequestStarted>;
}

/// The time a request entered the gateway, with the time it has since spent waiting on the
/// client's upload.
#[derive(Clone, Copy, Debug)]
pub struct RequestStarted {
    at: Instant,
    upload_wait_nanos: u64,
}

impl RequestStarted {
    pub fn now() -> Self {
        Self::at(clock_now())
    }

    pub fn at(at: Instant) -> Self {
        Self {
            at,
            upload_wait_nanos: 0,
        }
    }

    pub fn instant(self) -> Instant {
        self.at
    }

    /// Makes this stamp the one [`Self::current`] returns while `f` runs.
    pub fn sync_scope<R>(self, f: impl FnOnce() -> R) -> R {
        STARTED.sync_scope(Cell::new(self), f)
    }

    /// Makes this stamp the one [`Self::current`] returns while `future` is polled.
    pub fn scope<F: Future>(self, future: F) -> TaskLocalFuture<Cell<RequestStarted>, F> {
        STARTED.scope(Cell::new(self), future)
    }

    /// Returns `None` outside the request scope.
    pub fn current() -> Option<Instant> {
        STARTED.try_with(|started| started.get().at).ok()
    }

    pub(crate) fn carried() -> Option<Self> {
        STARTED.try_with(Cell::get).ok()
    }

    /// Add client wait when a body read ends; calls outside a scope have no effect.
    pub(crate) fn upload_waited(waited: Duration) {
        let nanos = u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX);
        STARTED
            .try_with(|started| {
                let stamp = started.get();
                started.set(Self {
                    upload_wait_nanos: stamp.upload_wait_nanos.saturating_add(nanos),
                    ..stamp
                });
            })
            .unwrap_or_default();
    }

    pub(crate) fn less_upload_wait(self, wait: Duration) -> Duration {
        match self.upload_wait_nanos {
            0 => wait,
            nanos => wait.saturating_sub(Duration::from_nanos(nanos)),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_upload_wait(self, waited: Duration) -> Self {
        Self {
            upload_wait_nanos: u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX),
            ..self
        }
    }
}

/// Returns the time on Tokio's clock, which tests can pause.
pub fn clock_now() -> Instant {
    #[cfg(any(test, feature = "test-util"))]
    {
        // `tokio::time::Instant::now()` panics only once Tokio's context thread-local is destroyed.
        if tokio::runtime::Handle::try_current().is_ok() {
            return tokio::time::Instant::now().into_std();
        }
        Instant::now()
    }
    #[cfg(not(any(test, feature = "test-util")))]
    {
        tokio::time::Instant::now().into_std()
    }
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/request_start/tests.rs"]
mod tests;
