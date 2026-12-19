//! The HTTP metrics layer takes the outermost timestamp. Access log latency and in-flight age
//! share that read and fall back to separate reads outside the scope. Tenant acceptance and the
//! request-body deadline need their own timestamps because admission can involve a permit wait.
//!
//! Use [`RequestStarted::sync_scope`] for the inner service's `call` and [`RequestStarted::scope`]
//! for its future. A task-local avoids boxing an extension per request and doubling the edge's
//! extension table on its eighth entry.

use std::{
    cell::Cell,
    future::Future,
    time::{Duration, Instant},
};

use tokio::task::futures::TaskLocalFuture;

tokio::task_local! {
    /// The body reader updates the upload wait within the scope.
    static STARTED: Cell<RequestStarted>;
}

/// Edge entry time and accumulated client upload wait.
#[derive(Clone, Copy, Debug)]
pub struct RequestStarted {
    at: Instant,
    /// Nanoseconds save eight bytes over `Duration` in the stamp swapped on every poll.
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

    /// Make this stamp available to [`Self::current`] during `f`.
    pub fn sync_scope<R>(self, f: impl FnOnce() -> R) -> R {
        STARTED.sync_scope(Cell::new(self), f)
    }

    /// Make this stamp available to [`Self::current`] on each poll.
    pub fn scope<F: Future>(self, future: F) -> TaskLocalFuture<Cell<RequestStarted>, F> {
        STARTED.scope(Cell::new(self), future)
    }

    /// Returns `None` outside the request scope.
    pub fn current() -> Option<Instant> {
        STARTED.try_with(|started| started.get().at).ok()
    }

    /// Use [`Self::scope`] with this copy in a separate task to carry the upload wait too.
    pub(crate) fn carried() -> Option<Self> {
        STARTED.try_with(Cell::get).ok()
    }

    /// Add client wait when a body read ends. The body timeout layer, the WASM request hook ahead
    /// of it and multipart uploads (stall limits only) share this measure. A body ready in full
    /// needs no clock read or update for upload wait. Calls outside a scope have no effect.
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

    /// Pass dispatch wait measured from entry. A body that never waited leaves it unchanged.
    pub(crate) fn less_upload_wait(self, wait: Duration) -> Duration {
        match self.upload_wait_nanos {
            0 => wait,
            nanos => wait.saturating_sub(Duration::from_nanos(nanos)),
        }
    }

    /// For tests that run a pipeline without a body reader.
    #[cfg(test)]
    pub(crate) fn with_upload_wait(self, waited: Duration) -> Self {
        Self {
            upload_wait_nanos: u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX),
            ..self
        }
    }
}

/// Use the same runtime clock as acceptance, live in production and pausable in tests.
pub fn clock_now() -> Instant {
    tokio::time::Instant::now().into_std()
}

#[cfg(test)]
#[path = "../../tests/unit/middleware/request_start/tests.rs"]
mod tests;
