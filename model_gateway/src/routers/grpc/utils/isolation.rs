use std::{any::Any, fmt, future::Future, panic::AssertUnwindSafe, sync::OnceLock};

use futures::FutureExt;
use tokio::task::JoinError;
use tracing::{debug, error, Span};

use crate::routers::grpc::regular::symphony::telemetry;

pub(crate) const READER_PANICKED_CODE: &str = "reader_panicked";

pub(crate) const TEST_TRAP_VAR: &str = "SMG_TEST_READER_PANIC_ON";

/// Its `Display` is the text a client reads, without the panic's message, which is a DEBUG line's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Panicked {
    message: String,
    table: Option<&'static str>,
}

impl Panicked {
    fn from_payload(payload: &(dyn Any + Send)) -> Self {
        Self {
            message: panic_message(payload),
            table: None,
        }
    }

    pub(crate) fn read_by(mut self, table: Option<&'static str>) -> Self {
        self.table = table;
        self
    }

    #[cfg(test)]
    pub(crate) fn message(&self) -> &str {
        &self.message
    }

    /// The current span must be the request's. Call once per request, where the request's answer is
    /// decided.
    pub(crate) fn record(&self, request_id: &str, model: &str) {
        if let Some(table) = self.table {
            telemetry::record_panicked(table);
        }
        telemetry::mark_panicked(&Span::current(), self.table);
        error!(
            request_id,
            model,
            table = self.table.unwrap_or("none"),
            "The response's reader panicked; the request ends with an error"
        );
        debug!(request_id, panic.message = %self.message, "Reader panic text");
    }
}

impl fmt::Display for Panicked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the gateway's reader of the response panicked")
    }
}

/// Not an `async fn`: that keeps its argument in its future's prefix after the argument has moved,
/// so the future would hold the reading's state twice.
pub(crate) fn isolated<F: Future>(work: F) -> impl Future<Output = Result<F::Output, Panicked>> {
    AssertUnwindSafe(work)
        .catch_unwind()
        .map(|caught| caught.map_err(|payload| Panicked::from_payload(payload.as_ref())))
}

pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// For a log line above DEBUG: `failed` names a panic's message, which may quote model output or a
/// request.
pub(crate) fn unfinished(failed: &JoinError) -> &'static str {
    if failed.is_panic() {
        "the task panicked"
    } else {
        "the task was cancelled"
    }
}

pub(crate) fn test_trap() -> Option<&'static str> {
    static TRAP: OnceLock<Option<Box<str>>> = OnceLock::new();
    #[cfg(test)]
    if let Some(armed) = ARMED.get() {
        return Some(armed);
    }
    TRAP.get_or_init(|| {
        std::env::var(TEST_TRAP_VAR)
            .ok()
            .filter(|marker| !marker.is_empty())
            .map(String::into_boxed_str)
    })
    .as_deref()
}

/// The tests share this marker, so no other test's output may carry it.
#[cfg(test)]
static ARMED: OnceLock<&'static str> = OnceLock::new();

#[cfg(test)]
pub(crate) fn arm_test_trap(marker: &'static str) -> &'static str {
    ARMED.get_or_init(|| marker)
}

#[cold]
#[inline(never)]
#[expect(
    clippy::panic,
    reason = "the test trap exists to panic: it drives the request's isolation in tests"
)]
pub(crate) fn spring_test_trap(marker: &str) -> ! {
    panic!("the test trap sprang: the response carried `{marker}`");
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/isolation/tests.rs"]
mod tests;
