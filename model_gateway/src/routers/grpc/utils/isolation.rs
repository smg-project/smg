use std::{any::Any, fmt, future::Future, panic::AssertUnwindSafe, sync::OnceLock};

use futures::FutureExt;
use tracing::{error, Span};

use crate::routers::grpc::regular::symphony::telemetry;

pub(crate) const READER_PANICKED_CODE: &str = "reader_panicked";

const MESSAGE_SHOWN: usize = 256;

pub(crate) const TEST_TRAP_VAR: &str = "SMG_TEST_READER_PANIC_ON";

/// Its `Display` is the text a client reads, without the panic's message, which is the log line's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Panicked {
    message: String,
    table: Option<&'static str>,
}

impl Panicked {
    fn from_payload(payload: &(dyn Any + Send)) -> Self {
        Self {
            message: sanitized(&panic_message(payload)),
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
            panic.message = %self.message,
            "The response's reader panicked; the request ends with an error"
        );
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

/// A slice panic quotes between backticks the bytes it indexed: model output, maybe user data.
pub(crate) fn sanitized(message: &str) -> String {
    let mut out = String::with_capacity(message.len().min(MESSAGE_SHOWN));
    let mut rest = message;
    while let Some(open) = rest.find('`') {
        out.push_str(&rest[..open]);
        out.push_str("`...`");
        match rest[open + 1..].find('`') {
            Some(close) => rest = &rest[open + 1 + close + 1..],
            None => rest = "",
        }
    }
    out.push_str(rest);
    if out.len() > MESSAGE_SHOWN {
        let mut end = MESSAGE_SHOWN;
        while !out.is_char_boundary(end) {
            end -= 1;
        }
        out.truncate(end);
        out.push_str("...");
    }
    out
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
    // Quoted in backticks like a slice panic's bytes, so `sanitized` elides it.
    panic!("the test trap sprang: the response carried `{marker}`");
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/isolation/tests.rs"]
mod tests;
