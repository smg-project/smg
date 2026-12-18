//! Isolates a request's reading of a model's response from the task it runs in.
//!
//! The parsers that read a model's output (Symphony's reader, the tool and reasoning parsers, the
//! folds that turn their events into a message or a frame) run over bytes the gateway does not
//! control. [`isolated`] catches a panic in one request's reading at that request's boundary, so
//! the panic is that request's failure ([`Panicked`]), not the task's:
//! - a stream ends with the error event under [`READER_PANICKED_CODE`], then `[DONE]`;
//! - a whole response is a 500 under the same code;
//! - the output is counted under the table that read it
//!   (`smg_symphony_outputs_total{outcome="panicked"}`);
//! - one ERROR line names the request, the model, the table and the panic's message
//!   ([`Panicked::record`]).
//!
//! Other requests and the engine streams keep going, and the panic hook still prints its line.
//!
//! The message in the line is sanitized, best effort: a slice panic quotes the bytes it indexed,
//! which are model output and may carry the user's data. Every span between backticks is elided
//! and the message is cut to [`MESSAGE_SHOWN`] bytes. The sanitizer knows the shapes the standard
//! library's panics have. A client, on the HTTP error body and the SSE error event alike, reads
//! only that the gateway's reader of the response panicked, under the code; the hook's line on
//! stderr keeps the full text.
//!
//! Cost in the common case: one landing pad per request (a whole response) or per poll of the
//! stream's task, no allocation. The test trap ([`test_trap`]) is one branch per reader step,
//! with the marker read once per process.

use std::{any::Any, fmt, future::Future, panic::AssertUnwindSafe, sync::OnceLock};

use futures::FutureExt;
use tracing::{error, Span};

use crate::routers::grpc::regular::symphony::telemetry;

/// The client-visible code of a request whose reading panicked, on the HTTP error body and the
/// SSE error event alike.
pub(crate) const READER_PANICKED_CODE: &str = "reader_panicked";

/// The most bytes of a panic's message the log line carries.
const MESSAGE_SHOWN: usize = 256;

/// The environment variable that arms the test trap: the text in a response that makes the reader
/// panic, for end-to-end tests that drive a panic through a running gateway. Read once per process.
pub(crate) const TEST_TRAP_VAR: &str = "SMG_TEST_READER_PANIC_ON";

/// A request whose reading panicked, caught at the request's boundary. Its `Display` is the text a
/// client reads: the failure, without the panic's message, which is the log line's
/// ([`Panicked::record`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Panicked {
    /// The panic's message, sanitized ([`sanitized`]).
    message: String,
    /// The `table` label of the Symphony table that was reading the response, if one was.
    table: Option<&'static str>,
}

impl Panicked {
    /// The panic's payload as the request's failure, with no table.
    fn from_payload(payload: &(dyn Any + Send)) -> Self {
        Self {
            message: sanitized(&panic_message(payload)),
            table: None,
        }
    }

    /// The same failure with the label of the Symphony table that read the response, if any; the
    /// outcome is counted under it.
    pub(crate) fn read_by(mut self, table: Option<&'static str>) -> Self {
        self.table = table;
        self
    }

    /// The panic's message, sanitized.
    #[cfg(test)]
    pub(crate) fn message(&self) -> &str {
        &self.message
    }

    /// Records the failure: one increment under the table's `panicked` outcome if a table read
    /// the response, the outcome and table on the current span, which must be the request's (the
    /// whole response's handler, or the stream's failure sent under it), and one ERROR line with
    /// the request id, the model, the table and the message. Call once per request, where the
    /// request's answer is decided.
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

/// Runs `work`, one request's reading, with a panic in it caught as the request's failure: `Ok`
/// with the output, `Err` with the panic. A poll that panics ends the work, and its state is
/// dropped as the unwind passes it.
///
/// Not an `async fn`: that keeps its argument in the prefix of its future after the argument has
/// moved into the combinator, so the future would hold the reading's state twice
/// (`the_guard_holds_the_readings_future_once`).
pub(crate) fn isolated<F: Future>(work: F) -> impl Future<Output = Result<F::Output, Panicked>> {
    AssertUnwindSafe(work)
        .catch_unwind()
        .map(|caught| caught.map_err(|payload| Panicked::from_payload(payload.as_ref())))
}

/// The text of a panic's payload: the `&str` or `String` it carries, else "unknown panic".
pub(crate) fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic".to_string()
    }
}

/// `message` with every span between backticks elided (a slice panic quotes model output), an
/// opening backtick that never closes cutting the rest, and the whole cut to [`MESSAGE_SHOWN`]
/// bytes on a character boundary.
fn sanitized(message: &str) -> String {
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

/// The text the test trap springs on, if this process has one armed ([`TEST_TRAP_VAR`], or
/// `arm_test_trap` in tests): a reader whose step carries it panics. `None` otherwise.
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

/// The marker the tests armed the trap with, once per test process; the tests share it, so it
/// must be a marker no other test's output carries.
#[cfg(test)]
static ARMED: OnceLock<&'static str> = OnceLock::new();

/// Arms the test trap with `marker` for the rest of the test process; an earlier marker stays.
#[cfg(test)]
pub(crate) fn arm_test_trap(marker: &'static str) -> &'static str {
    ARMED.get_or_init(|| marker)
}

/// The test trap springing: a reader's step carried the marker. Cold; the one panic on the
/// request path that exists to panic.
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
