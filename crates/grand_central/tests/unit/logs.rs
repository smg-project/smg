//! A test's own log lines, kept by a subscriber of this thread alone.

use std::thread;

use tracing::{
    subscriber::{self, DefaultGuard, NoSubscriber},
    Dispatch, Subscriber,
};

use crate::document::operator::test_support::Logged;

#[must_use = "the subscriber is this thread's default only while the value lives"]
pub(crate) struct ThreadSubscriber {
    _default: DefaultGuard,
    _beside: Dispatch,
}

/// Makes `subscriber` this thread's default until the value drops. A second
/// dispatcher stays registered beside it: with one alone, tracing takes a
/// callsite's interest from the first thread to reach it, which may be a
/// parallel test's with no subscriber.
pub(crate) fn subscribe(subscriber: impl Subscriber + Send + Sync + 'static) -> ThreadSubscriber {
    let beside = Dispatch::new(NoSubscriber::default());
    ThreadSubscriber {
        _default: subscriber::set_default(subscriber),
        _beside: beside,
    }
}

/// The lines this thread logs at info and above, without colour, while the value lives.
pub(crate) struct CapturedLogs {
    written: Logged,
    _subscribed: ThreadSubscriber,
}

impl CapturedLogs {
    pub(crate) fn start() -> Self {
        let written = Logged::default();
        let writer = written.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(move || writer.clone())
            .finish();
        Self {
            written,
            _subscribed: subscribe(subscriber),
        }
    }

    pub(crate) fn text(&self) -> String {
        String::from_utf8(self.written.0.lock().clone()).expect("the lines are text")
    }
}

#[test]
fn a_line_is_kept_though_another_thread_with_no_subscriber_met_it_first() {
    const LINE: &str = "a line another thread met first";
    fn say() {
        tracing::info!("{LINE}");
    }
    let logs = CapturedLogs::start();
    thread::spawn(say).join().expect("the other thread ends");
    say();
    assert_eq!(logs.text().matches(LINE).count(), 1);
}
