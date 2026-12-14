use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use tracing::{subscriber::DefaultGuard, Dispatch, Level};
use tracing_subscriber::{layer::SubscriberExt, Layer, Registry};

/// A test's subscriber: this thread's default until the value drops,
/// seeing every line the thread writes meanwhile.
///
/// `tracing` caches per callsite whether any subscriber wants it, and
/// while it knows of a single live dispatcher it rebuilds the entry of a
/// callsite registered for the first time from the registering thread's
/// default alone. A test running beside this one with no subscriber of
/// its own, writing a line at such a callsite first, then caches it as
/// never enabled: the macro skips the line on every thread, this one
/// included, before any subscriber is asked, until the next dispatcher
/// registers. The second dispatcher held here keeps every rebuild over
/// all live dispatchers, the test's among them.
#[must_use = "dropping the value uninstalls the subscriber"]
pub(crate) struct TestSubscriber {
    dispatch: Dispatch,
    _guard: DefaultGuard,
    _second: Dispatch,
}

impl TestSubscriber {
    /// `subscriber` as this thread's subscriber until the value drops.
    pub(crate) fn install<S>(subscriber: S) -> Self
    where
        S: tracing::Subscriber + Send + Sync + 'static,
    {
        let second = Dispatch::new(Registry::default());
        let dispatch = Dispatch::new(subscriber);
        let guard = tracing::dispatcher::set_default(&dispatch);
        Self {
            dispatch,
            _guard: guard,
            _second: second,
        }
    }

    /// Makes this subscriber the default of the thread that calls it, for
    /// that thread's life: a runtime's `on_thread_start`.
    pub(crate) fn on_thread_start(&self) -> impl Fn() + Send + Sync + 'static {
        let dispatch = self.dispatch.clone();
        move || std::mem::forget(tracing::dispatcher::set_default(&dispatch))
    }
}

/// `layer` over a registry as this thread's subscriber until the value
/// drops.
pub(crate) fn test_subscriber<L>(layer: L) -> TestSubscriber
where
    L: Layer<Registry> + Send + Sync + 'static,
{
    TestSubscriber::install(Registry::default().with(layer))
}

/// A callsite first met on a thread with no subscriber, after this thread
/// took its own, still reaches this thread's subscriber.
#[test]
fn a_callsite_first_met_on_another_thread_reaches_this_threads_subscriber() {
    fn span_is_live() -> bool {
        !tracing::info_span!("first met on another thread").is_disabled()
    }
    let _subscriber = test_subscriber(tracing_subscriber::layer::Identity::new());
    std::thread::spawn(span_is_live)
        .join()
        .expect("the other thread");
    assert!(
        span_is_live(),
        "the callsite reads this thread's subscriber as absent"
    );
}

/// Every event of the `smg::response` target, as (level, message): the
/// lines the response-side middleware writes, as a test reads them.
#[derive(Clone, Default)]
pub(crate) struct ResponseLines(Arc<Mutex<Vec<(Level, String)>>>);

impl ResponseLines {
    pub(crate) fn lines(&self) -> Vec<(Level, String)> {
        self.0.lock().expect("lines").clone()
    }
}

impl<S: tracing::Subscriber> Layer<S> for ResponseLines {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if event.metadata().target() == "smg::response" {
            self.0.lock().expect("lines").push(line_of(event));
        }
    }
}

/// Every event at WARN or ERROR, as (level, message): the lines an
/// operator's default level shows, as a test reads them to prove which
/// of them an answer writes.
#[derive(Clone, Default)]
pub(crate) struct LinesAtWarnOrAbove(Arc<Mutex<Vec<(Level, String)>>>);

impl LinesAtWarnOrAbove {
    pub(crate) fn lines(&self) -> Vec<(Level, String)> {
        self.0.lock().expect("lines").clone()
    }
}

impl<S: tracing::Subscriber> Layer<S> for LinesAtWarnOrAbove {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if matches!(*event.metadata().level(), Level::WARN | Level::ERROR) {
            self.0.lock().expect("lines").push(line_of(event));
        }
    }
}

/// `event` as (level, message).
fn line_of(event: &tracing::Event<'_>) -> (Level, String) {
    struct Message(String);
    impl tracing::field::Visit for Message {
        fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.0 = format!("{value:?}");
            }
        }
    }
    let mut message = Message(String::new());
    event.record(&mut message);
    (*event.metadata().level(), message.0)
}

/// Counts, on this thread's subscriber, the ERROR events and the refusal
/// lines (the events carrying a `suppressed` field): what a router's tests
/// read to prove a refusal is written at WARN within the allowance, never
/// at ERROR.
pub(crate) struct RefusalLineCounter {
    pub(crate) errors: Arc<AtomicUsize>,
    pub(crate) refusal_lines: Arc<AtomicUsize>,
}

impl<S: tracing::Subscriber> Layer<S> for RefusalLineCounter {
    fn on_event(
        &self,
        event: &tracing::Event<'_>,
        _ctx: tracing_subscriber::layer::Context<'_, S>,
    ) {
        if *event.metadata().level() == Level::ERROR {
            self.errors.fetch_add(1, Ordering::Relaxed);
        }
        if event.metadata().fields().field("suppressed").is_some() {
            self.refusal_lines.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The bytes a test's log layer wrote.
#[derive(Clone, Default)]
pub(crate) struct Capture(Arc<parking_lot::Mutex<Vec<u8>>>);

impl Capture {
    pub(crate) fn text(&self) -> String {
        String::from_utf8(self.0.lock().clone()).expect("utf-8 lines")
    }
}

impl std::io::Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for Capture {
    type Writer = Capture;

    fn make_writer(&'a self) -> Capture {
        self.clone()
    }
}

/// Every line this thread writes until the value drops, of every crate and
/// at every level, in the plain line format with its fields: what a test
/// reads to prove that a line, or a secret, is NOT written. The buffer of
/// `traced_test` holds only the targets that begin with this crate's name,
/// so an absence read there says nothing of what any other crate writes.
#[must_use = "dropping the value uninstalls the subscriber"]
pub(crate) struct EveryLine {
    capture: Capture,
    subscriber: TestSubscriber,
}

/// This thread's lines from here on, of every crate and level.
pub(crate) fn every_line() -> EveryLine {
    let capture = Capture::default();
    let layer = tracing_subscriber::fmt::layer()
        .with_writer(capture.clone())
        .with_ansi(false);
    EveryLine {
        capture,
        subscriber: test_subscriber(layer),
    }
}

impl EveryLine {
    /// See [`TestSubscriber::on_thread_start`].
    pub(crate) fn on_thread_start(&self) -> impl Fn() + Send + Sync + 'static {
        self.subscriber.on_thread_start()
    }

    /// Whether a line written so far holds `text`.
    pub(crate) fn contain(&self, text: &str) -> bool {
        self.capture.text().lines().any(|line| line.contains(text))
    }

    /// `judge` over the lines written so far; its error fails the test.
    pub(crate) fn assert(&self, judge: impl Fn(&[&str]) -> Result<(), String>) {
        let text = self.capture.text();
        let lines: Vec<&str> = text.lines().collect();
        if let Err(why) = judge(&lines) {
            panic!("the judge of the lines: {why}");
        }
    }
}

impl Drop for EveryLine {
    /// A test that panics prints the lines it read, as the writer of
    /// `traced_test` prints each line it buffers; a passing test prints
    /// nothing.
    #[expect(
        clippy::print_stdout,
        reason = "the lines of a failed test are its output"
    )]
    fn drop(&mut self) {
        if std::thread::panicking() {
            print!("{}", String::from_utf8_lossy(&self.capture.0.lock()));
        }
    }
}

/// A line of another crate's target, at TRACE, is among the lines.
#[test]
fn every_line_holds_a_trace_line_of_another_crates_target() {
    let logs = every_line();
    tracing::trace!(target: "another_crate::module", "a line of another crate");
    logs.assert(|lines: &[&str]| match lines {
        [line] if line.contains("TRACE another_crate::module: a line of another crate") => Ok(()),
        _ => Err(format!("the lines read: {lines:?}")),
    });
}

/// No unit test of the crate makes a subscriber the default of a thread,
/// a future or a runtime's threads but through [`TestSubscriber`], and none
/// sets the process-wide default: only `#[traced_test]` sets that one.
#[test]
fn every_unit_test_installs_its_subscriber_through_test_subscriber() {
    use std::{
        fs,
        path::{Path, PathBuf},
    };

    /// The calls that make a subscriber a default. A bare `with_default(`
    /// is left out: it names a resolver's constructor too.
    const INSTALLS: [&str; 8] = [
        "set_default(",
        "set_global_default(",
        "subscriber::with_default",
        "dispatcher::with_default",
        ".with_subscriber(",
        ".init()",
        "fmt::init()",
        "try_init()",
    ];
    /// The installs outside tests, each with the times its file holds it:
    /// the server's logging, the `check` command's rows, and the no-op
    /// dispatcher an upstream send is polled under.
    const PRODUCTION: [(&str, &str, usize); 4] = [
        ("src/observability/logging.rs", ".init()", 1),
        ("src/observability/logging.rs", ".try_init()", 2),
        (
            "src/cli/mod.rs",
            "tracing::subscriber::set_default(rows)",
            1,
        ),
        (
            "src/routers/http/router.rs",
            "tracing::dispatcher::with_default(&tracing::Dispatch::none()",
            1,
        ),
    ];

    fn sources_under(dir: &Path, found: &mut Vec<PathBuf>) {
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                sources_under(&path, found);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                found.push(path);
            }
        }
    }

    let package = Path::new(env!("CARGO_MANIFEST_DIR"));
    let this_file = package.join("tests/unit/observability/logging/test_support.rs");
    let mut sources = Vec::new();
    sources_under(&package.join("src"), &mut sources);
    sources_under(&package.join("tests/unit"), &mut sources);
    assert!(sources.contains(&this_file), "the walk missed tests/unit");
    for (file, call, times) in PRODUCTION {
        let path = package.join(file);
        let source = fs::read_to_string(&path).unwrap_or_default();
        assert!(
            sources.contains(&path) && source.matches(call).count() == times,
            "the walk of {} files did not read `{call}` {times} times in {file}",
            sources.len()
        );
    }
    let installing: Vec<&Path> = sources
        .iter()
        .filter(|path| **path != this_file)
        .filter(|path| {
            let Ok(mut source) = fs::read_to_string(path) else {
                return true;
            };
            for (file, call, times) in PRODUCTION {
                if **path == package.join(file) {
                    source = source.replacen(call, "", times);
                }
            }
            INSTALLS.iter().any(|install| source.contains(install))
        })
        .filter_map(|path| path.strip_prefix(package).ok())
        .collect();
    assert!(
        installing.is_empty(),
        "install a test's subscriber with `TestSubscriber`, which keeps tracing's \
         per-callsite cache from hiding its lines, in {installing:?}"
    );
}
