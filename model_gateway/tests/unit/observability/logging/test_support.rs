use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, Mutex,
};

use tracing::{subscriber::DefaultGuard, Dispatch, Level};
use tracing_subscriber::{
    filter::Targets, layer::SubscriberExt, registry::LookupSpan, Layer, Registry,
};

use crate::observability::log_format::{JsonLine, SpanFields};

/// With one live dispatcher, `tracing` caches interest in a new callsite using only the registering
/// thread's default, so a thread with no subscriber can disable the callsite everywhere; a second
/// dispatcher keeps all live ones in every cache rebuild.
#[must_use = "dropping the value uninstalls the subscriber"]
pub(crate) struct TestSubscriber {
    dispatch: Dispatch,
    _guard: DefaultGuard,
    _second: Dispatch,
}

impl TestSubscriber {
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

    pub(crate) fn on_thread_start(&self) -> impl Fn() + Send + Sync + 'static {
        let dispatch = self.dispatch.clone();
        move || std::mem::forget(tracing::dispatcher::set_default(&dispatch))
    }
}

pub(crate) fn test_subscriber<L>(layer: L) -> TestSubscriber
where
    L: Layer<Registry> + Send + Sync + 'static,
{
    TestSubscriber::install(Registry::default().with(layer))
}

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

/// The lines of `smg::generation`, one JSON object each, that this thread writes until the drop.
#[must_use = "dropping the value uninstalls the subscriber"]
pub(crate) struct GenerationLines {
    capture: Capture,
    _subscriber: TestSubscriber,
}

pub(crate) fn generation_lines() -> GenerationLines {
    let capture = Capture::default();
    let layer = tracing_subscriber::fmt::layer()
        .with_writer(capture.clone())
        .fmt_fields(SpanFields)
        .event_format(JsonLine::new())
        .with_filter(Targets::new().with_target("smg::generation", Level::DEBUG));
    GenerationLines {
        capture,
        _subscriber: test_subscriber(layer),
    }
}

impl GenerationLines {
    pub(crate) fn read(&self) -> Vec<serde_json::Value> {
        let text = self.capture.text();
        let lines = text.lines().map(serde_json::from_str);
        lines.map(|line| line.expect("a JSON line")).collect()
    }
}

/// Captures every crate's lines, where `traced_test` only buffers targets starting with this
/// crate's name; only on this thread and threads started with [`EveryLine::on_thread_start`].
#[must_use = "dropping the value uninstalls the subscriber"]
pub(crate) struct EveryLine {
    capture: Capture,
    subscriber: TestSubscriber,
}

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
    pub(crate) fn on_thread_start(&self) -> impl Fn() + Send + Sync + 'static {
        self.subscriber.on_thread_start()
    }

    pub(crate) fn contain(&self, text: &str) -> bool {
        self.capture.text().lines().any(|line| line.contains(text))
    }

    /// A line quotes `text`, and every line that does is at DEBUG or below.
    pub(crate) fn assert_only_debug_quotes(&self, text: &str) {
        self.assert(|lines| {
            let quoting: Vec<_> = lines.iter().filter(|line| line.contains(text)).collect();
            if !quoting.is_empty()
                && quoting.iter().all(|line| {
                    let level = line.split_whitespace().nth(1);
                    matches!(level, Some("DEBUG" | "TRACE"))
                })
            {
                Ok(())
            } else {
                Err(format!("the lines that quote {text:?}: {quoting:?}"))
            }
        });
    }

    pub(crate) fn assert(&self, judge: impl Fn(&[&str]) -> Result<(), String>) {
        let text = self.capture.text();
        let lines: Vec<&str> = text.lines().collect();
        if let Err(why) = judge(&lines) {
            panic!("the judge of the lines: {why}");
        }
    }
}

impl Drop for EveryLine {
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

/// Runs the judge outside the lock of the shared log: `logs_assert` filters every line the whole
/// test process wrote while holding that lock.
pub(crate) fn traced_lines_assert(judge: impl Fn(&[&str]) -> Result<(), String>) {
    let scope = tracing::Span::current().with_subscriber(|(id, traced)| {
        let spans = traced.downcast_ref::<Registry>()?;
        Some(spans.span(id)?.scope().from_root().next()?.name())
    });
    let scope = scope.flatten().expect("a traced test's span");
    let log = tracing_test::internal::global_buf().lock();
    let log = log.expect("the traced tests' log").clone();
    let log = String::from_utf8(log).expect("utf-8 lines");
    let scoped = format!(" {scope}:");
    let lines: Vec<&str> = log.lines().filter(|line| line.contains(&scoped)).collect();
    if let Err(why) = judge(&lines) {
        panic!("the judge of the lines: {why}");
    }
}

#[tracing_test::traced_test]
#[test]
#[should_panic(expected = "the judge of the lines: its own test's one line")]
fn traced_lines_assert_fails_the_test_whose_judge_refuses_its_own_lines() {
    tracing::warn!("a line of this test");
    traced_lines_assert(|lines: &[&str]| match lines {
        [line] if line.contains("WARN") && line.contains("a line of this test") => {
            Err("its own test's one line".to_owned())
        }
        _ => Ok(()),
    });
}

#[tracing_test::traced_test]
#[test]
fn traced_lines_assert_under_a_child_span_reads_the_lines_of_its_test() {
    tracing::warn!("a line of this test");
    tracing::info_span!("child").in_scope(|| {
        tracing::warn!("a line under the child");
        traced_lines_assert(|lines: &[&str]| match lines {
            [own, under] if own.contains("of this test") && under.contains("under the child") => {
                Ok(())
            }
            _ => Err(format!("the lines read: {lines:?}")),
        });
    });
}

#[test]
fn every_line_holds_a_trace_line_of_another_crates_target() {
    let logs = every_line();
    tracing::trace!(target: "another_crate::module", "a line of another crate");
    logs.assert(|lines: &[&str]| match lines {
        [line] if line.contains("TRACE another_crate::module: a line of another crate") => Ok(()),
        _ => Err(format!("the lines read: {lines:?}")),
    });
}

/// Unit tests must use [`TestSubscriber`] for threads, futures and runtime threads.
/// Only `#[traced_test]` sets the process-wide default.
#[test]
fn every_unit_test_installs_its_subscriber_through_test_subscriber() {
    use std::{
        fs,
        path::{Path, PathBuf},
    };

    /// Bare `with_default(` also matches a resolver constructor.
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
