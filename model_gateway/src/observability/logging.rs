//! Each sink uses a bounded lossy queue so runtime threads never wait for sink I/O or batching.
//! Even stdout needs a dedicated writer. Synchronous writes to redirected stdout can stall
//! a runtime thread and its connections for hundreds of milliseconds under file writeback
//! pressure.

mod lossy;

use std::{
    ffi::OsStr,
    io::{self, IsTerminal, Write},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    time::{Duration, Instant},
};

use tracing::{warn, Level};
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_log::{AsLog, LogTracer};
use tracing_subscriber::{
    filter::{LevelFilter, Targets},
    layer::SubscriberExt,
    registry::LookupSpan,
    util::SubscriberInitExt,
    EnvFilter, Layer, Registry,
};

use self::lossy::{DroppedLines, LossyWriter, WriterGuard};
use super::{
    log_format::{JsonLine, SpanFields, TextFields, TextLine, UtcSeconds},
    otel_trace::get_otel_layer_at,
};
use crate::{config::TraceConfig, observability::metrics::Metrics};

/// Add new workspace crates here, replacing hyphens with underscores to match tracing targets.
const WORKSPACE_CRATES: &[&str] = &[
    "data_connector",
    "engine_zmq_adapter",
    "engine_zmq_client",
    "kv_index",
    "llm_multimodal",
    "llm_tokenizer",
    "openai_protocol",
    "reasoning_parser",
    "smg",
    "smg_auth",
    "smg_grpc_client",
    "smg_mcp",
    "smg_mesh",
    "smg_service_discovery",
    "smg_wasm",
    "smg_worker",
    "tool_parser",
    "wfaas",
];

/// The probe logs unreadable client audio at ERROR. The rejecting stage already logs the cause.
const AUDIO_PROBE_OFF: &str = ",symphonia_core::formats::probe=off";

#[derive(Debug, Clone)]
pub struct LoggingConfig {
    pub level: Level,
    pub json_format: bool,
    pub log_dir: Option<String>,
    /// Console ANSI color defaults to [`color_for_stdout`]. The file sink never uses color.
    pub colorize: bool,
    pub log_file_name: String,
    pub log_targets: Option<Vec<String>>,
}

impl Default for LoggingConfig {
    #[inline]
    fn default() -> Self {
        Self {
            level: Level::INFO,
            json_format: false,
            log_dir: None,
            colorize: color_for_stdout(),
            log_file_name: "smg".to_string(),
            log_targets: None, // None = use workspace crate filter
        }
    }
}

/// Default to color on terminals only. A nonempty `NO_COLOR` disables it.
/// A nonempty `FORCE_COLOR` or `CLICOLOR_FORCE` other than `0` overrides both rules,
/// even for redirected stdout.
pub fn color_for_stdout() -> bool {
    color_for(
        io::stdout().is_terminal(),
        set(std::env::var_os("NO_COLOR").as_deref()),
        truthy(std::env::var_os("FORCE_COLOR").as_deref())
            || truthy(std::env::var_os("CLICOLOR_FORCE").as_deref()),
    )
}

fn color_for(terminal: bool, refused: bool, forced: bool) -> bool {
    forced || (terminal && !refused)
}

fn set(value: Option<&OsStr>) -> bool {
    value.is_some_and(|value| !value.is_empty())
}

fn truthy(value: Option<&OsStr>) -> bool {
    value.is_some_and(|value| !value.is_empty() && value != "0")
}

/// Dropping this guard leaves logging active. Routers in one process (including Python
/// bindings) share a subscriber, so `SINKS` must outlive the first router.
/// Call [`close_logging`] at process exit.
pub struct LogGuard(());

struct Sink {
    name: &'static str,
    counter: DroppedLines,
    /// The count at the last report, for the delta.
    reported: usize,
    ended: Arc<Ended>,
    _guard: WriterGuard,
}

/// Dropping [`Batched`] signals that the writer has finished its final flush attempt
/// and will write no more.
#[derive(Default)]
struct Ended {
    ended: Mutex<bool>,
    changed: Condvar,
}

impl Ended {
    fn set(&self) {
        *self
            .ended
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = true;
        self.changed.notify_all();
    }

    fn wait_until(&self, deadline: Instant) -> bool {
        let mut ended = self
            .ended
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while !*ended {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            ended = self
                .changed
                .wait_timeout(ended, left)
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0;
        }
        *ended
    }
}

struct Sinks {
    sinks: Vec<Sink>,
    reporter_started: bool,
}

static SINKS: Mutex<Sinks> = Mutex::new(Sinks {
    sinks: Vec::new(),
    reporter_started: false,
});

/// Set by [`close_logging`]; the reporter thread ends at its next tick.
static CLOSED: AtomicBool = AtomicBool::new(false);

const DROPPED_LINES_REPORT_SECS: u64 = 30;

/// Batching adds up to one window of delay. Exiting without [`close_logging`] risks losing
/// the buffered batch as well as queued lines.
const BATCH_WINDOW: Duration = Duration::from_millis(5);

/// Write at this byte threshold without closing the window, so a backlog needs no extra wait.
const BATCH_BYTES: usize = 64 * 1024;

/// Allow throttled or unscheduled writers extra time after the guards' bounded waits.
const CLOSE_WAIT: Duration = Duration::from_secs(5);

/// Bound the exit delay if stderr shares a stalled pipe with stdout.
const STDERR_WAIT: Duration = Duration::from_millis(100);

/// The first line after a flush opens a [`BATCH_WINDOW`] so producers can queue more lines
/// without waking the writer per line. Keep whole lines in arrival order. Write the batch when
/// it reaches [`BATCH_BYTES`] or the queue drains. Shutdown attempts a final flush.
struct Batched<W> {
    sink: W,
    buf: Vec<u8>,
    window: Duration,
    cap: usize,
    open: bool,
    ended: Arc<Ended>,
}

impl<W: Write> Batched<W> {
    fn new(sink: W) -> Self {
        Self::with(sink, BATCH_WINDOW, BATCH_BYTES)
    }

    fn with(sink: W, window: Duration, cap: usize) -> Self {
        Self {
            sink,
            buf: Vec::with_capacity(cap),
            window,
            cap,
            open: false,
            ended: Arc::default(),
        }
    }

    /// Discard even a failed batch to avoid writing lines twice.
    fn write_batch(&mut self) -> io::Result<()> {
        if self.buf.is_empty() {
            return Ok(());
        }
        let written = self.sink.write_all(&self.buf);
        self.buf.clear();
        if self.buf.capacity() > 2 * self.cap {
            self.buf.shrink_to(self.cap);
        }
        written
    }
}

impl<W> Drop for Batched<W> {
    fn drop(&mut self) {
        self.ended.set();
    }
}

impl<W: Write> Write for Batched<W> {
    fn write(&mut self, line: &[u8]) -> io::Result<usize> {
        if !self.open {
            self.open = true;
            if !self.window.is_zero() {
                std::thread::sleep(self.window);
            }
        }
        self.buf.extend_from_slice(line);
        if self.buf.len() >= self.cap {
            self.write_batch()?;
        }
        Ok(line.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.open = false;
        // An error ending the shutdown round skips the guard handshake and can cost a full
        // second. Discard the batch error but return the sink's own flush result.
        let _ = self.write_batch();
        self.sink.flush()
    }
}

fn install<W: Write + Send + 'static>(sink: W, name: &'static str) -> LossyWriter {
    let (writer, sink) = start_sink(Batched::new(sink), name);
    let mut sinks = SINKS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    sinks.sinks.push(sink);
    if !sinks.reporter_started {
        sinks.reporter_started = std::thread::Builder::new()
            .name("smg-log-dropped".to_string())
            .spawn(|| {
                let tick = Duration::from_millis(100);
                let ticks_per_report = DROPPED_LINES_REPORT_SECS * 10;
                loop {
                    for _ in 0..ticks_per_report {
                        if CLOSED.load(Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(tick);
                    }
                    report_dropped_lines();
                }
            })
            .is_ok();
    }
    writer
}

/// Lines each writer's queue has dropped since the process started, by sink.
pub fn dropped_lines() -> Vec<(&'static str, usize)> {
    SINKS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .sinks
        .iter()
        .map(|sink| (sink.name, sink.counter.dropped_lines()))
        .collect()
}

/// `smg_log_dropped_lines` tracks each sink's total. Warn only on drops since the last report.
fn report_dropped_lines() -> Vec<(&'static str, usize, usize)> {
    let mut sinks = SINKS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut reports = Vec::with_capacity(sinks.sinks.len());
    for sink in &mut sinks.sinks {
        let total = sink.counter.dropped_lines();
        let since_last = total.saturating_sub(sink.reported);
        sink.reported = total;
        reports.push((sink.name, total, since_last));
    }
    drop(sinks);
    for &(name, total, since_last) in &reports {
        Metrics::set_log_dropped_lines(name, total);
        if since_last > 0 {
            warn!(
                sink = name,
                dropped_total = total,
                dropped_since_last_report = since_last,
                "log lines dropped: the writer queue was full"
            );
        }
    }
    reports
}

/// Call once at the end of `main` to drain queues, flush batches and stop the writers.
/// Do not log through them afterwards. Writers that miss the deadline may lose their last lines.
pub fn close_logging() {
    CLOSED.store(true, Ordering::Relaxed);
    let sinks = std::mem::take(
        &mut SINKS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .sinks,
    );
    if !close_sinks(sinks) {
        // Only stderr remains. Report off-thread and tolerate write failures during exit.
        let (written, wait) = mpsc::channel();
        // If the OS refuses the thread, `Builder::spawn` drops `written`, ending the wait
        // without panicking or printing the warning.
        let _ = std::thread::Builder::new()
            .name("smg-log-close".to_string())
            .spawn(move || {
                let _ = writeln!(
                    io::stderr(),
                    "[logging] a log writer was still writing {CLOSE_WAIT:?} after the close; \
                     its last lines may be lost"
                );
                let _ = written.send(());
            });
        let _ = wait.recv_timeout(STDERR_WAIT);
    }
}

/// A detached writer can outlast its guard's wait. After dropping all guards, give the
/// writers one shared [`CLOSE_WAIT`] deadline. Return whether all signaled [`Ended`] in time.
fn close_sinks(sinks: Vec<Sink>) -> bool {
    let ended: Vec<Arc<Ended>> = sinks.iter().map(|sink| Arc::clone(&sink.ended)).collect();
    drop(sinks);
    let deadline = Instant::now() + CLOSE_WAIT;
    ended.iter().all(|ended| ended.wait_until(deadline))
}

fn start_sink<W: Write + Send + 'static>(
    batched: Batched<W>,
    name: &'static str,
) -> (LossyWriter, Sink) {
    let ended = Arc::clone(&batched.ended);
    let (writer, guard) = non_blocking(batched, name);
    let sink = Sink {
        name,
        counter: writer.error_counter(),
        reported: 0,
        ended,
        _guard: guard,
    };
    (writer, sink)
}

#[inline]
fn non_blocking<W: Write + Send + 'static>(
    sink: W,
    thread_name: &str,
) -> (LossyWriter, WriterGuard) {
    lossy::lossy(sink, thread_name)
}

#[inline]
const fn level_to_str(level: Level) -> &'static str {
    match level {
        Level::TRACE => "trace",
        Level::DEBUG => "debug",
        Level::INFO => "info",
        Level::WARN => "warn",
        Level::ERROR => "error",
    }
}

#[inline]
fn build_filter_string(targets: &[String], level_filter: &str) -> String {
    let capacity = targets.iter().map(String::len).sum::<usize>()
        + targets.len() * (1 + level_filter.len())
        + targets.len().saturating_sub(1);
    let mut filter_string = String::with_capacity(capacity);

    for (i, target) in targets.iter().enumerate() {
        if i > 0 {
            filter_string.push(',');
        }
        filter_string.push_str(target);
        filter_string.push('=');
        filter_string.push_str(level_filter);
    }

    filter_string
}

/// Use the configured level for workspace crates and WARN elsewhere, except [`AUDIO_PROBE_OFF`].
#[inline]
fn build_workspace_filter(level_filter: &str) -> String {
    let capacity = 5
        + AUDIO_PROBE_OFF.len()
        + WORKSPACE_CRATES
            .iter()
            .map(|c| c.len() + 1 + level_filter.len() + 1) // "crate=level,"
            .sum::<usize>();
    let mut filter = String::with_capacity(capacity);
    filter.push_str("warn");
    filter.push_str(AUDIO_PROBE_OFF);
    for crate_name in WORKSPACE_CRATES {
        filter.push(',');
        filter.push_str(crate_name);
        filter.push('=');
        filter.push_str(level_filter);
    }
    filter
}

type FilterLayer = Box<dyn Layer<Registry> + Send + Sync + 'static>;

/// Callers must validate with `EnvFilter` first. Use `Targets` only where the parsers agree.
/// Strip empty items as `EnvFilter` does. `Targets` treats them as match-all TRACE.
/// Fall back for span or field syntax (literal targets in `Targets`) and empty levels
/// (`target=` means TRACE in `EnvFilter` and ERROR in `Targets`).
fn targets_for(directives: &str) -> Option<Targets> {
    let items: Vec<&str> = directives
        .split(',')
        .filter(|item| !item.is_empty())
        .collect();
    if items.is_empty()
        || items
            .iter()
            .any(|item| item.contains(['[', '{']) || item.ends_with('='))
    {
        return None;
    }
    items.join(",").parse::<Targets>().ok()
}

/// Prefer the static filter from [`targets_for`] when equivalent. Even without span directives,
/// `EnvFilter` takes a read lock on every span entry and exit. An enabled request span is
/// entered for each polled response-body frame. Rejected directives return `None`.
fn build_filter_layer(directives: &str) -> Option<FilterLayer> {
    let env_filter = EnvFilter::try_new(directives).ok()?;
    if let Some(targets) = targets_for(directives) {
        return Some(Box::new(targets));
    }
    Some(Box::new(env_filter))
}

pub fn init_logging(config: LoggingConfig, otel_layer_config: Option<TraceConfig>) -> LogGuard {
    let level_filter = level_to_str(config.level);

    // A valid, nonblank RUST_LOG overrides the configured level and targets.
    let directives = std::env::var(EnvFilter::DEFAULT_ENV)
        .ok()
        .filter(|directives| {
            !directives.trim().is_empty() && EnvFilter::try_new(directives).is_ok()
        })
        .unwrap_or_else(|| match &config.log_targets {
            Some(targets) if !targets.is_empty() => build_filter_string(targets, level_filter),
            _ => {
                // Keep sibling crates visible without enabling verbose dependency logs.
                build_workspace_filter(level_filter)
            }
        });
    let filter_layer =
        build_filter_layer(&directives).unwrap_or_else(|| Box::new(EnvFilter::new(&directives)));

    // Bare `LogTracer::init` enables TRACE. Apply the hint so dependencies can skip
    // building records the dispatcher would discard, including per-encode tokenizer logs.
    let log_level = filter_layer.max_level_hint().unwrap_or(LevelFilter::TRACE);
    let _ = LogTracer::builder()
        .with_max_level(log_level.as_log())
        .init();

    let mut layers = Vec::with_capacity(3);

    let stdout_writer = install(io::stdout(), "smg-log-stdout");

    let stdout_layer = tracing_subscriber::fmt::layer()
        .with_ansi(config.colorize)
        .with_file(true)
        .with_line_number(true)
        .with_timer(UtcSeconds)
        .with_writer(stdout_writer);

    let stdout_layer = if config.json_format {
        stdout_layer
            .fmt_fields(SpanFields)
            .event_format(JsonLine::new())
            .boxed()
    } else {
        stdout_layer
            .fmt_fields(TextFields)
            .event_format(TextLine::new())
            .boxed()
    };

    layers.push(stdout_layer);

    // Before binding, CLI and bindings check the `RouterConfig` log directory for writability,
    // using the nearest existing ancestor if missing. `ServerConfig` alone can bypass this.
    // Keep console logging and report directory creation or file open failures on stderr.
    if let Some(log_dir) = &config.log_dir {
        let log_dir = PathBuf::from(log_dir);

        let file_appender = std::fs::create_dir_all(&log_dir)
            .map_err(|e| format!("Failed to create log directory {}: {e}", log_dir.display()))
            .and_then(|()| {
                RollingFileAppender::builder()
                    .rotation(Rotation::DAILY)
                    .filename_prefix(&config.log_file_name)
                    .build(&log_dir)
                    .map_err(|e| {
                        format!("Failed to open the log file in {}: {e}", log_dir.display())
                    })
            });

        match file_appender {
            Ok(file_appender) => {
                let file_writer = install(file_appender, "smg-log-file");

                let file_layer = tracing_subscriber::fmt::layer()
                    .with_ansi(false)
                    .with_file(true)
                    .with_line_number(true)
                    .with_timer(UtcSeconds)
                    .with_writer(file_writer);

                let file_layer = if config.json_format {
                    file_layer
                        .fmt_fields(SpanFields)
                        .event_format(JsonLine::new())
                        .boxed()
                } else {
                    file_layer
                        .fmt_fields(TextFields)
                        .event_format(TextLine::new())
                        .boxed()
                };

                layers.push(file_layer);
            }
            Err(message) => {
                #[expect(
                    clippy::print_stderr,
                    reason = "the logger is not up yet; stderr is its only channel"
                )]
                {
                    eprintln!("{message}");
                }
            }
        }
    }

    let otel_layer: Option<FilterLayer> = otel_layer_config
        .filter(|otel_layer_config| otel_layer_config.enable_trace)
        .and_then(|_| match get_otel_layer_at(log_level) {
            Ok(otel_layer) => Some(otel_layer),
            Err(e) => {
                #[expect(
                    clippy::print_stderr,
                    reason = "the logger may not be up yet; stderr is the fallback"
                )]
                {
                    eprintln!("Failed to initialize OpenTelemetry: {e}");
                }
                None
            }
        });

    let _ = match otel_layer {
        // Filter log layers separately so WARN and ERROR log levels still allow trace spans.
        Some(otel_layer) => tracing_subscriber::registry()
            .with(otel_layer)
            .with(filtered_by(layers, &directives))
            .try_init(),
        None => tracing_subscriber::registry()
            .with(filter_layer)
            .with(layers)
            .try_init(),
    };

    LogGuard(())
}

/// Keep the group's filter consistent with [`init_logging`], including the lenient
/// `EnvFilter` fallback for rejected directives.
fn filtered_by<S>(
    layers: Vec<Box<dyn Layer<S> + Send + Sync + 'static>>,
    directives: &str,
) -> Box<dyn Layer<S> + Send + Sync + 'static>
where
    S: tracing::Subscriber + for<'a> LookupSpan<'a> + Send + Sync + 'static,
{
    match EnvFilter::try_new(directives)
        .ok()
        .and_then(|_| targets_for(directives))
    {
        Some(targets) => Box::new(layers.with_filter(targets)),
        None => Box::new(layers.with_filter(EnvFilter::new(directives))),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/observability/logging/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "../../tests/unit/observability/logging/writer_tests.rs"]
mod writer_tests;

#[cfg(test)]
#[path = "../../tests/unit/observability/logging/filter_tests.rs"]
mod filter_tests;

#[cfg(test)]
#[path = "../../tests/unit/observability/logging/color_tests.rs"]
mod color_tests;
