//! Match `tracing_appender`'s lossy queue limit without reserving 128,000 slots per idle sink.
//! The unbounded std channel allocates and releases blocks of 31 slots as the queue grows and
//! drains. Writer clones share the limit and drop count. Writes never wait for the sink.
//! A full queue drops and counts the line. The sink writes whole lines and flushes on empty.

use std::{
    io::{self, Write},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc::{self, Receiver, RecvError, RecvTimeoutError, Sender, TryRecvError},
        Arc,
    },
    time::{Duration, Instant},
};

use tracing_subscriber::fmt::MakeWriter;

pub(super) const LINE_BOUND: usize = tracing_appender::non_blocking::DEFAULT_BUFFERED_LINES_LIMIT;

const SHUTDOWN_WAIT: Duration = Duration::from_secs(1);

const SLOT_WAIT: Duration = Duration::from_millis(100);

const SLOT_POLL: Duration = Duration::from_millis(1);

enum Msg {
    Line(Vec<u8>),
    Shutdown,
}

#[derive(PartialEq)]
enum State {
    Continue,
    Empty,
    Shutdown,
    Disconnected,
}

#[derive(Default)]
struct Counts {
    waiting: AtomicUsize,
    dropped: AtomicUsize,
}

#[derive(Clone)]
pub(super) struct LossyWriter {
    lines: Sender<Msg>,
    counts: Arc<Counts>,
    /// [`LINE_BOUND`], smaller in the unit cases.
    bound: usize,
}

#[derive(Clone)]
pub(super) struct DroppedLines(Arc<Counts>);

/// Match `tracing_appender`'s shutdown waits. After queuing shutdown, drop waits up to
/// `SHUTDOWN_WAIT` for the writer to drain and flush earlier lines. If the queue stays full
/// for `SLOT_WAIT`, drop prints the library diagnostic and returns without sending shutdown.
pub(super) struct WriterGuard {
    lines: Sender<Msg>,
    ended: Receiver<()>,
    counts: Arc<Counts>,
    bound: usize,
}

/// Run `sink` on `thread_name` with room for [`LINE_BOUND`] queued lines.
///
/// # Panics
///
/// Where the OS refuses the thread, as `tracing_appender`'s writer does.
pub(super) fn lossy<W: Write + Send + 'static>(
    sink: W,
    thread_name: &str,
) -> (LossyWriter, WriterGuard) {
    lossy_with_bound(sink, thread_name, LINE_BOUND)
}

pub(super) fn lossy_with_bound<W: Write + Send + 'static>(
    sink: W,
    thread_name: &str,
    bound: usize,
) -> (LossyWriter, WriterGuard) {
    let (lines, queue) = mpsc::channel();
    let (ended_tx, ended) = mpsc::channel();
    let counts = Arc::new(Counts::default());
    let thread_counts = Arc::clone(&counts);
    #[expect(
        clippy::expect_used,
        reason = "as with tracing_appender's writer, a refused writer thread stops the start"
    )]
    std::thread::Builder::new()
        .name(thread_name.to_string())
        .spawn(move || {
            let mut sink = sink;
            drain(&queue, &mut sink, &thread_counts.waiting);
            // As in `tracing_appender`, signal the guard before the final flush.
            drop(ended_tx);
            if let Err(error) = sink.flush() {
                let _ = writeln!(io::stderr(), "Failed to flush. Error: {error}");
            }
        })
        .expect("failed to spawn the log writer thread");
    let writer = LossyWriter {
        lines: lines.clone(),
        counts: Arc::clone(&counts),
        bound,
    };
    let guard = WriterGuard {
        lines,
        ended,
        counts,
        bound,
    };
    (writer, guard)
}

impl LossyWriter {
    pub(super) fn error_counter(&self) -> DroppedLines {
        DroppedLines(Arc::clone(&self.counts))
    }

    fn drop_line(&self) {
        self.counts.waiting.fetch_sub(1, Ordering::Relaxed);
        self.counts.dropped.fetch_add(1, Ordering::Relaxed);
    }
}

impl DroppedLines {
    pub(super) fn dropped_lines(&self) -> usize {
        self.0.dropped.load(Ordering::Relaxed)
    }
}

impl Write for LossyWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let full = self.counts.waiting.fetch_add(1, Ordering::Relaxed) >= self.bound;
        if full || self.lines.send(Msg::Line(buf.to_vec())).is_err() {
            self.drop_line();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.write(buf).map(|_| ())
    }
}

impl<'a> MakeWriter<'a> for LossyWriter {
    type Writer = LossyWriter;

    fn make_writer(&'a self) -> Self::Writer {
        self.clone()
    }
}

impl Drop for WriterGuard {
    #[expect(
        clippy::print_stdout,
        reason = "the line tracing_appender's guard prints where its end finds no slot"
    )]
    fn drop(&mut self) {
        let deadline = Instant::now() + SLOT_WAIT;
        while self.counts.waiting.load(Ordering::Relaxed) >= self.bound {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                println!("Failed to send shutdown signal to logging worker. Error: Shutdown");
                return;
            }
            if self.ended.recv_timeout(left.min(SLOT_POLL)) != Err(RecvTimeoutError::Timeout) {
                return;
            }
        }
        if self.lines.send(Msg::Shutdown).is_ok() {
            let _ = self.ended.recv_timeout(SHUTDOWN_WAIT);
        }
    }
}

/// A failed write or flush ends only the current round. Keep draining until shutdown
/// or disconnection.
fn drain<W: Write>(queue: &Receiver<Msg>, sink: &mut W, waiting: &AtomicUsize) {
    loop {
        match round(queue, sink, waiting) {
            Ok(State::Shutdown | State::Disconnected) => break,
            Ok(State::Continue | State::Empty) | Err(_) => {}
        }
    }
}

fn round<W: Write>(
    queue: &Receiver<Msg>,
    sink: &mut W,
    waiting: &AtomicUsize,
) -> io::Result<State> {
    let mut state = match queue.recv() {
        Ok(msg) => take(msg, sink, waiting)?,
        Err(RecvError) => State::Disconnected,
    };
    while state == State::Continue {
        state = match queue.try_recv() {
            Ok(msg) => take(msg, sink, waiting)?,
            Err(TryRecvError::Empty) => State::Empty,
            Err(TryRecvError::Disconnected) => State::Disconnected,
        };
    }
    sink.flush()?;
    Ok(state)
}

fn take<W: Write>(msg: Msg, sink: &mut W, waiting: &AtomicUsize) -> io::Result<State> {
    match msg {
        Msg::Line(line) => {
            waiting.fetch_sub(1, Ordering::Relaxed);
            sink.write_all(&line)?;
            Ok(State::Continue)
        }
        Msg::Shutdown => Ok(State::Shutdown),
    }
}
