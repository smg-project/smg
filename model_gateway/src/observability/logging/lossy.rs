//! The lossy line queue between the subscriber layers and a sink's writer
//! thread, on the unbounded std channel.
//!
//! It keeps what `tracing_appender`'s lossy `NonBlocking` gives a sink: the
//! same bound, a line logged while [`LINE_BOUND`] lines wait is dropped and
//! counted, `write` never blocks, the thread writes each line whole, drains
//! the queue and flushes when it is empty, and the guard's drop ends the
//! thread with the library's waits ([`WriterGuard`]). What changes is
//! when the queue takes memory: the library's bounded channel writes every
//! one of its 128,000 slots (32 bytes each, 4 MiB) when the sink starts, so a
//! gateway at rest held that block for every sink; this queue takes a block
//! of 31 slots as lines wait and gives it back once they are written.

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

/// How many lines may wait for the writer thread: the bound
/// `tracing_appender` gives a lossy writer.
pub(super) const LINE_BOUND: usize = tracing_appender::non_blocking::DEFAULT_BUFFERED_LINES_LIMIT;

/// How long the guard's drop waits for the thread to write what was queued
/// before it, as the library's guard does.
const SHUTDOWN_WAIT: Duration = Duration::from_secs(1);

/// How long the guard's drop waits for a slot in a full queue, as the
/// library's guard waits to queue its end.
const SLOT_WAIT: Duration = Duration::from_millis(100);

/// How often the guard's drop looks for that slot.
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

/// The lines waiting and the lines dropped, shared by every clone of a
/// writer and its thread.
#[derive(Default)]
struct Counts {
    waiting: AtomicUsize,
    dropped: AtomicUsize,
}

/// The writer a subscriber layer writes through: every clone sends whole
/// lines to the one thread of its sink.
#[derive(Clone)]
pub(super) struct LossyWriter {
    lines: Sender<Msg>,
    counts: Arc<Counts>,
    /// [`LINE_BOUND`], smaller in the unit cases.
    bound: usize,
}

/// The count of lines a writer dropped.
#[derive(Clone)]
pub(super) struct DroppedLines(Arc<Counts>);

/// Ends the writer thread when dropped, as the library's guard does: the end
/// goes behind every line queued before it, and the drop waits up to
/// [`SHUTDOWN_WAIT`] for the thread to write them and flush. Where the queue
/// stays full for [`SLOT_WAIT`], the drop prints the library's line and
/// returns without ending the thread.
pub(super) struct WriterGuard {
    lines: Sender<Msg>,
    ended: Receiver<()>,
    counts: Arc<Counts>,
    bound: usize,
}

/// Move `sink` to a thread named `thread_name` behind a lossy queue of
/// [`LINE_BOUND`] lines.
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
            // The guard's wait ends here, ahead of the last flush, as the
            // library's ends where its thread leaves the loop.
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
            // The thread is gone: there is nothing to end.
            if self.ended.recv_timeout(left.min(SLOT_POLL)) != Err(RecvTimeoutError::Timeout) {
                return;
            }
        }
        if self.lines.send(Msg::Shutdown).is_ok() {
            let _ = self.ended.recv_timeout(SHUTDOWN_WAIT);
        }
    }
}

/// The thread's loop: write every line as it comes, flush once the queue is
/// empty, and leave at the guard's end or once every writer is gone. A
/// failed write or flush ends one round, not the loop.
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
