use std::{
    io,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::{Duration, Instant},
};

use tracing_appender::non_blocking::DEFAULT_BUFFERED_LINES_LIMIT;

use super::*;
use crate::routers::common::bench_support::thread_allocated_bytes;

struct StalledSink {
    gate: Option<mpsc::Receiver<()>>,
}

impl Write for StalledSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(gate) = self.gate.take() {
            let _ = gate.recv();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct ChannelSink(mpsc::Sender<Vec<u8>>);

impl Write for ChannelSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _ = self.0.send(buf.to_vec());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Clone, Default)]
struct RecordingSink(Arc<Mutex<Vec<Vec<u8>>>>);

impl RecordingSink {
    fn writes(&self) -> Vec<Vec<u8>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn writes_of(&self, len: usize) -> Vec<Vec<u8>> {
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let writes = self.writes();
            if writes.iter().map(Vec::len).sum::<usize>() >= len || Instant::now() > deadline {
                return writes;
            }
            thread::sleep(Duration::from_millis(1));
        }
    }
}

impl Write for RecordingSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(buf.to_vec());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn numbered_lines(count: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|i| format!("{i:06} finished processing request\n").into_bytes())
        .collect()
}

fn assert_whole_lines_in_order(writes: &[Vec<u8>], lines: &[Vec<u8>]) {
    assert!(
        writes.iter().all(|write| write.ends_with(b"\n")),
        "every write ends at a line boundary"
    );
    let (written, given) = (writes.concat(), lines.concat());
    assert_eq!(written.len(), given.len(), "every byte given is written");
    assert!(written == given, "the lines are written as given, in order");
}

#[test]
fn the_writer_outlives_the_handle_init_returns() {
    let (tx, rx) = mpsc::channel();
    let mut writer = install(ChannelSink(tx), "test-log-outlives");
    {
        let _handle = LogGuard(());
    }
    writer
        .write_all(b"after the handle dropped\n")
        .expect("a lossy writer reports every line as written");
    let line = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the writer thread still runs after the handle dropped");
    assert_eq!(line, b"after the handle dropped\n");
}

#[test]
fn dropped_lines_are_counted_and_reported_per_sink() {
    let (release, gate) = mpsc::channel();
    let mut writer = install(StalledSink { gate: Some(gate) }, "test-log-dropped");
    const LINE: &[u8] = b"finished processing request\n";
    for _ in 0..DEFAULT_BUFFERED_LINES_LIMIT + BATCH_BYTES / LINE.len() + 1_000 {
        writer
            .write_all(LINE)
            .expect("a lossy writer reports every line as written");
    }
    let counted = dropped_lines()
        .into_iter()
        .find(|(name, _)| *name == "test-log-dropped")
        .map(|(_, dropped)| dropped)
        .expect("the sink is counted");
    assert!(counted > 0, "overflow is counted");
    let (_, total, since_last) = report_dropped_lines()
        .into_iter()
        .find(|(name, _, _)| *name == "test-log-dropped")
        .expect("the sink is reported");
    assert_eq!(total, counted);
    assert_eq!(since_last, counted, "the first report carries everything");
    let (_, _, since_last) = report_dropped_lines()
        .into_iter()
        .find(|(name, _, _)| *name == "test-log-dropped")
        .expect("the sink is reported");
    assert_eq!(since_last, 0, "a second report carries only new drops");
    let _ = release.send(());
}

#[test]
fn a_stalled_sink_never_blocks_the_emitting_thread() {
    let (release, gate) = mpsc::channel();
    let (mut writer, guard) = non_blocking(StalledSink { gate: Some(gate) }, "test-log-stalled");
    let (done, finished) = mpsc::channel();
    thread::spawn(move || {
        for _ in 0..DEFAULT_BUFFERED_LINES_LIMIT + 1_000 {
            writer
                .write_all(b"finished processing request\n")
                .expect("a lossy writer reports every line as written");
        }
        let _ = done.send(writer.error_counter().dropped_lines());
    });
    let dropped = finished.recv_timeout(Duration::from_secs(10));
    let _ = release.send(());
    let dropped = dropped.expect("writes against a stalled sink must return, not wait for it");
    assert!(
        dropped > 0,
        "the queue is bounded: overflow is dropped, never waited for"
    );
    drop(guard);
}

#[test]
fn lines_within_the_window_leave_in_one_write() {
    let sink = RecordingSink::default();
    let (mut writer, guard) = non_blocking(
        Batched::with(sink.clone(), Duration::from_millis(50), BATCH_BYTES),
        "test-log-batched-window",
    );
    let lines = numbered_lines(1_000);
    for line in &lines {
        writer
            .write_all(line)
            .expect("a lossy writer reports every line as written");
    }
    assert_eq!(writer.error_counter().dropped_lines(), 0);
    drop(guard);
    let writes = sink.writes_of(lines.concat().len());
    assert_whole_lines_in_order(&writes, &lines);
    assert!(
        writes.len() <= lines.len() / 100,
        "{} writes for {} lines",
        writes.len(),
        lines.len()
    );
}

#[test]
fn a_lone_line_leaves_after_the_window() {
    let sink = RecordingSink::default();
    let (mut writer, guard) = non_blocking(
        Batched::with(sink.clone(), Duration::from_millis(5), BATCH_BYTES),
        "test-log-batched-lone",
    );
    let line = b"a line on its own\n".to_vec();
    writer
        .write_all(&line)
        .expect("a lossy writer reports every line as written");
    assert_eq!(sink.writes_of(line.len()), vec![line]);
    drop(guard);
}

#[test]
fn the_byte_cap_writes_a_batch_inside_the_window() {
    let cap = 1_024;
    let sink = RecordingSink::default();
    let (mut writer, guard) = non_blocking(
        Batched::with(sink.clone(), Duration::from_millis(200), cap),
        "test-log-batched-cap",
    );
    let lines = numbered_lines(1_000);
    let started = Instant::now();
    for line in &lines {
        writer
            .write_all(line)
            .expect("a lossy writer reports every line as written");
    }
    drop(guard);
    let writes = sink.writes_of(lines.concat().len());
    let drained_in = started.elapsed();
    assert_whole_lines_in_order(&writes, &lines);
    let longest = writes.iter().map(Vec::len).max().unwrap_or(0);
    assert!(
        longest < cap + lines[0].len(),
        "a batch is written once it reaches the cap, not later: {longest} bytes"
    );
    assert!(writes.len() >= 30, "{} writes", writes.len());
    assert!(
        drained_in < Duration::from_secs(4),
        "the backlog drained without a window per batch: {drained_in:?}"
    );
}

#[test]
fn shutdown_writes_the_lines_still_in_the_window() {
    let sink = RecordingSink::default();
    let (mut writer, guard) = non_blocking(
        Batched::with(sink.clone(), Duration::from_millis(20), BATCH_BYTES),
        "test-log-batched-shutdown",
    );
    let lines = numbered_lines(10);
    for line in &lines {
        writer
            .write_all(line)
            .expect("a lossy writer reports every line as written");
    }
    drop(guard);
    // Read at once, not through `writes_of`: the guard's drop must have waited for the flush.
    assert_whole_lines_in_order(&sink.writes(), &lines);
}

#[test]
fn a_failing_sink_does_not_break_the_shutdown_handshake() {
    struct FailingSink {
        ended: Arc<AtomicBool>,
    }

    impl Write for FailingSink {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(io::ErrorKind::BrokenPipe))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    impl Drop for FailingSink {
        fn drop(&mut self) {
            self.ended.store(true, Ordering::SeqCst);
        }
    }

    let ended = Arc::new(AtomicBool::new(false));
    let sink = FailingSink {
        ended: ended.clone(),
    };
    // A window makes the writer thread sleep inside its first `write` while the guard's drop queues
    // the shutdown message, so the failing flush ends the shutdown drain every time.
    let (mut writer, guard) = non_blocking(
        Batched::with(sink, Duration::from_millis(50), BATCH_BYTES),
        "test-log-batched-failing",
    );
    writer
        .write_all(b"a line the sink refuses\n")
        .expect("a lossy writer reports every line as written");
    let started = Instant::now();
    drop(guard);
    let dropped_in = started.elapsed();
    let deadline = Instant::now() + Duration::from_secs(10);
    while !ended.load(Ordering::SeqCst) && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(1));
    }
    assert!(
        ended.load(Ordering::SeqCst),
        "the writer thread ended after the guard dropped (the drop took {dropped_in:?})"
    );
}

struct SlowFirstWrite {
    delay: Option<Duration>,
    sink: RecordingSink,
}

impl Write for SlowFirstWrite {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(delay) = self.delay.take() {
            thread::sleep(delay);
        }
        self.sink.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn the_close_waits_for_a_writer_held_past_the_guards_moment() {
    let recording = RecordingSink::default();
    let (mut writer, sink) = start_sink(
        Batched::with(
            SlowFirstWrite {
                // Over the guard's own wait (`SHUTDOWN_WAIT`, 1 s): only the close waits it out.
                delay: Some(Duration::from_millis(1_500)),
                sink: recording.clone(),
            },
            Duration::ZERO,
            BATCH_BYTES,
        ),
        "test-log-close-waits",
    );
    let line = b"a line logged before the close\n".to_vec();
    writer
        .write_all(&line)
        .expect("a lossy writer reports every line as written");
    thread::sleep(Duration::from_millis(100));
    let started = Instant::now();
    let all_ended = close_sinks(vec![sink]);
    let took = started.elapsed();
    assert!(
        all_ended,
        "the writer thread ended within the close's wait (the close took {took:?})"
    );
    assert_eq!(
        recording.writes(),
        vec![line],
        "the line is in the sink when the close returns"
    );
}

/// The bound is half of [`CLOSE_WAIT`]: a close that waited all of it for an ended writer would
/// fail, while a late-scheduled guard handshake on a busy runner would not.
#[test]
#[expect(clippy::print_stdout, reason = "the measurement is the output")]
fn the_close_returns_as_soon_as_an_idle_writer_has_ended() {
    let recording = RecordingSink::default();
    let (mut writer, sink) = start_sink(
        Batched::with(recording.clone(), Duration::ZERO, BATCH_BYTES),
        "test-log-close-idle",
    );
    let line = b"a line written long before the close\n".to_vec();
    writer
        .write_all(&line)
        .expect("a lossy writer reports every line as written");
    assert_eq!(recording.writes_of(line.len()), vec![line]);
    let started = Instant::now();
    assert!(close_sinks(vec![sink]), "an idle writer ends in time");
    let took = started.elapsed();
    println!("idle close took {took:?}");
    assert!(
        took < CLOSE_WAIT / 2,
        "an idle writer ends inside the guard's handshake, with no wait after it: {took:?}"
    );
}

#[test]
#[ignore = "a timing, not a check"]
#[expect(clippy::print_stdout, reason = "the measurement is the output")]
fn writes_per_line_on_a_steady_stream() {
    const LINES: usize = 20_000;
    const INTERVAL: Duration = Duration::from_micros(250);
    fn stream<W: Write + Send + 'static>(
        sink: W,
        recording: &RecordingSink,
        name: &str,
    ) -> (usize, Duration) {
        let (mut writer, guard) = non_blocking(sink, name);
        let lines = numbered_lines(LINES);
        let started = Instant::now();
        let mut due = started;
        for line in &lines {
            due += INTERVAL;
            if let Some(wait) = due.checked_duration_since(Instant::now()) {
                thread::sleep(wait);
            }
            writer
                .write_all(line)
                .expect("a lossy writer reports every line as written");
        }
        let elapsed = started.elapsed();
        drop(guard);
        let writes = recording.writes_of(lines.concat().len());
        assert_whole_lines_in_order(&writes, &lines);
        (writes.len(), elapsed)
    }
    let plain = RecordingSink::default();
    let (writes, elapsed) = stream(plain.clone(), &plain, "test-log-stream-plain");
    println!(
        "plain: {LINES} lines in {elapsed:?} ({:.0} lines/s), {writes} writes, \
             {:.3} writes per line",
        LINES as f64 / elapsed.as_secs_f64(),
        writes as f64 / LINES as f64
    );
    let batched = RecordingSink::default();
    let (writes, elapsed) = stream(
        Batched::new(batched.clone()),
        &batched,
        "test-log-stream-batched",
    );
    println!(
        "batched: {LINES} lines in {elapsed:?} ({:.0} lines/s), {writes} writes, \
             {:.3} writes per line",
        LINES as f64 / elapsed.as_secs_f64(),
        writes as f64 / LINES as f64
    );
}

#[test]
fn a_new_sink_writer_lays_out_no_queue_of_its_bound() {
    let Some(before) = thread_allocated_bytes() else {
        return;
    };
    let (writer, guard) = non_blocking(io::sink(), "test-log-at-rest");
    let made = thread_allocated_bytes().map_or(0, |after| after - before);
    drop((writer, guard));
    assert!(
        made < 64 * 1024,
        "making a sink writer allocated {made} bytes on the calling thread"
    );
}

struct GatedSink {
    entered: mpsc::Sender<()>,
    gate: Option<mpsc::Receiver<()>>,
    writes: Writes,
}

type Writes = Arc<Mutex<Vec<Vec<u8>>>>;

impl GatedSink {
    fn new() -> (Self, mpsc::Receiver<()>, mpsc::Sender<()>, Writes) {
        let (entered, entered_rx) = mpsc::channel();
        let (release, gate) = mpsc::channel();
        let writes = Arc::new(Mutex::new(Vec::new()));
        let sink = Self {
            entered,
            gate: Some(gate),
            writes: Arc::clone(&writes),
        };
        (sink, entered_rx, release, writes)
    }
}

impl Write for GatedSink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _ = self.entered.send(());
        if let Some(gate) = self.gate.take() {
            let _ = gate.recv();
        }
        self.writes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(buf.to_vec());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn a_line_is_dropped_once_the_bound_waits() {
    const BOUND: usize = 4;
    let (sink, entered, release, writes) = GatedSink::new();
    let (mut writer, guard) = lossy::lossy_with_bound(sink, "test-log-bound", BOUND);
    let lines: Vec<Vec<u8>> = (0..=BOUND + 1)
        .map(|at| format!("{at}\n").into_bytes())
        .collect();
    writer
        .write_all(&lines[0])
        .expect("a lossy writer reports every line as written");
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("the writer thread takes the first line");
    for line in &lines[1..] {
        writer
            .write_all(line)
            .expect("a lossy writer reports every line as written");
    }
    assert_eq!(writer.error_counter().dropped_lines(), 1);
    let _ = release.send(());
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("the writer thread takes the next line");
    drop(guard);
    let written = writes
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    assert_eq!(written, lines[..=BOUND].to_vec());
}

#[test]
fn every_line_queued_before_a_clean_end_is_written() {
    let (sink, entered, release, writes) = GatedSink::new();
    let (mut writer, guard) = non_blocking(sink, "test-log-end");
    let lines = numbered_lines(1_000);
    for line in &lines {
        writer
            .write_all(line)
            .expect("a lossy writer reports every line as written");
    }
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("the writer thread takes the first line");
    let _ = release.send(());
    drop(guard);
    let written = writes
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    assert_eq!(written, lines);
    assert_eq!(writer.error_counter().dropped_lines(), 0);
}

#[test]
fn the_guard_drop_does_not_wait_on_a_full_queue_of_a_stalled_sink() {
    let (sink, entered, release, _writes) = GatedSink::new();
    let (mut writer, guard) = non_blocking(sink, "test-log-full");
    let lines = numbered_lines(DEFAULT_BUFFERED_LINES_LIMIT + 1);
    writer
        .write_all(&lines[0])
        .expect("a lossy writer reports every line as written");
    entered
        .recv_timeout(Duration::from_secs(10))
        .expect("the writer thread takes the first line");
    for line in &lines[1..] {
        writer
            .write_all(line)
            .expect("a lossy writer reports every line as written");
    }
    assert_eq!(
        writer.error_counter().dropped_lines(),
        0,
        "the queue holds its bound"
    );
    let started = Instant::now();
    drop(guard);
    let waited = started.elapsed();
    let _ = release.send(());
    assert!(
        (Duration::from_millis(100)..Duration::from_secs(1)).contains(&waited),
        "the guard's drop waited {waited:?} on a full queue"
    );
}
