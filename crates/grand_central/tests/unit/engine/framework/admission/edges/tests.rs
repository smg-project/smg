//! The cases of the log lines of an admission's load limits: a turn of
//! a load limit is told once, by the restate that finds it, and a request tells
//! nothing.

use std::{
    io,
    sync::{atomic::Ordering::Relaxed, Arc},
    time::Instant,
};

use parking_lot::Mutex;

use super::{
    super::{over_bit, Admitted, BandEntries, Hold, LoadLimitRule, LoadLimits, UNCOUNTED},
    Edge, Said,
};
use crate::{
    engine::records::DecisionClock,
    stages::cost_terms::{Coefficients, CostTerm, LoadField},
};

const MODEL: &str = "model-a";
/// The words of an admission under `count-only`: it issues no ticket, so it
/// states no ticket's terms.
const COUNT_ONLY: Hold = Hold {
    enforce: false,
    share: 1.0,
    queue_timeout_ms: 0,
    queue_size: 0,
    retry_after_s: (0, 0),
    entries: BandEntries::NONE,
};

/// One admission, `batch`, with its one load limit for one model. The load
/// limit sums a queue depth, each worker holds 4, and a worker has room
/// again at half of that.
fn admitted() -> (Admitted, Arc<LoadLimits>) {
    admitted_over(0)
}

/// [`admitted`], with its one load limit on the pool `pool`.
fn admitted_over(pool: usize) -> (Admitted, Arc<LoadLimits>) {
    admitted_holding(pool, COUNT_ONLY)
}

/// [`admitted_over`], under the words `hold` of its admission.
fn admitted_holding(pool: usize, hold: Hold) -> (Admitted, Arc<LoadLimits>) {
    let rule = LoadLimitRule {
        role: ["single", "decode", "encode"][pool],
        index: 0,
        pool,
        terms: Coefficients::of(&[(CostTerm::Load(LoadField::Queued), 1.0)]),
        loads: true,
        bound: 4.0,
        rest: 100,
        reopen: 50,
        sent: None,
        untold: None,
        uncached: 0.0,
        left: None,
        signals: Box::default(),
        capacity: None,
    };
    let mut admitted = Admitted::new(1, 15_000_000);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("the admission is on");
    (admitted, load_limits)
}

/// Writes the word of the one worker of `pool` as a restate writes it: the
/// load limit counts the worker from here, or counts it no more, and the
/// pass's latch is set behind the write.
fn counted(load_limits: &LoadLimits, pool: usize, counts: bool) {
    let word = |counts: bool| if counts { 0 } else { UNCOUNTED };
    load_limits.moved(pool, word(!counts), word(counts));
    load_limits.latched();
}

/// The turns `load_limits` tells since `said`.
fn told(load_limits: &LoadLimits, said: &mut [Said]) -> Vec<(usize, Edge)> {
    let mut told = Vec::new();
    load_limits.edges(said, |rule, edge| told.push((rule.index, edge)));
    told
}

/// A load limit over a pool that counts a worker tells nothing, at its
/// first restate and at every later one.
#[test]
fn a_load_limit_over_a_counted_pool_tells_nothing() {
    let (_, load_limits) = admitted();
    let mut said = [Said::default()];
    counted(&load_limits, 0, true);
    for _ in 0..2 {
        assert_eq!(told(&load_limits, &mut said), []);
    }
}

/// A load limit that counts no worker is told once. The worker it counts
/// again is told once too.
#[test]
fn a_load_limit_that_counts_no_worker_is_told_once_and_so_is_its_return() {
    let (_, load_limits) = admitted();
    let mut said = [Said::default()];
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    assert_eq!(told(&load_limits, &mut said), []);
    counted(&load_limits, 0, true);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Fresh)]);
    assert_eq!(told(&load_limits, &mut said), []);
    counted(&load_limits, 0, false);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
}

/// A worker that stands over its mark tells nothing, and neither does its
/// return under the mark: a load limit judges each worker by itself, and
/// the log says no line a worker. The pool counts the worker throughout.
#[test]
fn a_worker_over_its_mark_tells_nothing() {
    let (_, load_limits) = admitted();
    let mut said = [Said::default()];
    counted(&load_limits, 0, true);
    load_limits.moved(0, 0, over_bit(0, 0));
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), []);
    load_limits.moved(0, over_bit(0, 0), 0);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), []);
}

/// A load limit of the encoders whose pool holds no list with a worker closes
/// nothing. That turn is told once, in its own word. Where a list's worker
/// is counted, the return alone is told.
#[test]
fn an_encoders_line_with_no_list_is_told_in_its_own_word() {
    let (_, load_limits) = admitted_over(LoadLimits::ENCODERS);
    let mut said = [Said::default()];
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Idle)]);
    assert_eq!(told(&load_limits, &mut said), []);
    // A list with one worker, which the load limit counts.
    load_limits.members[LoadLimits::ENCODERS].store(2, Relaxed);
    counted(&load_limits, LoadLimits::ENCODERS, true);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Fresh)]);
}

/// A list of the encoders whose workers are not counted is told as any
/// pool's: the load limit counts no worker. Where that list goes the load
/// limit closes nothing, and its own word is told. The next list's worker
/// is told where it is counted.
#[test]
fn an_encoders_list_that_counts_no_worker_is_told_as_any_pools() {
    let (_, load_limits) = admitted_over(LoadLimits::ENCODERS);
    let mut said = [Said::default()];
    load_limits.members[LoadLimits::ENCODERS].store(2, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    load_limits.members[LoadLimits::ENCODERS].store(0, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Idle)]);
    load_limits.members[LoadLimits::ENCODERS].store(2, Relaxed);
    counted(&load_limits, LoadLimits::ENCODERS, true);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Fresh)]);
}

/// The load limits a case's own subscriber wrote.
#[derive(Clone, Default)]
struct Logged(Arc<Mutex<Vec<u8>>>);

impl io::Write for Logged {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// What `run` writes to the log, read through a subscriber of the case's
/// own. The cases of the step's close read their line by it too.
pub(crate) fn logged(run: impl FnOnce()) -> String {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    // A second subscriber stays registered beside it: with one alone a
    // load limit is on or off by the thread that reaches it first.
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    tracing::subscriber::with_default(subscriber, run);
    let text = lines.0.lock().clone();
    String::from_utf8(text).expect("the lines are text")
}

/// Every restate ends in the telling. Here the upkeep's pass finds the
/// one load limit over a pool that counts no worker: it writes one warning,
/// which names the admission, the model and the load limit, and its next pass
/// writes nothing.
#[test]
fn the_upkeeps_pass_writes_one_line_for_a_turn_by_its_names() {
    let (admitted, _lines) = admitted();
    let text = logged(|| {
        let clock = DecisionClock::new();
        admitted.swept(&clock, Instant::now());
        admitted.swept(&clock, Instant::now());
    });
    assert_eq!(text.matches("counts no worker").count(), 1, "{text}");
    assert_eq!(text.lines().count(), 1, "{text}");
    for word in [
        "WARN",
        "admission=batch",
        "model=model-a",
        "role=single",
        "load_limit=0",
    ] {
        assert!(text.contains(word), "{word}: {text}");
    }
}

/// Each turn is written at its own level and in its own words: a warning
/// where the load limit counts no worker, and a line of information for a
/// worker counted again.
#[test]
fn each_turn_is_written_at_its_level_in_its_own_words() {
    let (_, lines) = admitted();
    let mut said = [Said::default()];
    let text = logged(|| {
        lines.latched();
        lines.say(&mut said, "batch", MODEL);
        counted(&lines, 0, true);
        lines.say(&mut said, "batch", MODEL);
    });
    let wants = [
        (
            "WARN",
            "an admission's load limit counts no worker: no worker has capacity under it",
        ),
        ("INFO", "an admission's load limit counts a worker again"),
    ];
    assert_eq!(text.lines().count(), wants.len(), "{text}");
    for (line, (level, words)) in text.lines().zip(wants) {
        let names = ["admission=batch", "model=model-a", "load_limit=0"];
        for word in [level, words].into_iter().chain(names) {
            assert!(line.contains(word), "{word}: {line}");
        }
    }
}

/// A load limit of the encoders that closes nothing is written as a warning in
/// its own words, once.
#[test]
fn an_encoders_line_that_closes_nothing_is_written_in_its_own_words() {
    let (_, lines) = admitted_over(LoadLimits::ENCODERS);
    let mut said = [Said::default()];
    let text = logged(|| {
        for _ in 0..2 {
            lines.latched();
            lines.say(&mut said, "batch", MODEL);
        }
    });
    assert_eq!(text.lines().count(), 1, "{text}");
    let words =
        "an admission's load limit of the encoders has no list with a worker: it closes nothing";
    for word in [
        "WARN",
        words,
        "admission=batch",
        "model=model-a",
        "role=encode",
        "load_limit=0",
    ] {
        assert!(text.contains(word), "{word}: {text}");
    }
}
