//! The cases of the log lines of an admission's pressure lines: a turn of
//! a line is told once, by the restate that finds it, and a request tells
//! nothing.

use std::{
    io,
    sync::{atomic::Ordering::Relaxed, Arc},
    time::Instant,
};

use parking_lot::Mutex;

use super::{
    super::{Admitted, Hold, LineRule, Lines, Part, FIRST},
    Edge, Said,
};
use crate::{
    engine::{records::DecisionClock, view::RequestFacts},
    stages::cost_terms::{Coefficients, CostTerm, LoadField},
};

const MODEL: &str = "model-a";
/// The words of an admission under `log-only`: it issues no ticket, so it
/// states no ticket's terms.
const LOG_ONLY: Hold = Hold {
    enforce: false,
    share: 1.0,
    queue_timeout_ms: 0,
    queue_size: 0,
    retry_after_s: (0, 0),
};

/// One admission, `batch`, with its one line for one model. The line sums
/// a queue depth, each worker holds 4, and it clears at half its limit.
fn admitted() -> (Admitted, Arc<Lines>) {
    admitted_over(0)
}

/// [`admitted`], with its one line on the pool `pool`.
fn admitted_over(pool: usize) -> (Admitted, Arc<Lines>) {
    let rule = LineRule {
        pool,
        terms: Coefficients::of(&[(CostTerm::Load(LoadField::Queued), 1.0)]),
        loads: true,
        bound: 4.0,
        reopen: 0.5,
        sent: None,
        untold: None,
        uncached: 0.0,
        left: None,
        signals: Box::default(),
        capacity: None,
    };
    let mut admitted = Admitted::new(1, 15_000_000);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], LOG_ONLY, [0]);
    let lines = admitted.lines(0, MODEL).expect("the admission is on");
    (admitted, lines)
}

/// Restates the one line by its one worker's part, as a restate does, and
/// sets the pass's latch behind it. `now` is what the worker holds and
/// what it can hold, in the place of `was`: `None` where the pool counts
/// the worker no more.
fn restated(lines: &Lines, was: &mut Option<(f64, f64)>, now: Option<(f64, f64)>) {
    lines.sums[0].restated(was, now);
    lines.latched();
}

/// The turns `lines` tells since `said`.
fn told(lines: &Lines, said: &mut [Said]) -> Vec<(usize, Edge)> {
    let mut told = Vec::new();
    lines.edges(said, |line, edge| told.push((line, edge)));
    told
}

/// A line under its limit over a pool that counts a worker tells nothing,
/// at its first restate and at every later one.
#[test]
fn an_open_line_over_a_counted_pool_tells_nothing() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    for _ in 0..2 {
        restated(&lines, &mut worker, Some((1.0, 4.0)));
        assert_eq!(told(&lines, &mut said), []);
    }
}

/// A line that counts no worker is told once, and that word is its
/// crossing's. The worker it counts again is told once, and then the
/// clearing: its first counted worker ends that crossing, and the line
/// stands under its limit.
#[test]
fn a_line_that_counts_no_worker_is_told_once_and_its_return_with_the_clearing() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    lines.latched();
    assert_eq!(told(&lines, &mut said), [(0, Edge::Stale)]);
    assert_eq!(told(&lines, &mut said), []);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    let turns = [(0, Edge::Fresh), (0, Edge::Cleared(1.0, 4.0))];
    assert_eq!(told(&lines, &mut said), turns);
    assert_eq!(told(&lines, &mut said), []);
}

/// A line is told where its use reaches its limit and where it falls to
/// its reopen mark, each with the use and the limit of that restate.
/// Between the two it stays crossed and tells nothing.
#[test]
fn a_line_is_told_where_it_crosses_and_where_it_clears() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
    restated(&lines, &mut worker, Some((4.0, 4.0)));
    assert_eq!(told(&lines, &mut said), [(0, Edge::Crossed(4.0, 4.0))]);
    restated(&lines, &mut worker, Some((3.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
    restated(&lines, &mut worker, Some((2.0, 4.0)));
    assert_eq!(told(&lines, &mut said), [(0, Edge::Cleared(2.0, 4.0))]);
}

/// A request that finds a line at its limit marks it crossed and tells
/// nothing: the judge takes no word of what was said. The next restate
/// tells the crossing.
#[test]
fn a_request_that_finds_a_line_at_its_limit_leaves_the_telling_to_the_next_restate() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
    // The worker's part reaches the limit, and no pass sets the latch yet.
    lines.sums[0].restated(&mut worker, Some((4.0, 4.0)));
    let request = RequestFacts {
        model: MODEL,
        priority: -100,
        prompt_tokens: 100,
        ..RequestFacts::default()
    };
    assert!(!lines.book(Part::of(&request), FIRST), "it books nothing");
    assert!(lines.sums[0].crossed.load(Relaxed), "the request marked it");
    assert_eq!(said, [Said::default()]);
    lines.latched();
    assert_eq!(told(&lines, &mut said), [(0, Edge::Crossed(4.0, 4.0))]);
}

/// A crossing a request marked that is gone at the next restate leaves no
/// line: that restate finds the line as it was said last.
#[test]
fn a_marked_crossing_that_is_gone_at_the_next_restate_is_not_told() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
    lines.sums[0].crossed.store(true, Relaxed);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
}

/// A crossed line that then counts no worker keeps its word of the
/// crossing. Where it counts a worker again under its limit, that is told
/// and then the clearing.
#[test]
fn a_crossed_line_keeps_its_word_while_it_counts_no_worker() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&lines, &mut worker, Some((4.0, 4.0)));
    assert_eq!(told(&lines, &mut said), [(0, Edge::Crossed(4.0, 4.0))]);
    restated(&lines, &mut worker, None);
    assert_eq!(told(&lines, &mut said), [(0, Edge::Stale)]);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    let turns = [(0, Edge::Fresh), (0, Edge::Cleared(1.0, 4.0))];
    assert_eq!(told(&lines, &mut said), turns);
}

/// A line that was open, counted no worker and counts one again between
/// its reopen mark and its limit is open again. Its first counted worker
/// ends the crossing of its empty pool, and the line is read against its
/// limit. The return is told and then the clearing, and its fall to the
/// mark tells nothing.
#[test]
fn a_line_that_counts_a_worker_again_under_its_limit_tells_its_clearing_there() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
    restated(&lines, &mut worker, None);
    assert_eq!(told(&lines, &mut said), [(0, Edge::Stale)]);
    restated(&lines, &mut worker, Some((3.0, 4.0)));
    let turns = [(0, Edge::Fresh), (0, Edge::Cleared(3.0, 4.0))];
    assert_eq!(told(&lines, &mut said), turns);
    restated(&lines, &mut worker, Some((2.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
}

/// A line that counts a worker again at its limit stands crossed on, by
/// its use. Its warning was the crossing's word, so no crossing is told
/// beside the worker's return, and the clearing is told at the mark.
#[test]
fn a_line_that_counts_a_worker_again_at_its_limit_tells_its_clearing_at_the_mark() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
    restated(&lines, &mut worker, None);
    assert_eq!(told(&lines, &mut said), [(0, Edge::Stale)]);
    restated(&lines, &mut worker, Some((4.0, 4.0)));
    assert_eq!(told(&lines, &mut said), [(0, Edge::Fresh)]);
    restated(&lines, &mut worker, Some((3.0, 4.0)));
    assert_eq!(told(&lines, &mut said), []);
    restated(&lines, &mut worker, Some((2.0, 4.0)));
    assert_eq!(told(&lines, &mut said), [(0, Edge::Cleared(2.0, 4.0))]);
}

/// A line of the encoders whose pool holds no list with a worker closes
/// nothing. That turn is told once, in its own word, and is no crossing:
/// where a list's worker is counted under the limit, the return alone is
/// told. At its limit the line then crosses as any line does.
#[test]
fn an_encoders_line_with_no_list_is_told_in_its_own_word_and_no_crossing() {
    let (_, lines) = admitted_over(Lines::ENCODERS);
    let (mut said, mut worker) = ([Said::default()], None);
    lines.latched();
    assert_eq!(told(&lines, &mut said), [(0, Edge::Idle)]);
    assert_eq!(told(&lines, &mut said), []);
    // A list with one worker, counted under the limit.
    lines.members[Lines::ENCODERS].store(2, Relaxed);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&lines, &mut said), [(0, Edge::Fresh)]);
    restated(&lines, &mut worker, Some((4.0, 4.0)));
    assert_eq!(told(&lines, &mut said), [(0, Edge::Crossed(4.0, 4.0))]);
}

/// A list of the encoders whose workers are not counted keeps the older
/// warning: the line stands crossed. Where that list goes the line closes
/// nothing, and its own word is told. The crossing that was told clears
/// where the next list's worker is counted under the limit.
#[test]
fn an_encoders_list_that_counts_no_worker_keeps_the_crossings_warning() {
    let (_, lines) = admitted_over(Lines::ENCODERS);
    let (mut said, mut worker) = ([Said::default()], None);
    lines.members[Lines::ENCODERS].store(2, Relaxed);
    lines.latched();
    assert_eq!(told(&lines, &mut said), [(0, Edge::Stale)]);
    lines.members[Lines::ENCODERS].store(0, Relaxed);
    lines.latched();
    assert_eq!(told(&lines, &mut said), [(0, Edge::Idle)]);
    lines.members[Lines::ENCODERS].store(2, Relaxed);
    restated(&lines, &mut worker, Some((1.0, 4.0)));
    let turns = [(0, Edge::Fresh), (0, Edge::Cleared(1.0, 4.0))];
    assert_eq!(told(&lines, &mut said), turns);
}

/// The lines a case's own subscriber wrote.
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
    // line is on or off by the thread that reaches it first.
    let _beside = tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default());
    tracing::subscriber::with_default(subscriber, run);
    let text = lines.0.lock().clone();
    String::from_utf8(text).expect("the lines are text")
}

/// Every restate ends in the telling. Here the upkeep's pass finds the
/// one line over a pool that counts no worker: it writes one warning,
/// which names the admission, the model and the line, and its next pass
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
    for word in ["WARN", "admission=batch", "model=model-a", "line=0"] {
        assert!(text.contains(word), "{word}: {text}");
    }
}

/// Each turn is written at its own level and in its own words: a warning
/// where the line counts no worker, and a line of information for a
/// crossing, for a worker counted again and for a clearing. A crossing
/// and a clearing bear the use and the limit of their restate.
#[test]
fn each_turn_is_written_at_its_level_with_its_use_and_its_limit() {
    let (_, lines) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    let text = logged(|| {
        for now in [Some((4.0, 4.0)), None, Some((1.0, 4.0))] {
            restated(&lines, &mut worker, now);
            lines.say(&mut said, "batch", MODEL);
        }
    });
    let wants = [
        ("INFO", "an admission's line crossed", "used=4.0 limit=4.0"),
        (
            "WARN",
            "an admission's line counts no worker: it stands crossed",
            "",
        ),
        ("INFO", "an admission's line counts a worker again", ""),
        ("INFO", "an admission's line cleared", "used=1.0 limit=4.0"),
    ];
    assert_eq!(text.lines().count(), wants.len(), "{text}");
    for (line, (level, words, numbers)) in text.lines().zip(wants) {
        let names = ["admission=batch", "model=model-a", "line=0"];
        for word in [level, words, numbers].into_iter().chain(names) {
            assert!(line.contains(word), "{word}: {line}");
        }
    }
}

/// A line of the encoders that closes nothing is written as a warning in
/// its own words, once.
#[test]
fn an_encoders_line_that_closes_nothing_is_written_in_its_own_words() {
    let (_, lines) = admitted_over(Lines::ENCODERS);
    let mut said = [Said::default()];
    let text = logged(|| {
        for _ in 0..2 {
            lines.latched();
            lines.say(&mut said, "batch", MODEL);
        }
    });
    assert_eq!(text.lines().count(), 1, "{text}");
    let words = "an admission's line of the encoders has no list with a worker: it closes nothing";
    for word in ["WARN", words, "admission=batch", "model=model-a", "line=0"] {
        assert!(text.contains(word), "{word}: {text}");
    }
}
