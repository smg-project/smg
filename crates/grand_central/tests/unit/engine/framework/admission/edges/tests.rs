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
    super::{
        booked::Under, Admitted, BandEntries, BandTerms, Hold, LoadLimitRule, LoadLimits, Part,
        FIRST,
    },
    Edge, Said,
};
use crate::{
    engine::{records::DecisionClock, view::RequestFacts},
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
/// limit sums a queue depth, each worker holds 4, and it clears at half its
/// ceiling.
fn admitted() -> (Admitted, Arc<LoadLimits>) {
    admitted_over(0)
}

/// [`admitted`], with its one load limit on the pool `pool`.
fn admitted_over(pool: usize) -> (Admitted, Arc<LoadLimits>) {
    admitted_holding(pool, COUNT_ONLY)
}

/// [`admitted`], whose admission lists one entry that states a ceiling of
/// its own: the bands from -100 to -11 read half of the load limit, a
/// ceiling of 2 where the load limit's is 4.
fn admitted_lowered() -> (Admitted, Arc<LoadLimits>) {
    let entry = BandTerms {
        bands: (-100, -11),
        limit_percent: 50.0,
        ..BandTerms::default()
    };
    let hold = Hold {
        entries: BandEntries::of([entry]),
        ..COUNT_ONLY
    };
    admitted_holding(0, hold)
}

/// [`admitted_over`], under the words `hold` of its admission.
fn admitted_holding(pool: usize, hold: Hold) -> (Admitted, Arc<LoadLimits>) {
    let rule = LoadLimitRule {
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
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("the admission is on");
    (admitted, load_limits)
}

/// Restates the one load limit by its one worker's part, as a restate does, and
/// sets the pass's latch behind it. `now` is what the worker holds and
/// what it can hold, in the place of `was`: `None` where the pool counts
/// the worker no more.
fn restated(load_limits: &LoadLimits, was: &mut Option<(f64, f64)>, now: Option<(f64, f64)>) {
    summed(load_limits, was, now);
    load_limits.latched();
}

/// [`restated`] with no pass behind it: the sums alone move. No part of
/// these cases states a send of its host, so the sums' third word stays
/// at zero.
fn summed(load_limits: &LoadLimits, was: &mut Option<(f64, f64)>, now: Option<(f64, f64)>) {
    let stated = |(used, bound)| (used, bound, 0.0);
    load_limits.sums[0].restated(&mut was.map(stated), now.map(stated));
    *was = now;
}

/// The turns `load_limits` tells since `said`.
fn told(load_limits: &LoadLimits, said: &mut [Said]) -> Vec<(usize, Edge)> {
    let mut told = Vec::new();
    load_limits.edges(said, |load_limit, edge| told.push((load_limit, edge)));
    told
}

/// A load limit under its ceiling over a pool that counts a worker tells
/// nothing, at its first restate and at every later one.
#[test]
fn an_open_load_limit_over_a_counted_pool_tells_nothing() {
    let (_, load_limits) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    for _ in 0..2 {
        restated(&load_limits, &mut worker, Some((1.0, 4.0)));
        assert_eq!(told(&load_limits, &mut said), []);
    }
}

/// A load limit that counts no worker is told once, and that word is its
/// crossing's. The worker it counts again is told once, and then the
/// clearing: its first counted worker ends that crossing, and the load limit
/// stands under its ceiling.
#[test]
fn a_load_limit_that_counts_no_worker_is_told_once_and_its_return_with_the_clearing() {
    let (_, load_limits) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    assert_eq!(told(&load_limits, &mut said), []);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    let turns = [(0, Edge::Fresh), (0, Edge::Cleared(1.0, 4.0))];
    assert_eq!(told(&load_limits, &mut said), turns);
    assert_eq!(told(&load_limits, &mut said), []);
}

/// A load limit is told where its use reaches its ceiling and where it falls to
/// its reopen mark, each with the use and the ceiling of that restate.
/// Between the two it stays crossed and tells nothing.
#[test]
fn a_load_limit_is_told_where_it_crosses_and_where_it_clears() {
    let (_, load_limits) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
    restated(&load_limits, &mut worker, Some((4.0, 4.0)));
    assert_eq!(
        told(&load_limits, &mut said),
        [(0, Edge::Crossed(4.0, 4.0))]
    );
    restated(&load_limits, &mut worker, Some((3.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
    restated(&load_limits, &mut worker, Some((2.0, 4.0)));
    assert_eq!(
        told(&load_limits, &mut said),
        [(0, Edge::Cleared(2.0, 4.0))]
    );
}

/// Under an entry that states a ceiling of its own a load limit is told
/// once for each level of bands: where its use reaches the ceiling of that
/// entry's bands, and again where it reaches its whole ceiling. Each
/// clearing is told at its own ceiling's reopen mark, the whole ceiling's
/// first. Each line states the ceiling it speaks of, and a line of the
/// bands under an entry's own ceiling states the highest of those bands.
#[test]
fn a_load_limit_under_a_queues_own_ceiling_is_told_by_each_levels_own_ceiling() {
    let (_, load_limits) = admitted_lowered();
    let (mut said, mut worker) = ([Said::default()], None);
    let mut turns = |held: f64| {
        restated(&load_limits, &mut worker, Some((held, 4.0)));
        told(&load_limits, &mut said)
    };
    assert_eq!(turns(1.0), []);
    assert_eq!(turns(2.0), [(0, Edge::CrossedUnder(2.0, 2.0, -11))]);
    assert_eq!(turns(3.0), []);
    assert_eq!(turns(4.0), [(0, Edge::Crossed(4.0, 4.0))]);
    assert_eq!(turns(3.0), []);
    // Each ceiling reopens at its half.
    assert_eq!(turns(2.0), [(0, Edge::Cleared(2.0, 4.0))]);
    assert_eq!(turns(1.0), [(0, Edge::ClearedUnder(1.0, 2.0, -11))]);
}

/// A request of a band under an entry's own ceiling that finds the load
/// limit at that ceiling marks it crossed for its band, and tells nothing.
/// The load limit stays open to the bands over that entry, and the next
/// restate tells the crossing with the band's ceiling.
#[test]
fn a_request_under_a_queues_own_ceiling_marks_the_crossing_of_its_own_band() {
    let (_, load_limits) = admitted_lowered();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
    // The worker's part reaches the lower bands' ceiling, and no pass sets
    // the latch yet.
    summed(&load_limits, &mut worker, Some((2.0, 4.0)));
    let request = RequestFacts {
        model: MODEL,
        priority: -100,
        prompt_tokens: 100,
        ..RequestFacts::default()
    };
    let part = Under {
        part: Part::of(&request),
        level: 1,
    };
    assert!(!load_limits.book(part, FIRST), "it books nothing");
    assert_eq!(
        load_limits.sums[0].crossed.load(Relaxed),
        0b10,
        "the request marked its band's level"
    );
    assert!(load_limits.open_at(0), "open to the bands over that entry");
    assert!(!load_limits.open_at(1));
    assert_eq!(said, [Said::default()]);
    load_limits.latched();
    assert_eq!(
        told(&load_limits, &mut said),
        [(0, Edge::CrossedUnder(2.0, 2.0, -11))]
    );
}

/// A request that finds a load limit at its ceiling marks it crossed and tells
/// nothing: the judge takes no word of what was said. The next restate
/// tells the crossing.
#[test]
fn a_request_that_finds_a_load_limit_at_its_ceiling_leaves_the_telling_to_the_next_restate() {
    let (_, load_limits) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
    // The worker's part reaches the ceiling, and no pass sets the latch yet.
    summed(&load_limits, &mut worker, Some((4.0, 4.0)));
    let request = RequestFacts {
        model: MODEL,
        priority: -100,
        prompt_tokens: 100,
        ..RequestFacts::default()
    };
    assert!(
        !load_limits.book(Part::of(&request), FIRST),
        "it books nothing"
    );
    assert_eq!(
        load_limits.sums[0].crossed.load(Relaxed),
        1,
        "the request marked it"
    );
    assert_eq!(said, [Said::default()]);
    load_limits.latched();
    assert_eq!(
        told(&load_limits, &mut said),
        [(0, Edge::Crossed(4.0, 4.0))]
    );
}

/// A crossing a request marked that is gone at the next restate leaves no
/// line: that restate finds the load limit as it was said last.
#[test]
fn a_marked_crossing_that_is_gone_at_the_next_restate_is_not_told() {
    let (_, load_limits) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
    load_limits.sums[0].crossed.store(1, Relaxed);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
}

/// A crossed load limit that then counts no worker keeps its word of the
/// crossing. Where it counts a worker again under its ceiling, that is told
/// and then the clearing.
#[test]
fn a_crossed_load_limit_keeps_its_word_while_it_counts_no_worker() {
    let (_, load_limits) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&load_limits, &mut worker, Some((4.0, 4.0)));
    assert_eq!(
        told(&load_limits, &mut said),
        [(0, Edge::Crossed(4.0, 4.0))]
    );
    restated(&load_limits, &mut worker, None);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    let turns = [(0, Edge::Fresh), (0, Edge::Cleared(1.0, 4.0))];
    assert_eq!(told(&load_limits, &mut said), turns);
}

/// A load limit that was open, counted no worker and counts one again between
/// its reopen mark and its ceiling is open again. Its first counted worker
/// ends the crossing of its empty pool, and the load limit is read against its
/// ceiling. The return is told and then the clearing, and its fall to the
/// mark tells nothing.
#[test]
fn a_load_limit_that_counts_a_worker_again_under_its_ceiling_tells_its_clearing_there() {
    let (_, load_limits) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
    restated(&load_limits, &mut worker, None);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    restated(&load_limits, &mut worker, Some((3.0, 4.0)));
    let turns = [(0, Edge::Fresh), (0, Edge::Cleared(3.0, 4.0))];
    assert_eq!(told(&load_limits, &mut said), turns);
    restated(&load_limits, &mut worker, Some((2.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
}

/// A load limit that counts a worker again at its ceiling stands crossed on, by
/// its use. Its warning was the crossing's word, so no crossing is told
/// beside the worker's return, and the clearing is told at the mark.
#[test]
fn a_load_limit_that_counts_a_worker_again_at_its_ceiling_tells_its_clearing_at_the_mark() {
    let (_, load_limits) = admitted();
    let (mut said, mut worker) = ([Said::default()], None);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
    restated(&load_limits, &mut worker, None);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    restated(&load_limits, &mut worker, Some((4.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Fresh)]);
    restated(&load_limits, &mut worker, Some((3.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), []);
    restated(&load_limits, &mut worker, Some((2.0, 4.0)));
    assert_eq!(
        told(&load_limits, &mut said),
        [(0, Edge::Cleared(2.0, 4.0))]
    );
}

/// A load limit of the encoders whose pool holds no list with a worker closes
/// nothing. That turn is told once, in its own word, and is no crossing:
/// where a list's worker is counted under the ceiling, the return alone is
/// told. At its ceiling the load limit then crosses as any load limit does.
#[test]
fn an_encoders_line_with_no_list_is_told_in_its_own_word_and_no_crossing() {
    let (_, load_limits) = admitted_over(LoadLimits::ENCODERS);
    let (mut said, mut worker) = ([Said::default()], None);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Idle)]);
    assert_eq!(told(&load_limits, &mut said), []);
    // A list with one worker, counted under the ceiling.
    load_limits.members[LoadLimits::ENCODERS].store(2, Relaxed);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Fresh)]);
    restated(&load_limits, &mut worker, Some((4.0, 4.0)));
    assert_eq!(
        told(&load_limits, &mut said),
        [(0, Edge::Crossed(4.0, 4.0))]
    );
}

/// A list of the encoders whose workers are not counted keeps the older
/// warning: the load limit stands crossed. Where that list goes the load
/// limit closes nothing, and its own word is told. The crossing that was
/// told clears where the next list's worker is counted under the ceiling.
#[test]
fn an_encoders_list_that_counts_no_worker_keeps_the_crossings_warning() {
    let (_, load_limits) = admitted_over(LoadLimits::ENCODERS);
    let (mut said, mut worker) = ([Said::default()], None);
    load_limits.members[LoadLimits::ENCODERS].store(2, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    load_limits.members[LoadLimits::ENCODERS].store(0, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Idle)]);
    load_limits.members[LoadLimits::ENCODERS].store(2, Relaxed);
    restated(&load_limits, &mut worker, Some((1.0, 4.0)));
    let turns = [(0, Edge::Fresh), (0, Edge::Cleared(1.0, 4.0))];
    assert_eq!(told(&load_limits, &mut said), turns);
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
    for word in ["WARN", "admission=batch", "model=model-a", "load_limit=0"] {
        assert!(text.contains(word), "{word}: {text}");
    }
}

/// Each turn is written at its own level and in its own words: a warning
/// where the load limit counts no worker, and a line of information for a
/// crossing, for a worker counted again and for a clearing. A crossing
/// and a clearing bear the use and the ceiling of their restate.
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
        (
            "INFO",
            "an admission's load limit crossed",
            "used=4.0 ceiling=4.0",
        ),
        (
            "WARN",
            "an admission's load limit counts no worker: it stands crossed",
            "",
        ),
        (
            "INFO",
            "an admission's load limit counts a worker again",
            "",
        ),
        (
            "INFO",
            "an admission's load limit cleared",
            "used=1.0 ceiling=4.0",
        ),
    ];
    assert_eq!(text.lines().count(), wants.len(), "{text}");
    for (line, (level, words, numbers)) in text.lines().zip(wants) {
        let names = ["admission=batch", "model=model-a", "load_limit=0"];
        for word in [level, words, numbers].into_iter().chain(names) {
            assert!(line.contains(word), "{word}: {line}");
        }
    }
}

/// A turn at a queue's own ceiling is written in its own words, with that
/// ceiling and, as `band`, the highest band of the queue that states it.
#[test]
fn a_turn_at_a_queues_own_ceiling_is_written_with_the_ceiling_and_the_queues_band() {
    let (_, lines) = admitted_lowered();
    let (mut said, mut worker) = ([Said::default()], None);
    let text = logged(|| {
        for held in [2.0, 1.0] {
            restated(&lines, &mut worker, Some((held, 4.0)));
            lines.say(&mut said, "batch", MODEL);
        }
    });
    let wants = [
        (
            "an admission's load limit crossed for the bands under a queue's limit_percent",
            "used=2.0 ceiling=2.0 band=-11",
        ),
        (
            "an admission's load limit cleared for the bands under a queue's limit_percent",
            "used=1.0 ceiling=2.0 band=-11",
        ),
    ];
    assert_eq!(text.lines().count(), wants.len(), "{text}");
    for (line, (words, numbers)) in text.lines().zip(wants) {
        let names = ["INFO", "admission=batch", "model=model-a", "load_limit=0"];
        for word in [words, numbers].into_iter().chain(names) {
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
        "load_limit=0",
    ] {
        assert!(text.contains(word), "{word}: {text}");
    }
}
