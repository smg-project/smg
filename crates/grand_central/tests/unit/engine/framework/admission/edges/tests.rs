use std::{
    io,
    sync::{atomic::Ordering::Relaxed, Arc},
    time::Instant,
};

use parking_lot::Mutex;
use smg_worker::{
    identity::basic::Worker,
    load::state::{one_rank_load_reqs_only, LoadSnapshot},
    test_support::ready_worker,
    worker::WorkerStatus,
};

use super::{
    super::{
        over_bit, Admitted, BandEntries, DeferredPayloads, Hold, LoadLimitRule, LoadLimits,
        UNCOUNTED, UNLISTED,
    },
    Edge, Said,
};
use crate::{
    engine::records::{worker_id, DecisionClock},
    stages::cost_terms::{Coefficients, CostTerm, LoadField},
    tests::logs::subscribe,
};

const MODEL: &str = "model-a";
const COUNT_ONLY: Hold = Hold {
    enforce: false,
    share: 1.0,
    queue_timeout_ms: 0,
    queue_size: 0,
    retry_after_s: (0, 0),
    entries: BandEntries::NONE,
};

fn admitted() -> (Admitted, Arc<LoadLimits>) {
    admitted_over(0)
}

fn admitted_over(pool: usize) -> (Admitted, Arc<LoadLimits>) {
    admitted_holding(pool, COUNT_ONLY)
}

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
        request_terms: super::super::RequestTerms::default(),
    };
    let mut admitted = Admitted::new(1);
    admitted.admit("batch", (i32::MIN, -1), vec![rule], hold, [0]);
    let load_limits = admitted.load_limits(0, MODEL).expect("the admission is on");
    (admitted, load_limits)
}

fn counted(load_limits: &LoadLimits, pool: usize, counts: bool) {
    let word = |counts: bool| if counts { 0 } else { UNCOUNTED };
    load_limits.moved(pool, word(!counts), word(counts));
    load_limits.latched();
}

fn told(load_limits: &LoadLimits, said: &mut [Said]) -> Vec<(usize, Edge)> {
    let mut told = Vec::new();
    load_limits.edges(said, |_| false, |rule, edge| told.push((rule.index, edge)));
    told
}

#[test]
fn a_load_limit_over_a_counted_pool_tells_nothing() {
    let (_, load_limits) = admitted();
    let mut said = [Said::default()];
    counted(&load_limits, 0, true);
    for _ in 0..2 {
        assert_eq!(told(&load_limits, &mut said), []);
    }
}

#[test]
fn a_load_limit_that_counts_no_worker_is_told_once_and_so_is_its_return() {
    let (_, load_limits) = admitted();
    let mut said = [Said::default()];
    load_limits.members[0].store(2, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    assert_eq!(told(&load_limits, &mut said), []);
    counted(&load_limits, 0, true);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Fresh)]);
    assert_eq!(told(&load_limits, &mut said), []);
    counted(&load_limits, 0, false);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
}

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

#[test]
fn an_encoders_line_with_no_list_is_told_in_its_own_word() {
    let (_, load_limits) = admitted_over(LoadLimits::ENCODERS);
    let mut said = [Said::default()];
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Idle)]);
    assert_eq!(told(&load_limits, &mut said), []);
    load_limits.members[LoadLimits::ENCODERS].store(2, Relaxed);
    counted(&load_limits, LoadLimits::ENCODERS, true);
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Fresh)]);
}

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

pub(crate) fn logged(run: impl FnOnce()) -> String {
    let lines = Logged::default();
    let writer = lines.clone();
    let subscriber = tracing_subscriber::fmt()
        .with_ansi(false)
        .with_writer(move || writer.clone())
        .finish();
    let kept = subscribe(subscriber);
    run();
    drop(kept);
    let text = lines.0.lock().clone();
    String::from_utf8(text).expect("the lines are text")
}

#[test]
fn the_upkeeps_pass_writes_one_line_for_a_turn_by_its_names() {
    let (admitted, lines) = admitted();
    let (clock, now) = (DecisionClock::new(), Instant::now());
    let worker = ready_worker("http://edge-w0:8000", MODEL);
    let id = worker_id(&*worker);
    let list = Arc::from([Arc::clone(&worker)]);
    let idle = one_rank_load_reqs_only(0, 0.0, 0.0);
    let loads = LoadSnapshot::from_loads_for_test(vec![(worker.url().to_owned(), idle)]);
    admitted.staffed(&lines, 0, (&list, &[id], None), Some(&loads), &clock, now);
    worker.set_status(WorkerStatus::NotReady);
    let text = logged(|| {
        admitted.swept(&clock, now);
        admitted.swept(&clock, now);
    });
    assert_eq!(text.matches("counts no worker").count(), 1, "{text}");
    assert_eq!(text.lines().count(), 1, "{text}");
    let room = format!("room={}", lines.number());
    for word in [
        "WARN",
        "admission=batch",
        "model=model-a",
        room.as_str(),
        "role=single",
        "load_limit=0",
    ] {
        assert!(text.contains(word), "{word}: {text}");
    }
}

#[test]
fn each_turn_is_written_at_its_level_in_its_own_words() {
    let (_, lines) = admitted();
    let mut said = [Said::default()];
    lines.members[0].store(2, Relaxed);
    let text = logged(|| {
        let mut payloads = DeferredPayloads::default();
        lines.latched();
        lines.say(&mut said, |_| false, "batch", MODEL, &mut payloads);
        counted(&lines, 0, true);
        lines.say(&mut said, |_| false, "batch", MODEL, &mut payloads);
    });
    let wants = [
        (
            "WARN",
            "an admission's load limit counts no worker: it measures no capacity",
        ),
        ("INFO", "an admission's load limit counts a worker again"),
    ];
    assert_eq!(text.lines().count(), wants.len(), "{text}");
    let room = format!("room={}", lines.number());
    for (line, (level, words)) in text.lines().zip(wants) {
        let names = [
            "admission=batch",
            "model=model-a",
            room.as_str(),
            "load_limit=0",
        ];
        for word in [level, words].into_iter().chain(names) {
            assert!(line.contains(word), "{word}: {line}");
        }
    }
}

#[test]
fn an_encoders_line_that_closes_nothing_is_written_in_its_own_words() {
    let (_, lines) = admitted_over(LoadLimits::ENCODERS);
    let mut said = [Said::default()];
    let text = logged(|| {
        let mut payloads = DeferredPayloads::default();
        for _ in 0..2 {
            lines.latched();
            lines.say(&mut said, |_| false, "batch", MODEL, &mut payloads);
        }
    });
    assert_eq!(text.lines().count(), 1, "{text}");
    let words =
        "an admission's load limit of the encoders has no list with a worker: it closes nothing";
    let room = format!("room={}", lines.number());
    for word in [
        "WARN",
        words,
        "admission=batch",
        "model=model-a",
        room.as_str(),
        "role=encode",
        "load_limit=0",
    ] {
        assert!(text.contains(word), "{word}: {text}");
    }
}

#[test]
fn a_pool_with_no_listed_worker_skips_stale_without_clearing_prior_warning() {
    let (_, load_limits) = admitted();
    let mut said = [Said::default()];
    for members in [0, UNLISTED, 1, 1 | UNLISTED] {
        load_limits.members[0].store(members, Relaxed);
        load_limits.latched();
        assert_eq!(told(&load_limits, &mut said), []);
        assert!(!said[0].is_stale());
    }

    load_limits.members[0].store(2, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    assert!(said[0].is_stale());

    // An empty list or label cut after warning must not emit a spurious Fresh edge.
    load_limits.members[0].store(1, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), []);
    assert!(said[0].is_stale());
}

#[test]
fn between_two_lists_no_loss_is_told_and_what_was_told_stands() {
    for pool in [0, LoadLimits::ENCODERS] {
        let (_, load_limits) = admitted_over(pool);
        load_limits.members[pool].store(2 | UNLISTED, Relaxed);
        let between = |said: &mut [Said]| {
            let mut told = Vec::new();
            load_limits.edges(said, |of| of == pool, |_, edge| told.push(edge));
            told
        };
        let mut said = [Said::default()];
        assert_eq!(between(&mut said), []);
        assert_eq!(said, [Said::default()]);

        load_limits.members[pool].store(2, Relaxed);
        assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
        assert_eq!(between(&mut said), []);
        assert!(said[0].is_stale());
        counted(&load_limits, pool, true);
        assert_eq!(between(&mut said), [Edge::Fresh], "a worker still counts");
    }
}

#[test]
fn a_pool_is_between_lists_once_it_was_listed_and_no_list_of_it_lives() {
    let (_, load_limits) = admitted();
    let listed = |workers: &Arc<[_]>| (Arc::downgrade(workers), None, 0, Box::default());
    let workers: Arc<[Arc<dyn Worker>]> = Arc::from([ready_worker("http://edge-w0:8000", MODEL)]);
    let (live, went) = (listed(&workers), listed(&Arc::from([])));
    // The tickets clear `UNLISTED` as they read it: it does not tell a pool between two lists.
    for (members, between) in [
        (0, false),
        (UNLISTED, false),
        (1, true),
        (2, true),
        (2 | UNLISTED, true),
    ] {
        load_limits.members[0].store(members, Relaxed);
        assert_eq!(load_limits.between_lists(0, &[]), between, "{members:#x}");
    }
    assert!(load_limits.between_lists(0, std::slice::from_ref(&went)));
    assert!(!load_limits.between_lists(0, &[went, live]), "one stands");
}

#[test]
fn an_early_sweep_tells_a_lost_list_of_the_encoders_alone() {
    for (pool, early) in [(0, false), (LoadLimits::ENCODERS, true)] {
        let (admitted, load_limits) = admitted_over(pool);
        load_limits.members[pool].store(2, Relaxed);
        for (by, told) in [(true, early), (false, true)] {
            drop(admitted.swept_as(by, &DecisionClock::new(), Instant::now()));
            let members = load_limits.members[pool].load(Relaxed);
            assert_eq!(members & UNLISTED != 0, told, "pool {pool}, early: {by}");
        }
    }
}

/// Per row, what stands behind an upkeep and behind any other pass, where the pool had no word
/// before and where it had one.
#[test]
fn the_upkeep_alone_says_that_a_queued_pool_has_no_list() {
    let (_, load_limits) = admitted();
    let queued = [[true, true], [false, true]];
    for (what, pool, members, unasked, told) in [
        ("asked before", 1, 2, false, queued),
        ("no pool asked", 1, 0, true, queued),
        ("another asked", 1, 0, false, [[false; 2]; 2]),
        ("encoders", LoadLimits::ENCODERS, 2, false, [[true; 2]; 2]),
    ] {
        for (upkeep, told) in [true, false].into_iter().zip(told) {
            for (before, told) in [members, members | UNLISTED].into_iter().zip(told) {
                load_limits.members[pool].store(before, Relaxed);
                load_limits.staff(pool, None, unasked, upkeep);
                let behind = members | if told { UNLISTED } else { 0 };
                let stands = load_limits.members[pool].load(Relaxed);
                assert_eq!(stands, behind, "{what}, upkeep: {upkeep}");
            }
        }
    }
}

#[test]
fn every_sweep_takes_the_word_off_a_pool_never_asked_beside_one_that_was() {
    for early in [true, false] {
        let (admitted, load_limits) = admitted();
        load_limits.members[0].store(2, Relaxed);
        load_limits.members[1].store(UNLISTED, Relaxed);
        drop(admitted.swept_as(early, &DecisionClock::new(), Instant::now()));
        assert_eq!(load_limits.members[1].load(Relaxed), 0, "early: {early}");
    }
}

#[test]
fn a_pool_that_counted_a_worker_warns_when_replaced_by_an_empty_list() {
    let (_, load_limits) = admitted();
    let mut said = [Said::default()];

    load_limits.members[0].store(2, Relaxed);
    load_limits.counted[0].store(1, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), []);
    assert!(!said[0].is_stale());

    load_limits.members[0].store(1, Relaxed);
    load_limits.counted[0].store(0, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Stale)]);
    assert!(said[0].is_stale());
    assert_eq!(told(&load_limits, &mut said), []);

    load_limits.members[0].store(2, Relaxed);
    load_limits.counted[0].store(1, Relaxed);
    load_limits.latched();
    assert_eq!(told(&load_limits, &mut said), [(0, Edge::Fresh)]);
    assert!(!said[0].is_stale());
}
