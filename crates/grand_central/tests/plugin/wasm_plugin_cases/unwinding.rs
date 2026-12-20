//! Scope cleanup across panics in a decision, a pair, or the plugin itself.

use std::sync::{
    atomic::{AtomicBool, AtomicU32, Ordering},
    Arc,
};

use smg_grand_central::{
    engine::{
        Candidate, Constraints, Engine, PoolFacts, Profile, RequestFacts, Scratch, WeightedScorer,
    },
    plugins::{
        shared::{BreakerSpec, OpenDecisions},
        wasm::{Plugin, Runtime, WasmScorer},
    },
    stages::{Best, LeastRequests, Lifecycle},
};

use crate::{
    bound_clock, decide, facts, load, loaded, made_again, off_cpu_since, pair_decide, pair_engine,
    pick_ids, plugin_profile, pool, runtime, single_engine, spec,
    support::wasm_guest::{self as guest, mode},
    tried, INIT_FRAME, SLOW_CALIBRATION, SLOW_FRAME_MICROS, TRIES,
};

#[derive(Debug)]
struct PanicsAtItsOpen(AtomicBool);

impl smg_grand_central::engine::Filter for PanicsAtItsOpen {
    fn name(&self) -> &'static str {
        "panics-at-its-open"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn smg_grand_central::engine::DecisionScope> {
        Some(self)
    }
}

impl smg_grand_central::engine::DecisionScope for PanicsAtItsOpen {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        assert!(
            !self.0.swap(false, Ordering::Relaxed),
            "this scope's open panics, once"
        );
    }

    fn close(&self) {}
}

/// The engine closes the scopes opened before a panicking open. Left open, the decision would pass
/// its number and budget to the next one, and the plugin that failed it would be bypassed there.
#[test]
fn a_scope_that_panics_at_its_open_leaves_the_threads_next_decision_its_own() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "beside-a-panic",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    // The plugin's scope opens first, then the one that panics: the plugin's open is what a leak
    // would keep.
    let mut profile = plugin_profile(&plugin, None, None, None);
    profile
        .filters
        .push(Box::new(PanicsAtItsOpen(AtomicBool::new(true))));
    let engine = single_engine(profile);
    let candidates = pool(3);
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 3;
    pool_facts.generation = 1;
    // A budget gone on arrival: the plugin fails this decision at its open.
    let mut gone = facts(1);
    gone.budget_micros = 0;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.decide(
            &gone,
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    }));
    assert!(caught.is_err(), "the second scope's open panicked");
    let failed = plugin.stats();
    assert_eq!(failed.budget_gone, 1, "{failed:?}");
    let next = decide(&engine, &candidates, 2);
    let asked = plugin.stats();
    assert_eq!(
        (asked.budget_gone, asked.answered - failed.answered),
        (1, 4),
        "the next decision asked the constructor and the three stages: {asked:?}"
    );
    assert_eq!(
        pick_ids(&next).first(),
        Some(&102),
        "the plugin's pick leads: the least in flight"
    );
}

#[derive(Debug, Default)]
struct ScopeCounts {
    opens: AtomicU32,
    closes: AtomicU32,
}

impl ScopeCounts {
    fn read(&self) -> (u32, u32) {
        (
            self.opens.load(Ordering::Relaxed),
            self.closes.load(Ordering::Relaxed),
        )
    }
}

/// Closing before a successful open panics because no state was stored.
#[derive(Debug)]
struct StoresAtItsOpen {
    counts: Arc<ScopeCounts>,
    stored: AtomicBool,
    panics_once: AtomicBool,
}

impl StoresAtItsOpen {
    fn stage(panics_once: bool) -> (Box<Self>, Arc<ScopeCounts>) {
        let counts = Arc::new(ScopeCounts::default());
        let stage = Box::new(Self {
            counts: Arc::clone(&counts),
            stored: AtomicBool::new(false),
            panics_once: AtomicBool::new(panics_once),
        });
        (stage, counts)
    }
}

impl smg_grand_central::engine::Filter for StoresAtItsOpen {
    fn name(&self) -> &'static str {
        "stores-at-its-open"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn smg_grand_central::engine::DecisionScope> {
        Some(self)
    }
}

impl smg_grand_central::engine::DecisionScope for StoresAtItsOpen {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        self.counts.opens.fetch_add(1, Ordering::Relaxed);
        assert!(
            !self.panics_once.swap(false, Ordering::Relaxed),
            "this scope's open panics before its store, once"
        );
        self.stored.store(true, Ordering::Relaxed);
    }

    fn close(&self) {
        self.counts.closes.fetch_add(1, Ordering::Relaxed);
        assert!(
            self.stored.swap(false, Ordering::Relaxed),
            "a close with nothing stored"
        );
    }
}

/// A scope is closed only if its open returned: not the one that panicked, nor any after it.
/// Closing the panicked one would find nothing stored and panic inside the unwinding.
#[test]
fn a_scope_is_closed_only_after_its_open_returned() {
    let (before, opened_before) = StoresAtItsOpen::stage(false);
    let (panics, panicked) = StoresAtItsOpen::stage(true);
    let (after, never_reached) = StoresAtItsOpen::stage(false);
    let filters: Vec<Box<dyn smg_grand_central::engine::Filter>> = vec![before, panics, after];
    let mut profile = Profile::of("host-scopes".into(), Box::new(Best));
    profile.filters = filters;
    profile.scorers = vec![WeightedScorer::of(Box::new(LeastRequests), 1.0)];
    let engine = single_engine(profile);
    let candidates = pool(3);
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 3;
    pool_facts.generation = 1;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.decide(
            &facts(1),
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    }));
    assert!(
        caught.is_err(),
        "the second scope's panic reached the catch"
    );
    assert_eq!(opened_before.read(), (1, 1), "its open returned: closed");
    assert_eq!(
        panicked.read(),
        (1, 0),
        "its open did not return: not closed"
    );
    assert_eq!(never_reached.read(), (0, 0), "never opened: not closed");
    let next = decide(&engine, &candidates, 2);
    assert!(!pick_ids(&next).is_empty(), "the next decision picks");
    assert_eq!(opened_before.read(), (2, 2));
    assert_eq!(panicked.read(), (2, 1));
    assert_eq!(never_reached.read(), (1, 1));
}

#[derive(Debug)]
struct PanicsAtItsClose {
    counts: Arc<ScopeCounts>,
    panics_once: AtomicBool,
}

impl smg_grand_central::engine::Filter for PanicsAtItsClose {
    fn name(&self) -> &'static str {
        "panics-at-its-close"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn smg_grand_central::engine::DecisionScope> {
        Some(self)
    }
}

impl smg_grand_central::engine::DecisionScope for PanicsAtItsClose {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {
        self.counts.opens.fetch_add(1, Ordering::Relaxed);
    }

    fn close(&self) {
        self.counts.closes.fetch_add(1, Ordering::Relaxed);
        assert!(
            !self.panics_once.swap(false, Ordering::Relaxed),
            "this scope's close panics, once"
        );
    }
}

/// A second panic escaping a close during unwind would abort the process.
#[test]
fn a_close_that_panics_inside_an_opens_unwinding_stops_at_the_engine() {
    let close_counts = Arc::new(ScopeCounts::default());
    let close_panics = Box::new(PanicsAtItsClose {
        counts: Arc::clone(&close_counts),
        panics_once: AtomicBool::new(true),
    });
    let (after_it, closed_after_it) = StoresAtItsOpen::stage(false);
    let (panics, panicked) = StoresAtItsOpen::stage(true);
    let filters: Vec<Box<dyn smg_grand_central::engine::Filter>> =
        vec![close_panics, after_it, panics];
    let mut profile = Profile::of("host-scopes".into(), Box::new(Best));
    profile.filters = filters;
    profile.scorers = vec![WeightedScorer::of(Box::new(LeastRequests), 1.0)];
    let engine = single_engine(profile);
    let candidates = pool(3);
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 3;
    pool_facts.generation = 1;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.decide(
            &facts(1),
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    }));
    let payload = caught.expect_err("the third scope's panic reached the catch");
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this scope's open panics before its store, once"),
        "the open's panic is the one the host sees"
    );
    assert_eq!(
        close_counts.read(),
        (1, 1),
        "closed once, and its close panicked"
    );
    assert_eq!(
        closed_after_it.read(),
        (1, 1),
        "the scope after it is still closed"
    );
    assert_eq!(
        panicked.read(),
        (1, 0),
        "its open did not return: not closed"
    );
    let next = decide(&engine, &candidates, 2);
    assert!(!pick_ids(&next).is_empty(), "the next decision picks");
    assert_eq!(close_counts.read(), (2, 2));
    assert_eq!(closed_after_it.read(), (2, 2));
    assert_eq!(panicked.read(), (2, 1));
}

fn host_profile(filters: Vec<Box<dyn smg_grand_central::engine::Filter>>) -> Profile {
    let mut profile = Profile::of("host-scopes".into(), Box::new(Best));
    profile.filters = filters;
    profile.scorers = vec![WeightedScorer::of(Box::new(LeastRequests), 1.0)];
    profile
}

fn close_panics_once() -> (Box<PanicsAtItsClose>, Arc<ScopeCounts>) {
    let counts = Arc::new(ScopeCounts::default());
    let stage = Box::new(PanicsAtItsClose {
        counts: Arc::clone(&counts),
        panics_once: AtomicBool::new(true),
    });
    (stage, counts)
}

/// Distinct payloads show which close panic the engine resumed.
#[derive(Debug)]
struct ClosePanicsWith(u32, AtomicBool);

impl smg_grand_central::engine::Filter for ClosePanicsWith {
    fn name(&self) -> &'static str {
        "close-panics-with"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn smg_grand_central::engine::DecisionScope> {
        Some(self)
    }
}

impl smg_grand_central::engine::DecisionScope for ClosePanicsWith {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {
        if self.1.swap(false, Ordering::Relaxed) {
            // `resume_unwind` keeps the hook quiet.
            std::panic::resume_unwind(Box::new(self.0));
        }
    }
}

#[derive(Debug)]
struct PanicsAtItsKeep(AtomicBool);

impl smg_grand_central::engine::Filter for PanicsAtItsKeep {
    fn name(&self) -> &'static str {
        "panics-at-its-keep"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        assert!(
            !self.0.swap(false, Ordering::Relaxed),
            "this stage's keep panics, once"
        );
        true
    }
}

fn decide_caught(engine: &Engine) -> Box<dyn std::any::Any + Send> {
    let candidates = pool(3);
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 3;
    pool_facts.generation = 1;
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine.decide(
            &facts(1),
            &pool_facts,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    }))
    .expect_err("the decision panicked")
}

/// On a decision's own way out the first close panic is resumed, but only after the remaining
/// closes run.
#[test]
fn a_close_that_panics_alone_keeps_no_scope_after_it_open() {
    let first = Box::new(ClosePanicsWith(1, AtomicBool::new(true)));
    let (after_it, closed_after_it) = StoresAtItsOpen::stage(false);
    let second = Box::new(ClosePanicsWith(2, AtomicBool::new(true)));
    let engine = single_engine(host_profile(vec![first, after_it, second]));
    let payload = decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<u32>().copied(),
        Some(1),
        "the first close's panic is the one the host sees"
    );
    assert_eq!(
        closed_after_it.read(),
        (1, 1),
        "the scope after the first panic is closed"
    );
    // A clean next decision proves the third scope's one-shot close ran in the first one.
    let next = decide(&engine, &pool(3), 2);
    assert!(!pick_ids(&next).is_empty(), "the next decision picks");
    assert_eq!(closed_after_it.read(), (2, 2));
}

#[test]
fn a_close_that_panics_while_a_stages_panic_unwinds_stops_at_the_engine() {
    let (close_panics, close_counts) = close_panics_once();
    let (after_it, closed_after_it) = StoresAtItsOpen::stage(false);
    let keep_panics = Box::new(PanicsAtItsKeep(AtomicBool::new(true)));
    let engine = single_engine(host_profile(vec![close_panics, after_it, keep_panics]));
    let payload = decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this stage's keep panics, once"),
        "the stage's panic is the one the host sees"
    );
    assert_eq!(
        close_counts.read(),
        (1, 1),
        "closed, and its close panicked"
    );
    assert_eq!(
        closed_after_it.read(),
        (1, 1),
        "the scope after it is still closed"
    );
    let next = decide(&engine, &pool(3), 2);
    assert!(!pick_ids(&next).is_empty(), "the next decision picks");
    assert_eq!(close_counts.read(), (2, 2));
    assert_eq!(closed_after_it.read(), (2, 2));
}

fn pair_decide_caught(engine: &Engine) -> Box<dyn std::any::Any + Send> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pair_decide(engine)))
        .expect_err("the pair decision panicked")
}

/// Prefill opens first, so its decision guard owns cleanup if decode's open panics.
#[test]
fn a_pairs_prefill_close_that_panics_while_its_decode_side_opens_stops_at_the_engine() {
    let (close_panics, close_counts) = close_panics_once();
    let (after_it, closed_after_it) = StoresAtItsOpen::stage(false);
    let (decode_panics, panicked) = StoresAtItsOpen::stage(true);
    let engine = pair_engine(
        vec![
            host_profile(vec![close_panics, after_it]),
            host_profile(vec![decode_panics]),
        ],
        1,
    );
    let payload = pair_decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this scope's open panics before its store, once"),
        "the open's panic is the one the host sees"
    );
    assert_eq!(
        close_counts.read(),
        (1, 1),
        "the prefill scope is closed, and its close panicked"
    );
    assert_eq!(
        closed_after_it.read(),
        (1, 1),
        "the prefill scope after it is still closed"
    );
    assert_eq!(
        panicked.read(),
        (1, 0),
        "its open did not return: not closed"
    );
    let next = pair_decide(&engine);
    assert!(next.pick().is_some(), "the next decision picks");
    assert_eq!(close_counts.read(), (2, 2));
    assert_eq!(closed_after_it.read(), (2, 2));
    assert_eq!(panicked.read(), (2, 1));
}

/// The decode opening guard closes its opened scope before the decision guard closes prefill.
#[test]
fn a_pairs_prefill_close_that_panics_after_a_decode_scope_opened_stops_at_the_engine() {
    let (close_panics, close_counts) = close_panics_once();
    let (after_it, closed_after_it) = StoresAtItsOpen::stage(false);
    let (decode_opened, decode_counts) = StoresAtItsOpen::stage(false);
    let (decode_panics, panicked) = StoresAtItsOpen::stage(true);
    let engine = pair_engine(
        vec![
            host_profile(vec![close_panics, after_it]),
            host_profile(vec![decode_opened, decode_panics]),
        ],
        1,
    );
    let payload = pair_decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this scope's open panics before its store, once"),
        "the open's panic is the one the host sees"
    );
    assert_eq!(
        decode_counts.read(),
        (1, 1),
        "the decode scope that opened is closed, once"
    );
    assert_eq!(
        close_counts.read(),
        (1, 1),
        "the prefill scope is closed, and its close panicked"
    );
    assert_eq!(
        closed_after_it.read(),
        (1, 1),
        "the prefill scope after it is still closed"
    );
    assert_eq!(
        panicked.read(),
        (1, 0),
        "its open did not return: not closed"
    );
    let next = pair_decide(&engine);
    assert!(next.pick().is_some(), "the next decision picks");
    assert_eq!(decode_counts.read(), (2, 2));
    assert_eq!(close_counts.read(), (2, 2));
    assert_eq!(closed_after_it.read(), (2, 2));
    assert_eq!(panicked.read(), (2, 1));
}

/// The decode opening guard catches the decode close panic. The decision guard still closes the
/// prefill side.
#[test]
fn a_pairs_decode_close_that_panics_inside_its_own_opens_unwinding_stops_at_the_engine() {
    let (prefill, prefill_counts) = StoresAtItsOpen::stage(false);
    let (close_panics, close_counts) = close_panics_once();
    let (decode_panics, panicked) = StoresAtItsOpen::stage(true);
    let engine = pair_engine(
        vec![
            host_profile(vec![prefill]),
            host_profile(vec![close_panics, decode_panics]),
        ],
        1,
    );
    let payload = pair_decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this scope's open panics before its store, once"),
        "the open's panic is the one the host sees"
    );
    assert_eq!(
        close_counts.read(),
        (1, 1),
        "the decode scope is closed, and its close panicked"
    );
    assert_eq!(prefill_counts.read(), (1, 1), "the prefill side is closed");
    assert_eq!(
        panicked.read(),
        (1, 0),
        "its open did not return: not closed"
    );
    let next = pair_decide(&engine);
    assert!(next.pick().is_some(), "the next decision picks");
    assert_eq!(close_counts.read(), (2, 2));
    assert_eq!(prefill_counts.read(), (2, 2));
    assert_eq!(panicked.read(), (2, 1));
}

/// Decode closes first, so its panic takes precedence over a prefill close panic.
#[test]
fn a_pairs_prefill_close_that_panics_while_its_decode_sides_close_unwinds_stops_at_the_engine() {
    let (prefill_panics, prefill_counts) = close_panics_once();
    let (after_prefill, closed_after_prefill) = StoresAtItsOpen::stage(false);
    let decode_panics = Box::new(ClosePanicsWith(2, AtomicBool::new(true)));
    let (after_decode, closed_after_decode) = StoresAtItsOpen::stage(false);
    let engine = pair_engine(
        vec![
            host_profile(vec![prefill_panics, after_prefill]),
            host_profile(vec![decode_panics, after_decode]),
        ],
        1,
    );
    let payload = pair_decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<u32>().copied(),
        Some(2),
        "the decode close's panic is the one the host sees"
    );
    assert_eq!(
        closed_after_decode.read(),
        (1, 1),
        "the decode scope after the close that panicked is closed"
    );
    assert_eq!(
        prefill_counts.read(),
        (1, 1),
        "the prefill scope is closed, and its close panicked"
    );
    assert_eq!(
        closed_after_prefill.read(),
        (1, 1),
        "the prefill scope after it is still closed"
    );
    let next = pair_decide(&engine);
    assert!(next.pick().is_some(), "the next decision picks");
    assert_eq!(closed_after_decode.read(), (2, 2));
    assert_eq!(prefill_counts.read(), (2, 2));
    assert_eq!(closed_after_prefill.read(), (2, 2));
}

/// A panic payload whose drop panics with another: a count (`.0`) of more `DropPanics`, then
/// a `&str`.
struct DropPanics(u8);

impl Drop for DropPanics {
    fn drop(&mut self) {
        match self.0 {
            0 => std::panic::resume_unwind(Box::new("this payload's drop panics")),
            more => std::panic::resume_unwind(Box::new(DropPanics(more - 1))),
        }
    }
}

#[derive(Debug)]
struct ClosePanicsWithADrop(AtomicBool);

impl smg_grand_central::engine::Filter for ClosePanicsWithADrop {
    fn name(&self) -> &'static str {
        "close-panics-with-a-drop"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn smg_grand_central::engine::DecisionScope> {
        Some(self)
    }
}

impl smg_grand_central::engine::DecisionScope for ClosePanicsWithADrop {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {
        if self.0.swap(false, Ordering::Relaxed) {
            std::panic::resume_unwind(Box::new(DropPanics(1)));
        }
    }
}

/// A suppressed payload's drop panics, and so does the drop of the payload that panic carries.
/// Neither may escape: inside an unwinding it would abort, and on a decision's own way out it
/// would replace the first panic and leave the scopes after it open.
#[test]
fn a_caught_payload_whose_drop_panics_stops_at_the_engine() {
    let with_a_drop = Box::new(ClosePanicsWithADrop(AtomicBool::new(true)));
    let (after_it, closed_after_it) = StoresAtItsOpen::stage(false);
    let (open_panics, _) = StoresAtItsOpen::stage(true);
    let engine = single_engine(host_profile(vec![with_a_drop, after_it, open_panics]));
    let payload = decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this scope's open panics before its store, once")
    );
    assert_eq!(closed_after_it.read(), (1, 1), "inside an open's unwinding");

    let with_a_drop = Box::new(ClosePanicsWithADrop(AtomicBool::new(true)));
    let (after_it, closed_after_it) = StoresAtItsOpen::stage(false);
    let keep_panics = Box::new(PanicsAtItsKeep(AtomicBool::new(true)));
    let engine = single_engine(host_profile(vec![with_a_drop, after_it, keep_panics]));
    let payload = decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this stage's keep panics, once")
    );
    assert_eq!(closed_after_it.read(), (1, 1), "inside a stage's unwinding");

    let first = Box::new(ClosePanicsWith(1, AtomicBool::new(true)));
    let with_a_drop = Box::new(ClosePanicsWithADrop(AtomicBool::new(true)));
    let (after_it, closed_after_it) = StoresAtItsOpen::stage(false);
    let engine = single_engine(host_profile(vec![first, with_a_drop, after_it]));
    let payload = decide_caught(&engine);
    assert_eq!(payload.downcast_ref::<u32>().copied(), Some(1));
    assert_eq!(
        closed_after_it.read(),
        (1, 1),
        "on a decision's own way out"
    );
}

struct CountsItsDrop(Arc<AtomicU32>);

impl Drop for CountsItsDrop {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Debug)]
struct ClosePanicsWithACount(AtomicBool, Arc<AtomicU32>);

impl ClosePanicsWithACount {
    fn stage() -> (Box<Self>, Arc<AtomicU32>) {
        let drops = Arc::new(AtomicU32::new(0));
        let stage = Box::new(Self(AtomicBool::new(true), Arc::clone(&drops)));
        (stage, drops)
    }
}

impl smg_grand_central::engine::Filter for ClosePanicsWithACount {
    fn name(&self) -> &'static str {
        "close-panics-with-a-count"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        true
    }

    fn scope(&self) -> Option<&dyn smg_grand_central::engine::DecisionScope> {
        Some(self)
    }
}

impl smg_grand_central::engine::DecisionScope for ClosePanicsWithACount {
    fn open(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &PoolFacts<'_>) {}

    fn close(&self) {
        if self.0.swap(false, Ordering::Relaxed) {
            std::panic::resume_unwind(Box::new(CountsItsDrop(Arc::clone(&self.1))));
        }
    }
}

/// Forgetting a suppressed close payload would leak one allocation per recurring fault.
#[test]
fn a_caught_payload_the_engine_does_not_resume_is_freed() {
    let (with_a_count, drops) = ClosePanicsWithACount::stage();
    let (open_panics, _) = StoresAtItsOpen::stage(true);
    let engine = single_engine(host_profile(vec![with_a_count, open_panics]));
    let payload = decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this scope's open panics before its store, once")
    );
    assert_eq!(
        drops.load(Ordering::Relaxed),
        1,
        "inside an open's unwinding"
    );

    let (with_a_count, drops) = ClosePanicsWithACount::stage();
    let keep_panics = Box::new(PanicsAtItsKeep(AtomicBool::new(true)));
    let engine = single_engine(host_profile(vec![with_a_count, keep_panics]));
    let payload = decide_caught(&engine);
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("this stage's keep panics, once")
    );
    assert_eq!(
        drops.load(Ordering::Relaxed),
        1,
        "inside a stage's unwinding"
    );

    let first = Box::new(ClosePanicsWith(1, AtomicBool::new(true)));
    let (with_a_count, drops) = ClosePanicsWithACount::stage();
    let engine = single_engine(host_profile(vec![first, with_a_count]));
    let payload = decide_caught(&engine);
    assert_eq!(payload.downcast_ref::<u32>().copied(), Some(1));
    assert_eq!(
        drops.load(Ordering::Relaxed),
        1,
        "on a decision's own way out"
    );
}

/// The engine closes no scope whose open did not return, so a plugin's open that stops half-way
/// undoes its phase mark and its count of the decision itself. Left half-open, the phase would
/// read as open to the next decision, and that one would ask the plugin nothing.
#[test]
fn a_plugins_open_that_stops_half_way_undoes_itself() {
    let clock_panics = Arc::new(AtomicBool::new(false));
    let told = Arc::clone(&clock_panics);
    let runtime = Arc::new(
        Runtime::with_clock(&OpenDecisions::new(), move || {
            assert!(
                !told.swap(false, Ordering::Relaxed),
                "the host's clock panics, once"
            );
            1_000_000
        })
        .expect("a runtime"),
    );
    let plugin = load(
        &runtime,
        "half-open",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let engine = single_engine(plugin_profile(&plugin, None, None, None));
    let candidates = pool(3);
    // Warm the slot before arming the clock so the panic isolates the open.
    let first = decide(&engine, &candidates, 1);
    assert_eq!(pick_ids(&first).first(), Some(&102));
    let before = plugin.stats();
    clock_panics.store(true, Ordering::Relaxed);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decide(&engine, &candidates, 2)
    }));
    assert!(caught.is_err(), "the plugin's open panicked at the clock");
    assert_eq!(
        plugin.stats().answered,
        before.answered,
        "the open stopped before any call"
    );
    let next = decide(&engine, &candidates, 3);
    let asked = plugin.stats();
    assert_eq!(
        asked.answered - before.answered,
        4,
        "the next decision asked the constructor and the three stages: {asked:?}"
    );
    assert_eq!(
        pick_ids(&next).first(),
        Some(&102),
        "the plugin's pick leads: the least in flight"
    );
}

#[derive(Debug, Default)]
struct PastThePick {
    armed: AtomicBool,
    /// Set by the armed pick: the deciding thread's next clock read is the close's.
    picked: AtomicBool,
}

#[derive(Debug)]
struct TellsThePick(Arc<PastThePick>);

impl Lifecycle for TellsThePick {}

impl smg_grand_central::engine::Picker for TellsThePick {
    fn name(&self) -> &'static str {
        "tells-the-pick"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: smg_grand_central::engine::TieBand,
        out: &mut smg_grand_central::engine::Targets,
    ) {
        if self.0.armed.load(Ordering::Relaxed) {
            self.0.picked.store(true, Ordering::Relaxed);
        }
        smg_grand_central::engine::Picker::pick(&Best, facts, candidates, kept, scores, band, out);
    }
}

/// A close gives up its phases and its count of the decision before any guest destructor runs, and
/// a walk that does not return forgets the slot it marked for rebuild. Any of the three left
/// undone would make a later decision ask the plugin nothing.
#[test]
fn a_plugins_close_that_stops_half_way_leaves_its_scope_closed() {
    const LATER: u64 = 8;
    let mut made = 0;
    loop {
        made += 1;
        let shared = Arc::new(PastThePick::default());
        let told = Arc::clone(&shared);
        let deciding = std::thread::current().id();
        let runtime = Arc::new(
            Runtime::with_clock(&OpenDecisions::new(), move || {
                assert!(
                    std::thread::current().id() != deciding
                        || !told.picked.swap(false, Ordering::Relaxed),
                    "the host's clock panics inside a close"
                );
                1_000_000
            })
            .expect("a runtime"),
        );
        // An endless destructor fill exhausts its 100 units of fuel at this
        // calibration. Reporting that fault reads the host clock inside close.
        let mut filler = spec(
            &format!("half-closed-{made}"),
            guest::record_guest(),
            mode::FILL_IN_DESTRUCTOR,
        );
        filler.fuel_per_micro = SLOW_CALIBRATION;
        filler.budget_micros = SLOW_FRAME_MICROS;
        // Every decision's destructor runs out: set the failure rule out of reach, so an open
        // breaker cannot make later decisions ask nothing.
        filler.breaker = BreakerSpec::default();
        filler.breaker.failures = u32::MAX;
        let plugin = loaded(&runtime, filler);
        // Bound at two stages, the engine would close this set twice, and the second close would
        // forget what the first left open.
        let mut profile = Profile::of(
            "one-stage".into(),
            Box::new(TellsThePick(Arc::clone(&shared))),
        );
        profile.filters = vec![];
        profile.scorers = vec![WeightedScorer::of(
            Box::new(WasmScorer::new(plugin.bind(), None)),
            1.0,
        )];
        let engine = single_engine(profile);
        let candidates = pool(3);
        shared.armed.store(true, Ordering::Relaxed);
        let stopped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            decide(&engine, &candidates, 1)
        }));
        shared.armed.store(false, Ordering::Relaxed);
        shared.picked.store(false, Ordering::Relaxed);
        assert!(
            stopped.is_err(),
            "the plugin's close panicked at the clock: {:?}",
            plugin.stats()
        );
        // A leaked phase makes the next decision ask nothing. A leaked count merges the later
        // decisions into one: the first fails in its destructor, so the second asks nothing.
        let mut silent = None;
        let mut before_it = std::time::Duration::ZERO;
        for later in 0..LATER {
            let answered = plugin.stats().answered;
            let (wall, cpu) = (std::time::Instant::now(), bound_clock());
            decide(&engine, &candidates, 2 + later);
            let off_the_cpu = off_cpu_since(wall, cpu);
            if plugin.stats().answered == answered {
                silent = Some((later, off_the_cpu.max(before_it)));
                break;
            }
            before_it = off_the_cpu;
        }
        let Some((later, off_the_cpu)) = silent else {
            break;
        };
        // A decision's `init` runs under the init frame on the wall clock when the close before
        // it could not rebuild. A try where a decision asked nothing, with its thread or the
        // previous decision's off the CPU half that frame, is made again, up to `TRIES`: the
        // last try fails on it.
        assert!(
            off_the_cpu >= INIT_FRAME / 2 && made < TRIES,
            "every later decision asks the plugin as a decision of its own: decision {later} after the stop asked nothing (try {made}, a thread off the CPU {off_the_cpu:?}): {:?}",
            plugin.stats()
        );
        made_again(
            "a close that stops half-way",
            &format!(
                "decision {later} after the stop asked nothing with a thread off the CPU {off_the_cpu:?}"
            ),
        );
    }
}

/// Undo reuses the close path. A panic there must not escape: the open's panic is the one the host
/// sees, and a second panic inside that unwinding would abort the process.
#[test]
fn an_undo_that_panics_inside_its_opens_unwinding_stops_at_the_plugin() {
    tried(an_undo_that_panics_inside_its_opens_unwinding_stops_at_the_plugin_in_a_try);
}

/// A stopped undo leaves the slot empty, so the next decision's `init` runs under the init frame
/// on the wall clock, and a hold of the runner can end it.
fn an_undo_that_panics_inside_its_opens_unwinding_stops_at_the_plugin_in_a_try(made: u32) -> bool {
    const CASE: &str = "an undo that panics inside its open's unwinding";
    let clock_panics = Arc::new(AtomicBool::new(true));
    let told = Arc::clone(&clock_panics);
    let loaded: Arc<std::sync::OnceLock<std::sync::Weak<Plugin>>> = Arc::default();
    let seen = Arc::clone(&loaded);
    let runtime = Arc::new(
        Runtime::with_clock(&OpenDecisions::new(), move || {
            // The trap drops the slot, so this clock can panic both when open
            // reports the trap and when its undo tries to rebuild.
            let trapped = seen
                .get()
                .and_then(std::sync::Weak::upgrade)
                .is_some_and(|plugin| plugin.stats().traps > 0);
            assert!(
                !(trapped && told.load(Ordering::Relaxed)),
                "the host's clock panics"
            );
            1_000_000
        })
        .expect("a runtime"),
    );
    let plugin = load(
        &runtime,
        "undo-panics",
        guest::record_guest(),
        mode::TRAP_IN_CONSTRUCTOR,
    );
    loaded
        .set(Arc::downgrade(&plugin))
        .expect("the plugin is set once");
    let engine = single_engine(plugin_profile(&plugin, None, None, None));
    let candidates = pool(3);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decide(&engine, &candidates, 1)
    }));
    let payload = caught.expect_err("the clock's panic inside the open reached the catch");
    assert_eq!(
        payload.downcast_ref::<&str>().copied(),
        Some("the host's clock panics"),
        "the open's panic is the one the host sees"
    );
    assert_eq!(plugin.stats().traps, 1, "the constructor trapped once");
    // Disable the clock fault so the next trap proves the plugin was asked.
    clock_panics.store(false, Ordering::Relaxed);
    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
    let next = decide(&engine, &candidates, 2);
    let held = off_cpu_since(wall, cpu);
    if plugin.stats().traps != 2 && held >= INIT_FRAME / 2 && made < TRIES {
        made_again(
            CASE,
            "the next decision's thread was off the CPU half the init frame, the bound of its cold slot's init",
        );
        return false;
    }
    assert!(!pick_ids(&next).is_empty(), "the next decision picks");
    assert_eq!(
        plugin.stats().traps,
        2,
        "the next decision asked the plugin"
    );
    true
}
