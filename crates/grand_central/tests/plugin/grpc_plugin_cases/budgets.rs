//! A request with no stated budget shows stages `u32::MAX`. A plugin with no stated
//! budget uses `FrameBudget::DEFAULT_MICROS`.
//!
//! A miss counts as a plugin failure only under its own bound, with the I/O thread seen
//! running during a flight longer than its 4 ms promise. The bound is the plugin's if it
//! got its whole frame or its own prior spend plus this grant reaches the decision budget.
//! Other misses count as decision budget spent. Under the plugin's own bound, a grant of
//! 4 ms or less leaves a miss unread unless the witness saw an I/O stall.
//!
//! I/O stalls belong to the host and exclude both answers and misses from latency samples.
//! Otherwise a miss contributes its grant and an answer its full flight, even if it arrived
//! past the deadline but before the deciding thread looked. Each sample measures this time
//! against the plugin's full frames, capped together at the decision budget.
//!
//! The first check is at 64 samples. A median above 50% or a second-slowest sample above
//! 100% marks the window slow. Setting `failures` to `u32::MAX` keeps the default threshold
//! of five failures from opening the breaker first.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use smg_grand_central::{
    engine::{
        Candidate, Constraints, Decision, DecisionScope, Filter, Picker, Profile, RequestFacts,
        Scorer, ShedReason, Targets, TieBand, WeightedScorer,
    },
    plugins::{
        grpc::{GrpcFilter, GrpcScorer, Plugin, Runtime},
        shared::{BreakerSpec, Failure, FrameBudget, OpenDecisions},
    },
    stages::{Best, Healthy, LeastRequests, Lifecycle},
};

use crate::{
    decide, decide_short, decide_until_judged, decide_with, excused, facts, filter_then_picker,
    lead, load, made_again, pool, profile, profile_of, runtime, single_engine, spec,
    support::{
        grpc_plugin::{eventually, Behaviour, TestPlugin, ALL, FILTER, PICK, SCORE},
        said::{openings, said},
    },
    Wakes, BUDGET_MICROS, SHORT_MICROS,
};

#[test]
fn a_missed_deadline_under_the_plugins_own_bound_is_one_failure_of_its_decision() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::Silent);
    let runtime = runtime();
    let mut spec = spec(&served, "silent");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = 1;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let started = Instant::now();
    assert_eq!(
        lead(&decide_short(&engine, &pool(4), 1)),
        Some(103),
        "the fallbacks decide"
    );
    assert!(
        started.elapsed() >= Duration::from_micros(u64::from(SHORT_MICROS)),
        "the first stage waited out the frame's deadline"
    );
    assert!(eventually(|| served.frames() == 1));
    assert_eq!(
        served.seen().frames[0].budget_micros,
        SHORT_MICROS,
        "the deadline the frame named"
    );
    let mut short = facts(1);
    short.budget_micros = SHORT_MICROS;
    decide_until_judged(&engine, &plugin, &short, &pool(4), 1);
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.missed - stats.stalls,
            stats.own_misses,
            stats.unread,
            stats.answered
        ),
        (1, 1, 0, 0),
        "{stats:?}"
    );
    assert_eq!(
        stats.budget_spent, stats.stalls,
        "a miss of its own is not the decision's budget spent: {stats:?}"
    );
    assert_eq!(
        (stats.invalid, stats.failed_streams, stats.breaker_opens),
        (0, 0, 1),
        "the miss is the plugin's failure: {stats:?}"
    );
}

/// The engine asks a shadow profile's plugin only if the request has its frame left.
#[test]
fn a_bound_plugin_states_the_frame_its_row_states_or_the_default_one() {
    let runtime = runtime();
    let served = TestPlugin::serve();
    let stated = load(&runtime, &served, "framed");
    assert_eq!(DecisionScope::frame_micros(&*stated.bind()), BUDGET_MICROS);
    let served = TestPlugin::serve();
    let mut unset = spec(&served, "unframed");
    unset.budget_micros = 0;
    let unset = Plugin::load(&runtime, unset).expect("the plugin loads");
    let default = FrameBudget::DEFAULT_MICROS;
    assert_eq!(DecisionScope::frame_micros(&*unset.bind()), default);
}

#[test]
fn a_plugin_with_no_budget_is_waited_for_the_default_frame_under_a_request_with_none() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::Silent);
    let runtime = runtime();
    let mut unset = spec(&served, "unbudgeted");
    unset.budget_micros = 0;
    let plugin = Plugin::load(&runtime, unset).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let mut widest = facts(1);
    widest.budget_micros = u32::MAX;
    let default = FrameBudget::DEFAULT_MICROS;
    let started = Instant::now();
    assert_eq!(
        lead(&decide_with(&engine, &widest, &pool(4))),
        Some(103),
        "the fallbacks decide"
    );
    let waited = started.elapsed();
    assert!(
        waited >= Duration::from_micros(u64::from(default)),
        "the first stage waited out the default frame: {waited:?}"
    );
    assert!(
        waited < Duration::from_micros(u64::from(BUDGET_MICROS)),
        "and nothing like a request's budget: {waited:?}"
    );
    assert!(eventually(|| served.frames() == 1));
    let seen = served.seen();
    let frame = &seen.frames[0];
    assert_eq!(frame.budget_micros, default, "the deadline the frame named");
    assert_eq!(
        frame.request.as_ref().map(|request| request.budget_micros),
        Some(u32::MAX),
        "the request's own budget, as a stage is shown it"
    );
    decide_until_judged(&engine, &plugin, &widest, &pool(4), 1);
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.missed - stats.stalls,
            stats.own_misses,
            stats.unread,
            stats.answered
        ),
        (1, 1, 0, 0),
        "the missed default frame is the plugin's own: {stats:?}"
    );
    assert_eq!(
        stats.budget_spent, stats.stalls,
        "no budget of the request's was spent: {stats:?}"
    );
}

#[test]
fn a_plugin_that_misses_every_deadline_opens_its_breaker_through_the_latency_sample() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::Silent);
    let runtime = runtime();
    let plugin = load(&runtime, &served, "always-late");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    let mut quick = facts(1);
    quick.budget_micros = 2_000;
    // Each sampled miss uses the full 2 ms, too short to count as a plugin failure.
    decide_until_judged(&engine, &plugin, &quick, &candidates, 64);
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.missed - stats.stalls,
            stats.breaker_opens,
            stats.bypassed
        ),
        (64, 1, 0),
        "{stats:?}"
    );
    assert_eq!(
        (stats.own_misses, stats.unread),
        (0, stats.missed - stats.stalls),
        "{stats:?}"
    );
    assert!(matches!(
        decide_with(&engine, &quick, &candidates),
        Decision::Pick(_)
    ));
    let after = plugin.stats();
    assert_eq!(
        (after.missed, after.bypassed),
        (stats.missed, 1),
        "inside the cool-down the plugin is not asked"
    );
}

/// Even with the widest request budget, latency is measured against the plugin's own frames.
#[test]
fn a_plugin_that_misses_every_deadline_of_its_own_is_judged_under_a_request_with_no_budget() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::Silent);
    let runtime = runtime();
    let mut tight = spec(&served, "always-late-of-its-own");
    tight.budget_micros = 2_000;
    let plugin = Plugin::load(&runtime, tight).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    let mut widest = facts(1);
    widest.budget_micros = u32::MAX;
    decide_until_judged(&engine, &plugin, &widest, &candidates, 64);
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.missed - stats.stalls,
            stats.breaker_opens,
            stats.bypassed
        ),
        (64, 1, 0),
        "{stats:?}"
    );
    assert_eq!(
        (stats.own_misses, stats.unread),
        (0, stats.missed - stats.stalls),
        "the ring alone judged these: {stats:?}"
    );
    assert!(matches!(
        decide_with(&engine, &widest, &candidates),
        Decision::Pick(_)
    ));
    let after = plugin.stats();
    assert_eq!(
        (after.missed, after.bypassed),
        (stats.missed, 1),
        "inside the cool-down the plugin is not asked"
    );
}

#[test]
fn a_plugin_that_answers_past_half_the_budget_opens_its_breaker_through_the_latency_sample() {
    let served = TestPlugin::serve();
    // Host load can turn a slow answer into a miss. Either exceeds half a frame if sampled.
    served.script(|s| s.delay = Duration::from_millis(6));
    let runtime = runtime();
    let mut spec = spec(&served, "slow-answers");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = u32::MAX;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    let mut tight = facts(1);
    tight.budget_micros = 10_000;
    decide_until_judged(&engine, &plugin, &tight, &candidates, 64);
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.answered + stats.missed - stats.stalls,
            stats.breaker_opens,
            stats.bypassed
        ),
        (64, 1, 0),
        "an answer in time is still judged by its round trip: {stats:?}"
    );
}

/// Without the stall witness, each hold spanning send to deadline would add a full-frame sample.
#[test]
fn frames_missed_across_a_hold_of_the_io_thread_are_the_hosts_and_open_nothing() {
    const HOLD: Duration = Duration::from_millis(25);
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "held-io");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    let mut tight = facts(1);
    tight.budget_micros = 10_000;
    let mut rounds = 0_u64;
    let more = |rounds: u64| {
        let stats = plugin.stats();
        stats.stalls < 64 && stats.breaker_opens == 0 && rounds < 96
    };
    while more(rounds) {
        rounds += 1;
        runtime.hold_io(HOLD);
        assert!(matches!(
            decide_with(&engine, &tight, &candidates),
            Decision::Pick(_)
        ));
        // Drain the answer before the next hold. A delayed send can still get a timely answer.
        assert!(
            eventually(|| {
                let stats = plugin.stats();
                stats.late_answers + stats.answered == rounds
            }),
            "round {rounds}: {:?}",
            plugin.stats()
        );
    }
    let stats = plugin.stats();
    assert_eq!(
        (stats.stalls, stats.breaker_opens, stats.bypassed),
        (64, 0, 0),
        "after {rounds} rounds: {stats:?}"
    );
    assert_eq!(
        stats.missed + stats.answered,
        rounds,
        "every frame left and was judged: {stats:?}"
    );
}

/// Counting the hold would put the median above half the budget.
#[test]
fn answers_that_cross_a_hold_of_the_io_thread_are_used_and_are_no_sample() {
    const HOLD: Duration = Duration::from_millis(20);
    let served = TestPlugin::serve();
    // Row 0, which no built-in stage would leave: the answer is seen used.
    served.behave(Behaviour::KeepFirst);
    let runtime = runtime();
    let plugin = load(&runtime, &served, "held-answers");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    let mut snug = facts(1);
    snug.budget_micros = 36_000;
    let mut used = 0_u64;
    for round in 1..=64_u64 {
        runtime.hold_io(HOLD);
        let decision = decide_with(&engine, &snug, &candidates);
        // A miss across the hold still counts as a stall when the fallback picks.
        used += u64::from(lead(&decision) == Some(100));
        assert!(
            eventually(|| {
                let stats = plugin.stats();
                stats.answered + stats.late_answers == round
            }),
            "round {round}: {:?}",
            plugin.stats()
        );
    }
    let stats = plugin.stats();
    assert_eq!(
        (stats.answered, stats.breaker_opens, stats.bypassed),
        (used, 0, 0),
        "every answer in time is used and none is a slow sample: {stats:?}"
    );
    assert_eq!(stats.answered + stats.missed, 64, "{stats:?}");
    assert!(
        used >= 48 && stats.stalls >= 60,
        "the held round trips are stalls, but for a frame this thread sent late: {stats:?}"
    );
}

/// One slow answer without an I/O stall suffices. Only `Wakes` can excuse 50 stalled rounds.
#[test]
fn a_slow_answer_on_a_thread_seen_running_is_the_plugins_time() {
    const CASE: &str = "a slow answer on a thread seen running";
    let served = TestPlugin::serve();
    // Three times the I/O thread's promise before each answer.
    served.script(|s| s.delay = Duration::from_millis(12));
    let runtime = runtime();
    let plugin = load(&runtime, &served, "slow-not-stalled");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    let (mut rounds, mut wakes) = (0, Wakes::default());
    loop {
        rounds += 1;
        assert!(matches!(decide(&engine, &candidates, 1), Decision::Pick(_)));
        let stats = plugin.stats();
        if stats.answered > stats.stalls {
            break;
        }
        wakes.tick();
        if rounds == 50 && wakes.of_a_held_runner() {
            excused(
                CASE,
                &format!(
                    "every slow answer of {rounds} rounds read as a stall on a runner that held this thread too: {wakes:?}, {stats:?}"
                ),
            );
            break;
        }
        assert!(
            rounds < 50,
            "every slow answer read as a stall, on a runner that did not hold this thread ({wakes:?}): {stats:?}"
        );
    }
}

/// Sampling the wait would add the deciding thread's wake delay to each miss's grant.
#[test]
fn two_missed_frames_in_a_window_of_fast_answers_do_not_open_by_the_tail() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let mut spec = spec(&served, "two-misses");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = u32::MAX;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    let mut short = facts(1);
    short.budget_micros = SHORT_MICROS;
    served.behave(Behaviour::Silent);
    decide_until_judged(&engine, &plugin, &short, &candidates, 2);
    served.behave(Behaviour::Honest);
    decide_until_judged(&engine, &plugin, &short, &candidates, 64);
    // Stalls include answered frames, so subtracting them from misses can hide a miss.
    let stats = plugin.stats();
    assert_eq!(
        (stats.own_misses >= 2, stats.breaker_opens),
        (true, 0),
        "{stats:?}"
    );
}

/// Holds the deciding thread once, in milliseconds, while a frame sent at open is in flight.
#[derive(Debug)]
struct HoldsTheThread(Arc<AtomicU64>);

impl Filter for HoldsTheThread {
    fn name(&self) -> &'static str {
        "holds-the-thread"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        let hold = self.0.swap(0, Ordering::Relaxed);
        if hold != 0 {
            std::thread::sleep(Duration::from_millis(hold));
        }
        true
    }
}

/// A miss means the thread timed out without a reply. A late reply found at first read is usable.
#[test]
fn late_answers_the_thread_finds_without_waiting_are_used_and_sampled_at_their_flight() {
    said();
    let served = TestPlugin::serve();
    served.behave(Behaviour::KeepFirst);
    let runtime = runtime();
    let mut spec = spec(&served, "late-answers");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = u32::MAX;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let hold = Arc::new(AtomicU64::new(0));
    // Run the hold before the plugin's filter so the answer can arrive before the read.
    let mut held = profile(&plugin, ALL);
    held.filters
        .insert(0, Box::new(HoldsTheThread(Arc::clone(&hold))));
    let engine = single_engine(held);
    let candidates = pool(4);
    let mut short = facts(1);
    short.budget_micros = SHORT_MICROS;
    // Delay the answer by three budgets and the read by ten.
    served.script(|s| s.delay = Duration::from_millis(60));
    let mut late = 0;
    for _ in 0..16 {
        if late == 2 {
            break;
        }
        let before = plugin.stats();
        hold.store(200, Ordering::Relaxed);
        let decision = decide_with(&engine, &short, &candidates);
        let after = plugin.stats();
        if after.stalls != before.stalls || after.missed != before.missed {
            made_again(
                "late answers",
                "the host held the answer past the thread's hold, or held its I/O thread",
            );
            continue;
        }
        assert_eq!(lead(&decision), Some(100), "the late answer is used");
        assert_eq!(after.answered - before.answered, 1, "{after:?}");
        late += 1;
    }
    assert_eq!(late, 2, "two late answers were read: {:?}", plugin.stats());
    served.script(|s| s.delay = Duration::ZERO);
    decide_until_judged(&engine, &plugin, &short, &candidates, 64);
    let stats = plugin.stats();
    assert_eq!(
        stats.breaker_opens, 1,
        "two flights past the budget are the window's tail: {stats:?}"
    );
    let opened = openings("late-answers");
    assert!(
        opened.len() == 1 && opened[0].contains("rule=\"latency\""),
        "{opened:?}"
    );
}

/// When the filter draws its quarter, the picker cannot have spent the budget alone.
#[test]
fn a_miss_under_the_remainders_clamp_is_the_decisions_budget_spent_and_no_failure() {
    let silent = TestPlugin::serve();
    silent.behave(Behaviour::Silent);
    let mute = TestPlugin::serve();
    mute.behave(Behaviour::Silent);
    let runtime = runtime();
    let mut quarter = spec(&silent, "silent-filter");
    quarter.budget_micros = SHORT_MICROS / 4;
    quarter.breaker = BreakerSpec::default();
    quarter.breaker.failures = u32::MAX;
    let filter = Plugin::load(&runtime, quarter).expect("the plugin loads");
    let mut clamped = spec(&mute, "clamped-picker");
    clamped.breaker = BreakerSpec::default();
    clamped.breaker.failures = 1;
    let picker = Plugin::load(&runtime, clamped).expect("the plugin loads");
    let engine = single_engine(filter_then_picker(&filter, &picker));
    let mut short = facts(1);
    short.budget_micros = SHORT_MICROS;
    // The remaining three quarters still exceed the I/O thread's promise.
    decide_until_judged(&engine, &picker, &short, &pool(4), 1);
    let stats = picker.stats();
    assert_eq!(
        (
            stats.missed - stats.stalls,
            stats.own_misses,
            stats.unread,
            stats.breaker_opens
        ),
        (1, 0, 0, 0),
        "{stats:?}"
    );
    assert_eq!(stats.budget_spent, stats.missed, "{stats:?}");
}

/// Each filter tries to send at open, before the first wait.
fn filters_of(plugins: &[&Arc<Plugin>]) -> Profile {
    let mut profile = Profile::of("filters".into(), Box::new(Best));
    profile.filters = plugins
        .iter()
        .map(|plugin| {
            let healthy: Option<Box<dyn Filter>> = Some(Box::new(Healthy));
            Box::new(GrpcFilter::new(plugin.bind(), healthy)) as Box<dyn Filter>
        })
        .collect();
    profile.scorers = vec![WeightedScorer::of(Box::new(LeastRequests), 1.0)];
    profile
}

/// Six overlapping 10.5 ms misses spend 60 ms in about 10.5 ms, cutting the last wait short.
/// The window reads slow above a median of 30 ms, so a busy runner can wake the thread 19 ms late.
#[test]
fn a_wait_the_remainder_ended_first_is_the_decisions_spend_at_what_the_frame_was_given() {
    const DECISION_MICROS: u32 = 60_000;
    const FRONTS: u32 = 6;
    const FRONT_MICROS: u32 = 10_500;
    const { assert!(FRONTS * FRONT_MICROS > DECISION_MICROS) };

    let runtime = runtime();
    let fronts: Vec<TestPlugin> = (0..FRONTS).map(|_| TestPlugin::serve()).collect();
    let front: Vec<Arc<Plugin>> = fronts
        .iter()
        .enumerate()
        .map(|(i, served)| {
            served.behave(Behaviour::Silent);
            // Full-frame misses can open on latency. Zero cooldown keeps the filters in play.
            let mut spec = spec(served, &format!("front-{i}"));
            spec.budget_micros = FRONT_MICROS;
            spec.breaker = BreakerSpec::default();
            spec.breaker.failures = u32::MAX;
            spec.breaker.cooldown_micros = 0;
            Plugin::load(&runtime, spec).expect("the plugin loads")
        })
        .collect();
    let served = TestPlugin::serve();
    served.behave(Behaviour::Silent);
    let last = load(&runtime, &served, "starved");
    let plugins: Vec<&Arc<Plugin>> = front.iter().chain([&last]).collect();
    let engine = single_engine(filters_of(&plugins));
    let candidates = pool(4);
    let mut short = facts(1);
    short.budget_micros = DECISION_MICROS;
    // A held I/O thread can fill the window. Refusals cost microseconds and add no
    // sample, so a round limit could expire before the thread runs again.
    let started = Instant::now();
    let mut rounds = 0_u32;
    let mut quickest = Duration::MAX;
    loop {
        let stats = last.stats();
        let waited = stats.missed - stats.stalls;
        if waited >= 64 || stats.breaker_opens != 0 {
            break;
        }
        rounds += 1;
        assert!(
            started.elapsed() < Duration::from_secs(60),
            "the frames do not leave: {stats:?}"
        );
        let round = Instant::now();
        assert!(matches!(
            decide_with(&engine, &short, &candidates),
            Decision::Pick(_)
        ));
        let took = round.elapsed();
        let stats = last.stats();
        if stats.missed - stats.stalls > waited {
            quickest = quickest.min(took);
        }
    }
    // When the remainder ends the wait, only about 10.5 ms of the 60 ms sent should
    // enter the sample. Charging all 60 ms would make the window read slow.
    assert!(
        quickest < Duration::from_micros(u64::from(DECISION_MICROS) / 4 * 3),
        "a wait outlasts what its decision had left: the quickest of {rounds} rounds took {quickest:?}"
    );
    let stats = last.stats();
    assert_eq!(
        (stats.unread, stats.breaker_opens, stats.bypassed),
        (0, 0, 0),
        "after {rounds} rounds: {stats:?}"
    );
    assert_eq!(
        stats.budget_spent + stats.own_misses,
        stats.missed,
        "{stats:?}"
    );
    assert!(
        stats.own_misses <= 2,
        "a wait the remainder ended is not the plugin's own: {stats:?}"
    );
}

/// The picker's last quarter would look like a full frame if measured against the clamped send.
#[test]
fn a_frame_sent_under_the_rest_is_read_against_its_plugins_whole_frame() {
    let silent = TestPlugin::serve();
    silent.behave(Behaviour::Silent);
    let mute = TestPlugin::serve();
    mute.behave(Behaviour::Silent);
    let runtime = runtime();
    // Keep the filter active even if its full-frame misses open the breaker on latency.
    let mut front = spec(&silent, "silent-front");
    front.budget_micros = SHORT_MICROS / 4 * 3;
    front.breaker = BreakerSpec::default();
    front.breaker.failures = u32::MAX;
    front.breaker.cooldown_micros = 0;
    let filter = Plugin::load(&runtime, front).expect("the plugin loads");
    // If the filter frame never leaves, the picker gets the full budget and can miss
    // under its own bound.
    let mut rest = spec(&mute, "under-the-rest");
    rest.breaker = BreakerSpec::default();
    rest.breaker.failures = u32::MAX;
    let picker = Plugin::load(&runtime, rest).expect("the plugin loads");
    let engine = single_engine(filter_then_picker(&filter, &picker));
    let mut short = facts(1);
    short.budget_micros = SHORT_MICROS;
    decide_until_judged(&engine, &picker, &short, &pool(4), 64);
    let stats = picker.stats();
    assert_eq!(
        (stats.unread, stats.breaker_opens, stats.bypassed),
        (0, 0, 0),
        "{stats:?}"
    );
    assert_eq!(
        stats.budget_spent + stats.own_misses,
        stats.missed,
        "{stats:?}"
    );
    assert!(
        stats.own_misses <= 2,
        "a frame the remainder clamped is not the plugin's own: {stats:?}"
    );
}

/// A 12 ms filter reply leaves about 8 ms for the same plugin's pick, over the I/O promise.
#[test]
fn a_miss_under_a_remainder_the_plugin_alone_spent_is_its_own() {
    const CASE: &str = "a miss under a remainder the plugin alone spent";
    let served = TestPlugin::serve();
    served.script(|s| s.delay = Duration::from_millis(12));
    let runtime = runtime();
    let mut spec = spec(&served, "spends-alone");
    // A loaded host can take several decisions to show both frames in one round.
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = u32::MAX;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(filter_then_picker(&plugin, &plugin));
    let candidates = pool(4);
    // A late first reply, an I/O stall or too little time for the witness can mask the rule.
    let (mut rounds, mut held) = (0_u32, 0_u32);
    let mut wakes = Wakes::default();
    loop {
        rounds += 1;
        let before = plugin.stats();
        assert!(matches!(
            decide_short(&engine, &candidates, 1),
            Decision::Pick(_)
        ));
        let after = plugin.stats();
        let seen = (
            after.answered - before.answered,
            after.own_misses - before.own_misses,
            after.budget_spent - before.budget_spent,
        );
        if seen == (1, 1, 0) {
            break;
        }
        if after.answered == before.answered
            || after.stalls != before.stalls
            || after.unread != before.unread
        {
            held += 1;
            made_again(
                CASE,
                &format!("the host held round {rounds}, which read {seen:?}"),
            );
        }
        // Plugin counts excuse individual rounds. Only this thread's wakes can excuse the run.
        if rounds == 400 && rounds - held < 20 && wakes.of_a_held_runner() {
            excused(
                CASE,
                &format!(
                    "no decision answered its first frame and missed its second as its own in {rounds} rounds, {held} of them held, on a runner that held this thread too: {wakes:?}, {after:?}"
                ),
            );
            break;
        }
        assert!(
            rounds - held < 20 && rounds < 400,
            "no decision answered its first frame and missed its second as its own in {rounds} rounds, {held} of them held (this thread's ticks between them: {wakes:?}): {after:?}"
        );
        // Let the missed frame's late answer drain before the next round.
        std::thread::sleep(Duration::from_millis(15));
        wakes.tick();
    }
}

/// A hold shorter than the I/O promise can span the deadline without revealing who was late.
#[test]
fn a_miss_too_short_for_the_witness_is_unread_and_the_decisions_budget_spent() {
    // Longer than the plugin's budget, shorter than the promise.
    const HOLD: Duration = Duration::from_millis(3);
    let served = TestPlugin::serve();
    // Even a timely answer exceeds half the frame if sampled.
    served.script(|s| s.delay = Duration::from_micros(1_200));
    let runtime = runtime();
    let mut spec = spec(&served, "short-frames");
    spec.budget_micros = 2_000;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    let mut tight = facts(1);
    tight.budget_micros = 10_000;
    let mut rounds = 0_u64;
    let more = |rounds: u64| {
        let stats = plugin.stats();
        stats.answered + stats.missed - stats.stalls < 64
            && stats.breaker_opens == 0
            && rounds < 192
    };
    while more(rounds) {
        rounds += 1;
        runtime.hold_io(HOLD);
        assert!(matches!(
            decide_with(&engine, &tight, &candidates),
            Decision::Pick(_)
        ));
        assert!(
            eventually(|| {
                let stats = plugin.stats();
                stats.late_answers + stats.answered == rounds
            }),
            "round {rounds}: {:?}",
            plugin.stats()
        );
    }
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.answered + stats.missed - stats.stalls,
            stats.own_misses,
            stats.breaker_opens,
            stats.bypassed
        ),
        (64, 0, 1, 0),
        "after {rounds} rounds: {stats:?}"
    );
    assert_eq!(
        (stats.missed + stats.answered, stats.budget_spent),
        (rounds, stats.missed),
        "every frame left, and every miss is the decision's budget spent: {stats:?}"
    );
}

#[test]
fn an_answered_wait_draws_the_time_the_thread_blocked() {
    let slow = TestPlugin::serve();
    slow.script(|s| s.delay = Duration::from_millis(200));
    let quick = TestPlugin::serve();
    let runtime = runtime();
    let filter = load(&runtime, &slow, "slow-filter");
    let picker = load(&runtime, &quick, "picker");
    let engine = single_engine(filter_then_picker(&filter, &picker));
    // The scripted picker, asked alone, takes the most loaded row.
    assert_eq!(lead(&decide(&engine, &pool(4), 1)), Some(100));
    assert_eq!((filter.stats().answered, picker.stats().answered), (1, 1));
    // Both answered and broken waits leave the picker the remainder. Allow half the
    // 200 ms delay for a deciding thread stalled between send and wait.
    let named = quick.seen().frames[0].budget_micros;
    assert!(
        named <= BUDGET_MICROS - 100_000,
        "the wait drew nothing like its 200 ms: {named} of {BUDGET_MICROS} left"
    );
}

#[test]
fn a_wait_its_stream_broke_draws_the_time_the_thread_blocked() {
    let leaving = TestPlugin::serve();
    leaving.script(|s| {
        s.behaviour = Behaviour::EndStream;
        s.delay = Duration::from_millis(200);
    });
    let quick = TestPlugin::serve();
    let runtime = runtime();
    let filter = load(&runtime, &leaving, "leaving-filter");
    let picker = load(&runtime, &quick, "picker");
    let engine = single_engine(filter_then_picker(&filter, &picker));
    // The filter falls back when its stream breaks.
    assert_eq!(lead(&decide(&engine, &pool(4), 1)), Some(100));
    assert!(
        eventually(|| filter.stats().failed_streams == 1),
        "the stream went under the wait"
    );
    assert_eq!((filter.stats().missed, picker.stats().answered), (0, 1));
    let named = quick.seen().frames[0].budget_micros;
    assert!(
        named <= BUDGET_MICROS - 100_000,
        "the broken wait drew nothing like its 200 ms: {named} of {BUDGET_MICROS} left"
    );
}

#[test]
fn a_missed_frame_draws_its_grant_and_the_next_plugin_is_asked_under_the_rest() {
    let silent = TestPlugin::serve();
    silent.behave(Behaviour::Silent);
    let quick = TestPlugin::serve();
    let runtime = runtime();
    let mut quarter = spec(&silent, "silent-filter");
    quarter.budget_micros = SHORT_MICROS / 4;
    let filter = Plugin::load(&runtime, quarter).expect("the plugin loads");
    let picker = load(&runtime, &quick, "picker");
    let engine = single_engine(filter_then_picker(&filter, &picker));
    assert!(matches!(
        decide_short(&engine, &pool(4), 1),
        Decision::Pick(_)
    ));
    let stats = filter.stats();
    assert_eq!(
        (stats.missed, stats.own_misses + stats.budget_spent),
        (1, 1),
        "its own miss, or the host's on a stalled thread: {stats:?}"
    );
    // A miss draws its grant regardless of host load, so the remainder is exact.
    assert!(eventually(|| quick.frames() == 1));
    assert_eq!(
        quick.seen().frames[0].budget_micros,
        SHORT_MICROS - SHORT_MICROS / 4
    );
    // The server records the frame on its own thread. Its request carries the decision's
    // remainder while the frame carries the filter's shorter deadline.
    assert!(eventually(|| silent.frames() == 1));
    let sent = silent.seen();
    assert_eq!(
        (
            sent.frames[0].budget_micros,
            sent.frames[0].request.as_ref().map(|r| r.budget_micros)
        ),
        (SHORT_MICROS / 4, Some(SHORT_MICROS))
    );
}

#[test]
fn a_pick_only_ask_after_the_budget_is_spent_sends_no_frame() {
    let silent = TestPlugin::serve();
    silent.behave(Behaviour::Silent);
    let quick = TestPlugin::serve();
    let runtime = runtime();
    // The silent filter's grant is the whole budget: its miss leaves none.
    let filter = load(&runtime, &silent, "silent-filter");
    let picker = load(&runtime, &quick, "picker");
    let engine = single_engine(filter_then_picker(&filter, &picker));
    assert_eq!(
        lead(&decide_short(&engine, &pool(4), 1)),
        Some(103),
        "the fallbacks decide"
    );
    assert_eq!(filter.stats().missed, 1);
    let stats = picker.stats();
    assert_eq!(
        (stats.budget_spent, stats.missed, stats.answered),
        (1, 0, 0),
        "the picker is not asked under a spent budget"
    );
    assert_eq!(stats.breaker_opens, 0, "and it is not its fault");
    assert_eq!(quick.frames(), 0);
}

/// Cold WebAssembly `init` spends the budget, so the remote open skips the view size check.
#[cfg(feature = "wasm")]
#[test]
fn a_plugin_opened_under_a_spent_budget_is_not_asked() {
    use smg_grand_central::plugins::wasm;

    use crate::{
        guest_loaded,
        support::wasm_guest::{mode, record_guest},
    };

    let open = OpenDecisions::new();
    // Returning zero lets `init` continue after the clock delay.
    let naps = Arc::new(AtomicBool::new(false));
    let steer = Arc::clone(&naps);
    let guests = wasm::Runtime::with_clock(&open, move || {
        if steer.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(20));
        }
        0
    })
    .expect("a runtime");
    let guests = Arc::new(guests);
    let mut row = wasm::PluginSpec::new("init-asks", record_guest());
    row.config = vec![mode::LEAST_IN_FLIGHT, mode::INIT_ASKS_THE_CLOCK];
    row.budget_micros = 10_000;
    let guest = guest_loaded(&guests, &row);
    let served = TestPlugin::serve();
    let runtime = Runtime::new(&open).expect("a runtime");
    let mut small = spec(&served, "behind-the-init");
    small.max_candidates = 3;
    let remote = Plugin::load(&runtime, small).expect("the plugin loads");
    let healthy: Option<Box<dyn Filter>> = Some(Box::new(Healthy));
    let least: Option<Box<dyn Scorer>> = Some(Box::new(LeastRequests));
    let mut profile = Profile::of("behind-an-init".into(), Box::new(Best));
    profile.filters = vec![Box::new(wasm::WasmFilter::new(guest.bind(), healthy))];
    profile.scorers = vec![WeightedScorer::of(
        Box::new(GrpcScorer::new(remote.bind(), least)),
        1.0,
    )];
    let engine = single_engine(profile);
    guest.forget_instance();
    naps.store(true, Ordering::Relaxed);
    let mut short = facts(1);
    short.budget_micros = 10_000;
    let decision = decide_with(&engine, &short, &pool(4));
    naps.store(false, Ordering::Relaxed);
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallbacks decide"
    );
    let stats = remote.stats();
    assert_eq!(
        (stats.budget_spent, stats.too_many, stats.breaker_opens),
        (1, 0, 0),
        "the open is the decision's budget spent, said ahead of the view's size: {stats:?}"
    );
    assert_eq!(served.frames(), 0, "no frame left");
}

#[test]
fn an_answer_after_its_deadline_is_late() {
    let served = TestPlugin::serve();
    served.script(|s| s.delay = Duration::from_millis(1_500));
    let runtime = runtime();
    let plugin = load(&runtime, &served, "slow");
    let engine = single_engine(profile(&plugin, ALL));
    assert_eq!(lead(&decide_short(&engine, &pool(4), 1)), Some(103));
    assert_eq!(plugin.stats().missed, 1);
    assert!(
        eventually(|| plugin.stats().late_answers == 1),
        "the answer arrived for a decision nobody waits for"
    );
    assert_eq!(plugin.stats().answered, 0);
}

#[test]
fn a_frame_its_decision_never_read_is_forgotten_at_the_close() {
    let served = TestPlugin::serve();
    served.script(|s| s.delay = Duration::from_millis(1_000));
    let runtime = runtime();
    let plugin = load(&runtime, &served, "unread");
    // Binding a scorer sends the frame at open, before the filter can empty the pool.
    let engine = single_engine(profile(&plugin, SCORE | PICK));
    let mut candidates = pool(3);
    for c in &mut candidates {
        c.health.healthy = false;
    }
    assert!(matches!(decide(&engine, &candidates, 1), Decision::Shed(_)));
    assert!(
        eventually(|| plugin.stats().late_answers == 1),
        "the answer found no frame waiting"
    );
    let stats = plugin.stats();
    assert_eq!((stats.answered, stats.missed), (0, 0));
    served.script(|s| s.delay = Duration::ZERO);
    assert_eq!(lead(&decide(&engine, &pool(4), 2)), Some(103));
    assert_eq!(plugin.stats().answered, 1);
}

#[test]
fn a_frame_past_the_window_is_refused_without_a_fault() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let mut spec = spec(&served, "nine");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = 1;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    // All nine bindings try to send on one thread's stream before any reads an answer.
    let binder = plugin.binder();
    let scorers = (0..9)
        .map(|_| {
            let fallback: Option<Box<dyn Scorer>> = Some(Box::new(LeastRequests));
            WeightedScorer::of(
                Box::new(GrpcScorer::new(binder.bind(), fallback)) as Box<dyn Scorer>,
                1.0,
            )
        })
        .collect();
    let mut profile = Profile::of("nine".into(), Box::new(Best));
    profile.filters = vec![Box::new(Healthy)];
    profile.scorers = scorers;
    let engine = single_engine(profile);
    assert_eq!(
        lead(&decide(&engine, &pool(4), 1)),
        Some(103),
        "eight answers and one fallback agree"
    );
    let stats = plugin.stats();
    assert_eq!(
        (stats.answered, stats.refused),
        (8, 1),
        "the ninth frame found the window full"
    );
    assert_eq!(
        (stats.breaker_opens, stats.bypassed, stats.missed),
        (0, 0, 0),
        "a full window is not the plugin's fault"
    );
    assert_eq!(served.frames(), 8, "the refused frame never left");
    // All eight slots must be free by the close.
    assert_eq!(lead(&decide(&engine, &pool(4), 2)), Some(103));
    let stats = plugin.stats();
    assert_eq!((stats.answered, stats.refused), (16, 2));
}

#[test]
fn a_gone_budget_sends_no_frame_and_counts_on_the_breaker() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let mut spec = spec(&served, "budgetless");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = 2;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let mut gone = facts(1);
    gone.budget_micros = 0;
    let candidates = pool(4);
    assert!(matches!(
        decide_with(&engine, &gone, &candidates),
        Decision::Pick(_)
    ));
    let stats = plugin.stats();
    assert_eq!((stats.budget_gone, stats.breaker_opens), (1, 0));
    decide_with(&engine, &gone, &candidates);
    let stats = plugin.stats();
    assert_eq!(
        (stats.budget_gone, stats.breaker_opens),
        (2, 1),
        "a budget hit each, to the threshold"
    );
    assert_eq!(lead(&decide(&engine, &candidates, 3)), Some(103));
    assert_eq!(plugin.stats().bypassed, 1);
    assert_eq!(served.frames(), 0, "no frame left the host");
}

#[test]
fn a_pool_past_max_candidates_sends_no_frame() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let mut spec = spec(&served, "small-view");
    spec.max_candidates = 3;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    assert_eq!(
        lead(&decide(&engine, &pool(4), 1)),
        Some(103),
        "whole view or none: the fallbacks decide"
    );
    assert_eq!(plugin.stats().too_many, 1);
    assert_eq!(served.frames(), 0);
    assert_eq!(lead(&decide(&engine, &pool(3), 2)), Some(102));
    assert_eq!((plugin.stats().too_many, plugin.stats().answered), (1, 1));
}

/// The engine does not close a scope whose open never returned.
#[test]
fn a_plugins_open_that_stops_half_way_undoes_itself() {
    let served = TestPlugin::serve();
    let clock_panics = Arc::new(AtomicBool::new(false));
    let told = Arc::clone(&clock_panics);
    let runtime = Runtime::with_clock(&OpenDecisions::new(), move || {
        assert!(
            !told.swap(false, Ordering::Relaxed),
            "the runtime's clock panics, once"
        );
        1_000_000
    })
    .expect("a runtime");
    let plugin = load(&runtime, &served, "half-open");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(3);
    // Settle the stream. Open then marks the phase and counts the decision before the clock read.
    assert_eq!(lead(&decide(&engine, &candidates, 1)), Some(102));
    let before = plugin.stats();
    clock_panics.store(true, Ordering::Relaxed);
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decide(&engine, &candidates, 2)
    }));
    assert!(caught.is_err(), "the plugin's open panicked at the clock");
    assert_eq!(
        plugin.stats().answered,
        before.answered,
        "the open stopped before its frame"
    );
    let next = decide(&engine, &candidates, 3);
    let asked = plugin.stats();
    assert_eq!(
        asked.answered - before.answered,
        1,
        "the next decision asked the plugin: {asked:?}"
    );
    assert_eq!(lead(&next), Some(102), "the plugin's pick leads");
}

/// After an armed pick, only close reads the clock on the deciding thread in this test.
#[derive(Debug, Default)]
struct PastThePick {
    armed: AtomicBool,
    picked: AtomicBool,
}

#[derive(Debug)]
struct TellsThePick(Arc<PastThePick>);

impl Lifecycle for TellsThePick {}

impl Picker for TellsThePick {
    fn name(&self) -> &'static str {
        "tells-the-pick"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        if self.0.armed.load(Ordering::Relaxed) {
            self.0.picked.store(true, Ordering::Relaxed);
        }
        Best.pick(facts, candidates, kept, scores, band, out);
    }
}

/// Close must clear the phase and leave the thread's decision before calling the host clock.
#[test]
fn a_plugins_close_that_stops_half_way_leaves_its_scope_closed() {
    let served = TestPlugin::serve();
    let shared = Arc::new(PastThePick::default());
    let told = Arc::clone(&shared);
    let deciding = std::thread::current().id();
    let runtime = Runtime::with_clock(&OpenDecisions::new(), move || {
        assert!(
            std::thread::current().id() != deciding || !told.picked.swap(false, Ordering::Relaxed),
            "the runtime's clock panics inside a close"
        );
        1_000_000
    })
    .expect("a runtime");
    let mut spec = spec(&served, "half-closed");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = u32::MAX;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    // Binding the set at two stages would close it twice and could mask a leaked phase.
    let mut bound = profile(&plugin, FILTER);
    bound.picker = Box::new(TellsThePick(Arc::clone(&shared)));
    let engine = single_engine(bound);
    // Settle the stream and record the lead for this pool.
    let want = lead(&decide(&engine, &pool(3), 1));
    // A slow window calls the host clock inside the close that fills it.
    served.script(|s| s.delay = Duration::from_millis(6));
    let mut tight = facts(2);
    tight.budget_micros = 10_000;
    let candidates = pool(4);
    shared.armed.store(true, Ordering::Relaxed);
    let mut stopped = false;
    for _ in 0..1_024 {
        shared.picked.store(false, Ordering::Relaxed);
        let decided = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            decide_with(&engine, &tight, &candidates)
        }));
        if decided.is_err() {
            stopped = true;
            break;
        }
    }
    shared.armed.store(false, Ordering::Relaxed);
    shared.picked.store(false, Ordering::Relaxed);
    assert!(
        stopped,
        "a close read the clock and stopped there: {:?}",
        plugin.stats()
    );
    // A leaked decision budget would expire before this answer.
    served.script(|s| s.delay = Duration::from_millis(20));
    let before = plugin.stats();
    let next = decide(&engine, &pool(3), 1);
    let asked = plugin.stats();
    assert_eq!(
        asked.answered - before.answered,
        1,
        "the next decision asked the plugin under its own budget: {asked:?}"
    );
    assert_eq!(lead(&next), want, "and picks from its own view");
}

#[test]
fn the_breaker_opens_on_a_run_of_faults_and_closes_after_the_cool_down() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::ScoreNan);
    let clock = Arc::new(AtomicU64::new(1_000));
    let reads = Arc::clone(&clock);
    let runtime = Runtime::with_clock(&OpenDecisions::new(), move || reads.load(Ordering::Relaxed))
        .expect("a runtime");
    let mut spec = spec(&served, "breaking");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = 2;
    spec.breaker.window_micros = 1_000_000;
    spec.breaker.cooldown_micros = 5_000_000;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let candidates = pool(4);
    decide(&engine, &candidates, 1);
    decide(&engine, &candidates, 2);
    let stats = plugin.stats();
    assert_eq!(
        (stats.invalid, stats.breaker_opens, stats.bypassed),
        (2, 1, 0)
    );
    assert_eq!(lead(&decide(&engine, &candidates, 3)), Some(103));
    assert_eq!(plugin.stats().bypassed, 1);
    assert!(
        eventually(|| served.frames() == 2),
        "the bypassed decision sent nothing"
    );

    clock.store(6_100_000, Ordering::Relaxed);
    served.behave(Behaviour::Honest);
    assert_eq!(lead(&decide(&engine, &candidates, 4)), Some(103));
    let stats = plugin.stats();
    assert_eq!((stats.answered, stats.bypassed), (1, 1));
}

#[test]
fn without_a_fallback_the_failure_policy_decides() {
    let served = TestPlugin::serve();
    served.behave(Behaviour::Silent);
    let runtime = runtime();
    // Open, the default: every stage steps aside.
    let plugin = load(&runtime, &served, "lenient");
    let engine = single_engine(profile_of(&plugin, ALL, false));
    assert!(matches!(
        decide_short(&engine, &pool(4), 1),
        Decision::Pick(_)
    ));

    let mut closed = spec(&served, "strict");
    closed.failure = Failure::Closed;
    let plugin = Plugin::load(&runtime, closed).expect("the plugin loads");
    let engine = single_engine(profile_of(&plugin, ALL, false));
    match decide_short(&engine, &pool(4), 2) {
        Decision::Shed(shed) => {
            assert_eq!(shed.emptied_by, "strict");
            assert_eq!(shed.reason, ShedReason::NoEndpoints);
        }
        other => panic!("a shed naming the plugin, not {other:?}"),
    }
}
