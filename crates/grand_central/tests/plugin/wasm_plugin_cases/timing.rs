use std::sync::Arc;

use smg_grand_central::{
    engine::{Constraints, Decision, Scratch},
    plugins::wasm::Runtime,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use smg_grand_central::{
    engine::{Engine, PoolFacts, Profile, WeightedScorer},
    plugins::{
        shared::BreakerSpec,
        wasm::{Plugin, WasmScorer},
    },
    stages::Best,
};

use crate::{
    bound_clock, decide, facts, four, load, loaded, made_again, off_cpu_since, plugin_engine, pool,
    runtime, spec,
    support::wasm_guest::{self as guest, mode},
    the_close_rebuilt, thread_ticks_outside_and_inside_the_kernel, tried, TRIES,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::{
    excused, hold, pick_ids, said, single_engine, timed, FRAME_MICROS, SLOW_CALIBRATION,
    SLOW_FRAME_MICROS,
};

#[test]
fn a_slow_destructor_within_its_own_bound_opens_nothing() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "slow-dtor",
        guest::record_guest(),
        mode::SLOW_DESTRUCTOR,
    );
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    for seed in 0..65 {
        assert!(
            matches!(decide(&engine, &candidates, seed), Decision::Pick(_)),
            "decision {seed}"
        );
    }
    let stats = plugin.stats();
    assert_eq!(
        (stats.breaker_opens, stats.traps),
        (0, 0),
        "no sample, no failure: {stats:?}"
    );
    assert!(plugin.is_warm());
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_destructor_the_host_held_past_its_bound_is_not_ended() {
    const CASE: &str = "a held destructor";
    const KEPT: [u64; 5] = [0, 0, 1, 0, 0];
    const ENDED: [u64; 5] = [1, 0, 1, 1, 0];
    let runtime = runtime();
    let mut held = spec("held-dtor", guest::record_guest(), mode::LOG_IN_DESTRUCTOR);
    held.breaker = BreakerSpec::default();
    held.breaker.failures = 1;
    held.breaker.window_micros = 60_000_000;
    held.breaker.cooldown_micros = 60_000_000;
    let plugin = loaded(&runtime, held);
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    // The destructor's bound is private to the host, so it is copied here; the host reads the
    // thread's clock in whole microseconds.
    let bound = std::time::Duration::from_millis(2);
    let grain = std::time::Duration::from_micros(1);
    let decide_and_read = |seed: u64, when: &str| {
        let cpu = bound_clock();
        let decision = decide(&engine, &candidates, seed);
        let on_the_cpu = bound_clock().saturating_sub(cpu);
        assert_eq!(
            pick_ids(&decision),
            vec![103, 102, 101, 100],
            "{when}: the guest's pick"
        );
        let stats = plugin.stats();
        let counts = [
            stats.fuel_exhausted,
            stats.traps,
            stats.instantiations,
            stats.breaker_opens,
            stats.bypassed,
        ];
        (stats, counts, on_the_cpu + grain > bound)
    };
    let kept = |counts: [u64; 5], stats: &dyn std::fmt::Debug, when: &str| {
        assert_eq!(
            counts, KEPT,
            "{when}: it was not ended: the instance stays and nothing counts: {stats:?}"
        );
        assert!(plugin.is_warm(), "{when}");
    };
    let stopped = |when: &str, outcome: &str| {
        other_world(
            CASE,
            &format!("{when}: the thread's clock says it had the destructor's bound: {outcome}"),
        );
    };
    let nap = 4 * bound;
    hold("held-dtor", nap, 1);
    let (stats, counts, had_the_bound) = decide_and_read(1, "the first hold");
    if had_the_bound && counts == ENDED {
        stopped("the first hold", "ended at a tick");
        return;
    }
    kept(counts, &stats, "the first hold");
    assert!(
        stats.unread >= 1,
        "no reading covered the first hold: {stats:?}"
    );
    let unread = stats.unread;
    hold("held-dtor", nap, 1);
    let (stats, counts, had_the_bound) = decide_and_read(2, "the second hold");
    if had_the_bound && counts == ENDED {
        stopped("the second hold", "ended at a tick");
        return;
    }
    if had_the_bound && counts == KEPT && (stats.stalls, stats.unread) == (0, unread) {
        stopped("the second hold", "judged the plugin's own at its end");
        return;
    }
    kept(counts, &stats, "the second hold");
    assert!(
        stats.stalls >= 1,
        "the thread was armed: the second hold is read, and the host's: {stats:?}"
    );
    let (stats, counts, had_the_bound) = decide_and_read(3, "no hold");
    if had_the_bound && counts == ENDED {
        stopped("no hold", "ended at a tick");
        return;
    }
    kept(counts, &stats, "no hold");
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_stage_the_host_held_past_its_frame_fails_nothing_and_opens_nothing() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "held-score",
        guest::record_guest(),
        mode::LOG_IN_SCORE,
    );
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    hold(
        "held-score",
        std::time::Duration::from_micros(u64::from(FRAME_MICROS) * 3),
        3,
    );
    for seed in 0..64 {
        let decision = engine.decide(
            &timed(seed),
            &four(),
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
    }
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.fuel_exhausted,
            stats.traps,
            stats.instantiations,
            stats.breaker_opens
        ),
        (0, 0, 1, 0),
        "none was ended, and one slow sample opens nothing: {stats:?}"
    );
    assert!(
        stats.unread >= 1,
        "no reading covered the first held score: {stats:?}"
    );
    assert!(
        stats.stalls >= 2,
        "the thread was armed: the next two are read, and the host's: {stats:?}"
    );
    assert!(
        stats.budget_spent >= 3,
        "the pick after each held score found the decision's budget spent: {stats:?}"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_score_the_host_held_that_then_traps_is_the_plugins_failure_and_no_stall() {
    tried(a_score_the_host_held_that_then_traps_is_the_plugins_failure_and_no_stall_in_a_try);
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn a_score_the_host_held_that_then_traps_is_the_plugins_failure_and_no_stall_in_a_try(
    made: u32,
) -> bool {
    const CASE: &str = "a held score that then traps";
    let runtime = runtime();
    let mut held = spec("held-trap", guest::record_guest(), mode::LOG_IN_SCORE);
    held.breaker = BreakerSpec::default();
    held.breaker.failures = 2;
    held.breaker.window_micros = 60_000_000;
    held.breaker.cooldown_micros = 60_000_000;
    let plugin = loaded(&runtime, held);
    let engine = plugin_engine(&plugin);
    let candidates = pool(3);
    let mut three = PoolFacts::default();
    three.pool_size = 3;
    three.generation = 1;
    let nap = std::time::Duration::from_micros(u64::from(FRAME_MICROS) * 3);
    let slack = std::time::Duration::from_micros(u64::from(FRAME_MICROS) / 4);
    let mut quiet = true;
    for (seed, traps) in [(1, 1), (2, 2)] {
        hold("held-trap", nap, 1);
        let (wall, cpu) = (std::time::Instant::now(), bound_clock());
        let decision = engine.decide(
            &facts(seed),
            &three,
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let off_the_cpu = off_cpu_since(wall, cpu);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "decision {seed}: the fallbacks decide"
        );
        let stats = plugin.stats();
        quiet &= off_the_cpu < nap + slack;
        assert_eq!(
            (stats.traps, stats.fuel_exhausted, stats.instantiations),
            (traps, 0, 2),
            "decision {seed}: the held score's trap is the plugin's and its instance went (try {made}): {stats:?}"
        );
        // The first trap's close rebuilds the slot with an `init` on the wall clock; if the host
        // ended it at the init frame's deadline the slot stays cold, so that try is made again
        // before the second decision.
        if seed == 1 && !the_close_rebuilt(CASE, &plugin, off_the_cpu, made) {
            return false;
        }
    }
    let stats = plugin.stats();
    assert_eq!(
        (stats.traps, stats.breaker_opens, stats.bypassed),
        (2, 1, 0),
        "the breaker was told of both traps and opened at its threshold: {stats:?}"
    );
    assert!(
        stats.unread >= 1,
        "no reading covered the first held score: {stats:?}"
    );
    if quiet {
        assert_eq!(
            stats.stalls, 0,
            "a held call that failed by itself is no stall: {stats:?}"
        );
    } else {
        excused(
            "a held score that then traps",
            "a decision's thread was off the CPU past the case's own hold",
        );
    }
    true
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn burn_after_a_hold(
    name: &str,
    frame_micros: u32,
    budget_micros: u32,
    held: std::time::Duration,
) -> (Arc<Plugin>, Engine, bool) {
    let runtime = runtime();
    let mut slow = spec(name, guest::record_guest(), mode::LOG_THEN_BURN);
    slow.fuel_per_micro = SLOW_CALIBRATION;
    slow.budget_micros = frame_micros;
    slow.breaker = BreakerSpec::default();
    slow.breaker.failures = 1;
    slow.breaker.window_micros = 60_000_000;
    slow.breaker.cooldown_micros = 60_000_000;
    let plugin = loaded(&runtime, slow);
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    hold(name, held, 1);
    let wall = std::time::Instant::now();
    let mut request_facts = facts(1);
    request_facts.budget_micros = budget_micros;
    let decision = engine.decide(
        &request_facts,
        &four(),
        &candidates,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let took = wall.elapsed();
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallbacks decide"
    );
    let left = std::time::Duration::from_micros(u64::from(budget_micros)).saturating_sub(held);
    (plugin, engine, took < held + left / 2)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn rebuilt(case: &str, plugin: &Plugin, quiet: bool) -> bool {
    let stats = plugin.stats();
    if stats.lazy_instantiations != 0 {
        return true;
    }
    if !quiet && stats.instantiations == 1 {
        assert_eq!(
            stats.breaker_opens, 0,
            "a score held past the whole budget fails nothing: {stats:?}"
        );
        other_world(
            case,
            "the hold spent the whole budget and the pick was not called",
        );
        return false;
    }
    assert_eq!(
        (stats.instantiations, stats.breaker_opens),
        (2, 1),
        "a rebuild that failed is one failure, and the one-failure breaker opened on it: {stats:?}"
    );
    let named = format!("plugin=\"{}\"", plugin.name());
    let said = said()
        .lock()
        .expect("the kept lines")
        .iter()
        .filter(|line| line.contains("rebuild") && line.contains(&named))
        .cloned()
        .collect::<Vec<_>>();
    other_world(case, &format!("the close's rebuild failed: {said:?}"));
    false
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_burn_that_runs_out_under_what_a_hold_short_of_late_left_is_the_decisions_budget_spent() {
    let (plugin, engine, quiet) = burn_after_a_hold(
        "starved-short",
        SLOW_FRAME_MICROS,
        200_000,
        std::time::Duration::from_millis(90),
    );
    let stats = plugin.stats();
    assert_eq!(
        (stats.fuel_exhausted, stats.budget_spent),
        (0, 1),
        "a run-out under what a hold left is the decision's budget spent: {stats:?}"
    );
    if !rebuilt("a burn after a hold short of late", &plugin, quiet) {
        return;
    }
    assert_eq!(
        stats.breaker_opens, 0,
        "the breaker was told nothing of the run-out: {stats:?}"
    );
    if quiet {
        assert_eq!(
            (stats.instantiations, stats.unread, stats.stalls),
            (2, 1, 0),
            "the pick ran out mid-call behind a score short of late, and nothing read which: {stats:?}"
        );
    } else {
        excused(
            "a burn after a hold short of late",
            "the decision's thread was held past the case's own hold",
        );
    }
    hold("starved-short", std::time::Duration::from_millis(30), 1);
    let mut request_facts = facts(2);
    request_facts.budget_micros = 20_000;
    let decision = engine.decide(
        &request_facts,
        &four(),
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallbacks decide"
    );
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.fuel_exhausted,
            stats.breaker_opens,
            stats.budget_spent
        ),
        (0, 0, 2),
        "the held score spent the second decision's budget, and the pick was not called: {stats:?}"
    );
    assert!(
        stats.stalls >= 1,
        "the thread was armed: the late score was read, and the host's: {stats:?}"
    );
    if quiet {
        assert_eq!(
            stats.unread, 1,
            "the run-out armed the thread: the late score after it did not go unread: {stats:?}"
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_burn_that_runs_out_under_what_an_unread_late_hold_left_is_the_decisions_budget_spent() {
    let (plugin, _engine, quiet) = burn_after_a_hold(
        "starved-late",
        200_000,
        400_000,
        std::time::Duration::from_millis(350),
    );
    let stats = plugin.stats();
    assert_eq!(
        (stats.fuel_exhausted, stats.budget_spent),
        (0, 1),
        "a run-out under what a hold left is the decision's budget spent: {stats:?}"
    );
    if !rebuilt("a burn after an unread late hold", &plugin, quiet) {
        return;
    }
    assert_eq!(
        stats.breaker_opens, 0,
        "the breaker was told nothing of the run-out: {stats:?}"
    );
    if quiet {
        assert_eq!(
            (stats.instantiations, stats.unread, stats.stalls),
            (2, 2, 0),
            "no reading covered the held score, nor said whose the pick's run-out was: {stats:?}"
        );
    } else {
        excused(
            "a burn after an unread late hold",
            "the decision's thread was held past the case's own hold",
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_score_the_host_held_that_then_declines_is_a_decline_and_the_hosts_stall() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "held-decline",
        guest::record_guest(),
        mode::LOG_THEN_DECLINE,
    );
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    hold(
        "held-decline",
        std::time::Duration::from_micros(u64::from(FRAME_MICROS) * 3),
        2,
    );
    for seed in [1, 2] {
        let decision = decide(&engine, &candidates, seed);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "decision {seed}: a declined score has no veto"
        );
    }
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.declined,
            stats.traps,
            stats.fuel_exhausted,
            stats.instantiations,
            stats.breaker_opens
        ),
        (2, 0, 0, 1, 0),
        "both held scores declined, and a decline fails nothing: {stats:?}"
    );
    assert!(
        stats.unread >= 1,
        "no reading covered the first held score: {stats:?}"
    );
    assert!(
        stats.stalls >= 1,
        "the second was read: the host held it, and it declined: {stats:?}"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn one_window_of_short_holds(name: &str, arm: bool) -> (Arc<Plugin>, bool, bool) {
    let runtime = runtime();
    let mut held = spec(name, guest::record_guest(), mode::LOG_IN_SCORE);
    held.log.per_second = 1_000;
    let plugin = loaded(&runtime, held);
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    let frame = std::time::Duration::from_micros(u64::from(FRAME_MICROS));
    let short = frame * 6 / 10;
    if arm {
        hold(name, 3 * frame, 1);
        hold(name, short, 63);
    } else {
        hold(name, short, 64);
    }
    let late = short + (frame - short) / 2;
    let ran_out = || {
        let stats = plugin.stats();
        (stats.fuel_exhausted, stats.traps, stats.budget_spent)
    };
    let (mut cheap, mut by_the_runner, mut by_the_host) = (true, 0, 0);
    for seed in 0..64 {
        let before = ran_out();
        let (wall, cpu) = (std::time::Instant::now(), bound_clock());
        let decision = engine.decide(
            &timed(seed),
            &four(),
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let off_the_cpu = off_cpu_since(wall, cpu);
        cheap &= bound_clock().saturating_sub(cpu) < frame / 4;
        assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
        let arming = arm && seed == 0;
        let (fuel, traps, spent) = ran_out();
        let faulted = (fuel, traps) != (before.0, before.1);
        let budget_gone = spent != before.2 && !arming;
        if faulted {
            if arming || off_the_cpu < late {
                by_the_host += 1;
            } else {
                by_the_runner += 1;
            }
        } else if budget_gone {
            by_the_runner += 1;
        }
    }
    (plugin, cheap, by_the_runner > 0 && by_the_host == 0)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
const WINDOWS: u32 = 12;

#[cfg(any(target_os = "linux", target_os = "macos"))]
const A_HOLD_REACHED_A_PICK: &str =
    "a call ran out in a decision whose thread was off the CPU for its short hold and half of what the hold leaves of the budget, or a decision's budget ran out with no call failed";

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn a_window_of_short_holds(case: &str, name: &str, arm: bool) -> (Arc<Plugin>, bool) {
    let mut made = 0;
    loop {
        made += 1;
        let (plugin, cheap, by_the_runner) =
            one_window_of_short_holds(&format!("{name}-{made}"), arm);
        if !by_the_runner || made == WINDOWS {
            return (plugin, cheap);
        }
        made_again(case, A_HOLD_REACHED_A_PICK);
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_hold_short_of_late_on_an_armed_thread_is_no_slow_sample() {
    let (plugin, cheap) =
        a_window_of_short_holds("a window of holds short of late", "held-short", true);
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.fuel_exhausted,
            stats.traps,
            stats.budget_spent,
            stats.instantiations
        ),
        (0, 0, 1, 1),
        "a hold fails nothing, and the arming hold alone spends its decision's budget: {stats:?}"
    );
    assert!(
        stats.unread >= 1,
        "no reading covered the first held score: {stats:?}"
    );
    if cheap {
        assert_eq!(
            stats.unread, 1,
            "one event armed the thread, and nothing on an armed thread is counted again: {stats:?}"
        );
        assert_eq!(
            stats.breaker_opens, 0,
            "a window of holds short of late on an armed thread reads no slow median: {stats:?}"
        );
    } else {
        excused(
            "a window of holds short of late",
            "a decision's thread had a quarter of the budget on the CPU",
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_window_of_holds_short_of_late_on_a_thread_nothing_armed_is_one_slow_sample() {
    let (plugin, cheap) = a_window_of_short_holds(
        "a window of holds short of late on a thread nothing armed",
        "held-quiet",
        false,
    );
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.fuel_exhausted,
            stats.traps,
            stats.budget_spent,
            stats.instantiations
        ),
        (0, 0, 0, 1),
        "a hold fails nothing: {stats:?}"
    );
    assert!(
        stats.unread >= 1,
        "the first held score's sample was slow by time nothing read: {stats:?}"
    );
    if cheap {
        assert_eq!(
            stats.breaker_opens, 0,
            "one slow sample, the first: the sixty-three after it were read: {stats:?}"
        );
    } else {
        excused(
            "a window of holds short of late on a thread nothing armed",
            "a decision's thread had a quarter of the budget on the CPU",
        );
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn an_arming_at_a_close_lasts_the_rings_length_and_no_longer() {
    let name = "held-a-ring-apart";
    let runtime = runtime();
    let mut held = spec(name, guest::record_guest(), mode::LOG_IN_SCORE);
    held.log.per_second = 1_000;
    let plugin = loaded(&runtime, held);
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    let short = std::time::Duration::from_micros(u64::from(FRAME_MICROS)) * 6 / 10;
    let unread_after = |seed: u64, held: bool| {
        if held {
            hold(name, short, 1);
        }
        let decision = engine.decide(
            &timed(seed),
            &four(),
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
        plugin.stats().unread
    };
    assert_eq!(
        unread_after(1, true),
        1,
        "the first hold is slow by time nothing read"
    );
    for seed in 2..=127 {
        unread_after(seed, false);
    }
    assert_eq!(
        unread_after(128, true),
        1,
        "the 128th decision is the last of the arming: its hold is read"
    );
    assert_eq!(
        unread_after(129, true),
        2,
        "the 129th decision finds the arm fallen: its hold is counted again"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_scorer_held_short_of_late_through_half_a_window_before_a_spinner_stays_shut() {
    const HELD: u32 = 33;
    let name = "held-neighbour";
    let runtime = runtime();
    let mut held = spec(name, guest::record_guest(), mode::LOG_IN_SCORE);
    held.log.per_second = 1_000;
    let held = loaded(&runtime, held);
    let spinner = load(
        &runtime,
        "spinner-behind",
        guest::record_guest(),
        mode::SPIN_IN_SCORE,
    );
    let scorer = |plugin: &Arc<Plugin>| {
        WeightedScorer::of(Box::new(WasmScorer::new(plugin.bind(), None)), 1.0)
    };
    let mut profile = Profile::of("held-first".into(), Box::new(Best));
    profile.filters = vec![];
    profile.scorers = vec![scorer(&held), scorer(&spinner)];
    let engine = single_engine(profile);
    let candidates = pool(4);
    let frame = std::time::Duration::from_micros(u64::from(FRAME_MICROS));
    let short = frame * 7 / 10;
    hold(name, short, HELD);
    let (mut decisions, mut cheap) = (0, true);
    while spinner.stats().breaker_opens == 0 {
        decisions += 1;
        assert!(
            decisions <= 256,
            "no opening in 256 decisions: {:?}",
            spinner.stats()
        );
        let cpu = bound_clock();
        let decision = engine.decide(
            &timed(decisions),
            &four(),
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        if decisions <= u64::from(HELD) {
            cheap &= bound_clock().saturating_sub(cpu) < short;
        }
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the fallbacks decide"
        );
    }
    let (s, h) = (spinner.stats(), held.stats());
    assert_eq!(
        (s.traps, s.breaker_opens),
        (0, 1),
        "the spinner's breaker opened once, on no trap: {s:?}"
    );
    assert_eq!(h.traps, 0, "a hold traps nothing: {h:?}");
    if cheap {
        assert_eq!(
            h.breaker_opens, 0,
            "one slow sample, the first: the thirty-two after it were read, and no hold opens the held scorer: {h:?}"
        );
        if decisions <= 128 {
            assert_eq!(h.unread, 1, "one event, one count, at the arming: {h:?}");
        }
    } else {
        excused(
            "a scorer held through half a window before a spinner",
            "a held decision's thread had the hold's own length on the CPU",
        );
    }
    assert!(
        h.unread >= 1,
        "the first held score's sample was slow by time nothing read: {h:?}"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn two_scores_held_past_a_small_budget_and_short_of_late_are_one_slow_sample() {
    // No whole number of ticks: late is two ticks, and the hold is between
    // the budget and late.
    const BUDGET_MICROS: u32 = 1_500;
    const HOLD_MICROS: u64 = 1_700;
    let name = "held-twice";
    let runtime = runtime();
    let mut held = spec(name, guest::record_guest(), mode::LOG_IN_SCORE);
    held.log.per_second = 1_000;
    let plugin = loaded(&runtime, held);
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    hold(name, std::time::Duration::from_micros(HOLD_MICROS), 2);
    let half = std::time::Duration::from_micros(u64::from(BUDGET_MICROS) / 2);
    let mut cheap = true;
    for seed in 1..=64 {
        let cpu = bound_clock();
        let mut request_facts = facts(seed);
        request_facts.budget_micros = BUDGET_MICROS;
        let decision = engine.decide(
            &request_facts,
            &four(),
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        );
        cheap &= bound_clock().saturating_sub(cpu) < half;
        assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
    }
    let stats = plugin.stats();
    assert_eq!(stats.traps, 0, "a hold traps nothing: {stats:?}");
    assert!(
        stats.unread >= 1,
        "the first held score's sample was slow by time nothing read: {stats:?}"
    );
    if cheap {
        assert_eq!(
            (stats.fuel_exhausted, stats.instantiations),
            (0, 1),
            "a hold fails nothing: {stats:?}"
        );
        assert_eq!(
            stats.breaker_opens, 0,
            "two held scores are one slow sample: the second was read: {stats:?}"
        );
    } else {
        excused(
            "two scores held past a small budget",
            "a decision's thread had half the budget on the CPU",
        );
    }
}

fn threads() -> Vec<std::ffi::OsString> {
    std::fs::read_dir("/proc/self/task")
        .map(|tasks| tasks.flatten().map(|task| task.file_name()).collect())
        .unwrap_or_default()
}

fn runtime_and_the_threads_born_with_it() -> (Arc<Runtime>, Vec<std::ffi::OsString>) {
    let mut made = 0;
    loop {
        made += 1;
        let before = threads();
        let runtime = runtime();
        // A thread names itself as it starts.
        std::thread::sleep(std::time::Duration::from_millis(1));
        let born: Vec<_> = threads()
            .into_iter()
            .filter(|thread| !before.contains(thread))
            .collect();
        if ticker_waits(&born).len() <= 1 || made == 8 {
            return (runtime, born);
        }
    }
}

fn ticker_task(thread: &std::ffi::OsString) -> Option<std::path::PathBuf> {
    let task = std::path::Path::new("/proc/self/task").join(thread);
    let comm = std::fs::read_to_string(task.join("comm")).ok()?;
    (comm.trim() == "wasm-epoch").then_some(task)
}

fn ticker_waits(threads: &[std::ffi::OsString]) -> Vec<(std::ffi::OsString, u64)> {
    threads
        .iter()
        .filter_map(|thread| {
            let schedstat = std::fs::read_to_string(ticker_task(thread)?.join("schedstat")).ok()?;
            let waited = schedstat.split_whitespace().nth(1)?.parse::<u64>().ok()?;
            Some((thread.clone(), waited))
        })
        .collect()
}

/// The kernel adds a thread's runqueue wait only when the thread next has the CPU, so a ticker
/// still waiting reads short.
fn tickers_at_rest(threads: &[std::ffi::OsString]) {
    for _ in 0..1_000 {
        let runnable = threads.iter().filter_map(ticker_task).any(|task| {
            std::fs::read_to_string(task.join("stat")).is_ok_and(|stat| {
                stat.rsplit(") ")
                    .next()
                    .is_some_and(|rest| rest.starts_with('R'))
            })
        });
        if !runnable {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn least_ticker_wait_since(
    before: &[(std::ffi::OsString, u64)],
    threads: &[std::ffi::OsString],
) -> Option<std::time::Duration> {
    tickers_at_rest(threads);
    ticker_waits(threads)
        .into_iter()
        .map(|(thread, waited)| {
            let earlier = before
                .iter()
                .find(|(known, _)| *known == thread)
                .map_or(0, |(_, earlier)| *earlier);
            std::time::Duration::from_nanos(waited.saturating_sub(earlier))
        })
        .min()
}

fn outside_the_kernel_at_most(
    had: std::time::Duration,
    (outside, inside): (u32, u32),
) -> std::time::Duration {
    match outside.checked_add(inside) {
        Some(all) if inside != 0 => (had * outside.saturating_add(1) / all).min(had),
        _ => had,
    }
}

fn had_outside_the_kernel_at_most(
    before: Option<(u64, u64)>,
    had: std::time::Duration,
) -> std::time::Duration {
    let (Some((outside, inside)), Some((outside_now, inside_now))) =
        (before, thread_ticks_outside_and_inside_the_kernel())
    else {
        return had;
    };
    let counted =
        |since: u64, now: u64| u32::try_from(now.saturating_sub(since)).unwrap_or(u32::MAX);
    outside_the_kernel_at_most(
        had,
        (counted(outside, outside_now), counted(inside, inside_now)),
    )
}

#[test]
fn a_threads_time_outside_the_kernel_is_bounded_by_its_whole_ticks() {
    let ms = std::time::Duration::from_millis;
    assert_eq!(outside_the_kernel_at_most(ms(36), (0, 0)), ms(36));
    assert_eq!(outside_the_kernel_at_most(ms(36), (3, 0)), ms(36));
    assert_eq!(
        outside_the_kernel_at_most(ms(36), (3, 1)),
        ms(36),
        "three ticks counted outside can be near four, and one inside near none"
    );
    assert_eq!(outside_the_kernel_at_most(ms(30), (0, 3)), ms(10));
    assert_eq!(outside_the_kernel_at_most(ms(40), (1, 3)), ms(20));
    assert_eq!(
        outside_the_kernel_at_most(ms(40), (u32::MAX, 1)),
        ms(40),
        "counts past the sum's width bound nothing"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[expect(
    clippy::print_stdout,
    reason = "a run in another lawful world reports it on stdout under --nocapture"
)]
fn other_world(case: &str, what: &str) {
    println!("{case}: this run asserted another lawful world: {what}");
}

#[test]
fn a_destructors_bound_is_its_own_not_the_decisions_frame() {
    const CASE: &str = "a destructor's bound";
    const LIMIT: std::time::Duration = std::time::Duration::from_millis(30);
    tried(|made| {
        let (runtime, born) = runtime_and_the_threads_born_with_it();
        let mut filler = spec("fill-dtor", guest::record_guest(), mode::FILL_IN_DESTRUCTOR);
        // The frame is 100 ms and the calibration makes the destructor's fuel frame outlast it, so
        // only the clock bound ends the fill.
        filler.budget_micros = 0;
        filler.fuel_per_micro = 100_000_000;
        let plugin = loaded(&runtime, filler);
        let engine = plugin_engine(&plugin);
        tickers_at_rest(&born);
        let waits = ticker_waits(&born);
        let ticks = thread_ticks_outside_and_inside_the_kernel();
        let (wall, started) = (std::time::Instant::now(), bound_clock());
        let mut request_facts = facts(1);
        request_facts.budget_micros = 100_000;
        let decision = engine.decide(
            &request_facts,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let had = bound_clock().saturating_sub(started);
        let held = off_cpu_since(wall, started);
        let outside = had_outside_the_kernel_at_most(ticks, had);
        assert!(matches!(decision, Decision::Pick(_)), "the decision stands");
        if !the_close_rebuilt(CASE, &plugin, held, made) {
            return false;
        }
        if had >= LIMIT {
            let waited = least_ticker_wait_since(&waits, &born);
            let the_ticker_waited = waited.is_some_and(|waited| waited >= had / 2);
            assert!(
                (the_ticker_waited || outside < LIMIT) && made < TRIES,
                "the destructor's bound is its own, not the 100 ms frame: {had:?} on the clock it counts in try {made}, {outside:?} of it at most outside the kernel, and its ticker waited {waited:?} on a runqueue"
            );
            made_again(
                CASE,
                &format!(
                    "its ticker waited {waited:?} on a runqueue, and its thread had {outside:?} at most outside the kernel, of the {had:?} the decision had"
                ),
            );
            return false;
        }
        let s = plugin.stats();
        assert_eq!(
            (
                s.fuel_exhausted,
                s.traps,
                s.breaker_opens,
                s.lazy_instantiations
            ),
            (1, 0, 0, 1),
            "the destructor ran out, the instance went, the close rebuilt it: {s:?}"
        );
        true
    });
}
