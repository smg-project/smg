use std::sync::{
    atomic::{AtomicU8, Ordering},
    Arc,
};

use smg_grand_central::{
    engine::{Constraints, Decision, Profile, Scratch, WeightedScorer},
    plugins::{
        shared::{BreakerSpec, OpenDecisions},
        wasm::{LoadError, Plugin, Runtime, WasmFilter, WasmPicker, WasmScorer},
    },
};

use crate::{
    a_slow_try_an_instance_short_is_made_again, bound_clock, facts, four, load, load_slow, loaded,
    made_again, one_burn_micros, plugin_engine, plugin_whose_init_asks, pool, runtime,
    single_engine, spec, steered_runtime, steered_runtime_counting,
    support::wasm_guest::{self as guest, mode},
    the_frame_ended_the_rebuild, tried, warnings, FRAME_MICROS, INIT_FRAME, SLOW_CALIBRATION,
    SLOW_FRAME_MICROS, TRIES,
};
#[cfg(any(target_os = "linux", target_os = "macos"))]
use crate::{decide, excused, hold, off_cpu_since};

struct Took {
    on_the_wall: std::time::Duration,
    off_the_cpu: std::time::Duration,
}

fn decide_on_a_cold_slot(
    clock: &AtomicU8,
    steer: u8,
    cold: &Arc<Plugin>,
    neighbour: &Arc<Plugin>,
    budget_micros: u32,
) -> Took {
    let bound = cold.bind();
    let filters: Vec<Box<dyn smg_grand_central::engine::Filter>> =
        vec![Box::new(WasmFilter::new(bound.clone(), None))];
    let scorers = vec![
        WeightedScorer::of(Box::new(WasmScorer::new(bound.clone(), None)), 1.0),
        WeightedScorer::of(Box::new(WasmScorer::new(neighbour.bind(), None)), 1.0),
    ];
    let mut profile = Profile::of("cold-init".into(), Box::new(WasmPicker::new(bound, None)));
    profile.filters = filters;
    profile.scorers = scorers;
    let engine = single_engine(profile);
    cold.forget_instance();
    let mut request_facts = facts(1);
    request_facts.budget_micros = budget_micros;
    let (pool_facts, candidates) = (four(), pool(4));
    let (constraints, mut scratch) = (Constraints::default(), Scratch::new());
    clock.store(steer, Ordering::Relaxed);
    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
    let decision = engine.decide(
        &request_facts,
        &pool_facts,
        &candidates,
        &constraints,
        &mut scratch,
    );
    let on_the_wall = wall.elapsed();
    let on_the_cpu = bound_clock().saturating_sub(cpu);
    let took = Took {
        on_the_wall,
        off_the_cpu: on_the_wall.saturating_sub(on_the_cpu),
    };
    clock.store(0, Ordering::Relaxed);
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallbacks decide"
    );
    took
}

fn an_ended_init_leaves_the_budget_spent(cold: &Plugin, neighbour: &Plugin, made: u32) {
    let s = cold.stats();
    assert_eq!(
        (s.answered, s.budget_spent, s.breaker_opens),
        (0, 1, 0),
        "an init the budget's deadline ended spends the budget and opens nothing (try {made}): {s:?}"
    );
    assert!(
        cold.is_warm() || the_frame_ended_the_rebuild(cold.name()),
        "the close rebuilds the slot, unless the host says it ended that init at the frame's deadline too (try {made}): {s:?}; the host said {:?}",
        warnings(cold.name())
    );
    let n = neighbour.stats();
    assert_eq!(
        (n.answered, n.budget_spent),
        (0, 1),
        "the neighbour's open finds the remainder gone behind an ended init too (try {made}): {n:?}"
    );
}

#[test]
fn an_init_its_fuel_does_not_end_is_ended_at_its_bound_on_the_wall_clock() {
    // The clock's answer of two makes the guest's `init` spin.
    let clock = Arc::new(AtomicU8::new(3));
    let runtime = steered_runtime(&clock, std::time::Duration::ZERO);
    let mut spins = spec("init-spins", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    spins.config.push(mode::INIT_ASKS_THE_CLOCK);
    spins.fuel_per_micro = 100_000;
    let (started, cpu) = (std::time::Instant::now(), bound_clock());
    let err = Plugin::load(&runtime, spins).expect_err("the init was ended");
    let (took, spun) = (started.elapsed(), bound_clock().saturating_sub(cpu));
    assert!(
        matches!(&err, LoadError::Trap { reason, .. } if reason.contains("interrupt")),
        "ended on the clock, not on its fuel: {err}"
    );
    assert!(
        took >= std::time::Duration::from_millis(100) && spun < std::time::Duration::from_secs(2),
        "at its frame of a hundred milliseconds on the wall clock: {took:?} on the wall, {spun:?} on the thread's clock"
    );
}

#[test]
fn a_lazy_init_long_on_the_clock_is_the_decisions_budget_spent() {
    tried(a_lazy_init_long_on_the_clock_is_the_decisions_budget_spent_in_a_try);
}

fn a_lazy_init_long_on_the_clock_is_the_decisions_budget_spent_in_a_try(made: u32) -> bool {
    const CASE: &str = "a lazy init long on the clock";
    const NAP: std::time::Duration = std::time::Duration::from_millis(20);
    let clock = Arc::new(AtomicU8::new(0));
    let (runtime, naps) = steered_runtime_counting(&clock, NAP);
    let mut asks = spec("long-init", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    asks.config.push(mode::INIT_ASKS_THE_CLOCK);
    let cold = loaded(&runtime, asks);
    let neighbour = load(
        &runtime,
        "after-the-init",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let before = cold.stats().instantiations;
    let took = decide_on_a_cold_slot(&clock, 1, &cold, &neighbour, FRAME_MICROS).on_the_wall;
    let s = cold.stats();
    let begun = s.instantiations - before;
    let budget = std::time::Duration::from_micros(u64::from(FRAME_MICROS));
    let past_the_naps = took.saturating_sub(NAP * naps.load(Ordering::Relaxed));
    if begun == 2 && past_the_naps >= budget && made < TRIES {
        an_ended_init_leaves_the_budget_spent(&cold, &neighbour, made);
        made_again(
            CASE,
            &format!(
                "two instantiations begun for the one the decision pays, and {past_the_naps:?} on the wall clock past the clock's naps, its budget of {budget:?} or more"
            ),
        );
        return false;
    }
    assert_eq!(
        (
            begun,
            s.lazy_instantiations,
            s.answered,
            s.budget_spent,
            s.breaker_opens
        ),
        (1, 1, 0, 1, 0),
        "the init's 20 ms are the 10 ms decision's budget spent (try {made}, {past_the_naps:?} on the wall clock past the clock's naps): {s:?}"
    );
    assert!(cold.is_warm(), "the instance the init made is kept");
    let n = neighbour.stats();
    assert_eq!(
        (n.answered, n.budget_spent),
        (0, 1),
        "the neighbour's open finds the remainder gone: {n:?}"
    );
    true
}

#[test]
fn a_cold_slot_opened_under_a_spent_budget_makes_no_instance() {
    let (clock, runtime, cold) = plugin_whose_init_asks(20, |_| {});
    let neighbour = load(
        &runtime,
        "after-the-init",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    neighbour.forget_instance();
    let made = neighbour.stats().instantiations;
    decide_on_a_cold_slot(&clock, 1, &cold, &neighbour, FRAME_MICROS);
    let n = neighbour.stats();
    assert_eq!(
        (n.budget_spent, n.answered, n.breaker_opens),
        (1, 0, 0),
        "the open is the decision's budget spent and no failure: {n:?}"
    );
    assert_eq!(
        (n.instantiations - made, n.lazy_instantiations),
        (0, 0),
        "no `init` ran under nothing and the close rebuilt nothing: {n:?}"
    );
    assert!(
        !neighbour.is_warm(),
        "the slot is as cold as its open found it"
    );
}

#[test]
fn a_lazy_init_that_fails_long_on_the_clock_is_the_decisions_budget_spent_too() {
    let (clock, runtime, cold) = plugin_whose_init_asks(20, |_| {});
    let neighbour = load(
        &runtime,
        "after-the-init",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    decide_on_a_cold_slot(&clock, 2, &cold, &neighbour, FRAME_MICROS);
    let s = cold.stats();
    assert_eq!(
        (s.lazy_instantiations, s.answered, s.breaker_opens),
        (0, 0, 0),
        "the init refused: one failure, short of the breaker's five: {s:?}"
    );
    assert!(!cold.is_warm(), "a refused init leaves no instance");
    let n = neighbour.stats();
    assert_eq!(
        (n.answered, n.budget_spent),
        (0, 1),
        "the neighbour's open finds the remainder gone: {n:?}"
    );
}

#[test]
fn a_lazy_init_that_burns_its_frame_out_is_charged_its_fuel_at_the_calibration() {
    let mut made = 0;
    loop {
        made += 1;
        let (clock, runtime, cold) = plugin_whose_init_asks(0, |row| {
            row.fuel_per_micro = SLOW_CALIBRATION;
            row.budget_micros = SLOW_FRAME_MICROS;
        });
        let neighbour = load_slow(
            &runtime,
            "after-the-init",
            guest::record_guest(),
            mode::LEAST_IN_FLIGHT,
        );
        let before = cold.stats().fuel_used;
        let took = decide_on_a_cold_slot(&clock, 3, &cold, &neighbour, 100_000).on_the_wall;
        let s = cold.stats();
        let ended_on_the_clock =
            s.fuel_used - before < 99_000 && took >= INIT_FRAME && made < TRIES;
        assert!(
            ended_on_the_clock || s.fuel_used - before >= 99_000,
            "the fuel the failed init burnt is in the plugin's count (try {made}, the decision {took:?} on the wall clock): {s:?}"
        );
        // The plugin counts no budget spent: its `init` was granted its whole frame, so no clamp
        // ended it, though its charge took all that was left.
        assert_eq!(
            (
                s.lazy_instantiations,
                s.answered,
                s.breaker_opens,
                s.budget_spent
            ),
            (0, 0, 0, 0),
            "the init ended under its own frame: one failure, short of the breaker's five, and no budget spent of its own (try {made}): {s:?}"
        );
        assert!(
            !cold.is_warm(),
            "an init that ended so leaves no instance (try {made})"
        );
        let n = neighbour.stats();
        assert_eq!(
            (n.answered, n.budget_spent),
            (0, 1),
            "the init's charge, its fuel at the calibration or its time, is the whole 100 ms (try {made}): {n:?}"
        );
        if ended_on_the_clock {
            made_again(
                "a lazy init that burns its frame out",
                "the decision took the init frame or more on the wall clock, the clock of the init's bound, and the frame is unburnt",
            );
            continue;
        }
        break;
    }
}

#[test]
fn a_kept_lazy_init_is_charged_its_fuel_at_the_calibration() {
    tried(a_kept_lazy_init_is_charged_its_fuel_at_the_calibration_in_a_try);
}

fn a_kept_lazy_init_is_charged_its_fuel_at_the_calibration_in_a_try(made: u32) -> bool {
    const CASE: &str = "a kept lazy init is charged its fuel";
    let runtime = runtime();
    let mut row = spec("kept-init", guest::record_guest(), mode::BURN_IN_INIT);
    row.fuel_per_micro = 10;
    let cold = loaded(&runtime, row);
    let loaded = cold.stats();
    let init_micros = u32::try_from(loaded.fuel_used.div_ceil(10)).expect("fits");
    let neighbour = load(
        &runtime,
        "after-the-init",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let took =
        decide_on_a_cold_slot(&AtomicU8::new(0), 0, &cold, &neighbour, init_micros).on_the_wall;
    let s = cold.stats();
    let begun = s.instantiations - loaded.instantiations;
    let budget = std::time::Duration::from_micros(u64::from(init_micros));
    if begun == 2 && took >= budget && made < TRIES {
        an_ended_init_leaves_the_budget_spent(&cold, &neighbour, made);
        made_again(
            CASE,
            &format!(
                "two instantiations begun for the one the decision pays, and {took:?} on the wall clock, its budget of {budget:?} or more"
            ),
        );
        return false;
    }
    assert_eq!(
        (
            begun,
            s.lazy_instantiations,
            s.answered,
            s.budget_spent,
            s.breaker_opens
        ),
        (1, 1, 0, 1, 0),
        "the kept init's fuel at the calibration is the whole {init_micros} us budget (try {made}, the decision {took:?} on the wall clock): {s:?}"
    );
    assert!(cold.is_warm(), "the instance the init made is kept");
    let n = neighbour.stats();
    assert_eq!(
        (n.answered, n.budget_spent),
        (0, 1),
        "the neighbour's open finds the remainder gone: {n:?}"
    );
    true
}

#[test]
fn a_kept_lazy_init_is_charged_the_larger_of_its_terms_not_their_sum() {
    const CASE: &str = "a kept lazy init is charged the larger of its terms";
    const WAIT: std::time::Duration = std::time::Duration::from_millis(20);
    tried(|made| {
        let clock = Arc::new(AtomicU8::new(0));
        let (runtime, naps) = steered_runtime_counting(&clock, WAIT);
        let mut row = spec("burns-and-waits", guest::record_guest(), mode::BURN_IN_INIT);
        row.config.push(mode::INIT_ASKS_THE_CLOCK);
        row.fuel_per_micro = 10;
        let cold = loaded(&runtime, row);
        let init_micros = u32::try_from(cold.stats().fuel_used.div_ceil(10)).expect("fits");
        let neighbour = load(
            &runtime,
            "after-the-init",
            guest::record_guest(),
            mode::LEAST_IN_FLIGHT,
        );
        let off_the_cpu =
            decide_on_a_cold_slot(&clock, 1, &cold, &neighbour, init_micros + 10_000).off_the_cpu;
        let over_the_wait =
            std::time::Duration::from_micros(u64::from(init_micros)).saturating_sub(WAIT);
        let held =
            off_the_cpu.saturating_sub(WAIT * naps.load(Ordering::Relaxed)) >= over_the_wait / 2;
        let (s, n) = (cold.stats(), neighbour.stats());
        let read = (
            (
                s.lazy_instantiations,
                s.answered,
                s.budget_spent,
                s.breaker_opens,
            ),
            (n.answered, n.budget_spent),
        );
        if read != ((1, 4, 0, 0), (2, 0)) && held && made < TRIES {
            made_again(
                CASE,
                "the decision's thread was off the CPU half of what the init's fuel has over its wait",
            );
            return false;
        }
        assert_eq!(
            read.0,
            (1, 4, 0, 0),
            "the init's fuel is the larger term and leaves half the wait (try {made}, a hold read: {held}): {s:?}"
        );
        assert_eq!(
            read.1,
            (2, 0),
            "the neighbour answers under what is left (try {made}, a hold read: {held}): {n:?}"
        );
        true
    });
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_lazy_init_the_host_holds_on_every_cold_slot_is_one_slow_sample_however_it_ends() {
    const BUDGET_MICROS: u32 = 4_000;
    for steer in [1, 2] {
        let (clock, _runtime, plugin) = plugin_whose_init_asks(3, |row| {
            row.breaker = BreakerSpec::default();
            row.breaker.failures = 100;
        });
        let engine = plugin_engine(&plugin);
        let half = std::time::Duration::from_micros(u64::from(BUDGET_MICROS) / 2);
        let mut cheap = true;
        for seed in 1..=64 {
            plugin.forget_instance();
            clock.store(steer, Ordering::Relaxed);
            let cpu = bound_clock();
            let mut request_facts = facts(seed);
            request_facts.budget_micros = BUDGET_MICROS;
            let decision = engine.decide(
                &request_facts,
                &four(),
                &pool(4),
                &Constraints::default(),
                &mut Scratch::new(),
            );
            cheap &= bound_clock().saturating_sub(cpu) < half;
            clock.store(0, Ordering::Relaxed);
            assert!(matches!(decision, Decision::Pick(_)), "steer {steer}");
        }
        let s = plugin.stats();
        assert!(
            s.unread >= 1,
            "steer {steer}: the first held init's sample was slow by time nothing read: {s:?}"
        );
        if cheap {
            assert_eq!(
                s.breaker_opens, 0,
                "steer {steer}: one slow sample, the first: the inits after it were read: {s:?}"
            );
        } else {
            excused(
                "a lazy init the host holds on every cold slot",
                "a cold decision's thread had half the budget on the CPU",
            );
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_held_init_on_a_thread_a_late_call_armed_is_no_slow_sample() {
    const BUDGET_MICROS: u32 = 4_000;
    let name = "init-asks-armed";
    let clock = Arc::new(AtomicU8::new(0));
    let runtime = steered_runtime(&clock, std::time::Duration::from_millis(3));
    let mut row = spec(name, guest::record_guest(), mode::LOG_IN_SCORE);
    row.config.push(mode::INIT_ASKS_THE_CLOCK);
    // The held score's log line reaches the host's subscriber.
    row.log.per_second = 1_000;
    let plugin = loaded(&runtime, row);
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    hold(
        name,
        3 * std::time::Duration::from_micros(u64::from(FRAME_MICROS)),
        1,
    );
    let decision = decide(&engine, &candidates, 0);
    assert!(matches!(decision, Decision::Pick(_)), "the held decision");
    assert_eq!(
        plugin.stats().unread,
        1,
        "the late score was unread, and it armed the thread: {:?}",
        plugin.stats()
    );
    let half = std::time::Duration::from_micros(u64::from(BUDGET_MICROS) / 2);
    let mut cheap = true;
    for seed in 1..=63 {
        plugin.forget_instance();
        clock.store(1, Ordering::Relaxed);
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
        clock.store(0, Ordering::Relaxed);
        assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
    }
    let s = plugin.stats();
    if cheap {
        assert_eq!(
            s.unread, 1,
            "the held inits were read: nothing on an armed thread is counted again: {s:?}"
        );
        assert_eq!(
            s.breaker_opens, 0,
            "no held init was a slow sample: the window of sixty-four opens nothing: {s:?}"
        );
    } else {
        excused(
            "a held init on a thread a late call armed",
            "a cold decision's thread had half the budget on the CPU",
        );
    }
}

#[test]
fn a_lazy_init_slow_by_its_own_fuel_on_every_cold_slot_opens_the_window() {
    const CALIBRATION: u64 = 10;
    let runtime = runtime();
    let mut row = spec("init-burns", guest::record_guest(), mode::BURN_IN_INIT);
    row.fuel_per_micro = CALIBRATION;
    let plugin = loaded(&runtime, row);
    let init_micros = u32::try_from(plugin.stats().fuel_used.div_ceil(CALIBRATION)).expect("fits");
    let engine = plugin_engine(&plugin);
    let decide_cold = |seed: u64| {
        plugin.forget_instance();
        let mut request_facts = facts(seed);
        request_facts.budget_micros = init_micros / 3 * 4;
        let decision = engine.decide(
            &request_facts,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
    };
    for seed in 1..=63 {
        decide_cold(seed);
    }
    assert_eq!(
        plugin.stats().breaker_opens,
        0,
        "sixty-three decisions are one sample short of the window: {:?}",
        plugin.stats()
    );
    decide_cold(64);
    let s = plugin.stats();
    assert_eq!(
        s.breaker_opens, 1,
        "the sixty-fourth sample reads the window slow, by its fuel: {s:?}"
    );
}

#[test]
fn a_lazy_init_is_read_against_the_init_frame_under_a_request_with_no_budget() {
    const CASE: &str = "a lazy init under a request with no budget";
    const CALIBRATION: u64 = 10;
    tried(|made| {
        let runtime = runtime();
        let mut gauge = spec("init-gauge", guest::record_guest(), mode::BURN_IN_INIT);
        gauge.fuel_per_micro = CALIBRATION;
        let gauge = loaded(&runtime, gauge);
        let init_micros =
            u32::try_from(gauge.stats().fuel_used.div_ceil(CALIBRATION)).expect("fits");
        let mut row = spec(
            "init-under-no-budget",
            guest::record_guest(),
            mode::BURN_IN_INIT,
        );
        row.fuel_per_micro = CALIBRATION;
        row.budget_micros = init_micros / 50 * 21;
        let plugin = loaded(&runtime, row);
        let engine = plugin_engine(&plugin);
        let before = plugin.stats();
        let candidates = pool(4);
        let mut made_none: Option<std::time::Duration> = None;
        for seed in 1..=64 {
            plugin.forget_instance();
            let mut request_facts = facts(seed);
            request_facts.budget_micros = u32::MAX;
            let paid = plugin.stats().lazy_instantiations;
            let began = std::time::Instant::now();
            let decision = engine.decide(
                &request_facts,
                &four(),
                &candidates,
                &Constraints::default(),
                &mut Scratch::new(),
            );
            let took = began.elapsed();
            assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
            if plugin.stats().lazy_instantiations == paid {
                made_none = Some(made_none.map_or(took, |shortest| shortest.min(took)));
            }
        }
        let s = plugin.stats();
        let (begun, paid) = (
            s.instantiations - before.instantiations,
            s.lazy_instantiations - before.lazy_instantiations,
        );
        let took = made_none.unwrap_or_default();
        if a_slow_try_an_instance_short_is_made_again(CASE, (begun, paid), took, made >= TRIES) {
            return false;
        }
        assert_eq!(
            (begun, paid),
            (64, 64),
            "every decision paid an `init` (try {made}, the shortest decision that made none {made_none:?} on the wall clock): {s:?}"
        );
        assert_eq!(
            (s.fuel_exhausted, s.traps, s.budget_spent, s.breaker_opens),
            (0, 0, 0, 0),
            "no sample read slow: {s:?}"
        );
        true
    });
}

#[test]
fn a_lazy_inits_time_is_in_the_sample_of_the_decision_that_paid_it_alone() {
    const CALIBRATION: u64 = 10;
    let runtime = runtime();
    let mut row = spec("init-burns", guest::record_guest(), mode::BURN_IN_INIT);
    row.fuel_per_micro = CALIBRATION;
    let plugin = loaded(&runtime, row);
    let init_micros = u32::try_from(plugin.stats().fuel_used.div_ceil(CALIBRATION)).expect("fits");
    let engine = plugin_engine(&plugin);
    let decide_under = |seed: u64| {
        let mut request_facts = facts(seed);
        request_facts.budget_micros = init_micros / 3 * 4;
        let decision = engine.decide(
            &request_facts,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
    };
    plugin.forget_instance();
    decide_under(1);
    for seed in 2..=65 {
        decide_under(seed);
    }
    let s = plugin.stats();
    assert_eq!(
        (s.lazy_instantiations, s.breaker_opens),
        (1, 0),
        "one decision paid the init and its sample alone is slow: {s:?}"
    );
}

#[test]
fn a_lazy_inits_frame_is_in_the_frames_of_the_decision_that_paid_it_alone() {
    let runtime = runtime();
    let burn_fuel = u64::from(one_burn_micros(&runtime)) * SLOW_CALIBRATION;
    let calibration = burn_fuel.div_ceil(30_000).max(1);
    let burn_micros = u32::try_from(burn_fuel.div_ceil(calibration)).expect("fits");
    let mut near = spec(
        "near-behind-an-init",
        guest::record_guest(),
        mode::BURN_IN_STAGES,
    );
    near.fuel_per_micro = calibration;
    near.budget_micros = burn_micros * 10 / 9;
    let plugin = loaded(&runtime, near);
    let engine = plugin_engine(&plugin);
    let made = plugin.stats().lazy_instantiations;
    plugin.forget_instance();
    for seed in 1..=65 {
        let mut request_facts = facts(seed);
        request_facts.budget_micros = u32::MAX;
        let decision = engine.decide(
            &request_facts,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        assert!(
            matches!(decision, Decision::Pick(_)),
            "decision {seed}: {decision:?}"
        );
    }
    let stats = plugin.stats();
    assert_eq!(
        stats.lazy_instantiations - made,
        1,
        "the first decision paid the one `init`: {stats:?}"
    );
    assert_eq!(
        (stats.fuel_exhausted, stats.traps, stats.budget_spent),
        (0, 0, 0),
        "every call fit its frame: {stats:?}"
    );
    assert_eq!(
        stats.breaker_opens, 1,
        "the warm samples read slow over the frames of their own calls: {stats:?}"
    );
}

#[test]
fn an_inits_sample_is_read_over_the_init_frame_alone_behind_a_decision_that_charged_calls() {
    let (clock, _runtime, plugin) = plugin_whose_init_asks(0, |row| {
        row.fuel_per_micro = SLOW_CALIBRATION;
        row.budget_micros = SLOW_FRAME_MICROS;
        row.breaker = BreakerSpec::default();
        row.breaker.failures = 100;
    });
    let engine = plugin_engine(&plugin);
    let decide_at = |steer: u8, seed: u64| {
        clock.store(steer, Ordering::Relaxed);
        let mut request_facts = facts(seed);
        request_facts.budget_micros = u32::MAX;
        let decision = engine.decide(
            &request_facts,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        clock.store(0, Ordering::Relaxed);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "decision {seed}: {decision:?}"
        );
    };
    decide_at(0, 0);
    let warm = plugin.stats();
    assert_eq!(
        (warm.answered, warm.lazy_instantiations),
        (4, 0),
        "four calls on the instance the load made: {warm:?}"
    );
    for seed in 1..=64 {
        plugin.forget_instance();
        decide_at(3, seed);
    }
    let stats = plugin.stats();
    assert_eq!(
        (stats.answered, stats.lazy_instantiations),
        (4, 0),
        "no cold decision kept an instance or charged a call: {stats:?}"
    );
    assert_eq!(
        stats.breaker_opens, 1,
        "each `init` is the whole of its own frame, and the window reads slow: {stats:?}"
    );
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_call_its_own_bound_ended_marks_no_later_decision() {
    const CASE: &str = "a call its own bound ended marks no later decision";
    const OWN_FRAME_MICROS: u32 = 100_000;
    const BUDGET_MICROS: u32 = 50_000;
    const WAIT: std::time::Duration = std::time::Duration::from_millis(30);
    // The clock's answer of zero keeps the held `init`, of one refuses it.
    for steer in [1, 2] {
        tried(|made| {
            let clock = Arc::new(AtomicU8::new(0));
            let runtime = steered_runtime(&clock, WAIT);
            let mut row = spec(
                "ended-then-held",
                guest::record_guest(),
                mode::SPIN_IN_SCORE,
            );
            row.config.push(mode::INIT_ASKS_THE_CLOCK);
            // No call runs out of fuel: the clock ends the score that spins.
            row.fuel_per_micro = 20_000_000;
            row.budget_micros = OWN_FRAME_MICROS;
            let plugin = loaded(&runtime, row);
            let engine = plugin_engine(&plugin);
            let decide_cold = |seed: u64, budget_micros: u32| {
                plugin.forget_instance();
                let (wall, cpu) = (std::time::Instant::now(), bound_clock());
                let mut request_facts = facts(seed);
                request_facts.budget_micros = budget_micros;
                let decision = engine.decide(
                    &request_facts,
                    &four(),
                    &pool(4),
                    &Constraints::default(),
                    &mut Scratch::new(),
                );
                let on_the_wall = wall.elapsed();
                let off_the_cpu = on_the_wall.saturating_sub(bound_clock().saturating_sub(cpu));
                assert!(
                    matches!(decision, Decision::Pick(_)),
                    "steer {steer}: decision {seed}: {decision:?}"
                );
                (on_the_wall, off_the_cpu)
            };
            let stood = plugin.stats();
            let (took, off_the_cpu) = decide_cold(1, u32::MAX);
            let first = plugin.stats();
            let (begun, paid) = (
                first.instantiations - stood.instantiations,
                first.lazy_instantiations - stood.lazy_instantiations,
            );
            if (begun, paid) == (1, 0)
                && a_slow_try_an_instance_short_is_made_again(
                    CASE,
                    (begun, paid),
                    took,
                    made >= TRIES,
                )
            {
                return false;
            }
            let frame = std::time::Duration::from_micros(u64::from(OWN_FRAME_MICROS));
            if off_the_cpu >= frame && made < TRIES {
                made_again(
                    CASE,
                    "the first decision's thread was off the CPU a whole frame of the plugin",
                );
                return false;
            }
            assert_eq!(
                (first.fuel_exhausted, first.budget_spent, first.unread),
                (1, 0, 0),
                "steer {steer}: the plugin's own bound ended its score (try {made}, the thread off the CPU {off_the_cpu:?}): {first:?}"
            );
            clock.store(steer, Ordering::Relaxed);
            decide_cold(2, BUDGET_MICROS);
            clock.store(0, Ordering::Relaxed);
            let s = plugin.stats();
            assert_eq!(
                (s.fuel_exhausted, s.unread),
                (1, 1),
                "steer {steer}: the held decision's sample is its own, and nothing read it (try {made}): {s:?}"
            );
            true
        });
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_sample_slow_by_time_nothing_read_is_in_its_window_as_it_is() {
    const CASE: &str = "a sample slow by time nothing read is in its window";
    const CALIBRATION: u64 = 30;
    const WAIT_MICROS: u32 = 60_000;
    let micros = |n: u32| std::time::Duration::from_micros(u64::from(n));
    tried(|made| {
        let clock = Arc::new(AtomicU8::new(0));
        let (runtime, naps) = steered_runtime_counting(&clock, micros(WAIT_MICROS));
        let mut row = spec("init-burns-held", guest::record_guest(), mode::BURN_IN_INIT);
        row.config.push(mode::INIT_ASKS_THE_CLOCK);
        row.fuel_per_micro = CALIBRATION;
        let plugin = loaded(&runtime, row);
        let init_micros =
            u32::try_from(plugin.stats().fuel_used.div_ceil(CALIBRATION)).expect("fits");
        assert!(
            init_micros / 2 * 3 < WAIT_MICROS,
            "the wait is past half a budget of three such inits: {init_micros}"
        );
        let engine = plugin_engine(&plugin);
        let decide_cold = |seed: u64, steer: u8, budget_micros: u32| {
            plugin.forget_instance();
            clock.store(steer, Ordering::Relaxed);
            let (wall, cpu) = (std::time::Instant::now(), bound_clock());
            let mut request_facts = facts(seed);
            request_facts.budget_micros = budget_micros;
            let decision = engine.decide(
                &request_facts,
                &four(),
                &pool(4),
                &Constraints::default(),
                &mut Scratch::new(),
            );
            let off_the_cpu = off_cpu_since(wall, cpu);
            clock.store(0, Ordering::Relaxed);
            assert!(matches!(decision, Decision::Pick(_)), "decision {seed}");
            off_the_cpu
        };
        let first = init_micros * 3;
        let off_the_cpu = decide_cold(1, 1, first);
        let napped = micros(WAIT_MICROS) * naps.load(Ordering::Relaxed);
        let mut held =
            off_the_cpu.saturating_sub(napped) >= micros(first.saturating_sub(WAIT_MICROS) / 2);
        let unread_after_the_first = plugin.stats().unread;
        let slow = init_micros / 3 * 4;
        for seed in 2..=33 {
            held |= decide_cold(seed, 0, slow) >= micros(slow / 2);
        }
        let quarter = init_micros * 4;
        for seed in 34..=63 {
            held |= decide_cold(seed, 0, quarter) >= micros(quarter / 2);
        }
        let opens_before_the_last = plugin.stats().breaker_opens;
        held |= decide_cold(64, 0, quarter) >= micros(quarter / 2);
        let s = plugin.stats();
        if held && made < TRIES {
            made_again(CASE, "a decision's thread was off the CPU half its budget");
            return false;
        }
        assert_eq!(
            unread_after_the_first, 1,
            "the held init's sample was slow by time nothing read (try {made}, a hold read: {held}): {s:?}"
        );
        assert_eq!(
            opens_before_the_last, 0,
            "sixty-three decisions are one sample short of the window (try {made}, a hold read: {held}): {s:?}"
        );
        assert_eq!(
            (s.unread, s.breaker_opens),
            (1, 1),
            "thirty-three slow samples, the held one as it is: the median reads slow (try {made}, a hold read: {held}): {s:?}"
        );
        true
    });
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn two_clamped_inits_the_host_holds_are_one_slow_sample() {
    const CASE: &str = "two clamped inits the host holds";
    const NAP: std::time::Duration = std::time::Duration::from_millis(4);
    tried(|made| {
        const BUDGET_MICROS: u32 = 2_000;
        let clock = Arc::new(AtomicU8::new(0));
        let runtime = steered_runtime(&clock, NAP);
        let mut heavy = spec(
            "clamped-and-held",
            guest::record_guest(),
            mode::BURN_IN_INIT,
        );
        heavy.config.push(mode::INIT_ASKS_THE_CLOCK);
        // A tenth of the default calibration: in fuel the init's burn outlasts
        // the 2 ms budget, so the remainder clamps it.
        heavy.fuel_per_micro = 100;
        let plugin = loaded(&runtime, heavy);
        let engine = plugin_engine(&plugin);
        let decide = |seed: u64, budget_micros: u32| {
            let mut request_facts = facts(seed);
            request_facts.budget_micros = budget_micros;
            let decision = engine.decide(
                &request_facts,
                &four(),
                &pool(4),
                &Constraints::default(),
                &mut Scratch::new(),
            );
            assert!(matches!(decision, Decision::Pick(_)), "seed {seed}");
        };
        clock.store(1, Ordering::Relaxed);
        let budget = std::time::Duration::from_micros(u64::from(BUDGET_MICROS));
        let mut cheap = true;
        for seed in 1..=2 {
            plugin.forget_instance();
            let cpu = bound_clock();
            decide(seed, BUDGET_MICROS);
            cheap &= bound_clock().saturating_sub(cpu) < budget;
        }
        clock.store(0, Ordering::Relaxed);
        let ended = the_frame_ended_the_rebuild(plugin.name());
        let s = plugin.stats();
        let rebuilt = (s.budget_spent, s.lazy_instantiations, s.breaker_opens);
        if rebuilt != (2, 2, 0) && ended && made < TRIES {
            made_again(
                CASE,
                "the host ended a close's rebuild at the init frame's deadline, on the wall clock",
            );
            return false;
        }
        assert_eq!(
            rebuilt,
            (2, 2, 0),
            "two clamped inits, each rebuilt at its close (try {made}, the host said the frame ended a rebuild: {ended}): {s:?}"
        );
        assert!(
            s.unread >= 1,
            "the first clamped init's sample was slow by time nothing read: {s:?}"
        );
        for seed in 3..=64 {
            decide(seed, FRAME_MICROS);
        }
        let s = plugin.stats();
        if cheap {
            assert_eq!(
                s.breaker_opens, 0,
                "one sample past the budget, the first: the second init was read: {s:?}"
            );
        } else {
            excused(CASE, "a cold decision's thread had the budget on the CPU");
        }
        true
    });
}

fn runtime_steered_for(steer: &Arc<AtomicU8>, asks: &Arc<AtomicU8>) -> Arc<Runtime> {
    let (steer, asks) = (Arc::clone(steer), Arc::clone(asks));
    Arc::new(
        Runtime::with_clock(&OpenDecisions::new(), move || {
            let armed = asks
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1))
                .is_ok();
            match steer.load(Ordering::Relaxed) {
                value if armed && value != 0 => u64::from(value - 1),
                _ => 0,
            }
        })
        .expect("a runtime"),
    )
}

#[test]
fn a_cold_init_that_traps_short_of_its_clamp_is_its_own_failure() {
    const CASE: &str = "a cold init that traps short of its clamp";
    const HELD: &str = "a plugin counted the decision's budget spent, and the decision took half its budget or more on the wall clock";
    const BUDGET_MICROS: u32 = 90_000;
    // The witness reads the wall clock: the thread's own clock can count a runner's hold or
    // slowdown as the thread's time.
    let half = std::time::Duration::from_micros(u64::from(BUDGET_MICROS) / 2);
    tried(|made| {
        let clock = Arc::new(AtomicU8::new(0));
        let asks = Arc::new(AtomicU8::new(0));
        let runtime = runtime_steered_for(&clock, &asks);
        let mut row = spec("traps-once", guest::record_guest(), mode::LEAST_IN_FLIGHT);
        row.config.push(mode::INIT_ASKS_THE_CLOCK);
        row.breaker = BreakerSpec::default();
        row.breaker.failures = 2;
        let cold = loaded(&runtime, row);
        let neighbour = load(
            &runtime,
            "after-the-init",
            guest::record_guest(),
            mode::LEAST_IN_FLIGHT,
        );
        let loaded = cold.stats().instantiations;
        // The open's clock read and its `init`'s ask read three, which makes that `init` trap; an
        // `init` after it would go on.
        asks.store(2, Ordering::Relaxed);
        let mut held =
            decide_on_a_cold_slot(&clock, 4, &cold, &neighbour, BUDGET_MICROS).on_the_wall >= half;
        let (s, n) = (cold.stats(), neighbour.stats());
        let first = (
            (
                s.budget_spent,
                s.instantiations - loaded,
                s.lazy_instantiations,
                s.breaker_opens,
            ),
            cold.is_warm(),
            (n.answered, n.budget_spent),
        );
        if (s.budget_spent != 0 || n.budget_spent != 0) && held && made < TRIES {
            made_again(CASE, HELD);
            return false;
        }
        assert_eq!(
            first.0,
            (0, 1, 0, 0),
            "the trap is the init's own: no budget spent, no rebuild at the close (try {made}, half the budget on the wall clock: {held}): {s:?}"
        );
        assert!(!first.1, "the next decision's open tries the init");
        assert_eq!(
            first.2,
            (2, 0),
            "the neighbour's open is fed and answers under what is left: {n:?}"
        );
        asks.store(2, Ordering::Relaxed);
        held =
            decide_on_a_cold_slot(&clock, 4, &cold, &neighbour, BUDGET_MICROS).on_the_wall >= half;
        let s = cold.stats();
        let second = (s.budget_spent, s.instantiations - loaded, s.breaker_opens);
        if s.budget_spent != 0 && held && made < TRIES {
            made_again(CASE, HELD);
            return false;
        }
        assert_eq!(
            second,
            (0, 2, 1),
            "the second decision's trap is the second failure (try {made}, half the budget on the wall clock: {held}): {s:?}"
        );
        true
    });
}
