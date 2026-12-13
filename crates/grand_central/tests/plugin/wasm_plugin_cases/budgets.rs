//! How plugin calls share a decision budget, how the frame bounds a call on the clock, and who is
//! charged when the budget is spent.

use std::sync::Arc;

#[cfg(any(target_os = "linux", target_os = "macos"))]
use smg_grand_central::{
    engine::{Candidate, RequestFacts},
    stages::Lifecycle,
};
use smg_grand_central::{
    engine::{
        Constraints, Decision, Engine, PairPools, PoolFacts, Profile, Scratch, WeightedScorer,
        WorkerId,
    },
    plugins::{
        shared::OpenDecisions,
        wasm::{Plugin, Runtime, WasmFilter, WasmPicker, WasmScorer},
    },
    stages::Best,
};

use crate::{
    bound_clock, decide, decide_until_open, decide_with, excused, facts, four,
    held_counts_are_made_again, load, load_slow, loaded, made_again, no_hold, off_cpu_since,
    pair_engine, plugin_engine, plugin_profile, pool, runtime, said, shadowed_engine,
    single_engine, spec,
    support::wasm_guest::{self as guest, mode},
    the_close_rebuilt, the_neighbour_stays, timed, tried, FRAME_MICROS, INIT_FRAME,
    SLOW_CALIBRATION, SLOW_FRAME_MICROS, TRIES, UNTIMED_BUDGET_MICROS,
};

#[test]
fn the_decisions_budget_bounds_the_sum_of_its_calls() {
    const CASE: &str = "the decision's budget and the sum of its calls";
    /// Under half the constructor's fuel-time (over 200 microseconds at this calibration), the
    /// cheapest call: no shorter hold has a call charged its time rather than its fuel.
    const A_HOLD: std::time::Duration = std::time::Duration::from_micros(100);
    tried(|made| {
        let runtime = runtime();
        let mut burner = spec("burner", guest::record_guest(), mode::BURN_IN_STAGES);
        // The request remainder is the only cap at this frame size.
        burner.budget_micros = u32::MAX;
        burner.fuel_per_micro = SLOW_CALIBRATION;
        let fuel_per_micro = burner.fuel_per_micro;
        let plugin = loaded(&runtime, burner);
        let engine = plugin_engine(&plugin);
        let candidates = pool(4);
        let mut pool_facts = PoolFacts::default();
        pool_facts.pool_size = 4;
        pool_facts.generation = 1;
        let decide_under = |budget_micros: u32, seed: u64| {
            let mut facts = facts(seed);
            facts.budget_micros = budget_micros;
            engine.decide(
                &facts,
                &pool_facts,
                &candidates,
                &Constraints::default(),
                &mut Scratch::new(),
            )
        };
        let before = plugin.stats().fuel_used;
        assert!(matches!(
            decide_under(SLOW_FRAME_MICROS, 1),
            Decision::Pick(_)
        ));
        let one = plugin.stats();
        let whole = one.fuel_used - before;
        assert_eq!(
            (one.answered, one.budget_gone, one.fuel_exhausted),
            (4, 0, 0)
        );
        // Two and a half stage burns leave the picker short.
        let per_call = whole / 3;
        let budget_micros =
            u32::try_from((per_call * 5 / 2).div_ceil(fuel_per_micro)).expect("fits");
        let (wall, cpu) = (std::time::Instant::now(), bound_clock());
        let decision = decide_under(budget_micros, 2);
        let held = off_cpu_since(wall, cpu);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the fallbacks decide"
        );
        let two = plugin.stats();
        // A hold inside the constructor is charged as time, past its fuel: the picker's run-out is
        // then the decision's budget spent, not the plugin's own, and the decision is made again.
        let ran_out = (
            two.answered - one.answered,
            two.budget_gone,
            two.fuel_exhausted,
            two.traps,
        );
        if ran_out != (3, 0, 1, 0) && held >= A_HOLD && made < TRIES {
            made_again(
                CASE,
                &format!("the second decision's thread was off the CPU {held:?}: a call was charged its time, past its fuel"),
            );
            return false;
        }
        assert_eq!(
            ran_out,
            (3, 0, 1, 0),
            "the constructor, the filter and the scorer answered, and the picker's grant was the remainder and ran out: the calls together exceeded the budget (try {made}, the thread off the CPU {held:?}): {two:?}"
        );
        // The close rebuilds the dropped instance: one `init`, as costly as the load's (`before`),
        // outside the decision's budget.
        let init = before;
        assert!(
            two.fuel_used - one.fuel_used <= u64::from(budget_micros) * fuel_per_micro + init,
            "no decision burns past its budget: {two:?}"
        );
        the_close_rebuilt(CASE, &plugin, held, made)
    });
}

#[test]
fn a_bulk_memory_loop_meets_the_frames_bound_on_the_clock() {
    tried(a_bulk_memory_loop_meets_the_frames_bound_on_the_clock_in_a_try);
}

fn a_bulk_memory_loop_meets_the_frames_bound_on_the_clock_in_a_try(made: u32) -> bool {
    const CASE: &str = "a bulk-memory loop";
    let runtime = runtime();
    // Fuel charges a fill by size. At this calibration fuel would last seconds,
    // so only the clock can stop the loop within the test bound.
    let mut filler = spec("filler", guest::record_guest(), mode::FILL_IN_SCORE);
    filler.fuel_per_micro = 20_000_000;
    let plugin = loaded(&runtime, filler);
    let engine = plugin_engine(&plugin);
    let (wall, started) = (std::time::Instant::now(), bound_clock());
    assert!(
        matches!(decide(&engine, &pool(4), 1), Decision::Pick(_)),
        "the fallback scorer decided"
    );
    let had = bound_clock().saturating_sub(started);
    let off_the_cpu = wall.elapsed().saturating_sub(had);
    let stats = plugin.stats();
    assert_eq!(
        (stats.fuel_exhausted, stats.traps),
        (1, 0),
        "the frame ran out on the clock, not on fuel: {stats:?}"
    );
    // The bound ended the call, so it is the plugin's and never unread. A runner hold can make the
    // decision's other calls unread, so assert the count only where the thread kept the CPU.
    let a_hold = std::time::Duration::from_micros(u64::from(FRAME_MICROS) / 4);
    if off_the_cpu < a_hold {
        assert_eq!(
            stats.unread, 0,
            "a call its bound ended is never unread: {stats:?}"
        );
    } else {
        excused(
            "a bulk-memory loop",
            "the decision's thread was off the CPU a quarter of the frame",
        );
    }
    // Read the clock the bound counts, this thread's CPU time: the wall clock reads more on a
    // starved runner. An interrupt leaves the store's fuel counter unsynced, so the call's fuel
    // reads short of what it burnt.
    let bound = std::time::Duration::from_micros(u64::from(FRAME_MICROS) * 20);
    // A late runtime tick or slow fill can overshoot the bound at the next guest
    // check. Retry an overshoot with a quarter-frame off-CPU witness, up to `TRIES`.
    if had >= bound && off_the_cpu >= a_hold && made < TRIES {
        made_again(
            CASE,
            &format!(
                "the decision's thread was off the CPU {off_the_cpu:?} and had {had:?} on its own clock, the case's bound of {bound:?} or more"
            ),
        );
        return false;
    }
    assert!(
        had < bound,
        "the bound held: {had:?} on the clock it counts, for a {FRAME_MICROS} us frame"
    );
    the_close_rebuilt(CASE, &plugin, off_the_cpu, made)
}

#[test]
fn a_pair_shares_one_decision_budget() {
    let runtime = runtime();
    let mut burner = spec("pair-burner", guest::record_guest(), mode::BURN_IN_STAGES);
    burner.budget_micros = u32::MAX;
    burner.fuel_per_micro = SLOW_CALIBRATION;
    let fuel_per_micro = burner.fuel_per_micro;
    let plugin = loaded(&runtime, burner);
    let single = plugin_engine(&plugin);
    let before = plugin.stats().fuel_used;
    let facts_of = |budget_micros: u32| {
        let mut facts = facts(1);
        facts.budget_micros = budget_micros;
        facts
    };
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 4;
    pool_facts.generation = 1;
    single.decide(
        &facts_of(SLOW_FRAME_MICROS),
        &pool_facts,
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let per_call = (plugin.stats().fuel_used - before) / 3;
    let init = before;
    // Four calls' worth is short of the pair's six (three a side): it runs out only if the two
    // sides draw on one budget.
    let budget_micros = u32::try_from((per_call * 4).div_ceil(fuel_per_micro)).expect("fits");
    let shared = plugin_profile(&plugin, None, None, None);
    let pair = pair_engine(vec![shared], 0);
    let before = plugin.stats().fuel_used;
    let mut prefills = pool(3);
    let mut decodes = pool(4);
    for c in prefills.iter_mut().chain(decodes.iter_mut()) {
        c.pair_class = 7;
    }
    for (i, c) in decodes.iter_mut().enumerate() {
        c.id = WorkerId(200 + i as u64);
    }
    let mut record = PoolFacts::default();
    record.pool_size = 7;
    record.generation = 1;
    let mut pools = PairPools::default();
    pools.prefills = &prefills;
    pools.decodes = &decodes;
    let decision = pair.decide_pair(
        &facts_of(budget_micros),
        &record,
        pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallbacks decide"
    );
    let stats = plugin.stats();
    assert!(
        stats.fuel_used - before <= u64::from(budget_micros) * fuel_per_micro + init,
        "both sides drew on one budget, the close's rebuild aside: {stats:?}"
    );
    assert!(
        stats.fuel_exhausted + stats.budget_spent >= 1,
        "the later side met the remainder the earlier side spent: {stats:?}"
    );
    assert_eq!(
        stats.budget_gone, 0,
        "nothing was gone on arrival: {stats:?}"
    );
}

/// The destructor has its own small frame even after the decision budget is spent.
#[test]
fn a_spent_budget_drops_no_healthy_instance() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "thrifty",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let engine = plugin_engine(&plugin);
    // Every call is charged at least a microsecond: the constructor, the filter and the scorer
    // spend all three, so the picker finds nothing left.
    let mut facts = facts(1);
    facts.budget_micros = 3;
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 4;
    pool_facts.generation = 1;
    let decision = engine.decide(
        &facts,
        &pool_facts,
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallbacks decide"
    );
    let stats = plugin.stats();
    assert!(
        stats.budget_spent >= 1,
        "a later call met the spent remainder: {stats:?}"
    );
    assert_eq!(
        (stats.fuel_exhausted, stats.traps, stats.instantiations),
        (0, 0, 1),
        "no fault, no rebuild: {stats:?}"
    );
    assert!(
        plugin.is_warm(),
        "the instance stands through the destructor's own frame"
    );
}

/// The second call's bound is what the first left, not its whole frame, so a long fill that
/// answers and an endless one end at the budget together. The counts are those of a host with a
/// thread clock.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn the_decisions_cpu_is_bounded_by_its_budget_whatever_the_fuel() {
    const CASE: &str = "the decision's CPU is bounded by its budget";
    const BUDGET: std::time::Duration = std::time::Duration::from_secs(1);
    tried(|made| {
        let runtime = runtime();
        let mut spec = spec(
            "fill-then-fill",
            guest::record_guest(),
            mode::FILL_IN_FILTER_THEN_FILL,
        );
        spec.fuel_per_micro = 20_000_000;
        spec.budget_micros = 1_000_000;
        let plugin = loaded(&runtime, spec);
        // Fuel lasts past the test bound. Probe after each fill stage to tell
        // whether the second ran and to exclude unbudgeted close work.
        let asked = Arc::new(std::sync::OnceLock::new());
        let scored = Arc::new(std::sync::OnceLock::new());
        let mut profile = plugin_profile(&plugin, None, None, None);
        profile
            .filters
            .push(Box::new(SaysWhenAsked(Arc::clone(&asked))));
        profile.scorers.push(WeightedScorer::of(
            Box::new(ReadsTheClockWhenAsked(Arc::clone(&scored))),
            1.0,
        ));
        let engine = single_engine(profile);
        let cpu_before = bound_clock();
        let started = std::time::Instant::now();
        let mut request_facts = facts(1);
        request_facts.budget_micros = 1_000_000;
        let mut pool_facts = PoolFacts::default();
        pool_facts.pool_size = 4;
        pool_facts.generation = 1;
        let decision = engine.decide(
            &request_facts,
            &pool_facts,
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let elapsed = started.elapsed();
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the fallbacks decide"
        );
        let cpu = bound_clock().saturating_sub(cpu_before);
        let off_the_cpu = elapsed.saturating_sub(cpu);
        let stats = plugin.stats();
        // If the second fill runs out, fuel and elapsed time disagree on who
        // spent the budget. Count that ambiguity as unread and arm the thread
        // without charging the breaker's failure count.
        assert_eq!(stats.traps, 0, "{stats:?}");
        assert_eq!(
            (
                stats.fuel_exhausted,
                stats.budget_spent,
                stats.breaker_opens
            ),
            (0, 1, 0),
            "the decision's budget was spent, by a run-out or with no call: {stats:?}"
        );
        if !the_close_rebuilt(CASE, &plugin, off_the_cpu, made) {
            return false;
        }
        // The first fill can spend the wall budget before the second is called. The host's filter
        // time says so; fuel cannot, as a call the clock ends reads as no fuel burnt.
        let ran_out = (stats.unread, stats.stalls, stats.lazy_instantiations);
        let long_fill = asked
            .get()
            .expect("the host's filter is asked behind the plugin's")
            .duration_since(started);
        let uncalled = long_fill >= BUDGET;
        let held = off_the_cpu >= BUDGET / 2;
        if ran_out != (1, 0, 1) && (uncalled || held) && made < TRIES {
            made_again(
                CASE,
                &format!(
                    "the long fill ended {long_fill:?} into the decision, past its budget ({uncalled}), or the thread was off the CPU half the budget ({held}): {elapsed:?} on the wall, {cpu:?} on the thread's clock"
                ),
            );
            return false;
        }
        assert_eq!(
            ran_out,
            (1, 0, 1),
            "the run-out was counted with the calls nothing read, and its instance went (try {made}, {elapsed:?} on the wall, {cpu:?} on the thread's clock): {stats:?}"
        );
        // The first 800 fills take about 200 to 400 ms and answer. The endless fill gets what is
        // left, so both end within milliseconds of the budget; a whole 1 s frame for it would end
        // 0.2 s or more past it, so the line is the budget and a tenth. Read thread CPU time (the
        // clock the bound counts; the wall clock reads more on a starved runner) at the scorer,
        // before the close rebuilds the slot.
        let calls = scored
            .get()
            .expect("the host's scorer is asked behind the plugin's")
            .saturating_sub(cpu_before);
        assert!(
            calls < std::time::Duration::from_millis(1_100),
            "the two calls ended at the budget on the clock its bound counts: {calls:?}; the decision whole {cpu:?}, {elapsed:?} on the wall"
        );
        true
    });
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[derive(Debug)]
struct SaysWhenAsked(Arc<std::sync::OnceLock<std::time::Instant>>);

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl smg_grand_central::engine::Filter for SaysWhenAsked {
    fn name(&self) -> &'static str {
        "says-when-asked"
    }

    fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        self.0.get_or_init(std::time::Instant::now);
        true
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
#[derive(Debug)]
struct ReadsTheClockWhenAsked(Arc<std::sync::OnceLock<std::time::Duration>>);

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl Lifecycle for ReadsTheClockWhenAsked {}

#[cfg(any(target_os = "linux", target_os = "macos"))]
impl smg_grand_central::engine::Scorer for ReadsTheClockWhenAsked {
    fn name(&self) -> &'static str {
        "reads-the-clock-when-asked"
    }

    fn score(
        &self,
        _: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        out: &mut [f32],
    ) -> smg_grand_central::engine::TieBand {
        self.0.get_or_init(bound_clock);
        out.fill(0.0);
        smg_grand_central::engine::TieBand::NORMALIZED
    }
}

/// Marshalling adds time without fuel, so the first unread run-out arms the thread. After that a
/// run-out is the plugin's own: the failure rule opens the breaker at the fifth, before the
/// ring's first read at the 64th decision.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn a_lone_spinner_on_an_armed_thread_is_charged_and_the_failure_rule_opens_it() {
    let runtime = runtime();
    let spinner = load(
        &runtime,
        "lone-spinner",
        guest::record_guest(),
        mode::SPIN_IN_SCORE,
    );
    let engine = plugin_engine(&spinner);
    let candidates = pool(4);
    let decide = |seed: u64| {
        engine.decide(
            &timed(seed),
            &four(),
            &candidates,
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };
    let (decisions, on_the_cpu) = decide_until_open(&spinner, decide);
    let s = spinner.stats();
    assert_eq!(
        (s.traps, s.breaker_opens),
        (0, 1),
        "the spinner's breaker opened once, on no trap: {s:?}"
    );
    assert!(
        s.unread >= 1,
        "the first run-out of a quiet thread was counted with the calls nothing read: {s:?}"
    );
    // A CPU reading can come up a microsecond short or exclude a host hold.
    // Check the failure-count floor on quiet runs instead of each attribution.
    if no_hold("a lone spinner", on_the_cpu, &[&spinner]) {
        assert!(
            s.fuel_exhausted >= 5,
            "on the armed thread the run-outs were the plugin's own: {s:?}"
        );
        assert!(
            decisions < 64,
            "the failure rule opened it before the ring's first read: {decisions} decisions, {s:?}"
        );
    }
}

/// A picker's clamped run-out still drops its instance, with no breaker charge.
#[test]
fn an_exhaustion_under_another_plugins_clamp_is_the_decisions_budget_spent() {
    tried(an_exhaustion_under_another_plugins_clamp_is_the_decisions_budget_spent_in_a_try);
}

fn an_exhaustion_under_another_plugins_clamp_is_the_decisions_budget_spent_in_a_try(
    made: u32,
) -> bool {
    const CASE: &str = "an exhaustion under another plugin's clamp";
    let runtime = runtime();
    let scorer = load_slow(
        &runtime,
        "heavy-scorer",
        guest::record_guest(),
        mode::BURN_IN_STAGES,
    );
    // The rebuild warning is matched by name, so the name must be unique.
    let mut picker_spec = spec(
        "picker-under-a-clamp",
        guest::record_guest(),
        mode::BURN_IN_STAGES,
    );
    picker_spec.fuel_per_micro = SLOW_CALIBRATION;
    picker_spec.budget_micros = SLOW_FRAME_MICROS;
    let fuel_per_micro = picker_spec.fuel_per_micro;
    let picker = loaded(&runtime, picker_spec);
    let before = scorer.stats().fuel_used;
    let mut request_facts = facts(1);
    request_facts.budget_micros = 1_000_000;
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 4;
    pool_facts.generation = 1;
    plugin_engine(&scorer).decide(
        &request_facts,
        &pool_facts,
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let burn = (scorer.stats().fuel_used - before) / 3;
    let mut profile = Profile::of("two".into(), Box::new(WasmPicker::new(picker.bind(), None)));
    profile.filters = vec![];
    profile.scorers = vec![WeightedScorer::of(
        Box::new(WasmScorer::new(scorer.bind(), None)),
        1.0,
    )];
    let engine = single_engine(profile);
    let gauged = scorer.stats().answered;
    // One and a half burns plus constructor slack leave the picker short.
    let budget_micros = u32::try_from((burn * 3 / 2).div_ceil(fuel_per_micro) + 20).expect("fits");
    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
    let mut request_facts = facts(1);
    request_facts.budget_micros = budget_micros;
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 4;
    pool_facts.generation = 1;
    let decision = engine.decide(
        &request_facts,
        &pool_facts,
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let held = off_cpu_since(wall, cpu);
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallback picker decides"
    );
    let (s, p) = (scorer.stats(), picker.stats());
    let stood = (s.fuel_exhausted, s.traps, s.answered - gauged) == (0, 0, 2)
        && (p.fuel_exhausted, p.traps, p.budget_spent) == (0, 0, 1)
        && (p.unread, p.stalls) == (0, 0)
        && (p.instantiations, p.lazy_instantiations) == (2, 1)
        && p.breaker_opens == 0;
    if held_counts_are_made_again(CASE, stood, held, made) {
        return false;
    }
    // A rebuild the host ended at its wall-clock `init` deadline leaves one lazy instantiation
    // short, whatever the thread's CPU clock read: `the_close_rebuilt` makes that try again.
    if !the_close_rebuilt(CASE, &picker, held, made) {
        return false;
    }
    assert_eq!(
        (s.fuel_exhausted, s.traps, s.answered - gauged),
        (0, 0, 2),
        "the scorer's constructor and score answered: {s:?}"
    );
    assert_eq!(
        (p.fuel_exhausted, p.traps, p.budget_spent),
        (0, 0, 1),
        "the picker ran out under the scorer's clamp: {p:?}"
    );
    assert_eq!(
        (p.unread, p.stalls),
        (0, 0),
        "by its fuel and by its time the run-out is the budget's: no reading was owed: {p:?}"
    );
    assert_eq!(
        (p.instantiations, p.lazy_instantiations),
        (2, 1),
        "the picker's interrupted instance went and the close rebuilt it: {p:?}"
    );
    assert_eq!(p.breaker_opens, 0);
    true
}

/// A burn and a half would let both constructors through if each open reseeded the budget.
#[test]
fn the_first_open_seeds_the_budget_and_later_opens_draw_on_it() {
    tried(the_first_open_seeds_the_budget_and_later_opens_draw_on_it_in_a_try);
}

fn the_first_open_seeds_the_budget_and_later_opens_draw_on_it_in_a_try(made: u32) -> bool {
    const CASE: &str = "the first open's seed";
    let runtime = runtime();
    let mut spec = spec(
        "ctor-burner",
        guest::record_guest(),
        mode::BURN_IN_CONSTRUCTOR,
    );
    spec.budget_micros = u32::MAX;
    spec.fuel_per_micro = SLOW_CALIBRATION;
    let fuel_per_micro = spec.fuel_per_micro;
    let plugin = loaded(&runtime, spec);
    let before = plugin.stats().fuel_used;
    let mut request_facts = facts(1);
    request_facts.budget_micros = 1_000_000;
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 4;
    pool_facts.generation = 1;
    plugin_engine(&plugin).decide(
        &request_facts,
        &pool_facts,
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let one = plugin.stats().fuel_used - before;
    let budget_micros = u32::try_from((one * 3 / 2).div_ceil(fuel_per_micro)).expect("fits");
    let shared = plugin_profile(&plugin, None, None, None);
    let pair = pair_engine(vec![shared], 0);
    let mut prefills = pool(3);
    let mut decodes = pool(4);
    for c in prefills.iter_mut().chain(decodes.iter_mut()) {
        c.pair_class = 7;
    }
    for (i, c) in decodes.iter_mut().enumerate() {
        c.id = WorkerId(200 + i as u64);
    }
    let before = plugin.stats();
    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
    let mut request_facts = facts(1);
    request_facts.budget_micros = budget_micros;
    let mut pool_facts = PoolFacts::default();
    pool_facts.pool_size = 7;
    pool_facts.generation = 1;
    let mut pools = PairPools::default();
    pools.prefills = &prefills;
    pools.decodes = &decodes;
    let decision = pair.decide_pair(
        &request_facts,
        &pool_facts,
        pools,
        &Constraints::default(),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallbacks decide"
    );
    let held = off_cpu_since(wall, cpu);
    let stats = plugin.stats();
    assert_eq!(
        (
            stats.fuel_exhausted - before.fuel_exhausted,
            stats.answered - before.answered
        ),
        (1, 1),
        "the first constructor answered and the second ran out on what it left: {stats:?}"
    );
    the_close_rebuilt(CASE, &plugin, held, made)
}

/// Hosts must give their runtimes the same `OpenDecisions` to share a request's remainder.
#[test]
fn runtimes_built_over_the_same_open_decisions_draw_one_remainder_and_apart_draw_two() {
    let under = |shared: bool| {
        let open = OpenDecisions::new();
        let other = if shared {
            Arc::clone(&open)
        } else {
            OpenDecisions::new()
        };
        let first = Arc::new(Runtime::new(&open).expect("a runtime"));
        let second = Arc::new(Runtime::new(&other).expect("a runtime"));
        let scorer = load_slow(
            &first,
            "heavy-scorer",
            guest::record_guest(),
            mode::BURN_IN_STAGES,
        );
        let picker = load_slow(
            &second,
            "picker",
            guest::record_guest(),
            mode::BURN_IN_STAGES,
        );
        let before = scorer.stats().fuel_used;
        let mut request_facts = facts(1);
        request_facts.budget_micros = 1_000_000;
        let mut pool_facts = PoolFacts::default();
        pool_facts.pool_size = 4;
        pool_facts.generation = 1;
        plugin_engine(&scorer).decide(
            &request_facts,
            &pool_facts,
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let burn = (scorer.stats().fuel_used - before) / 3;
        let mut profile = Profile::of("two".into(), Box::new(WasmPicker::new(picker.bind(), None)));
        profile.filters = vec![];
        profile.scorers = vec![WeightedScorer::of(
            Box::new(WasmScorer::new(scorer.bind(), None)),
            1.0,
        )];
        let engine = single_engine(profile);
        let gauged = scorer.stats().answered;
        // One and a half burns plus constructor slack: the scorer's burn fits, and the picker's
        // fits only in a remainder the scorer did not draw.
        let budget_micros =
            u32::try_from((burn * 3 / 2).div_ceil(SLOW_CALIBRATION) + 20).expect("fits");
        let mut request_facts = facts(1);
        request_facts.budget_micros = budget_micros;
        let mut pool_facts = PoolFacts::default();
        pool_facts.pool_size = 4;
        pool_facts.generation = 1;
        let decision = engine.decide(
            &request_facts,
            &pool_facts,
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the picker or its fallback decides"
        );
        let s = scorer.stats();
        assert_eq!(
            (s.fuel_exhausted, s.traps, s.answered - gauged),
            (0, 0, 2),
            "the scorer's constructor and score answered: {s:?}"
        );
        picker.stats()
    };
    let p = under(true);
    assert_eq!(
        (p.answered, p.budget_spent, p.fuel_exhausted, p.traps),
        (1, 1, 0, 0),
        "built over the same: the picker's constructor answered and its pick ran out under what the scorer left: {p:?}"
    );
    let p = under(false);
    assert_eq!(
        (p.answered, p.budget_spent, p.fuel_exhausted, p.traps),
        (2, 0, 0, 0),
        "built apart: the picker drew a remainder of its own: {p:?}"
    );
}

/// The honest plugin's constructor spends first in either scope order, so each spinner run-out is
/// the budget's and charges no failure; its samples (the ring outlives rebuilds) open the breaker.
#[test]
fn a_spinner_behind_an_honest_scorer_opens_its_breaker_at_the_window_in_either_order() {
    for spinner_first in [false, true] {
        let runtime = runtime();
        let honest = load(
            &runtime,
            "honest",
            guest::record_guest(),
            mode::LEAST_IN_FLIGHT,
        );
        let spinner = load(
            &runtime,
            "spinner",
            guest::record_guest(),
            mode::SPIN_IN_SCORE,
        );
        let scorer = |plugin: &Arc<Plugin>| {
            WeightedScorer::of(Box::new(WasmScorer::new(plugin.bind(), None)), 1.0)
        };
        let scorers = if spinner_first {
            vec![scorer(&spinner), scorer(&honest)]
        } else {
            vec![scorer(&honest), scorer(&spinner)]
        };
        let mut profile = Profile::of("shared".into(), Box::new(Best));
        profile.filters = vec![];
        profile.scorers = scorers;
        let engine = single_engine(profile);
        let decide = |seed: u64| {
            engine.decide(
                &timed(seed),
                &four(),
                &pool(4),
                &Constraints::default(),
                &mut Scratch::new(),
            )
        };
        let (decisions, on_the_cpu) = decide_until_open(&spinner, decide);
        let s = spinner.stats();
        assert_eq!(
            (s.traps, s.breaker_opens),
            (0, 1),
            "spinner first {spinner_first}: the spinner's breaker opened once, on no trap: {s:?}"
        );
        let quiet = no_hold(
            "a spinner behind an honest scorer",
            on_the_cpu,
            &[&spinner, &honest],
        );
        // A hold can spend the budget before the spinner's constructor, leaving no sample.
        if quiet {
            assert_eq!(
                s.answered, 64,
                "spinner first {spinner_first}: the window opened at the spinner's 64th sample, one a decision that reached its constructor: {s:?}"
            );
            assert_eq!(
                decisions, 64,
                "spinner first {spinner_first}: no hold moved the run, so every decision reached the spinner"
            );
            assert_eq!(
                s.fuel_exhausted, 0,
                "spinner first {spinner_first}: the window opened the spinner's breaker, no charge: {s:?}"
            );
            assert!(
                s.budget_spent >= 64,
                "spinner first {spinner_first}: every decision was the budget spent: {s:?}"
            );
        }
        the_neighbour_stays("a spinner behind an honest scorer", quiet, &honest);
        decide(decisions + 1);
        assert!(
            spinner.stats().bypassed >= 1,
            "spinner first {spinner_first}: open, the spinner is bypassed"
        );
    }
}

/// The spinner gets more than any neighbour, but shared spend alone assigns no culprit.
#[test]
fn three_honest_quarters_and_a_spinner_charge_nobody() {
    tried(three_honest_quarters_and_a_spinner_charge_nobody_in_a_try);
}

fn three_honest_quarters_and_a_spinner_charge_nobody_in_a_try(made: u32) -> bool {
    const CASE: &str = "three honest quarters and a spinner";
    let runtime = runtime();
    let burners: Vec<Arc<Plugin>> = (0..3)
        .map(|i| {
            load_slow(
                &runtime,
                &format!("quarter-{i}"),
                guest::record_guest(),
                mode::BURN_IN_STAGES,
            )
        })
        .collect();
    let mut spinner_spec = spec("spinner", guest::record_guest(), mode::SPIN_IN_SCORE);
    spinner_spec.fuel_per_micro = SLOW_CALIBRATION;
    spinner_spec.budget_micros = SLOW_FRAME_MICROS;
    let fuel_per_micro = spinner_spec.fuel_per_micro;
    let spinner = loaded(&runtime, spinner_spec);
    let before = burners[0].stats().fuel_used;
    let mut request_facts = facts(1);
    request_facts.budget_micros = 1_000_000;
    plugin_engine(&burners[0]).decide(
        &request_facts,
        &four(),
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let burn = (burners[0].stats().fuel_used - before) / 3;
    let scorer = |plugin: &Arc<Plugin>| {
        WeightedScorer::of(Box::new(WasmScorer::new(plugin.bind(), None)), 1.0)
    };
    let mut profile = Profile::of("quarters".into(), Box::new(Best));
    profile.filters = vec![];
    profile.scorers = vec![
        scorer(&burners[0]),
        scorer(&burners[1]),
        scorer(&burners[2]),
        scorer(&spinner),
    ];
    let engine = single_engine(profile);
    // After three honest burns the spinner gets one and a half, a third of the budget: below the
    // half that reads slow. The extra 40 microseconds cover constructors.
    let budget_micros = u32::try_from((burn * 9 / 2).div_ceil(fuel_per_micro) + 40).expect("fits");
    let mut worst = std::time::Duration::ZERO;
    for seed in 1..=65 {
        let (wall, cpu) = (std::time::Instant::now(), bound_clock());
        let mut record = facts(seed);
        record.budget_micros = budget_micros;
        let decision = engine.decide(
            &record,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        worst = worst.max(off_cpu_since(wall, cpu));
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the fallbacks decide"
        );
    }
    let s = spinner.stats();
    let stood = (
        s.fuel_exhausted,
        s.traps,
        s.breaker_opens,
        s.bypassed,
        s.budget_spent,
    ) == (0, 0, 0, 0, 65)
        && burners.iter().all(|burner| {
            let b = burner.stats();
            (b.fuel_exhausted, b.budget_spent, b.breaker_opens) == (0, 0, 0)
        });
    if held_counts_are_made_again(CASE, stood, worst, made) {
        return false;
    }
    assert_eq!(
        (s.fuel_exhausted, s.traps, s.breaker_opens, s.bypassed),
        (0, 0, 0, 0),
        "the spinner is charged nothing and stays: {s:?}"
    );
    assert_eq!(
        s.budget_spent, 65,
        "every decision was the budget spent: {s:?}"
    );
    for burner in &burners {
        let b = burner.stats();
        assert_eq!(
            (b.fuel_exhausted, b.budget_spent, b.breaker_opens),
            (0, 0, 0),
            "an honest quarter is untouched: {b:?}"
        );
    }
    true
}

/// A clamped cold `init` consumes the remainder. The breaker judges `init` under its own frame.
#[test]
fn an_init_the_remainder_clamps_is_the_decisions_budget_spent_and_the_close_rebuilds() {
    tried(
        an_init_the_remainder_clamps_is_the_decisions_budget_spent_and_the_close_rebuilds_in_a_try,
    );
}

fn an_init_the_remainder_clamps_is_the_decisions_budget_spent_and_the_close_rebuilds_in_a_try(
    made: u32,
) -> bool {
    const CASE: &str = "an init the remainder clamps";
    said();
    let runtime = runtime();
    let heavy = load(
        &runtime,
        "heavy-init",
        guest::record_guest(),
        mode::BURN_IN_INIT,
    );
    let neighbour = load(
        &runtime,
        "after-the-init",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let bound = heavy.bind();
    let filters: Vec<Box<dyn smg_grand_central::engine::Filter>> =
        vec![Box::new(WasmFilter::new(bound.clone(), None))];
    let scorers = vec![
        WeightedScorer::of(Box::new(WasmScorer::new(bound.clone(), None)), 1.0),
        WeightedScorer::of(Box::new(WasmScorer::new(neighbour.bind(), None)), 1.0),
    ];
    let mut profile = Profile::of(
        "clamped-init".into(),
        Box::new(WasmPicker::new(bound, None)),
    );
    profile.filters = filters;
    profile.scorers = scorers;
    let engine = single_engine(profile);
    for seed in 1..=5 {
        heavy.forget_instance();
        let (wall, cpu) = (std::time::Instant::now(), bound_clock());
        let mut request_facts = facts(seed);
        request_facts.budget_micros = 200;
        let decision = engine.decide(
            &request_facts,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        let held = off_cpu_since(wall, cpu);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the fallbacks decide"
        );
        if !the_close_rebuilt(CASE, &heavy, held, made) {
            return false;
        }
    }
    let s = heavy.stats();
    assert_eq!(
        (s.budget_spent, s.breaker_opens, s.fuel_exhausted, s.traps),
        (5, 0, 0, 0),
        "a clamped init is the decision's budget spent, never a failure: {s:?}"
    );
    assert_eq!(
        s.lazy_instantiations, 5,
        "one rebuild per decision, at its close: {s:?}"
    );
    let n = neighbour.stats();
    assert_eq!(
        (n.budget_spent, n.answered, n.breaker_opens),
        (5, 0, 0),
        "the clamp drew the whole remainder: the neighbour's open finds it spent: {n:?}"
    );
    true
}

/// A shadow is asked only of a request with the 1 ms floor plus a frame per plugin stage left,
/// also when one plugin holds all three stages.
#[test]
fn a_shadows_cold_slot_runs_its_init_under_the_budget_the_shadow_was_handed() {
    tried(a_shadows_cold_slot_runs_its_init_under_the_budget_the_shadow_was_handed_in_a_try);
}

fn a_shadows_cold_slot_runs_its_init_under_the_budget_the_shadow_was_handed_in_a_try(
    made: u32,
) -> bool {
    const CASE: &str = "a shadow's cold slot";
    const FLOOR: u32 = 1_000;
    const FRAME: u32 = 200;
    said();
    let runtime = runtime();
    let mut heavy = spec(
        "shadowed-heavy-init",
        guest::record_guest(),
        mode::BURN_IN_INIT,
    );
    heavy.budget_micros = FRAME;
    let heavy = loaded(&runtime, heavy);
    let live = || Profile::of("live".into(), Box::new(Best));
    let picker = Box::new(WasmPicker::new(heavy.bind(), None));
    let engine = &shadowed_engine(live(), Profile::of("shadow".into(), picker));
    let staged = &shadowed_engine(live(), plugin_profile(&heavy, None, None, None));
    let shadow_under = |engine: &Engine, budget_micros: u32, seed: u64| {
        let mut request = facts(seed);
        request.budget_micros = budget_micros;
        let (rows, cx) = (pool(4), Constraints::default());
        let mut scratch = Scratch::new();
        let live = engine.decide_keeping(&request, &four(), &rows, &cx, &mut scratch);
        assert!(
            matches!(live, Decision::Pick(_)),
            "the live profile decides"
        );
        let shadow = engine.shadow(&request, &four(), &rows, &cx, &mut scratch);
        shadow.expect("the binding names a shadow")
    };
    let counts = |plugin: &Plugin| {
        let s = plugin.stats();
        (s.budget_spent, s.lazy_instantiations, s.answered)
    };

    heavy.forget_instance();
    let before = counts(&heavy);
    for (engine, short) in [(engine, FLOOR + FRAME - 1), (staged, FLOOR + 3 * FRAME - 1)] {
        let declined = shadow_under(engine, short, 1);
        assert!(
            matches!(&declined, Decision::Shed(shed) if shed.emptied_by == "shadow-frames"),
            "{CASE}: a budget short of the frames is declined: {declined:?}"
        );
        assert_eq!(counts(&heavy), before, "the plugin is not asked");
        assert!(!heavy.is_warm(), "no open, no rebuild");
    }

    // At floor plus one frame the shadow is asked: the cold `init` is clamped by the frame left
    // after the floor, and the close, which the request waits for, leaves the slot cold.
    let stood = heavy.stats().instantiations;
    for seed in 1..=5 {
        heavy.forget_instance();
        let decision = shadow_under(engine, FLOOR + FRAME, seed);
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the fallbacks decide"
        );
        assert!(
            !heavy.is_warm(),
            "{CASE}: short of the init frame a shadow's close makes no instance again"
        );
    }
    let s = heavy.stats();
    assert_eq!(
        (s.budget_spent, s.breaker_opens, s.fuel_exhausted, s.traps),
        (5, 0, 0, 0),
        "a clamped init is the decision's budget spent, never a failure: {s:?}"
    );
    assert_eq!(
        (s.instantiations - stood, s.lazy_instantiations),
        (5, 0),
        "one init a shadow, the clamped one, and none at its close: {s:?}"
    );

    // Behind the shadows the thread is a live decision's again: with the same spent budget, its
    // close rebuilds under the full init frame.
    let picker = Box::new(WasmPicker::new(heavy.bind(), None));
    let alone = single_engine(Profile::of("live-heavy".into(), picker));
    let mut request = facts(6);
    request.budget_micros = FRAME;
    let (rows, cx) = (pool(4), Constraints::default());
    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
    let decision = alone.decide(&request, &four(), &rows, &cx, &mut Scratch::new());
    let held = off_cpu_since(wall, cpu);
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the fallback decides"
    );
    if !the_close_rebuilt(CASE, &heavy, held, made) {
        return false;
    }
    let s = heavy.stats();
    assert_eq!(
        (s.budget_spent, s.lazy_instantiations),
        (6, 1),
        "a live decision's close makes the instance again: {s:?}"
    );
    true
}

/// The request waits for a shadow's close, so that close rebuilds a dropped instance only where
/// a whole init frame is left; a live close rebuilds whatever is left.
#[test]
fn a_shadows_close_makes_a_dropped_instance_again_only_where_the_init_frame_is_left() {
    tried(a_shadows_close_makes_a_dropped_instance_again_in_a_try);
}

fn a_shadows_close_makes_a_dropped_instance_again_in_a_try(made: u32) -> bool {
    const CASE: &str = "a shadow's dropped instance";
    said();
    let half = u32::try_from(INIT_FRAME.as_micros() / 2).expect("a frame in microseconds");
    let runtime = runtime();
    let traps = spec("shadowed-trap", guest::record_guest(), mode::TRAP_IN_FILTER);
    let traps = loaded(&runtime, traps);
    let live = Profile::of("live".into(), Box::new(Best));
    let engine = shadowed_engine(live, plugin_profile(&traps, None, None, None));
    let shadow_under = |budget_micros: u32, seed: u64| {
        let mut request = facts(seed);
        request.budget_micros = budget_micros;
        let (rows, cx) = (pool(4), Constraints::default());
        let mut scratch = Scratch::new();
        let _ = engine.decide_keeping(&request, &four(), &rows, &cx, &mut scratch);
        let shadow = engine.shadow(&request, &four(), &rows, &cx, &mut scratch);
        shadow.expect("the binding names a shadow");
    };
    let counts = |plugin: &Plugin| {
        let s = plugin.stats();
        (s.traps, s.instantiations, s.lazy_instantiations)
    };

    let before = counts(&traps);
    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
    shadow_under(UNTIMED_BUDGET_MICROS, 1);
    if !the_close_rebuilt(CASE, &traps, off_cpu_since(wall, cpu), made) {
        return false;
    }
    let wide = counts(&traps);
    assert_eq!(
        (wide.0 - before.0, wide.1 - before.1, wide.2 - before.2),
        (1, 1, 1),
        "the filter trapped, and the close made one instance"
    );

    shadow_under(half, 2);
    let short = counts(&traps);
    assert!(
        !traps.is_warm(),
        "{CASE}: short of the init frame the close leaves the slot cold"
    );
    assert_eq!(
        (short.0 - wide.0, short.1 - wide.1, short.2 - wide.2),
        (1, 0, 0),
        "the filter trapped, and no instance was made"
    );

    // A live decision behind them, under the same half frame: the shadows left no mark.
    let mut request = facts(3);
    request.budget_micros = half;
    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
    let _ = decide_with(&plugin_engine(&traps), &pool(4), &request);
    the_close_rebuilt(CASE, &traps, off_cpu_since(wall, cpu), made)
}

/// With the plugin's frame below the budget, a charge is per call: the last call's run-out under
/// the neighbours' spend is the budget's, and the plugin's share, under half, is no slow sample.
#[test]
fn an_honest_multi_stage_plugin_clamped_under_its_own_frame_is_not_charged() {
    tried(an_honest_multi_stage_plugin_clamped_under_its_own_frame_is_not_charged_in_a_try);
}

fn an_honest_multi_stage_plugin_clamped_under_its_own_frame_is_not_charged_in_a_try(
    made: u32,
) -> bool {
    const CASE: &str = "an honest multi-stage plugin clamped under its own frame";
    let runtime = runtime();
    let mut gauge = spec("gauge", guest::record_guest(), mode::BURN_IN_STAGES);
    gauge.fuel_per_micro = SLOW_CALIBRATION;
    gauge.budget_micros = SLOW_FRAME_MICROS;
    let fuel_per_micro = gauge.fuel_per_micro;
    let gauge = loaded(&runtime, gauge);
    let before = gauge.stats().fuel_used;
    let mut request_facts = facts(1);
    request_facts.budget_micros = 1_000_000;
    plugin_engine(&gauge).decide(
        &request_facts,
        &four(),
        &pool(4),
        &Constraints::default(),
        &mut Scratch::new(),
    );
    let burn_micros =
        u32::try_from(((gauge.stats().fuel_used - before) / 3).div_ceil(fuel_per_micro))
            .expect("fits");
    // Each full stage burn fits this frame.
    let mut three_stage = spec("three-stage", guest::record_guest(), mode::BURN_IN_STAGES);
    three_stage.budget_micros = burn_micros * 5 / 3;
    three_stage.fuel_per_micro = SLOW_CALIBRATION;
    let three_stage = loaded(&runtime, three_stage);
    let neighbours: Vec<Arc<Plugin>> = ["neighbour-a", "neighbour-b", "neighbour-c"]
        .into_iter()
        .map(|name| {
            let mut neighbour = spec(name, guest::record_guest(), mode::BURN_IN_STAGES);
            neighbour.fuel_per_micro = SLOW_CALIBRATION;
            neighbour.budget_micros = SLOW_FRAME_MICROS;
            loaded(&runtime, neighbour)
        })
        .collect();
    let bound = three_stage.bind();
    let filters: Vec<Box<dyn smg_grand_central::engine::Filter>> =
        vec![Box::new(WasmFilter::new(bound.clone(), None))];
    let scorers = std::iter::once(WeightedScorer::of(
        Box::new(WasmScorer::new(bound.clone(), None)),
        1.0,
    ))
    .chain(neighbours.iter().map(|neighbour| {
        WeightedScorer::of(Box::new(WasmScorer::new(neighbour.bind(), None)), 1.0)
    }))
    .collect();
    let mut profile = Profile::of("clamped".into(), Box::new(WasmPicker::new(bound, None)));
    profile.filters = filters;
    profile.scorers = scorers;
    let engine = single_engine(profile);
    // The earlier calls leave the pick half a burn, so the plugin's total spend stays below half
    // the budget. A burn is about 118 ms of fuel-time but 0.1 ms on the wall, so one call held
    // about 60 ms off the core can spend that half burn. A tenth covers constructors and lazy init.
    let budget_micros = burn_micros * 11 / 2 + burn_micros / 10;
    let mut worst = std::time::Duration::ZERO;
    for seed in 1..=65 {
        let (wall, cpu) = (std::time::Instant::now(), bound_clock());
        let mut record = facts(seed);
        record.budget_micros = budget_micros;
        let decision = engine.decide(
            &record,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        );
        worst = worst.max(off_cpu_since(wall, cpu));
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the fallback picker decides"
        );
    }
    let a = three_stage.stats();
    let stood = (a.fuel_exhausted, a.traps, a.breaker_opens, a.budget_spent) == (0, 0, 0, 65)
        && neighbours.iter().all(|neighbour| {
            let n = neighbour.stats();
            (n.fuel_exhausted, n.budget_spent, n.breaker_opens) == (0, 0, 0)
        });
    if held_counts_are_made_again(CASE, stood, worst, made) {
        return false;
    }
    assert_eq!(
        (a.fuel_exhausted, a.traps, a.breaker_opens, a.budget_spent),
        (0, 0, 0, 65),
        "the clamped last call is the budget spent, never a charge: {a:?}"
    );
    for neighbour in &neighbours {
        let n = neighbour.stats();
        assert_eq!(
            (n.fuel_exhausted, n.budget_spent, n.breaker_opens),
            (0, 0, 0),
            "a neighbour is untouched: {n:?}"
        );
    }
    true
}
