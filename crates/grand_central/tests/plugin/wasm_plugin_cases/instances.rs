//! The host ends a lazy `init` or a warm-up at its frame's deadline on the wall clock, so a try
//! that deadline may have ended is made again.

use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc, Arc,
};

use smg_grand_central::{
    engine::{
        Candidate, Constraints, Decision, DecisionSlot, Engine, Profile, Scratch, Target,
        WeightedScorer, WorkerId,
    },
    plugins::{
        shared::{BreakerSpec, OpenDecisions},
        wasm::{Plugin, PluginSpec, Runtime, WasmScorer},
    },
    stages::{Best, Lifecycle},
    tracking::{Lease, Side},
};

use crate::{
    a_slow_try_an_instance_short_is_made_again, bound_clock, decide, facts, four, load, loaded,
    made_again, off_cpu_since, pair_decide, pair_engine, pick_ids, plugin_engine, plugin_profile,
    pool, profile_that, runtime, said, single_engine, spec,
    support::wasm_guest::{self as guest, mode},
    the_close_rebuilt, the_frame_ended_the_init, the_last_warm_up, tried, warm_ups_made_again,
    warmed, warnings, Inside, HELD_NAME, INIT_FRAME, LOADS, PANICS, TRIES, TRY_BEGAN, WARMED_AGAIN,
};

#[test]
fn a_decision_on_a_kept_instance_opens_one_resource_and_leaves_no_instance_behind() {
    let runtime = runtime();
    let plugin = load(&runtime, "p", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    let engine = plugin_engine(&plugin);
    let candidates = pool(4);
    for seed in 0..50 {
        decide(&engine, &candidates, seed);
    }
    let stats = plugin.stats();
    assert_eq!(
        stats.instantiations, 1,
        "one kept instance for fifty decisions"
    );
    assert_eq!(stats.answered, 200);
    assert!(plugin.is_warm());
}

fn panic_in_a_line_of(plugin: &str) {
    said();
    PANICS
        .lock()
        .expect("the panics")
        .push(format!("plugin=\"{plugin}\""));
}

#[test]
fn warm_creates_the_threads_instance_and_a_cold_thread_counts_its_first_decision() {
    tried(warm_creates_the_threads_instance_and_a_cold_thread_counts_its_first_decision_in_a_try);
}

fn warm_creates_the_threads_instance_and_a_cold_thread_counts_its_first_decision_in_a_try(
    made: u32,
) -> bool {
    const CASE: &str = "a warm-up and a cold thread's first decision";
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "warm",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    // Both threads live at once: the slot crate recycles the id of a thread
    // that exited, and a later thread would adopt its instance.
    let gate = Arc::new(std::sync::Barrier::new(3));
    let warmer = {
        let (plugin, gate) = (Arc::clone(&plugin), Arc::clone(&gate));
        std::thread::spawn(move || {
            let before = plugin.is_warm();
            // The verdict leaves through the gate: a warm that panicked
            // here would leave the other two waiting at it.
            let (warmed, again) = the_last_warm_up(&plugin);
            let after = plugin.is_warm();
            gate.wait();
            (warmed, before, after, again)
        })
    };
    let cold = {
        let (plugin, gate) = (Arc::clone(&plugin), Arc::clone(&gate));
        std::thread::spawn(move || {
            let cold = plugin.is_warm();
            gate.wait();
            cold
        })
    };
    gate.wait();
    let (warmed, before, after, again) = warmer.join().expect("joins");
    warm_ups_made_again(again);
    warmed.expect("warms");
    assert_eq!((before, after), (false, true));
    assert!(
        !cold.join().expect("joins"),
        "a thread that neither warmed nor decided holds nothing"
    );
    let engine = plugin_engine(&plugin);
    plugin.forget_instance();
    let stood = plugin.stats();
    let began = std::time::Instant::now();
    let decision = decide(&engine, &pool(4), 1);
    let took = began.elapsed();
    let stats = plugin.stats();
    let (begun, paid) = (
        stats.instantiations - stood.instantiations,
        stats.lazy_instantiations - stood.lazy_instantiations,
    );
    assert!(
        matches!(decision, Decision::Pick(_)),
        "the plugin or its fallback picks (try {made}): {decision:?}"
    );
    if (begun, paid) == (1, 0)
        && a_slow_try_an_instance_short_is_made_again(CASE, (begun, paid), took, made >= TRIES)
    {
        return false;
    }
    assert_eq!(
        (stats.instantiations, stats.lazy_instantiations),
        (3 + again, 1),
        "the load, the warm-up (and {again} made again) and the lazy one (try {made}, its decision {took:?} on the wall clock): {stats:?}"
    );
    true
}

#[test]
fn a_new_builds_first_decision_on_a_thread_is_not_the_old_builds_last() {
    const CASE: &str = "a new build's first decision on a thread";
    tried(|made| {
        let runtime = runtime();
        let plugin = load(
            &runtime,
            "four-trapper",
            guest::record_guest(),
            mode::TRAP_ON_FOUR_CANDIDATES,
        );
        let old = plugin_engine(&plugin);
        let new = plugin_engine(&plugin);
        let (failed, asked, took, held) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let (wall, cpu) = (std::time::Instant::now(), bound_clock());
                    decide(&old, &pool(4), 1);
                    let (took, held) = (wall.elapsed(), off_cpu_since(wall, cpu));
                    let failed = plugin.stats();
                    decide(&new, &pool(3), 2);
                    (failed, plugin.stats(), took, held)
                })
                .join()
                .expect("the deciding thread")
        });
        let made_both = (failed.traps, failed.lazy_instantiations);
        if made_both != (1, 2) && took >= INIT_FRAME && made < TRIES {
            made_again(
                CASE,
                &format!(
                    "the old build's decision took {took:?} on the wall clock, the frame of an init or more, its thread off the CPU {held:?} of it"
                ),
            );
            return false;
        }
        assert_eq!(
            made_both,
            (1, 2),
            "the old build's decision made its instance, trapped in the filter and was rebuilt (try {made}, {took:?} on the wall clock, the thread off the CPU {held:?}): {failed:?}"
        );
        assert_eq!(
            (asked.traps, asked.answered - failed.answered),
            (1, 4),
            "the new build's first decision asked the constructor and the three stages: {asked:?}"
        );
        true
    });
}

const PLACES: u32 = 64;

#[derive(Default)]
struct Longest(AtomicU64);

impl Longest {
    fn clocked<T>(&self, span: impl FnOnce() -> T) -> T {
        struct Kept<'a>(std::time::Instant, &'a Longest);
        impl Drop for Kept<'_> {
            fn drop(&mut self) {
                self.1.keep(self.0.elapsed());
            }
        }
        let _kept = Kept(std::time::Instant::now(), self);
        span()
    }

    fn keep(&self, took: std::time::Duration) {
        let micros = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        self.0.fetch_max(micros, Ordering::Relaxed);
    }

    fn read(&self) -> std::time::Duration {
        std::time::Duration::from_micros(self.0.load(Ordering::Relaxed))
    }
}

#[test]
fn the_longest_span_is_kept_also_where_a_span_unwinds() {
    let nap = std::time::Duration::from_millis(5);
    let ends = Longest::default();
    let began = std::time::Instant::now();
    ends.clocked(|| std::thread::sleep(nap));
    let (kept, around) = (ends.read(), began.elapsed());
    assert!(
        nap <= kept && kept <= around,
        "a span that ends is kept at its time: {kept:?}, and {around:?} around it"
    );
    let unwinds = Longest::default();
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        unwinds.clocked(|| {
            std::thread::sleep(nap);
            std::panic::resume_unwind(Box::new("a span that unwinds"));
        })
    }));
    assert!(unwound.is_err(), "the span unwound");
    let kept = unwinds.read();
    assert!(kept >= nap, "a span that unwinds is kept: {kept:?}");
    let longest = Longest::default();
    let long = nap * 4;
    longest.keep(long);
    longest.keep(nap);
    assert_eq!(
        longest.read(),
        long,
        "the longer span stays behind a shorter"
    );
    longest.keep(long * 2);
    assert_eq!(longest.read(), long * 2, "a longer span takes its place");
    let clocked = Longest::default();
    clocked.clocked(|| std::thread::sleep(nap));
    let stayed = (0..LOADS).any(|_| {
        let kept = clocked.read();
        let began = std::time::Instant::now();
        clocked.clocked(|| ());
        began.elapsed() < kept && clocked.read() == kept
    });
    assert!(stayed, "a clocked span stays behind a shorter clocked one");
}

/// `thread_local` gives a new thread the lowest free id; an exited thread's id is freed at its
/// join, behind that crate's destructors. A pair that shared no place is made again, [`PLACES`]
/// pairs at most.
struct LeftLent {
    plugin: Arc<Plugin>,
    engine: Engine,
    candidates: Vec<Candidate>,
    place: thread_local::ThreadLocal<std::cell::Cell<bool>>,
    longest: Longest,
}

impl LeftLent {
    fn by_a_thread_that_exited(name: &str) -> Self {
        let row = spec(name, guest::record_guest(), mode::LOG_IN_DESTRUCTOR);
        Self::of(&runtime(), row)
    }

    fn of(runtime: &Arc<Runtime>, row: PluginSpec) -> Self {
        let name = row.name.clone();
        let plugin = loaded(runtime, row);
        let mut profile = Profile::of("one-stage".into(), Box::new(Best));
        profile.filters = vec![];
        profile.scorers = vec![WeightedScorer::of(
            Box::new(WasmScorer::new(plugin.bind(), None)),
            1.0,
        )];
        let engine = single_engine(profile);
        let left = Self {
            plugin,
            engine,
            candidates: pool(3),
            place: thread_local::ThreadLocal::new(),
            longest: Longest::default(),
        };
        left.place.get_or_default().set(false);
        panic_in_a_line_of(&name);
        let ended = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    left.place.get_or_default().set(true);
                    let _turn = DecisionSlot::new(1).enter();
                    left.longest
                        .clocked(|| decide(&left.engine, &left.candidates, 1))
                })
                .join()
        });
        assert!(ended.is_err(), "the first thread's close panicked");
        left
    }

    fn taken<T: Send>(&self, act: impl FnOnce(&Self) -> T + Send) -> (bool, T) {
        std::thread::scope(|scope| {
            scope
                .spawn(|| (self.place.get_or_default().get(), act(self)))
                .join()
                .expect("the second thread")
        })
    }

    fn heard_as_decider_1(&self) -> u64 {
        let before = self.plugin.stats().observed;
        let _turn = DecisionSlot::new(1).enter();
        let decision = self
            .longest
            .clocked(|| decide(&self.engine, &self.candidates, 1));
        assert!(matches!(decision, Decision::Pick(_)), "decider 1 decides");
        self.plugin.stats().observed - before
    }

    fn two_turns_then_two_members(&self) -> [u64; 2] {
        use smg_grand_central::tracking::Membership;
        let anew = self.heard_as_decider_1();
        self.engine.on_membership(&Membership::Added(WorkerId(102)));
        let listed = self.heard_as_decider_1();
        self.engine.on_membership(&Membership::Added(WorkerId(103)));
        self.engine.on_membership(&Membership::Added(WorkerId(104)));
        [anew, listed]
    }

    fn begun_and_made(&self) -> ((u64, u64), std::time::Duration) {
        let stats = self.plugin.stats();
        (
            (
                stats.instantiations.saturating_sub(1),
                stats.lazy_instantiations,
            ),
            self.longest.read(),
        )
    }
}

#[test]
fn a_thread_under_no_name_gives_back_the_state_its_place_was_left_with() {
    let pair = || {
        LeftLent::by_a_thread_that_exited("left-lent").taken(|left| {
            let own = left.plugin.is_warm();
            let _turn = DecisionSlot::new(1).enter();
            (own, left.plugin.is_warm())
        })
    };
    let shared = (0..PLACES).map(|_| pair()).find(|(shared, _)| *shared);
    assert_eq!(
        shared,
        Some((true, (false, true))),
        "a second thread stood in the first's place: under no name it held no instance there, and decider 1's state was at its rest behind it"
    );
}

#[test]
fn a_state_given_back_late_does_not_replace_the_one_at_rest() {
    let pair = || {
        let left = LeftLent::by_a_thread_that_exited("came-late");
        let anew = left.heard_as_decider_1();
        left.engine
            .on_membership(&smg_grand_central::tracking::Membership::Added(WorkerId(
                102,
            )));
        let behind = left.heard_as_decider_1();
        let (shared, own) = left.taken(|left| left.plugin.is_warm());
        (
            shared,
            own,
            [anew, behind, left.heard_as_decider_1()],
            left.plugin.stats().instantiations,
        )
    };
    let shared = (0..PLACES).map(|_| pair()).find(|(shared, ..)| *shared);
    assert_eq!(
        shared,
        Some((true, false, [0, 1, 0], 2)),
        "decider 1's later instance heard the list once and nothing behind the late give-back: it rests"
    );
}

#[test]
fn a_turn_under_the_same_name_in_a_place_left_lent_runs_on_the_state_at_rest() {
    const CASE: &str = "a turn under the same name in a place left lent";
    tried(|made| {
        let pair = || {
            let left = LeftLent::by_a_thread_that_exited("same-name");
            let before = left.two_turns_then_two_members();
            let (shared, turn) =
                left.taken(|left| (left.heard_as_decider_1(), left.plugin.is_warm()));
            (
                shared,
                before,
                turn,
                left.heard_as_decider_1(),
                left.plugin.stats().instantiations,
                left.begun_and_made(),
            )
        };
        let shared = (0..PLACES).map(|_| pair()).find(|(shared, ..)| *shared);
        let (counts, longest) =
            shared.map_or(((0, 0), std::time::Duration::ZERO), |(.., witness)| witness);
        let read = shared.map(|(shared, before, turn, after, instantiations, _)| {
            (shared, before, turn, after, instantiations)
        });
        let made_ones = Some((true, [0, 1], (2, false), 0, 2));
        if a_slow_try_an_instance_short_is_made_again(CASE, counts, longest, made >= TRIES) {
            return false;
        }
        assert_eq!(
            read, made_ones,
            "the second thread's turn as decider 1 heard the two changes on the state at rest, kept no instance of the stale hold, and left that state at rest (try {made}, the pair's longest decision {longest:?} on the wall clock)"
        );
        true
    });
}

#[test]
fn a_hold_is_checked_by_the_open_that_reaches_the_bring_behind_an_open_breaker() {
    use smg_grand_central::tracking::Membership;
    const CASE: &str = "a hold checked by the open that reaches the bring";
    const START: u64 = 1_000_000;
    const COOL_DOWN: u64 = 1_000_000;
    static CLOCK: AtomicU64 = AtomicU64::new(START);
    let pair = |last: bool| {
        CLOCK.store(START, Ordering::Relaxed);
        let runtime = Arc::new(
            Runtime::with_clock(&OpenDecisions::new(), || CLOCK.load(Ordering::Relaxed))
                .expect("a runtime"),
        );
        let mode = mode::TRAP_ON_FIVE_AND_LOG_IN_DESTRUCTOR;
        let mut row = spec("corner", guest::record_guest(), mode);
        row.breaker = BreakerSpec::default();
        row.breaker.failures = 1;
        row.breaker.window_micros = 60_000_000;
        row.breaker.cooldown_micros = COOL_DOWN;
        let left = LeftLent::of(&runtime, row);
        let before = left.plugin.stats();
        let began = std::time::Instant::now();
        let anew = left.heard_as_decider_1();
        let took = began.elapsed();
        let turned = left.plugin.stats();
        let counts = (
            turned.instantiations - before.instantiations,
            turned.lazy_instantiations - before.lazy_instantiations,
        );
        if a_slow_try_an_instance_short_is_made_again(CASE, counts, took, last) {
            return None;
        }
        let five: Vec<WorkerId> = (100..105).map(WorkerId).collect();
        left.engine.on_membership(&Membership::Snapshot(&five));
        let warm_up = left.plugin.warm();
        if !last && the_frame_ended_the_init(&warm_up) {
            made_again(
                CASE,
                "the host ended the warm-up's init at the frame's deadline",
            );
            return None;
        }
        warm_up.expect("the warm-up's own work is done");
        let warmed = left.plugin.stats();
        for id in [104, 103, 102, 101] {
            left.engine
                .on_membership(&Membership::Removed(WorkerId(id)));
        }
        let plain = Arc::new(plugin_engine(&left.plugin));
        let ends = Inside::MovesTheClock(&CLOCK, START + COOL_DOWN);
        let prefill = profile_that(&left.plugin, &plain, ends);
        let decode = plugin_profile(&left.plugin, None, None, None);
        let engine = pair_engine(vec![prefill, decode], 1);
        let (shared, paired) = left.taken(|left| {
            let before = left.plugin.stats();
            let _turn = DecisionSlot::new(1).enter();
            let _ = pair_decide(&engine);
            let after = left.plugin.stats();
            (
                after.observed - before.observed,
                after.bypassed - before.bypassed,
            )
        });
        let next = left.heard_as_decider_1();
        Some((
            shared,
            anew,
            (warmed.traps, warmed.breaker_opens),
            paired,
            next,
        ))
    };
    let shared = (1..=PLACES)
        .filter_map(|nth| pair(nth == PLACES))
        .find(|(shared, ..)| *shared);
    assert_eq!(
        shared,
        Some((true, 0, (1, 1), (1, 1), 0)),
        "the decode side's open checked the hold: the state at rest heard the list and rests behind the pair"
    );
}

#[test]
fn an_event_told_under_the_same_name_in_a_place_left_lent_reaches_the_state_at_rest() {
    const CASE: &str = "an event told under the same name in a place left lent";
    tried(|made| {
        let pair = || {
            let left = LeftLent::by_a_thread_that_exited("same-name-told");
            let before = left.two_turns_then_two_members();
            let (shared, told) = left.taken(|left| {
                let before = left.plugin.stats().observed;
                let _turn = DecisionSlot::new(1).enter();
                left.engine
                    .on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
                left.plugin.stats().observed - before
            });
            (
                shared,
                before,
                [told, left.heard_as_decider_1()],
                left.plugin.stats().instantiations,
                left.begun_and_made(),
            )
        };
        let shared = (0..PLACES).map(|_| pair()).find(|(shared, ..)| *shared);
        let (counts, longest) =
            shared.map_or(((0, 0), std::time::Duration::ZERO), |(.., witness)| witness);
        let read = shared.map(|(shared, before, told, instantiations, _)| {
            (shared, before, told, instantiations)
        });
        if a_slow_try_an_instance_short_is_made_again(CASE, counts, longest, made >= TRIES) {
            return false;
        }
        assert_eq!(
            read,
            Some((true, [0, 1], [3, 0], 2)),
            "the second thread's event as decider 1 was heard behind the two changes on the state at rest, and that state rests behind it (try {made}, the pair's longest decision {longest:?} on the wall clock)"
        );
        true
    });
}

#[test]
fn a_named_warm_up_leaves_the_state_at_its_deciders_rest() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "warmed-as-one",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let (warmed, first_warmed) = mpsc::channel();
    let (read, second_read) = mpsc::channel::<()>();
    let warm_behind_it = std::thread::scope(|scope| {
        let plugin = &plugin;
        scope.spawn(move || {
            {
                let _turn = DecisionSlot::new(1).enter();
                plugin.warm().expect("decider 1 warms");
            }
            warmed.send(()).expect("the case waits for the warm-up");
            let _ = second_read.recv();
        });
        first_warmed.recv().expect("the first thread warmed");
        let warm = scope
            .spawn(move || {
                let _turn = DecisionSlot::new(1).enter();
                plugin.is_warm()
            })
            .join();
        drop(read);
        warm.expect("the second thread")
    });
    assert!(
        warm_behind_it,
        "decider 1 is warm on the second thread: the first left its state at the rest"
    );
    assert_eq!(
        plugin.stats().instantiations,
        1,
        "the warm-up took the load's own instance"
    );
}

#[test]
fn a_named_deciders_instance_is_its_names_on_whichever_thread_acts_as_it() {
    const CASE: &str = "a named decider's instance";
    tried(|made| {
        let runtime = runtime();
        let plugin = load(
            &runtime,
            "named",
            guest::record_guest(),
            mode::COUNT_DISPATCHES,
        );
        let engine = plugin_engine(&plugin);
        let candidates = pool(4);
        let acting = |number: u8, dispatch: bool| {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let _turn = DecisionSlot::new(number).enter();
                        if dispatch {
                            engine.on_dispatched(
                                &Lease::default(),
                                &Target::default(),
                                Side::Single,
                                3,
                            );
                        }
                        let began = std::time::Instant::now();
                        let decision = decide(&engine, &candidates, 1);
                        let took = began.elapsed();
                        assert!(
                            matches!(decision, Decision::Pick(_)),
                            "decider {number} picks, by the plugin or by its fallback"
                        );
                        (pick_ids(&decision).first().copied(), took)
                    })
                    .join()
                    .expect("the acting thread")
            })
        };
        let picked = |number: u8, dispatch: bool| acting(number, dispatch).0;
        assert_eq!(picked(0, false), Some(100), "nothing told yet");
        assert_eq!(
            picked(0, true),
            Some(101),
            "told on a second thread, to the instance the first decided on"
        );
        assert_eq!(
            picked(0, false),
            Some(101),
            "and a third thread decides on it"
        );
        let before = plugin.stats();
        let (other, took) = acting(1, false);
        let stats = plugin.stats();
        let (begun, paid) = (
            stats.instantiations - before.instantiations,
            stats.lazy_instantiations - before.lazy_instantiations,
        );
        if a_slow_try_an_instance_short_is_made_again(CASE, (begun, paid), took, made >= TRIES) {
            return false;
        }
        assert_eq!(
            other,
            Some(100),
            "another name's instance heard nothing (try {made}, its decision {took:?} on the wall clock)"
        );
        assert_eq!(
            (
                stats.instantiations,
                stats.lazy_instantiations,
                stats.observed,
                stats.events_dropped
            ),
            (2, 1, 1, 0),
            "two deciders, two instances, the apply's own among them: {stats:?}"
        );
        assert!(!plugin.is_warm(), "the loading thread kept none");
        true
    });
}

#[test]
fn a_threads_own_instance_stands_aside_while_it_acts_as_a_named_decider() {
    tried(a_threads_own_instance_stands_aside_while_it_acts_as_a_named_decider_in_a_try);
}

fn a_threads_own_instance_stands_aside_while_it_acts_as_a_named_decider_in_a_try(
    made: u32,
) -> bool {
    const CASE: &str = "a thread's own instance stands aside";
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "aside",
        guest::record_guest(),
        mode::COUNT_DISPATCHES,
    );
    let engine = plugin_engine(&plugin);
    let pick = || pick_ids(&decide(&engine, &pool(4), 1)).first().copied();
    let dispatch = || engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    dispatch();
    assert_eq!(pick(), Some(101), "the thread's own instance heard it");
    {
        let _turn = DecisionSlot::new(5).enter();
        let stood = plugin.stats();
        let began = std::time::Instant::now();
        let named = pick();
        let took = began.elapsed();
        let stats = plugin.stats();
        let (begun, paid) = (
            stats.instantiations - stood.instantiations,
            stats.lazy_instantiations - stood.lazy_instantiations,
        );
        assert!(
            named.is_some(),
            "the plugin or its fallback picks (try {made})"
        );
        if (begun, paid) == (1, 0)
            && a_slow_try_an_instance_short_is_made_again(CASE, (begun, paid), took, made >= TRIES)
        {
            return false;
        }
        assert_eq!(
            named,
            Some(100),
            "the named decider's heard nothing (try {made}, its decision {took:?} on the wall clock)"
        );
        dispatch();
        dispatch();
        assert_eq!(pick(), Some(102), "and hears what is told as it");
    }
    assert_eq!(pick(), Some(101), "the thread's own is as it left it");
    assert_eq!(plugin.stats().instantiations, 2);
    true
}

#[test]
fn a_thread_that_only_tells_makes_no_instance_and_its_events_are_dropped() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "only-told",
        guest::record_guest(),
        mode::COUNT_DISPATCHES,
    );
    let engine = plugin_engine(&plugin);
    let tell = || engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                tell();
                tell();
            })
            .join()
            .expect("the telling thread");
    });
    let stats = plugin.stats();
    assert_eq!(
        (stats.events_dropped, stats.observed, stats.instantiations),
        (2, 0, 1),
        "dropped, and no instance made: {stats:?}"
    );
    let said = warnings(plugin.name());
    assert_eq!(
        said.iter()
            .filter(|line| line.contains("names no decider"))
            .count(),
        1,
        "one warning a plugin, at its first drop: {said:?}"
    );
    tell();
    let stats = plugin.stats();
    assert_eq!(
        (stats.events_dropped, stats.observed, stats.instantiations),
        (2, 1, 1),
        "the loading thread is told: {stats:?}"
    );
    assert_eq!(
        pick_ids(&decide(&engine, &pool(4), 1)).first().copied(),
        Some(101),
        "and decides on the instance that heard"
    );
}

#[test]
fn a_thread_that_decided_or_warmed_under_no_name_hears_what_it_tells() {
    tried(a_thread_that_decided_or_warmed_under_no_name_hears_what_it_tells_in_a_try);
}

fn a_thread_that_decided_or_warmed_under_no_name_hears_what_it_tells_in_a_try(made: u32) -> bool {
    const CASE: &str = "a thread that decided or warmed under no name";
    let runtime = runtime();
    let heard_by = |name: &str, warm_first: bool| {
        let plugin = load(
            &runtime,
            name,
            guest::record_guest(),
            mode::COUNT_DISPATCHES,
        );
        let engine = plugin_engine(&plugin);
        let (picks, first) = std::thread::scope(|scope| {
            scope
                .spawn(|| {
                    let pick = || pick_ids(&decide(&engine, &pool(4), 1)).first().copied();
                    let stood = plugin.stats();
                    let began = std::time::Instant::now();
                    let before = if warm_first {
                        warmed(&plugin);
                        None
                    } else {
                        pick()
                    };
                    let took = began.elapsed();
                    let stats = plugin.stats();
                    let counts = (
                        stats.instantiations - stood.instantiations,
                        stats.lazy_instantiations - stood.lazy_instantiations,
                    );
                    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
                    ((before, pick()), (counts, took))
                })
                .join()
                .expect("the thread")
        });
        ((picks, plugin.stats().events_dropped), first)
    };
    let (decided, (counts, took)) = heard_by("own-decided", false);
    let ((first, second), _) = decided;
    assert!(
        first.is_some() && second.is_some(),
        "the plugin or its fallback picks, both times (try {made}): {decided:?}"
    );
    if counts == (1, 0)
        && a_slow_try_an_instance_short_is_made_again(CASE, counts, took, made >= TRIES)
    {
        return false;
    }
    assert_eq!(
        decided,
        ((Some(100), Some(101)), 0),
        "it decided first (try {made}, its first decision {took:?} on the wall clock)"
    );
    assert_eq!(
        heard_by("own-warmed", true).0,
        ((None, Some(101)), 0),
        "it warmed first"
    );
    true
}

#[test]
fn a_named_pair_decision_keeps_its_instance_to_the_plugins_last_close() {
    let runtime = runtime();
    let two_pairs = |name: &str, named: bool| {
        let plugin = load(&runtime, name, guest::record_guest(), mode::LEAST_IN_FLIGHT);
        let prefill = plugin_profile(&plugin, None, None, None);
        let decode = plugin_profile(&plugin, None, None, None);
        let engine = pair_engine(vec![prefill, decode], 1);
        let loaded = plugin.stats().fuel_used;
        let pair = || {
            let decision = pair_decide(&engine);
            assert!(decision.pick().is_some(), "a pair pick, not {decision:?}");
            plugin.stats().fuel_used
        };
        let acting = || {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let _turn = DecisionSlot::new(4).enter();
                        pair()
                    })
                    .join()
                    .expect("the acting thread")
            })
        };
        let first = if named { acting() } else { pair() };
        let second = if named { acting() } else { pair() };
        (
            first - loaded,
            second - first,
            plugin.stats().instantiations,
        )
    };
    let under_no_name = two_pairs("pair-own", false);
    assert_eq!(under_no_name.2, 1);
    assert_eq!(
        two_pairs("pair-named", true),
        under_no_name,
        "the same calls, the two destructors of each pair among them, on one instance"
    );
}

#[test]
fn a_warm_up_whose_telling_faults_leaves_the_next_decision_the_plugins_own() {
    use smg_grand_central::tracking::Membership;
    const CASE: &str = "a warm-up whose telling faults";
    tried(|made| {
        let runtime = runtime();
        let plugin = load(
            &runtime,
            "cold-warm",
            guest::record_guest(),
            mode::TRAP_ON_FIVE_MEMBERS,
        );
        let engine = plugin_engine(&plugin);
        let five: Vec<WorkerId> = (100..105).map(WorkerId).collect();
        engine.on_membership(&Membership::Snapshot(&five));
        plugin.warm().expect("the warm-up's own work is done");
        let warmed = plugin.stats();
        assert_eq!((warmed.traps, warmed.observed), (1, 1), "{warmed:?}");
        assert!(!plugin.is_warm(), "the faulted instance is gone");
        for id in [104, 103] {
            engine.on_membership(&Membership::Removed(WorkerId(id)));
        }
        let candidates = pool(4);
        let began = std::time::Instant::now();
        let decision = decide(&engine, &candidates, 1);
        let took = began.elapsed();
        assert!(
            matches!(decision, Decision::Pick(_)),
            "the decision picks, by the plugin or by its fallback"
        );
        let picked = pick_ids(&decision).first().copied();
        let decided = plugin.stats();
        let (begun, paid) = (
            decided.instantiations - warmed.instantiations,
            decided.lazy_instantiations - warmed.lazy_instantiations,
        );
        if a_slow_try_an_instance_short_is_made_again(CASE, (begun, paid), took, made >= TRIES) {
            return false;
        }
        assert_eq!(
            picked,
            Some(103),
            "the plugin's own pick (try {made}, the decision {took:?} on the wall clock): {decided:?}"
        );
        assert_eq!(
            decided.observed - warmed.observed,
            1,
            "the instance made at the open hears one snapshot: {decided:?}"
        );
        assert!(decided.answered > warmed.answered, "{decided:?}");
        true
    });
}

#[test]
fn a_thread_whose_first_instance_the_close_rebuilt_hears_what_it_tells() {
    tried(a_thread_whose_first_instance_the_close_rebuilt_hears_what_it_tells_in_a_try);
}

fn a_thread_whose_first_instance_the_close_rebuilt_hears_what_it_tells_in_a_try(made: u32) -> bool {
    const CASE: &str = "a first instance the close rebuilt";
    said();
    let began = TRY_BEGAN.get();
    let runtime = runtime();
    let heavy = load(
        &runtime,
        "rebuilt-first",
        guest::record_guest(),
        mode::BURN_IN_INIT,
    );
    let engine = plugin_engine(&heavy);
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                TRY_BEGAN.set(began);
                let (wall, cpu) = (std::time::Instant::now(), bound_clock());
                let mut request_facts = facts(1);
                request_facts.budget_micros = 200;
                let _ = engine.decide(
                    &request_facts,
                    &four(),
                    &pool(4),
                    &Constraints::default(),
                    &mut Scratch::new(),
                );
                let held = off_cpu_since(wall, cpu);
                if !the_close_rebuilt(CASE, &heavy, held, made) {
                    return false;
                }
                let rebuilt = heavy.stats();
                assert_eq!(rebuilt.budget_spent, 1, "the clamp ended it: {rebuilt:?}");
                let tell = || {
                    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
                };
                tell();
                let _ = decide(&engine, &pool(4), 2);
                tell();
                heavy.warm().expect("the thread is warm already");
                tell();
                let told = heavy.stats();
                assert_eq!(
                    (told.observed - rebuilt.observed, told.events_dropped),
                    (3, 0),
                    "the thread is a decider of its own: {told:?}"
                );
                true
            })
            .join()
            .expect("the thread that did not load")
    })
}

fn engine_that(plugin: &Arc<Plugin>, tells: &Arc<Engine>, does: Inside) -> Engine {
    single_engine(profile_that(plugin, tells, does))
}

#[test]
fn a_thread_that_turns_to_another_name_gives_the_held_one_back_first() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "turns",
        guest::record_guest(),
        mode::COUNT_DISPATCHES,
    );
    let plain = Arc::new(plugin_engine(&plugin));
    let turning = engine_that(&plugin, &plain, Inside::WarmsAs(DecisionSlot::new(6)));
    let first = DecisionSlot::new(5);
    {
        let _turn = first.enter();
        for _ in 0..2 {
            plain.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
        }
        let _ = decide(&turning, &pool(4), 1);
    }
    let picked = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let _turn = first.enter();
                pick_ids(&decide(&plain, &pool(4), 2)).first().copied()
            })
            .join()
            .expect("the thread that acts as the first decider next")
    });
    let stats = plugin.stats();
    assert_eq!(picked, Some(102), "the instance that heard two: {stats:?}");
    assert_eq!(
        stats.instantiations,
        2 + WARMED_AGAIN.get(),
        "one a decider: {stats:?}"
    );
}

#[test]
fn a_thread_whose_name_ends_gives_the_held_decider_back_before_it_acts_as_itself() {
    tried(a_thread_whose_name_ends_gives_the_held_decider_back_before_it_acts_as_itself_in_a_try);
}

fn a_thread_whose_name_ends_gives_the_held_decider_back_before_it_acts_as_itself_in_a_try(
    made: u32,
) -> bool {
    const CASE: &str = "a thread whose name ends";
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "ends",
        guest::record_guest(),
        mode::COUNT_DISPATCHES,
    );
    let plain = Arc::new(plugin_engine(&plugin));
    let ending = engine_that(&plugin, &plain, Inside::TellsUnderNoName);
    let pick = |seed| pick_ids(&decide(&plain, &pool(4), seed)).first().copied();
    assert_eq!(pick(1), Some(100));
    let first = DecisionSlot::new(5);
    HELD_NAME.set(Some(first.enter()));
    let stood = plugin.stats();
    let began = std::time::Instant::now();
    for _ in 0..2 {
        plain.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    }
    let took = began.elapsed();
    let stats = plugin.stats();
    let (begun, paid) = (
        stats.instantiations - stood.instantiations,
        stats.lazy_instantiations - stood.lazy_instantiations,
    );
    if begun == 2
        && a_slow_try_an_instance_short_is_made_again(CASE, (begun, paid), took, made >= TRIES)
    {
        drop(HELD_NAME.take());
        return false;
    }
    let _ = decide(&ending, &pool(4), 2);
    assert_eq!(DecisionSlot::acting(), None, "the scope ended the name");
    assert_eq!(pick(3), Some(101), "the thread's own instance heard it");
    let as_first = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                let _turn = first.enter();
                pick(4)
            })
            .join()
            .expect("the thread that acts as the first decider")
    });
    assert_eq!(
        as_first,
        Some(102),
        "its two dispatches and no more (try {made}, the two took {took:?} on the wall clock): {stats:?}"
    );
    true
}

#[test]
fn both_opens_of_a_pair_decide_on_the_instance_its_bring_brought() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "one-pair",
        guest::record_guest(),
        mode::COUNT_DISPATCHES,
    );
    let plain = Arc::new(plugin_engine(&plugin));
    let first = DecisionSlot::new(5);
    let prefill = profile_that(&plugin, &plain, Inside::TurnsElsewhereAs(first));
    let decode = plugin_profile(&plugin, None, None, None);
    let engine = pair_engine(vec![prefill, decode], 1);
    let _turn = first.enter();
    for _ in 0..2 {
        plain.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    }
    let decision = pair_decide(&engine);
    let Some(pick) = decision.pick() else {
        panic!("a pair pick, not {decision:?}")
    };
    let lead = pick.targets.first().expect("a target");
    let stats = plugin.stats();
    assert_eq!(
        (lead.id, lead.pair.map(|p| p.decode_id)),
        (WorkerId(102), Some(WorkerId(202))),
        "each side counted the two dispatches its instance heard: {stats:?}"
    );
    assert_eq!(
        stats.instantiations, 2,
        "the other thread's turn made an instance of its own: {stats:?}"
    );
}

#[test]
fn a_thread_that_acted_under_a_name_alone_only_tells_under_none() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "named-alone",
        guest::record_guest(),
        mode::COUNT_DISPATCHES,
    );
    let engine = plugin_engine(&plugin);
    std::thread::scope(|scope| {
        scope
            .spawn(|| {
                {
                    let _turn = DecisionSlot::new(3).enter();
                    let _ = decide(&engine, &pool(4), 1);
                }
                let decided = plugin.stats();
                engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
                let told = plugin.stats();
                assert_eq!(
                    (
                        told.events_dropped,
                        told.observed - decided.observed,
                        told.instantiations
                    ),
                    (1, 0, 1),
                    "dropped and counted, no instance made: {told:?}"
                );
            })
            .join()
            .expect("the thread that acted under a name alone");
    });
}

#[test]
fn a_named_deciders_latency_window_is_one_on_whichever_thread_acts_as_it() {
    const CALIBRATION: u64 = 10;
    let runtime = runtime();
    let mut row = spec("ring-rests", guest::record_guest(), mode::BURN_IN_INIT);
    row.fuel_per_micro = CALIBRATION;
    let plugin = loaded(&runtime, row);
    let init_micros = u32::try_from(plugin.stats().fuel_used.div_ceil(CALIBRATION)).expect("fits");
    let engine = plugin_engine(&plugin);
    let decide_as_eight = |seed: u64, cold: bool| {
        let _turn = DecisionSlot::new(8).enter();
        if cold {
            plugin.forget_instance();
        }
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
        decide_as_eight(seed, true);
    }
    let short = plugin.stats();
    assert_eq!(short.breaker_opens, 0, "one sample short: {short:?}");
    std::thread::scope(|scope| {
        scope
            .spawn(|| decide_as_eight(64, false))
            .join()
            .expect("the second thread");
    });
    let s = plugin.stats();
    assert_eq!(
        s.breaker_opens, 1,
        "the sixty-fourth sample, on another thread, completes the window: {s:?}"
    );
}

#[test]
fn the_thread_that_loaded_hears_what_it_tells_after_it_forgot_its_instance() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "forgot",
        guest::record_guest(),
        mode::COUNT_DISPATCHES,
    );
    let engine = plugin_engine(&plugin);
    plugin.forget_instance();
    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    let told = plugin.stats();
    assert_eq!(
        (told.observed, told.events_dropped, told.lazy_instantiations),
        (1, 0, 1),
        "an instance made at the telling, and told: {told:?}"
    );
}

#[test]
fn a_warm_up_that_asks_first_warms_every_named_decider() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "asks-first",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    assert!(plugin.is_warm(), "the thread that loaded, by the load's");
    let before = WARMED_AGAIN.get();
    for name in 0..3 {
        let _turn = DecisionSlot::new(name).enter();
        assert!(!plugin.is_warm(), "decider {name} holds none yet");
        warmed(&plugin);
        assert!(plugin.is_warm(), "decider {name} holds its own");
    }
    let stats = plugin.stats();
    assert_eq!(
        stats.instantiations,
        3 + WARMED_AGAIN.get() - before,
        "one a decider, the load's among them, and one more a warm-up made again: {stats:?}"
    );
    assert!(!plugin.is_warm(), "the load's instance went to a decider");
}
