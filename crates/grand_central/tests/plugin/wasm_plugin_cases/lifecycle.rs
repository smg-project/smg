use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

use smg_grand_central::{
    engine::{
        Constraints, Decision, DecisionSlot, Engine, Identity, RequestFacts, Scratch, Target,
        WorkerId,
    },
    plugins::{
        shared::{BreakerSpec, OpenDecisions, Reveal},
        wasm::{Plugin, PluginSpec, Runtime},
    },
    stages::{Forwarding, Lifecycle},
    tracking::{EventKind, EventSet, Lease, Side},
};

use crate::{
    a_slow_try_an_instance_short_is_made_again, bound_profile, counter_value, decide, facts, four,
    load, loaded, made_again, pair_decide, pair_engine, pick_ids, plugin_engine, plugin_profile,
    pool, profile_that, runtime, spec,
    support::wasm_guest::{self as guest, counter, mode},
    tried, warmed, Inside, FRAME_MICROS, INIT_FRAME, TRIES,
};

#[test]
fn the_lifecycle_reaches_the_plugin_once_per_profile_on_the_hosts_clock() {
    let runtime =
        Arc::new(Runtime::with_clock(&OpenDecisions::new(), || 424_242).expect("a runtime"));
    let plugin = load(
        &runtime,
        "observer",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let engine = plugin_engine(&plugin);
    let lease = Lease::default();
    engine.on_dispatched(&lease, &Target::default(), Side::Single, 3);
    assert_eq!(
        counter_value(&plugin, counter::OBSERVED),
        1,
        "three adapters of one profile, one observe"
    );
    assert_eq!(counter_value(&plugin, counter::OBSERVE_NOW), 424_242);
    engine.on_released(
        &lease,
        smg_grand_central::tracking::ReleaseReason::ClientGone,
    );
    engine.on_membership(&smg_grand_central::tracking::Membership::Snapshot(&[
        WorkerId(1),
        WorkerId(2),
    ]));
    engine.on_signal(&smg_grand_central::tracking::Signal::gateway_veto(
        WorkerId(1),
        500_000,
    ));
    assert_eq!(counter_value(&plugin, counter::OBSERVED), 4);
    assert_eq!(plugin.stats().observed, 4);
}

#[test]
fn a_withheld_session_key_is_withheld_from_the_lifecycle_too() {
    let runtime = runtime();
    for (name, component) in [
        ("record", guest::record_guest()),
        ("packed", guest::packed_guest()),
    ] {
        let mut withheld = spec(name, component.clone(), mode::LEAST_IN_FLIGHT);
        withheld.view.session_key = Reveal::None;
        let withheld = loaded(&runtime, withheld);
        let hashed = load(&runtime, name, component, mode::LEAST_IN_FLIGHT);
        let mut facts = RequestFacts::default();
        facts.model = "m";
        facts.session_key = Identity::hashed(0xBEEF);
        let session = facts.session();
        let mut lease = Lease::default();
        lease.session = session;
        for plugin in [&withheld, &hashed] {
            plugin_engine(plugin).on_dispatched(&lease, &Target::default(), Side::Single, 3);
        }
        assert_eq!(
            counter_value(&withheld, counter::OBSERVE_SESSION),
            0,
            "{name}: withheld"
        );
        assert_eq!(
            counter_value(&hashed, counter::OBSERVE_SESSION),
            session.get(),
            "{name}: the session's value, as in the request"
        );
    }
}

#[test]
fn a_plugin_bound_to_two_profiles_observes_each_event_once() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "twice-bound",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let binder = plugin.binder();
    let prefill = bound_profile(binder.bind(), None, None, None);
    let decode = bound_profile(binder.bind(), None, None, None);
    let engine = pair_engine(vec![prefill, decode], 1);
    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    assert_eq!(plugin.stats().observed, 1);
    assert_eq!(counter_value(&plugin, counter::OBSERVED), 1);
}

#[test]
fn a_plugin_bound_into_a_later_engine_observes_through_it() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "rebound",
        guest::record_guest(),
        mode::LEAST_IN_FLIGHT,
    );
    let dispatch = |engine: &Engine| {
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
        plugin.stats().observed
    };
    let first = plugin_engine(&plugin);
    assert_eq!(dispatch(&first), 1);
    let second = plugin_engine(&plugin);
    assert_eq!(
        dispatch(&second),
        2,
        "the later engine forwards beside the first"
    );
    assert_eq!(dispatch(&first), 3, "and the first still does");
    drop(first);
    assert_eq!(dispatch(&second), 4, "and once the first is gone");
    assert_eq!(counter_value(&plugin, counter::OBSERVED), 4);
}

#[test]
fn a_module_hears_the_kinds_of_event_its_row_lists_and_no_other() {
    let tell = |engine: &Engine| {
        let lease = Lease::default();
        engine.on_dispatched(&lease, &Target::default(), Side::Single, 3);
        engine.on_released(
            &lease,
            smg_grand_central::tracking::ReleaseReason::ClientGone,
        );
        engine.on_membership(&smg_grand_central::tracking::Membership::Snapshot(&[
            WorkerId(1),
            WorkerId(2),
        ]));
        engine.on_signal(&smg_grand_central::tracking::Signal::gateway_veto(
            WorkerId(1),
            500_000,
        ));
    };
    let runtime = runtime();
    let mut unlisted = spec("unlisted", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    unlisted.observes = PluginSpec::new("default", Vec::new()).observes;
    assert_eq!(unlisted.observes, EventSet::NONE);
    let plugin = loaded(&runtime, unlisted);
    assert_eq!(plugin.observes(), EventSet::NONE);
    let engine = plugin_engine(&plugin);
    assert!(!engine.needs_lifecycle());
    std::thread::scope(|scope| {
        scope
            .spawn(|| tell(&engine))
            .join()
            .expect("the telling thread");
    });
    tell(&engine);
    let stats = plugin.stats();
    assert_eq!(
        (stats.observed, stats.lazy_instantiations),
        (0, 0),
        "nothing told, and no instance made by a thread that only tells: {stats:?}"
    );
    assert_eq!(counter_value(&plugin, counter::OBSERVED), 0);

    let mut listed = spec("listed", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    listed.observes = EventSet::of([EventKind::Released, EventKind::Signal]);
    let plugin = loaded(&runtime, listed);
    assert_eq!(
        plugin.observes(),
        EventSet::of([EventKind::Released, EventKind::Signal])
    );
    let engine = plugin_engine(&plugin);
    assert!(engine.needs_lifecycle());
    tell(&engine);
    assert_eq!(plugin.stats().observed, 2);
    assert_eq!(counter_value(&plugin, counter::OBSERVED), 2);
}

#[test]
fn an_observe_fault_leaves_no_mark_for_a_decision_that_never_touched_the_slot() {
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "observe-trap",
        guest::record_guest(),
        mode::TRAP_IN_OBSERVE,
    );
    let engine = plugin_engine(&plugin);
    let decide = |budget_micros: u32, seed: u64| {
        let mut request_facts = facts(seed);
        request_facts.budget_micros = budget_micros;
        engine.decide(
            &request_facts,
            &four(),
            &pool(4),
            &Constraints::default(),
            &mut Scratch::new(),
        )
    };
    assert!(matches!(decide(FRAME_MICROS, 1), Decision::Pick(_)));
    assert!(plugin.is_warm(), "a decision ran on the kept instance");
    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    let s = plugin.stats();
    assert_eq!(s.traps, 1, "the event's trap: {s:?}");
    assert!(!plugin.is_warm(), "the trap dropped the instance");
    assert!(
        matches!(decide(0, 2), Decision::Pick(_)),
        "the fallbacks decide"
    );
    let s = plugin.stats();
    assert!(
        !plugin.is_warm() && s.instantiations == 1 && s.budget_gone == 1,
        "a decision that touched no slot rebuilt none: {s:?}"
    );
}

#[test]
fn a_membership_told_once_reaches_every_deciders_instance_before_it_decides() {
    use smg_grand_central::tracking::Membership;
    const CASE: &str = "a_membership_told_once_reaches_every_deciders_instance_before_it_decides";
    let runtime = runtime();
    tried(|made| {
        let plugin = load(&runtime, "fed", guest::record_guest(), mode::COUNT_MEMBERS);
        let engine = plugin_engine(&plugin);
        // The row index encodes the guest's member count. A fallback can pick the
        // same row, so instance and observe counts also have to agree.
        let worst = std::cell::Cell::new(std::time::Duration::ZERO);
        let acting = |number: u8| {
            let (pick, took) = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let began = std::time::Instant::now();
                        let pick = {
                            let _turn = DecisionSlot::new(number).enter();
                            pick_ids(&decide(&engine, &pool(4), 1)).first().copied()
                        };
                        (pick, began.elapsed())
                    })
                    .join()
                    .expect("the acting thread")
            });
            worst.set(worst.get().max(took));
            pick
        };
        let tell = |change: Membership<'_>| {
            std::thread::scope(|scope| {
                scope
                    .spawn(|| engine.on_membership(&change))
                    .join()
                    .expect("the telling thread");
            });
        };
        let untold = acting(0);
        tell(Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
        let told = plugin.stats();
        let heard = acting(0);
        let late = (acting(1), plugin.stats().lazy_instantiations);
        tell(Membership::Added(WorkerId(102)));
        let added = (acting(1), acting(0));
        tell(Membership::Removed(WorkerId(100)));
        tell(Membership::Removed(WorkerId(101)));
        let removed = (acting(0), acting(1));
        let stats = plugin.stats();
        let another = stats.instantiations > 2;
        if another && worst.get() >= INIT_FRAME / 2 && made < TRIES {
            made_again(
                CASE,
                "its plugin counted more instantiations than two, and a decision took half of the init frame or more on the wall clock: the frame bounds a lazy init and a close's rebuild",
            );
            return false;
        }
        assert_eq!(untold, Some(100), "no member told yet");
        assert_eq!(
            (told.observed, told.instantiations, told.events_dropped),
            (0, 1, 0),
            "a telling calls no guest, makes no instance and drops nothing: {told:?}"
        );
        assert_eq!(heard, Some(102), "the first decider's instance heard");
        assert_eq!(
            late,
            (Some(102), 1),
            "an instance made after the telling, by its decider's first decision, hears the list as it stands"
        );
        assert_eq!(added, (Some(103), Some(103)));
        assert_eq!(removed, (Some(101), Some(101)));
        assert_eq!(
            (
                stats.observed,
                stats.instantiations,
                stats.lazy_instantiations
            ),
            (8, 2, 1),
            "one call a decider a change, the snapshot among them, on the two instances: {stats:?}"
        );
        true
    });
}

#[test]
fn an_instance_made_anew_hears_the_membership_as_it_stands() {
    use smg_grand_central::tracking::Membership;
    let runtime = runtime();
    let plugin = load(&runtime, "anew", guest::record_guest(), mode::COUNT_MEMBERS);
    let engine = plugin_engine(&plugin);
    let pick = || pick_ids(&decide(&engine, &pool(4), 1)).first().copied();
    for id in 100..105 {
        engine.on_membership(&Membership::Added(WorkerId(id)));
    }
    // Five members over four rows force an invalid pick and drop the instance.
    let _ = pick();
    let faulted = plugin.stats();
    assert_eq!((faulted.invalid, faulted.observed), (1, 1), "{faulted:?}");
    engine.on_membership(&Membership::Removed(WorkerId(104)));
    engine.on_membership(&Membership::Removed(WorkerId(103)));
    assert_eq!(pick(), Some(103), "three members stand");
    let remade = plugin.stats();
    assert_eq!(
        remade.observed - faulted.observed,
        1,
        "one snapshot, not the two changes: {remade:?}"
    );
    let (at_the_warm_up, at_its_decision) = std::thread::scope(|scope| {
        scope
            .spawn(|| {
                warmed(&plugin);
                let warmed = plugin.stats().observed;
                assert_eq!(pick(), Some(103), "the warmed instance counts three");
                (warmed - remade.observed, plugin.stats().observed - warmed)
            })
            .join()
            .expect("the warming thread")
    });
    assert_eq!((at_the_warm_up, at_its_decision), (1, 0));
    let before = plugin.stats().observed;
    engine.on_membership(&Membership::Removed(WorkerId(102)));
    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    assert_eq!(plugin.stats().observed - before, 2);
    assert_eq!(pick(), Some(102), "two members stand");
}

#[test]
fn a_guest_level_with_the_feed_hears_the_models_a_worker_left() {
    use smg_grand_central::tracking::Membership;
    let runtime = runtime();
    let plugin = load(&runtime, "left", guest::record_guest(), mode::COUNT_MEMBERS);
    let engine = plugin_engine(&plugin);
    let pick = || pick_ids(&decide(&engine, &pool(4), 1)).first().copied();
    engine.on_membership(&Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
    assert_eq!(pick(), Some(102), "two members stand");
    let level = plugin.stats().observed;
    let models = ["a".to_owned()];
    engine.on_membership(&Membership::left(WorkerId(100), &models));
    assert_eq!(pick(), Some(102), "the same two members");
    assert_eq!(plugin.stats().observed, level + 1, "one call for the word");
}

#[test]
fn an_instance_behind_more_than_the_feed_keeps_hears_one_snapshot() {
    tried(an_instance_behind_more_than_the_feed_keeps_hears_one_snapshot_in_a_try);
}

fn an_instance_behind_more_than_the_feed_keeps_hears_one_snapshot_in_a_try(made: u32) -> bool {
    use smg_grand_central::tracking::Membership;
    const CASE: &str = "an instance behind more than the feed keeps";
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "behind",
        guest::record_guest(),
        mode::COUNT_MEMBERS,
    );
    let engine = plugin_engine(&plugin);
    let pick = || {
        let before = plugin.stats().observed;
        let row = pick_ids(&decide(&engine, &pool(4), 1)).first().copied();
        (row, plugin.stats().observed - before)
    };
    let come_and_go = |times: u32| {
        for _ in 0..times {
            engine.on_membership(&Membership::Added(WorkerId(300)));
            engine.on_membership(&Membership::Removed(WorkerId(300)));
        }
    };
    engine.on_membership(&Membership::Snapshot(&[WorkerId(100)]));
    assert_eq!(pick(), (Some(101), 1), "new to the feed: the snapshot");
    come_and_go(32);
    assert_eq!(pick(), (Some(101), 64), "sixty-four behind: each change");
    come_and_go(32);
    engine.on_membership(&Membership::Added(WorkerId(301)));
    assert_eq!(pick(), (Some(102), 1), "sixty-five behind: one snapshot");
    engine.on_membership(&Membership::Added(WorkerId(302)));
    engine.on_membership(&Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
    engine.on_membership(&Membership::Added(WorkerId(303)));
    assert_eq!(
        pick(),
        (Some(103), 1),
        "behind a snapshot: the list as it stands"
    );
    assert_eq!(pick(), (Some(103), 0), "level: no call");
    engine.on_membership(&Membership::replaced(WorkerId(303), WorkerId(304)));
    engine.on_membership(&Membership::Removed(WorkerId(304)));
    plugin.forget_instance();
    let stood = plugin.stats();
    let began = std::time::Instant::now();
    let made_after = pick();
    let took = began.elapsed();
    let stats = plugin.stats();
    let (begun, paid) = (
        stats.instantiations - stood.instantiations,
        stats.lazy_instantiations - stood.lazy_instantiations,
    );
    assert!(
        made_after.0.is_some(),
        "the plugin or its fallback picks (try {made})"
    );
    if (begun, paid) == (1, 0)
        && a_slow_try_an_instance_short_is_made_again(CASE, (begun, paid), took, made >= TRIES)
    {
        return false;
    }
    assert_eq!(
        made_after,
        (Some(102), 1),
        "the two that stand, as one snapshot (try {made}, the decision {took:?} on the wall clock)"
    );
    true
}

#[test]
fn a_change_handed_between_a_pairs_opens_is_heard_at_the_next_decision() {
    use smg_grand_central::tracking::Membership;
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "between-sides",
        guest::record_guest(),
        mode::COUNT_MEMBERS,
    );
    let plain = Arc::new(plugin_engine(&plugin));
    let prefill = profile_that(&plugin, &plain, Inside::HandsAMember(WorkerId(900)));
    let decode = plugin_profile(&plugin, None, None, None);
    let engine = pair_engine(vec![prefill, decode], 1);
    plain.on_membership(&Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
    plugin
        .warm()
        .expect("it warms, and hears the two that stand");
    let warmed = plugin.stats().observed;
    let _ = pair_decide(&engine);
    let paired = plugin.stats().observed;
    assert_eq!(paired - warmed, 0, "no telling inside the pair");
    let _ = pair_decide(&engine);
    assert_eq!(
        plugin.stats().observed - paired,
        1,
        "the first pair's change, at the second pair's first open"
    );
}

#[test]
fn a_pair_that_straddles_the_cool_down_hears_the_feed_at_the_open_that_reaches_it() {
    tried(a_pair_that_straddles_the_cool_down_hears_the_feed_at_the_open_that_reaches_it_in_a_try);
}

fn a_pair_that_straddles_the_cool_down_hears_the_feed_at_the_open_that_reaches_it_in_a_try(
    made: u32,
) -> bool {
    use smg_grand_central::tracking::Membership;
    const CASE: &str = "a pair that straddles the cool-down";
    const START: u64 = 1_000_000;
    const COOL_DOWN: u64 = 1_000_000;
    // The runtime reads this clock, so the cool-down ends when prefill's scope moves it.
    static CLOCK: AtomicU64 = AtomicU64::new(START);
    // Each try advances the clock between opens, so reset it before retrying.
    CLOCK.store(START, Ordering::Relaxed);
    let runtime = Arc::new(
        Runtime::with_clock(&OpenDecisions::new(), || CLOCK.load(Ordering::Relaxed))
            .expect("a runtime"),
    );
    let mut row = spec(
        "straddles",
        guest::record_guest(),
        mode::TRAP_ON_FIVE_MEMBERS,
    );
    row.breaker = BreakerSpec::default();
    row.breaker.failures = 1;
    row.breaker.window_micros = 60_000_000;
    row.breaker.cooldown_micros = COOL_DOWN;
    let plugin = loaded(&runtime, row);
    let plain = Arc::new(plugin_engine(&plugin));
    // Advance the clock in prefill after the plugin's open, so only decode reaches the slot.
    let ends = Inside::MovesTheClock(&CLOCK, START + COOL_DOWN);
    let prefill = profile_that(&plugin, &plain, ends);
    let decode = plugin_profile(&plugin, None, None, None);
    let engine = pair_engine(vec![prefill, decode], 1);
    let five: Vec<WorkerId> = (100..105).map(WorkerId).collect();
    plain.on_membership(&Membership::Snapshot(&five));
    plugin.warm().expect("the warm-up's own work is done");
    let warmed = plugin.stats();
    assert_eq!((warmed.traps, warmed.breaker_opens), (1, 1), "{warmed:?}");
    for id in [104, 103, 102, 101] {
        plain.on_membership(&Membership::Removed(WorkerId(id)));
    }
    let began = std::time::Instant::now();
    let decision = pair_decide(&engine);
    let took = began.elapsed();
    let paired = plugin.stats();
    let (begun, paid) = (
        paired.instantiations - warmed.instantiations,
        paired.lazy_instantiations - warmed.lazy_instantiations,
    );
    assert!(
        decision
            .pick()
            .and_then(|pick| pick.targets.first())
            .is_some_and(|lead| lead.pair.is_some()),
        "the plugin or its fallback places the pair (try {made}): {decision:?}"
    );
    assert_eq!(
        paired.bypassed - warmed.bypassed,
        1,
        "the first side met the open breaker (try {made}): {paired:?}"
    );
    if (begun, paid) == (1, 0)
        && a_slow_try_an_instance_short_is_made_again(CASE, (begun, paid), took, made >= TRIES)
    {
        return false;
    }
    assert_eq!(
        (paired.bypassed - warmed.bypassed, paid),
        (1, 1),
        "the first side met the open breaker, the second made an instance (try {made}, the pair {took:?} on the wall clock): {paired:?}"
    );
    assert_eq!(
        (paired.observed - warmed.observed, paired.invalid),
        (1, 0),
        "the instance made at the second side's open hears one snapshot: {paired:?}"
    );
    let decode_id = decision
        .pick()
        .and_then(|pick| pick.targets.first())
        .and_then(|lead| lead.pair)
        .map(|pair| pair.decode_id);
    assert_eq!(decode_id, Some(WorkerId(201)), "{decision:?}");
    true
}

fn own_pick(plugin: &Plugin, engine: &Engine) -> Option<u64> {
    let before = plugin.stats();
    let picked = pick_ids(&decide(engine, &pool(4), 1)).first().copied();
    let after = plugin.stats();
    assert!(
        after.answered > before.answered && after.invalid == before.invalid,
        "the plugin's own answer: {before:?}, then {after:?}"
    );
    picked
}

#[test]
fn a_change_told_ahead_of_a_leases_event_is_heard_ahead_of_it() {
    use smg_grand_central::tracking::Membership;
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "ahead",
        guest::record_guest(),
        mode::MEMBERS_AT_A_DISPATCH,
    );
    let engine = plugin_engine(&plugin);
    engine.on_membership(&Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
    plugin.warm().expect("it warms, and hears the two");
    // Reversing the events would leave the guest with the old count of two at dispatch.
    engine.on_membership(&Membership::Added(WorkerId(102)));
    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    let picked = own_pick(&plugin, &engine);
    let stats = plugin.stats();
    assert_eq!(picked, Some(103), "three stood at the dispatch: {stats:?}");
}

#[test]
fn an_instance_behind_hears_a_relabelling_and_a_resize_each_as_told() {
    use smg_grand_central::tracking::Membership;
    let runtime = runtime();
    let plugin = load(&runtime, "kinds", guest::record_guest(), mode::COUNT_KINDS);
    let engine = plugin_engine(&plugin);
    engine.on_membership(&Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
    plugin.warm().expect("it warms");
    let warmed = plugin.stats().observed;
    engine.on_membership(&Membership::Relabelled(WorkerId(100)));
    engine.on_membership(&Membership::Resized(WorkerId(101)));
    // The guest adds one for relabelling and two for resizing, so the pick checks both kinds.
    let picked = own_pick(&plugin, &engine);
    let stats = plugin.stats();
    assert_eq!(picked, Some(103), "{stats:?}");
    assert_eq!(stats.observed - warmed, 2, "one call a change: {stats:?}");
}

#[test]
fn the_feeds_list_holds_a_worker_once_and_takes_an_unknown_ones_replacement() {
    use smg_grand_central::tracking::Membership;
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "folds",
        guest::record_guest(),
        mode::COUNT_MEMBERS,
    );
    let engine = plugin_engine(&plugin);
    for _ in 0..2 {
        engine.on_membership(&Membership::Added(WorkerId(100)));
    }
    for old in [900, 901] {
        engine.on_membership(&Membership::replaced(WorkerId(old), WorkerId(101)));
    }
    let picked = own_pick(&plugin, &engine);
    let stats = plugin.stats();
    assert_eq!(picked, Some(102), "{stats:?}");
}

#[test]
fn an_instance_behind_hears_the_models_a_worker_left_ahead_of_its_relabelling() {
    use smg_grand_central::tracking::Membership;
    let models = ["m-chat".to_owned(), "m-embed".to_owned()];
    for (world, component) in [
        ("left-record", guest::record_guest()),
        ("left-packed", guest::packed_guest()),
    ] {
        let runtime = runtime();
        let plugin = load(&runtime, world, component, mode::COUNT_LEFT);
        let engine = plugin_engine(&plugin);
        engine.on_membership(&Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
        plugin.warm().expect("it warms");
        let warmed = plugin.stats().observed;
        engine.on_membership(&Membership::left(WorkerId(100), &models));
        engine.on_membership(&Membership::Relabelled(WorkerId(100)));
        // The guest adds one per model name and one for the following relabelling.
        let picked = own_pick(&plugin, &engine);
        let stats = plugin.stats();
        assert_eq!(picked, Some(103), "{world}: {stats:?}");
        assert_eq!(stats.observed - warmed, 2, "{world}: {stats:?}");
        assert_eq!(stats.traps, 0, "{world}: {stats:?}");
    }
}

#[test]
fn an_instance_that_hears_a_snapshot_for_what_it_missed_hears_no_left_word() {
    use smg_grand_central::tracking::Membership;
    let models = ["m-chat".to_owned(), "m-embed".to_owned()];
    let runtime = runtime();
    let plugin = load(&runtime, "behind", guest::record_guest(), mode::COUNT_LEFT);
    let engine = plugin_engine(&plugin);
    engine.on_membership(&Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
    plugin.warm().expect("it warms");
    let warmed = plugin.stats().observed;
    engine.on_membership(&Membership::left(WorkerId(100), &models));
    // The feed keeps `FEED_CHANGES` (64) changes: with the left word, these 64 resizes make 65.
    for _ in 0..64 {
        engine.on_membership(&Membership::Resized(WorkerId(101)));
    }
    let picked = own_pick(&plugin, &engine);
    let stats = plugin.stats();
    assert_eq!(picked, Some(100), "no name was counted: {stats:?}");
    assert_eq!(stats.observed - warmed, 1, "one snapshot: {stats:?}");
}

#[cfg(feature = "in-process")]
#[test]
fn a_shared_wasm_plugin_across_live_and_copies_keeps_its_full_feed_budget() {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        stages::StageRegistry,
        tracking::Membership,
    };

    let models = ["m-chat".to_owned(), "m-embed".to_owned()];
    let runtime = runtime();
    let plugin = load(
        &runtime,
        "shared-wasm",
        guest::record_guest(),
        mode::COUNT_LEFT,
    );
    let mut catalog = StageRegistry::builtin().holding_labels().sending_copies();
    catalog.plugin(&plugin).expect("register wasm plugin");

    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "plugins": { "shared-wasm": {} },
            "profiles": { "p": { "pick": "shared-wasm" } },
            "bindings": [{
                "match": { "model": "*" },
                "profile": "p",
                "shadow": { "percent": 100 }
            }]
        }"#,
    )
    .expect("valid shadow spec");
    let live = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid live spec");
    let copies_doc = doc.for_copies().expect("shadow binding yields copies spec");
    let copies = live.copies_validator()(&copies_doc, &catalog, &[]).expect("valid copies spec");

    let tell = |change: &Membership<'_>| {
        live.engine().on_membership(change);
        copies.engine().on_membership(change);
    };
    tell(&Membership::Snapshot(&[WorkerId(100), WorkerId(101)]));
    plugin.warm().expect("it warms");
    let warmed = plugin.stats().observed;

    // 41 changes fit in FEED_CHANGES (64) when delivered once, but would overflow (82 > 64) if doubled.
    tell(&Membership::left(WorkerId(100), &models));
    for _ in 0..40 {
        tell(&Membership::Resized(WorkerId(101)));
    }
    let picked = own_pick(&plugin, live.engine());
    let stats = plugin.stats();
    assert_eq!(
        picked,
        Some(102),
        "left event must survive without snapshot fallback: {stats:?}"
    );
    assert_eq!(
        stats.observed - warmed,
        41,
        "incremental delivery without duplication: {stats:?}"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn a_plugin_hears_a_lease_to_its_end_across_a_document_that_builds_its_stage_anew() {
    use std::time::Instant;

    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            Candidate, InProcess, LendsLists, LentList, ListCell, Request, RequestMaker, Scorer,
            TieBand, WorkerLists,
        },
        plugins::shared::PluginScorer,
        stages::StageRegistry,
        store::GatewayId,
        tracking::{DecisionGuard, ReleaseReason},
    };
    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    #[derive(Debug)]
    struct Counts(Arc<AtomicU64>);

    impl Lifecycle for Counts {
        fn on_decision_issued(&self, _: &Lease, _: &Decision) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }

        fn on_dispatched(&self, _: &Lease, _: &Target, _: Side, _: u32) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }

        fn on_released(&self, _: &Lease, _: ReleaseReason) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }

        fn hears(&self) -> EventSet {
            EventSet::LEASE
        }
    }

    impl Scorer for Counts {
        fn name(&self) -> &'static str {
            "counts"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }
    }

    struct Asks<'a> {
        request: Request<'a>,
        members: LentList<'a>,
    }

    impl RequestMaker for Asks<'_> {
        fn model(&self) -> &str {
            "m"
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.request
        }
    }

    impl LendsLists for Asks<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Single(self.members)
        }
    }

    let runtime = runtime();
    let list: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), "m"))
        .collect();
    let named = r#""score":["hears"],"pick":"best""#;
    let first = format!(r#""profiles":{{"p":{{{named}}}}}"#);
    let anew = format!(r#""profiles":{{"p":{{"filter":["healthy"],{named}}}}}"#);
    let elsewhere = format!(r#""profiles":{{"q":{{{named}}}}}"#);
    let unnamed = r#""profiles":{"p":{"pick":"round-robin"}}"#.to_owned();
    let viewed = format!(r#""view":{{"max_block_hashes":512}},{first}"#);
    let signalled = format!(r#""signals":{{"free":{{"unit":"blocks"}}}},{first}"#);
    let arms: [(&[&String], bool, u64); 9] = [
        (&[&anew], false, 2),
        (&[&anew, &anew], false, 2),
        (&[&anew, &first], false, 2),
        (&[&elsewhere], false, 2),
        (&[&viewed], false, 2),
        (&[&signalled], false, 2),
        (&[&unnamed], false, 0),
        (&[&unnamed, &first], false, 0),
        (&[&anew], true, 0),
    ];
    for (later, takes, heard) in arms {
        let hears = load(
            &runtime,
            "hears",
            guest::record_guest(),
            mode::LEAST_IN_FLIGHT,
        );
        let calls = Arc::new(AtomicU64::new(0));
        let (plugin, counted) = (Arc::clone(&hears), Arc::clone(&calls));
        let scorer = move || -> Box<dyn Scorer> {
            let fallback: Box<dyn Scorer> = Box::new(Counts(Arc::clone(&counted)));
            Box::new(PluginScorer::new(plugin.bind(), Some(fallback)))
        };
        let mut stages = StageRegistry::builtin();
        let free = stages.scorer("hears", scorer);
        free.expect("a free name, the stage's own");
        let applied = |stages: &StageRegistry, generation: usize, members: &str| {
            let head = r#""apiVersion":"smg.policy/v1""#;
            let text = format!(r#"{{{head},"generation":{generation},{members}}}"#);
            let document: PolicySpec = serde_json::from_str(&text).expect("a well-formed document");
            let spec = AppliedSpec::validate_in(&document, stages, &[]);
            spec.expect("the table holds the stage")
        };

        let host = InProcess::new(applied(&stages, 1, &first));
        let cell = ListCell::default();
        let asks = Asks {
            request: Request::of(b"request", facts(1)),
            members: LentList::of(&list, &cell),
        };
        let held = DecisionGuard::decide_under(&host, GatewayId::LOCAL, &asks, Instant::now());
        let mut held = held.expect("a decision");
        let issued = (hears.stats().observed, calls.load(Ordering::Relaxed));
        assert_eq!(issued, (1, 1), "{later:?}: the lease's issue");

        if takes {
            let more = || -> Box<dyn Scorer> { Box::new(Counts(Arc::default())) };
            let free = stages.scorer("counts", more);
            free.expect("a free name, the stage's own");
        }
        for (at, members) in later.iter().enumerate() {
            let applied = host.apply(applied(&stages, at + 2, members));
            applied.expect("a number above the standing one");
        }
        assert!(held.take(0).is_some(), "{later:?}: the first target");
        held.dispatched(Instant::now());
        drop(held);
        assert_eq!(
            hears.stats().observed - 1,
            heard,
            "{later:?}: the lease's words behind the documents"
        );
        let told = calls.load(Ordering::Relaxed);
        assert_eq!(
            told, 1,
            "{later:?}: no fallback built since hears the lease"
        );
    }
}

#[test]
fn wasm_plugin_dispatched_only_sizes_prefill_sends() {
    use smg_grand_central::{
        document::{Needs, PolicySpec},
        stages::StageRegistry,
    };

    let runtime = runtime();
    let mut sized = Needs::default();
    sized.prompt_size = true;

    let check = |name: &'static str, observes: EventSet, prefill: &str, decode: &str| {
        let mut cfg = spec(name, guest::record_guest(), mode::LEAST_IN_FLIGHT);
        cfg.needs = sized;
        cfg.observes = observes;
        let plugin = loaded(&runtime, cfg);
        let mut stages = StageRegistry::builtin();
        stages.plugin(&plugin).expect("a free name");
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plugins":{{"{name}":{{}}}},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","{name}"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"score":["{name}"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
        doc.validate_in(&stages, &[])
            .expect("spec validates")
            .sizes_prefill_sends()
    };

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        assert!(
            check(
                "wasm-dispatched",
                EventSet::of([EventKind::Dispatched]),
                prefill,
                decode
            ),
            "Wasm plugin marshals sized lease on Dispatched ({prefill}, {decode})"
        );
        assert!(
            !check(
                "wasm-signal",
                EventSet::of([EventKind::Signal]),
                prefill,
                decode
            ),
            "Wasm signal-only plugin must not size prefill sends ({prefill}, {decode})"
        );
    }
}

#[test]
fn wasm_direct_filter_only_does_not_size_prefill_sends() {
    use smg_grand_central::{
        document::PolicySpec, engine::Filter, plugins::wasm::WasmFilter, stages::StageRegistry,
    };

    let runtime = runtime();
    let mut cfg = spec("adapter", guest::record_guest(), mode::KEEP_EVEN);
    cfg.needs.prompt_size = true;
    cfg.observes = EventSet::of([EventKind::Issued]);
    let plugin = loaded(&runtime, cfg);

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        let mut stages = StageRegistry::builtin();
        stages
            .filter("adapter", {
                let plugin = Arc::clone(&plugin);
                move || -> Box<dyn Filter> { Box::new(WasmFilter::new(plugin.bind(), None)) }
            })
            .expect("a free name");
        let filter_only = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","adapter"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"pick":"round-robin"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&filter_only).expect("valid policy spec");
        assert!(
            !doc.validate_in(&stages, &[])
                .expect("spec validates")
                .sizes_prefill_sends(),
            "direct WasmFilter alone must not size prefill sends ({prefill}, {decode})"
        );

        let mut stages = StageRegistry::builtin();
        stages.plugin(&plugin).expect("a free name");
        let with_scorer = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plugins":{{"adapter":{{}}}},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","adapter"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"score":["adapter"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&with_scorer).expect("valid policy spec");
        assert!(
            doc.validate_in(&stages, &[])
                .expect("spec validates")
                .sizes_prefill_sends(),
            "WasmFilter paired with WasmScorer on same plugin must size prefill sends ({prefill}, {decode})"
        );
    }
}

#[test]
fn wasm_wrapped_scorer_sizes_direct_filter_prefill_sends() {
    use smg_grand_central::{
        document::{Needs, PolicySpec},
        engine::{Candidate, Pick, Scorer, TieBand},
        plugins::wasm::{WasmFilter, WasmScorer},
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct HostWrapper(WasmScorer);

    impl Lifecycle for HostWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn hears(&self) -> EventSet {
            self.0.hears()
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.0.lasting_part()
        }
    }

    impl Scorer for HostWrapper {
        fn name(&self) -> &'static str {
            "wrapped-adapter"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    let runtime = runtime();
    let mut cfg = spec("adapter", guest::record_guest(), mode::KEEP_EVEN);
    cfg.needs.prompt_size = true;
    cfg.observes = EventSet::of([EventKind::Issued]);
    let plugin = loaded(&runtime, cfg);

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        let mut stages = StageRegistry::builtin();
        stages
            .filter_with("adapter", {
                let plugin = Arc::clone(&plugin);
                move |_| Ok(Box::new(WasmFilter::new(plugin.bind(), None)))
            })
            .expect("a free name");
        stages
            .scorer_with("wrapped-adapter", {
                let plugin = Arc::clone(&plugin);
                move |_| Ok(Box::new(HostWrapper(WasmScorer::new(plugin.bind(), None))))
            })
            .expect("a free name");
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","adapter"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"score":["wrapped-adapter"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
        let engine = doc.validate_in(&stages, &[]).expect("spec validates");
        assert!(
            engine.sizes_prefill_sends(),
            "host wrapper delegating WasmScorer lifecycle must size prefill sends ({prefill}, {decode})"
        );
        let before = plugin.stats().observed;
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(plugin.stats().observed - before, 1);
    }
}

#[cfg(feature = "in-process")]
#[test]
fn wasm_reload_rebuilds_decode_profile_when_cached_fallback_stops_forwarding() {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{InProcess, Pick},
        plugins::wasm::{WasmFilter, WasmScorer},
        stages::StageRegistry,
    };

    let runtime = runtime();
    let mut cfg_a = spec("plugin_a", guest::record_guest(), mode::KEEP_EVEN);
    cfg_a.needs.prompt_size = true;
    cfg_a.observes = EventSet::of([EventKind::Issued]);
    let plugin_a = loaded(&runtime, cfg_a);
    let cached_a = plugin_a.bind();

    let mut cfg_b = spec("plugin_b", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    cfg_b.observes = EventSet::of([EventKind::Issued]);
    let plugin_b = loaded(&runtime, cfg_b);

    let mut stages = StageRegistry::builtin();
    stages
        .filter_with("plugin_a", {
            let cached_a = Arc::clone(&cached_a);
            move |_| Ok(Box::new(WasmFilter::new(Arc::clone(&cached_a), None)))
        })
        .expect("a free name");
    stages
        .scorer_with("plugin_b", {
            let plugin_b = Arc::clone(&plugin_b);
            let cached_a = Arc::clone(&cached_a);
            move |_| {
                let fallback = Box::new(WasmScorer::new(Arc::clone(&cached_a), None));
                Ok(Box::new(WasmScorer::new(plugin_b.bind(), Some(fallback))))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "a_prefill":{{"filter":["healthy","plugin_a"],"pick":"round-robin"}},
                    "z_decode":{{"filter":["healthy"],"score":["plugin_b"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        ))
        .expect("valid policy spec")
    };

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &stages, &[]).expect("gen 1 validates");
    let host = InProcess::new(gen1);
    assert!(host.spec().engine().sizes_prefill_sends());
    host.spec()
        .engine()
        .on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(plugin_a.stats().observed, 1);
    assert_eq!(plugin_b.stats().observed, 1);

    let gen2 = AppliedSpec::validate_in(&doc_of(2), &stages, &[]).expect("gen 2 validates");
    host.apply(gen2).expect("gen 2 applies");
    assert!(!host.spec().engine().sizes_prefill_sends());
    host.spec()
        .engine()
        .on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(
        plugin_a.stats().observed,
        1,
        "gen 2 must not retain old decode scorer forwarding to plugin_a"
    );
    assert_eq!(plugin_b.stats().observed, 2);
}

#[cfg(feature = "in-process")]
#[test]
fn wasm_quiet_scorer_replacing_fallback_does_not_carry_in_flight_leases() {
    use std::{sync::atomic::AtomicBool, time::Instant};

    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            InProcess, LendsLists, LentList, ListCell, PairAdmission, PairLists, PartnerClasses,
            Phase, Request, RequestMaker, Scorer, WorkerLists,
        },
        plugins::wasm::{WasmFilter, WasmScorer},
        stages::StageRegistry,
        store::GatewayId,
        tracking::DecisionGuard,
    };
    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    #[derive(Debug)]
    struct Open;

    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    struct Asks<'a> {
        request: Request<'a>,
        prefill: LentList<'a>,
        decode: LentList<'a>,
        classes: &'a PartnerClasses,
    }

    impl RequestMaker for Asks<'_> {
        fn model(&self) -> &str {
            "m"
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.request
        }
    }

    impl LendsLists for Asks<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Pair(PairLists::of(
                self.prefill,
                self.decode,
                self.classes,
                &Open,
            ))
        }
    }

    let runtime = runtime();
    let mut cfg_quiet = spec("quiet_outer", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    cfg_quiet.observes = EventSet::NONE;
    let quiet = loaded(&runtime, cfg_quiet);

    let lease_events = EventSet::LEASE;
    let mut cfg_a = spec("plugin_a", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    cfg_a.needs.prompt_size = true;
    cfg_a.observes = lease_events;
    let plugin_a = loaded(&runtime, cfg_a);

    let mut cfg_b = spec("plugin_b", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    cfg_b.needs.prompt_size = true;
    cfg_b.observes = lease_events;
    let plugin_b = loaded(&runtime, cfg_b);

    let use_b = Arc::new(AtomicBool::new(false));
    let mut stages = StageRegistry::builtin();
    stages
        .filter_with("plugin_a", {
            let plugin_a = Arc::clone(&plugin_a);
            move |_| Ok(Box::new(WasmFilter::new(plugin_a.bind(), None)))
        })
        .expect("a free name");
    stages
        .filter_with("plugin_b", {
            let plugin_b = Arc::clone(&plugin_b);
            move |_| Ok(Box::new(WasmFilter::new(plugin_b.bind(), None)))
        })
        .expect("a free name");
    stages
        .scorer_with("quiet_outer", {
            let quiet = Arc::clone(&quiet);
            let plugin_a = Arc::clone(&plugin_a);
            let plugin_b = Arc::clone(&plugin_b);
            let use_b = Arc::clone(&use_b);
            move |_| {
                let fallback: Box<dyn Scorer> = if use_b.load(Ordering::Relaxed) {
                    Box::new(WasmScorer::new(plugin_b.bind(), None))
                } else {
                    Box::new(WasmScorer::new(plugin_a.bind(), None))
                };
                Ok(Box::new(WasmScorer::new(quiet.bind(), Some(fallback))))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64, filter: &str| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "a_prefill":{{"filter":["healthy","{filter}"],"pick":"round-robin"}},
                    "z_decode":{{"filter":["healthy"],"score":["quiet_outer"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        ))
        .expect("valid policy spec")
    };

    let prefills: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://prefill-{at}:8000"), "m"))
        .collect();
    let decodes: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://decode-{at}:8000"), "m"))
        .collect();
    let classes = PartnerClasses::number(2, [&[0, 1][..], &[0, 1][..]]);
    let gen1 =
        AppliedSpec::validate_in(&doc_of(1, "plugin_a"), &stages, &[]).expect("gen 1 validates");
    assert!(
        !AppliedSpec::validate_in(&doc_of(1, "plugin_b"), &stages, &[])
            .expect("mismatched prefill filter validates")
            .engine()
            .sizes_prefill_sends(),
        "prefill sizing must depend on matching the forwarded fallback's shared prefill filter"
    );
    let host = InProcess::new(gen1);
    assert!(
        host.spec().engine().sizes_prefill_sends(),
        "gen 1 must size prefill sends via fallback A"
    );

    let prefill_cell = ListCell::default();
    let decode_cell = ListCell::default();
    let mut req_facts = facts(1);
    req_facts.phase = Phase::Prefill;
    let asks = Asks {
        request: Request::of(b"request", req_facts),
        prefill: LentList::of(&prefills, &prefill_cell),
        decode: LentList::of(&decodes, &decode_cell),
        classes: &classes,
    };
    let mut held = DecisionGuard::decide_under(&host, GatewayId::LOCAL, &asks, Instant::now())
        .expect("a decision");
    let held_released = DecisionGuard::decide_under(&host, GatewayId::LOCAL, &asks, Instant::now())
        .expect("second decision");
    assert_eq!(plugin_a.stats().observed, 4);
    assert_eq!(plugin_b.stats().observed, 0);

    use_b.store(true, Ordering::Relaxed);
    let gen2 =
        AppliedSpec::validate_in(&doc_of(2, "plugin_b"), &stages, &[]).expect("gen 2 validates");
    assert!(
        !AppliedSpec::validate_in(&doc_of(2, "plugin_a"), &stages, &[])
            .expect("mismatched gen 2 prefill filter validates")
            .engine()
            .sizes_prefill_sends(),
        "gen 2 prefill sizing must depend on matching fallback B's shared prefill filter"
    );
    host.apply(gen2).expect("gen 2 applies");
    assert!(
        host.spec().engine().sizes_prefill_sends(),
        "gen 2 must size prefill sends via fallback B"
    );

    assert!(held.take(0).is_some());
    held.dispatched(Instant::now());
    assert!(held.take_decode(0).is_some());
    held.dispatched_decode(Instant::now());
    drop(held);
    drop(held_released);
    assert_eq!(
        plugin_b.stats().observed,
        0,
        "replacement fallback B must not receive A's in-flight dispatch, completion, or release events"
    );

    let mut held2 = DecisionGuard::decide_under(&host, GatewayId::LOCAL, &asks, Instant::now())
        .expect("gen 2 decision");
    assert!(held2.take(0).is_some());
    held2.dispatched(Instant::now());
    assert!(held2.take_decode(0).is_some());
    held2.dispatched_decode(Instant::now());
    drop(held2);
    assert_eq!(plugin_b.stats().observed, 6);
}

#[test]
fn wasm_disjoint_wrapper_does_not_size_prefill_sends() {
    use smg_grand_central::{
        document::{Needs, PolicySpec},
        engine::{Candidate, Pick, Scorer, TieBand},
        plugins::wasm::{WasmFilter, WasmScorer},
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct DispatchedWrapper(WasmScorer);

    impl Lifecycle for DispatchedWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
            self.0.on_dispatched(lease, target, side, since_micros);
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Dispatched])
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.0.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(
                &self.0,
                EventSet::of([EventKind::Issued, EventKind::Dispatched]),
            );
        }
    }

    impl Scorer for DispatchedWrapper {
        fn name(&self) -> &'static str {
            "dispatched-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    let runtime = runtime();
    let check = |observes: EventSet| {
        let mut cfg = spec("adapter", guest::record_guest(), mode::KEEP_EVEN);
        cfg.needs.prompt_size = true;
        cfg.observes = observes;
        let plugin = loaded(&runtime, cfg);
        let mut stages = StageRegistry::builtin();
        stages
            .filter_with("adapter", {
                let plugin = Arc::clone(&plugin);
                move |_| Ok(Box::new(WasmFilter::new(plugin.bind(), None)))
            })
            .expect("a free name");
        stages
            .scorer_with("dispatched-wrapper", {
                let plugin = Arc::clone(&plugin);
                move |_| {
                    Ok(Box::new(DispatchedWrapper(WasmScorer::new(
                        plugin.bind(),
                        None,
                    ))))
                }
            })
            .expect("a free name");
        let json = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{
                "a_prefill":{"filter":["healthy","adapter"],"pick":"round-robin"},
                "z_decode":{"filter":["healthy"],"score":["dispatched-wrapper"],"pick":"best"},
                "plain":{"filter":["healthy"],"pick":"round-robin"}
            },
            "bindings":[
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
                {"match":{"model":"*"},"profile":"plain"}
            ]}"#;
        let doc: PolicySpec = serde_json::from_str(json).expect("valid policy spec");
        let engine = doc.validate_in(&stages, &[]).expect("spec validates");
        let sizes = engine.sizes_prefill_sends();
        let before = plugin.stats().observed;
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 0);
        (sizes, plugin.stats().observed - before)
    };

    assert_eq!(
        check(EventSet::of([EventKind::Issued])),
        (false, 0),
        "Dispatched-only wrapper over Issued-only WASM plugin must neither deliver nor size"
    );
    assert_eq!(
        check(EventSet::of([EventKind::Dispatched])),
        (true, 1),
        "Dispatched-only wrapper over Dispatched-only WASM plugin must deliver and size"
    );
}

#[test]
fn wasm_wrapped_quiet_scorer_with_fallback_sizes_prefill_sends() {
    use smg_grand_central::{
        document::{Needs, PolicySpec},
        engine::{Candidate, Pick, Scorer, TieBand},
        plugins::wasm::{WasmFilter, WasmScorer},
        stages::StageRegistry,
    };

    #[derive(Debug)]
    struct HostWrapper(WasmScorer);

    impl Lifecycle for HostWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn hears(&self) -> EventSet {
            self.0.hears()
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.0.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.0, EventSet::ALL);
        }
    }

    impl Scorer for HostWrapper {
        fn name(&self) -> &'static str {
            "wrapped-quiet"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    let runtime = runtime();
    let mut cfg_quiet = spec("quiet", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    cfg_quiet.observes = EventSet::NONE;
    let quiet = loaded(&runtime, cfg_quiet);

    let mut cfg_a = spec("plugin_a", guest::record_guest(), mode::KEEP_EVEN);
    cfg_a.needs.prompt_size = true;
    cfg_a.observes = EventSet::of([EventKind::Issued]);
    let plugin_a = loaded(&runtime, cfg_a);

    let probe = HostWrapper(WasmScorer::new(
        quiet.bind(),
        Some(Box::new(WasmScorer::new(plugin_a.bind(), None))),
    ));
    assert!(
        probe.lasting_part().is_none(),
        "host wrapper over quiet WasmScorer must keep lasting_part primary-only"
    );

    for (prefill, decode) in [("a_prefill", "z_decode"), ("z_prefill", "a_decode")] {
        let mut stages = StageRegistry::builtin();
        stages
            .filter_with("plugin_a", {
                let plugin_a = Arc::clone(&plugin_a);
                move |_| Ok(Box::new(WasmFilter::new(plugin_a.bind(), None)))
            })
            .expect("a free name");
        stages
            .scorer_with("wrapped-quiet", {
                let quiet = Arc::clone(&quiet);
                let plugin_a = Arc::clone(&plugin_a);
                move |_| {
                    let fallback = Box::new(WasmScorer::new(plugin_a.bind(), None));
                    Ok(Box::new(HostWrapper(WasmScorer::new(
                        quiet.bind(),
                        Some(fallback),
                    ))))
                }
            })
            .expect("a free name");
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "{prefill}":{{"filter":["healthy","plugin_a"],"pick":"round-robin"}},
                    "{decode}":{{"filter":["healthy"],"score":["wrapped-quiet"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"{decode}"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        );
        let doc: PolicySpec = serde_json::from_str(&json).expect("valid policy spec");
        let engine = doc.validate_in(&stages, &[]).expect("spec validates");
        let before = plugin_a.stats().observed;
        engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
        assert_eq!(plugin_a.stats().observed - before, 1);
        assert!(
            engine.sizes_prefill_sends(),
            "host wrapper over quiet WasmScorer with Issued fallback A must size prefill sends ({prefill}, {decode})"
        );
    }
}

#[cfg(feature = "in-process")]
#[test]
fn wasm_reload_rebuilds_profile_when_dispatched_wrapper_replaced_by_bare_scorer() {
    use std::sync::atomic::AtomicBool;

    use smg_grand_central::{
        document::{AppliedSpec, Needs, PolicySpec},
        engine::{Candidate, InProcess, Scorer, TieBand},
        plugins::wasm::{WasmFilter, WasmScorer},
        stages::StageRegistry,
        tracking::ReleaseReason,
    };

    #[derive(Debug)]
    struct DispatchedWrapper(WasmScorer);

    impl Lifecycle for DispatchedWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.0.on_decision_issued(lease, decision);
        }

        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
            self.0.on_dispatched(lease, target, side, since_micros);
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Dispatched])
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.0.lasting_part()
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(
                &self.0,
                EventSet::of([EventKind::Issued, EventKind::Dispatched]),
            );
        }
    }

    impl Scorer for DispatchedWrapper {
        fn name(&self) -> &'static str {
            "dispatched-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    let runtime = runtime();
    let mut cfg_a = spec("plugin_a", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    cfg_a.observes = EventSet::of([EventKind::Dispatched, EventKind::Released]);
    let plugin_a = loaded(&runtime, cfg_a);

    let mut cfg_b = spec("plugin_b", guest::record_guest(), mode::KEEP_EVEN);
    cfg_b.needs.prompt_size = true;
    cfg_b.observes = EventSet::of([EventKind::Released]);
    let plugin_b = loaded(&runtime, cfg_b);

    let bare = Arc::new(AtomicBool::new(false));
    let mut stages = StageRegistry::builtin();
    stages
        .filter_with("plugin_b", {
            let plugin_b = Arc::clone(&plugin_b);
            move |_| Ok(Box::new(WasmFilter::new(plugin_b.bind(), None)))
        })
        .expect("a free name");
    stages
        .scorer_with("plugin_a", {
            let plugin_a = Arc::clone(&plugin_a);
            let plugin_b = Arc::clone(&plugin_b);
            let bare = Arc::clone(&bare);
            move |_| {
                let inner = WasmScorer::new(plugin_b.bind(), None);
                let fallback: Box<dyn Scorer> = if bare.load(Ordering::Relaxed) {
                    Box::new(inner)
                } else {
                    Box::new(DispatchedWrapper(inner))
                };
                Ok(Box::new(WasmScorer::new(plugin_a.bind(), Some(fallback))))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "a_prefill":{{"filter":["healthy","plugin_b"],"pick":"round-robin"}},
                    "z_decode":{{"filter":["healthy"],"score":["plugin_a"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        ))
        .expect("valid policy spec")
    };

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &stages, &[]).expect("gen 1 validates");
    let host = InProcess::new(gen1);
    let gen1_sizes = host.spec().engine().sizes_prefill_sends();
    host.spec()
        .engine()
        .on_released(&Lease::default(), ReleaseReason::ClientGone);
    assert_eq!(plugin_a.stats().observed, 1);
    assert_eq!(plugin_b.stats().observed, 0);

    bare.store(true, Ordering::Relaxed);
    let gen2 = AppliedSpec::validate_in(&doc_of(2), &stages, &[]).expect("gen 2 validates");
    host.apply(gen2).expect("gen 2 applies");
    host.spec()
        .engine()
        .on_released(&Lease::default(), ReleaseReason::ClientGone);
    assert_eq!(plugin_a.stats().observed, 2);
    assert_eq!(
        plugin_b.stats().observed,
        1,
        "gen 2 must rebuild profile so bare WasmScorer(B) receives Released"
    );
    assert!(
        !gen1_sizes,
        "DispatchedWrapper drops Released so gen 1 must not size prefill sends"
    );
    assert!(host.spec().engine().sizes_prefill_sends());

    bare.store(false, Ordering::Relaxed);
    let gen3 = AppliedSpec::validate_in(&doc_of(3), &stages, &[]).expect("gen 3 validates");
    host.apply(gen3).expect("gen 3 applies");
    assert!(!host.spec().engine().sizes_prefill_sends());
    host.spec()
        .engine()
        .on_released(&Lease::default(), ReleaseReason::ClientGone);
    assert_eq!(plugin_a.stats().observed, 3);
    assert_eq!(
        plugin_b.stats().observed,
        1,
        "gen 3 must rebuild profile when DispatchedWrapper replaces bare WasmScorer(B)"
    );
}

#[test]
fn wasm_deep_fallback_chain_sizes_prefill_sends() {
    use smg_grand_central::{
        document::PolicySpec,
        engine::{Pick, Scorer},
        plugins::wasm::{WasmFilter, WasmScorer},
        stages::StageRegistry,
    };

    const NESTED: usize = 20;

    let runtime = runtime();
    let mut cfg_quiet = spec("quiet", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    cfg_quiet.observes = EventSet::NONE;
    let quiet = loaded(&runtime, cfg_quiet);

    let mut cfg_a = spec("plugin_a", guest::record_guest(), mode::KEEP_EVEN);
    cfg_a.needs.prompt_size = true;
    cfg_a.observes = EventSet::of([EventKind::Issued]);
    let plugin_a = loaded(&runtime, cfg_a);

    let mut cfg_other = spec("plugin_other", guest::record_guest(), mode::KEEP_EVEN);
    cfg_other.needs.prompt_size = true;
    cfg_other.observes = EventSet::of([EventKind::Issued]);
    let plugin_other = loaded(&runtime, cfg_other);

    let mut stages = StageRegistry::builtin();
    stages
        .filter_with("plugin_a", {
            let plugin_a = Arc::clone(&plugin_a);
            move |_| Ok(Box::new(WasmFilter::new(plugin_a.bind(), None)))
        })
        .expect("a free name");
    stages
        .filter_with("plugin_other", {
            let plugin_other = Arc::clone(&plugin_other);
            move |_| Ok(Box::new(WasmFilter::new(plugin_other.bind(), None)))
        })
        .expect("a free name");
    stages
        .scorer_with("quiet", {
            let quiet = Arc::clone(&quiet);
            let plugin_a = Arc::clone(&plugin_a);
            move |_| {
                let mut chain: Box<dyn Scorer> = Box::new(WasmScorer::new(plugin_a.bind(), None));
                for _ in 0..NESTED {
                    chain = Box::new(WasmScorer::new(quiet.bind(), Some(chain)));
                }
                Ok(chain)
            }
        })
        .expect("a free name");

    let doc_of = |filter: &str| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "a_prefill":{{"filter":["healthy","{filter}"],"pick":"round-robin"}},
                    "z_decode":{{"filter":["healthy"],"score":["quiet"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        ))
        .expect("valid policy spec")
    };

    let engine = doc_of("plugin_a")
        .validate_in(&stages, &[])
        .expect("spec validates");
    let before = plugin_a.stats().observed;
    engine.on_decision_issued(&Lease::default(), &Decision::Pick(Pick::default()));
    assert_eq!(plugin_a.stats().observed - before, 1);
    assert!(
        engine.sizes_prefill_sends(),
        "WasmScorer behind {NESTED} nested quiet fallbacks must size prefill sends"
    );

    let unmatched = doc_of("plugin_other")
        .validate_in(&stages, &[])
        .expect("spec validates");
    assert!(
        !unmatched.sizes_prefill_sends(),
        "mismatched prefill filter must not size prefill sends"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn wasm_reload_rebuilds_profile_when_membership_only_fallback_replaces_plugin() {
    use std::{sync::atomic::AtomicBool, time::Instant};

    use smg_grand_central::{
        document::{AppliedSpec, Needs, PolicySpec},
        engine::{
            Candidate, InProcess, LendsLists, LentList, ListCell, PairAdmission, PairLists,
            PartnerClasses, Phase, Request, RequestMaker, Scorer, TieBand, WorkerLists,
        },
        plugins::wasm::{WasmFilter, WasmScorer},
        stages::StageRegistry,
        store::GatewayId,
        tracking::{DecisionGuard, Membership},
    };
    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    #[derive(Debug)]
    struct Open;

    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    struct Asks<'a> {
        request: Request<'a>,
        prefill: LentList<'a>,
        decode: LentList<'a>,
        classes: &'a PartnerClasses,
    }

    impl RequestMaker for Asks<'_> {
        fn model(&self) -> &str {
            "m"
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            self.request
        }
    }

    impl LendsLists for Asks<'_> {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::Pair(PairLists::of(
                self.prefill,
                self.decode,
                self.classes,
                &Open,
            ))
        }
    }

    #[derive(Debug)]
    struct MembershipOnlyWrapper(WasmScorer);

    impl Lifecycle for MembershipOnlyWrapper {
        fn on_membership(&self, change: &Membership<'_>) {
            self.0.on_membership(change);
        }

        fn hears(&self) -> EventSet {
            EventSet::NONE
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.0, EventSet::of([EventKind::Membership]));
        }
    }

    impl Scorer for MembershipOnlyWrapper {
        fn name(&self) -> &'static str {
            "membership-only-wrapper"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.0.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.0.needs()
        }
    }

    let runtime = runtime();
    let mut cfg_a = spec("plugin_a", guest::record_guest(), mode::LEAST_IN_FLIGHT);
    cfg_a.observes = EventSet::of([EventKind::Issued]);
    let plugin_a = loaded(&runtime, cfg_a);

    let mut cfg_b = spec("shared_filter", guest::record_guest(), mode::KEEP_EVEN);
    cfg_b.needs.prompt_size = true;
    cfg_b.observes = EventSet::of([EventKind::Issued, EventKind::Membership]);
    let plugin_b = loaded(&runtime, cfg_b);
    warmed(&plugin_b);

    let mut cfg_c = spec("shared_filter", guest::record_guest(), mode::KEEP_EVEN);
    cfg_c.needs.prompt_size = true;
    cfg_c.observes = EventSet::of([EventKind::Issued, EventKind::Membership]);
    let plugin_c = loaded(&runtime, cfg_c);
    warmed(&plugin_c);

    let use_c = Arc::new(AtomicBool::new(false));
    let mut stages = StageRegistry::builtin();
    stages
        .filter_with("shared_filter", {
            let plugin_b = Arc::clone(&plugin_b);
            let plugin_c = Arc::clone(&plugin_c);
            let use_c = Arc::clone(&use_c);
            move |_| {
                let p = if use_c.load(Ordering::Relaxed) {
                    &plugin_c
                } else {
                    &plugin_b
                };
                Ok(Box::new(WasmFilter::new(p.bind(), None)))
            }
        })
        .expect("a free name");
    stages
        .scorer_with("plugin_a", {
            let plugin_a = Arc::clone(&plugin_a);
            let plugin_b = Arc::clone(&plugin_b);
            let plugin_c = Arc::clone(&plugin_c);
            let use_c = Arc::clone(&use_c);
            move |_| {
                let p = if use_c.load(Ordering::Relaxed) {
                    &plugin_c
                } else {
                    &plugin_b
                };
                let fallback: Box<dyn Scorer> =
                    Box::new(MembershipOnlyWrapper(WasmScorer::new(p.bind(), None)));
                Ok(Box::new(WasmScorer::new(plugin_a.bind(), Some(fallback))))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "plans":{{"pd-pair":{{"pairing":"lenient","decode":"with-prefill"}}}},
                "profiles":{{
                    "a_prefill":{{"filter":["healthy","shared_filter"],"pick":"round-robin"}},
                    "z_decode":{{"filter":["healthy"],"score":["plugin_a"],"pick":"best"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}}
                }},
                "bindings":[
                    {{"match":{{"model":"*"}},"plan":"pd-pair","profile":{{"prefill":"a_prefill","decode":"z_decode"}}}},
                    {{"match":{{"model":"*"}},"profile":"plain"}}
                ]}}"#
        ))
        .expect("valid policy spec")
    };

    let prefills: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://prefill-{at}:8000"), "m"))
        .collect();
    let decodes: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://decode-{at}:8000"), "m"))
        .collect();
    let classes = PartnerClasses::number(2, [&[0, 1][..], &[0, 1][..]]);
    let prefill_cell = ListCell::default();
    let decode_cell = ListCell::default();
    let mut req_facts = facts(1);
    req_facts.phase = Phase::Prefill;
    let asks = Asks {
        request: Request::of(b"request", req_facts),
        prefill: LentList::of(&prefills, &prefill_cell),
        decode: LentList::of(&decodes, &decode_cell),
        classes: &classes,
    };

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &stages, &[]).expect("gen 1 validates");
    let host = InProcess::new(gen1);
    assert!(
        !host.spec().engine().sizes_prefill_sends(),
        "Membership-only wrapper must not enable prefill prompt sizing"
    );
    let b_ans_before = plugin_b.stats().answered;
    let c_ans_before = plugin_c.stats().answered;
    let held1 = DecisionGuard::decide_under(&host, GatewayId::LOCAL, &asks, Instant::now())
        .expect("gen 1 pair decision");
    drop(held1);
    let gen1_calls = plugin_b.stats().answered - b_ans_before;
    assert!(
        gen1_calls > 0,
        "gen 1 prefill filter must answer via plugin B"
    );
    assert_eq!(plugin_c.stats().answered, c_ans_before);
    host.spec()
        .engine()
        .on_membership(&Membership::Added(WorkerId(1)));
    warmed(&plugin_b);
    warmed(&plugin_c);
    assert_eq!(plugin_b.stats().observed, 1);
    assert_eq!(plugin_c.stats().observed, 0);

    use_c.store(true, Ordering::Relaxed);
    let gen2 = AppliedSpec::validate_in(&doc_of(2), &stages, &[]).expect("gen 2 validates");
    host.apply(gen2).expect("gen 2 applies");
    assert!(
        !host.spec().engine().sizes_prefill_sends(),
        "Membership-only wrapper on gen 2 must not enable prefill prompt sizing"
    );
    host.spec()
        .engine()
        .on_membership(&Membership::Added(WorkerId(2)));
    warmed(&plugin_b);
    warmed(&plugin_c);
    assert_eq!(
        plugin_b.stats().observed,
        1,
        "gen 2 must stop delivering membership changes to replaced plugin B"
    );
    assert_eq!(
        plugin_c.stats().observed,
        1,
        "gen 2 must deliver membership changes to replacement plugin C"
    );
    let b_before_gen2 = plugin_b.stats().answered;
    let c_before_gen2 = plugin_c.stats().answered;
    let held2 = DecisionGuard::decide_under(&host, GatewayId::LOCAL, &asks, Instant::now())
        .expect("gen 2 pair decision");
    drop(held2);
    assert_eq!(
        plugin_b.stats().answered,
        b_before_gen2,
        "gen 2 prefill filter must not stay bound to replaced plugin B"
    );
    assert_eq!(
        plugin_c.stats().answered,
        c_before_gen2 + gen1_calls,
        "gen 2 prefill filter must answer through replacement plugin C"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn wasm_per_build_filter_load_preserves_profile_overrides_and_rebuilds_on_reload() {
    use std::sync::Mutex;

    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{InProcess, PlaceRequest, PublishedList, WorkerLists},
        plugins::wasm::WasmFilter,
        stages::StageRegistry,
    };
    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

    let runtime = runtime();
    let cfg = spec("fresh_filter", guest::record_guest(), mode::KEEP_EVEN);
    let built: Arc<Mutex<Vec<Arc<Plugin>>>> = Arc::new(Mutex::new(Vec::new()));
    let mut stages = StageRegistry::builtin().naming_profiles();
    stages
        .filter_with("fresh_filter", {
            let runtime = Arc::clone(&runtime);
            let cfg = cfg.clone();
            let built = Arc::clone(&built);
            move |_| {
                let plugin = loaded(&runtime, cfg.clone());
                let filter = WasmFilter::new(plugin.bind(), None);
                built.lock().expect("lock").push(plugin);
                Ok(Box::new(filter))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{
                    "filtered":{{"filter":["healthy","fresh_filter"],"pick":"round-robin"}},
                    "plain":{{"filter":["healthy"],"pick":"round-robin"}},
                    "alt":{{"filter":["healthy"],"pick":"passthrough"}}
                }},
                "bindings":[{{"match":{{"model":"*"}},"profile":"plain","override":"allowed"}}]}}"#
        ))
        .expect("valid policy spec")
    };

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &stages, &[]).expect("gen 1 validates");
    let gen1_base = Arc::clone(&built.lock().expect("lock")[0]);
    let host: &'static InProcess = Box::leak(Box::new(InProcess::new(gen1)));
    let workers: Arc<[Arc<dyn Worker>]> = (0..2)
        .map(|at| ready_worker(&format!("http://single-{at}:8000"), "m"))
        .collect();
    let list = PublishedList::new(workers);
    let req = PlaceRequest::of("m", WorkerLists::Single(list.lent()));

    let placed_alt = host
        .place_overriding(&req, b"alt")
        .expect("unrelated per-build filter must not disable override alt");
    assert_eq!(placed_alt.profile, "alt");
    drop(placed_alt);

    let b1_before = gen1_base.stats().answered;
    let placed_filtered = host
        .place_overriding(&req, b"filtered")
        .expect("override to filtered must stay alive");
    assert_eq!(placed_filtered.profile, "filtered");
    drop(placed_filtered);
    assert!(
        gen1_base.stats().answered > b1_before,
        "gen 1 override must share gen 1 base filter plugin instance"
    );

    let gen2_start = built.lock().expect("lock").len();
    let gen2 = AppliedSpec::validate_in(&doc_of(2), &stages, &[]).expect("gen 2 validates");
    let gen2_base = Arc::clone(&built.lock().expect("lock")[gen2_start]);
    host.apply(gen2).expect("gen 2 applies");

    let placed_alt_2 = host
        .place_overriding(&req, b"alt")
        .expect("override alt must stay alive after reload");
    assert_eq!(placed_alt_2.profile, "alt");
    drop(placed_alt_2);

    let b1_after_reload = gen1_base.stats().answered;
    let b2_before = gen2_base.stats().answered;
    let placed_filtered_2 = host
        .place_overriding(&req, b"filtered")
        .expect("override to filtered must stay alive after reload");
    assert_eq!(placed_filtered_2.profile, "filtered");
    drop(placed_filtered_2);
    assert_eq!(
        gen1_base.stats().answered,
        b1_after_reload,
        "cross-generation reload must not keep gen 1 filter plugin"
    );
    assert!(
        gen2_base.stats().answered > b2_before,
        "cross-generation reload must rebuild and share gen 2 base filter plugin"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn wasm_reload_rebuilds_when_wrapper_widens_forwarding_to_quiet_scorer_with_resident_work_fallback()
{
    use std::sync::atomic::AtomicBool;

    use smg_grand_central::{
        document::{AppliedSpec, Needs, PolicySpec},
        engine::{Candidate, DecisionScope, InProcess, LoadRow, Scorer, TieBand},
        plugins::wasm::WasmScorer,
        stages::{ResidentWork, StageRegistry},
    };

    #[derive(Debug)]
    struct WideningWrapper {
        inner: WasmScorer,
        forwarded: EventSet,
    }

    impl Lifecycle for WideningWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            if self.forwarded.contains(EventKind::Issued) {
                self.inner.on_decision_issued(lease, decision);
            }
        }

        fn on_dispatched(
            &self,
            lease: &Lease,
            target: &Target,
            side: Side,
            since_decision_micros: u32,
        ) {
            if self.forwarded.contains(EventKind::Dispatched) {
                self.inner
                    .on_dispatched(lease, target, side, since_decision_micros);
            }
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            to.stage(&self.inner, self.forwarded);
        }
    }

    impl Scorer for WideningWrapper {
        fn name(&self) -> &'static str {
            "wrapped-quiet-resident"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            self.inner.scope()
        }
    }

    let runtime = runtime();
    let mut cfg = spec("quiet", guest::record_guest(), mode::DECLINE_SCORE);
    cfg.observes = EventSet::NONE;
    let quiet = loaded(&runtime, cfg);

    let widened = Arc::new(AtomicBool::new(false));
    let mut stages = StageRegistry::builtin();
    stages
        .scorer_with("wrapped-quiet-resident", {
            let quiet = Arc::clone(&quiet);
            let widened = Arc::clone(&widened);
            move |_| {
                let forwarded = if widened.load(Ordering::Relaxed) {
                    EventSet::LEASE
                } else {
                    EventSet::of([EventKind::Issued])
                };
                Ok(Box::new(WideningWrapper {
                    inner: WasmScorer::new(quiet.bind(), Some(Box::new(ResidentWork::new(1_000)))),
                    forwarded,
                }))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["wrapped-quiet-resident"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };

    let candidate_of = |pos: u32, id: u64, resident_tokens: u32| -> Candidate {
        let mut c = Candidate::default();
        c.position = pos;
        c.id = WorkerId(id);
        c.health.healthy = true;
        c.load_sampled_at_micros = 1_000;
        let mut load = LoadRow::default();
        load.running = 1;
        load.resident_tokens = resident_tokens;
        load.resident_counted = true;
        c.load = Some(load);
        c
    };
    let candidates = [candidate_of(0, 100, 2_000), candidate_of(1, 101, 4_000)];
    let profile_of = |engine: &Engine| {
        engine
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let mut dispatch = Lease::default();
    dispatch.issued_micros = 2_000;
    dispatch.tokens = 1_500;
    let mut target0 = Target::default();
    target0.id = WorkerId(100);

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &stages, &[]).expect("gen 1 validates");
    let host = InProcess::new(gen1);
    let gen1_profile = profile_of(host.spec().engine());
    assert_eq!(
        pick_ids(&decide(host.spec().engine(), &candidates, 1))
            .first()
            .copied(),
        Some(100)
    );
    assert_eq!(
        quiet.stats().declined,
        1,
        "WideningWrapper must open the Wasm scope so mode::DECLINE_SCORE runs"
    );
    host.spec()
        .engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(
        pick_ids(&decide(host.spec().engine(), &candidates, 1))
            .first()
            .copied(),
        Some(100),
        "gen 1 wrapper suppresses Dispatched to ResidentWork fallback"
    );
    assert_eq!(quiet.stats().declined, 2);

    widened.store(true, Ordering::Relaxed);
    let gen2 = AppliedSpec::validate_in(&doc_of(2), &stages, &[]).expect("gen 2 validates");
    host.apply(gen2).expect("gen 2 applies");
    let gen2_profile = profile_of(host.spec().engine());
    assert!(
        !Arc::ptr_eq(&gen2_profile, &gen1_profile),
        "widening forwarding from Issued to LEASE on quiet WasmScorer with ResidentWork fallback must rebuild profile"
    );
    assert_eq!(
        pick_ids(&decide(host.spec().engine(), &candidates, 1))
            .first()
            .copied(),
        Some(100)
    );
    assert_eq!(quiet.stats().declined, 3);
    host.spec()
        .engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(
        pick_ids(&decide(host.spec().engine(), &candidates, 1))
            .first()
            .copied(),
        Some(101),
        "rebuilt gen 2 wrapper must deliver Dispatched so ResidentWork records dispatch credits"
    );
    assert_eq!(quiet.stats().declined, 4);

    let gen3 = AppliedSpec::validate_in(&doc_of(3), &stages, &[]).expect("gen 3 validates");
    host.apply(gen3).expect("gen 3 applies");
    let gen3_profile = profile_of(host.spec().engine());
    assert!(
        Arc::ptr_eq(&gen3_profile, &gen2_profile),
        "unchanged widened forwarding must keep profile on subsequent reload"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn wasm_reload_rebuilds_when_wrapper_switches_dispatched_from_lasting_part_to_full_scorer() {
    use std::sync::atomic::AtomicBool;

    use smg_grand_central::{
        document::{AppliedSpec, Needs, PolicySpec},
        engine::{Candidate, DecisionScope, InProcess, LoadRow, Scorer, TieBand},
        plugins::wasm::WasmScorer,
        stages::{ResidentWork, StageRegistry},
    };

    #[derive(Debug)]
    struct SplitToFullWrapper {
        inner: WasmScorer,
        full_dispatched: bool,
    }

    impl Lifecycle for SplitToFullWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn on_dispatched(
            &self,
            lease: &Lease,
            target: &Target,
            side: Side,
            since_decision_micros: u32,
        ) {
            if self.full_dispatched {
                self.inner
                    .on_dispatched(lease, target, side, since_decision_micros);
            } else if let Some(part) = self.inner.lasting_part() {
                part.on_dispatched(lease, target, side, since_decision_micros);
            }
        }

        fn hears(&self) -> EventSet {
            EventSet::of([EventKind::Issued, EventKind::Dispatched])
        }

        fn forwards_to<'a>(&'a self, to: &mut Forwarding<'a>) {
            if self.full_dispatched {
                to.stage(
                    &self.inner,
                    EventSet::of([EventKind::Issued, EventKind::Dispatched]),
                );
            } else {
                to.stage(&self.inner, EventSet::of([EventKind::Issued]));
                if let Some(part) = self.inner.lasting_part() {
                    to.stage(part, EventSet::of([EventKind::Dispatched]));
                }
            }
        }
    }

    impl Scorer for SplitToFullWrapper {
        fn name(&self) -> &'static str {
            "split-to-full-resident"
        }

        fn score(
            &self,
            facts: &RequestFacts<'_>,
            candidates: &[Candidate],
            kept: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            self.inner.score(facts, candidates, kept, out)
        }

        fn needs(&self) -> Needs {
            self.inner.needs()
        }

        fn scope(&self) -> Option<&dyn DecisionScope> {
            self.inner.scope()
        }
    }

    let runtime = runtime();
    let mut cfg = spec("observer", guest::record_guest(), mode::DECLINE_SCORE);
    cfg.observes = EventSet::of([EventKind::Issued, EventKind::Dispatched]);
    let observer = loaded(&runtime, cfg);

    let full_dispatched = Arc::new(AtomicBool::new(false));
    let mut stages = StageRegistry::builtin();
    stages
        .scorer_with("split-to-full-resident", {
            let observer = Arc::clone(&observer);
            let full_dispatched = Arc::clone(&full_dispatched);
            move |_| {
                Ok(Box::new(SplitToFullWrapper {
                    inner: WasmScorer::new(
                        observer.bind(),
                        Some(Box::new(ResidentWork::new(1_000))),
                    ),
                    full_dispatched: full_dispatched.load(Ordering::Relaxed),
                }))
            }
        })
        .expect("a free name");

    let doc_of = |generation: u64| -> PolicySpec {
        serde_json::from_str(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
                "profiles":{{"p":{{"filter":["healthy"],"score":["split-to-full-resident"],"pick":"best"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
        .expect("valid policy spec")
    };

    let candidate_of = |pos: u32, id: u64, resident_tokens: u32| -> Candidate {
        let mut c = Candidate::default();
        c.position = pos;
        c.id = WorkerId(id);
        c.health.healthy = true;
        c.load_sampled_at_micros = 1_000;
        let mut load = LoadRow::default();
        load.running = 1;
        load.resident_tokens = resident_tokens;
        load.resident_counted = true;
        c.load = Some(load);
        c
    };
    let candidates = [candidate_of(0, 100, 2_000), candidate_of(1, 101, 4_000)];
    let profile_of = |engine: &Engine| {
        engine
            .profiles()
            .iter()
            .find(|p| p.name == "p")
            .cloned()
            .expect("profile p")
    };
    let mut dispatch = Lease::default();
    dispatch.issued_micros = 2_000;
    dispatch.tokens = 1_500;
    let mut target0 = Target::default();
    target0.id = WorkerId(100);

    let gen1 = AppliedSpec::validate_in(&doc_of(1), &stages, &[]).expect("gen 1 validates");
    let host = InProcess::new(gen1);
    let gen1_profile = profile_of(host.spec().engine());
    assert_eq!(
        pick_ids(&decide(host.spec().engine(), &candidates, 1))
            .first()
            .copied(),
        Some(100)
    );
    assert_eq!(observer.stats().declined, 1);
    host.spec()
        .engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(observer.stats().observed, 1);
    assert_eq!(
        pick_ids(&decide(host.spec().engine(), &candidates, 1))
            .first()
            .copied(),
        Some(100),
        "gen 1 wrapper forwards Dispatched through lasting_part() only, skipping ResidentWork"
    );
    assert_eq!(observer.stats().declined, 2);

    full_dispatched.store(true, Ordering::Relaxed);
    let gen2 = AppliedSpec::validate_in(&doc_of(2), &stages, &[]).expect("gen 2 validates");
    host.apply(gen2).expect("gen 2 applies");
    let gen2_profile = profile_of(host.spec().engine());
    assert!(
        !Arc::ptr_eq(&gen2_profile, &gen1_profile),
        "switching Dispatched from lasting_part() to full WasmScorer must rebuild profile"
    );
    assert_eq!(
        pick_ids(&decide(host.spec().engine(), &candidates, 1))
            .first()
            .copied(),
        Some(100)
    );
    assert_eq!(observer.stats().declined, 3);
    host.spec()
        .engine()
        .on_dispatched(&dispatch, &target0, Side::Single, 0);
    assert_eq!(observer.stats().observed, 2);
    assert_eq!(
        pick_ids(&decide(host.spec().engine(), &candidates, 1))
            .first()
            .copied(),
        Some(101),
        "rebuilt gen 2 wrapper must forward Dispatched through full WasmScorer so ResidentWork records dispatch credits"
    );
    assert_eq!(observer.stats().declined, 4);

    let gen3 = AppliedSpec::validate_in(&doc_of(3), &stages, &[]).expect("gen 3 validates");
    host.apply(gen3).expect("gen 3 applies");
    let gen3_profile = profile_of(host.spec().engine());
    assert!(
        Arc::ptr_eq(&gen3_profile, &gen2_profile),
        "unchanged full-scorer forwarding must keep profile on subsequent reload"
    );
}
