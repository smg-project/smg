//! Lifecycle events reach eligible stages in every profile. Share one binder per plugin per engine
//! build so only one adapter forwards each event.

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use smg_grand_central::{
    document::Needs,
    engine::{
        Candidate, Engine, Plan, Profile, RequestFacts, Scorer, Target, TieBand, WeightedScorer,
        WorkerId,
    },
    plugins::{
        grpc::{GrpcPicker, GrpcPluginSpec, GrpcScorer, Plugin, Runtime},
        shared::{BreakerSpec, OpenDecisions},
    },
    service::proto,
    stages::{Best, LeastRequests, Lifecycle},
    tracking::{EventKind, EventSet, Lease, LeaseId, Membership, ReleaseReason, Side, Signal},
};

use crate::{
    binding, bound_profile, decide, lead, load, made_again, pool, profile, runtime, single_engine,
    spec,
    support::{
        grpc_plugin::{eventually, Behaviour, TestPlugin, ALL},
        said::{lines, panic_at, said, trap_spent},
    },
    unix, BUDGET_MICROS,
};

#[derive(Debug)]
struct Kept;

impl Lifecycle for Kept {
    fn needs_lifecycle(&self) -> bool {
        true
    }
}

impl Scorer for Kept {
    fn name(&self) -> &'static str {
        "kept"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }
}

#[test]
fn an_adapter_needs_the_lifecycle_where_its_row_or_its_fallback_does() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let mut unlisted = spec(&served, "kept");
    unlisted.observes = EventSet::NONE;
    let plugin = Plugin::load(&runtime, unlisted).expect("the plugin loads");
    let binder = plugin.binder();
    let adapter = |fallback: Option<Box<dyn Scorer>>| GrpcScorer::new(binder.bind(), fallback);
    assert!(adapter(Some(Box::new(Kept))).needs_lifecycle());
    assert!(!adapter(Some(Box::new(LeastRequests))).needs_lifecycle());
    assert!(!adapter(None).needs_lifecycle());

    let engine_of = |fallback: Option<Box<dyn Scorer>>| {
        let mut profile = Profile::of("adapted".into(), Box::new(Best));
        profile.filters = vec![];
        profile.scorers = vec![WeightedScorer::of(Box::new(adapter(fallback)), 1.0)];
        single_engine(profile)
    };
    assert!(engine_of(Some(Box::new(Kept))).needs_lifecycle());
    assert!(!engine_of(None).needs_lifecycle());

    let mut listed = spec(&served, "hearing");
    listed.observes = EventSet::of([EventKind::Completed]);
    let hearing = Plugin::load(&runtime, listed).expect("the plugin loads");
    let binder = hearing.binder();
    assert!(GrpcScorer::new(binder.bind(), None).needs_lifecycle());
    assert!(GrpcPicker::new(binder.bind(), None).needs_lifecycle());
}

#[test]
fn the_models_a_worker_left_reach_a_plugin_on_protocol_2_alone() {
    use proto::{lifecycle_event::Event, membership_change::Kind};
    let models = ["m-chat".to_owned(), "m-embed".to_owned()];
    for version in [2, 1] {
        let served = TestPlugin::serve();
        served.script(|s| s.ack_protocol = version);
        let runtime = runtime();
        let plugin = load(&runtime, &served, "leaver");
        let engine = single_engine(profile(&plugin, ALL));
        engine.on_membership(&Membership::left(WorkerId(7), &models));
        engine.on_membership(&Membership::Relabelled(WorkerId(7)));
        let raised = if version == 2 { 2 } else { 1 };
        assert_eq!(plugin.stats().observed, raised, "protocol {version}");
        let relabelled = |events: &[proto::LifecycleEvent]| {
            events.last().is_some_and(|last| {
                matches!(&last.event, Some(Event::Membership(m)) if m.kind == Kind::Relabelled as i32)
            })
        };
        assert!(
            eventually(|| relabelled(&served.seen().events)),
            "protocol {version}"
        );
        let seen = served.seen();
        let told: Vec<(u64, i32, u64, &[String])> = seen
            .events
            .iter()
            .map(|event| match &event.event {
                Some(Event::Membership(m)) => (event.seq, m.kind, m.worker_id, &m.models[..]),
                other => panic!("a membership word, not {other:?}"),
            })
            .collect();
        let left = (1, Kind::Left as i32, 7, &models[..]);
        if version == 2 {
            assert_eq!(told, [left, (2, Kind::Relabelled as i32, 7, &[][..])]);
        } else {
            assert_eq!(told, [(1, Kind::Relabelled as i32, 7, &[][..])]);
        }
    }
}

#[test]
fn left_words_past_the_queues_bound_cost_a_stream_on_protocol_1_nothing() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "older");
    let engine = single_engine(profile(&plugin, ALL));
    let models = ["m-chat".to_owned()];
    for _ in 0..2_048 {
        engine.on_membership(&Membership::left(WorkerId(7), &models));
    }
    engine.on_membership(&Membership::Relabelled(WorkerId(7)));
    assert!(
        eventually(|| !served.seen().events.is_empty()),
        "the relabelling reaches the plugin"
    );
    let stats = plugin.stats();
    assert_eq!(
        (stats.observed, stats.observe_dropped),
        (1, 0),
        "no left word took a place: {stats:?}"
    );
    let seen = served.seen();
    assert_eq!(seen.events.len(), 1, "the relabelling alone");
    assert_eq!(seen.events[0].seq, 1, "no loss is numbered");
}

#[test]
fn a_left_word_that_waited_for_a_stream_is_not_written_on_protocol_1() {
    use proto::{lifecycle_event::Event, membership_change::Kind};
    let served = TestPlugin::serve();
    served.behave(Behaviour::EndStream);
    let runtime = runtime();
    let mut spec = spec(&served, "waited");
    spec.breaker = BreakerSpec::default();
    spec.breaker.failures = 100;
    let plugin = Plugin::load(&runtime, spec).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    decide(&engine, &pool(4), 1);
    assert!(
        eventually(|| plugin.stats().failed_streams == 1),
        "the load's stream ended: no stream stands"
    );
    let models = ["m-chat".to_owned()];
    engine.on_membership(&Membership::left(WorkerId(7), &models));
    engine.on_membership(&Membership::Relabelled(WorkerId(7)));
    assert_eq!(
        plugin.stats().observed,
        2,
        "no stream stands, so both words are raised"
    );
    served.behave(Behaviour::Honest);
    plugin.warm().expect("a stream settles");
    assert!(
        eventually(|| !served.seen().events.is_empty()),
        "the relabelling reaches the plugin"
    );
    let seen = served.seen();
    let told: Vec<(u64, i32, u64)> = seen
        .events
        .iter()
        .map(|event| match &event.event {
            Some(Event::Membership(m)) => (event.seq, m.kind, m.worker_id),
            other => panic!("a membership word, not {other:?}"),
        })
        .collect();
    assert_eq!(
        told,
        [(1, Kind::Relabelled as i32, 7)],
        "the left word was not written, and took no number"
    );
}

#[test]
fn the_lifecycle_reaches_the_plugin_once_in_order() {
    let served = TestPlugin::serve();
    let runtime = Runtime::with_clock(&OpenDecisions::new(), || 400_000).expect("a runtime");
    let plugin = load(&runtime, &served, "observer");
    let engine = single_engine(profile(&plugin, ALL));
    let lease = Lease::default();
    engine.on_dispatched(&lease, &Target::default(), Side::Single, 3);
    engine.on_released(&lease, ReleaseReason::ClientGone);
    engine.on_membership(&Membership::Snapshot(&[WorkerId(1), WorkerId(2)]));
    engine.on_signal(&Signal::gateway_veto(WorkerId(1), 500_000));
    assert_eq!(plugin.stats().observed, 4);
    assert!(eventually(|| served.seen().events.len() == 4));
    let seen = served.seen();
    assert_eq!(seen.observe_hellos.len(), 1);
    assert_eq!(seen.observe_hellos[0].plugin, "observer");
    let seqs: Vec<u64> = seen.events.iter().map(|e| e.seq).collect();
    assert_eq!(seqs, [1, 2, 3, 4], "numbered in the order they were raised");
    use proto::lifecycle_event::Event;
    match &seen.events[0].event {
        Some(Event::Dispatched(d)) => assert_eq!(d.since_decision_micros, 3),
        other => panic!("dispatched, not {other:?}"),
    }
    match &seen.events[1].event {
        Some(Event::Released(r)) => {
            assert_eq!(r.reason, proto::released::Reason::ClientGone as i32);
        }
        other => panic!("released, not {other:?}"),
    }
    match &seen.events[2].event {
        Some(Event::Membership(m)) => assert_eq!(m.ids, [1, 2]),
        other => panic!("membership, not {other:?}"),
    }
    match &seen.events[3].event {
        Some(Event::Signal(s)) => assert_eq!(
            s.kind,
            Some(proto::signal::Kind::GatewayVetoMicros(100_000)),
            "what the veto has left on the runtime's clock"
        ),
        other => panic!("a signal, not {other:?}"),
    }
}

#[test]
fn a_plugin_hears_the_kinds_of_event_its_row_lists_and_no_other() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let tell = |engine: &Engine| {
        let lease = Lease::default();
        engine.on_dispatched(&lease, &Target::default(), Side::Single, 3);
        engine.on_released(&lease, ReleaseReason::ClientGone);
        engine.on_membership(&Membership::Snapshot(&[WorkerId(1), WorkerId(2)]));
        engine.on_signal(&Signal::gateway_veto(WorkerId(1), 500_000));
    };
    let mut unlisted = GrpcPluginSpec::new("unlisted", unix(&served));
    unlisted.connect_micros = BUDGET_MICROS;
    unlisted.budget_micros = BUDGET_MICROS;
    assert_eq!(unlisted.observes, EventSet::NONE);
    let deaf = Plugin::load(&runtime, unlisted).expect("the plugin loads");
    assert_eq!(deaf.observes(), EventSet::NONE);
    let deaf_engine = single_engine(profile(&deaf, ALL));
    assert!(!deaf_engine.needs_lifecycle());
    assert_eq!(lead(&decide(&deaf_engine, &pool(4), 1)), Some(103));
    tell(&deaf_engine);
    let stats = deaf.stats();
    assert_eq!((stats.observed, stats.observe_dropped), (0, 0), "{stats:?}");

    let mut listed = spec(&served, "listed");
    listed.observes = EventSet::of([EventKind::Released, EventKind::Membership]);
    let hearing = Plugin::load(&runtime, listed).expect("the plugin loads");
    assert_eq!(
        hearing.observes(),
        EventSet::of([EventKind::Released, EventKind::Membership])
    );
    let hearing_engine = single_engine(profile(&hearing, ALL));
    assert!(hearing_engine.needs_lifecycle());
    tell(&hearing_engine);
    assert_eq!(hearing.stats().observed, 2);
    assert!(eventually(|| served.seen().events.len() == 2));
    let seen = served.seen();
    let hellos: Vec<&str> = seen
        .observe_hellos
        .iter()
        .map(|hello| hello.plugin.as_str())
        .collect();
    assert_eq!(hellos, ["listed"]);
    let seqs: Vec<u64> = seen.events.iter().map(|e| e.seq).collect();
    assert_eq!(seqs, [1, 2], "no gap for the kinds it does not hear");
    use proto::lifecycle_event::Event;
    assert!(
        matches!(seen.events[0].event, Some(Event::Released(_))),
        "{:?}",
        seen.events[0]
    );
    assert!(
        matches!(seen.events[1].event, Some(Event::Membership(_))),
        "{:?}",
        seen.events[1]
    );
}

#[test]
fn a_dispatch_tells_the_plugin_the_index_its_lease_names() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "second-target");
    let engine = single_engine(profile(&plugin, ALL));
    let mut lease = Lease::default();
    lease.target_index = 1;
    engine.on_dispatched(&lease, &Target::default(), Side::Single, 3);
    assert!(eventually(|| served.seen().events.len() == 1));
    let seen = served.seen();
    match &seen.events[0].event {
        Some(proto::lifecycle_event::Event::Dispatched(d)) => assert_eq!(d.target_index, 1),
        other => panic!("dispatched, not {other:?}"),
    }
}

#[test]
fn a_lease_an_engine_in_process_minted_reads_local() {
    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{
            InProcess, LendsLists, LentList, ListCell, Picker, Request, RequestMaker, WorkerLists,
        },
        stages::StageRegistry,
        store::GatewayId,
        tracking::DecisionGuard,
    };
    use smg_worker::{identity::basic::Worker, test_support::ready_worker};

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

    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "own-engine");
    let mut stages = StageRegistry::builtin();
    let make = move || -> Box<dyn Picker> {
        Box::new(GrpcPicker::new(plugin.bind(), Some(Box::new(Best))))
    };
    stages.picker("own-engine", make).expect("a free name");
    let mut document = PolicySpec::preset("random").expect("a built-in preset");
    let profile = document.profiles.get_mut("random");
    profile.expect("the preset's profile").pick = "own-engine".into();
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let host = InProcess::new(spec.expect("the stages hold the picker"));
    let list: Arc<[Arc<dyn Worker>]> = (0..4)
        .map(|at| ready_worker(&format!("http://worker-{at}:8000"), "m"))
        .collect();
    let cell = ListCell::default();
    let asks = Asks {
        request: Request::of(b"request", crate::facts(1)),
        members: LentList::of(&list, &cell),
    };
    let guard = DecisionGuard::decide_under(&host, GatewayId::LOCAL, &asks, Instant::now());
    let guard = guard.expect("a decision");
    assert!(guard.decision().pick().is_some(), "a pick");
    let issued = |served: &TestPlugin| {
        let seen = served.seen();
        seen.events.iter().find_map(|event| match &event.event {
            Some(proto::lifecycle_event::Event::Issued(issued)) => {
                let shown = &issued.decision.as_ref().expect("the decision").leases[0];
                Some((shown.id, shown.origin, shown.term))
            }
            _ => None,
        })
    };
    assert!(eventually(|| issued(&served).is_some()));
    let (id, origin, term) = issued(&served).expect("the issue");
    let local = proto::LeaseOrigin::Local as i32;
    assert_eq!(
        (id, origin, term),
        (0x8000_0000_0000_0001, local, 0),
        "the id {id:#x}"
    );
}

/// The wire keeps the full ID. The gateway bit means LOCAL with no term, regardless of count.
#[test]
fn a_lease_reads_its_origin_and_term_off_its_id() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "lease-ids");
    let engine = single_engine(profile(&plugin, ALL));
    let decision = decide(&engine, &pool(4), 1);
    let mut lease = Lease::default();
    let controller = proto::LeaseOrigin::Controller as i32;
    let local = proto::LeaseOrigin::Local as i32;
    let laid: [(u64, i32, u64); 5] = [
        (1, controller, 0),
        (3 << 32 | 7, controller, 3),
        (0x7fff_ffff_ffff_ffff, controller, 0x7fff_ffff),
        (0x8000_0001_0000_0001, local, 0),
        (u64::MAX, local, 0),
    ];
    for (at, (id, origin, term)) in laid.into_iter().enumerate() {
        lease.id = LeaseId(id);
        engine.on_decision_issued(&lease, &decision);
        assert!(eventually(|| served.seen().events.len() == at + 1));
        let seen = served.seen();
        match &seen.events[at].event {
            Some(proto::lifecycle_event::Event::Issued(issued)) => {
                let shown = &issued.decision.as_ref().expect("the decision").leases[0];
                let shown = (shown.id, shown.origin, shown.term);
                assert_eq!(shown, (id, origin, term), "the id {id:#x}");
            }
            other => panic!("issued, not {other:?}"),
        }
    }
}

#[test]
fn events_raised_on_many_threads_are_numbered_in_the_order_they_are_sent() {
    const THREADS: usize = 16;
    const EACH: usize = 60;
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "many-observers");
    let engine = single_engine(profile(&plugin, ALL));
    let start = std::sync::Barrier::new(THREADS);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                start.wait();
                for _ in 0..EACH {
                    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
                }
            });
        }
    });
    assert_eq!(plugin.stats().observed, (THREADS * EACH) as u64);
    assert!(eventually(|| served.seen().events.len() == THREADS * EACH));
    let seen = served.seen();
    let seqs: Vec<u64> = seen.events.iter().map(|e| e.seq).collect();
    let in_order: Vec<u64> = (1..=(THREADS * EACH) as u64).collect();
    assert_eq!(seqs, in_order, "the numbers follow the order on the stream");
}

#[test]
fn events_past_the_queue_are_dropped_and_counted() {
    for _ in 0..FLOODS {
        let served = TestPlugin::serve();
        let runtime = runtime();
        let plugin = load(&runtime, &served, "flooded-observer");
        let engine = single_engine(profile(&plugin, ALL));
        if !flooded_under_a_hold(&runtime, &engine) {
            made_again("a flood", HELD_PAST_THE_HOLD);
            continue;
        }
        let stats = plugin.stats();
        assert_eq!(stats.observed + stats.observe_dropped, 2_000, "{stats:?}");
        assert!(
            stats.observed >= 1_024 && stats.observe_dropped > 0,
            "the queue holds 1,024 and the rest is dropped: {stats:?}"
        );
        return;
    }
    panic!("the runner held every flood");
}

const FLOODS: u32 = 5;

const FLOOD_HOLD: Duration = Duration::from_millis(300);

const HELD_PAST_THE_HOLD: &str = "its thread was held past the hold of the I/O thread";

/// Retry if the hold may have ended mid-flood. The queue could have drained and
/// later events could already carry the refusal count.
fn flooded_under_a_hold(runtime: &Arc<Runtime>, engine: &Engine) -> bool {
    let asked = Instant::now();
    runtime.hold_io(FLOOD_HOLD);
    for _ in 0..2_000 {
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    }
    asked.elapsed() < FLOOD_HOLD
}

#[test]
fn a_refused_event_leaves_a_gap_in_the_numbers() {
    for _ in 0..FLOODS {
        let served = TestPlugin::serve();
        let runtime = runtime();
        let plugin = load(&runtime, &served, "ledger-keeper");
        let engine = single_engine(profile(&plugin, ALL));
        let dispatch =
            || engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
        for _ in 0..3 {
            dispatch();
        }
        assert!(eventually(|| served.seen().events.len() == 3));
        if !flooded_under_a_hold(&runtime, &engine) {
            made_again("a refused event", HELD_PAST_THE_HOLD);
            continue;
        }
        let stats = plugin.stats();
        let (sent, refused) = (stats.observed, stats.observe_dropped);
        assert!(refused > 0, "the queue refused some: {stats:?}");
        assert!(eventually(|| served.seen().events.len() as u64 == sent));
        let seqs: Vec<u64> = served.seen().events.iter().map(|e| e.seq).collect();
        assert!(
            seqs.windows(2).all(|pair| pair[0] + 1 == pair[1]),
            "an event raised before the loss arrived behind a gap"
        );
        assert_eq!(
            seqs.last().copied(),
            Some(sent),
            "the events raised before the loss read gapless"
        );
        dispatch();
        assert!(eventually(|| served.seen().events.len() as u64 == sent + 1));
        assert_eq!(
            served.seen().events.last().map(|e| e.seq),
            Some(sent + 1 + refused),
            "the next event raised skips by what the queue refused"
        );

        return;
    }
    panic!("the runner held every flood");
}

#[test]
fn the_numbers_go_on_across_two_observe_streams() {
    let mut first = TestPlugin::serve();
    let runtime = runtime();
    let mut row = spec(&first, "two-streams");
    row.connect_micros = 1_000_000;
    let plugin = Plugin::load(&runtime, row).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    for _ in 0..40 {
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    }
    assert!(eventually(|| first.seen().events.len() == 40));
    let last = first.seen().events.last().map(|event| event.seq);
    assert_eq!(last, Some(40));
    let path = first.socket.clone();
    first.stop();
    let second = TestPlugin::serve();
    std::fs::rename(&second.socket, &path).expect("the second server takes the first's path");
    let mut raised = 0_u32;
    while second.seen().events.len() < 20 {
        raised += 1;
        assert!(raised <= 15_000, "no event reached the second server");
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
        std::thread::sleep(Duration::from_millis(1));
    }
    let seen = second.seen();
    let numbers: Vec<u64> = seen.events.iter().map(|event| event.seq).collect();
    assert!(
        numbers.first().copied() > last,
        "the numbers went down across two streams: {numbers:?}"
    );
    assert!(
        numbers.windows(2).all(|pair| pair[1] > pair[0]),
        "{numbers:?}"
    );
}

#[test]
fn the_numbers_go_on_across_a_turn_that_panicked() {
    let mut first = TestPlugin::serve();
    let runtime = runtime();
    let mut row = spec(&first, "numbers-over-a-panic");
    row.connect_micros = 1_000_000;
    let plugin = Plugin::load(&runtime, row).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    for _ in 0..40 {
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    }
    assert!(eventually(|| first.seen().events.len() == 40));
    let last = first.seen().events.last().map(|event| event.seq);
    assert_eq!(last, Some(40));
    let path = first.socket.clone();
    panic_at("numbers-over-a-panic", "observe stream failed", 1);
    first.stop();
    // Keep the queue empty until the log panics. A send could see the end before
    // the call itself does.
    assert!(
        eventually(|| trap_spent("numbers-over-a-panic")),
        "the line of the first stream's end did not panic"
    );
    let second = TestPlugin::serve();
    std::fs::rename(&second.socket, &path).expect("the second server takes the first's path");
    let mut raised = 0_u32;
    while second.seen().events.len() < 20 {
        raised += 1;
        assert!(raised <= 15_000, "no event reached the second server");
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert!(
        !lines("numbers-over-a-panic", "observe task panicked").is_empty(),
        "the host said nothing of the task that panicked"
    );
    let seen = second.seen();
    let numbers: Vec<u64> = seen.events.iter().map(|event| event.seq).collect();
    assert!(
        numbers.first().copied() > last,
        "the numbers started again with the turn: {numbers:?}"
    );
    assert!(
        numbers.windows(2).all(|pair| pair[1] > pair[0]),
        "{numbers:?}"
    );
}

#[test]
fn a_telling_that_panics_is_told_once_an_outage() {
    let name = "panics-in-a-row";
    let mut first = TestPlugin::serve();
    let runtime = runtime();
    let mut row = spec(&first, name);
    row.connect_micros = 1_000_000;
    let plugin = Plugin::load(&runtime, row).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    assert!(eventually(|| first.seen().observe_hellos.len() == 1));
    let path = first.socket.clone();
    panic_at(name, "observe stream failed", 3);
    first.stop();
    assert!(
        eventually(|| lines(name, "observe task panicked").len() == 1),
        "the first panic of a task that sent nothing was not said"
    );
    let reach = |served: &TestPlugin| {
        std::fs::rename(&served.socket, &path).expect("the next server takes the path");
        let mut raised = 0_u32;
        while served.seen().events.is_empty() {
            raised += 1;
            assert!(raised <= 15_000, "no event reached the next server");
            engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    let mut second = TestPlugin::serve();
    reach(&second);
    second.stop();
    let third = TestPlugin::serve();
    reach(&third);
    assert!(!trap_spent(name), "the outage was told again");
    assert_eq!(
        lines(name, "observe stream failed").len(),
        1,
        "{:?}",
        lines(name, "observe stream failed")
    );
    assert_eq!(
        lines(name, "observe task panicked").len(),
        1,
        "{:?}",
        lines(name, "observe task panicked")
    );
}

#[test]
fn ends_of_calls_that_did_not_stand_say_one_line() {
    const ENDS: usize = 4;
    said();
    let name = "ends-under-sends";
    let mut served = TestPlugin::serve();
    let runtime = runtime();
    let mut row = spec(&served, name);
    row.connect_micros = 1_000_000;
    let plugin = Plugin::load(&runtime, row).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let path = served.socket.clone();
    let mut stopped = Vec::new();
    for server in 1..=ENDS + 1 {
        let mut raised = 0_u32;
        while served.seen().events.is_empty() {
            raised += 1;
            assert!(raised <= 15_000, "no event reached server {server}");
            engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
            std::thread::sleep(Duration::from_millis(1));
        }
        if server <= ENDS {
            served.stop();
            stopped.push(std::mem::replace(&mut served, TestPlugin::serve()));
            std::fs::rename(&served.socket, &path).expect("the next server takes the path");
        }
    }
    assert_eq!(
        lines(name, "observe stream failed").len(),
        1,
        "{:?}",
        lines(name, "observe stream failed")
    );
}

/// Ending at hello here is too brief to rearm the log. Retries wait a connect frame.
#[test]
fn calls_that_end_at_their_hello_say_one_line() {
    said();
    let name = "ends-at-the-hello";
    let served = TestPlugin::serve();
    served.script(|s| s.observe_ack = "enough".to_owned());
    let runtime = runtime();
    let mut row = spec(&served, name);
    row.connect_micros = 1_000_000;
    let plugin = Plugin::load(&runtime, row).expect("the plugin loads");
    let engine = single_engine(profile(&plugin, ALL));
    let mut raised = 0_u32;
    while served.seen().observe_hellos.len() < 4 {
        raised += 1;
        assert!(raised <= 15_000, "no fourth call: {:?}", plugin.stats());
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(
        lines(name, "observe stream failed").len(),
        1,
        "{:?}",
        lines(name, "observe stream failed")
    );
}

#[test]
fn an_observe_answer_past_the_message_bound_is_refused_by_its_length() {
    said();
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "wordy-ack");
    let engine = single_engine(profile(&plugin, ALL));
    served.script(|s| s.observe_ack = "x".repeat(300_000));
    engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
    assert!(
        eventually(|| !lines("wordy-ack", "observe stream failed").is_empty()),
        "no line of the observe stream: {:?}",
        plugin.stats()
    );
    let line = lines("wordy-ack", "observe stream failed").remove(0);
    assert!(
        line.contains("too large") || line.contains("OutOfRange"),
        "an Ack past the bound was read: {line}"
    );
    assert!(line.len() < 600, "the line is {} bytes", line.len());
}

#[test]
fn the_lifecycle_reaches_the_plugin_once_per_engine_build() {
    let served = TestPlugin::serve();
    let runtime = runtime();
    let plugin = load(&runtime, &served, "rebound");
    let dispatch = |engine: &Engine| {
        engine.on_dispatched(&Lease::default(), &Target::default(), Side::Single, 3);
        plugin.stats().observed
    };
    let binder = plugin.binder();
    let first = Engine::new(
        vec![
            bound_profile(binder.bind(), ALL, true),
            bound_profile(binder.bind(), ALL, true),
        ],
        vec![binding(Plan::PdPair, Some(1))],
        1,
        Needs::default(),
    );
    assert_eq!(
        dispatch(&first),
        1,
        "two bound sets of one build, one observer"
    );
    let later = single_engine(profile(&plugin, ALL));
    assert_eq!(
        dispatch(&later),
        2,
        "the later engine forwards beside the first"
    );
    assert_eq!(dispatch(&first), 3, "and the first still does");
    drop(first);
    assert_eq!(dispatch(&later), 4, "and once the first is gone");
}

#[test]
fn grpc_plugin_dispatched_only_does_not_size_prefill_sends() {
    use smg_grand_central::{document::PolicySpec, stages::StageRegistry};

    let served = TestPlugin::serve();
    let runtime = runtime();
    let mut sized = Needs::default();
    sized.prompt_size = true;

    let check = |name: &'static str, observes: EventSet, prefill: &str, decode: &str| {
        let mut cfg = spec(&served, name);
        cfg.needs = sized;
        cfg.observes = observes;
        let plugin = Plugin::load(&runtime, cfg).expect("the plugin loads");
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
        for (label, event) in [
            ("dispatched", EventKind::Dispatched),
            ("completed", EventKind::Completed),
            ("released", EventKind::Released),
        ] {
            assert!(
                !check("non-sizing", EventSet::of([event]), prefill, decode),
                "gRPC plugin subscribed only to {label} ({prefill}, {decode}) receives no prompt size"
            );
        }
        assert!(
            check("sizing", EventSet::of([EventKind::Issued]), prefill, decode),
            "gRPC plugin subscribed to Issued ({prefill}, {decode}) receives prompt size"
        );
    }
}

#[test]
fn grpc_dispatched_only_wrapper_over_issued_and_dispatched_plugin_does_not_size_prefill_sends() {
    use smg_grand_central::{
        document::PolicySpec,
        engine::{Candidate, Decision, RequestFacts, Scorer, TieBand},
        plugins::grpc::{GrpcFilter, GrpcScorer},
        stages::{Lifecycle, StageRegistry},
    };

    #[derive(Debug)]
    struct MaskWrapper {
        inner: GrpcScorer,
        hears: EventSet,
    }

    impl Lifecycle for MaskWrapper {
        fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
            self.inner.on_decision_issued(lease, decision);
        }

        fn on_dispatched(&self, lease: &Lease, target: &Target, side: Side, since_micros: u32) {
            self.inner.on_dispatched(lease, target, side, since_micros);
        }

        fn hears(&self) -> EventSet {
            self.hears
        }

        fn lasting_part(&self) -> Option<&dyn Lifecycle> {
            self.inner.lasting_part()
        }
    }

    impl Scorer for MaskWrapper {
        fn name(&self) -> &'static str {
            "mask-wrapper"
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
    }

    let served = TestPlugin::serve();
    let runtime = runtime();
    let mut cfg = spec(&served, "both");
    cfg.needs.prompt_size = true;
    cfg.observes = EventSet::of([EventKind::Issued, EventKind::Dispatched]);
    let plugin = Plugin::load(&runtime, cfg).expect("the plugin loads");

    let check = |hears: EventSet| {
        let mut stages = StageRegistry::builtin();
        stages
            .filter_with("both", {
                let plugin = Arc::clone(&plugin);
                move |_| Ok(Box::new(GrpcFilter::new(plugin.bind(), None)))
            })
            .expect("a free name");
        stages
            .scorer_with("mask-wrapper", {
                let plugin = Arc::clone(&plugin);
                move |_| {
                    Ok(Box::new(MaskWrapper {
                        inner: GrpcScorer::new(plugin.bind(), None),
                        hears,
                    }))
                }
            })
            .expect("a free name");
        let json = r#"{"apiVersion":"smg.policy/v1","generation":1,
            "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
            "profiles":{
                "a_prefill":{"filter":["healthy","both"],"pick":"round-robin"},
                "z_decode":{"filter":["healthy"],"score":["mask-wrapper"],"pick":"best"},
                "plain":{"filter":["healthy"],"pick":"round-robin"}
            },
            "bindings":[
                {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"a_prefill","decode":"z_decode"}},
                {"match":{"model":"*"},"profile":"plain"}
            ]}"#;
        let doc: PolicySpec = serde_json::from_str(json).expect("valid policy spec");
        doc.validate_in(&stages, &[])
            .expect("spec validates")
            .sizes_prefill_sends()
    };

    assert!(
        !check(EventSet::of([EventKind::Dispatched])),
        "Dispatched-only wrapper over gRPC plugin observing Issued+Dispatched carries no prompt size"
    );
    assert!(
        check(EventSet::of([EventKind::Issued])),
        "Issued wrapper over gRPC plugin observing Issued+Dispatched carries prompt size"
    );
}

#[cfg(feature = "in-process")]
#[test]
fn grpc_reload_replaces_dispatched_only_fallback_without_sizing_prefill_sends() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use smg_grand_central::{
        document::{AppliedSpec, PolicySpec},
        engine::{InProcess, Scorer},
        plugins::grpc::{GrpcFilter, GrpcScorer},
        stages::StageRegistry,
    };

    let served_quiet = TestPlugin::serve();
    let served_a = TestPlugin::serve();
    let served_b = TestPlugin::serve();
    let runtime = runtime();

    let mut cfg_quiet = spec(&served_quiet, "quiet_outer");
    cfg_quiet.observes = EventSet::NONE;
    let quiet = Plugin::load(&runtime, cfg_quiet).expect("quiet plugin loads");

    let dispatched = EventSet::of([EventKind::Dispatched]);
    let mut cfg_a = spec(&served_a, "plugin_a");
    cfg_a.needs.prompt_size = true;
    cfg_a.observes = dispatched;
    let plugin_a = Plugin::load(&runtime, cfg_a).expect("plugin A loads");

    let mut cfg_b = spec(&served_b, "plugin_b");
    cfg_b.needs.prompt_size = true;
    cfg_b.observes = dispatched;
    let plugin_b = Plugin::load(&runtime, cfg_b).expect("plugin B loads");

    let use_b = Arc::new(AtomicBool::new(false));
    let mut stages = StageRegistry::builtin();
    stages
        .filter_with("plugin_a", {
            let plugin_a = Arc::clone(&plugin_a);
            move |_| Ok(Box::new(GrpcFilter::new(plugin_a.bind(), None)))
        })
        .expect("a free name");
    stages
        .filter_with("plugin_b", {
            let plugin_b = Arc::clone(&plugin_b);
            move |_| Ok(Box::new(GrpcFilter::new(plugin_b.bind(), None)))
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
                    Box::new(GrpcScorer::new(plugin_b.bind(), None))
                } else {
                    Box::new(GrpcScorer::new(plugin_a.bind(), None))
                };
                Ok(Box::new(GrpcScorer::new(quiet.bind(), Some(fallback))))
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

    let gen1 =
        AppliedSpec::validate_in(&doc_of(1, "plugin_a"), &stages, &[]).expect("gen 1 validates");
    let host = InProcess::new(gen1);
    assert!(
        !host.spec().engine().sizes_prefill_sends(),
        "Dispatched-only gRPC fallback A must not size prefill sends"
    );
    let mut lease1 = Lease::default();
    lease1.generation = 1;
    host.spec()
        .engine()
        .on_dispatched(&lease1, &Target::default(), Side::Single, 0);
    assert_eq!(plugin_a.stats().observed, 1);
    assert_eq!(plugin_b.stats().observed, 0);

    use_b.store(true, Ordering::Relaxed);
    let gen2 =
        AppliedSpec::validate_in(&doc_of(2, "plugin_b"), &stages, &[]).expect("gen 2 validates");
    host.apply(gen2).expect("gen 2 applies");
    assert!(
        !host.spec().engine().sizes_prefill_sends(),
        "Dispatched-only gRPC fallback B must not size prefill sends"
    );
    let mut lease2 = Lease::default();
    lease2.generation = 2;
    host.spec()
        .engine()
        .on_dispatched(&lease2, &Target::default(), Side::Single, 0);
    assert_eq!(
        plugin_a.stats().observed,
        1,
        "gen 2 must not retain replaced Dispatched-only gRPC fallback A"
    );
    assert_eq!(
        plugin_b.stats().observed,
        1,
        "gen 2 dispatches must reach replacement Dispatched-only gRPC fallback B"
    );
}
