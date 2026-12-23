use smg_worker::runtime::StallReason;

use super::{
    draws::{answer, mixed_fleet, pair_filtered_by, targets},
    *,
};
use crate::document::spec::{OverloadSpec, ProfileNames};

const DRAWING: [&str; 4] = ["round_robin", "passthrough", "random", "power_of_two"];

fn assert_held_as_written<'a>(
    document: &PolicySpec,
    workers: &[Arc<dyn Worker>],
    loads: Option<&Arc<LoadSnapshot>>,
    cx: &Constraints<'_>,
    shaped: impl Fn(u64) -> RequestFacts<'a>,
    at: &str,
) {
    let (drawing, writing) = (applied_of(document.clone()), applied_of(document.clone()));
    let clock = DecisionClock::new();
    let drawn_pool = PoolRecords::new(workers, &drawing, &clock);
    let written_pool = PoolRecords::new(workers, &writing, &clock);
    let mut rows = Vec::new();
    let mut scratch = Scratch::default();
    for seed in 0..32u64 {
        let now = Instant::now();
        let request = shaped(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);

        let live = Live::at(drawing.engine(), &clock, now, loads, None);
        let mut facts = request;
        let held = decide(
            drawing.engine(),
            &drawn_pool,
            workers,
            &live,
            &mut facts,
            cx,
        );

        let live = Live::at(writing.engine(), &clock, now, loads, None);
        let mut facts = request;
        facts.now_micros = live.now_micros();
        let (written, pool_facts) = written_pool.write(workers, &live, &mut rows);
        let whole = writing
            .engine()
            .decide(&facts, &pool_facts, written, cx, &mut scratch);

        assert_eq!(
            held.trace().drew_first(),
            whole.trace().drew_first(),
            "{at}, seed {seed}: draw matches whole"
        );
        assert_eq!(
            targets(&held),
            targets(&whole),
            "{at}, seed {seed}: the whole write's targets"
        );
        assert_eq!(
            matches!(held, Decision::Shed(_)),
            matches!(whole, Decision::Shed(_)),
            "{at}, seed {seed}"
        );
    }
}

#[test]
fn a_request_held_to_places_is_the_whole_writes_at_every_size() {
    type Fleet<'a> = (
        &'a str,
        &'a [Arc<dyn Worker>],
        Option<&'a Arc<LoadSnapshot>>,
    );
    for size in [DRAW_FROM - 1, DRAW_FROM, DRAW_FROM + 1, 4 * DRAW_FROM] {
        let tried = [WorkerId::from_address(&url(0))];
        let last = size as u32 - 1;
        let (few, alone) = ([1, 2, 5, last - 1], [last]);
        let but_first: Vec<u32> = (1..=last).collect();
        let ready = fleet(size);
        let (mixed, all) = mixed_fleet(size);
        let queued: Vec<i32> = (0..size / 2).map(|at| (at as i32 % 9) * 300).collect();
        let (half, _) = reports(&queued, Duration::from_millis(5));
        let fleets: [Fleet<'_>; 4] = [
            ("every worker ready, no report", &ready[..], None),
            ("states that differ, a report each", &mixed[..], Some(&all)),
            ("states that differ, half reported", &mixed[..], Some(&half)),
            ("states that differ, no report", &mixed[..], None),
        ];
        let fresh = |seed| RequestFacts { seed, ..single() };
        let retry = |seed| RequestFacts {
            seed,
            attempt: 1,
            tried: &tried,
            ..single()
        };
        for (fleet, workers, loads) in fleets {
            for name in DRAWING {
                let document = PolicySpec::preset(name).expect("a built-in preset");
                let held = [
                    ("a few places", &few[..]),
                    ("every place but the first", &but_first[..]),
                    ("one place", &alone[..]),
                ];
                for (held, places) in held {
                    let cx = Constraints {
                        places: Some(places),
                        ..Constraints::default()
                    };
                    let at = format!("{name}, {size} workers, {fleet}, {held}");
                    assert_held_as_written(&document, workers, loads, &cx, fresh, &at);
                    let at = format!("{at}, a retry");
                    assert_held_as_written(&document, workers, loads, &cx, retry, &at);
                }
            }
        }
    }
}

#[test]
fn a_request_held_to_places_is_asked_no_draw() {
    const PLACES: [u32; 3] = [1, 2, 5];
    for name in DRAWING {
        for size in [DRAW_FROM, 4 * DRAW_FROM] {
            // The rows are the calling thread's own: each list is decided
            // by a thread that has decided nothing.
            let decided = std::thread::spawn(move || {
                let (spec, clock) = (applied(name), DecisionClock::new());
                let workers = fleet(size);
                let pool = PoolRecords::new(&workers, &spec, &clock);
                let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
                let held = Constraints {
                    places: Some(&PLACES),
                    ..Constraints::default()
                };
                let drawn_rows = || with_buffers(|buffers| buffers.rows.len());
                for seed in 0..8u64 {
                    let mut facts = RequestFacts { seed, ..single() };
                    let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &held);
                    let named = targets(&decision);
                    assert!(!decision.trace().drew_first(), "seed {seed}: no draw's");
                    assert!(!named.is_empty(), "seed {seed}: a pick");
                    assert!(
                        named.iter().all(|(place, _)| PLACES.contains(place)),
                        "seed {seed}: {named:?}"
                    );
                }
                assert_eq!(drawn_rows(), 0, "no row of a draw is made");
                let free = Constraints::default();
                let drew = decide(spec.engine(), &pool, &workers, &live, &mut single(), &free);
                assert!(drew.trace().drew_first(), "held to nothing: a draw");
                assert_eq!(drawn_rows(), size, "the draw's rows");
            });
            assert!(decided.join().is_ok(), "{name}, {size} workers");
        }
    }
}

#[test]
fn a_request_held_to_places_reads_the_rows_at_its_places_alone() {
    const PLACES: [u32; 4] = [1, 2, 5, 9];
    for name in DRAWING {
        for size in [DRAW_FROM, 4 * DRAW_FROM] {
            let decided = std::thread::spawn(move || {
                let document = PolicySpec::preset(name).expect("a built-in preset");
                let (holding, writing) = (applied_of(document.clone()), applied_of(document));
                let clock = DecisionClock::new();
                let (workers, loads) = mixed_fleet(size);
                let held_pool = PoolRecords::new(&workers, &holding, &clock);
                let written_pool = PoolRecords::new(&workers, &writing, &clock);
                let cx = Constraints {
                    places: Some(&PLACES),
                    ..Constraints::default()
                };
                let refused = Health {
                    healthy: false,
                    breaker_open: true,
                    stalled: true,
                    draining: true,
                    overloaded: true,
                };
                let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
                for seed in 0..32u64 {
                    let now = Instant::now();
                    let request = RequestFacts {
                        seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                        ..single()
                    };
                    with_buffers(|buffers| {
                        for (at, row) in (0u32..).zip(buffers.whole.iter_mut()) {
                            if !PLACES.contains(&at) {
                                row.health = refused;
                                row.in_flight = u32::MAX;
                            }
                        }
                    });

                    let live = Live::at(holding.engine(), &clock, now, Some(&loads), None);
                    let mut facts = request;
                    RECORDS_WRITTEN.with(|written| written.set(0));
                    let held = decide(
                        holding.engine(),
                        &held_pool,
                        &workers,
                        &live,
                        &mut facts,
                        &cx,
                    );
                    let read = RECORDS_WRITTEN.with(Cell::get) as usize;
                    let places = if seed == 0 { size } else { PLACES.len() };
                    assert_eq!(read, places, "seed {seed}: the records written");

                    let live = Live::at(writing.engine(), &clock, now, Some(&loads), None);
                    let mut facts = request;
                    facts.now_micros = live.now_micros();
                    let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
                    let whole =
                        writing
                            .engine()
                            .decide(&facts, &pool_facts, written, &cx, &mut scratch);

                    assert!(!held.trace().drew_first(), "seed {seed}: no draw's");
                    assert!(!targets(&whole).is_empty(), "seed {seed}: a pick");
                    assert_eq!(
                        targets(&held),
                        targets(&whole),
                        "seed {seed}: the whole write's targets"
                    );
                }
            });
            assert!(decided.join().is_ok(), "{name}, {size} workers");
        }
    }
}

#[test]
fn a_request_held_to_places_is_written_whole_on_every_other_road() {
    const FEW: [u32; 3] = [1, 2, 5];
    const MANY: [u32; 6] = [1, 2, 5, 9, 11, 14];
    for (name, size, places) in [
        ("round_robin", DRAW_FROM - 1, &FEW[..]),
        ("power_of_two", DRAW_FROM - 1, &FEW[..]),
        ("least_load", 4 * DRAW_FROM, &FEW[..]),
        ("round_robin", DRAW_FROM, &MANY[..]),
        ("power_of_two", DRAW_FROM, &MANY[..]),
    ] {
        let decided = std::thread::spawn(move || {
            let (spec, clock) = (applied(name), DecisionClock::new());
            let workers = fleet(size);
            let pool = PoolRecords::new(&workers, &spec, &clock);
            let live = Live::at(spec.engine(), &clock, Instant::now(), None, None);
            let held = Constraints {
                places: Some(places),
                ..Constraints::default()
            };
            for seed in 0..4u64 {
                let mut facts = RequestFacts { seed, ..single() };
                RECORDS_WRITTEN.with(|written| written.set(0));
                let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &held);
                let read = RECORDS_WRITTEN.with(Cell::get) as usize;
                assert_eq!(read, size, "seed {seed}: every record");
                let named = targets(&decision);
                assert!(
                    !named.is_empty() && named.iter().all(|(place, _)| places.contains(place)),
                    "seed {seed}: {named:?}"
                );
            }
        });
        assert!(decided.join().is_ok(), "{name}, {size} workers");
    }

    let decided = std::thread::spawn(|| {
        let rule = FilterSpec::Params(FilterStage::HasRoom(HasRoomParams {
            used: [("load.waiting_uncached_tokens".to_owned(), 1.0)].into(),
            capacity_per_worker: Some(Capacity::Fixed(1_000.0)),
            headroom: 0.0,
            capacity: None,
        }));
        let ((spec, _), clock) = (pair_filtered_by(Some(rule)), DecisionClock::new());
        let size = 4 * DRAW_FROM;
        let workers = fleet(size);
        let (loads, _) = reports(&vec![50; size], Duration::from_millis(5));
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let live = Live::at(spec.engine(), &clock, Instant::now(), Some(&loads), None);
        let held = Constraints {
            places: Some(&FEW),
            ..Constraints::default()
        };
        let unsaid = pool.facts(&live, false);
        let drawn = spec.engine().drawn_for(&single(), &unsaid, size);
        assert!(drawn.is_some(), "a draw's but for the places");
        for seed in 0..4u64 {
            let mut facts = RequestFacts { seed, ..single() };
            RECORDS_WRITTEN.with(|written| written.set(0));
            let decision = decide(spec.engine(), &pool, &workers, &live, &mut facts, &held);
            let read = RECORDS_WRITTEN.with(Cell::get) as usize;
            assert_eq!(read, size, "seed {seed}: every record");
            let named = targets(&decision);
            assert!(
                !named.is_empty() && named.iter().all(|(place, _)| FEW.contains(place)),
                "seed {seed}: {named:?}"
            );
        }
    });
    assert!(decided.join().is_ok(), "the room rule");
}

#[derive(Clone, Copy, Debug)]
enum Refused {
    NotReady,
    Over,
    Doubted,
}

fn decide_over_older_rows(name: &str, shed: bool, refused: Refused, older: bool) {
    const PLACES: [u32; 3] = [1, 2, 5];
    const OVER: usize = 8;
    const DOUBTED: usize = 11;
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    if shed {
        let binding = document.bindings.first_mut();
        binding.expect("the preset's binding").overload = Some(OverloadSpec {
            shed_when_all_vetoed: true,
            ..OverloadSpec::default()
        });
    }
    let (holding, writing) = (applied_of(document.clone()), applied_of(document));
    let clock = DecisionClock::new();
    let workers = fleet(DRAW_FROM);
    for place in PLACES {
        let worker = &workers[place as usize];
        match refused {
            Refused::NotReady => worker.set_status(WorkerStatus::NotReady),
            Refused::Over => {
                worker.set_overloaded(true);
            }
            Refused::Doubted => {
                worker.set_stall(Some(StallReason::Wedged));
            }
        }
    }
    let held_pool = PoolRecords::new(&workers, &holding, &clock);
    let written_pool = PoolRecords::new(&workers, &writing, &clock);
    let cx = Constraints {
        places: Some(&PLACES),
        ..Constraints::default()
    };
    let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
    for seed in 0..8u64 {
        let now = Instant::now();
        let request = RequestFacts {
            seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
            ..single()
        };
        if seed == 1 && !older {
            // The thread's whole write is behind it: the two workers turn.
            workers[OVER].set_overloaded(true);
            workers[DOUBTED].set_stall(Some(StallReason::Wedged));
        }
        if seed > 0 && older {
            with_buffers(|buffers| {
                buffers.whole[OVER].health.overloaded = true;
                buffers.whole[DOUBTED].health.stalled = true;
            });
        }

        let live = Live::at(holding.engine(), &clock, now, None, None);
        let mut facts = request;
        RECORDS_WRITTEN.with(|written| written.set(0));
        let held = decide(
            holding.engine(),
            &held_pool,
            &workers,
            &live,
            &mut facts,
            &cx,
        );
        let read = RECORDS_WRITTEN.with(Cell::get) as usize;
        let places = if seed == 0 { DRAW_FROM } else { PLACES.len() };
        assert_eq!(read, places, "seed {seed}: the records written");

        let live = Live::at(writing.engine(), &clock, now, None, None);
        let mut facts = request;
        facts.now_micros = live.now_micros();
        let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
        let whole = writing
            .engine()
            .decide(&facts, &pool_facts, written, &cx, &mut scratch);
        assert_eq!(answer(&held), answer(&whole), "seed {seed}");
    }
}

#[test]
fn a_request_whose_every_place_is_refused_is_the_whole_writes_over_older_rows() {
    for name in ["round_robin", "power_of_two"] {
        for shed in [false, true] {
            for refused in [Refused::NotReady, Refused::Over, Refused::Doubted] {
                for older in [true, false] {
                    let decided = std::thread::spawn(move || {
                        decide_over_older_rows(name, shed, refused, older);
                    });
                    assert!(
                        decided.join().is_ok(),
                        "{name}, a binding that sheds: {shed}, places {refused:?}, the rows say \
                         it: {older}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_request_that_names_rows_held_to_places_reads_the_rows_at_its_places_alone() {
    const PLACES: [u32; 4] = [1, 2, 5, 9];
    for (size, away, warm) in [(DRAW_FROM, 12, 14), (4 * DRAW_FROM, 40, 17)] {
        let decided = std::thread::spawn(move || {
            let holders = [
                AffinityHolder {
                    row: 9,
                    overlap_blocks: 12,
                    predicted_blocks: 0,
                },
                AffinityHolder {
                    row: away,
                    overlap_blocks: 30,
                    predicted_blocks: 0,
                },
            ];
            let warming = [warm];
            let named = AffinityRows {
                holders: &holders,
                warming: &warming,
                ..AffinityRows::default()
            };
            let document = PolicySpec::preset("cache_aware").expect("a built-in preset");
            let (holding, writing) = (applied_of(document.clone()), applied_of(document));
            let clock = DecisionClock::new();
            let (workers, loads) = mixed_fleet(size);
            let held_pool = PoolRecords::new(&workers, &holding, &clock);
            let written_pool = PoolRecords::new(&workers, &writing, &clock);
            let cx = Constraints {
                places: Some(&PLACES),
                ..Constraints::default()
            };
            let refused = Health {
                healthy: false,
                breaker_open: true,
                stalled: true,
                draining: true,
                overloaded: true,
            };
            let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
            for seed in 0..32u64 {
                let now = Instant::now();
                let request = RequestFacts {
                    seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                    named: Some(named),
                    ..single()
                };
                with_buffers(|buffers| {
                    for (at, row) in (0u32..).zip(buffers.whole.iter_mut()) {
                        if !PLACES.contains(&at) {
                            row.health = refused;
                            row.in_flight = u32::MAX;
                            row.load = None;
                        }
                    }
                });

                let live = Live::at(holding.engine(), &clock, now, Some(&loads), None);
                let mut facts = request;
                let unsaid = held_pool.facts(&live, false);
                let drawn = holding.engine().drawn_for(&facts, &unsaid, held_pool.len());
                assert!(drawn.is_some(), "seed {seed}: a draw's but for the places");
                RECORDS_WRITTEN.with(|written| written.set(0));
                let held = decide(
                    holding.engine(),
                    &held_pool,
                    &workers,
                    &live,
                    &mut facts,
                    &cx,
                );
                let read = RECORDS_WRITTEN.with(Cell::get) as usize;
                let places = if seed == 0 { size } else { PLACES.len() };
                assert_eq!(read, places, "seed {seed}: the records written");

                let live = Live::at(writing.engine(), &clock, now, Some(&loads), None);
                let mut facts = request;
                facts.now_micros = live.now_micros();
                let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
                let whole =
                    writing
                        .engine()
                        .decide(&facts, &pool_facts, written, &cx, &mut scratch);

                assert!(!held.trace().drew_first(), "seed {seed}: no draw's");
                assert!(!targets(&whole).is_empty(), "seed {seed}: a pick");
                assert_eq!(
                    targets(&held),
                    targets(&whole),
                    "seed {seed}: the whole write's targets"
                );
            }
        });
        assert!(decided.join().is_ok(), "{size} workers");
    }
}

#[test]
fn a_request_a_canary_leaves_held_to_places_reads_the_rows_at_its_places_alone() {
    use crate::document::spec::CanarySpec;

    const PLACES: [u32; 4] = [1, 2, 5, 9];
    for size in [DRAW_FROM, 4 * DRAW_FROM] {
        let decided = std::thread::spawn(move || {
            let mut document = PolicySpec::preset("power_of_two").expect("a built-in preset");
            let own = document.bindings[0]
                .profile
                .as_ref()
                .and_then(ProfileNames::one);
            let own = own.expect("a binding of one profile");
            let copy = document.profiles.get(own).expect("the profile it names");
            let copy = copy.clone();
            document.profiles.insert("next".into(), copy);
            let share = r#"{ "profile": "next", "percent": 50 }"#;
            let share: CanarySpec = serde_json::from_str(share).expect("a canary");
            document.bindings[0].canary = Some(share);
            let (holding, writing) = (applied_of(document.clone()), applied_of(document));
            let clock = DecisionClock::new();
            let (workers, loads) = mixed_fleet(size);
            let held_pool = PoolRecords::new(&workers, &holding, &clock);
            let written_pool = PoolRecords::new(&workers, &writing, &clock);
            let cx = Constraints {
                places: Some(&PLACES),
                ..Constraints::default()
            };
            let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
            let (mut left, mut taken) = (0, 0);
            for seed in 0..32u64 {
                let now = Instant::now();
                let request = RequestFacts {
                    seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                    ..single()
                };

                let live = Live::at(holding.engine(), &clock, now, Some(&loads), None);
                let mut facts = request;
                let unsaid = held_pool.facts(&live, false);
                let leaves = holding
                    .engine()
                    .drawn_by_request(&facts, &unsaid, held_pool.len())
                    .is_some();
                RECORDS_WRITTEN.with(|written| written.set(0));
                let held = decide_by_request(
                    holding.engine(),
                    &held_pool,
                    &workers,
                    &live,
                    &mut facts,
                    &cx,
                );
                let read = RECORDS_WRITTEN.with(Cell::get) as usize;
                let places = if leaves && seed > 0 {
                    PLACES.len()
                } else {
                    size
                };
                assert_eq!(read, places, "seed {seed}: the records written");
                left += usize::from(leaves);
                taken += usize::from(!leaves);

                let live = Live::at(writing.engine(), &clock, now, Some(&loads), None);
                let mut facts = request;
                facts.now_micros = live.now_micros();
                let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
                let whole = writing.engine().decide_by_request(
                    &facts,
                    &pool_facts,
                    written,
                    &cx,
                    &mut scratch,
                );

                assert!(!held.trace().drew_first(), "seed {seed}: no draw's");
                assert!(!targets(&whole).is_empty(), "seed {seed}: a pick");
                assert_eq!(
                    targets(&held),
                    targets(&whole),
                    "seed {seed}: the whole write's targets"
                );
            }
            assert!(
                left > 0 && taken > 0,
                "the canary leaves {left} requests and takes {taken}"
            );
        });
        assert!(decided.join().is_ok(), "{size} workers");
    }
}

#[test]
fn power_of_two_draws_bounded_records_from_precomputed_places_on_mixed_tls_pool() {
    use crate::{engine::framework::DRAW_BOUND, policies::power_of_two::PowerOfTwoMetric};

    const TOTAL: usize = 512;
    const TLS_POS: u32 = 0;

    let expected_places: Vec<u32> = (1..TOTAL as u32).collect();
    #[cfg(feature = "controller")]
    {
        use crate::{
            engine::view::WireModes,
            store::{GatewayId, Reachability},
            worker_host::reach::{ListReach, Projected, Reach},
        };

        let reach = ListReach::new((0..TOTAL).map(|i| Reach {
            wires: WireModes::GRPC,
            from: Reachability::Any,
            tls: i == TLS_POS as usize,
        }));
        let mut hold = None;
        let Projected::Narrowed(projected, undialed) =
            reach.project(GatewayId(1), None, None, false, &mut hold)
        else {
            panic!("expected narrowed non-TLS slice");
        };
        assert_eq!(undialed, 1);
        assert_eq!(projected, expected_places.as_slice());
    }
    let plain_places = expected_places.as_slice();

    let docs = [
        (
            "power_of_two",
            PolicySpec::preset("power_of_two").expect("preset"),
        ),
        (
            "power_of_two_count_first",
            PolicySpec::power_of_two(PowerOfTwoMetric::Requests).expect("count-first preset"),
        ),
    ];

    for (name, document) in docs {
        let (drawing, writing) = (applied_of(document.clone()), applied_of(document));
        let clock = DecisionClock::new();
        let workers = fleet(TOTAL);
        let drawn_pool = PoolRecords::new(&workers, &drawing, &clock);
        let written_pool = PoolRecords::new(&workers, &writing, &clock);
        let cx = Constraints {
            places: Some(plain_places),
            ..Constraints::default()
        };
        let (mut rows, mut scratch) = (Vec::new(), Scratch::default());
        for seed in 0..32u64 {
            let now = Instant::now();
            let req = RequestFacts {
                seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                ..single()
            };
            let live = Live::at(drawing.engine(), &clock, now, None, None);
            let mut facts = req;
            RECORDS_WRITTEN.with(|w| w.set(0));
            let got = decide(
                drawing.engine(),
                &drawn_pool,
                &workers,
                &live,
                &mut facts,
                &cx,
            );
            let read = RECORDS_WRITTEN.with(Cell::get);
            assert!(
                got.trace().drew_first(),
                "{name} seed {seed}: must draw directly from eligible places"
            );
            assert_eq!(
                read, 2,
                "{name} seed {seed}: healthy 511/512 pool must read only 2 records, read {read}"
            );
            let picked = targets(&got);
            assert_eq!(picked.len(), 2, "{name} seed {seed}: pick and alternate");
            assert!(
                picked.iter().all(|&(pos, _)| pos != TLS_POS),
                "{name} seed {seed}: must never select TLS worker: {picked:?}"
            );

            let live = Live::at(writing.engine(), &clock, now, None, None);
            let mut facts = req;
            facts.now_micros = live.now_micros();
            let (written, pool_facts) = written_pool.write(&workers, &live, &mut rows);
            let whole = writing
                .engine()
                .decide(&facts, &pool_facts, written, &cx, &mut scratch);
            assert_eq!(
                targets(&got),
                targets(&whole),
                "{name} seed {seed}: drawn targets must match whole write"
            );
        }

        let (mixed, loads) = mixed_fleet(TOTAL);
        let drawn_mixed = PoolRecords::new(&mixed, &drawing, &clock);
        let written_mixed = PoolRecords::new(&mixed, &writing, &clock);
        for seed in 0..32u64 {
            let now = Instant::now();
            let req = RequestFacts {
                seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                ..single()
            };
            let live = Live::at(drawing.engine(), &clock, now, Some(&loads), None);
            let mut facts = req;
            RECORDS_WRITTEN.with(|w| w.set(0));
            let got = decide(
                drawing.engine(),
                &drawn_mixed,
                &mixed,
                &live,
                &mut facts,
                &cx,
            );
            let read = RECORDS_WRITTEN.with(Cell::get);
            assert!(
                got.trace().drew_first(),
                "{name} mixed seed {seed}: must stay on bounded draw"
            );
            assert!(
                read <= 2 + DRAW_BOUND,
                "{name} mixed seed {seed}: bounded reads exceeded ({read})"
            );
            assert!(
                targets(&got).iter().all(|&(pos, _)| pos != TLS_POS),
                "{name} mixed seed {seed}: must never select TLS worker"
            );

            let live = Live::at(writing.engine(), &clock, now, Some(&loads), None);
            let mut facts = req;
            facts.now_micros = live.now_micros();
            let (written, pool_facts) = written_mixed.write(&mixed, &live, &mut rows);
            let whole = writing
                .engine()
                .decide(&facts, &pool_facts, written, &cx, &mut scratch);
            assert_eq!(
                targets(&got),
                targets(&whole),
                "{name} mixed seed {seed}: drawn targets must match whole write"
            );
        }
    }
}

#[test]
fn exhausted_power_of_two_draw_over_sparse_places_only_writes_eligible_rows() {
    use crate::policies::power_of_two::PowerOfTwoMetric;

    const TOTAL: usize = 512;
    const ELIGIBLE: usize = 16;

    let places: Vec<u32> = (0..ELIGIBLE as u32).map(|i| i * 17).collect();
    let docs = [
        (
            "power_of_two",
            PolicySpec::preset("power_of_two").expect("preset"),
        ),
        (
            "power_of_two_count_first",
            PolicySpec::power_of_two(PowerOfTwoMetric::Requests).expect("count-first preset"),
        ),
    ];

    for (name, document) in docs {
        let spec = applied_of(document);
        let clock = DecisionClock::new();
        let workers = fleet(TOTAL);
        for &pos in &places {
            workers[pos as usize].set_status(WorkerStatus::NotReady);
        }
        let pool = PoolRecords::new(&workers, &spec, &clock);
        let cx = Constraints {
            places: Some(&places),
            ..Constraints::default()
        };

        for seed in 0..8u64 {
            let now = Instant::now();
            let live = Live::at(spec.engine(), &clock, now, None, None);
            let mut facts = RequestFacts {
                seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                ..single()
            };
            RECORDS_WRITTEN.with(|w| w.set(0));
            let got = decide(spec.engine(), &pool, &workers, &live, &mut facts, &cx);
            let read = RECORDS_WRITTEN.with(Cell::get) as usize;
            assert!(
                !got.trace().drew_first(),
                "{name} seed {seed}: all-NotReady places must exhaust the draw"
            );
            assert!(
                matches!(got, Decision::Shed(_)),
                "{name} seed {seed}: excluded Ready rows must not be picked"
            );
            assert_eq!(
                read, ELIGIBLE,
                "{name} seed {seed}: exhausted sparse draw must write only the {ELIGIBLE} eligible rows, wrote {read}"
            );
        }

        // One Ready row among 16 eligible still exhausts 8 refusals on most seeds and must touch
        // only eligible rows while still selecting that Ready worker.
        let one_ready = places[0];
        workers[one_ready as usize].set_status(WorkerStatus::Ready);
        let unsaid = pool.facts(
            &Live::at(spec.engine(), &clock, Instant::now(), None, None),
            false,
        );
        let mut rows = vec![Candidate::default(); TOTAL];
        let mut scratch = Scratch::default();
        let mut exhausted = 0usize;
        for seed in 0..32u64 {
            let req = RequestFacts {
                seed: seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1,
                ..single()
            };
            let drawn = spec
                .engine()
                .drawn_for(&req, &unsaid, TOTAL)
                .expect("power_of_two draws");
            let mut touched = Vec::new();
            let mut write = |fixed: &Candidate, row: &mut Candidate| {
                touched.push(fixed.position);
                *row = *fixed;
                row.health.healthy =
                    fixed.position == one_ready || !places.contains(&fixed.position);
            };
            let got = spec.engine().decide_drawn::<false>(
                drawn,
                &req,
                &unsaid,
                &pool.fixed,
                &mut rows,
                &mut write,
                &cx,
                &mut scratch,
            );
            assert!(
                !got.trace().drew_first(),
                "{name} seed {seed}: single Ready eligible worker cannot form a 2-row draw"
            );
            exhausted += 1;
            let picked = targets(&got);
            assert_eq!(
                picked.len(),
                1,
                "{name} seed {seed}: fallback picks the one Ready place"
            );
            assert_eq!(picked[0].0, one_ready, "{name} seed {seed}");
            assert!(
                touched.iter().all(|pos| places.contains(pos)),
                "{name} seed {seed}: fallback touched excluded row outside places: {touched:?}"
            );
            assert_eq!(
                touched.len(),
                ELIGIBLE,
                "{name} seed {seed}: fallback must write each of the {ELIGIBLE} eligible places once"
            );
        }
        assert_eq!(exhausted, 32);
    }
}
