//! A session pin is found through the pool's index of places in O(1), at any pool size and across
//! list generations. With duplicate worker ids the index is empty and a scan finds the pin.

use super::*;

fn places_of(pool: &[Candidate]) -> FxHashMap<WorkerId, u32> {
    let mut map = FxHashMap::with_capacity_and_hasher(pool.len(), Default::default());
    for (at, row) in pool.iter().enumerate() {
        if map.insert(row.id, at as u32).is_some() {
            map.clear();
            break;
        }
    }
    map
}

fn decide_keyed_indexed(
    engine: &Engine,
    pool: &[Candidate],
    places: &FxHashMap<WorkerId, u32>,
    generation: u64,
    key: u64,
    now: u64,
    cx: &Constraints<'_>,
) -> Decision {
    let facts = RequestFacts {
        model: "m",
        session_key: Identity::hashed(key),
        now_micros: now,
        session_counted: true,
        ..RequestFacts::default()
    };
    let pool_facts = PoolFacts {
        pool_size: pool.len() as u32,
        membership_epoch: generation,
        generation,
        places: Some(places),
        ..PoolFacts::default()
    };
    let mut scratch = Scratch::new();
    engine.decide(&facts, &pool_facts, pool, cx, &mut scratch)
}

fn place_keyed_indexed(
    engine: &Engine,
    pool: &[Candidate],
    places: &FxHashMap<WorkerId, u32>,
    generation: u64,
    key: u64,
    now: u64,
) -> Target {
    let decision = decide_keyed_indexed(
        engine,
        pool,
        places,
        generation,
        key,
        now,
        &Constraints::default(),
    );
    let pick = decision.pick().expect("a pick");
    let target = *pick.targets.first().expect("a target");
    let lease = Lease {
        session: session(key),
        session_verdict: pick.session_verdict,
        issued_micros: now,
        ..Lease::default()
    };
    engine.on_dispatched(&lease, &target, Side::Single, 0);
    target
}

/// Indexed pin lookup resolves without scanning `kept_where` at 8 and 512 workers, including partial kept sets and places.
#[test]
fn a_pin_lookup_with_a_pool_index_does_not_scan_at_8_or_512_workers() {
    for size in [8u32, 512u32] {
        let engine = session_engine(SESSIONS);
        let mut pool: Vec<Candidate> = (0..size).map(|i| candidate(i, 5)).collect();
        let last = (size - 1) as usize;
        pool[last].in_flight = 0;
        let places = places_of(&pool);

        let pinned = place_keyed_indexed(&engine, &pool, &places, 1, 77, 10);
        assert_eq!(pinned.position, size - 1);
        pool[last].in_flight = 9;

        // All rows kept (O(1) whole-pool membership path).
        let _ = take_kept_where_tested();
        let hit = decide_keyed_indexed(&engine, &pool, &places, 1, 77, 20, &Constraints::default());
        let pick = hit.pick().expect("pinned pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(pick.targets.first().map(|t| t.position), Some(size - 1));
        assert_eq!(take_kept_where_tested(), 0, "all kept at {size} workers");

        // Subset kept (one unhealthy row exercises binary search over ascending kept).
        pool[0].health.healthy = false;
        let _ = take_kept_where_tested();
        let hit = decide_keyed_indexed(&engine, &pool, &places, 1, 77, 30, &Constraints::default());
        assert_eq!(
            hit.pick()
                .expect("pinned pick")
                .targets
                .first()
                .map(|t| t.position),
            Some(size - 1)
        );
        assert_eq!(take_kept_where_tested(), 0, "subset kept at {size} workers");
        pool[0].health.healthy = true;

        // Places-restricted subset (odd rows include last).
        let allowed: Vec<u32> = (0..size).filter(|i| i % 2 == 1).collect();
        let held = Constraints {
            places: Some(&allowed),
            ..Constraints::default()
        };
        let _ = take_kept_where_tested();
        let hit = decide_keyed_indexed(&engine, &pool, &places, 1, 77, 40, &held);
        assert_eq!(
            hit.pick()
                .expect("pinned pick")
                .targets
                .first()
                .map(|t| t.position),
            Some(size - 1)
        );
        assert_eq!(take_kept_where_tested(), 0, "places kept at {size} workers");
    }
}

/// Leaving workers miss the list's index in O(1) and fall back to failover or fresh placement.
#[test]
fn a_pinned_worker_that_left_the_pool_falls_back_in_o1() {
    let engine = session_engine(SessionRule {
        recovery: Recovery::Original,
        ..SESSIONS
    });
    let mut pool: Vec<Candidate> = (0..512).map(|i| candidate(i, 5)).collect();
    pool[500].in_flight = 0;
    pool[400].in_flight = 1;
    let places = places_of(&pool);
    let primary = place_keyed_indexed(&engine, &pool, &places, 1, 91, 10);
    assert_eq!(primary.id, WorkerId(600));

    // Create a failover pin on worker 400 while 500 is briefly down, then restore 500.
    pool[500].health.healthy = false;
    let failover = place_keyed_indexed(&engine, &pool, &places, 1, 91, 20);
    assert_eq!(failover.id, WorkerId(500));
    pool[500].health.healthy = true;
    assert_eq!(
        engine.sessions().pins(session(91)),
        Some([primary.id, failover.id])
    );

    // Primary leaves the pool: O(1) lookup falls back to failover without scanning.
    let mut without_primary: Vec<Candidate> = pool
        .iter()
        .copied()
        .filter(|c| c.id != primary.id)
        .enumerate()
        .map(|(i, mut c)| {
            c.position = i as u32;
            c
        })
        .collect();
    let places2 = places_of(&without_primary);
    let _ = take_kept_where_tested();
    let decision = decide_keyed_indexed(
        &engine,
        &without_primary,
        &places2,
        2,
        91,
        30,
        &Constraints::default(),
    );
    let pick = decision.pick().expect("failover pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|t| t.id), Some(failover.id));
    assert_eq!(take_kept_where_tested(), 0);

    // Failover leaves too: O(1) misses for both pins, fresh placement claims a standing worker.
    without_primary.retain(|c| c.id != failover.id);
    for (i, c) in without_primary.iter_mut().enumerate() {
        c.position = i as u32;
    }
    without_primary[10].in_flight = 0;
    let places3 = places_of(&without_primary);
    let _ = take_kept_where_tested();
    let decision = decide_keyed_indexed(
        &engine,
        &without_primary,
        &places3,
        3,
        91,
        40,
        &Constraints::default(),
    );
    let pick = decision.pick().expect("fresh pick");
    let chosen = pick.targets.first().expect("a target").id;
    assert_eq!(chosen, without_primary[10].id);
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(chosen));
    assert_eq!(take_kept_where_tested(), 0);
}

/// Unhealthy pinned workers fail the binary-search membership check and fall back cleanly.
#[test]
fn an_unhealthy_pinned_worker_falls_back_in_o1() {
    let engine = session_engine(SessionRule {
        recovery: Recovery::Original,
        ..SESSIONS
    });
    let mut pool: Vec<Candidate> = (0..512).map(|i| candidate(i, 5)).collect();
    pool[500].in_flight = 0;
    pool[400].in_flight = 1;
    let places = places_of(&pool);
    let primary = place_keyed_indexed(&engine, &pool, &places, 1, 92, 10);
    assert_eq!(primary.position, 500);

    pool[500].health.healthy = false;
    let _ = take_kept_where_tested();
    let failover = place_keyed_indexed(&engine, &pool, &places, 1, 92, 20);
    assert_eq!(failover.position, 400);
    assert_eq!(take_kept_where_tested(), 0);

    // Primary recovers, then goes unhealthy again: failover is followed in O(1).
    pool[500].health.healthy = true;
    assert_eq!(
        place_keyed_indexed(&engine, &pool, &places, 1, 92, 30).position,
        500
    );
    pool[500].health.healthy = false;
    let _ = take_kept_where_tested();
    let decision =
        decide_keyed_indexed(&engine, &pool, &places, 1, 92, 40, &Constraints::default());
    let pick = decision.pick().expect("failover pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(400));
    assert_eq!(take_kept_where_tested(), 0);

    // Both pins unhealthy: neither is chosen, fresh healthy worker is claimed in O(1).
    pool[400].health.healthy = false;
    pool[12].in_flight = 0;
    let _ = take_kept_where_tested();
    let decision =
        decide_keyed_indexed(&engine, &pool, &places, 1, 92, 50, &Constraints::default());
    let pick = decision.pick().expect("fresh pick");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(12));
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(pool[12].id));
    assert_eq!(take_kept_where_tested(), 0);
}

/// A pin made in one list generation resolves to its worker's new position in the next generation.
#[test]
fn a_pinned_worker_in_a_new_list_generation_is_followed_at_its_new_position() {
    let engine = session_engine(SESSIONS);
    let mut gen1: Vec<Candidate> = (0..512).map(|i| candidate(i, 5)).collect();
    gen1[500].in_flight = 0;
    let places1 = places_of(&gen1);
    let pinned = place_keyed_indexed(&engine, &gen1, &places1, 1, 93, 10);
    assert_eq!(pinned.position, 500);
    let pinned_id = pinned.id;

    // Generation 2: shift and replace workers so `pinned_id` sits at 17 and a new worker sits at 500.
    let mut gen2: Vec<Candidate> = (0..512)
        .map(|i| Candidate {
            position: i,
            id: WorkerId(10_000 + u64::from(i)),
            key: 10_000 + i,
            health: Health {
                healthy: true,
                ..Health::default()
            },
            in_flight: 1,
            ..Candidate::default()
        })
        .collect();
    gen2[17].id = pinned_id;
    gen2[17].in_flight = 9;
    let places2 = places_of(&gen2);

    // All healthy in generation 2: resolves to new position 17, not 500.
    let _ = take_kept_where_tested();
    let hit = decide_keyed_indexed(&engine, &gen2, &places2, 2, 93, 20, &Constraints::default());
    let pick = hit.pick().expect("pinned in gen2");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.trace.generation, 2);
    assert_eq!(pick.targets.first().map(|t| t.id), Some(pinned_id));
    assert_eq!(pick.targets.first().map(|t| t.position), Some(17));
    assert_eq!(take_kept_where_tested(), 0);

    // Partial kept set in generation 2 (row 0 unhealthy): binary search still finds row 17 without scanning.
    gen2[0].health.healthy = false;
    let _ = take_kept_where_tested();
    let hit = decide_keyed_indexed(&engine, &gen2, &places2, 2, 93, 30, &Constraints::default());
    let pick = hit.pick().expect("pinned in gen2 subset");
    assert_eq!(pick.targets.first().map(|t| t.id), Some(pinned_id));
    assert_eq!(pick.targets.first().map(|t| t.position), Some(17));
    assert_eq!(take_kept_where_tested(), 0);

    // A stale map from gen1 cannot misroute to the wrong worker at index 500.
    let hit = decide_keyed_indexed(&engine, &gen2, &places1, 2, 93, 40, &Constraints::default());
    let pick = hit.pick().expect("pinned under stale map");
    assert_eq!(pick.targets.first().map(|t| t.id), Some(pinned_id));
    assert_eq!(pick.targets.first().map(|t| t.position), Some(17));
}

/// Both the lifted kept-key cap check, Claim::Standing, and indexed respill with a capped alternate resolve without scanning.
#[test]
fn claim_standing_and_kept_cap_check_resolve_in_o1() {
    // 1) Claim::Standing via renamed pin.
    let engine = session_engine(SESSIONS);
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[60].in_flight = 0;
    pool[10].in_flight = 1;
    let places = places_of(&pool);
    let home = place_keyed_indexed(&engine, &pool, &places, 1, 94, 10);
    assert_eq!(home.position, 60);
    let stands = WorkerId(90_000);
    engine.on_membership(&Membership::Replaced {
        old: home.id,
        new: stands,
    });
    engine.pins_follow(home.id, stands);
    // `home.id` is still in `pool` while the pin holds `stands`, so lookup misses and
    // `place` picks `home.id` again; `claim` answers `Claim::Standing(home.id, ..)` and
    // `at_cap` runs `hand_on`/`respill` (which keeps the single target when the pin wins again).
    pool[60].session_in_flight = SESSIONS.inflight_cap;
    let _ = take_kept_where_tested();
    let handed = decide_keyed_indexed(&engine, &pool, &places, 1, 94, 100, &Constraints::default());
    let pick = handed.pick().expect("standing claim handled");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.len(), 1);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(60));
    assert_eq!(take_kept_where_tested(), 0);

    // 2) KEPT && pins.contains(&first) with inflight_cap != 0.
    let mut kept_engine = session_engine_of(
        Profile {
            name: "kept".into(),
            filters: vec![Box::new(Healthy), Box::new(NotOverloaded)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        },
        SESSIONS,
    );
    kept_engine.places_by_key(0);
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[60].in_flight = 0;
    let places = places_of(&pool);
    let owner = place_keyed_indexed(&kept_engine, &pool, &places, 1, 95, 10);
    assert_eq!(owner.position, 60);
    // Owner is overloaded and at cap: unlifted pass filters it out, lifted pass picks it again,
    // cap check triggers hand_on/respill onto an un-overloaded worker under cap.
    pool[60].health.overloaded = true;
    pool[60].session_in_flight = SESSIONS.inflight_cap;
    pool[10].in_flight = 1;
    let _ = take_kept_where_tested();
    let handed = decide_keyed_indexed(
        &kept_engine,
        &pool,
        &places,
        1,
        95,
        20,
        &Constraints::default(),
    );
    let pick = handed.pick().expect("respill on kept pin");
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(10));
    assert_eq!(take_kept_where_tested(), 0);

    // 3) Indexed respill drops a capped alternate directly from `candidates[row]`.
    let respill_engine = session_engine(SESSIONS);
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[60].in_flight = 0;
    let places = places_of(&pool);
    let home = place_keyed_indexed(&respill_engine, &pool, &places, 1, 97, 10);
    assert_eq!(home.position, 60);
    pool[60].in_flight = 9;
    pool[60].session_in_flight = SESSIONS.inflight_cap;
    pool[10].in_flight = 0;
    pool[11].in_flight = 1;
    pool[11].session_in_flight = SESSIONS.inflight_cap;
    pool[12].in_flight = 2;
    let _ = take_kept_where_tested();
    let decision = decide_keyed_indexed(
        &respill_engine,
        &pool,
        &places,
        1,
        97,
        20,
        &Constraints::default(),
    );
    let pick = decision.pick().expect("respill with alternates");
    assert_eq!(pick.session_verdict, SessionVerdict::Respill);
    let positions: Vec<u32> = pick.targets.iter().map(|t| t.position).collect();
    assert_eq!(positions[0], 10);
    assert!(!positions.contains(&11), "capped alternate must be dropped");
    assert!(positions.contains(&12), "uncapped alternate stays");
    assert_eq!(take_kept_where_tested(), 0);
}

/// Duplicate worker ids leave the map empty and fall back to exact scan behavior.
#[test]
fn a_pool_with_duplicate_worker_ids_keeps_exact_pin_behavior() {
    let engine = session_engine(SESSIONS);
    let mut pool = vec![candidate(0, 0), candidate(1, 5), candidate(2, 5)];
    pool[1].id = pool[0].id;
    let places = places_of(&pool);
    assert!(places.is_empty(), "duplicate ids clear the index");
    let first = place_keyed_indexed(&engine, &pool, &places, 1, 96, 10);
    assert_eq!(first.position, 0);
    pool[0].health.healthy = false;
    let next = decide_keyed_indexed(&engine, &pool, &places, 1, 96, 20, &Constraints::default());
    let pick = next.pick().expect("duplicate row still pinned");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(1));
}

/// Pin lookup on a full-path InProcess binding stays O(1) at 8 and 512 workers and across list generations.
#[cfg(feature = "in-process")]
#[test]
fn a_full_path_session_pin_lookup_does_not_grow_with_pool_size() {
    use smg_worker::{
        identity::{
            basic::{ConnectionMode, Worker},
            builder::BasicWorkerBuilder,
        },
        model_card::ModelCard,
        test_support::no_health_check,
        worker::{WorkerSpec, WorkerStatus, WorkerType},
    };

    use crate::{
        document::{AppliedSpec, MANUAL_SESSION_HEADER},
        engine::{
            in_process::InProcess, records::worker_id, PlaceRequest, PublishedList, WorkerLists,
        },
        tracking::lease::TransportClass,
    };

    let make_worker = |port: usize| -> Arc<dyn Worker> {
        let spec = WorkerSpec {
            worker_type: WorkerType::Regular,
            ..WorkerSpec::new(format!("http://10.0.0.1:{port}"))
        };
        let w = <BasicWorkerBuilder>::from_spec(spec)
            .connection_mode(ConnectionMode::Http)
            .model(ModelCard::new("m"))
            .health_config(no_health_check())
            .build();
        w.set_status(WorkerStatus::Ready);
        Arc::new(w) as Arc<dyn Worker>
    };

    let measure = |workers_count: usize| -> usize {
        let mut document = PolicySpec::preset("manual").expect("manual preset");
        let rr = PolicySpec::preset("round_robin").expect("round_robin preset");
        document.profiles = rr.profiles;
        let twin = document.profiles["round_robin"].clone();
        document.profiles.insert("twin".into(), twin);
        document.bindings[0].profile = Some(spec::ProfileNames::One("round_robin".into()));
        document.bindings[0].shadow = Some(spec::ShadowSpec::Profile("twin".into()));
        let rule = document.sessions.get_mut("manual").expect("manual rule");
        rule.assignment = Assignment::Delegate;
        let spec = AppliedSpec::validate(&document).expect("valid spec");
        let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(spec)));
        let workers: Vec<Arc<dyn Worker>> =
            (0..workers_count).map(|i| make_worker(8000 + i)).collect();
        let last_id = worker_id(workers[workers_count - 1].as_ref());
        let list = PublishedList::new(workers.clone().into());
        let mut target_key = None;
        for k in 1..=(workers_count as u64 * 4) {
            let key = format!("sess-{k}");
            let headers = [(MANUAL_SESSION_HEADER, key.as_str())];
            let mut req = PlaceRequest::of("m", WorkerLists::Single(list.lent()));
            req.headers = &headers;
            let mut placement = engine.place(&req).expect("placed");
            let id = placement.id();
            placement.sent(Side::Single);
            let end = Outcome::reported(200, TransportClass::Ok).with_served(Side::Single, id);
            placement.ended(Side::Single, end);
            if id == last_id {
                target_key = Some(key);
                break;
            }
        }
        let key = target_key.expect("last worker pinned");
        let _ = take_kept_where_tested();
        let headers = [(MANUAL_SESSION_HEADER, key.as_str())];
        let mut req = PlaceRequest::of("m", WorkerLists::Single(list.lent()));
        req.headers = &headers;
        let placement = engine.place(&req).expect("pinned hit");
        assert_eq!(placement.id(), last_id);
        let tested = take_kept_where_tested();

        // New list generation: remove worker 0 so the pinned worker moves to index `workers_count - 2`.
        let shifted: Vec<Arc<dyn Worker>> = workers[1..].to_vec();
        let list2 = PublishedList::new(shifted.into());
        let _ = take_kept_where_tested();
        let mut req2 = PlaceRequest::of("m", WorkerLists::Single(list2.lent()));
        req2.headers = &headers;
        let placement2 = engine
            .place(&req2)
            .expect("pinned hit in new list generation");
        assert_eq!(placement2.id(), last_id);
        assert_eq!(take_kept_where_tested(), 0);
        tested
    };

    let at_8 = measure(8);
    let at_512 = measure(512);
    assert_eq!(at_8, 0, "expected no kept_where scan at 8 workers");
    assert_eq!(at_512, 0, "expected no kept_where scan at 512 workers");
}

/// Narrowed pools resolve pinned rows via binary search over ascending `buf.kept` without scanning.
#[test]
fn a_narrowed_pool_resolves_pinned_rows_by_binary_search_without_scanning() {
    let engine = session_engine(SESSIONS);
    let mut pool: Vec<Candidate> = (0..512).map(|i| candidate(i, 5)).collect();
    let places = places_of(&pool);

    // Pin workers at the front (0), middle (252), back (511), and an excluded slot (13).
    for &(key, pos) in &[(101u64, 0usize), (102, 252), (103, 511), (104, 13)] {
        pool[pos].in_flight = 0;
        let placed = place_keyed_indexed(&engine, &pool, &places, 1, key, 10);
        assert_eq!(placed.position, pos as u32);
        pool[pos].in_flight = 5;
    }

    // Narrow via health filter to multiples of 7 plus 511 (75 kept rows of 512).
    for (i, c) in pool.iter_mut().enumerate() {
        c.health.healthy = i.is_multiple_of(7) || i == 511;
    }
    for &(key, expected) in &[(101u64, 0u32), (102, 252), (103, 511)] {
        let _ = take_kept_where_tested();
        let hit =
            decide_keyed_indexed(&engine, &pool, &places, 1, key, 20, &Constraints::default());
        let pick = hit.pick().expect("narrowed pinned pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(pick.targets.first().map(|t| t.position), Some(expected));
        assert_eq!(take_kept_where_tested(), 0);
    }

    // Filtered-out pin (13) misses binary search and claims a healthy row without scanning.
    pool[7].in_flight = 0;
    let _ = take_kept_where_tested();
    let miss = decide_keyed_indexed(&engine, &pool, &places, 1, 104, 20, &Constraints::default());
    let pick = miss.pick().expect("fallback pick");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(7));
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(pool[7].id));
    assert_eq!(take_kept_where_tested(), 0);

    // Narrow further via `Constraints::places` (`open_held` / `keep_held` path).
    let subset = [0u32, 252, 511];
    let held = Constraints {
        places: Some(&subset),
        ..Constraints::default()
    };
    for &(key, expected) in &[(101u64, 0u32), (102, 252), (103, 511)] {
        let _ = take_kept_where_tested();
        let hit = decide_keyed_indexed(&engine, &pool, &places, 1, key, 30, &held);
        let pick = hit.pick().expect("held narrowed pinned pick");
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(pick.targets.first().map(|t| t.position), Some(expected));
        assert_eq!(take_kept_where_tested(), 0);
    }
}

/// A narrowing picker that permutes `buf.kept` must not break the `Claim::Standing` lookup.
#[test]
fn a_narrowing_picker_reordering_kept_preserves_claim_standing() {
    let engine = session_engine_of(
        Profile {
            name: "count-first".into(),
            filters: vec![Box::new(Healthy)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(CountFirst),
        },
        SESSIONS,
    );
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[60].in_flight = 0;
    let places = places_of(&pool);
    let home = place_keyed_indexed(&engine, &pool, &places, 1, 105, 10);
    assert_eq!(home.position, 60);

    // Rename `home.id` -> `stands` so initial lookup misses, `place` picks `home.id` again, and
    // `claim` answers `Claim::Standing(home.id, ..)`.
    let stands = WorkerId(91_000);
    engine.on_membership(&Membership::Replaced {
        old: home.id,
        new: stands,
    });
    engine.pins_follow(home.id, stands);

    // Partial kept set (row 0 unhealthy -> 63 < 64) forces the non-full path; `CountFirst::narrow`
    // swaps row 60 (`in_flight = 0`) to `kept[0]`, leaving `buf.kept` unsorted before `Claim::Standing`.
    // `home` at cap triggers `hand_on`/`respill` (which collapses targets to 1) only if `Claim::Standing` finds it.
    pool[0].health.healthy = false;
    pool[60].session_in_flight = SESSIONS.inflight_cap;
    let _ = take_kept_where_tested();
    let decision =
        decide_keyed_indexed(&engine, &pool, &places, 1, 105, 20, &Constraints::default());
    let pick = decision.pick().expect("standing claim after narrow");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.len(), 1);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(60));
    assert_eq!(take_kept_where_tested(), 0);
}

/// Staged (non-folded) filter passes keep `buf.kept` ascending and resolve pins via the pool index.
#[test]
fn a_staged_filter_pass_resolves_session_pins_via_pool_index() {
    #[derive(Debug)]
    struct KeepEven;
    impl Lifecycle for KeepEven {}
    impl Filter for KeepEven {
        fn name(&self) -> &'static str {
            "keep-even"
        }
        fn keep(&self, _: &RequestFacts<'_>, c: &Candidate, _: &Constraints<'_>) -> bool {
            c.position.is_multiple_of(2)
        }
    }

    let engine = session_engine_of(
        Profile {
            name: "staged".into(),
            filters: vec![Box::new(Healthy), Box::new(KeepEven)],
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        },
        SESSIONS,
    );
    let mut pool: Vec<Candidate> = (0..64).map(|i| candidate(i, 5)).collect();
    pool[62].in_flight = 0;
    let places = places_of(&pool);
    let pinned = place_keyed_indexed(&engine, &pool, &places, 1, 106, 10);
    assert_eq!(pinned.position, 62);
    pool[62].in_flight = 9;

    // 32 of 64 kept through the staged filter pass: resolves via index + binary search.
    let _ = take_kept_where_tested();
    let hit = decide_keyed_indexed(&engine, &pool, &places, 1, 106, 20, &Constraints::default());
    let pick = hit.pick().expect("staged pinned pick");
    assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
    assert_eq!(pick.targets.first().map(|t| t.position), Some(62));
    assert_eq!(take_kept_where_tested(), 0);

    // Unhealthy pinned row misses via binary search and claims another even row without scanning.
    pool[62].health.healthy = false;
    pool[4].in_flight = 0;
    let _ = take_kept_where_tested();
    let miss = decide_keyed_indexed(&engine, &pool, &places, 1, 106, 30, &Constraints::default());
    let pick = miss.pick().expect("staged fallback pick");
    assert_eq!(pick.targets.first().map(|t| t.position), Some(4));
    assert_eq!(pick.session_verdict, SessionVerdict::Claimed(pool[4].id));
    assert_eq!(take_kept_where_tested(), 0);
}

/// Paired session passes (both folded and staged) resolve pins through `PairPools::{prefill,decode}_places`.
#[test]
fn a_paired_session_pass_resolves_pins_through_side_places_maps() {
    #[derive(Debug)]
    struct KeepAllCustom;
    impl Lifecycle for KeepAllCustom {}
    impl Filter for KeepAllCustom {
        fn name(&self) -> &'static str {
            "keep-all-custom"
        }
        fn keep(&self, _: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
            true
        }
    }

    let make_side = |first_id: u64| -> Vec<Candidate> {
        let mut rows = classed_rows(&vec![1; 64]);
        for row in &mut rows {
            row.id = WorkerId(first_id + u64::from(row.position));
            row.in_flight = 5;
        }
        rows
    };

    for staged in [false, true] {
        let mut filters: Vec<Box<dyn Filter>> = vec![Box::new(Healthy)];
        if staged {
            filters.push(Box::new(KeepAllCustom));
        }
        let profile = Profile {
            name: if staged { "pair-staged" } else { "pair-folded" }.into(),
            filters,
            scorers: vec![WeightedScorer {
                scorer: Box::new(LeastRequests),
                weight: 1.0,
            }],
            picker: Box::new(Best),
        };
        let rule = SessionRule {
            assignment: Assignment::Delegate,
            inflight_cap: 0,
            ..SESSIONS
        };
        let binding = Binding {
            decode_profile: Some(0),
            sessions: Some(rule),
            ..pair_binding()
        };
        let engine = Engine::new(vec![profile], vec![binding], 1, Needs::default());

        let mut prefills = make_side(1_000);
        let mut decodes = make_side(2_000);
        prefills[60].in_flight = 0;
        decodes[58].in_flight = 0;
        let prefill_places = places_of(&prefills);
        let decode_places = places_of(&decodes);

        let facts = RequestFacts {
            session_key: Identity::hashed(107),
            now_micros: 10,
            ..request(7)
        };
        let mut scratch = Scratch::new();
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            prefill_places: Some(&prefill_places),
            decode_places: Some(&decode_places),
            ..PairPools::default()
        };
        let first = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = first.pick().expect("initial pair pick");
        let target = *pick.targets.first().expect("prefill target");
        let pair = target.pair.expect("decode target");
        assert_eq!((target.position, pair.decode_position), (60, 58));

        let prefill_lease = Lease {
            session: RequestFacts {
                phase: Phase::Prefill,
                ..facts
            }
            .session(),
            session_verdict: pick.session_verdict,
            ..Lease::default()
        };
        engine.on_dispatched(
            &prefill_lease,
            &Target {
                pair: None,
                ..target
            },
            Side::Prefill,
            0,
        );
        let decode_lease = Lease {
            session: RequestFacts {
                phase: Phase::Decode,
                ..facts
            }
            .session(),
            session_verdict: pair.decode_verdict.on(pair.decode_id),
            ..Lease::default()
        };
        engine.on_dispatched(
            &decode_lease,
            &Target {
                position: pair.decode_position,
                id: pair.decode_id,
                dp_rank: pair.decode_dp_rank,
                pair: None,
            },
            Side::Decode,
            0,
        );

        prefills[60].in_flight = 9;
        decodes[58].in_flight = 9;

        // 1) Full sides: O(1) whole-pool membership.
        let _ = take_kept_where_tested();
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            prefill_places: Some(&prefill_places),
            decode_places: Some(&decode_places),
            ..PairPools::default()
        };
        let hit = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = hit.pick().expect("pinned pair pick");
        let target = *pick.targets.first().expect("prefill target");
        let pair = target.pair.expect("decode target");
        assert_eq!((target.position, pair.decode_position), (60, 58));
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(take_kept_where_tested(), 0, "staged={staged} full sides");

        // 2) Narrowed sides (row 0 unhealthy -> 63 of 64 kept): index + binary search.
        prefills[0].health.healthy = false;
        decodes[0].health.healthy = false;
        let _ = take_kept_where_tested();
        let pools = PairPools {
            prefills: &prefills,
            decodes: &decodes,
            prefill_places: Some(&prefill_places),
            decode_places: Some(&decode_places),
            ..PairPools::default()
        };
        let hit = engine.decide_pair(
            &facts,
            &PoolFacts::default(),
            pools,
            &Constraints::default(),
            &Constraints::default(),
            &mut scratch,
        );
        let pick = hit.pick().expect("narrowed pinned pair pick");
        let target = *pick.targets.first().expect("prefill target");
        let pair = target.pair.expect("decode target");
        assert_eq!((target.position, pair.decode_position), (60, 58));
        assert_eq!(pick.session_verdict, SessionVerdict::Pinned);
        assert_eq!(
            take_kept_where_tested(),
            0,
            "staged={staged} narrowed sides"
        );
    }
}
