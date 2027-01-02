use super::*;
use crate::engine::demands::{References, RouteSupport};

type Stated = (bool, DemandFacts);

fn stating(stated: &[Stated]) -> PoolRecords {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    let mut rows = stated.iter().copied();
    PoolRecords::with_fixed_facts(&fleet(stated.len()), &spec, &clock, |_| {
        let (vision, demands) = rows.next().expect("a row a worker");
        FixedFacts {
            vision,
            demands,
            ..FixedFacts::default()
        }
    })
}

fn on(runtime: u32, window: u32) -> Stated {
    let facts = DemandFacts {
        runtime,
        window,
        ..DemandFacts::default()
    };
    (false, facts)
}

/// Among the first failures of the rows judged, report the last in `UnmetDemand` order.
fn by_rows(
    stated: &[Stated],
    demands: Demands,
    among: Option<&[u32]>,
) -> (Option<UnmetDemand>, Vec<u32>) {
    let every: Vec<u32> = (0..stated.len() as u32).collect();
    let mut kept = Vec::new();
    let mut unmet = None;
    for &place in among.unwrap_or(&every) {
        let Some(&(vision, facts)) = stated.get(place as usize) else {
            continue;
        };
        match demands.unmet_by(vision, facts) {
            None => kept.push(place),
            failed => unmet = unmet.max(failed),
        }
    }
    (unmet, kept)
}

fn judged(
    pool: &PoolRecords,
    demands: Demands,
    among: Option<&[u32]>,
) -> (Option<UnmetDemand>, Vec<u32>) {
    // A list its caller wrote before: the walk clears it.
    let mut kept = vec![u32::MAX; 3];
    let unmet = pool.meeting(demands, among, &mut kept);
    (unmet, kept)
}

fn kinds_of(stated: &[Stated]) -> Option<usize> {
    stating(stated).kinds.as_ref().map(Kinds::count)
}

#[test]
fn a_list_keeps_kinds_where_its_workers_state_different_things() {
    let spec = applied("least_load");
    let clock = DecisionClock::new();
    assert!(PoolRecords::new(&fleet(4), &spec, &clock).kinds.is_none());
    assert_eq!(kinds_of(&[on(7, 0); 4]), None);
    assert_eq!(kinds_of(&[on(7, 0)]), None);
    assert_eq!(kinds_of(&[]), None);

    let mixed = [on(7, 0), on(8, 0), on(7, 0), on(8, 0), on(7, 0), on(7, 0)];
    assert_eq!(kinds_of(&mixed), Some(2));
    let plain = (false, DemandFacts::default());
    let seeing = (true, DemandFacts::default());
    assert_eq!(kinds_of(&[plain, plain, seeing]), Some(2));

    let windows = |count: u32| (1..=count).map(|window| on(7, window)).collect::<Vec<_>>();
    assert_eq!(kinds_of(&windows(64)), Some(64));
    assert_eq!(kinds_of(&windows(65)), None);
}

#[test]
fn a_demand_a_kind_fails_keeps_the_places_of_the_kinds_that_meet_it() {
    let stated = [on(7, 0), on(8, 0), on(7, 0), on(8, 0), on(7, 0), on(7, 0)];
    let pool = stating(&stated);
    let none = Demands::default();
    let stays = |runtime| Demands { runtime, ..none };
    let failed = Some(UnmetDemand::Runtime);
    assert_eq!(judged(&pool, stays(7), None), (failed, vec![0, 2, 4, 5]));
    assert_eq!(judged(&pool, stays(8), None), (failed, vec![1, 3]));
    assert_eq!(judged(&pool, stays(9), None), (failed, vec![]));
    assert_eq!(judged(&pool, none, None), (None, vec![0, 1, 2, 3, 4, 5]));
}

/// A zero window means no stated limit. For 100 tokens, `Window` outranks `Runtime` here.
#[test]
fn kinds_that_meet_a_demand_are_kept_in_the_lists_order() {
    let stated = [
        on(7, 4_096),
        on(8, 0),
        on(7, 0),
        on(7, 4_096),
        on(8, 0),
        on(7, 64),
    ];
    let pool = stating(&stated);
    assert_eq!(kinds_of(&stated), Some(4));
    let demands = Demands {
        runtime: 7,
        input_window: 100,
        ..Demands::default()
    };
    let window = Some(UnmetDemand::Window);
    assert_eq!(judged(&pool, demands, None), (window, vec![0, 2, 3]));
    assert_eq!(by_rows(&stated, demands, None), (window, vec![0, 2, 3]));
}

/// `key_at` matches `RoundRobin::set_key` only for all rows of one stored kind in list order.
#[test]
fn the_places_of_one_kind_have_the_key_the_list_keeps_of_its_rows() {
    let stated = [on(7, 0), on(8, 0), on(7, 0), on(8, 0), on(7, 0), on(7, 64)];
    let pool = stating(&stated);
    assert_eq!(kinds_of(&stated), Some(3));
    let keyed = |pool: &PoolRecords, demands: Demands| {
        let (_, kept) = judged(pool, demands, None);
        let key = pool.key_at(&kept);
        (kept, key)
    };
    let key_of = |places: &[u32]| Some(RoundRobin::set_key(pool.fixed(), places));
    let none = Demands::default();
    let stays = |runtime| Demands { runtime, ..none };
    let sized = Demands {
        input_window: 100,
        ..stays(7)
    };
    let second = (vec![1, 3], key_of(&[1, 3]));
    assert_eq!(keyed(&pool, stays(8)), second);
    let first = (vec![0, 2, 4], key_of(&[0, 2, 4]));
    assert_eq!(keyed(&pool, sized), first);
    assert_eq!(pool.key_at(&[5]), key_of(&[5]));
    assert_ne!(second.1, first.1);
    assert_ne!(pool.key_at(&[5]), first.1);
    assert_eq!(keyed(&pool, stays(7)), (vec![0, 2, 4, 5], None));
    assert_eq!(keyed(&pool, none), (vec![0, 1, 2, 3, 4, 5], None));
    assert_eq!(keyed(&pool, stays(9)), (vec![], None));
    assert_eq!(pool.key_at(&[0, 1, 2]), None);
    assert_eq!(pool.key_at(&[0, 2, 5]), None);
    assert_eq!(pool.key_at(&[0, 2]), None);
    assert_eq!(pool.key_at(&[2, 0, 4]), None);
    assert_eq!(pool.key_at(&[6]), None);
    assert_eq!(pool.key_at(&[0, 2, 4, 6]), None);

    let alike = stating(&[on(7, 0); 4]);
    assert_eq!(keyed(&alike, stays(7)), (vec![0, 1, 2, 3], None));
    assert_eq!(keyed(&alike, stays(8)), (vec![], None));
    assert_eq!(alike.key_at(&[0]), None);
}

#[test]
fn the_places_of_the_one_kind_that_meets_a_demand_are_lent() {
    fn held(pool: &PoolRecords, demands: Demands) -> Option<HeldPlaces<'_>> {
        let (unmet, places) = pool.held_to(demands);
        let kept = places.as_deref().unwrap_or_default().to_vec();
        assert_eq!(judged(pool, demands, None), (unmet, kept));
        places
    }
    let stated = [on(7, 0), on(8, 0), on(7, 0), on(8, 0), on(7, 0), on(7, 64)];
    let pool = stating(&stated);
    assert_eq!(kinds_of(&stated), Some(3));
    let none = Demands::default();
    let stays = |runtime| Demands { runtime, ..none };
    let (first, again) = (held(&pool, stays(8)), held(&pool, stays(8)));
    let (Some(HeldPlaces::Lent(first)), Some(HeldPlaces::Lent(again))) = (first, again) else {
        panic!("the places of one kind are lent");
    };
    assert_eq!(first, [1, 3]);
    assert!(ptr::eq(first, again), "the list's own places");
    let key = RoundRobin::set_key(pool.fixed(), &[1, 3]);
    assert_eq!(pool.key_at(first), Some(key));
    assert_eq!(pool.key_at(&[1, 3]), Some(key), "compared, where not lent");
    let (several, again_several) = (held(&pool, stays(7)), held(&pool, stays(7)));
    let (Some(HeldPlaces::Lent(several)), Some(HeldPlaces::Lent(again_several))) =
        (several, again_several)
    else {
        panic!("the places of multiple qualifying kinds are lent");
    };
    assert_eq!(several, [0, 2, 4, 5]);
    assert!(ptr::eq(several, again_several), "cached multi-kind places");
    assert_eq!(
        pool.key_at(several),
        Some(RoundRobin::set_key(pool.fixed(), several))
    );
    assert!(matches!(held(&pool, none), Some(HeldPlaces::Own(_))));
    assert!(held(&pool, stays(9)).is_none());

    let alike = stating(&[on(7, 0); 4]);
    assert!(matches!(held(&alike, stays(7)), Some(HeldPlaces::Own(_))));
    assert!(held(&alike, stays(8)).is_none());
}

#[test]
fn a_request_held_to_places_is_judged_of_them_in_their_order() {
    let stated = [
        on(7, 4_096),
        on(8, 0),
        on(7, 0),
        on(7, 4_096),
        on(8, 0),
        on(7, 64),
    ];
    let pool = stating(&stated);
    let demands = Demands {
        runtime: 7,
        input_window: 100,
        ..Demands::default()
    };
    let among = |places: &[u32]| judged(&pool, demands, Some(places));
    let window = Some(UnmetDemand::Window);
    let runtime = Some(UnmetDemand::Runtime);
    assert_eq!(among(&[5, 3, 9, 0, 1, 2]), (window, vec![3, 0, 2]));
    assert_eq!(among(&[3, 0]), (None, vec![3, 0]));
    assert_eq!(among(&[4, 1]), (runtime, vec![]));
    assert_eq!(among(&[2, 2, 4]), (runtime, vec![2, 2]));
    assert_eq!(among(&[2]), (None, vec![2]));
    assert_eq!(among(&[5]), (window, vec![]));
    assert_eq!(among(&[1]), (runtime, vec![]));
    assert_eq!(among(&[9, 6]), (None, vec![]));
    assert_eq!(among(&[]), (None, vec![]));
}

#[test]
fn each_demand_is_judged_once_a_kind() {
    let none = Demands::default();
    let nothing = DemandFacts::default();
    let by_host = DemandFacts {
        references: true,
        host_pipeline: true,
        ..nothing
    };
    let by_worker = DemandFacts {
        references: true,
        ..nothing
    };
    let rows: [(Demands, Stated, Stated, UnmetDemand); 8] = [
        (
            Demands {
                vision: true,
                ..none
            },
            (true, nothing),
            (false, nothing),
            UnmetDemand::Vision,
        ),
        (
            Demands {
                references: References::Any,
                ..none
            },
            (false, by_worker),
            (false, nothing),
            UnmetDemand::References,
        ),
        (
            Demands {
                references: References::Caller,
                ..none
            },
            (false, by_host),
            (false, by_worker),
            UnmetDemand::Pipeline,
        ),
        (
            Demands {
                references: References::Worker,
                ..none
            },
            (false, by_worker),
            (false, by_host),
            UnmetDemand::Pipeline,
        ),
        (
            Demands {
                extra_key: true,
                ..none
            },
            (
                false,
                DemandFacts {
                    support: RouteSupport {
                        extra_key: true,
                        ..RouteSupport::default()
                    },
                    ..nothing
                },
            ),
            (false, nothing),
            UnmetDemand::CachePartition,
        ),
        (
            Demands {
                output_window: 100,
                ..none
            },
            on(0, 4_096),
            on(0, 64),
            UnmetDemand::Window,
        ),
        (
            Demands {
                decoding: 3,
                ..none
            },
            (
                false,
                DemandFacts {
                    decoding: 3,
                    ..nothing
                },
            ),
            (false, nothing),
            UnmetDemand::Decoding,
        ),
        (
            Demands {
                realtime: true,
                ..none
            },
            (
                false,
                DemandFacts {
                    realtime: true,
                    ..nothing
                },
            ),
            (false, nothing),
            UnmetDemand::Realtime,
        ),
    ];
    for (demands, meets, fails, unmet) in rows {
        let stated = [fails, meets, fails, meets, meets];
        let pool = stating(&stated);
        assert_eq!(kinds_of(&stated), Some(2), "{unmet:?}");
        let answer = (Some(unmet), vec![1, 3, 4]);
        assert_eq!(judged(&pool, demands, None), answer, "{unmet:?}");
        let held = judged(&pool, demands, Some(&[4, 0, 1]));
        assert_eq!(held, (Some(unmet), vec![4, 1]), "{unmet:?}");
    }
}

fn drawn(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 33
}

fn stated_of(word: u64) -> Stated {
    let bit = |at: u32| (word >> at) & 1 == 1;
    let facts = DemandFacts {
        runtime: [0, 7, 8][(word >> 4) as usize % 3],
        references: bit(1),
        host_pipeline: bit(2),
        window: [0, 64, 4_096][(word >> 8) as usize % 3],
        decoding: [0, 3][(word >> 12) as usize % 2],
        realtime: bit(3),
        support: RouteSupport {
            cache_salt: bit(24),
            extra_key: bit(25),
            stripped_decode: bit(26),
            media_hints: bit(27),
            media_detail: bit(28),
            native_realtime: bit(29),
        },
    };
    (bit(0), facts)
}

fn demands_of(word: u64) -> Demands {
    let bit = |at: u32| (word >> at) & 1 == 1;
    let references = [
        References::None,
        References::Any,
        References::Caller,
        References::Worker,
    ];
    Demands {
        runtime: [0, 7, 8, 9][(word >> 4) as usize % 4],
        vision: bit(0),
        references: references[(word >> 8) as usize % 4],
        input_window: [0, 50, 100, 5_000][(word >> 12) as usize % 4],
        output_window: [0, 50, 5_000][(word >> 16) as usize % 3],
        decoding: [0, 3, 4][(word >> 20) as usize % 3],
        realtime: bit(1),
        cache_salt: bit(24),
        extra_key: bit(25),
        prefill_vision: bit(26),
        references_unless_stripped: references[(word >> 2) as usize % 4],
        media_hints: bit(28),
        media_detail: bit(29),
        native_realtime: bit(30),
    }
}

#[test]
fn a_lists_kinds_keep_and_answer_what_a_walk_of_its_rows_does() {
    let mut state = 0x5eed_u64;
    let mut with_kinds = 0;
    for list in 0..120_usize {
        let workers = 1 + list % 70;
        let states = 1 + drawn(&mut state) as usize % 6;
        let palette: Vec<Stated> = (0..states).map(|_| stated_of(drawn(&mut state))).collect();
        let stated: Vec<Stated> = (0..workers)
            .map(|_| palette[drawn(&mut state) as usize % states])
            .collect();
        let pool = stating(&stated);
        with_kinds += usize::from(pool.kinds.is_some());
        for _ in 0..8 {
            let demands = demands_of(drawn(&mut state));
            let all = judged(&pool, demands, None);
            assert_eq!(
                all,
                by_rows(&stated, demands, None),
                "{stated:?} {demands:?}"
            );
            let length = drawn(&mut state) as usize % (workers + 3);
            let among: Vec<u32> = (0..length)
                .map(|_| (drawn(&mut state) as usize % (workers + 2)) as u32)
                .collect();
            let held = judged(&pool, demands, Some(&among));
            let rows = by_rows(&stated, demands, Some(&among));
            assert_eq!(held, rows, "{stated:?} {demands:?} {among:?}");
        }
    }
    assert!(with_kinds > 60, "most lists drawn keep kinds: {with_kinds}");

    let own: Vec<Stated> = (1..=70).map(|window| on(7, window)).collect();
    let pool = stating(&own);
    assert!(pool.kinds.is_none());
    let demands = Demands {
        input_window: 40,
        ..Demands::default()
    };
    assert_eq!(judged(&pool, demands, None), by_rows(&own, demands, None));
    assert_eq!(judged(&pool, demands, None).1.len(), 31);
}

#[test]
fn multiple_qualifying_windows_lend_cached_places_without_rescanning() {
    let stated = [
        on(7, 8_192),
        on(7, 16_384),
        on(7, 32_768),
        on(7, 8_192),
        on(7, 16_384),
        on(7, 32_768),
    ];
    let pool = stating(&stated);
    assert_eq!(kinds_of(&stated), Some(3));
    let demands_12k = Demands {
        runtime: 7,
        input_window: 12_000,
        ..Demands::default()
    };
    let (unmet_a, first) = pool.held_to(demands_12k);
    let (unmet_b, second) = pool.held_to(demands_12k);
    assert_eq!(unmet_a, Some(UnmetDemand::Window));
    assert_eq!(unmet_b, Some(UnmetDemand::Window));
    let (Some(HeldPlaces::Lent(first)), Some(HeldPlaces::Lent(second))) = (first, second) else {
        panic!("two qualifying window kinds must lend a cached slice");
    };
    assert_eq!(first, [1, 2, 4, 5]);
    assert!(
        ptr::eq(first, second),
        "repeated multi-window calls must reuse the same lent slice"
    );
    let expected_key = RoundRobin::set_key(pool.fixed(), first);
    assert_eq!(pool.key_at(first), Some(expected_key));

    let demands_20k = Demands {
        runtime: 7,
        input_window: 20_000,
        ..Demands::default()
    };
    let (unmet_20k, wide) = pool.held_to(demands_20k);
    assert_eq!(unmet_20k, Some(UnmetDemand::Window));
    let Some(HeldPlaces::Lent(wide)) = wide else {
        panic!("single widest kind must stay lent");
    };
    assert_eq!(wide, [2, 5]);

    let demands_40k = Demands {
        runtime: 7,
        input_window: 40_000,
        ..Demands::default()
    };
    assert!(matches!(
        pool.held_to(demands_40k),
        (Some(UnmetDemand::Window), None)
    ));

    let mixed = [on(8, 8_192), on(7, 8_192), on(7, 16_384), on(7, 32_768)];
    let mixed_pool = stating(&mixed);
    let (unmet_m, places_m) = mixed_pool.held_to(demands_12k);
    assert_eq!(unmet_m, Some(UnmetDemand::Window));
    let Some(HeldPlaces::Lent(places_m)) = places_m else {
        panic!("mixed-runtime multi-window demand must lend cached slice");
    };
    assert_eq!(places_m, [2, 3]);
    assert_eq!(
        mixed_pool.key_at(places_m),
        Some(RoundRobin::set_key(mixed_pool.fixed(), places_m))
    );
    let other_rt = Demands {
        runtime: 9,
        input_window: 12_000,
        ..Demands::default()
    };
    assert!(matches!(
        mixed_pool.held_to(other_rt),
        (Some(UnmetDemand::Runtime), None)
    ));
}

#[test]
fn cold_multi_window_lookup_makes_zero_row_visits() {
    let stated = [
        on(7, 8_192),
        on(7, 16_384),
        on(7, 32_768),
        on(7, 8_192),
        on(7, 16_384),
        on(7, 32_768),
    ];
    let demands_12k = Demands {
        runtime: 7,
        input_window: 12_000,
        ..Demands::default()
    };

    let pool = stating(&stated);
    let _ = PoolRecords::take_row_visits();
    let (unmet, places) = pool.held_to(demands_12k);
    assert_eq!(unmet, Some(UnmetDemand::Window));
    let Some(HeldPlaces::Lent(places)) = places else {
        panic!("cold 12K held_to must lend precomputed multi-window places");
    };
    assert_eq!(places, [1, 2, 4, 5]);
    assert_eq!(
        pool.key_at(places),
        Some(RoundRobin::set_key(pool.fixed(), places))
    );
    assert_eq!(
        PoolRecords::take_row_visits(),
        0,
        "cold 12K held_to must not scan rows on the request path"
    );

    let pool2 = stating(&stated);
    let _ = PoolRecords::take_row_visits();
    let mut kept = Vec::new();
    let unmet2 = pool2.meeting(demands_12k, None, &mut kept);
    assert_eq!(unmet2, Some(UnmetDemand::Window));
    assert_eq!(kept, [1, 2, 4, 5]);
    assert_eq!(
        PoolRecords::take_row_visits(),
        0,
        "cold 12K meeting must not scan rows on the request path"
    );

    // Confirm the counter increments when keep_several runs for a non-window multi-kind mask.
    let non_window = [
        (
            false,
            DemandFacts {
                runtime: 7,
                ..Default::default()
            },
        ),
        (
            true,
            DemandFacts {
                runtime: 7,
                references: true,
                ..Default::default()
            },
        ),
        (
            true,
            DemandFacts {
                runtime: 7,
                references: true,
                host_pipeline: true,
                ..Default::default()
            },
        ),
    ];
    let nw_pool = stating(&non_window);
    let _ = PoolRecords::take_row_visits();
    let mut nw_kept = Vec::new();
    let _ = nw_pool.meeting(
        Demands {
            vision: true,
            ..Demands::default()
        },
        None,
        &mut nw_kept,
    );
    assert_eq!(nw_kept, [1, 2]);
    assert_eq!(PoolRecords::take_row_visits(), non_window.len());
}
