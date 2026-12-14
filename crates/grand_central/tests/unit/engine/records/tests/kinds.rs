//! The kinds of worker a list's records keep ([`Kinds`]), and the demand
//! they judge once a kind where a worker of the list fails it
//! ([`PoolRecords::meeting`]).

use super::*;
use crate::engine::demands::{References, RouteSupport};

/// What a worker states for a request's hard demands: whether it takes
/// images, and its facts.
type Stated = (bool, DemandFacts);

/// The records of a list whose workers state `stated`, in the list's
/// order.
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

/// A worker that takes no images and is on `runtime`, with `window`.
fn on(runtime: u32, window: u32) -> Stated {
    let facts = DemandFacts {
        runtime,
        window,
        ..DemandFacts::default()
    };
    (false, facts)
}

/// What a walk of the rows keeps and answers, each row judged by itself:
/// the places whose worker meets `demands`, of every place or of `among`
/// in its order, and the last demand a worker left out failed first.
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

/// What the list's records keep and answer for `demands`.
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

/// How many kinds the list's records keep, and none where they keep no
/// kinds.
fn kinds_of(stated: &[Stated]) -> Option<usize> {
    stating(stated).kinds.as_ref().map(Kinds::count)
}

/// A list keeps kinds where its workers state different things, and only
/// there. A list of plain workers keeps none, and neither does a list
/// whose every worker states the same runtime: the list's own entry judges
/// every worker of it. Two runtimes are two kinds, however many workers
/// are on each, and so are workers that differ in whether they take
/// images alone. A list of more kinds than a judgement's word holds keeps
/// none.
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

/// A demand that one kind of a list fails keeps the places of the kinds
/// that meet it, ascending, and answers the demand that left the others
/// out. Of six workers four are on one runtime and two on another: a
/// request that stays on either is held to that runtime's workers, and
/// one that stays on a third is left nobody. A request that demands
/// nothing keeps every place, in the list's order.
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

/// Where several kinds meet a demand, their places are kept in the list's
/// order, and the answer is the last of the demands that the kinds left
/// out fail first. Of six workers, two kinds on one runtime hold an input
/// of 100 tokens: one states a window of 4,096 and one states none. A
/// third kind on that runtime states a window of 64, and fails the window.
/// A fourth is on another runtime, and fails the runtime: the window is
/// the later demand of the two.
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

/// A list keeps the rotation key of the set of each kind's rows, and
/// answers it for the places that are every row of one kind, in the list's
/// order ([`PoolRecords::key_at`]): the key a pass that kept those rows
/// folds of them. Of six workers three are on one runtime with no window,
/// two are on another, and one is on the first with a window of 64. The
/// places a demand keeps of one kind have that kind's key: those of a
/// request that stays on the second runtime, and those of one of 100
/// tokens that stays on the first. The kinds' keys differ: three sets,
/// three rotations. The places two kinds' rows make have no key, nor have
/// every row and no row. Neither have places that are as many as a kind's
/// and are not its rows, a part of a kind's rows, its rows out of their
/// order, or a place the list does not hold. A list of one kind keeps no
/// key.
#[test]
fn the_places_of_one_kind_have_the_key_the_list_keeps_of_its_rows() {
    let stated = [on(7, 0), on(8, 0), on(7, 0), on(8, 0), on(7, 0), on(7, 64)];
    let pool = stating(&stated);
    assert_eq!(kinds_of(&stated), Some(3));
    // The places a demand keeps of every place, and the key the list
    // keeps of them.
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
    // Two kinds' rows, every row, and no row.
    assert_eq!(keyed(&pool, stays(7)), (vec![0, 2, 4, 5], None));
    assert_eq!(keyed(&pool, none), (vec![0, 1, 2, 3, 4, 5], None));
    assert_eq!(keyed(&pool, stays(9)), (vec![], None));
    // As many places as the first one's kind holds, and not its rows.
    assert_eq!(pool.key_at(&[0, 1, 2]), None);
    assert_eq!(pool.key_at(&[0, 2, 5]), None);
    // A part of a kind's rows, its rows out of their order, and a place
    // the list does not hold.
    assert_eq!(pool.key_at(&[0, 2]), None);
    assert_eq!(pool.key_at(&[2, 0, 4]), None);
    assert_eq!(pool.key_at(&[6]), None);
    assert_eq!(pool.key_at(&[0, 2, 4, 6]), None);

    let alike = stating(&[on(7, 0); 4]);
    assert_eq!(keyed(&alike, stays(7)), (vec![0, 1, 2, 3], None));
    assert_eq!(keyed(&alike, stays(8)), (vec![], None));
    assert_eq!(alike.key_at(&[0]), None);
}

/// A list lends the places of the one kind that meets a demand as it keeps
/// them, and writes the places of several kinds into a list of their
/// holder's own ([`PoolRecords::held_to`]). Either way they are the places
/// [`PoolRecords::meeting`] keeps of every place, under its answer. Of six
/// workers three are on one runtime with no window, two are on another,
/// and one is on the first with a window of 64. Two requests that stay on
/// the second runtime are lent the same two places, the list's own, and
/// the list answers their key. A request that stays on the first runtime
/// is met by two kinds, and one that states no demand by every kind: each
/// holds a list of its own. No kind is on a third runtime: no places. A
/// list of one kind keeps no kinds, and its holder a list of its own.
#[test]
fn the_places_of_the_one_kind_that_meets_a_demand_are_lent() {
    /// The places a holder is handed: the ones the judgement keeps.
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
    // Two kinds, every kind, and no kind.
    let several = held(&pool, stays(7));
    assert_eq!(several.as_deref(), Some(&[0, 2, 4, 5][..]));
    assert!(matches!(several, Some(HeldPlaces::Own(_))));
    assert!(matches!(held(&pool, none), Some(HeldPlaces::Own(_))));
    assert!(held(&pool, stays(9)).is_none());

    let alike = stating(&[on(7, 0); 4]);
    assert!(matches!(held(&alike, stays(7)), Some(HeldPlaces::Own(_))));
    assert!(held(&alike, stays(8)).is_none());
}

/// A request its host holds to places is judged of those places alone, and
/// keeps them in the places' order. A place the list does not hold is
/// passed over. The answer names a demand only where a place judged fails
/// one: places that all meet the demand answer none, whatever the other
/// kinds of the list fail. A request held to one place, as one that names
/// its worker is, is answered by that place's kind alone. No place judged
/// keeps none and answers none.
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

/// A list of two kinds keeps the one that meets the demand and names what the other lacks.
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

/// The next number of a fixed sequence: a case draws its lists from it,
/// the same lists at every run.
fn drawn(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 33
}

/// What a worker states, drawn from `word`: one of a few runtimes, windows
/// and ways to decide, and each bit either way.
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
        },
    };
    (bit(0), facts)
}

/// What a request demands, drawn from `word`: each demand stated or not,
/// by values the workers of [`stated_of`] meet, fail, or never state.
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
    }
}

/// A list's kinds keep the places a walk of its rows keeps, and answer as
/// it does: for lists of one to seventy workers that state one to six
/// different things, each judged under drawn demands of every place, and
/// of drawn places in their order, some of them twice and some beyond the
/// list. The lists and the demands are the same at every run. A list of
/// seventy workers that each state their own window keeps no kinds, and is
/// judged alike.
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
