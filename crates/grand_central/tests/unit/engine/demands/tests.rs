#[cfg(feature = "in-process")]
use super::LeastStated;
use super::{DemandFacts, Demands, References, RouteSupport, UnmetDemand};
use crate::engine::view::Role;

mod held_runtime;

/// A request that demands nothing is met by every worker, and one that
/// demands a runtime by the workers that registered its number alone: a
/// worker that states no runtime meets no demand for one.
#[test]
fn a_runtime_demand_is_met_by_the_same_number_alone() {
    let of = |runtime: u32| DemandFacts {
        runtime,
        ..DemandFacts::default()
    };
    let (first, other, none) = (of(7), of(8), DemandFacts::default());
    let nothing = Demands::default();
    assert!(nothing.is_none());
    assert!([first, other, none]
        .iter()
        .all(|facts| nothing.met_by(false, *facts)));
    let stays = Demands {
        runtime: 7,
        ..Demands::default()
    };
    assert!(!stays.is_none());
    assert_eq!(
        [first, other, none].map(|facts| stays.met_by(false, facts)),
        [true, false, false]
    );
}

/// Each media demand is a demand, and a worker is judged by the one it
/// fails first: its runtime, then vision, then media by reference, then
/// the pipeline that processes it. Vision is judged by the bit of the
/// worker's row, and the rest by what it states beside it.
#[test]
fn a_worker_is_judged_by_the_demand_it_fails_first() {
    let worker = |vision: bool, references: bool, host_pipeline: bool| {
        let facts = DemandFacts {
            runtime: 7,
            references,
            host_pipeline,
            ..DemandFacts::default()
        };
        (vision, facts)
    };
    let asks = |vision: bool, references: References| Demands {
        runtime: 7,
        vision,
        references,
        ..Demands::default()
    };
    for demands in [
        asks(true, References::None),
        asks(false, References::Any),
        asks(false, References::Caller),
        asks(false, References::Worker),
    ] {
        assert!(!demands.is_none(), "{demands:?}");
    }
    let (plain, host, own) = (
        worker(true, false, false),
        worker(true, true, true),
        worker(false, true, false),
    );
    let table = [
        (asks(true, References::None), plain, None),
        (asks(true, References::None), own, Some(UnmetDemand::Vision)),
        (
            asks(false, References::Any),
            plain,
            Some(UnmetDemand::References),
        ),
        (asks(false, References::Any), host, None),
        (asks(false, References::Any), own, None),
        (asks(false, References::Caller), host, None),
        (
            asks(false, References::Caller),
            own,
            Some(UnmetDemand::Pipeline),
        ),
        (
            asks(false, References::Worker),
            host,
            Some(UnmetDemand::Pipeline),
        ),
        (asks(false, References::Worker), own, None),
        (
            asks(false, References::Worker),
            plain,
            Some(UnmetDemand::References),
        ),
        // Vision is judged before media by reference.
        (asks(true, References::Any), own, Some(UnmetDemand::Vision)),
        (asks(true, References::Caller), host, None),
    ];
    for (demands, (vision, facts), unmet) in table {
        let judged = demands.unmet_by(vision, facts);
        assert_eq!(judged, unmet, "{demands:?} {vision} {facts:?}");
        assert_eq!(demands.met_by(vision, facts), unmet.is_none());
    }
    // The runtime is judged before any of them.
    let elsewhere = DemandFacts {
        runtime: 8,
        ..DemandFacts::default()
    };
    let every = asks(true, References::Caller);
    assert_eq!(every.unmet_by(true, elsewhere), Some(UnmetDemand::Runtime));
}

/// A window demand is two bounds, the input's and the completion's, and
/// a worker's window holds each alone: the two are not added. A worker
/// that states no window holds a request of any size. The window is
/// judged last, behind the pipeline of media by reference.
#[test]
fn a_window_holds_each_bound_alone_and_none_stated_holds_any_request() {
    let window = |window: u32| DemandFacts {
        window,
        ..DemandFacts::default()
    };
    let asks = |input_window: u32, output_window: u32| Demands {
        input_window,
        output_window,
        ..Demands::default()
    };
    assert!(asks(0, 0).is_none());
    assert!(!asks(1, 0).is_none() && !asks(0, 1).is_none());
    // The request's two bounds, the worker's window, whether it holds.
    let table = [
        ((100, 0), 100, true),
        ((101, 0), 100, false),
        ((0, 100), 100, true),
        ((0, 101), 100, false),
        ((100, 100), 100, true),
        ((60, 60), 100, true),
        ((150, 150), 200, true),
        ((150, 150), 100, false),
        ((u32::MAX, u32::MAX), 0, true),
    ];
    for ((input, output), stated, held) in table {
        let unmet = asks(input, output).unmet_by(false, window(stated));
        let judged = if held {
            None
        } else {
            Some(UnmetDemand::Window)
        };
        assert_eq!(unmet, judged, "{input} {output} {stated}");
    }
    let both = Demands {
        references: References::Caller,
        ..asks(101, 0)
    };
    let own = DemandFacts {
        references: true,
        ..window(100)
    };
    assert_eq!(both.unmet_by(false, own), Some(UnmetDemand::Pipeline));
    let host = DemandFacts {
        host_pipeline: true,
        ..own
    };
    assert_eq!(both.unmet_by(false, host), Some(UnmetDemand::Window));
}

#[test]
fn each_worker_must_apply_every_requested_cache_field_before_its_window_counts() {
    for cache_salt in [false, true] {
        for extra_key in [false, true] {
            let request = Demands {
                cache_salt,
                extra_key,
                ..Demands::default()
            };
            assert_eq!(request.is_none(), !cache_salt && !extra_key);
            for salt in [false, true] {
                for key in [false, true] {
                    let worker = DemandFacts {
                        window: 1,
                        support: RouteSupport {
                            cache_salt: salt,
                            extra_key: key,
                            ..RouteSupport::default()
                        },
                        ..DemandFacts::default()
                    };
                    let meets = (!cache_salt || salt) && (!extra_key || key);
                    assert_eq!(request.met_by(false, worker), meets);
                    let long = Demands {
                        input_window: 2,
                        ..request
                    };
                    let first = if meets {
                        UnmetDemand::Window
                    } else {
                        UnmetDemand::CachePartition
                    };
                    assert_eq!(long.unmet_by(false, worker), Some(first));
                }
            }
        }
    }
}

/// A pool is shed under the largest of the demands its workers fail
/// first. A worker of another runtime that holds the request, beside
/// one of the request's runtime whose window does not: the pool is
/// shed under the window.
#[test]
fn a_pool_is_shed_under_the_largest_demand_its_workers_fail_first() {
    let long = Demands {
        runtime: 7,
        input_window: 101,
        ..Demands::default()
    };
    let elsewhere = DemandFacts {
        runtime: 8,
        ..DemandFacts::default()
    };
    let narrow = DemandFacts {
        runtime: 7,
        window: 100,
        ..DemandFacts::default()
    };
    let mix = [
        long.unmet_by(false, elsewhere),
        long.unmet_by(false, narrow),
    ];
    assert_eq!(mix, [Some(UnmetDemand::Runtime), Some(UnmetDemand::Window)]);
    assert_eq!(mix.into_iter().max(), Some(Some(UnmetDemand::Window)));
}

/// A retry's constraint is met by the workers that state its number
/// alone: a worker that states another way, or none, meets no demand
/// for one. It is judged last, behind the window.
#[test]
fn a_decided_constraint_is_met_by_the_same_number_alone() {
    let decides = |decoding: u8| DemandFacts {
        decoding,
        ..DemandFacts::default()
    };
    let retry = Demands {
        decoding: 5,
        ..Demands::default()
    };
    assert!(!retry.is_none());
    assert_eq!(
        [decides(5), decides(7), decides(0)].map(|facts| retry.unmet_by(false, facts)),
        [
            None,
            Some(UnmetDemand::Decoding),
            Some(UnmetDemand::Decoding)
        ]
    );
    assert!(Demands::default().met_by(false, decides(7)));
    let long = Demands {
        input_window: 101,
        ..retry
    };
    let narrow = DemandFacts {
        window: 100,
        ..decides(7)
    };
    assert_eq!(long.unmet_by(false, narrow), Some(UnmetDemand::Window));
}

/// A realtime session's set-up is met by the workers that take such a
/// session alone: a worker that states nothing meets no demand for one.
/// It is judged last, behind the way a constraint was decided, and no
/// role sets it down.
#[test]
fn a_realtime_set_up_is_met_by_the_workers_that_take_one_alone() {
    let takes = |realtime: bool| DemandFacts {
        realtime,
        ..DemandFacts::default()
    };
    let set_up = Demands {
        realtime: true,
        ..Demands::default()
    };
    assert!(!set_up.is_none());
    assert_eq!(
        [takes(true), takes(false)].map(|facts| set_up.unmet_by(false, facts)),
        [None, Some(UnmetDemand::Realtime)]
    );
    assert!(Demands::default().met_by(false, takes(false)));
    let retried = Demands {
        decoding: 5,
        ..set_up
    };
    assert_eq!(
        retried.unmet_by(false, takes(false)),
        Some(UnmetDemand::Decoding)
    );
    for role in [Role::Single, Role::Prefill, Role::Decode, Role::Encode] {
        assert_eq!(set_up.held_by(role), set_up, "{role:?}");
    }
}

/// The test of a request that demands nothing reads every field: the
/// default demands nothing, and a request that states one demand alone
/// demands something, whichever it is.
#[test]
fn a_request_that_states_one_demand_alone_demands_something() {
    let nothing = Demands::default();
    assert!(nothing.is_none());
    let mut alone = [nothing; 11];
    alone[0].runtime = 1;
    alone[1].vision = true;
    alone[2].references = References::Any;
    alone[3].references = References::Caller;
    alone[4].references = References::Worker;
    alone[5].input_window = 1;
    alone[6].output_window = 1;
    alone[7].decoding = 1;
    alone[8].realtime = true;
    alone[9].cache_salt = true;
    alone[10].extra_key = true;
    for demands in alone {
        assert!(!demands.is_none(), "{demands:?}");
    }
}

#[test]
fn stripping_the_decode_preserves_its_window_and_cache_partition() {
    let media = Demands {
        prefill_vision: true,
        ..Demands::default()
    };
    assert!(media.held_by(Role::Decode).is_none());
    let vision = Demands {
        vision: true,
        ..Demands::default()
    };
    assert_eq!(media.held_by(Role::Prefill), vision);
    let request = Demands {
        references_unless_stripped: References::Caller,
        output_window: 4,
        cache_salt: true,
        media_hints: true,
        media_detail: true,
        ..media
    }
    .held_by(Role::Decode);
    let mut worker = DemandFacts {
        window: 3,
        support: RouteSupport {
            stripped_decode: true,
            ..RouteSupport::default()
        },
        ..DemandFacts::default()
    };
    assert_eq!(
        request.unmet_by(false, worker),
        Some(UnmetDemand::CachePartition)
    );
    worker.support.cache_salt = true;
    assert_eq!(request.unmet_by(false, worker), Some(UnmetDemand::Window));
    worker.window = 4;
    assert!(request.met_by(false, worker));
    assert_eq!(vision.unmet_by(false, worker), Some(UnmetDemand::Vision));
    worker.support.stripped_decode = false;
    assert_eq!(
        request.unmet_by(false, worker),
        Some(UnmetDemand::References)
    );
    // A controller built before the two fields reads neither, so it demands less.
    let older = Demands {
        references_unless_stripped: References::None,
        ..request
    };
    assert!(older.met_by(false, worker));
    worker.references = true;
    worker.host_pipeline = true;
    worker.support.media_hints = true;
    assert_eq!(
        request.unmet_by(true, worker),
        Some(UnmetDemand::References)
    );
    worker.support.media_detail = true;
    assert!(request.met_by(true, worker));
}

#[test]
fn a_prefill_is_held_to_the_input_alone() {
    let asked = Demands {
        runtime: 7,
        vision: true,
        references: References::Caller,
        input_window: 40,
        output_window: 400,
        decoding: 5,
        realtime: true,
        cache_salt: true,
        extra_key: true,
        ..Demands::default()
    };
    let input_alone = Demands {
        output_window: 0,
        decoding: 0,
        ..asked
    };
    assert_eq!(asked.held_by(Role::Prefill), input_alone);
    for role in [Role::Single, Role::Decode, Role::Encode] {
        assert_eq!(asked.held_by(role), asked, "{role:?}");
    }
    let budget = Demands {
        output_window: 400,
        ..Demands::default()
    };
    assert!(budget.held_by(Role::Prefill).is_none());
}

/// Where an encoder takes a request's media beside a pair, the demand
/// is split between them. The encoder is held to neither window and to
/// no way of deciding a constraint: it is held to the runtime and to
/// the media's demands. A side of the pair is held to no demand of the
/// media, and to every other as it was stated. An encode request that
/// stands alone has no pair beside it: its role is held to all of it.
#[test]
fn an_encoder_and_a_pair_beside_it_split_a_requests_demand() {
    let asked = Demands {
        runtime: 7,
        vision: true,
        references: References::Worker,
        input_window: 40,
        output_window: 400,
        decoding: 5,
        realtime: false,
        cache_salt: true,
        extra_key: true,
        ..Demands::default()
    };
    let the_media = Demands {
        input_window: 0,
        output_window: 0,
        decoding: 0,
        cache_salt: false,
        extra_key: false,
        ..asked
    };
    assert_eq!(asked.beside_pair(), the_media);
    let the_rest = Demands {
        vision: false,
        references: References::None,
        ..asked
    };
    assert_eq!(asked.beside_encoders(), the_rest);
    assert_eq!(asked.held_by(Role::Encode), asked);
    let media = Demands {
        vision: true,
        references: References::Any,
        ..Demands::default()
    };
    assert!(media.beside_encoders().is_none());
    assert_eq!(media.beside_pair(), media);
    let bounds = Demands {
        input_window: 40,
        output_window: 400,
        decoding: 5,
        ..Demands::default()
    };
    assert!(bounds.beside_pair().is_none());
    assert_eq!(bounds.beside_encoders(), bounds);
}

/// An encoder takes the references a pair's stripped decode would be spared.
#[test]
fn an_encoder_is_held_to_the_references_a_stripped_decode_is_spared() {
    let asked = Demands {
        references_unless_stripped: References::Caller,
        ..Demands::default()
    };
    let encoder = asked.beside_pair();
    let caller = Demands {
        references: References::Caller,
        ..Demands::default()
    };
    assert_eq!(encoder, caller);
    let own_pipeline = DemandFacts {
        references: true,
        ..DemandFacts::default()
    };
    assert_eq!(
        encoder.unmet_by(true, own_pipeline),
        Some(UnmetDemand::Pipeline)
    );
}

/// The demands stand in the order a host answers for them, and each has
/// the stage its pool is shed under.
#[test]
fn the_demands_stand_in_a_hosts_order_each_with_its_stage() {
    let order = [
        UnmetDemand::Runtime,
        UnmetDemand::Vision,
        UnmetDemand::References,
        UnmetDemand::Pipeline,
        UnmetDemand::CachePartition,
        UnmetDemand::Window,
        UnmetDemand::Decoding,
        UnmetDemand::Realtime,
    ];
    assert!(order.is_sorted());
    assert_eq!(
        order.map(UnmetDemand::stage),
        [
            "wires",
            "vision",
            "references",
            "pipeline",
            "cache-partition",
            "context-window",
            "decoding",
            "realtime"
        ]
    );
}

/// What a list's entry keeps of its workers ([`LeastStated`]). Workers
/// that state one thing are judged by the entry as each of them is. Where
/// two state another runtime, another way to decide a constraint or
/// another pipeline, the entry states none, and meets no demand for one.
/// It keeps the narrower window, and takes images and a realtime session
/// only where both workers do. A list of no worker states nothing.
#[cfg(feature = "in-process")]
#[test]
fn a_lists_entry_keeps_what_every_worker_of_the_list_states() {
    let worker = DemandFacts {
        runtime: 7,
        references: true,
        host_pipeline: true,
        window: 8_192,
        decoding: 2,
        realtime: true,
        support: RouteSupport {
            cache_salt: true,
            extra_key: true,
            stripped_decode: true,
            media_hints: true,
            media_detail: true,
        },
    };
    let alike = LeastStated::of([(true, worker), (true, worker), (true, worker)]);
    assert_eq!((alike.vision, alike.facts), (true, worker));
    assert_eq!(LeastStated::of([]), LeastStated::default());

    let other = DemandFacts {
        runtime: 8,
        host_pipeline: false,
        window: 4_096,
        decoding: 3,
        realtime: false,
        support: RouteSupport {
            cache_salt: true,
            ..RouteSupport::default()
        },
        ..worker
    };
    let mixed = LeastStated::of([(true, worker), (false, other)]);
    assert_eq!(mixed.facts.support, other.support);
    let met = |demands: Demands| demands.met_by(mixed.vision, mixed.facts);
    let none = Demands::default();
    assert!(met(none), "a request that demands nothing");
    for runtime in [7, 8] {
        assert!(!met(Demands { runtime, ..none }), "two runtimes");
    }
    for decoding in [2, 3] {
        assert!(!met(Demands { decoding, ..none }), "two ways to decide");
    }
    for references in [References::Any, References::Caller, References::Worker] {
        let asked = Demands { references, ..none };
        assert!(!met(asked), "two pipelines: {references:?}");
    }
    let fits = Demands {
        input_window: 4_096,
        output_window: 4_096,
        ..none
    };
    assert!(met(fits), "the narrower window holds the request");
    let over = Demands {
        input_window: 4_097,
        ..none
    };
    assert!(!met(over), "a token over the narrower window");
    assert!(!met(Demands {
        vision: true,
        ..none
    }));
    assert!(!met(Demands {
        realtime: true,
        ..none
    }));

    // A worker that states no window takes a request of any size, and
    // leaves the window of the one that states one.
    let open = DemandFacts {
        window: 0,
        ..worker
    };
    let one_window = LeastStated::of([(true, open), (true, worker), (true, open)]);
    assert_eq!(one_window.facts.window, 8_192);
    assert_eq!(
        LeastStated::of([(true, open), (true, open)]).facts.window,
        0
    );
}

/// A uniform list's entry must also reject every demand its workers reject.
#[cfg(feature = "in-process")]
#[test]
fn a_demand_a_lists_entry_meets_is_met_by_each_worker_of_the_list() {
    const WINDOWS: [u32; 3] = [0, 4_096, 8_192];
    const NUMBERS: [u8; 3] = [0, 1, 2];
    let worker = |mut draw: usize| {
        let mut digit = |base: usize| {
            let digit = draw % base;
            draw /= base;
            digit
        };
        let facts = DemandFacts {
            runtime: u32::from(NUMBERS[digit(3)]),
            references: digit(2) == 1,
            host_pipeline: digit(2) == 1,
            window: WINDOWS[digit(3)],
            decoding: NUMBERS[digit(3)],
            realtime: digit(2) == 1,
            support: RouteSupport {
                cache_salt: digit(2) == 1,
                extra_key: digit(2) == 1,
                ..RouteSupport::default()
            },
        };
        (digit(2) == 1, facts)
    };
    let workers = 3 * 2 * 2 * 3 * 3 * 2 * 2 * 2 * 2;
    let demands = |mut draw: usize| {
        let mut digit = |base: usize| {
            let digit = draw % base;
            draw /= base;
            digit
        };
        Demands {
            runtime: u32::from(NUMBERS[digit(3)]),
            vision: digit(2) == 1,
            references: [
                References::None,
                References::Any,
                References::Caller,
                References::Worker,
            ][digit(4)],
            input_window: [0, 4_096, 6_000][digit(3)],
            output_window: [0, 5_000][digit(2)],
            decoding: NUMBERS[digit(3)],
            realtime: digit(2) == 1,
            cache_salt: digit(2) == 1,
            extra_key: digit(2) == 1,
            ..Demands::default()
        }
    };
    let demands: Vec<Demands> = (0..3 * 2 * 4 * 3 * 2 * 3 * 2 * 2 * 2)
        .map(demands)
        .collect();
    let met_by =
        |demand: &Demands, (vision, facts): (bool, DemandFacts)| demand.met_by(vision, facts);

    let mut seed = 0x9E37_79B9_usize;
    let mut drawn = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223) & 0xFFFF_FFFF;
        (seed >> 8) % workers
    };
    for list in 0..2_000 {
        let list: Vec<_> = (0..=list % 4).map(|_| worker(drawn())).collect();
        let entry = LeastStated::of(list.iter().copied());
        for demand in &demands {
            let each = list.iter().all(|stated| met_by(demand, *stated));
            let by_entry = met_by(demand, (entry.vision, entry.facts));
            assert!(!by_entry || each, "{demand:?} over {list:?}");
        }
    }
    for one in (0..workers).map(worker) {
        let entry = LeastStated::of([one, one, one]);
        for demand in &demands {
            let by_entry = met_by(demand, (entry.vision, entry.facts));
            assert_eq!(by_entry, met_by(demand, one), "{demand:?} over {one:?}");
        }
    }
}
