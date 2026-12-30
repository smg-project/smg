use std::{ptr, sync::Barrier};

use smg_worker::registry::Generation;

use super::*;

#[test]
fn repeated_wire_filter_reuses_the_lists_cached_places() {
    let reach = ListReach::new([any(HTTP), any(GRPC), any(HTTP), any(HTTP.union(GRPC))]);
    let prebuilt = reach
        .published_wire_slice(None, HTTP)
        .expect("HTTP slice must be built at generation publication");
    assert_eq!(prebuilt, &[0, 2, 3]);

    let (mut first, mut second) = (GatewayPlaces::default(), GatewayPlaces::default());
    let Taken::Held(a) = first.taken(&reach, stating(ASKER, HTTP), std::iter::empty()) else {
        panic!("expected narrowed places");
    };
    let Taken::Held(b) = second.taken(&reach, stating(OTHER, HTTP), std::iter::empty()) else {
        panic!("expected narrowed places");
    };
    let (a, b) = (a.places.expect("narrowed"), b.places.expect("narrowed"));
    assert_eq!(a, &[0, 2, 3]);
    assert_eq!(b, &[0, 2, 3]);
    assert!(
        ptr::eq(a.as_ptr(), prebuilt.as_ptr()),
        "first wire-filtered ask must borrow the slice built at generation publication"
    );
    assert!(
        ptr::eq(a.as_ptr(), b.as_ptr()),
        "repeated wire-filtered asks must borrow the cached list projection"
    );
    assert_eq!(first.undialed(), 1);
    assert_eq!(second.undialed(), 1);
    assert_eq!(reach.takes_calls(), 0);

    let Taken::Held(superset) = first.taken(
        &reach,
        stating(ASKER, HTTP.union(WireModes::ZMQ)),
        std::iter::empty(),
    ) else {
        panic!("expected narrowed places for HTTP|ZMQ");
    };
    assert!(ptr::eq(
        superset.places.expect("narrowed").as_ptr(),
        prebuilt.as_ptr()
    ));

    for id in 10..510 {
        let taken = first.taken(&reach, stating(GatewayId(id), HTTP), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 2, 3]), &[], &[]));
        assert_eq!(first.undialed(), 1);
    }
    assert_eq!(
        reach.takes_calls(),
        0,
        "gateway churn adds no worker-metadata read"
    );
    assert_eq!(
        Answer::from(first.taken(&reach, none_of(stating(ASKER, HTTP)), std::iter::empty())),
        Answer::Emptied(SUBSET_HINT)
    );
    assert_eq!(first.undialed(), 0);
    assert_eq!(reach.takes_calls(), 0, "subset_hint=0 stays O(1)");
}

#[test]
fn repeated_host_local_filter_reuses_cached_places_for_owner_and_foreign() {
    let reach = ListReach::new([
        any(HTTP),
        local(OTHER, HTTP),
        local(ASKER, HTTP),
        any(GRPC),
        any(HTTP),
    ]);
    let prebuilt_any_http = reach
        .published_wire_slice(None, HTTP)
        .expect("shared HTTP slice must be built at generation publication");
    assert_eq!(prebuilt_any_http, &[0, 4]);

    let (mut first, mut second) = (GatewayPlaces::default(), GatewayPlaces::default());
    let Taken::Held(owner_a) = first.taken(&reach, plain(ASKER), std::iter::empty()) else {
        panic!("expected owner places");
    };
    let Taken::Held(owner_b) = second.taken(&reach, plain(ASKER), std::iter::empty()) else {
        panic!("expected owner places");
    };
    let (owner_a, owner_b) = (
        owner_a.places.expect("narrowed owner"),
        owner_b.places.expect("narrowed owner"),
    );
    assert_eq!(owner_a, &[0, 2, 3, 4]);
    assert!(
        ptr::eq(owner_a.as_ptr(), owner_b.as_ptr()),
        "repeated owner asks must reuse the cached list projection"
    );
    assert_eq!((reach.merges(), reach.takes_calls()), (1, 0));

    for _ in 0..100 {
        let taken = first.taken(&reach, plain(ASKER), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 2, 3, 4]), &[], &[]));
    }
    assert_eq!((reach.merges(), reach.takes_calls()), (1, 0));

    let Taken::Held(foreign_a) = first.taken(&reach, plain(GatewayId(3)), std::iter::empty())
    else {
        panic!("expected foreign places");
    };
    let Taken::Held(foreign_b) = second.taken(&reach, plain(GatewayId(99)), std::iter::empty())
    else {
        panic!("expected foreign places");
    };
    let (foreign_a, foreign_b) = (
        foreign_a.places.expect("narrowed foreign"),
        foreign_b.places.expect("narrowed foreign"),
    );
    assert_eq!(foreign_a, &[0, 3, 4]);
    assert!(
        ptr::eq(foreign_a.as_ptr(), foreign_b.as_ptr()),
        "foreign gateways must share one cached projection"
    );
    let Taken::Held(foreign_http) =
        first.taken(&reach, stating(GatewayId(3), HTTP), std::iter::empty())
    else {
        panic!("expected foreign HTTP places");
    };
    assert!(ptr::eq(
        foreign_http.places.expect("narrowed").as_ptr(),
        prebuilt_any_http.as_ptr()
    ));
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (1, 0),
        "foreign borrows pre-indexed Any slices"
    );

    for id in 100..1_100 {
        let taken = first.taken(&reach, plain(GatewayId(id)), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 3, 4]), &[], &[]));
    }
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (1, 0),
        "foreign gateway churn adds no merges or worker reads"
    );
    assert_eq!(reach.local_cache_stats(), (1, 4));

    let emptied = first.taken(&reach, stating(ASKER, WireModes::ZMQ), std::iter::empty());
    assert_eq!(Answer::from(emptied), Answer::Emptied(WIRES));
    assert_eq!(first.undialed(), 4);
    let emptied_again = second.taken(&reach, stating(ASKER, WireModes::ZMQ), std::iter::empty());
    assert_eq!(Answer::from(emptied_again), Answer::Emptied(WIRES));
    assert_eq!(second.undialed(), 4);
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (1, 0),
        "unmatched wire mask empties without walking or merging"
    );

    let vetoes = [
        StandingVeto {
            place: 1,
            held: true,
        },
        StandingVeto {
            place: 2,
            held: false,
        },
        StandingVeto {
            place: 3,
            held: true,
        },
    ];
    let narrowed = first.taken(&reach, stating(ASKER, HTTP), vetoes.into_iter());
    assert_eq!(Answer::from(narrowed), held(Some(&[0, 2, 4]), &[2], &[]));
    assert_eq!(first.undialed(), 1);
}

#[test]
fn generation_change_rebuilds_cache_and_drops_old_generation() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let upsert = |n: u32, reach: Reach| {
        let key = format!("http://worker-{n}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![MODEL.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write");
    };
    upsert(0, any(HTTP));
    upsert(1, any(GRPC));
    upsert(2, local(ASKER, HTTP));

    let gen1 = objects
        .registry()
        .model_generation(MODEL)
        .expect("generation 1");
    let weak_gen1 = Arc::downgrade(&gen1);
    let mut buffers = GatewayPlaces::default();
    let reach1 = objects.reach(&gen1, Role::Single);
    let expected_gen1_any_http: Vec<u32> = (0_u32..)
        .zip(objects.lent(&gen1, Role::Single).workers.iter())
        .filter(|(_, worker)| worker.url().ends_with("worker-0:8000"))
        .map(|(place, _)| place)
        .collect();
    let prebuilt_gen1 = reach1
        .published_wire_slice(None, HTTP)
        .expect("gen1 shared HTTP slice must be built at generation publication");
    assert_eq!(prebuilt_gen1, expected_gen1_any_http.as_slice());

    let Taken::Held(f1) = buffers.taken(reach1, stating(OTHER, HTTP), std::iter::empty()) else {
        panic!("expected narrowed foreign gen1");
    };
    assert!(ptr::eq(
        f1.places.expect("narrowed").as_ptr(),
        prebuilt_gen1.as_ptr()
    ));

    let expected_gen1: Vec<u32> = (0_u32..)
        .zip(objects.lent(&gen1, Role::Single).workers.iter())
        .filter(|(_, worker)| !worker.url().ends_with("worker-1:8000"))
        .map(|(place, _)| place)
        .collect();
    let ptr1 = {
        let Taken::Held(h) = buffers.taken(reach1, stating(ASKER, HTTP), std::iter::empty()) else {
            panic!("expected narrowed gen1");
        };
        let slice = h.places.expect("narrowed");
        assert_eq!(slice, expected_gen1.as_slice());
        slice.as_ptr()
    };
    for _ in 0..20 {
        let Taken::Held(h) = buffers.taken(reach1, stating(ASKER, HTTP), std::iter::empty()) else {
            panic!("expected cached gen1");
        };
        assert_eq!(h.places.expect("narrowed").as_ptr(), ptr1);
    }
    assert_eq!((reach1.merges(), reach1.takes_calls()), (1, 0));

    // Worker 1 switches from gRPC to HTTP, publishing generation 2.
    upsert(1, any(HTTP));
    let gen2 = objects
        .registry()
        .model_generation(MODEL)
        .expect("generation 2");
    assert!(!Arc::ptr_eq(&gen1, &gen2));
    let reach2 = objects.reach(&gen2, Role::Single);
    assert_eq!(
        reach2.published_wire_slice(None, HTTP),
        None,
        "uniform bucket allocates no wire slice table"
    );
    let Taken::Held(h2) = buffers.taken(reach2, stating(ASKER, HTTP), std::iter::empty()) else {
        panic!("expected whole gen2 for owner");
    };
    assert_eq!(h2.places, None, "owner now takes every worker in gen2");
    assert_eq!(buffers.undialed(), 0);
    assert_eq!((reach2.merges(), reach2.takes_calls()), (0, 0));

    let expected_foreign: Vec<u32> = (0_u32..)
        .zip(objects.lent(&gen2, Role::Single).workers.iter())
        .filter(|(_, worker)| !worker.url().ends_with("worker-2:8000"))
        .map(|(place, _)| place)
        .collect();
    assert_eq!(expected_foreign.len(), 2);
    let Taken::Held(f2) = buffers.taken(reach2, stating(OTHER, HTTP), std::iter::empty()) else {
        panic!("expected foreign gen2");
    };
    assert_eq!(f2.places, Some(expected_foreign.as_slice()));
    assert_eq!((reach2.merges(), reach2.takes_calls()), (0, 0));
    for _ in 0..20 {
        let _ = buffers.taken(reach2, stating(ASKER, HTTP), std::iter::empty());
        let _ = buffers.taken(reach2, stating(OTHER, HTTP), std::iter::empty());
    }
    assert_eq!((reach2.merges(), reach2.takes_calls()), (0, 0));

    drop(gen1);
    assert!(
        weak_gen1.upgrade().is_none(),
        "old generation and its reach cache drop automatically"
    );
}

#[test]
fn local_cache_bounds_entries_and_places_under_owner_churn() {
    let mut workers = vec![any(HTTP), any(GRPC)];
    for gw in 1..=16_u64 {
        workers.push(local(GatewayId(gw), HTTP));
    }
    let reach = ListReach::new(workers).with_local_bounds(4, 10);
    let mut buffers = GatewayPlaces::default();

    for round in 0..3 {
        for gw in 1..=16_u64 {
            let taken = buffers.taken(&reach, stating(GatewayId(gw), HTTP), std::iter::empty());
            let expected = [0, u32::try_from(gw + 1).expect("fits u32")];
            assert_eq!(
                Answer::from(taken),
                held(Some(&expected), &[], &[]),
                "round {round} gw {gw}"
            );
            assert_eq!(buffers.undialed(), 1);
            let (entries, places) = reach.local_cache_stats();
            assert!(entries <= 4, "entries {entries} exceeded cap 4");
            assert!(places <= 10, "places {places} exceeded cap 10");
        }
    }

    let merges_before = reach.merges();
    for _ in 0..50 {
        let taken = buffers.taken(&reach, stating(GatewayId(16), HTTP), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 17]), &[], &[]));
    }
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (merges_before, 0),
        "cached owner stays hot with zero extra merges or worker reads"
    );

    // An entry wider than max_places is answered uncached without disturbing existing entries.
    let tight = ListReach::new([
        any(HTTP),
        any(HTTP),
        any(HTTP),
        local(ASKER, HTTP),
        local(OTHER, HTTP),
    ])
    .with_local_bounds(4, 2);
    let taken = buffers.taken(&tight, plain(ASKER), std::iter::empty());
    assert_eq!(Answer::from(taken), held(Some(&[0, 1, 2, 3]), &[], &[]));
    assert_eq!(tight.local_cache_stats(), (0, 0));
}

#[test]
fn concurrent_callers_share_and_evict_cached_projections_safely() {
    let mixed = Arc::new(ListReach::new((0..64).map(|at| {
        if at % 3 == 0 {
            any(GRPC)
        } else {
            any(HTTP)
        }
    })));
    let expected_http: Vec<u32> = (0_u32..64).filter(|at| at % 3 != 0).collect();
    let expected_grpc: Vec<u32> = (0_u32..64).filter(|at| at % 3 == 0).collect();
    let http_prebuilt = mixed
        .published_wire_slice(None, HTTP)
        .expect("HTTP slice must be built at generation publication");
    let grpc_prebuilt = mixed
        .published_wire_slice(None, GRPC)
        .expect("GRPC slice must be built at generation publication");
    assert_eq!(http_prebuilt, expected_http.as_slice());
    assert_eq!(grpc_prebuilt, expected_grpc.as_slice());
    let (http_addr, grpc_addr) = (http_prebuilt.as_ptr().addr(), grpc_prebuilt.as_ptr().addr());

    let start = Arc::new(Barrier::new(8));
    std::thread::scope(|scope| {
        for tid in 0..8_u64 {
            let reach = Arc::clone(&mixed);
            let start = Arc::clone(&start);
            let expected_http = &expected_http;
            let expected_grpc = &expected_grpc;
            scope.spawn(move || {
                let mut buffers = GatewayPlaces::default();
                start.wait();
                for iter_idx in 0..200_u64 {
                    let gw = GatewayId(1 + ((tid + iter_idx) % 64));
                    let (wires, want, want_addr, undialed) = if (tid + iter_idx) % 2 == 0 {
                        (
                            HTTP,
                            expected_http.as_slice(),
                            http_addr,
                            expected_grpc.len() as u64,
                        )
                    } else {
                        (
                            GRPC,
                            expected_grpc.as_slice(),
                            grpc_addr,
                            expected_http.len() as u64,
                        )
                    };
                    let Taken::Held(h) =
                        buffers.taken(&reach, stating(gw, wires), std::iter::empty())
                    else {
                        panic!("expected narrowed places");
                    };
                    let got = h.places.expect("narrowed");
                    assert_eq!(got, want);
                    assert_eq!(got.as_ptr().addr(), want_addr);
                    assert_eq!(buffers.undialed(), undialed);
                }
            });
        }
    });
    assert_eq!(
        mixed.takes_calls(),
        0,
        "concurrent mixed-wire callers read only prebuilt generation slices"
    );

    let mut local_workers = vec![any(HTTP), any(GRPC)];
    for gw in 1..=12_u64 {
        local_workers.push(local(GatewayId(gw), HTTP));
    }
    let local_reach = Arc::new(ListReach::new(local_workers).with_local_bounds(6, 24));
    let start = Arc::new(Barrier::new(8));
    std::thread::scope(|scope| {
        for tid in 0..8_u64 {
            let reach = Arc::clone(&local_reach);
            let start = Arc::clone(&start);
            scope.spawn(move || {
                let mut buffers = GatewayPlaces::default();
                start.wait();
                for step in 0..200_u64 {
                    let gw = GatewayId(1 + ((tid * 7 + step) % 20));
                    let taken = buffers.taken(&reach, stating(gw, HTTP), std::iter::empty());
                    if gw.0 <= 12 {
                        let expected = [0, u32::try_from(gw.0 + 1).expect("fits u32")];
                        assert_eq!(Answer::from(taken), held(Some(&expected), &[], &[]));
                    } else {
                        assert_eq!(Answer::from(taken), held(Some(&[0]), &[], &[]));
                    }
                    assert_eq!(buffers.undialed(), 1);
                }
            });
        }
    });
    let (entries, places) = local_reach.local_cache_stats();
    assert!(entries <= 6 && places <= 24);
}

#[test]
fn alternating_owners_beside_large_any_pool_do_not_thrash_cache() {
    let mut workers = vec![any(HTTP); 32_768];
    workers.push(local(ASKER, HTTP));
    workers.push(local(OTHER, HTTP));
    let reach = ListReach::new(workers);
    assert_eq!(reach.published_wire_slice(None, HTTP), None);
    let mut buffers = GatewayPlaces::default();

    let (asker_ptr, other_ptr) = {
        let Taken::Held(a) = buffers.taken(&reach, plain(ASKER), std::iter::empty()) else {
            panic!("expected narrowed places for ASKER");
        };
        let a_places = a.places.expect("narrowed");
        assert_eq!(a_places.len(), 32_769);
        assert_eq!(a_places.last(), Some(&32_768));
        let a_ptr = a_places.as_ptr();
        assert_eq!(buffers.undialed(), 0);

        let Taken::Held(b) = buffers.taken(&reach, plain(OTHER), std::iter::empty()) else {
            panic!("expected narrowed places for OTHER");
        };
        let b_places = b.places.expect("narrowed");
        assert_eq!(b_places.len(), 32_769);
        assert_eq!(b_places.last(), Some(&32_769));
        let b_ptr = b_places.as_ptr();
        assert_eq!(buffers.undialed(), 0);
        (a_ptr, b_ptr)
    };

    for _ in 0..20 {
        let Taken::Held(a) = buffers.taken(&reach, plain(ASKER), std::iter::empty()) else {
            panic!("expected cached ASKER");
        };
        let a_places = a.places.expect("narrowed");
        assert_eq!(a_places.len(), 32_769);
        assert_eq!(a_places.as_ptr(), asker_ptr);

        let Taken::Held(b) = buffers.taken(&reach, plain(OTHER), std::iter::empty()) else {
            panic!("expected cached OTHER");
        };
        let b_places = b.places.expect("narrowed");
        assert_eq!(b_places.len(), 32_769);
        assert_eq!(b_places.as_ptr(), other_ptr);
    }
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (2, 0),
        "alternating owners over a large Any pool must do zero worker scans, merge each owner once, and never evict"
    );
    assert_eq!(reach.local_cache_stats(), (2, 65_538));
}

#[test]
fn many_host_local_zmq_owners_do_not_evict_or_rescan() {
    let reach = ListReach::new((1..=1_000_u64).map(|gw| local(GatewayId(gw), WireModes::ZMQ)));
    assert_eq!(
        reach.published_wire_slice(Some(GatewayId(1)), WireModes::ZMQ),
        None
    );
    let mut buffers = GatewayPlaces::default();

    for round in 0..2 {
        for gw in 1..=1_000_u64 {
            let taken = buffers.taken(
                &reach,
                stating(GatewayId(gw), WireModes::ZMQ),
                std::iter::empty(),
            );
            let place = u32::try_from(gw - 1).expect("fits u32");
            assert_eq!(
                Answer::from(taken),
                held(Some(&[place]), &[], &[]),
                "round {round} gw {gw}"
            );
            assert_eq!(buffers.undialed(), 0);
        }
    }
    assert_eq!(
        (reach.merges(), reach.takes_calls()),
        (0, 0),
        "1,000 host-local ZMQ owners must borrow directly from immutable generation slices"
    );
    assert_eq!(reach.local_cache_stats(), (0, 0));

    // Mixed-wire host-local owners and hybrid Any(HTTP) + local(ZMQ) lists also avoid merges.
    let mixed_local = ListReach::new([
        local(ASKER, HTTP),
        local(ASKER, GRPC),
        local(OTHER, WireModes::ZMQ),
    ]);
    let prebuilt_http = mixed_local
        .published_wire_slice(Some(ASKER), HTTP)
        .expect("owner HTTP slice must be built at generation publication");
    assert_eq!(prebuilt_http, &[0]);

    let Taken::Held(http_a) = buffers.taken(&mixed_local, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected split-owner HTTP slice");
    };
    let http_ptr = http_a.places.expect("narrowed").as_ptr();
    assert!(ptr::eq(http_ptr, prebuilt_http.as_ptr()));
    assert_eq!(buffers.undialed(), 1);
    let Taken::Held(http_b) = buffers.taken(&mixed_local, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected cached split-owner HTTP slice");
    };
    assert_eq!(http_b.places, Some([0].as_slice()));
    assert_eq!(http_b.places.expect("narrowed").as_ptr(), http_ptr);
    assert_eq!((mixed_local.merges(), mixed_local.takes_calls()), (0, 0));
    assert_eq!(mixed_local.local_cache_stats(), (0, 0));

    let hybrid = ListReach::new([
        any(HTTP),
        any(HTTP),
        local(ASKER, WireModes::ZMQ),
        local(OTHER, WireModes::ZMQ),
    ]);
    assert_eq!(
        Answer::from(buffers.taken(&hybrid, stating(ASKER, HTTP), std::iter::empty())),
        held(Some(&[0, 1]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 1);
    assert_eq!(
        Answer::from(buffers.taken(&hybrid, stating(ASKER, WireModes::ZMQ), std::iter::empty())),
        held(Some(&[2]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 2);
    assert_eq!((hybrid.merges(), hybrid.takes_calls()), (0, 0));
    assert_eq!(hybrid.local_cache_stats(), (0, 0));
}

#[test]
fn merged_cache_key_distinguishes_owner_and_shared_wire_slices() {
    let mut buffers = GatewayPlaces::default();

    let mixed_owner = ListReach::new([
        any(HTTP.union(GRPC)),
        local(ASKER, HTTP),
        local(ASKER, GRPC),
    ]);
    let http_ptr = {
        let Taken::Held(h) = buffers.taken(&mixed_owner, stating(ASKER, HTTP), std::iter::empty())
        else {
            panic!("expected narrowed HTTP merge");
        };
        let slice = h.places.expect("narrowed");
        assert_eq!(slice, &[0, 1]);
        let ptr = slice.as_ptr();
        assert_eq!(buffers.undialed(), 1);
        ptr
    };
    assert_eq!(
        Answer::from(buffers.taken(&mixed_owner, stating(ASKER, GRPC), std::iter::empty())),
        held(Some(&[0, 2]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 1);
    let Taken::Held(http_again) =
        buffers.taken(&mixed_owner, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected cached HTTP merge");
    };
    let again = http_again.places.expect("narrowed");
    assert_eq!(again, &[0, 1]);
    assert!(ptr::eq(again.as_ptr(), http_ptr));
    assert_eq!(buffers.undialed(), 1);
    assert_eq!((mixed_owner.merges(), mixed_owner.takes_calls()), (2, 0));
    assert_eq!(mixed_owner.local_cache_stats(), (2, 4));

    let mixed_shared = ListReach::new([any(HTTP), any(GRPC), local(ASKER, HTTP.union(GRPC))]);
    let shared_http_ptr = {
        let Taken::Held(h) = buffers.taken(&mixed_shared, stating(ASKER, HTTP), std::iter::empty())
        else {
            panic!("expected narrowed shared HTTP merge");
        };
        let slice = h.places.expect("narrowed");
        assert_eq!(slice, &[0, 2]);
        let ptr = slice.as_ptr();
        assert_eq!(buffers.undialed(), 1);
        ptr
    };
    assert_eq!(
        Answer::from(buffers.taken(&mixed_shared, stating(ASKER, GRPC), std::iter::empty())),
        held(Some(&[1, 2]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 1);
    let Taken::Held(shared_http_again) =
        buffers.taken(&mixed_shared, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected cached shared HTTP merge");
    };
    let again = shared_http_again.places.expect("narrowed");
    assert_eq!(again, &[0, 2]);
    assert!(ptr::eq(again.as_ptr(), shared_http_ptr));
    assert_eq!((mixed_shared.merges(), mixed_shared.takes_calls()), (2, 0));
    assert_eq!(mixed_shared.local_cache_stats(), (2, 4));
}

#[test]
fn local_cache_evicts_by_cumulative_place_limit() {
    // Deterministic (4, 4) case: two 2-place projections fit (4 places), then a 3-place projection
    // must evict both regardless of eviction order, leaving (1, 3).
    let reach = ListReach::new([
        any(HTTP),
        local(GatewayId(1), HTTP),
        local(GatewayId(2), HTTP),
        local(GatewayId(3), HTTP),
        local(GatewayId(3), HTTP),
    ])
    .with_local_bounds(4, 4);
    let mut buffers = GatewayPlaces::default();

    assert_eq!(
        Answer::from(buffers.taken(&reach, stating(GatewayId(1), HTTP), std::iter::empty())),
        held(Some(&[0, 1]), &[], &[])
    );
    assert_eq!(reach.local_cache_stats(), (1, 2));
    assert_eq!(
        Answer::from(buffers.taken(&reach, stating(GatewayId(2), HTTP), std::iter::empty())),
        held(Some(&[0, 2]), &[], &[])
    );
    assert_eq!(reach.local_cache_stats(), (2, 4));
    assert_eq!(
        Answer::from(buffers.taken(&reach, stating(GatewayId(3), HTTP), std::iter::empty())),
        held(Some(&[0, 3, 4]), &[], &[])
    );
    assert_eq!(reach.local_cache_stats(), (1, 3));

    // Wide entry cap (64) with tight place cap (7): each 3-place owner projection caps entries at 2.
    let mut workers = vec![any(HTTP), any(HTTP), any(GRPC)];
    for gw in 1..=8_u64 {
        workers.push(local(GatewayId(gw), HTTP));
    }
    let bounded = ListReach::new(workers).with_local_bounds(64, 7);
    for gw in 1..=8_u64 {
        let place = u32::try_from(gw + 2).expect("fits u32");
        let taken = buffers.taken(&bounded, stating(GatewayId(gw), HTTP), std::iter::empty());
        assert_eq!(Answer::from(taken), held(Some(&[0, 1, place]), &[], &[]));
        assert_eq!(buffers.undialed(), 1);
        let (entries, places) = bounded.local_cache_stats();
        assert!(places <= 7, "places {places} exceeded cap 7");
        assert!(entries <= 2, "entries {entries} exceeded 7/3 = 2");
    }
}

#[test]
fn host_local_subset_hint_zero_and_foreign_wire_slots_stay_distinct() {
    let mut buffers = GatewayPlaces::default();

    let with_any = ListReach::new([any(GRPC), local(OTHER, HTTP)]);
    assert_eq!(
        Answer::from(buffers.taken(&with_any, none_of(plain(ASKER)), std::iter::empty())),
        Answer::Emptied(SUBSET_HINT)
    );
    assert_eq!((with_any.merges(), with_any.takes_calls()), (0, 0));

    let local_only = ListReach::new([local(OTHER, HTTP)]);
    assert_eq!(
        Answer::from(buffers.taken(&local_only, none_of(plain(OTHER)), std::iter::empty())),
        Answer::Emptied(SUBSET_HINT)
    );
    assert_eq!((local_only.merges(), local_only.takes_calls()), (0, 0));

    let foreign_list = ListReach::new([any(HTTP), any(GRPC), local(OTHER, HTTP)]);
    assert_eq!(
        foreign_list.published_wire_slice(None, HTTP),
        Some([0].as_slice())
    );
    let foreign = GatewayId(3);
    assert_eq!(
        Answer::from(buffers.taken(&foreign_list, plain(foreign), std::iter::empty())),
        held(Some(&[0, 1]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 0);
    assert_eq!(
        Answer::from(buffers.taken(
            &foreign_list,
            stating(foreign, WireModes::NONE),
            std::iter::empty(),
        )),
        Answer::Emptied(WIRES)
    );
    assert_eq!(buffers.undialed(), 2);
    assert_eq!(
        Answer::from(buffers.taken(&foreign_list, stating(foreign, HTTP), std::iter::empty())),
        held(Some(&[0]), &[], &[])
    );
    assert_eq!(buffers.undialed(), 1);
    assert_eq!((foreign_list.merges(), foreign_list.takes_calls()), (0, 0));
}

#[test]
fn unfiltered_wildcard_fleet_cut_builds_zero_wire_slices() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let upsert = |name: &str, model: &str, reach: Reach| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write");
    };
    let _ = ListReach::take_wire_index_builds();
    upsert("a-http", MODEL, any(HTTP));
    upsert("a-grpc", MODEL, any(GRPC));
    upsert("b-grpc", "model-b", any(GRPC));
    assert!(ListReach::take_wire_index_builds() >= 1);

    let model_gen = objects
        .registry()
        .model_generation(MODEL)
        .expect("model generation");
    let model_reach = objects.reach(&model_gen, Role::Single);
    assert!(
        model_reach.published_wire_slice(None, HTTP).is_some(),
        "per-model generation must pre-build HTTP wire slice at publication"
    );
    assert!(
        model_reach.published_wire_slice(None, GRPC).is_some(),
        "per-model generation must pre-build gRPC wire slice at publication"
    );
    assert_eq!(ListReach::take_wire_index_builds(), 0);

    let fleet = objects.registry().global_generation();
    assert!(!fleet.is_cut(), "ordinary writes leave fleet by_role lazy");
    let _ = Members::take_staged_reach_misses();
    let fleet_lent = objects.lent(&fleet, Role::Single);
    let fleet_reach = objects.reach(&fleet, Role::Single);
    let mut buffers = GatewayPlaces::default();
    assert_eq!(
        Answer::from(buffers.taken(fleet_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    let prebuilt_http = fleet_reach
        .published_wire_slice(None, HTTP)
        .expect("fleet HTTP wire slice must be staged at publication");
    let prebuilt_grpc = fleet_reach
        .published_wire_slice(None, GRPC)
        .expect("fleet gRPC wire slice must be staged at publication");
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            fleet_reach.takes_calls()
        ),
        (0, 0, 0)
    );

    let expected_http: Vec<u32> = (0_u32..)
        .zip(fleet_lent.workers.iter())
        .filter(|(_, w)| w.url().contains("a-http"))
        .map(|(p, _)| p)
        .collect();
    let expected_grpc: Vec<u32> = (0_u32..)
        .zip(fleet_lent.workers.iter())
        .filter(|(_, w)| w.url().contains("grpc"))
        .map(|(p, _)| p)
        .collect();
    assert_eq!(prebuilt_http, expected_http.as_slice());
    assert_eq!(prebuilt_grpc, expected_grpc.as_slice());
    let Taken::Held(http_first) =
        buffers.taken(fleet_reach, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected narrowed HTTP wildcard slice");
    };
    assert!(ptr::eq(
        http_first.places.expect("narrowed HTTP").as_ptr(),
        prebuilt_http.as_ptr()
    ));
    let Taken::Held(http_again) =
        buffers.taken(fleet_reach, stating(OTHER, HTTP), std::iter::empty())
    else {
        panic!("expected cached HTTP wildcard slice");
    };
    assert!(ptr::eq(
        http_again.places.expect("narrowed HTTP").as_ptr(),
        prebuilt_http.as_ptr()
    ));
    let Taken::Held(grpc_first) =
        buffers.taken(fleet_reach, stating(ASKER, GRPC), std::iter::empty())
    else {
        panic!("expected narrowed gRPC wildcard slice");
    };
    assert!(ptr::eq(
        grpc_first.places.expect("narrowed gRPC").as_ptr(),
        prebuilt_grpc.as_ptr()
    ));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            fleet_reach.takes_calls()
        ),
        (0, 0)
    );

    // Host-local mixed-wire fleet: both shared and owner slices are staged at publication.
    upsert("local-http", MODEL, local(ASKER, HTTP));
    upsert("local-grpc", "model-b", local(ASKER, GRPC));
    let local_fleet = objects.registry().global_generation();
    assert!(
        !local_fleet.is_cut(),
        "local writes leave fleet by_role lazy"
    );
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let local_lent = objects.lent(&local_fleet, Role::Single);
    let local_reach = objects.reach(&local_fleet, Role::Single);
    assert_eq!(
        Answer::from(buffers.taken(local_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    let expected_any: Vec<u32> = (0_u32..)
        .zip(local_lent.workers.iter())
        .filter(|(_, w)| !w.url().contains("local-"))
        .map(|(p, _)| p)
        .collect();
    assert_eq!(
        Answer::from(buffers.taken(local_reach, plain(OTHER), std::iter::empty())),
        held(Some(&expected_any), &[], &[])
    );
    assert!(local_reach.published_wire_slice(None, HTTP).is_some());
    assert!(local_reach.published_wire_slice(None, GRPC).is_some());
    assert!(local_reach
        .published_wire_slice(Some(ASKER), HTTP)
        .is_some());
    assert!(local_reach
        .published_wire_slice(Some(ASKER), GRPC)
        .is_some());
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses()
        ),
        (0, 0)
    );

    let expected_local_http: Vec<u32> = (0_u32..)
        .zip(local_lent.workers.iter())
        .filter(|(_, w)| w.url().contains("-http"))
        .map(|(p, _)| p)
        .collect();
    assert_eq!(
        Answer::from(buffers.taken(local_reach, stating(ASKER, HTTP), std::iter::empty())),
        held(Some(&expected_local_http), &[], &[])
    );
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            local_reach.takes_calls()
        ),
        (0, 0)
    );

    // Batched reconcile (`restore_from`) keeps fleet lazy and stages wire slices at publication.
    let mut cut = objects.checkpoint(&store);
    let mut extra = cut.rows[0].clone();
    extra.id = WorkerId(99);
    extra.facts.key = "http://reconcile-http:8000".to_owned();
    extra.facts.engine = extra.facts.key.clone();
    extra.facts.wire_modes = HTTP;
    extra.facts.reachable_from = Reachability::Any;
    let mut extra2 = extra.clone();
    extra2.id = WorkerId(100);
    extra2.facts.key = "http://reconcile-grpc:8000".to_owned();
    extra2.facts.engine = extra2.facts.key.clone();
    extra2.facts.wire_modes = GRPC;
    cut.rows.push(extra);
    cut.rows.push(extra2);
    assert!(objects.restore_from(&store, cut));
    let restored = objects.registry().global_generation();
    assert!(!restored.is_cut(), "reconcile leaves fleet by_role lazy");
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let restored_reach = objects.reach(&restored, Role::Single);
    assert!(restored_reach.published_wire_slice(None, HTTP).is_some());
    assert!(restored_reach.published_wire_slice(None, GRPC).is_some());
    assert!(matches!(
        buffers.taken(restored_reach, stating(ASKER, HTTP), std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            restored_reach.takes_calls(),
        ),
        (0, 0, 0)
    );

    // Two wildcard requests holding a stale uncut fleet across a concurrent removal retry against
    // the current staged generation so both unfiltered and filtered asks build zero wire indexes.
    upsert("stale-http", "model-c", any(HTTP));
    let stale_fleet = objects.registry().global_generation();
    let stale_unfiltered = Arc::clone(&stale_fleet);
    let stale_filtered = Arc::clone(&stale_fleet);
    assert!(!stale_fleet.is_cut());
    let stale_row = objects
        .read_row_under("http://stale-http:8000")
        .expect("stale row");
    assert!(objects
        .remove(&store, stale_row.id, stale_row.revision)
        .is_some());
    let current_fleet = objects.registry().global_generation();
    let unstated_before = objects.unstated();
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let retried_unfiltered = objects
        .ready_generation(stale_unfiltered, || {
            Some(objects.registry().global_generation())
        })
        .expect("current fleet generation");
    assert!(Arc::ptr_eq(&retried_unfiltered, &current_fleet));
    assert!(!stale_fleet.is_cut());
    let stale_lent = objects.lent(&retried_unfiltered, Role::Single);
    let stale_reach = objects.reach(&retried_unfiltered, Role::Single);
    let expected_stale_urls: Vec<&str> = stale_fleet
        .members()
        .iter()
        .map(|w| w.url())
        .filter(|url| *url != "http://stale-http:8000")
        .collect();
    assert_eq!(expected_stale_urls.len() + 1, stale_fleet.members().len());
    let actual_stale_urls: Vec<&str> = stale_lent.workers.iter().map(|w| w.url()).collect();
    assert_eq!(actual_stale_urls, expected_stale_urls);
    assert_eq!(stale_reach.worker_count(), stale_lent.workers.len());
    assert_eq!(
        Answer::from(buffers.taken(stale_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    let expected_stale_any: Vec<u32> = (0_u32..)
        .zip(stale_lent.workers.iter())
        .filter(|(_, w)| !w.url().contains("local-"))
        .map(|(p, _)| p)
        .collect();
    assert_eq!(
        Answer::from(buffers.taken(stale_reach, plain(OTHER), std::iter::empty())),
        held(Some(&expected_stale_any), &[], &[])
    );
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            objects.unstated(),
        ),
        (0, 0, unstated_before),
        "unfiltered asks across concurrent removal race must build zero wire indexes"
    );
    assert!(stale_reach.published_wire_slice(None, HTTP).is_some());
    assert!(stale_reach
        .published_wire_slice(Some(ASKER), HTTP)
        .is_some());

    let retried_filtered = objects
        .ready_generation(stale_filtered, || {
            Some(objects.registry().global_generation())
        })
        .expect("current fleet generation");
    assert!(Arc::ptr_eq(&retried_filtered, &retried_unfiltered));
    let filtered_reach = objects.reach(&retried_filtered, Role::Single);
    let expected_stale_http: Vec<u32> = (0_u32..)
        .zip(stale_lent.workers.iter())
        .filter(|(_, w)| w.url().contains("-http"))
        .map(|(p, _)| p)
        .collect();
    assert_eq!(
        Answer::from(buffers.taken(filtered_reach, stating(ASKER, HTTP), std::iter::empty())),
        held(Some(&expected_stale_http), &[], &[])
    );
    assert_eq!(
        ListReach::take_wire_index_builds(),
        0,
        "wire-filtered ask across concurrent removal race must build zero wire indexes"
    );
    assert_eq!(
        Answer::from(buffers.taken(filtered_reach, stating(ASKER, HTTP), std::iter::empty())),
        held(Some(&expected_stale_http), &[], &[])
    );
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            filtered_reach.takes_calls()
        ),
        (0, 0, 0)
    );

    // Concurrent removal plus addition also retries cleanly onto the newest staged generation.
    upsert("churn-old-http", "model-d", any(HTTP));
    let churn_stale_unfiltered = objects.registry().global_generation();
    let churn_stale_filtered = Arc::clone(&churn_stale_unfiltered);
    let churn_row = objects
        .read_row_under("http://churn-old-http:8000")
        .expect("churn row");
    assert!(objects
        .remove(&store, churn_row.id, churn_row.revision)
        .is_some());
    upsert("churn-new-http", "model-d", any(HTTP));
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let churn_unfiltered = objects
        .ready_generation(churn_stale_unfiltered, || {
            Some(objects.registry().global_generation())
        })
        .expect("newest fleet generation");
    let churn_filtered = objects
        .ready_generation(churn_stale_filtered, || {
            Some(objects.registry().global_generation())
        })
        .expect("newest fleet generation");
    assert!(Arc::ptr_eq(&churn_unfiltered, &churn_filtered));
    let churn_lent = objects.lent(&churn_unfiltered, Role::Single);
    let churn_reach = objects.reach(&churn_filtered, Role::Single);
    assert!(churn_lent
        .workers
        .iter()
        .any(|w| w.url() == "http://churn-new-http:8000"));
    assert!(churn_lent
        .workers
        .iter()
        .all(|w| w.url() != "http://churn-old-http:8000"));
    assert!(matches!(
        buffers.taken(churn_reach, plain(ASKER), std::iter::empty()),
        Taken::Held(_)
    ));
    assert!(matches!(
        buffers.taken(churn_reach, stating(ASKER, HTTP), std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            churn_reach.takes_calls()
        ),
        (0, 0, 0)
    );

    // Bounded fallback when reload still returns the same stale generation keeps unfiltered
    // builds at zero, and a later caller holding that lazily-cut generation still switches to
    // the current staged generation once published.
    let same_gen = objects
        .ready_generation(Arc::clone(&stale_fleet), || Some(Arc::clone(&stale_fleet)))
        .expect("bounded fallback");
    assert!(Arc::ptr_eq(&same_gen, &stale_fleet));
    let fallback_lent = objects.lent(&same_gen, Role::Single);
    let fallback_reach = objects.reach(&same_gen, Role::Single);
    let fallback_urls: Vec<&str> = fallback_lent.workers.iter().map(|w| w.url()).collect();
    assert_eq!(fallback_urls, expected_stale_urls);
    assert_eq!(fallback_reach.worker_count(), expected_stale_urls.len());
    assert_eq!(Members::take_staged_reach_misses(), 1);
    assert!(matches!(
        buffers.taken(fallback_reach, plain(ASKER), std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(ListReach::take_wire_index_builds(), 0);
    let recovered = objects
        .ready_generation(stale_fleet, || Some(objects.registry().global_generation()))
        .expect("recovered staged generation");
    assert!(Arc::ptr_eq(&recovered, &churn_unfiltered));
    let recovered_reach = objects.reach(&recovered, Role::Single);
    assert!(matches!(
        buffers.taken(recovered_reach, stating(ASKER, HTTP), std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            recovered_reach.takes_calls()
        ),
        (0, 0, 0)
    );
}

#[test]
fn uncarried_fleet_outside_enter_staged_counts_miss_and_defers_wire_index() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let upsert = |name: &str, model: &str, reach: Reach| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write");
    };
    upsert("a-http", MODEL, any(HTTP));
    upsert("a-grpc", MODEL, any(GRPC));
    upsert("b-grpc", "model-b", any(GRPC));

    let fleet = objects.registry().global_generation();
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let unstaged = Members::of_fleet(fleet.members(), Vec::new).expect("uncarried fleet");
    assert!(!unstaged.is_cut());
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses()
        ),
        (0, 0)
    );

    let lent = objects.lent(&unstaged, Role::Single);
    let reach = objects.reach(&unstaged, Role::Single);
    let expected_urls: Vec<&str> = fleet.members().iter().map(|w| w.url()).collect();
    let actual_urls: Vec<&str> = lent.workers.iter().map(|w| w.url()).collect();
    assert_eq!(actual_urls, expected_urls);
    assert_eq!(actual_urls.len(), 3);
    assert_eq!(Members::take_staged_reach_misses(), 1);
    let mut buffers = GatewayPlaces::default();
    assert_eq!(
        Answer::from(buffers.taken(reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    assert_eq!(
        ListReach::take_wire_index_builds(),
        0,
        "unfiltered fallback cut must build zero wire indexes"
    );
    assert_eq!(reach.published_wire_slice(None, HTTP), None);
    assert_eq!(reach.published_wire_slice(None, GRPC), None);
    let expected_http: Vec<u32> = (0_u32..)
        .zip(lent.workers.iter())
        .filter(|(_, w)| w.url().contains("a-http"))
        .map(|(p, _)| p)
        .collect();
    let expected_grpc: Vec<u32> = (0_u32..)
        .zip(lent.workers.iter())
        .filter(|(_, w)| w.url().contains("grpc"))
        .map(|(p, _)| p)
        .collect();
    let Taken::Held(held_http) = buffers.taken(reach, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected narrowed HTTP slice");
    };
    assert_eq!(ListReach::take_wire_index_builds(), 1);
    let http_slice = reach
        .published_wire_slice(None, HTTP)
        .expect("wire-filtered fallback builds HTTP wire slice on demand");
    let grpc_slice = reach
        .published_wire_slice(None, GRPC)
        .expect("wire-filtered fallback builds gRPC wire slice on demand");
    assert_eq!(http_slice, expected_http.as_slice());
    assert_eq!(grpc_slice, expected_grpc.as_slice());
    assert!(ptr::eq(
        held_http.places.expect("narrowed HTTP").as_ptr(),
        http_slice.as_ptr()
    ));
    let Taken::Held(held_grpc) = buffers.taken(reach, stating(ASKER, GRPC), std::iter::empty())
    else {
        panic!("expected narrowed gRPC slice");
    };
    assert!(ptr::eq(
        held_grpc.places.expect("narrowed gRPC").as_ptr(),
        grpc_slice.as_ptr()
    ));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            reach.takes_calls()
        ),
        (0, 0, 0)
    );
}

#[test]
fn warm_rings_builds_no_wire_index_on_staged_fleet() {
    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let upsert = |name: &str, model: &str, reach: Reach| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write");
    };
    upsert("a-http", MODEL, any(HTTP));
    upsert("a-grpc", MODEL, any(GRPC));
    upsert("b-grpc", "model-b", any(GRPC));

    let fleet = objects.registry().global_generation();
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let fleet_reach = objects.reach(&fleet, Role::Single);
    let mut buffers = GatewayPlaces::default();
    assert_eq!(
        Answer::from(buffers.taken(fleet_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    let staged_http = fleet_reach
        .published_wire_slice(None, HTTP)
        .expect("HTTP wire slice staged at publication");
    let staged_grpc = fleet_reach
        .published_wire_slice(None, GRPC)
        .expect("gRPC wire slice staged at publication");
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses()
        ),
        (0, 0)
    );

    // Repeat warm_rings (mirroring Generations::stating's reload hook) builds zero wire indexes.
    objects.warm_rings();
    objects.warm_rings();

    let Taken::Held(h_http) = buffers.taken(fleet_reach, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected narrowed HTTP slice");
    };
    assert!(ptr::eq(
        h_http.places.expect("narrowed HTTP").as_ptr(),
        staged_http.as_ptr()
    ));
    let Taken::Held(h_grpc) = buffers.taken(fleet_reach, stating(ASKER, GRPC), std::iter::empty())
    else {
        panic!("expected narrowed gRPC slice");
    };
    assert!(ptr::eq(
        h_grpc.places.expect("narrowed gRPC").as_ptr(),
        staged_grpc.as_ptr()
    ));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            fleet_reach.takes_calls()
        ),
        (0, 0, 0)
    );

    upsert("local-http", MODEL, local(ASKER, HTTP));
    upsert("local-grpc", "model-b", local(ASKER, GRPC));
    let local_fleet = objects.registry().global_generation();
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let local_reach = objects.reach(&local_fleet, Role::Single);
    assert_eq!(
        Answer::from(buffers.taken(local_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses()
        ),
        (0, 0)
    );

    objects.warm_rings();
    objects.warm_rings();

    assert!(local_reach.published_wire_slice(None, HTTP).is_some());
    assert!(local_reach.published_wire_slice(None, GRPC).is_some());
    assert!(local_reach
        .published_wire_slice(Some(ASKER), HTTP)
        .is_some());
    assert!(local_reach
        .published_wire_slice(Some(ASKER), GRPC)
        .is_some());
    assert!(matches!(
        buffers.taken(local_reach, stating(ASKER, HTTP), std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            local_reach.takes_calls()
        ),
        (0, 0, 0)
    );
}

#[test]
fn paused_relabel_and_replace_publication_builds_zero_wire_indexes() {
    use std::{collections::BTreeMap, thread};

    use crate::store::{MembershipChange, WorkerPatch};

    let store = MemoryStore::new();
    let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let upsert = |name: &str, model: &str, reach: Reach, incarnation: u64| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write")
    };
    upsert("a-http", MODEL, any(HTTP), 1);
    upsert("b-http", "model-b", any(HTTP), 1);
    upsert("a-grpc", MODEL, any(GRPC), 1);
    upsert("b-grpc", "model-b", any(GRPC), 1);
    upsert("local-http", MODEL, local(ASKER, HTTP), 1);
    upsert("local-grpc", "model-b", local(ASKER, GRPC), 1);

    let target_url = "http://a-http:8000";
    let row = objects.read_row_under(target_url).expect("target row");
    let object_id = objects.object(row.id).expect("target object id");
    let old_rev = row.revision;
    let before_relabel = objects.registry().global_generation();
    assert!(!before_relabel.is_cut(), "uncarried fleet starts uncut");
    let expected_total = before_relabel.members().len();
    let mut buffers = GatewayPlaces::default();

    let assert_paused_zero_builds =
        |paused_fleet: &Arc<Members>, buffers: &mut GatewayPlaces, label: &str| {
            let unstated_before = objects.unstated();
            let _ = ListReach::take_wire_index_builds();
            let _ = Members::take_staged_reach_misses();
            let first_gen = objects
                .ready_generation(Arc::clone(paused_fleet), || {
                    Some(objects.registry().global_generation())
                })
                .expect("paused fleet generation for unfiltered ask");
            assert!(Arc::ptr_eq(&first_gen, paused_fleet));
            let first_lent = objects.lent(&first_gen, Role::Single);
            let first_reach = objects.reach(&first_gen, Role::Single);
            assert_eq!(
                Answer::from(buffers.taken(first_reach, plain(ASKER), std::iter::empty())),
                held(None, &[], &[])
            );
            let unfiltered_builds = ListReach::take_wire_index_builds();

            let second_gen = objects
                .ready_generation(Arc::clone(paused_fleet), || {
                    Some(objects.registry().global_generation())
                })
                .expect("paused fleet generation for HTTP ask");
            assert!(Arc::ptr_eq(&second_gen, paused_fleet));
            let second_lent = objects.lent(&second_gen, Role::Single);
            let second_reach = objects.reach(&second_gen, Role::Single);
            let expected_http: Vec<u32> = (0_u32..)
                .zip(second_lent.workers.iter())
                .filter(|(_, w)| w.url().contains("-http"))
                .map(|(p, _)| p)
                .collect();
            assert_eq!(
                Answer::from(buffers.taken(second_reach, stating(ASKER, HTTP), std::iter::empty())),
                held(Some(&expected_http), &[], &[])
            );
            let filtered_builds = ListReach::take_wire_index_builds();
            assert_eq!(
                (
                    unfiltered_builds,
                    filtered_builds,
                    Members::take_staged_reach_misses(),
                    objects.unstated() - unstated_before,
                    first_lent.workers.len(),
                    second_reach.takes_calls(),
                ),
                (0, 0, 0, 0, expected_total, 0),
                "{label}: paused publication must keep staged reach and build zero wire indexes"
            );
            assert!(first_lent.workers.iter().any(|w| w.url() == target_url));
        };

    // Pause relabel publication between held.replace and registry.register_or_replace.
    thread::scope(|scope| {
        let staged_guard = objects.lock_staged_for_test();
        let writer = scope.spawn(|| {
            let patch = WorkerPatch {
                labels: Some(BTreeMap::from([("tier".to_owned(), "canary".to_owned())])),
                ..WorkerPatch::default()
            };
            objects.patch(&store, row.id, patch, old_rev)
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while !objects
            .standing(&object_id)
            .is_some_and(|standing| standing.revision > old_rev)
        {
            assert!(
                Instant::now() < deadline,
                "relabel writer did not replace held row in time"
            );
            thread::yield_now();
        }
        assert!(
            Arc::ptr_eq(&objects.registry().global_generation(), &before_relabel),
            "registry publication must still be paused on staged lock"
        );

        assert_paused_zero_builds(&before_relabel, &mut buffers, "relabel");

        drop(staged_guard);
        assert_eq!(
            writer.join().expect("relabel writer"),
            Some(MembershipChange::Relabelled { id: row.id })
        );
    });

    let after_relabel = objects.registry().global_generation();
    assert!(!Arc::ptr_eq(&after_relabel, &before_relabel));
    assert!(
        !after_relabel.is_cut(),
        "newly published relabeled fleet starts uncut"
    );

    // Pause incarnation replacement between held.leave and registry.register_or_replace.
    let new_id = thread::scope(|scope| {
        let staged_guard = objects.lock_staged_for_test();
        let writer = scope.spawn(|| upsert("a-http", MODEL, any(HTTP), 2));
        let deadline = Instant::now() + Duration::from_secs(5);
        while objects.standing(&object_id).is_some() {
            assert!(
                Instant::now() < deadline,
                "replace writer did not drop outgoing held row in time"
            );
            thread::yield_now();
        }
        assert!(
            Arc::ptr_eq(&objects.registry().global_generation(), &after_relabel),
            "registry publication must still be paused on staged lock"
        );

        assert_paused_zero_builds(&after_relabel, &mut buffers, "replace");

        drop(staged_guard);
        match writer.join().expect("replace writer") {
            MembershipChange::Replaced { old, new } => {
                assert_eq!(old, row.id);
                assert_ne!(new, row.id);
                new
            }
            other => panic!("expected incarnation replacement, got {other:?}"),
        }
    });

    let after_replace = objects.registry().global_generation();
    assert!(!Arc::ptr_eq(&after_replace, &after_relabel));
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let final_gen = objects
        .ready_generation(Arc::clone(&after_replace), || {
            Some(objects.registry().global_generation())
        })
        .expect("published fleet generation");
    let final_lent = objects.lent(&final_gen, Role::Single);
    let final_reach = objects.reach(&final_gen, Role::Single);
    assert_eq!(
        Answer::from(buffers.taken(final_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    let final_facts = final_lent.facts.expect("final generation facts");
    let Taken::Held(http_held) =
        buffers.taken(final_reach, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected held HTTP projection after replacement");
    };
    let http_ids: Vec<WorkerId> = http_held
        .places
        .expect("narrowed HTTP places")
        .iter()
        .filter_map(|&place| final_facts[place as usize].id)
        .collect();
    assert!(
        http_ids.contains(&new_id),
        "final HTTP projection must include replacement worker {new_id:?}: {http_ids:?}"
    );
    assert!(
        !http_ids.contains(&row.id),
        "final HTTP projection must exclude old incarnation {:?}: {http_ids:?}",
        row.id
    );
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            final_reach.takes_calls()
        ),
        (0, 0, 0)
    );
}

#[test]
fn mixed_restore_preserves_outgoing_facts_and_leaves_intermediate_fleet_lazy() {
    use std::{
        collections::BTreeMap,
        sync::atomic::{AtomicBool, Ordering},
    };

    use smg_worker::test_support::ready_worker;

    use crate::store::{MembershipChange, WorkerPatch};

    let upsert = |store: &MemoryStore,
                  objects: &Objects<Members>,
                  name: &str,
                  model: &str,
                  reach: Reach,
                  incarnation: u64| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(store, facts, Registrant::Control)
            .expect("the store takes the write")
    };
    let seed = |store: &MemoryStore, objects: &Objects<Members>| {
        upsert(store, objects, "a-http", MODEL, any(HTTP), 1);
        upsert(store, objects, "b-http", "model-b", any(HTTP), 1);
        upsert(store, objects, "c-http", "model-c", any(HTTP), 1);
        upsert(store, objects, "a-grpc", MODEL, any(GRPC), 1);
        upsert(store, objects, "local-http", MODEL, local(ASKER, HTTP), 1);
        upsert(
            store,
            objects,
            "local-grpc",
            "model-b",
            local(ASKER, GRPC),
            1,
        );
    };

    let leader_store = MemoryStore::new();
    let leader: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    seed(&leader_store, &leader);

    let standby_store = MemoryStore::new();
    let standby: Arc<Objects<Members>> = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    assert!(standby.restore_from(&standby_store, leader.checkpoint(&leader_store)));

    let patch_label = |url: &str| {
        let row = leader.read_row_under(url).expect("leader row");
        let patch = WorkerPatch {
            labels: Some(BTreeMap::from([("tier".to_owned(), "canary".to_owned())])),
            ..WorkerPatch::default()
        };
        assert_eq!(
            leader.patch(&leader_store, row.id, patch, row.revision),
            Some(MembershipChange::Relabelled { id: row.id })
        );
    };
    patch_label("http://a-http:8000");
    let (old_b_id, new_b_id) =
        match upsert(&leader_store, &leader, "b-http", "model-b", any(HTTP), 2) {
            MembershipChange::Replaced { old, new } => (old, new),
            other => panic!("expected replacement for b-http, got {other:?}"),
        };
    assert_ne!(old_b_id, new_b_id);
    patch_label("http://c-http:8000");
    let mixed_cut = leader.checkpoint(&leader_store);

    // 1. Paused mid-restore after A's relabel is staged and B's OldLife::Ends drops B from held.
    let before_restore = standby.registry().global_generation();
    assert!(!before_restore.is_cut());
    let expected_total = before_restore.members().len();
    let old_b_obj_id = standby.object(old_b_id).expect("standby b-http object id");
    let old_b_worker = standby
        .registry()
        .get(&old_b_obj_id)
        .expect("standby b-http worker");
    let hook_ran = Arc::new(AtomicBool::new(false));
    let standby_in_hook = Arc::clone(&standby);
    let before_in_hook = Arc::clone(&before_restore);
    let hook_ran_in_hook = Arc::clone(&hook_ran);
    let hook = Objects::<Members>::on_after_end_for_test(move |ended_id| {
        if ended_id != old_b_id {
            return;
        }
        hook_ran_in_hook.store(true, Ordering::SeqCst);
        let mid_fleet = standby_in_hook.registry().global_generation();
        assert!(
            Arc::ptr_eq(&mid_fleet, &before_in_hook),
            "atomic reconciliation keeps the original fleet published until batch flush"
        );
        assert!(
            standby_in_hook.standing(&old_b_obj_id).is_none(),
            "B's old incarnation must already be dropped from held"
        );
        assert!(
            mid_fleet
                .members()
                .iter()
                .any(|w| Arc::ptr_eq(w, &old_b_worker)),
            "deferred batch publication keeps B's old incarnation in the original fleet"
        );
        let unstated_before = standby_in_hook.unstated();
        let _ = ListReach::take_wire_index_builds();
        let _ = Members::take_staged_reach_misses();
        let mut buffers = GatewayPlaces::default();
        let first_gen = standby_in_hook
            .ready_generation(Arc::clone(&mid_fleet), || {
                Some(standby_in_hook.registry().global_generation())
            })
            .expect("original fleet for unfiltered ask");
        assert!(Arc::ptr_eq(&first_gen, &mid_fleet));
        let first_lent = standby_in_hook.lent(&first_gen, Role::Single);
        let first_reach = standby_in_hook.reach(&first_gen, Role::Single);
        assert_eq!(
            Answer::from(buffers.taken(first_reach, plain(ASKER), std::iter::empty())),
            held(None, &[], &[])
        );
        let unfiltered_builds = ListReach::take_wire_index_builds();

        let second_gen = standby_in_hook
            .ready_generation(Arc::clone(&mid_fleet), || {
                Some(standby_in_hook.registry().global_generation())
            })
            .expect("original fleet for HTTP ask");
        assert!(Arc::ptr_eq(&second_gen, &mid_fleet));
        let second_lent = standby_in_hook.lent(&second_gen, Role::Single);
        let second_reach = standby_in_hook.reach(&second_gen, Role::Single);
        let expected_http: Vec<u32> = (0_u32..)
            .zip(second_lent.workers.iter())
            .filter(|(_, w)| w.url().contains("-http"))
            .map(|(p, _)| p)
            .collect();
        assert_eq!(
            Answer::from(buffers.taken(second_reach, stating(ASKER, HTTP), std::iter::empty())),
            held(Some(&expected_http), &[], &[])
        );
        let filtered_builds = ListReach::take_wire_index_builds();
        assert_eq!(
            (
                unfiltered_builds,
                filtered_builds,
                Members::take_staged_reach_misses(),
                standby_in_hook.unstated() - unstated_before,
                first_lent.workers.len(),
                second_reach.takes_calls(),
            ),
            (0, 0, 0, 0, expected_total, 0),
            "mid-restore OldLife::Ends must keep staged reach and build zero wire indexes"
        );
    });
    assert!(standby.restore_from(&standby_store, mixed_cut.clone()));
    drop(hook);
    assert!(
        hook_ran.load(Ordering::SeqCst),
        "OldLife::Ends hook must run"
    );

    let final_fleet = standby.registry().global_generation();
    assert!(!final_fleet.is_cut(), "final restored fleet starts uncut");
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let final_ready = standby
        .ready_generation(Arc::clone(&final_fleet), || {
            Some(standby.registry().global_generation())
        })
        .expect("final restored fleet");
    assert!(Arc::ptr_eq(&final_ready, &final_fleet));
    let final_lent = standby.lent(&final_ready, Role::Single);
    let final_reach = standby.reach(&final_ready, Role::Single);
    let final_facts = final_lent.facts.expect("final restored facts");
    let mut buffers = GatewayPlaces::default();
    let Taken::Held(http_held) =
        buffers.taken(final_reach, stating(ASKER, HTTP), std::iter::empty())
    else {
        panic!("expected held HTTP projection after mixed restore");
    };
    let http_ids: Vec<WorkerId> = http_held
        .places
        .expect("narrowed HTTP places")
        .iter()
        .filter_map(|&place| final_facts[place as usize].id)
        .collect();
    assert!(http_ids.contains(&new_b_id));
    assert!(!http_ids.contains(&old_b_id));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            final_reach.takes_calls()
        ),
        (0, 0, 0)
    );

    // 2. Unpaused mixed restore clears outgoing facts so a stale uncut pre-restore fleet advances.
    let stale_store = MemoryStore::new();
    let stale: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    let initial_cut = {
        let s = MemoryStore::new();
        let o: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        seed(&s, &o);
        o.checkpoint(&s)
    };
    assert!(stale.restore_from(&stale_store, initial_cut.clone()));
    let stale_before = stale.registry().global_generation();
    assert!(!stale_before.is_cut());
    assert!(stale.restore_from(&stale_store, mixed_cut.clone()));
    let stale_final = stale.registry().global_generation();
    assert!(!stale_final.is_cut());
    let advanced = stale
        .ready_generation(Arc::clone(&stale_before), || {
            Some(stale.registry().global_generation())
        })
        .expect("stale pre-restore fleet advances to final fleet");
    assert!(
        Arc::ptr_eq(&advanced, &stale_final),
        "outgoing facts must clear after restore so stale uncut fleets advance"
    );
    assert!(!stale_before.is_cut());

    // 3. Unpaused mixed restore with a stray worker does not scan initial or intermediate fleets.
    let lazy_store = MemoryStore::new();
    let lazy: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
    assert!(lazy.restore_from(&lazy_store, initial_cut));
    assert!(lazy
        .registry()
        .register(ready_worker("http://stray-restore:8000", "model-idle"))
        .is_some());
    let unstated_before = lazy.unstated();
    let _ = Objects::<Members>::take_fixed_facts_calls();
    assert!(lazy.restore_from(&lazy_store, mixed_cut));
    assert_eq!(
        (
            Objects::<Members>::take_fixed_facts_calls(),
            lazy.unstated() - unstated_before
        ),
        (0, 0),
        "unpaused mixed restore must not eagerly scan initial or intermediate fleets"
    );
}

#[test]
fn address_swap_restore_preserves_outgoing_facts_during_old_life_ends() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let store = MemoryStore::new();
    let objects: Arc<Objects<Members>> = Arc::new(Objects::new(Arc::new(WorkerRegistry::new())));
    let upsert = |name: &str, model: &str, reach: Reach| {
        let key = format!("http://{name}:8000");
        let facts = WorkerFacts {
            key: key.clone(),
            engine: key,
            incarnation: 1,
            role: Role::Single,
            models: vec![model.to_owned()],
            dp_size: 1,
            wire_modes: reach.wires,
            reachable_from: reach.from,
            ..WorkerFacts::default()
        };
        objects
            .upsert(&store, facts, Registrant::Control)
            .expect("the store takes the write")
    };
    upsert("a-http", MODEL, any(HTTP));
    upsert("b-http", "model-b", any(HTTP));
    upsert("a-grpc", MODEL, any(GRPC));
    upsert("local-http", MODEL, local(ASKER, HTTP));
    upsert("local-grpc", "model-b", local(ASKER, GRPC));

    let mut cut = objects.checkpoint(&store);
    let idx_a = cut
        .rows
        .iter()
        .position(|r| r.facts.key == "http://a-http:8000")
        .expect("a-http row");
    let idx_b = cut
        .rows
        .iter()
        .position(|r| r.facts.key == "http://b-http:8000")
        .expect("b-http row");
    let row_b_id = cut.rows[idx_b].id;
    let row_b_obj_id = objects.object(row_b_id).expect("b-http object id");
    let (facts_a, facts_b) = (cut.rows[idx_a].facts.clone(), cut.rows[idx_b].facts.clone());
    cut.rows[idx_a].facts = facts_b;
    cut.rows[idx_b].facts = facts_a;

    let before_swap = objects.registry().global_generation();
    assert!(!before_swap.is_cut());
    let expected_total = before_swap.members().len();
    let hook_ran = Arc::new(AtomicBool::new(false));
    let objects_in_hook = Arc::clone(&objects);
    let before_in_hook = Arc::clone(&before_swap);
    let hook_ran_in_hook = Arc::clone(&hook_ran);
    let hook = Objects::<Members>::on_after_end_for_test(move |ended_id| {
        if ended_id != row_b_id {
            return;
        }
        hook_ran_in_hook.store(true, Ordering::SeqCst);
        let current = objects_in_hook.registry().global_generation();
        assert!(
            Arc::ptr_eq(&current, &before_in_hook),
            "address swap with deferred batch removal keeps initial fleet published"
        );
        assert!(
            objects_in_hook.standing(&row_b_obj_id).is_none(),
            "displaced row must already be dropped from held"
        );
        let unstated_before = objects_in_hook.unstated();
        let _ = ListReach::take_wire_index_builds();
        let _ = Members::take_staged_reach_misses();
        let mut buffers = GatewayPlaces::default();
        let first_gen = objects_in_hook
            .ready_generation(Arc::clone(&before_in_hook), || {
                Some(objects_in_hook.registry().global_generation())
            })
            .expect("swapping fleet for unfiltered ask");
        assert!(Arc::ptr_eq(&first_gen, &before_in_hook));
        let first_lent = objects_in_hook.lent(&first_gen, Role::Single);
        let first_reach = objects_in_hook.reach(&first_gen, Role::Single);
        assert_eq!(
            Answer::from(buffers.taken(first_reach, plain(ASKER), std::iter::empty())),
            held(None, &[], &[])
        );
        let unfiltered_builds = ListReach::take_wire_index_builds();

        let second_gen = objects_in_hook
            .ready_generation(Arc::clone(&before_in_hook), || {
                Some(objects_in_hook.registry().global_generation())
            })
            .expect("swapping fleet for HTTP ask");
        assert!(Arc::ptr_eq(&second_gen, &before_in_hook));
        let second_lent = objects_in_hook.lent(&second_gen, Role::Single);
        let second_reach = objects_in_hook.reach(&second_gen, Role::Single);
        let expected_http: Vec<u32> = (0_u32..)
            .zip(second_lent.workers.iter())
            .filter(|(_, w)| w.url().contains("-http"))
            .map(|(p, _)| p)
            .collect();
        assert_eq!(
            Answer::from(buffers.taken(second_reach, stating(ASKER, HTTP), std::iter::empty())),
            held(Some(&expected_http), &[], &[])
        );
        let filtered_builds = ListReach::take_wire_index_builds();
        assert_eq!(
            (
                unfiltered_builds,
                filtered_builds,
                Members::take_staged_reach_misses(),
                objects_in_hook.unstated() - unstated_before,
                first_lent.workers.len(),
                second_reach.takes_calls(),
            ),
            (0, 0, 0, 0, expected_total, 0),
            "address swap OldLife::Ends must keep staged reach and build zero wire indexes"
        );
    });
    assert!(objects.restore_from(&store, cut));
    drop(hook);
    assert!(
        hook_ran.load(Ordering::SeqCst),
        "address-swap OldLife::Ends hook must run"
    );

    let after_swap = objects.registry().global_generation();
    assert!(!Arc::ptr_eq(&after_swap, &before_swap));
    let _ = ListReach::take_wire_index_builds();
    let _ = Members::take_staged_reach_misses();
    let final_gen = objects
        .ready_generation(Arc::clone(&after_swap), || {
            Some(objects.registry().global_generation())
        })
        .expect("swapped fleet generation");
    let final_reach = objects.reach(&final_gen, Role::Single);
    let mut buffers = GatewayPlaces::default();
    assert_eq!(
        Answer::from(buffers.taken(final_reach, plain(ASKER), std::iter::empty())),
        held(None, &[], &[])
    );
    assert!(matches!(
        buffers.taken(final_reach, stating(ASKER, HTTP), std::iter::empty()),
        Taken::Held(_)
    ));
    assert_eq!(
        (
            ListReach::take_wire_index_builds(),
            Members::take_staged_reach_misses(),
            final_reach.takes_calls()
        ),
        (0, 0, 0)
    );
}
