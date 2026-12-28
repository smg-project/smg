//! Requests placed over a list from before the registry removed one of its workers.

use smg_worker::{
    identity::{basic::ConnectionMode, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    registry::{RoutingPool, RoutingSnapshot, WorkerRegistry},
    runtime::StallReason,
    test_support::no_health_check,
    worker::WorkerType,
};

use super::{
    followed_pin::held,
    ring_owner::{named, unfiltered, KEYS},
    *,
};
use crate::{
    engine::{EncoderFacts, LiftedVeto},
    store::EncodeHandoff,
};

const TOLD: [bool; 2] = [false, true];

const LENDS: [bool; 2] = [false, true];

const SINGLE: [(RoutingPool, WorkerType); 1] = [(RoutingPool::HttpRegular, WorkerType::Regular)];

const THREE: [(RoutingPool, WorkerType); 3] = [
    (RoutingPool::GrpcPrefill, WorkerType::Prefill),
    (RoutingPool::GrpcDecode, WorkerType::Decode),
    (RoutingPool::GrpcEncode, WorkerType::Encode),
];

/// The lists of one generation, kept while the registry goes on to later ones.
struct Older<const POOLS: usize> {
    registry: WorkerRegistry<RoutingSnapshot>,
    workers: [Arc<[Arc<dyn Worker>]>; POOLS],
    lists: [PublishedList; POOLS],
}

impl<const POOLS: usize> Older<POOLS> {
    fn of(pools: [(RoutingPool, WorkerType); POOLS], counts: [usize; POOLS]) -> Self {
        let registry = WorkerRegistry::<RoutingSnapshot>::new();
        for ((_, kind), count) in pools.iter().zip(counts) {
            let (scheme, wire) = if *kind == WorkerType::Regular {
                ("http", ConnectionMode::Http)
            } else {
                ("grpc", ConnectionMode::Grpc)
            };
            for at in 0..count {
                let worker = <BasicWorkerBuilder>::new(format!("{scheme}://{kind:?}-{at}:8000"))
                    .worker_type(*kind)
                    .connection_mode(wire)
                    .model(ModelCard::new(MODEL))
                    .health_config(no_health_check())
                    .build();
                worker.set_status(WorkerStatus::Ready);
                registry.register(Arc::new(worker)).expect("a free address");
            }
        }
        let generation = registry.generation(MODEL);
        let workers = pools.map(|(pool, _)| Arc::clone(generation.pool(pool)));
        assert_eq!(workers.each_ref().map(|list| list.len()), counts);
        let lists = pools.map(|(pool, _)| {
            let summary = generation.pool_summary(pool).cloned();
            PublishedList::with_summary(Arc::clone(generation.pool(pool)), summary)
        });
        Self {
            registry,
            workers,
            lists,
        }
    }

    fn ring(&self) -> Lent {
        let every = self.workers.iter().flat_map(|list| list.iter());
        Lent(every.map(|worker| worker.url().to_owned()).collect())
    }

    /// A host tells its engine of the removal after it, so a request can meet either state.
    fn remove(&self, engine: &InProcess, worker: &Arc<dyn Worker>, told: bool) {
        let id = self.registry.get_id_by_url(worker.url());
        let removed = self.registry.remove(&id.expect("a registered worker"));
        assert!(removed.is_some_and(|removed| Arc::ptr_eq(&removed, worker)));
        if told {
            engine.forget(worker.url());
        }
    }

    fn others(&self, pool: usize, gone: &Arc<dyn Worker>) -> Vec<Arc<dyn Worker>> {
        let stays = |worker: &&Arc<dyn Worker>| !Arc::ptr_eq(worker, gone);
        self.workers[pool].iter().filter(stays).cloned().collect()
    }
}

fn single<'a>(
    older: &'a Older<1>,
    headers: &'a dyn HeaderRead,
    ring: Option<&'a dyn LentRing>,
) -> PlaceRequest<'a> {
    PlaceRequest {
        headers,
        ring,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(older.lists[0].lent()))
    }
}

fn placed(engine: &'static InProcess, request: &PlaceRequest<'_>) -> Arc<dyn Worker> {
    Arc::clone(&engine.place(request).expect("a placement").worker)
}

fn no_ready_worker(engine: &'static InProcess, request: &PlaceRequest<'_>) -> bool {
    matches!(
        engine.place(request).err(),
        Some(Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by: "healthy",
            ..
        })
    )
}

#[test]
fn a_key_owned_by_a_removed_worker_names_the_live_workers_alone() {
    for (count, lends, told) in [2, 3]
        .into_iter()
        .flat_map(|count| LENDS.map(|lends| (count, lends)))
        .flat_map(|(count, lends)| TOLD.map(|told| (count, lends, told)))
    {
        for key in KEYS {
            let case = format!("{key}, {count} workers, lends={lends}, told={told}");
            let engine = hosted(preset("consistent_hashing"));
            let older = Older::of(SINGLE, [count]);
            let ring = older.ring();
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let ask = || single(&older, &headers, lends.then_some(&ring as &dyn LentRing));
            let targets = || {
                let mut places = named(engine, &ask(), 1);
                places.sort_unstable();
                places
            };
            let every: Vec<u32> = (0..count as u32).collect();
            let owner = placed(engine, &ask());
            assert_eq!(targets(), every, "{case}: ahead of the removal");

            older.remove(engine, &owner, told);
            let live: Vec<u32> = every
                .into_iter()
                .filter(|&at| !Arc::ptr_eq(&older.workers[0][at as usize], &owner))
                .collect();
            assert!(!Arc::ptr_eq(&placed(engine, &ask()), &owner), "{case}");
            assert_eq!(targets(), live, "{case}: no alternate either");
        }
    }
}

#[test]
fn a_keyless_request_is_not_sent_to_a_removed_worker() {
    for told in TOLD {
        let engine = hosted(preset("consistent_hashing"));
        let older = Older::of(SINGLE, [2]);
        let ring = older.ring();
        let ask = || single(&older, &(), Some(&ring));
        let gone = Arc::clone(&older.workers[0][0]);
        let reached = |_| Arc::ptr_eq(&placed(engine, &ask()), &gone);
        assert!((0..64).any(reached), "told={told}: ahead of the removal");

        older.remove(engine, &gone, told);
        assert!(!(0..64).any(reached), "told={told}");
    }
}

#[test]
fn a_session_pinned_to_a_removed_worker_moves_to_the_live_one() {
    for (name, told) in ["consistent_hashing", "manual"]
        .into_iter()
        .flat_map(|name| TOLD.map(|told| (name, told)))
    {
        let mut manual = PolicySpec::preset("manual").expect("a built-in preset");
        let mut document = PolicySpec::preset(name).expect("a built-in preset");
        document.set_rule(0, manual.rule_mut(0).cloned());
        document.generation = 1;
        let engine = hosted(engine_of(&document));
        let older = Older::of(SINGLE, [2]);
        let ring = older.ring();
        let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
        let ask = || single(&older, &headers, Some(&ring));

        let mut first = engine.place(&ask()).expect("a placement");
        first.sent(Side::Single);
        let home = Arc::clone(&first.worker);
        drop(first);
        assert!(held(engine).is_some(), "{name}: the key is pinned");
        assert!(Arc::ptr_eq(&placed(engine, &ask()), &home), "{name}");

        older.remove(engine, &home, told);
        let live = &older.others(0, &home)[0];
        let next = placed(engine, &ask());
        assert!(Arc::ptr_eq(&next, live), "{name}, told={told}");
    }
}

#[test]
fn an_idle_removed_worker_does_not_keep_the_overload_lift_from_the_live_one() {
    for (lends, told) in LENDS.into_iter().flat_map(|l| TOLD.map(|told| (l, told))) {
        for key in KEYS {
            let case = format!("{key}, lends={lends}, told={told}");
            let engine = hosted(preset("consistent_hashing"));
            let older = Older::of(SINGLE, [2]);
            let ring = older.ring();
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let lifted = Cell::default();
            let ask = || PlaceRequest {
                lifted_veto_kept: Some(&lifted),
                ..single(&older, &headers, lends.then_some(&ring as &dyn LentRing))
            };
            let owner = placed(engine, &ask());
            let live = &older.others(0, &owner)[0];
            live.set_overloaded(true);
            assert!(Arc::ptr_eq(&placed(engine, &ask()), &owner), "{case}");
            assert_eq!(lifted.get(), LiftedVeto::None, "{case}: the owner stands");

            older.remove(engine, &owner, told);
            assert!(Arc::ptr_eq(&placed(engine, &ask()), live), "{case}");
            assert_eq!(lifted.get(), LiftedVeto::Overload, "{case}");
        }
    }
}

#[test]
fn a_list_of_removed_workers_alone_sheds_even_behind_a_stall_that_would_lift() {
    for (stalled, told) in [false, true]
        .into_iter()
        .flat_map(|stalled| TOLD.map(|told| (stalled, told)))
    {
        for headers in [&[(MANUAL_SESSION_HEADER, "talk-1")] as &dyn HeaderRead, &()] {
            let case = format!("stalled={stalled}, told={told}");
            let engine = hosted(preset("consistent_hashing"));
            let older = Older::of(SINGLE, [2]);
            let ring = older.ring();
            let ask = || single(&older, headers, Some(&ring));
            for worker in older.workers[0].iter().filter(|_| stalled) {
                worker.set_stall(Some(StallReason::Wedged));
            }
            let _lifted = placed(engine, &ask());

            for worker in older.workers[0].iter() {
                older.remove(engine, worker, told);
            }
            assert!(no_ready_worker(engine, &ask()), "{case}");
        }
    }
}

#[test]
fn a_profile_without_the_healthy_filter_still_sends_no_request_to_a_removed_worker() {
    for (lends, told) in LENDS.into_iter().flat_map(|l| TOLD.map(|told| (l, told))) {
        for key in KEYS {
            let case = format!("{key}, lends={lends}, told={told}");
            let engine = unfiltered();
            let older = Older::of(SINGLE, [2]);
            let ring = older.ring();
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let ask = || single(&older, &headers, lends.then_some(&ring as &dyn LentRing));
            let owner = placed(engine, &ask());
            let live = Arc::clone(&older.others(0, &owner)[0]);

            older.remove(engine, &owner, told);
            assert!(Arc::ptr_eq(&placed(engine, &ask()), &live), "{case}");
            older.remove(engine, &live, told);
            assert!(engine.place(&ask()).is_err(), "{case}: none is left");
        }
    }
}

#[derive(Debug)]
struct Full;

impl PairAdmission for Full {
    fn has_capacity(&self, _: usize) -> bool {
        false
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

fn paired(decode: DecodePick) -> &'static InProcess {
    let preset = "consistent_hashing";
    let mut document = PolicySpec::pair_presets(preset, preset).expect("the presets");
    document.plans.pd_pair.decode = decode;
    document.generation = 1;
    hosted(engine_of(&document))
}

fn pair<'a>(
    older: &'a Older<3>,
    classes: &'a PartnerClasses,
    admission: &'a dyn PairAdmission,
) -> PairLists<'a> {
    PairLists {
        decode: older.lists[1].lent(),
        admission,
        ..pair_of(&older.lists[0], classes)
    }
}

fn sides(engine: &'static InProcess, request: &PlaceRequest<'_>) -> [Arc<dyn Worker>; 2] {
    let placement = engine.place(request).expect("a placement");
    let decode = placement.decode.as_ref().expect("a pair's decode");
    [Arc::clone(&placement.worker), Arc::clone(decode)]
}

#[test]
fn a_pair_leaves_a_removed_worker_of_either_side_even_where_the_live_one_is_overloaded() {
    let cases = [false, true].into_iter().flat_map(|loaded| {
        let lent = LENDS.into_iter().flat_map(|l| TOLD.map(|told| (l, told)));
        lent.flat_map(move |(l, told)| [0, 1].map(|side| (loaded, l, told, side)))
    });
    for (loaded, lends, told, side) in cases {
        for key in KEYS {
            let case = format!("{key}, loaded={loaded}, lends={lends}, told={told}, side={side}");
            let engine = paired(DecodePick::default());
            let older = Older::of(THREE, [2, 2, 0]);
            let classes = PartnerClasses::number(2, [&[0, 1][..]; 2]);
            let ring = older.ring();
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let ask = || PlaceRequest {
                headers: &headers,
                ring: lends.then_some(&ring as &dyn LentRing),
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair(&older, &classes, &Open)))
            };
            let before = sides(engine, &ask());
            let live = &older.others(side, &before[side])[0];
            live.set_overloaded(loaded);
            let again = sides(engine, &ask());
            assert!(
                Arc::ptr_eq(&again[side], &before[side]),
                "{case}: its owner"
            );

            older.remove(engine, &before[side], told);
            let after = sides(engine, &ask());
            assert!(Arc::ptr_eq(&after[side], live), "{case}");
            assert!(Arc::ptr_eq(&after[1 - side], &before[1 - side]), "{case}");
        }
    }
}

#[test]
fn a_pair_does_not_wait_for_the_capacity_of_a_removed_prefill() {
    for told in TOLD {
        let engine = paired(DecodePick::default());
        let older = Older::of(THREE, [1, 1, 0]);
        let classes = PartnerClasses::number(1, [&[0][..]]);
        let headers = [(MANUAL_SESSION_HEADER, "talk-1")];
        let ask = || PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair(&older, &classes, &Full)))
        };
        let full = engine.place(&ask()).err();
        assert_eq!(full, Some(Unplaced::PrefillsFull), "ahead of the removal");

        older.remove(engine, &older.workers[0][0], told);
        assert!(no_ready_worker(engine, &ask()), "told={told}");
    }
}

#[test]
fn a_removed_first_partner_does_not_hide_the_live_decode() {
    for told in TOLD {
        let engine = paired(DecodePick::default());
        let older = Older::of(THREE, [1, 2, 0]);
        let classes = PartnerClasses::number_first(2, [(&[0, 1][..], &[0][..])]);
        for key in KEYS {
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let request = PlaceRequest {
                headers: &headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair(&older, &classes, &Open)))
            };
            let [_, decode] = sides(engine, &request);
            assert!(Arc::ptr_eq(&decode, &older.workers[1][0]), "{key}: first");
        }
        older.remove(engine, &older.workers[1][0], told);
        for key in KEYS {
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let request = PlaceRequest {
                headers: &headers,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair(&older, &classes, &Open)))
            };
            let [_, decode] = sides(engine, &request);
            assert!(Arc::ptr_eq(&decode, &older.workers[1][1]), "{key}, {told}");
        }
    }
}

#[test]
fn a_decode_removed_behind_its_prefills_send_is_not_chosen_again() {
    for told in TOLD {
        for key in KEYS {
            let engine = paired(DecodePick::AfterPrefill);
            let older = Older::of(THREE, [1, 2, 0]);
            let classes = PartnerClasses::number(2, [&[0, 1][..]]);
            let headers = [(MANUAL_SESSION_HEADER, key)];
            let request = PlaceRequest {
                headers: &headers,
                decode_again: true,
                ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair(&older, &classes, &Open)))
            };
            let mut placement = engine.place(&request).expect("a placement");
            placement.sent(Side::Prefill);
            assert!(placement.decode_chosen(), "{key}: to be asked again");
            let gone = Arc::clone(placement.decode.as_ref().expect("a decode"));
            older.remove(engine, &gone, told);

            assert_eq!(placement.decode_again(&request), Ok(()), "{key}, {told}");
            let decode = placement.decode.as_ref().expect("a decode");
            let live = &older.others(1, &gone)[0];
            assert!(Arc::ptr_eq(decode, live), "{key}, told={told}");
        }
    }
}

#[test]
fn an_item_leaves_a_removed_encoder_even_where_the_live_one_is_overloaded() {
    let facts = [EncoderFacts {
        class: 1,
        handoff: EncodeHandoff::Rendezvous,
        references: false,
    }; 2];
    let cases = [false, true].into_iter().flat_map(|loaded| {
        let lent = LENDS.into_iter().flat_map(|l| TOLD.map(|told| (l, told)));
        lent.map(move |(l, told)| (loaded, l, told))
    });
    for (loaded, lends, told) in cases {
        for key in KEYS {
            let case = format!("{key}, loaded={loaded}, lends={lends}, told={told}");
            let preset = "consistent_hashing";
            let mut document = PolicySpec::epd_presets(preset, preset, preset).expect("presets");
            document.generation = 1;
            let engine = hosted(engine_of(&document));
            let older = Older::of(THREE, [1, 1, 2]);
            let classes = PartnerClasses::number(1, [&[0][..]]);
            let ring = older.ring();
            let keys = [Identity::plain(key)];
            let ask = || PlaceRequest {
                encode: Some(EncodeItems {
                    keys: &keys,
                    ..EncodeItems::default()
                }),
                ring: lends.then_some(&ring as &dyn LentRing),
                ..PlaceRequest::of(
                    MODEL,
                    WorkerLists::Encode(EncodeLists {
                        encoders: older.lists[2].lent(),
                        facts: &facts,
                        prefill_classes: &[1],
                        ..encoded(pair(&older, &classes, &Open))
                    }),
                )
            };
            let encoder = || {
                let placement = engine.place(&ask()).expect("a placement");
                Arc::clone(placement.encoders.workers().first().expect("an encoder"))
            };
            let owner = encoder();
            let live = &older.others(2, &owner)[0];
            live.set_overloaded(loaded);
            assert!(Arc::ptr_eq(&encoder(), &owner), "{case}: its owner");

            older.remove(engine, &owner, told);
            assert!(Arc::ptr_eq(&encoder(), live), "{case}");
        }
    }
}

fn encoded(pair: PairLists<'_>) -> EncodeLists<'_> {
    let WorkerLists::Encode(lists) = three_of(pair) else {
        panic!("the three lists of an encode request");
    };
    lists
}
