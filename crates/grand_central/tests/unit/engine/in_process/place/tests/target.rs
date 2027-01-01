use super::*;
use crate::{
    document::spec::TenantSpec,
    engine::in_process::place::target::{
        any_taking, opened, reached, reached_pair, taking, taking_and_available, MaskCursor,
        PairPlaces, Reached, ReachedPair, SidePlaces,
    },
    policies::consistent_hashing::{self, target_source},
};

pub(super) const TARGET: &str = "x-smg-target-worker";

pub(super) const MISSED: Unplaced = Unplaced::Shed {
    reason: ShedReason::NoEndpoints,
    emptied_by: "target-worker",
    retry_after_secs: 1,
    side: None,
};

pub(super) const fn missed_on(side: PairSide) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "target-worker",
        retry_after_secs: 1,
        side: Some(side),
    }
}

pub(super) fn names_target(document: &mut PolicySpec) {
    let keyed = || RoutingKeySpec {
        sources: vec![KeySourceSpec {
            header: Some(MANUAL_SESSION_HEADER.to_owned()),
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    };
    let block = document.view.routing_key.get_or_insert_with(keyed);
    block.sources.push(target_source());
}

fn naming(name: &str) -> &'static InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    names_target(&mut document);
    hosted(engine_of(&document))
}

#[test]
fn a_ring_canary_by_a_share_holds_its_bindings_requests_to_their_numbers() {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.generation = 1;
    names_target(&mut document);
    let ring = consistent_hashing::profile();
    document.profiles.insert("ring".to_owned(), ring);
    let canary = r#"{"profile":"ring","percent":50}"#;
    document.bindings[0].canary = serde_json::from_str(canary).expect("a canary");
    let engine = hosted(engine_of(&document));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = |number: &str| {
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&request);
        placed.map(|placed| {
            list.iter()
                .position(|worker| Arc::ptr_eq(worker, &placed.worker))
        })
    };
    for at in [2, 0, 3, 2, 1, 1, 0, 3] {
        assert_eq!(placed(&at.to_string()), Ok(Some(at)), "{at}");
    }
    assert_eq!(placed("4"), Err(MISSED));
}

#[test]
fn a_ring_canary_holds_the_requests_it_takes_to_their_numbers() {
    const BY_HEADER: &str = "x-canary";
    let catalog = StageRegistry::builtin().stating_tenants();
    for by in [r#""tenants":["acme"]"#, r#""header":{"name":"x-canary"}"#] {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        document.generation = 1;
        names_target(&mut document);
        document.view.headers.push(BY_HEADER.to_owned());
        document
            .tenants
            .insert("acme".to_owned(), TenantSpec::default());
        let ring = consistent_hashing::profile();
        document.profiles.insert("ring".to_owned(), ring);
        let canary = format!(r#"{{"profile":"ring",{by}}}"#);
        document.bindings[0].canary = serde_json::from_str(&canary).expect("a canary");
        let spec = AppliedSpec::validate_in(&document, &catalog, &[]);
        let engine = hosted(InProcess::new(spec.expect("the document validates")));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let placed = |number: &str, taken: bool| {
            let left = [(TARGET, number)];
            let carried = [(TARGET, number), (BY_HEADER, "1")];
            let headers: &dyn HeaderRead = if taken { &carried } else { &left };
            let request = PlaceRequest {
                headers,
                tenant: Some(if taken { "acme" } else { "other" }),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let placed = engine.place(&request);
            placed.map(|placed| {
                let at = list
                    .iter()
                    .position(|worker| Arc::ptr_eq(worker, &placed.worker));
                (at, placed.profile)
            })
        };
        for at in [2, 0, 3, 2, 1, 1, 0, 3] {
            let named = Ok((Some(at), "ring"));
            assert_eq!(placed(&at.to_string(), true), named, "{by}: {at}");
        }
        assert_eq!(placed("4", true), Err(MISSED), "{by}");
        let mut turns = [0_u32; 4];
        for number in ["0", "0", "4", "0", "4", "4", "0", "0"] {
            let (at, profile) = placed(number, false).expect("a placement");
            assert_eq!(profile, "round_robin", "{by}: {number}");
            turns[at.expect("a worker of the list")] += 1;
        }
        assert_eq!(turns, [2; 4], "{by}");
        assert_eq!(engine.faults(), 0, "{by}: no fault");
    }
}

fn names_target_on_a_ring(document: &mut PolicySpec) {
    names_target(document);
    for profile in document.profiles.values_mut() {
        profile.score = vec!["consistent-hash".into()];
    }
}

pub(super) struct Counted<'a> {
    carried: &'a [(&'a str, &'a str)],
    pub(super) reads: Cell<u32>,
    pub(super) every: Cell<u32>,
}

impl<'a> Counted<'a> {
    pub(super) fn of(carried: &'a [(&'a str, &'a str)]) -> Self {
        let (reads, every) = (Cell::new(0), Cell::new(0));
        Self {
            carried,
            reads,
            every,
        }
    }
}

impl HeaderRead for Counted<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        self.every.set(self.every.get() + 1);
        if name == TARGET {
            self.reads.set(self.reads.get() + 1);
        }
        let (_, value) = self.carried.iter().find(|(held, _)| *held == name)?;
        Some(value.as_bytes())
    }
}

#[test]
fn a_request_that_names_its_worker_goes_to_that_worker() {
    let engine = hosted(preset("consistent_hashing"));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let order = [6, 1, 4, 0, 7, 2, 5, 3];
    let ring = Lent(order.iter().map(|&at| list[at].url().to_owned()).collect());
    let placed = |headers: &dyn HeaderRead, lent: Option<&dyn LentRing>| {
        let request = PlaceRequest {
            headers,
            ring: lent,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        Arc::clone(&engine.place(&request).expect("a placement").worker)
    };
    let mut owners = BTreeSet::new();
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let keyed = [(MANUAL_SESSION_HEADER, key)];
        owners.insert(worker_id(&*placed(&keyed, None)));
        let reached = order[(ring.position(key) % 8) as usize];
        let walked = placed(&keyed, Some(&ring));
        assert!(Arc::ptr_eq(&walked, &list[reached]), "{key}: the ring's");
        for place in 0..8 {
            let number = place.to_string();
            let named = [(MANUAL_SESSION_HEADER, key), (TARGET, number.as_str())];
            for lent in [None, Some(&ring as &dyn LentRing)] {
                let worker = placed(&named, lent);
                assert!(Arc::ptr_eq(&worker, &list[place]), "{key}, place {place}");
            }
        }
    }
    assert!(owners.len() > 1, "the keys have more than one owner");
    for place in 0..8 {
        let number = format!("+{place}");
        let worker = placed(&[(TARGET, number.as_str())], None);
        assert!(Arc::ptr_eq(&worker, &list[place]), "no key, place {place}");
    }
}

#[test]
fn a_header_that_is_empty_or_not_text_names_no_worker() {
    let engine = hosted(preset("consistent_hashing"));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = |headers: &dyn HeaderRead| {
        let request = PlaceRequest {
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").id()
    };
    for key in ["talk-1", "talk-2", "talk-3", "talk-4"] {
        let owner = placed(&[(MANUAL_SESSION_HEADER, key)]);
        let empty = [(MANUAL_SESSION_HEADER, key), (TARGET, "")];
        assert_eq!(placed(&empty), owner, "{key}: an empty value");
        let mut opaque = HeaderMap::new();
        let value = |bytes: &[u8]| HeaderValue::from_bytes(bytes).expect("a header's value");
        opaque.insert(MANUAL_SESSION_HEADER, value(key.as_bytes()));
        opaque.insert(TARGET, value(&[0xc3, 0xa9]));
        assert_eq!(placed(&opaque), owner, "{key}: a value that is not text");
    }
}

#[test]
fn the_number_counts_the_workers_that_are_available() {
    let engine = hosted(preset("consistent_hashing"));
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let placed = |number: &str| {
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(|placement| placement.id())
    };
    let id = |at: usize| worker_id(list[at].as_ref());
    list[1].set_status(WorkerStatus::NotReady);
    assert_eq!(placed("1"), Ok(id(2)), "the worker behind it");
    assert_eq!(placed("2"), Err(MISSED), "two workers are available");
    assert_eq!(placed("0"), Ok(id(0)));
    list[1].set_status(WorkerStatus::Ready);
    assert_eq!(placed("1"), Ok(id(1)), "ready again");

    list[0].set_overloaded(true);
    assert_eq!(placed("0"), Ok(id(1)), "over its thresholds");
    list[0].set_overloaded(false);
    trip(&list[0]);
    assert_eq!(placed("0"), Ok(id(1)), "an open breaker");
    assert_eq!(placed("1"), Ok(id(2)));
}

#[test]
fn the_count_asks_no_worker_behind_the_one_its_number_reaches() {
    let list = pool(6);
    let asked = RefCell::new(Vec::new());
    let counted = |number: Option<u32>, takes: fn(u32) -> bool| {
        asked.borrow_mut().clear();
        let answer = reached(&list, number, |place, worker| {
            let held = Arc::as_ptr(&list[place as usize]);
            assert!(ptr::addr_eq(ptr::from_ref(worker), held), "{place}");
            asked.borrow_mut().push(place);
            takes(place)
        });
        (answer, asked.borrow().clone())
    };
    let odd = |place: u32| place % 2 == 1;
    assert_eq!(counted(Some(0), odd), (Reached::Place(1), vec![0, 1]));
    assert_eq!(counted(Some(1), odd), (Reached::Place(3), vec![0, 1, 2, 3]));
    let every: Vec<u32> = (0..6).collect();
    assert_eq!(counted(Some(2), odd), (Reached::Place(5), every.clone()));
    assert_eq!(counted(Some(3), odd), (Reached::NoWorker, every.clone()));
    assert_eq!(
        counted(Some(u32::MAX), odd),
        (Reached::NoWorker, every.clone())
    );
    assert_eq!(counted(None, odd), (Reached::NoWorker, vec![0, 1]));
    let none = |_: u32| false;
    assert_eq!(
        counted(Some(0), none),
        (Reached::NoneToCount, every.clone())
    );
    assert_eq!(counted(None, none), (Reached::NoneToCount, every));
    assert_eq!(reached(&[], Some(0), |_, _| true), Reached::NoneToCount);
}

#[test]
fn the_number_counts_among_the_workers_the_routes_rule_takes() {
    let engine = hosted(preset("consistent_hashing"));
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        worker_id(worker) != id(1) && worker_id(worker) != id(2)
    };
    let placed = |number: &str| {
        asked.borrow_mut().clear();
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(|placement| placement.id())
    };
    assert_eq!(placed("1"), Ok(id(3)), "the second worker the rule takes");
    let calls: Vec<_> = [0, 1, 2, 3, 3].map(id).to_vec();
    assert_eq!(*asked.borrow(), calls, "the count, then the pick");
    assert_eq!(placed("3"), Ok(id(5)));
    assert_eq!(placed("4"), Err(MISSED), "the rule takes four workers");
    assert_eq!(asked.borrow().len(), 6, "each worker once, and no pick");
}

#[test]
fn requests_with_the_target_header_take_the_lists_turns() {
    let engine = naming("round_robin");
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let id = |at: usize| worker_id(list[at].as_ref());
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        worker_id(worker) != id(1) && worker_id(worker) != id(2)
    };
    let carried: &[&[(&str, &str)]] =
        &[&[], &[(TARGET, "1")], &[(TARGET, "6")], &[(TARGET, "one")]];
    for ruled in [false, true] {
        let places: &[usize] = if ruled {
            &[0, 3, 4, 5]
        } else {
            &[0, 1, 2, 3, 4, 5]
        };
        let mut next = None;
        for &fields in carried.iter().cycle().take(2 * list.len()) {
            asked.borrow_mut().clear();
            let headers = Counted::of(fields);
            let request = PlaceRequest {
                headers: &headers,
                admits: ruled.then_some(&admits),
                ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
            };
            let placed = engine.place(&request).expect("a turn");
            let at = places.iter().position(|&at| id(at) == placed.id());
            let at = at.expect("a worker the request can take");
            if let Some(next) = next {
                assert_eq!(at, next, "{fields:?}");
            }
            next = Some((at + 1) % places.len());
            assert_eq!(headers.reads.get(), 0, "{fields:?}");
            if ruled {
                let mut calls: Vec<_> = (0..list.len()).map(id).collect();
                calls.push(placed.id());
                assert_eq!(*asked.borrow(), calls, "{fields:?}");
            }
        }
    }
}

#[test]
fn the_number_counts_among_the_workers_that_meet_the_requests_demands() {
    let engine = hosted(preset("consistent_hashing"));
    let list = pool(6);
    // The workers at 1, 3 and 4 state the runtime 2, the others 1.
    let members = PublishedList::with_facts(Arc::clone(&list), |worker| {
        let at = list.iter().position(|held| Arc::ptr_eq(held, worker));
        let mut facts = FixedFacts::default();
        facts.demands.runtime = if matches!(at, Some(1 | 3 | 4)) { 2 } else { 1 };
        facts
    });
    let id = |at: usize| worker_id(list[at].as_ref());
    let asked = RefCell::new(Vec::new());
    let admits = |worker: &dyn Worker| {
        asked.borrow_mut().push(worker_id(worker));
        true
    };
    let placed = |number: &str, runtime: u32| {
        asked.borrow_mut().clear();
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            admits: Some(&admits),
            demands: Demands {
                runtime,
                ..Demands::default()
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(|placement| placement.id())
    };
    assert_eq!(placed("0", 2), Ok(id(1)), "the first of the runtime");
    let calls: Vec<_> = [1, 1].map(id).to_vec();
    assert_eq!(*asked.borrow(), calls, "the count, then the pick");
    assert_eq!(placed("2", 2), Ok(id(4)));
    assert_eq!(placed("3", 2), Err(MISSED), "three state the runtime");
    assert_eq!(placed("1", 1), Ok(id(2)), "the others, by theirs");
    assert_eq!(placed("1", 0), Ok(id(1)), "no demand: every worker");

    list[3].set_status(WorkerStatus::NotReady);
    assert_eq!(placed("1", 2), Ok(id(4)), "the next that is available");
    assert_eq!(placed("2", 2), Err(MISSED), "two can be sent to");
    list[3].set_status(WorkerStatus::Ready);

    let none = placed("0", 3);
    let wires = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "wires",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(none, Err(wires), "no worker states the runtime 3");
    assert_eq!(*asked.borrow(), [], "and the rule is asked of none");
}

#[test]
fn a_list_refused_at_the_count_is_answered_a_fault() {
    use crate::engine::in_process::lists::ListCell;

    let engine = hosted(preset("consistent_hashing"));
    let list = pool(3);
    let short = [FixedFacts::default(); 2];
    let placed = |headers: &dyn HeaderRead| {
        let cell = ListCell::default();
        let lent = LentList {
            workers: &list,
            cell: &cell,
            facts: Some(&short),
        };
        let request = PlaceRequest {
            headers,
            demands: Demands {
                runtime: 1,
                ..Demands::default()
            },
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        engine.place(&request).map(|placement| placement.id())
    };
    let faulted = Err(Unplaced::Refused(DecisionRefused::Faulted));
    assert_eq!(placed(&[(TARGET, "0")]), faulted, "the count's fill");
    assert_eq!(engine.faults(), 1);
    assert_eq!(placed(&()), faulted, "a decision's fill");
    assert_eq!(engine.faults(), 2);

    // Mixed-target bindings have no `every_single_target`, so `number_on` fills the list first.
    let mixed_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-tier"],
          "routing_key":{"sources":[{"header":"x-smg-routing-key"},
            {"header":"x-smg-target-worker","target":true}]}},
        "profiles":{
          "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "ring":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*","header":{"name":"x-tier","values":["gold"]}},"profile":"turns"},
          {"match":{"model":"*"},"profile":"ring"}]}"#;
    let mixed_doc: PolicySpec = serde_json::from_str(mixed_spec).expect("valid mixed spec");
    let mixed_engine = hosted(engine_of(&mixed_doc));
    let placed_mixed = |headers: &dyn HeaderRead| {
        let cell = ListCell::default();
        let lent = LentList {
            workers: &list,
            cell: &cell,
            facts: Some(&short),
        };
        let request = PlaceRequest {
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(lent))
        };
        mixed_engine.place(&request).map(|placement| placement.id())
    };
    assert_eq!(
        placed_mixed(&[("x-tier", "gold")]),
        faulted,
        "mixed gold fill"
    );
    assert_eq!(mixed_engine.faults(), 1);
    assert_eq!(placed_mixed(&[(TARGET, "0")]), faulted, "mixed target fill");
    assert_eq!(mixed_engine.faults(), 2);
}

#[test]
fn a_number_that_reaches_no_worker_is_shed_with_no_decision() {
    let (engine, heard, _) = in_order_edited(false, names_target_on_a_ring);
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let shed = |named: &str| {
        let headers = [(TARGET, named)];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).err()
    };
    for named in ["6", "4294967295", "4294967296", "-1", "1.5", "one", " 1"] {
        assert_eq!(shed(named), Some(MISSED), "{named:?}");
    }
    assert_eq!(heard.lock().as_slice(), [], "no decision");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));
}

#[test]
fn where_no_worker_can_be_sent_to_the_request_leaves_its_workers_hold() {
    let engine = hosted(preset("consistent_hashing"));
    let list = pool(4);
    for (at, worker) in list.iter().enumerate() {
        worker.set_overloaded(true);
        for _ in 0..[3, 2, 0, 1][at] {
            worker.increment_load();
        }
    }
    let members = PublishedList::new(Arc::clone(&list));
    let placed = |engine: &'static InProcess, headers: &dyn HeaderRead| {
        let request = PlaceRequest {
            headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(|placement| placement.id())
    };
    for named in ["0", "3", "9", "one"] {
        assert!(placed(engine, &[(TARGET, named)]).is_ok(), "{named:?}");
    }
    for key in ["talk-1", "talk-2", "talk-3", "talk-4", "talk-5", "talk-6"] {
        let owner = placed(engine, &[(MANUAL_SESSION_HEADER, key)]);
        assert_eq!(
            placed(engine, &[(MANUAL_SESSION_HEADER, key)]),
            owner,
            "{key}"
        );
        let named = [(MANUAL_SESSION_HEADER, key), (TARGET, "0")];
        assert!(placed(engine, &named).is_ok(), "{key}");
    }

    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shedding = hosted(engine_of(&document));
    let Err(Unplaced::Shed {
        reason, emptied_by, ..
    }) = placed(shedding, &[(TARGET, "0")])
    else {
        panic!("a shed");
    };
    assert_eq!(reason, ShedReason::Saturated);
    assert_ne!(emptied_by, "target-worker");
}

#[test]
fn a_named_worker_that_cannot_take_the_request_after_all_is_shed() {
    let (engine, heard, _) = in_order_edited(false, names_target_on_a_ring);
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let third = worker_id(list[2].as_ref());
    let headers = [(TARGET, "2")];
    let asked = Cell::new(0);
    let admits = |_: &dyn Worker| {
        asked.set(asked.get() + 1);
        asked.get() <= 3
    };
    let ruled = PlaceRequest {
        headers: &headers,
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(engine.place(&ruled).err(), Some(MISSED));
    assert_eq!(asked.get(), 4, "three of the count, and the pick");
    assert_eq!(heard.lock().as_slice(), given_up(third), "one decision");
    assert_eq!((engine.faults(), engine.unheard()), (0, 0));

    let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
    document.generation = 1;
    document.bindings[0].overload = Some(OverloadSpec {
        shed_when_all_vetoed: true,
        ..OverloadSpec::default()
    });
    let shedding = hosted(engine_of(&document));
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let overloads = |worker: &dyn Worker| {
        worker.set_overloaded(true);
        true
    };
    let racing = PlaceRequest {
        headers: &headers,
        admits: Some(&overloads),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(shedding.place(&racing).err(), Some(MISSED));

    let filtering = hosted(preset("consistent_hashing"));
    let list = pool(6);
    let members = PublishedList::new(Arc::clone(&list));
    let leaves = |worker: &dyn Worker| {
        worker.set_status(WorkerStatus::NotReady);
        true
    };
    let leaving = PlaceRequest {
        headers: &headers,
        admits: Some(&leaves),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    assert_eq!(filtering.place(&leaving).err(), Some(MISSED));
}

#[test]
fn a_retry_that_names_its_worker_is_handed_it_again() {
    let engine = hosted(preset("consistent_hashing"));
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let headers = [(MANUAL_SESSION_HEADER, "talk-1"), (TARGET, "5")];
    let tried = [worker_id(list[5].as_ref())];
    let retry = PlaceRequest {
        headers: &headers,
        attempt: 1,
        tried: &tried,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&retry).expect("a placement");
    assert!(Arc::ptr_eq(&placement.worker, &list[5]));
}

#[test]
fn the_target_header_is_read_once_a_call_and_only_where_the_document_names_it() {
    let list = pool(8);
    let members = PublishedList::new(Arc::clone(&list));
    let reads = |engine: &'static InProcess, carried: &[(&str, &str)]| {
        let headers = Counted::of(carried);
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place(&request).map(|placement| placement.id());
        (headers.reads.get(), placed)
    };
    let id = |at: usize| worker_id(list[at].as_ref());
    let naming = hosted(preset("consistent_hashing"));
    assert!(naming.spec().names_target());
    assert_eq!(reads(naming, &[(TARGET, "6")]), (1, Ok(id(6))));
    assert_eq!(reads(naming, &[(TARGET, "8")]), (1, Err(MISSED)));
    let (read, placed) = reads(naming, &[(MANUAL_SESSION_HEADER, "talk-1")]);
    assert_eq!((read, placed.is_ok()), (1, true));

    for name in ["round_robin", "manual", "prefix_hash", "cache_aware"] {
        let unnamed = hosted(preset(name));
        assert!(!unnamed.spec().names_target(), "{name}");
        let (read, placed) = reads(unnamed, &[(TARGET, "8")]);
        assert_eq!((read, placed.is_ok()), (0, true), "{name}");
    }
}

#[test]
fn prefill_only_single_honors_prefill_target_and_ignores_decode_only_target() {
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let at_of = |engine: &'static InProcess, prefill_only: bool, number: &str| {
        let headers = [(TARGET, number)];
        let request = PlaceRequest {
            headers: &headers,
            prefill_only,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).map(|placed| {
            let pos = list
                .iter()
                .position(|w| Arc::ptr_eq(w, &placed.worker))
                .expect("worker in list");
            (placed.profile, pos)
        })
    };

    // 1) pd-pair where prefill names a target (`ring`) and single does not (`turns`):
    //    `prefill_only: true` enters `target::single` -> `number`, while
    //    `prefill_only: false` stays on `single` (`turns`) and ignores the target header.
    let pf_target_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"routing_key":{"sources":[{"header":"x-smg-routing-key"},
          {"header":"x-smg-target-worker","target":true}]}},
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
          "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "ring":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"ring","decode":"turns"}},
          {"match":{"model":"*"},"profile":"turns"}]}"#;
    let pf_doc: PolicySpec = serde_json::from_str(pf_target_spec).expect("valid pd-pair spec");
    let pf_engine = hosted(engine_of(&pf_doc));
    assert!(pf_engine.spec().names_target());
    for idx in [2, 0, 3, 1, 2] {
        assert_eq!(
            at_of(pf_engine, true, &idx.to_string()),
            Ok(("ring", idx)),
            "prefill_only must place on target prefill worker {idx}"
        );
    }
    assert_eq!(at_of(pf_engine, true, "9"), Err(MISSED));
    assert_eq!(
        at_of(pf_engine, false, "9").map(|(profile, _)| profile),
        Ok("turns"),
        "regular single binding without target must ignore out-of-range target header"
    );

    // 2) pd-pair where only decode names a target (`sides == [false, true]`):
    //    `holds_under` returns `NumberHolds::No` for `prefill_only: true`,
    //    so out-of-range and in-range target headers are ignored and round-robin turns apply.
    let dc_only_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"routing_key":{"sources":[{"header":"x-smg-routing-key"},
          {"header":"x-smg-target-worker","target":true}]}},
        "plans":{"pd-pair":{"pairing":"lenient","decode":"with-prefill"}},
        "profiles":{
          "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "ring":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*"},"plan":"pd-pair","profile":{"prefill":"turns","decode":"ring"}}]}"#;
    let dc_doc: PolicySpec = serde_json::from_str(dc_only_spec).expect("valid decode-target spec");
    let dc_engine = hosted(engine_of(&dc_doc));
    assert!(dc_engine.spec().names_target());
    assert_eq!(
        at_of(dc_engine, true, "9").map(|(profile, _)| profile),
        Ok("turns"),
        "prefill_only must ignore target header when only decode side names a target"
    );
    let first = at_of(dc_engine, true, "2").expect("first turn");
    let second = at_of(dc_engine, true, "2").expect("second turn");
    assert_eq!((first.0, second.0), ("turns", "turns"));
    assert_ne!(
        first.1, second.1,
        "prefill_only must rotate rather than pinning worker 2 when only decode names a target"
    );

    // 3) epd binding where prefill names a target (`ring`) with zero encode/decode workers.
    let epd_spec = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"routing_key":{"sources":[{"header":"x-smg-routing-key"},
          {"header":"x-smg-target-worker","target":true}]}},
        "profiles":{
          "turns":{"filter":["healthy","not-overloaded","not-tried"],"pick":"round-robin"},
          "ring":{"filter":["healthy","not-overloaded","not-tried"],"score":["consistent-hash"],"pick":"best"}},
        "bindings":[
          {"match":{"model":"*"},"plan":"epd","profile":{"encode":"turns","prefill":"ring","decode":"turns"}}]}"#;
    let epd_doc: PolicySpec = serde_json::from_str(epd_spec).expect("valid epd spec");
    let epd_engine = hosted(engine_of(&epd_doc));
    assert_eq!(at_of(epd_engine, true, "1"), Ok(("ring", 1)));
    assert_eq!(at_of(epd_engine, true, "9"), Err(MISSED));
}

fn ref_taking(
    admits: Option<WorkerRule<'_>>,
    workers: &[Arc<dyn Worker>],
    (among, masked): SidePlaces<'_>,
    state: impl Fn(&dyn Worker) -> bool,
) -> Vec<u32> {
    let mut out = Vec::new();
    let mut visit = |place: u32, worker: &Arc<dyn Worker>| {
        if masked.binary_search(&place).is_err()
            && state(worker.as_ref())
            && admits.is_none_or(|rule| rule(worker.as_ref()))
        {
            out.push(place);
        }
    };
    match among {
        None => {
            for (place, worker) in (0..).zip(workers) {
                visit(place, worker);
            }
        }
        Some(among) => {
            for &place in among {
                if let Some(worker) = workers.get(place as usize) {
                    visit(place, worker);
                }
            }
        }
    }
    out
}

fn ref_taking_and_available(
    admits: Option<WorkerRule<'_>>,
    workers: &[Arc<dyn Worker>],
    (among, masked): SidePlaces<'_>,
) -> (Vec<u32>, Vec<u32>) {
    let mut taken = Vec::new();
    let mut available = Vec::new();
    let mut visit = |place: u32, worker: &Arc<dyn Worker>| {
        let open = worker.is_available();
        if admits.is_none_or(|rule| rule(worker.as_ref())) {
            taken.push(place);
            if open && masked.binary_search(&place).is_err() {
                available.push(place);
            }
        }
    };
    match among {
        None => {
            for (place, worker) in (0..).zip(workers) {
                visit(place, worker);
            }
        }
        Some(among) => {
            for &place in among {
                if let Some(worker) = workers.get(place as usize) {
                    visit(place, worker);
                }
            }
        }
    }
    (taken, available)
}

#[test]
fn cursor_matches_binary_search_across_mask_shapes_and_subsets() {
    let workers = pool(16);
    workers[2].set_status(WorkerStatus::NotReady);
    workers[7].set_overloaded(true);
    workers[11].set_status(WorkerStatus::NotReady);
    workers[14].set_overloaded(true);

    let odd_rule = |worker: &dyn Worker| {
        worker
            .url()
            .rsplit_once('-')
            .and_then(|(_, rest)| rest.split_once(':'))
            .and_then(|(num, _)| num.parse::<u32>().ok())
            .is_some_and(|n| n % 3 != 0)
    };
    let admits_cases: [Option<WorkerRule<'_>>; 2] = [None, Some(&odd_rule)];

    let all: Vec<u32> = (0..16).collect();
    let evens: Vec<u32> = (0..16).filter(|n| n % 2 == 0).collect();
    let sparse_among: Vec<u32> = vec![1, 5, 6, 12, 15, 20];
    let dup_among: Vec<u32> = vec![1, 3, 3, 5, 5, 10];
    let among_cases: [Option<&[u32]>; 6] = [
        None,
        Some(&[]),
        Some(&all),
        Some(&evens),
        Some(&sparse_among),
        Some(&dup_among),
    ];

    let full_mask: Vec<u32> = (0..16).collect();
    let mask_cases: [&[u32]; 10] = [
        &[],
        &[0],
        &[7],
        &[15],
        &[0, 3, 5, 10, 15],
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[8, 9, 10, 11, 12, 13, 14, 15],
        &full_mask,
        &[2, 2, 5, 5, 14, 99, 120],
        &[16, 17, 25],
    ];

    let available = |worker: &dyn Worker| worker.is_available();
    let but_overloaded = |worker: &dyn Worker| worker.routing_state().eligible_ignoring_overload();

    for admits in admits_cases {
        for among in among_cases {
            for masked in mask_cases {
                let counted = (among, masked);
                assert_eq!(
                    taking(admits, &workers, counted, available),
                    ref_taking(admits, &workers, counted, available),
                    "taking(available) mismatch for among={among:?} masked={masked:?}"
                );
                assert_eq!(
                    taking(admits, &workers, counted, but_overloaded),
                    ref_taking(admits, &workers, counted, but_overloaded),
                    "taking(but_overloaded) mismatch for among={among:?} masked={masked:?}"
                );
                assert_eq!(
                    taking_and_available(admits, &workers, counted),
                    ref_taking_and_available(admits, &workers, counted),
                    "taking_and_available mismatch for among={among:?} masked={masked:?}"
                );
            }
        }
    }
}

#[test]
fn any_taking_short_circuits_and_preserves_visit_order() {
    let workers = pool(8);
    let masked = [0, 2, 5];
    let visited = RefCell::new(Vec::new());
    let hit = any_taking(
        None,
        &workers,
        (None, &masked),
        |_| true,
        |place| {
            visited.borrow_mut().push(place);
            place == 4
        },
    );
    assert!(hit);
    assert_eq!(*visited.borrow(), vec![1, 3, 4]);

    let visited_none = RefCell::new(Vec::new());
    let miss = any_taking(
        None,
        &workers,
        (Some(&[0, 2, 5, 99]), &masked),
        |_| true,
        |place| {
            visited_none.borrow_mut().push(place);
            true
        },
    );
    assert!(!miss);
    assert!(visited_none.borrow().is_empty());
}

#[test]
fn taking_and_available_checks_rule_at_masked_places_too() {
    let workers = pool(6);
    workers[2].set_status(WorkerStatus::NotReady);
    let seen = RefCell::new(Vec::new());
    let rule = |worker: &dyn Worker| {
        seen.borrow_mut().push(worker.url().to_owned());
        !worker.url().contains("worker-4:")
    };
    let (taken, available) =
        taking_and_available(Some(&rule), &workers, (Some(&[1, 2, 3, 4, 5]), &[1, 5]));
    assert_eq!(taken, vec![1, 2, 3, 5]);
    assert_eq!(available, vec![3]);
    assert_eq!(seen.borrow().len(), 5);
}

#[test]
fn reached_pair_lifted_overload_and_opened_respect_masks() {
    let prefills = pool(4);
    let decodes = pool(6);
    for worker in decodes.iter() {
        worker.set_overloaded(true);
    }
    decodes[1].set_status(WorkerStatus::NotReady);
    decodes[4].set_status(WorkerStatus::NotReady);

    let prefill_list = PublishedList::new(Arc::clone(&prefills));
    let decode_list = PublishedList::new(Arc::clone(&decodes));
    let decode_partners: [&[u32]; 4] = [&[0], &[1, 2], &[3, 4], &[5]];
    let classes = PartnerClasses::number(decodes.len(), decode_partners);
    let lists = PairLists::of(prefill_list.lent(), decode_list.lent(), &classes, &Open);

    let counted: [SidePlaces<'_>; 2] = [(None, &[0]), (None, &[0, 5])];
    let first = reached_pair(&lists, counted, (Some(0), false), None, || true);
    let ReachedPair::Places(PairPlaces::Prefill(prefill, routed)) = first else {
        panic!("expected prefill 1 with routed decodes, got {first:?}");
    };
    assert_eq!(prefill, 1);
    assert_eq!(routed, vec![0, 1, 2, 3, 4, 5]);

    let second = reached_pair(&lists, counted, (Some(1), false), None, || true);
    let ReachedPair::Places(PairPlaces::Prefill(prefill, _)) = second else {
        panic!("expected prefill 2 on second index, got {second:?}");
    };
    assert_eq!(prefill, 2);

    let third = reached_pair(&lists, counted, (Some(2), false), None, || true);
    assert!(matches!(third, ReachedPair::NoWorker(_)));

    decodes[2].set_overloaded(false);
    decodes[3].set_overloaded(false);
    let opened_decodes = opened(&lists, [(None, &[1]), (None, &[0, 5])], None, || false)
        .expect("prefill 2 partners decode 3");
    assert_eq!(opened_decodes, vec![2, 3]);
    assert!(opened(&lists, [(None, &[1, 2]), (None, &[0, 5])], None, || false).is_none());
}

#[test]
fn taking_and_available_preallocates_without_under_or_over_reserving() {
    let workers = pool(256);
    for worker in workers.iter().skip(65) {
        worker.set_status(WorkerStatus::NotReady);
    }
    let masked: Vec<u32> = (0..64).collect();
    let (taken, available) = taking_and_available(None, &workers, (None, &masked));
    assert_eq!(taken.len(), 256);
    assert_eq!(available, vec![64]);
    assert!(
        available.capacity() >= 192,
        "expected pre-sized available capacity >= 192, got {}",
        available.capacity()
    );

    let disjoint_among: Vec<u32> = (64..80).collect();
    let disjoint_masked: Vec<u32> = (100..132).collect();
    let (_, disjoint_available) =
        taking_and_available(None, &workers, (Some(&disjoint_among), &disjoint_masked));
    assert_eq!(disjoint_available, vec![64]);
    assert!(
        disjoint_available.capacity() >= 16,
        "expected disjoint available capacity >= 16, got {}",
        disjoint_available.capacity()
    );

    let all_masked: Vec<u32> = (0..256).collect();
    let (taken_all, avail_all) = taking_and_available(None, &workers, (None, &all_masked));
    assert_eq!(taken_all.len(), 256);
    assert!(avail_all.is_empty());
    assert_eq!(avail_all.capacity(), 0);

    let taking_all = taking(None, &workers, (None, &all_masked), |w| w.is_available());
    assert!(taking_all.is_empty());
    assert_eq!(taking_all.capacity(), 0);
}

#[test]
fn mask_cursor_handles_extremes_duplicates_and_empty_slices() {
    let mut empty = MaskCursor::new(&[]);
    assert!(empty.unmasked(0));
    assert!(empty.unmasked(u32::MAX));

    let mut extremes = MaskCursor::new(&[0, 3, 3, u32::MAX]);
    assert!(!extremes.unmasked(0));
    assert!(!extremes.unmasked(0));
    assert!(extremes.unmasked(1));
    assert!(extremes.unmasked(2));
    assert!(!extremes.unmasked(3));
    assert!(!extremes.unmasked(3));
    assert!(extremes.unmasked(4));
    assert!(!extremes.unmasked(u32::MAX));
}
