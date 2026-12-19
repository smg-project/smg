//! The cases of a single request that names its worker, and of one that
//! carries the target header under a profile that reads no number. A
//! pair's stand with the pair's cases ([`super::pair`]).

use super::*;
use crate::{
    document::spec::TenantSpec,
    engine::in_process::place::target::{reached, Reached},
    policies::consistent_hashing::{self, target_source},
};

/// The header the stock hash ring document names as its target source.
pub(super) const TARGET: &str = "x-smg-target-worker";

/// The shed of a request whose named worker cannot take it.
pub(super) const MISSED: Unplaced = Unplaced::Shed {
    reason: ShedReason::NoEndpoints,
    emptied_by: "target-worker",
    retry_after_secs: 1,
    side: None,
};

/// [`MISSED`] for a pair, on the side its named worker was missed on.
pub(super) const fn missed_on(side: PairSide) -> Unplaced {
    Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "target-worker",
        retry_after_secs: 1,
        side: Some(side),
    }
}

/// Adds the hash ring's target source to the view's block. A view with no
/// block gets the routing key header first. A target alone hands no key.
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

/// The preset `name` with the target source in its view.
fn naming(name: &str) -> &'static InProcess {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    names_target(&mut document);
    hosted(engine_of(&document))
}

/// A binding whose canary by a share is the plain ring holds its
/// requests to the workers they name, whichever profile decides each: a
/// share is drawn inside the decision, behind the number's read. Under
/// the stock rotation with the ring's profile as the canary of half its
/// requests, each number in the list names its worker, and one past the
/// list is shed under the target's name.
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

/// A canary whose profile alone is the plain ring holds the requests it
/// takes to the workers they name, and no other request of its binding: a
/// request says by its tenant, or by a header, whether the canary takes
/// it, ahead of its decision. Under the stock rotation with the
/// ring's profile as the canary of one tenant, and then of the requests
/// that carry one header, each number in the list names its worker for a
/// request the canary takes, and one past the list is shed under the
/// target's name. A request the canary leaves carries the header for
/// nothing: the rotation places it whatever its number, one past the list
/// among them.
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
        // Where a request that carries `number` went, and under which
        // profile: one of the canary's tenant that carries its header
        // (`taken`), or one of another tenant that carries no such header.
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
        // The rotation's turn, eight requests over four workers: each
        // worker twice, whatever number a request carries.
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

/// [`names_target`], with the plain ring's scorer in each profile of the
/// document: the number holds a request whose profile scores by it,
/// whatever picks behind it. The profile keeps its own picker, which
/// hears each decision.
fn names_target_on_a_ring(document: &mut PolicySpec) {
    names_target(document);
    for profile in document.profiles.values_mut() {
        profile.score = vec!["consistent-hash".into()];
    }
}

/// A request's headers that count how often the target header is read,
/// and how often any header is.
pub(super) struct Counted<'a> {
    carried: &'a [(&'a str, &'a str)],
    pub(super) reads: Cell<u32>,
    /// Every read of a header, whatever its name.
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

/// A request that names its worker goes to that worker, ahead of its
/// routing value: under the stock hash ring document, over eight workers
/// that are all available, each number takes its request to the worker at
/// that place of the list, whichever worker owns the request's routing
/// value, and with no routing value too. A ring the request's caller lends
/// changes nothing of that: its walk places the request that names no
/// worker, and decides none that is held to a place.
///
/// The classic policy reads the header ahead of every other rule
/// (`model_gateway/src/policies/consistent_hashing.rs:187-193`).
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
        // The lent ring places the request that names no worker: it goes
        // where that ring's walk reaches first from the key's place.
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

/// A header that is absent, empty or not text names no worker: the request
/// goes to its routing value's owner, as it does with no such header.
///
/// The classic policy takes the header's value where it is text and not
/// empty (`crates/external_router/src/header_utils.rs:94-103`), and reads
/// the routing value where it names no worker
/// (`model_gateway/src/policies/consistent_hashing.rs:188`, `:194`).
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

/// The number counts the workers that are available when the request
/// arrives, in the list's order. Over three workers, with the one behind
/// number 1 not ready, number 1 lands on the worker that was behind
/// number 2, and number 2 is shed with no worker asked. Ready again, the
/// numbers read as before. A worker whose circuit breaker is open and one
/// over its overload thresholds are passed over the same way.
///
/// The classic router narrows a hash policy's workers to the available
/// ones ahead of the policy, and the policy counts in what is left
/// (`model_gateway/src/routers/common/placement.rs:1225-1234`,
/// `model_gateway/src/policies/consistent_hashing.rs:154-160`). A request
/// that names its worker lifts no overload veto there (`:262-264`). The
/// gateway holds the rule in a case of its own
/// (`model_gateway/integration/tests/routing/header_routing_hints_test.rs:262-268`).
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

/// The count both doors share walks the list once, in its order, and asks
/// its caller's test of each worker with that worker's place, as far as
/// the worker the number reaches and of none behind it. A number past the
/// workers the test takes reaches none, behind a walk of the whole list. A
/// text that is no number reaches none too, and is asked as far as the
/// first worker the test takes. Where the test takes no worker there is
/// none to count, whatever the number: so over an empty list.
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

/// The number counts among the workers the route's rule takes: the rule
/// is asked of each available worker up to the one the number reaches,
/// and once more of that worker as the pick. A number past the workers
/// the rule takes is shed.
///
/// The classic router narrows a request's workers by its rule first
/// (`model_gateway/src/routers/common/placement.rs:1187-1188`).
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

/// A request that carries the target header under a profile that reads
/// no key names no worker: the profile's pick stands. Under the stock
/// rotation with the target source in its view, a number in the list,
/// one past it, a text that is no number and no header at all take the
/// list's turns together, and none is shed. No call reads the header:
/// the profile is asked first. Under a route's rule the turns run among
/// the workers the rule takes: it is asked of the list and of the pick,
/// as for any request.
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

/// The number counts among the workers that meet the request's hard
/// demands: a worker that states another runtime than the request stays
/// on takes no number and is asked nothing, and a number past the workers
/// that meet the demand is shed. A worker that meets it and is not
/// available is passed over as any other. Where no worker of the list
/// meets the demand there is none to count, and the request is shed under
/// the demand's own stage.
///
/// The classic router narrows a pinned request's workers to its wire
/// ahead of its policy, which counts in what is left (`candidates` in
/// `model_gateway/src/routers/common/placement.rs`).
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

/// The count's read of a list's records may be the list's first, and so
/// the fill of its cell. A list lent with facts of another count than
/// its workers is refused at that fill by a panic, and the engine holds
/// it there as it holds one under a decision: the request is answered a
/// fault, the fault is counted, and nothing unwinds into the caller. The
/// same list is answered so with no named worker, by its decision.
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

/// A request whose header's text is no number, or whose number is past
/// the workers it can be sent to, is shed with no endpoint under
/// `target-worker`, and no decision is made for it: the picker hears
/// nothing. Its profile scores by the plain ring, so the number holds it.
///
/// The classic policy misses a text it cannot read as a number and a
/// number outside its workers
/// (`model_gateway/src/policies/consistent_hashing.rs:155-160`), and names
/// no other worker (`:191`).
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

/// Where no worker of the list can be sent to, there is no worker to
/// count: the request leaves its worker's hold and is placed by the
/// binding's rule for workers that are all vetoed, whatever its header's
/// text. Over four workers that are all over their thresholds the profile
/// places it. The same routing value with no named worker stays on its
/// owner over the veto. Under a
/// binding that sheds such a list the request is shed as any other, under
/// the filter's name.
///
/// The classic router finds no available worker ahead of its policy, and
/// steers the request to its least-loaded worker
/// (`model_gateway/src/routers/common/placement.rs:1256-1258`). A request
/// that names its worker lifts no veto by its routing value there
/// (`model_gateway/src/policies/consistent_hashing.rs:262-264`).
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

/// A request whose named worker cannot take it after all is shed with no
/// endpoint under `target-worker`, behind its one decision, and moves to
/// no other worker. A rule that takes the worker when the number counts it
/// and refuses it as the pick leaves the request no worker: the decision
/// is given up by name and no second one is made. A worker that goes over
/// its overload thresholds behind the count is answered by the decision
/// held to it: under a binding that sheds workers that are all over them,
/// the request is shed under `target-worker` too. So is one whose worker
/// stops being ready behind the count: the held decision's own filter
/// leaves it no worker, and the shed takes the target's name, not the
/// filter's.
///
/// The classic policy reads the named worker's health once more behind
/// the count, and misses it there
/// (`model_gateway/src/policies/consistent_hashing.rs:156-160`).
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

/// A retry that names its worker is handed that worker again, though the
/// request's failed attempt was sent to it.
///
/// The classic router leaves the workers a named request tried in its
/// candidates (`model_gateway/src/routers/common/placement.rs:1235-1243`).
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

/// The target header is read once a call, ahead of the call's decision,
/// under a document whose view names it and whose profile is the plain
/// hash ring: for a request that names a worker, for one that names
/// none, and for one that is shed. Under a document that names no target
/// source it is never read, and a request that carries it is placed as
/// any other.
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
