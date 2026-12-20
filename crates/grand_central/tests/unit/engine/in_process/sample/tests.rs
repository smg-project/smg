//! With `explain.sample` set to N above zero, each thread keeps every Nth identifiable
//! decision in these single-request cases. A nonempty request ID wins. Otherwise use
//! the host's ID, reading its named header only if sampling is enabled and the host
//! left `explain_id` unset. An empty result neither advances the count nor creates a record.
//! A lone pick uses the caller's timestamp if supplied, otherwise the time it was kept.

use std::{
    cell::Cell,
    sync::{atomic::Ordering, Arc},
    thread,
    time::Duration,
};

use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    test_support::no_health_check,
    worker::WorkerStatus,
};

use super::{
    super::{
        request::{HeaderRead, PlaceRequest, Prompt},
        single::tests::{pool, request, ruled_ahead, Asks, MODEL},
    },
    *,
};
use crate::{
    document::spec::{
        AppliedSpec, KeySourceSpec, PolicySpec, ProfileNames, RoutingKeySpec, ShadowSpec,
    },
    engine::{
        decision_engine::{Decided, Decides},
        framework::Place,
        in_process::{lists::PublishedList, WorkerLists},
        records::worker_id,
        sticky_sessions::SessionVerdict,
    },
    store::GatewayId,
    tracking::lease::LeaseId,
};

mod decode_again;

fn hosted(document: &PolicySpec) -> &'static InProcess {
    let spec = AppliedSpec::validate(document).expect("the document validates");
    Box::leak(Box::new(InProcess::new(spec)))
}

/// Zero disables sampling.
fn sampling(name: &str, sample: u32) -> PolicySpec {
    let mut document = PolicySpec::preset(name).expect("a built-in preset");
    document.generation = 1;
    document.explain.sample = sample;
    document
}

/// The earlier binding enables lease notifications for send counts across the spec
/// while leaving this model's placement to a single pick.
fn noting(sample: u32) -> PolicySpec {
    let mut document = sampling("round_robin", sample);
    let loads = PolicySpec::preset("least_load").expect("a built-in preset");
    document.profiles.extend(loads.profiles);
    let mut other = document.bindings[0].clone();
    other.matcher.model = "another-model".into();
    other.profile = Some("least_load".into());
    document.bindings.insert(0, other);
    document
}

/// `members` is the published form of `list`.
fn placed(
    engine: &'static InProcess,
    list: &[Arc<dyn Worker>],
    members: &PublishedList,
    id: Option<&str>,
) -> usize {
    let request = PlaceRequest {
        request_id: id,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    let at = list
        .iter()
        .position(|worker| Arc::ptr_eq(worker, &placement.worker));
    at.expect("a worker of the list")
}

/// A sampled round-robin request still takes exactly one turn.
#[test]
fn a_sample_changes_no_answer() {
    let turns = |sample: u32| {
        let engine = hosted(&sampling("round_robin", sample));
        let list = pool(5);
        let members = PublishedList::new(Arc::clone(&list));
        let ids: Vec<String> = (0..30).map(|n| format!("r-{n}")).collect();
        let places: Vec<usize> = ids
            .iter()
            .map(|id| placed(engine, &list, &members, Some(id.as_str())))
            .collect();
        let kept = ids
            .iter()
            .filter(|id| engine.explained(id.as_bytes()).is_some());
        (places, kept.count())
    };
    let (plain, kept) = turns(0);
    assert_eq!(kept, 0, "a document that states no sample keeps none");
    for turn in plain.windows(2) {
        assert_eq!(turn[1], (turn[0] + 1) % 5, "one turn a request");
    }
    for (sample, kept) in [(1, 30), (3, 10), (7, 4)] {
        assert_eq!(turns(sample), (plain.clone(), kept), "a sample of {sample}");
    }
}

/// Here the plain pick needs no lease ID.
#[test]
fn a_kept_place_is_the_pick_as_it_was_taken() {
    let engine = hosted(&sampling("round_robin", 2));
    let handle = engine.spec();
    let alone = matches!(handle.place_for(MODEL, Phase::Single), Place::Alone(_));
    assert!(alone, "one pick decides the place");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let before = Instant::now();
    for n in 0..8 {
        let id = format!("r-{n}");
        let place = placed(engine, &list, &members, Some(id.as_str()));
        let record = engine.explained(id.as_bytes());
        assert_eq!(record.is_some(), n % 2 == 1, "request {n}");
        let Some(record) = record else { continue };
        let pick = record.decision.pick().expect("a pick");
        assert_eq!(pick.targets.len(), 1);
        let target = pick.targets.first().expect("the target");
        let named = (target.position as usize, target.id);
        assert_eq!(named, (place, worker_id(list[place].as_ref())));
        assert!(pick.trace.drew_first(), "a drawn pick's trace");
        assert_eq!(pick.trace.survivors.get(), None, "no survivor counted");
        assert_eq!(pick.trace.generation, 1);
        assert_eq!((record.binding, record.shadow), (Some(0), None));
        assert!(before <= record.at && record.at <= Instant::now());
        let names = record.names(handle.engine()).expect("its names");
        let named = (names.plan, names.profile.as_str(), names.picker.as_str());
        assert_eq!(named, ("single", "round_robin", "round-robin"));
    }
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );
}

/// A route-filtered pick needs no lease ID either.
#[test]
fn a_request_held_to_its_rules_workers_is_kept_as_the_pick_it_was() {
    let engine = hosted(&sampling("round_robin", 2));
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let refused = worker_id(list[0].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    for n in 0..8 {
        let id = format!("r-{n}");
        let request = PlaceRequest {
            request_id: Some(id.as_str()),
            admits: Some(&admits),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        assert_ne!(placement.id(), refused, "request {n}");
        let record = engine.explained(id.as_bytes());
        assert_eq!(record.is_some(), n % 2 == 1, "request {n}");
        let Some(record) = record else { continue };
        let pick = record.decision.pick().expect("a pick");
        assert_eq!(pick.targets.len(), 1, "the worker at the place alone");
        let target = pick.targets.first().expect("the target");
        assert_eq!(target.id, placement.id(), "request {n}");
        assert_eq!(pick.trace.survivors.get(), None, "no survivor counted");
    }
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );
}

#[test]
fn a_kept_place_is_dated_at_the_instant_its_caller_states() {
    let engine = hosted(&sampling("round_robin", 1));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let taken = Instant::now().checked_sub(Duration::from_millis(1));
    let taken = taken.expect("an instant a millisecond back");
    let answered = engine.decide_under(GatewayId::LOCAL, &asks, taken);
    assert!(matches!(answered, Ok(Decided::Alone(_))), "{answered:?}");
    let record = engine.explained(b"request").expect("the place is kept");
    assert_eq!(record.at, taken, "the instant its caller stated");
}

/// As for a noted pick, use the registered rank even when it differs from the list position.
#[test]
fn a_kept_place_names_the_rank_its_worker_registered() {
    const RANKS: [u16; 3] = [2, 0, 1];
    let engine = hosted(&sampling("round_robin", 1));
    let list: Arc<[Arc<dyn Worker>]> = RANKS
        .iter()
        .map(|&rank| -> Arc<dyn Worker> {
            let worker = <BasicWorkerBuilder>::new("http://engine:8000")
                .model(ModelCard::new(MODEL))
                .dp_config(usize::from(rank), RANKS.len())
                .health_config(no_health_check())
                .build();
            worker.set_status(WorkerStatus::Ready);
            Arc::new(worker)
        })
        .collect();
    let members = PublishedList::new(Arc::clone(&list));
    for n in 0..RANKS.len() {
        let id = format!("r-{n}");
        let place = placed(engine, &list, &members, Some(id.as_str()));
        let record = engine.explained(id.as_bytes()).expect("a kept place");
        let pick = record.decision.pick().expect("a pick");
        let target = pick.targets.first().expect("the target");
        let named = (target.position as usize, target.dp_rank);
        assert_eq!(named, (place, RANKS[place]), "request {n}");
    }
}

#[test]
fn a_request_that_states_no_id_is_not_counted() {
    let engine = hosted(&sampling("round_robin", 2));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    for id in [Some("a"), None, None, Some("b"), None, Some("c"), Some("d")] {
        let _ = placed(engine, &list, &members, id);
    }
    let kept = ["a", "b", "c", "d"].map(|id| engine.explained(id.as_bytes()).is_some());
    assert_eq!(kept, [false, true, false, true]);
    assert_eq!(engine.explained(b""), None);
}

#[test]
fn a_request_with_no_id_is_found_by_the_id_its_host_states() {
    let engine = hosted(&sampling("round_robin", 2));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let stated = [
        (None, Some("host-1")),
        (None, None),
        (Some("own-2"), Some("host-2")),
        (Some(""), Some("host-3")),
        (None, None),
        (None, Some("host-4")),
    ];
    for (request_id, explain_id) in stated {
        let request = PlaceRequest {
            request_id,
            explain_id,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let _ = engine.place(&request).expect("a placement");
    }
    let ids = ["host-1", "own-2", "host-2", "host-3", "host-4"];
    let kept = ids.map(|id| engine.explained(id.as_bytes()).is_some());
    assert_eq!(kept, [false, true, false, false, true]);
}

const HOST_ID_HEADER: &str = "x-host-id";

struct CountedHeaders<'a> {
    held: &'a [(&'a str, &'a str)],
    reads: Cell<usize>,
}

impl HeaderRead for CountedHeaders<'_> {
    fn header(&self, name: &str) -> Option<&[u8]> {
        if name == HOST_ID_HEADER {
            self.reads.set(self.reads.get() + 1);
        }
        let (_, value) = self.held.iter().find(|(held, _)| *held == name)?;
        Some(value.as_bytes())
    }
}

#[test]
fn a_request_with_no_id_is_found_by_the_header_its_host_names() {
    let engine = hosted(&sampling("round_robin", 1));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let stated = [
        (None, None, "header-1"),
        (Some("own-2"), None, "header-2"),
        (None, Some("host-3"), "header-3"),
    ];
    for (request_id, explain_id, header) in stated {
        let headers = [(HOST_ID_HEADER, header)];
        let request = PlaceRequest {
            headers: &headers,
            request_id,
            explain_id,
            explain_id_header: Some(HOST_ID_HEADER),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let _ = engine.place(&request).expect("a placement");
    }
    let ids = ["header-1", "own-2", "header-2", "host-3", "header-3"];
    let kept = ids.map(|id| engine.explained(id.as_bytes()).is_some());
    assert_eq!(kept, [true, true, false, true, false]);

    let engine = hosted(&sampling("round_robin", 2));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    for header in [Some("held-a"), None, Some("held-c"), None, Some("held-d")] {
        let held = header.map(|value| [(HOST_ID_HEADER, value)]);
        let headers: &dyn HeaderRead = match &held {
            Some(held) => held,
            None => &(),
        };
        let request = PlaceRequest {
            headers,
            explain_id_header: Some(HOST_ID_HEADER),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let _ = engine.place(&request).expect("a placement");
    }
    let kept = ["held-a", "held-c", "held-d"].map(|id| engine.explained(id.as_bytes()).is_some());
    assert_eq!(kept, [false, true, false]);
}

#[test]
fn the_header_a_host_names_is_read_under_a_sample_alone() {
    let reads = |sample: u32, request_id: Option<&str>, explain_id: Option<&str>| {
        let engine = hosted(&sampling("round_robin", sample));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let headers = CountedHeaders {
            held: &[(HOST_ID_HEADER, "header-1")],
            reads: Cell::new(0),
        };
        let request = PlaceRequest {
            headers: &headers,
            request_id,
            explain_id,
            explain_id_header: Some(HOST_ID_HEADER),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let _ = engine.place(&request).expect("a placement");
        let found = engine.explained(b"header-1").is_some();
        (headers.reads.get(), found)
    };
    assert_eq!(reads(0, None, None), (0, false), "no sample");
    assert_eq!(reads(1, None, None), (1, true), "a sample");
    assert_eq!(reads(1, Some("own"), None), (0, false), "its own id");
    assert_eq!(reads(1, None, Some("host")), (0, false), "its host's word");
}

/// The flags mark single-pick placement and lease events needed by a stage or send count.
#[test]
fn a_place_a_noted_place_and_a_whole_decision_are_kept_under_a_hosts_id() {
    let roads = [
        ("a place", sampling("round_robin", 1), (true, false)),
        ("a noted place", noting(1), (true, true)),
        ("a whole decision", sampling("least_load", 1), (false, true)),
    ];
    for (road, document, (alone, noted)) in roads {
        let engine = hosted(&document);
        let handle = engine.spec();
        let one_pick = matches!(handle.place_for(MODEL, Phase::Single), Place::Alone(_));
        let hears = engine.in_force().hears_leases_of(SessionVerdict::None);
        assert_eq!((one_pick, hears), (alone, noted), "{road}");
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let request = PlaceRequest {
            explain_id: Some("host-1"),
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placement = engine.place(&request).expect("a placement");
        let record = engine.explained(b"host-1").expect(road);
        let pick = record.decision.pick().expect("a pick");
        let first = pick.targets.first().expect("a target");
        assert_eq!(first.id, placement.id(), "{road}");
    }
}

/// Even a session header visible to stages and used as the routing key must stay out of the JSON.
#[test]
fn a_records_json_holds_no_fact_of_its_request() {
    let mut document = sampling("least_load", 1);
    document.view.headers = vec!["x-session".into()];
    document.view.routing_key = Some(RoutingKeySpec {
        sources: vec![KeySourceSpec {
            header: Some("x-session".into()),
            ..KeySourceSpec::default()
        }],
        strip_lineage: false,
    });
    let engine = hosted(&document);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let headers = [("x-session", "session-secret")];
    let request = PlaceRequest {
        headers: &headers,
        prompt: Prompt {
            text: Some("prompt-secret"),
            ..Prompt::NONE
        },
        tenant: Some("tenant-secret"),
        explain_id: Some("host-1"),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let placement = engine.place(&request).expect("a placement");
    assert_eq!(placement.routing_key, Some("session-secret"), "keyed");
    let record = engine.explained(b"host-1").expect("the decision is kept");
    let handle = engine.spec();
    let json = record.json(handle.engine(), &|_| None);
    let written = json.to_string();
    let stated = ["session-secret", "prompt-secret", "tenant-secret", "host-1"];
    for secret in stated {
        assert!(!written.contains(secret), "{secret} in {written}");
    }
    assert!(written.contains("\"decision\""), "{written}");
}

/// Scoring every worker requires building the request even if a plain pick could skip it.
#[test]
fn a_whole_decision_is_kept_as_it_was_answered() {
    let engine = hosted(&sampling("least_load", 1));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let whole = |asks: &Asks<'_>, now| {
        let answered = engine.decide_under(GatewayId::LOCAL, asks, now);
        let (decided, _) = answered.expect("an answer").whole().expect("no place");
        decided.decision
    };
    let now = Instant::now();
    let decision = whole(&asks, now);
    assert!(decision.pick().is_some());
    let record = engine.explained(b"request").expect("the pick is kept");
    assert_eq!((record.decision, record.at), (decision, now));
    assert_eq!((record.binding, record.shadow), (Some(0), None));
    assert_eq!(asks.made.get(), 1, "the request is made once");

    // Lookup by ID must return the newest record, even when a shed follows a pick.
    let none = Asks::of(request(), None);
    let later = Instant::now();
    let shed = whole(&none, later);
    assert!(matches!(shed, Decision::Shed(_)));
    let record = engine.explained(b"request").expect("the shed is kept");
    assert_eq!((record.decision, record.at), (shed, later));
}

/// The recorded shadow verdict must agree with the binding's counter.
#[test]
fn a_singles_record_holds_what_its_shadow_said() {
    let mut document = sampling("power_of_two", 1);
    let live = document.bindings[0]
        .profile
        .as_ref()
        .and_then(ProfileNames::one);
    let twin = document.profiles[live.expect("a binding of one profile")].clone();
    document.profiles.insert("twin".into(), twin);
    document.bindings[0].shadow = Some(ShadowSpec::Profile("twin".into()));
    let engine = hosted(&document);
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let answered = engine.decide_under(GatewayId::LOCAL, &asks, Instant::now());
    assert!(matches!(answered, Ok(Decided::Whole(..))));
    let record = engine.explained(b"request").expect("the pick is kept");
    let said = record.shadow.expect("the shadow's word");
    let counted = engine.shadow_kinds(0)[said.index()];
    assert_eq!(counted, 1, "the word the engine counted");
    let picked = record.shadow_target.expect("the worker its shadow picked");
    let handle = engine.spec();
    let json = record.json(handle.engine(), &|_| None);
    let written = &json["decision"]["trace"]["shadow_pick"];
    assert_eq!(*written, picked.0.to_string(), "{json}");
}

/// A noted pick shares the decision and timestamp of its lease.
#[test]
fn a_noted_place_is_kept_as_it_was_noted() {
    let engine = hosted(&noting(1));
    let beside = engine.in_force().hears_leases_of(SessionVerdict::None);
    assert!(beside, "a count takes a word");
    let handle = engine.spec();
    let alone = matches!(handle.place_for(MODEL, Phase::Single), Place::Alone(_));
    assert!(alone, "one pick decides the place");

    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    let mut turns = Vec::new();
    for n in 1..=8_u64 {
        let now = Instant::now();
        let answered = engine.decide_under(GatewayId::LOCAL, &asks, now);
        let (decided, _) = answered.expect("an answer").whole().expect("noted");
        let lease = decided.lease.expect("a lease").lease;
        assert_eq!(lease.id.0, LeaseId::OWN + n, "one id a request");
        let record = engine.explained(b"request").expect("the pick is kept");
        assert_eq!((record.decision, record.at), (decided.decision, now));
        assert_eq!(record.binding, Some(1), "this model's binding");
        let pick = decided.decision.pick().expect("a pick");
        assert!(pick.trace.drew_first(), "a drawn pick's trace");
        turns.push(pick.targets.first().expect("the target").position);
    }
    for turn in turns.windows(2) {
        assert_eq!(turn[1], (turn[0] + 1) % 4, "one turn a request");
    }
}

#[test]
fn a_request_held_to_its_rules_workers_is_noted_as_the_pick_it_was() {
    let engine = hosted(&noting(1));
    let beside = engine.in_force().hears_leases_of(SessionVerdict::None);
    assert!(beside, "a count takes a word");
    let list = pool(3);
    let members = PublishedList::new(Arc::clone(&list));
    let refused = worker_id(list[0].as_ref());
    let admits = |worker: &dyn Worker| worker_id(worker) != refused;
    let request = PlaceRequest {
        request_id: Some("request"),
        admits: Some(&admits),
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut turns = Vec::new();
    for _ in 0..6 {
        let placement = engine.place(&request).expect("a placement");
        let record = engine.explained(b"request").expect("the pick is kept");
        let pick = record.decision.pick().expect("a pick");
        assert_eq!(pick.targets.len(), 1, "the worker picked alone");
        let target = pick.targets.first().expect("the target");
        assert_eq!(target.id, placement.id());
        turns.push(target.position);
    }
    assert_eq!(turns, [2, 1, 2, 1, 2, 1], "turn about");
}

/// Only the session table needs lease notifications, and this binding has no session rule.
#[test]
fn a_place_is_kept_under_a_table_that_alone_takes_a_word() {
    let engine = hosted(&ruled_ahead(sampling("round_robin", 2)));
    assert!(engine.in_force().hears_leases());
    let beside = engine.in_force().hears_leases_of(SessionVerdict::None);
    assert!(!beside, "the table alone");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    let asks = Asks::of(request(), Some(&members));
    for _ in 0..4 {
        let answered = engine.decide_under(GatewayId::LOCAL, &asks, Instant::now());
        assert!(matches!(answered, Ok(Decided::Alone(_))), "{answered:?}");
    }
    assert!(engine.explained(b"request").is_some(), "the pick is kept");
    assert_eq!(
        engine.leases.0.load(Ordering::Relaxed),
        LeaseId::OWN,
        "no id taken"
    );
}

/// If the maker cannot supply the ID directly, sampling builds the plain request once for its ID.
#[test]
fn a_request_that_is_never_made_is_asked_its_id_under_a_sample_alone() {
    let placed_under = |sample: u32, requests: u32| {
        let engine = hosted(&sampling("round_robin", sample));
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        let asks = Asks::of(request(), Some(&members));
        for _ in 0..requests {
            let answered = engine.decide_under(GatewayId::LOCAL, &asks, Instant::now());
            assert!(matches!(answered, Ok(Decided::Alone(_))), "{answered:?}");
        }
        (asks.made.get(), engine.explained(b"request").is_some())
    };
    assert_eq!(placed_under(0, 4), (0, false), "no sample: no id is asked");
    assert_eq!(placed_under(2, 4), (4, true), "made for its id alone");

    let engine = hosted(&sampling("round_robin", 2));
    assert_eq!(request().request_id(&engine.spec()), b"request");
}

#[test]
fn the_count_is_each_threads_own_and_starts_over_under_another_document() {
    let engine = hosted(&sampling("round_robin", 3));
    let place = |engine: &'static InProcess, ids: &[&str]| {
        let list = pool(4);
        let members = PublishedList::new(Arc::clone(&list));
        for id in ids {
            let _ = placed(engine, &list, &members, Some(*id));
        }
    };
    let kept = |engine: &InProcess, ids: &[&str]| -> Vec<bool> {
        let found = |id: &&str| engine.explained(id.as_bytes()).is_some();
        ids.iter().map(found).collect()
    };
    thread::scope(|threads| {
        threads.spawn(|| place(engine, &["x-1", "x-2"]));
        threads.spawn(|| place(engine, &["y-1", "y-2"]));
    });
    assert_eq!(kept(engine, &["x-1", "x-2", "y-1", "y-2"]), [false; 4]);

    place(engine, &["z-1", "z-2", "z-3", "z-4", "z-5"]);
    let third = [false, false, true, false, false];
    assert_eq!(kept(engine, &["z-1", "z-2", "z-3", "z-4", "z-5"]), third);

    // Switching back must discard the two requests counted before the switch.
    let other = hosted(&sampling("round_robin", 3));
    place(other, &["o-1", "o-2"]);
    assert_eq!(kept(other, &["o-1", "o-2"]), [false; 2]);
    place(engine, &["b-1", "b-2", "b-3"]);
    assert_eq!(kept(engine, &["b-1", "b-2", "b-3"]), [false, false, true]);
}

/// Applying a new spec also resets the thread's count, even at the same sampling rate.
#[test]
fn a_document_put_in_force_starts_with_an_empty_ring() {
    let engine = hosted(&sampling("round_robin", 2));
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    for id in ["a-1", "a-2", "a-3"] {
        let _ = placed(engine, &list, &members, Some(id));
    }
    let kept = ["a-1", "a-2", "a-3"].map(|id| engine.explained(id.as_bytes()).is_some());
    assert_eq!(kept, [false, true, false]);

    let mut next = sampling("round_robin", 2);
    next.generation = 2;
    let next = AppliedSpec::validate(&next).expect("the document validates");
    let applied = engine.apply(next);
    applied.expect("a number above the standing one");
    assert_eq!(engine.explained(b"a-2"), None, "the ring that stood");
    for id in ["b-1", "b-2"] {
        let _ = placed(engine, &list, &members, Some(id));
    }
    let kept = ["b-1", "b-2"].map(|id| engine.explained(id.as_bytes()).is_some());
    assert_eq!(kept, [false, true]);
}

/// The zero in the trace represents an unscored row.
#[test]
fn a_kept_place_under_a_scorer_left_unasked_names_its_worker_at_no_score() {
    let mut document = sampling("round_robin", 1);
    let cost = r#"{"least-cost":{"terms":{"load.waiting_uncached_tokens":1},
        "unreported":"missing-as-zero"}}"#;
    let profile = document.profiles.get_mut("round_robin");
    let profile = profile.expect("the preset's profile");
    profile.score = vec![serde_json::from_str(cost).expect("a scorer")];
    let engine = hosted(&document);
    let handle = engine.spec();
    let alone = handle.place_for(MODEL, Phase::Single);
    assert!(matches!(alone, Place::Alone(_)), "{alone:?}");
    let list = pool(4);
    let members = PublishedList::new(Arc::clone(&list));
    for n in 0..4 {
        let id = format!("r-{n}");
        let place = placed(engine, &list, &members, Some(id.as_str()));
        let record = engine.explained(id.as_bytes()).expect("a kept record");
        let pick = record.decision.pick().expect("a pick");
        assert_eq!(pick.targets.len(), 1, "no alternate");
        let worker = worker_id(list[place].as_ref());
        assert!(pick.trace.drew_first(), "a drawn pick's trace");
        assert_eq!(pick.trace.survivors.get(), None, "no survivor counted");
        assert_eq!(pick.trace.top_len, 1, "the one worker");
        assert_eq!(pick.trace.top[0], (worker, 0.0), "at no score");
    }
}
