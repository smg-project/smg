//! The cases of a request's band cut to its tenant's highest by the engine
//! over worker lists: what a binding's match and an admission read of a
//! request that the placing call takes, of one that names its profile and
//! of one that its host makes, and which requests the engine counts.
//! The table's own cases stand with it
//! (tests/unit/engine/framework/request_match/tenant_bands.rs), a pair's
//! and an encode request's with their admission steps, and a controller's
//! frame with its service.

use std::{sync::Arc, time::Instant};

use serde_json::{json, Value};
use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use super::*;
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision_engine::{Decided, Plain, RequestMaker},
        in_process::{
            lists::{LentList, PublishedList},
            task::tests::{url, MODEL},
            Asker, InProcess, LendsLists, WorkerLists,
        },
        view::{fingerprint, RequestFacts},
        DecisionEngine, Ticket, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
    store::GatewayId,
};

/// The family's name on a page.
const FAMILY: &str = "smg_policy_tenant_priority_cut_total";

/// The section of the cases: `acme` is held to the band -100 and `free` to
/// the band 100, `listed` writes nothing, and every other request is held
/// to the band 5.
fn bounds() -> Value {
    json!({
        "acme": { "max_priority": -100 },
        "free": { "max_priority": 100 },
        "listed": {},
        "*": { "max_priority": 5 },
    })
}

/// The document of the cases under the generation `number`, with the
/// section `tenants`. Its first binding takes the bands from 6 up, its
/// second the bands under zero, and its last every other request, which
/// may name its profile. The second names the admission `batch`: on under
/// `mode`, holding every band under zero by one load limit, one send a worker.
/// Every decision is kept as a sample. Its host states each request's
/// tenant, holds requests and hands a profile's name.
fn applied(number: u64, mode: &str, tenants: Value) -> AppliedSpec {
    let turns = json!({ "filter": ["healthy"], "pick": "round-robin" });
    let batch = json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "mode": mode,
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
        },
    });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "generation": number,
        "explain": { "sample": 1 },
        "profiles": { "top": turns, "low": turns, "rest": turns },
        "admissions": { "batch": batch },
        "tenants": tenants,
        "bindings": [
            { "match": { "model": "*", "priority": { "min": 6 } }, "profile": "top" },
            {
                "match": { "model": "*", "priority": { "max": -1 } },
                "profile": "low",
                "admission": "batch",
            },
            { "match": { "model": "*" }, "profile": "rest", "override": "allowed" },
        ],
    });
    let document: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .holding_requests()
        .naming_profiles();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

/// The engine of that document with the cases' section, as its host holds
/// it: for the life of the process.
fn hosted(mode: &str) -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(applied(1, mode, bounds()))))
}

fn pool(workers: usize) -> Arc<[Arc<dyn Worker>]> {
    let urls = (0..workers).map(url);
    urls.map(|url| ready_worker(&url, MODEL)).collect()
}

/// The page of the series that `engine` keeps.
fn page(engine: &InProcess) -> String {
    let mut page = String::new();
    engine.render_series(&mut page);
    page
}

/// How many requests `engine` counted as cut, off its page.
fn cut(engine: &InProcess) -> u64 {
    let page = page(engine);
    let row = page
        .lines()
        .find_map(|row| row.strip_prefix(FAMILY)?.strip_prefix(' '));
    let count = row.unwrap_or_else(|| panic!("the family is shown: {page}"));
    count.parse().expect("a count")
}

/// A request that the placing call takes is matched in its band as cut to
/// its tenant's highest, and never raised to it: by its tenant's name, and
/// by the fingerprint alone. A request that states no band asks the
/// table's default, and is cut as any other. A tenant whose entry writes no
/// cap reads that of `"*"`, as every other request does, one of no tenant
/// too. The admission counts a request in the band it was cut to. The
/// engine counts each first decision whose band it lowered, and a retry
/// counts nothing. The page shows the count from the first scrape, at
/// zero.
#[test]
fn a_placed_request_is_matched_and_admitted_in_its_band_as_cut() {
    let engine = hosted("count-only");
    let shown = format!("# TYPE {FAMILY} counter\n{FAMILY} 0\n");
    assert!(page(engine).contains(&shown), "{}", page(engine));
    let members = PublishedList::new(pool(2));
    let placed = |tenant: Option<&str>, hash: u64, band: i32, attempt: u8| {
        let request = PlaceRequest {
            tenant,
            tenant_hash: hash,
            priority: band,
            attempt,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").profile
    };
    let acme = fingerprint(b"acme");
    for (tenant, hash, band, profile, counted) in [
        (Some("acme"), 0, 9, "low", 1),
        (None, acme, 0, "low", 2),
        (Some("acme"), 0, -200, "low", 2),
        (Some("free"), 0, 9, "top", 2),
        (Some("listed"), 0, 9, "rest", 3),
        (Some("other"), 0, 9, "rest", 4),
        (None, 0, 9, "rest", 5),
        (Some("other"), 0, 5, "rest", 5),
        (Some("other"), 0, -1, "low", 5),
    ] {
        assert_eq!(
            placed(tenant, hash, band, 0),
            profile,
            "{tenant:?} at {band}"
        );
        assert_eq!(cut(engine), counted, "{tenant:?} at {band}");
    }
    let passed = r#"{admission="batch",band="-100",result="passed"} 2"#;
    let row = format!("smg_policy_admission_requests_total{passed}\n");
    assert!(page(engine).contains(&row), "{}", page(engine));
    assert_eq!(placed(Some("acme"), 0, 9, 1), "low", "a retry is cut too");
    assert_eq!(cut(engine), 5, "and counts nothing");
}

/// A request's priority header is read through the document's table where
/// the placing call takes the request: its value is the band the request
/// asks, ahead of the number its host states, and the band is cut to its
/// tenant's cap. A value that the table lacks states nothing. The cases'
/// document writes no table, so the header is `x-smg-priority` and its
/// values are the four built in.
#[test]
fn a_placed_requests_header_is_read_through_the_table_and_cut() {
    let engine = hosted("count-only");
    let members = PublishedList::new(pool(2));
    let placed = |tenant: &'static str, class: &'static str, band: i32| {
        let request = PlaceRequest {
            tenant: Some(tenant),
            priority: band,
            headers: &[("x-smg-priority", class)],
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").profile
    };
    for (tenant, class, band, profile, counted) in [
        ("free", "interactive", 0, "top", 0),
        ("free", "system", 0, "top", 1),
        ("free", "bulk", 9, "low", 1),
        ("free", "default", 9, "rest", 1),
        ("free", "urgent", 9, "top", 1),
        ("other", "interactive", 0, "rest", 2),
        ("acme", "interactive", 0, "low", 3),
    ] {
        assert_eq!(
            placed(tenant, class, band),
            profile,
            "{tenant} under {class}"
        );
        assert_eq!(cut(engine), counted, "{tenant} under {class}");
    }
}

/// The band that a placing call makes stands in the request for the
/// length of the call alone. The caller's request states no band behind
/// the call, and keeps the number its host stated. So a second call of
/// the same request makes its band anew: it is placed as the first was,
/// and a first attempt is counted at each call. A header's value is
/// trimmed of the blanks of ASCII, the vertical tab among them, and read
/// with no regard to case.
#[test]
fn a_call_takes_the_made_band_back_out_of_its_request() {
    let engine = hosted("count-only");
    let members = PublishedList::new(pool(2));
    let request = PlaceRequest {
        tenant: Some("free"),
        headers: &[("x-smg-priority", " \u{b}\tSyStEm\r\n")],
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    for call in 1..=2 {
        let placed = engine.place(&request).expect("a placement");
        assert_eq!(placed.profile, "top", "call {call}");
        assert_eq!(request.made.get(), None, "call {call}");
        assert_eq!(request.priority, 0, "the host's number stands");
        assert_eq!(cut(engine), call, "call {call}");
    }
}

/// A request that names its profile is cut as any other, ahead of the
/// lookup of the binding whose word counts for the name. One that the
/// last binding takes by its cut band is decided by the profile it names.
/// One that a locked binding takes by its cut band keeps that binding's
/// profile. Each is counted once.
#[test]
fn a_request_that_names_its_profile_is_cut_ahead_of_its_bindings_word() {
    let engine = hosted("count-only");
    let members = PublishedList::new(pool(2));
    let named = |tenant: &'static str, profile: &[u8]| {
        let request = PlaceRequest {
            tenant: Some(tenant),
            priority: 9,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        let placed = engine.place_overriding(&request, profile);
        placed.expect("a placement").profile
    };
    assert_eq!(named("other", b"top"), "top", "the last binding lets it");
    assert_eq!(named("acme", b"top"), "low", "a locked binding takes it");
    assert_eq!(cut(engine), 2);
    assert_eq!(named("free", b"low"), "top", "under its cap, and locked");
    assert_eq!(cut(engine), 2);
}

/// A request that its admission holds is counted at that first decision,
/// in the band it was cut to. Placed later with its ticket it is cut
/// again, and counts nothing.
#[tokio::test]
async fn a_request_that_states_a_ticket_is_counted_no_second_time() {
    let engine = hosted("enforce");
    // One worker of one send: the load limit's ceiling is one.
    let members = PublishedList::new(pool(1));
    let place = |ticket: Option<Ticket>| {
        let request = PlaceRequest {
            tenant: Some("acme"),
            priority: 9,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request)
    };
    let fitted = place(None).expect("room");
    assert_eq!((fitted.profile, cut(engine)), ("low", 1));
    let waits = place(None).map(|_| ());
    let Err(Unplaced::Held(ticket)) = waits else {
        panic!("the load limit is full: {waits:?}");
    };
    assert_eq!(cut(engine), 2, "held at its first decision");
    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(ticket).await, Turn::Now);
    let placed = place(Some(ticket)).expect("its turn came");
    assert_eq!((placed.profile, cut(engine)), ("low", 2));
}

/// A single request stated ahead, with the one list its host hands for it.
struct Hands<'a>(Request<'a>, LentList<'a>);

impl RequestMaker for Hands<'_> {
    fn model(&self) -> &str {
        self.0.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.0
    }

    // The request's own word: a first attempt that states no constraint.
    fn plain(&self) -> Option<Plain> {
        self.0.plain()
    }
}

impl LendsLists for Hands<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.1)
    }
}

/// A request that its host makes states the band as its caller did, and
/// the engine cuts it where the request is made: the kept decision names
/// the binding that the cut band resolved to. The engine counts a first
/// attempt, and a retry counts nothing.
#[test]
fn a_request_its_host_makes_is_cut_where_it_is_made() {
    let engine = hosted("count-only");
    let members = PublishedList::new(pool(2));
    let decided = |id: &'static [u8], attempt: u8| {
        let facts = RequestFacts {
            model: MODEL,
            tenant: Identity::plain("acme"),
            priority: 9,
            attempt,
            ..RequestFacts::default()
        };
        let maker = Hands(Request::of(id, facts), members.lent());
        let decided = engine.decide_at(&maker, Instant::now).expect("a decision");
        assert!(matches!(decided, Decided::Whole(..)), "the request is made");
        engine.explained(id).expect("the decision is kept").binding
    };
    assert_eq!(decided(b"first", 0), Some(1), "the bands under zero");
    assert_eq!(cut(engine), 1);
    assert_eq!(decided(b"again", 1), Some(1), "a retry is cut too");
    assert_eq!(cut(engine), 1, "and counts nothing");
}

/// A host's own maker is not taken at its word that its request is plain
/// under a document that states a tenant's highest band: the request is
/// made, its band is cut and the cut is counted. Under a document that
/// writes no entry of `tenants`, one pick answers the same request with
/// none made.
#[test]
fn a_hosts_plain_request_is_made_under_the_section() {
    let turning = |tenants: Value| {
        let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
        document.generation = 1;
        document.tenants = serde_json::from_value(tenants).expect("a well-formed section");
        let catalog = StageRegistry::builtin().stating_tenants();
        let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
        InProcess::new(applied.expect("the document validates"))
    };
    let members = PublishedList::new(pool(2));
    let decided = |engine: &InProcess| {
        let facts = RequestFacts {
            model: MODEL,
            ..RequestFacts::default()
        };
        let maker = Hands(Request::of(b"plain", facts), members.lent());
        engine.decide_at(&maker, Instant::now).expect("a decision")
    };
    let free = turning(json!({}));
    assert!(matches!(decided(&free), Decided::Alone(_)), "one pick");
    let bounded = turning(json!({ "*": { "max_priority": -1 } }));
    assert!(matches!(decided(&bounded), Decided::Whole(..)), "made");
    assert_eq!(cut(&bounded), 1, "cut from zero to the star's band");
}

/// A controller's frame is cut where its request is made, at the entry
/// that its deciding thread calls: the decision is made under the profile
/// that the cut band resolves to. A frame that hands back a ticket is no
/// first decision: it is cut too, and it counts nothing.
#[test]
fn a_controllers_frame_is_cut_at_its_entry_and_a_tickets_counts_nothing() {
    let engine = hosted("count-only");
    let members = PublishedList::new(pool(2));
    let under = |tenant: &'static str, priority: i32, ticket: Option<u64>| {
        let facts = RequestFacts {
            model: MODEL,
            tenant: Identity::plain(tenant),
            priority,
            ..RequestFacts::default()
        };
        let asker = Asker {
            ticket,
            wait_left: None,
            minted_under: 0,
            holds: true,
            gateway: GatewayId(7),
            body_tokens: 0,
        };
        let maker = Hands(Request::of(b"frame", facts), members.lent());
        let (document, now) = (engine.in_force(), Instant::now());
        let front = engine.under(&document);
        let decided = front.decide_without_lease_beside(&maker, Some(&asker), now, None);
        decided.expect("a decision").0.trace().made_under()
    };
    // A band under its tenant's cap stands: the bands under zero.
    let low = under("free", -50, None);
    assert_eq!(cut(engine), 0, "a band that no bound cuts");
    assert_ne!(under("free", 9, None), low, "the bands from 6 up");
    assert_eq!(under("acme", 9, None), low, "cut to its tenant's highest");
    assert_eq!(cut(engine), 1);
    assert_eq!(
        under("acme", 9, Some(7)),
        low,
        "a ticket's frame is cut too"
    );
    assert_eq!(cut(engine), 1, "and counts nothing");
}

/// The count is the engine's own, for its life. A later document that
/// writes no `tenants` and still matches by priority holds every request
/// at the table's default, and counts the cut. Under one that neither
/// states a priority nor reads one no band is cut and the page shows no
/// such family. Under one that writes the section again the count goes on.
#[test]
fn the_count_goes_on_across_documents_and_shows_where_a_priority_is_read() {
    let engine = hosted("count-only");
    let members = PublishedList::new(pool(2));
    let placed = || {
        let request = PlaceRequest {
            priority: 9,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request).expect("a placement").profile
    };
    assert_eq!((placed(), cut(engine)), ("rest", 1));
    let unwritten = applied(2, "count-only", json!({}));
    engine
        .apply(unwritten)
        .expect("a number above the standing");
    assert_eq!((placed(), cut(engine)), ("rest", 2), "held at the default");
    let mut plain = PolicySpec::preset("round_robin").expect("a built-in preset");
    plain.generation = 3;
    let plain = AppliedSpec::validate(&plain).expect("the preset validates");
    engine.apply(plain).expect("a number above the standing");
    placed();
    assert!(!page(engine).contains(FAMILY), "{}", page(engine));
    let bounded = applied(4, "count-only", bounds());
    engine.apply(bounded).expect("a number above the standing");
    assert_eq!(cut(engine), 2, "the count of before");
    assert_eq!((placed(), cut(engine)), ("rest", 3));
}
