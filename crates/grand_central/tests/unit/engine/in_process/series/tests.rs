//! The cases of the engine's series at the door of a gateway's own
//! process: what `InProcess::render_series` appends to a page under a
//! document that turns an admission on, and under one that turns none on,
//! and the spec's two families behind them.
//! The text's own cases stand with its writer
//! (tests/unit/engine/framework/series), and the cases of what an
//! admission counts with the admission step
//! (tests/unit/engine/in_process/admitted).

use std::{
    num::NonZeroU32,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{identity::basic::Worker, test_support::ready_worker};

use crate::{
    document::spec::{Admission, AppliedSpec, PolicySpec},
    engine::{
        in_process::{
            lists::PublishedList,
            task::tests::{url, MODEL},
            InProcess, WorkerLists,
        },
        DecisionEngine, PlaceRequest, Ticket, Turn, Unplaced,
    },
    stages::registry::StageRegistry,
    tracking::lease::{ReleaseReason, Side},
};

/// What stood on a page ahead of the engine's text in these cases.
const EARLIER: &str = "# TYPE an_earlier_family counter\nan_earlier_family 1\n";

/// The cut count at zero, followed by the admission's first family.
const CUT_THEN_REQUESTS: &str = "\
    # HELP smg_policy_tenant_priority_cut_total Requests whose stated priority band was cut to \
    their tenant's highest.\n\
    # TYPE smg_policy_tenant_priority_cut_total counter\n\
    smg_policy_tenant_priority_cut_total 0\n\
    # HELP smg_policy_admission_requests_total Requests of a held band by their first answer.\n";

/// The engine of the stock round-robin document. Where `admitting` says
/// so its one binding names the admission `batch`, which holds every band
/// under zero by one load limit, two sends a worker, under `count-only`.
fn engine(admitting: bool) -> &'static InProcess {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    if admitting {
        let written = json!({
            "load_limits": { "single": [{ "limit": 2, "metrics": [{ "name": "sent.requests" }] }] },
            "scheduler": {
                "retry_after_s": { "min": 1, "max": 2 },
                "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }],
            },
        });
        let admission: Admission = serde_json::from_value(written).expect("a well-formed one");
        document.admissions.insert("batch".to_owned(), admission);
        document.bindings[0].admission = Some("batch".to_owned());
    }
    let catalog = StageRegistry::builtin();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    Box::leak(Box::new(InProcess::new(
        applied.expect("the document validates"),
    )))
}

/// The stock round-robin document under the generation `number`, as a
/// host validates it that holds requests. Its one binding names the
/// admission `batch`: on, under `mode`, holding every band under zero by
/// one load limit, one send a worker, and at most eight tickets.
fn admitted_under(number: u64, mode: &str) -> AppliedSpec {
    let every = json!([{ "priority": -1, "size": 8, "timeout_ms": 1000 }]);
    banded_under(number, mode, every)
}

/// [`admitted_under`], with the queues `queues` under the admission's
/// scheduler: together they hold every band under zero, and at most eight
/// tickets.
fn banded_under(number: u64, mode: &str, queues: Value) -> AppliedSpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    let written = json!({
        "load_limits": { "single": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "mode": mode,
            "retry_after_s": { "min": 1, "max": 2 },
            "size": 8,
            "queues": queues,
        },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed one");
    document.generation = number;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some("batch".to_owned());
    let catalog = StageRegistry::builtin().holding_requests();
    let applied = AppliedSpec::validate_in(&document, &catalog, &[]);
    applied.expect("the document validates")
}

/// The engine of such a document under `enforce`, as its host holds it.
fn holding() -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(admitted_under(1, "enforce"))))
}

/// What `engine` appends to a page that holds [`EARLIER`]: what stood
/// there stands, in every case.
fn appended(engine: &InProcess) -> String {
    let mut page = String::from(EARLIER);
    engine.render_series(&mut page);
    assert!(page.starts_with(EARLIER), "{page}");
    page.split_off(EARLIER.len())
}

/// How many rows of `text` read `row`.
fn times(text: &str, row: &str) -> usize {
    text.lines().filter(|line| *line == row).count()
}

/// The rows of the spec's two families, as a page shows an engine that
/// runs the generation `number` and counted `applied` documents put in
/// force and `rejected` refused.
fn spec_rows(number: u64, applied: u64, rejected: u64) -> [String; 3] {
    [
        format!("smg_policy_spec_generation {number}"),
        format!(r#"smg_policy_spec_apply_total{{result="applied"}} {applied}"#),
        format!(r#"smg_policy_spec_apply_total{{result="rejected"}} {rejected}"#),
    ]
}

/// The stock preset leaves priorities and admissions unused. Its page
/// gains the count of hosts and the spec's two families, and nothing
/// else, to the byte: no count while the host stated none, the number
/// of the document the engine started under, one document put in force,
/// and no refusal. A stock preset states the number 1. A document that
/// states no generation runs under 0, and the gauge reads 0 for it.
#[test]
fn a_page_gains_the_count_of_hosts_and_the_specs_two_families_with_no_admission_on() {
    let mut unnumbered = PolicySpec::preset("round_robin").expect("a built-in preset");
    unnumbered.generation = 0;
    let applied = AppliedSpec::validate_in(&unnumbered, &StageRegistry::builtin(), &[]);
    let started = InProcess::new(applied.expect("the document validates"));
    let told = appended(&started);
    for row in &spec_rows(0, 1, 0) {
        assert_eq!(times(&told, row), 1, "{row}: {told}");
    }

    let [number, applied, rejected] = spec_rows(1, 1, 0);
    let told = format!(
        "# HELP smg_policy_hosts Hosts deciding alone under the policy spec, as last stated to the engine (0: none stated).\n\
         # TYPE smg_policy_hosts gauge\n\
         smg_policy_hosts 0\n\
         # HELP smg_policy_hosts_wait_seconds How long the policy spec in force waited, or has waited so far, for a first count of hosts (0: it never waited).\n\
         # TYPE smg_policy_hosts_wait_seconds gauge\n\
         smg_policy_hosts_wait_seconds 0\n\
         # HELP smg_policy_spec_generation The generation of the policy spec the engine runs.\n\
         # TYPE smg_policy_spec_generation gauge\n\
         {number}\n\
         # HELP smg_policy_spec_apply_total Policy spec documents handed to the engine, by result (applied, rejected).\n\
         # TYPE smg_policy_spec_apply_total counter\n\
         {applied}\n\
         {rejected}\n"
    );
    assert_eq!(appended(engine(false)), told);
}

/// The count of hosts is the engine's own: the gauge reads the count its
/// host stated last, under any document and across the documents put in
/// force, and stands once, behind the admission's families and ahead of
/// the spec's two.
#[test]
fn the_gauge_of_hosts_reads_the_count_stated_last() {
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(admitted_under(1, "count-only"))));
    let row = |engine: &InProcess| {
        let told = appended(engine);
        assert_eq!(told.matches("# TYPE smg_policy_hosts gauge").count(), 1);
        let (hosts, spec) = (
            told.find("# HELP smg_policy_hosts "),
            told.find("# HELP smg_policy_spec_generation "),
        );
        let admissions = told.rfind("# TYPE smg_policy_admission_");
        assert!(admissions < hosts && hosts < spec, "{told}");
        let mut rows = told
            .lines()
            .filter(|row| row.starts_with("smg_policy_hosts "));
        let row = rows.next().expect("the gauge's row").to_owned();
        assert_eq!(rows.next(), None, "one row");
        row
    };
    assert_eq!(row(engine), "smg_policy_hosts 0");
    for hosts in [3_u32, 1, 12] {
        engine.set_hosts(NonZeroU32::new(hosts).expect("a count above zero"));
        assert_eq!(row(engine), format!("smg_policy_hosts {hosts}"));
    }
    let next = engine.apply(admitted_under(2, "count-only"));
    next.expect("a number above the standing one");
    assert_eq!(row(engine), "smg_policy_hosts 12");
}

/// A document the engine puts in force moves the gauge to its number and
/// counts one more applied. One the engine refuses, its number not above
/// the standing one, counts one refusal and moves nothing. The two counts
/// are the engine's own: they go on across the documents put in force.
/// The spec's two families stand once each, behind the admission's.
#[test]
fn an_apply_moves_the_gauge_and_a_refused_one_counts_a_refusal_alone() {
    let engine: &'static InProcess =
        Box::leak(Box::new(InProcess::new(admitted_under(3, "count-only"))));
    let shows = |rows: [String; 3]| {
        let told = appended(engine);
        for row in &rows {
            assert_eq!(times(&told, row), 1, "{row}: {told}");
        }
        told
    };
    shows(spec_rows(3, 1, 0));

    let next = engine.apply(admitted_under(7, "count-only"));
    next.expect("a number above the standing one");
    shows(spec_rows(7, 2, 0));

    let again = engine.apply(admitted_under(7, "enforce"));
    again.expect_err("the standing number again");
    let under = engine.apply(admitted_under(5, "enforce"));
    under.expect_err("a number under the standing one");
    let told = shows(spec_rows(7, 2, 2));

    for family in ["smg_policy_spec_generation", "smg_policy_spec_apply_total"] {
        let head = format!("# TYPE {family} ");
        assert_eq!(told.matches(&head).count(), 1, "{family}: {told}");
    }
    let admissions = told.rfind("# TYPE smg_policy_admission_");
    let spec = told.find("# HELP smg_policy_spec_generation ");
    assert!(admissions.is_some() && admissions < spec, "{told}");
}

/// An admission that is on shows its rows from the first page, ahead of
/// any request: the counts of each band it holds, at zero, and the three
/// families of its tickets, at zero. The admission has a load limit, so
/// the cut count stands at zero ahead of its four families.
#[test]
fn an_admission_that_is_on_shows_its_rows_ahead_of_any_request() {
    let told = appended(engine(true));
    assert!(told.starts_with(CUT_THEN_REQUESTS), "{told}");
    for row in [
        r#"smg_policy_admission_requests_total{admission="batch",band="-100",result="passed"} 0"#,
        r#"smg_policy_admission_requests_total{admission="batch",band="other",result="would-hold"} 0"#,
        r#"smg_policy_admission_tickets_total{admission="batch",band="-100",end="turn"} 0"#,
        r#"smg_policy_admission_held{admission="batch"} 0"#,
        r#"smg_policy_admission_wait_seconds_count{admission="batch"} 0"#,
    ] {
        assert_eq!(times(&told, row), 1, "{row}: {told}");
    }
    // The cut, the admission's four, the hosts' two and the spec's two.
    assert_eq!(told.matches("# TYPE ").count(), 9, "{told}");
    assert!(!told.contains("smg_policy_admission_load_limit_"), "{told}");
}

/// What the engine counted is what its page shows. Behind one request of
/// a held band that was sent, the band's count of the requests that
/// passed reads one, and the load limit of the request's model shows its use
/// over the ceiling of its two workers, and those workers. The request's
/// band is under the cap, so the cut count still reads zero.
#[test]
fn a_page_shows_what_the_engine_counted() {
    let engine = engine(true);
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(|at| ready_worker(&url(at), MODEL)).collect();
    let members = PublishedList::new(list);
    let request = PlaceRequest {
        priority: -100,
        ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
    };
    let mut placement = engine.place(&request).expect("a placement");
    placement.sent(Side::Single);
    let told = appended(engine);
    assert!(told.starts_with(CUT_THEN_REQUESTS), "{told}");
    let labels = format!(r#"{{admission="batch",model="{MODEL}",role="single",load_limit="0"}}"#);
    for row in [
        r#"smg_policy_admission_requests_total{admission="batch",band="-100",result="passed"} 1"#,
        &format!("smg_policy_admission_load_limit_use_ratio{labels} 0.25"),
        &format!("smg_policy_admission_load_limit_workers{labels} 2"),
        &format!("smg_policy_admission_load_limit_workers_without_window{labels} 0"),
    ] {
        assert_eq!(times(&told, row), 1, "{row}: {told}");
    }
    // The cut, the admission's seven, the hosts' two and the spec's two.
    assert_eq!(told.matches("# TYPE ").count(), 12, "{told}");
    drop(placement);
}

/// Under an admission that holds requests the page shows its tickets as
/// the engine counts them. A request with no room takes a ticket: the
/// page shows it held, and no end. A ticket its host gives up is held no
/// more, and counts as its client's. A ticket whose turn came is held no
/// more either, and counts as a turn once its request is placed with it.
/// On each page the count of the waits is the sum of the tickets' rows:
/// one wait a ticket that ended, under the last of the bounds.
#[tokio::test]
async fn a_page_shows_the_tickets_of_an_admission_that_holds_requests() {
    let engine = holding();
    // Two workers of one send each: the load limit's ceiling is two.
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(|at| ready_worker(&url(at), MODEL)).collect();
    let members = PublishedList::new(list);
    let place = |ticket: Option<Ticket>| {
        let request = PlaceRequest {
            priority: -100,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place(None).expect("room")).collect();
    let held = |_| {
        let waits = place(None).map(|_| ());
        let Err(Unplaced::Held(ticket)) = waits else {
            panic!("the load limit is full: {waits:?}");
        };
        ticket
    };
    let [left, turned] = [0, 1].map(held);
    // The page of `held` tickets held, behind `client` given up and `turn`
    // turns taken up.
    let shows = |held: u64, client: u64, turn: u64| {
        let told = appended(engine);
        let ended = client + turn;
        let labels = r#"{admission="batch",band="-100","#;
        for row in [
            format!(r#"smg_policy_admission_held{{admission="batch"}} {held}"#),
            format!(r#"smg_policy_admission_tickets_total{labels}end="client"}} {client}"#),
            format!(r#"smg_policy_admission_tickets_total{labels}end="turn"}} {turn}"#),
            format!(r#"smg_policy_admission_requests_total{labels}result="held"}} 2"#),
            format!(r#"smg_policy_admission_wait_seconds_count{{admission="batch"}} {ended}"#),
            format!(
                r#"smg_policy_admission_wait_seconds_bucket{{admission="batch",le="3600"}} {ended}"#
            ),
            format!(
                r#"smg_policy_admission_wait_seconds_bucket{{admission="batch",le="+Inf"}} {ended}"#
            ),
        ] {
            assert_eq!(times(&told, &row), 1, "{row}: {told}");
        }
        let tickets = |row: &&str| row.starts_with("smg_policy_admission_tickets_total{");
        let count = |row: &str| row.rsplit(' ').next().and_then(|count| count.parse().ok());
        let rows: Vec<u64> = told.lines().filter(tickets).filter_map(count).collect();
        assert_eq!(rows.len(), 10, "two bands under five ends: {told}");
        assert_eq!(rows.iter().sum::<u64>(), ended, "one wait an end: {told}");
    };
    shows(2, 0, 0);
    engine.give_up(left, ReleaseReason::ClientGone);
    shows(1, 1, 0);

    drop(fitted);
    engine.sweep(Instant::now());
    assert_eq!(engine.turn(turned).await, Turn::Now);
    // A turn that stands is held no more, and is no end yet.
    shows(0, 1, 0);
    let placed = place(Some(turned)).expect("its turn came");
    shows(0, 1, 1);
    drop(placed);
}

/// A queue that states a threshold ages its band, from the
/// document to the page. A ticket of that band that waited the threshold
/// is starved: where room opens for one, it takes its turn ahead of a
/// higher band's ticket. Once its request is placed with it, the page
/// shows it under the end `aged`, and under no turn. Such an admission
/// shows that end for each band it holds: two bands under six ends.
#[tokio::test]
async fn a_page_shows_a_starved_tickets_turn_as_aged() {
    // The queue of band -100 ages. The two beside it hold the other bands
    // under zero, and neither ages.
    let queues = json!([
        { "priority": -101, "size": 8, "timeout_ms": 1000 },
        {
            "priority": -100,
            "size": 8,
            "timeout_ms": 1000,
            "starvation_threshold_ms": 1,
        },
        { "priority": -1, "size": 8, "timeout_ms": 1000 },
    ]);
    let ageing = banded_under(1, "enforce", queues);
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(ageing)));
    // Two workers of one send each: the load limit's ceiling is two.
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(|at| ready_worker(&url(at), MODEL)).collect();
    let members = PublishedList::new(list);
    let place = |priority: i32, ticket: Option<Ticket>| {
        let request = PlaceRequest {
            priority,
            ticket,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request)
    };
    let mut fitted: Vec<_> = (0..2).map(|_| place(-100, None).expect("room")).collect();
    let held = |priority: i32| {
        let waits = place(priority, None).map(|_| ());
        let Err(Unplaced::Held(ticket)) = waits else {
            panic!("the load limit is full: {waits:?}");
        };
        ticket
    };
    let low = held(-100);
    held(-50);

    // The low band's ticket waits past its threshold. Then room opens for
    // one: the wake behind the give-up finds that ticket starved. The
    // profile places by turns, so the request behind the first two goes
    // where the first went: the first is the one given up, and the higher
    // band's ticket waits on.
    tokio::time::sleep(Duration::from_millis(2)).await;
    drop(fitted.remove(0));
    assert_eq!(engine.turn(low).await, Turn::Now);
    let placed = place(-100, Some(low)).expect("its turn came");

    let told = appended(engine);
    let labels = r#"{admission="batch",band="-100","#;
    for row in [
        format!(r#"smg_policy_admission_tickets_total{labels}end="aged"}} 1"#),
        format!(r#"smg_policy_admission_tickets_total{labels}end="turn"}} 0"#),
        r#"smg_policy_admission_held{admission="batch"} 1"#.to_owned(),
        r#"smg_policy_admission_wait_seconds_count{admission="batch"} 1"#.to_owned(),
    ] {
        assert_eq!(times(&told, &row), 1, "{row}: {told}");
    }
    let tickets = |row: &&str| row.starts_with("smg_policy_admission_tickets_total{");
    let rows = told.lines().filter(tickets).count();
    assert_eq!(rows, 12, "two bands under six ends: {told}");
    drop((placed, fitted));
}

/// A spec that turns an admission from `enforce` to `count-only` ends its
/// hold: the ticket it held gets its turn at the push. The name keeps its
/// counts, so the page of the later spec shows that ticket as a `turn`
/// with its wait, and none held. The requests' rows are the later mode's.
#[test]
fn a_push_to_count_only_shows_the_ticket_it_frees_as_a_turn() {
    let engine = holding();
    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(|at| ready_worker(&url(at), MODEL)).collect();
    let members = PublishedList::new(list);
    let place = || {
        let request = PlaceRequest {
            priority: -100,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(members.lent()))
        };
        engine.place(&request)
    };
    let fitted: Vec<_> = (0..2).map(|_| place().expect("room")).collect();
    let waits = place().map(|_| ());
    assert!(matches!(waits, Err(Unplaced::Held(_))), "{waits:?}");
    let held = r#"smg_policy_admission_held{admission="batch"}"#;
    assert_eq!(times(&appended(engine), &format!("{held} 1")), 1);

    let logged = admitted_under(2, "count-only");
    engine.apply(logged).expect("a number above the standing");
    let told = appended(engine);
    let labels = r#"{admission="batch",band="-100","#;
    for row in [
        format!("{held} 0"),
        format!(r#"smg_policy_admission_tickets_total{labels}end="turn"}} 1"#),
        r#"smg_policy_admission_wait_seconds_count{admission="batch"} 1"#.to_owned(),
        format!(r#"smg_policy_admission_requests_total{labels}result="would-hold"}} 0"#),
    ] {
        assert_eq!(times(&told, &row), 1, "{row}: {told}");
    }
    assert!(!told.contains(r#"result="held""#), "{told}");
    drop(fitted);
}
