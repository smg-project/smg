//! `InProcess::render_series` appends to the gateway's existing page.
//! The engine keeps the host count and apply counters across specs. The host gauge
//! appears once after any admission families and before the spec families.

use std::{
    num::NonZeroU32,
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{identity::basic::Worker, test_support::ready_worker, worker::WorkerStatus};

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

const EARLIER: &str = "# TYPE an_earlier_family counter\nan_earlier_family 1\n";

const CUT_THEN_REQUESTS: &str = "\
    # HELP smg_policy_tenant_priority_cut_total Requests whose stated priority band was cut to \
    their tenant's highest.\n\
    # TYPE smg_policy_tenant_priority_cut_total counter\n\
    smg_policy_tenant_priority_cut_total 0\n\
    # HELP smg_policy_admission_requests_total Requests of a held band by their first answer.\n";

/// When enabled, `batch` uses the default `count-only` mode for all negative priorities.
/// Its limit is two sends per worker.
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

fn admitted_under(number: u64, mode: &str) -> AppliedSpec {
    let every = json!([{ "priority": -1, "size": 8, "timeout_ms": 1000 }]);
    banded_under(number, mode, every)
}

/// These queues cover all negative priorities and share eight slots.
/// The load limit allows one send per worker.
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

fn holding() -> &'static InProcess {
    Box::leak(Box::new(InProcess::new(admitted_under(1, "enforce"))))
}

fn appended(engine: &InProcess) -> String {
    let mut page = String::from(EARLIER);
    engine.render_series(&mut page);
    assert!(page.starts_with(EARLIER), "{page}");
    page.split_off(EARLIER.len())
}

fn times(text: &str, row: &str) -> usize {
    text.lines().filter(|line| *line == row).count()
}

fn spec_rows(number: u64, applied: u64, rejected: u64) -> [String; 3] {
    [
        format!("smg_policy_spec_generation {number}"),
        format!(r#"smg_policy_spec_apply_total{{result="applied"}} {applied}"#),
        format!(r#"smg_policy_spec_apply_total{{result="rejected"}} {rejected}"#),
    ]
}

/// Generation defaults to 0 for an unnumbered spec and 1 for the preset. Startup counts as applied.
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
         # HELP smg_policy_session_table_full_total Keyed decisions a full session table turned away at lookup.\n\
         # TYPE smg_policy_session_table_full_total counter\n\
         smg_policy_session_table_full_total 0\n\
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

/// A keeper's word dates the two gauges of a host's controller, and an engine no keeper
/// told writes neither. The seconds with no session count from the keeper's start and
/// from each session's end, and read 0 while a session stands. The list's age counts
/// from its last write, and has no row ahead of the first.
#[cfg(feature = "follower")]
#[tokio::test(start_paused = true)]
async fn a_keepers_word_dates_the_two_gauges_of_its_controller() {
    let engine = engine(false);
    let gauges = || {
        let page = appended(engine);
        let families = [
            "smg_policy_without_controller_seconds",
            "smg_policy_worker_list_age_seconds",
        ];
        families.map(|family| {
            let row = page
                .lines()
                .find_map(|line| line.strip_prefix(family)?.strip_prefix(' '));
            let typed = times(&page, &format!("# TYPE {family} gauge"));
            assert_eq!(typed, usize::from(row.is_some()), "{page}");
            row.map(|seconds| seconds.parse::<f64>().expect("a gauge's seconds"))
        })
    };
    assert_eq!(gauges(), [None, None], "no keeper told the engine");

    engine.link_keeper_started();
    tokio::time::advance(Duration::from_secs(90)).await;
    assert_eq!(gauges(), [Some(90.0), None], "from the keeper's start");

    let session = engine.controller_session_started();
    engine.list_written();
    tokio::time::advance(Duration::from_secs(40)).await;
    assert_eq!(gauges(), [Some(0.0), Some(40.0)], "a session stands");

    engine.controller_session_ended(session);
    tokio::time::advance(Duration::from_millis(1500)).await;
    assert_eq!(gauges(), [Some(1.5), Some(41.5)], "from the session's end");

    let older = engine.controller_session_started();
    let newer = engine.controller_session_started();
    engine.controller_session_ended(older);
    tokio::time::advance(Duration::from_secs(1)).await;
    assert_eq!(gauges()[0], Some(0.0), "the newer session stands");
    engine.controller_session_ended(newer);
    tokio::time::advance(Duration::from_secs(2)).await;
    assert_eq!(gauges()[0], Some(2.0), "from the newer session's end");
}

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

/// The load limit brings in the priority cut counter even before the first request.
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
    // The cut, the admission's four, the hosts' two, the session table counter and the spec's two.
    assert_eq!(told.matches("# TYPE ").count(), 10, "{told}");
    assert!(!told.contains("smg_policy_admission_load_limit_"), "{told}");
}

/// One send uses a quarter of the two workers' combined limit. Priority -100 is below the cap.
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
    // The cut, the admission's seven, the hosts' two, the session table counter and the spec's two.
    assert_eq!(told.matches("# TYPE ").count(), 13, "{told}");
    drop(placement);
}

/// Each ended ticket contributes one wait, here within the last finite histogram bound.
#[tokio::test]
async fn a_page_shows_the_tickets_of_an_admission_that_holds_requests() {
    let engine = holding();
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

/// With ageing enabled, each band the admission holds gets an `aged` row, even without a threshold.
#[tokio::test]
async fn a_page_shows_a_starved_tickets_turn_as_aged() {
    // Only priority -100 ages here.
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

    // Free one slot after the threshold so the starved ticket precedes the higher priority.
    // Release the first placement because round-robin returns to that worker next.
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

/// Here the same admission name keeps its counts. Request rows follow the new mode.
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

#[test]
fn a_full_session_table_counts_turned_away_keys_in_the_rendered_series() {
    let manual = |generation: u64| {
        let mut document = PolicySpec::preset("manual").expect("a built-in preset");
        document.generation = generation;
        AppliedSpec::validate_in(&document, &StageRegistry::builtin(), &[])
            .expect("the document validates")
    };
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(manual(1))));
    let full_row = |count: u64| format!("smg_policy_session_table_full_total {count}");
    let assert_full = |count: u64| {
        let told = appended(engine);
        assert_eq!(
            times(&told, &full_row(count)),
            1,
            "expected {}: {told}",
            full_row(count)
        );
    };

    // Emitted at 0 from the first scrape before any refusal.
    assert_full(0);

    let list: Arc<[Arc<dyn Worker>]> = (0..2).map(|at| ready_worker(&url(at), MODEL)).collect();
    let members = PublishedList::new(list);
    let place = |key: &str, workers: &PublishedList| -> Result<String, Unplaced> {
        let headers = [("x-smg-routing-key", key)];
        let request = PlaceRequest {
            headers: &headers,
            ..PlaceRequest::of(MODEL, WorkerLists::Single(workers.lent()))
        };
        let mut placed = engine.place(&request)?;
        let worker_url = placed.worker.url().to_owned();
        placed.sent(Side::Single);
        Ok(worker_url)
    };

    // Pin a held key, then fill the table to its bound with one last key.
    let held_worker = place("talk-held", &members).expect("held key places");

    engine.standing_spec().engine().sessions().one_room_left();
    let _ = place("talk-last", &members).expect("last key places");
    assert_full(0);

    // The held key keeps its pin and is not counted as turned away.
    let again = place("talk-held", &members).expect("held key stays pinned");
    assert_eq!(again, held_worker);
    assert_full(0);

    // A new key on a full table is placed without refusal and counted once.
    let fresh = place("talk-new", &members).expect("new key is placed without a pin");
    assert!(!fresh.is_empty());
    assert_full(1);

    // Another new key increments the counter again.
    let _ = place("talk-new-2", &members).expect("second new key is placed");
    assert_full(2);

    // A decision shed before lookup (all workers unhealthy under `manual`) is not counted.
    let empty_worker = ready_worker(&url(9), MODEL);
    empty_worker.set_status(WorkerStatus::NotReady);
    let unhealthy = PublishedList::new(Arc::from([empty_worker]));
    assert!(matches!(
        place("talk-shed-early", &unhealthy),
        Err(Unplaced::Shed { .. })
    ));
    assert_full(2);

    // The counter survives spec changes, and a decision that reaches lookup before shedding counts.
    let kept = {
        let mut document = PolicySpec::preset("consistent_hashing").expect("a built-in preset");
        document.generation = 2;
        document.sessions.insert(
            "sticky".to_owned(),
            serde_json::from_value(json!({
                "assignment": "delegate",
                "inflight_cap": 65535
            }))
            .expect("a valid sessions rule"),
        );
        document.bindings[0].sessions = Some("sticky".to_owned());
        AppliedSpec::validate_in(&document, &StageRegistry::builtin(), &[])
            .expect("the document validates")
    };
    engine.apply(kept).expect("a higher generation");
    assert_full(2);
    assert!(matches!(
        place("talk-shed-after-lookup", &unhealthy),
        Err(Unplaced::Shed { .. })
    ));
    assert_full(3);
}

#[test]
fn a_full_session_table_counts_both_covered_pair_sides_and_a_decode_call() {
    use crate::{
        document::spec::DecodePick,
        engine::{PairAdmission, PairLists, PartnerClasses},
    };

    #[derive(Debug)]
    struct Open;
    impl PairAdmission for Open {
        fn has_capacity(&self, _: usize) -> bool {
            true
        }

        fn has_room(&self, _: usize) -> bool {
            true
        }
    }

    let mut document = PolicySpec::pair_presets("manual", "manual").expect("presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    let manual = PolicySpec::preset("manual").expect("a built-in preset");
    document.set_rule(0, manual.rule(0).cloned());
    let applied = AppliedSpec::validate_in(&document, &StageRegistry::builtin(), &[])
        .expect("the document validates");
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let assert_full = |count: u64| {
        let told = appended(engine);
        let row = format!("smg_policy_session_table_full_total {count}");
        assert_eq!(times(&told, &row), 1, "expected {row}: {told}");
    };

    let prefills = PublishedList::new(Arc::from([ready_worker(&url(0), MODEL)]));
    let decodes = PublishedList::new(Arc::from([ready_worker(&url(1), MODEL)]));
    let classes = PartnerClasses::number(1, [&[0][..]]);
    let pair = PairLists::of(prefills.lent(), decodes.lent(), &classes, &Open);

    // Fill the table to its bound: the prefill side takes the last slot, decode is turned away once.
    engine.standing_spec().engine().sessions().one_room_left();
    let fill_headers = [("x-smg-routing-key", "talk-fill")];
    let fill_request = PlaceRequest {
        headers: &fill_headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut filled = engine.place(&fill_request).expect("fill pair places");
    filled.sent(Side::Prefill);
    filled.sent(Side::Decode);
    drop(filled);
    assert_full(1);

    // On a full table a pair counts both covered sides, and a decode call counts the decode side again.
    let headers = [("x-smg-routing-key", "talk-pair")];
    let request = PlaceRequest {
        decode_again: true,
        headers: &headers,
        ..PlaceRequest::of(MODEL, WorkerLists::Pair(pair))
    };
    let mut placement = engine.place(&request).expect("full pair places");
    assert_full(3);
    placement.sent(Side::Prefill);
    placement
        .decode_again(&request)
        .expect("decode call places");
    assert_full(4);
}
