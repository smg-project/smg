use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};

use axum::{
    body::{to_bytes, Body},
    http::{Request, StatusCode},
};
use tower::ServiceExt;

use super::{router, Admin, VERSION};
use crate::{
    document::{AppliedSpec, PolicySpec},
    engine::{decision::ShadowKind, view::Role},
    service::controller::{
        decision_slots::tests::{admitted::admitting, holder},
        metrics::{
            tests::{count_shadows, shadowed},
            LoadTotals, Metrics,
        },
        readiness::{tests::fenced, Phase},
        Controller,
    },
    stages::registry::StageRegistry,
    store::{MemoryStore, Registrant, WorkerFacts},
};

async fn get(app: axum::Router, path: &str) -> (StatusCode, String, String) {
    let response = app
        .oneshot(Request::get(path).body(Body::empty()).expect("a request"))
        .await
        .expect("a response");
    let status = response.status();
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_owned();
    let body = to_bytes(response.into_body(), 1 << 20)
        .await
        .expect("a body");
    (
        status,
        content_type,
        String::from_utf8_lossy(&body).into_owned(),
    )
}

#[tokio::test]
async fn the_probes_follow_the_state_and_liveness_never_fails() {
    let (mut elector, phase, _steps, reader) = fenced();
    let metrics = Metrics::new();
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(metrics),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::new(MemoryStore::new()),
        outside: Arc::new(|| [0; 2]),
    });

    let (status, _, body) = get(app.clone(), "/readiness").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, r#"{"status":"not ready","reason":"starting"}"#);

    // Serving behind a closed fence: ready, and a follower.
    phase.send_replace(Phase::Serving);
    let (status, content_type, body) = get(app.clone(), "/readiness").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "application/json");
    assert_eq!(body, r#"{"status":"ready","role":"follower"}"#);
    let (_, _, scrape) = get(app.clone(), "/metrics").await;
    assert!(scrape.contains("smg_grand_central_state{state=\"follower\"} 1"));
    assert!(scrape.contains("smg_grand_central_state{state=\"leader\"} 0"));

    // The candidate, alone over its own lease, takes it and leads: the
    // probe and the gauge say leader with no message between the
    // election and the admin listener.
    elector.lead_at(Instant::now());
    let (status, _, body) = get(app.clone(), "/readiness").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body, r#"{"status":"ready","role":"leader"}"#);
    let (_, _, scrape) = get(app.clone(), "/metrics").await;
    assert!(scrape.contains("smg_grand_central_state{state=\"leader\"} 1"));
    assert!(scrape.contains("smg_grand_central_state{state=\"follower\"} 0"));

    phase.send_replace(Phase::Draining);
    let (status, _, body) = get(app.clone(), "/readiness").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body, r#"{"status":"not ready","reason":"draining"}"#);

    for path in ["/liveness", "/health"] {
        let (status, _, body) = get(app.clone(), path).await;
        assert_eq!((status, body.as_str()), (StatusCode::OK, "OK"), "{path}");
    }
}

#[tokio::test]
async fn version_and_metrics_render_the_controllers_own() {
    let (_elector, _phase, _steps, reader) = fenced();
    let metrics = Metrics::new();
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(metrics),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::new(MemoryStore::new()),
        outside: Arc::new(|| [0; 2]),
    });

    let (status, content_type, body) = get(app.clone(), "/version").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "application/json");
    let parsed: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(parsed["name"], VERSION.name);
    assert_eq!(parsed["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(parsed["protocol"], "smg.policy.v1");

    let (status, content_type, body) = get(app.clone(), "/metrics").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "text/plain; version=0.0.4; charset=utf-8");
    assert!(body.contains("smg_grand_central_state{state=\"starting\"} 1"));
    assert!(body.contains("smg_grand_central_start_time_seconds "));
    assert!(body.contains("smg_grand_central_load_polls_total{mode=\"poll\"} 0"));

    let (status, _, _) = get(app, "/nowhere").await;
    assert_eq!(status, StatusCode::NOT_FOUND);
}

#[tokio::test]
async fn the_scrape_reads_the_stores_counts_at_each_render() {
    let (_elector, _phase, _steps, reader) = fenced();
    let store = Arc::new(MemoryStore::new());
    // The holder of the worker objects counts its rows outside the lists.
    let objects = holder(&store);
    let rows = Arc::clone(&objects);
    let lists = Arc::clone(&store);
    // What the load monitor's reader answers for the flips: the case
    // moves it.
    let flips = Arc::new(AtomicU64::new(0));
    let read = Arc::clone(&flips);
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(Metrics::new()),
        loads: Arc::new(move || LoadTotals {
            overload_flips: read.load(Ordering::Relaxed),
            ..LoadTotals::default()
        }),
        decides: Arc::default(),
        store: Arc::clone(&store),
        outside: Arc::new(move || lists.deciding(|world| rows.outside(world.spec().lists()))),
    });
    let mut document = PolicySpec::preset("round_robin").expect("a preset of this build");
    document.generation = 1;
    document.view.engines = vec!["alpha".to_owned()];
    document.view.zones = vec!["east".to_owned()];
    let lists = AppliedSpec::validate(&document).expect("the document validates");
    store.apply(lists).expect("applied");
    let member = |key: &str, engine: &str, zone: &str| WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: ["m".to_owned()].into_iter().collect(),
        dp_size: 1,
        engine_kind: engine.to_owned(),
        zone: Some(zone.to_owned()),
        ..WorkerFacts::default()
    };

    let join = |facts: WorkerFacts| {
        let written = objects.upsert(&store, facts, Registrant::Control);
        written.expect("the store takes the write");
    };
    join(member("listed", "alpha", "east"));
    let (_, _, body) = get(app.clone(), "/metrics").await;
    assert!(body.contains("smg_grand_central_members_outside_list{list=\"engines\"} 0"));
    assert!(body.contains("smg_grand_central_members_outside_list{list=\"zones\"} 0"));
    assert!(body.contains("smg_grand_central_overload_flips_total 0"));

    // A member the lists do not name is counted at the next scrape.
    join(member("stray", "beta", "west"));
    join(member("far", "alpha", "north"));
    let (_, _, body) = get(app.clone(), "/metrics").await;
    assert!(body.contains("smg_grand_central_members_outside_list{list=\"engines\"} 1"));
    assert!(body.contains("smg_grand_central_members_outside_list{list=\"zones\"} 2"));
    assert!(body.contains("smg_grand_central_overload_flips_total 0"));

    // The flips are the load monitor's, read at each scrape.
    flips.store(3, Ordering::Relaxed);
    let (_, _, body) = get(app, "/metrics").await;
    assert!(body.contains("smg_grand_central_overload_flips_total 3"));
}

/// The scrape hands the render the store whose engine counts the shadow
/// decisions. Under a document whose binding names a shadow the endpoint
/// shows the binding's series at zero, by the text a gateway's endpoint
/// shows them under. A shadow a deciding thread counts is on the next
/// scrape.
#[tokio::test]
async fn the_scrape_shows_the_shadow_decisions_the_stores_engine_counted() {
    let (_elector, _phase, _steps, reader) = fenced();
    let store = Arc::new(MemoryStore::new());
    store.apply(shadowed(1)).expect("above the unbound start");
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(Metrics::new()),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::clone(&store),
        outside: Arc::new(|| [0; 2]),
    });
    let agreed = "smg_policy_shadow_decisions_total{binding=\"0\",side=\"single\",kind=\"agreed\"}";
    let (_, _, scrape) = get(app.clone(), "/metrics").await;
    assert!(scrape.contains(&format!("{agreed} 0\n")), "{scrape}");
    count_shadows(&store, ShadowKind::Agreed, 3);
    let (_, _, scrape) = get(app, "/metrics").await;
    assert!(scrape.contains(&format!("{agreed} 3\n")), "{scrape}");
}

/// The page ends with the series the store's engine keeps itself. Under a
/// document that turns an admission on those are the admission's
/// families, by the text a gateway's endpoint shows them under, each
/// count at zero from the first scrape. Under a document that turns none
/// on the page holds none of them.
#[tokio::test]
async fn the_scrape_shows_the_families_of_an_admission_that_is_on() {
    let (_elector, _phase, _steps, reader) = fenced();
    let store = Arc::new(MemoryStore::new());
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(Metrics::new()),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::clone(&store),
        outside: Arc::new(|| [0; 2]),
    });
    let (_, _, scrape) = get(app.clone(), "/metrics").await;
    assert!(!scrape.contains("smg_policy_admission_"), "{scrape}");

    let load_limit = r#"{ "limit": 4, "metrics": [{ "name": "sent.requests" }] }"#;
    let spec = admitting(
        "single",
        load_limit,
        r#"{ "profile": "p", "admission": "batch" }"#,
    );
    store.apply(spec).expect("above the unbound start");
    let (_, _, scrape) = get(app, "/metrics").await;
    // The spec's two names are the recorder's on a controller's page, of
    // the spec its source keeps: the store's engine appends neither. No
    // source is bound here, so the page holds neither name.
    assert!(!scrape.contains("smg_policy_spec_"), "{scrape}");
    for row in [
        "# TYPE smg_policy_admission_requests_total counter",
        r#"smg_policy_admission_requests_total{admission="batch",band="0",result="passed"} 0"#,
        r#"smg_policy_admission_requests_total{admission="batch",band="0",result="would-hold"} 0"#,
        r#"smg_policy_admission_held{admission="batch"} 0"#,
    ] {
        assert!(scrape.contains(row), "{row}: {scrape}");
    }
}

/// The scrape appends what the store's engine keeps of its admissions, by
/// the text a gateway's endpoint shows it under. Under a document whose
/// admission states a limit the endpoint shows the limit's two families
/// from the first scrape. A document with no admission adds no such row.
#[tokio::test]
async fn the_scrape_shows_the_limits_the_stores_engine_counts() {
    let (_elector, _phase, _steps, reader) = fenced();
    let store = Arc::new(MemoryStore::new());
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(Metrics::new()),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::clone(&store),
        outside: Arc::new(|| [0; 2]),
    });
    let family = "smg_policy_admission_rate_limit_requests_total";
    let (_, _, scrape) = get(app.clone(), "/metrics").await;
    assert!(!scrape.contains(family), "no admission, no row: {scrape}");

    let written = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "turns": { "filter": ["healthy"], "pick": "round-robin" } },
        "admissions": { "batch": {
            "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }]
        } },
        "bindings": [{ "match": { "model": "*" }, "profile": "turns", "admission": "batch" }]
    }"#;
    let document: PolicySpec = serde_json::from_str(written).expect("a well-formed document");
    let digest = document.digest().expect("the document digests");
    let catalog = Controller::served_catalog(StageRegistry::builtin());
    let limited = AppliedSpec::validate_digested(&document, digest, &catalog, &[]);
    let applied = store.apply(limited.expect("a controller takes limits alone"));
    applied.expect("above the unbound start");
    let (_, _, scrape) = get(app, "/metrics").await;
    let kind = format!("# TYPE {family} counter\n");
    assert!(scrape.contains(&kind), "{scrape}");
    let passed = format!("{family}{{admission=\"batch\",rate_limit=\"0\",result=\"passed\"}} 0\n");
    assert!(scrape.contains(&passed), "{scrape}");
    let counters =
        "smg_policy_admission_rate_limit_counters{admission=\"batch\",rate_limit=\"0\"} 1\n";
    assert!(scrape.contains(counters), "{scrape}");
}

#[tokio::test]
async fn the_scrape_shows_full_session_table_refusals_from_zero() {
    use crate::{
        document::spec::{Assignment, Recovery, RulePlaced},
        engine::{
            sticky_sessions::{SessionRule, SessionSides},
            view::Session,
        },
    };

    let (_elector, _phase, _steps, reader) = fenced();
    let store = Arc::new(MemoryStore::new());
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(Metrics::new()),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::clone(&store),
        outside: Arc::new(|| [0; 2]),
    });
    let (_, _, scrape) = get(app.clone(), "/metrics").await;
    assert!(
        scrape.contains("# TYPE smg_policy_session_table_full_total counter\n"),
        "{scrape}"
    );
    assert!(
        scrape.contains("smg_policy_session_table_full_total 0\n"),
        "{scrape}"
    );

    let rule = SessionRule {
        assignment: Assignment::Random,
        inflight_cap: 0,
        ttl_micros: Some(60_000_000),
        sweep_micros: 1_000_000,
        recovery: Recovery::Original,
        rule_placed: RulePlaced::Untold,
        sides: SessionSides::Any,
    };
    store.with_snapshot(|world| {
        let table = world.spec().engine().sessions();
        table.one_room_left();
        table.lookup(Session::from_raw(1), 10, &rule);
        table.lookup(Session::from_raw(2), 20, &rule);
    });
    let (_, _, scrape) = get(app, "/metrics").await;
    assert!(
        scrape.contains("smg_policy_session_table_full_total 1\n"),
        "{scrape}"
    );
}

/// The gauge reads 1 on a replica that leads a list of workers nobody has
/// proven, and 0 once the list is proven. A replica that does not lead
/// reads 0, whatever word its store keeps of a take.
#[tokio::test]
async fn the_scrape_tells_an_unproven_list_of_workers_while_this_replica_leads() {
    let (mut elector, phase, _steps, reader) = fenced();
    let store = Arc::new(MemoryStore::new());
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(Metrics::new()),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::clone(&store),
        outside: Arc::new(|| [0; 2]),
    });
    let series = "smg_grand_central_worker_list_unproven";
    let scraped = |app: axum::Router| async move {
        let (_, _, scrape) = get(app, "/metrics").await;
        let line = scrape.lines().find(|line| line.starts_with(series));
        line.map(str::to_owned)
    };
    let read = |unproven: u8| Some(format!("{series} {unproven}"));
    phase.send_replace(Phase::Serving);
    // A first take over a store with no row leaves the word unproven, and
    // the fence is still closed.
    store.lead_taken(1, true);
    assert_eq!(scraped(app.clone()).await, read(0), "it does not lead");
    let now = Instant::now();
    elector.lead_at(now);
    store.lead_opened(now);
    assert_eq!(scraped(app.clone()).await, read(1), "it leads, unproven");
    store.list_proven();
    elector.tick(Instant::now()).expect("a renewal");
    assert_eq!(scraped(app).await, read(0), "it leads a proven list");
}

/// A take lands ahead of the serve's turn to serving: a replica that is
/// still starting leads its unproven list. One that drains leads nothing,
/// though its fence is still open.
#[tokio::test]
async fn the_scrape_tells_an_unproven_list_from_the_take_until_the_drain() {
    let (mut elector, phase, _steps, reader) = fenced();
    let store = Arc::new(MemoryStore::new());
    let app = router(Admin {
        readiness: reader,
        metrics: Arc::new(Metrics::new()),
        loads: Arc::new(LoadTotals::default),
        decides: Arc::default(),
        store: Arc::clone(&store),
        outside: Arc::new(|| [0; 2]),
    });
    let series = "smg_grand_central_worker_list_unproven";
    let scraped = |app: axum::Router| async move {
        let (_, _, scrape) = get(app, "/metrics").await;
        let line = scrape.lines().find(|line| line.starts_with(series));
        line.map(str::to_owned)
    };
    let read = |unproven: u8| Some(format!("{series} {unproven}"));
    let now = Instant::now();
    store.lead_taken(1, true);
    elector.lead_at(now);
    store.lead_opened(now);
    assert_eq!(
        scraped(app.clone()).await,
        read(1),
        "it leads while starting"
    );
    phase.send_replace(Phase::Draining);
    assert!(
        elector.fence().leader_term(Instant::now()).is_some(),
        "the fence is still open"
    );
    assert_eq!(scraped(app).await, read(0), "it drains");
}
