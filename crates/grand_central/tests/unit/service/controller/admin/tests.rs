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

    phase.send_replace(Phase::Serving);
    let (status, content_type, body) = get(app.clone(), "/readiness").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(content_type, "application/json");
    assert_eq!(body, r#"{"status":"ready","role":"follower"}"#);
    let (_, _, scrape) = get(app.clone(), "/metrics").await;
    assert!(scrape.contains("smg_grand_central_state{state=\"follower\"} 1"));
    assert!(scrape.contains("smg_grand_central_state{state=\"leader\"} 0"));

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
    let objects = holder(&store);
    let rows = Arc::clone(&objects);
    let lists = Arc::clone(&store);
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

    join(member("stray", "beta", "west"));
    join(member("far", "alpha", "north"));
    let (_, _, body) = get(app.clone(), "/metrics").await;
    assert!(body.contains("smg_grand_central_members_outside_list{list=\"engines\"} 1"));
    assert!(body.contains("smg_grand_central_members_outside_list{list=\"zones\"} 2"));
    assert!(body.contains("smg_grand_central_overload_flips_total 0"));

    flips.store(3, Ordering::Relaxed);
    let (_, _, body) = get(app, "/metrics").await;
    assert!(body.contains("smg_grand_central_overload_flips_total 3"));
}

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
    let agreed =
        "smg_policy_compare_decisions_total{binding=\"0\",side=\"single\",kind=\"agreed\"}";
    let (_, _, scrape) = get(app.clone(), "/metrics").await;
    assert!(scrape.contains(&format!("{agreed} 0\n")), "{scrape}");
    count_shadows(&store, ShadowKind::Agreed, 3);
    let (_, _, scrape) = get(app, "/metrics").await;
    assert!(scrape.contains(&format!("{agreed} 3\n")), "{scrape}");
}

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
    assert!(!scrape.contains("smg_policy_spec_"), "{scrape}");
    for row in [
        "# TYPE smg_policy_admission_requests_total counter",
        r#"smg_policy_admission_requests_total{admission="batch",band="0",result="passed"} 0"#,
        r#"smg_policy_admission_requests_total{admission="batch",band="0",result="held"} 0"#,
        r#"smg_policy_admission_held{admission="batch"} 0"#,
        "# TYPE smg_policy_admission_preempt_tries_total counter",
        r#"smg_policy_admission_preempt_tries_total{result="sent"} 0"#,
    ] {
        assert!(scrape.contains(row), "{row}: {scrape}");
    }
}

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

#[tokio::test]
async fn the_scrape_exports_copies_faults_independently_across_shadow_removal() {
    use crate::{
        engine::{
            decision::Targets,
            decision_engine::{DecisionRefused, Request, RequestMaker},
            framework::{Picker, TieBand},
            in_process::{LendsLists, RevisionChange, WorkerLists},
            view::{Candidate, RequestFacts, WorkerId},
        },
        stages::Lifecycle,
        tracking::lease::Membership,
    };

    struct PanicDecision;

    impl RequestMaker for PanicDecision {
        fn model(&self) -> &str {
            "model-a"
        }

        fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
            panic!("intentional copies decision panic")
        }
    }

    impl LendsLists for PanicDecision {
        fn workers(&self) -> WorkerLists<'_> {
            WorkerLists::None
        }
    }

    #[derive(Debug)]
    struct PanicAdd;

    impl Lifecycle for PanicAdd {
        fn on_membership(&self, change: &Membership<'_>) {
            assert!(
                !matches!(change, Membership::Added(_)),
                "intentional copies membership panic"
            );
        }
    }

    impl Picker for PanicAdd {
        fn name(&self) -> &'static str {
            "panic-add"
        }

        fn pick(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &[f32],
            _: TieBand,
            _: &mut Targets,
        ) {
        }
    }

    let mut catalog = StageRegistry::builtin()
        .holding_labels()
        .sending_copies()
        .stating_places_by_frames();
    catalog
        .picker("panic-add", || -> Box<dyn Picker> { Box::new(PanicAdd) })
        .expect("free picker name");
    let shadow_doc = |generation: u64| {
        let mut doc: PolicySpec = serde_yaml::from_str(
            "\
apiVersion: smg.policy/v1
view:
  labels: [lane=live, lane=trial]
profiles:
  faulty: { pick: panic-add }
bindings:
  - match: { model: \"*\" }
    labels: [lane=live]
    profile: faulty
    shadow: { labels: [lane=trial], percent: 100 }
",
        )
        .expect("shadow spec");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid shadow spec")
    };
    let plain_doc = |generation: u64| {
        let mut doc = PolicySpec::preset("round_robin").expect("preset");
        doc.generation = generation;
        AppliedSpec::validate_in(&doc, &catalog, &[]).expect("valid plain spec")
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
    let read_family = |app: axum::Router, family: &'static str| async move {
        let (_, _, body) = get(app, "/metrics").await;
        ["decision", "event", "upkeep"].map(|kind| {
            let prefix = format!("{family}{{kind=\"{kind}\"}} ");
            let line = body
                .lines()
                .find(|l| l.starts_with(&prefix))
                .unwrap_or_else(|| panic!("missing {prefix} in /metrics:\n{body}"));
            line.rsplit(' ')
                .next()
                .expect("counter value")
                .parse::<u64>()
                .expect("u64")
        })
    };

    assert_eq!(
        read_family(app.clone(), "smg_policy_copies_faults_total").await,
        [0, 0, 0]
    );
    assert_eq!(
        read_family(app.clone(), "smg_policy_faults_total").await,
        [0, 0, 0]
    );

    store.apply(shadow_doc(1)).expect("apply shadow gen 1");
    let retained = store.snapshot();
    {
        let copies = retained.copies_world().expect("copies world stands");
        let err = copies
            .front()
            .decide_without_lease(&PanicDecision, Instant::now())
            .err();
        assert_eq!(err, Some(DecisionRefused::Faulted));
        copies.applied().on_membership_revised(
            &Membership::Added(WorkerId(1)),
            RevisionChange::Set(WorkerId(1), 1),
        );
    }
    assert_eq!(
        read_family(app.clone(), "smg_policy_copies_faults_total").await,
        [1, 1, 0]
    );
    assert_eq!(
        read_family(app.clone(), "smg_policy_faults_total").await,
        [0, 0, 0]
    );

    store.apply(plain_doc(2)).expect("remove shadow gen 2");
    assert!(store.deciding(|world| world.copies_world().is_none()));
    {
        let copies = retained
            .copies_world()
            .expect("retained copies world stands");
        let err = copies
            .front()
            .decide_without_lease(&PanicDecision, Instant::now())
            .err();
        assert_eq!(err, Some(DecisionRefused::Faulted));
    }
    drop(retained);
    assert_eq!(
        read_family(app.clone(), "smg_policy_copies_faults_total").await,
        [2, 1, 0],
        "retained copies faults must keep advancing after shadow leaves"
    );
    assert_eq!(
        read_family(app.clone(), "smg_policy_faults_total").await,
        [0, 0, 0]
    );

    store.apply(shadow_doc(3)).expect("re-add shadow gen 3");
    store.deciding(|world| {
        let copies = world.copies_world().expect("copies world returns");
        let err = copies
            .front()
            .decide_without_lease(&PanicDecision, Instant::now())
            .err();
        assert_eq!(err, Some(DecisionRefused::Faulted));
        let live_err = world
            .front()
            .decide_without_lease(&PanicDecision, Instant::now())
            .err();
        assert_eq!(live_err, Some(DecisionRefused::Faulted));
    });
    assert_eq!(
        read_family(app.clone(), "smg_policy_copies_faults_total").await,
        [3, 1, 0]
    );
    assert_eq!(read_family(app, "smg_policy_faults_total").await, [1, 0, 0]);
}
