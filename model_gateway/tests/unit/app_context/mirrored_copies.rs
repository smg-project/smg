//! A gateway under a controller sends each copy of a `shadow` to the worker its controller picks.

use std::collections::BTreeMap;

use super::*;
use crate::routers::common::{body_policy::BodyPath, copies::tests::free};

const SHADOWED: &str = "apiVersion: smg.policy/v1\nview:\n  labels: [lane=live, lane=trial]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n  - labels: [lane=live]\n    profile: default\n    shadow: { labels: [lane=trial] }\n";

const NO_SHADOW: &str = "apiVersion: smg.policy/v1\nview:\n  labels: [lane=live, lane=trial]\nprofiles:\n  default:\n    filter: [healthy]\n    pick: round-robin\nbindings:\n  - labels: [lane=live]\n    profile: default\n";

fn tell_lane(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    lane: &str,
) -> smg_grand_central::engine::WorkerId {
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        labels: BTreeMap::from([("lane".to_owned(), lane.to_owned())]),
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let id = holder
        .upsert(store, stated, Registrant::Control)
        .expect("the controller's store takes the row")
        .id();
    let revision = holder.read_row(id).expect("the row stands").revision;
    holder.connect_row(store, id, revision);
    id
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn gated_worker(release: Arc<Notify>) -> (String, Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&count);
    let answer = move || {
        seen.fetch_add(1, Ordering::SeqCst);
        let release = Arc::clone(&release);
        async move {
            release.notified().await;
            ([(CONTENT_TYPE, "application/json")], r#"{"text":"ok"}"#)
        }
    };
    let app = axum::Router::new().route("/generate", axum::routing::post(answer));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("the stub serves");
    });
    (format!("http://{address}"), count)
}

#[tokio::test]
async fn a_gateway_under_a_controller_sends_each_copy_where_the_controller_places_it() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), SHADOWED).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes a `shadow` with `labels`");
    let addresses = controller.addresses();
    let address = addresses.of(Scope::Gateway).expect("the gateway scope");
    let control = addresses.of(Scope::Control).expect("the control scope");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let release = Arc::new(Notify::new());
        let (live_url, live) = counting_worker().await;
        let (trial_url, trial) = gated_worker(Arc::clone(&release)).await;
        let _live_id = tell_lane(&store, &holder, &live_url, "live");
        let trial_id = tell_lane(&store, &holder, &trial_url, "trial");
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            grand_central_answer_wait_ms: ANSWER_WAIT_MS,
            disable_retries: true,
            ..RouterConfig::default()
        };
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        let app = Arc::new(app);
        let both = || {
            let workers = app.worker_registry.get_all();
            workers.len() == 2 && workers.iter().all(|worker| worker.is_healthy())
        };
        until("both workers the controller told", both).await;
        until("the session with the controller", || link(&app).stands()).await;
        let answered = |acks: &[GatewayAckRow]| match acks {
            [row] => Some((row.accepted, row.error.clone())),
            _ => None,
        };
        let taken = acks_the_controller_holds(control, "the gateway's answer", answered).await;
        assert_eq!(
            taken,
            (true, String::new()),
            "the gateway takes the pushed `shadow`"
        );
        let engine = app.policy_registry.engine().expect("the engine runs");
        let start_gen = engine.spec().generation();

        let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
        let _recording = metrics::set_default_local_recorder(&recorder);
        let router = Router::new(&app).await.expect("the HTTP router");
        let copies = app
            .policy_registry
            .copies
            .get()
            .expect("the pushed `shadow` starts copies");
        let mut sized = HeaderMap::new();
        sized.insert(CONTENT_LENGTH, HeaderValue::from_static("64"));
        assert!(engine.spec().has_copies());
        assert!(router.active_copies().is_some());
        assert!(matches!(
            router.test_request_body_path(&sized),
            BodyPath::Buffer(_)
        ));

        // Live returns 200 without waiting for the gated trial worker; controller holds its lease.
        let mut asked = 0;
        while trial.load(Ordering::SeqCst) == 0 {
            assert!(
                asked < 20,
                "none of {asked} copies reached the trial worker"
            );
            assert_eq!(generate(&router).await, StatusCode::OK);
            asked += 1;
            until("copy entered trial or dropped", || {
                trial.load(Ordering::SeqCst) > 0 || free(copies) == (1024, 64 << 20)
            })
            .await;
        }
        assert_eq!(
            (live.load(Ordering::SeqCst), trial.load(Ordering::SeqCst)),
            (asked, 1)
        );
        leases_the_controller_holds(control, "the mirror lease on the trial worker", |rows| {
            rows.iter()
                .any(|row| row.worker_id == trial_id.0)
                .then_some(())
        })
        .await;

        release.notify_one();
        until("the copy ends", || free(copies) == (1024, 64 << 20)).await;
        leases_the_controller_holds(control, "every mirror lease released", |rows| {
            rows.is_empty().then_some(())
        })
        .await;
        let page = recorder.handle().render();
        assert_eq!(
            counted_in(
                &page,
                "smg_mirror_answers_total{",
                &["side=\"shadow\"", "outcome=\"ok\""]
            ),
            1
        );
        assert_eq!(
            counted_in(
                &page,
                "smg_mirror_answers_total{",
                &["side=\"live\"", "outcome=\"ok\""]
            ),
            1
        );

        // Removing `shadow` live disables copies, skips copy_attempt, and restores streaming.
        std::fs::write(file.path(), NO_SHADOW).expect("write spec without shadow");
        until("the spec without shadow", || {
            spec_applied(engine, |spec| spec.generation() == start_gen + 1)
        })
        .await;
        assert!(!engine.spec().has_copies());
        assert!(router.active_copies().is_none());
        assert!(matches!(
            router.test_request_body_path(&sized),
            BodyPath::Stream(_)
        ));
        assert_eq!(generate(&router).await, StatusCode::OK);
        assert_eq!(live.load(Ordering::SeqCst), asked + 1);
        assert_eq!(trial.load(Ordering::SeqCst), 1);

        // Re-adding `shadow` live re-enables copies; stopping the controller drops copies safely.
        std::fs::write(file.path(), SHADOWED).expect("write spec with shadow again");
        until("the spec with shadow again", || {
            spec_applied(engine, |spec| spec.generation() == start_gen + 2)
        })
        .await;
        assert!(engine.spec().has_copies());
        assert!(router.active_copies().is_some());
        assert!(matches!(
            router.test_request_body_path(&sized),
            BodyPath::Buffer(_)
        ));

        let refused = || {
            let page = recorder.handle().render();
            counted_in(&page, "smg_mirror_dropped_total{", &["reason=\"refused\""])
        };
        let before = refused();
        stop.send(()).expect("the controller still serves");
        until("the session's end", || !link(&app).stands()).await;
        assert_eq!(
            generate(&router).await,
            StatusCode::OK,
            "the live request still goes"
        );
        until("the copy is dropped", || refused() == before + 1).await;
        assert_eq!(live.load(Ordering::SeqCst), asked + 2);
        assert_eq!(
            trial.load(Ordering::SeqCst),
            1,
            "the gateway places no copy itself"
        );
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}
