use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

use smg_grand_central::{
    service::client::Client,
    store::{Overload, WorkerPatch},
};

use super::*;

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn load_reporting_worker(waiting: Arc<AtomicU32>) -> (String, Arc<AtomicUsize>) {
    let count = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&count);
    let answer = move || {
        seen.fetch_add(1, Ordering::SeqCst);
        async { ([(CONTENT_TYPE, "application/json")], r#"{"text":"ok"}"#) }
    };
    let loads = move || {
        let queued = waiting.load(Ordering::SeqCst);
        async move {
            (
                [(CONTENT_TYPE, "application/json")],
                format!(
                    r#"{{"loads":[{{"dp_rank":0,"num_running_reqs":0,"num_waiting_reqs":{queued}}}]}}"#
                ),
            )
        }
    };
    let app = axum::Router::new()
        .route("/generate", axum::routing::post(answer))
        .route(
            "/loads",
            axum::routing::get(|| async { StatusCode::NOT_FOUND }),
        )
        .route("/v1/loads", axum::routing::get(loads));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("the stub serves");
    });
    (format!("http://{address}"), count)
}

fn tell_with_overload(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    overload: Overload,
) {
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role: Role::Single,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        overload,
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
}

async fn sync_watch(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    app: &AppContext,
    url: &str,
    tag: &str,
) {
    let row = holder.read_row_under(url).expect("controller row");
    let mut labels = row.facts.labels.clone();
    labels.insert("sync".to_owned(), tag.to_owned());
    let patch = WorkerPatch {
        labels: Some(labels),
        ..WorkerPatch::default()
    };
    assert!(holder.patch(store, row.id, patch, row.revision).is_some());
    until("watcher applied marker patch", || {
        app.worker_registry
            .get_by_url(url)
            .and_then(|worker| worker.metadata().spec.labels.get("sync").cloned())
            .as_deref()
            == Some(tag)
    })
    .await;
}

fn worker_overloaded(app: &AppContext, url: &str) -> bool {
    app.worker_registry
        .get_by_url(url)
        .expect("followed worker")
        .is_overloaded()
}

fn controller_row_overloaded(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
) -> bool {
    holder
        .checkpoint(store)
        .rows
        .into_iter()
        .find(|row| row.facts.key == url)
        .is_some_and(|row| row.overloaded)
}

fn switch_spec(enabled: bool) -> String {
    format!(
        "apiVersion: smg.policy/v1\n\
profiles:\n  default:\n    filter: [healthy, not-overloaded]\n    pick: round-robin\n\
bindings:\n  - match: {{ model: \"*\" }}\n    profile: default\n    overload: {{ enabled: {enabled}, shed_when_all_vetoed: true }}\n"
    )
}

const HAS_CAPACITY_SHED_SPEC: &str = "\
apiVersion: smg.policy/v1
profiles:
  default:
    filter:
      - healthy
      - has-capacity: { refuse_when_all_overloaded: true }
    pick: round-robin
bindings:
  - match: { model: \"*\" }
    profile: default
";

fn fast_poll_controller() -> Config {
    let mut config = controller_config();
    config.load_poll_interval = Duration::from_millis(100);
    config
}

async fn gateway_with_workers(address: SocketAddr, urls: &[&str]) -> Arc<AppContext> {
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(address.to_string()),
        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts"),
    );
    until("all workers followed and ready", || {
        let workers = app.worker_registry.get_all();
        workers.len() == urls.len()
            && urls
                .iter()
                .all(|url| workers.iter().any(|w| w.url() == *url && w.is_healthy()))
    })
    .await;
    until("the session with the controller", || link(&app).stands()).await;
    app
}

#[tokio::test]
async fn a_gateway_deciding_alone_steers_around_and_sheds_controller_published_overload() {
    for all_overloaded in [false, true] {
        let file = tempfile::NamedTempFile::new().expect("a spec file");
        std::fs::write(file.path(), HAS_CAPACITY_SHED_SPEC).expect("spec written");
        let mut controller = Controller::bind(fast_poll_controller())
            .await
            .expect("controller binds");
        controller
            .identity_as_told("gateway")
            .expect("gateway listener");
        controller
            .spec_file(file.path())
            .await
            .expect("controller takes spec");
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway address");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(controller_shutdown(stopped));

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            let wait_a = Arc::new(AtomicU32::new(16));
            let wait_b = Arc::new(AtomicU32::new(if all_overloaded { 16 } else { 0 }));
            let (url_a, sent_a) = load_reporting_worker(Arc::clone(&wait_a)).await;
            let (url_b, sent_b) = load_reporting_worker(Arc::clone(&wait_b)).await;
            tell_with_overload(&store, &holder, &url_a, Overload::default());
            tell_with_overload(&store, &holder, &url_b, Overload::default());

            let app = gateway_with_workers(address, &[&url_a, &url_b]).await;
            let expected_digest = store.with_snapshot(|world| world.spec().digest());
            until("pushed spec applied", || {
                app.policy_registry
                    .engine()
                    .expect("engine")
                    .spec()
                    .digest()
                    == expected_digest
            })
            .await;
            until("controller published overload verdicts", || {
                controller_row_overloaded(&store, &holder, &url_a)
                    && controller_row_overloaded(&store, &holder, &url_b) == all_overloaded
            })
            .await;
            sync_watch(&store, &holder, &app, &url_a, "sync-a").await;
            sync_watch(&store, &holder, &app, &url_b, "sync-b").await;

            assert!(
                worker_overloaded(&app, &url_a),
                "worker A overload bit reaches followed object"
            );
            assert_eq!(worker_overloaded(&app, &url_b), all_overloaded);

            let router = front_door(&app, app.router_config.max_payload_size).await;

            if all_overloaded {
                use http_body_util::BodyExt as _;
                use tower::ServiceExt as _;

                let body = serde_json::json!({ "text": "hello", "model": MODEL }).to_string();
                let request = Request::post("/generate")
                    .header(CONTENT_TYPE, "application/json")
                    .body(Body::from(body))
                    .expect("a request");
                let response = placement::controller_answers_within(
                    Duration::ZERO,
                    router.clone().oneshot(request),
                )
                .await
                .expect("an answer");
                assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
                let payload = response
                    .into_body()
                    .collect()
                    .await
                    .expect("body")
                    .to_bytes();
                let text = String::from_utf8_lossy(&payload);
                assert!(text.contains("worker_overload_protection_shed"), "{text}");
                assert_eq!(
                    (sent_a.load(Ordering::SeqCst), sent_b.load(Ordering::SeqCst)),
                    (0, 0)
                );
                assert_eq!(placed_without_controller(&app, &[]), 0);
            } else {
                for _ in 0..4 {
                    assert_eq!(
                        placement::controller_answers_within(
                            Duration::ZERO,
                            generate_at_the_front_door(&router, None),
                        )
                        .await,
                        StatusCode::OK
                    );
                }
                assert_eq!(
                    (sent_a.load(Ordering::SeqCst), sent_b.load(Ordering::SeqCst)),
                    (0, 4)
                );
                assert_eq!(placed_without_controller(&app, &["reason=\"late\""]), 4);
            }
            stop.send(()).expect("controller serves");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops clean");
    }
}

#[tokio::test]
async fn a_pushed_overload_switch_gates_followed_default_overload_during_fallback() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), switch_spec(true)).expect("spec written");
    let mut controller = Controller::bind(fast_poll_controller())
        .await
        .expect("controller binds");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller
        .spec_file(file.path())
        .await
        .expect("controller takes spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway address");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let wait_a = Arc::new(AtomicU32::new(16));
        let wait_b = Arc::new(AtomicU32::new(16));
        let (url_a, sent_a) = load_reporting_worker(Arc::clone(&wait_a)).await;
        let (url_b, sent_b) = load_reporting_worker(Arc::clone(&wait_b)).await;
        let own = Overload {
            waiting_requests: Some(4),
            kv_usage_permille: Some(800),
        };
        tell_with_overload(&store, &holder, &url_a, Overload::default());
        tell_with_overload(&store, &holder, &url_b, own);

        let app = gateway_with_workers(address, &[&url_a, &url_b]).await;
        until("pushed spec applied", || {
            app.worker_registry.overload_shed_enabled()
        })
        .await;
        until("controller published overload on both", || {
            controller_row_overloaded(&store, &holder, &url_a)
                && controller_row_overloaded(&store, &holder, &url_b)
        })
        .await;
        sync_watch(&store, &holder, &app, &url_a, "both-a").await;
        sync_watch(&store, &holder, &app, &url_b, "both-b").await;
        assert!(worker_overloaded(&app, &url_a));
        assert!(worker_overloaded(&app, &url_b));

        let router = front_door(&app, app.router_config.max_payload_size).await;
        let local_generate = || {
            placement::controller_answers_within(
                Duration::ZERO,
                generate_at_the_front_door(&router, None),
            )
        };

        assert_eq!(local_generate().await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            (sent_a.load(Ordering::SeqCst), sent_b.load(Ordering::SeqCst)),
            (0, 0)
        );

        let engine = app.policy_registry.engine().expect("gateway engine");
        let stages = app.router_config.stage_table(None);
        let push = |enabled: bool| {
            let mut document: PolicySpec =
                serde_yaml::from_str(&switch_spec(enabled)).expect("valid spec");
            document.generation = in_force(&app).0 + 1;
            let spec = app
                .router_config
                .hosted_policy(&document, &stages)
                .expect("hosted spec");
            app.policy_registry
                .put_pushed(engine, &app.worker_registry, document, spec)
                .expect("next generation applied");
        };

        push(false);
        assert!(
            !worker_overloaded(&app, &url_a),
            "default-judged worker cleared"
        );
        assert!(
            worker_overloaded(&app, &url_b),
            "own-threshold worker stays overloaded"
        );
        assert_eq!(local_generate().await, StatusCode::OK);
        assert_eq!(
            (sent_a.load(Ordering::SeqCst), sent_b.load(Ordering::SeqCst)),
            (1, 0)
        );

        push(true);
        assert!(
            worker_overloaded(&app, &url_a),
            "default-judged worker restored"
        );
        assert!(worker_overloaded(&app, &url_b));
        assert_eq!(local_generate().await, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            (sent_a.load(Ordering::SeqCst), sent_b.load(Ordering::SeqCst)),
            (1, 0)
        );
        stop.send(()).expect("controller serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}

#[tokio::test]
async fn a_controller_pick_admitted_by_load_limits_is_not_shed_at_dispatch() {
    const LIMIT_SPEC: &str = "\
apiVersion: smg.policy/v1
profiles:
  default:
    filter: [healthy, not-overloaded]
    pick: round-robin
admissions:
  wide:
    load_limits:
      single:
        - limit: 32
          metrics: [{ name: load.queued }]
bindings:
  - match: { model: \"*\" }
    profile: default
    admission: wide
    overload: { shed_when_all_vetoed: true }
";
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), LIMIT_SPEC).expect("spec written");
    let mut controller = Controller::bind(fast_poll_controller())
        .await
        .expect("controller binds");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller
        .spec_file(file.path())
        .await
        .expect("controller takes spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway address");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let wait = Arc::new(AtomicU32::new(16));
        let (url, sent) = load_reporting_worker(Arc::clone(&wait)).await;
        tell_with_overload(&store, &holder, &url, Overload::default());

        let app = gateway_with_workers(address, &[&url]).await;
        until("pushed spec applied", || {
            app.worker_registry.overload_shed_enabled()
        })
        .await;
        until("controller published default-threshold overload", || {
            controller_row_overloaded(&store, &holder, &url)
        })
        .await;
        sync_watch(&store, &holder, &app, &url, "limit-sync").await;
        assert!(worker_overloaded(&app, &url));

        let router = front_door(&app, app.router_config.max_payload_size).await;
        let status =
            placement::controller_answers_within(WITHIN, generate_at_the_front_door(&router, None))
                .await;
        assert_eq!(
            status,
            StatusCode::OK,
            "controller admitted worker under load.queued <= 32; dispatch must not shed on raw flag"
        );
        assert_eq!(sent.load(Ordering::SeqCst), 1);
        assert!(
            !app.policy_registry.dispatch_shed(&app.worker_registry),
            "routes under a controller skip the raw-flag dispatch recheck (HTTP and gRPC)"
        );

        stop.send(()).expect("controller serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}

#[tokio::test]
async fn session_loss_clears_followed_overload_so_an_outage_does_not_shed_idle_workers() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), HAS_CAPACITY_SHED_SPEC).expect("spec written");
    let mut controller = Controller::bind(fast_poll_controller())
        .await
        .expect("controller binds");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller
        .spec_file(file.path())
        .await
        .expect("controller takes spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway address");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let wait = Arc::new(AtomicU32::new(16));
        let (url, sent) = load_reporting_worker(Arc::clone(&wait)).await;
        tell_with_overload(&store, &holder, &url, Overload::default());

        let app = gateway_with_workers(address, &[&url]).await;
        let expected_digest = store.with_snapshot(|world| world.spec().digest());
        until("pushed spec applied", || {
            app.policy_registry
                .engine()
                .expect("engine")
                .spec()
                .digest()
                == expected_digest
        })
        .await;
        until("controller published overload", || {
            controller_row_overloaded(&store, &holder, &url)
        })
        .await;
        sync_watch(&store, &holder, &app, &url, "outage-sync").await;
        assert!(worker_overloaded(&app, &url));

        stop.send(()).expect("controller serves");
        until("session ended", || !link(&app).stands()).await;
        let cleared = tokio::time::timeout(Duration::from_secs(2), async {
            while worker_overloaded(&app, &url) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        assert!(
            cleared.is_ok(),
            "followed overload flag stayed set after session ended"
        );
        assert_eq!(app.worker_registry.overloaded_worker_count(MODEL), 0);

        let router = front_door(&app, app.router_config.max_payload_size).await;
        assert_eq!(
            generate_at_the_front_door(&router, None).await,
            StatusCode::OK
        );
        assert_eq!(sent.load(Ordering::SeqCst), 1);
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}

#[tokio::test]
async fn quiet_reconnect_restores_followed_overload_without_any_status_event() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), HAS_CAPACITY_SHED_SPEC).expect("spec written");
    let mut controller = Controller::bind(fast_poll_controller())
        .await
        .expect("controller binds");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller
        .spec_file(file.path())
        .await
        .expect("controller takes spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway address");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let wait = Arc::new(AtomicU32::new(16));
        let (url, sent) = load_reporting_worker(Arc::clone(&wait)).await;
        tell_with_overload(&store, &holder, &url, Overload::default());

        let app = gateway_with_workers(address, &[&url]).await;
        let expected_digest = store.with_snapshot(|world| world.spec().digest());
        until("pushed spec applied", || {
            app.policy_registry
                .engine()
                .expect("engine")
                .spec()
                .digest()
                == expected_digest
        })
        .await;
        until("controller published overload", || {
            controller_row_overloaded(&store, &holder, &url)
        })
        .await;
        sync_watch(&store, &holder, &app, &url, "quiet-reconnect-sync").await;
        assert!(worker_overloaded(&app, &url));

        let head_before = holder.checkpoint(&store).at;
        let gateway_id = link(&app)
            .welcome()
            .principal
            .as_ref()
            .expect("welcomed principal")
            .subject
            .clone();
        let displaced = Client::connect(&format!("http://{address}"), &gateway_id)
            .await
            .expect("second client displaces the gateway session");
        until("session loss cleared followed overload", || {
            !worker_overloaded(&app, &url)
        })
        .await;
        drop(displaced);

        until("gateway session stands again", || link(&app).stands()).await;
        assert_eq!(
            holder.checkpoint(&store).at,
            head_before,
            "no worker or status event should occur during quiet reconnect"
        );
        let restored = tokio::time::timeout(Duration::from_secs(2), async {
            while !worker_overloaded(&app, &url) {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        assert!(
            restored.is_ok(),
            "quiet reconnect must restore followed overload without a status event"
        );
        assert_eq!(app.worker_registry.overloaded_worker_count(MODEL), 1);

        let router = front_door(&app, app.router_config.max_payload_size).await;
        let status = placement::controller_answers_within(
            Duration::ZERO,
            generate_at_the_front_door(&router, None),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(sent.load(Ordering::SeqCst), 0);

        stop.send(()).expect("controller serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}

#[tokio::test]
async fn mixed_http_pd_keeps_pair_overload_shed_on_controller_timeout() {
    use crate::{
        config::{PolicyConfig, RoutingMode},
        routers::http::pd_router::PDRouter,
    };

    for enable_igw in [false, true] {
        let pd_config = RouterConfig {
            grand_central: true,
            enable_igw,
            mode: RoutingMode::PrefillDecode {
                prefill_urls: Vec::new(),
                decode_urls: Vec::new(),
                prefill_policy: Some(PolicyConfig::RoundRobin),
                decode_policy: Some(PolicyConfig::RoundRobin),
            },
            connection_mode: ConnectionMode::Http,
            worker_overload_shed: true,
            ..RouterConfig::default()
        };
        let mixed = pd_config
            .policy_document_in_force()
            .expect("mixed HTTP PD spec");
        assert_eq!(mixed.bindings.len(), 2, "enable_igw={enable_igw}");
        let pair_admission = if enable_igw {
            "worker_load_epd"
        } else {
            "worker_load_pd_pair"
        };
        assert!(
            mixed.admissions.contains_key(pair_admission),
            "enable_igw={enable_igw}"
        );
        assert_eq!(
            mixed.bindings[1].admission.is_none(),
            enable_igw,
            "IGW single binding must carry no admission while non-IGW HTTP PD keeps it"
        );
        let printed = serde_yaml::to_string(&mixed).expect("prints as YAML");

        let file = tempfile::NamedTempFile::new().expect("a spec file");
        std::fs::write(file.path(), printed).expect("spec written");
        let mut controller = Controller::bind(fast_poll_controller())
            .await
            .expect("controller binds");
        controller
            .identity_as_told("gateway")
            .expect("gateway listener");
        controller
            .spec_file(file.path())
            .await
            .expect("controller takes mixed HTTP PD spec");
        let address = controller
            .addresses()
            .of(Scope::Gateway)
            .expect("gateway address");
        let mut readiness = controller.readiness();
        let (store, holder) = (controller.store(), controller.workers());
        let (stop, stopped) = oneshot::channel::<()>();
        let served = controller.serve(controller_shutdown(stopped));

        let gateway = async {
            assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
            let (prefill_url, prefill_sent) =
                load_reporting_worker(Arc::new(AtomicU32::new(16))).await;
            let (decode_url, decode_sent) =
                load_reporting_worker(Arc::new(AtomicU32::new(0))).await;
            for (url, role) in [(&prefill_url, Role::Prefill), (&decode_url, Role::Decode)] {
                let stated = WorkerFacts {
                    key: url.clone(),
                    engine: url.clone(),
                    incarnation: 1,
                    role,
                    models: vec![MODEL.to_owned()],
                    dp_size: 1,
                    health: HealthPolicy {
                        probes: false,
                        ..HealthPolicy::default()
                    },
                    ..WorkerFacts::default()
                };
                let id = holder
                    .upsert(&store, stated, Registrant::Control)
                    .expect("upsert")
                    .id();
                let rev = holder.read_row(id).expect("row").revision;
                holder.connect_row(&store, id, rev);
            }

            let app = Arc::new(
                AppContext::from_config(
                    RouterConfig {
                        grand_central_address: Some(address.to_string()),
                        grand_central_answer_wait_ms: ANSWER_WAIT_MS,
                        ..pd_config
                    },
                    60,
                    None,
                    None,
                )
                .await
                .expect("HTTP PD gateway starts"),
            );
            let router = PDRouter::new(&app).await.expect("PD router");
            until("pair workers followed", || {
                let workers = app.worker_registry.get_all();
                workers.len() == 2 && workers.iter().all(|w| w.is_healthy())
            })
            .await;
            until("session stands", || link(&app).stands()).await;
            let expected_digest = store.with_snapshot(|world| world.spec().digest());
            until("pushed mixed spec applied", || {
                app.policy_registry
                    .engine()
                    .expect("engine")
                    .spec()
                    .digest()
                    == expected_digest
            })
            .await;
            until("controller published prefill overload", || {
                controller_row_overloaded(&store, &holder, &prefill_url)
            })
            .await;
            sync_watch(&store, &holder, &app, &prefill_url, "pd-prefill").await;
            assert!(
                worker_overloaded(&app, &prefill_url),
                "default-judged prefill worker must keep published overload verdict (enable_igw={enable_igw})"
            );

            let body: GenerateRequest =
                serde_json::from_value(serde_json::json!({ "text": "hello", "model": MODEL }))
                    .expect("a generate request");
            let response = placement::controller_answers_within(
                Duration::ZERO,
                router.route_generate(
                    None,
                    &RouteRequestMeta::new(TenantKey::new("test-tenant")),
                    body,
                    MODEL,
                ),
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::SERVICE_UNAVAILABLE,
                "enable_igw={enable_igw}"
            );
            let payload = http_body_util::BodyExt::collect(response.into_body())
                .await
                .expect("body")
                .to_bytes();
            let text = String::from_utf8_lossy(&payload);
            assert!(
                text.contains("worker_overload_protection_shed"),
                "enable_igw={enable_igw}: {text}"
            );
            assert_eq!(
                (
                    prefill_sent.load(Ordering::SeqCst),
                    decode_sent.load(Ordering::SeqCst),
                ),
                (0, 0),
                "enable_igw={enable_igw}"
            );

            stop.send(()).expect("controller serves");
        };
        let (served, ()) = tokio::join!(served, gateway);
        served.expect("controller stops clean");
    }
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub server lives for the duration of the test process"
)]
async fn counted_load_worker(waiting: u32) -> (String, Arc<AtomicUsize>, Arc<AtomicUsize>) {
    let sent = Arc::new(AtomicUsize::new(0));
    let polls = Arc::new(AtomicUsize::new(0));
    let (sent_cb, polls_cb) = (Arc::clone(&sent), Arc::clone(&polls));
    let answer = move || {
        sent_cb.fetch_add(1, Ordering::SeqCst);
        async { ([(CONTENT_TYPE, "application/json")], r#"{"text":"ok"}"#) }
    };
    let loads = move || {
        polls_cb.fetch_add(1, Ordering::SeqCst);
        async move {
            (
                [(CONTENT_TYPE, "application/json")],
                format!(
                    r#"{{"loads":[{{"dp_rank":0,"num_running_reqs":0,"num_waiting_reqs":{waiting}}}]}}"#
                ),
            )
        }
    };
    let app = axum::Router::new()
        .route("/generate", axum::routing::post(answer))
        .route(
            "/loads",
            axum::routing::get(|| async { StatusCode::NOT_FOUND }),
        )
        .route("/v1/loads", axum::routing::get(loads));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("the stub serves");
    });
    (format!("http://{address}"), sent, polls)
}

fn register_role_worker(
    store: &MemoryStore,
    holder: &Objects<worker_host::Members>,
    url: &str,
    role: Role,
    overload: Overload,
) {
    let stated = WorkerFacts {
        key: url.to_owned(),
        engine: url.to_owned(),
        incarnation: 1,
        role,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        overload,
        health: HealthPolicy {
            probes: false,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let id = holder
        .upsert(store, stated, Registrant::Control)
        .expect("upsert")
        .id();
    let rev = holder.read_row(id).expect("row").revision;
    holder.connect_row(store, id, rev);
}

#[tokio::test]
async fn mixed_igw_scopes_controller_and_followed_overload_by_role() {
    use crate::{config::PolicyConfig, routers::http::pd_router::PDRouter};

    let mixed_config = RouterConfig {
        grand_central: true,
        enable_igw: true,
        policy: PolicyConfig::RoundRobin,
        worker_overload_shed: true,
        ..RouterConfig::default()
    };
    let mixed_doc = mixed_config
        .policy_document_in_force()
        .expect("mixed IGW spec");
    let printed = serde_yaml::to_string(&mixed_doc).expect("prints as YAML");

    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), printed).expect("spec written");
    let mut controller = Controller::bind(fast_poll_controller())
        .await
        .expect("controller binds");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller
        .spec_file(file.path())
        .await
        .expect("controller takes mixed IGW spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway address");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (prefill_url, prefill_sent, _) = counted_load_worker(16).await;
        let (decode_url, decode_sent, _) = counted_load_worker(0).await;
        let (plain_url, plain_sent, plain_polls) = counted_load_worker(16).await;
        let (own_url, own_sent, _) = counted_load_worker(16).await;
        let own_overload = Overload {
            waiting_requests: Some(4),
            kv_usage_permille: None,
        };
        register_role_worker(
            &store,
            &holder,
            &prefill_url,
            Role::Prefill,
            Overload::default(),
        );
        register_role_worker(
            &store,
            &holder,
            &decode_url,
            Role::Decode,
            Overload::default(),
        );
        register_role_worker(
            &store,
            &holder,
            &plain_url,
            Role::Single,
            Overload::default(),
        );
        register_role_worker(&store, &holder, &own_url, Role::Single, own_overload);

        let app = Arc::new(
            AppContext::from_config(
                RouterConfig {
                    grand_central_address: Some(address.to_string()),
                    grand_central_answer_wait_ms: ANSWER_WAIT_MS,
                    ..mixed_config
                },
                60,
                None,
                None,
            )
            .await
            .expect("gateway starts"),
        );
        until("all four workers followed", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 4 && workers.iter().all(|w| w.is_healthy())
        })
        .await;
        until("session stands", || link(&app).stands()).await;
        let expected_digest = store.with_snapshot(|world| world.spec().digest());
        until("pushed mixed spec applied", || {
            app.policy_registry
                .engine()
                .expect("engine")
                .spec()
                .digest()
                == expected_digest
        })
        .await;
        until("controller judged prefill and own-override single", || {
            controller_row_overloaded(&store, &holder, &prefill_url)
                && controller_row_overloaded(&store, &holder, &own_url)
                && plain_polls.load(Ordering::SeqCst) >= 2
        })
        .await;
        sync_watch(&store, &holder, &app, &prefill_url, "igw-p").await;
        sync_watch(&store, &holder, &app, &own_url, "igw-o").await;
        sync_watch(&store, &holder, &app, &plain_url, "igw-s").await;

        assert!(controller_row_overloaded(&store, &holder, &prefill_url));
        assert!(controller_row_overloaded(&store, &holder, &own_url));
        assert!(
            !controller_row_overloaded(&store, &holder, &plain_url),
            "plain single worker must not be marked overloaded by controller defaults on mixed IGW spec"
        );
        assert!(worker_overloaded(&app, &prefill_url));
        assert!(worker_overloaded(&app, &own_url));
        assert!(
            !worker_overloaded(&app, &plain_url),
            "followed plain single worker must not be overloaded on mixed IGW spec"
        );

        let regular = front_door(&app, app.router_config.max_payload_size).await;
        let status = placement::controller_answers_within(
            Duration::ZERO,
            generate_at_the_front_door(&regular, None),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            (
                plain_sent.load(Ordering::SeqCst),
                own_sent.load(Ordering::SeqCst),
            ),
            (1, 0)
        );

        let pd = PDRouter::new(&app).await.expect("PD router");
        let body: GenerateRequest =
            serde_json::from_value(serde_json::json!({ "text": "hello", "model": MODEL }))
                .expect("a generate request");
        let response = placement::controller_answers_within(
            Duration::ZERO,
            pd.route_generate(
                None,
                &RouteRequestMeta::new(TenantKey::new("test-tenant")),
                body,
                MODEL,
            ),
        )
        .await;
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        let payload = http_body_util::BodyExt::collect(response.into_body())
            .await
            .expect("body")
            .to_bytes();
        let text = String::from_utf8_lossy(&payload);
        assert!(text.contains("worker_overload_protection_shed"), "{text}");
        assert_eq!(
            (
                prefill_sent.load(Ordering::SeqCst),
                decode_sent.load(Ordering::SeqCst),
            ),
            (0, 0)
        );

        stop.send(()).expect("controller serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}

#[tokio::test]
async fn pushed_mixed_igw_spec_clears_only_plain_single_followed_overload() {
    use crate::{config::PolicyConfig, routers::http::pd_router::PDRouter};

    let stated_config = RouterConfig {
        grand_central: true,
        enable_igw: true,
        policy: PolicyConfig::RoundRobin,
        worker_overload_shed: true,
        worker_overload_stated: (true, true),
        ..RouterConfig::default()
    };
    let default_config = RouterConfig {
        worker_overload_stated: (false, false),
        ..stated_config.clone()
    };
    let stated_doc = stated_config
        .policy_document_in_force()
        .expect("stated mixed IGW spec");
    let default_doc = default_config
        .policy_document_in_force()
        .expect("default mixed IGW spec");

    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(
        file.path(),
        serde_yaml::to_string(&stated_doc).expect("stated yaml"),
    )
    .expect("spec written");
    let mut controller = Controller::bind(fast_poll_controller())
        .await
        .expect("controller binds");
    controller
        .identity_as_told("gateway")
        .expect("gateway listener");
    controller
        .spec_file(file.path())
        .await
        .expect("controller takes stated mixed spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("gateway address");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(controller_shutdown(stopped));

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let (prefill_url, prefill_sent, _) = counted_load_worker(16).await;
        let (decode_url, decode_sent, _) = counted_load_worker(0).await;
        let (plain_url, plain_sent, _) = counted_load_worker(16).await;
        let (own_url, own_sent, _) = counted_load_worker(16).await;
        let own_overload = Overload {
            waiting_requests: Some(4),
            kv_usage_permille: None,
        };
        register_role_worker(
            &store,
            &holder,
            &prefill_url,
            Role::Prefill,
            Overload::default(),
        );
        register_role_worker(
            &store,
            &holder,
            &decode_url,
            Role::Decode,
            Overload::default(),
        );
        register_role_worker(
            &store,
            &holder,
            &plain_url,
            Role::Single,
            Overload::default(),
        );
        register_role_worker(&store, &holder, &own_url, Role::Single, own_overload);

        let app = Arc::new(
            AppContext::from_config(
                RouterConfig {
                    grand_central_address: Some(address.to_string()),
                    grand_central_answer_wait_ms: ANSWER_WAIT_MS,
                    ..default_config
                },
                60,
                None,
                None,
            )
            .await
            .expect("gateway starts"),
        );
        until("all four workers followed", || {
            let workers = app.worker_registry.get_all();
            workers.len() == 4 && workers.iter().all(|w| w.is_healthy())
        })
        .await;
        until("session stands", || link(&app).stands()).await;
        let expected_digest = store.with_snapshot(|world| world.spec().digest());
        until("pushed stated spec applied", || {
            app.policy_registry
                .engine()
                .expect("engine")
                .spec()
                .digest()
                == expected_digest
        })
        .await;
        until("controller published overload on all three", || {
            controller_row_overloaded(&store, &holder, &prefill_url)
                && controller_row_overloaded(&store, &holder, &plain_url)
                && controller_row_overloaded(&store, &holder, &own_url)
        })
        .await;
        sync_watch(&store, &holder, &app, &prefill_url, "st-p").await;
        sync_watch(&store, &holder, &app, &plain_url, "st-s").await;
        sync_watch(&store, &holder, &app, &own_url, "st-o").await;
        assert!(worker_overloaded(&app, &prefill_url));
        assert!(worker_overloaded(&app, &plain_url));
        assert!(worker_overloaded(&app, &own_url));

        let regular = front_door(&app, app.router_config.max_payload_size).await;
        let pd = PDRouter::new(&app).await.expect("PD router");
        let engine = app.policy_registry.engine().expect("gateway engine");
        let stages = app.router_config.stage_table(None);
        let push = |mut doc: PolicySpec| {
            doc.generation = in_force(&app).0 + 1;
            let spec = app
                .router_config
                .hosted_policy(&doc, &stages)
                .expect("hosted spec");
            app.policy_registry
                .put_pushed(engine, &app.worker_registry, doc, spec)
                .expect("next generation applied");
        };

        assert_eq!(
            placement::controller_answers_within(
                Duration::ZERO,
                generate_at_the_front_door(&regular, None),
            )
            .await,
            StatusCode::SERVICE_UNAVAILABLE
        );

        push(default_doc);
        assert!(
            !worker_overloaded(&app, &plain_url),
            "default mixed IGW push must clear plain single followed overload"
        );
        assert!(
            worker_overloaded(&app, &prefill_url),
            "pair prefill must keep followed overload"
        );
        assert!(
            worker_overloaded(&app, &own_url),
            "own-override single must keep followed overload"
        );
        assert_eq!(
            placement::controller_answers_within(
                Duration::ZERO,
                generate_at_the_front_door(&regular, None),
            )
            .await,
            StatusCode::OK
        );
        assert_eq!(
            (
                plain_sent.load(Ordering::SeqCst),
                own_sent.load(Ordering::SeqCst),
            ),
            (1, 0)
        );
        let body: GenerateRequest =
            serde_json::from_value(serde_json::json!({ "text": "hello", "model": MODEL }))
                .expect("a generate request");
        let pd_resp = placement::controller_answers_within(
            Duration::ZERO,
            pd.route_generate(
                None,
                &RouteRequestMeta::new(TenantKey::new("test-tenant")),
                body,
                MODEL,
            ),
        )
        .await;
        assert_eq!(pd_resp.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            (
                prefill_sent.load(Ordering::SeqCst),
                decode_sent.load(Ordering::SeqCst),
            ),
            (0, 0)
        );

        push(stated_doc);
        assert!(worker_overloaded(&app, &plain_url));
        assert!(worker_overloaded(&app, &prefill_url));
        assert!(worker_overloaded(&app, &own_url));
        assert_eq!(
            placement::controller_answers_within(
                Duration::ZERO,
                generate_at_the_front_door(&regular, None),
            )
            .await,
            StatusCode::SERVICE_UNAVAILABLE
        );

        stop.send(()).expect("controller serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("controller stops clean");
}
