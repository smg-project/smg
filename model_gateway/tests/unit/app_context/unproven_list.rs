use axum::http::header::RETRY_AFTER;

use super::*;
use crate::routers::error::extract_error_code_from_response;

const HOLDS_LONG: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "admissions":{"batch":{
        "load_limits":{"single":[{"limit":4,"metrics":[{"name":"sent.requests"}]}]},
        "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
            "queues":[{"priority":0,"size":4,"timeout_ms":30000}]}}},
    "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#;

const HOLDS_ONE: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "admissions":{"batch":{
        "load_limits":{"single":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
        "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
            "queues":[{"priority":0,"size":4,"timeout_ms":30000}]}}},
    "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#;

async fn while_it_waits<S: std::future::Future, R: std::fmt::Debug>(
    held: &mut (impl std::future::Future<Output = R> + Unpin),
    step: S,
) -> S::Output {
    let step = std::pin::pin!(step);
    match select(step, held).await {
        Either::Left((done, _)) => done,
        Either::Right((answered, _)) => panic!("the held request is answered {answered:?}"),
    }
}

async fn while_ask_waits<S: std::future::Future, R>(
    held: &mut (impl std::future::Future<Output = R> + Unpin),
    step: S,
) -> S::Output {
    let step = std::pin::pin!(step);
    match select(step, held).await {
        Either::Left((done, _)) => done,
        Either::Right(_) => panic!("the ask finished before the step completed"),
    }
}

async fn generate_answer(router: &Router, model: &str) -> Response {
    let request: GenerateRequest =
        serde_json::from_value(serde_json::json!({ "text": "hello", "model": model }))
            .expect("a generate request");
    router
        .route_typed_request(None, None, request, "/generate", model)
        .await
}

async fn transcribe_answer(router: &Router, model: &str) -> Response {
    let body = TranscriptionRequest {
        model: model.to_owned(),
        ..Default::default()
    };
    let audio = AudioFile {
        bytes: Bytes::from_static(b"RIFF-clip"),
        file_name: "clip.wav".to_owned(),
        content_type: Some("audio/wav".to_owned()),
    };
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    router
        .route_audio_transcriptions(None, &tenant, &body, audio, model)
        .await
}

fn assert_unavailable_with_retry_after(response: &Response, label: &str) {
    assert_eq!(
        response.status(),
        StatusCode::SERVICE_UNAVAILABLE,
        "{label}"
    );
    assert_eq!(
        extract_error_code_from_response(response),
        placement::NO_AVAILABLE_WORKERS_CODE,
        "{label}"
    );
    let hint = response
        .headers()
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok());
    assert_eq!(hint, Some("1"), "{label}");
}

fn assert_model_not_found(response: &Response, label: &str) {
    assert_eq!(response.status(), StatusCode::NOT_FOUND, "{label}");
    assert_eq!(
        extract_error_code_from_response(response),
        placement::MODEL_NOT_FOUND_CODE,
        "{label}"
    );
    assert!(!response.headers().contains_key(RETRY_AFTER), "{label}");
}

#[tokio::test]
async fn a_held_request_waits_for_a_worker_its_unproven_controller_was_not_told_yet() {
    let file = tempfile::NamedTempFile::new().expect("a spec file");
    std::fs::write(file.path(), HOLDS_LONG).expect("the spec is written");
    let mut controller = Controller::bind(controller_config())
        .await
        .expect("the controller binds");
    controller
        .identity_as_told("gateway")
        .expect("a listener of the configuration");
    controller
        .spec_file(file.path())
        .await
        .expect("the controller takes the file's spec");
    let address = controller
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut readiness = controller.readiness();
    let (store, holder) = (controller.store(), controller.workers());
    let (stop, stopped) = oneshot::channel::<()>();
    let served = controller.serve(async {
        let _ = stopped.await;
    });

    let gateway = async {
        assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.to_string()),
            ..RouterConfig::default()
        };
        let app = AppContext::from_config(config, 60, None, None)
            .await
            .expect("the gateway starts");
        let app = Arc::new(app);
        until("the session with the controller", || link(&app).stands()).await;
        let spec: PolicySpec = serde_json::from_str(HOLDS_LONG).expect("a policy spec");
        let pushed = spec.digest().expect("the spec's digest");
        let engine = app.policy_registry.engine().expect("the engine runs");
        let taken = || engine.spec().digest() == Some(pushed);
        until("the controller's spec in force", taken).await;
        let (kept_url, kept) = counting_worker().await;
        hold_here(&app, &kept_url);
        let router = Router::new(&app).await.expect("the HTTP router");

        let mut held = Box::pin(generate(&router));
        let past_two_asks = Duration::from_millis(2_300);
        while_it_waits(&mut held, tokio::time::sleep(past_two_asks)).await;
        let reached = kept.load(Ordering::SeqCst);
        assert_eq!(reached, 0, "a held request is sent nowhere");

        let (url, sent) = counting_worker().await;
        tell(&store, &holder, &url, Role::Single, MODEL);
        let answered = tokio::time::timeout(WITHIN, &mut held).await;
        let by_its_worker = Some(StatusCode::OK);
        assert_eq!(answered.ok(), by_its_worker, "its worker registered");
        let reached = (sent.load(Ordering::SeqCst), kept.load(Ordering::SeqCst));
        assert_eq!(reached, (1, 0), "the worker its controller named");

        stop.send(()).expect("the controller still serves");
    };
    let (served, ()) = tokio::join!(served, gateway);
    served.expect("the controller stops clean");
}

const MODEL_A: &str = "model-a";
const MODEL_B: &str = "model-b";
const GHOST: &str = "ghost-model";

#[tokio::test]
async fn a_held_http_request_whose_model_is_absent_once_proven_answers_503() {
    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    std::fs::write(&spec, HOLDS_LONG).expect("the spec is written");
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_LONG)
        .expect("a policy spec")
        .digest()
        .expect("the spec's digest");

    let first = replica_over(&lease, &spec).await;
    let first_addr = first
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut first_ready = first.readiness();
    let (store1, holder1) = (first.store(), first.workers());
    let (stop1, stopped1) = oneshot::channel::<()>();
    let served1 = first.serve(async {
        let _ = stopped1.await;
    });

    let gateway = async {
        assert_eq!(
            first_ready.wait_for(State::Leader).await,
            Some(State::Leader)
        );
        let (url_a, sent_a) = counting_worker().await;
        let (url_b, sent_b) = counting_worker().await;
        tell(&store1, &holder1, &url_a, Role::Single, MODEL_A);
        tell(&store1, &holder1, &url_b, Role::Single, MODEL_B);
        let (front, behind) = front_address(first_addr).await;
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(front.to_string()),
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts"),
        );
        until("both models followed", || {
            app.worker_registry.get_all().len() == 2
        })
        .await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            engine.spec().digest() == Some(pushed)
        })
        .await;
        let router = Router::new(&app).await.expect("the HTTP router");
        assert_eq!(generate_of(&router, MODEL_A).await, StatusCode::OK);
        assert_eq!(generate_of(&router, MODEL_B).await, StatusCode::OK);
        assert_eq!(
            (sent_a.load(Ordering::SeqCst), sent_b.load(Ordering::SeqCst)),
            (1, 1)
        );
        let led = link(&app).term_floor();

        stop1.send(()).expect("the first run still serves");
        until("the session's end", || !link(&app).stands()).await;

        let second = replica_over(&lease, &spec).await;
        let second_addr = second
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut second_ready = second.readiness();
        let (store2, holder2) = (second.store(), second.workers());
        let (stop2, stopped2) = oneshot::channel::<()>();
        let served2 = second.serve(async {
            let _ = stopped2.await;
        });

        let under_second = async {
            assert_eq!(
                second_ready.wait_for(State::Leader).await,
                Some(State::Leader)
            );
            behind.send_replace(second_addr);
            until("the session with the restarted controller", || {
                link(&app).stands() && link(&app).term_floor() > led
            })
            .await;
            tell(&store2, &holder2, &url_a, Role::Single, MODEL_A);

            let mut held_b = Box::pin(generate_answer(&router, MODEL_B));
            let mut held_tx = Box::pin(transcribe_answer(&router, MODEL_B));
            let mut held_ghost = Box::pin(generate_answer(&router, GHOST));
            let past_one_ask = Duration::from_millis(1_300);
            while_it_waits(&mut held_b, async {
                while_it_waits(&mut held_tx, async {
                    while_it_waits(&mut held_ghost, tokio::time::sleep(past_one_ask)).await;
                })
                .await;
            })
            .await;
            assert_eq!(
                sent_b.load(Ordering::SeqCst),
                1,
                "held requests sent nowhere"
            );

            // Wait for the proven list's relist to drop `MODEL_B` before polling the holds.
            until("the restarted controller drops model-b", || {
                app.worker_registry
                    .get_routing_snapshot(MODEL_B)
                    .pool(RoutingPool::HttpRegular)
                    .is_empty()
            })
            .await;

            let resp_b = tokio::time::timeout(WITHIN, held_b)
                .await
                .expect("held typed request answers once proven");
            assert_unavailable_with_retry_after(&resp_b, "held HTTP typed request for model-b");

            let resp_tx = tokio::time::timeout(WITHIN, held_tx)
                .await
                .expect("held transcription answers once proven");
            assert_unavailable_with_retry_after(&resp_tx, "held HTTP transcription for model-b");

            let resp_ghost = tokio::time::timeout(WITHIN, held_ghost)
                .await
                .expect("held unknown model answers once proven");
            assert_model_not_found(&resp_ghost, "held HTTP request for unknown model");
            assert_eq!(
                sent_b.load(Ordering::SeqCst),
                1,
                "refused requests sent nowhere"
            );

            assert_eq!(generate_of(&router, MODEL_A).await, StatusCode::OK);
            assert_eq!(sent_a.load(Ordering::SeqCst), 2);
            let fresh_b = generate_answer(&router, MODEL_B).await;
            assert_model_not_found(&fresh_b, "fresh HTTP request after relist");

            stop2.send(()).expect("the second run still serves");
        };
        let (served2, ()) = tokio::join!(served2, under_second);
        served2.expect("the second run stops clean");
    };
    let (served1, ()) = tokio::join!(served1, gateway);
    served1.expect("the first run stops clean");
}

#[tokio::test]
async fn a_held_streamed_http_request_whose_model_is_absent_once_proven_answers_503() {
    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    std::fs::write(&spec, HOLDS_LONG).expect("the spec is written");
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_LONG)
        .expect("a policy spec")
        .digest()
        .expect("the spec's digest");

    let first = replica_over(&lease, &spec).await;
    let first_addr = first
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut first_ready = first.readiness();
    let (store1, holder1) = (first.store(), first.workers());
    let (stop1, stopped1) = oneshot::channel::<()>();
    let served1 = first.serve(async {
        let _ = stopped1.await;
    });

    let gateway = async {
        assert_eq!(
            first_ready.wait_for(State::Leader).await,
            Some(State::Leader)
        );
        let (url_a, _sent_a) = counting_worker().await;
        let (url_b, sent_b) = counting_worker().await;
        tell(&store1, &holder1, &url_b, Role::Single, MODEL_B);
        let (front, behind) = front_address(first_addr).await;
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(front.to_string()),
            max_buffered_request_bytes: 0,
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts"),
        );
        until("model-b followed", || {
            app.worker_registry.get_all().len() == 1
        })
        .await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            engine.spec().digest() == Some(pushed)
        })
        .await;
        let router = Router::new(&app).await.expect("the HTTP router");
        let led = link(&app).term_floor();

        stop1.send(()).expect("the first run still serves");
        until("the session's end", || !link(&app).stands()).await;

        let second = replica_over(&lease, &spec).await;
        let second_addr = second
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut second_ready = second.readiness();
        let (store2, holder2) = (second.store(), second.workers());
        let (stop2, stopped2) = oneshot::channel::<()>();
        let served2 = second.serve(async {
            let _ = stopped2.await;
        });

        let under_second = async {
            assert_eq!(
                second_ready.wait_for(State::Leader).await,
                Some(State::Leader)
            );
            behind.send_replace(second_addr);
            until("the session with the restarted controller", || {
                link(&app).stands() && link(&app).term_floor() > led
            })
            .await;
            tell(&store2, &holder2, &url_a, Role::Single, MODEL_A);

            let mut held = Box::pin(streamed_answer_as(&router, "test-tenant"));
            let past_one_ask = Duration::from_millis(1_300);
            while_it_waits(&mut held, tokio::time::sleep(past_one_ask)).await;

            until(
                "the restarted controller replaces model-b with model-a",
                || {
                    app.worker_registry
                        .get_routing_snapshot(MODEL_B)
                        .pool(RoutingPool::HttpRegular)
                        .is_empty()
                },
            )
            .await;

            let answered = tokio::time::timeout(WITHIN, held)
                .await
                .expect("held streamed request answers once proven")
                .map_err(|_| "handed back for the buffered route")
                .expect("the streamed route answers the miss itself");
            assert_unavailable_with_retry_after(&answered, "held HTTP streamed request");
            assert_eq!(sent_b.load(Ordering::SeqCst), 0);

            stop2.send(()).expect("the second run still serves");
        };
        let (served2, ()) = tokio::join!(served2, under_second);
        served2.expect("the second run stops clean");
    };
    let (served1, ()) = tokio::join!(served1, gateway);
    served1.expect("the first run stops clean");
}

#[tokio::test]
async fn a_request_queued_before_restart_answers_503_when_resumed_after_relist() {
    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    std::fs::write(&spec, HOLDS_ONE).expect("the spec is written");
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_ONE)
        .expect("a policy spec")
        .digest()
        .expect("the spec's digest");

    let first = replica_over(&lease, &spec).await;
    let first_addr = first
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut first_ready = first.readiness();
    let (store1, holder1) = (first.store(), first.workers());
    let (stop1, stopped1) = oneshot::channel::<()>();
    let served1 = first.serve(async {
        let _ = stopped1.await;
    });

    let gateway = async {
        assert_eq!(
            first_ready.wait_for(State::Leader).await,
            Some(State::Leader)
        );
        let (url_a, taken_a, let_go_a) = holding_worker().await;
        let (url_b, taken_b, let_go_b) = holding_worker().await;
        tell(&store1, &holder1, &url_a, Role::Single, MODEL_A);
        tell(&store1, &holder1, &url_b, Role::Single, MODEL_B);
        let (front, behind) = front_address(first_addr).await;
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(front.to_string()),
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts"),
        );
        until("both models followed", || {
            app.worker_registry.get_all().len() == 2
        })
        .await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            engine.spec().digest() == Some(pushed)
        })
        .await;
        let router = Router::new(&app).await.expect("the HTTP router");

        let mut in_flight_b = Box::pin(generate_answer(&router, MODEL_B));
        while_it_waits(
            &mut in_flight_b,
            until("first model-b request reaches its worker", || {
                taken_b.load(Ordering::SeqCst) == 1
            }),
        )
        .await;

        let mut queued_b = Box::pin(generate_answer(&router, MODEL_B));
        while_it_waits(
            &mut queued_b,
            tokio::time::sleep(Duration::from_millis(250)),
        )
        .await;
        assert_eq!(taken_b.load(Ordering::SeqCst), 1, "second request queued");
        let led = link(&app).term_floor();

        // Keep `queued_b` unpolled across restart and relist so it wakes on the new session directly.
        stop1.send(()).expect("the first run still serves");
        until("the session's end", || !link(&app).stands()).await;
        let_go_b.notify_one();
        assert_eq!(in_flight_b.await.status(), StatusCode::OK);

        let second = replica_over(&lease, &spec).await;
        let second_addr = second
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut second_ready = second.readiness();
        let (store2, holder2) = (second.store(), second.workers());
        let (stop2, stopped2) = oneshot::channel::<()>();
        let served2 = second.serve(async {
            let _ = stopped2.await;
        });

        let under_second = async {
            assert_eq!(
                second_ready.wait_for(State::Leader).await,
                Some(State::Leader)
            );
            behind.send_replace(second_addr);
            until("the session with the restarted controller", || {
                link(&app).stands() && link(&app).term_floor() > led
            })
            .await;
            tell(&store2, &holder2, &url_a, Role::Single, MODEL_A);

            until("the restarted controller drops model-b", || {
                app.worker_registry
                    .get_routing_snapshot(MODEL_B)
                    .pool(RoutingPool::HttpRegular)
                    .is_empty()
            })
            .await;

            let resp_b = tokio::time::timeout(WITHIN, queued_b)
                .await
                .expect("queued request answers after relist");
            assert_unavailable_with_retry_after(
                &resp_b,
                "HTTP request queued before restart and resumed after relist",
            );
            assert_eq!(taken_b.load(Ordering::SeqCst), 1);

            // Explicit removal on the same healthy controller session still answers 404.
            let mut in_flight_a = Box::pin(generate_answer(&router, MODEL_A));
            while_it_waits(
                &mut in_flight_a,
                until("first model-a request reaches its worker", || {
                    taken_a.load(Ordering::SeqCst) == 1
                }),
            )
            .await;
            let mut queued_a = Box::pin(generate_answer(&router, MODEL_A));
            while_it_waits(
                &mut queued_a,
                tokio::time::sleep(Duration::from_millis(250)),
            )
            .await;
            let row = holder2
                .read_row_under(&url_a)
                .expect("model-a worker row on second controller");
            holder2
                .remove(&store2, row.id, row.revision)
                .expect("explicit removal succeeds");
            until("explicit removal empties model-a", || {
                app.worker_registry
                    .get_routing_snapshot(MODEL_A)
                    .pool(RoutingPool::HttpRegular)
                    .is_empty()
            })
            .await;
            let_go_a.notify_one();
            assert_eq!(in_flight_a.await.status(), StatusCode::OK);
            let resp_a = tokio::time::timeout(WITHIN, queued_a)
                .await
                .expect("queued request answers after healthy removal");
            assert_model_not_found(&resp_a, "queued request after same-session removal");

            stop2.send(()).expect("the second run still serves");
        };
        let (served2, ()) = tokio::join!(served2, under_second);
        served2.expect("the second run stops clean");
    };
    let (served1, ()) = tokio::join!(served1, gateway);
    served1.expect("the first run stops clean");
}

#[tokio::test]
async fn a_relist_during_the_first_controller_ask_keeps_candidate_evidence() {
    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    std::fs::write(&spec, HOLDS_LONG).expect("the spec is written");
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_LONG)
        .expect("a policy spec")
        .digest()
        .expect("the spec's digest");

    let first = replica_over(&lease, &spec).await;
    let first_addr = first
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut first_ready = first.readiness();
    let (store1, holder1) = (first.store(), first.workers());
    let (stop1, stopped1) = oneshot::channel::<()>();
    let served1 = first.serve(async {
        let _ = stopped1.await;
    });

    let gateway = async {
        assert_eq!(
            first_ready.wait_for(State::Leader).await,
            Some(State::Leader)
        );
        let (url_a, _) = counting_worker().await;
        let (url_b, _) = counting_worker().await;
        tell(&store1, &holder1, &url_a, Role::Single, MODEL_A);
        tell(&store1, &holder1, &url_b, Role::Single, MODEL_B);
        let (front, behind) = front_address(first_addr).await;
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(front.to_string()),
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts"),
        );
        until("both models followed", || {
            app.worker_registry.get_all().len() == 2
        })
        .await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            engine.spec().digest() == Some(pushed)
        })
        .await;
        let led = link(&app).term_floor();

        stop1.send(()).expect("the first run still serves");
        until("the session's end", || !link(&app).stands()).await;

        let second = replica_over(&lease, &spec).await;
        let second_addr = second
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut second_ready = second.readiness();
        let (store2, holder2) = (second.store(), second.workers());
        let (stop2, stopped2) = oneshot::channel::<()>();
        let served2 = second.serve(async {
            let _ = stopped2.await;
        });

        let under_second = async {
            assert_eq!(
                second_ready.wait_for(State::Leader).await,
                Some(State::Leader)
            );
            behind.send_replace(second_addr);
            until("the session with the restarted controller", || {
                link(&app).stands() && link(&app).term_floor() > led
            })
            .await;
            tell(&store2, &holder2, &url_a, Role::Single, MODEL_A);

            let own = placement::OwnPlacer(app.policy_registry.engine());
            let placement::Decider::Controller(asking) = own.decider(&app.policy_registry) else {
                panic!("gateway is under controller");
            };
            placement::controller_answers_within(WITHIN, async {
                let hold = placement::RequestHold::default();
                let inputs = PlacementInputs {
                    hold: Some(&hold),
                    ..PlacementInputs::default()
                };
                // Issue the first ask while MODEL_B is still in the local snapshot.
                let asked = asking
                    .ask(
                        &app.worker_registry,
                        MODEL_B,
                        RoutingPool::HttpRegular,
                        None,
                        &inputs,
                        Stated::nothing(),
                    )
                    .await;

                // Relist empties MODEL_B before the gateway reads the snapshot for dispatch.
                until("relist empties model-b", || {
                    app.worker_registry
                        .get_routing_snapshot(MODEL_B)
                        .pool(RoutingPool::HttpRegular)
                        .is_empty()
                })
                .await;

                let empty = app.worker_registry.get_routing_snapshot(MODEL_B);
                let _ = asking.placer().select_single_of(
                    &app.worker_registry,
                    &app.policy_registry,
                    MODEL_B,
                    &empty,
                    RoutingPool::HttpRegular,
                    None,
                    inputs,
                    Stated::nothing,
                    Some(asked),
                );
                let turn = placement::turn(hold, &app.policy_registry)
                    .expect("unproven Busy answer holds the request");
                let hold = tokio::time::timeout(WITHIN, turn)
                    .await
                    .expect("turn arrives")
                    .expect("hold continues");

                let inputs = PlacementInputs {
                    hold: Some(&hold),
                    ..PlacementInputs::default()
                };
                let asked = asking
                    .ask(
                        &app.worker_registry,
                        MODEL_B,
                        RoutingPool::HttpRegular,
                        None,
                        &inputs,
                        Stated::nothing(),
                    )
                    .await;
                let empty = app.worker_registry.get_routing_snapshot(MODEL_B);
                let miss = asking
                    .placer()
                    .select_single_of(
                        &app.worker_registry,
                        &app.policy_registry,
                        MODEL_B,
                        &empty,
                        RoutingPool::HttpRegular,
                        None,
                        inputs,
                        Stated::nothing,
                        Some(asked),
                    )
                    .expect_err("proven controller sheds absent model-b");
                assert!(!hold.waits(), "proven controller answers with a shed, not a hold");
                let failure = placement::miss_failure(miss.clone(), &[], MODEL_B, false);
                assert!(
                    matches!(failure, PlacementFailure::ShedUnder(_)),
                    "relist during first ask should shed 503, got {failure:?}"
                );
                let rejoined = app
                    .worker_registry
                    .get_routing_snapshot(MODEL_A)
                    .pool(RoutingPool::HttpRegular)
                    .clone();
                let non_empty = placement::miss_failure(miss, &rejoined, MODEL_B, false);
                assert!(
                    matches!(non_empty, PlacementFailure::ShedUnder(_)),
                    "LostPoolShed must also classify as ShedUnder when candidates repopulate, got {non_empty:?}"
                );
            })
            .await;

            stop2.send(()).expect("the second run still serves");
        };
        let (served2, ()) = tokio::join!(served2, under_second);
        served2.expect("the second run stops clean");
    };
    let (served1, ()) = tokio::join!(served1, gateway);
    served1.expect("the first run stops clean");
}

#[tokio::test]
async fn an_unasked_hold_preserves_the_controller_wait_mark() {
    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    let mut local_spec: serde_json::Value = serde_json::from_str(HOLDS_ONE).expect("spec json");
    local_spec["admissions"]["batch"]["share"] = serde_json::json!(1.0);
    let local_text = local_spec.to_string();
    std::fs::write(&spec, &local_text).expect("the spec is written");
    let pushed = serde_json::from_str::<PolicySpec>(&local_text)
        .expect("a policy spec")
        .digest()
        .expect("the spec's digest");

    let first = replica_over(&lease, &spec).await;
    let first_addr = first
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut first_ready = first.readiness();
    let (store1, holder1) = (first.store(), first.workers());
    let (stop1, stopped1) = oneshot::channel::<()>();
    let served1 = first.serve(async {
        let _ = stopped1.await;
    });

    let gateway = async {
        assert_eq!(
            first_ready.wait_for(State::Leader).await,
            Some(State::Leader)
        );
        let (url_a, _) = counting_worker().await;
        let (url_b, _) = counting_worker().await;
        tell(&store1, &holder1, &url_a, Role::Single, MODEL_A);
        tell(&store1, &holder1, &url_b, Role::Single, MODEL_B);
        let (front, behind) = front_address(first_addr).await;
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(front.to_string()),
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts"),
        );
        until("both models followed", || {
            app.worker_registry.get_all().len() == 2
        })
        .await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            engine.spec().digest() == Some(pushed)
        })
        .await;
        let led = link(&app).term_floor();

        stop1.send(()).expect("the first run still serves");
        until("the session's end", || !link(&app).stands()).await;

        let second = replica_over(&lease, &spec).await;
        let second_addr = second
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut second_ready = second.readiness();
        let (store2, holder2) = (second.store(), second.workers());
        let (stop2, stopped2) = oneshot::channel::<()>();
        let served2 = second.serve(async {
            let _ = stopped2.await;
        });

        let under_second = async {
            assert_eq!(
                second_ready.wait_for(State::Leader).await,
                Some(State::Leader)
            );
            behind.send_replace(second_addr);
            until("the session with the restarted controller", || {
                link(&app).stands() && link(&app).term_floor() > led
            })
            .await;
            tell(&store2, &holder2, &url_a, Role::Single, MODEL_A);

            let own = placement::OwnPlacer(app.policy_registry.engine());
            let placement::Decider::Controller(asking) = own.decider(&app.policy_registry) else {
                panic!("gateway is under controller");
            };
            placement::controller_answers_within(WITHIN, async {
                let hold = placement::RequestHold::default();
                let inputs = PlacementInputs {
                    hold: Some(&hold),
                    ..PlacementInputs::default()
                };
                let asked = asking
                    .ask(
                        &app.worker_registry,
                        MODEL_B,
                        RoutingPool::HttpRegular,
                        None,
                        &inputs,
                        Stated::nothing(),
                    )
                    .await;
                let snapshot = app.worker_registry.get_routing_snapshot(MODEL_B);
                let _ = asking.placer().select_single_of(
                    &app.worker_registry,
                    &app.policy_registry,
                    MODEL_B,
                    &snapshot,
                    RoutingPool::HttpRegular,
                    None,
                    inputs,
                    Stated::nothing,
                    Some(asked),
                );
                let turn = placement::turn(hold, &app.policy_registry).expect("busy ask holds");
                let hold = tokio::time::timeout(WITHIN, turn)
                    .await
                    .expect("turn arrives")
                    .expect("hold continues");

                // Saturate local admission and run an unasked placement (`answer: None`), which holds locally.
                let occupier = own
                    .select_single(
                        &app.worker_registry,
                        &app.policy_registry,
                        MODEL_B,
                        RoutingPool::HttpRegular,
                        None,
                        PlacementInputs::default(),
                        Stated::nothing,
                    )
                    .expect("local slot available");
                let inputs = PlacementInputs {
                    hold: Some(&hold),
                    ..PlacementInputs::default()
                };
                let _ = asking.placer().select_single_of(
                    &app.worker_registry,
                    &app.policy_registry,
                    MODEL_B,
                    &snapshot,
                    RoutingPool::HttpRegular,
                    None,
                    inputs,
                    Stated::nothing,
                    None,
                );
                assert!(
                    hold.waits(),
                    "unasked local placement holds while saturated"
                );
                let turn = placement::turn(hold, &app.policy_registry)
                    .expect("unasked local placement yields a turn");
                drop(occupier);
                let hold = tokio::time::timeout(WITHIN, turn)
                    .await
                    .expect("local turn arrives")
                    .expect("local hold continues");

                until("relist empties model-b", || {
                    app.worker_registry
                        .get_routing_snapshot(MODEL_B)
                        .pool(RoutingPool::HttpRegular)
                        .is_empty()
                })
                .await;

                let inputs = PlacementInputs {
                    hold: Some(&hold),
                    ..PlacementInputs::default()
                };
                let asked = asking
                    .ask(
                        &app.worker_registry,
                        MODEL_B,
                        RoutingPool::HttpRegular,
                        None,
                        &inputs,
                        Stated::nothing(),
                    )
                    .await;
                let empty = app.worker_registry.get_routing_snapshot(MODEL_B);
                let miss = asking
                    .placer()
                    .select_single_of(
                        &app.worker_registry,
                        &app.policy_registry,
                        MODEL_B,
                        &empty,
                        RoutingPool::HttpRegular,
                        None,
                        inputs,
                        Stated::nothing,
                        Some(asked),
                    )
                    .expect_err("proven controller sheds absent model-b");
                assert!(!hold.waits(), "final refusal leaves no outstanding wait");
                assert_ne!(
                    miss,
                    placement::SingleMiss::UNSAID,
                    "proven controller must answer with a shed, not a hold"
                );
                let failure = placement::miss_failure(miss, &[], MODEL_B, false);
                assert!(
                    matches!(failure, PlacementFailure::ShedUnder(_)),
                    "unasked hold must not clear controller wait mark, got {failure:?}"
                );
            })
            .await;

            stop2.send(()).expect("the second run still serves");
        };
        let (served2, ()) = tokio::join!(served2, under_second);
        served2.expect("the second run stops clean");
    };
    let (served1, ()) = tokio::join!(served1, gateway);
    served1.expect("the first run stops clean");
}

#[cfg(feature = "gateway-api")]
#[tokio::test]
async fn a_scoped_http_request_held_across_restart_keeps_inference_pool_unavailable() {
    use smg_worker::{
        inference_pool::{
            InferencePoolKey, INFERENCE_POOL_DISCOVERY_PROVIDER, INFERENCE_POOL_LABEL,
        },
        labels::DISCOVERY_PROVIDER_LABEL,
    };

    use crate::routers::inference_pool::InferencePoolScope;

    let dir = lease_dir();
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    std::fs::write(&spec, HOLDS_LONG).expect("the spec is written");
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_LONG)
        .expect("a policy spec")
        .digest()
        .expect("the spec's digest");

    let first = replica_over(&lease, &spec).await;
    let first_addr = first
        .addresses()
        .of(Scope::Gateway)
        .expect("the gateway scope is mounted");
    let mut first_ready = first.readiness();
    let (store1, holder1) = (first.store(), first.workers());
    let (stop1, stopped1) = oneshot::channel::<()>();
    let served1 = first.serve(async {
        let _ = stopped1.await;
    });

    let gateway = async {
        assert_eq!(
            first_ready.wait_for(State::Leader).await,
            Some(State::Leader)
        );
        let (url_a, _) = counting_worker().await;
        let (url_b, sent_b) = counting_worker().await;
        tell(&store1, &holder1, &url_a, Role::Single, MODEL_A);
        let scoped_b = BasicWorkerBuilder::new(&url_b)
            .model(ModelCard::new(MODEL_B))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .label(INFERENCE_POOL_LABEL, "default/pool-b")
            .label(DISCOVERY_PROVIDER_LABEL, INFERENCE_POOL_DISCOVERY_PROVIDER)
            .build();
        let mut facts_b = worker_host::facts(&scoped_b, None);
        facts_b.incarnation = 1;
        let id = holder1
            .upsert(&store1, facts_b, Registrant::Control)
            .expect("upsert scoped worker")
            .id();
        let rev = holder1.read_row(id).expect("row stands").revision;
        holder1.connect_row(&store1, id, rev);

        let (front, behind) = front_address(first_addr).await;
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(front.to_string()),
            ..RouterConfig::default()
        };
        let app = Arc::new(
            AppContext::from_config(config, 60, None, None)
                .await
                .expect("the gateway starts"),
        );
        let key = InferencePoolKey::new("default", "pool-b").expect("pool key");
        until("scoped model-b followed", || {
            app.worker_registry
                .get_routing_snapshot(MODEL_B)
                .routing()
                .inference_pool(&key)
                .is_some_and(|counts| counts.http() == 1)
        })
        .await;
        let engine = app.policy_registry.engine().expect("the engine runs");
        until("the controller's spec in force", || {
            engine.spec().digest() == Some(pushed)
        })
        .await;
        let router = Router::new(&app).await.expect("the HTTP router");
        let led = link(&app).term_floor();

        stop1.send(()).expect("the first run still serves");
        until("the session's end", || !link(&app).stands()).await;

        let second = replica_over(&lease, &spec).await;
        let second_addr = second
            .addresses()
            .of(Scope::Gateway)
            .expect("the gateway scope is mounted");
        let mut second_ready = second.readiness();
        let (store2, holder2) = (second.store(), second.workers());
        let (stop2, stopped2) = oneshot::channel::<()>();
        let served2 = second.serve(async {
            let _ = stopped2.await;
        });

        let under_second = async {
            assert_eq!(
                second_ready.wait_for(State::Leader).await,
                Some(State::Leader)
            );
            behind.send_replace(second_addr);
            until("the session with the restarted controller", || {
                link(&app).stands() && link(&app).term_floor() > led
            })
            .await;
            tell(&store2, &holder2, &url_a, Role::Single, MODEL_A);

            let scope = Arc::new(InferencePoolScope::new(key, None));
            let caller = RouteRequestMeta::new(TenantKey::new("test-tenant")).with_extension(scope);
            let request: GenerateRequest =
                serde_json::from_value(serde_json::json!({ "text": "hello", "model": MODEL_B }))
                    .expect("a generate request");
            let mut held = Box::pin(router.route_typed_request(
                None,
                Some(&caller),
                request,
                "/generate",
                MODEL_B,
            ));
            while_it_waits(&mut held, tokio::time::sleep(Duration::from_millis(1_300))).await;

            until("the restarted controller drops model-b", || {
                app.worker_registry
                    .get_routing_snapshot(MODEL_B)
                    .pool(RoutingPool::HttpRegular)
                    .is_empty()
            })
            .await;

            let resp = tokio::time::timeout(WITHIN, held)
                .await
                .expect("held scoped request answers once proven");
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                extract_error_code_from_response(&resp),
                "inference_pool_unavailable"
            );
            assert!(!resp.headers().contains_key(RETRY_AFTER));
            assert_eq!(sent_b.load(Ordering::SeqCst), 0);

            stop2.send(()).expect("the second run still serves");
        };
        let (served2, ()) = tokio::join!(served2, under_second);
        served2.expect("the second run stops clean");
    };
    let (served1, ()) = tokio::join!(served1, gateway);
    served1.expect("the first run stops clean");
}

pub(crate) mod scripted {
    use std::{
        pin::Pin,
        sync::{
            atomic::{AtomicBool, AtomicU64, Ordering},
            Arc, Mutex,
        },
    };

    use futures::{Stream, StreamExt};
    use smg_grand_central::{
        document::PolicySpec,
        service::proto::{
            self,
            grand_central_server::{GrandCentral, GrandCentralServer},
        },
    };
    use tokio::sync::mpsc;
    use tokio_stream::wrappers::UnboundedReceiverStream;
    use tonic::{transport::Server, Request, Response, Status, Streaming};

    use crate::routers::grpc::test_engine::serve_on_loopback;

    type BoxStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send + 'static>>;
    type SessionRx =
        Arc<Mutex<Option<mpsc::UnboundedReceiver<Result<proto::ControllerFrame, Status>>>>>;
    type DecideAnsRx =
        Arc<Mutex<Option<mpsc::UnboundedReceiver<Result<proto::DecideAnswer, Status>>>>>;

    struct Service {
        decide_window: u32,
        spec_push: Option<proto::SpecPush>,
        closed: Arc<AtomicBool>,
        term: Arc<AtomicU64>,
        session_rx: SessionRx,
        decide_req_tx: mpsc::UnboundedSender<proto::DecideRequest>,
        decide_ans_rx: DecideAnsRx,
    }

    #[tonic::async_trait]
    impl GrandCentral for Service {
        type SessionStream = BoxStream<proto::ControllerFrame>;
        type DecideStream = BoxStream<proto::DecideAnswer>;
        type WatchWorkersStream = BoxStream<proto::WorkerEvent>;
        type WatchRegimeStream = BoxStream<proto::Regime>;
        type ReplicateStream = BoxStream<proto::ReplicationBatch>;

        async fn session(
            &self,
            request: Request<Streaming<proto::GatewayFrame>>,
        ) -> Result<Response<Self::SessionStream>, Status> {
            if self.closed.load(Ordering::SeqCst) {
                return Err(Status::unavailable("closed"));
            }
            let mut incoming = request.into_inner();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stub stream drainer exits when client drops"
            )]
            tokio::spawn(async move { while let Ok(Some(_)) = incoming.message().await {} });
            let rx = self
                .session_rx
                .lock()
                .expect("session lock")
                .take()
                .ok_or_else(|| Status::unavailable("session already taken"))?;
            let mut principal = proto::Principal::default();
            principal.subject = "gateway".to_owned();
            principal.scope = proto::principal::Scope::Gateway.into();
            let mut body = proto::Welcome::default();
            body.protocol = 3;
            body.generation = 1;
            body.controller_id = "scripted".to_owned();
            body.principal = Some(principal);
            body.decide_window = self.decide_window;
            body.max_decide_streams = 1;
            body.dispatch_ttl_ms = 5_000;
            body.grace_period_ms = 10_000;
            body.leader_poll_ms = 1_000;
            let term = self.term.load(Ordering::SeqCst);
            let mut welcome = proto::ControllerFrame::default();
            welcome.seq = 1;
            welcome.term = term;
            welcome.gateways = Some(1);
            welcome.frame = Some(proto::controller_frame::Frame::Welcome(body));
            let mut first = vec![Ok(welcome)];
            if let Some(push) = self.spec_push.clone() {
                let mut frame = proto::ControllerFrame::default();
                frame.seq = 2;
                frame.term = term;
                frame.gateways = Some(1);
                frame.frame = Some(proto::controller_frame::Frame::Spec(push));
                first.push(Ok(frame));
            }
            let stream = futures::stream::iter(first).chain(UnboundedReceiverStream::new(rx));
            Ok(Response::new(Box::pin(stream)))
        }

        async fn decide(
            &self,
            request: Request<Streaming<proto::DecideRequest>>,
        ) -> Result<Response<Self::DecideStream>, Status> {
            if self.closed.load(Ordering::SeqCst) {
                return Err(Status::unavailable("closed"));
            }
            let mut incoming = request.into_inner();
            let req_tx = self.decide_req_tx.clone();
            #[expect(
                clippy::disallowed_methods,
                reason = "test stub stream reader exits when client drops"
            )]
            tokio::spawn(async move {
                while let Ok(Some(req)) = incoming.message().await {
                    let _ = req_tx.send(req);
                }
            });
            let rx = self
                .decide_ans_rx
                .lock()
                .expect("decide lock")
                .take()
                .ok_or_else(|| Status::unavailable("decide already taken"))?;
            Ok(Response::new(Box::pin(UnboundedReceiverStream::new(rx))))
        }

        async fn watch_workers(
            &self,
            _request: Request<proto::WatchWorkersRequest>,
        ) -> Result<Response<Self::WatchWorkersStream>, Status> {
            Ok(Response::new(Box::pin(futures::stream::pending())))
        }

        async fn register_worker(
            &self,
            _request: Request<proto::RegisterWorkerRequest>,
        ) -> Result<Response<proto::WorkerEvent>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn patch_worker(
            &self,
            _request: Request<proto::PatchWorkerRequest>,
        ) -> Result<Response<proto::WorkerEvent>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn deregister_worker(
            &self,
            _request: Request<proto::DeregisterWorkerRequest>,
        ) -> Result<Response<proto::WorkerEvent>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn get_snapshot(
            &self,
            _request: Request<proto::SnapshotRequest>,
        ) -> Result<Response<proto::Snapshot>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn explain(
            &self,
            _request: Request<proto::ExplainRequest>,
        ) -> Result<Response<proto::DecisionRecord>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn apply_policy_spec(
            &self,
            _request: Request<proto::ApplyRequest>,
        ) -> Result<Response<proto::ApplyResult>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn get_policy_spec(
            &self,
            _request: Request<proto::GetPolicySpecRequest>,
        ) -> Result<Response<proto::PolicySpecDocument>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn rollback_policy_spec(
            &self,
            _request: Request<proto::RollbackRequest>,
        ) -> Result<Response<proto::ApplyResult>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn leader(
            &self,
            _request: Request<proto::LeaderRequest>,
        ) -> Result<Response<proto::LeaderInfo>, Status> {
            if self.closed.load(Ordering::SeqCst) {
                return Err(Status::unavailable("closed"));
            }
            let mut info = proto::LeaderInfo::default();
            info.controller_id = "scripted".to_owned();
            info.term = self.term.load(Ordering::SeqCst);
            info.is_leader = true;
            info.protocol_min = 1;
            info.protocol_max = 3;
            Ok(Response::new(info))
        }

        async fn step_down(
            &self,
            _request: Request<proto::StepDownRequest>,
        ) -> Result<Response<proto::Ack>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn watch_regime(
            &self,
            _request: Request<proto::RegimeRequest>,
        ) -> Result<Response<Self::WatchRegimeStream>, Status> {
            Err(Status::unimplemented(""))
        }

        async fn replicate(
            &self,
            _request: Request<Streaming<proto::ReplicaFrame>>,
        ) -> Result<Response<Self::ReplicateStream>, Status> {
            Err(Status::unimplemented(""))
        }
    }

    pub(crate) struct ScriptedController {
        pub(crate) address: std::net::SocketAddr,
        closed: Arc<AtomicBool>,
        term: Arc<AtomicU64>,
        session_rx: SessionRx,
        decide_ans_rx: DecideAnsRx,
        session_tx: Option<mpsc::UnboundedSender<Result<proto::ControllerFrame, Status>>>,
        pub(crate) decide_req_rx: mpsc::UnboundedReceiver<proto::DecideRequest>,
        decide_ans_tx: Option<mpsc::UnboundedSender<Result<proto::DecideAnswer, Status>>>,
        server: tokio::task::JoinHandle<()>,
    }

    impl ScriptedController {
        pub(crate) async fn start(decide_window: u32, spec_json: Option<&str>) -> Self {
            let spec_push = spec_json.map(|doc| {
                let spec: PolicySpec = serde_json::from_str(doc).expect("valid policy spec");
                let digest = spec.digest().expect("spec digest");
                let mut push = proto::SpecPush::default();
                push.generation = 1;
                push.digest = digest.to_string();
                push.document = doc.as_bytes().to_vec();
                push.format = "json".to_owned();
                push
            });
            let (session_tx, session_rx) = mpsc::unbounded_channel();
            let (decide_req_tx, decide_req_rx) = mpsc::unbounded_channel();
            let (decide_ans_tx, decide_ans_rx) = mpsc::unbounded_channel();
            let closed = Arc::new(AtomicBool::new(false));
            let term = Arc::new(AtomicU64::new(1));
            let session_rx = Arc::new(Mutex::new(Some(session_rx)));
            let decide_ans_rx = Arc::new(Mutex::new(Some(decide_ans_rx)));
            let svc = Service {
                decide_window,
                spec_push,
                closed: Arc::clone(&closed),
                term: Arc::clone(&term),
                session_rx: Arc::clone(&session_rx),
                decide_req_tx,
                decide_ans_rx: Arc::clone(&decide_ans_rx),
            };
            let router = Server::builder().add_service(GrandCentralServer::new(svc));
            let (address, server) = serve_on_loopback(router).await;
            Self {
                address,
                closed,
                term,
                session_rx,
                decide_ans_rx,
                session_tx: Some(session_tx),
                decide_req_rx,
                decide_ans_tx: Some(decide_ans_tx),
                server,
            }
        }

        pub(crate) async fn next_request(&mut self) -> proto::DecideRequest {
            tokio::time::timeout(super::WITHIN, self.decide_req_rx.recv())
                .await
                .expect("decide request arrives")
                .expect("decide stream open")
        }

        pub(crate) fn send_shed(&self, req: &proto::DecideRequest, term: u64) {
            let mut shed = proto::Shed::default();
            shed.reason = proto::ShedReason::NoEndpoints.into();
            shed.emptied_by = "healthy".to_owned();
            let mut decision = proto::Decision::default();
            decision.outcome = Some(proto::decision::Outcome::Shed(shed));
            let mut answer = proto::DecideAnswer::default();
            answer.request_id = req.request_id.clone();
            answer.term = term;
            answer.answer = Some(proto::decide_answer::Answer::Decision(decision));
            self.decide_ans_tx
                .as_ref()
                .expect("decide stream open")
                .send(Ok(answer))
                .expect("send shed");
        }

        pub(crate) fn send_busy(&self, req: &proto::DecideRequest, term: u64) {
            let mut answer = proto::DecideAnswer::default();
            answer.request_id = req.request_id.clone();
            answer.term = term;
            answer.answer = Some(proto::decide_answer::Answer::Busy(proto::Busy::default()));
            self.decide_ans_tx
                .as_ref()
                .expect("decide stream open")
                .send(Ok(answer))
                .expect("send busy");
        }

        pub(crate) fn send_queue(&self, req: &proto::DecideRequest, ticket: u64, term: u64) {
            let mut queue = proto::Queue::default();
            queue.ticket = ticket;
            queue.max_wait_micros = 30_000_000;
            let mut decision = proto::Decision::default();
            decision.outcome = Some(proto::decision::Outcome::Queue(queue));
            let mut answer = proto::DecideAnswer::default();
            answer.request_id = req.request_id.clone();
            answer.term = term;
            answer.answer = Some(proto::decide_answer::Answer::Decision(decision));
            self.decide_ans_tx
                .as_ref()
                .expect("decide stream open")
                .send(Ok(answer))
                .expect("send queue");
        }

        pub(crate) fn send_credit(&self, window: u32, term: u64) {
            let mut credit = proto::Credit::default();
            credit.window = window;
            let mut answer = proto::DecideAnswer::default();
            answer.term = term;
            answer.answer = Some(proto::decide_answer::Answer::Credit(credit));
            self.decide_ans_tx
                .as_ref()
                .expect("decide stream open")
                .send(Ok(answer))
                .expect("send credit");
        }

        pub(crate) fn send_turn(&self, ticket: u64, term: u64) {
            let mut turns = proto::Turns::default();
            turns.tickets = vec![ticket];
            let mut frame = proto::ControllerFrame::default();
            frame.seq = term + 10;
            frame.term = term;
            frame.gateways = Some(1);
            frame.frame = Some(proto::controller_frame::Frame::Turns(turns));
            self.session_tx
                .as_ref()
                .expect("session stream open")
                .send(Ok(frame))
                .expect("send turn");
        }

        pub(crate) fn close_streams(&mut self) {
            self.closed.store(true, Ordering::SeqCst);
            self.decide_ans_tx.take();
            self.session_tx.take();
        }

        pub(crate) fn reopen_session(&mut self, term: u64) {
            let (session_tx, session_rx) = mpsc::unbounded_channel();
            let (decide_ans_tx, decide_ans_rx) = mpsc::unbounded_channel();
            self.term.store(term, Ordering::SeqCst);
            *self.session_rx.lock().expect("session lock") = Some(session_rx);
            *self.decide_ans_rx.lock().expect("decide lock") = Some(decide_ans_rx);
            self.session_tx = Some(session_tx);
            self.decide_ans_tx = Some(decide_ans_tx);
            self.closed.store(false, Ordering::SeqCst);
        }
    }

    impl Drop for ScriptedController {
        fn drop(&mut self) {
            self.server.abort();
        }
    }
}

fn register_http_worker(app: &AppContext, url: &str, model: &str) {
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .model(ModelCard::new(model))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Http)
            .health_config(no_health_check())
            .build(),
    );
    worker.set_status(WorkerStatus::Ready);
    app.worker_registry
        .register(worker)
        .expect("register http worker");
}

fn register_grpc_pair(app: &AppContext, prefill_url: &str, decode_url: &str, model: &str) {
    for (url, kind) in [
        (prefill_url, WorkerType::Prefill),
        (decode_url, WorkerType::Decode),
    ] {
        let mut labels = HashMap::new();
        labels.insert("kv_connector".to_owned(), "NixlConnector".to_owned());
        let worker: Arc<dyn Worker> = Arc::new(
            BasicWorkerBuilder::new(url)
                .model(ModelCard::new(model))
                .worker_type(kind)
                .connection_mode(ConnectionMode::Grpc)
                .labels(labels)
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        app.worker_registry
            .register(worker)
            .expect("register grpc worker");
    }
}

const HOLDS_PD_ONE: &str = r#"{"apiVersion":"smg.policy/v1","generation":1,
    "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
    "admissions":{"batch":{
        "load_limits":{"prefill":[{"limit":1,"metrics":[{"name":"sent.requests"}]}]},
        "scheduler":{"mode":"enforce","retry_after_s":{"min":3,"max":3},
            "queues":[{"priority":0,"size":4,"timeout_ms":30000}]}}},
    "bindings":[{"match":{"model":"*"},"plan":"pd-pair",
        "profile":{"prefill":"p","decode":"p"},"admission":"batch"}]}"#;

#[tokio::test]
async fn a_pd_pair_shed_by_controller_before_link_close_does_not_dispatch_locally() {
    let mut ctrl = scripted::ScriptedController::start(4, Some(HOLDS_PD_ONE)).await;
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_PD_ONE)
        .expect("pd spec")
        .digest()
        .expect("digest");
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("session open", || link(&app).stands()).await;
    let engine = app.policy_registry.engine().expect("engine runs");
    until("pd spec applied", || engine.spec().digest() == Some(pushed)).await;
    register_grpc_pair(
        &app,
        "grpc://127.0.0.1:41001",
        "grpc://127.0.0.1:41002",
        MODEL_B,
    );

    let own = placement::OwnPlacer(app.policy_registry.engine());
    let placement::Decider::Controller(asking) = own.decider(&app.policy_registry) else {
        panic!("gateway is under controller");
    };
    let pairs = app
        .worker_registry
        .get_routing_snapshot(MODEL_B)
        .pd_pairs(PdWire::Grpc, app.policy_registry.pd_pairing_mode());
    assert!(pairs.can_pair(), "ready PD pair stands locally");

    placement::controller_answers_within(WITHIN, async {
        let mut ask = Box::pin(
            asking
                .ask_pair(
                    &app.worker_registry,
                    &app.policy_registry,
                    MODEL_B,
                    &pairs,
                    None,
                    PlacementInputs::default(),
                    Stated::nothing(),
                    None::<placement::NoEncode>,
                )
                .expect("ask pair created"),
        );
        assert!(futures::poll!(ask.as_mut()).is_pending(), "ask in flight");
        let req = ctrl.next_request().await;
        ctrl.send_shed(&req, 2);
        until("reply delivered to link", || link(&app).term_floor() >= 2).await;
        ctrl.close_streams();
        until("link closed before waiter resumes", || !link(&app).stands()).await;

        let asked = ask.await;
        let placed = select_pair(
            &app.worker_registry,
            &app.policy_registry,
            MODEL_B,
            &pairs,
            None,
            None,
            PlacementInputs::default(),
            Stated::nothing,
            Some(asked),
        );
        assert!(
            placed.is_err(),
            "controller NoEndpoints shed must not retry locally after link close"
        );
    })
    .await;
}

async fn streamed_body_as(
    router: &Router,
    tenant: &str,
    body: String,
) -> Result<Response, Request<Body>> {
    let mut request = Request::builder()
        .method(Method::POST)
        .uri("/generate")
        .header(CONTENT_TYPE, "application/json")
        .header(CONTENT_LENGTH, body.len())
        .body(Body::from(body))
        .expect("a request");
    request
        .extensions_mut()
        .insert(RouteRequestMeta::new(TenantKey::new(tenant)));
    router
        .route_streaming_request(request, "/generate", false)
        .await
}

async fn route_handed_back(
    router: &Router,
    ctrl: &mut scripted::ScriptedController,
    handed: Request<Body>,
    term: u64,
) -> (Response, usize) {
    let (parts, body) = handed.into_parts();
    let caller = parts
        .extensions
        .get::<RouteRequestMeta>()
        .expect("caller meta preserved");
    let bytes = axum::body::to_bytes(body, usize::MAX)
        .await
        .expect("read handed-back body");
    let request: GenerateRequest =
        serde_json::from_slice(&bytes).expect("deserialize handed-back generate request");
    let model = request.model.clone();
    let mut buffered =
        Box::pin(router.route_typed_request(None, Some(caller), request, "/generate", &model));
    let mut asked_again = 0usize;
    let answer = tokio::time::timeout(WITHIN, async {
        loop {
            let extra = match select(&mut buffered, Box::pin(ctrl.decide_req_rx.recv())).await {
                Either::Left((resp, _)) => break resp,
                Either::Right((Some(extra), _)) => extra,
                Either::Right((None, _)) => panic!("decide stream closed"),
            };
            asked_again += 1;
            ctrl.send_shed(&extra, term + asked_again as u64);
        }
    })
    .await
    .expect("buffered handback finishes");
    (answer, asked_again)
}

#[tokio::test]
async fn a_streamed_http_relist_during_the_first_ask_preserves_503_refusal() {
    let mut ctrl = scripted::ScriptedController::start(4, Some(HOLDS_LONG)).await;
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_LONG)
        .expect("spec")
        .digest()
        .expect("digest");
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        max_buffered_request_bytes: 0,
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("session open", || link(&app).stands()).await;
    let engine = app.policy_registry.engine().expect("engine runs");
    until("spec applied", || engine.spec().digest() == Some(pushed)).await;
    let (url_b, sent_b) = counting_worker().await;
    register_http_worker(&app, &url_b, MODEL_B);
    let router = Router::new(&app).await.expect("http router");

    placement::controller_answers_within(WITHIN, async {
        let named_body = serde_json::json!({ "text": "hello", "model": MODEL_B }).to_string();
        let mut streamed = Box::pin(streamed_body_as(&router, "test-tenant", named_body));
        let req = while_it_waits(&mut streamed, ctrl.next_request()).await;
        app.worker_registry.remove_by_url(&url_b);
        ctrl.send_shed(&req, 2);

        let handed = tokio::time::timeout(WITHIN, streamed)
            .await
            .expect("streamed request finishes")
            .expect_err("first-pass LostPoolShed hands back OfModel for body check");
        let (answer, asked_again) = route_handed_back(&router, &mut ctrl, handed, 3).await;
        assert_eq!(
            asked_again, 0,
            "carried OfModel refusal must not re-ask controller"
        );
        assert_unavailable_with_retry_after(
            &answer,
            "streamed first-pass relist during ask preserves 503",
        );
        assert_eq!(sent_b.load(Ordering::SeqCst), 0);

        register_http_worker(&app, &url_b, MODEL_B);
        let ghost_body = serde_json::json!({ "text": "hello", "model": GHOST }).to_string();
        let mut streamed_other = Box::pin(streamed_body_as(&router, "test-tenant", ghost_body));
        let req2 = while_it_waits(&mut streamed_other, ctrl.next_request()).await;
        app.worker_registry.remove_by_url(&url_b);
        ctrl.send_shed(&req2, 5);
        let handed_other = tokio::time::timeout(WITHIN, streamed_other)
            .await
            .expect("second streamed finishes")
            .expect_err("hands back OfModel");
        let (ghost_resp, asked_ghost) =
            route_handed_back(&router, &mut ctrl, handed_other, 6).await;
        assert_eq!(asked_ghost, 0, "mismatched body must not re-ask controller");
        assert_model_not_found(&ghost_resp, "different body model gets 404 after handback");

        register_http_worker(&app, &url_b, MODEL_B);
        let omitted_body = serde_json::json!({ "text": "hello" }).to_string();
        let mut streamed_omitted = Box::pin(streamed_body_as(&router, "test-tenant", omitted_body));
        let req3 = while_it_waits(&mut streamed_omitted, ctrl.next_request()).await;
        app.worker_registry.remove_by_url(&url_b);
        ctrl.send_shed(&req3, 8);
        let handed_omitted = tokio::time::timeout(WITHIN, streamed_omitted)
            .await
            .expect("omitted-model streamed finishes")
            .expect_err("hands back OfModel");
        let (omitted_resp, asked_omitted) =
            route_handed_back(&router, &mut ctrl, handed_omitted, 9).await;
        assert_eq!(
            asked_omitted, 0,
            "omitted-model handback must not re-ask controller"
        );
        assert_model_not_found(
            &omitted_resp,
            "omitted model resolves to unknown and gets 404 after last worker disappears",
        );
    })
    .await;
}

#[tokio::test]
async fn credit_exhaustion_on_same_session_keeps_explicit_removal_404() {
    let mut ctrl = scripted::ScriptedController::start(1, Some(HOLDS_ONE)).await;
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_ONE)
        .expect("spec")
        .digest()
        .expect("digest");
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("session open", || link(&app).stands()).await;
    let engine = app.policy_registry.engine().expect("engine runs");
    until("spec applied", || engine.spec().digest() == Some(pushed)).await;
    let (url_b, _) = counting_worker().await;
    register_http_worker(&app, &url_b, MODEL_B);

    let own = placement::OwnPlacer(app.policy_registry.engine());
    let placement::Decider::Controller(asking) = own.decider(&app.policy_registry) else {
        panic!("gateway is under controller");
    };

    placement::controller_answers_within(WITHIN, async {
        let hold = placement::RequestHold::default();
        let inputs = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask1 = Box::pin(asking.ask(
            &app.worker_registry,
            MODEL_B,
            RoutingPool::HttpRegular,
            None,
            &inputs,
            Stated::nothing(),
        ));
        let req1 = while_ask_waits(&mut ask1, ctrl.next_request()).await;
        ctrl.send_queue(&req1, 7, 2);
        let asked1 = ask1.await;
        let snap = app.worker_registry.get_routing_snapshot(MODEL_B);
        let _ = asking.placer().select_single_of(
            &app.worker_registry,
            &app.policy_registry,
            MODEL_B,
            &snap,
            RoutingPool::HttpRegular,
            None,
            inputs,
            Stated::nothing,
            Some(asked1),
        );
        let turn1 = placement::turn(hold, &app.policy_registry).expect("queued ticket holds");

        app.worker_registry.remove_by_url(&url_b);
        ctrl.send_turn(7, 3);
        let hold = tokio::time::timeout(WITHIN, turn1)
            .await
            .expect("turn 1 arrives")
            .expect("hold continues");

        let inputs2 = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let asked_no_credit = asking
            .ask(
                &app.worker_registry,
                MODEL_B,
                RoutingPool::HttpRegular,
                None,
                &inputs2,
                Stated::nothing(),
            )
            .await;
        let empty = app.worker_registry.get_routing_snapshot(MODEL_B);
        let _ = asking.placer().select_single_of(
            &app.worker_registry,
            &app.policy_registry,
            MODEL_B,
            &empty,
            RoutingPool::HttpRegular,
            None,
            inputs2,
            Stated::nothing,
            Some(asked_no_credit),
        );
        let turn2 = placement::turn(hold, &app.policy_registry).expect("NoCredit retains ticket");

        ctrl.send_credit(1, 5);
        let hold = tokio::time::timeout(WITHIN, turn2)
            .await
            .expect("credit turn arrives")
            .expect("hold continues");

        let inputs3 = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask3 = Box::pin(asking.ask(
            &app.worker_registry,
            MODEL_B,
            RoutingPool::HttpRegular,
            None,
            &inputs3,
            Stated::nothing(),
        ));
        let req3 = while_ask_waits(&mut ask3, ctrl.next_request()).await;
        ctrl.send_shed(&req3, 6);
        let asked3 = ask3.await;
        let miss = asking
            .placer()
            .select_single_of(
                &app.worker_registry,
                &app.policy_registry,
                MODEL_B,
                &empty,
                RoutingPool::HttpRegular,
                None,
                inputs3,
                Stated::nothing,
                Some(asked3),
            )
            .expect_err("same-session NoEndpoints sheds");
        assert!(!hold.waits(), "final refusal leaves no wait");
        let failure = placement::miss_failure(miss, &[], MODEL_B, false);
        assert!(
            matches!(failure, PlacementFailure::NoCandidates),
            "NoCredit on same session must keep explicit removal 404, got {failure:?}"
        );
    })
    .await;
}

#[tokio::test]
async fn same_session_removal_during_a_queued_requests_reask_stays_404() {
    let mut ctrl = scripted::ScriptedController::start(4, Some(HOLDS_ONE)).await;
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_ONE)
        .expect("spec")
        .digest()
        .expect("digest");
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("session open", || link(&app).stands()).await;
    let engine = app.policy_registry.engine().expect("engine runs");
    until("spec applied", || engine.spec().digest() == Some(pushed)).await;
    let (url_b, _) = counting_worker().await;
    register_http_worker(&app, &url_b, MODEL_B);

    let own = placement::OwnPlacer(app.policy_registry.engine());
    let placement::Decider::Controller(asking) = own.decider(&app.policy_registry) else {
        panic!("gateway is under controller");
    };

    placement::controller_answers_within(WITHIN, async {
        let hold = placement::RequestHold::default();
        let inputs = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask1 = Box::pin(asking.ask(
            &app.worker_registry,
            MODEL_B,
            RoutingPool::HttpRegular,
            None,
            &inputs,
            Stated::nothing(),
        ));
        let req1 = while_ask_waits(&mut ask1, ctrl.next_request()).await;
        ctrl.send_queue(&req1, 11, 2);
        let asked1 = ask1.await;
        let snap = app.worker_registry.get_routing_snapshot(MODEL_B);
        let _ = asking.placer().select_single_of(
            &app.worker_registry,
            &app.policy_registry,
            MODEL_B,
            &snap,
            RoutingPool::HttpRegular,
            None,
            inputs,
            Stated::nothing,
            Some(asked1),
        );
        let turn1 = placement::turn(hold, &app.policy_registry).expect("queued single holds");
        ctrl.send_turn(11, 3);
        let hold = tokio::time::timeout(WITHIN, turn1)
            .await
            .expect("single turn arrives")
            .expect("hold continues");

        let inputs2 = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask2 = Box::pin(asking.ask(
            &app.worker_registry,
            MODEL_B,
            RoutingPool::HttpRegular,
            None,
            &inputs2,
            Stated::nothing(),
        ));
        let req2 = while_ask_waits(&mut ask2, ctrl.next_request()).await;
        app.worker_registry.remove_by_url(&url_b);
        ctrl.send_shed(&req2, 4);
        let asked2 = ask2.await;
        let empty = app.worker_registry.get_routing_snapshot(MODEL_B);
        let miss = asking
            .placer()
            .select_single_of(
                &app.worker_registry,
                &app.policy_registry,
                MODEL_B,
                &empty,
                RoutingPool::HttpRegular,
                None,
                inputs2,
                Stated::nothing,
                Some(asked2),
            )
            .expect_err("same-session shed");
        assert!(!hold.waits(), "single refusal leaves no wait");
        let failure = placement::miss_failure(miss, &[], MODEL_B, false);
        assert!(
            matches!(failure, PlacementFailure::NoCandidates),
            "single same-session removal during re-ask must stay 404, got {failure:?}"
        );
    })
    .await;

    let mut pd_ctrl = scripted::ScriptedController::start(4, Some(HOLDS_PD_ONE)).await;
    let pd_pushed = serde_json::from_str::<PolicySpec>(HOLDS_PD_ONE)
        .expect("pd spec")
        .digest()
        .expect("digest");
    let pd_config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(pd_ctrl.address.to_string()),
        ..RouterConfig::default()
    };
    let pd_app = Arc::new(
        AppContext::from_config(pd_config, 60, None, None)
            .await
            .expect("pd gateway starts"),
    );
    until("pd session open", || link(&pd_app).stands()).await;
    let pd_engine = pd_app.policy_registry.engine().expect("pd engine");
    until("pd spec applied", || {
        pd_engine.spec().digest() == Some(pd_pushed)
    })
    .await;
    let (p_url, d_url) = ("grpc://127.0.0.1:41011", "grpc://127.0.0.1:41012");
    register_grpc_pair(&pd_app, p_url, d_url, MODEL_B);

    let pd_own = placement::OwnPlacer(pd_app.policy_registry.engine());
    let placement::Decider::Controller(pd_asking) = pd_own.decider(&pd_app.policy_registry) else {
        panic!("pd gateway is under controller");
    };
    let pairs = pd_app
        .worker_registry
        .get_routing_snapshot(MODEL_B)
        .pd_pairs(PdWire::Grpc, pd_app.policy_registry.pd_pairing_mode());
    assert!(pairs.can_pair(), "pd pair ready");

    placement::controller_answers_within(WITHIN, async {
        let hold = placement::RequestHold::default();
        let inputs = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask1 = Box::pin(
            pd_asking
                .ask_pair(
                    &pd_app.worker_registry,
                    &pd_app.policy_registry,
                    MODEL_B,
                    &pairs,
                    None,
                    inputs,
                    Stated::nothing(),
                    None::<placement::NoEncode>,
                )
                .expect("pair ask1"),
        );
        let req1 = while_ask_waits(&mut ask1, pd_ctrl.next_request()).await;
        pd_ctrl.send_queue(&req1, 13, 2);
        let asked1 = ask1.await;
        let _ = select_pair(
            &pd_app.worker_registry,
            &pd_app.policy_registry,
            MODEL_B,
            &pairs,
            None,
            None,
            inputs,
            Stated::nothing,
            Some(asked1),
        );
        let turn1 = placement::turn(hold, &pd_app.policy_registry).expect("queued pair holds");
        pd_ctrl.send_turn(13, 3);
        let hold = tokio::time::timeout(WITHIN, turn1)
            .await
            .expect("pair turn arrives")
            .expect("hold continues");

        let inputs2 = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask2 = Box::pin(
            pd_asking
                .ask_pair(
                    &pd_app.worker_registry,
                    &pd_app.policy_registry,
                    MODEL_B,
                    &pairs,
                    None,
                    inputs2,
                    Stated::nothing(),
                    None::<placement::NoEncode>,
                )
                .expect("pair ask2"),
        );
        let req2 = while_ask_waits(&mut ask2, pd_ctrl.next_request()).await;
        pd_app.worker_registry.remove_by_url(p_url);
        pd_app.worker_registry.remove_by_url(d_url);
        pd_ctrl.send_shed(&req2, 4);
        let asked2 = ask2.await;
        let empty_pairs = pd_app
            .worker_registry
            .get_routing_snapshot(MODEL_B)
            .pd_pairs(PdWire::Grpc, pd_app.policy_registry.pd_pairing_mode());
        let Err(failure) = select_pair(
            &pd_app.worker_registry,
            &pd_app.policy_registry,
            MODEL_B,
            &empty_pairs,
            None,
            None,
            inputs2,
            Stated::nothing,
            Some(asked2),
        ) else {
            panic!("same-session pair removal fails");
        };
        assert!(!hold.waits(), "pair refusal leaves no wait");
        assert!(
            matches!(failure.verdict, PlacementFailure::NoCandidates),
            "pair same-session removal during re-ask must stay 404, got {:?}",
            failure.verdict
        );
    })
    .await;
}

#[tokio::test]
async fn a_newer_session_relist_after_a_same_session_shed_answers_503() {
    let mut ctrl = scripted::ScriptedController::start(4, Some(HOLDS_ONE)).await;
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_ONE)
        .expect("spec")
        .digest()
        .expect("digest");
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("session A open", || link(&app).stands()).await;
    let engine = app.policy_registry.engine().expect("engine");
    until("spec applied", || engine.spec().digest() == Some(pushed)).await;
    let session_a = link(&app).session().expect("session A id");
    let (url_b, _) = counting_worker().await;
    register_http_worker(&app, &url_b, MODEL_B);

    let own = placement::OwnPlacer(app.policy_registry.engine());
    let placement::Decider::Controller(asking) = own.decider(&app.policy_registry) else {
        panic!("gateway is under controller");
    };

    placement::controller_answers_within(WITHIN, async {
        let hold = placement::RequestHold::default();
        let inputs = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask1 = Box::pin(asking.ask(
            &app.worker_registry,
            MODEL_B,
            RoutingPool::HttpRegular,
            None,
            &inputs,
            Stated::nothing(),
        ));
        let req1 = while_ask_waits(&mut ask1, ctrl.next_request()).await;
        ctrl.send_queue(&req1, 21, 2);
        let asked1 = ask1.await;
        let snap = app.worker_registry.get_routing_snapshot(MODEL_B);
        let _ = asking.placer().select_single_of(
            &app.worker_registry,
            &app.policy_registry,
            MODEL_B,
            &snap,
            RoutingPool::HttpRegular,
            None,
            inputs,
            Stated::nothing,
            Some(asked1),
        );
        let turn1 = placement::turn(hold, &app.policy_registry).expect("queued single holds");
        ctrl.send_turn(21, 3);
        let hold = tokio::time::timeout(WITHIN, turn1)
            .await
            .expect("single turn arrives")
            .expect("hold continues");

        let inputs2 = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask2 = Box::pin(asking.ask(
            &app.worker_registry,
            MODEL_B,
            RoutingPool::HttpRegular,
            None,
            &inputs2,
            Stated::nothing(),
        ));
        let req2 = while_ask_waits(&mut ask2, ctrl.next_request()).await;
        ctrl.send_shed(&req2, 4);
        let asked2 = ask2.await;

        ctrl.close_streams();
        until("session A closed", || !link(&app).stands()).await;
        ctrl.reopen_session(5);
        until("session B open", || {
            link(&app).session().is_some_and(|s| s > session_a)
        })
        .await;
        app.worker_registry.remove_by_url(&url_b);

        let empty = app.worker_registry.get_routing_snapshot(MODEL_B);
        let miss = asking
            .placer()
            .select_single_of(
                &app.worker_registry,
                &app.policy_registry,
                MODEL_B,
                &empty,
                RoutingPool::HttpRegular,
                None,
                inputs2,
                Stated::nothing,
                Some(asked2),
            )
            .expect_err("shed before newer session relist");
        assert!(!hold.waits(), "single refusal leaves no wait");
        let failure = placement::miss_failure(miss, &[], MODEL_B, false);
        assert!(
            matches!(failure, PlacementFailure::ShedUnder(_)),
            "newer live session after same-session shed must answer 503, got {failure:?}"
        );
    })
    .await;

    let mut pd_ctrl = scripted::ScriptedController::start(4, Some(HOLDS_PD_ONE)).await;
    let pd_pushed = serde_json::from_str::<PolicySpec>(HOLDS_PD_ONE)
        .expect("pd spec")
        .digest()
        .expect("digest");
    let pd_config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(pd_ctrl.address.to_string()),
        ..RouterConfig::default()
    };
    let pd_app = Arc::new(
        AppContext::from_config(pd_config, 60, None, None)
            .await
            .expect("pd gateway starts"),
    );
    until("pd session A open", || link(&pd_app).stands()).await;
    let pd_engine = pd_app.policy_registry.engine().expect("pd engine");
    until("pd spec applied", || {
        pd_engine.spec().digest() == Some(pd_pushed)
    })
    .await;
    let pd_session_a = link(&pd_app).session().expect("pd session A id");
    let (p_url, d_url) = ("grpc://127.0.0.1:41021", "grpc://127.0.0.1:41022");
    register_grpc_pair(&pd_app, p_url, d_url, MODEL_B);

    let pd_own = placement::OwnPlacer(pd_app.policy_registry.engine());
    let placement::Decider::Controller(pd_asking) = pd_own.decider(&pd_app.policy_registry) else {
        panic!("pd gateway is under controller");
    };
    let pairs = pd_app
        .worker_registry
        .get_routing_snapshot(MODEL_B)
        .pd_pairs(PdWire::Grpc, pd_app.policy_registry.pd_pairing_mode());
    assert!(pairs.can_pair(), "pd pair ready");

    placement::controller_answers_within(WITHIN, async {
        let hold = placement::RequestHold::default();
        let inputs = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask1 = Box::pin(
            pd_asking
                .ask_pair(
                    &pd_app.worker_registry,
                    &pd_app.policy_registry,
                    MODEL_B,
                    &pairs,
                    None,
                    inputs,
                    Stated::nothing(),
                    None::<placement::NoEncode>,
                )
                .expect("pair ask1"),
        );
        let req1 = while_ask_waits(&mut ask1, pd_ctrl.next_request()).await;
        pd_ctrl.send_queue(&req1, 23, 2);
        let asked1 = ask1.await;
        let _ = select_pair(
            &pd_app.worker_registry,
            &pd_app.policy_registry,
            MODEL_B,
            &pairs,
            None,
            None,
            inputs,
            Stated::nothing,
            Some(asked1),
        );
        let turn1 = placement::turn(hold, &pd_app.policy_registry).expect("queued pair holds");
        pd_ctrl.send_turn(23, 3);
        let hold = tokio::time::timeout(WITHIN, turn1)
            .await
            .expect("pair turn arrives")
            .expect("hold continues");

        let inputs2 = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask2 = Box::pin(
            pd_asking
                .ask_pair(
                    &pd_app.worker_registry,
                    &pd_app.policy_registry,
                    MODEL_B,
                    &pairs,
                    None,
                    inputs2,
                    Stated::nothing(),
                    None::<placement::NoEncode>,
                )
                .expect("pair ask2"),
        );
        let req2 = while_ask_waits(&mut ask2, pd_ctrl.next_request()).await;
        pd_ctrl.send_shed(&req2, 4);
        let asked2 = ask2.await;

        pd_ctrl.close_streams();
        until("pd session A closed", || !link(&pd_app).stands()).await;
        pd_ctrl.reopen_session(5);
        until("pd session B open", || {
            link(&pd_app).session().is_some_and(|s| s > pd_session_a)
        })
        .await;
        pd_app.worker_registry.remove_by_url(p_url);
        pd_app.worker_registry.remove_by_url(d_url);

        let empty_pairs = pd_app
            .worker_registry
            .get_routing_snapshot(MODEL_B)
            .pd_pairs(PdWire::Grpc, pd_app.policy_registry.pd_pairing_mode());
        let Err(failure) = select_pair(
            &pd_app.worker_registry,
            &pd_app.policy_registry,
            MODEL_B,
            &empty_pairs,
            None,
            None,
            inputs2,
            Stated::nothing,
            Some(asked2),
        ) else {
            panic!("pair shed before newer session relist fails");
        };
        assert!(!hold.waits(), "pair refusal leaves no wait");
        assert!(
            matches!(failure.verdict, PlacementFailure::Unavailable),
            "pair newer live session after same-session shed must answer 503, got {:?}",
            failure.verdict
        );
    })
    .await;
}

#[tokio::test]
async fn a_reconnect_after_same_session_removal_before_reask_stays_404() {
    let mut ctrl = scripted::ScriptedController::start(4, Some(HOLDS_ONE)).await;
    let pushed = serde_json::from_str::<PolicySpec>(HOLDS_ONE)
        .expect("spec")
        .digest()
        .expect("digest");
    let config = RouterConfig {
        grand_central: true,
        grand_central_address: Some(ctrl.address.to_string()),
        ..RouterConfig::default()
    };
    let app = Arc::new(
        AppContext::from_config(config, 60, None, None)
            .await
            .expect("gateway starts"),
    );
    until("session A open", || link(&app).stands()).await;
    let engine = app.policy_registry.engine().expect("engine");
    until("spec applied", || engine.spec().digest() == Some(pushed)).await;
    let session_a = link(&app).session().expect("session A id");
    let (url_b, _) = counting_worker().await;
    register_http_worker(&app, &url_b, MODEL_B);

    let own = placement::OwnPlacer(app.policy_registry.engine());
    let placement::Decider::Controller(asking) = own.decider(&app.policy_registry) else {
        panic!("gateway is under controller");
    };

    placement::controller_answers_within(WITHIN, async {
        let hold = placement::RequestHold::default();
        let inputs = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask1 = Box::pin(asking.ask(
            &app.worker_registry,
            MODEL_B,
            RoutingPool::HttpRegular,
            None,
            &inputs,
            Stated::nothing(),
        ));
        let req1 = while_ask_waits(&mut ask1, ctrl.next_request()).await;
        ctrl.send_queue(&req1, 31, 2);
        let asked1 = ask1.await;
        let snap = app.worker_registry.get_routing_snapshot(MODEL_B);
        let _ = asking.placer().select_single_of(
            &app.worker_registry,
            &app.policy_registry,
            MODEL_B,
            &snap,
            RoutingPool::HttpRegular,
            None,
            inputs,
            Stated::nothing,
            Some(asked1),
        );
        let turn1 = placement::turn(hold, &app.policy_registry).expect("queued single holds");
        ctrl.send_turn(31, 3);
        let hold = tokio::time::timeout(WITHIN, turn1)
            .await
            .expect("single turn arrives")
            .expect("hold continues");

        app.worker_registry.remove_by_url(&url_b);

        let inputs2 = PlacementInputs {
            hold: Some(&hold),
            ..PlacementInputs::default()
        };
        let mut ask2 = Box::pin(asking.ask(
            &app.worker_registry,
            MODEL_B,
            RoutingPool::HttpRegular,
            None,
            &inputs2,
            Stated::nothing(),
        ));
        let req2 = while_ask_waits(&mut ask2, ctrl.next_request()).await;
        ctrl.send_shed(&req2, 4);
        let asked2 = ask2.await;

        ctrl.close_streams();
        until("session A closed", || !link(&app).stands()).await;
        ctrl.reopen_session(5);
        until("session B open", || {
            link(&app).session().is_some_and(|s| s > session_a)
        })
        .await;

        let empty = app.worker_registry.get_routing_snapshot(MODEL_B);
        let miss = asking
            .placer()
            .select_single_of(
                &app.worker_registry,
                &app.policy_registry,
                MODEL_B,
                &empty,
                RoutingPool::HttpRegular,
                None,
                inputs2,
                Stated::nothing,
                Some(asked2),
            )
            .expect_err("same-session shed before reconnect");
        assert!(!hold.waits(), "single refusal leaves no wait");
        let failure = placement::miss_failure(miss, &[], MODEL_B, false);
        assert!(
            matches!(failure, PlacementFailure::NoCandidates),
            "reconnect after same-session removal before re-ask must stay 404, got {failure:?}"
        );
    })
    .await;
}
