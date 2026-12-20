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
