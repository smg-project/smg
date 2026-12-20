use std::path::Path;

use axum::http::header::RETRY_AFTER;
use futures::future::{select, Either};
use smg_grand_central::service::controller::LeasePlace;
use tokio::sync::watch;

use super::*;

const MODEL_A: &str = "model-a";
const MODEL_B: &str = "model-b";
const GHOST: &str = "ghost-model";

fn holding_spec_wide(pair: bool) -> PolicySpec {
    let (pool, plan) = if pair {
        (
            "prefill",
            r#""plan":"pd-pair","profile":{"prefill":"p","decode":"p"}"#,
        )
    } else {
        ("single", r#""profile":"p""#)
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"*":{{"max_priority":100}}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"{pool}":[{{"limit":4,"metrics":[{{"name":"sent.requests"}}]}}]}},
                "scheduler":{{"mode":"enforce","retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":4,"timeout_ms":30000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},{plan},"admission":"batch"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

async fn replica_on(lease: &Path, spec: &Path) -> Controller {
    let mut config = controller_config();
    config.election.lease = LeasePlace::File(lease.to_owned());
    let mut controller = Controller::bind(config)
        .await
        .expect("the controller binds");
    for listener in ["gateway", "control"] {
        controller
            .identity_as_told(listener)
            .expect("a listener of the configuration");
    }
    controller
        .spec_file(spec)
        .await
        .expect("the controller takes the file's spec");
    controller
}

#[expect(
    clippy::disallowed_methods,
    reason = "test stub proxy lives for the duration of the test"
)]
async fn proxy_to(first: SocketAddr) -> (SocketAddr, watch::Sender<SocketAddr>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("a loopback port");
    let address = listener.local_addr().expect("the port's address");
    let (behind, named) = watch::channel(first);
    tokio::spawn(async move {
        while let Ok((mut taken, _)) = listener.accept().await {
            let replica = *named.borrow();
            tokio::spawn(async move {
                if let Ok(mut dialed) = tokio::net::TcpStream::connect(replica).await {
                    let _ = tokio::io::copy_bidirectional(&mut taken, &mut dialed).await;
                }
            });
        }
    });
    (address, behind)
}

fn ctx_for(app: &AppContext, model: &str) -> RequestContext {
    let body = serde_json::json!({"model": model, "text": "Hello"});
    let registry = Arc::clone(&app.worker_registry);
    let mut ctx = prepared_ctx_of(registry, Some(AcceptedAt::clock_now()), body);
    ctx.input.model_id = model.to_owned();
    ctx
}

async fn while_pending<S: Future, R: std::fmt::Debug>(
    held: &mut (impl Future<Output = R> + Unpin),
    step: S,
) -> S::Output {
    let step = std::pin::pin!(step);
    match select(step, held).await {
        Either::Left((done, _)) => done,
        Either::Right((answered, _)) => panic!("the held request is answered {answered:?}"),
    }
}

fn tell_model(
    store: &MemoryStore,
    holder: &Objects<Members>,
    pair: bool,
    model: &str,
    urls: [&str; 2],
) {
    if pair {
        tell_over(
            store,
            holder,
            urls[0],
            Role::Prefill,
            model,
            WireModes::GRPC,
        );
        tell_over(store, holder, urls[1], Role::Decode, model, WireModes::GRPC);
    } else {
        tell_over(store, holder, urls[0], Role::Single, model, WireModes::GRPC);
    }
}

fn pool_empty(app: &AppContext, pair: bool, model: &str) -> bool {
    let snapshot = app.worker_registry.get_canonical_routing_snapshot(model);
    if pair {
        snapshot.pool(RoutingPool::GrpcPrefill).is_empty()
            && snapshot.pool(RoutingPool::GrpcDecode).is_empty()
    } else {
        snapshot.pool(RoutingPool::GrpcPipelineRegular).is_empty()
    }
}

fn assert_503_with_retry_after(refusal: &Response, label: &str) {
    assert_eq!(refusal.status(), StatusCode::SERVICE_UNAVAILABLE, "{label}");
    assert_eq!(
        error::extract_error_code_from_response(refusal),
        placement::NO_AVAILABLE_WORKERS_CODE,
        "{label}"
    );
    let hint = refusal
        .headers()
        .get(RETRY_AFTER)
        .and_then(|value| value.to_str().ok());
    assert_eq!(hint, Some("1"), "{label}");
}

fn assert_404_not_found(refusal: &Response, label: &str) {
    assert_eq!(refusal.status(), StatusCode::NOT_FOUND, "{label}");
    assert_eq!(
        error::extract_error_code_from_response(refusal),
        placement::MODEL_NOT_FOUND_CODE,
        "{label}"
    );
    assert!(!refusal.headers().contains_key(RETRY_AFTER), "{label}");
}

async fn held_grpc_missing_model_after_restart(mode: WorkerSelectionMode, urls: [[&str; 2]; 2]) {
    let pair = !matches!(mode, WorkerSelectionMode::Regular);
    let spec_doc = holding_spec_wide(pair);
    let pushed = spec_doc.digest().expect("the spec's digest");
    let dir = tempfile::tempdir_in("/dev/shm")
        .or_else(|_| tempfile::tempdir())
        .expect("a temp dir");
    let (lease, spec) = (dir.path().join("lease"), dir.path().join("policy.yaml"));
    let written = serde_json::to_vec(&spec_doc).expect("the spec's text");
    std::fs::write(&spec, written).expect("the spec is written");

    let first = replica_on(&lease, &spec).await;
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

    let body = async {
        assert_eq!(
            first_ready.wait_for(State::Leader).await,
            Some(State::Leader)
        );
        tell_model(&store1, &holder1, pair, MODEL_A, urls[0]);
        tell_model(&store1, &holder1, pair, MODEL_B, urls[1]);
        let (front, behind) = proxy_to(first_addr).await;
        let expected_workers = if pair { 4 } else { 2 };
        let (app, stage) = stage_at(
            front,
            RouterConfig::default(),
            pushed,
            expected_workers,
            mode,
        )
        .await;
        let led = app
            .policy_registry
            .controller()
            .expect("the controller link")
            .link
            .term_floor();

        stop1.send(()).expect("the first run still serves");
        until("the session's end", || !stands(&app)).await;

        let second = replica_on(&lease, &spec).await;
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
            let reconnected = || {
                stands(&app)
                    && app
                        .policy_registry
                        .controller()
                        .is_some_and(|under| under.link.term_floor() > led)
            };
            until("the session with the restarted controller", reconnected).await;
            tell_model(&store2, &holder2, pair, MODEL_A, urls[0]);

            let mut ctx_b = ctx_for(&app, MODEL_B);
            let mut held_b = Box::pin(stage.execute(&mut ctx_b));
            let past_one_ask = Duration::from_millis(1_300);
            while_pending(&mut held_b, tokio::time::sleep(past_one_ask)).await;

            // Leave `held_b` unpolled until the proven list's relist drops `MODEL_B`.
            until("the restarted controller drops model-b", || {
                pool_empty(&app, pair, MODEL_B)
            })
            .await;

            let refusal_b = tokio::time::timeout(WITHIN, held_b)
                .await
                .expect("the held request answers once the list is proven")
                .expect_err("model-b was not registered again");
            assert_503_with_retry_after(&refusal_b, "held gRPC request for missing model-b");
            assert!(ctx_b.state.workers.is_none());

            let mut fresh_a = ctx_for(&app, MODEL_A);
            stage
                .execute(&mut fresh_a)
                .await
                .expect("re-registered model-a still serves");

            let mut fresh_b = ctx_for(&app, MODEL_B);
            let refusal_fresh = stage
                .execute(&mut fresh_b)
                .await
                .expect_err("fresh request after relist sees no model-b");
            assert_404_not_found(&refusal_fresh, "fresh gRPC request after relist");

            let mut fresh_ghost = ctx_for(&app, GHOST);
            let refusal_ghost = stage
                .execute(&mut fresh_ghost)
                .await
                .expect_err("unknown model stays 404");
            assert_404_not_found(&refusal_ghost, "unknown gRPC model");

            stop2.send(()).expect("the second run still serves");
        };
        let (served2, ()) = tokio::join!(served2, under_second);
        served2.expect("the second run stops clean");
    };
    let (served1, ()) = tokio::join!(served1, body);
    served1.expect("the first run stops clean");
}

#[tokio::test]
async fn a_held_grpc_single_request_whose_model_is_absent_once_proven_answers_503() {
    let urls = [
        ["grpc://127.0.0.1:8501", "grpc://127.0.0.1:8502"],
        ["grpc://127.0.0.1:8503", "grpc://127.0.0.1:8504"],
    ];
    Box::pin(held_grpc_missing_model_after_restart(
        WorkerSelectionMode::Regular,
        urls,
    ))
    .await;
}

#[tokio::test]
async fn a_held_grpc_pair_request_whose_model_is_absent_once_proven_answers_503() {
    let urls = [
        ["grpc://127.0.0.1:8511", "grpc://127.0.0.1:8512"],
        ["grpc://127.0.0.1:8513", "grpc://127.0.0.1:8514"],
    ];
    Box::pin(held_grpc_missing_model_after_restart(
        WorkerSelectionMode::PrefillDecode,
        urls,
    ))
    .await;
}
