use smg_grand_central::document::PolicySpec;

use super::*;
use crate::{
    app_context::AppContext,
    config::RouterConfig,
    routers::{grpc::backend_client::BasicWorkerBuilder, http::router::Router, RouterTrait},
    server::health::ProbeState,
};

/// A worker is found by the id the engine knows it by and written with
/// the address a request's success path shows. A registered URL that
/// carries a credential is written without it.
#[test]
fn a_worker_is_written_with_the_address_a_success_path_shows() {
    let plain = "http://127.0.0.1:8001";
    let keyed = "http://user:secret@127.0.0.1:8002";
    let workers = [plain, keyed]
        .map(|url| -> Arc<dyn Worker> { Arc::new(BasicWorkerBuilder::new(url).build()) });
    let found = addresses(&workers);
    assert_eq!(found.len(), 2);
    assert_eq!(found[&worker_id(workers[0].as_ref())], plain);
    let shown = found[&worker_id(workers[1].as_ref())];
    assert_eq!(shown, workers[1].redacted_url());
    assert!(!shown.contains("secret"), "{shown}");
    assert!(shown.contains("127.0.0.1:8002"), "{shown}");
}

/// A gateway's state over `config`, with Grand Central on under a policy
/// spec that keeps every decision.
async fn sampling(mut config: RouterConfig) -> Arc<AppState> {
    let mut spec = PolicySpec::preset("round_robin").expect("a built-in preset");
    spec.generation = 1;
    spec.explain.sample = 1;
    config.grand_central = true;
    config.policy_spec = Some(spec);
    let context = AppContext::from_config(config, 60, None, None)
        .await
        .expect("the gateway starts");
    let context = Arc::new(context);
    let router: Arc<dyn RouterTrait> =
        Arc::new(Router::new(&context).await.expect("the HTTP router"));
    Arc::new(AppState {
        router,
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context,
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    })
}

/// The answer to a read of an id nobody stated: its status, its code and
/// its reason.
async fn unstated(state: Arc<AppState>) -> (StatusCode, String, String) {
    let response = get(State(state), AdminPath("an-id-nobody-stated".to_owned())).await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("the answer's body");
    let body: serde_json::Value = serde_json::from_slice(&body).expect("the refusal envelope");
    let field = |name: &str| body[name].as_str().expect("a string").to_owned();
    (status, field("code"), field("error"))
}

/// The reason of [`NOT_KEPT`], as it read before a gateway could stand
/// under a controller.
const AS_EVER: &str = "No decision of that request id is in the ring";

/// An id that finds no record under a spec that keeps a sample is answered
/// 404 `DECISION_NOT_KEPT`. With no controller's address the reason reads
/// as it always did, word for word.
#[tokio::test]
async fn with_no_controller_an_id_with_no_record_is_answered_as_ever() {
    let (status, code, reason) = unstated(sampling(RouterConfig::default()).await).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(
        (code.as_str(), reason.as_str()),
        ("DECISION_NOT_KEPT", AS_EVER)
    );
}

/// Under a controller's address the same read is answered with the same
/// status and code, and its reason says one sentence more: the controller's
/// own `Explain` call answers for a request the controller placed. The
/// address here is one nobody serves: the gateway's keeper dials, and waits.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[tokio::test]
async fn under_a_controller_an_id_with_no_record_is_sent_to_the_controllers_call() {
    let config = RouterConfig {
        grand_central_address: Some("127.0.0.1:1".to_owned()),
        ..RouterConfig::default()
    };
    let (status, code, reason) = unstated(sampling(config).await).await;
    assert_eq!(status, StatusCode::NOT_FOUND);
    assert_eq!(code, "DECISION_NOT_KEPT");
    assert_eq!(
        reason,
        format!(
            "{AS_EVER}. This gateway is under a Grand Central controller \
             (--grand-central-address): the controller's Explain call answers for a request \
             the controller placed"
        )
    );
}
