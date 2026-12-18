//! The count of a pair the router placed in its controller's stead
//! (`smg_policy_placed_without_controller_total`): one, made by the first
//! of its legs handed to the transport. The case's gateway asks a
//! controller whose address nothing listens at, so each ask comes back with
//! no session.

use serde_json::json;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    service::worker_follower::{LinkKeeper, WorkerFollowerSettings},
    store::MemoryStore,
    worker_host::Objects,
};
use smg_worker::test_support::RefusedAddress;

use super::{
    tests::{
        create_test_pd_router, moriio_call, register_moriio_pair_with, sequential_pair,
        single_attempt_router, spawn_delayed_stub, spawn_recording_stub, CONCURRENT_WRITE,
    },
    *,
};
use crate::{routers::common::placement::tests::engine_on, tenant::TenantKey};

/// A pair of `n` samples counts once: a pair at its prefill's send, and a
/// fan-out, which sends no prefill, at its decode's.
#[tokio::test]
async fn a_pair_counts_once_at_its_first_legs_send() {
    for (n, prefills_sent) in [(1, 1), (2, 0)] {
        let (prefill_url, prefill_seen) = spawn_recording_stub("{}").await;
        let (decode_url, _) = spawn_recording_stub(r#"{"object":"chat.completion"}"#).await;
        let router = create_test_pd_router();
        for worker in sequential_pair(prefill_url, decode_url) {
            router.worker_registry.register_or_replace(worker);
        }
        let (keeper, _unserved) = under_no_session(&router);
        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "n": n,
            "max_tokens": 50,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK, "n={n}");
        drop(response);
        let prefill_seen = prefill_seen
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        assert_eq!(prefill_seen, prefills_sent, "n={n}");
        assert_eq!(counted(&router), 1, "n={n}");
        keeper.stop().await;
    }
}

/// A concurrent-write pair counts once where its decode's send fails ahead
/// of its prefill's, whichever side the dispatch polls first.
#[tokio::test]
async fn a_concurrent_write_pair_counts_once_whichever_side_goes_out_first() {
    let no_wait = std::time::Duration::ZERO;
    let (prefill_url, _) = spawn_delayed_stub(StatusCode::OK, json!({}), no_wait).await;
    // The dispatch polls either side first by chance: over twenty pairs it
    // polls the decode first at least once, but for one chance in a million.
    for pair in 0..20 {
        let router = single_attempt_router();
        // The HTTP client refuses this scheme at the send's first poll.
        let decode_url = "ftp://decode.invalid:1".to_owned();
        register_moriio_pair_with(
            &router,
            (prefill_url.clone(), Some("write")),
            (decode_url, "write"),
            &[CONCURRENT_WRITE],
        );
        let (keeper, _unserved) = under_no_session(&router);
        let response = moriio_call(&router, "/v1/chat/completions", None, &json!({})).await;
        assert!(!response.status().is_success(), "the decode's send fails");
        assert_eq!(counted(&router), 1, "pair {pair}");
        keeper.stop().await;
    }
}

/// The router's engine on a pair spec, placing for a controller that gives
/// no answer.
fn under_no_session(router: &PDRouter) -> (LinkKeeper, RefusedAddress) {
    let policies = &router.policy_registry;
    let document = PolicySpec::pair_presets("round_robin", "round_robin").expect("presets");
    engine_on(policies, AppliedSpec::validate(&document).expect("valid"));
    let unserved = RefusedAddress::reserve();
    let settings = WorkerFollowerSettings::of(unserved.addr().to_string(), None, "gateway".into());
    let objects = Arc::new(Objects::new(Arc::clone(&router.worker_registry)));
    let store = Arc::new(MemoryStore::new());
    let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), || {});
    policies.set_controller(keeper.under_controller(objects));
    (keeper, unserved)
}

/// The count the router's page reads under `no-session`: 0 where it
/// writes none.
fn counted(router: &PDRouter) -> u64 {
    let mut page = String::new();
    let engine = router.policy_registry.engine().expect("an engine");
    engine.render_series(&mut page);
    let row = "smg_policy_placed_without_controller_total{reason=\"no-session\"} ";
    let count = page.lines().find_map(|line| line.strip_prefix(row));
    count.map_or(0, |count| count.parse().expect("a count"))
}
