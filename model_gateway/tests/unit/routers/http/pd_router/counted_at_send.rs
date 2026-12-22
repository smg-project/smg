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

fn counted(router: &PDRouter) -> u64 {
    let mut page = String::new();
    let engine = router.policy_registry.engine().expect("an engine");
    engine.render_series(&mut page);
    let row = "smg_policy_placed_without_controller_total{reason=\"no-session\"} ";
    let count = page.lines().find_map(|line| line.strip_prefix(row));
    count.map_or(0, |count| count.parse().expect("a count"))
}

fn selection_counts(rendered: &str) -> std::collections::BTreeMap<(String, String), u64> {
    let mut counts = std::collections::BTreeMap::new();
    for line in rendered.lines() {
        let Some(rest) = line.strip_prefix("smg_worker_selection_total{") else {
            continue;
        };
        let (labels, value) = rest.rsplit_once("} ").expect("metric value");
        let label = |key: &str| {
            labels
                .split(',')
                .find_map(|pair| {
                    let (k, v) = pair.split_once('=')?;
                    (k == key).then(|| v.trim_matches('"').to_owned())
                })
                .expect("expected label")
        };
        let entry = (label("worker_type"), label("policy"));
        *counts.entry(entry).or_insert(0) += value.parse::<u64>().expect("counter value");
    }
    counts
}

fn overload_fallback_count(rendered: &str) -> u64 {
    rendered
        .lines()
        .find_map(|line| {
            line.strip_prefix(r#"smg_worker_overload_fallback_total{stage="selection"} "#)
        })
        .and_then(|value| value.parse().ok())
        .unwrap_or(0)
}

#[test]
fn classic_http_pd_router_counts_decode_selections_under_overload() {
    use std::collections::BTreeMap;

    use crate::policies::{CacheAwarePolicy, LeastLoadPolicy};

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("a runtime");
    let recorder = metrics_exporter_prometheus::PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();

    metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let (prefill_url, _) = spawn_recording_stub("{}").await;
            let (decode_url, _) = spawn_recording_stub(r#"{"object":"chat.completion"}"#).await;
            let router = create_test_pd_router();
            router
                .policy_registry
                .set_prefill_policy(Arc::new(CacheAwarePolicy::new()));
            router
                .policy_registry
                .set_decode_policy(Arc::new(LeastLoadPolicy::new()));
            assert!(router.policy_registry.engine().is_none(), "classic PD mode");

            let [prefill, decode] = sequential_pair(prefill_url, decode_url);
            router
                .worker_registry
                .register_or_replace(Arc::clone(&prefill));
            router
                .worker_registry
                .register_or_replace(Arc::clone(&decode));

            let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let chat: Arc<ChatCompletionRequest> = Arc::new(
                serde_json::from_value(json!({
                    "model": "m",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hello"}],
                }))
                .expect("valid chat request"),
            );

            for _ in 0..2 {
                let response = router
                    .route_chat(None, &tenant, Arc::clone(&chat), UNKNOWN_MODEL_ID)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
            }
            let after_healthy = handle.render();
            assert_eq!(
                selection_counts(&after_healthy),
                BTreeMap::from([
                    (("prefill".to_owned(), "cache_aware".to_owned()), 2),
                    (("decode".to_owned(), "least_load".to_owned()), 2),
                ]),
                "healthy requests:\n{after_healthy}"
            );
            assert_eq!(overload_fallback_count(&after_healthy), 0);

            router.worker_registry.set_worker_overloaded(&decode, true);
            for _ in 0..3 {
                let response = router
                    .route_chat(None, &tenant, Arc::clone(&chat), UNKNOWN_MODEL_ID)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
            }
            let after_decode_overload = handle.render();
            assert_eq!(
                selection_counts(&after_decode_overload),
                BTreeMap::from([
                    (("prefill".to_owned(), "cache_aware".to_owned()), 5),
                    (("decode".to_owned(), "least_load".to_owned()), 5),
                ]),
                "decode overload lift:\n{after_decode_overload}"
            );
            assert_eq!(overload_fallback_count(&after_decode_overload), 3);

            router.worker_registry.set_worker_overloaded(&prefill, true);
            for _ in 0..2 {
                let response = router
                    .route_chat(None, &tenant, Arc::clone(&chat), UNKNOWN_MODEL_ID)
                    .await;
                assert_eq!(response.status(), StatusCode::OK);
            }
            let after_both_overload = handle.render();
            assert_eq!(
                selection_counts(&after_both_overload),
                BTreeMap::from([
                    (("prefill".to_owned(), "cache_aware".to_owned()), 7),
                    (("decode".to_owned(), "least_load".to_owned()), 7),
                ]),
                "prefill + decode overload lift:\n{after_both_overload}"
            );
            assert_eq!(overload_fallback_count(&after_both_overload), 5);
        });
    });
}
