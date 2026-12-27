use smg_worker::test_support::tracked_http_gate;

use super::{
    super::{holds::worker_of, tests::spawn_capture_stub_on},
    *,
};
use crate::{middleware::edge_body::read_buffered_at_edge, tenant::TenantKey};

#[tokio::test]
async fn issue_9777_rerank_rewritten_answer_and_decode_error_keep_the_worker() {
    tokio::time::timeout(Duration::from_secs(10), async {
        for (payload, expected) in [
            (r#"{"results":[{"index":1,"relevance_score":0.9},{"index":0,"relevance_score":0.1}]}"#, StatusCode::OK),
            (r#"{"not":"a ranking"}"#, StatusCode::BAD_GATEWAY),
        ] {
            let (url, captured) = spawn_capture_stub_on("/v1/rerank", "application/json", payload).await;
            let router = streaming_router(PolicyConfig::RoundRobin, 4096, vec![worker_of(&url, "m")]);
            let registry = &router.worker_registry;
            let worker = registry.get_by_url(&url).unwrap();
            let snapshot = registry.get_routing_snapshot("m");
            let gate = tracked_http_gate(snapshot.routing(), &worker);
            let caller = TenantRequestMeta::new(TenantKey::new("test-tenant"));
            let request = RerankRequest {
                model: "m".into(), query: "q".into(), documents: vec!["a".into(), "b".into()],
                top_k: Some(1), return_documents: false, rid: None, user: None,
            };
            let response = router.route_rerank(None, &caller, request, "m").await;
            assert!(captured.lock().await.is_some());
            registry.remove_by_url(&url).unwrap();
            assert_eq!(response.status(), expected);
            let bytes = read_buffered_at_edge(response, gate);
            if expected == StatusCode::OK {
                let ranking: RerankResponse = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(ranking.model, "m");
                assert_eq!(ranking.results.len(), 1);
                assert_eq!(ranking.results[0].index, 1);
                assert_eq!(ranking.results[0].score, 0.9);
            } else {
                let envelope: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
                assert_eq!(envelope["error"]["code"], "call_upstream_decode_error");
            }
        }
    }).await.unwrap();
}
