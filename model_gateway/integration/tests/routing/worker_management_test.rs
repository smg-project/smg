//! Worker management integration tests
//!
//! Tests for dynamic worker add/remove operations via management API.
//! The actual worker management API uses:
//! - POST /workers - create a worker
//! - GET /workers - list workers
//! - PUT /workers/{worker_id} - replace a worker
//! - PATCH /workers/{worker_id} - update a worker
//! - DELETE /workers/{worker_id} - remove a worker

use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use serde_json::json;
use tower::ServiceExt;

use crate::common::{AppTestContext, TestRouterConfig, TestWorkerConfig};

#[cfg(test)]
mod dp_removal_tests {
    use std::{collections::HashMap, sync::Arc, time::Duration};

    use openai_protocol::worker::{ConnectionMode, HealthCheckConfig, WorkerStatus, WorkerType};
    use smg::{
        app_context::AppContext,
        config::RouterConfig,
        routers::{grpc::backend_client::BasicWorkerBuilder, http::router::Router as HttpRouter},
        workflow::create_worker_removal_workflow_data,
    };
    use smg_worker::{identity::basic::Worker, jobs::WorkerJobAsker};
    use wfaas::WorkflowId;

    use super::*;
    use crate::common::{create_test_context, test_app::create_test_app_with_context};

    fn register(
        context: &AppContext,
        url: &str,
        worker_type: WorkerType,
        rank: Option<usize>,
    ) -> Arc<dyn Worker> {
        let builder = BasicWorkerBuilder::new(url)
            .worker_type(worker_type)
            .connection_mode(if url.starts_with("grpc://") {
                ConnectionMode::Grpc
            } else {
                ConnectionMode::Http
            })
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                drain_settle_secs: 0,
                ..Default::default()
            });
        let builder = match rank {
            Some(rank) => builder.dp_config(rank, 2),
            None => builder,
        };
        let worker: Arc<dyn Worker> = Arc::new(builder.build());
        context
            .worker_registry
            .register(Arc::clone(&worker))
            .unwrap();
        worker
    }

    async fn delete_via_api(app: &axum::Router, context: &AppContext, url: &str) {
        let id = context.worker_registry.get_id_by_url(url).unwrap();
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("DELETE")
                    .uri(format!("/workers/{}", id.as_str()))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::ACCEPTED);

        // 202 only acknowledges submission. Wait for actual registry removal.
        tokio::time::timeout(Duration::from_secs(10), async {
            while context.worker_registry.get(&id).is_some() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("accepted DELETE did not remove the worker");

        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri(format!("/workers/{}", id.as_str()))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn api_removes_plain_worker_and_individual_rank_in_mixed_pd_fleet() {
        for (plain_type, dp_type) in [
            (WorkerType::Prefill, WorkerType::Decode),
            (WorkerType::Decode, WorkerType::Prefill),
        ] {
            let context = create_test_context(RouterConfig {
                disable_load_monitoring: true,
                ..Default::default()
            })
            .await;
            let plain = register(&context, "http://plain:30000", plain_type, None);
            plain.set_status(WorkerStatus::Failed);
            let rank0 = register(&context, "http://expanded:30000", dp_type, Some(0));
            let rank1 = register(&context, "http://expanded:30000", dp_type, Some(1));
            let router = Arc::new(HttpRouter::new(&context).await.unwrap());
            let app = create_test_app_with_context(router, Arc::clone(&context));

            delete_via_api(&app, &context, plain.url()).await;
            assert!(context.worker_registry.get_by_url(rank0.url()).is_some());
            assert!(context.worker_registry.get_by_url(rank1.url()).is_some());

            delete_via_api(&app, &context, rank0.url()).await;
            assert!(context.worker_registry.get_by_url(rank1.url()).is_some());
            assert_eq!(context.worker_registry.len(), 1);
        }
    }

    /// Snapshot `(worker id, revision)` for each worker, as discovery does.
    fn guards(context: &AppContext, workers: &[&Arc<dyn Worker>]) -> HashMap<String, Option<u64>> {
        workers
            .iter()
            .map(|worker| {
                let id = context
                    .worker_registry
                    .get_id_by_url(worker.url())
                    .expect("worker is registered");
                (id.as_str().to_string(), Some(worker.revision()))
            })
            .collect()
    }

    async fn run_removal(
        context: &Arc<AppContext>,
        url: &str,
        expected_revisions: Option<HashMap<String, Option<u64>>>,
    ) -> Result<String, String> {
        let engine = &context.workflow_engines.get().unwrap().worker_removal;
        let data = create_worker_removal_workflow_data(
            url.to_string(),
            expected_revisions,
            Arc::clone(context),
            WorkerJobAsker::Api,
        );
        let instance = engine
            .start_workflow(WorkflowId::new("worker_removal"), data)
            .await
            .unwrap();
        engine
            .wait_for_completion(instance, url, Duration::from_secs(10))
            .await
    }

    /// A DP group collapses to one removal job but holds independent
    /// revisions per rank. Guarding it with a single revision retained only
    /// the ranks that happened to share that value and silently left the
    /// others registered against a Pod that was already gone. Per-rank
    /// guards drain the ranks still at their observed revision and skip only
    /// the one that moved.
    #[tokio::test]
    async fn dp_group_removal_skips_only_the_rank_whose_revision_moved() {
        let context = create_test_context(RouterConfig {
            disable_load_monitoring: true,
            ..Default::default()
        })
        .await;
        let base = "http://worker:30000".to_string();
        let rank0 = register(&context, &base, WorkerType::Decode, Some(0));
        let rank1 = register(&context, &base, WorkerType::Decode, Some(1));

        // Both ranks sit at the same revision, which is exactly the case a
        // scalar guard could not distinguish. Claim rank1 moved on since the
        // snapshot; rank0 is still current.
        let mut expected = guards(&context, &[&rank0]);
        let rank1_id = context
            .worker_registry
            .get_id_by_url(rank1.url())
            .expect("rank1 is registered");
        expected.insert(rank1_id.as_str().to_string(), Some(rank1.revision() + 1));

        run_removal(&context, "worker:30000", Some(expected))
            .await
            .unwrap();

        assert!(
            context.worker_registry.get_by_url(rank0.url()).is_none(),
            "the rank still at its observed revision must drain"
        );
        assert!(
            context.worker_registry.get_by_url(rank1.url()).is_some(),
            "the rank whose revision moved must be skipped, not dropped"
        );
    }

    /// A rank registered after the snapshot has no guard entry at all, so it
    /// is a different incarnation and must be left for the next pass.
    #[tokio::test]
    async fn dp_group_removal_leaves_ranks_absent_from_the_snapshot() {
        let context = create_test_context(RouterConfig {
            disable_load_monitoring: true,
            ..Default::default()
        })
        .await;
        let base = "http://worker:30000".to_string();
        let rank0 = register(&context, &base, WorkerType::Decode, Some(0));
        let rank1 = register(&context, &base, WorkerType::Decode, Some(1));

        // Snapshot rank0 only, as if rank1 appeared afterwards.
        run_removal(&context, "worker:30000", Some(guards(&context, &[&rank0])))
            .await
            .unwrap();

        assert!(context.worker_registry.get_by_url(rank0.url()).is_none());
        assert!(
            context.worker_registry.get_by_url(rank1.url()).is_some(),
            "an unguarded rank is a later incarnation and must survive"
        );
    }

    /// A worker registered behind a path prefix must still be removable.
    /// Rejecting those addresses in the lookup made `DELETE` fail as "not
    /// found", and made a guarded removal report success while removing
    /// nothing.
    #[tokio::test]
    async fn path_prefixed_workers_are_removable() {
        let context = create_test_context(RouterConfig {
            disable_load_monitoring: true,
            ..Default::default()
        })
        .await;
        let target = register(
            &context,
            "http://proxy:8080/sglang",
            WorkerType::Regular,
            None,
        );
        let sibling = register(
            &context,
            "http://proxy:8080/other",
            WorkerType::Regular,
            None,
        );

        run_removal(
            &context,
            "http://proxy:8080/sglang",
            Some(guards(&context, &[&target])),
        )
        .await
        .unwrap();

        assert!(
            context.worker_registry.get_by_url(target.url()).is_none(),
            "a path-prefixed worker must be removable"
        );
        assert!(
            context.worker_registry.get_by_url(sibling.url()).is_some(),
            "a different path is a different backend and must survive"
        );
    }

    #[tokio::test]
    async fn discovery_removal_resolves_plain_and_dp_groups_without_global_dp_setting() {
        for scheme in ["http", "grpc"] {
            let context = create_test_context(RouterConfig {
                disable_load_monitoring: true,
                ..Default::default()
            })
            .await;
            let base = format!("{scheme}://worker:30000");
            let plain = register(&context, &base, WorkerType::Prefill, None);
            let rank0 = register(&context, &base, WorkerType::Decode, Some(0));
            let rank1 = register(&context, &base, WorkerType::Decode, Some(1));
            let other = register(
                &context,
                &format!("{scheme}://worker:30001"),
                WorkerType::Prefill,
                None,
            );

            // A mismatched revision must preserve every current registration.
            let stale: HashMap<String, Option<u64>> = guards(&context, &[&plain, &rank0, &rank1])
                .into_iter()
                .map(|(id, revision)| (id, revision.map(|revision| revision + 1)))
                .collect();
            run_removal(&context, "worker:30000", Some(stale))
                .await
                .unwrap();
            assert_eq!(context.worker_registry.len(), 4);

            let current = guards(&context, &[&plain, &rank0, &rank1]);
            run_removal(&context, "worker:30000", Some(current))
                .await
                .unwrap();
            for removed in [plain, rank0, rank1] {
                assert!(context.worker_registry.get_by_url(removed.url()).is_none());
            }
            assert!(context.worker_registry.get_by_url(other.url()).is_some());
            assert_eq!(context.worker_registry.len(), 1);

            // Discovery removal is idempotent; an explicit missing target errors.
            run_removal(&context, "worker:30000", Some(HashMap::new()))
                .await
                .unwrap();
            assert!(run_removal(&context, "worker:30000", None).await.is_err());
        }
    }
}

#[cfg(test)]
mod worker_management_tests {
    use super::*;

    /// Test listing workers via API
    #[tokio::test]
    async fn test_list_workers() {
        let config = TestRouterConfig::round_robin(3900);

        let ctx = AppTestContext::new_with_config(
            config,
            vec![
                TestWorkerConfig::healthy(19900),
                TestWorkerConfig::healthy(19901),
            ],
        )
        .await;

        let app = ctx.create_app();

        // List workers via GET /workers
        let req = Request::builder()
            .method("GET")
            .uri("/workers")
            .body(Body::empty())
            .unwrap();

        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "GET /workers should return OK"
        );

        ctx.shutdown().await;
    }

    /// Test that routing continues to work with multiple workers
    #[tokio::test]
    async fn test_routing_with_multiple_workers() {
        let config = TestRouterConfig::round_robin(3901);

        let ctx = AppTestContext::new_with_config(
            config,
            vec![
                TestWorkerConfig::healthy(19902),
                TestWorkerConfig::healthy(19903),
            ],
        )
        .await;

        let app = ctx.create_app();
        let mut success_count = 0;

        // Verify routing distributes across workers
        for i in 0..20 {
            let payload = json!({
                "text": format!("Test request {}", i),
                "stream": false
            });

            let req = Request::builder()
                .method("POST")
                .uri("/generate")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&payload).unwrap()))
                .unwrap();

            let resp = app.clone().oneshot(req).await.unwrap();
            if resp.status() == StatusCode::OK {
                success_count += 1;
            }
        }

        assert_eq!(
            success_count, 20,
            "All requests should succeed with multiple workers"
        );

        ctx.shutdown().await;
    }

    /// Test that requests continue to work during worker operations
    #[tokio::test]
    async fn test_requests_during_worker_changes() {
        let config = TestRouterConfig::round_robin(3902);

        let ctx =
            AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(19904)]).await;

        let app = ctx.create_app();

        // Send requests and verify they succeed
        let mut success_count = 0;
        for i in 0..10 {
            let payload = json!({
                "text": format!("Request during changes {}", i),
                "stream": false
            });

            let req = Request::builder()
                .method("POST")
                .uri("/generate")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&payload).unwrap()))
                .unwrap();

            let resp = app.clone().oneshot(req).await.unwrap();
            if resp.status() == StatusCode::OK {
                success_count += 1;
            }
        }

        assert_eq!(
            success_count, 10,
            "All requests should succeed during normal operation"
        );

        ctx.shutdown().await;
    }

    /// PUT /workers/{id} must actually apply the new spec.
    ///
    /// The handler returns 202 and runs the registration workflow in the
    /// background. Before the registration mode existed, that workflow always
    /// rejected an already-registered URL, so the replace failed after the
    /// caller had already seen 202.
    #[tokio::test]
    async fn test_replace_worker_applies_new_spec() {
        let config = TestRouterConfig::round_robin(3903);

        let ctx =
            AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(19905)]).await;

        let app = ctx.create_app();

        async fn get_worker(app: axum::Router, worker_id: &str) -> serde_json::Value {
            let req = Request::builder()
                .method("GET")
                .uri(format!("/workers/{worker_id}"))
                .body(Body::empty())
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK, "GET /workers/{{id}} failed");
            let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            serde_json::from_slice(&bytes).unwrap()
        }

        let req = Request::builder()
            .method("GET")
            .uri("/workers")
            .body(Body::empty())
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let listed: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        let worker = &listed["workers"][0];
        let worker_id = worker["id"].as_str().unwrap().to_string();
        let url = worker["url"].as_str().unwrap().to_string();
        let old_priority = worker["priority"].as_u64().unwrap();
        let new_priority = old_priority + 7;

        // Same URL (required by the handler), different priority.
        let body = json!({ "url": url, "priority": new_priority });
        let req = Request::builder()
            .method("PUT")
            .uri(format!("/workers/{worker_id}"))
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&body).unwrap()))
            .unwrap();
        let resp = app.clone().oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::ACCEPTED,
            "PUT /workers/{{id}} should be accepted"
        );

        // The workflow runs in the background, so poll for the new value.
        let mut applied = false;
        for _ in 0..40 {
            tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;
            let current = get_worker(app.clone(), &worker_id).await;
            if current["priority"].as_u64() == Some(new_priority) {
                applied = true;
                break;
            }
        }

        let current = get_worker(app.clone(), &worker_id).await;
        assert!(applied, "PUT never applied. Worker still reads: {current}");
        assert_eq!(
            current["url"].as_str(),
            Some(url.as_str()),
            "URL must not change"
        );

        ctx.shutdown().await;
    }
}

#[cfg(test)]
mod discovery_ownership_tests {
    use std::{sync::Arc, time::Duration};

    use openai_protocol::worker::{HealthCheckConfig, WorkerType};
    use smg::{
        config::RouterConfig,
        routers::{grpc::backend_client::BasicWorkerBuilder, http::router::Router as HttpRouter},
    };
    use smg_service_discovery::{DISCOVERY_ID_LABEL, DISCOVERY_PROVIDER_LABEL};

    use super::*;
    use crate::common::{create_test_context, test_app::create_test_app_with_context};

    /// Through the HTTP API a worker can neither be handed to discovery nor
    /// edited behind its provider's back: a label under the reserved prefix
    /// is a 400 on POST, PUT and PATCH; a PUT, or a PATCH of labels, of a
    /// discovered worker is a 409 naming its provider; a PATCH of what no
    /// provider publishes is applied, and a DELETE is taken and removes it.
    #[tokio::test]
    async fn the_worker_api_stays_out_of_discovery_ownership() {
        let context = create_test_context(RouterConfig {
            disable_load_monitoring: true,
            ..Default::default()
        })
        .await;
        let health = HealthCheckConfig {
            disable_health_check: true,
            drain_settle_secs: 0,
            ..Default::default()
        };
        for (url, labels) in [
            (
                "http://discovered:30000",
                vec![
                    (DISCOVERY_PROVIDER_LABEL, "file"),
                    (DISCOVERY_ID_LABEL, "engine-0"),
                ],
            ),
            ("http://manual:30000", vec![]),
        ] {
            let mut builder = BasicWorkerBuilder::new(url)
                .worker_type(WorkerType::Regular)
                .health_config(health.clone());
            for (key, value) in labels {
                builder = builder.label(key, value);
            }
            context
                .worker_registry
                .register(Arc::new(builder.build()))
                .unwrap();
        }
        let router = Arc::new(HttpRouter::new(&context).await.unwrap());
        let app = create_test_app_with_context(router, Arc::clone(&context));
        let id_of = |url: &str| {
            context
                .worker_registry
                .get_id_by_url(url)
                .unwrap()
                .as_str()
                .to_string()
        };
        let discovered = format!("/workers/{}", id_of("http://discovered:30000"));
        let manual = format!("/workers/{}", id_of("http://manual:30000"));

        let reserved = json!({ DISCOVERY_PROVIDER_LABEL: "file" });
        for (method, uri, body) in [
            (
                "POST",
                "/workers",
                json!({"url": "http://new:30000", "labels": reserved}),
            ),
            (
                "PUT",
                manual.as_str(),
                json!({"url": "http://manual:30000", "labels": reserved}),
            ),
            ("PATCH", manual.as_str(), json!({ "labels": reserved })),
        ] {
            let (status, body) = send(&app, method, uri, Some(body)).await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "{method} {uri}: {body}");
            let error = body["error"].as_str().unwrap_or_default();
            assert!(
                error.contains("'smg.ai/discovery-provider'")
                    && error.contains("reserved for worker discovery"),
                "{method} {uri}: {body}"
            );
        }

        for (method, body) in [
            (
                "PUT",
                json!({"url": "http://discovered:30000", "priority": 7}),
            ),
            ("PATCH", json!({"labels": {"env": "prod"}})),
        ] {
            let (status, body) = send(&app, method, &discovered, Some(body)).await;
            assert_eq!(status, StatusCode::CONFLICT, "{method}: {body}");
            assert_eq!(body["code"], "WORKER_DISCOVERY_OWNED", "{method}: {body}");
            let error = body["error"].as_str().unwrap_or_default();
            assert!(
                error.contains("'file' discovery provider") && error.contains("discovery source"),
                "{method}: {body}"
            );
        }

        let (status, body) = send(&app, "PATCH", &discovered, Some(json!({"priority": 7}))).await;
        assert_eq!(
            status,
            StatusCode::ACCEPTED,
            "PATCH of the priority: {body}"
        );
        tokio::time::timeout(Duration::from_secs(10), async {
            while context
                .worker_registry
                .get_by_url("http://discovered:30000")
                .is_none_or(|worker| worker.priority() != 7)
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("an accepted PATCH of a discovered worker's priority applies it");

        let (status, body) = send(&app, "DELETE", &discovered, None).await;
        assert_eq!(status, StatusCode::ACCEPTED, "DELETE: {body}");
        tokio::time::timeout(Duration::from_secs(10), async {
            while context
                .worker_registry
                .get_by_url("http://discovered:30000")
                .is_some()
            {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("an accepted DELETE of a discovered worker removes it");
    }
}

/// One request to the worker API: the status and the JSON answer (`Null`
/// for an empty body).
#[expect(
    clippy::unwrap_used,
    reason = "test helper: the request is well-formed"
)]
async fn send(
    app: &axum::Router,
    method: &str,
    uri: &str,
    body: Option<serde_json::Value>,
) -> (StatusCode, serde_json::Value) {
    let request = Request::builder().method(method).uri(uri);
    let request = match body {
        Some(body) => request
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string())),
        None => request.body(Body::empty()),
    }
    .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    let status = response.status();
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    (
        status,
        serde_json::from_slice(&bytes).unwrap_or(serde_json::Value::Null),
    )
}

/// The JSON a GET of `uri` answers on the production route table.
#[expect(clippy::unwrap_used, reason = "test helper: the answer is JSON")]
async fn json_of(app: &axum::Router, uri: &str) -> serde_json::Value {
    let request = Request::builder().uri(uri).body(Body::empty()).unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), StatusCode::OK, "GET {uri}");
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

/// `GET /workers?format=manifest` answers the registered fleet in the file
/// provider's manifest shape; the default answer keeps its records, and
/// `?origin=` tells the locally registered workers from the discovered ones.
#[tokio::test]
async fn the_manifest_format_exports_the_registered_fleet() {
    let config = TestRouterConfig::round_robin(3916);
    let ctx = AppTestContext::new_with_config(config, vec![TestWorkerConfig::healthy(19916)]).await;
    let app = ctx.create_app();

    let manifest = json_of(&app, "/workers?format=manifest").await;
    assert_eq!(manifest["version"], json!(1), "{manifest}");
    let worker = &manifest["workers"][0];
    assert!(
        worker["url"]
            .as_str()
            .is_some_and(|url| url.ends_with(":19916")),
        "{manifest}"
    );
    assert_eq!(worker["worker_type"], json!("regular"), "{manifest}");
    assert!(worker.get("id").is_none(), "{manifest}");
    assert!(worker.get("api_key").is_none(), "{manifest}");
    assert!(manifest.get("warnings").is_none(), "{manifest}");

    let records = json_of(&app, "/workers").await;
    assert_eq!(records["total"], json!(1), "{records}");
    assert!(records["stats"].is_object(), "{records}");
    assert!(
        records["workers"][0]["is_healthy"].is_boolean(),
        "{records}"
    );

    assert_eq!(
        json_of(&app, "/workers?origin=local").await["total"],
        json!(1)
    );
    assert_eq!(
        json_of(&app, "/workers?origin=discovery").await["total"],
        json!(0)
    );

    ctx.shutdown().await;
}

#[cfg(test)]
mod pending_registration_tests {
    use std::{sync::Arc, time::Duration};

    use smg::{config::RouterConfig, routers::http::router::Router as HttpRouter};
    use smg_worker::test_support::RefusedAddress;
    use wfaas::{StateStore, StepId, StepStatus};

    use super::*;
    use crate::common::{
        create_test_context,
        mock_worker::{HealthStatus, MockWorker, MockWorkerConfig, WorkerType},
        test_app::create_test_app_with_context,
    };

    /// `GET /workers/{id}` until `settled` holds of its answer or `wait` runs
    /// out: the last answer.
    async fn get_until(
        app: &axum::Router,
        id: &str,
        wait: Duration,
        settled: impl Fn(StatusCode, &serde_json::Value) -> bool,
    ) -> (StatusCode, serde_json::Value) {
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            let (status, body) = send(app, "GET", &format!("/workers/{id}"), None).await;
            if settled(status, &body) || tokio::time::Instant::now() >= deadline {
                return (status, body);
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// A registration whose engine is unreachable polls it for the startup
    /// timeout; a DELETE in that time ends the poll: the id reads gone, the
    /// registration's task is over and the URL takes a new registration.
    #[tokio::test]
    async fn deleting_a_registration_still_polling_its_engine_ends_the_poll_and_frees_the_url() {
        let context = create_test_context(RouterConfig {
            disable_load_monitoring: true,
            worker_startup_check_interval_secs: 1,
            worker_startup_timeout_secs: 60,
            ..Default::default()
        })
        .await;
        let router = Arc::new(HttpRouter::new(&context).await.unwrap());
        let app = create_test_app_with_context(router, Arc::clone(&context));
        let engine = &context
            .workflow_engines
            .get()
            .expect("the harness starts the engines")
            .worker_registration;
        // The engine's address, refused for the whole case: no other test of
        // the binary can be handed the port and answer in its place.
        let closed = RefusedAddress::reserve();
        let url = closed.http_url();

        let (status, body) = send(&app, "POST", "/workers", Some(json!({"url": url}))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let id = body["worker_id"]
            .as_str()
            .expect("the 202 names the id")
            .to_string();

        // The registration is in its poll: its workflow runs and the worker
        // reads pending.
        for _ in 0..250 {
            if engine.active_workflow_count() > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(engine.active_workflow_count(), 1, "the registration polls");
        let (status, body) = send(&app, "GET", &format!("/workers/{id}"), None).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["status"], json!("pending"), "{body}");
        // The registration is polled or ended, not edited: a PATCH of its id
        // is told to poll it and queues no update job (one would have taken
        // the registration's entry in the job queue, and a second POST the
        // same id).
        let (status, body) = send(
            &app,
            "PATCH",
            &format!("/workers/{id}"),
            Some(json!({"labels": {"tier": "a"}})),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert_eq!(body["code"], json!("WORKER_CREATE_IN_PROGRESS"), "{body}");
        assert!(
            body["error"].as_str().unwrap_or_default().contains(&id),
            "the PATCH is told which id to poll: {body}"
        );
        // The URL is held by the poll: a second registration is told to poll it.
        let (status, body) = send(&app, "POST", "/workers", Some(json!({"url": url}))).await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert_eq!(body["code"], json!("WORKER_CREATE_IN_PROGRESS"), "{body}");
        assert!(
            body["error"].as_str().unwrap_or_default().contains(&id),
            "the second POST is told which id to poll: {body}"
        );

        let (status, body) = send(&app, "DELETE", &format!("/workers/{id}"), None).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");

        // A client's retry of the DELETE before the cancelled job has ended
        // is 202 as well (404 once it has) and queues no removal, so a POST
        // in that window is still told to poll the registration, and never
        // lands under the cancelled id.
        let (status, body) = send(&app, "DELETE", &format!("/workers/{id}"), None).await;
        assert!(
            status == StatusCode::ACCEPTED || status == StatusCode::NOT_FOUND,
            "the repeated DELETE: {status} {body}"
        );
        let (status, body) = send(&app, "POST", "/workers", Some(json!({"url": url}))).await;
        if status == StatusCode::ACCEPTED {
            // The cancelled job had ended: a new registration under a new id,
            // ended here as the first one is below.
            let third = body["worker_id"].as_str().unwrap_or_default().to_string();
            assert_ne!(third, id, "the POST landed under the cancelled id: {body}");
            let (status, body) = send(&app, "DELETE", &format!("/workers/{third}"), None).await;
            assert_eq!(status, StatusCode::ACCEPTED, "{body}");
            let (status, body) = get_until(&app, &third, Duration::from_secs(10), |status, _| {
                status == StatusCode::NOT_FOUND
            })
            .await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
        } else {
            assert_eq!(status, StatusCode::CONFLICT, "{body}");
            assert_eq!(body["code"], json!("WORKER_CREATE_IN_PROGRESS"), "{body}");
        }

        // The poll ends: the id reads gone and no registration task is left.
        let (status, body) = get_until(&app, &id, Duration::from_secs(10), |status, _| {
            status == StatusCode::NOT_FOUND
        })
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "the deleted registration still reads {body}"
        );
        for _ in 0..250 {
            if engine.active_workflow_count() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            engine.active_workflow_count(),
            0,
            "the deleted registration's task is over"
        );

        // The URL takes a new registration under a new id, which a DELETE ends
        // the same way.
        let (status, body) = send(&app, "POST", "/workers", Some(json!({"url": url}))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let second = body["worker_id"]
            .as_str()
            .expect("the 202 names the id")
            .to_string();
        assert_ne!(second, id, "a new registration, a new id");
        for _ in 0..250 {
            if engine.active_workflow_count() > 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let (status, body) = send(&app, "DELETE", &format!("/workers/{second}"), None).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let (status, body) = get_until(&app, &second, Duration::from_secs(10), |status, _| {
            status == StatusCode::NOT_FOUND
        })
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    }

    /// A DELETE straight after the 202, before the registration's job has
    /// started its workflow, ends the registration as well: the id reads
    /// gone, no task is left and the URL takes a new registration.
    #[tokio::test]
    async fn deleting_a_registration_before_its_job_starts_ends_it_too() {
        let context = create_test_context(RouterConfig {
            disable_load_monitoring: true,
            worker_startup_check_interval_secs: 1,
            worker_startup_timeout_secs: 60,
            ..Default::default()
        })
        .await;
        let router = Arc::new(HttpRouter::new(&context).await.unwrap());
        let app = create_test_app_with_context(router, Arc::clone(&context));
        let engine = &context
            .workflow_engines
            .get()
            .expect("the harness starts the engines")
            .worker_registration;
        // The engine's address, refused for the whole case: no other test of
        // the binary can be handed the port and answer in its place.
        let closed = RefusedAddress::reserve();
        let url = closed.http_url();

        let (status, body) = send(&app, "POST", "/workers", Some(json!({"url": url}))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let id = body["worker_id"]
            .as_str()
            .expect("the 202 names the id")
            .to_string();
        let (status, body) = send(&app, "DELETE", &format!("/workers/{id}"), None).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");

        let (status, body) = get_until(&app, &id, Duration::from_secs(10), |status, _| {
            status == StatusCode::NOT_FOUND
        })
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "the registration deleted before its job started still reads {body}"
        );
        for _ in 0..250 {
            if engine.active_workflow_count() == 0 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            engine.active_workflow_count(),
            0,
            "no registration task is left"
        );

        let (status, body) = send(&app, "POST", "/workers", Some(json!({"url": url}))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let second = body["worker_id"]
            .as_str()
            .expect("the 202 names the id")
            .to_string();
        assert_ne!(second, id, "a new registration, a new id");
        let (status, body) = send(&app, "DELETE", &format!("/workers/{second}"), None).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let (status, body) = get_until(&app, &second, Duration::from_secs(10), |status, _| {
            status == StatusCode::NOT_FOUND
        })
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND, "{body}");
    }

    /// A registration whose engine comes up during the poll: a DELETE in the
    /// poll wins, and the engine never registers under the deleted id.
    /// Without the change the removal was lost on "not found", and the next
    /// attempt registered the engine, which then served.
    #[tokio::test]
    async fn deleting_a_registration_in_its_poll_wins_over_the_engine_coming_up() {
        let context = create_test_context(RouterConfig {
            disable_load_monitoring: true,
            worker_startup_check_interval_secs: 1,
            worker_startup_timeout_secs: 60,
            ..Default::default()
        })
        .await;
        let router = Arc::new(HttpRouter::new(&context).await.unwrap());
        let app = create_test_app_with_context(router, Arc::clone(&context));
        let engine = &context
            .workflow_engines
            .get()
            .expect("the harness starts the engines")
            .worker_registration;
        // The engine's address, refused until the engine comes up on it: the
        // port is held from here on, so no other test of the binary can be
        // handed it.
        let closed = RefusedAddress::reserve();
        let port = closed.port();
        let url = closed.http_url();

        let (status, body) = send(&app, "POST", "/workers", Some(json!({"url": url}))).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");
        let id = body["worker_id"]
            .as_str()
            .expect("the 202 names the id")
            .to_string();

        // The first probe failed on the closed port: the step waits out its
        // interval before the next attempt.
        let probe = StepId::new("detect_connection_mode");
        let mut retrying = false;
        for _ in 0..250 {
            let states = engine
                .state_store()
                .list_active()
                .await
                .expect("the store lists its workflows");
            if states.iter().any(|state| {
                state.context.data.config.url == url
                    && state
                        .step_states
                        .get(&probe)
                        .is_some_and(|step| step.status == StepStatus::Retrying)
            }) {
                retrying = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(retrying, "the registration's probe waits out its interval");

        // The engine comes up on that port, on the held socket itself, in
        // time for the next attempt.
        let mut mock = MockWorker::new(MockWorkerConfig {
            port,
            worker_type: WorkerType::Regular,
            health_status: HealthStatus::Healthy,
            response_delay_ms: 0,
            fail_rate: 0.0,
        });
        let served = mock
            .start_on(closed.listen())
            .await
            .expect("the mock engine starts");
        assert_eq!(served, url, "the mock engine took the registration's port");

        let (status, body) = send(&app, "DELETE", &format!("/workers/{id}"), None).await;
        assert_eq!(status, StatusCode::ACCEPTED, "{body}");

        let (status, body) = get_until(&app, &id, Duration::from_secs(10), |status, _| {
            status == StatusCode::NOT_FOUND
        })
        .await;
        assert_eq!(
            status,
            StatusCode::NOT_FOUND,
            "the engine came up and the DELETE was lost: {body}"
        );
        // Two intervals on, the engine has not registered under the URL.
        tokio::time::sleep(Duration::from_millis(2500)).await;
        let (status, body) = send(&app, "GET", "/workers", None).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let registered = body["workers"]
            .as_array()
            .is_some_and(|workers| workers.iter().any(|worker| worker["url"] == json!(url)));
        assert!(
            !registered,
            "the engine registered after the DELETE: {body}"
        );
        assert_eq!(
            engine.active_workflow_count(),
            0,
            "no registration task is left"
        );
        mock.stop().await;
    }
}

#[cfg(test)]
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod under_a_controller_tests {
    use std::sync::Arc;

    use openai_protocol::worker::{HealthCheckConfig, WorkerType};
    use smg::{
        app_context::AppContext,
        config::RouterConfig,
        routers::{grpc::backend_client::BasicWorkerBuilder, http::router::Router as HttpRouter},
        workflow::{JobQueue, JobQueueConfig, WorkflowEngines},
    };
    use smg_worker::test_support::RefusedAddress;

    use super::*;
    use crate::common::test_app::create_test_app_with_context;

    const FOLLOWED: &str = "http://followed:30000";

    /// A gateway under the controller at `address`, with the admin key
    /// `api_key` or with none: its routes and its context. The context is
    /// the start's own, with the start's job queue and workflow engines
    /// laid behind it, so a worker write that reaches its handler is taken.
    async fn under_a_controller(
        address: &RefusedAddress,
        api_key: Option<&str>,
    ) -> (axum::Router, Arc<AppContext>) {
        let config = RouterConfig {
            grand_central: true,
            grand_central_address: Some(address.addr().to_string()),
            api_key: api_key.map(str::to_owned),
            ..Default::default()
        };
        let context = AppContext::from_config(config.clone(), 10, None, None)
            .await
            .unwrap();
        let context = Arc::new(context);
        let queue = JobQueue::new(JobQueueConfig::default(), Arc::downgrade(&context));
        context.worker_job_queue.set(queue).unwrap();
        let engines = WorkflowEngines::new(&config);
        context.workflow_engines.set(engines).unwrap();
        let router = Arc::new(HttpRouter::new(&context).await.unwrap());
        let app = create_test_app_with_context(router, Arc::clone(&context));
        (app, context)
    }

    /// A gateway under a controller (`--grand-central-address`) refuses
    /// every worker write on its admin routes: the controller owns the
    /// worker list. POST, PUT, PATCH and DELETE answer 409
    /// `WORKER_CONTROLLER_OWNED` in the routes' error body, ahead of the
    /// request's body, and the list stays as it was. The reads answer as on
    /// any gateway. The refusal stands behind the routes' authentication.
    #[tokio::test]
    async fn a_gateway_under_a_controller_refuses_worker_writes() {
        // Nothing listens at the address: the follower dials and waits.
        let unserved = RefusedAddress::reserve();
        let (app, context) = under_a_controller(&unserved, None).await;
        // A worker of the list, as the follower lays one.
        let followed = BasicWorkerBuilder::new(FOLLOWED)
            .worker_type(WorkerType::Regular)
            .health_config(HealthCheckConfig {
                disable_health_check: true,
                ..Default::default()
            })
            .build();
        context
            .worker_registry
            .register(Arc::new(followed))
            .unwrap();
        let id = context.worker_registry.get_id_by_url(FOLLOWED).unwrap();
        let one = format!("/workers/{}", id.as_str());

        let worker = json!({"url": "http://new:30000"});
        for (method, uri, body) in [
            ("POST", "/workers", Some(worker.clone())),
            (
                "PUT",
                one.as_str(),
                Some(json!({"url": FOLLOWED, "priority": 7})),
            ),
            ("PATCH", one.as_str(), Some(json!({"priority": 7}))),
            ("DELETE", one.as_str(), None),
            // A body no handler takes: the refusal comes ahead of it.
            ("POST", "/workers", Some(json!("no worker"))),
        ] {
            let (status, answer) = send(&app, method, uri, body).await;
            assert_eq!(status, StatusCode::CONFLICT, "{method} {uri}: {answer}");
            assert_eq!(
                answer,
                json!({
                    "error": "This gateway is under a Grand Central controller \
                              (--grand-central-address): the controller owns the worker list. \
                              Add, change and remove workers at the controller.",
                    "code": "WORKER_CONTROLLER_OWNED"
                }),
                "{method} {uri}"
            );
        }
        let list = json_of(&app, "/workers").await;
        assert_eq!(list["total"], json!(1), "{list}");
        assert_eq!(list["workers"][0]["url"], json!(FOLLOWED), "{list}");
        assert_eq!(json_of(&app, &one).await["url"], json!(FOLLOWED));

        let (keyed, _context) = under_a_controller(&unserved, Some("admin-key")).await;
        let (status, answer) = send(&keyed, "POST", "/workers", Some(worker)).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED, "no key: {answer}");
    }

    /// A gateway under a controller (`--grand-central-address`) polls no
    /// worker's load, and its two loads routes say so: `GET /loads` and its
    /// alias `GET /get_loads` answer 409 `LOADS_CONTROLLER_OWNED` in the
    /// worker routes' error body, with a query or with none. The public
    /// route answers a caller that shows no key. The alias is an admin
    /// route: its refusal stands behind the routes' authentication.
    #[tokio::test]
    async fn a_gateway_under_a_controller_refuses_a_read_of_the_loads() {
        // Nothing listens at the address: the follower dials and waits.
        let unserved = RefusedAddress::reserve();
        let refusal = json!({
            "error": "This gateway is under a Grand Central controller \
                      (--grand-central-address): it polls no worker's load.",
            "code": "LOADS_CONTROLLER_OWNED"
        });
        let (app, _context) = under_a_controller(&unserved, None).await;
        for uri in [
            "/loads",
            "/get_loads",
            "/loads?model=a-model",
            "/get_loads?no=such",
        ] {
            let (status, answer) = send(&app, "GET", uri, None).await;
            assert_eq!(status, StatusCode::CONFLICT, "{uri}: {answer}");
            assert_eq!(answer, refusal, "{uri}");
        }

        let (keyed, _context) = under_a_controller(&unserved, Some("admin-key")).await;
        let (status, answer) = send(&keyed, "GET", "/loads", None).await;
        assert_eq!(status, StatusCode::CONFLICT, "the public route: {answer}");
        assert_eq!(answer, refusal, "the public route, no key");
        let (status, answer) = send(&keyed, "GET", "/get_loads", None).await;
        assert_eq!(
            status,
            StatusCode::UNAUTHORIZED,
            "the alias, no key: {answer}"
        );
        let with_key = Request::builder()
            .uri("/get_loads")
            .header("authorization", "Bearer admin-key")
            .body(Body::empty())
            .unwrap();
        let response = keyed.clone().oneshot(with_key).await.unwrap();
        assert_eq!(response.status(), StatusCode::CONFLICT, "the alias, keyed");
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let answer: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(answer, refusal, "the alias, keyed");
    }

    /// The refusal is the follower's alone. A classic gateway, and one with
    /// Grand Central in its own process (`--grand-central on` and no
    /// controller's address), answer both loads routes with their usual
    /// object, as before: here with no worker polled, so with no load in it.
    #[tokio::test]
    async fn a_gateway_under_no_controller_answers_the_loads_as_before() {
        for grand_central in [false, true] {
            let config = RouterConfig {
                grand_central,
                ..Default::default()
            };
            let context = AppContext::from_config(config, 10, None, None)
                .await
                .unwrap();
            let context = Arc::new(context);
            let router = Arc::new(HttpRouter::new(&context).await.unwrap());
            let app = create_test_app_with_context(router, Arc::clone(&context));
            for uri in ["/loads", "/get_loads"] {
                let body = json_of(&app, uri).await;
                let at = format!("the option {grand_central}, {uri}: {body}");
                assert_eq!(body["loads"], json!([]), "{at}");
                assert_eq!(body["dp_rank_count"], json!(0), "{at}");
                let version = concat!("smg-", env!("CARGO_PKG_VERSION"));
                assert_eq!(body["version"], json!(version), "{at}");
            }
        }
    }
}
