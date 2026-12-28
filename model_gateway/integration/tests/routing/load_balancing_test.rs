use axum::{
    body::Body,
    extract::Request,
    http::{header::CONTENT_TYPE, StatusCode},
};
use serde_json::json;
use smg::config::{CircuitBreakerConfig, RetryConfig};
use tower::ServiceExt;

use crate::common::{AppTestContext, TestRouterConfig, TestWorkerConfig};

#[cfg(test)]
mod round_robin_tests {
    use super::*;

    #[tokio::test]
    async fn test_round_robin_distribution() {
        let config = TestRouterConfig::round_robin(3100);
        let ctx =
            AppTestContext::new_with_config(config, TestWorkerConfig::healthy_workers(19001, 3))
                .await;

        let app = ctx.create_app();
        let num_requests = 30;
        let mut success_count = 0;

        for i in 0..num_requests {
            let payload = json!({
                "text": format!("Request {}", i),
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
            success_count, num_requests,
            "All requests should succeed with round robin"
        );

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_round_robin_with_failing_worker() {
        let config = TestRouterConfig::round_robin_with_retry(
            3101,
            RetryConfig {
                max_retries: 2,
                initial_backoff_ms: 10,
                max_backoff_ms: 50,
                ..Default::default()
            },
        );
        let ctx = AppTestContext::new_with_config(
            config,
            vec![
                TestWorkerConfig::flaky(19004, 1.0), // Always fail
                TestWorkerConfig::healthy(19005),    // Always succeed
            ],
        )
        .await;

        let app = ctx.create_app();

        let payload = json!({
            "text": "Test with retries",
            "stream": false
        });

        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert_eq!(
            resp.status(),
            StatusCode::OK,
            "Request should succeed via retry on healthy worker"
        );

        ctx.shutdown().await;
    }
}

#[cfg(test)]
mod random_tests {
    use super::*;

    #[tokio::test]
    async fn test_random_distribution() {
        let config = TestRouterConfig::random(3102);
        let ctx =
            AppTestContext::new_with_config(config, TestWorkerConfig::healthy_workers(19010, 2))
                .await;

        let app = ctx.create_app();
        let num_requests = 20;
        let mut success_count = 0;

        for i in 0..num_requests {
            let payload = json!({
                "text": format!("Random request {}", i),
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
            success_count, num_requests,
            "All requests should succeed with random policy"
        );

        ctx.shutdown().await;
    }
}

#[cfg(test)]
mod cache_aware_tests {
    use super::*;

    #[tokio::test]
    async fn test_cache_aware_consistent_routing() {
        let config = TestRouterConfig::cache_aware(3103);
        let ctx =
            AppTestContext::new_with_config(config, TestWorkerConfig::healthy_workers(19020, 2))
                .await;

        let app = ctx.create_app();

        let same_prompt = "Hello, cache-aware routing test!";
        let mut worker_ids: Vec<Option<String>> = Vec::new();

        for _ in 0..5 {
            let payload = json!({
                "text": same_prompt,
                "stream": false
            });

            let req = Request::builder()
                .method("POST")
                .uri("/generate")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&payload).unwrap()))
                .unwrap();

            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);

            let worker_id = resp
                .headers()
                .get("x-worker-id")
                .map(|v| v.to_str().unwrap().to_string());
            worker_ids.push(worker_id);
        }

        assert_eq!(worker_ids.len(), 5);

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_cache_aware_different_prompts() {
        let config = TestRouterConfig::cache_aware(3104);
        let ctx =
            AppTestContext::new_with_config(config, TestWorkerConfig::healthy_workers(19022, 2))
                .await;

        let app = ctx.create_app();
        let prompts = vec![
            "First unique prompt",
            "Second unique prompt",
            "Third unique prompt",
            "Fourth unique prompt",
        ];

        let mut success_count = 0;
        for prompt in prompts {
            let payload = json!({
                "text": prompt,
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

        assert_eq!(success_count, 4);

        ctx.shutdown().await;
    }
}

#[cfg(test)]
mod worker_health_tests {
    use super::*;

    #[tokio::test]
    async fn test_skip_failing_workers() {
        let config = TestRouterConfig::round_robin_with_reliability(
            3105,
            RetryConfig {
                max_retries: 3,
                initial_backoff_ms: 10,
                max_backoff_ms: 50,
                ..Default::default()
            },
            CircuitBreakerConfig {
                failure_threshold: 2,
                success_threshold: 1,
                timeout_duration_secs: 2,
                window_duration_secs: 10,
            },
        );
        let ctx = AppTestContext::new_with_config(
            config,
            vec![
                TestWorkerConfig::flaky(19030, 1.0), // Always fails
                TestWorkerConfig::healthy(19031),    // Always succeeds
            ],
        )
        .await;

        let app = ctx.create_app();

        for i in 0..10 {
            let payload = json!({
                "text": format!("Request {}", i),
                "stream": false
            });

            let req = Request::builder()
                .method("POST")
                .uri("/generate")
                .header(CONTENT_TYPE, "application/json")
                .body(Body::from(serde_json::to_string(&payload).unwrap()))
                .unwrap();

            let resp = app.clone().oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        }

        ctx.shutdown().await;
    }

    #[tokio::test]
    async fn test_all_workers_unhealthy() {
        let ctx = AppTestContext::new(vec![]).await;

        let app = ctx.create_app();

        let payload = json!({
            "text": "Test with no workers",
            "stream": false
        });

        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        assert!(
            !resp.status().is_success(),
            "Expected error status when no workers available, got {}",
            resp.status()
        );

        ctx.shutdown().await;
    }
}

#[cfg(test)]
mod worker_response_delay_tests {
    use super::*;

    #[tokio::test]
    async fn test_worker_with_delay() {
        let config = TestRouterConfig::random(3106);
        let ctx = AppTestContext::new_with_config(
            config,
            vec![TestWorkerConfig::slow(19040, 100)], // 100ms delay
        )
        .await;

        let app = ctx.create_app();

        let start = std::time::Instant::now();
        let payload = json!({
            "text": "Test with delay",
            "stream": false
        });

        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();

        let resp = app.oneshot(req).await.unwrap();
        let elapsed = start.elapsed();

        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            elapsed.as_millis() >= 100,
            "Response should be delayed by at least 100ms, got {}ms",
            elapsed.as_millis()
        );

        ctx.shutdown().await;
    }
}

#[cfg(test)]
mod inflight_load_tests {
    use std::{sync::Arc, time::Duration};

    use super::*;
    use crate::common::mock_worker::{set_scheduler_controls, HoldGate, SchedulerControls};

    /// The in-flight counter is a worker property: `least_load`, `power_of_two` and `prefix_hash`
    /// rank by `Worker::load()` and metrics report it, so a guard is held for every request, even
    /// under `random`.
    #[expect(clippy::disallowed_methods, reason = "test infrastructure")]
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn test_inflight_load_tracked_for_load_agnostic_policy() {
        const WORKER_PORT: u16 = 19410;

        let gate = HoldGate::new();
        set_scheduler_controls(
            WORKER_PORT,
            SchedulerControls {
                max_running_requests: None,
                hold_gate: Some(Arc::clone(&gate)),
            },
        );

        let config = TestRouterConfig::random(3140);
        let ctx = AppTestContext::new_with_config(
            config,
            TestWorkerConfig::healthy_workers(WORKER_PORT, 1),
        )
        .await;
        let app = ctx.create_app();

        let worker = ctx
            .app_context
            .worker_registry
            .get_all()
            .into_iter()
            .next()
            .expect("the mock worker is registered");
        assert_eq!(worker.load(), 0, "no requests in flight yet");

        let payload = json!({ "text": "held request", "stream": false });
        let req = Request::builder()
            .method("POST")
            .uri("/generate")
            .header(CONTENT_TYPE, "application/json")
            .body(Body::from(serde_json::to_string(&payload).unwrap()))
            .unwrap();
        let held = tokio::spawn(async move { app.oneshot(req).await.unwrap() });

        tokio::time::timeout(Duration::from_secs(8), gate.wait_for_arrivals(1))
            .await
            .expect("request never reached the worker");
        assert_eq!(
            worker.load(),
            1,
            "a request parked at the worker must be counted as in flight"
        );

        gate.release();
        let resp = tokio::time::timeout(Duration::from_secs(8), held)
            .await
            .expect("held request did not complete in time")
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(
            worker.load(),
            0,
            "the guard must release the slot once the request finishes"
        );

        ctx.shutdown().await;
    }
}
