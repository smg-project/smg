use std::sync::Arc;

use super::*;
use crate::{
    connection::engine::{EngineConnection, HealthAnswer, ZmqLink},
    test_support::{RefusedAddress, ScriptedAnswers, ScriptedConnector},
    workflow::host::testing::worker_client,
};

#[tokio::test]
async fn grpc_detection_handles_u64_max_timeout_without_overflow_panic() {
    let nobody = ScriptedConnector::default();
    let err = tokio::time::timeout(
        Duration::from_secs(2),
        detect_grpc_runtime(&nobody, "grpc://worker-a:9000", u64::MAX, None),
    )
    .await
    .expect("unreachable gRPC detection must finish promptly")
    .expect_err("unreachable connector must return Err without panicking");
    assert!(err.contains("gRPC backend detection failed"), "got: {err}");

    let runtime = GRPC_DETECTION_ORDER[1];
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    })));
    let connector = ScriptedConnector::default().with_engine(runtime, engine);
    let picked = tokio::time::timeout(
        Duration::from_secs(2),
        detect_grpc_runtime(&connector, "grpc://worker-a:9000", u64::MAX, None),
    )
    .await
    .expect("reachable gRPC detection must finish promptly");
    assert_eq!(picked, Ok(runtime));
}

#[tokio::test]
async fn http_detection_handles_u64_max_timeout_without_overflow_panic() {
    let refused = RefusedAddress::reserve();
    let url = format!("http://127.0.0.1:{}", refused.port());
    let client = worker_client();

    let err = detect_http_runtime(&url, u64::MAX, &client, None, None)
        .await
        .expect_err("refused HTTP endpoint must return Err without panicking");
    assert!(
        err.contains("Could not detect HTTP backend"),
        "unexpected error: {err}"
    );

    let probe = probe_models_endpoint(&url, u64::MAX, &client, None).await;
    assert!(matches!(probe, ModelsProbe::Failed(_)));
}

#[tokio::test(start_paused = true)]
async fn grpc_detection_hedges_at_budget_divided_by_twice_runtime_count() {
    #[derive(Debug)]
    struct StallingFirst {
        second: Arc<ScriptedAnswers>,
    }

    #[async_trait]
    impl EngineConnector for StallingFirst {
        async fn connect_grpc(
            &self,
            _base_url: &str,
            runtime: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, crate::worker::EngineConnectError> {
            if runtime == GRPC_DETECTION_ORDER[0] {
                std::future::pending::<()>().await;
            }
            if runtime == GRPC_DETECTION_ORDER[1] {
                return Ok(Arc::clone(&self.second) as Arc<dyn EngineConnection>);
            }
            Err(crate::worker::EngineConnectError::failed("unused"))
        }

        async fn connect_zmq(&self, _link: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("unused".to_string())
        }

        async fn dial_grpc(&self, _base_url: &str, _timeout: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let connector = StallingFirst {
        second: Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
            healthy: true,
            message: String::new(),
        }))),
    };
    let started = Instant::now();
    let res = detect_grpc_runtime(&connector, "grpc://worker-a:9000", 24, None).await;
    let elapsed = started.elapsed();
    assert_eq!(res, Ok(GRPC_DETECTION_ORDER[1]));
    let expected_hedge = Duration::from_secs(24) / (GRPC_DETECTION_ORDER.len() * 2) as u32;
    assert!(
        elapsed >= expected_hedge && elapsed < expected_hedge + Duration::from_millis(500),
        "expected hedge near {expected_hedge:?}, got {elapsed:?}"
    );
}

#[test]
fn add_deadline_clamps_overflowing_durations() {
    let now = Instant::now();
    assert_eq!(
        add_deadline(now, Duration::from_secs(5)),
        now + Duration::from_secs(5)
    );
    assert_eq!(
        add_deadline(now, Duration::MAX),
        now + Duration::from_secs(MAX_DETECT_TIMEOUT_SECS)
    );
}
