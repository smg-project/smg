//! The reach helpers' cases.

use std::{
    future::pending,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use http::{header::LOCATION, StatusCode};
use tonic::service::Routes;

use super::*;
use crate::{
    connection::client_factory::worker_client_builder,
    test_support::{CountingConnector, RefusedAddress, ScriptedAnswers, ScriptedConnector},
    worker::HttpPoolConfig,
    workflow::host::{
        testing::{worker_client, ProbingHost},
        WorkflowHost,
    },
};

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// `app` served on a listener of its own, over HTTP/1.1 and over HTTP/2 by
/// prior knowledge, at the address answered: one that states no scheme.
async fn serve(app: axum::Router) -> String {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let address = listener.local_addr().expect("an address");
    #[expect(
        clippy::disallowed_methods,
        reason = "test server lives for the duration of the test process"
    )]
    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("serve");
    });
    address.to_string()
}

/// A worker-directed client that speaks HTTP/2 by prior knowledge, as the
/// detection step's probe does where the host speaks HTTP/2 to its workers.
fn http2_client() -> Arc<Client> {
    ProbingHost::new(true, ScriptedConnector::default())
        .worker_client_cache()
        .get(&HttpPoolConfig::default(), true)
        .expect("a client")
}

/// A health route that answers 200 under the one header `name: value`.
fn health_under(name: &'static str, value: &'static str) -> axum::Router {
    let answer = move || async move { ([(name, value)], "ok") };
    axum::Router::new().route("/health", axum::routing::get(answer))
}

#[test]
fn http_health_url_accepts_http_https_and_bare_urls() {
    assert_eq!(
        http_health_url("http://localhost:30000").unwrap(),
        "http://localhost:30000/health"
    );
    assert_eq!(
        http_health_url("https://example.com/").unwrap(),
        "https://example.com/health"
    );
    assert_eq!(
        http_health_url("localhost:30000").unwrap(),
        "http://localhost:30000/health"
    );
}

#[test]
fn http_health_url_rejects_grpc_schemes() {
    assert!(http_health_url("grpc://localhost:30001").is_err());
    assert!(http_health_url("grpcs://localhost:30001").is_err());
}

/// An address registered with a query, at a port nobody listens on: the
/// failure does not repeat the query. The HTTP client's own error text
/// ends with the request URL, the query kept.
#[tokio::test]
async fn a_failed_http_probe_goes_without_the_clients_url() {
    let refused = RefusedAddress::reserve();
    let url = format!("{}?token=s3cret", refused.http_url());

    let err = try_http_reachable(&url, 1, &worker_client())
        .await
        .expect_err("nothing listens at the address");

    assert!(!err.contains("s3cret"), "{err}");
}

/// A gRPC server answers the health route's GET with the HTTP status 200
/// and states its refusal in its headers: the case's server is a gRPC
/// server's own router, with no service. Its port is no HTTP worker's,
/// asked over HTTP/2 by prior knowledge or over HTTP/1.1. The refusal says
/// why and names no part of the request.
#[tokio::test]
async fn a_grpc_servers_answer_is_no_http_workers() {
    let address = serve(Routes::default().into_axum_router()).await;

    for client in [http2_client(), worker_client()] {
        let refusal = try_http_reachable(&address, 1, &client)
            .await
            .expect_err("a gRPC server answered");
        assert_eq!(
            refusal,
            "Health check failed: the answer is a gRPC server's, by its headers"
        );
    }
}

/// Either header marks a 2xx answer as a gRPC server's: a gRPC content
/// type, whatever codec it names and in any case, or a gRPC status, a
/// healthy one too. A health route that answers 200 under neither is an
/// HTTP worker's, as it was: so is one whose content type only begins like
/// the gRPC one, and one whose header only ends like the status's name.
#[tokio::test]
async fn either_grpc_header_marks_an_answer_and_no_other_does() {
    let client = worker_client();
    for (name, value, grpc) in [
        ("content-type", "application/grpc", true),
        ("content-type", "application/grpc+proto", true),
        ("content-type", "Application/gRPC-Web", true),
        ("grpc-status", "0", true),
        ("content-type", "application/json", false),
        ("content-type", "application/grp", false),
        ("x-grpc-status", "12", false),
    ] {
        let address = serve(health_under(name, value)).await;
        let reached = try_http_reachable(&address, 1, &client).await;
        assert_eq!(reached.is_err(), grpc, "{name}: {value}");
    }
}

/// A health route that answers every request with `status`, and a
/// `Location` where `status` is a redirect.
fn health_answering(status: StatusCode) -> axum::Router {
    axum::Router::new().fallback(move || async move { (status, [(LOCATION, "/elsewhere")]) })
}

/// A worker client follows no redirect, so a health route that answers with
/// one has given no health answer: the probe fails on it, as on any answer
/// but a 2xx, and passes on a 2xx.
#[tokio::test]
async fn a_redirect_answer_of_the_health_route_is_not_reachable() {
    let client = worker_client_builder().build().expect("a worker client");
    let redirecting = serve(health_answering(StatusCode::TEMPORARY_REDIRECT)).await;
    let healthy = serve(health_answering(StatusCode::OK)).await;

    let err = try_http_reachable(&redirecting, 5, &client)
        .await
        .expect_err("a redirect is no health answer");
    assert!(err.contains("307"), "{err}");
    try_http_reachable(&healthy, 5, &client)
        .await
        .expect("a 2xx is a health answer");
}

#[test]
fn grpc_reachable_url_accepts_grpc_grpcs_and_bare_urls() {
    assert_eq!(
        grpc_reachable_url("grpc://localhost:30001").unwrap(),
        "grpc://localhost:30001"
    );
    assert_eq!(
        grpc_reachable_url("grpcs://localhost:30001/").unwrap(),
        "grpcs://localhost:30001"
    );
    assert_eq!(
        grpc_reachable_url("localhost:30001").unwrap(),
        "grpc://localhost:30001"
    );
}

/// A scheme refusal names the address masked: a secret in the URL's
/// userinfo reaches no failure message through it (the detection step's
/// auto-detect arm runs both probes and appends their refusals to its
/// failure message).
#[test]
fn a_scheme_refusal_names_the_address_masked() {
    for refusal in [
        grpc_reachable_url("http://user:secret@worker:3000").unwrap_err(),
        grpc_reachable_url("https://user:secret@worker:3000/").unwrap_err(),
        http_health_url("grpc://user:secret@worker:3000").unwrap_err(),
        http_health_url("grpcs://user:secret@worker:3000/").unwrap_err(),
    ] {
        assert!(!refusal.contains("secret"), "{refusal}");
        assert!(refusal.contains("://***@worker:3000"), "{refusal}");
    }
    let unknown = grpc_reachable_url("ftp://user:secret@worker:3000").unwrap_err();
    assert!(!unknown.contains("secret"), "{unknown}");
    assert!(unknown.contains("'ftp'"), "{unknown}");
}

/// A scheme is read at the start of an address alone. An address with
/// none may hold a `://` further in, in a path or a query: both probes
/// dial it as they dial any address with no scheme. Read as a scheme,
/// what stood before that `://` was refused by name, a userinfo in it,
/// in the detection step's failure message, which a log line carries.
/// A word of scheme characters is a scheme, known or not, and one the
/// probes do not know is still refused by name.
#[test]
fn a_scheme_is_read_at_the_start_of_a_probed_address_alone() {
    for url in [
        "user:secret@10.0.0.11:8000/a://b",
        "10.0.0.11:8000/a://b",
        "10.0.0.11:8000/proxy/http://backend:9000",
    ] {
        assert_eq!(
            http_health_url(url).as_deref(),
            Ok(format!("http://{url}/health").as_str()),
            "{url}"
        );
        assert_eq!(
            grpc_reachable_url(url).as_deref(),
            Ok(format!("grpc://{url}").as_str()),
            "{url}"
        );
    }

    let url = "decode.internal:8000/v1?next=http://x";
    assert_eq!(
        http_health_url(url).as_deref(),
        Ok("http://decode.internal:8000/v1/health?next=http://x")
    );
    assert_eq!(
        grpc_reachable_url(url).as_deref(),
        Ok("grpc://decode.internal:8000/v1?next=http://x")
    );

    let unknown = http_health_url("X-tls+v1.2://user:secret@worker:3000").unwrap_err();
    assert!(!unknown.contains("secret"), "{unknown}");
    assert!(unknown.contains("'x-tls+v1.2'"), "{unknown}");
}

#[test]
fn grpc_reachable_url_rejects_http_schemes() {
    assert!(grpc_reachable_url("http://localhost:30000").is_err());
    assert!(grpc_reachable_url("https://localhost:30000").is_err());
}

#[tokio::test]
async fn runtime_fanout_returns_on_first_success_and_cancels_stalled_checks() {
    let stalled_started = Arc::new(AtomicBool::new(false));
    let stalled_cancelled = Arc::new(AtomicBool::new(false));
    let checks = FuturesUnordered::new();

    for (index, succeeds) in [false, true].into_iter().enumerate() {
        let stalled_started = Arc::clone(&stalled_started);
        let stalled_cancelled = Arc::clone(&stalled_cancelled);
        checks.push(async move {
            let result = if succeeds {
                tokio::task::yield_now().await;
                Ok(())
            } else {
                stalled_started.store(true, Ordering::SeqCst);
                let _drop_flag = DropFlag(stalled_cancelled);
                pending::<Result<(), String>>().await
            };
            (index, result)
        });
    }

    let result = tokio::time::timeout(
        Duration::from_secs(1),
        first_success_or_all_errors(checks, &GRPC_RUNTIMES[..2]),
    )
    .await;

    assert!(matches!(result, Ok(Ok(()))));
    assert!(stalled_started.load(Ordering::SeqCst));
    assert!(stalled_cancelled.load(Ordering::SeqCst));
}

#[test]
fn the_not_healthy_error_carries_the_engines_reason_when_it_gives_one() {
    assert_eq!(
        not_healthy_error("Engine is starting"),
        "gRPC health check reports the engine not healthy: Engine is starting"
    );
    assert_eq!(
        not_healthy_error("  "),
        "gRPC health check reports the engine not healthy"
    );
}

/// An endpoint whose dial fails is asked no health call. The reach ends at
/// the dial with its reason, so an unreachable worker costs one dial and no
/// connect a runtime.
#[tokio::test]
async fn a_dial_that_fails_asks_no_connect() {
    let connector = ScriptedConnector::default().refusing_the_dial("nothing listens there");

    let err = try_grpc_reachable(&connector, "grpc://worker-a:9000", 1)
        .await
        .expect_err("the dial fails");

    assert_eq!(err, "gRPC connection failed: nothing listens there");
    assert_eq!(connector.connects(), 0);
}

/// An engine that answers its health call but reports itself not healthy
/// (its model still loading, say) is not reachable yet. The single check
/// fails with the engine's reason, the fan-out names the runtime before that
/// reason, and both pass once the engine reports healthy.
#[tokio::test]
async fn an_engine_that_reports_not_healthy_is_not_reachable_yet() {
    let (runtime, another) = (GRPC_RUNTIMES[4], GRPC_RUNTIMES[0]);
    let engine = Arc::new(ScriptedAnswers::answering_health(Ok(HealthAnswer {
        healthy: false,
        message: "not serving".to_string(),
    })));
    let connector = ScriptedConnector::default().with_engine(runtime, Arc::clone(&engine));
    let url = "grpc://worker-a:9000";

    let answer = grpc_health_answer(&connector, url, 5, runtime)
        .await
        .expect("the runtime answers its health call whether or not the engine is healthy");
    assert!(!answer.healthy);
    assert_eq!(answer.message, "not serving");
    grpc_health_answer(&connector, url, 5, another)
        .await
        .expect_err("another runtime's service does not answer there");
    let err = require_healthy(&answer)
        .expect_err("an engine reporting not healthy must not pass the probe");
    assert_eq!(
        err,
        "gRPC health check reports the engine not healthy: not serving"
    );
    let err = try_grpc_reachable(&connector, url, 5)
        .await
        .expect_err("the fan-out must not count a not-healthy answer as reachable");
    assert!(
        err.contains(&format!(
            "{runtime}=gRPC health check reports the engine not healthy: not serving"
        )),
        "the fan-out error does not carry the engine's reason: {err}"
    );

    engine.set_health(Ok(HealthAnswer {
        healthy: true,
        message: String::new(),
    }));
    let answer = grpc_health_answer(&connector, url, 5, runtime)
        .await
        .expect("the engine answers");
    require_healthy(&answer).expect("a healthy engine passes the probe");
    try_grpc_reachable(&connector, url, 5)
        .await
        .expect("a healthy engine is reachable");
}

#[tokio::test(start_paused = true)]
async fn a_superseded_grpc_probe_stops_registration_even_when_the_call_fails() {
    use std::{
        collections::{HashMap, HashSet},
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
        time::Duration,
    };

    use async_trait::async_trait;
    use wfaas::{StepExecutor, StepId, WorkflowError};

    use crate::{
        common_proto::KvEventBatch,
        connection::{
            backend_tls::{PoolBackendTlsRegistry, PoolTlsPolicyGuard},
            engine::{AdminAnswer, EngineConnection, ZmqLink},
            http_client::STALE_POOL_TLS_POLICY,
        },
        inference_pool::InferencePoolKey,
        worker::{ProfileOptions, WorkerLoadResponse},
        workflow::{
            metadata::fetch_grpc_metadata_guarded, DetectConnectionModeStep,
            WorkerRegistrationWorkflowData, DETECT_CONNECTION_MODE_STEP,
        },
    };

    type Registration = WorkerRegistrationWorkflowData<ProbingHost>;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Revoke {
        Connect,
        ConnectFailure,
        Health,
        HealthSuccess,
        HealthTimeout,
        ModelInfo,
        ServerInfo,
        Never,
    }

    #[derive(Clone, Debug)]
    struct Probe {
        registry: Arc<PoolBackendTlsRegistry>,
        remaining: Arc<AtomicUsize>,
        health_calls: Arc<AtomicUsize>,
        revoke: Revoke,
    }

    #[async_trait]
    impl EngineConnection for Probe {
        fn carries_admin_calls(&self) -> bool {
            false
        }

        fn is_alive(&self) -> bool {
            true
        }

        async fn health_answer(&self) -> Result<HealthAnswer, tonic::Status> {
            self.health_calls.fetch_add(1, Ordering::SeqCst);
            if matches!(
                self.revoke,
                Revoke::Health | Revoke::HealthSuccess | Revoke::HealthTimeout
            ) {
                self.registry.replace(HashMap::new());
            }
            match self.revoke {
                Revoke::HealthTimeout => pending().await,
                Revoke::HealthSuccess => Ok(HealthAnswer {
                    healthy: true,
                    message: String::new(),
                }),
                _ => Err(tonic::Status::unavailable(STALE_POOL_TLS_POLICY)),
            }
        }

        async fn get_loads(&self) -> Result<WorkerLoadResponse, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn flush_cache(&self, _: f32) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn start_profile(&self, _: &ProfileOptions) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn stop_profile(&self) -> Result<AdminAnswer, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn model_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            if self.revoke == Revoke::ModelInfo {
                self.registry.replace(HashMap::new());
                return Err(tonic::Status::unavailable(STALE_POOL_TLS_POLICY));
            }
            Ok(HashMap::new())
        }

        async fn server_labels(&self) -> Result<HashMap<String, String>, tonic::Status> {
            self.registry.replace(HashMap::new());
            Err(tonic::Status::unavailable(STALE_POOL_TLS_POLICY))
        }

        async fn subscribe_kv_events(
            &self,
            _: u64,
        ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }

        async fn subscribe_load_records(
            &self,
        ) -> Result<tonic::Streaming<KvEventBatch>, tonic::Status> {
            Err(tonic::Status::unimplemented("unused"))
        }
    }

    #[async_trait]
    impl EngineConnector for Probe {
        async fn connect_grpc(
            &self,
            _: &str,
            _: RuntimeType,
        ) -> Result<Arc<dyn EngineConnection>, String> {
            // Only the last runtime can report that the policy changed.
            if self.remaining.fetch_sub(1, Ordering::SeqCst) > 1 {
                return Err("another runtime".to_owned());
            }
            if matches!(self.revoke, Revoke::Connect | Revoke::ConnectFailure) {
                self.registry.replace(HashMap::new());
            }
            if self.revoke == Revoke::ConnectFailure {
                return Err("connect failed".to_owned());
            }
            Ok(Arc::new(self.clone()))
        }

        async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
            Err("a gRPC connector".to_string())
        }

        async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
            Ok(())
        }
    }

    let url = "grpc://10.0.0.9:50051";
    let pool = InferencePoolKey::new("ml", "grpc-pool").expect("a pool");
    let setup = |revoke, attempts| {
        let registry = Arc::new(PoolBackendTlsRegistry::new());
        registry.replace_snapshot(HashMap::new(), HashSet::from([pool.clone()]));
        let guard = PoolTlsPolicyGuard::plaintext(Arc::clone(&registry), pool.clone());
        let dial = EngineDial::for_key(Some("worker-key")).with_policy_guard(Some(guard));
        let probe = Probe {
            registry,
            remaining: Arc::new(AtomicUsize::new(attempts)),
            health_calls: Arc::new(AtomicUsize::new(0)),
            revoke,
        };
        (probe, dial)
    };
    for (revoke, calls, retry) in [
        (Revoke::Connect, 0, false),
        (Revoke::ConnectFailure, 0, false),
        (Revoke::Health, 1, false),
        (Revoke::HealthSuccess, 1, false),
        (Revoke::HealthTimeout, 1, false),
        (Revoke::Never, 1, true),
    ] {
        for fan_out in [false, true] {
            let (probe, dial) = setup(revoke, if fan_out { GRPC_RUNTIMES.len() } else { 1 });
            let message = if fan_out {
                try_grpc_reachable_with(&probe, url, 5, &dial).await
            } else {
                grpc_health_answer_guarded(&probe, url, 5, GRPC_RUNTIMES[0], &dial)
                    .await
                    .map(|_| ())
            }
            .expect_err("the probe fails");
            assert_eq!(
                probe.health_calls.load(Ordering::SeqCst),
                calls,
                "{revoke:?}"
            );
            assert_eq!(message.contains(POOL_TLS_SUPERSEDED), !retry, "{message}");
            let error = WorkflowError::StepFailed {
                step_id: StepId::new(DETECT_CONNECTION_MODE_STEP),
                message,
            };
            assert_eq!(
                <DetectConnectionModeStep as StepExecutor<Registration>>::is_retryable(
                    &DetectConnectionModeStep,
                    &error,
                ),
                retry,
                "{error}"
            );
        }
    }
    for revoke in [Revoke::ModelInfo, Revoke::ServerInfo] {
        for strict in [false, true] {
            let (probe, dial) = setup(revoke, 1);
            let error = fetch_grpc_metadata_guarded(&probe, url, "vllm", strict, &dial)
                .await
                .expect_err("supersession ends even a best-effort read");
            assert!(error.contains(POOL_TLS_SUPERSEDED), "{revoke:?} {error}");
        }
    }
}

/// The keyed gRPC reach check makes each runtime's health connection with
/// the worker's API key; the plain one, and the key-free transport dial,
/// bring none.
#[tokio::test]
async fn the_keyed_grpc_reach_check_connects_with_the_key() {
    let connector = CountingConnector::default();
    let dial = EngineDial::default().with_api_key("made-up-key");
    let _ = try_grpc_reachable_with(&connector, "grpc://10.0.0.9:50051", 5, &dial).await;
    let keys = connector.keys();
    assert_eq!(keys.len(), GRPC_RUNTIMES.len());
    assert!(keys.iter().all(|key| key.as_deref() == Some("made-up-key")));

    let connector = CountingConnector::default();
    let _ = try_grpc_reachable(&connector, "grpc://10.0.0.9:50051", 5).await;
    assert!(connector.keys().iter().all(Option::is_none));
}

#[tokio::test]
async fn a_keyed_reach_checks_the_original_address_and_key_before_the_transport_dial() {
    let connector = ScriptedConnector::default().refusing_the_dial("transport dial");
    for (url, key, reason) in [
        ("grpc://engine:9000", Some("secret"), "transport dial"),
        ("engine:9000", None, "transport dial"),
        ("engine:9000", Some("secret"), "explicit grpc://"),
        ("grpcs://engine:9000", Some("secret"), "authenticated TLS"),
        ("grpc://engine:9000", Some("secret "), "gRPC header"),
    ] {
        let dial = EngineDial::for_key(key);
        let error = try_grpc_reachable_with(&connector, url, 5, &dial)
            .await
            .expect_err("no successful dial");
        assert!(error.contains(reason), "{url} {error}");
        assert!(!error.contains("secret"));
    }
}
