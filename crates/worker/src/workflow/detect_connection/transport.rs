//! Per-transport worker registration operations behind `RegistrationTransport`.

use std::collections::HashMap;

use async_trait::async_trait;
use tracing::{debug, warn};
use wfaas::{StepId, WorkflowContext, WorkflowError, WorkflowResult};

use super::{
    super::{
        data::{DpInfo, WorkerRegistrationWorkflowData},
        detect_runtime::{detect_grpc_runtime_with, detect_http_runtime},
        discover_dp::{discover_grpc_dp, discover_http_dp, zmq_dp_info},
        host::{require_host, WorkflowHost},
        metadata::{discover_engine_labels_guarded, fetch_grpc_metadata_guarded},
        registration::{DETECT_RUNTIME_STEP, DISCOVER_METADATA_STEP},
        runtimes::DEFAULT_RUNTIME,
    },
    probe_http, reach_grpc, record_grpc, record_http, KeyTo,
};
use crate::{
    connection::transport::ByTransport,
    identity::{
        basic::{ConnectionMode, RuntimeType},
        endpoint::Endpoint,
    },
    worker::EngineDial,
};

type Data<H> = WorkerRegistrationWorkflowData<H>;
type Ctx<H> = WorkflowContext<Data<H>>;
pub(super) type MetadataFetch = Result<(HashMap<String, String>, Option<String>), String>;
type RuntimeRes = WorkflowResult<Option<RuntimeType>>;
type MetadataRes = WorkflowResult<Option<MetadataFetch>>;
type DpRes = WorkflowResult<Option<DpInfo>>;

fn detect_err(kind: &str, url: &str, err: String) -> WorkflowError {
    let shown = Endpoint::redacted_str(url);
    WorkflowError::StepFailed {
        step_id: StepId::new(DETECT_RUNTIME_STEP),
        message: format!("{kind} backend detection failed for {shown}: {err}"),
    }
}

#[async_trait]
pub(crate) trait RegistrationTransport<H: WorkflowHost>: Send + Sync {
    async fn probe_explicit(&self, host: &H, ctx: &mut Ctx<H>, timeout: u64) -> Result<(), String>;
    async fn detect_runtime(&self, host: &H, data: &Data<H>, timeout: u64) -> RuntimeRes;
    async fn discover_metadata(&self, data: &Data<H>) -> MetadataRes;
    async fn discover_dp(&self, host: &H, data: &Data<H>, rank_aware: bool) -> DpRes;
}

struct HttpRegistration;
struct GrpcRegistration;
struct ZmqRegistration;

#[async_trait]
impl<H: WorkflowHost> RegistrationTransport<H> for HttpRegistration {
    async fn probe_explicit(&self, host: &H, ctx: &mut Ctx<H>, timeout: u64) -> Result<(), String> {
        let probe = probe_http(host, &ctx.data, timeout, KeyTo::Any).await?;
        record_http(ctx, probe);
        Ok(())
    }

    async fn detect_runtime(&self, _host: &H, data: &Data<H>, timeout: u64) -> RuntimeRes {
        let cfg = &data.config;
        let (client, base, guard) = data.http_target_with_guard(DETECT_RUNTIME_STEP)?;
        let (url, key) = (base.as_deref().unwrap_or(&cfg.url), cfg.api_key.as_deref());
        detect_http_runtime(url, timeout, &client, key, guard.as_ref())
            .await
            .map(Some)
            .map_err(|e| detect_err("HTTP", &cfg.url, e))
    }

    async fn discover_metadata(&self, data: &Data<H>) -> MetadataRes {
        let cfg = &data.config;
        let rt = data.detected_runtime_type.as_deref().unwrap_or_else(|| {
            let shown = Endpoint::redacted_str(&cfg.url);
            warn!("No detected_runtime_type for {shown}, defaulting to {DEFAULT_RUNTIME}");
            DEFAULT_RUNTIME.as_str()
        });
        let (client, base, guard) = data.http_target_with_guard(DISCOVER_METADATA_STEP)?;
        let (url, key) = (base.as_deref().unwrap_or(&cfg.url), cfg.api_key.as_deref());
        let conn = require_host(data.host.as_ref())?.engine_connector();
        let res = discover_engine_labels_guarded(
            &client,
            conn.as_ref(),
            url,
            ConnectionMode::Http,
            rt,
            key,
            false,
            guard.as_ref(),
        )
        .await;
        Ok(Some(res))
    }

    async fn discover_dp(&self, host: &H, data: &Data<H>, rank_aware: bool) -> DpRes {
        discover_http_dp(host, data, rank_aware).await
    }
}

#[async_trait]
impl<H: WorkflowHost> RegistrationTransport<H> for GrpcRegistration {
    async fn probe_explicit(&self, host: &H, ctx: &mut Ctx<H>, timeout: u64) -> Result<(), String> {
        let key = ctx.data.config.api_key.as_deref();
        let guard = reach_grpc(host, &ctx.data.config, timeout, key).await?;
        record_grpc(ctx, guard);
        Ok(())
    }

    async fn detect_runtime(&self, host: &H, data: &Data<H>, timeout: u64) -> RuntimeRes {
        let config = &data.config;
        let guard = data.check_pool_tls_guard(DETECT_RUNTIME_STEP)?;
        let conn = host.engine_connector();
        let dial = EngineDial::for_key(config.api_key.as_deref()).with_policy_guard(guard);
        detect_grpc_runtime_with(conn.as_ref(), &config.url, timeout, &dial)
            .await
            .map(Some)
            .map_err(|e| detect_err("gRPC", &config.url, e))
    }

    async fn discover_metadata(&self, data: &Data<H>) -> MetadataRes {
        let cfg = &data.config;
        let guard = data.check_pool_tls_guard(DISCOVER_METADATA_STEP)?;
        let fallback = cfg.runtime_type.to_string();
        let rt = data.detected_runtime_type.as_deref().unwrap_or(&fallback);
        let conn = require_host(data.host.as_ref())?.engine_connector();
        let dial = EngineDial::for_key(cfg.api_key.as_deref()).with_policy_guard(guard);
        let res = fetch_grpc_metadata_guarded(conn.as_ref(), &cfg.url, rt, false, &dial)
            .await
            .map(|(labels, detected)| (labels, Some(detected)));
        Ok(Some(res))
    }

    async fn discover_dp(&self, host: &H, data: &Data<H>, rank_aware: bool) -> DpRes {
        if rank_aware {
            discover_grpc_dp(host, data).await
        } else {
            Ok(None)
        }
    }
}

#[async_trait]
impl<H: WorkflowHost> RegistrationTransport<H> for ZmqRegistration {
    // The host binds the ZMQ sockets and the engine dials in, so there is no endpoint to probe;
    // an explicit ipc:// URL is taken as reachable.
    async fn probe_explicit(&self, _: &H, _: &mut Ctx<H>, _: u64) -> Result<(), String> {
        Ok(())
    }

    // The ZMQ handshake is shared across the runtimes, so the runtime cannot be probed here; its
    // host settles it.
    async fn detect_runtime(&self, _: &H, data: &Data<H>, _: u64) -> RuntimeRes {
        let shown = Endpoint::redacted_str(&data.config.url);
        debug!("No runtime is told apart over ZMQ for {shown}");
        Ok(None)
    }

    async fn discover_metadata(&self, _: &Data<H>) -> MetadataRes {
        Ok(None)
    }

    async fn discover_dp(&self, _: &H, data: &Data<H>, rank_aware: bool) -> DpRes {
        Ok(rank_aware.then(|| zmq_dp_info(&data.config, &data.discovered_labels)))
    }
}

pub(crate) fn registration_transport<H: WorkflowHost>(
    mode: ConnectionMode,
) -> &'static dyn RegistrationTransport<H> {
    let table: ByTransport<&'static dyn RegistrationTransport<H>> = ByTransport {
        http: &HttpRegistration,
        grpc: &GrpcRegistration,
        zmq: &ZmqRegistration,
    };
    *table.pick(mode)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use wfaas::{StepExecutor, WorkflowInstanceId};

    use super::*;
    use crate::{
        connection::engine::HealthAnswer,
        jobs::{WorkerJobAsker, WorkerRegistrationMode},
        test_support::{ScriptedAnswers, ScriptedConnector},
        worker::WorkerSpec,
        workflow::{
            data::WorkerKind, detect_runtime::DetectRuntimeStep, discover_dp::DiscoverDpInfoStep,
            discover_metadata::DiscoverMetadataStep, host::testing::ProbingHost,
        },
    };

    #[tokio::test]
    async fn registration_transport_dispatches_zmq_without_host_or_probe() {
        let host = ProbingHost::new(false, ScriptedConnector::default());
        let mut data = WorkerRegistrationWorkflowData::new(
            WorkerSpec::new("ipc:///tmp/engine.sock"),
            WorkerRegistrationMode::Upsert,
            Arc::clone(&host),
            WorkerJobAsker::Api,
        );
        data.host = None;
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);
        let transport = registration_transport::<ProbingHost>(ConnectionMode::Zmq);

        assert!(transport
            .probe_explicit(host.as_ref(), &mut ctx, 1)
            .await
            .is_ok());
        assert_eq!(
            transport
                .detect_runtime(host.as_ref(), &ctx.data, 1)
                .await
                .expect("zmq detect_runtime"),
            None
        );
        assert!(transport
            .discover_metadata(&ctx.data)
            .await
            .expect("zmq discover_metadata")
            .is_none());
        assert!(transport
            .discover_dp(host.as_ref(), &ctx.data, false)
            .await
            .expect("zmq discover_dp non-rank-aware")
            .is_none());
        assert_eq!(
            transport
                .discover_dp(host.as_ref(), &ctx.data, true)
                .await
                .expect("zmq discover_dp rank-aware")
                .expect("zmq dp info")
                .dp_size,
            1
        );
    }

    #[tokio::test]
    async fn keyed_grpc_registration_steps_forward_api_key_on_every_dial() {
        let loads = serde_json::from_value(serde_json::json!({
            "loads": [
                {"dp_rank": 0, "num_running_reqs": 1},
                {"dp_rank": 1, "num_running_reqs": 1}
            ]
        }))
        .expect("loads");
        let engine = Arc::new(ScriptedAnswers::answering_loads(loads));
        engine.set_health(Ok(HealthAnswer {
            healthy: true,
            message: String::new(),
        }));
        let connector = ScriptedConnector::default().with_engine(RuntimeType::Vllm, engine);
        let host = ProbingHost::new(false, connector);
        let mut spec = WorkerSpec::new("grpc://worker-a:9000");
        spec.api_key = Some("secret".to_owned());
        spec.dp_size = Some(2);
        let mut data = WorkerRegistrationWorkflowData::new(
            spec,
            WorkerRegistrationMode::Upsert,
            Arc::clone(&host),
            WorkerJobAsker::Api,
        );
        data.worker_kind = Some(WorkerKind::Local);
        data.connection_mode = Some(ConnectionMode::Grpc);
        let mut ctx = WorkflowContext::new(WorkflowInstanceId::new(), data);

        DetectRuntimeStep.execute(&mut ctx).await.expect("detect");
        assert_eq!(ctx.data.detected_runtime_type.as_deref(), Some("vllm"));
        let after_detect = host.grpc_dials().len();
        assert!(after_detect > 0);

        DiscoverMetadataStep
            .execute(&mut ctx)
            .await
            .expect("metadata");
        let after_metadata = host.grpc_dials().len();
        assert!(after_metadata > after_detect);

        DiscoverDpInfoStep.execute(&mut ctx).await.expect("dp");
        let dials = host.grpc_dials();
        assert!(dials.len() > after_metadata);
        assert_eq!(ctx.data.dp_info.as_ref().map(|info| info.dp_size), Some(2));
        assert!(dials
            .iter()
            .all(|(url, key)| url == "grpc://worker-a:9000" && key.as_deref() == Some("secret")));
    }
}
