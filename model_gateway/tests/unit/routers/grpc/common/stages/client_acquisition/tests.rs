use std::time::Duration;

use async_trait::async_trait;
use smg_worker::{
    connection::engine::{EngineConnection, EngineConnector, ZmqLink},
    identity::basic::{ConnectionMode, RuntimeType, WorkerType},
    test_support::{no_health_check, NoEngine, RefusedAddress},
};

use super::*;
use crate::routers::grpc::backend_client::{BackendConnector, BasicWorkerBuilder, Fronting};

/// A host whose own connection stands, so only the gateway's client behind it dials.
#[derive(Debug)]
struct Host;

#[async_trait]
impl EngineConnector for Host {
    async fn connect_grpc(
        &self,
        _: &str,
        _: RuntimeType,
    ) -> Result<Arc<dyn EngineConnection>, String> {
        Ok(Arc::new(NoEngine))
    }

    async fn connect_zmq(&self, _: ZmqLink) -> Result<Arc<dyn EngineConnection>, String> {
        Err("no ZMQ".to_owned())
    }

    async fn dial_grpc(&self, _: &str, _: Duration) -> Result<(), String> {
        Ok(())
    }
}

#[tokio::test]
async fn a_first_connect_that_fails_takes_its_regular_worker_out() {
    let nobody = RefusedAddress::reserve();
    let url = format!("grpc://{}", nobody.addr());
    let builder = || {
        BasicWorkerBuilder::new(&url)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .health_config(no_health_check())
            .engine_connector(Arc::new(BackendConnector))
    };
    let hosted = builder().engine_connector(Fronting::around(Arc::new(Host)));
    for (name, worker, out) in [
        ("refused", builder(), true),
        ("refused behind a host", hosted, true),
        ("prefill", builder().worker_type(WorkerType::Prefill), false),
        ("a key no header takes", builder().api_key("a\nb"), false),
        ("ZMQ", builder().connection_mode(ConnectionMode::Zmq), false),
    ] {
        let worker: Arc<dyn Worker> = Arc::new(worker.build());
        assert!(worker.is_available(), "{name}");
        assert!(
            get_backend_client_from_worker(&worker).await.is_err(),
            "{name}"
        );
        assert_eq!(worker.is_available(), !out, "{name}");
    }
}
