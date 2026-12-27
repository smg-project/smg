//! The controller's listeners end to end on ephemeral loopback ports.

#[path = "../examples/own_client/client.rs"]
mod client;
#[expect(
    dead_code,
    reason = "this binary serves one mock engine and waits by its own bounds; the process's CPU time is another binary's measurement"
)]
#[path = "common/engines.rs"]
mod engines;
#[path = "common/net.rs"]
mod net;
#[expect(
    dead_code,
    clippy::expect_used,
    reason = "this binary uses lease_dir alone; the replica helpers are the failover cases'"
)]
#[path = "common/replicas.rs"]
mod replicas;
#[path = "common/shutdown.rs"]
mod shutdown;
#[path = "../examples/own_client/worker.rs"]
mod worker;

use std::{net::SocketAddr, time::Duration};

use net::loopback;
use smg_grand_central::{
    engine::WorkerId,
    service::controller::{Config, Listener, Scope},
    store::{MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};
use tonic::{metadata::AsciiMetadataValue, transport::Channel, Request};
use tonic_health::pb::{
    health_check_response::ServingStatus, health_client::HealthClient, HealthCheckRequest,
};

#[path = "controller_cases/decisions.rs"]
mod decisions;
#[path = "controller_cases/listeners.rs"]
mod listeners;
#[path = "controller_cases/loads.rs"]
mod loads;
#[path = "controller_cases/measurement.rs"]
mod measurement;
#[path = "controller_cases/outcomes.rs"]
mod outcomes;
#[path = "controller_cases/own_client.rs"]
mod own_client;
#[path = "controller_cases/readiness.rs"]
mod readiness;
#[path = "controller_cases/sessions.rs"]
mod sessions;

fn listener(name: &str, scopes: &[Scope]) -> Listener {
    Listener::of(name.to_owned(), loopback(), scopes.to_vec(), None)
}

fn config() -> Config {
    let mut config = Config::of(
        "test-controller".to_owned(),
        vec![
            listener("gateway", &[Scope::Gateway]),
            listener("control", &[Scope::Control]),
            listener("replication", &[Scope::Replication]),
        ],
        loopback(),
    );
    config.shutdown_settle = Duration::from_millis(100);
    config.shutdown_grace = Duration::from_secs(5);
    config.decide_shards = 2;
    config
}

async fn health(addr: SocketAddr, service: &str) -> Result<ServingStatus, String> {
    let channel = Channel::from_shared(format!("http://{addr}"))
        .map_err(|error| error.to_string())?
        .connect()
        .await
        .map_err(|error| error.to_string())?;
    check(&mut HealthClient::new(channel), service).await
}

async fn check(client: &mut HealthClient<Channel>, service: &str) -> Result<ServingStatus, String> {
    client
        .check(HealthCheckRequest {
            service: service.to_owned(),
        })
        .await
        .map(|response| response.into_inner().status())
        .map_err(|status| format!("{:?}", status.code()))
}

fn stating<T>(name: Option<&'static str>, message: T) -> Request<T> {
    use smg_grand_central::service::controller::PRINCIPAL_ENTRY;

    let mut request = Request::new(message);
    if let Some(name) = name {
        request
            .metadata_mut()
            .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static(name));
    }
    request
}

/// `None` where `store` took no write.
fn ready(holder: &Objects<Members>, store: &MemoryStore, stated: WorkerFacts) -> Option<WorkerId> {
    let id = holder.upsert(store, stated, Registrant::Control)?.id();
    let revision = holder.read_row(id)?.revision;
    holder.connect_row(store, id, revision);
    Some(id)
}
