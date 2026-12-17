//! Use [`Controller::bind_dialing`] to supply a client for workers with a custom protocol.
//! It replaces the stock gRPC engine clients for health, load, labels and cache events.
//! The controller otherwise works as usual.
//!
//! `client.rs` shows the connector a host supplies. It sends one word over TCP and reads
//! one line back. The mock in `worker.rs` serves no inference requests.
//! The example waits for the controller to read the worker's load after a health probe.
//!
//! ```text
//! cargo run -p smg-grand-central --features controller --example own_client
//! ```
//!
//! For the stock command line, pass the same connector to `service::controller::run_dialing`.
//! Discovery selected by the flags then registers workers through that connector.
//!
//! [`Controller::bind_dialing`]: smg_grand_central::service::controller::Controller::bind_dialing

#![expect(
    clippy::print_stdout,
    reason = "an example says on its output what it did"
)]

mod client;
mod worker;

use std::{
    error::Error,
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
    time::Duration,
};

use client::Lines;
use smg_grand_central::{
    engine::{Role, WireModes},
    service::controller::{Config, Controller, Listener, Scope},
    stages::StageRegistry,
    store::{HealthPolicy, Registrant, WorkerFacts},
};
use tokio::{
    sync::oneshot,
    time::{sleep, timeout},
};
use worker::Told;

/// How long the run waits for the controller to read the worker's load.
const PATIENCE: Duration = Duration::from_secs(30);

/// A one-second load poll interval keeps the example short.
fn config() -> Config {
    let loopback = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let listener = |name: &str, scope| Listener::of(name.to_owned(), loopback, vec![scope], None);
    let listeners = vec![
        listener("gateway", Scope::Gateway),
        listener("control", Scope::Control),
        listener("replication", Scope::Replication),
    ];
    let mut config = Config::of("own-client".to_owned(), listeners, loopback);
    config.load_poll_interval = Duration::from_secs(1);
    config
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    // The worker reports three running requests and five waiting.
    let told = Told::of("made-up-model", 3, 5);
    let (address, _worker) = worker::serve(Arc::clone(&told)).await?;

    let catalog = StageRegistry::builtin();
    let controller = Controller::bind_dialing(config(), catalog, Arc::new(Lines)).await?;
    let (store, workers, loads) = (controller.store(), controller.workers(), controller.loads());

    // Registration supplies no health verdict here, so the controller probes the worker first.
    let key = format!("grpc://{address}");
    let stated = WorkerFacts {
        key: key.clone(),
        engine: key.clone(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::GRPC,
        models: vec![told.model.to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            check_interval_ms: 250,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    let written = workers.upsert(&store, stated, Registrant::Control);
    written.ok_or("the store took no row")?;

    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let read = async {
        let load = timeout(PATIENCE, async {
            loop {
                let report = loads.borrow().report(&key).and_then(|(report, _)| {
                    let rank = report.loads.first()?;
                    Some((rank.num_running_reqs, rank.num_waiting_reqs))
                });
                if let Some(load) = report {
                    break load;
                }
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await;
        let _ = stop.send(());
        load
    };
    let (served, load) = tokio::join!(serve, read);
    served?;
    let (running, waiting) = load.map_err(|_| "the controller read no load of the worker")?;

    let row = workers
        .read_row_under(&key)
        .ok_or("the worker's row left")?;
    println!("the worker's row: {:?}", row.status);
    println!(
        "its load, read through the program's own client: {running} running, {waiting} waiting"
    );
    println!(
        "what the worker was asked: its health {}, its load {}",
        told.asked("health"),
        told.asked("load")
    );
    println!(
        "lines of another protocol that reached it: {}",
        told.asked_no_word()
    );
    Ok(())
}
