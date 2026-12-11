//! A controller that dials its workers with a client of the program's own.
//!
//! The stock controller dials a worker with the engine clients, by each
//! runtime's own gRPC protocol. A program built on this crate may hand its
//! controller another client, for workers that speak another protocol
//! ([`Controller::bind_dialing`]). The controller then makes each of its
//! reads of a worker through that client: its health, its load, its
//! labels and its cache events. It keeps everything else as the stock one
//! does.
//!
//! - `client.rs` is such a client, of a made-up protocol: one word asked
//!   and one line answered, over TCP. It is the part a program writes.
//! - `worker.rs` is a worker that speaks the protocol and serves nothing.
//! - This file runs the two once. It binds a controller with the client,
//!   states the worker's row as a registration call does, and serves until
//!   the controller has probed the worker and read its load.
//!
//! ```text
//! cargo run -p smg-grand-central --features controller --example own_client
//! ```
//!
//! A program that takes the stock command line hands the same connector to
//! `service::controller::run_dialing`. The discovery that its flags select
//! then registers each worker it finds through the client too.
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

/// A controller on loopback ports of the system's choice. It polls a
/// worker's load every second, so the run ends soon.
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
    // A worker of the made-up protocol: three requests running, five
    // waiting.
    let told = Told::of("made-up-model", 3, 5);
    let (address, _worker) = worker::serve(Arc::clone(&told)).await?;

    // The controller, bound with the program's own connector.
    let catalog = StageRegistry::builtin();
    let controller = Controller::bind_dialing(config(), catalog, Arc::new(Lines)).await?;
    let (store, workers, loads) = (controller.store(), controller.workers(), controller.loads());

    // The worker's row, as a registration call states one. No verdict
    // stands behind the write, so the controller probes the worker first.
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

    // Served until the controller has read the worker's load.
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
