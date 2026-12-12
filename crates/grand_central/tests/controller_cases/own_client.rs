//! A controller that dials its workers with a host's own client
//! ([`Controller::bind_dialing`]). The client is the `own_client`
//! example's, taken in as it stands (`examples/own_client/client.rs`), and
//! the worker is that example's too. Both speak a made-up protocol: one
//! word asked and one line answered, over TCP. The controller probes such
//! a worker and reads its load through the client, and no line of another
//! protocol reaches the worker.
//!
//! [`Controller::bind_dialing`]: smg_grand_central::service::controller::Controller::bind_dialing

use std::{
    sync::{atomic::Ordering::Relaxed, Arc},
    time::{Duration, Instant},
};

use smg_grand_central::{
    engine::{Role, WireModes, WorkerId},
    service::controller::{Controller, Error},
    stages::StageRegistry,
    store::{HealthPolicy, MemoryStore, Registrant, WorkerFacts, WorkerStatus},
    worker_host::{Members, Objects},
};
use tokio::{sync::oneshot, time::sleep};

use crate::{
    client::Lines,
    config,
    worker::{self, Told},
};

/// What a case waits for a probe's verdict or a load read.
const PATIENCE: Duration = Duration::from_secs(30);

/// A controller bound with the made-up protocol's connector, which polls a
/// worker's load every second.
async fn dialing_with_lines() -> Result<Controller, Error> {
    let mut configuration = config();
    configuration.load_poll_interval = Duration::from_secs(1);
    Controller::bind_dialing(configuration, StageRegistry::builtin(), Arc::new(Lines)).await
}

/// The row of the worker at `key`, written with no verdict behind it, as a
/// registration call states one. The worker is probed every quarter
/// second. `None` where the store took no write.
fn pending(
    holder: &Objects<Members>,
    store: &MemoryStore,
    key: &str,
    model: &str,
) -> Option<WorkerId> {
    let stated = WorkerFacts {
        key: key.to_owned(),
        engine: key.to_owned(),
        incarnation: 1,
        role: Role::Single,
        wire_modes: WireModes::GRPC,
        models: vec![model.to_owned()],
        dp_size: 1,
        health: HealthPolicy {
            check_interval_ms: 250,
            ..HealthPolicy::default()
        },
        ..WorkerFacts::default()
    };
    Some(holder.upsert(store, stated, Registrant::Control)?.id())
}

/// What `read` answers, waited for at most [`PATIENCE`]: past it the case
/// fails on `what`.
async fn until<T>(what: &str, mut read: impl FnMut() -> Option<T>) -> T {
    let started = Instant::now();
    loop {
        if let Some(value) = read() {
            return value;
        }
        assert!(started.elapsed() < PATIENCE, "{what}");
        sleep(Duration::from_millis(25)).await;
    }
}

/// A worker's row with no verdict is probed through the host's client: the
/// worker answers `ok`, and its row is ready. The load monitor reads the
/// worker's load through the same client, and publishes the numbers the
/// worker said. The worker heard its health and its load asked, and no
/// line of another protocol.
#[tokio::test]
async fn a_controller_probes_a_worker_and_reads_its_load_through_a_hosts_client() {
    let told = Told::of("m", 3, 5);
    let served = worker::serve(Arc::clone(&told)).await;
    let (address, _worker) = served.expect("a worker of the made-up protocol");
    let key = format!("grpc://{address}");
    let bound = dialing_with_lines().await;
    let controller = bound.expect("the controller binds");
    let (store, holder, loads) = (controller.store(), controller.workers(), controller.loads());
    pending(&holder, &store, &key, told.model).expect("the store takes the write");
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let reads = async {
        until("the probe's verdict makes the row ready", || {
            let row = holder.read_row_under(&key)?;
            (row.status == WorkerStatus::Ready).then_some(())
        })
        .await;
        let load = until("the monitor publishes the worker's load", || {
            let reports = loads.borrow();
            let (report, _) = reports.report(&key)?;
            let rank = report.loads.first()?;
            Some((rank.num_running_reqs, rank.num_waiting_reqs))
        })
        .await;
        stop.send(()).expect("the serve is listening for the stop");
        load
    };
    let (served, load) = tokio::join!(serve, reads);
    served.expect("a clean stop");
    assert_eq!(load, (3, 5), "the load the worker said");
    let (health, loads) = (told.asked("health"), told.asked("load"));
    assert!(health >= 1 && loads >= 1, "asked: {health} and {loads}");
    assert_eq!(told.asked_no_word(), 0, "a line of another protocol");
}

/// A worker that says it cannot serve yet stays out: its row is not ready
/// while its probes fail, however often the client asks. Once the worker
/// answers `ok` its row is ready, and once it stops the row leaves again.
/// Each verdict is the client's answer, in the worker crate's own type.
#[tokio::test]
async fn a_worker_its_hosts_client_finds_unable_to_serve_is_not_ready_until_it_can() {
    let told = Told::of("m", 0, 0);
    told.healthy.store(false, Relaxed);
    let served = worker::serve(Arc::clone(&told)).await;
    let (address, _worker) = served.expect("a worker of the made-up protocol");
    let key = format!("grpc://{address}");
    let bound = dialing_with_lines().await;
    let controller = bound.expect("the controller binds");
    let (store, holder) = (controller.store(), controller.workers());
    pending(&holder, &store, &key, told.model).expect("the store takes the write");
    let status = || holder.read_row_under(&key).map(|row| row.status);
    let (stop, stopped) = oneshot::channel::<()>();
    let serve = controller.serve(async {
        let _ = stopped.await;
    });
    let verdicts = async {
        until("the worker is probed three times", || {
            (told.asked("health") >= 3).then_some(())
        })
        .await;
        let refused = status();
        told.healthy.store(true, Relaxed);
        until("a worker that can serve is ready", || {
            (status() == Some(WorkerStatus::Ready)).then_some(())
        })
        .await;
        told.healthy.store(false, Relaxed);
        let left = until("a worker that stopped leaves", || {
            status().filter(|now| *now != WorkerStatus::Ready)
        })
        .await;
        stop.send(()).expect("the serve is listening for the stop");
        (refused, left)
    };
    let (served, (refused, left)) = tokio::join!(serve, verdicts);
    served.expect("a clean stop");
    assert!(
        refused.is_some_and(|status| status != WorkerStatus::Ready),
        "three failed probes left the row {refused:?}"
    );
    assert_ne!(left, WorkerStatus::Ready);
    assert_eq!(told.asked_no_word(), 0, "a line of another protocol");
}
