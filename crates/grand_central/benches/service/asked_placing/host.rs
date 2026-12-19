//! Loopback setup outside the measured functions. Keep the placing benches in separate
//! binaries. Adding callers of either half can change code generation and instruction counts.

use std::{
    net::{Ipv4Addr, SocketAddr},
    panic::{self, AssertUnwindSafe},
    sync::{mpsc, Arc},
    thread,
    time::Duration,
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{InProcess, PublishedList, Role, WorkerId},
    service::{
        client::Link,
        controller::{Config, Controller, Listener, Scope, State},
    },
    store::{MemoryStore, Registrant, WorkerFacts},
    worker_host::{Members, Objects},
};
use smg_worker::{
    identity::basic::Worker, registry::WorkerRegistry, runtime::PoolRoutingSummary,
    worker::WorkerStatus,
};
use tokio::{runtime, sync::oneshot};
use tonic::transport::Endpoint;

pub(super) const MODEL: &str = "model-a";
const PRESET: &str = "round_robin";

fn loopback() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn spec() -> AppliedSpec {
    let mut document = PolicySpec::preset(PRESET).expect("a preset of this build");
    document.generation = 1;
    AppliedSpec::validate(&document).expect("the document validates")
}

/// When the controller holds worker rows, insert the same workers in the same order
/// in both stores so picks and completions name the same workers.
fn row(objects: &Objects<Members>, store: &MemoryStore, at: usize, role: Role) -> WorkerId {
    let key = format!("http://worker-{at}.fleet:8000");
    let stated = WorkerFacts {
        key: key.clone(),
        engine: key,
        incarnation: 1,
        role,
        models: vec![MODEL.to_owned()],
        dp_size: 1,
        ..WorkerFacts::default()
    };
    let written = objects.upsert(store, stated, Registrant::Control);
    written.expect("the store takes the write").id()
}

/// Signal readiness on connect. Try to build HTTP clients before the first decision
/// so their construction won't compete with the session's first frames.
fn fill(objects: &Objects<Members>, store: &MemoryStore, roles: &[Role]) -> Vec<WorkerId> {
    let ready = |(at, role): (usize, &Role)| {
        let id = row(objects, store, at, *role);
        let revision = objects.read_row(id).expect("the row").revision;
        objects.connect_row(store, id, revision);
        id
    };
    let rows = roles.iter().enumerate().map(ready).collect();
    for member in objects.registry().get_all() {
        // A worker's accessor panics where no client builds at all.
        let built = panic::catch_unwind(AssertUnwindSafe(|| {
            member.http_client();
        }));
        if built.is_err() {
            break;
        }
    }
    rows
}

/// A controller served on a thread and a runtime of its own.
pub(super) struct Served {
    /// Its gateway listener's address.
    pub(super) addr: SocketAddr,
    /// The ids of the rows it holds for its workers, in their order.
    pub(super) rows: Vec<WorkerId>,
    stop: oneshot::Sender<()>,
    thread: thread::JoinHandle<()>,
}

impl Served {
    /// Stops the controller, which ends every session on it.
    pub(super) fn stop(self) {
        drop(self.stop);
        self.thread
            .join()
            .expect("the controller's thread ends cleanly");
    }
}

/// Like `serve_fleet`, wait for leadership. With zero workers, reported ends name unknown rows.
pub(super) fn serve(workers: usize) -> Served {
    serve_fleet(spec(), vec![Role::Single; workers])
}

/// Returns once the controller leads, with row IDs in `roles` order.
pub(super) fn serve_fleet(document: AppliedSpec, roles: Vec<Role>) -> Served {
    let (ready, bound) = mpsc::channel();
    let serving = move || {
        let built = runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build();
        built
            .expect("the controller's runtime")
            .block_on(async move {
                let listener = |name: &str, scope| {
                    Listener::of(name.to_owned(), loopback(), vec![scope], None)
                };
                let listeners = vec![
                    listener("gateway", Scope::Gateway),
                    listener("control", Scope::Control),
                    listener("replication", Scope::Replication),
                ];
                let mut config = Config::of("bench-controller".to_owned(), listeners, loopback());
                config.shutdown_settle = Duration::from_millis(10);
                config.load_poll_interval = Duration::from_secs(3_600);
                let mut controller = Controller::bind(config).await.expect("the listeners bind");
                let told = controller.identity_as_told("gateway");
                told.expect("a listener of the configuration");
                let store = controller.store();
                store.apply(document).expect("above the unbound start");
                let rows = fill(&controller.workers(), &store, &roles);
                let addresses = controller.addresses();
                let addr = addresses.of(Scope::Gateway);
                let addr = addr.expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (stop, stopped) = oneshot::channel::<()>();
                let serving = controller.serve(async {
                    let _ = stopped.await;
                });
                let leads = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    ready.send((addr, rows, stop)).expect("the bench waits");
                };
                let (served, ()) = tokio::join!(serving, leads);
                served.expect("a clean stop");
            });
    };
    let thread = thread::Builder::new().name("controller".to_owned());
    let thread = thread.spawn(serving).expect("the controller's thread");
    let (addr, rows, stop) = bound.recv().expect("the controller serves");
    Served {
        addr,
        rows,
        stop,
        thread,
    }
}

/// Returns a standing session and the runtime that drives its link.
pub(super) fn dialed(addr: SocketAddr) -> (runtime::Runtime, Link) {
    let dials = runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build();
    let dials = dials.expect("the link's runtime");
    let endpoint = Endpoint::from_shared(format!("http://{addr}")).expect("an address");
    let link = dials.block_on(Link::connect(endpoint, "bench-gateway"));
    let link = link.expect("a session stands");
    assert!(link.stands(), "a session stands");
    (dials, link)
}

pub(super) struct Host {
    pub(super) engine: &'static InProcess,
    pub(super) link: Link,
    pub(super) objects: Objects<Members>,
    pub(super) list: PublishedList,
}

impl Host {
    /// Returns row IDs in published list order, as in [`Self::of`].
    pub(super) fn over(workers: usize, link: Link) -> (Self, Vec<WorkerId>) {
        Self::of(spec(), &vec![Role::Single; workers], link)
    }

    /// The published list and row IDs follow `roles` order.
    pub(super) fn of(document: AppliedSpec, roles: &[Role], link: Link) -> (Self, Vec<WorkerId>) {
        let store = MemoryStore::new();
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        let written = |(at, role): (usize, &Role)| row(&objects, &store, at, *role);
        let rows: Vec<WorkerId> = roles.iter().enumerate().map(written).collect();
        let object = |row: &WorkerId| {
            let id = objects.object(*row).expect("the row's object");
            let worker = objects.registry().get(&id).expect("it stands");
            worker.set_status(WorkerStatus::Ready);
            worker
        };
        let workers: Arc<[Arc<dyn Worker>]> = rows.iter().map(object).collect();
        // Published with its routing summary, as a gateway publishes its lists.
        let summary = PoolRoutingSummary::from_workers(&workers);
        let host = Self {
            engine: Box::leak(Box::new(InProcess::new(document))),
            link,
            list: PublishedList::with_summary(workers, summary),
            objects,
        };
        (host, rows)
    }
}
