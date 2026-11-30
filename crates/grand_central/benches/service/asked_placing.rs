//! The asked placing where the host's own engine decides, as a gateway
//! under a controller pays it. Not a criterion target: one run is one
//! process, and a cell is read by its instructions.
//!
//! A host under a controller places a request by one call in two halves
//! (`InProcess::place_asked`, then `Asked::place`). This bench runs the
//! road on which the host's own engine decides: each request states no
//! wait, so nothing of it is asked, over a link to a controller the bench
//! serves on loopback. A host of the gateway's shape then keeps the
//! placement's side where an event is owed (`Placement::owes_events`) and
//! says its dispatch. Behind the request's answer it reports the outcome
//! through a handle on the side's end and lets both go. Where nothing is
//! owed it takes the worker and lets the placement go.
//!
//! - `policy_asked_placing/self_placed/<workers>`: one thread of
//!   requests over that many workers, each with a row its holder knows.
//!   Every request is placed, then every request is ended. The line names
//!   the session, the requests and how many of them owed an event.
//!
//! ```text
//! asked_placing --requests <n> --workers <n> --session <word> --bench
//! ```
//!
//! `--session` says what stands on the link: `stands`, a session at every
//! placement and at every end (the default); `ended`, a session at every
//! placement and none at any end, so each end a placement tells is dropped
//! at the link's door; `none`, no session at any placement, so no
//! placement is made to tell.
//!
//! The cell is read under Callgrind with the collection held to the two
//! functions of a request (`--toggle-collect='*asked_placing::placed*'`
//! and `'*asked_placing::ended*'`), over two run lengths: the difference
//! of the two counts over the difference of the requests is what one more
//! request executes on its own thread, before its answer and behind it.
//! The controller's threads and the link's writer stand outside it. A run
//! stays under half the link's frame queue, 32,768 requests, so that every
//! end the placements tell is taken.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    reason = "a bench binary: it stops on a broken setup and prints its result"
)]

use std::{
    env,
    future::Future,
    net::{Ipv4Addr, SocketAddr},
    pin::pin,
    sync::{mpsc, Arc},
    task::{Context, Poll, Waker},
    thread,
    time::Duration,
};

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{InProcess, PlaceRequest, PublishedList, WorkerLists},
    service::{
        client::Link,
        controller::{Config, Controller, Listener, Scope, State},
    },
    store::{MemoryStore, Registrant, WorkerFacts},
    tracking::{Outcome, PlacementSide, TransportClass},
    worker_host::{Members, Objects},
};
use smg_worker::{identity::basic::Worker, registry::WorkerRegistry, worker::WorkerStatus};
use tokio::{runtime, sync::oneshot};
use tonic::transport::Endpoint;

const MODEL: &str = "model-a";
const PRESET: &str = "round_robin";

fn loopback() -> SocketAddr {
    SocketAddr::from((Ipv4Addr::LOCALHOST, 0))
}

fn spec() -> AppliedSpec {
    let mut document = PolicySpec::preset(PRESET).expect("a preset of this build");
    document.generation = 1;
    AppliedSpec::validate(&document).expect("the document validates")
}

/// Serves a controller on a thread and a runtime of its own, and answers
/// its gateway listener's address once it leads, with the stop its serve
/// waits for.
fn serve() -> (SocketAddr, oneshot::Sender<()>, thread::JoinHandle<()>) {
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
                store.apply(spec()).expect("above the unbound start");
                let addresses = controller.addresses();
                let addr = addresses.of(Scope::Gateway);
                let addr = addr.expect("the gateway scope is mounted");
                let mut readiness = controller.readiness();
                let (stop, stopped) = oneshot::channel::<()>();
                let serving = controller.serve(async {
                    // The bench's drop of its end is the stop.
                    let _ = stopped.await;
                });
                let leads = async {
                    assert_eq!(readiness.wait_for(State::Leader).await, Some(State::Leader));
                    ready.send((addr, stop)).expect("the bench waits");
                };
                let (served, ()) = tokio::join!(serving, leads);
                served.expect("a clean stop");
            });
    };
    let thread = thread::Builder::new().name("controller".to_owned());
    let thread = thread.spawn(serving).expect("the controller's thread");
    let (addr, stop) = bound.recv().expect("the controller serves");
    (addr, stop, thread)
}

/// A host under a controller: its engine, its link, the holder of its
/// worker objects with a row for each, and its list of them.
struct Host {
    engine: &'static InProcess,
    link: Link,
    objects: Objects<Members>,
    list: PublishedList,
}

impl Host {
    fn over(workers: usize, link: Link) -> Self {
        let store = MemoryStore::new();
        let objects: Objects<Members> = Objects::new(Arc::new(WorkerRegistry::new()));
        let object = |at: usize| {
            let key = format!("http://worker-{at}.fleet:8000");
            let stated = WorkerFacts {
                key: key.clone(),
                engine: key,
                incarnation: 1,
                models: vec![MODEL.to_owned()],
                dp_size: 1,
                ..WorkerFacts::default()
            };
            let written = objects.upsert(&store, stated, Registrant::Control);
            let row = written.expect("the store takes the write").id();
            let id = objects.object(row).expect("the row's object");
            let worker = objects.registry().get(&id).expect("it stands");
            worker.set_status(WorkerStatus::Ready);
            worker
        };
        let workers: Arc<[Arc<dyn Worker>]> = (0..workers).map(object).collect();
        Self {
            engine: Box::leak(Box::new(InProcess::new(spec()))),
            link,
            list: PublishedList::new(workers),
            objects,
        }
    }
}

/// What `future` answers at its first poll: a request that states no wait
/// asks nothing, and its first half answers at once.
fn at_once<T>(future: impl Future<Output = T>) -> T {
    let mut context = Context::from_waker(Waker::noop());
    match pin!(future).poll(&mut context) {
        Poll::Ready(answer) => answer,
        Poll::Pending => panic!("a request that states no wait asks nothing"),
    }
}

/// One request before its answer, as a host of the gateway's shape places
/// it: the side it keeps, with its dispatch said, where an event is owed.
#[inline(never)]
fn placed(host: &Host) -> Option<Box<PlacementSide>> {
    let request = PlaceRequest::of(MODEL, WorkerLists::Single(host.list.lent()));
    let asked = host
        .engine
        .place_asked(&host.link, &host.objects, &request, Duration::ZERO);
    let placement = at_once(asked).place(&request);
    let placement = placement.expect("the host's own engine places the request");
    if !placement.owes_events() {
        return None;
    }
    let mut side = Box::new(placement.kept().sides().0);
    side.sent();
    Some(side)
}

/// One request behind its answer: its outcome reported through a handle on
/// the side's end, and the side and the handle let go.
#[inline(never)]
fn ended(side: Box<PlacementSide>) {
    let end = side.side_end();
    end.reported(Outcome::reported(200, TransportClass::Ok));
    drop(side);
}

fn main() {
    let (mut requests, mut workers) = (10_000_usize, 8_usize);
    let mut session = "stands".to_owned();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut number = || args.next().and_then(|value| value.parse::<usize>().ok());
        match arg.as_str() {
            "--requests" => requests = number().expect("a count of requests"),
            "--workers" => workers = number().expect("a count of workers"),
            "--session" => session = args.next().expect("stands, ended or none"),
            // What `cargo bench` hands every target.
            _ => {}
        }
    }
    assert!(requests < 32_768, "a run stays under half the frame queue");
    let known = ["stands", "ended", "none"].contains(&session.as_str());
    assert!(known, "no session word {session}");
    let (addr, stop, served) = serve();
    let dials = runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build();
    let dials = dials.expect("the link's runtime");
    let endpoint = Endpoint::from_shared(format!("http://{addr}")).expect("an address");
    let link = dials.block_on(Link::connect(endpoint, "bench-gateway"));
    let host = Host::over(workers, link.expect("a session stands"));
    assert!(host.link.stands(), "a session stands");
    // The controller's stop ends the link's session.
    let mut serving = Some((stop, served));
    let mut end_session = || {
        if let Some((stop, served)) = serving.take() {
            drop(stop);
            served.join().expect("the controller's thread ends cleanly");
            dials.block_on(host.link.closed());
            assert!(!host.link.stands(), "the session ended");
        }
    };
    if session == "none" {
        end_session();
    }
    let sides: Vec<_> = (0..requests).filter_map(|_| placed(&host)).collect();
    let owed = sides.len();
    if session == "ended" {
        end_session();
    }
    sides.into_iter().for_each(ended);
    println!(
        "policy_asked_placing/self_placed/{workers} session={session} requests={requests} owed={owed}"
    );
    end_session();
}
