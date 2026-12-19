//! The cell a keeper hands its host ([`LinkKeeper::under_controller`]):
//! what the host's requests ask the controller through, emptied where the
//! keeper stops and where it is dropped.

use std::{
    net::{Ipv4Addr, SocketAddr},
    pin::pin,
    sync::{mpsc::channel, Arc},
    time::Duration,
};

use tokio::{net::TcpSocket, sync::mpsc::unbounded_channel, time};

use super::{
    owner, quiet,
    reads_pushes::{answers, engine_under, spec_file, taken},
    settings, until, Leading, LinkKeeper, Serving, WorkerFollowerSettings, WAIT,
};
use crate::{
    document::operator::test_support::{LEAST_LOAD, RANDOM},
    engine::InProcess,
    service::worker_follower::UnderControllerCell,
    stages::StageRegistry,
    store::MemoryStore,
    worker_host::{Members, Objects},
};

/// A keeper under `settings` over a store and a holder of its own, the cell
/// it hands for that holder, and the holder.
fn asked_through(
    settings: WorkerFollowerSettings,
) -> (
    LinkKeeper,
    UnderControllerCell<Members>,
    Arc<Objects<Members>>,
) {
    let store = Arc::new(MemoryStore::new());
    let (objects, call, _) = owner(&store);
    let mut keeper = LinkKeeper::start(settings, store, Arc::clone(&objects), call);
    let cell = keeper.under_controller(Arc::clone(&objects));
    (keeper, cell, objects)
}

/// The seconds `engine`'s page tells that its host has had no session with a
/// controller.
fn without_controller(engine: &InProcess) -> Option<f64> {
    let mut page = String::new();
    engine.render_series(&mut page);
    let row = page
        .lines()
        .find_map(|line| line.strip_prefix("smg_policy_without_controller_seconds "));
    row.map(|seconds| seconds.parse().expect("a gauge's seconds"))
}

/// An address nobody listens at, and the socket that keeps it.
fn nobody() -> (SocketAddr, TcpSocket) {
    let socket = TcpSocket::new_v4().unwrap();
    socket
        .bind(SocketAddr::from((Ipv4Addr::LOCALHOST, 0)))
        .unwrap();
    (socket.local_addr().unwrap(), socket)
}

/// A keeper's stop empties its cell ahead of the reader and the task:
/// while the stop still waits for a push in the reader's hand, an ask
/// finds no cell. A request that took its own ahead of the stop keeps the
/// keeper's link. So the session stands behind the stop and carries the
/// answer to that push, and it ends where that request lets go.
///
/// The engine's page follows that session, not the keeper's task: behind
/// the stop it still reads 0 seconds with no controller, and it counts
/// from where the request lets go.
#[tokio::test]
async fn a_stop_empties_the_cell_first_and_a_request_that_took_its_own_keeps_the_session() {
    let file = spec_file(RANDOM);
    let mut controller = Serving::running(Some(file.path())).await;
    let engine = engine_under(LEAST_LOAD);
    let dial = settings(controller.address).with_engine(engine);
    let (mut keeper, cell, objects) = asked_through(dial);
    let (entered, mut enters) = unbounded_channel();
    let (release, released) = channel::<()>();
    keeper.read_pushes(
        engine,
        StageRegistry::builtin(),
        Vec::new(),
        move |_, spec| {
            // The function says that it runs, and waits for the case's word.
            let _ = entered.send(());
            let _ = released.recv();
            engine.apply(spec)
        },
    );
    time::timeout(WAIT, enters.recv())
        .await
        .expect("the push reaches the host's function")
        .expect("the reader holds the function");

    // A request takes what it asks through ahead of the stop.
    let own = cell.get().expect("the cell holds what a request asks");
    assert!(Arc::ptr_eq(&own.objects, &objects), "the host's holder");
    assert!(own.link.stands(), "the keeper's link, on its session");
    assert_eq!(without_controller(engine), Some(0.0), "a session stands");

    let mut stopping = pin!(keeper.stop());
    let waits = time::timeout(Duration::from_millis(200), &mut stopping).await;
    assert!(waits.is_err(), "the stop waits for the push in hand");
    assert!(
        cell.get().is_none(),
        "the cell is emptied ahead of the reader's end"
    );
    release.send(()).expect("the function waits for the word");
    time::timeout(WAIT, stopping)
        .await
        .expect("the stop returns behind the push");

    // The request's own clone of the link holds the session: the answer
    // to the push rides it, and the controller lists the gateway.
    answers(&mut controller, "the answer to the push in hand", |acks| {
        acks == [taken()]
    })
    .await;
    assert!(own.link.stands(), "the session stands behind the stop");
    let alone = without_controller(engine);
    assert_eq!(alone, Some(0.0), "the page reads the session, not the task");
    drop(own);
    answers(&mut controller, "the session's end", <[_]>::is_empty).await;
    let counts = || without_controller(engine).is_some_and(|alone| alone > 0.0);
    until("the seconds from the session's end", counts).await;
    controller.stop().await;
}

/// A stopped keeper's session, held by a request, ends behind the welcome
/// of a second keeper on the same engine: the page still reads 0 seconds.
#[tokio::test]
async fn a_stopped_keepers_late_session_end_does_not_mark_its_replacement_away() {
    let engine = engine_under(LEAST_LOAD);
    let mut older = Leading::start(|_| quiet()).await;
    let (replaced, cell, _) = asked_through(settings(older.address).with_engine(engine));
    let served = older.session().await;
    until("the older session", || replaced.link().stands()).await;
    let own = cell.get().expect("the cell holds what a request asks");
    replaced.stop().await;

    let newer = Leading::start(|_| quiet()).await;
    let (keeper, _, _) = asked_through(settings(newer.address).with_engine(engine));
    until("the newer session", || keeper.link().stands()).await;
    assert!(own.link.stands(), "the request holds the older session");
    assert_eq!(without_controller(engine), Some(0.0), "a session stands");

    drop(own);
    time::timeout(WAIT, served.closed())
        .await
        .expect("the older session ends at its controller");
    let alone = without_controller(engine);
    assert_eq!(alone, Some(0.0), "the page reads the newer session");

    keeper.stop().await;
    let counts = || without_controller(engine).is_some_and(|alone| alone > 0.0);
    until("the seconds from the newer session's end", counts).await;
}

/// A cell does not outlive its keeper: a keeper dropped unstopped empties
/// its cell with no wait, and a clone of the cell reads the same.
#[tokio::test]
async fn a_keeper_dropped_unstopped_empties_its_cell() {
    let (address, _kept) = nobody();
    let (keeper, cell, objects) = asked_through(settings(address));
    let clone = cell.clone();
    let own = clone.get().expect("a clone reads the same cell");
    assert!(Arc::ptr_eq(&own.objects, &objects));
    drop(keeper);
    assert!(cell.get().is_none() && clone.get().is_none());
}

/// Each call hands a cell of its own, with the holder it was called with,
/// and the keeper's stop empties both.
#[tokio::test]
async fn a_second_call_hands_a_cell_of_its_own_and_the_stop_empties_both() {
    let (address, _kept) = nobody();
    let (mut keeper, first, objects) = asked_through(settings(address));
    let (others, _, _) = owner(&Arc::new(MemoryStore::new()));
    let second = keeper.under_controller(Arc::clone(&others));
    let (one, two) = (first.get().unwrap(), second.get().unwrap());
    assert!(!Arc::ptr_eq(&one, &two), "a cell of its own");
    assert!(Arc::ptr_eq(&one.objects, &objects));
    assert!(Arc::ptr_eq(&two.objects, &others));
    drop((one, two));
    time::timeout(WAIT, keeper.stop())
        .await
        .expect("the stop returns");
    assert!(first.get().is_none() && second.get().is_none());
}

/// The keeper and its cell stay values a host shares across its threads:
/// what empties a cell is held as a function that crosses them.
#[test]
fn a_keeper_and_its_cell_are_shared_across_threads() {
    fn shared<T: Send + Sync>() {}
    shared::<LinkKeeper>();
    shared::<UnderControllerCell<Members>>();
}
