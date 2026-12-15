//! A watch can follow fleet changes even after its link ends.

use std::{
    cmp::Ordering,
    sync::Arc,
    time::{Duration, Instant},
};

use smg_grand_central::{
    engine::WorkerId,
    service::{
        client::{self, Client},
        proto::{gateway_frame, Hello},
        watcher::{WatchStream, WatchStreamEnd, Watcher},
    },
    store::{MemoryStore, WorkerFacts, WorkerStatus},
    worker_host::{Members, Objects},
};
use smg_worker::{registry::WorkerRegistry, worker::WorkerStatus as ObjectStatus};
use tokio::{
    net::{TcpListener, TcpStream},
    sync::Notify,
    task::JoinSet,
};

use crate::{
    ask,
    fleet::{Harness, ROOM},
    linked_fleet, linked_pick, CASE, FLEET,
};

/// The holder applies statuses from the watch without following the store's log.
fn watcher_of(store: Arc<MemoryStore>) -> Watcher<Members> {
    let objects = Objects::new(Arc::new(WorkerRegistry::new()));
    Watcher::new(store, Arc::new(objects))
}

/// Objects supply facts and revisions. The store supplies status. The checkpoint omits
/// store-only rows, but every object must have a matching store row.
fn watched(watcher: &Watcher<Members>) -> Vec<(WorkerId, WorkerFacts, WorkerStatus, u64)> {
    let mut rows = watcher.objects().checkpoint(watcher.store()).rows;
    rows.sort_by_key(|row| row.id.0);
    let objects = watcher.objects();
    assert_eq!(objects.len(), rows.len(), "one told row a worker object");
    rows.into_iter()
        .map(|row| (row.id, row.facts, row.status, row.revision))
        .collect()
}

fn status_of(watcher: &Watcher<Members>, id: WorkerId) -> Option<ObjectStatus> {
    let objects = watcher.objects();
    let object = objects.registry().get(&objects.object(id)?)?;
    Some(object.status())
}

fn row_status(status: ObjectStatus) -> WorkerStatus {
    match status {
        ObjectStatus::Pending => WorkerStatus::Pending,
        ObjectStatus::Ready => WorkerStatus::Ready,
        ObjectStatus::NotReady => WorkerStatus::NotReady,
        ObjectStatus::Failed => WorkerStatus::Failed,
        ObjectStatus::Draining => WorkerStatus::Draining,
    }
}

/// Statuses may vary, but none of these cases drains an engine.
#[track_caller]
fn holds_rows(watcher: &Watcher<Members>, rows: &[WorkerId]) {
    let told = watched(watcher);
    let mut rows = rows.to_vec();
    rows.sort_by_key(|id| id.0);
    let held: Vec<WorkerId> = told.iter().map(|(id, ..)| *id).collect();
    assert_eq!(held, rows, "the watcher holds the fleet's rows");
    for (id, _, status, _) in told {
        let stated = status_of(watcher, id).map(row_status);
        assert_eq!(stated, Some(status), "each object states the status told");
        assert_ne!(status, WorkerStatus::Draining, "no engine drains");
    }
}

/// The timeout applies per event.
async fn follows(
    following: &mut WatchStream<'_, Members>,
    mut stands: impl FnMut(&Watcher<Members>) -> bool,
) -> Result<(), String> {
    while !stands(following.watcher()) {
        let taken = tokio::time::timeout(ROOM, following.next())
            .await
            .map_err(|_| "the watch told nothing inside its room".to_owned())?
            .map_err(|ended| format!("the stream is followed no further: {ended:?}"))?;
        if !taken {
            return Err("the watch ended with no status".to_owned());
        }
    }
    Ok(())
}

/// Both watchers need a position. A stream may skip the other's position if it has no
/// event there, so either stream may have to catch up.
async fn abreast(
    one: &mut WatchStream<'_, Members>,
    other: &mut WatchStream<'_, Members>,
) -> Result<(), String> {
    let place = |watcher: &Watcher<Members>| watcher.at().map(|at| (at.term, at.seq));
    loop {
        let (here, there) = (place(one.watcher()), place(other.watcher()));
        if here.is_none() || there.is_none() {
            return Err("a watcher holds no place".to_owned());
        }
        match here.cmp(&there) {
            Ordering::Equal => return Ok(()),
            Ordering::Less => follows(one, |held| place(held) >= there).await?,
            Ordering::Greater => follows(other, |held| place(held) >= here).await?,
        }
    }
}

/// At the same position, a resumed watch and a fresh snapshot plus its tail must agree.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_watcher_holds_the_fleets_rows_as_the_controller_tells_them() {
    use smg_grand_central::{
        store::{GatewayId, LeaseRecord, LeaseState, PickRecord},
        tracking::{Lease, LeaseId},
    };

    let case = async {
        let mut harness = Harness::start().await.expect("the harness starts");
        let engines = harness
            .register(&FLEET[..3])
            .await
            .expect("the fleet registers");
        let ids: Vec<WorkerId> = engines
            .iter()
            .map(|engine| harness.worker(*engine).expect("the engine's row"))
            .collect();
        let unready = |watcher: &Watcher<Members>, id: WorkerId| {
            status_of(watcher, id).is_some_and(|status| status != ObjectStatus::Ready)
        };

        // The snapshot records each row's status at the cut. Probes start at registration,
        // so one timeout may already have moved a ready row to NotReady.
        let mut watcher = watcher_of(Arc::new(MemoryStore::new()));
        let opened = watcher.open(harness.client()).await;
        let mut stream = opened.expect("the watch opens");
        let told = follows(&mut stream, |held| held.at().is_some()).await;
        told.expect("a snapshot is told");
        holds_rows(stream.watcher(), &ids);

        // One successful probe readies a pending or not-ready row here. All three must
        // be ready together, whether in the snapshot or after tail updates.
        let ready = |watcher: &Watcher<Members>| {
            ids.iter()
                .all(|id| status_of(watcher, *id) == Some(ObjectStatus::Ready))
        };
        let told = follows(&mut stream, ready).await;
        told.expect("the fleet is told ready");

        let late = harness.register(&FLEET[3..4]).await;
        let late = late.expect("one more engine registers")[0];
        let late = harness.worker(late).expect("the late engine's row");
        let ready =
            |watcher: &Watcher<Members>| status_of(watcher, late) == Some(ObjectStatus::Ready);
        let told = follows(&mut stream, ready).await;
        told.expect("the late engine is told ready");

        harness.kill(engines[0]).await.expect("an engine dies");
        let told = follows(&mut stream, |held| unready(held, ids[0])).await;
        told.expect("the first engine is told not ready");

        // Resuming from the last position should yield only the tail here.
        drop(stream);
        let opened = watcher.open(harness.client()).await;
        let mut stream = opened.expect("the watch opens again");
        harness
            .kill(engines[1])
            .await
            .expect("a second engine dies");
        let told = follows(&mut stream, |held| unready(held, ids[1])).await;
        told.expect("the second engine is told not ready");
        assert_eq!(
            stream.watcher().snapshots(),
            1,
            "no snapshot behind a place"
        );

        // Taking a snapshot must preserve the lease already in the second watcher's store.
        let store = Arc::new(MemoryStore::new());
        let leases: &MemoryStore = &store;
        let gateway = GatewayId(1);
        let now = Instant::now();
        leases
            .issue(LeaseRecord {
                lease: {
                    let mut lease = Lease::default();
                    lease.id = LeaseId(1);
                    lease
                },
                gateway,
                request: 1,
                target: late,
                picked: PickRecord::default(),
                decode: None,
                untold: false,
                term: 0,
                issued_at: now,
                dispatch_deadline: now + ROOM,
                state: LeaseState::ISSUED,
            })
            .expect("filed");
        assert_eq!(leases.live(gateway), 1);
        let mut fresh = watcher_of(Arc::clone(&store));
        let opened = fresh.open(harness.client()).await;
        let mut snapshot = opened.expect("a second watch opens");
        let told = follows(&mut snapshot, |held| held.at().is_some()).await;
        told.expect("a snapshot is told");
        assert_eq!(leases.live(gateway), 1);
        harness.kill(engines[2]).await.expect("a third engine dies");
        let told = follows(&mut stream, |held| unready(held, ids[2])).await;
        told.expect("the third engine is told not ready on the tail");
        let told = follows(&mut snapshot, |held| unready(held, ids[2])).await;
        told.expect("the third engine is told not ready behind the snapshot");
        // A probe may time out before the kill, so the first non-ready status on each
        // stream can leave the watchers at different positions.
        let told = abreast(&mut stream, &mut snapshot).await;
        told.expect("both come to one place");
        let (first, second) = (stream.watcher(), snapshot.watcher());
        assert_eq!(watched(first), watched(second));
        assert_eq!(watched(first).len(), 4, "four engines of one rank");
        assert_eq!((first.snapshots(), second.snapshots()), (1, 1));

        drop((stream, snapshot));
        harness.stop().await.expect("a clean stop");
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_link_answers_beside_its_watch_and_the_watch_outlives_it() {
    const GATEWAY: &str = "fleet-link-watch";
    let case = async {
        let (mut harness, link) = Box::pin(linked_fleet(GATEWAY, 1))
            .await
            .expect("a ready fleet");
        let first = harness.worker(0).expect("the first worker's row");
        let mut watcher = watcher_of(Arc::new(MemoryStore::new()));
        let mut stream = watcher
            .open_on(&link)
            .await
            .expect("the link opens a watch");
        follows(&mut stream, |held| held.at().is_some())
            .await
            .expect("the watch takes a snapshot");
        holds_rows(stream.watcher(), &[first]);
        // The fleet was ready before opening the watch. A missed probe can make this
        // row NotReady, but it cannot return to Pending.
        let pending = status_of(stream.watcher(), first) == Some(ObjectStatus::Pending);
        assert!(!pending, "a row that was ready reads pending again");
        follows(&mut stream, |held| {
            status_of(held, first) == Some(ObjectStatus::Ready)
        })
        .await
        .expect("the watch holds the first worker ready");

        let tail = follows(&mut stream, |held| watched(held).len() == 2);
        let ask_and_register = async {
            linked_pick(&link, ask(b"watching"))
                .await
                .expect("the link answers while the watch waits");
            harness
                .register(&FLEET[1..2])
                .await
                .expect("a worker joins the fleet");
        };
        let (told, ()) = tokio::join!(biased; tail, ask_and_register);
        told.expect("the watch takes the new row on its tail");
        drop(stream);

        let mut stream = watcher
            .open_on(&link)
            .await
            .expect("the link resumes the watch");
        link.queue_frame(gateway_frame::Frame::Hello(Hello::default()));
        tokio::time::timeout(ROOM, link.closed())
            .await
            .expect("the second hello ends the link");
        drop(link);

        harness.kill(0).await.expect("the first worker dies");
        follows(&mut stream, |held| {
            status_of(held, first).is_some_and(|status| status != ObjectStatus::Ready)
        })
        .await
        .expect("the watch takes the status after the link ends");
        assert_eq!(stream.watcher().snapshots(), 1);
        drop(stream);
        harness.stop().await.expect("a clean stop");
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}

/// The relay keeps both sockets open. An unanswered keepalive ping ends the channel's streams.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_watch_ends_when_its_controller_goes_silent() {
    let case = async {
        let harness = Harness::start().await.expect("the harness starts");
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("a port");
        let relay = listener.local_addr().expect("the relay's address");
        let controller = harness.gateway();
        let silent = Arc::new(Notify::new());
        let word = Arc::clone(&silent);
        let mut relayed = JoinSet::new();
        relayed.spawn(async move {
            let (mut near, _) = listener.accept().await.expect("the client dials");
            let far = TcpStream::connect(controller).await;
            let mut far = far.expect("the controller listens");
            tokio::select! {
                _ = tokio::io::copy_bidirectional(&mut near, &mut far) => {}
                () = word.notified() => std::future::pending::<()>().await,
            }
        });

        let address = format!("http://{relay}");
        let connected = Client::connect(&address, "silent-gateway").await;
        let mut client = connected.expect("the client connects through the relay");
        let mut watcher = watcher_of(Arc::new(MemoryStore::new()));
        let opened = watcher.open(&mut client).await;
        let mut stream = opened.expect("the watch opens");
        let first = tokio::time::timeout(ROOM, stream.next()).await;
        assert!(matches!(first, Ok(Ok(true))), "the snapshot: {first:?}");

        silent.notify_one();
        // The client pings after KEEPALIVE since the last frame read and waits ANSWER_WAIT.
        let bound = client::KEEPALIVE + client::ANSWER_WAIT + Duration::from_secs(5);
        let ended = tokio::time::timeout(bound, stream.next())
            .await
            .expect("a silent controller ends the stream inside its bound");
        assert!(matches!(ended, Err(WatchStreamEnd::Client(_))), "{ended:?}");

        relayed.abort_all();
        harness.stop().await.expect("a clean stop");
    };
    tokio::time::timeout(CASE, Box::pin(case))
        .await
        .expect("the case ends inside its outer bound");
}
