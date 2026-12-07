//! `WatchWorkers` end to end (design 10.1): this package's binary as a
//! process, two replicas over one lease file. A watcher on the leader's
//! gateway listener learns the fleet an operator registers through the
//! control listener: a snapshot at one place of the log, then every event
//! after it in the log's order, each the event the door answered at the
//! place it answered it. It resumes after the last event it took, and where
//! no log holds that place under its term it is told to start again, never
//! skipped ahead. A leader that took its first lead over no row holds that
//! word, and the watch with it, until the list it leads is proven.
//!
//! No stub server: the client is the generated one and the server is the
//! binary. Both listeners are ones their operator named, and every call
//! states its caller's name.
#![expect(
    clippy::expect_used,
    reason = "the case's helpers run inside the test; a failure there is the test's failure"
)]

#[expect(
    dead_code,
    reason = "the failover helpers are the replicas case's and the election cells'"
)]
#[path = "../common/replicas.rs"]
mod replicas;

use std::{
    ffi::OsStr,
    net::SocketAddr,
    time::{Duration, Instant},
};

use replicas::{Lease, Record, Replica, ROOM};
use smg_grand_central::service::{
    elector::ElectionSettings,
    proto::{
        self, grand_central_client::GrandCentralClient, register_worker_request::Mode,
        worker_event::Event,
    },
};
use tonic::{metadata::AsciiMetadataValue, transport::Channel, Code, Request, Streaming};

/// One page of a snapshot is 128 rows: this fleet is two.
const FLEET: usize = 130;

/// Long against a loaded host: the leader of the case's start leads until
/// the case ends it. The renew deadline stays well under the kit's room for
/// an agreement, so a leader whose lead opens one deadline after its take
/// is seen in time.
fn settings() -> ElectionSettings {
    let mut settings = ElectionSettings::default();
    settings.duration = Duration::from_secs(60);
    settings.renew_period = Duration::from_millis(500);
    settings.renew_deadline = Duration::from_secs(10);
    settings
}

async fn client(addr: SocketAddr) -> GrandCentralClient<Channel> {
    let channel = Channel::from_shared(format!("http://{addr}"))
        .expect("a uri")
        .connect()
        .await
        .expect("the listener accepts");
    GrandCentralClient::new(channel)
}

/// `message` as a call that states its caller's name.
fn stated<T>(name: &'static str, message: T) -> Request<T> {
    let mut request = Request::new(message);
    request
        .metadata_mut()
        .insert("x-smg-principal", AsciiMetadataValue::from_static(name));
    request
}

/// A watch of `by` at the leader, opened once its store stands in its term.
async fn opened(
    gateway: &mut GrandCentralClient<Channel>,
    by: &'static str,
    request: proto::WatchWorkersRequest,
) -> Streaming<proto::WorkerEvent> {
    let started = Instant::now();
    loop {
        match gateway.watch_workers(stated(by, request.clone())).await {
            Ok(stream) => return stream.into_inner(),
            Err(status) => {
                assert_eq!(status.code(), Code::Unavailable, "{status:?}");
                assert!(
                    started.elapsed() < Duration::from_secs(10),
                    "the leader's store did not enter its term: {status:?}"
                );
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        }
    }
}

/// The stream's next event, which the case expects within ten seconds.
async fn next(stream: &mut Streaming<proto::WorkerEvent>) -> proto::WorkerEvent {
    told_within(stream, Duration::from_secs(10)).await
}

/// The stream's next event, which the case expects within `bound`.
async fn told_within(
    stream: &mut Streaming<proto::WorkerEvent>,
    bound: Duration,
) -> proto::WorkerEvent {
    tokio::time::timeout(bound, stream.message())
        .await
        .expect("an event within the bound")
        .expect("an event, not a status")
        .expect("the stream is open")
}

/// How long the case listens to a watch that it expects its leader to
/// hold.
const HELD: Duration = Duration::from_millis(500);

/// What a held watch waits at most for its leader's list to be proven:
/// five seconds with no row and no status written, the leader's look
/// behind them, and room for a loaded host.
const PROVEN: Duration = Duration::from_secs(30);

/// The stream tells nothing for [`HELD`]: its leader holds it, open and
/// silent.
async fn silent(stream: &mut Streaming<proto::WorkerEvent>) {
    let told = tokio::time::timeout(HELD, stream.message()).await;
    assert!(told.is_err(), "a held watch tells nothing: {told:?}");
}

/// A checked worker nobody dials: it stays pending.
fn spec(url: &str, model: &str) -> proto::WorkerSpec {
    let mut worker_spec = proto::WorkerSpec::default();
    url.clone_into(&mut worker_spec.url);
    worker_spec.wire = proto::WireMode::Grpc as i32;
    worker_spec.role = proto::Role::Single as i32;
    worker_spec.models = vec![model.to_owned()];
    worker_spec
}

fn add(spec: proto::WorkerSpec) -> Request<proto::RegisterWorkerRequest> {
    let mut request = proto::RegisterWorkerRequest::default();
    request.spec = Some(spec);
    request.mode = Mode::Add as i32;
    request.wait_ready = false;
    stated("operator-a", request)
}

/// The row of a registration's answer.
fn row_of(event: &proto::WorkerEvent) -> proto::WorkerRow {
    match event.event.clone() {
        Some(Event::Registered(row)) => Some(row),
        _ => None,
    }
    .expect("a registration's answer")
}

/// A watch that starts after `seq` under `term`.
fn after(seq: u64, term: u64) -> proto::WatchWorkersRequest {
    let mut watch_workers_request = proto::WatchWorkersRequest::default();
    watch_workers_request.resume_seq = seq;
    watch_workers_request.resume_term = term;
    watch_workers_request
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_watcher_learns_the_fleet_in_the_logs_order_and_resumes_by_its_place() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let lease = dir.path().join("lease");
    let mut replicas: Vec<Replica> = ["replica-a", "replica-b"]
        .iter()
        .map(|id| {
            let named = ["--identity-as-told", "control,gateway"].map(OsStr::new);
            Replica::start_with(id, Lease::File(&lease), settings(), 0, &named).expect("a start")
        })
        .collect();
    let mut record = Record::default();
    let (leader, term) = record.agreed(&mut replicas).await.expect("one leader");
    let follower = 1 - leader;
    let all = proto::WatchWorkersRequest::default;

    // These replicas' replication listeners take no name, so the follower
    // follows no leader's log and is synced with none: it refuses the watch
    // as a standby not yet synced, and names the leader.
    let mut at_follower = client(replicas[follower].gateway).await;
    let refused = at_follower
        .watch_workers(stated("gateway-a", all()))
        .await
        .expect_err("a follower serves no watch");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::Unavailable,
            "this replica does not lead and is not synced with a leader's log"
        )
    );
    let named = replicas::not_leader(&refused);
    assert_eq!(named.leader_address, replicas[leader].gateway.to_string());

    // The call is the gateway scope's, to a caller that states its name.
    let mut gateway = client(replicas[leader].gateway).await;
    let mut operator = client(replicas[leader].control).await;
    let unnamed = gateway
        .watch_workers(all())
        .await
        .expect_err("no principal stands on the call");
    assert_eq!(unnamed.code(), Code::Unauthenticated);
    let denied = operator
        .watch_workers(stated("gateway-a", all()))
        .await
        .expect_err("the control listener mounts no watch");
    assert_eq!(denied.code(), Code::PermissionDenied);

    // An empty fleet is one empty page, the last, under the leader's term.
    let mut first = opened(&mut gateway, "gateway-a", all()).await;
    let page = next(&mut first).await;
    assert_eq!(
        page.event,
        Some(Event::Snapshot({
            let mut worker_snapshot = proto::WorkerSnapshot::default();
            worker_snapshot.workers = Vec::new();
            worker_snapshot.last = true;
            worker_snapshot
        }))
    );
    assert_eq!((page.term, page.membership_epoch), (term, 0));

    // Two pages of workers through the door. Each answer stands at the
    // place after the one before it, and the watcher is told that event at
    // that place.
    let phantom = |n: usize| format!("http://127.0.0.1:9/engine-{n:03}");
    let mut told = Vec::new();
    for n in 0..FLEET {
        let answer = operator
            .register_worker(add(spec(&phantom(n), "model-a")))
            .await
            .expect("registered")
            .into_inner();
        told.push(answer);
    }
    let mut place = page.seq;
    for answer in &told {
        place += 1;
        assert_eq!((answer.seq, answer.term), (place, term));
        assert_eq!(&next(&mut first).await, answer);
    }

    // A watcher that joins now gets the fleet as two pages at one place,
    // the last registration's, by registration key.
    let mut second = opened(&mut gateway, "gateway-a", all()).await;
    let (head, tail) = (next(&mut second).await, next(&mut second).await);
    let epoch = u64::try_from(FLEET).expect("a count");
    for page in [&head, &tail] {
        assert_eq!(
            (page.seq, page.term, page.membership_epoch),
            (place, term, epoch)
        );
    }
    let (Some(Event::Snapshot(head)), Some(Event::Snapshot(tail))) = (head.event, tail.event)
    else {
        panic!("a snapshot is pages");
    };
    assert_eq!(
        (head.workers.len(), head.last, tail.workers.len(), tail.last),
        (128, false, FLEET - 128, true)
    );
    let urls: Vec<String> = head
        .workers
        .iter()
        .chain(&tail.workers)
        .map(|row| row.url.clone())
        .collect();
    assert_eq!(urls, (0..FLEET).map(phantom).collect::<Vec<_>>());

    // A watch of one model holds the rows that serve it.
    let other = "http://127.0.0.1:9/other-model";
    let answer = operator
        .register_worker(add(spec(other, "model-b")))
        .await
        .expect("registered")
        .into_inner();
    for stream in [&mut first, &mut second] {
        assert_eq!(next(stream).await, answer);
    }
    let other_row = row_of(&answer);
    told.push(answer);
    let mut only = proto::WatchWorkersRequest::default();
    only.models = vec!["model-b".to_owned()];
    let mut narrow = opened(&mut gateway, "gateway-a", only).await;
    let page = next(&mut narrow).await;
    let Some(Event::Snapshot(page)) = page.event else {
        panic!("a snapshot first");
    };
    assert!(page.last);
    assert_eq!(
        page.workers
            .iter()
            .map(|row| row.url.as_str())
            .collect::<Vec<_>>(),
        [other]
    );

    // It is told the events of those rows alone: the drain of a worker of
    // another model passes it by.
    let drain = |row: &proto::WorkerRow| {
        let mut request = proto::DeregisterWorkerRequest::default();
        request.worker_id = row.id;
        request.revision = row.revision;
        request.drain = true;
        stated("operator-a", request)
    };
    let passed = operator
        .deregister_worker(drain(&row_of(&told[0])))
        .await
        .expect("draining")
        .into_inner();
    let mine = operator
        .deregister_worker(drain(&other_row))
        .await
        .expect("draining")
        .into_inner();
    assert_eq!(
        mine.event,
        Some(Event::Status({
            let mut status_changed = proto::StatusChanged::default();
            status_changed.worker_id = other_row.id;
            status_changed.old = proto::WorkerStatus::Pending as i32;
            status_changed.new = proto::WorkerStatus::Draining as i32;
            status_changed.health = proto::HealthFlag::Draining as u32;
            status_changed
        }))
    );
    assert_eq!(next(&mut narrow).await, mine);
    for stream in [&mut first, &mut second] {
        assert_eq!(next(stream).await, passed);
        assert_eq!(next(stream).await, mine);
    }
    told.extend([passed, mine]);

    // The revision the registration gave guards the removal still (a status
    // change moves none), and the removal is told to every watch the row
    // was in.
    let mut removal = proto::DeregisterWorkerRequest::default();
    removal.worker_id = other_row.id;
    removal.revision = other_row.revision;
    removal.drain = false;
    let removed = operator
        .deregister_worker(stated("operator-a", removal))
        .await
        .expect("removed")
        .into_inner();
    assert!(
        matches!(removed.event, Some(Event::Removed(_))),
        "{removed:?}"
    );
    for stream in [&mut first, &mut second, &mut narrow] {
        assert_eq!(next(stream).await, removed);
    }
    told.push(removed);

    // A watcher resumes after the last event it took: the tail from there
    // and no snapshot.
    let taken = told[99].clone();
    let mut resumed = opened(&mut gateway, "gateway-a", after(taken.seq, taken.term)).await;
    for answer in &told[100..] {
        assert_eq!(&next(&mut resumed).await, answer);
    }

    // Four watches of one caller stand at this replica: its ceiling. One
    // more is refused by name; another caller's watches are its own.
    let refused = gateway
        .watch_workers(stated("gateway-a", all()))
        .await
        .expect_err("one watch past the ceiling");
    assert_eq!(
        (refused.code(), refused.message()),
        (
            Code::ResourceExhausted,
            "this principal holds its ceiling of 4 open watches: end one, then watch again"
        )
    );

    // A place the log does not hold: another term at the position, or a
    // position past the head. This leader took its first lead over no row
    // and its fleet waits for a verdict nobody gives, so the list it leads
    // is unproven. It holds such a watch, open and silent: the watcher
    // followed another run, and keeps the list it holds.
    let head = told.last().expect("a fleet").seq;
    for lost in [after(taken.seq, term + 1), after(head + 1_000, term)] {
        let mut stream = opened(&mut gateway, "gateway-b", lost).await;
        silent(&mut stream).await;
    }

    // A request this build cannot serve is refused by its field's name.
    let mut needs = proto::WatchWorkersRequest::default();
    needs.with_needs = true;
    for (request, field) in [(needs, "with_needs: "), (after(0, term), "resume_term: ")] {
        let refused = gateway
            .watch_workers(stated("gateway-a", request))
            .await
            .expect_err("refused");
        assert_eq!(refused.code(), Code::InvalidArgument);
        assert!(
            refused.message().starts_with(field),
            "{}",
            refused.message()
        );
    }

    // The leader leaves: every open watch ends ABORTED, and the watcher
    // goes where `Leader` sends it.
    replicas[leader].terminate().expect("a signal");
    for stream in [&mut first, &mut second, &mut narrow, &mut resumed] {
        let ended = tokio::time::timeout(Duration::from_secs(20), stream.message())
            .await
            .expect("the stream ends within twenty seconds")
            .expect_err("a status ends the stream");
        assert_eq!(ended.code(), Code::Aborted, "{ended:?}");
    }
    // The follower takes the lease at the leader's release. A release that
    // did not land inside the leader's grace period leaves the lease to run
    // out, and the follower leads once it has: the wait is the lease's own
    // timing and the kit's room.
    let timing = settings();
    let promoted = record
        .promoted(
            &mut replicas,
            term,
            timing.duration + timing.renew_period + ROOM,
        )
        .await
        .expect("the follower leads");

    // The new leader's log is its own, and its store holds no row: a
    // standby's copy of the rows is replication's step. The place the
    // watcher took under the old term is not held there, and the list this
    // leader leads is unproven. So the watch is held, and its watcher
    // keeps the fleet it learned. A watch that asks for a snapshot is
    // never held: it learns what is registered with this leader.
    let mut gateway = client(replicas[follower].gateway).await;
    let mut held = opened(&mut gateway, "gateway-a", after(taken.seq, term)).await;
    silent(&mut held).await;
    let mut stream = opened(&mut gateway, "gateway-a", all()).await;
    let page = next(&mut stream).await;
    assert_eq!(
        page.event,
        Some(Event::Snapshot({
            let mut worker_snapshot = proto::WorkerSnapshot::default();
            worker_snapshot.workers = Vec::new();
            worker_snapshot.last = true;
            worker_snapshot
        }))
    );
    assert_eq!(page.term, promoted.info.term);

    // An operator registers a worker whose checks are off: its row is
    // ready from its registration. The list is proven once no row and no
    // status has been written for five seconds, and the held watcher is
    // told to start again: one word under no position, then the end.
    let mut operator = client(replicas[follower].control).await;
    let mut unchecked = spec("http://127.0.0.1:9/engine-unchecked", "model-a");
    unchecked.health_policy = Some({
        let mut health_policy = proto::HealthPolicy::default();
        health_policy.disabled = true;
        health_policy
    });
    operator
        .register_worker(add(unchecked))
        .await
        .expect("registered");
    let word = told_within(&mut held, PROVEN).await;
    assert!(
        matches!(word.event, Some(Event::SnapshotRequired(_))),
        "{word:?}"
    );
    assert_eq!((word.seq, word.term), (0, 0));
    assert_eq!(held.message().await.expect("a clean end"), None);
}
