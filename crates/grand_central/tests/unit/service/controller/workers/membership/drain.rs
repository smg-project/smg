use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};

use tokio::{sync::watch, task::JoinSet, time};

use super::*;
use crate::service::controller::replication::standby::Follower;

fn drain_request(row: &proto::WorkerRow) -> proto::DeregisterWorkerRequest {
    proto::DeregisterWorkerRequest {
        worker_id: row.id,
        revision: row.revision,
        drain: true,
    }
}

async fn settle_task() {
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
}

struct DrainRunner {
    stop: watch::Sender<bool>,
    tasks: JoinSet<()>,
}

impl DrainRunner {
    fn start(door: &Arc<MembershipCalls>, term: &Arc<AtomicU64>) -> Self {
        let (stop, stopped) = watch::channel(false);
        let door = Arc::clone(door);
        let term = Arc::clone(term);
        let mut tasks = JoinSet::new();
        tasks.spawn(async move {
            let leading = move || match term.load(Ordering::SeqCst) {
                0 => Err(Status::failed_precondition("not leading")),
                t => Ok(t),
            };
            door.run_drains(Principal::replica("controller-0"), leading, stopped)
                .await;
        });
        Self { stop, tasks }
    }

    async fn stop(mut self) {
        self.stop.send_replace(true);
        self.tasks
            .join_next()
            .await
            .expect("drain task spawned")
            .expect("drain task ended cleanly");
    }
}

#[test]
fn a_drain_with_no_active_leases_removes_the_worker_immediately() {
    let (_store, door) = door();
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    let told = door
        .deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("removed");
    assert!(
        matches!(told.event, Some(Event::Removed(ref removed)) if removed.worker_id == row.id),
        "expected immediate removal with zero active leases, got {:?}",
        told.event
    );
    assert_eq!(door.objects.read_row_under(URL), None);
}

#[tokio::test(start_paused = true)]
async fn a_drain_with_active_leases_removes_the_worker_right_after_last_completed() {
    let (store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    let first = issue_lease(&store, id, 1, TERM);
    let second = issue_lease(&store, id, 2, TERM);
    let start = door.place();

    let told = door
        .deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    assert!(matches!(told.event, Some(Event::Status(_))), "{told:?}");
    settle_task().await;
    assert_eq!(
        door.objects.read_row(id).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );

    complete_lease(&store, id, first);
    settle_task().await;
    assert_eq!(
        door.objects.read_row(id).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "row stays draining while one lease remains"
    );

    complete_lease(&store, id, second);
    settle_task().await;
    assert_eq!(door.objects.read_row_under(URL), None);

    let mut entries = Vec::new();
    door.log.read(start, 4, &mut entries).expect("log entries");
    let events: Vec<_> = entries
        .iter()
        .filter_map(|entry| super::super::worker_wire::member(entry).and_then(|e| e.event))
        .collect();
    assert!(
        matches!(
            events.as_slice(),
            [
                Event::Status(status),
                Event::Removed(removed),
            ] if status.worker_id == row.id
                && status.new == proto::WorkerStatus::Draining as i32
                && removed.worker_id == row.id
                && removed.draining
        ),
        "unexpected event sequence: {events:?}"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_drain_removes_the_worker_when_the_last_lease_expires_or_is_released() {
    let (store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let released_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    let lease = issue_lease(&store, WorkerId(released_row.id), 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&released_row))
        .expect("draining");
    assert!(store.released(GatewayId(1), lease, None, ReleaseReason::ClientGone));
    settle_task().await;
    assert_eq!(door.objects.read_row_under(URL), None);

    let other = "grpc://10.0.0.6:8000";
    let expired_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(other), Mode::Add))
            .expect("registered"),
    );
    issue_lease(&store, WorkerId(expired_row.id), 2, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&expired_row))
        .expect("draining");
    let now = time::Instant::now().into_std();
    assert_eq!(store.expire(now + DISPATCH_TTL).len(), 1);
    settle_task().await;
    assert_eq!(door.objects.read_row_under(other), None);

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn a_drain_with_a_stalled_lease_removes_the_worker_at_the_bounded_deadline() {
    let (store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let default_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    issue_lease(&store, WorkerId(default_row.id), 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&default_row))
        .expect("draining");
    settle_task().await;

    time::advance(super::super::DEFAULT_DRAIN_DEADLINE - Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );

    time::advance(Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(door.objects.read_row_under(URL), None);

    let custom_url = "grpc://10.0.0.6:8000";
    let custom_spec = proto::WorkerSpec {
        drain_settle_secs: Some(5),
        ..unchecked(custom_url)
    };
    let custom_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(custom_spec, Mode::Add))
            .expect("registered"),
    );
    issue_lease(&store, WorkerId(custom_row.id), 2, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&custom_row))
        .expect("draining");
    settle_task().await;

    // A repeated drain call must not extend the original deadline.
    time::advance(Duration::from_secs(3)).await;
    door.deregister(&operator(), under(TERM), &drain_request(&custom_row))
        .expect("draining still");
    time::advance(Duration::from_secs(2)).await;
    settle_task().await;
    assert_eq!(door.objects.read_row_under(custom_url), None);

    let zero_url = "grpc://10.0.0.7:8000";
    let zero_spec = proto::WorkerSpec {
        drain_settle_secs: Some(0),
        ..unchecked(zero_url)
    };
    let zero_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(zero_spec, Mode::Add))
            .expect("registered"),
    );
    issue_lease(&store, WorkerId(zero_row.id), 3, TERM);
    let told = door
        .deregister(&operator(), under(TERM), &drain_request(&zero_row))
        .expect("removed immediately on zero window");
    assert!(matches!(told.event, Some(Event::Removed(_))), "{told:?}");
    assert_eq!(door.objects.read_row_under(zero_url), None);

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn re_registering_the_url_during_drain_cancels_the_pending_removal() {
    for mode in [Mode::Upsert, Mode::Replace] {
        let (store, door) = door();
        let door = Arc::new(door);
        let term = Arc::new(AtomicU64::new(TERM));
        let runner = DrainRunner::start(&door, &term);

        let first = row_of(
            &door
                .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
                .expect("registered"),
        );
        let lease = issue_lease(&store, WorkerId(first.id), 1, TERM);
        door.deregister(&operator(), under(TERM), &drain_request(&first))
            .expect("draining");
        settle_task().await;

        let fresh = row_of(
            &door
                .register(&operator(), under(TERM), &ask(unchecked(URL), mode))
                .expect("replaced"),
        );
        assert_ne!(fresh.id, first.id);

        complete_lease(&store, WorkerId(first.id), lease);
        time::advance(super::super::DEFAULT_DRAIN_DEADLINE * 2).await;
        settle_task().await;

        let standing = door
            .objects
            .read_row_under(URL)
            .expect("fresh registration stands");
        assert_eq!(
            (standing.id.0, standing.status),
            (fresh.id, WorkerStatus::Ready)
        );

        runner.stop().await;
    }
}

#[tokio::test(start_paused = true)]
async fn patching_a_draining_worker_still_allows_automatic_removal() {
    let (store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    let lease = issue_lease(&store, id, 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    let patch = proto::PatchWorkerRequest {
        worker_id: row.id,
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        revision: row.revision,
        ..Default::default()
    };
    let patched = row_of(
        &door
            .patch(&operator(), under(TERM), &patch)
            .expect("patched"),
    );
    assert_eq!(patched.revision, row.revision + 1);

    complete_lease(&store, id, lease);
    settle_task().await;
    assert_eq!(door.objects.read_row_under(URL), None);

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn leadership_loss_prevents_pending_drain_from_removing_on_former_leader() {
    let (store, door) = door();
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    let lease = issue_lease(&store, id, 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    let epoch = store.epoch();

    MemoryStore::set_term(store.as_ref(), TERM + 1);
    complete_lease(&store, id, lease);
    let not_leading = || Err(Status::failed_precondition("not leading"));
    let next = door.sweep_drains(
        &Principal::replica("controller-0"),
        &not_leading,
        time::Instant::now().into_std() + super::super::DEFAULT_DRAIN_DEADLINE,
    );
    assert_eq!(next, None, "stale term drain entry is evicted");
    assert_eq!(store.epoch(), epoch);
    assert_eq!(
        door.objects.read_row(id).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );
}

#[tokio::test(start_paused = true)]
async fn standby_replication_applies_drain_and_automatic_removal_with_parity() {
    let (leader_store, leader_log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    MemoryStore::set_term(leader_store.as_ref(), TERM);
    let leader_objects = holder(&leader_store);
    let door = Arc::new(MembershipCalls::based(
        Arc::clone(&leader_store),
        Arc::clone(&leader_log),
        0,
        Arc::clone(&leader_objects),
    ));
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let (standby_store, standby_log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let standby_objects = holder(&standby_store);
    let follower = Follower::new(
        Arc::clone(&standby_store),
        Arc::clone(&standby_log),
        Arc::clone(&standby_objects),
    );
    let sync_standby = || {
        let mut place = match follower.place() {
            zero if zero == Position::default() => leader_log.first().expect("first position"),
            pos => pos,
        };
        let mut out = Vec::new();
        loop {
            leader_log.read(place, 64, &mut out).expect("log read");
            if out.is_empty() {
                break;
            }
            for entry in out.drain(..) {
                let batch = proto::ReplicationBatch {
                    first_seq: entry.at.seq,
                    term: entry.at.term,
                    events: vec![super::super::worker_wire::replication(&entry)],
                    resync_required: false,
                    snapshot: None,
                    head_seq: entry.at.seq,
                    acquired_at_micros: 0,
                    acquired_by: String::new(),
                    acquired_term: 0,
                };
                follower
                    .apply(&batch, time::Instant::now().into_std())
                    .expect("standby applies leader batch");
                place = entry.at;
            }
        }
    };

    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    let lease = issue_lease(&leader_store, id, 1, TERM);
    sync_standby();
    assert_eq!(
        standby_objects.read_row(id).map(|r| r.status),
        Some(WorkerStatus::Ready)
    );

    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    sync_standby();
    assert_eq!(
        standby_objects.read_row(id).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );

    complete_lease(&leader_store, id, lease);
    settle_task().await;
    assert_eq!(leader_objects.read_row_under(URL), None);

    sync_standby();
    assert_eq!(standby_objects.read_row_under(URL), None);
    assert_eq!(standby_store.epoch(), leader_store.epoch());
    assert_eq!(follower.place(), leader_log.head());

    runner.stop().await;
}
