use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use smg_worker::worker::HealthCheckConfig;
use tokio::{sync::watch, task::JoinSet, time};

use super::*;
use crate::{
    service::{
        controller::{gateways::tests::PATIENT, hello_pages, replication::standby::Follower},
        elector::Elector,
        protocol::PAGED_FROM,
    },
    store::Hand,
    tests::logs::CapturedLogs,
    worker_host::{Members, Objects},
};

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
    term: Arc<AtomicU64>,
    led: watch::Sender<Option<u64>>,
    stop: watch::Sender<bool>,
    tasks: JoinSet<()>,
}

impl DrainRunner {
    fn start(door: &Arc<MembershipCalls>, term: &Arc<AtomicU64>) -> Self {
        let initial = match term.load(Ordering::SeqCst) {
            0 => None,
            t => Some(t),
        };
        let (led, led_rx) = watch::channel(initial);
        let (stop, stopped) = watch::channel(false);
        let door = Arc::clone(door);
        let task_term = Arc::clone(term);
        let mut tasks = JoinSet::new();
        tasks.spawn(async move {
            let leading = move || match task_term.load(Ordering::SeqCst) {
                0 => Err(Status::failed_precondition("not leading")),
                t => Ok(t),
            };
            door.run_drains(Principal::replica("controller-0"), leading, led_rx, stopped)
                .await;
        });
        Self {
            term: Arc::clone(term),
            led,
            stop,
            tasks,
        }
    }

    fn set_term(&self, next: u64) {
        self.term.store(next, Ordering::SeqCst);
        self.led.send_replace((next != 0).then_some(next));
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

#[tokio::test(start_paused = true)]
async fn a_drain_with_no_active_leases_waits_the_drain_window_before_removing() {
    let (_store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    let told = door
        .deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    assert!(
        matches!(told.event, Some(Event::Status(ref s)) if s.worker_id == row.id && s.new == proto::WorkerStatus::Draining as i32),
        "expected Draining with zero active leases, got {:?}",
        told.event
    );
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );

    time::advance(super::super::DEFAULT_DRAIN_DEADLINE - Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "0-lease drain stays Draining until its deadline"
    );

    let repeated = door
        .deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("repeated drain is a no-op");
    assert!(
        matches!(repeated.event, Some(Event::Relabelled(_))),
        "repeated drain must answer row unmoved, got {:?}",
        repeated.event
    );

    time::advance(Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "0-lease drain removes at deadline without extending on repeat"
    );

    let other = "grpc://10.0.0.6:8000";
    let row2 = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(other), Mode::Add))
            .expect("registered"),
    );
    door.deregister(&operator(), under(TERM), &drain_request(&row2))
        .expect("draining");
    let remove_now = proto::DeregisterWorkerRequest {
        drain: false,
        ..drain_request(&row2)
    };
    let removed = door
        .deregister(&operator(), under(TERM), &remove_now)
        .expect("drain=false removes immediately");
    assert!(
        matches!(removed.event, Some(Event::Removed(ref r)) if r.worker_id == row2.id && r.draining),
        "{removed:?}"
    );
    assert_eq!(door.objects.read_row_under(other), None);

    runner.stop().await;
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

#[tokio::test(start_paused = true)]
async fn same_replica_re_election_on_new_term_rearms_pending_drain() {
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
    settle_task().await;

    MemoryStore::set_term(store.as_ref(), TERM + 1);
    runner.set_term(TERM + 1);
    settle_task().await;

    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "draining row stays until last lease ends"
    );
    complete_lease(&store, id, lease);
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "re-elected replica must re-arm and remove draining control row when last lease ends"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn promoted_standby_rearms_draining_control_rows_and_spares_provider_rows() {
    let (leader_store, leader_log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    MemoryStore::set_term(leader_store.as_ref(), TERM);
    let leader_objects = holder(&leader_store);
    let leader_door = MembershipCalls::based(
        Arc::clone(&leader_store),
        Arc::clone(&leader_log),
        0,
        Arc::clone(&leader_objects),
    );

    let (standby_store, standby_log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let standby_objects = holder(&standby_store);
    let follower = Follower::new(
        Arc::clone(&standby_store),
        Arc::clone(&standby_log),
        Arc::clone(&standby_objects),
    );
    let standby_door = Arc::new(MembershipCalls::based(
        Arc::clone(&standby_store),
        Arc::clone(&standby_log),
        0,
        Arc::clone(&standby_objects),
    ));

    let control_row = row_of(
        &leader_door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    issue_lease(&leader_store, WorkerId(control_row.id), 1, TERM);
    leader_door
        .deregister(&operator(), under(TERM), &drain_request(&control_row))
        .expect("draining");

    let provider_url = "grpc://10.0.0.6:8000";
    let maker = found("pods/a");
    let provider_row = row_of(
        &leader_door
            .upsert(
                &operator(),
                &maker,
                TERM,
                &ask(unchecked(provider_url), Mode::Upsert),
            )
            .expect("provider registered"),
    );
    assert!(leader_door.drain_row(WorkerId(provider_row.id), provider_row.revision, TERM));

    let mut place = leader_log.first().expect("first position");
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
    assert_eq!(
        standby_objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );
    assert_eq!(
        standby_objects
            .read_row_under(provider_url)
            .map(|r| r.status),
        Some(WorkerStatus::Draining)
    );

    let term = Arc::new(AtomicU64::new(0));
    let runner = DrainRunner::start(&standby_door, &term);
    settle_task().await;

    MemoryStore::set_term(standby_store.as_ref(), TERM + 1);
    runner.set_term(TERM + 1);
    settle_task().await;

    time::advance(super::super::DEFAULT_DRAIN_DEADLINE - Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        standby_objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "promoted standby with 0 leases waits the full drain window"
    );

    time::advance(Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        standby_objects.read_row_under(URL),
        None,
        "promoted standby must re-arm and remove draining control row"
    );
    assert_eq!(
        standby_objects
            .read_row_under(provider_url)
            .map(|r| r.status),
        Some(WorkerStatus::Draining),
        "promoted standby must leave provider-owned draining rows alone"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn default_drain_window_matches_worker_default_and_honors_multi_day_windows() {
    assert_eq!(
        super::super::DEFAULT_DRAIN_DEADLINE,
        Duration::from_secs(HealthCheckConfig::DEFAULT.drain_settle_secs),
        "default drain deadline must match HealthCheckConfig::DEFAULT.drain_settle_secs"
    );

    let (store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let long_spec = proto::WorkerSpec {
        drain_settle_secs: Some(172_800),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(long_spec, Mode::Add))
            .expect("registered"),
    );
    issue_lease(&store, WorkerId(row.id), 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    settle_task().await;

    time::advance(Duration::from_secs(86_400)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "2-day drain window must not be shortened to 1 day"
    );

    time::advance(Duration::from_secs(86_400)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "2-day drain window removes once full 172800s elapse"
    );

    let max_url = "grpc://10.0.0.6:8000";
    let max_spec = proto::WorkerSpec {
        drain_settle_secs: Some(u32::MAX),
        ..unchecked(max_url)
    };
    let max_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(max_spec, Mode::Add))
            .expect("registered"),
    );
    door.deregister(&operator(), under(TERM), &drain_request(&max_row))
        .expect("draining with u32::MAX window");
    time::advance(Duration::from_secs(86_400)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(max_url).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "u32::MAX drain window does not panic or expire after 1 day"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn drain_deadline_expiry_with_active_leases_emits_warn() {
    let logs = CapturedLogs::start();
    let (store, door) = door();
    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(5),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    issue_lease(&store, WorkerId(row.id), 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");

    let at = time::Instant::now().into_std() + Duration::from_secs(5);
    door.sweep_drains(&Principal::replica("controller-0"), &under(TERM), at);
    assert_eq!(door.objects.read_row_under(URL), None);

    let logged = logs.text();
    let worker_hex = format!("{:016x}", row.id);
    assert!(
        logged.lines().any(|line| {
            line.contains("WARN")
                && line.contains(&worker_hex)
                && line.contains("active_leases=1")
                && line.contains("drain_window_secs=5")
        }),
        "expected WARN for forced removal at drain deadline, got:\n{logged}"
    );
}

#[tokio::test(start_paused = true)]
async fn sweep_drains_skips_leading_check_when_no_armed_drain_is_ready() {
    let (store, door) = door();
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    issue_lease(&store, WorkerId(row.id), 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");

    let leading_calls = Arc::new(AtomicU64::new(0));
    let counted_leading = {
        let leading_calls = Arc::clone(&leading_calls);
        move || {
            leading_calls.fetch_add(1, Ordering::SeqCst);
            Ok(TERM)
        }
    };
    let now = time::Instant::now().into_std();
    let next = door.sweep_drains(&Principal::replica("controller-0"), &counted_leading, now);
    assert!(next.is_some(), "still armed until deadline");
    assert_eq!(
        leading_calls.load(Ordering::SeqCst),
        0,
        "sweep_drains must not call leading() when no armed drain is due or idle"
    );
}

#[test]
fn active_leases_reads_authoritative_counter_during_object_rebuild() {
    let (store, door) = door();
    let door = Arc::new(door);
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    issue_lease(&store, id, 1, TERM);

    let obj_id = door.objects.object(id).expect("object id");
    let before = door
        .objects
        .registry()
        .get(&obj_id)
        .expect("standing object");
    assert_eq!(before.load(), 1);

    let (holds, held) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let observed = thread::scope(|scope| {
        let release = release;
        let registry = door.objects.registry();
        let revision = before.revision();
        let obj_id_ref = &obj_id;
        scope.spawn(move || {
            registry.apply_if_revision(obj_id_ref, revision, |_| {
                holds.send(()).expect("test waits");
                (released.recv().is_ok(), None)
            })
        });
        held.recv().expect("registry lock held");

        let door_ref = Arc::clone(&door);
        scope.spawn(move || {
            let patch = proto::PatchWorkerRequest {
                worker_id: row.id,
                labels: [("tier".to_owned(), "gold".to_owned())].into(),
                revision: row.revision,
                ..Default::default()
            };
            door_ref
                .patch(&operator(), under(TERM), &patch)
                .expect("patched");
        });

        let deadline = Instant::now() + Duration::from_secs(30);
        while door.objects.standing_of(&obj_id, &before).is_some() {
            assert!(
                Instant::now() < deadline,
                "rebuild did not publish intermediate entry"
            );
            thread::yield_now();
        }
        let observed = door.active_leases(id);
        release.send(()).expect("lock holder waits");
        observed
    });

    assert_eq!(
        observed, 1,
        "active_leases must stay non-zero while an object rebuild stands between its two writes"
    );
}

#[tokio::test(start_paused = true)]
async fn run_drains_drops_role_watch_guard_before_leading_and_rearm() {
    let (_store, door) = door();
    let door = Arc::new(door);
    let (led, led_rx) = watch::channel(Some(TERM));
    let (stop, stopped) = watch::channel(false);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let writer = thread::spawn(move || {
        if entered_rx.recv().is_ok() {
            led.send_if_modified(|_| false);
            let _ = done_tx.send(());
        }
    });
    let checked = AtomicBool::new(false);
    let leading = move || {
        if !checked.swap(true, Ordering::SeqCst) {
            entered_tx.send(()).expect("writer waits");
            assert!(
                done_rx.recv_timeout(Duration::from_secs(60)).is_ok(),
                "role watch read guard must not be held across leading() and rearm_drains()"
            );
        }
        Ok(TERM)
    };
    let mut tasks = JoinSet::new();
    tasks.spawn(async move {
        door.run_drains(Principal::replica("controller-0"), leading, led_rx, stopped)
            .await;
    });
    settle_task().await;
    stop.send_replace(true);
    let result = tasks.join_next().await.expect("drain task spawned");
    writer.join().expect("writer thread finished");
    result.expect("drain task ended without holding role watch guard");
}

#[tokio::test(start_paused = true)]
async fn overtaken_replicated_drain_after_promotion_scan_is_rearmed_and_removed() {
    let (leader_store, leader_log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    MemoryStore::set_term(leader_store.as_ref(), TERM);
    let leader_objects = holder(&leader_store);
    let leader_door = MembershipCalls::based(
        Arc::clone(&leader_store),
        Arc::clone(&leader_log),
        0,
        Arc::clone(&leader_objects),
    );

    let (standby_store, standby_log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let standby_objects = holder(&standby_store);
    let follower = Follower::new(
        Arc::clone(&standby_store),
        Arc::clone(&standby_log),
        Arc::clone(&standby_objects),
    );
    let standby_door = Arc::new(MembershipCalls::based(
        Arc::clone(&standby_store),
        Arc::clone(&standby_log),
        0,
        Arc::clone(&standby_objects),
    ));

    let row = row_of(
        &leader_door
            .register(&operator(), under(TERM), &ask(unchecked(URL), Mode::Add))
            .expect("registered"),
    );
    leader_door
        .deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");

    let mut entries = Vec::new();
    leader_log
        .read(leader_log.first().expect("first"), 64, &mut entries)
        .expect("log read");
    let drain_entry = entries.pop().expect("drain entry");
    for entry in entries {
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
            .expect("standby applies prefix");
    }
    assert_eq!(
        standby_objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Ready)
    );

    let term = Arc::new(AtomicU64::new(0));
    let runner = DrainRunner::start(&standby_door, &term);
    settle_task().await;

    let adopting = standby_log
        .adopt(drain_entry.at)
        .expect("adopt before promotion");

    MemoryStore::set_term(standby_store.as_ref(), TERM + 1);
    runner.set_term(TERM + 1);
    settle_task().await;
    assert_eq!(
        standby_objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Ready)
    );

    let Some(proto::replication_event::Event::Membership(told)) =
        super::super::worker_wire::replication(&drain_entry).event
    else {
        panic!("expected membership event");
    };
    let (epoch, change, maybe_row) =
        super::super::worker_wire::told_change(&told, time::Instant::now().into_std())
            .expect("decoded membership event");
    assert!(
        standby_objects.follow_at(&standby_store, drain_entry.at, epoch, change, maybe_row),
        "overtaken drain lands under the new leader term"
    );
    assert!(!adopting.landed(), "adoption was overtaken by promotion");
    assert_eq!(
        standby_objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );
    settle_task().await;

    time::advance(super::super::DEFAULT_DRAIN_DEADLINE).await;
    settle_task().await;
    assert_eq!(
        standby_objects.read_row_under(URL),
        None,
        "overtaken replicated drain must be re-armed and removed after promotion"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn promoted_standby_counts_hello_restored_leases_without_extending_deadline() {
    let (leader_store, leader_log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    MemoryStore::set_term(leader_store.as_ref(), TERM);
    let leader_objects = holder(&leader_store);
    let leader_door = MembershipCalls::based(
        Arc::clone(&leader_store),
        Arc::clone(&leader_log),
        0,
        Arc::clone(&leader_objects),
    );

    let (standby_store, standby_log, _) = journaled_from(&LeasePlace::File("shared".into()), 0);
    let standby_objects = holder(&standby_store);
    let follower = Follower::new(
        Arc::clone(&standby_store),
        Arc::clone(&standby_log),
        Arc::clone(&standby_objects),
    );
    let standby_door = Arc::new(MembershipCalls::based(
        Arc::clone(&standby_store),
        Arc::clone(&standby_log),
        0,
        Arc::clone(&standby_objects),
    ));

    let finish_spec = proto::WorkerSpec {
        drain_settle_secs: Some(10),
        ..unchecked(URL)
    };
    let finish_row = row_of(
        &leader_door
            .register(&operator(), under(TERM), &ask(finish_spec, Mode::Add))
            .expect("registered"),
    );
    let stalled_url = "grpc://10.0.0.6:8000";
    let stalled_spec = proto::WorkerSpec {
        drain_settle_secs: Some(5),
        ..unchecked(stalled_url)
    };
    let stalled_row = row_of(
        &leader_door
            .register(&operator(), under(TERM), &ask(stalled_spec, Mode::Add))
            .expect("registered"),
    );
    leader_door
        .deregister(&operator(), under(TERM), &drain_request(&finish_row))
        .expect("draining finish worker");
    leader_door
        .deregister(&operator(), under(TERM), &drain_request(&stalled_row))
        .expect("draining stalled worker");

    let mut entries = Vec::new();
    leader_log
        .read(leader_log.first().expect("first"), 64, &mut entries)
        .expect("log read");
    for entry in entries {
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
            .expect("standby applies batch");
    }

    let term = Arc::new(AtomicU64::new(0));
    let runner = DrainRunner::start(&standby_door, &term);
    settle_task().await;

    MemoryStore::set_term(standby_store.as_ref(), TERM + 1);
    runner.set_term(TERM + 1);
    settle_task().await;

    time::advance(Duration::from_secs(2)).await;
    settle_task().await;

    let lease_finish = (TERM << LeaseId::MINTED_UNDER) | 1;
    let lease_stalled = (TERM << LeaseId::MINTED_UNDER) | 2;
    let assertion = |lease_id, worker_id| proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: lease_id,
            kind: proto::LeaseKind::Credit as i32,
            side: proto::Side::Single as i32,
            term: TERM,
            ..Default::default()
        }),
        worker_id,
        dispatched: true,
        ..Default::default()
    };
    let hello = proto::Hello {
        lease_count: 2,
        ..Default::default()
    };
    let mut pages = hello_pages::Pages::counted(&hello, PAGED_FROM)
        .expect("valid hello")
        .expect("paged hello");
    pages
        .page(&proto::HelloPage {
            leases: vec![
                assertion(lease_finish, finish_row.id),
                assertion(lease_stalled, stalled_row.id),
            ],
            last: true,
            ..Default::default()
        })
        .expect("valid page");
    let listed = |id, rank| standby_objects.lists_rank(id, rank);
    let hand = Hand::new(GatewayId(1));
    let now = time::Instant::now().into_std();
    let mut restored = 0;
    for step in pages.steps() {
        restored += hello_pages::restore(&standby_store, &hand, listed, step, now);
    }
    assert_eq!(restored, 2);
    assert_eq!(standby_door.active_leases(WorkerId(finish_row.id)), 1);
    assert_eq!(standby_door.active_leases(WorkerId(stalled_row.id)), 1);

    time::advance(Duration::from_secs(1)).await;
    complete_lease(
        &standby_store,
        WorkerId(finish_row.id),
        LeaseId(lease_finish),
    );
    settle_task().await;
    assert_eq!(
        standby_objects.read_row_under(URL),
        None,
        "completing Hello-restored lease must remove draining worker immediately"
    );

    time::advance(Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        standby_objects
            .read_row_under(stalled_url)
            .map(|r| r.status),
        Some(WorkerStatus::Draining)
    );

    time::advance(Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        standby_objects.read_row_under(stalled_url),
        None,
        "Hello-restored lease must not extend the original drain deadline"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn last_lease_completing_during_drain_publication_still_removes_immediately() {
    let log = Arc::new(replication::Log::new(16).on_watched(|| {
        let next = BEHIND.with(|held| held.borrow_mut().take());
        if let Some(write) = next {
            write();
        }
    }));
    let store = Arc::new(MemoryStore::journaled(log.clone()));
    MemoryStore::set_term(store.as_ref(), TERM);
    let door = Arc::new(MembershipCalls::based(
        Arc::clone(&store),
        log,
        0,
        holder(&store),
    ));
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    let lease = issue_lease(&store, id, 1, TERM);

    let hook_store = Arc::clone(&store);
    let hook_ran = Arc::new(AtomicBool::new(false));
    let hook_flag = Arc::clone(&hook_ran);
    BEHIND.set(Some(Box::new(move || {
        complete_lease(&hook_store, id, lease);
        hook_flag.store(true, Ordering::SeqCst);
    })));
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    assert!(hook_ran.load(Ordering::SeqCst), "journal release hook ran");
    assert_eq!(door.active_leases(id), 0);

    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "a busy drain whose last lease completed during publication must remove immediately"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn temporary_fence_closure_preserves_drain_deadline_and_counted_state() {
    let (store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let deadline_spec = proto::WorkerSpec {
        drain_settle_secs: Some(10),
        ..unchecked(URL)
    };
    let deadline_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(deadline_spec, Mode::Add))
            .expect("registered"),
    );
    let busy_url = "grpc://10.0.0.6:8000";
    let busy_spec = proto::WorkerSpec {
        drain_settle_secs: Some(10),
        ..unchecked(busy_url)
    };
    let busy_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(busy_spec, Mode::Add))
            .expect("registered"),
    );
    let lease_b = issue_lease(&store, WorkerId(busy_row.id), 1, TERM);

    door.deregister(&operator(), under(TERM), &drain_request(&deadline_row))
        .expect("draining deadline worker");
    door.deregister(&operator(), under(TERM), &drain_request(&busy_row))
        .expect("draining busy worker");
    settle_task().await;

    time::advance(Duration::from_secs(4)).await;
    settle_task().await;

    runner.set_term(0);
    settle_task().await;

    complete_lease(&store, WorkerId(busy_row.id), lease_b);
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(busy_url).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "closed fence must block removal"
    );

    time::advance(Duration::from_secs(2)).await;
    runner.set_term(TERM);
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(busy_url),
        None,
        "reopening the same term must preserve counted state and remove completed drain immediately"
    );

    time::advance(Duration::from_secs(3)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );

    time::advance(Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "reopening the same term must preserve the original drain deadline"
    );

    runner.stop().await;
}

type LoadReadHook = Box<dyn FnMut(WorkerId, usize)>;

thread_local! {
    static LOAD_READS: RefCell<usize> = const { RefCell::new(0) };
    static LOAD_READ_HOOK: RefCell<Option<LoadReadHook>> = RefCell::new(None);
}

pub(super) fn on_load_read(id: WorkerId, load: usize) {
    LOAD_READS.with(|reads| *reads.borrow_mut() += 1);
    let hook = LOAD_READ_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(mut hook) = hook {
        hook(id, load);
        LOAD_READ_HOOK.with(|slot| {
            if slot.borrow().is_none() {
                *slot.borrow_mut() = Some(hook);
            }
        });
    }
}

struct ClearLoadReadHook;

impl Drop for ClearLoadReadHook {
    fn drop(&mut self) {
        LOAD_READ_HOOK.with(|slot| *slot.borrow_mut() = None);
    }
}

fn with_load_read_hook(hook: impl FnMut(WorkerId, usize) + 'static) -> ClearLoadReadHook {
    LOAD_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
    ClearLoadReadHook
}

fn take_load_reads() -> usize {
    LOAD_READS.with(|reads| std::mem::replace(&mut *reads.borrow_mut(), 0))
}

fn restore_hello_lease(
    store: &MemoryStore,
    objects: &Objects<Members>,
    gateway: GatewayId,
    lease_id: u64,
    lease_term: u64,
    worker_id: u64,
    now: Instant,
) -> u32 {
    let assertion = proto::LeaseAssertion {
        lease: Some(proto::Lease {
            id: lease_id,
            kind: proto::LeaseKind::Credit as i32,
            side: proto::Side::Single as i32,
            term: lease_term,
            ..Default::default()
        }),
        worker_id,
        dispatched: true,
        ..Default::default()
    };
    let hello = proto::Hello {
        lease_count: 1,
        ..Default::default()
    };
    let mut pages = hello_pages::Pages::counted(&hello, PAGED_FROM)
        .expect("valid hello")
        .expect("paged hello");
    pages
        .page(&proto::HelloPage {
            leases: vec![assertion],
            last: true,
            ..Default::default()
        })
        .expect("valid page");
    let listed = |id, rank| objects.lists_rank(id, rank);
    let hand = Hand::new(gateway);
    let mut restored = 0;
    for step in pages.steps() {
        restored += hello_pages::restore(store, &hand, listed, step, now);
    }
    restored
}

fn complete_lease_for(store: &MemoryStore, gateway: GatewayId, worker: WorkerId, lease: LeaseId) {
    let outcome = Outcome {
        side: Side::Single,
        served: worker,
        status: 200,
        class: TransportClass::Ok,
        ttft_micros: 0,
        tokens_in: 0,
        tokens_out: 0,
        duration_micros: 0,
        tokens_cached: 0,
    };
    assert!(store.completed(gateway, lease, &outcome));
}

#[tokio::test(start_paused = true)]
async fn concurrent_second_restore_and_retained_handle_prevent_premature_idle_removal() {
    let (store, door) = door();
    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(10),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");

    // Capture a retained count handle before an in-place rebuild replaces Laid.
    let retained = door.objects.count_of(id).expect("count handle");
    let patch = proto::PatchWorkerRequest {
        worker_id: row.id,
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        revision: row.revision,
        ..Default::default()
    };
    door.patch(&operator(), under(TERM), &patch)
        .expect("rebuilt");

    let now = time::Instant::now().into_std();
    let lease_one = (TERM << LeaseId::MINTED_UNDER) | 1;
    let lease_two = (TERM << LeaseId::MINTED_UNDER) | 2;
    assert_eq!(
        restore_hello_lease(
            &store,
            &door.objects,
            GatewayId(1),
            lease_one,
            TERM,
            row.id,
            now
        ),
        1
    );
    complete_lease_for(&store, GatewayId(1), id, LeaseId(lease_one));
    assert_eq!(door.active_leases(id), 0);

    // Gateway 2 restores a second lease between the final zero-load check and removal.
    let hook_store = Arc::clone(&store);
    let hook_objects = Arc::clone(&door.objects);
    let zero_reads = Arc::new(AtomicUsize::new(0));
    let seen_reads = Arc::clone(&zero_reads);
    {
        let _guard = with_load_read_hook(move |seen_id, load| {
            if seen_id == id && load == 0 && seen_reads.fetch_add(1, Ordering::SeqCst) == 1 {
                assert_eq!(
                    restore_hello_lease(
                        &hook_store,
                        &hook_objects,
                        GatewayId(2),
                        lease_two,
                        TERM,
                        row.id,
                        now,
                    ),
                    1
                );
            }
        });
        door.sweep_drains(&Principal::replica("controller-0"), &under(TERM), now);
    }
    assert!(
        zero_reads.load(Ordering::SeqCst) >= 2,
        "final idle check hook ran"
    );
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "concurrent second gateway restore must abort early idle removal before deadline"
    );
    assert_eq!(door.active_leases(id), 1);

    // Completing Gateway 2's lease while a retained handle books before removal also aborts.
    complete_lease_for(&store, GatewayId(2), id, LeaseId(lease_two));
    assert_eq!(door.active_leases(id), 0);
    let retained_hook = Arc::clone(&retained);
    let retained_reads = Arc::new(AtomicUsize::new(0));
    let seen_retained = Arc::clone(&retained_reads);
    {
        let _guard = with_load_read_hook(move |seen_id, load| {
            if seen_id == id && load == 0 && seen_retained.fetch_add(1, Ordering::SeqCst) == 1 {
                retained_hook.booked();
            }
        });
        door.sweep_drains(
            &Principal::replica("controller-0"),
            &under(TERM),
            now + Duration::from_secs(5),
        );
    }
    assert!(
        retained_reads.load(Ordering::SeqCst) >= 2,
        "retained handle hook ran"
    );
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "booking via retained handle from before rebuild must abort early idle removal"
    );
    assert_eq!(door.active_leases(id), 1);

    // Once the retained booking frees, verify an in-flight booking lock also fences removal.
    retained.freed();
    let obj_id = door.objects.object(id).expect("object id");
    let worker_obj = door
        .objects
        .registry()
        .get(&obj_id)
        .expect("standing object");
    let door = Arc::new(door);
    thread::scope(|scope| {
        let guard = door.objects.idle.booking.read();
        let door_ref = Arc::clone(&door);
        let sweeper = scope.spawn(move || {
            door_ref.sweep_drains(
                &Principal::replica("controller-0"),
                &under(TERM),
                now + Duration::from_secs(5),
            );
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while door.objects.idle.booking.try_read().is_some() {
            assert!(
                Instant::now() < deadline,
                "idle drain removal did not block on booking.write() while booking.read() was held"
            );
            thread::yield_now();
        }
        worker_obj.increment_load();
        drop(guard);
        sweeper.join().expect("sweeper finished");
    });
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "in-flight booking under booking.read() must abort pre-deadline idle drain removal"
    );

    worker_obj.decrement_load();
    door.sweep_drains(
        &Principal::replica("controller-0"),
        &under(TERM),
        now + Duration::from_secs(5),
    );
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "draining worker removes once the final concurrent booking finishes"
    );
}

#[tokio::test(start_paused = true)]
async fn old_term_booking_notification_does_not_bypass_new_term_drain_window_after_reelection() {
    let (store, door) = door();
    let door = Arc::new(door);
    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(10),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");

    let now = time::Instant::now().into_std();
    let old_lease = (TERM << LeaseId::MINTED_UNDER) | 1;
    assert_eq!(
        restore_hello_lease(
            &store,
            &door.objects,
            GatewayId(1),
            old_lease,
            TERM,
            row.id,
            now
        ),
        1
    );
    assert_eq!(door.active_leases(id), 1);

    // Old-term lease is released by finish_term before any sweep consumes idle.booked.
    assert!(
        store.finish_term(|| false),
        "finish_term released old leases"
    );
    assert_eq!(door.active_leases(id), 0);

    let next_term = TERM + 1;
    MemoryStore::set_term(store.as_ref(), next_term);
    let term = Arc::new(AtomicU64::new(next_term));
    let runner = DrainRunner::start(&door, &term);
    settle_task().await;

    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "stale old-term booking notification must not mark new-term zero-load drain as counted"
    );

    time::advance(Duration::from_secs(9)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "new-term drain must keep waiting until its full drain window elapses"
    );

    time::advance(Duration::from_secs(1)).await;
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "new-term drain removes once its full drain window elapses"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn draining_many_idle_workers_reads_load_in_constant_time_per_rpc() {
    let (_store, door) = door();
    let count = 20_usize;
    let mut rows = Vec::with_capacity(count);
    for i in 0..count {
        let url = format!("grpc://10.0.0.{}:8000", 10 + i);
        let spec = proto::WorkerSpec {
            drain_settle_secs: Some(60),
            ..unchecked(&url)
        };
        rows.push(row_of(
            &door
                .register(&operator(), under(TERM), &ask(spec, Mode::Add))
                .expect("registered"),
        ));
    }

    let mut per_rpc = Vec::with_capacity(count);
    for row in &rows {
        let _ = take_load_reads();
        door.deregister(&operator(), under(TERM), &drain_request(row))
            .expect("draining");
        per_rpc.push(take_load_reads());
    }

    let max_reads = *per_rpc.iter().max().expect("non-empty");
    let total_reads: usize = per_rpc.iter().sum();
    assert!(
        max_reads <= 3,
        "each idle drain RPC must do O(1) load reads (<= 3), got per_rpc={per_rpc:?} (total={total_reads})"
    );
    assert_eq!(
        per_rpc[count - 1],
        per_rpc[0],
        "the last idle drain RPC must read the same constant number of loads as the first"
    );
    assert_eq!(door.objects.idle.uncounted.load(Ordering::SeqCst), count);
    assert_eq!(door.objects.idle.armed.load(Ordering::SeqCst), 0);
}

#[tokio::test(start_paused = true)]
async fn an_automatic_removal_tells_a_stage_that_keeps_loads_at_once() {
    use crate::{
        document::spec::{AppliedSpec, Needs, PolicySpec},
        engine::{
            framework::{Scorer, TieBand},
            view::{Candidate, RequestFacts},
        },
        stages::{Lifecycle, StageRegistry},
        tracking::lease::Membership,
    };

    #[derive(Debug)]
    struct RemovedKeeper(Arc<Mutex<Vec<WorkerId>>>);

    impl Lifecycle for RemovedKeeper {
        fn keeps_loads(&self) -> bool {
            true
        }

        fn on_membership(&self, change: &Membership<'_>) {
            if let Membership::Removed(id) = *change {
                self.0.lock().expect("the case's own lock").push(id);
            }
        }
    }

    impl Scorer for RemovedKeeper {
        fn name(&self) -> &'static str {
            "removed-keeper"
        }

        fn score(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            out.fill(0.0);
            TieBand::NORMALIZED
        }

        fn needs(&self) -> Needs {
            Needs::default()
        }
    }

    let (store, door) = door();
    let removed = Arc::new(Mutex::new(Vec::new()));
    let mut catalog = StageRegistry::builtin();
    let seen = Arc::clone(&removed);
    catalog
        .scorer("removed-keeper", move || {
            Box::new(RemovedKeeper(Arc::clone(&seen)))
        })
        .expect("a free scorer name");
    let raw = r#"{
        "apiVersion": "smg.policy/v1",
        "generation": 1,
        "profiles": { "p": { "score": ["removed-keeper"], "pick": "best" } },
        "bindings": [{ "profile": "p" }]
    }"#;
    let doc: PolicySpec = serde_json::from_str(raw).expect("a valid policy");
    let applied = AppliedSpec::validate_in(&doc, &catalog, &[]).expect("a valid keeper spec");
    store.apply(applied).expect("the keeper spec applies");

    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(10),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    assert!(removed.lock().expect("the case's own lock").is_empty());

    let at = time::Instant::now().into_std() + Duration::from_secs(10);
    door.sweep_drains(&Principal::replica("controller-0"), &under(TERM), at);
    assert_eq!(door.objects.read_row_under(URL), None);
    assert_eq!(
        removed.lock().expect("the case's own lock").as_slice(),
        &[WorkerId(row.id)],
        "the stage hears the removal with no later write and no load report"
    );
}

#[tokio::test(start_paused = true)]
async fn a_lease_booked_while_a_drain_is_published_is_counted() {
    let log = Arc::new(replication::Log::new(16).on_watched(|| {
        let next = BEHIND.with(|held| held.borrow_mut().take());
        if let Some(write) = next {
            write();
        }
    }));
    let store = Arc::new(MemoryStore::journaled(log.clone()));
    MemoryStore::set_term(store.as_ref(), TERM);
    let door = Arc::new(MembershipCalls::based(
        Arc::clone(&store),
        log,
        0,
        holder(&store),
    ));
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);

    // A decision's thread books once the drain has read a load of zero.
    let (go, gone) = mpsc::channel::<()>();
    let (booked, landed) = mpsc::channel();
    let issuer = {
        let store = Arc::clone(&store);
        thread::spawn(move || {
            gone.recv().expect("the drain reads the load");
            let lease = issue_lease(&store, id, 1, TERM);
            let _ = booked.send(lease);
            lease
        })
    };
    let on_file = Arc::new(Mutex::new(None));
    let (hook_door, hook_file) = (Arc::clone(&door), Arc::clone(&on_file));
    let (journal_store, journal_file) = (Arc::clone(&store), Arc::clone(&on_file));
    BEHIND.set(Some(Box::new(move || {
        let lease = journal_file.lock().expect("the case's own lock").take();
        if let Some(lease) = lease {
            complete_lease(&journal_store, id, lease);
        }
    })));
    let read = Arc::new(AtomicBool::new(false));
    {
        let read = Arc::clone(&read);
        let _hook = with_load_read_hook(move |seen, load| {
            if seen != id || load != 0 || read.swap(true, Ordering::SeqCst) {
                return;
            }
            go.send(()).expect("the issuer waits");
            // Where the drain holds no booking out, the lease lands here and ends in the write.
            if hook_door.objects.idle.booking.try_read().is_some() {
                let lease = landed.recv_timeout(Duration::from_secs(10));
                *hook_file.lock().expect("the case's own lock") = lease.ok();
            }
        });
        door.deregister(&operator(), under(TERM), &drain_request(&row))
            .expect("draining");
    }
    assert!(read.load(Ordering::SeqCst), "the drain read the load");
    let lease = issuer.join().expect("the issuer books");
    if door.active_leases(id) != 0 {
        complete_lease(&store, id, lease);
    }
    assert_eq!(door.active_leases(id), 0);

    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "a lease booked behind the drain's load read leaves the row at its end, not at the deadline"
    );

    // The converse: a lease that ended before the drain began counts for nothing.
    let idle_url = "grpc://10.0.0.6:8000";
    let idle_spec = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(idle_url)
    };
    let idle_row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(idle_spec, Mode::Add))
            .expect("registered"),
    );
    let idle_id = WorkerId(idle_row.id);
    let past = issue_lease(&store, idle_id, 2, TERM);
    complete_lease(&store, idle_id, past);
    door.deregister(&operator(), under(TERM), &drain_request(&idle_row))
        .expect("draining");
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(idle_url).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "a lease that ended before the drain leaves the row its whole window"
    );

    runner.stop().await;
}

fn fenced(live: &Arc<AtomicU64>) -> impl Fn() -> Result<u64, Status> {
    let live = Arc::clone(live);
    move || match live.load(Ordering::SeqCst) {
        0 => Err(Status::failed_precondition("the lease is released")),
        term => Ok(term),
    }
}

#[tokio::test(start_paused = true)]
async fn an_automatic_removal_asks_the_fence_again_behind_its_locks() {
    let (store, door) = door();
    let door = Arc::new(door);
    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    let lease = issue_lease(&store, id, 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    complete_lease(&store, id, lease);
    assert_eq!(door.active_leases(id), 0);

    let live = Arc::new(AtomicU64::new(TERM));
    let now = time::Instant::now().into_std();
    let by = Principal::replica("controller-0");
    let (ended, sweep_ended) = mpsc::channel();
    let next = thread::scope(|scope| {
        let booking = door.objects.idle.booking.read();
        let sweeper = scope.spawn(|| {
            let next = door.sweep_drains(&by, &fenced(&live), now);
            let _ = ended.send(());
            next
        });
        let deadline = Instant::now() + Duration::from_secs(10);
        while door.objects.idle.booking.try_read().is_some() {
            assert!(
                Instant::now() < deadline,
                "the removal waits for the booking in flight"
            );
            thread::yield_now();
        }
        // The lease is released while the log still leads the term.
        live.store(0, Ordering::SeqCst);
        // A removal that went on would raise `leaving` and wait here for the store.
        let membership = store.lock_workers();
        drop(booking);
        while sweep_ended.try_recv().is_err() {
            assert!(
                !door.objects.leaving(),
                "a sweep behind a released lease asks the store for no removal"
            );
            assert!(Instant::now() < deadline, "the refused sweep ends");
            thread::yield_now();
        }
        drop(membership);
        sweeper.join().expect("the sweep ends")
    });
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "no removal is written behind a released lease"
    );
    assert_eq!(
        next,
        Some(now + super::super::DRAIN_RETRY),
        "a refusal inside the term keeps the drain and asks for another sweep at the retry interval"
    );

    live.store(TERM, Ordering::SeqCst);
    door.sweep_drains(&by, &fenced(&live), now);
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "the kept drain removes the row once the lease is held again"
    );
}

#[tokio::test(start_paused = true)]
async fn an_automatic_removal_asks_the_fence_under_the_stores_membership_lock() {
    let (store, door) = door();
    let door = Arc::new(door);
    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    let id = WorkerId(row.id);
    let lease = issue_lease(&store, id, 1, TERM);
    door.deregister(&operator(), under(TERM), &drain_request(&row))
        .expect("draining");
    complete_lease(&store, id, lease);
    assert_eq!(door.active_leases(id), 0);

    let live = Arc::new(AtomicU64::new(TERM));
    let now = time::Instant::now().into_std();
    let by = Principal::replica("controller-0");
    let next = thread::scope(|scope| {
        let membership = store.lock_workers();
        let sweeper = scope.spawn(|| door.sweep_drains(&by, &fenced(&live), now));
        let deadline = Instant::now() + Duration::from_secs(10);
        // The removal is past the holder's locks and waits for the store's membership lock.
        while !door.objects.leaving() {
            assert!(
                Instant::now() < deadline,
                "the removal reaches the store's membership lock"
            );
            thread::yield_now();
        }
        // The lease is released while the log still leads the term.
        live.store(0, Ordering::SeqCst);
        drop(membership);
        sweeper.join().expect("the sweep ends")
    });
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "no removal is journaled behind a lease released during the wait for the membership lock"
    );
    let retry = now + super::super::DRAIN_RETRY;
    assert_eq!(
        next,
        Some(retry),
        "a refusal inside the term keeps the drain and asks for another sweep at the retry interval"
    );

    live.store(TERM, Ordering::SeqCst);
    door.sweep_drains(&by, &fenced(&live), retry);
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "the kept drain removes the row once the lease is held again"
    );
}

#[tokio::test(start_paused = true)]
async fn an_automatic_removal_is_not_journaled_behind_a_lease_released_after_its_last_check() {
    let (store, door) = door_in(1);
    let mut elector = Elector::alone("controller-0", PATIENT).expect("the settings are in order");
    elector.lead_at(Instant::now());
    door.log.fenced_by(elector.fence());
    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(URL)
    };
    let row = row_of(
        &door
            .register(&operator(), under(1), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    let lease = issue_lease(&store, WorkerId(row.id), 1, 1);
    door.deregister(&operator(), under(1), &drain_request(&row))
        .expect("draining");
    complete_lease(&store, WorkerId(row.id), lease);

    let (fence, elector) = (elector.fence(), RefCell::new(elector));
    // The sweep asks at its start, behind the holder's locks and under the store's.
    let asked = AtomicU64::new(0);
    let leading = || {
        let term = fence
            .leader_term(Instant::now())
            .expect("the lease is held");
        if asked.fetch_add(1, Ordering::SeqCst) == 2 {
            assert!(elector.borrow_mut().release().expect("the lease is held"));
        }
        Ok(term)
    };
    let (head, stood) = (door.log.head(), door.objects.read_row_under(URL));
    let now = time::Instant::now().into_std();
    door.sweep_drains(&Principal::replica("controller-0"), &leading, now);
    assert_eq!(asked.load(Ordering::SeqCst), 3);
    assert_eq!(door.log.leads(1), Ok(()));
    assert_eq!(
        (door.log.head(), door.objects.read_row_under(URL)),
        (head, stood)
    );
    assert!(!door.objects.leaving());
}

#[test]
fn a_recovery_pass_that_read_an_older_term_spares_a_newer_terms_drains() {
    let (store, door) = door();
    let door = Arc::new(door);
    let wait_url = "grpc://10.0.0.6:8000";
    let [done, wait] = [URL, wait_url].map(|url| {
        let spec = proto::WorkerSpec {
            drain_settle_secs: Some(60),
            ..unchecked(url)
        };
        row_of(
            &door
                .register(&operator(), under(TERM), &ask(spec, Mode::Add))
                .expect("registered"),
        )
    });
    let next_term = TERM + 1;

    let live = Arc::new(AtomicU64::new(TERM));
    let (led_tx, led_rx) = watch::channel(None);
    let (stop_tx, stop_rx) = watch::channel(false);
    let (entered_tx, entered_rx) = mpsc::channel();
    let (proceed_tx, proceed_rx) = mpsc::channel::<()>();
    let runner = {
        let (door, live) = (Arc::clone(&door), Arc::clone(&live));
        thread::spawn(move || {
            // The pass's first check answers the term it read, once the case lets it go on.
            let first = AtomicBool::new(true);
            let leading = move || {
                let term = live.load(Ordering::SeqCst);
                if first.swap(false, Ordering::SeqCst) {
                    entered_tx.send(()).expect("the case waits");
                    let gone_on = proceed_rx.recv_timeout(Duration::from_secs(10));
                    gone_on.expect("the case goes on");
                }
                Ok(term)
            };
            let by = Principal::replica("controller-0");
            tokio::runtime::Builder::new_current_thread()
                .enable_time()
                .build()
                .expect("a runtime")
                .block_on(door.run_drains(by, leading, led_rx, stop_rx));
        })
    };
    led_tx.send_replace(Some(TERM));
    entered_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the pass checks its term");
    let checks_in_turn = door.turn.try_lock().is_none();

    let newer = {
        let (door, store, live) = (Arc::clone(&door), Arc::clone(&store), Arc::clone(&live));
        let (done, wait) = (done.clone(), wait.clone());
        thread::spawn(move || {
            MemoryStore::set_term(store.as_ref(), next_term);
            live.store(next_term, Ordering::SeqCst);
            let idle = &door.objects.idle;
            door.deregister(&operator(), under(next_term), &drain_request(&wait))
                .expect("draining under the newer term");
            let deadline = idle.read(|d| d.next_deadline());
            let lease = issue_lease(&store, WorkerId(done.id), 1, next_term);
            door.deregister(&operator(), under(next_term), &drain_request(&done))
                .expect("draining under the newer term");
            complete_lease(&store, WorkerId(done.id), lease);
            idle.rescan.store(true, Ordering::SeqCst);
            idle.wake.notify_one();
            deadline.expect("the idle drain's deadline")
        })
    };
    // A pass that checks outside the turn lets the newer term's calls in before it goes on.
    let deadline = if checks_in_turn {
        proceed_tx.send(()).expect("the pass waits");
        newer.join().expect("the newer term's calls end")
    } else {
        let deadline = newer.join().expect("the newer term's calls end");
        proceed_tx.send(()).expect("the pass waits");
        deadline
    };

    let until = Instant::now() + Duration::from_secs(5);
    while door.objects.read_row_under(URL).is_some() {
        assert!(
            Instant::now() < until,
            "the newer term's finished drain keeps its record and removes its row"
        );
        thread::sleep(Duration::from_millis(5));
    }
    stop_tx.send_replace(true);
    runner.join().expect("the pass's task ends");

    let idle = &door.objects.idle;
    assert!(
        idle.rescan.load(Ordering::SeqCst),
        "a pass under an older term leaves the newer request to scan again"
    );
    assert_eq!(
        idle.read(|d| d.next_deadline()),
        Some(deadline),
        "the newer term's idle drain keeps its deadline"
    );
    assert!(
        idle.edit(|d| d.retain(|term| term == next_term)),
        "the newer term's idle drain keeps its term"
    );
    assert_eq!(
        door.objects.read_row_under(wait_url).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );
}

#[tokio::test(start_paused = true)]
async fn a_booking_handle_kept_across_a_replacement_marks_the_new_rows_drain() {
    let (_store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let spec = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(URL)
    };
    let old = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec.clone(), Mode::Add))
            .expect("registered"),
    );
    let kept = door
        .objects
        .count_of(WorkerId(old.id))
        .expect("the old row's count");
    // A change in place lays another handle: the kept one is two lays old at the replacement.
    let patch = proto::PatchWorkerRequest {
        worker_id: old.id,
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        revision: old.revision,
        ..Default::default()
    };
    door.patch(&operator(), under(TERM), &patch)
        .expect("patched");
    let new = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec.clone(), Mode::Replace))
            .expect("replaced"),
    );
    assert_ne!(new.id, old.id);
    let new_id = WorkerId(new.id);

    door.deregister(&operator(), under(TERM), &drain_request(&new))
        .expect("draining");
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "an idle drain waits its window"
    );

    kept.booked();
    assert_eq!(door.active_leases(new_id), 1, "one count for both lives");
    kept.freed();
    assert_eq!(door.active_leases(new_id), 0);
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "a booking through the old life's handle counts on the row that holds the counter now"
    );

    // The converse: a row removed and registered again shares no counter with its old handle.
    let fresh = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec.clone(), Mode::Add))
            .expect("registered"),
    );
    let unshared = door
        .objects
        .count_of(WorkerId(fresh.id))
        .expect("the row's count");
    let at_once = proto::DeregisterWorkerRequest {
        drain: false,
        ..drain_request(&fresh)
    };
    door.deregister(&operator(), under(TERM), &at_once)
        .expect("removed");
    let again = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec, Mode::Add))
            .expect("registered"),
    );
    door.deregister(&operator(), under(TERM), &drain_request(&again))
        .expect("draining");
    settle_task().await;
    unshared.booked();
    unshared.freed();
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "a handle of a removed row marks no drain of the row registered after it"
    );

    runner.stop().await;
}

#[tokio::test(start_paused = true)]
async fn an_atomic_batch_replacement_of_a_draining_row_keeps_its_counters_owner() {
    let (store, door) = door();
    let door = Arc::new(door);
    let term = Arc::new(AtomicU64::new(TERM));
    let runner = DrainRunner::start(&door, &term);

    let other_url = "grpc://10.0.0.6:8000";
    let spec_a = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(URL)
    };
    let spec_b = proto::WorkerSpec {
        drain_settle_secs: Some(60),
        ..unchecked(other_url)
    };
    let old_a = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec_a.clone(), Mode::Add))
            .expect("registered old_a"),
    );
    let _old_b = row_of(
        &door
            .register(&operator(), under(TERM), &ask(spec_b.clone(), Mode::Add))
            .expect("registered old_b"),
    );
    let kept = door
        .objects
        .count_of(WorkerId(old_a.id))
        .expect("old_a count handle");

    // Drain old_a, then rebuild it in place through put_beside's first/laid path.
    door.deregister(&operator(), under(TERM), &drain_request(&old_a))
        .expect("draining old_a");
    let patch = proto::PatchWorkerRequest {
        worker_id: old_a.id,
        labels: [("tier".to_owned(), "gold".to_owned())].into(),
        revision: old_a.revision,
        ..Default::default()
    };
    door.patch(&operator(), under(TERM), &patch)
        .expect("patched draining old_a");
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining)
    );

    // Replace both rows in one atomic-batch reconcile (OldLife::HandsOn via watch_from).
    let (src_store, src_door) = super::door();
    let snap_term = TERM + 1;
    MemoryStore::set_term(src_store.as_ref(), snap_term);
    src_door
        .register(
            &operator(),
            under(snap_term),
            &ask(spec_a.clone(), Mode::Add),
        )
        .expect("src new_a");
    src_door
        .register(
            &operator(),
            under(snap_term),
            &ask(spec_b.clone(), Mode::Add),
        )
        .expect("src new_b");
    let cut = src_door.objects.checkpoint(&src_store);
    assert!(
        door.objects.watch_from(&store, cut),
        "watch_from lays the replacement snapshot"
    );

    let next_term = TERM + 2;
    MemoryStore::set_term(store.as_ref(), next_term);
    runner.set_term(next_term);
    settle_task().await;

    let new_a = door
        .objects
        .read_row_under(URL)
        .expect("new_a stands under URL");
    assert_ne!(new_a.id, WorkerId(old_a.id));
    assert_ne!(new_a.status, WorkerStatus::Draining);

    let drain_new_a = proto::DeregisterWorkerRequest {
        worker_id: new_a.id.0,
        revision: new_a.revision,
        drain: true,
    };
    door.deregister(&operator(), under(next_term), &drain_new_a)
        .expect("draining new_a");
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "idle drain on atomic-batch replacement waits its window"
    );

    kept.booked();
    assert_eq!(
        door.active_leases(new_a.id),
        1,
        "shared counter across atomic-batch replacement"
    );
    kept.freed();
    assert_eq!(door.active_leases(new_a.id), 0);
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "a handle kept across an atomic-batch replacement marks the new row's drain"
    );

    // Converse: restore_from (OldLife::Ends) allocates a fresh registry id and unshared counter.
    let before_restore = row_of(
        &door
            .register(
                &operator(),
                under(next_term),
                &ask(spec_a.clone(), Mode::Add),
            )
            .expect("registered before_restore"),
    );
    let old_handle = door
        .objects
        .count_of(WorkerId(before_restore.id))
        .expect("count handle before restore");
    door.deregister(
        &operator(),
        under(next_term),
        &drain_request(&before_restore),
    )
    .expect("draining before_restore");

    let (src2_store, src2_door) = super::door();
    let restore_term = TERM + 3;
    MemoryStore::set_term(src2_store.as_ref(), restore_term);
    src2_door
        .register(&operator(), under(restore_term), &ask(spec_a, Mode::Add))
        .expect("src2 end_a");
    src2_door
        .register(&operator(), under(restore_term), &ask(spec_b, Mode::Add))
        .expect("src2 end_b");
    let cut2 = src2_door.objects.checkpoint(&src2_store);
    assert!(
        door.objects.restore_from(&store, cut2),
        "restore_from lays the snapshot with OldLife::Ends"
    );

    let final_term = TERM + 4;
    MemoryStore::set_term(store.as_ref(), final_term);
    runner.set_term(final_term);
    settle_task().await;

    let end_a = door
        .objects
        .read_row_under(URL)
        .expect("end_a stands after restore");
    assert_ne!(end_a.id, WorkerId(before_restore.id));
    let drain_end_a = proto::DeregisterWorkerRequest {
        worker_id: end_a.id.0,
        revision: end_a.revision,
        drain: true,
    };
    door.deregister(&operator(), under(final_term), &drain_end_a)
        .expect("draining end_a");
    settle_task().await;

    old_handle.booked();
    assert_eq!(
        door.active_leases(end_a.id),
        0,
        "the old handle's booking does not count on the restored row"
    );
    old_handle.freed();
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL).map(|r| r.status),
        Some(WorkerStatus::Draining),
        "an OldLife::Ends restore does not share its counter or registry id with the old handle"
    );

    let own = door
        .objects
        .count_of(end_a.id)
        .expect("restored row's own count handle");
    own.booked();
    own.freed();
    settle_task().await;
    assert_eq!(
        door.objects.read_row_under(URL),
        None,
        "the restored row's own count handle carries its fresh registry id and marks its drain"
    );

    runner.stop().await;
}
