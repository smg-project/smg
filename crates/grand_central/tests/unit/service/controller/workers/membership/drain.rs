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
use crate::{service::controller::replication::standby::Follower, tests::logs::CapturedLogs};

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
