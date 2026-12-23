use std::panic::{catch_unwind, AssertUnwindSafe};

use smg_worker::load::state::LoadSnapshot;
use tokio::time::timeout;

use super::*;
use crate::{
    document::{
        operator::{
            test_support::{stock, LEAST_LOAD, RANDOM},
            Format,
        },
        spec::AppliedSpec,
    },
    engine::{
        decision::Decision,
        view::{Role, WireModes},
        DecisionSlot,
    },
    service::{
        controller::{
            decision_slots::{tests as slot_tests, Part},
            frame_decision::{self, filing, FrameBuffers},
            frame_loads::tests::silent,
            gateways::{tests::lease, Gateways},
            lifecycle,
            policy::generations::Generations,
            replication::{journaled_at, standby::Follower},
            wire::Checked,
            workers::worker_objects::WorkerObjects,
        },
        replication::Log,
    },
    store::{GatewayId, Hand, LookOutcome, StoreCheckpoint},
    tracking::lease::{Dispatch, LeaseId, ReleaseReason, Said as LeaseEvent},
    worker_host::{Members, Objects},
};

/// The renew deadline is two minutes, past every case's own time.
fn standby_following(term: u64) -> (Arc<MemoryStore>, Arc<Log>, MemoryLease, Elector) {
    let (store, log, _) = journaled_from(&LeasePlace::Process, 0);
    let at = Position { seq: 1, term };
    {
        let _place = log.adopt(at).expect("a place the log takes");
        store.follow_term(at);
    }
    let (lease, elector) = candidate_after_release(1, unhurried());
    (store, log, lease, elector)
}

fn candidate_after_release(term: u64, settings: ElectionSettings) -> (MemoryLease, Elector) {
    let mut lease = MemoryLease::new();
    let released = LeaseRecord {
        term,
        ..LeaseRecord::default()
    };
    assert_eq!(
        lease.write(None, &released).expect("a write"),
        ConditionalWriteOutcome::Done
    );
    let elector = Elector::new(Box::new(lease.clone()), "b@127.0.0.1:2", settings)
        .expect("the settings are in order");
    (lease, elector)
}

fn cut_under(term: u64) -> StoreCheckpoint {
    StoreCheckpoint {
        at: Position { seq: 2, term },
        epoch: 1,
        rows: Vec::new(),
    }
}

fn deferring(store: &Arc<MemoryStore>, elector: &Elector) -> Arc<Generations> {
    let door = Arc::new(Generations::validating(
        Arc::clone(store),
        stock(),
        AppliedSpec::validate_digested,
        Some(elector.fence()),
    ));
    door.start_with(LEAST_LOAD.as_bytes().to_vec(), Format::Yaml)
        .expect("a document that runs");
    door
}

#[test]
fn the_take_raises_the_stores_term_before_the_fence_shows_it() {
    let (store, _log, _lease, mut elector) = standby_following(1);
    let fence = elector.fence();
    let now = Instant::now();
    let mut shown = None;
    let tick = elector.tick_taking(now, |term, synced| {
        shown = Some(fence.leader_term(now));
        super::super::taken(&store, term, synced)
    });
    assert_eq!(tick.expect("the take"), TickOutcome::Acquired { term: 2 });
    assert_eq!(shown, Some(None), "the step ran behind the stamp");
    assert_eq!(fence.leader_term(now), Some(2));
    assert!(
        !store.restore_from(cut_under(1)),
        "the old leader's cut landed"
    );
    assert_eq!((store.term(), store.followed()), (2, None));
}

fn issue(store: &MemoryStore, request: u64, at: Instant) -> (LeaseId, Instant) {
    let mut record = lease(GatewayId(1), request, at);
    record.term = 1;
    let held = store
        .issue_decided(record, |_| {})
        .expect("a lease in term 1");
    (held.id, record.dispatch_deadline)
}

fn one_step(store: &Arc<MemoryStore>, elector: &mut Elector) -> ElectionObservation {
    let (standing, _) = watch::channel(ElectionObservation::default());
    let (stop, words) = mpsc::channel();
    stop.send(Word::Stop).expect("stop after one step");
    let failed = StepFailures::default();
    let seen = run_loop(elector, store, None, &standing, &words, &failed);
    assert_eq!(*standing.borrow(), seen, "each step publishes its read");
    seen
}

#[test]
fn run_loop_records_the_acquired_take_in_the_log() {
    let (store, log, _) = journaled_from(&LeasePlace::File(PathBuf::new()), 0);
    let (_lease, mut elector) = candidate_after_release(1, unhurried());
    let (standing, _) = watch::channel(ElectionObservation::default());
    let (stop, words) = mpsc::channel();
    stop.send(Word::Stop).expect("stop after one step");
    let failed = StepFailures::default();
    let _ = run_loop(&mut elector, &store, Some(&log), &standing, &words, &failed);
    let expected = elector.observed().expect("acquired record").take();
    let (place, recorded) = log.place_with_take();
    assert_eq!(place.term, 2);
    assert_eq!(recorded, Some(expected));
}

async fn retake(store: &Arc<MemoryStore>, candidate: Elector) {
    let (standing, mut seen) = watch::channel(ElectionObservation::default());
    let mut running = start(candidate, Arc::clone(store), standing).expect("the election starts");
    let leading = seen.wait_for(|step| step.term == 3 && !step.holder.is_empty());
    timeout(Duration::from_secs(10), leading)
        .await
        .expect("the candidate can take the lease after cleanup")
        .expect("the election runs");
    running.stop();
    running.ended().await;
    assert_eq!(store.led(), 3);
}

#[tokio::test]
async fn a_candidate_releases_old_leases_before_it_takes_the_shared_lease() {
    let (store, log, _) = journaled_at(&LeasePlace::File(PathBuf::new()), 0, 2);
    assert!(super::super::taken(&store, 1, true));
    let gateway = GatewayId(1);
    let (expired, due) = issue(&store, 1, Instant::now());
    assert_eq!(store.expire(due).len(), 1);
    let (sent, mut decider) = {
        let _slot = DecisionSlot::new(1).enter();
        let (sent, _) = issue(&store, 2, due);
        issue(&store, 3, due);
        (sent, store.at_work())
    };
    let (shared, next) = candidate_after_release(2, brisk());
    let (events, received) = mpsc::channel();
    assert!(store.tell_through(move |_, _, _, event, _| {
        let record = shared
            .clone()
            .read()
            .expect("the shared lease")
            .expect("a record");
        events
            .send((event, record.is_released()))
            .expect("the receiver is open");
    }));
    assert_eq!(decider.look(), LookOutcome::Quiet);
    let dispatch = LeaseEvent::Dispatched(Dispatch::default(), due);
    store.hand(&Hand::new(gateway), sent, dispatch);

    let at = Position {
        seq: log.head().seq + 1,
        term: 2,
    };
    {
        let _place = log.adopt(at).expect("the next leader continues the log");
        store.follow_term(at);
    }
    assert_eq!(store.followed(), Some(2));
    assert_eq!(store.longest_on_file(2, None).0.len(), 2);
    assert_eq!(received.try_recv(), Err(mpsc::TryRecvError::Empty));

    retake(&store, next).await;
    assert_eq!(store.longest_on_file(2, None).0.len(), 0);
    let release = LeaseEvent::Released(None, ReleaseReason::Expired);
    assert_eq!(
        received.try_iter().collect::<Vec<_>>(),
        [(dispatch, true), (release, true), (release, true)],
        "the engine hears the dispatch and both releases while the shared lease is free"
    );
    assert!(!store.dispatched(gateway, expired, Dispatch::default(), due));
}

#[tokio::test]
async fn a_slow_release_cannot_delay_successor_discovery_or_stop() {
    let (store, _, _) = journaled_at(&LeasePlace::File(PathBuf::new()), 0, 1);
    assert!(super::super::taken(&store, 1, true));
    issue(&store, 1, Instant::now());
    let (entered, releasing) = mpsc::channel();
    let (resume, paused) = mpsc::channel::<()>();
    let paused = Mutex::new(paused);
    assert!(store.tell_through(move |_, _, _, _, _| {
        let _ = entered.send(());
        let _ = paused.lock().recv();
    }));

    let (shared, candidate) = candidate_after_release(1, brisk());
    let (standing, mut seen) = watch::channel(ElectionObservation::default());
    let mut running = start(candidate, Arc::clone(&store), standing).expect("the election starts");
    releasing
        .recv_timeout(Duration::from_secs(10))
        .expect("a release");
    let holder = "a@127.0.0.1:1";
    let mut successor = Elector::new(Box::new(shared), holder, unhurried()).expect("a candidate");
    assert_eq!(
        successor.tick(Instant::now()).expect("the successor takes"),
        TickOutcome::Acquired { term: 2 }
    );
    let following = seen.wait_for(|step| step.looked && step.term == 2 && step.holder == holder);
    timeout(Duration::from_secs(10), following)
        .await
        .expect("the candidate names its successor during cleanup")
        .expect("the election runs");
    running.stop();
    timeout(Duration::from_secs(10), running.ended())
        .await
        .expect("the election stops while the release is still blocked");
    drop(resume);
    assert_eq!(store.live(GatewayId(1)), 0);
    assert_eq!(store.led(), 1);
}

#[tokio::test]
async fn a_lone_leader_waits_for_the_hello_batch_and_keeps_its_leases() {
    let (store, _, _) = journaled_at(&LeasePlace::Process, 0, 1);
    let mut elector = Elector::alone("a", unhurried()).expect("a lone candidate");
    one_step(&store, &mut elector);
    let now = Instant::now();
    let gateway = GatewayId(1);
    let table = Arc::new(Gateways::new(
        Duration::from_secs(10),
        1,
        elector.fence(),
        Arc::clone(&store),
    ));
    let seat = table.welcome(gateway, "gateway", 1, now).expect("a seat");
    let (held, _) = issue(&store, 1, now);
    seat.restore_step(1, || {
        assert!(elector.step_down(None, now).expect("the release"));
        one_step(&store, &mut elector);
        assert!(!elector.is_holder(), "the batch is still running");
        assert_eq!(store.led(), 1);
    })
    .await
    .expect("the batch started under term 1");
    one_step(&store, &mut elector);
    assert_eq!(store.led(), 2);
    assert!(store.get(gateway, held).is_some());
}

#[test]
fn a_candidate_can_stop_without_taking_the_lease_while_a_decider_works() {
    let (store, _, _) = journaled_at(&LeasePlace::File(PathBuf::new()), 0, 1);
    assert!(super::super::taken(&store, 1, true));
    let work = store.at_work();
    issue(&store, 1, Instant::now());
    let (mut shared, mut next) = candidate_after_release(2, unhurried());
    let (stopped, end) = mpsc::channel();
    thread::scope(|scope| {
        let store = &store;
        scope.spawn(move || {
            assert!(!store.finish_term(|| false), "the decider owns the file");
            let _ = stopped.send(one_step(store, &mut next));
        });
        let stopped = end.recv_timeout(Duration::from_secs(10));
        drop(work);
        assert_eq!(
            stopped.expect("a busy decider cannot hold up a stop"),
            ElectionObservation {
                holder: String::new(),
                term: 2,
                looked: true,
                takeovers: [0; 2],
            }
        );
    });
    assert_eq!(shared.read().expect("a read").expect("a record").term, 2);
    assert_eq!(store.led(), 1);
}

#[tokio::test]
async fn a_candidate_waits_until_the_snapshot_hands_off_its_last_release() {
    let (store, _, _) = journaled_at(&LeasePlace::File(PathBuf::new()), 0, 2);
    assert!(super::super::taken(&store, 1, true));
    let now = Instant::now();
    issue(&store, 1, now);
    let (held, work) = {
        let _slot = DecisionSlot::new(1).enter();
        (issue(&store, 2, now).0, store.at_work())
    };
    let other = Hand::new(GatewayId(2));
    let release = LeaseEvent::Released(None, ReleaseReason::ClientGone);
    for _ in 0..MemoryStore::HANDOVER {
        store.hand(&other, held, release);
    }
    let (first, released) = mpsc::channel();
    assert!(store.tell_through(move |_, _, _, event, _| {
        if event == LeaseEvent::Released(None, ReleaseReason::WorkerRemoved) {
            let _ = first.send(());
        }
    }));
    let (_, next) = candidate_after_release(2, brisk());
    thread::scope(|scope| {
        let restore = scope.spawn(|| store.restore_from(cut_under(2)));
        released
            .recv_timeout(Duration::from_secs(10))
            .expect("the first file's release");
        assert_eq!(store.term(), 2);
        assert!(
            !store.finish_term(|| false),
            "the snapshot still owes a release"
        );
        drop(work);
        assert!(restore.join().expect("the snapshot lands"));
    });
    retake(&store, next).await;
    assert_eq!(released.try_iter().count(), 1, "the second file's release");
    assert_eq!(store.live(GatewayId(1)), 0);
}

#[test]
fn the_old_leaders_snapshot_does_not_replace_the_document_a_take_applied() {
    let (store, log, _lease, mut elector) = standby_following(1);
    let objects = WorkerObjects::new(Arc::clone(&store)).holder();
    let door = deferring(&store, &elector);
    let leader = Generations::new(Arc::new(MemoryStore::new()), stock());
    for document in [LEAST_LOAD, RANDOM] {
        leader
            .apply(document.as_bytes().to_vec(), Format::Yaml)
            .expect("a document that runs");
    }
    let told = leader.standing_sent();
    let follower = Follower::new(Arc::clone(&store), log, objects).through(Arc::clone(&door));
    let late = Arc::new(Mutex::new(None));
    let seen = Arc::clone(&late);
    let taking = Arc::clone(&door);
    elector.at_take(move || {
        taking.at_take();
        let restored = follower.restore(cut_under(1), Some(&told), Default::default());
        seen.lock().get_or_insert(restored);
    });
    let (standing, _stood) = watch::channel(ElectionObservation::default());
    let looping = looping_over(elector, Arc::clone(&store), standing);
    until("the take's step", || late.lock().is_some());
    looping.stopped_with("");
    let standing = door.document(0).expect("a held document");
    let document = String::from_utf8(standing.document).expect("the document is text");
    assert_eq!((standing.generation, document.as_str()), (1, LEAST_LOAD));
    assert_eq!(*late.lock(), Some(Ok(false)));
}

#[test]
fn a_take_whose_step_unwinds_is_released_by_the_election() {
    let (_store, _log, mut lease, mut elector) = standby_following(1);
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        elector.tick_taking(Instant::now(), |_, _| panic!("the take's step unwinds"))
    }));
    assert!(unwound.is_err());
    give_up(&mut elector, &StepFailures::default());
    let record = lease.read().expect("a read").expect("a record");
    assert_eq!((record.is_released(), record.term), (true, 2));
}

#[test]
fn a_take_whose_term_the_log_followed_shows_no_lead_and_applies_no_document() {
    let (store, _log, _lease, mut elector) = standby_following(2);
    let door = deferring(&store, &elector);
    let taking = Arc::clone(&door);
    elector.at_take(move || taking.at_take());
    let fence = elector.fence();
    let now = Instant::now();
    let tick = elector.tick_taking(now, |term, synced| {
        super::super::taken(&store, term, synced)
    });
    assert_eq!(tick.expect("the take"), TickOutcome::Acquired { term: 2 });
    assert_eq!((fence.term(), fence.leader_term(now)), (2, None));
    assert_eq!(door.generation(), 0, "the start's document was applied");
    let later = now + unhurried().renew_period;
    let tick = elector.tick_taking(later, |_, _| panic!("a renewal is no take"));
    assert_eq!(tick.expect("a renewal"), TickOutcome::Renewed { term: 2 });
    assert_eq!((fence.term(), fence.leader_term(later)), (2, None));
    assert_eq!(store.followed(), Some(2));
    assert!(store.restore_from(cut_under(2)));
}

fn held_admission_row(store: &MemoryStore, row: &str) -> u64 {
    let mut page = String::new();
    store.with_snapshot(|world| world.applied().render_series(&mut page));
    page.lines()
        .find_map(|line| line.strip_prefix(row))
        .map_or(0, |count| count.parse().expect("a count"))
}

fn decide_leased(
    store: &Arc<MemoryStore>,
    objects: &Objects<Members>,
    term: u64,
    id: u8,
    ticket: Option<u64>,
) -> (Decision, Option<LeaseId>) {
    let mut frame = slot_tests::frame_for("m", id, u64::from(id));
    frame.facts.as_mut().expect("facts").priority = -100;
    frame.holds_requests = true;
    frame.ticket = ticket;
    let request = Checked::new(frame).expect("valid frame");
    let call = slot_tests::taken_under(&request, GatewayId(1), term, Instant::now());
    let (mut frames, own) = (FrameBuffers::default(), Part::default());
    let loads = Arc::new(LoadSnapshot::default());
    store.deciding(|world| {
        let (decision, booked) =
            frame_decision::decide(store, world, objects, &call, &mut frames, &loads, &own)
                .expect("the engine decides");
        let issued = filing::issue(store, world, objects, &call, term, &decision, booked)
            .expect("the store files the lease");
        (decision, issued.map(|lease| lease.id))
    })
}

fn decide_ticket(
    store: &Arc<MemoryStore>,
    objects: &Objects<Members>,
    term: u64,
    id: u8,
    ticket: Option<u64>,
) -> Decision {
    decide_leased(store, objects, term, id, ticket).0
}

fn holding_replica(
    lease: impl LeaseBackend + 'static,
    settings: ElectionSettings,
) -> (Arc<MemoryStore>, Arc<Objects<Members>>, Elector) {
    let (store, _, _) = journaled_at(&LeasePlace::File(PathBuf::new()), 0, 1);
    let objects = slot_tests::holder(&store);
    assert!(lifecycle::tells(&store, &objects, silent()));
    slot_tests::ready(&store, &objects, "w0", "m", Role::Single, WireModes::HTTP);
    store
        .apply(slot_tests::holding_requests(1))
        .expect("apply holding spec");
    let elector = Elector::new(Box::new(lease), "a@127.0.0.1:1", settings).expect("valid settings");
    (store, objects, elector)
}

#[tokio::test]
async fn stepping_down_drops_held_tickets_immediately_and_blocks_late_term_decisions() {
    let lease = MemoryLease::new();
    let (store, objects, elector) = holding_replica(lease, unhurried());
    let (standing, mut seen) = watch::channel(ElectionObservation::default());
    let mut running = start(elector, Arc::clone(&store), standing).expect("election starts");
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.term == 1 && step.holder == "a@127.0.0.1:1"),
    )
    .await
    .expect("leader acquires term 1")
    .expect("watch open");

    let held_row = r#"smg_policy_admission_held{admission="batch"} "#;
    assert!(matches!(
        decide_ticket(&store, &objects, 1, 1, None),
        Decision::Pick(_)
    ));
    for id in [2, 3] {
        assert!(matches!(
            decide_ticket(&store, &objects, 1, id, None),
            Decision::Queue(_)
        ));
    }
    assert_eq!(held_admission_row(&store, held_row), 2);

    running.door().hand_over(1);
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.holder.is_empty()),
    )
    .await
    .expect("step down clears holder")
    .expect("watch open");

    assert_eq!(
        held_admission_row(&store, held_row),
        0,
        "StepDown clears held admission tickets before returning"
    );
    let late = decide_ticket(&store, &objects, 1, 4, None);
    assert!(
        !matches!(late, Decision::Queue(_)) && held_admission_row(&store, held_row) == 0,
        "late term-1 decision cannot file a ticket after StepDown: {late:?}"
    );

    running.stop();
    running.ended().await;
}

#[tokio::test]
async fn losing_the_lease_drops_held_tickets_and_failback_preserves_counts() {
    let mut lease = MemoryLease::new();
    let (store, objects, elector) = holding_replica(lease.clone(), brisk());
    let (standing, mut seen) = watch::channel(ElectionObservation::default());
    let mut running = start(elector, Arc::clone(&store), standing).expect("election starts");
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.term == 1 && step.holder == "a@127.0.0.1:1"),
    )
    .await
    .expect("leader acquires term 1")
    .expect("watch open");

    let held_row = r#"smg_policy_admission_held{admission="batch"} "#;
    let counted_row =
        r#"smg_policy_admission_requests_total{admission="batch",band="-100",result="held"} "#;
    assert!(matches!(
        decide_ticket(&store, &objects, 1, 1, None),
        Decision::Pick(_)
    ));
    let queued = decide_ticket(&store, &objects, 1, 2, None);
    let ticket = match queued {
        Decision::Queue(queue) => Some(queue.ticket),
        _ => None,
    }
    .expect("expected queued ticket");
    assert_eq!(held_admission_row(&store, held_row), 1);
    assert_eq!(held_admission_row(&store, counted_row), 1);

    let current = lease.read().expect("read lease").expect("active lease");
    let stolen = LeaseRecord {
        holder: "b@127.0.0.1:2".to_owned(),
        term: 2,
        acquired_at_micros: current.renewed_at_micros + 1,
        renewed_at_micros: current.renewed_at_micros + 1,
        duration_ms: 60_000,
        released_by: None,
    };
    assert_eq!(
        lease.write(Some(&current), &stolen).expect("write lease"),
        ConditionalWriteOutcome::Done
    );
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.term == 2 && step.holder == "b@127.0.0.1:2"),
    )
    .await
    .expect("leader observes lease loss")
    .expect("watch open");

    assert_eq!(
        held_admission_row(&store, held_row),
        0,
        "lease loss clears held admission tickets"
    );

    let released = LeaseRecord {
        holder: String::new(),
        term: 2,
        acquired_at_micros: stolen.acquired_at_micros,
        renewed_at_micros: stolen.renewed_at_micros + 1,
        duration_ms: 1,
        released_by: Some(("b@127.0.0.1:2".to_owned(), 2)),
    };
    assert_eq!(
        lease.write(Some(&stolen), &released).expect("release"),
        ConditionalWriteOutcome::Done
    );
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.term == 3 && step.holder == "a@127.0.0.1:1"),
    )
    .await
    .expect("replica retakes lead on failback")
    .expect("watch open");

    assert!(matches!(
        decide_ticket(&store, &objects, 3, 2, None),
        Decision::Pick(_)
    ));
    let again = decide_ticket(&store, &objects, 3, 3, Some(ticket));
    assert!(
        matches!(&again, Decision::Queue(held) if held.ticket == ticket),
        "returning ticket keeps its number on failback: {again:?}"
    );
    assert_eq!(held_admission_row(&store, held_row), 1);
    assert_eq!(
        held_admission_row(&store, counted_row),
        1,
        "returning ticket is not double-counted as held"
    );

    running.stop();
    running.ended().await;
}

#[tokio::test]
async fn transient_renewal_failure_after_fence_expiry_keeps_tickets_and_session_turns() {
    let lease = Losable::default();
    let settings = ElectionSettings {
        duration: Duration::from_millis(600),
        renew_period: Duration::from_millis(20),
        renew_deadline: Duration::from_millis(100),
    };
    let (store, objects, elector) = holding_replica(lease.clone(), settings);
    let fence = elector.fence();
    let (standing, mut seen) = watch::channel(ElectionObservation::default());
    let mut running = start(elector, Arc::clone(&store), standing).expect("election starts");
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.term == 1 && step.holder == "a@127.0.0.1:1"),
    )
    .await
    .expect("leader acquires term 1")
    .expect("watch open");
    until("fence opens for term 1", || {
        fence.leader_term(Instant::now()) == Some(1)
    });

    let held_row = r#"smg_policy_admission_held{admission="batch"} "#;
    let session_turns = store.with_snapshot(|world| world.front().turned_of(GatewayId(1)));
    let (picked, lease_id) = decide_leased(&store, &objects, 1, 1, None);
    assert!(matches!(picked, Decision::Pick(_)));
    let lease_id = lease_id.expect("pick issues a lease");
    let queued = decide_ticket(&store, &objects, 1, 2, None);
    let ticket = match queued {
        Decision::Queue(queue) => Some(queue.ticket),
        _ => None,
    }
    .expect("expected queued ticket");
    assert_eq!(held_admission_row(&store, held_row), 1);

    lease.fail_writes(true);
    until("fence clock-expires during renewal errors", || {
        fence.leader_term(Instant::now()).is_none()
    });
    seen.borrow_and_update();
    for _ in 0..2 {
        timeout(Duration::from_secs(10), seen.changed())
            .await
            .expect("failed renewal tick after fence expiry")
            .expect("watch open");
    }

    assert_eq!(
        held_admission_row(&store, held_row),
        1,
        "transient renewal failure must not drop held tickets while lease is still held"
    );

    lease.fail_writes(false);
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.term == 1 && step.holder == "a@127.0.0.1:1"),
    )
    .await
    .expect("same-term renewal reopens term 1")
    .expect("watch open");
    until("fence reopens for term 1", || {
        fence.leader_term(Instant::now()) == Some(1)
    });

    store.hand(
        &Hand::new(GatewayId(1)),
        lease_id,
        LeaseEvent::Released(None, ReleaseReason::ClientGone),
    );
    timeout(Duration::from_secs(1), session_turns.told())
        .await
        .expect("queued ticket notifies the live session's original Turned list");
    assert_eq!(
        session_turns.take_unless(|| false),
        Some(vec![ticket]),
        "queued ticket wakes on the live session's original Turned list"
    );
    let current_turns = store.with_snapshot(|world| world.front().turned_of(GatewayId(1)));
    assert!(
        Arc::ptr_eq(&session_turns, &current_turns),
        "same-term recovery keeps the live session's Turned list"
    );

    running.stop();
    running.ended().await;
}

#[tokio::test]
async fn stepping_down_after_lease_was_stolen_drops_held_tickets_immediately() {
    let mut lease = MemoryLease::new();
    let (store, objects, elector) = holding_replica(lease.clone(), unhurried());
    let (standing, mut seen) = watch::channel(ElectionObservation::default());
    let mut running = start(elector, Arc::clone(&store), standing).expect("election starts");
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.term == 1 && step.holder == "a@127.0.0.1:1"),
    )
    .await
    .expect("leader acquires term 1")
    .expect("watch open");

    let held_row = r#"smg_policy_admission_held{admission="batch"} "#;
    assert!(matches!(
        decide_ticket(&store, &objects, 1, 1, None),
        Decision::Pick(_)
    ));
    for id in [2, 3] {
        assert!(matches!(
            decide_ticket(&store, &objects, 1, id, None),
            Decision::Queue(_)
        ));
    }
    assert_eq!(held_admission_row(&store, held_row), 2);

    let current = lease.read().expect("read lease").expect("active lease");
    let stolen = LeaseRecord {
        holder: "b@127.0.0.1:2".to_owned(),
        term: 2,
        acquired_at_micros: current.renewed_at_micros + 1,
        renewed_at_micros: current.renewed_at_micros + 1,
        duration_ms: 60_000,
        released_by: None,
    };
    assert_eq!(
        lease.write(Some(&current), &stolen).expect("write lease"),
        ConditionalWriteOutcome::Done
    );

    running.door().hand_over(1);
    timeout(
        Duration::from_secs(10),
        seen.wait_for(|step| step.holder.is_empty() && step.term == 2),
    )
    .await
    .expect("lost release CAS updates standing")
    .expect("watch open");

    assert_eq!(
        held_admission_row(&store, held_row),
        0,
        "lost release CAS during StepDown still drops held admission tickets immediately"
    );
    let late = decide_ticket(&store, &objects, 1, 4, None);
    assert!(
        !matches!(late, Decision::Queue(_)) && held_admission_row(&store, held_row) == 0,
        "late term-1 decision cannot file a ticket after lost release CAS: {late:?}"
    );

    running.stop();
    running.ended().await;
}

#[test]
fn a_restore_concurrent_with_a_take_lands_rows_and_generation_together_or_neither() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::{service::replication::Event, store::Journal};

    let leader = Generations::new(Arc::new(MemoryStore::new()), stock());
    for document in [LEAST_LOAD, RANDOM] {
        leader
            .apply(document.as_bytes().to_vec(), Format::Yaml)
            .expect("a document that runs");
    }
    let told = leader.sent(2);
    let make_cut = || {
        let src = Arc::new(MemoryStore::new());
        let src_objects = WorkerObjects::new(Arc::clone(&src)).holder();
        src.set_term(1);
        slot_tests::ready(&src, &src_objects, "w1", "m", Role::Single, WireModes::HTTP);
        StoreCheckpoint {
            at: Position { seq: 3, term: 1 },
            epoch: 1,
            rows: src_objects.checkpoint(&src).rows,
        }
    };

    {
        type Hook = Box<dyn FnOnce() + Send>;

        let fired = Arc::new(AtomicBool::new(false));
        let seen_at_take = Arc::new(Mutex::new(None));
        let hook_slot: Arc<Mutex<Option<Hook>>> = Arc::new(Mutex::new(None));
        let hook_call = Arc::clone(&hook_slot);
        let log = Arc::new(Log::new(64).on_watched(move || {
            let hook = hook_call.lock().take();
            if let Some(hook) = hook {
                hook();
            }
        }));
        let journal: Arc<dyn Journal> = Arc::<Log>::clone(&log);
        let store = Arc::new(MemoryStore::journaled(journal).with_decision_slots(1));
        let at = Position { seq: 1, term: 1 };
        {
            let _place = log.adopt(at).expect("join term 1");
            store.follow_term(at);
        }
        let (_lease, mut elector) = candidate_after_release(1, unhurried());
        let objects = WorkerObjects::new(Arc::clone(&store)).holder();
        let door = deferring(&store, &elector);
        let follower =
            Follower::new(Arc::clone(&store), Arc::clone(&log), objects).through(Arc::clone(&door));
        let store_hook = Arc::clone(&store);
        let log_hook = Arc::clone(&log);
        let seen_hook = Arc::clone(&seen_at_take);
        let fired_hook = Arc::clone(&fired);
        *hook_slot.lock() = Some(Box::new(move || {
            fired_hook.store(true, Ordering::SeqCst);
            assert!(super::super::taken(&store_hook, 2, true));
            let rows = store_hook.members().len();
            let gen_now = store_hook.snapshot().spec().generation();
            let mut entries = Vec::new();
            log_hook
                .read(Position { seq: 3, term: 1 }, 8, &mut entries)
                .expect("read term 2 entries");
            let events: Vec<_> = entries.into_iter().map(|entry| entry.event).collect();
            *seen_hook.lock() = Some((rows, gen_now, events));
        }));

        let restored = follower.restore(make_cut(), Some(&told), Default::default());
        assert_eq!(restored, Ok(true));
        elector.tick(Instant::now()).expect("stamp fence");
        door.at_take();
        assert!(fired.load(Ordering::SeqCst), "take ran during restore");
        let (rows, gen_at_take, events) = seen_at_take
            .lock()
            .take()
            .expect("take observed post-turn store state");
        assert_eq!(
            (rows, gen_at_take),
            (1, 2),
            "rows and generation must land together before set_term can observe the store"
        );
        assert_eq!(
            events,
            vec![Event::Term, Event::Generation { generation: 2 }],
            "set_term journals the snapshot's generation under term 2 immediately"
        );
        let standing = door.document(0).expect("held document");
        assert_eq!(
            (standing.generation, standing.document.as_slice()),
            (2, RANDOM.as_bytes()),
            "deferred document dropped because restored generation stood"
        );
    }

    {
        let (store, log, _lease, mut elector) = standby_following(1);
        let objects = WorkerObjects::new(Arc::clone(&store)).holder();
        let door = deferring(&store, &elector);
        let follower = Follower::new(Arc::clone(&store), Arc::clone(&log), Arc::clone(&objects))
            .through(Arc::clone(&door));
        let cut = make_cut();
        let restored = thread::scope(|scope| {
            let mut take_handle = None;
            let restore_handle = objects.turn(|| {
                let handle = scope.spawn(|| follower.restore(cut, Some(&told), Default::default()));
                until("restore holds applying lock", || {
                    door.applying_lock().try_lock().is_none()
                });
                let tick = elector
                    .tick_taking(Instant::now(), |term, synced| {
                        super::super::taken(&store, term, synced)
                    })
                    .expect("take succeeds");
                assert_eq!(tick, TickOutcome::Acquired { term: 2 });
                let taking = Arc::clone(&door);
                take_handle = Some(scope.spawn(move || taking.at_take()));
                handle
            });
            let result = restore_handle.join().expect("restore finishes");
            take_handle
                .expect("at_take spawned")
                .join()
                .expect("at_take finishes");
            result
        });
        assert_eq!(restored, Ok(false));
        assert!(store.members().is_empty(), "old leader rows must not land");
        let standing = door.document(0).expect("deferred document applied");
        assert_eq!(
            (standing.generation, standing.document.as_slice()),
            (1, LEAST_LOAD.as_bytes())
        );
        let mut entries = Vec::new();
        log.read(Position { seq: 1, term: 1 }, 8, &mut entries)
            .expect("read term 2 entries");
        let events: Vec<_> = entries.into_iter().map(|entry| entry.event).collect();
        assert_eq!(
            events,
            vec![Event::Term, Event::Generation { generation: 1 }]
        );
    }
}
