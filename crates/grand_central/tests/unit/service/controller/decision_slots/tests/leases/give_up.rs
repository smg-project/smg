//! In the panic cases the store removes the lease before the release callback.
//! Outside a decision, a panic in that callback counts separately as a lifecycle fault.

use super::*;

/// Block inside the issue callback so the test controls which events overlap it.
#[derive(Debug)]
struct Waits {
    told: Told,
    /// Keep the session and verdict as issued.
    issued: Arc<Mutex<Vec<Lease>>>,
    reached: std_mpsc::SyncSender<()>,
    go: Arc<Mutex<std_mpsc::Receiver<()>>>,
    bursts: bool,
}

impl Lifecycle for Waits {
    fn on_decision_issued(&self, lease: &Lease, decision: &Decision) {
        self.told.on_decision_issued(lease, decision);
        self.issued.lock().push(*lease);
        self.reached.send(()).expect("the case waits for this call");
        let word = self.go.lock().recv_timeout(PATIENCE);
        word.expect("the case lets the call go on");
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        assert!(!self.bursts, "the case's stage panics at a release");
        self.told.on_released(lease, reason);
    }

    fn hears(&self) -> EventSet {
        EventSet::of([EventKind::Issued, EventKind::Released])
    }
}

impl Picker for Waits {
    fn name(&self) -> &'static str {
        "waits"
    }

    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        Random.pick(facts, candidates, kept, scores, band, out);
    }
}

fn waiting() -> (
    Bed,
    Arc<Mutex<Calls>>,
    std_mpsc::Receiver<()>,
    std_mpsc::SyncSender<()>,
) {
    waits(false)
}

fn waits(
    bursts: bool,
) -> (
    Bed,
    Arc<Mutex<Calls>>,
    std_mpsc::Receiver<()>,
    std_mpsc::SyncSender<()>,
) {
    let (bed, told, _, (at_issue, word)) = staged("random", bursts);
    (bed, told, at_issue, word)
}

type Issued = Arc<Mutex<Vec<Lease>>>;

/// Receive notice of the issue callback, then send permission to resume.
type Wait = (std_mpsc::Receiver<()>, std_mpsc::SyncSender<()>);

/// The delegated `manual` rule lets the profile pick and claim a worker for a new key.
fn keyed_waiting() -> (Bed, Issued, Wait) {
    let (bed, _, issued, wait) = staged("manual", false);
    (bed, issued, wait)
}

fn staged(preset: &str, bursts: bool) -> (Bed, Arc<Mutex<Calls>>, Issued, Wait) {
    let (bed, told, issued, wait, _) = staged_with_later(preset, bursts);
    (bed, told, issued, wait)
}

/// Validating both generations with the same registry preserves the waiting stage.
fn staged_with_later(
    preset: &str,
    bursts: bool,
) -> (Bed, Arc<Mutex<Calls>>, Issued, Wait, AppliedSpec) {
    let told = Arc::new(Mutex::new(Vec::new()));
    let issued = Arc::new(Mutex::new(Vec::new()));
    let (reached, at_issue) = std_mpsc::sync_channel(1);
    let (word, go) = std_mpsc::sync_channel(1);
    let (kept, go) = (Arc::clone(&told), Arc::new(Mutex::new(go)));
    let leases = Arc::clone(&issued);
    let mut catalog = StageRegistry::builtin();
    catalog
        .picker("waits", move || {
            Box::new(Waits {
                told: Told(Arc::clone(&kept)),
                issued: Arc::clone(&leases),
                reached: reached.clone(),
                go: Arc::clone(&go),
                bursts,
            })
        })
        .expect("a free name");
    let mut document = PolicySpec::preset(preset).expect("a preset of this build");
    let profile = document.profiles.get_mut(preset);
    profile.expect("the preset's profile").pick = "waits".into();
    if let Some(rule) = document.rule_mut(0) {
        rule.assignment = crate::document::Assignment::Delegate;
    }
    let digest = document.digest().expect("the document digests");
    let spec = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage");
    document.generation += 1;
    let digest = document.digest().expect("the document digests");
    let later = AppliedSpec::validate_digested(&document, digest, &catalog, &[])
        .expect("the catalog holds the stage");
    let bed = bed(Some(spec), true, (2, 8), []);
    (bed, told, issued, (at_issue, word), later)
}

/// The final budget check includes time spent in the issue callback.
#[tokio::test]
async fn a_decision_its_stages_issue_call_outlasts_leaves_as_busy_and_gives_its_lease_up() {
    let (mut bed, told, at_issue, word) = waiting();
    assert_eq!(bed.submit(frame(1, 1)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    // The callback holds the turn after the lease is filed. A read that needs that turn
    // would wait for the callback the test must resume.
    bed.script.steps.lock().push_back(Step::At(BUDGET));
    word.send(()).expect("the stage waits for the case");
    let answer = bed.answer().await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 1);
    assert_eq!(bed.store.live(GATEWAY), 0);
    let (id, late) = (1 << 32 | 1, Some(ReleaseReason::LateDecision));
    assert_eq!(*told.lock(), [(id, None), (id, late)]);
    assert_eq!(bed.script.readers.lock().len(), 2);
}

/// Recheck the fence after issue. Releasing leadership lets a successor take over at once.
#[tokio::test]
async fn a_fence_closed_by_a_word_inside_a_stages_issue_call_stops_the_answer_and_its_lease() {
    let (mut bed, told, at_issue, word) = waiting();
    assert_eq!(bed.submit(frame(1, 1)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    assert!(bed.elector.release().expect("the release"));
    word.send(()).expect("the stage waits for the case");
    let answer = bed.answer().await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 0);
    assert_eq!(bed.store.live(GATEWAY), 0);
    let (id, abandoned) = (1 << 32 | 1, Some(ReleaseReason::Abandoned));
    assert_eq!(*told.lock(), [(id, None), (id, abandoned)]);
}

fn claimed_by(lease: &Lease) -> WorkerId {
    use crate::engine::sticky_sessions::SessionVerdict;
    let SessionVerdict::Claimed(worker) = lease.session_verdict else {
        let stated = lease.session_verdict;
        panic!("a new key's decision claims its worker: {stated:?}");
    };
    worker
}

/// Both late cases undo the pin so the profile can place the key again.
#[tokio::test]
async fn a_lease_given_up_for_its_budget_or_its_span_takes_its_keys_claim_back() {
    let (second, minute) = (Duration::from_secs(1), Duration::from_secs(60));
    // The budget expires with four seconds to dispatch, or the span falls below 1 ms first.
    let rows = [
        (second, second),
        (minute, DISPATCH_TTL - Duration::from_micros(500)),
    ];
    for (budget, last) in rows {
        let (mut bed, issued, (at_issue, word)) = keyed_waiting();
        assert_eq!(bed.submit(budgeted(keyed(1, 1_001), budget)), None);
        at_issue
            .recv_timeout(PATIENCE)
            .expect("the stage's issue call");
        bed.script.steps.lock().push_back(Step::At(last));
        word.send(()).expect("the stage waits for the case");
        let answer = bed.answer().await;
        assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival, "{last:?}");
        assert_eq!(bed.store.live(GATEWAY), 0);
        let first = issued.lock()[0];
        let claimed = claimed_by(&first);
        assert_eq!(
            pins_of(&bed.store, first.session),
            Some([WorkerId(0); 2]),
            "{last:?}: the claim on {claimed:?} goes with the lease"
        );
        assert_eq!(bed.submit_at(keyed(1, 1_002), GATEWAY, last), None);
        at_issue
            .recv_timeout(PATIENCE)
            .expect("the stage's issue call");
        word.send(()).expect("the stage waits for the case");
        let worker = picked(&bed.answer().await);
        let next = issued.lock()[1];
        assert_eq!((next.session, claimed_by(&next)), (first.session, worker));
        assert_eq!(
            pins_of(&bed.store, first.session),
            Some([worker, WorkerId(0)])
        );
    }
}

/// Fence loss, host give-up and dispatch expiry use `Abandoned`, which leaves the claim intact.
#[tokio::test]
async fn a_lease_given_up_for_the_fence_keeps_its_keys_claim() {
    let (mut bed, issued, (at_issue, word)) = keyed_waiting();
    assert_eq!(bed.submit(keyed(1, 1_001)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    assert!(bed.elector.release().expect("the release"));
    word.send(()).expect("the stage waits for the case");
    let answer = bed.answer().await;
    assert_eq!(busy(&answer), Reason::NotLeader);
    assert_eq!(bed.store.live(GATEWAY), 0);
    let first = issued.lock()[0];
    let claimed = claimed_by(&first);
    assert_eq!(
        pins_of(&bed.store, first.session),
        Some([claimed, WorkerId(0)])
    );
}

/// Give-up applies the queued gateway release first, leaving no lease to release again.
#[tokio::test]
async fn a_lease_another_hand_ended_is_told_nothing_at_the_give_up() {
    let (mut bed, told, at_issue, word) = waiting();
    assert_eq!(bed.submit(frame(1, 1)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    let id = LeaseId(1 << 32 | 1);
    let hand = Hand::new(GATEWAY);
    let gone = ReleaseReason::ClientGone;
    bed.store.hand(&hand, id, Said::Released(None, gone));
    bed.script.steps.lock().push_back(Step::At(BUDGET));
    word.send(()).expect("the stage waits for the case");
    let answer = bed.answer().await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(*told.lock(), [(id.0, None), (id.0, Some(gone))]);
    assert_eq!(bed.store.live(GATEWAY), 0);
}

/// As with a gateway release, the stage sees the give-up only if the new spec retained it.
#[tokio::test]
async fn a_lease_given_up_behind_a_reload_inside_its_decision_is_told_by_the_later_document() {
    let (id, late) = (1 << 32 | 1, Some(ReleaseReason::LateDecision));
    for kept in [true, false] {
        let (mut bed, told, _, (at_issue, word), same) = staged_with_later("random", false);
        assert_eq!(bed.submit(frame(1, 1)), None);
        at_issue
            .recv_timeout(PATIENCE)
            .expect("the stage's issue call");
        let later = if kept { same } else { preset("random", 2) };
        bed.store.apply(later).expect("a later generation");
        bed.script.steps.lock().push_back(Step::At(BUDGET));
        word.send(()).expect("the stage waits for the case");
        let answer = bed.answer().await;
        assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival, "{kept}");
        assert_eq!(bed.store.live(GATEWAY), 0, "{kept}");
        let mut heard = vec![(id, None)];
        if kept {
            heard.push((id, late));
        }
        assert_eq!(*told.lock(), heard, "kept: {kept}");
    }
}

/// On an empty queue the decider drains pending frames outside the decision.
#[tokio::test]
async fn a_stages_call_that_panics_as_a_decider_leaves_its_work_is_a_fault_it_outlives() {
    let (mut bed, told, at_issue, word) = waits(true);
    let ended = bed.deciders.ended();
    assert_eq!(bed.submit(frame(1, 1)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    // Hand the release during issue so the decider applies it as it stops working.
    let id = LeaseId(1 << 32 | 1);
    let hand = Hand::new(GATEWAY);
    let gone = Said::Released(None, ReleaseReason::ClientGone);
    bed.store.hand(&hand, id, gone);
    word.send(()).expect("the stage waits for the case");
    picked(&bed.answer().await);
    let (faults, waited) = (|| bed.store.lifecycle_faults(), Instant::now());
    while faults() == 0 && !*ended.borrow() {
        assert!(
            waited.elapsed() < PATIENCE,
            "the decider never left its work"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(!*ended.borrow(), "the decider's thread unwound");
    assert_eq!(faults(), 1);
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 0);
    assert_eq!(bed.store.live(GATEWAY), 0);
    assert_eq!(*told.lock(), [(id.0, None)]);
    assert_eq!(bed.submit(frame(2, 1)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    word.send(()).expect("the stage waits for the case");
    picked(&bed.answer().await);
}

/// A full or closed queue prevents dispatch. Abandon before the next decision reads counts.
#[tokio::test]
async fn a_lease_whose_answer_no_stream_took_is_given_up_where_it_is_dropped() {
    let (mut bed, told, at_issue, word) = waiting();
    let passed = || {
        at_issue
            .recv_timeout(PATIENCE)
            .expect("the stage's issue call");
        word.send(()).expect("the stage waits for the case");
    };
    let job = |bed: &Bed, id: u8, answers: &mpsc::Sender<wire::Decided>| Job {
        request: checked(frame(id, 1)),
        gateway: GATEWAY,
        received: bed.script.taken,
        answers: answers.clone(),
    };
    // The unread queue accepts the first answer, which keeps its lease.
    let (sender, answers) = mpsc::channel(1);
    for id in [1, 2] {
        assert!(bed.deciders.submit(job(&bed, id, &sender)).is_none());
        passed();
    }
    // A reply on the other stream proves this model's decider has processed both jobs.
    assert_eq!(bed.submit(frame(3, 1)), None);
    passed();
    picked(&bed.answer().await);
    let id = |count: u64| 1 << 32 | count;
    let abandoned = Some(ReleaseReason::Abandoned);
    let mut heard = vec![
        (id(1), None),
        (id(2), None),
        (id(2), abandoned),
        (id(3), None),
    ];
    assert_eq!(*told.lock(), heard);
    assert_eq!(bed.store.live(GATEWAY), 2);
    drop(answers);
    assert!(bed.deciders.submit(job(&bed, 4, &sender)).is_none());
    passed();
    assert_eq!(bed.submit(frame(5, 1)), None);
    passed();
    picked(&bed.answer().await);
    heard.extend([(id(4), None), (id(4), abandoned), (id(5), None)]);
    assert_eq!(*told.lock(), heard);
    assert_eq!(bed.store.live(GATEWAY), 3);
    let dropped = [&bed.counts.dropped_full, &bed.counts.dropped_gone];
    assert_eq!(dropped.map(|count| count.load(Ordering::Relaxed)), [1, 1]);
}

#[tokio::test]
async fn a_stages_panic_at_an_unsent_answers_give_up_is_a_fault_its_decider_outlives() {
    let (mut bed, told, at_issue, word) = waits(true);
    let ended = bed.deciders.ended();
    let (sender, answers) = mpsc::channel(1);
    drop(answers);
    let job = Job {
        request: checked(frame(1, 1)),
        gateway: GATEWAY,
        received: bed.script.taken,
        answers: sender,
    };
    assert!(bed.deciders.submit(job).is_none());
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    // Fill the ring behind the gateway release during issue. The unsent answer's hand
    // must apply that release in place, outside the decision.
    let id = LeaseId(1 << 32 | 1);
    let hand = Hand::new(GATEWAY);
    let gone = || Said::Released(None, ReleaseReason::ClientGone);
    bed.store.hand(&hand, id, gone());
    for _ in 1..MemoryStore::HANDOVER {
        bed.store.hand(&hand, LeaseId(0), gone());
    }
    word.send(()).expect("the stage waits for the case");
    let (faults, waited) = (|| bed.store.lifecycle_faults(), Instant::now());
    while faults() == 0 && !*ended.borrow() {
        assert!(
            waited.elapsed() < PATIENCE,
            "the decider never gave the lease up"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(!*ended.borrow(), "the decider's thread unwound");
    assert_eq!(faults(), 1);
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 0);
    assert_eq!(bed.store.live(GATEWAY), 0);
    assert_eq!(*told.lock(), [(id.0, None)]);
    assert_eq!(bed.submit(frame(2, 1)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    word.send(()).expect("the stage waits for the case");
    picked(&bed.answer().await);
}

/// Catching the first panic at the callback lets the hand enqueue the second release.
#[tokio::test]
async fn a_give_up_behind_another_leases_panic_at_a_full_ring_is_still_handed() {
    let (mut bed, told, at_issue, word) = waits(true);
    let ended = bed.deciders.ended();
    assert_eq!(bed.submit(frame(1, 1)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    word.send(()).expect("the stage waits for the case");
    picked(&bed.answer().await);
    assert_eq!(bed.store.live(GATEWAY), 1);
    let (sender, answers) = mpsc::channel(1);
    drop(answers);
    let job = Job {
        request: checked(frame(2, 1)),
        gateway: GATEWAY,
        received: bed.script.taken,
        answers: sender,
    };
    assert!(bed.deciders.submit(job).is_none());
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    let first = LeaseId(1 << 32 | 1);
    let hand = Hand::new(GATEWAY);
    let gone = || Said::Released(None, ReleaseReason::ClientGone);
    bed.store.hand(&hand, first, gone());
    for _ in 1..MemoryStore::HANDOVER {
        bed.store.hand(&hand, LeaseId(0), gone());
    }
    word.send(()).expect("the stage waits for the case");
    // The hand applies the first release in place. The decider takes the second after the hand.
    let (faults, waited) = (|| bed.store.lifecycle_faults(), Instant::now());
    while faults() < 2 && !*ended.borrow() {
        assert!(
            waited.elapsed() < PATIENCE,
            "the give-up was not handed behind the call that panicked"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(!*ended.borrow(), "the decider's thread unwound");
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 0);
    assert_eq!(bed.store.live(GATEWAY), 0);
    assert_eq!(*told.lock(), [(first.0, None), (first.0 + 1, None)]);
}

/// Give-up must take the turn itself. The next decision's look can skip a held turn.
#[test]
fn a_refused_answers_lease_is_off_its_file_when_its_give_up_returns() {
    let bed = bed(Some(preset("random", 1)), true, (1, 8), []);
    let mut decider = deciding(&bed);
    decider.working = Some(bed.store.at_work());
    let answer = decider.answer(checked(frame(1, 1)), GATEWAY, bed.script.taken);
    let leased = matches!(answer, wire::Decided::Decision { lease: Some(_), .. });
    assert!(leased, "the decision carries a lease");
    let live = || {
        thread::scope(|scope| {
            let read = scope.spawn(|| bed.store.live(GATEWAY));
            read.join().expect("the reading thread")
        })
    };
    assert_eq!(live(), 1);
    // Only the decider can apply here. Reading on another thread cannot flush the release.
    decider.unsent(GATEWAY, answer);
    assert_eq!(live(), 0, "the release waited for the decider's next take");
    assert_eq!(bed.counts.faults.load(Ordering::Relaxed), 0);
}

/// The dispatch span starts at the first read. The lease reports whole ms left at the last read.
#[tokio::test]
async fn a_slow_decisions_lease_says_what_is_left_of_its_span_and_none_left_is_no_answer() {
    let slow = |id: u8| budgeted(frame(id, 1), DISPATCH_TTL * 2);
    let (mut bed, told, at_issue, word) = waiting();
    let id = |count: u64| 1 << 32 | count;
    let first = DISPATCH_TTL - Duration::from_millis(1);
    assert_eq!(bed.submit(slow(1)), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    bed.script.steps.lock().push_back(Step::At(first));
    word.send(()).expect("the stage waits for the case");
    let answer = bed.answer().await;
    assert_eq!(lease_of(&answer).dispatch_ttl_ms, 1);
    let store: &MemoryStore = bed.store.as_ref();
    let filed = store.get(GATEWAY, LeaseId(id(1)));
    let filed = filed.expect("the lease is on file");
    assert_eq!(filed.dispatch_deadline, bed.script.taken + DISPATCH_TTL);
    // With budget left, 999 microseconds is still too little to hand off a lease.
    let second = first + DISPATCH_TTL - Duration::from_micros(999);
    assert_eq!(bed.submit_at(slow(2), GATEWAY, first), None);
    at_issue
        .recv_timeout(PATIENCE)
        .expect("the stage's issue call");
    bed.script.steps.lock().push_back(Step::At(second));
    word.send(()).expect("the stage waits for the case");
    let answer = bed.answer().await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 1);
    // A shed has no lease, so the same delay cannot exhaust a dispatch span.
    let third = second + DISPATCH_TTL - Duration::from_micros(999);
    let reads = [second, third].map(Step::At);
    bed.script.steps.lock().extend(reads);
    let wireless = constrained(slow(3), 0b010, None);
    assert_eq!(bed.submit_at(wireless, GATEWAY, second), None);
    let shed = declined(proto::ShedReason::NoEndpoints, "wires");
    assert_eq!(outcome(&bed.answer().await), &shed);
    assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 1);
    let late = (id(2), Some(ReleaseReason::LateDecision));
    assert_eq!(*told.lock(), [(id(1), None), (id(2), None), late]);
    assert_eq!(bed.store.live(GATEWAY), 1, "the first decision's lease");
}

#[tokio::test]
async fn the_engine_that_decided_is_told_of_a_lease_and_of_its_end_at_the_dispatch_deadline() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let id = |count: u64| 1 << 32 | count;
    for request in 1..=2 {
        bed.ask(frame(request, 1)).await;
    }
    let store: &MemoryStore = bed.store.as_ref();
    assert!(store.dispatched(
        GATEWAY,
        LeaseId(id(2)),
        Dispatch::default(),
        bed.script.taken
    ));
    assert_eq!(*told.lock(), [(id(1), None), (id(2), None)]);
    // The next decision past the deadline abandons only the undispatched lease.
    let late = DISPATCH_TTL + Duration::from_secs(1);
    bed.script.steps.lock().push_back(Step::At(late));
    assert_eq!(bed.submit_at(frame(3, 1), GATEWAY, late), None);
    bed.answer().await;
    let abandoned = (id(1), Some(ReleaseReason::Abandoned));
    assert_eq!(told.lock()[2..], [(id(3), None), abandoned]);
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.get(GATEWAY, LeaseId(id(1))), None);
    assert_eq!(store.live(GATEWAY), 2);
}
