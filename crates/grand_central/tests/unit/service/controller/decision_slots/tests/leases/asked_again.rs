use super::*;

#[tokio::test]
async fn a_request_asked_again_ends_the_lease_its_first_ask_was_issued() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let first = lease_of(&bed.ask(frame(1, 1)).await).id;
    let second = lease_of(&bed.ask(frame(2, 1)).await).id;
    let repeat = lease_of(&bed.ask(again(frame(1, 1))).await).id;
    assert_ne!(repeat, first);
    assert_ne!(repeat, second);
    let abandoned = (first, Some(ReleaseReason::Abandoned));
    assert_eq!(
        *told.lock(),
        [(first, None), (second, None), abandoned, (repeat, None)]
    );
    let store: &MemoryStore = bed.store.as_ref();
    assert_eq!(store.get(GATEWAY, LeaseId(first)), None);
    assert_eq!(store.live(GATEWAY), 2, "another request's and the repeat's");
    assert_eq!(asked_again(&bed), [0, 1]);
}

#[tokio::test]
async fn a_request_sent_twice_without_the_word_is_issued_two_leases() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let first = lease_of(&bed.ask(frame(1, 1)).await).id;
    let second = lease_of(&bed.ask(frame(1, 1)).await).id;
    assert_ne!(first, second);
    assert_eq!(*told.lock(), [(first, None), (second, None)]);
    assert_eq!(bed.store.live(GATEWAY), 2);
    assert_eq!(asked_again(&bed), [0, 0]);
}

#[tokio::test]
async fn a_request_asked_again_ends_no_lease_that_was_dispatched() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let first = lease_of(&bed.ask(frame(1, 1)).await).id;
    let store: &MemoryStore = bed.store.as_ref();
    assert!(store.dispatched(
        GATEWAY,
        LeaseId(first),
        Dispatch::default(),
        bed.script.taken
    ));
    let second = lease_of(&bed.ask(again(frame(1, 1))).await).id;
    let third = lease_of(&bed.ask(again(frame(9, 1))).await).id;
    assert_eq!(*told.lock(), [(first, None), (second, None), (third, None)]);
    assert_eq!(bed.store.live(GATEWAY), 3);
    assert_eq!(asked_again(&bed), [2, 0]);
}

#[tokio::test]
async fn a_request_asked_again_ends_no_lease_of_another_gateway() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let first = lease_of(&bed.ask(frame(1, 1)).await).id;
    let repeat = again(frame(1, 1));
    assert_eq!(bed.submit_at(repeat, OTHER, Duration::ZERO), None);
    let second = lease_of(&bed.answer().await).id;
    assert_ne!(first, second);
    assert_eq!(*told.lock(), [(first, None), (second, None)]);
    assert_eq!((bed.store.live(GATEWAY), bed.store.live(OTHER)), (1, 1));
    assert_eq!(asked_again(&bed), [1, 0]);
}

#[tokio::test]
async fn a_request_asked_again_past_its_budget_ends_its_earlier_lease_all_the_same() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let id = |count: u64| 1 << 32 | count;
    bed.ask(frame(1, 1)).await;
    let (budget, read) = (Duration::from_millis(1), Duration::from_millis(2));
    bed.script.steps.lock().push_back(Step::At(read));
    let answer = bed.ask(budgeted(again(frame(1, 1)), budget)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    let abandoned = (id(1), Some(ReleaseReason::Abandoned));
    assert_eq!(*told.lock(), [(id(1), None), abandoned]);
    assert_eq!(bed.store.live(GATEWAY), 0);
    assert_eq!(asked_again(&bed), [0, 1]);
}

#[tokio::test]
async fn a_dispatch_handed_ahead_of_a_request_asked_again_is_applied_first() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (1, 8), []);
    let id = |count: u64| 1 << 32 | count;
    bed.ask(frame(1, 1)).await;
    // The repeat's decider is held at its first read of the clock: it
    // has the job at hand, so a frame handed now is left to it.
    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    let hold = Step::Hold { reached, go: word };
    bed.script.steps.lock().push_back(hold);
    assert_eq!(bed.submit(again(frame(1, 1))), None);
    held.recv_timeout(PATIENCE)
        .expect("the decider reads the clock");
    let hand = Hand::new(GATEWAY);
    let dispatched = Said::Dispatched(Dispatch::default(), bed.script.taken);
    bed.store.hand(&hand, LeaseId(id(1)), dispatched);
    go.send(()).expect("the decider holds the other end");
    bed.answer().await;
    assert_eq!(*told.lock(), [(id(1), None), (id(2), None)]);
    assert_eq!(
        bed.store.live(GATEWAY),
        2,
        "the dispatched lease and the repeat's"
    );
    assert_eq!(asked_again(&bed), [1, 0]);
}

async fn foreign_model(bed: &mut Bed) -> &'static str {
    let probe = lease_of(&bed.ask(frame(250, 1)).await).id;
    let own = bed.store.file_of(LeaseId(probe));
    for candidate in [
        "model-b", "model-c", "model-d", "model-e", "model-f", "model-g",
    ] {
        ready(
            &bed.store,
            &bed.reads.objects,
            candidate,
            candidate,
            Role::Single,
            WireModes::NONE,
        );
        let id = lease_of(&bed.ask(frame_for(candidate, 251, 1)).await).id;
        if bed.store.file_of(LeaseId(id)) != own {
            return candidate;
        }
    }
    panic!("a candidate model lands on the foreign decider");
}

/// Waits for the deciders' threads to end: none of them looks at its file again.
async fn deciders_end(deciders: DecisionSlots) {
    let mut ended = deciders.ended();
    drop(deciders);
    let left = timeout(PATIENCE, ended.changed()).await;
    assert!(left.expect("the threads end in time").is_err());
}

/// The bed's deciders end and new ones start over its store. A new one takes its file's turn from
/// its first job on.
async fn deciders_replaced(bed: &mut Bed, counts: Arc<DecideStats>) {
    let reads = Reads {
        counts: Arc::clone(&counts),
        ..bed.reads.clone()
    };
    let new = DecisionSlots::start(2, 8, &reads).expect("second deciders on one store");
    let old = mem::replace(&mut bed.deciders, new);
    (bed.reads, bed.counts) = (reads, counts);
    deciders_end(old).await;
}

fn received_at(bed: &Bed, frame: proto::DecideRequest, at: Duration) {
    bed.script.steps.lock().push_back(Step::At(at));
    assert_eq!(bed.submit_at(frame, GATEWAY, at), None);
}

#[tokio::test]
async fn deciders_restarted_on_one_store_record_sync_cross_file_asked_again_on_new_counters() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let other = foreign_model(&mut bed).await;
    let first = lease_of(&bed.ask(frame_for(other, 10, 1)).await).id;
    let second = lease_of(&bed.ask(frame_for(other, 10, 1)).await).id;

    let old_counts = Arc::clone(&bed.counts);
    deciders_replaced(&mut bed, Arc::default()).await;

    let _ = lease_of(&bed.ask(again(frame(10, 1))).await).id;
    assert_eq!(bed.store.get(GATEWAY, LeaseId(first)), None);
    assert_eq!(bed.store.get(GATEWAY, LeaseId(second)), None);
    assert_eq!(asked_again(&bed), [0, 1]);
    assert_eq!(
        [0, 1].map(|i| old_counts.count(DecideCounter::AskedAgain(i))),
        [0, 0]
    );
}

#[tokio::test]
async fn a_retry_ends_the_lease_of_an_earlier_ask_decided_after_the_retry_was_received() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let other = foreign_model(&mut bed).await;

    // The first ask waited in its decider's queue: it is decided 2 ms in, the retry of it was
    // received 1 ms in, on the other decider.
    let decided = Duration::from_millis(2);
    bed.script.steps.lock().push_back(Step::At(decided));
    let first = LeaseId(lease_of(&bed.ask(frame_for(other, 10, 1)).await).id);
    let on_file = bed
        .store
        .get(GATEWAY, first)
        .expect("the first ask's lease");
    assert_eq!(on_file.issued_at, bed.script.taken + decided);
    let counts = Arc::clone(&bed.counts);
    deciders_replaced(&mut bed, counts).await;

    let live = bed.store.live(GATEWAY);
    let retry = again(frame(10, 1));
    assert_eq!(
        bed.submit_at(retry, GATEWAY, Duration::from_millis(1)),
        None
    );
    let _ = lease_of(&bed.answer().await);
    assert_eq!(bed.store.get(GATEWAY, first), None);
    assert_eq!(
        bed.store.live(GATEWAY),
        live,
        "the retry's lease for the first"
    );
    assert_eq!(asked_again(&bed), [0, 1]);
}

#[tokio::test]
async fn an_ask_run_after_a_later_one_leaves_its_lease_standing_and_places_nothing() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let other = foreign_model(&mut bed).await;

    let later = again(frame_for(other, 10, 1));
    received_at(&bed, later, Duration::from_millis(2));
    let newer = LeaseId(lease_of(&bed.answer().await).id);
    let counts = Arc::clone(&bed.counts);
    deciders_replaced(&mut bed, counts).await;

    let live = bed.store.live(GATEWAY);
    let late = again(frame(10, 1));
    assert_eq!(bed.submit_at(late, GATEWAY, Duration::from_millis(1)), None);
    assert_eq!(busy(&bed.answer().await), Reason::Unspecified);
    assert!(bed.store.get(GATEWAY, newer).is_some());
    assert_eq!(bed.store.live(GATEWAY), live, "no second lease");
    assert_eq!(asked_again(&bed), [2, 0]);

    received_at(&bed, again(frame(10, 1)), Duration::from_millis(3));
    let _ = lease_of(&bed.answer().await);
    assert_eq!(bed.store.get(GATEWAY, newer), None);
    assert_eq!(bed.store.live(GATEWAY), live);
    assert_eq!(asked_again(&bed), [2, 1]);
}

/// Holds the decider that takes the next job: a word that it is held, and the word that lets it go.
fn held_decider(bed: &Bed) -> (std_mpsc::Receiver<()>, std_mpsc::SyncSender<()>) {
    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    let step = Step::Hold { reached, go: word };
    bed.script.steps.lock().push_back(step);
    (held, go)
}

#[tokio::test]
async fn a_marked_ask_behind_a_held_decider_spares_the_lease_a_later_unmarked_one_got() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let other = foreign_model(&mut bed).await;
    let counts = Arc::clone(&bed.counts);
    deciders_replaced(&mut bed, counts).await;
    let ms = Duration::from_millis;

    // The first marked ask waits behind a held decider.
    let (held, go) = held_decider(&bed);
    assert_eq!(bed.submit(frame(200, 1)), None);
    held.recv_timeout(PATIENCE).expect("one decider is held");
    assert_eq!(bed.submit_at(again(frame(10, 1)), GATEWAY, ms(1)), None);

    // The later asks are for the other decider's model. They run on a second pool that ends ahead of
    // the first ask's scan: the idle look of a live thread could hold the turn the scan tries.
    let beside = DecisionSlots::start(2, 1, &bed.reads).expect("second deciders on one store");
    let behind = mem::replace(&mut bed.deciders, beside);

    // The next marked ask meets a full queue: `Busy`, read by no decider.
    let (held, other_go) = held_decider(&bed);
    assert_eq!(bed.submit(frame_for(other, 201, 1)), None);
    held.recv_timeout(PATIENCE).expect("the other is held");
    assert_eq!(bed.submit(frame_for(other, 202, 1)), None);
    let refused = bed.submit_at(again(frame_for(other, 10, 1)), GATEWAY, ms(2));
    assert!(matches!(refused, Some(Refused::Full)));
    other_go.send(()).expect("the other goes on");
    for _ in 0..2 {
        let _ = lease_of(&bed.answer().await);
    }

    // The last goes out without the mark and is answered.
    received_at(&bed, frame_for(other, 10, 1), ms(3));
    let answered = LeaseId(lease_of(&bed.answer().await).id);
    let beside = mem::replace(&mut bed.deciders, behind);
    deciders_end(beside).await;
    assert_eq!(bed.store.working(), 1, "the held decider alone");
    let live = bed.store.live(GATEWAY);

    go.send(()).expect("the first goes on");
    let _ = lease_of(&bed.answer().await);
    assert_eq!(busy(&bed.answer().await), Reason::Unspecified);
    assert_eq!(
        bed.store.live(GATEWAY),
        live + 1,
        "the lease of the ask ahead"
    );
    let hand = Hand::new(GATEWAY);
    let sent = Said::Dispatched(Dispatch::default(), bed.script.taken + ms(4));
    bed.store.hand(&hand, answered, sent);
    bed.store.hand_back(hand);
    let lease = bed
        .store
        .get(GATEWAY, answered)
        .expect("the answered lease");
    assert!(matches!(lease.state, LeaseState::Dispatched { .. }));
}
