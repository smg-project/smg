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

#[tokio::test]
async fn deciders_restarted_on_one_store_record_sync_cross_file_asked_again_on_new_counters() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let other = foreign_model(&mut bed).await;
    // Issue both leases on the original pool, then drop it and await its decider threads' exit.
    let first = lease_of(&bed.ask(frame_for(other, 10, 1)).await).id;
    let second = lease_of(&bed.ask(frame_for(other, 10, 1)).await).id;

    let mut old_ended = bed.deciders.ended();
    let old_counts = Arc::clone(&bed.counts);
    let mut reads2 = bed.reads.clone();
    reads2.counts = Arc::new(DecideStats::default());
    let slots2 = DecisionSlots::start(2, 8, &reads2).expect("second deciders on one store");
    bed.counts = Arc::clone(&reads2.counts);
    bed.deciders = slots2;
    bed.reads = reads2;
    assert!(timeout(PATIENCE, old_ended.changed())
        .await
        .expect("old decider threads exit within patience")
        .is_err());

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
async fn a_stale_marked_ask_leaves_a_newer_foreign_lease_standing() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let other = foreign_model(&mut bed).await;

    // Issue a newer lease on the foreign decider at t = 1 ms and wait until both deciders have
    // left `at_work` and entered their watches (after `looked()` released the foreign turn).
    bed.script
        .steps
        .lock()
        .push_back(Step::At(Duration::from_millis(1)));
    let newer = LeaseId(lease_of(&bed.ask(frame_for(other, 10, 1)).await).id);
    assert_eq!(
        bed.store
            .get(GATEWAY, newer)
            .expect("newer lease")
            .issued_at,
        bed.script.taken + Duration::from_millis(1)
    );
    settled(|| bed.store.working() == 0 && bed.store.watches() == 2).await;

    // A stale marked ask received at t = 0 (< 1 ms) must not revoke the newer foreign lease.
    assert_eq!(
        bed.submit_at(again(frame(10, 1)), GATEWAY, Duration::ZERO),
        None
    );
    let _ = lease_of(&bed.answer().await).id;
    assert!(bed.store.get(GATEWAY, newer).is_some());
    assert_eq!(asked_again(&bed), [1, 0]);

    // A fresh marked ask received at t = 2 ms (>= 1 ms) abandons the foreign lease.
    bed.script
        .steps
        .lock()
        .push_back(Step::At(Duration::from_millis(2)));
    assert_eq!(
        bed.submit_at(again(frame(10, 1)), GATEWAY, Duration::from_millis(2)),
        None
    );
    let _ = lease_of(&bed.answer().await).id;
    assert_eq!(bed.store.get(GATEWAY, newer), None);
    assert_eq!(asked_again(&bed), [1, 1]);
}
