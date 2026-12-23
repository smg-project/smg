use super::*;
use crate::service::controller::decision_slots::ABANDON_RETRY_AFTER_MICROS;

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

fn busy_retry_after(answer: &proto::DecideAnswer) -> (Reason, u32) {
    match &answer.answer {
        Some(Answer::Busy(busy)) => (busy.reason(), busy.retry_after_micros),
        other => panic!("a Busy: {other:?}"),
    }
}

#[tokio::test]
async fn a_request_asked_again_past_its_budget_defers_busy_foreign_cleanup_and_reports_budget_gone()
{
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let other = foreign_model(&mut bed).await;
    let first = lease_of(&bed.ask(frame_for(other, 1, 1)).await).id;

    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    bed.script
        .steps
        .lock()
        .push_back(Step::Hold { reached, go: word });
    assert_eq!(bed.submit(frame_for(other, 50, 1)), None);
    held.recv_timeout(PATIENCE)
        .expect("foreign decider holds work");

    let (budget, read) = (Duration::from_millis(1), Duration::from_millis(2));
    bed.script.steps.lock().push_back(Step::At(read));
    let answer = bed.ask(budgeted(again(frame(1, 1)), budget)).await;
    assert_eq!(busy_retry_after(&answer), (Reason::BudgetGoneOnArrival, 0));
    assert!(bed.store.abandon_pending(GATEWAY, &[1]));

    let concurrent = bed.ask(frame(1, 1)).await;
    assert_eq!(
        busy_retry_after(&concurrent),
        (Reason::Unspecified, ABANDON_RETRY_AFTER_MICROS)
    );

    go.send(()).expect("release foreign decider");
    let _ = bed.answer().await;
    settled(|| !bed.store.abandon_pending(GATEWAY, &[1])).await;
    assert_eq!(bed.store.get(GATEWAY, LeaseId(first)), None);
    assert_eq!(asked_again(&bed), [0, 1]);

    let second = lease_of(&bed.ask(frame_for(other, 2, 1)).await).id;
    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    bed.script
        .steps
        .lock()
        .push_back(Step::Hold { reached, go: word });
    assert_eq!(bed.submit(frame_for(other, 51, 1)), None);
    held.recv_timeout(PATIENCE)
        .expect("foreign decider holds work");
    let deferred = bed.ask(again(frame(2, 1))).await;
    assert_eq!(
        busy_retry_after(&deferred),
        (Reason::Unspecified, ABANDON_RETRY_AFTER_MICROS)
    );
    go.send(()).expect("release foreign decider");
    let _ = bed.answer().await;
    settled(|| !bed.store.abandon_pending(GATEWAY, &[2])).await;
    assert_eq!(bed.store.get(GATEWAY, LeaseId(second)), None);
    assert_eq!(asked_again(&bed), [0, 2]);
}

#[tokio::test]
async fn a_delayed_retry_carries_submitted_gen_and_skips_unrelated_busy_foreign_shard() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 8), []);
    let other = foreign_model(&mut bed).await;
    let _unrelated = lease_of(&bed.ask(frame_for(other, 77, 1)).await).id;

    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    bed.script
        .steps
        .lock()
        .push_back(Step::Hold { reached, go: word });
    assert_eq!(bed.submit(frame_for(other, 78, 1)), None);
    held.recv_timeout(PATIENCE)
        .expect("foreign decider holds work");

    let answer = bed.ask(again(frame(2, 1))).await;
    let _ = lease_of(&answer);
    assert_eq!(asked_again(&bed), [1, 0]);
    go.send(()).expect("release foreign decider");
    let _ = bed.answer().await;

    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    bed.script
        .steps
        .lock()
        .push_back(Step::Hold { reached, go: word });
    assert_eq!(bed.submit(again(frame(3, 1))), None);
    held.recv_timeout(PATIENCE)
        .expect("own decider paused with gen 1");

    bed.store.apply(hearing(&told, 2)).expect("apply gen 2");
    let gen2_ans = bed.ask(frame_for(other, 3, 1)).await;
    let gen2 = lease_of(&gen2_ans);
    assert_eq!(gen2.generation, 2);

    settled(|| bed.store.working() == 1).await;
    go.send(()).expect("resume delayed gen-1 retry");
    let delayed = bed.answer().await;
    assert_eq!(
        busy_retry_after(&delayed),
        (Reason::Unspecified, ABANDON_RETRY_AFTER_MICROS)
    );
    assert!(bed.store.get(GATEWAY, LeaseId(gen2.id)).is_some());
    assert_eq!(asked_again(&bed), [2, 0]);

    let gen2_match_ans = bed.ask(frame_for(other, 4, 1)).await;
    let gen2_match = lease_of(&gen2_match_ans);
    assert_eq!(gen2_match.generation, 2);
    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    bed.script
        .steps
        .lock()
        .push_back(Step::Hold { reached, go: word });
    assert_eq!(bed.submit(again(frame(4, 1))), None);
    held.recv_timeout(PATIENCE)
        .expect("own decider paused with gen 2");
    bed.store.apply(hearing(&told, 3)).expect("apply gen 3");
    settled(|| bed.store.working() == 1).await;
    go.send(()).expect("resume gen-2 retry");
    let replaced_ans = bed.answer().await;
    let replaced = lease_of(&replaced_ans);
    assert_eq!(replaced.generation, 3);
    assert_eq!(bed.store.get(GATEWAY, LeaseId(gen2_match.id)), None);
    assert_eq!(asked_again(&bed), [2, 1]);

    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    bed.script
        .steps
        .lock()
        .push_back(Step::Hold { reached, go: word });
    assert_eq!(bed.submit(again(frame(5, 1))), None);
    held.recv_timeout(PATIENCE)
        .expect("own decider paused at gen 3 with earlier submit seq");

    let same_gen_ans = bed.ask(frame_for(other, 5, 1)).await;
    let same_gen = lease_of(&same_gen_ans);
    assert_eq!(same_gen.generation, 3);

    settled(|| bed.store.working() == 1).await;
    go.send(()).expect("resume delayed same-gen retry");
    let delayed_same = bed.answer().await;
    assert_eq!(
        busy_retry_after(&delayed_same),
        (Reason::Unspecified, ABANDON_RETRY_AFTER_MICROS)
    );
    assert!(bed.store.get(GATEWAY, LeaseId(same_gen.id)).is_some());
    assert!(bed.store.dispatched(
        GATEWAY,
        LeaseId(same_gen.id),
        Dispatch::default(),
        bed.deciders.now(),
    ));
    assert_eq!(asked_again(&bed), [3, 1]);
}

fn frame_with_id(model: &str, id: &[u8]) -> proto::DecideRequest {
    let mut req = frame_for(model, 1, 1);
    req.request_id = id.to_vec();
    req
}

#[tokio::test]
async fn an_unmarked_ticket_retry_after_overflow_waits_for_original_lease_cleanup() {
    let told = Arc::new(Mutex::new(Vec::new()));
    let mut bed = bed(Some(hearing(&told, 1)), true, (2, 16), []);
    let other = foreign_model(&mut bed).await;

    let mut queued = Vec::new();
    for idx in 0_u32..256 {
        let id = idx.to_le_bytes();
        queued.push(lease_of(&bed.ask(frame_with_id(other, &id)).await).id);
    }
    let overflow_id = 999_u32.to_le_bytes();
    let overflow_first = lease_of(&bed.ask(frame_with_id(other, &overflow_id)).await).id;

    let (reached, held) = std_mpsc::sync_channel(1);
    let (go, word) = std_mpsc::sync_channel(1);
    bed.script
        .steps
        .lock()
        .push_back(Step::Hold { reached, go: word });
    assert_eq!(bed.submit(frame_for(other, 249, 1)), None);
    held.recv_timeout(PATIENCE)
        .expect("foreign decider holds work");

    for idx in 0_u32..256 {
        let id = idx.to_le_bytes();
        let ans = bed.ask(again(frame_with_id(MODEL, &id))).await;
        assert_eq!(
            busy_retry_after(&ans),
            (Reason::Unspecified, ABANDON_RETRY_AFTER_MICROS)
        );
    }
    let overflow_marked = bed.ask(again(frame_with_id(MODEL, &overflow_id))).await;
    assert_eq!(
        busy_retry_after(&overflow_marked),
        (Reason::Unspecified, ABANDON_RETRY_AFTER_MICROS)
    );

    let unmarked_while_busy = bed.ask(frame_with_id(MODEL, &overflow_id)).await;
    assert_eq!(
        busy_retry_after(&unmarked_while_busy),
        (Reason::Unspecified, ABANDON_RETRY_AFTER_MICROS)
    );

    go.send(()).expect("release foreign decider");
    let _ = bed.answer().await;
    settled(|| !bed.store.abandon_pending(GATEWAY, &overflow_id)).await;
    assert_eq!(bed.store.get(GATEWAY, LeaseId(overflow_first)), None);
    for id in queued {
        assert_eq!(bed.store.get(GATEWAY, LeaseId(id)), None);
    }

    let replacement = lease_of(&bed.ask(frame_with_id(MODEL, &overflow_id)).await).id;
    assert_ne!(replacement, overflow_first);
    assert!(bed.store.get(GATEWAY, LeaseId(replacement)).is_some());
    assert_eq!(asked_again(&bed), [0, 257]);
}
