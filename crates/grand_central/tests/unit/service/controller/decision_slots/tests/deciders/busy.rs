//! The budget checks at intake and handoff both require a whole microsecond.
//! Both report expiry as `BudgetGoneOnArrival`. Expiry at intake does not raise `outlasted`.

use super::*;

/// A zero budget on the wire means none. Leave 999 ns to test expiry in the queue.
#[tokio::test]
async fn a_frame_with_nothing_left_is_answered_and_no_stage_is_opened() {
    let rows = Arc::new(Mutex::new(Vec::new()));
    let kept = Arc::clone(&rows);
    let spec = picking("seen", move || -> Box<dyn Picker> {
        let rows = Arc::clone(&kept);
        Box::new(Seen { rows })
    });
    let spent = BUDGET - Duration::from_nanos(999);
    let steps = [spent, Duration::ZERO].map(Step::At);
    let mut bed = bed(Some(spec), true, (1, 8), steps);
    let answer = bed.ask(frame(1, 1)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert!(rows.lock().is_empty(), "no stage was opened");
    let answer = bed.ask(frame(2, 2)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(rows.lock().len(), 1);
}

#[tokio::test]
async fn a_request_whose_deciders_queue_is_full_comes_back_at_once() {
    let (reached, at_read) = std_mpsc::sync_channel(1);
    let (release, go) = std_mpsc::sync_channel(1);
    // No decider and no depth asked: one thread behind a queue of one.
    let spec = Some(preset("random", 1));
    let mut bed = bed(spec, true, (0, 0), [Step::Hold { reached, go }]);
    assert_eq!(bed.submit(frame(1, 1)), None);
    at_read
        .recv_timeout(PATIENCE)
        .expect("the decider took the first request");
    assert_eq!(bed.submit(frame(2, 2)), None, "the queue holds one");
    assert_eq!(bed.submit(frame(3, 3)), Some(Refused::Full));
    release.send(()).expect("the decider waits for the case");
    for id in [1, 2] {
        let answer = bed.answer().await;
        assert_eq!(answer.request_id, [id]);
        assert!(bed.workers.contains(&picked(&answer)));
    }
    assert_eq!(bed.ask(frame(4, 4)).await.request_id, [4]);
}

#[tokio::test]
async fn an_answer_its_streams_full_queue_does_not_take_is_dropped_and_the_decider_goes_on() {
    let mut bed = leading([]);
    let (sender, mut answers) = mpsc::channel(2);
    for id in 1..=3 {
        let job = Job {
            request: checked(frame(id, 1)),
            gateway: GATEWAY,
            received: bed.script.taken,
            answers: sender.clone(),
        };
        assert!(bed.deciders.submit(job).is_none());
    }
    // One decider handles a model in order, so answer four proves it processed the first three.
    assert_eq!(bed.ask(frame(4, 1)).await.request_id, [4]);
    for id in [1, 2] {
        let answer = answers.recv().await.expect("the queue held it");
        assert_eq!(answer.frame().request_id, [id]);
    }
    assert!(
        answers.try_recv().is_err(),
        "the third found the queue full"
    );
    let dropped = |counts: &DecideStats| {
        [&counts.dropped_full, &counts.dropped_gone].map(|count| count.load(Ordering::Relaxed))
    };
    assert_eq!(dropped(&bed.counts), [1, 0]);
    drop(answers);
    let job = Job {
        request: checked(frame(5, 1)),
        gateway: GATEWAY,
        received: bed.script.taken,
        answers: sender,
    };
    assert!(bed.deciders.submit(job).is_none());
    assert_eq!(bed.ask(frame(6, 1)).await.request_id, [6]);
    assert_eq!(dropped(&bed.counts), [1, 1]);
}

#[tokio::test]
async fn each_busy_is_counted_at_its_reason_and_a_decision_moves_no_count() {
    let steps = [
        Step::At(Duration::ZERO),
        Step::At(Duration::ZERO),
        Step::At(BUDGET),
        Step::Panic,
        Step::At(FENCED),
    ];
    let mut bed = bed(Some(preset("random", 1)), true, (1, 8), steps);
    let counted = |counts: &DecideStats| {
        counts
            .busy
            .each_ref()
            .map(|count| count.load(Ordering::Relaxed))
    };
    let answer = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(counted(&bed.counts), [0; 9]);
    assert_eq!(
        busy(&bed.ask(frame(2, 2)).await),
        Reason::BudgetGoneOnArrival
    );
    assert_eq!(busy(&bed.ask(frame(3, 3)).await), Reason::Unspecified);
    for id in [4, 5] {
        assert_eq!(busy(&bed.ask(frame(id, 1)).await), Reason::NotLeader);
    }
    assert_eq!(
        DecideStats::BUSY[3..5],
        ["budget_gone_on_arrival", "not_leader"]
    );
    assert_eq!(counted(&bed.counts), [1, 0, 0, 1, 2, 0, 0, 0, 0]);
    // The manually sized counter array must follow the wire enum's contiguous numbering.
    let places = i32::try_from(DecideStats::BUSY.len()).expect("a handful of reasons");
    assert!((0..places).all(|number| Reason::try_from(number).is_ok()));
    assert!(Reason::try_from(places).is_err());
}

#[tokio::test]
async fn a_budget_the_queue_used_up_is_busy_and_one_microsecond_of_it_is_a_decision() {
    let short = BUDGET - Duration::from_micros(1);
    let under = BUDGET - Duration::from_nanos(999);
    let steps = [short, short, BUDGET, under].map(Step::At);
    let mut bed = leading(steps);
    let answer = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&answer)));
    let answer = bed.ask(frame(2, 2)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!((answer.request_id.as_slice(), answer.term), (&[2][..], 1));
    let answer = bed.ask(frame(3, 3)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    // The two requests that arrive out of budget each need just one clock read.
    assert_eq!(bed.script.readers.lock().len(), 4);
}

#[tokio::test]
async fn a_replica_that_does_not_lead_says_so_before_it_reads_a_prompt_as_text() {
    let mut bed = bed(Some(preset("random", 1)), false, (2, 8), []);
    let mut text = frame(1, 1);
    text.facts
        .as_mut()
        .expect("the case's frame has facts")
        .prompt_text = b"a prompt".to_vec();
    assert_eq!(busy(&bed.ask(text).await), Reason::NotLeader);
    assert_eq!(bed.counts.texts.load(Ordering::Relaxed), 0);
}

/// A leader counts and rejects prompt text before the budget check.
#[tokio::test]
async fn a_prompt_as_text_whose_budget_is_gone_is_still_counted_as_a_text() {
    let mut bed = leading([Step::At(BUDGET)]);
    let mut text = frame(1, 1);
    text.facts
        .as_mut()
        .expect("the case's frame has facts")
        .prompt_text = b"a prompt".to_vec();
    assert_eq!(busy(&bed.ask(text).await), Reason::Unspecified);
    assert_eq!(bed.counts.texts.load(Ordering::Relaxed), 1);
    let answer = bed.ask(frame(2, 2)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
}

/// Handoff reuses the fence's clock read. Half the dispatch span isolates budget expiry.
#[tokio::test]
async fn a_decision_whose_budget_ended_while_it_was_made_leaves_as_busy_and_is_counted_apart() {
    let budget = DISPATCH_TTL / 2;
    let halved = |id, seed| budgeted(frame(id, seed), budget);
    let short = budget - Duration::from_micros(1);
    let under = budget - Duration::from_nanos(999);
    let steps = [
        Duration::ZERO,
        short,
        Duration::ZERO,
        under,
        Duration::ZERO,
        budget,
        budget,
    ]
    .map(Step::At);
    let mut bed = leading(steps);
    let answer = bed.ask(halved(1, 1)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 0);
    for (id, count) in [(2, 1), (3, 2)] {
        let answer = bed.ask(halved(id, 2)).await;
        assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
        assert_eq!((answer.request_id.as_slice(), answer.term), (&[id][..], 1));
        assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), count);
    }
    let answer = bed.ask(halved(4, 4)).await;
    assert_eq!(busy(&answer), Reason::BudgetGoneOnArrival);
    assert_eq!(bed.counts.outlasted.load(Ordering::Relaxed), 2);
    assert_eq!(bed.script.readers.lock().len(), 7);
}

/// The first lead starts over an empty store, leaving the list unproven.
/// Workers register after the take.
fn unproven(steps: impl IntoIterator<Item = Step>) -> Bed {
    let journaled = journaled_at(&LeasePlace::Process, 0, 2);
    // The election reports the take before the term and opening.
    journaled.0.lead_taken(1, true);
    journaled.0.lead_opened(Instant::now());
    bed_over(journaled, Some(preset("random", 1)), true, (2, 8), steps)
}

/// The leader still ends the first ask's undispatched lease before answering the retry `Busy`.
#[tokio::test]
async fn a_leader_that_holds_a_watch_for_its_unproven_list_answers_busy_until_it_is_proven() {
    let mut bed = unproven([]);
    let unspecified = |bed: &Bed| bed.counts.busy[0].load(Ordering::Relaxed);
    let answer = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert!(bed.store.holds_watch(bed.script.taken));
    for id in [2, 3] {
        let answer = bed.ask(frame(id, 1)).await;
        assert_eq!(busy(&answer), Reason::Unspecified);
        assert_eq!((answer.request_id.as_slice(), answer.term), (&[id][..], 1));
    }
    assert_eq!((unspecified(&bed), bed.store.live(GATEWAY)), (2, 1));
    let answer = bed.ask(again(frame(1, 1))).await;
    assert_eq!(busy(&answer), Reason::Unspecified);
    assert_eq!((asked_again(&bed), bed.store.live(GATEWAY)), ([0, 1], 0));
    bed.store.list_proven();
    let answer = bed.ask(frame(4, 1)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!((unspecified(&bed), bed.store.live(GATEWAY)), (3, 1));
}

/// Each decider checks the bound at intake without changing the stored word.
#[tokio::test]
async fn an_ask_taken_at_the_bound_of_an_unproven_list_is_decided_and_nothing_turned_the_word() {
    let minute = Duration::from_secs(60);
    let bound = MemoryStore::UNPROVEN_FOR;
    let mut bed = unproven([Step::At(minute), Step::At(bound)]);
    assert!(bed.store.holds_watch(bed.script.taken));
    assert_eq!(bed.submit_at(frame(1, 1), GATEWAY, minute), None);
    assert_eq!(busy(&bed.answer().await), Reason::Unspecified);
    assert_eq!(bed.submit_at(frame(2, 1), GATEWAY, bound), None);
    let answer = bed.answer().await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert!(bed.store.decides_nothing(bed.script.taken + minute));
}

/// The leadership check comes first. Reacquiring leadership proves no row.
#[tokio::test]
async fn a_lead_that_ends_under_the_hold_keeps_the_word_across_the_next_take() {
    let mut bed = unproven([]);
    assert!(bed.store.holds_watch(bed.script.taken));
    assert!(bed.elector.release().expect("the release"));
    assert_eq!(busy(&bed.ask(frame(1, 1)).await), Reason::NotLeader);
    let tick = bed.elector.tick(bed.script.taken).expect("the take");
    assert_eq!(tick, TickOutcome::Acquired { term: 2 });
    bed.store.lead_taken(2, true);
    bed.store.set_term(2);
    let answer = bed.ask(frame(2, 1)).await;
    assert_eq!((busy(&answer), answer.term), (Reason::Unspecified, 2));
    bed.store.list_proven();
    let answer = bed.ask(frame(3, 1)).await;
    assert_eq!(answer.term, 2);
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(bed.counts.busy[0].load(Ordering::Relaxed), 1);
}

const UNSERVED: &str = "model-b";

/// No watch is held. The worker may still register, so neither a shed nor a cause is counted.
#[tokio::test]
async fn a_leader_with_an_unproven_list_answers_busy_where_a_model_has_no_worker_yet() {
    let mut bed = unproven([]);
    let unspecified = |bed: &Bed| bed.counts.busy[0].load(Ordering::Relaxed);
    let answer = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    let asks = [
        frame_for(UNSERVED, 2, 1),
        phased(frame_for(UNSERVED, 3, 1), proto::Phase::Prefill),
    ];
    for (id, ask) in (2..).zip(asks) {
        let answer = bed.ask(ask).await;
        assert_eq!(busy(&answer), Reason::Unspecified, "request {id}");
        assert_eq!((answer.request_id.as_slice(), answer.term), (&[id][..], 1));
    }
    assert_eq!(unspecified(&bed), 2);
    assert_eq!(bed.counts.awaited.load(Ordering::Relaxed), 0);
    assert!(sheds(&bed.store).is_empty(), "no shed left");
    assert!(!bed.store.decides_nothing(bed.script.taken));
    let answer = bed.ask(frame(4, 1)).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    let (store, objects) = (&bed.store, &bed.reads.objects);
    let late = ready(
        store,
        objects,
        "b0",
        UNSERVED,
        Role::Single,
        WireModes::NONE,
    );
    let answer = bed.ask(frame_for(UNSERVED, 5, 1)).await;
    assert_eq!(picked(&answer), late);
    assert_eq!(unspecified(&bed), 2);
}

/// The engine counts the shed under `NoEndpoints` with no stage once proven or at the bound.
#[tokio::test]
async fn a_model_nobody_serves_is_shed_once_an_unproven_list_is_proven_and_at_its_bound() {
    let none = declined(proto::ShedReason::NoEndpoints, "none");
    let mut bed = unproven([]);
    assert_eq!(
        busy(&bed.ask(frame_for(UNSERVED, 1, 1)).await),
        Reason::Unspecified
    );
    bed.store.list_proven();
    let answer = bed.ask(frame_for(UNSERVED, 2, 1)).await;
    assert_eq!(*outcome(&answer), none);
    assert_eq!(sheds(&bed.store).len(), 1);
    // Each of these requests reads the clock at intake and handoff.
    let minute = Duration::from_secs(60);
    let bound = MemoryStore::UNPROVEN_FOR;
    let mut bed = unproven([minute, minute, bound, bound].map(Step::At));
    assert_eq!(
        bed.submit_at(frame_for(UNSERVED, 3, 1), GATEWAY, minute),
        None
    );
    assert_eq!(busy(&bed.answer().await), Reason::Unspecified);
    assert_eq!(
        bed.submit_at(frame_for(UNSERVED, 4, 1), GATEWAY, bound),
        None
    );
    assert_eq!(*outcome(&bed.answer().await), none);
    assert_eq!(bed.counts.busy[0].load(Ordering::Relaxed), 1);
}

/// A named stage had workers to judge, so the healthy filter's shed still counts here.
#[tokio::test]
async fn a_shed_that_names_a_stage_stands_under_an_unproven_list() {
    let mut bed = unproven([]);
    for worker in bed.workers.clone() {
        set_status(&bed, worker, WorkerStatus::NotReady);
    }
    let answer = bed.ask(frame(1, 1)).await;
    let unready = declined(proto::ShedReason::NoEndpoints, "healthy");
    assert_eq!(*outcome(&answer), unready);
    assert_eq!(bed.counts.busy[0].load(Ordering::Relaxed), 0);
    assert_eq!(sheds(&bed.store).len(), 1);
}
