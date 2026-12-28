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

fn unproven(steps: impl IntoIterator<Item = Step>) -> Bed {
    let journaled = journaled_at(&LeasePlace::Process, 0, 2);
    journaled.0.lead_taken(1, true);
    journaled.0.lead_opened(Instant::now());
    bed_over(journaled, Some(preset("random", 1)), true, (2, 8), steps)
}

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

#[tokio::test]
async fn a_shard_refuses_when_its_measured_backlog_would_outlast_a_requests_budget() {
    let (reached, at_read) = std_mpsc::sync_channel(1);
    let (release, go) = std_mpsc::sync_channel(1);
    let steps = [
        Step::At(Duration::ZERO),
        Step::At(Duration::from_millis(1)),
        Step::Hold { reached, go },
    ];
    let mut bed = bed(Some(preset("random", 1)), true, (1, 8), steps);
    let first = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&first)));
    let at = Duration::from_millis(1);
    assert_eq!(bed.submit_at(frame(2, 2), GATEWAY, at), None);
    at_read
        .recv_timeout(PATIENCE)
        .expect("the decider took the second request");
    assert_eq!(
        bed.submit_at(budgeted(frame(3, 3), Duration::from_millis(4)), GATEWAY, at),
        Some(Refused::Full)
    );
    assert_eq!(
        bed.submit_at(
            budgeted(frame(4, 4), Duration::from_micros(4_001)),
            GATEWAY,
            at,
        ),
        None
    );
    assert_eq!(
        bed.submit_at(budgeted(frame(5, 5), Duration::from_millis(6)), GATEWAY, at),
        Some(Refused::Full)
    );
    assert_eq!(
        bed.submit_at(
            budgeted(frame(6, 6), Duration::from_millis(10)),
            GATEWAY,
            at,
        ),
        None
    );
    release.send(()).expect("the decider waits for the case");
    for id in [2, 4, 6] {
        let answer = bed.answer().await;
        assert_eq!(answer.request_id, [id]);
        assert!(bed.workers.contains(&picked(&answer)));
    }
    let slow = [Step::At(Duration::ZERO), Step::At(Duration::from_millis(5))];
    let mut idle = bed_with_steps(slow);
    let answer = idle.ask(frame(7, 7)).await;
    assert!(idle.workers.contains(&picked(&answer)));
    assert_eq!(
        idle.submit_at(
            budgeted(frame(8, 8), Duration::from_millis(1)),
            GATEWAY,
            Duration::from_millis(5),
        ),
        None
    );
    let answer = idle.answer().await;
    assert!(idle.workers.contains(&picked(&answer)));
}

#[tokio::test]
async fn a_long_budget_ask_is_capped_by_admit_horizon_past_base_queue_depth() {
    let backlog = ShardBacklog::default();
    let mut ewma = None;
    backlog.record_service(Duration::from_millis(1), &mut ewma);
    let long = Duration::from_secs(60);
    assert!(!backlog.would_outlast(BASE_QUEUE_DEPTH - 1, long));
    assert!(backlog.would_outlast(BASE_QUEUE_DEPTH, long));

    let fast = ShardBacklog::default();
    let mut fast_ewma = None;
    fast.record_service(Duration::from_micros(10), &mut fast_ewma);
    assert!(!fast.would_outlast(BASE_QUEUE_DEPTH, long));
    let cap = usize::try_from((ADMIT_HORIZON / 2).as_nanos() / 10_000).expect("fits usize");
    assert!(!fast.would_outlast(cap - 2, long));
    assert!(fast.would_outlast(cap - 1, long));
    assert!(fast.would_outlast(BASE_QUEUE_DEPTH, Duration::from_millis(2)));

    let bed = leading([]);
    let (queue, _jobs) = std_mpsc::sync_channel(BASE_QUEUE_DEPTH + 2);
    let shard = Shard::new(queue, Arc::new(backlog));
    let make = |id: u8, retry: bool| {
        let mut req = budgeted(frame(id, u64::from(id)), long);
        req.again = retry;
        Job {
            request: checked(req),
            gateway: GATEWAY,
            received: bed.script.taken,
            answers: bed.sender.clone(),
        }
    };
    for idx in 0..BASE_QUEUE_DEPTH {
        let id = u8::try_from(idx + 1).expect("under 256");
        assert!(shard.submit(make(id, false), &bed.reads.clock).is_none());
    }
    let refused = shard
        .submit(make(200, false), &bed.reads.clock)
        .map(|(why, _)| why);
    assert_eq!(refused, Some(Refused::Full));
    assert!(shard.submit(make(201, true), &bed.reads.clock).is_none());
}

fn bed_with_steps(steps: impl IntoIterator<Item = Step>) -> Bed {
    bed(Some(preset("random", 1)), true, (1, 8), steps)
}

#[tokio::test]
async fn a_cold_shard_bounds_backlog_with_initial_estimate_and_releases_on_channel_full() {
    let (reached, at_read) = std_mpsc::sync_channel(1);
    let (release, go) = std_mpsc::sync_channel(1);
    let steps = [
        Step::Hold { reached, go },
        Step::At(Duration::ZERO),
        Step::At(Duration::ZERO),
        Step::At(Duration::ZERO),
        Step::At(Duration::ZERO),
        Step::At(Duration::from_millis(10)),
    ];
    let mut bed = bed(Some(preset("random", 1)), true, (1, 1), steps);
    assert_eq!(bed.submit(frame(1, 1)), None);
    at_read
        .recv_timeout(PATIENCE)
        .expect("the decider took the first request");
    assert_eq!(
        bed.submit(budgeted(
            frame(2, 2),
            Duration::from_nanos(4 * INITIAL_SERVICE_NS)
        )),
        Some(Refused::Full)
    );
    assert_eq!(
        bed.submit(budgeted(
            frame(3, 3),
            Duration::from_nanos(4 * INITIAL_SERVICE_NS) + Duration::from_micros(1)
        )),
        None
    );
    assert_eq!(bed.submit(frame(4, 4)), Some(Refused::Full));
    release.send(()).expect("the decider waits for the case");
    for id in [1, 3] {
        let answer = bed.answer().await;
        assert_eq!(answer.request_id, [id]);
        assert!(bed.workers.contains(&picked(&answer)));
    }
    let answer = bed.ask(frame(5, 5)).await;
    assert!(bed.workers.contains(&picked(&answer)));
    assert_eq!(
        bed.submit_at(
            budgeted(frame(6, 6), Duration::from_millis(1)),
            GATEWAY,
            Duration::from_millis(10),
        ),
        None
    );
    let answer = bed.answer().await;
    assert!(bed.workers.contains(&picked(&answer)));
}

#[test]
fn a_cold_shard_caps_backlog_near_base_queue_depth_at_the_default_budget() {
    let cold = ShardBacklog::default();
    let five_ms = Duration::from_millis(5);
    assert!(!cold.would_outlast(123, five_ms));
    assert!(cold.would_outlast(124, five_ms));
    let long = Duration::from_secs(5);
    assert!(!cold.would_outlast(BASE_QUEUE_DEPTH - 1, long));
    assert!(cold.would_outlast(BASE_QUEUE_DEPTH, long));
}

#[tokio::test]
async fn a_dropped_decider_clears_backlog_so_subsequent_submits_report_gone() {
    let backlog = ShardBacklog::default();
    let mut ewma = None;
    assert!(backlog.would_outlast(1, Duration::from_nanos(4 * INITIAL_SERVICE_NS)));
    assert!(!backlog.would_outlast(1, Duration::from_nanos(4 * INITIAL_SERVICE_NS + 2)));
    backlog.record_service(Duration::from_millis(8), &mut ewma);
    assert_eq!(ewma, Some(8_000_000));
    backlog.record_service(Duration::ZERO, &mut ewma);
    assert_eq!(ewma, Some(7_000_000));
    backlog.record_service(Duration::from_millis(15), &mut ewma);
    assert_eq!(ewma, Some(8_000_000));
    let zero_sample = ShardBacklog::default();
    let mut zero_ewma = None;
    zero_sample.record_service(Duration::ZERO, &mut zero_ewma);
    assert!(zero_sample.would_outlast(1, Duration::ZERO));
    zero_sample.ended();
    assert!(!zero_sample.would_outlast(1, Duration::ZERO));

    let bed = leading([]);
    let decider = deciding(&bed);
    let (queue, jobs) = std_mpsc::sync_channel(1);
    let shard = Shard::new(queue, Arc::clone(&decider.backlog));
    assert!(shard.backlog.try_admit(false, || BUDGET));
    drop(decider);
    drop(jobs);
    let job = Job {
        request: checked(budgeted(frame(1, 1), Duration::from_micros(1))),
        gateway: GATEWAY,
        received: bed.script.taken,
        answers: bed.sender.clone(),
    };
    let refused = shard.submit(job, &bed.reads.clock).map(|(why, _)| why);
    assert_eq!(refused, Some(Refused::Gone));
}

#[tokio::test]
async fn an_again_retry_bypasses_predictive_shedding_but_still_respects_the_hard_queue_cap() {
    let (reached, at_read) = std_mpsc::sync_channel(1);
    let (release, go) = std_mpsc::sync_channel(1);
    let steps = [
        Step::At(Duration::ZERO),
        Step::At(Duration::from_millis(1)),
        Step::Hold { reached, go },
    ];
    let mut bed = bed(Some(preset("random", 1)), true, (1, 2), steps);
    let first = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&first)));
    assert_eq!(bed.store.live(GATEWAY), 1);

    let at = Duration::from_millis(1);
    assert_eq!(bed.submit_at(frame(2, 2), GATEWAY, at), None);
    at_read
        .recv_timeout(PATIENCE)
        .expect("the decider took the second request");
    assert_eq!(
        bed.submit_at(budgeted(frame(3, 3), Duration::from_millis(1)), GATEWAY, at),
        Some(Refused::Full)
    );
    assert_eq!(
        bed.submit_at(
            budgeted(again(frame(1, 1)), Duration::from_millis(1)),
            GATEWAY,
            at,
        ),
        None
    );
    assert_eq!(
        bed.submit_at(
            budgeted(frame(4, 4), Duration::from_micros(4_001)),
            GATEWAY,
            at,
        ),
        Some(Refused::Full)
    );
    assert_eq!(
        bed.submit_at(
            budgeted(again(frame(5, 5)), Duration::from_millis(1)),
            GATEWAY,
            at,
        ),
        None
    );
    assert_eq!(
        bed.submit_at(
            budgeted(again(frame(6, 6)), Duration::from_millis(1)),
            GATEWAY,
            at,
        ),
        Some(Refused::Full)
    );

    release.send(()).expect("the decider waits for the case");
    for id in [2, 1, 5] {
        let answer = bed.answer().await;
        assert_eq!(answer.request_id, [id]);
        assert!(bed.workers.contains(&picked(&answer)));
    }
    assert_eq!(asked_again(&bed), [1, 1]);
    assert_eq!(bed.store.live(GATEWAY), 3);

    assert_eq!(
        bed.submit_at(
            budgeted(frame(7, 7), Duration::from_micros(500)),
            GATEWAY,
            at,
        ),
        None
    );
    let answer = bed.answer().await;
    assert_eq!(answer.request_id, [7]);
    assert!(bed.workers.contains(&picked(&answer)));
}

#[tokio::test]
async fn a_shard_subtracts_elapsed_pre_submit_time_from_the_admitted_budget() {
    let (reached, at_read) = std_mpsc::sync_channel(1);
    let (release, go) = std_mpsc::sync_channel(1);
    let steps = [
        Step::At(Duration::ZERO),
        Step::At(Duration::from_millis(1)),
        Step::Hold { reached, go },
    ];
    let mut bed = bed(Some(preset("random", 1)), true, (1, 8), steps);
    let first = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&first)));

    let at = Duration::from_millis(1);
    assert_eq!(bed.submit_at(frame(2, 2), GATEWAY, at), None);
    at_read
        .recv_timeout(PATIENCE)
        .expect("the decider took the second request");
    assert_eq!(
        bed.submit_at(
            budgeted(frame(3, 3), Duration::from_millis(5)),
            GATEWAY,
            Duration::ZERO,
        ),
        Some(Refused::Full)
    );
    assert_eq!(
        bed.submit_at(
            budgeted(frame(4, 4), Duration::from_micros(500)),
            GATEWAY,
            Duration::ZERO,
        ),
        Some(Refused::Full)
    );
    assert_eq!(
        bed.submit_at(
            budgeted(frame(5, 5), Duration::from_micros(5_001)),
            GATEWAY,
            Duration::ZERO,
        ),
        None
    );

    *bed.script.shown.lock() = Duration::from_millis(2);
    assert_eq!(
        bed.submit_at(
            budgeted(frame(6, 6), Duration::from_millis(8)),
            GATEWAY,
            Duration::ZERO,
        ),
        Some(Refused::Full)
    );
    assert_eq!(
        bed.submit_at(
            budgeted(frame(7, 7), Duration::from_micros(8_001)),
            GATEWAY,
            Duration::ZERO,
        ),
        None
    );

    release.send(()).expect("the decider waits for the case");
    for id in [2, 5, 7] {
        let answer = bed.answer().await;
        assert_eq!(answer.request_id, [id]);
        assert!(bed.workers.contains(&picked(&answer)));
    }
}

#[tokio::test]
async fn a_fast_shard_admits_production_queue_depth_ordinary_jobs_and_refuses_the_next() {
    let (reached, at_read) = std_mpsc::sync_channel(1);
    let (release, go) = std_mpsc::sync_channel(1);
    let steps = [
        Step::At(Duration::ZERO),
        Step::At(Duration::from_micros(1)),
        Step::Hold { reached, go },
    ];
    let mut bed = bed(Some(preset("random", 1)), true, (1, QUEUE_DEPTH), steps);
    let (sender, answers) = mpsc::channel(QUEUE_DEPTH + 2);
    bed.sender = sender;
    bed.answers = answers;

    let first = bed.ask(frame(1, 1)).await;
    assert!(bed.workers.contains(&picked(&first)));

    let at = Duration::from_micros(1);
    assert_eq!(bed.submit_at(frame(2, 2), GATEWAY, at), None);
    at_read
        .recv_timeout(PATIENCE)
        .expect("the decider took the held request");

    let ordinary = |idx: u16| {
        let mut req = frame(0, u64::from(idx));
        req.request_id = idx.to_be_bytes().to_vec();
        req
    };
    for idx in 1..=1_024_u16 {
        assert_eq!(bed.submit_at(ordinary(idx), GATEWAY, at), None);
    }
    assert_eq!(
        bed.submit_at(ordinary(1_025), GATEWAY, at),
        Some(Refused::Full)
    );

    release.send(()).expect("the decider waits for the case");
    for _ in 0..=1_024 {
        let answer = bed.answer().await;
        assert!(bed.workers.contains(&picked(&answer)));
    }
}
