use tokio::sync::mpsc;

use super::*;

struct HeardLoads(mpsc::UnboundedSender<(String, i32, u32)>);

impl PushedLoadSink for HeardLoads {
    fn push_load(
        self: Arc<Self>,
        worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        _received_at: Instant,
    ) {
        let _ = self
            .0
            .send((worker.url().to_owned(), dp_rank, record.running_requests));
    }

    fn stream_connected(&self, _worker: &Arc<dyn Worker>) {}
}

fn load_only_batch(dp_rank: i32, running_requests: u32) -> KvEventBatch {
    KvEventBatch {
        dp_rank: Some(dp_rank),
        load: Some(EngineLoad {
            running_requests,
            load_only: true,
            ..Default::default()
        }),
        ..Default::default()
    }
}

async fn assert_falls_back_to_loads_only(events_script: Script, running_requests: u32) {
    let script = Script::Split {
        events: Box::new(events_script),
        loads: Box::new(Script::StreamOpen(vec![Ok(load_only_batch(
            0,
            running_requests,
        ))])),
    };
    let (worker, engine) = connected(script);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let load_sink = Arc::new(HeardLoads(tx));
    let weak_loads = Arc::downgrade(&load_sink);
    let weak_loads: Weak<dyn PushedLoadSink> = weak_loads;
    let sink = Arc::new(Said::default());
    let (leave, mut leaving) = oneshot::channel();
    let task_worker = Arc::clone(&worker);
    let task_sink = Arc::clone(&sink);
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned subscription task to completion"
    )]
    let task = tokio::spawn(async move {
        let mut backoff = Backoff::new();
        let url = task_worker.url().to_string();
        let roster = EngineRoster::single_cell(&task_worker);
        Rounds::subscription_loop(
            task_worker,
            url,
            roster,
            Some((task_sink, 7)),
            "m".to_string(),
            &mut leaving,
            Some(weak_loads),
            &mut backoff,
        )
        .await;
    });

    let received = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .expect("loads-only fallback delivers a pushed load record")
        .expect("load sink stays open");
    assert_eq!(received, (worker.url().to_owned(), 0, running_requests));

    let asked: Vec<bool> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.loads_only)
        .collect();
    assert_eq!(asked, [false, true], "events once, then loads-only");
    assert!(
        sink.calls().iter().any(|call| call == "removed 7"),
        "worker leaves the KV sink before the loads-only fallback"
    );
    assert!(
        worker
            .runtime_state()
            .and_then(|state| state.kv_event_totals())
            .is_some_and(|totals| totals.unavailable),
        "permanent events failure stays visible in runtime availability state"
    );

    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
}

/// Latched KV-relay failure at subscribe time falls back to `loads_only` once.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_latched_relay_failure_falls_back_to_loads_only_and_delivers_load_records() {
    assert_falls_back_to_loads_only(
        Script::Refuse(Status::failed_precondition(
            "SubscribeKvEvents: the relay for bogus://nowhere is down",
        )),
        11,
    )
    .await;
}

/// Mid-stream `FAILED_PRECONDITION` from a relay dial failure falls back to `loads_only`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_mid_stream_relay_failure_falls_back_to_loads_only() {
    assert_falls_back_to_loads_only(
        Script::Stream(vec![Err(Status::failed_precondition(
            "SubscribeKvEvents: the relay for bogus://nowhere is down",
        ))]),
        13,
    )
    .await;
}

/// `UNIMPLEMENTED` on the events role falls back to `loads_only` when a load sink is attached.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unimplemented_events_refusal_falls_back_to_loads_only() {
    assert_falls_back_to_loads_only(
        Script::Refuse(Status::unimplemented("KV cache events not enabled")),
        17,
    )
    .await;
}

/// Mid-stream `UNIMPLEMENTED` on the events role also falls back to `loads_only`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_mid_stream_unimplemented_error_falls_back_to_loads_only() {
    assert_falls_back_to_loads_only(
        Script::Stream(vec![Err(Status::unimplemented(
            "KV cache events not enabled",
        ))]),
        19,
    )
    .await;
}

/// Loads-only fallback after `FAILED_PRECONDITION` keeps the shared multi-rank roster so non-carrier ranks receive their loads.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn loads_only_fallback_routes_non_carrier_rank_load_across_shared_roster() {
    let script = Script::Split {
        events: Box::new(Script::Refuse(Status::failed_precondition(
            "SubscribeKvEvents: the relay for bogus://nowhere is down",
        ))),
        loads: Box::new(Script::StreamOpen(vec![Ok(load_only_batch(1, 23))])),
    };
    let engine = Arc::new(ScriptedEngine::new(script));
    let workers: Vec<Arc<dyn Worker>> = (0..2)
        .map(|rank| engine.rank_worker("grpc://dp-fallback:9000", rank, 2))
        .collect();
    assert_ne!(workers[0].url(), workers[1].url());
    let roster = Arc::new(ArcSwap::from_pointee(EngineRoster::from_workers(&workers)));
    let (tx, mut rx) = mpsc::unbounded_channel();
    let load_sink = Arc::new(HeardLoads(tx));
    let weak_loads: Weak<dyn PushedLoadSink> =
        Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
    let (leave, mut leaving) = oneshot::channel();
    let carrier = Arc::clone(&workers[0]);
    #[expect(
        clippy::disallowed_methods,
        reason = "test awaits the spawned subscription task to completion"
    )]
    let task = tokio::spawn(async move {
        let mut backoff = Backoff::new();
        let url = carrier.url().to_string();
        Rounds::subscription_loop(
            carrier,
            url,
            roster,
            Some((Arc::new(Said::default()), 7)),
            "m".to_string(),
            &mut leaving,
            Some(weak_loads),
            &mut backoff,
        )
        .await;
    });

    let received = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .expect("loads-only fallback delivers rank-1 load record")
        .expect("load sink stays open");
    assert_eq!(received, (workers[1].url().to_owned(), 1, 23));

    let asked: Vec<bool> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.loads_only)
        .collect();
    assert_eq!(asked, [false, true], "events once, then loads-only");

    leave.send(()).expect("task waits on shutdown");
    task.await.expect("task ends cleanly");
    assert_eq!(
        rx.try_recv().ok(),
        None,
        "only rank 1 receives the rank-1 load during fallback"
    );
}

/// Transient `INTERNAL` and `UNAVAILABLE` refusals keep retrying events without loads fallback.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn transient_internal_and_unavailable_refusals_keep_retrying_events_without_loads_fallback() {
    for status in [
        Status::internal("transient snapshot failure"),
        Status::unavailable("engine warming up"),
    ] {
        let code = status.code();
        let script = Script::Split {
            events: Box::new(Script::Refuse(status)),
            loads: Box::new(Script::StreamOpen(vec![Ok(load_only_batch(0, 99))])),
        };
        let (worker, engine) = connected(script);
        let (tx, mut rx) = mpsc::unbounded_channel();
        let load_sink = Arc::new(HeardLoads(tx));
        let weak_loads = Arc::downgrade(&load_sink);
        let weak_loads: Weak<dyn PushedLoadSink> = weak_loads;
        let sink = Arc::new(Said::default());
        let (leave, mut leaving) = oneshot::channel();
        let task_worker = Arc::clone(&worker);
        let task_sink = Arc::clone(&sink);
        #[expect(
            clippy::disallowed_methods,
            reason = "test awaits the spawned subscription task to completion"
        )]
        let task = tokio::spawn(async move {
            let mut backoff = Backoff::new();
            let url = task_worker.url().to_string();
            let roster = EngineRoster::single_cell(&task_worker);
            Rounds::subscription_loop(
                task_worker,
                url,
                roster,
                Some((task_sink, 7)),
                "m".to_string(),
                &mut leaving,
                Some(weak_loads),
                &mut backoff,
            )
            .await;
        });

        let requests = tokio::time::timeout(Duration::from_secs(2), engine.wait_calls(2))
            .await
            .unwrap_or_else(|_| panic!("{code:?}: events role retries in backoff"));
        assert!(
            requests.iter().all(|request| !request.loads_only),
            "{code:?} must stay on the events role, got {requests:?}"
        );
        assert!(
            rx.try_recv().is_err(),
            "{code:?} must not fall back to loads_only"
        );

        leave.send(()).expect("task waits on shutdown");
        task.await.expect("task ends cleanly");
    }
}

async fn drive_to_unavailable<F>(worker: &Arc<dyn Worker>, loop_fut: &mut std::pin::Pin<&mut F>)
where
    F: std::future::Future<Output = bool>,
{
    // Avoid timers while waiting on the process-wide `SINK_REMOVAL_PERMITS` so
    // the paused clock stays at zero until `set_unavailable` enters backoff.
    tokio::select! {
        biased;
        reopen = &mut *loop_fut => panic!("loop ended before backoff started: {reopen}"),
        () = async {
            while !worker
                .runtime_state()
                .and_then(|state| state.kv_event_totals())
                .is_some_and(|totals| totals.unavailable)
            {
                std::thread::yield_now();
                tokio::task::yield_now().await;
            }
        } => {}
    }
}

/// Without a load sink, relay-failure reopen honors the backoff instead of waking on traffic contacts.
#[tokio::test(start_paused = true)]
async fn relay_failure_without_load_sink_honors_backoff_despite_contact_wakes() {
    let (worker, _engine) = connected(Script::Refuse(Status::failed_precondition(
        "SubscribeKvEvents: relay down",
    )));
    let sink = Arc::new(Said::default());
    let (_leave, mut leaving) = oneshot::channel();
    let mut backoff = Backoff::with_seed(1);
    // 100 ms -> 200 ms -> 400 ms; the drawn wait is in [200, 400] ms, well
    // past the 100 ms contact-wake floor.
    backoff.grow();
    backoff.grow();
    let scheduled = backoff.delay();
    assert!(
        scheduled >= Duration::from_millis(200) && scheduled <= Duration::from_millis(400),
        "step-2 wait {scheduled:?} out of [200ms, 400ms]"
    );

    let reopen = {
        let loop_fut = Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            EngineRoster::single_cell(&worker),
            Some((sink, 7)),
            "m".to_string(),
            &mut leaving,
            None,
            &mut backoff,
        );
        tokio::pin!(loop_fut);

        drive_to_unavailable(&worker, &mut loop_fut).await;

        // Advance past RECONNECT_FLOOR (100 ms) while pulsing contact wakes,
        // staying below the scheduled wait.
        let before_end = scheduled - Duration::from_millis(10);
        let early = tokio::select! {
            reopen = &mut loop_fut => Some(reopen),
            () = async {
                tokio::time::sleep(Duration::from_millis(120)).await;
                liveness::on_contact(&worker);
                tokio::time::sleep(Duration::from_millis(40)).await;
                liveness::on_contact(&worker);
                tokio::time::sleep(before_end.saturating_sub(Duration::from_millis(160))).await;
            } => None,
        };
        assert_eq!(
            early, None,
            "contact wakes must not cut the no-load-sink relay backoff short"
        );

        tokio::time::timeout(Duration::from_millis(50), loop_fut)
            .await
            .expect("full scheduled backoff elapses")
    };
    assert!(reopen, "no-load-sink relay failure asks to reopen events");
    assert_eq!(backoff.step_ms(), 800, "backoff step grows after full wait");
    assert!(
        (400..=800).contains(&backoff.delay_ms()),
        "grown wait {} ms out of [400, 800] ms",
        backoff.delay_ms()
    );
}

/// A contact noted during the no-load-sink relay backoff must be drained before
/// reopening so it cannot cancel the next subscribe call at `SUBSCRIBE_RETRY_GRACE`.
#[tokio::test(start_paused = true)]
async fn relay_failure_without_load_sink_drains_contact_before_reopen() {
    let (worker, engine) = connected(Script::Sequence(vec![
        Script::Refuse(Status::failed_precondition("SubscribeKvEvents: relay down")),
        Script::Hang,
    ]));
    let sink = Arc::new(Said::default());
    let (_leave, mut leaving) = oneshot::channel();
    let mut backoff = Backoff::new();
    backoff.grow();
    backoff.grow();

    let reopen = {
        let loop_fut = Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            EngineRoster::single_cell(&worker),
            Some((Arc::clone(&sink), 7)),
            "m".to_string(),
            &mut leaving,
            None,
            &mut backoff,
        );
        tokio::pin!(loop_fut);

        drive_to_unavailable(&worker, &mut loop_fut).await;

        tokio::select! {
            reopen = &mut loop_fut => reopen,
            () = async {
                tokio::time::sleep(Duration::from_millis(100)).await;
                liveness::on_contact(&worker);
                std::future::pending::<()>().await;
            } => unreachable!(),
        }
    };
    assert!(reopen, "no-load-sink relay failure asks to reopen events");

    let wake = worker.runtime_state().map(|state| state.contact_wake());
    assert!(wake.is_some(), "worker carries a contact wake notifier");
    let sub = WorkerSubscription {
        worker: &worker,
        worker_url: worker.url(),
        roster: EngineRoster::single_cell(&worker),
        role: Role::Index {
            sink: Arc::as_ref(&sink),
            id: 8,
        },
        model_id: "m",
        load_sink: None,
        wake: wake.as_ref(),
    };
    let started = tokio::time::Instant::now();
    let round = Rounds::subscription_round(&sub, &mut backoff, &mut leaving).await;
    assert!(
        matches!(round, Round::Backoff),
        "stale backoff contact must not cut the reopened subscribe short as Round::Again"
    );
    assert!(
        started.elapsed() >= SUBSCRIBE_DEADLINE,
        "reopened subscribe must wait the full SUBSCRIBE_DEADLINE, elapsed {:?}",
        started.elapsed()
    );
    assert_eq!(engine.calls().len(), 2);
}

/// A subsequent `FAILED_PRECONDITION` refusal after reopen logs its reason at debug level.
#[traced_test]
#[tokio::test(start_paused = true)]
async fn repeated_relay_failure_logs_new_reason_at_debug_level() {
    let (worker, _engine) = connected(Script::Sequence(vec![
        Script::Refuse(Status::failed_precondition("relay endpoint A unreachable")),
        Script::Refuse(Status::failed_precondition("relay endpoint B unreachable")),
    ]));
    let (_leave, mut leaving) = oneshot::channel();
    let mut backoff = Backoff::new();

    assert!(
        Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            EngineRoster::single_cell(&worker),
            Some((Arc::new(Said::default()), 7)),
            "m".to_string(),
            &mut leaving,
            None,
            &mut backoff,
        )
        .await
    );
    assert!(
        Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            EngineRoster::single_cell(&worker),
            Some((Arc::new(Said::default()), 8)),
            "m".to_string(),
            &mut leaving,
            None,
            &mut backoff,
        )
        .await
    );

    logs_assert(|lines: &[&str]| {
        let first: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("relay endpoint A unreachable"))
            .collect();
        match first.as_slice() {
            [line] if line.contains("WARN") => Ok(()),
            first => Err(format!(
                "the first refusal must be one WARN line, got {first:?}"
            )),
        }
    });
    logs_assert(|lines: &[&str]| {
        let second: Vec<_> = lines
            .iter()
            .filter(|line| line.contains("relay endpoint B unreachable"))
            .collect();
        match second.as_slice() {
            [line] if line.contains("DEBUG") => Ok(()),
            second => Err(format!(
                "the changed reason after reopen must be one DEBUG line, got {second:?}"
            )),
        }
    });
}
