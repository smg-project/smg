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
    worker.runtime_state().unwrap().init_kv_event_stats(true);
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
            |_| {},
            &parking_lot::Mutex::new(()),
            &AtomicBool::new(false),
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unimplemented_events_refusal_falls_back_to_loads_only() {
    assert_falls_back_to_loads_only(
        Script::Refuse(Status::unimplemented("KV cache events not enabled")),
        17,
    )
    .await;
}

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
            |_| {},
            &parking_lot::Mutex::new(()),
            &AtomicBool::new(false),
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
                |_| {},
                &parking_lot::Mutex::new(()),
                &AtomicBool::new(false),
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

async fn drive_to_unavailable<F>(
    worker: &Arc<dyn Worker>,
    sink: &Said,
    loop_fut: &mut std::pin::Pin<&mut F>,
) where
    F: std::future::Future<Output = bool>,
{
    // Avoid timers while waiting on the process-wide `SINK_REMOVAL_PERMITS` so
    // the paused clock stays at zero until sink removal finishes and backoff begins.
    tokio::select! {
        biased;
        reopen = &mut *loop_fut => panic!("loop ended before backoff started: {reopen}"),
        () = async {
            while !(worker
                .runtime_state()
                .and_then(|state| state.kv_event_totals())
                .is_some_and(|totals| totals.unavailable)
                && sink.calls().iter().any(|call| call == "removed 7"))
            {
                std::thread::yield_now();
                tokio::task::yield_now().await;
            }
        } => {}
    }
}

#[tokio::test(start_paused = true)]
async fn relay_failure_without_load_sink_honors_backoff_despite_contact_wakes() {
    let (worker, _engine) = connected(Script::Refuse(Status::failed_precondition(
        "SubscribeKvEvents: relay down",
    )));
    worker.runtime_state().unwrap().init_kv_event_stats(true);
    let sink = Arc::new(Said::default());
    let (_leave, mut leaving) = oneshot::channel();
    let mut backoff = Backoff::with_seed(1);
    // Step reaches 400 ms (wait in [200, 400] ms), past the 100 ms contact-wake floor.
    backoff.grow();
    backoff.grow();
    let scheduled = backoff.delay();
    assert!(
        scheduled >= Duration::from_millis(200) && scheduled <= Duration::from_millis(400),
        "step-2 wait {scheduled:?} out of [200ms, 400ms]"
    );

    let avail = parking_lot::Mutex::new(());
    let connected = AtomicBool::new(false);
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
            |_| {},
            &avail,
            &connected,
        );
        tokio::pin!(loop_fut);

        drive_to_unavailable(&worker, &sink, &mut loop_fut).await;

        // Advance past RECONNECT_FLOOR (100 ms) with contact wakes, stopping before the drawn wait.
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

#[tokio::test(start_paused = true)]
async fn relay_failure_without_load_sink_drains_contact_before_reopen() {
    let (worker, engine) = connected(Script::Sequence(vec![
        Script::Refuse(Status::failed_precondition("SubscribeKvEvents: relay down")),
        Script::Hang,
    ]));
    worker.runtime_state().unwrap().init_kv_event_stats(true);
    let sink = Arc::new(Said::default());
    let (_leave, mut leaving) = oneshot::channel();
    let mut backoff = Backoff::new();
    backoff.grow();
    backoff.grow();

    let avail = parking_lot::Mutex::new(());
    let connected = AtomicBool::new(false);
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
            |_| {},
            &avail,
            &connected,
        );
        tokio::pin!(loop_fut);

        drive_to_unavailable(&worker, &sink, &mut loop_fut).await;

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
        role: Role::Index { sink: &sink, id: 8 },
        model_id: "m",
        load_sink: None,
        wake: wake.as_ref(),
        avail: &parking_lot::Mutex::new(()),
        connected: &AtomicBool::new(false),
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

#[traced_test]
#[tokio::test(start_paused = true)]
async fn repeated_relay_failure_logs_new_reason_at_debug_level() {
    let (worker, _engine) = connected(Script::Sequence(vec![
        Script::Refuse(Status::failed_precondition("relay endpoint A unreachable")),
        Script::Refuse(Status::failed_precondition("relay endpoint B unreachable")),
    ]));
    worker.runtime_state().unwrap().init_kv_event_stats(true);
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
            |_| {},
            &parking_lot::Mutex::new(()),
            &AtomicBool::new(false),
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
            |_| {},
            &parking_lot::Mutex::new(()),
            &AtomicBool::new(false),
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

#[traced_test]
#[tokio::test]
async fn loads_only_unimplemented_logs_servicer_reason_and_stops() {
    let cases = [
        (
            "grpc://user:secret@loads-refusal.invalid:9000",
            "grpc://***@loads-refusal.invalid:9000",
            "model-vllm",
            Script::Refuse(Status::unimplemented(
                "Load records unavailable: vLLM scheduler statistics are disabled or incompatible",
            )),
            "Load records unavailable: vLLM scheduler statistics are disabled or incompatible",
        ),
        (
            "grpc://loads-midstream.invalid:9000",
            "grpc://loads-midstream.invalid:9000",
            "model-tokenspeed",
            Script::Stream(vec![Err(Status::unimplemented(
                "Load records are unavailable on TokenSpeed encode workers",
            ))]),
            "Load records are unavailable on TokenSpeed encode workers",
        ),
        (
            "grpc://loads-empty.invalid:9000",
            "grpc://loads-empty.invalid:9000",
            "model-legacy",
            Script::Refuse(Status::unimplemented("")),
            "",
        ),
    ];

    for (raw_url, redacted_url, model_id, script, reason) in cases {
        let engine = Arc::new(ScriptedEngine::new(script));
        let worker = engine.worker(raw_url);
        let (_leave, mut leaving) = oneshot::channel();
        let mut backoff = Backoff::new();

        let reopen = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::subscription_loop(
                Arc::clone(&worker),
                worker.url().to_string(),
                EngineRoster::single_cell(&worker),
                None::<KvEventFeed<Said>>,
                model_id.to_string(),
                &mut leaving,
                None,
                &mut backoff,
                |_| {},
                &parking_lot::Mutex::new(()),
                &AtomicBool::new(false),
            ),
        )
        .await
        .unwrap_or_else(|_| {
            panic!("{model_id}: UNIMPLEMENTED must stop the loads loop without retrying")
        });
        assert!(!reopen, "{model_id}: UNIMPLEMENTED stops the loads loop");
        let asked: Vec<bool> = engine
            .calls()
            .into_iter()
            .map(|(request, _)| request.loads_only)
            .collect();
        assert_eq!(asked, [true], "{model_id}: stops after one loads_only call");

        logs_assert(|lines: &[&str]| {
            let matching: Vec<&&str> = lines
                .iter()
                .filter(|line| {
                    line.contains(redacted_url) && line.contains("disabling the load stream")
                })
                .collect();
            let [line] = matching.as_slice() else {
                return Err(format!(
                    "{model_id}: expected one load-stream disable line for {redacted_url}, got {matching:?}"
                ));
            };
            if !line.contains("INFO") {
                return Err(format!("{model_id}: expected INFO level: {line}"));
            }
            if line.contains("secret") {
                return Err(format!("{model_id}: raw credentials leaked: {line}"));
            }
            let expected_url = format!("worker_url={redacted_url}");
            if !line.contains(&expected_url) {
                return Err(format!(
                    "{model_id}: expected {expected_url} on line: {line}"
                ));
            }
            let expected_reason = format!("reason=\"{reason}\"");
            if !line.contains(&expected_reason) {
                return Err(format!(
                    "{model_id}: expected {expected_reason} on line: {line}"
                ));
            }
            let expected_model = format!("model_id=\"{model_id}\"");
            if !line.contains(&expected_model) {
                return Err(format!(
                    "{model_id}: expected {expected_model} on line: {line}"
                ));
            }
            if line.contains("does not implement SubscribeKvEvents") {
                return Err(format!(
                    "{model_id}: stale unimplemented-RPC wording on line: {line}"
                ));
            }
            if line.contains("stays polled") {
                return Err(format!("{model_id}: stale polling wording on line: {line}"));
            }
            Ok(())
        });
    }
}

#[traced_test]
#[tokio::test]
async fn events_fallback_to_loads_only_unimplemented_logs_both_reasons() {
    let events_reason = "KV cache events not enabled";
    let loads_reason = "Load records unavailable: no load_snapshot_reader on request manager";
    let url = "grpc://loads-fallback.invalid:9000";
    let model_id = "model-sglang";
    let engine = Arc::new(ScriptedEngine::new(Script::Split {
        events: Box::new(Script::Refuse(Status::unimplemented(events_reason))),
        loads: Box::new(Script::Refuse(Status::unimplemented(loads_reason))),
    }));
    let worker = engine.worker(url);
    let (tx, _rx) = mpsc::unbounded_channel();
    let load_sink = Arc::new(HeardLoads(tx));
    let weak_loads: Weak<dyn PushedLoadSink> =
        Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
    let (_leave, mut leaving) = oneshot::channel();
    let mut backoff = Backoff::new();

    let reopen = tokio::time::timeout(
        Duration::from_secs(5),
        Rounds::subscription_loop(
            Arc::clone(&worker),
            worker.url().to_string(),
            EngineRoster::single_cell(&worker),
            Some((Arc::new(Said::default()), 7)),
            model_id.to_string(),
            &mut leaving,
            Some(weak_loads),
            &mut backoff,
            |_| {},
            &parking_lot::Mutex::new(()),
            &AtomicBool::new(false),
        ),
    )
    .await
    .expect("UNIMPLEMENTED on both streams must stop the loop without retrying");
    assert!(!reopen, "UNIMPLEMENTED on both streams stops the loop");
    let asked: Vec<bool> = engine
        .calls()
        .into_iter()
        .map(|(request, _)| request.loads_only)
        .collect();
    assert_eq!(asked, [false, true], "events once, then loads-only once");

    logs_assert(|lines: &[&str]| {
        let index_lines: Vec<&&str> = lines
            .iter()
            .filter(|line| line.contains(url) && line.contains("disabling KV event subscription"))
            .collect();
        let [index_line] = index_lines.as_slice() else {
            return Err(format!(
                "expected one events refusal line, got {index_lines:?}"
            ));
        };
        if !index_line.contains("WARN")
            || !index_line.contains(&format!("model_id=\"{model_id}\""))
            || !index_line.contains(&format!("reason=\"{events_reason}\""))
        {
            return Err(format!("unexpected events refusal line: {index_line}"));
        }

        let loads_lines: Vec<&&str> = lines
            .iter()
            .filter(|line| line.contains(url) && line.contains("disabling the load stream"))
            .collect();
        let [loads_line] = loads_lines.as_slice() else {
            return Err(format!(
                "expected one loads refusal line, got {loads_lines:?}"
            ));
        };
        if !loads_line.contains("INFO")
            || !loads_line.contains(&format!("model_id=\"{model_id}\""))
            || !loads_line.contains(&format!("reason=\"{loads_reason}\""))
        {
            return Err(format!("unexpected loads refusal line: {loads_line}"));
        }
        if loads_line.contains("does not implement SubscribeKvEvents")
            || loads_line.contains("stays polled")
        {
            return Err(format!("stale wording on loads refusal line: {loads_line}"));
        }
        Ok(())
    });
}

#[tokio::test]
async fn disabling_a_load_stream_as_unimplemented_retires_engine_wedge() {
    use crate::identity::basic::StallReason;

    for (with_events, tracked_in_flight) in [(false, false), (true, false), (false, true)] {
        let script = if with_events {
            Script::Split {
                events: Box::new(Script::Refuse(Status::unimplemented("no events"))),
                loads: Box::new(Script::Refuse(Status::unimplemented("no loads"))),
            }
        } else {
            Script::Refuse(Status::unimplemented("no loads"))
        };
        let engine = Arc::new(ScriptedEngine::new(script));
        let worker = engine.worker("grpc://unimpl-retire.invalid:9000");
        let rt = worker.runtime_state().expect("runtime");
        if tracked_in_flight {
            worker.increment_load();
            rt.note_tracked_started();
        }
        liveness::on_load_report(
            &worker,
            Some(rt.as_ref()),
            0,
            Some(Duration::from_secs(5)),
            true,
            None,
        );
        assert_eq!(worker.stall_reason(), Some(StallReason::Wedged));
        assert!(rt.engine_stalled());

        let (tx, _rx) = mpsc::unbounded_channel();
        let load_sink = Arc::new(HeardLoads(tx));
        let weak_loads: Weak<dyn PushedLoadSink> =
            Arc::downgrade(&load_sink) as Weak<dyn PushedLoadSink>;
        let (_leave, mut leaving) = oneshot::channel();
        let mut backoff = Backoff::new();
        let feed = with_events.then(|| (Arc::new(Said::default()), 9));
        let reopen = tokio::time::timeout(
            Duration::from_secs(5),
            Rounds::subscription_loop(
                Arc::clone(&worker),
                worker.url().to_string(),
                EngineRoster::single_cell(&worker),
                feed,
                "model".to_string(),
                &mut leaving,
                Some(weak_loads),
                &mut backoff,
                |_| {},
                &parking_lot::Mutex::new(()),
                &AtomicBool::new(false),
            ),
        )
        .await
        .expect("UNIMPLEMENTED stops the loop");
        assert!(!reopen);
        assert!(
            !rt.engine_stalled(),
            "with_events={with_events}, tracked={tracked_in_flight}: engine_stalled must clear"
        );
        let expected = tracked_in_flight.then_some(StallReason::Wedged);
        assert_eq!(
            worker.stall_reason(),
            expected,
            "with_events={with_events}, tracked={tracked_in_flight}"
        );
    }
}

#[test]
fn single_cell_roster_writes_unavailable_gauge() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    let url = "grpc://single-cell-roster-gauge:9000";
    let series = worker_series::installed_or_default();
    let recorder = WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    );
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new(url)
            .connection_mode(ConnectionMode::Grpc)
            .health_config(no_health_check())
            .build(),
    );
    worker.runtime_state().unwrap().init_kv_event_stats(true);
    let avail = parking_lot::Mutex::new(());

    let value = metrics::with_local_recorder(&recorder, || {
        let roster = EngineRoster::single_cell(&worker);
        Rounds::set_unavailable(url, &roster, &avail, true);
        let mut rendered = String::new();
        series.render_into(&mut rendered);
        let prefix = format!("smg_kv_events_unavailable{{worker=\"{url}\"}}");
        rendered
            .lines()
            .find(|line| line.starts_with(&prefix))
            .and_then(|line| line.rsplit(' ').next()?.parse::<f64>().ok())
    });
    series.retire(url, Arc::downgrade(&worker));
    drop(worker);
    series.run_upkeep();

    assert_eq!(
        value,
        Some(1.0),
        "single_cell roster must pair its worker with an availability gauge"
    );
}

#[test]
fn relay_failure_purge_retains_departing_sibling_through_removed_count() {
    use std::sync::mpsc as sync_mpsc;

    use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusRecorder};

    use crate::metrics::series::{self as worker_series, WorkerSeriesRecorder};

    type Gate = (oneshot::Sender<()>, sync_mpsc::Receiver<()>);

    struct PurgeSink {
        gate: parking_lot::Mutex<Option<Gate>>,
        recorder: Arc<WorkerSeriesRecorder<PrometheusRecorder>>,
        targets: Vec<String>,
    }
    impl KvEventSink for PurgeSink {
        type Batch = KvEventBatch;
        type Id = ();
        fn admit(&self, (): (), _: u16, _: BatchFacts, _: &KvEventBatch) -> BatchOutcome {
            BatchOutcome::Skipped
        }
        fn reconnected(&self, (): ()) {}
        fn resync(&self, (): (), _: Option<u16>, _: ResyncReason) {}
        fn cursor(&self, (): (), _: u16) -> Option<KvCursor> {
            None
        }
        fn removed(&self, (): ()) {}
        fn removed_count(&self, (): ()) -> usize {
            if let Some((entered, release)) = self.gate.lock().take() {
                let _ = entered.send(());
                let _ = release.recv();
            }
            metrics::with_local_recorder(&*self.recorder, || {
                for url in &self.targets {
                    metrics::gauge!("smg_kv_index_blocks", "worker" => url.clone()).set(0.0);
                    metrics::gauge!("smg_kv_event_degraded_ranks", "worker" => url.clone())
                        .set(0.0);
                }
            });
            self.targets.len() + 1
        }
        fn block_size(&self, _: &str) -> Option<u32> {
            None
        }
        fn set_block_size(&self, _: &str, _: u32) {}
    }

    const URL_BASE: &str = "grpc://relay-purge-retain:9000";
    let series = worker_series::installed_or_default();
    let recorder = Arc::new(WorkerSeriesRecorder::new(
        PrometheusBuilder::new().build_recorder(),
        Arc::clone(series),
    ));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    metrics::with_local_recorder(&*recorder, || {
        runtime.block_on(async {
            let engine =
                ScriptedEngine::new(Script::Refuse(Status::failed_precondition("relay down")));
            let rank0 = engine.rank_worker(URL_BASE, 0, 4);
            let rank1 = engine.rank_worker(URL_BASE, 1, 4);
            let rank2 = engine.rank_worker(URL_BASE, 2, 4);
            let rank1_url = rank1.url().to_string();
            let rank2_url = rank2.url().to_string();
            let listed = |url: &str| {
                let mut rendered = String::new();
                series.render_into(&mut rendered);
                rendered
                    .lines()
                    .any(|line| line.contains(&format!("worker=\"{url}\"")))
            };

            for url in [&rank1_url, &rank2_url] {
                Metrics::init_kv_event_series(url);
                assert!(listed(url), "{url} publishes its series");
            }
            let roster = Arc::new(ArcSwap::from_pointee(
                EngineRoster::from_workers(&[Arc::clone(&rank0), Arc::clone(&rank1)])
                    .with_retained(vec![Arc::clone(&rank2)]),
            ));
            let witness1 = Arc::downgrade(&rank1);
            let witness2 = Arc::downgrade(&rank2);
            series.retire(&rank1_url, Weak::clone(&witness1));
            series.retire(&rank2_url, Weak::clone(&witness2));
            drop(rank1);
            drop(rank2);

            let (entered_tx, entered_rx) = oneshot::channel();
            let (release_tx, release_rx) = sync_mpsc::channel();
            let (freed_tx, freed_rx) = oneshot::channel();
            let (leave_tx, mut leaving) = oneshot::channel();
            let sink = Arc::new(PurgeSink {
                gate: parking_lot::Mutex::new(Some((entered_tx, release_rx))),
                recorder: Arc::clone(&recorder),
                targets: vec![rank1_url.clone(), rank2_url.clone()],
            });
            let task_worker = Arc::clone(&rank0);
            let task_roster = Arc::clone(&roster);
            #[expect(
                clippy::disallowed_methods,
                reason = "test awaits the spawned subscription task to completion"
            )]
            let task = tokio::spawn(async move {
                let mut backoff = Backoff::new();
                let avail = parking_lot::Mutex::new(());
                let url = task_worker.url().to_string();
                let mut freed_tx = Some(freed_tx);
                Rounds::subscription_loop(
                    task_worker,
                    url,
                    task_roster,
                    Some((sink, ())),
                    "model".to_string(),
                    &mut leaving,
                    None,
                    &mut backoff,
                    |n| {
                        if let Some(tx) = freed_tx.take() {
                            let _ = tx.send(n);
                        }
                    },
                    &avail,
                    &AtomicBool::new(false),
                )
                .await
            });

            tokio::time::timeout(Duration::from_secs(5), entered_rx)
                .await
                .expect("relay failure reached removed_count gate")
                .expect("gate sender alive");

            roster.store(Arc::new(EngineRoster::from_workers(std::iter::once(
                &rank0,
            ))));
            series.run_upkeep();
            assert!(
                witness1.strong_count() > 0 && series.is_retired(&rank1_url),
                "relay-failure purge must retain departing sibling until removed_count returns"
            );
            assert!(
                witness2.strong_count() > 0 && series.is_retired(&rank2_url),
                "relay-failure purge must retain unregistered sibling until removed_count returns"
            );

            let _ = leave_tx.send(());
            release_tx.send(()).expect("release removed_count gate");
            let released = tokio::time::timeout(Duration::from_secs(5), freed_rx)
                .await
                .expect("removed_count finished")
                .expect("freed sender alive");
            assert_eq!(released, 3);
            assert_eq!(
                witness1.strong_count(),
                0,
                "departing sibling guard drops once removed_count returns"
            );
            assert_eq!(
                witness2.strong_count(),
                0,
                "retained sibling guard drops once removed_count returns"
            );
            assert!(
                !listed(&rank1_url),
                "relay-failure purge must not recreate retired departing sibling series"
            );
            assert!(
                !listed(&rank2_url),
                "relay-failure purge must not recreate retired unregistered sibling series"
            );

            let reopen = tokio::time::timeout(Duration::from_secs(5), task)
                .await
                .expect("subscription loop stops on shutdown")
                .expect("subscription task joins");
            assert!(!reopen);
            series.run_upkeep();
            assert!(!series.is_retired(&rank1_url));
            assert!(!series.is_retired(&rank2_url));
        });
    });
}
