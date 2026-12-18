use tokio::sync::mpsc;

use super::*;

struct HeardLoads(mpsc::UnboundedSender<(i32, u32)>);

impl PushedLoadSink for HeardLoads {
    fn push_load(
        self: Arc<Self>,
        _worker: &Arc<dyn Worker>,
        dp_rank: i32,
        record: &EngineLoad,
        _received_at: Instant,
    ) {
        let _ = self.0.send((dp_rank, record.running_requests));
    }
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
        Rounds::subscription_loop(
            task_worker,
            url,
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
    assert_eq!(received, (0, running_requests));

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
            Rounds::subscription_loop(
                task_worker,
                url,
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
