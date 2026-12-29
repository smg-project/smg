use super::*;
use crate::{
    config::types::RetryConfig,
    routers::{
        common::placement::tests::{engine_registry, hearing_engine_on, placing, Heard},
        grpc::common::stages::request_execution::tests::bears_untold_end,
    },
};

const NO_DEADLINE: Duration = Duration::from_secs(60);

async fn hearing(
    scheduler: GatedScheduler,
    request_timeout: Duration,
) -> (
    RequestPipeline,
    Heard,
    Arc<SharedComponents>,
    Arc<dyn Worker>,
) {
    let policies = Arc::new(engine_registry());
    let heard = hearing_engine_on(&policies);
    let (pipeline, components, worker) = placed_by(policies, scheduler, request_timeout).await;
    (pipeline, heard, components, worker)
}

async fn placed_by(
    policies: Arc<PolicyRegistry>,
    scheduler: GatedScheduler,
    request_timeout: Duration,
) -> (RequestPipeline, Arc<SharedComponents>, Arc<dyn Worker>) {
    let port = spawn_stub(scheduler).await;
    let registry = Arc::new(WorkerRegistry::new());
    let worker = register_worker(&registry, port, WorkerType::Regular);
    let deps = PipelineDeps::new(
        registry.clone(),
        policies,
        None,
        None,
        Duration::from_secs(60),
    )
    .with_request_timeout(request_timeout);
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
        .expect("completion pipeline");
    (pipeline, components(registry).await, worker)
}

pub(super) async fn complete(
    pipeline: &RequestPipeline,
    components: &Arc<SharedComponents>,
    request: Arc<CompletionRequest>,
    retry: Option<&RetryConfig>,
) -> Response {
    let run = pipeline.execute_completion(
        request,
        None,
        MODEL.to_string(),
        Arc::clone(components),
        None,
        None,
        retry,
    );
    tokio::time::timeout(CASE_CAP, run)
        .await
        .expect("the pipeline answers within the case's cap")
}

fn said(heard: &Heard) -> Vec<String> {
    heard.lock().expect("the stage heard").clone()
}

/// The body reader reports the stream's end on its own task, so the count may lag.
async fn said_after(heard: &Heard, words: usize) -> Vec<String> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let said = said(heard);
        if said.len() >= words || Instant::now() >= deadline {
            return said;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

fn lease(end: &str) -> Vec<String> {
    ["issued", "dispatched Single", end]
        .map(str::to_owned)
        .to_vec()
}

#[tokio::test]
async fn the_engine_hears_an_answer_read_whole_by_its_status() {
    let aborted = Arc::new(Mutex::new(Vec::new()));
    let scheduler = GatedScheduler {
        aborted_request_ids: Arc::clone(&aborted),
        ..Default::default()
    };
    let (pipeline, heard, components, _worker) = hearing(scheduler, NO_DEADLINE).await;

    let response = complete(&pipeline, &components, completion_request(false), None).await;

    assert_eq!(response.status(), http::StatusCode::OK);
    assert_eq!(said(&heard), lease("completed Ok 200 in 2 out 1"));
    // A stream dropped unmarked sends its abort off the reader's task: wait before checking.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let aborted = aborted.lock().unwrap_or_else(PoisonError::into_inner);
    assert!(
        aborted.is_empty(),
        "a completed answer was aborted: {aborted:?}"
    );
}

#[tokio::test]
async fn the_engine_hears_a_streamed_answers_end_where_its_stream_ends() {
    let gate = Arc::new(AtomicBool::new(false));
    let scheduler = GatedScheduler {
        gate_after_first: Some(Arc::clone(&gate)),
        ..Default::default()
    };
    let (pipeline, heard, components, worker) = hearing(scheduler, NO_DEADLINE).await;

    let response = complete(&pipeline, &components, completion_request(true), None).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let client = read_body(response);
    first_response_read(&worker).await;
    assert_eq!(
        said(&heard),
        ["issued", "dispatched Single"],
        "no end while the stream stands"
    );

    gate.store(true, Ordering::SeqCst);
    client.await.expect("the client read the body to its end");
    assert_eq!(
        said_after(&heard, 3).await,
        lease("completed Ok 200 in 2 out 1")
    );
}

#[tokio::test]
async fn the_engine_hears_the_cached_part_of_an_answers_prompt() {
    for stream in [false, true] {
        let scheduler = GatedScheduler {
            cached: 1,
            ..Default::default()
        };
        let (pipeline, heard, components, _worker) = hearing(scheduler, NO_DEADLINE).await;

        let response = complete(&pipeline, &components, completion_request(stream), None).await;
        assert_eq!(response.status(), http::StatusCode::OK, "stream {stream}");
        let client = read_body(response);
        client.await.expect("the client read the body to its end");

        assert_eq!(
            said_after(&heard, 3).await,
            lease("completed Ok 200 in 2 out 1 cached 1"),
            "stream {stream}"
        );
    }
}

/// The retained selection must not delay the failed lease's end. The retry gets its own lease.
#[tokio::test]
async fn the_engine_hears_a_failed_call_before_its_retrys_backoff() {
    const BACKOFF_MS: u64 = 600;
    const BACKOFF: Duration = Duration::from_millis(BACKOFF_MS);
    let scheduler = GatedScheduler {
        fail_first: true,
        ..Default::default()
    };
    let (pipeline, heard, components, _worker) = hearing(scheduler, NO_DEADLINE).await;
    let retry = RetryConfig {
        max_retries: 2,
        initial_backoff_ms: BACKOFF_MS,
        max_backoff_ms: BACKOFF_MS,
        backoff_multiplier: 1.0,
        jitter_factor: 0.0,
    };

    let started = Instant::now();
    #[expect(
        clippy::disallowed_methods,
        reason = "the request runs beside the case, which reads what the stage heard between its attempts"
    )]
    let request = tokio::spawn(async move {
        complete(
            &pipeline,
            &components,
            completion_request(false),
            Some(&retry),
        )
        .await
    });
    let failed = said_after(&heard, 3).await;
    let heard_at = started.elapsed();
    assert_eq!(failed, lease("completed ServerError 503"));
    assert!(
        heard_at < BACKOFF,
        "the failed attempt's end was heard {heard_at:?} in, behind its backoff"
    );

    let response = request.await.expect("the request ran");
    assert_eq!(response.status(), http::StatusCode::OK);
    assert!(started.elapsed() >= BACKOFF, "the retry waited its backoff");
    assert_eq!(said(&heard)[3..], lease("completed Ok 200 in 2 out 1"));
}

#[tokio::test]
async fn the_engine_hears_a_failed_first_connect_as_a_placement_never_sent() {
    let address = RefusedAddress::reserve();
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let heard = hearing_engine_on(&policies);
    let registry = Arc::new(WorkerRegistry::new());
    register_worker(&registry, address.port(), WorkerType::Regular);
    let deps = PipelineDeps::new(
        registry.clone(),
        policies,
        None,
        None,
        Duration::from_secs(60),
    );
    let pipeline = RequestPipeline::build(Endpoint::Completion, Mode::Regular, &deps)
        .expect("completion pipeline");
    let components = components(registry).await;
    let retry = fast_retry_config(2);

    let request = completion_request(false);
    let response = complete(&pipeline, &components, request, Some(&retry)).await;

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    let unsent = ["issued", "released Abandoned"];
    assert_eq!(said(&heard), [unsent, unsent].concat());
}

#[tokio::test]
async fn the_engine_hears_a_failed_stream_by_the_status_the_breaker_samples() {
    for stream in [false, true] {
        let scheduler = GatedScheduler {
            fail_mid_stream: true,
            ..Default::default()
        };
        let (pipeline, heard, components, _worker) = hearing(scheduler, NO_DEADLINE).await;

        let response = complete(&pipeline, &components, completion_request(stream), None).await;
        let expected = if stream {
            http::StatusCode::OK
        } else {
            http::StatusCode::INTERNAL_SERVER_ERROR
        };
        assert_eq!(response.status(), expected, "stream: {stream}");
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the body is read to its end");

        assert_eq!(
            said_after(&heard, 3).await,
            lease("completed ServerError 500 in 2 out 1"),
            "stream: {stream}"
        );
    }
}

#[tokio::test]
async fn the_engine_hears_the_requests_deadline_as_a_timeout() {
    let silence = Duration::from_secs(3600);
    let silent_call = GatedScheduler {
        answer_after: Some(silence),
        ..Default::default()
    };
    let silent_stream = GatedScheduler {
        frame_gap: Some(silence),
        ..Default::default()
    };
    for (scheduler, shape) in [(silent_call, "the call"), (silent_stream, "the stream")] {
        let (pipeline, heard, components, _worker) = hearing(scheduler, REQUEST_TIMEOUT).await;

        let response = complete(&pipeline, &components, completion_request(false), None).await;

        assert_eq!(
            response.status(),
            http::StatusCode::GATEWAY_TIMEOUT,
            "{shape}"
        );
        assert_eq!(said(&heard), lease("completed Timeout 504"), "{shape}");
    }
}

#[tokio::test]
async fn the_engine_hears_no_status_of_a_failure_the_breaker_does_not_sample() {
    let scheduler = GatedScheduler {
        fail_constraint: true,
        ..Default::default()
    };
    let (pipeline, heard, components, _worker) = hearing(scheduler, NO_DEADLINE).await;

    let response = complete(&pipeline, &components, completion_request(false), None).await;

    assert_eq!(response.status(), http::StatusCode::UNPROCESSABLE_ENTITY);
    assert_eq!(said(&heard), lease("completed Cancelled"));
}

#[tokio::test]
async fn the_engine_hears_a_client_that_left_as_cancelled() {
    let scheduler = GatedScheduler {
        hold_after_first: true,
        ..Default::default()
    };
    let (pipeline, heard, components, worker) = hearing(scheduler, NO_DEADLINE).await;

    let response = complete(&pipeline, &components, completion_request(true), None).await;
    assert_eq!(response.status(), http::StatusCode::OK);
    let client = read_body(response);
    first_response_read(&worker).await;
    client.abort();

    assert_eq!(
        said_after(&heard, 3).await,
        lease("completed Cancelled in 2 out 1")
    );
}

#[tokio::test]
async fn the_engine_hears_a_batch_as_its_one_placement() {
    let batch = |stream: bool| -> Arc<CompletionRequest> {
        Arc::new(
            serde_json::from_value(serde_json::json!({
                "model": MODEL,
                "prompt": ["Hello world", "Hello again"],
                "stream": stream,
            }))
            .expect("a batched completion"),
        )
    };
    for stream in [false, true] {
        let (pipeline, heard, components, _worker) =
            hearing(GatedScheduler::default(), NO_DEADLINE).await;
        let response = complete(&pipeline, &components, batch(stream), None).await;
        assert_eq!(response.status(), http::StatusCode::OK, "stream: {stream}");
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("the body is read to its end");
        assert_eq!(
            said_after(&heard, 3).await,
            lease("completed Ok 200 in 3 out 2"),
            "stream: {stream}"
        );
    }

    let later = GatedScheduler {
        fail_late: Some(1),
        ..Default::default()
    };
    let (pipeline, heard, components, _worker) = hearing(later, NO_DEADLINE).await;
    let response = complete(&pipeline, &components, batch(false), None).await;
    assert_eq!(response.status(), http::StatusCode::INTERNAL_SERVER_ERROR);
    assert_eq!(said(&heard), lease("completed ServerError 500 in 3 out 2"));

    let scheduler = GatedScheduler {
        fail_first: true,
        ..Default::default()
    };
    let (pipeline, heard, components, _worker) = hearing(scheduler, NO_DEADLINE).await;
    let response = complete(&pipeline, &components, batch(false), None).await;
    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(said(&heard), lease("completed ServerError 503"));
}

#[tokio::test]
async fn the_answer_that_leaves_the_stage_bears_no_end_owed() {
    let scheduler = GatedScheduler {
        fail_always: true,
        ..Default::default()
    };
    let (pipeline, heard, components, _worker) = hearing(scheduler, NO_DEADLINE).await;

    let response = complete(&pipeline, &components, completion_request(false), None).await;

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(said(&heard), lease("completed ServerError 503"));
    assert!(!bears_untold_end(&response));
}

#[tokio::test]
async fn a_failed_answer_under_a_stock_spec_bears_no_end_owed() {
    let scheduler = GatedScheduler {
        fail_always: true,
        ..Default::default()
    };
    let calls = Arc::clone(&scheduler.started);
    let policies = Arc::new(placing("round_robin"));
    let (pipeline, components, _worker) = placed_by(policies, scheduler, NO_DEADLINE).await;

    let response = complete(&pipeline, &components, completion_request(false), None).await;

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(calls.load(Ordering::SeqCst), 1, "the worker was asked");
    assert!(!bears_untold_end(&response));
}

#[tokio::test]
async fn the_engine_hears_a_batch_whose_later_call_failed_once_by_its_status() {
    let scheduler = GatedScheduler {
        fail_call: Some(1),
        ..Default::default()
    };
    let (pipeline, heard, components, _worker) = hearing(scheduler, NO_DEADLINE).await;
    let batch: Arc<CompletionRequest> = Arc::new(
        serde_json::from_value(serde_json::json!({
            "model": MODEL,
            "prompt": ["Hello world", "Hello again"],
        }))
        .expect("a batched completion"),
    );

    let response = complete(&pipeline, &components, batch, None).await;

    assert_eq!(response.status(), http::StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(said(&heard), lease("completed ServerError 503"));
    assert!(!bears_untold_end(&response));
}
