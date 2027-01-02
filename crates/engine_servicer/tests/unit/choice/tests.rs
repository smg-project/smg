use std::{
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
    time::Instant,
};

use engine_zmq_adapter::FrontendFinish;
use futures::{Stream, StreamExt};
use smg_grpc_client::vllm_proto as vllm;
use tonic::{Code, Status};

use super::*;
use crate::{
    load_tracker::{ChoiceLoad, PrefillProbe, Submission},
    metrics::{Identity, ServicerMetrics, Snapshot},
    requests::{RequestRegistry, SHUTDOWN_MESSAGE},
    servicer::{Shared, WireState},
    stream::{Choices, RequestStream},
};

const INCOMPLETE_HANDLE: &str = "Encoder returned an incomplete ECCPU transfer handle";

struct FakeState(Shared);

impl WireState for FakeState {
    fn shared(&self) -> &Shared {
        &self.0
    }
}

fn state_with_metrics() -> (Arc<FakeState>, Arc<ServicerMetrics>) {
    let metrics = ServicerMetrics::new(
        &Identity {
            model: "served".to_string(),
            wire: "test",
            ranks: 1,
            max_model_len: 100,
            matches_string_stops: true,
            processes_media: false,
            reports_cache_hits: false,
            serves_realtime: false,
        },
        true,
    )
    .expect("metrics recorder");
    let state = Arc::new(FakeState(Shared::new(
        None,
        Arc::clone(&metrics),
        None,
        None,
    )));
    (state, metrics)
}

struct FakeEngine {
    parked: Option<vllm::GenerateResponse>,
}

impl FakeEngine {
    fn open() -> Self {
        Self { parked: None }
    }

    fn parked(handles_json: Option<&str>) -> Self {
        Self {
            parked: Some(vllm::GenerateResponse {
                response: Some(vllm::generate_response::Response::Complete(
                    vllm::GenerateComplete {
                        finish_reason: "length".to_string(),
                        ec_transfer_params_json: handles_json.map(str::to_string),
                        ..Default::default()
                    },
                )),
            }),
        }
    }
}

impl Stream for FakeEngine {
    type Item = Result<vllm::GenerateResponse, Status>;

    fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.get_mut().parked.take() {
            Some(item) => Poll::Ready(Some(Ok(item))),
            None => Poll::Pending,
        }
    }
}

impl FrontendFinish for FakeEngine {
    fn has_parked_complete(&self) -> bool {
        self.parked.is_some()
    }

    fn complete_aborted(&mut self) -> vllm::GenerateResponse {
        if let Some(parked) = self.parked.take() {
            return parked;
        }
        vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Complete(
                vllm::GenerateComplete {
                    finish_reason: "abort".to_string(),
                    ..Default::default()
                },
            )),
        }
    }

    fn complete_with_matched_stop(&mut self, matched: String) -> vllm::GenerateResponse {
        vllm::GenerateResponse {
            response: Some(vllm::generate_response::Response::Complete(
                vllm::GenerateComplete {
                    finish_reason: "stop".to_string(),
                    matched_stop: Some(vllm::generate_complete::MatchedStop::MatchedStopStr(
                        matched,
                    )),
                    ..Default::default()
                },
            )),
        }
    }
}

impl EngineChoice for FakeEngine {}

impl MatchesStops for FakeEngine {}

struct CheckedShape {
    required_handle: &'static str,
}

impl Shape for CheckedShape {
    type Engine = FakeEngine;
    type State = FakeState;
    type Response = vllm::GenerateResponse;

    fn convert(
        &self,
        _request_id: &str,
        _engine: Option<&FakeEngine>,
        response: vllm::GenerateResponse,
    ) -> vllm::GenerateResponse {
        response
    }

    fn completed(
        &self,
        _state: &FakeState,
        complete: &vllm::GenerateComplete,
    ) -> Result<(), Status> {
        let valid = complete
            .ec_transfer_params_json
            .as_deref()
            .and_then(|json| serde_json::from_str::<serde_json::Value>(json).ok())
            .and_then(|value| value.get(self.required_handle).cloned())
            .and_then(|handle| handle.as_object().cloned())
            .is_some_and(|handle| {
                handle
                    .get("peer_host")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|host| !host.is_empty())
                    && handle
                        .get("peer_port")
                        .and_then(serde_json::Value::as_u64)
                        .is_some_and(|port| (1..=65535).contains(&port))
            });
        if valid {
            Ok(())
        } else {
            Err(Status::internal(INCOMPLETE_HANDLE))
        }
    }
}

fn plain_stream(
    engine: FakeEngine,
) -> (
    Arc<RequestRegistry>,
    Arc<ServicerMetrics>,
    RequestStream<Plain<CheckedShape>>,
) {
    let (state, servicer_metrics) = state_with_metrics();
    let registry = Arc::clone(&state.shared().registry);
    let (registration, cancel) = registry.register("r1").expect("fresh id");
    let request_metrics = servicer_metrics.request(Instant::now(), Some(0), 4, Some(1), 1);
    let choice = Plain::new(
        state,
        Arc::from("r1"),
        engine,
        true,
        request_metrics.choice(),
        ChoiceLoad::new(0, 0, PrefillProbe::default()),
        CheckedShape {
            required_handle: "h0",
        },
    );
    let mut choices = Choices::new();
    choices.push(choice);
    (
        registry,
        servicer_metrics,
        RequestStream::new(choices, cancel, registration, request_metrics),
    )
}

fn complete_of(response: vllm::GenerateResponse) -> vllm::GenerateComplete {
    match response.response {
        Some(vllm::generate_response::Response::Complete(complete)) => complete,
        other => panic!("expected Complete, got {other:?}"),
    }
}

#[tokio::test]
async fn abort_refuses_parked_complete_with_incomplete_handle() {
    let (registry, metrics, mut stream) = plain_stream(FakeEngine::parked(Some(r#"{"h0":{}}"#)));
    assert_eq!(registry.abort(&["r1".to_string()]).unwrap(), 1);
    let status = stream
        .next()
        .await
        .expect("terminal item")
        .expect_err("incomplete handle must fail on abort");
    assert_eq!(status.code(), Code::Internal);
    assert_eq!(status.message(), INCOMPLETE_HANDLE);
    assert!(stream.next().await.is_none());
    drop(stream);
    let rendered = metrics.render(Snapshot::default());
    assert!(
        rendered.contains(
            r#"smg_servicer_request_errors_total{model="served",wire="test",code="internal"} 1"#
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains(r#"smg_servicer_requests_total{model="served",wire="test",rank="0",finish_reason="error"} 1"#),
        "{rendered}"
    );
}

#[tokio::test]
async fn shutdown_refuses_parked_complete_with_incomplete_handle() {
    let (registry, metrics, mut stream) = plain_stream(FakeEngine::parked(Some(r#"{"h0":{}}"#)));
    registry.cancel_all().unwrap();
    let status = stream
        .next()
        .await
        .expect("terminal item")
        .expect_err("incomplete handle must fail on shutdown");
    assert_eq!(status.code(), Code::Internal);
    assert_eq!(status.message(), INCOMPLETE_HANDLE);
    assert!(stream.next().await.is_none());
    drop(stream);
    let rendered = metrics.render(Snapshot::default());
    assert!(
        rendered.contains(
            r#"smg_servicer_request_errors_total{model="served",wire="test",code="internal"} 1"#
        ),
        "{rendered}"
    );
    assert!(
        rendered.contains(r#"smg_servicer_requests_total{model="served",wire="test",rank="0",finish_reason="error"} 1"#),
        "{rendered}"
    );
}

#[tokio::test]
async fn abort_and_shutdown_keep_parked_complete_with_valid_handles() {
    let valid = r#"{"h0":{"peer_host":"10.0.0.2","peer_port":5700}}"#;

    let (registry, _metrics, mut stream) = plain_stream(FakeEngine::parked(Some(valid)));
    assert_eq!(registry.abort(&["r1".to_string()]).unwrap(), 1);
    let done = complete_of(stream.next().await.unwrap().expect("valid handle on abort"));
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.ec_transfer_params_json.as_deref(), Some(valid));
    assert!(stream.next().await.is_none());

    let (registry, _metrics, mut stream) = plain_stream(FakeEngine::parked(Some(valid)));
    registry.cancel_all().unwrap();
    let done = complete_of(
        stream
            .next()
            .await
            .unwrap()
            .expect("valid handle on shutdown"),
    );
    assert_eq!(done.finish_reason, "length");
    assert_eq!(done.ec_transfer_params_json.as_deref(), Some(valid));
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn abort_of_open_choice_does_not_run_completed_check() {
    let (registry, metrics, mut stream) = plain_stream(FakeEngine::open());
    assert_eq!(registry.abort(&["r1".to_string()]).unwrap(), 1);
    let done = complete_of(stream.next().await.unwrap().expect("synthesized abort"));
    assert_eq!(done.finish_reason, "abort");
    assert!(stream.next().await.is_none());
    drop(stream);
    let rendered = metrics.render(Snapshot::default());
    assert!(
        rendered.contains(r#"smg_servicer_requests_total{model="served",wire="test",rank="0",finish_reason="abort"} 1"#),
        "{rendered}"
    );

    let (registry, _metrics, mut stream) = plain_stream(FakeEngine::open());
    registry.cancel_all().unwrap();
    let status = stream
        .next()
        .await
        .expect("shutdown cut")
        .expect_err("open choice is cut");
    assert_eq!(status.code(), Code::Unavailable);
    assert_eq!(status.message(), SHUTDOWN_MESSAGE);
    assert!(stream.next().await.is_none());
}

fn plain_choice(engine: FakeEngine) -> Plain<CheckedShape> {
    let (state, servicer_metrics) = state_with_metrics();
    let request_metrics = servicer_metrics.request(Instant::now(), Some(0), 4, Some(1), 1);
    Plain::new(
        state,
        Arc::from("r1"),
        engine,
        true,
        request_metrics.choice(),
        ChoiceLoad::new(0, 0, PrefillProbe::default()),
        CheckedShape {
            required_handle: "h0",
        },
    )
}

#[test]
fn direct_abort_and_finished_close_choice_on_handle_error() {
    let mut choice = plain_choice(FakeEngine::parked(Some(r#"{"h0":{}}"#)));
    assert!(choice.inner.as_ref().unwrap().has_parked_complete());
    let status = choice
        .abort()
        .expect("terminal result")
        .expect_err("incomplete handle must fail");
    assert_eq!(status.code(), Code::Internal);
    assert_eq!(status.message(), INCOMPLETE_HANDLE);
    assert!(!choice.is_open());
    assert!(choice.abort().is_none());

    let mut choice = plain_choice(FakeEngine::parked(Some(r#"{"h0":{}}"#)));
    let status = choice
        .finished()
        .expect("parked result")
        .expect_err("incomplete handle must fail");
    assert_eq!(status.code(), Code::Internal);
    assert_eq!(status.message(), INCOMPLETE_HANDLE);
    assert!(!choice.is_open());
    assert!(choice.finished().is_none());

    let mut wrapped = StopMatched::new(
        plain_choice(FakeEngine::parked(Some(r#"{"h0":{}}"#))),
        None,
        0,
    );
    let status = wrapped
        .finished()
        .expect("wrapped parked result")
        .expect_err("stop-matched wrapper must propagate handle error");
    assert_eq!(status.code(), Code::Internal);
    assert!(!wrapped.is_open());

    let mut wrapped = StopMatched::new(
        plain_choice(FakeEngine::parked(Some(r#"{"h0":{}}"#))),
        None,
        0,
    );
    let status = wrapped
        .abort()
        .expect("wrapped abort result")
        .expect_err("stop-matched wrapper must propagate handle error on abort");
    assert_eq!(status.code(), Code::Internal);
    assert!(!wrapped.is_open());
}

type SampleItem = (Option<PrefillSample>, vllm::GenerateResponse);

struct SampleEngine {
    items: std::collections::VecDeque<SampleItem>,
    sample: Option<PrefillSample>,
    suppressed: bool,
}

impl Stream for SampleEngine {
    type Item = Result<vllm::GenerateResponse, Status>;

    fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.items.pop_front() {
            Some((sample, item)) => {
                this.sample = sample;
                Poll::Ready(Some(Ok(item)))
            }
            None => Poll::Ready(None),
        }
    }
}

impl FrontendFinish for SampleEngine {
    fn has_parked_complete(&self) -> bool {
        false
    }

    fn complete_aborted(&mut self) -> vllm::GenerateResponse {
        vllm::GenerateResponse::default()
    }

    fn complete_with_matched_stop(&mut self, _matched: String) -> vllm::GenerateResponse {
        vllm::GenerateResponse::default()
    }
}

impl EngineChoice for SampleEngine {
    fn take_prefill_sample(&mut self) -> Option<PrefillSample> {
        self.sample.take()
    }

    fn suppresses_prefill_probe(&self) -> bool {
        self.suppressed
    }
}

struct PassThroughShape;

impl Shape for PassThroughShape {
    type Engine = SampleEngine;
    type State = FakeState;
    type Response = vllm::GenerateResponse;

    fn convert(
        &self,
        _request_id: &str,
        _engine: Option<&SampleEngine>,
        response: vllm::GenerateResponse,
    ) -> vllm::GenerateResponse {
        response
    }
}

fn chunk_item(
    token_ids: Vec<u32>,
    prompt_tokens: u32,
    cached_tokens: u32,
) -> vllm::GenerateResponse {
    vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Chunk(
            vllm::GenerateStreamChunk {
                token_ids,
                prompt_tokens,
                cached_tokens,
                ..Default::default()
            },
        )),
    }
}

fn complete_item(
    finish_reason: &str,
    prompt_tokens: u32,
    cached_tokens: u32,
) -> vllm::GenerateResponse {
    vllm::GenerateResponse {
        response: Some(vllm::generate_response::Response::Complete(
            vllm::GenerateComplete {
                finish_reason: finish_reason.to_string(),
                prompt_tokens,
                cached_tokens,
                ..Default::default()
            },
        )),
    }
}

#[tokio::test(start_paused = true)]
async fn prefill_probe_disarms_on_engine_sample_and_falls_back_when_absent() {
    use std::time::Duration;

    let (state, metrics) = state_with_metrics();
    let loads = &state.shared().loads;

    let start = tokio::time::Instant::now();
    let req_metrics = metrics.request(Instant::now(), Some(0), 200, Some(4), 1);
    let mut engine_timed = Plain::new(
        Arc::clone(&state),
        Arc::from("r-engine"),
        SampleEngine {
            items: std::collections::VecDeque::from([
                (None, chunk_item(vec![], 200, 0)),
                (
                    Some(PrefillSample::EngineInterval(200, 10.0, 10.5)),
                    chunk_item(vec![10], 200, 0),
                ),
                (None, complete_item("length", 200, 0)),
            ]),
            sample: None,
            suppressed: false,
        },
        true,
        req_metrics.choice(),
        ChoiceLoad::new(0, 0, PrefillProbe::armed(start)),
        PassThroughShape,
    );
    tokio::time::advance(Duration::from_millis(50)).await;
    while engine_timed.next().await.is_some() {}
    assert_eq!(
        loads.prefill_samples(0),
        1,
        "engine sample disarms armed probe and empty chunk does not fire early"
    );
    assert_eq!(loads.prefill_intervals(0), vec![(10.0, 10.5)]);

    let fallback_start = tokio::time::Instant::now();
    let fallback_metrics = metrics.request(Instant::now(), Some(1), 100, Some(4), 1);
    let mut fallback = Plain::new(
        Arc::clone(&state),
        Arc::from("r-fallback"),
        SampleEngine {
            items: std::collections::VecDeque::from([
                (None, chunk_item(vec![], 100, 0)),
                (None, chunk_item(vec![10], 100, 20)),
                (None, complete_item("length", 100, 20)),
            ]),
            sample: None,
            suppressed: false,
        },
        true,
        fallback_metrics.choice(),
        ChoiceLoad::new(1, 0, PrefillProbe::armed(fallback_start)),
        PassThroughShape,
    );
    tokio::time::advance(Duration::from_millis(40)).await;
    while fallback.next().await.is_some() {}
    assert_eq!(loads.prefill_samples(1), 1);
    let hit_rate = loads.estimate(1, 0).cache_hit_rate;
    assert!(
        (hit_rate - 0.2).abs() < 1e-9,
        "prompt counted at the first token: {hit_rate}"
    );

    let suppressed_start = tokio::time::Instant::now();
    let suppressed_metrics = metrics.request(Instant::now(), Some(2), 100, Some(4), 1);
    let mut suppressed = Plain::new(
        Arc::clone(&state),
        Arc::from("r-suppressed"),
        SampleEngine {
            items: std::collections::VecDeque::from([
                (None, chunk_item(vec![10], 100, 0)),
                (None, complete_item("length", 100, 0)),
            ]),
            sample: None,
            suppressed: true,
        },
        true,
        suppressed_metrics.choice(),
        ChoiceLoad::new(2, 0, PrefillProbe::armed(suppressed_start)),
        PassThroughShape,
    );
    tokio::time::advance(Duration::from_millis(40)).await;
    while suppressed.next().await.is_some() {}
    assert_eq!(
        loads.prefill_samples(2),
        0,
        "suppressed choice must disarm armed probe"
    );
}

#[tokio::test(start_paused = true)]
async fn zero_token_chunk_defers_first_output_pending_drop_and_probe() {
    use std::time::Duration;

    let (state, metrics) = state_with_metrics();
    let loads = &state.shared().loads;

    let token_id: Arc<str> = Arc::from("r-empty-then-token");
    let token_probe = loads.submit(Submission {
        request_id: &token_id,
        rank: 0,
        prompt_tokens: 100,
        at: tokio::time::Instant::now(),
    });
    assert_eq!(loads.pending(), 1);
    let token_metrics = metrics.request(Instant::now(), Some(0), 100, Some(4), 1);
    let mut token_choice = Plain::new(
        Arc::clone(&state),
        Arc::clone(&token_id),
        SampleEngine {
            items: std::collections::VecDeque::from([
                (None, chunk_item(vec![], 100, 0)),
                (None, chunk_item(vec![10], 100, 20)),
                (None, complete_item("length", 100, 20)),
            ]),
            sample: None,
            suppressed: false,
        },
        true,
        token_metrics.choice(),
        ChoiceLoad::new(0, 0, token_probe),
        PassThroughShape,
    );
    tokio::time::advance(Duration::from_millis(20)).await;
    assert!(token_choice.next().await.unwrap().is_ok());
    assert_eq!(loads.pending(), 1);
    assert_eq!(loads.prefill_samples(0), 0);
    let before_token = loads.estimate(0, 1);
    assert_eq!(before_token.queued_token_work, 100);
    assert_eq!(before_token.cache_hit_rate, 0.0);

    tokio::time::advance(Duration::from_millis(20)).await;
    assert!(token_choice.next().await.unwrap().is_ok());
    assert_eq!(loads.pending(), 0);
    assert_eq!(loads.prefill_samples(0), 1);
    let after_token = loads.estimate(0, 1);
    assert!((after_token.cache_hit_rate - 0.2).abs() < 1e-9);
    assert!(token_choice.next().await.unwrap().is_ok());
    assert!(token_choice.next().await.is_none());
    assert_eq!(loads.prefill_samples(0), 1);

    let done_id: Arc<str> = Arc::from("r-empty-then-complete");
    let done_probe = loads.submit(Submission {
        request_id: &done_id,
        rank: 1,
        prompt_tokens: 100,
        at: tokio::time::Instant::now(),
    });
    assert_eq!(loads.pending(), 1);
    let done_metrics = metrics.request(Instant::now(), Some(1), 100, Some(0), 1);
    let mut done_choice = Plain::new(
        Arc::clone(&state),
        Arc::clone(&done_id),
        SampleEngine {
            items: std::collections::VecDeque::from([
                (None, chunk_item(vec![], 100, 0)),
                (None, complete_item("length", 100, 25)),
            ]),
            sample: None,
            suppressed: false,
        },
        true,
        done_metrics.choice(),
        ChoiceLoad::new(1, 0, done_probe),
        PassThroughShape,
    );
    tokio::time::advance(Duration::from_millis(20)).await;
    assert!(done_choice.next().await.unwrap().is_ok());
    assert_eq!(loads.pending(), 1);
    assert_eq!(loads.prefill_samples(1), 0);

    tokio::time::advance(Duration::from_millis(20)).await;
    assert!(done_choice.next().await.unwrap().is_ok());
    assert!(done_choice.next().await.is_none());
    assert_eq!(loads.pending(), 0);
    assert_eq!(loads.prefill_samples(1), 1);
    assert!((loads.estimate(1, 0).cache_hit_rate - 0.25).abs() < 1e-9);
}
