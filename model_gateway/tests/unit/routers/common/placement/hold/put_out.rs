//! Preemption before the response head goes out yields a 503. Once the head is out, preemption
//! leaves it intact and ends the body.

use std::{
    convert::Infallible,
    pin::pin,
    sync::atomic::{AtomicBool, Ordering},
    task::{Context, Poll, Wake, Waker},
};

use axum::body::Body;
use bytes::Bytes;
use http_body_util::BodyExt;
use smg_grand_central::document::QueuePreemptible;
use tokio::sync::mpsc;
use tokio_stream::{wrappers::ReceiverStream, StreamExt};

use super::*;
use crate::middleware::edge_body::at_the_edge;

const UNDER: i32 = -200;

const OVER: i32 = -100;

const PUT_OUT_ROWS: &str = "smg_policy_admission_preempted_total{";

fn with_the_right() -> (Arc<WorkerRegistry>, PolicyRegistry) {
    banded(serde_json::json!({ "can_preempt": true }))
}

fn under_always() -> (Arc<WorkerRegistry>, PolicyRegistry) {
    let mut spec = banded_spec(serde_json::json!({ "can_preempt": true }));
    let batch = spec.admissions.get_mut("batch").expect("the admission");
    let scheduler = batch.scheduler.as_mut().expect("the scheduler");
    scheduler.queues[0].preemptible = QueuePreemptible::Always;
    single_under(&spec)
}

#[derive(Default)]
struct Noted(AtomicBool);

impl Wake for Noted {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::Release);
    }
}

impl Noted {
    fn woken(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

fn poll_noting<F: Future>(parked: Pin<&mut F>) -> (Poll<F::Output>, Arc<Noted>) {
    let noted = Arc::new(Noted::default());
    let waker = Waker::from(Arc::clone(&noted));
    let polled = parked.poll(&mut Context::from_waker(&waker));
    (polled, noted)
}

fn arrival(registry: &WorkerRegistry, policies: &PolicyRegistry) -> Turning {
    let hold = RequestHold::default();
    let asked = ask_as(registry, policies, ("", OVER), &hold);
    assert!(asked.is_err(), "the load limit is full");
    assert!(hold.waits(), "the arrival takes a ticket");
    turn(hold, policies).expect("the arrival waits")
}

async fn placed_at_its_turn(
    turning: Turning,
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
) {
    let hold = turning.await.expect("the arrival's turn comes");
    let placed = ask_as(registry, policies, ("", OVER), &hold);
    assert!(placed.is_ok(), "the arrival is placed at its turn");
}

fn put_out_rows(policies: &PolicyRegistry) -> Vec<String> {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    let rows = page.lines().filter(|row| row.starts_with(PUT_OUT_ROWS));
    rows.map(str::to_owned).collect()
}

fn assert_put_out(refusal: &Response) {
    let unavailable = StatusCode::SERVICE_UNAVAILABLE;
    assert_eq!(read(refusal), (unavailable, PREEMPTED_CODE, Some("1")));
    let marked = refusal.headers().get(HEADER_X_SMG_PREEMPTED);
    let marked = marked.map(|sent| sent.to_str().expect("a word"));
    assert_eq!(marked, Some("true"));
}

#[tokio::test(start_paused = true)]
async fn a_request_put_out_ahead_of_its_head_reads_503_under_its_own_code() {
    let (registry, policies) = with_the_right();
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let _placed = placed.expect("the load limit has room");
        std::future::pending::<Response>().await
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, wake) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the worker is silent");
    assert!(!wake.woken(), "nobody put the request out yet");
    let began = tokio::time::Instant::now();
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a request that was put out");
    };
    let waited = began.elapsed();
    assert!(
        waited < Duration::from_secs(1),
        "inside a second: {waited:?}"
    );
    assert_put_out(&refusal);
    // The victim's band has no queue of its own, so its label is `other`.
    let counted = format!(r#"{PUT_OUT_ROWS}admission="batch",band="other",by_band="{OVER}"}} 1"#);
    assert_eq!(put_out_rows(&policies), [counted]);
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_pair_put_out_ahead_of_its_head_reads_the_same_503() {
    let right = serde_json::to_value(banded_spec(serde_json::json!({ "can_preempt": true })));
    let right = right.expect("the spec's text");
    let mut text = serde_json::to_value(holding_spec(60_000, true)).expect("the spec's text");
    let scheduler = &right["admissions"]["batch"]["scheduler"];
    text["admissions"]["batch"]["scheduler"] = scheduler.clone();
    let spec: PolicySpec = serde_json::from_value(text).expect("a pair's spec with the right");
    let registry = Arc::new(one_pair());
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    policies.set_engine(engine_under(&registry, &spec));
    let pairs = pairs_of(&registry, &policies);
    let ask =
        |band: i32, hold: &RequestHold| ask_pair_as(&registry, &policies, &pairs, ("", band), hold);
    let work = async {
        let hold = RequestHold::default();
        let _placed = ask(UNDER, &hold).expect("the load limit has room");
        std::future::pending::<Response>().await
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, wake) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the pair's workers are silent");
    let hold = RequestHold::default();
    assert!(ask(OVER, &hold).is_err(), "the load limit is full");
    assert!(hold.waits(), "the arrival's pair takes a ticket");
    let turning = turn(hold, &policies).expect("the arrival's pair waits");
    until("the put-out's own wake", || wake.woken()).await;
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a pair that was put out");
    };
    assert_put_out(&refusal);
    let hold = turning.await.expect("the arrival's turn comes");
    assert!(ask(OVER, &hold).is_ok(), "the arrival's pair is placed");
}

#[tokio::test(start_paused = true)]
async fn a_request_put_out_beside_its_ready_head_reads_the_503() {
    use tokio::sync::oneshot;

    let (registry, policies) = with_the_right();
    let (answers, answered) = oneshot::channel::<()>();
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let placed = placed.expect("the load limit has room");
        answered.await.expect("the worker answers");
        stream_over(placed).1
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the worker has not answered yet");
    let turning = arrival(&registry, &policies);
    answers.send(()).expect("the work waits for its worker");
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a request that was put out");
    };
    assert_put_out(&refusal);
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_request_put_out_reads_the_503_where_its_work_asks_again_in_that_poll() {
    use tokio::sync::oneshot;

    let (registry, policies) = with_the_right();
    let (retries, retried) = oneshot::channel::<()>();
    let work = async {
        let hold = RequestHold::default();
        let first = ask_as(&registry, &policies, ("", UNDER), &hold);
        let first = first.expect("the load limit has room");
        retried.await.expect("the case tells the retry");
        drop(first);
        let hold = RequestHold::default();
        let _again = ask_as(&registry, &policies, ("", UNDER), &hold);
        std::future::pending::<Response>().await
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the request waits for the case");
    let turning = arrival(&registry, &policies);
    retries.send(()).expect("the work waits for the case");
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a request that was put out");
    };
    assert_put_out(&refusal);
    assert_eq!(put_out_rows(&policies).len(), 1, "one request is put out");
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_request_placed_at_its_tickets_turn_is_listed_and_is_put_out() {
    let (registry, policies) = with_the_right();
    let hold = RequestHold::default();
    let ahead = ask_as(&registry, &policies, ("", UNDER), &hold);
    let ahead = ahead.expect("the load limit has room");
    let work = async {
        let hold = RequestHold::default();
        let asked = ask_as(&registry, &policies, ("", UNDER), &hold);
        assert!(asked.is_err(), "the load limit is full");
        let turning = turn(hold, &policies).expect("the request waits");
        let hold = turning.await.expect("the request's turn comes");
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let _placed = placed.expect("the request is placed at its turn");
        std::future::pending::<Response>().await
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, turned) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the request waits for its turn");
    drop(ahead);
    until("the turn's wake", || turned.woken()).await;
    let (parked, wake) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the worker is silent");
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a request that was put out");
    };
    assert_put_out(&refusal);
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_second_placing_call_behind_one_that_placed_is_not_listed_and_is_not_put_out() {
    use tokio::sync::oneshot;

    let (registry, policies) = with_the_right();
    let (ends, ended) = oneshot::channel::<()>();
    let work = async {
        let hold = RequestHold::default();
        let first = ask_as(&registry, &policies, ("", UNDER), &hold);
        drop(first.expect("the load limit has room"));
        let hold = RequestHold::default();
        let second = ask_as(&registry, &policies, ("", UNDER), &hold);
        let _second = second.expect("the first placement left its room");
        ended.await.expect("the case ends the work");
        head(StatusCode::OK)
    };
    let mut retried = pin!(watched(&policies, work));
    let (parked, wake) = poll_noting(retried.as_mut());
    assert!(parked.is_pending(), "the second placement stands");
    let mut turning = arrival(&registry, &policies);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!wake.woken(), "nothing wakes the watch");
    let waits = futures::poll!(&mut turning).is_pending();
    assert!(waits, "the arrival waits behind the second placement");
    assert!(put_out_rows(&policies).is_empty(), "nobody is put out");
    ends.send(()).expect("the work waits for the case");
    let answer = retried.await;
    assert_eq!(answer.status(), StatusCode::OK);
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_request_that_committed_is_put_out_no_more() {
    use tokio::sync::oneshot;

    let (registry, policies) = under_always();
    let (ends, ended) = oneshot::channel::<()>();
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let _placed = placed.expect("the load limit has room");
        assert!(committed(), "nobody put the request out");
        ended.await.expect("the case ends the work");
        head(StatusCode::OK)
    };
    let mut running = pin!(watched(&policies, work));
    let (parked, wake) = poll_noting(running.as_mut());
    assert!(parked.is_pending(), "the placement stands");
    let mut turning = arrival(&registry, &policies);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!wake.woken(), "nothing wakes the watch");
    let waits = futures::poll!(&mut turning).is_pending();
    assert!(waits, "the arrival waits behind the placement");
    assert!(put_out_rows(&policies).is_empty(), "nobody is put out");
    ends.send(()).expect("the work waits for the case");
    let answer = running.await;
    assert_eq!(answer.status(), StatusCode::OK);
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_request_put_out_ahead_of_its_tools_runs_none() {
    use tokio::sync::oneshot;

    let (registry, policies) = under_always();
    let (answers, answered) = oneshot::channel::<()>();
    let ran = AtomicBool::new(false);
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let placed = placed.expect("the load limit has room");
        answered.await.expect("the worker answers");
        drop(placed);
        ran.store(committed(), Ordering::Release);
        head(StatusCode::OK)
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the worker has not answered yet");
    let turning = arrival(&registry, &policies);
    answers.send(()).expect("the work waits for its worker");
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a request that was put out");
    };
    assert_put_out(&refusal);
    assert!(!ran.load(Ordering::Acquire), "no tool of the request ran");
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_route_that_committed_ahead_of_its_placing_call_is_not_listed() {
    use tokio::sync::oneshot;

    let (registry, policies) = with_the_right();
    let (ends, ended) = oneshot::channel::<()>();
    let work = async {
        assert!(committed(), "no wait stands yet");
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let _placed = placed.expect("the load limit has room");
        ended.await.expect("the case ends the work");
        head(StatusCode::OK)
    };
    let mut running = pin!(watched(&policies, work));
    let (parked, wake) = poll_noting(running.as_mut());
    assert!(parked.is_pending(), "the placement stands");
    let mut turning = arrival(&registry, &policies);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!wake.woken(), "nothing wakes the watch");
    let waits = futures::poll!(&mut turning).is_pending();
    assert!(waits, "the arrival waits behind the placement");
    assert!(put_out_rows(&policies).is_empty(), "nobody is put out");
    ends.send(()).expect("the work waits for the case");
    let answer = running.await;
    assert_eq!(answer.status(), StatusCode::OK);
    placed_at_its_turn(turning, &registry, &policies).await;
}

fn head(status: StatusCode) -> Response {
    let mut head = Response::new(Body::empty());
    *head.status_mut() = status;
    head
}

async fn lends_a_cell(policies: &PolicyRegistry) -> bool {
    let work = async {
        let lent = PUT_OUT.try_with(|_| ()).is_ok();
        head(if lent {
            StatusCode::OK
        } else {
            StatusCode::NO_CONTENT
        })
    };
    watched(policies, work).await.status() == StatusCode::OK
}

#[tokio::test]
async fn a_watch_lends_its_cell_under_a_spec_with_the_right_alone() {
    let (_registry, policies) = with_the_right();
    assert!(lends_a_cell(&policies).await, "the right lends the cell");
    let (_registry, policies) = banded(serde_json::json!({}));
    assert!(!lends_a_cell(&policies).await, "no right, no cell");
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    assert!(!lends_a_cell(&policies).await, "no engine, no cell");
}

#[tokio::test(start_paused = true)]
async fn a_request_placed_outside_a_watch_is_not_put_out() {
    let (registry, policies) = with_the_right();
    let hold = RequestHold::default();
    let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
    let placed = placed.expect("the load limit has room");
    let mut turning = arrival(&registry, &policies);
    tokio::time::sleep(Duration::from_secs(1)).await;
    let waits = futures::poll!(&mut turning).is_pending();
    assert!(waits, "the arrival waits behind the placed request");
    assert!(put_out_rows(&policies).is_empty(), "nobody is put out");
    drop(placed);
    placed_at_its_turn(turning, &registry, &policies).await;
}

fn stream_over(placed: Placed) -> (mpsc::Sender<Result<Bytes, Infallible>>, Response) {
    let (worker, frames) = mpsc::channel(1);
    let frames = ReceiverStream::new(frames).map(move |frame| {
        let _kept: &Placed = &placed;
        frame
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(http::header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(frames))
        .map(|response| (worker, response))
        .expect("sse response")
}

fn assert_policy_preempted_sse_frame(frame: &[u8]) {
    let text = std::str::from_utf8(frame).expect("utf-8 sse frame");
    let data = text
        .strip_prefix("data: ")
        .and_then(|rest| rest.strip_suffix("\n\n"))
        .unwrap_or_else(|| panic!("expected single SSE data frame, got {text:?}"));
    assert!(!text.contains("[DONE]"), "unexpected [DONE] in {text:?}");
    let parsed: serde_json::Value = serde_json::from_str(data).expect("json error event");
    assert_eq!(parsed["error"]["type"], "stream_error", "{parsed}");
    assert_eq!(parsed["error"]["code"], PREEMPTED_CODE, "{parsed}");
    assert!(
        parsed["error"]["message"]
            .as_str()
            .is_some_and(|msg| !msg.is_empty()),
        "{parsed}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_stream_put_out_behind_its_head_emits_policy_preempted_error_without_done() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    let (registry, policies) = with_the_right();
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let mut worker = None;
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        worker = Some(frames);
        head
    };
    let head = watched(&policies, work).await;
    assert_eq!(head.status(), StatusCode::OK);
    let mut body = at_the_edge(head).into_body();
    let (turning, waited) = {
        let mut frame = pin!(body.frame());
        let (parked, wake) =
            ::metrics::with_local_recorder(&recorder, || poll_noting(frame.as_mut()));
        assert!(parked.is_pending(), "the worker sent no frame");
        let began = tokio::time::Instant::now();
        let turning = arrival(&registry, &policies);
        until("the put-out's own wake", || wake.woken()).await;
        let (ended, _) = ::metrics::with_local_recorder(&recorder, || poll_noting(frame.as_mut()));
        let Poll::Ready(Some(Ok(event))) = ended else {
            panic!("expected policy_preempted SSE frame");
        };
        assert_policy_preempted_sse_frame(event.data_ref().expect("data frame"));
        (turning, began.elapsed())
    };
    let tail =
        ::metrics::with_local_recorder(&recorder, || futures::executor::block_on(body.frame()));
    assert!(tail.is_none(), "no [DONE] or trailing frame after error");
    assert!(
        waited < Duration::from_secs(1),
        "inside a second: {waited:?}"
    );
    assert!(worker.is_some(), "the worker's end stood open throughout");
    placed_at_its_turn(turning, &registry, &policies).await;

    let page = handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_http_responses_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{page}");
    assert!(rows[0].contains(r#"status_code="200""#), "{rows:?}");
    assert!(rows[0].contains(r#"error_code="stream_error""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
}

#[tokio::test(start_paused = true)]
async fn a_stream_put_out_behind_the_head_of_a_fallible_path_emits_policy_preempted_error() {
    let (registry, policies) = with_the_right();
    let mut worker = None;
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        worker = Some(frames);
        Ok::<Response, &'static str>(head)
    };
    let head = watched_result(&policies, work)
        .await
        .expect("the path answers");
    assert_eq!(head.status(), StatusCode::OK);
    let mut body = at_the_edge(head).into_body();
    let turning = {
        let mut frame = pin!(body.frame());
        let (parked, wake) = poll_noting(frame.as_mut());
        assert!(parked.is_pending(), "the worker sent no frame");
        let turning = arrival(&registry, &policies);
        until("the put-out's own wake", || wake.woken()).await;
        let (ended, _) = poll_noting(frame.as_mut());
        let Poll::Ready(Some(Ok(event))) = ended else {
            panic!("expected policy_preempted SSE frame");
        };
        assert_policy_preempted_sse_frame(event.data_ref().expect("data frame"));
        turning
    };
    assert!(body.frame().await.is_none(), "no [DONE] after error");
    assert!(worker.is_some(), "the worker's end stood open throughout");
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[test]
fn a_stream_put_out_ahead_of_a_ready_first_frame_emits_policy_preempted_error() {
    use crate::observability::metrics::{metrics_labels, Metrics};

    let rendered = run_with_metrics(|| async {
        let (registry, policies) = under_always();
        let mut worker = None;
        let work = async {
            Metrics::record_router_request(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                "m",
                metrics_labels::ENDPOINT_CHAT,
                "true",
            );
            let hold = RequestHold::default();
            let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
            let (frames, head) = stream_over(placed.expect("the load limit has room"));
            worker = Some(frames);
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                "m",
                metrics_labels::ENDPOINT_CHAT,
                Duration::from_millis(5),
            );
            head
        };
        let head = watched(&policies, work).await;
        let worker = worker.expect("the work ran");
        let mut body = at_the_edge(head).into_body();
        let turning = arrival(&registry, &policies);
        let first = Bytes::from_static(b"data: 1\n\n");
        worker.send(Ok(first)).await.expect("the body's end stands");
        let event = body
            .frame()
            .await
            .expect("policy_preempted frame")
            .expect("ok frame");
        assert_policy_preempted_sse_frame(event.data_ref().expect("data frame"));
        assert!(body.frame().await.is_none(), "no [DONE] after error");
        placed_at_its_turn(turning, &registry, &policies).await;
    });

    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}\n{rendered}");
    assert!(http_rows[0].contains(r#"status_code="200""#));
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));
    assert!(http_rows[0].ends_with(" 1"));

    let router_err = metric_lines(&rendered, "smg_router_request_errors_total{");
    assert_eq!(router_err.len(), 1, "{router_err:?}\n{rendered}");
    assert!(router_err[0].contains(r#"error_type="unavailable""#));
    assert!(router_err[0].contains(r#"reason="overload_shed""#));
    assert!(router_err[0].ends_with(" 1"));
    assert!(
        !rendered.contains("smg_router_request_duration_seconds"),
        "preempted stream must not record success duration:\n{rendered}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_stream_whose_first_frame_went_is_not_put_out() {
    let (registry, policies) = under_always();
    let mut worker = None;
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        worker = Some(frames);
        head
    };
    let head = watched(&policies, work).await;
    let worker = worker.expect("the work ran");
    let mut body = at_the_edge(head).into_body();
    let first = Bytes::from_static(b"data: 1\n\n");
    worker
        .send(Ok(first.clone()))
        .await
        .expect("the body reads");
    let read = body.frame().await.expect("a frame").expect("no error");
    assert_eq!(read.into_data().ok(), Some(first));
    let mut turning = arrival(&registry, &policies);
    tokio::time::sleep(Duration::from_secs(1)).await;
    let waits = futures::poll!(&mut turning).is_pending();
    assert!(waits, "the arrival waits behind the stream");
    let next = Bytes::from_static(b"data: 2\n\n");
    worker
        .send(Ok(next.clone()))
        .await
        .expect("the body reads on");
    let read = body.frame().await.expect("a frame").expect("no error");
    assert_eq!(read.into_data().ok(), Some(next));
    assert!(put_out_rows(&policies).is_empty(), "nobody is put out");
    drop(body);
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test]
async fn a_preempted_handback_answers_503_instead_of_returning_err() {
    let (registry, policies) = with_the_right();
    let mut turning = None;
    let work = async {
        let hold = RequestHold::default();
        let placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        turning = Some(arrival(&registry, &policies));
        drop(placed);
        Err::<Response, &'static str>("handed_back")
    };
    let answer = watched_result(&policies, work)
        .await
        .expect("a ready preemption must answer 503 instead of returning Err");
    assert_eq!(answer.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        answer.headers().get("x-smg-preempted"),
        Some(&HeaderValue::from_static("true"))
    );
    placed_at_its_turn(turning.expect("arrival queued"), &registry, &policies).await;
}

#[tokio::test]
async fn a_handback_nobody_put_out_stays_a_handback() {
    let (registry, policies) = with_the_right();
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        drop(placed.expect("the load limit has room"));
        Err::<Response, &'static str>("handed_back")
    };
    let back = watched_result(&policies, work).await;
    assert_eq!(back.err(), Some("handed_back"));
    assert!(put_out_rows(&policies).is_empty(), "nobody is put out");
}

#[test]
fn a_watch_holds_its_work_once() {
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let work = || async {
        let held = [7u8; 4096];
        tokio::task::yield_now().await;
        std::hint::black_box(&held);
        head(StatusCode::OK)
    };
    let handing_back = || async { Ok::<_, ()>(work().await) };
    let alone = size_of_val(&work());
    let answering = size_of_val(&watched(&policies, work()));
    let fallible = size_of_val(&watched_result(&policies, handing_back()));
    assert!(
        answering < alone + 256 && fallible < alone + 256,
        "a work of {alone} bytes watched takes {answering}, and {fallible} where it may hand back"
    );
}

#[tokio::test(start_paused = true)]
async fn a_watched_request_put_out_records_unavailable_overload_shed_router_error() {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::observability::metrics::{metrics_labels, Metrics};

    for (router_type, backend_type, connection_mode) in [
        (
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
        ),
        (
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_PD,
            metrics_labels::CONNECTION_HTTP,
        ),
        (
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
        ),
        (
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_PD,
            metrics_labels::CONNECTION_GRPC,
        ),
    ] {
        let (registry, policies) = with_the_right();
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let work = async {
            Metrics::record_router_request(
                router_type,
                backend_type,
                connection_mode,
                "m",
                metrics_labels::ENDPOINT_CHAT,
                "false",
            );
            let hold = RequestHold::default();
            let _placed =
                ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
            std::future::pending::<Response>().await
        };
        let mut victim = pin!(watched(&policies, work));
        let (parked, wake) =
            ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
        assert!(parked.is_pending());
        let turning = arrival(&registry, &policies);
        until("the put-out's own wake", || wake.woken()).await;
        let (answer, _) =
            ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
        let Poll::Ready(refusal) = answer else {
            panic!("the watch answers a request that was put out");
        };
        assert_put_out(&refusal);
        placed_at_its_turn(turning, &registry, &policies).await;

        let page = handle.render();
        let rows: Vec<&str> = page
            .lines()
            .filter(|line| line.starts_with("smg_router_request_errors_total{"))
            .collect();
        assert_eq!(rows.len(), 1, "{router_type}/{backend_type}: {rows:?}");
        for expected in [
            format!(r#"router_type="{router_type}""#),
            format!(r#"backend_type="{backend_type}""#),
            format!(r#"connection_mode="{connection_mode}""#),
            r#"model="m""#.to_string(),
            r#"endpoint="chat""#.to_string(),
            r#"error_type="unavailable""#.to_string(),
            r#"reason="overload_shed""#.to_string(),
        ] {
            assert!(
                rows[0].contains(&expected),
                "{router_type}/{backend_type}: missing {expected} in {}",
                rows[0]
            );
        }
        assert!(rows[0].ends_with(" 1"), "{}", rows[0]);
    }
}

#[tokio::test(start_paused = true)]
async fn a_watched_preemption_does_not_double_count_and_a_drop_records_no_error() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use tokio::sync::oneshot;

    use crate::{
        observability::metrics::{metrics_labels, Metrics},
        routers::grpc::utils::{error_reason_for_response, error_type_for_response},
    };

    let (registry, policies) = with_the_right();
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let (go, ready) = oneshot::channel::<()>();
    let work = async {
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_PD,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_CHAT,
            "false",
        );
        let hold = RequestHold::default();
        let _placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        ready.await.expect("wake work");
        let answer = preempted(None);
        Metrics::record_router_error(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_PD,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_CHAT,
            error_type_for_response(&answer),
            error_reason_for_response(&answer),
        );
        answer
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
    assert!(parked.is_pending());
    let turning = arrival(&registry, &policies);
    go.send(()).expect("signal work");
    let (answer, _) = ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a request that was put out");
    };
    assert_put_out(&refusal);
    placed_at_its_turn(turning, &registry, &policies).await;

    let page = handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(rows[0].contains(r#"error_type="unavailable""#), "{rows:?}");
    assert!(rows[0].contains(r#"reason="overload_shed""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");

    let (registry, policies) = with_the_right();
    let drop_recorder = PrometheusBuilder::new().build_recorder();
    let drop_handle = drop_recorder.handle();
    ::metrics::with_local_recorder(&drop_recorder, || {
        let work = async {
            Metrics::record_router_request(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                "m",
                metrics_labels::ENDPOINT_CHAT,
                "false",
            );
            let hold = RequestHold::default();
            let _placed =
                ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
            std::future::pending::<Response>().await
        };
        let mut disconnected = pin!(watched(&policies, work));
        let (parked, _) = poll_noting(disconnected.as_mut());
        assert!(parked.is_pending());
    });
    let page = drop_handle.render();
    assert!(
        !page.contains("smg_router_request_errors_total{"),
        "client disconnect must record no router error:\n{page}"
    );
}

#[tokio::test(start_paused = true)]
async fn a_backend_500_racing_preemption_records_only_the_winning_response_error() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use tokio::sync::oneshot;

    use crate::{
        observability::metrics::{metrics_labels, Metrics},
        routers::{
            error,
            grpc::utils::{error_reason_for_response, error_type_for_response},
        },
    };

    let (registry, policies) = with_the_right();
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let (go, ready) = oneshot::channel::<()>();
    let work = async {
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_CHAT,
            "false",
        );
        let hold = RequestHold::default();
        let _placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        ready.await.expect("wake work");
        let answer = error::internal_error("backend_failure", "boom");
        Metrics::record_router_error(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_CHAT,
            error_type_for_response(&answer),
            error_reason_for_response(&answer),
        );
        answer
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
    assert!(parked.is_pending());
    let turning = arrival(&registry, &policies);
    go.send(()).expect("signal work");
    let (answer, _) = ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a request that was put out");
    };
    assert_put_out(&refusal);
    placed_at_its_turn(turning, &registry, &policies).await;

    let page = handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(rows[0].contains(r#"error_type="unavailable""#), "{rows:?}");
    assert!(rows[0].contains(r#"reason="overload_shed""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");

    let (registry, policies) = with_the_right();
    let winner_recorder = PrometheusBuilder::new().build_recorder();
    let winner_handle = winner_recorder.handle();
    let (go, ready) = oneshot::channel::<()>();
    let work = async {
        Metrics::record_router_request(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_CHAT,
            "false",
        );
        let hold = RequestHold::default();
        let _placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        ready.await.expect("wake work");
        let answer = error::internal_error("backend_failure", "boom");
        Metrics::record_router_error(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_CHAT,
            error_type_for_response(&answer),
            error_reason_for_response(&answer),
        );
        answer
    };
    let mut watched_err = pin!(watched(&policies, work));
    let (parked, _) =
        ::metrics::with_local_recorder(&winner_recorder, || poll_noting(watched_err.as_mut()));
    assert!(parked.is_pending());
    go.send(()).expect("signal work");
    let (answer, _) =
        ::metrics::with_local_recorder(&winner_recorder, || poll_noting(watched_err.as_mut()));
    let Poll::Ready(failure) = answer else {
        panic!("the watch forwards the backend 500 when nobody put the request out");
    };
    assert_eq!(failure.status(), StatusCode::INTERNAL_SERVER_ERROR);

    let page = winner_handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(
        rows[0].contains(r#"error_type="backend_error""#),
        "{rows:?}"
    );
    assert!(rows[0].contains(r#"reason="internal""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
}

#[tokio::test(start_paused = true)]
async fn a_completed_ok_racing_preemption_records_only_the_preemption_error_and_no_duration() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use tokio::sync::oneshot;

    use crate::observability::metrics::{metrics_labels, Metrics};

    let (registry, policies) = with_the_right();
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let (go, ready) = oneshot::channel::<()>();
    let work = async {
        Metrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
            "m",
            metrics_labels::ENDPOINT_RESPONSES,
            "false",
        );
        let hold = RequestHold::default();
        let _placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        ready.await.expect("wake work");
        Metrics::record_router_duration(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
            "m",
            metrics_labels::ENDPOINT_RESPONSES,
            Duration::from_millis(25),
        );
        head(StatusCode::OK)
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
    assert!(parked.is_pending());
    let turning = arrival(&registry, &policies);
    go.send(()).expect("signal work");
    let (answer, _) = ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a request that was put out");
    };
    assert_put_out(&refusal);
    placed_at_its_turn(turning, &registry, &policies).await;

    let page = handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{page}");
    assert!(rows[0].contains(r#"endpoint="responses""#), "{rows:?}");
    assert!(rows[0].contains(r#"error_type="unavailable""#), "{rows:?}");
    assert!(rows[0].contains(r#"reason="overload_shed""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
    assert!(
        !page.contains("smg_router_request_duration_seconds"),
        "preempted request must record no success duration:\n{page}"
    );

    let (registry, policies) = with_the_right();
    let ok_recorder = PrometheusBuilder::new().build_recorder();
    let ok_handle = ok_recorder.handle();
    let (go, ready) = oneshot::channel::<()>();
    let work = async {
        Metrics::record_router_request(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
            "m",
            metrics_labels::ENDPOINT_RESPONSES,
            "false",
        );
        let hold = RequestHold::default();
        let _placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        ready.await.expect("wake work");
        Metrics::record_router_duration(
            metrics_labels::ROUTER_GRPC,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_GRPC,
            "m",
            metrics_labels::ENDPOINT_RESPONSES,
            Duration::from_millis(25),
        );
        head(StatusCode::OK)
    };
    let mut watched_ok = pin!(watched(&policies, work));
    let (parked, _) =
        ::metrics::with_local_recorder(&ok_recorder, || poll_noting(watched_ok.as_mut()));
    assert!(parked.is_pending());
    go.send(()).expect("signal work");
    let (answer, _) =
        ::metrics::with_local_recorder(&ok_recorder, || poll_noting(watched_ok.as_mut()));
    let Poll::Ready(ok) = answer else {
        panic!("the watch forwards the 200 when nobody put the request out");
    };
    assert_eq!(ok.status(), StatusCode::OK);

    let page = ok_handle.render();
    assert!(
        !page.contains("smg_router_request_errors_total{"),
        "non-preempted ok must record no router error:\n{page}"
    );
    let durations: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_duration_seconds_count{"))
        .collect();
    assert_eq!(durations.len(), 1, "{durations:?}\n{page}");
    assert!(
        durations[0].contains(r#"endpoint="responses""#),
        "{durations:?}"
    );
    assert!(durations[0].ends_with(" 1"), "{durations:?}");
}

fn run_with_metrics<F, Fut>(scenario: F) -> String
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = ()>,
{
    run_with_metrics_mode(true, scenario)
}

fn run_with_metrics_live<F, Fut>(scenario: F) -> String
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = ()>,
{
    run_with_metrics_mode(false, scenario)
}

fn run_with_metrics_mode<F, Fut>(start_paused: bool, scenario: F) -> String
where
    F: FnOnce() -> Fut,
    Fut: Future<Output = ()>,
{
    use metrics_exporter_prometheus::PrometheusBuilder;

    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    ::metrics::with_local_recorder(&recorder, || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .start_paused(start_paused)
            .build()
            .expect("runtime");
        rt.block_on(scenario());
    });
    handle.render()
}

fn metric_lines<'a>(page: &'a str, prefix: &str) -> Vec<&'a str> {
    page.lines().filter(|l| l.starts_with(prefix)).collect()
}

#[test]
fn http_stream_preempted_after_200_head_emits_policy_preempted_and_preserves_worker_breaker() {
    use axum::{http::Request, routing::post, Router};
    use http::{header::CONTENT_TYPE, HeaderMap};
    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig, identity::basic::Worker,
        test_support::no_health_check,
    };
    use tower::ServiceExt;

    use crate::{
        middleware::HttpMetricsLayer,
        observability::{
            inflight_tracker::InFlightRequestTracker,
            metrics::{metrics_labels, Metrics},
        },
        routers::{
            grpc::backend_client::BasicWorkerBuilder,
            http::{
                stream_failure::RelaySource,
                stream_relay::{relay_streaming_body, ChunkMode, Relay},
            },
        },
    };

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9001")
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .health_config(no_health_check())
            .build(),
    );
    let worker_check = Arc::clone(&worker);
    let rendered = run_with_metrics(move || async move {
        let (registry, policies) = with_the_right();
        let (upstream_tx, upstream_rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(1);
        let upstream_rx = Arc::new(std::sync::Mutex::new(Some(upstream_rx)));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post({
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let worker = Arc::clone(&worker);
                    let upstream_rx = Arc::clone(&upstream_rx);
                    move || {
                        let registry = Arc::clone(&registry);
                        let policies = policies.clone();
                        let worker = Arc::clone(&worker);
                        let rx = upstream_rx.lock().expect("rx").take().expect("once");
                        async move {
                            let inner_policies = policies.clone();
                            watched(&policies, async move {
                                Metrics::record_router_request(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    "m",
                                    metrics_labels::ENDPOINT_CHAT,
                                    "true",
                                );
                                let hold = RequestHold::default();
                                let placed = ask_as(&registry, &inner_policies, ("", UNDER), &hold)
                                    .expect("placed");
                                let mut headers = HeaderMap::new();
                                headers.insert(
                                    CONTENT_TYPE,
                                    HeaderValue::from_static("text/event-stream"),
                                );
                                let guard = placed.guard_keeping_end(None);
                                let end = RequestEnd::of(&guard);
                                let response = relay_streaming_body(
                                    ReceiverStream::new(rx),
                                    Relay {
                                        status: StatusCode::OK,
                                        upstream_sse: true,
                                        source: RelaySource::new(
                                            "m",
                                            "/v1/chat/completions",
                                            Arc::clone(&worker),
                                        ),
                                        guard,
                                        end,
                                        headers,
                                        mode: ChunkMode::Plain,
                                        usage: None,
                                    },
                                );
                                Metrics::record_router_duration(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    "m",
                                    metrics_labels::ENDPOINT_CHAT,
                                    Duration::from_millis(5),
                                );
                                response
                            })
                            .await
                        }
                    }
                }),
            )
            .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();
        let turning = {
            let mut frame = pin!(body.frame());
            let (parked, wake) = poll_noting(frame.as_mut());
            assert!(parked.is_pending(), "upstream has not sent first token");

            let turning = arrival(&registry, &policies);
            until("put-out wakes HTTP stream", || wake.woken()).await;
            let (ended, _) = poll_noting(frame.as_mut());
            let Poll::Ready(Some(Ok(event))) = ended else {
                panic!("expected policy_preempted SSE frame");
            };
            assert_policy_preempted_sse_frame(event.data_ref().expect("data frame"));
            turning
        };
        assert!(body.frame().await.is_none(), "no [DONE] after error");
        until("relay drops upstream channel", || upstream_tx.is_closed()).await;
        placed_at_its_turn(turning, &registry, &policies).await;
    });

    assert!(
        worker_check.circuit_breaker_can_execute(),
        "preemption must not trip the worker circuit breaker"
    );
    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}\n{rendered}");
    assert!(http_rows[0].contains(r#"path="/v1/chat/completions""#));
    assert!(http_rows[0].contains(r#"status_code="200""#));
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));
    assert!(http_rows[0].ends_with(" 1"));

    let router_err = metric_lines(&rendered, "smg_router_request_errors_total{");
    assert_eq!(router_err.len(), 1, "{router_err:?}\n{rendered}");
    assert!(router_err[0].contains(r#"router_type="http""#));
    assert!(router_err[0].contains(r#"error_type="unavailable""#));
    assert!(router_err[0].contains(r#"reason="overload_shed""#));
    assert!(router_err[0].ends_with(" 1"));

    assert!(
        metric_lines(&rendered, "smg_worker_errors_total{").is_empty(),
        "preemption must not record worker errors:\n{rendered}"
    );
    assert!(
        !rendered.contains("smg_router_request_duration_seconds"),
        "post-head preemption must not record success duration:\n{rendered}"
    );
}

#[test]
fn grpc_stream_preempted_after_200_head_emits_policy_preempted_and_preserves_worker_breaker() {
    use axum::{http::Request, routing::post, Router};
    use http_body::Frame;
    use http_body_util::StreamBody;
    use llm_tokenizer::{traits::Tokenizer, MockTokenizer};
    use openai_protocol::{
        chat::ChatCompletionRequest,
        model_card::ModelCard,
        worker::{ConnectionMode, RuntimeType},
    };
    use smg_grpc_client::{
        codec::SizedProstCodec,
        vllm_engine::{proto, AbortOnDropStream, VllmEngineClient},
    };
    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::basic::{Worker, WorkerType},
        test_support::no_health_check,
    };
    use tonic::codec::Codec;
    use tower::ServiceExt;

    use crate::{
        middleware::HttpMetricsLayer,
        observability::{
            inflight_tracker::InFlightRequestTracker,
            metrics::{metrics_labels, Metrics},
        },
        routers::grpc::{
            backend_client::BasicWorkerBuilder,
            context::{DispatchMetadata, ExecutionResult, LoadGuards, WorkerSelection},
            proto_wrapper::ProtoStream,
            regular::streaming::StreamingProcessor,
            spec::ChatResponseSpec,
            test_engine::mock_engine,
            utils::StreamSource,
        },
    };

    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9002")
            .model(ModelCard::new(MODEL))
            .worker_type(WorkerType::Regular)
            .connection_mode(ConnectionMode::Grpc)
            .runtime_type(RuntimeType::Vllm)
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .health_config(no_health_check())
            .build(),
    );
    let worker_check = Arc::clone(&worker);
    let rendered = run_with_metrics_live(move || async move {
        let registry = Arc::new(WorkerRegistry::new());
        registry
            .register(Arc::clone(&worker))
            .expect("worker registers");
        let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
        policies.set_engine(engine_under(
            &registry,
            &banded_spec(serde_json::json!({ "can_preempt": true })),
        ));

        let (url, server) = mock_engine(MODEL).await;
        let client = VllmEngineClient::connect(&url)
            .await
            .expect("connect mock engine");
        let (frame_tx, frame_rx) = mpsc::channel::<Result<Frame<Bytes>, tonic::Status>>(1);
        let frame_rx = Arc::new(std::sync::Mutex::new(Some((frame_rx, client))));

        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post({
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let frame_rx = Arc::clone(&frame_rx);
                    move || {
                        let registry = Arc::clone(&registry);
                        let policies = policies.clone();
                        let (rx, client) = frame_rx.lock().expect("rx").take().expect("once");
                        async move {
                            let inner_policies = policies.clone();
                            watched(&policies, async move {
                                Metrics::record_router_request(
                                    metrics_labels::ROUTER_GRPC,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_GRPC,
                                    MODEL,
                                    metrics_labels::ENDPOINT_CHAT,
                                    "true",
                                );
                                let hold = RequestHold::default();
                                let placed = ask_as(&registry, &inner_policies, ("", UNDER), &hold)
                                    .expect("placed");
                                assert_eq!(placed.worker().url(), "grpc://127.0.0.1:9002");
                                let selection = WorkerSelection::Single { worker: placed };
                                let load_guards = LoadGuards::new(&selection, None);
                                let dispatch = DispatchMetadata {
                                    request_id: "chatcmpl-preempt-grpc".to_string(),
                                    model: MODEL.to_string(),
                                    created: 1,
                                    weight_version: None,
                                    selection: None,
                                };
                                let source = StreamSource::new(
                                    Some(&selection),
                                    &dispatch,
                                    metrics_labels::ENDPOINT_CHAT,
                                );
                                let mut codec = SizedProstCodec::<
                                    Box<proto::GenerateResponse>,
                                    Box<proto::GenerateResponse>,
                                >::default();
                                let streaming = tonic::Streaming::new_response(
                                    codec.decoder(),
                                    StreamBody::new(ReceiverStream::new(rx)),
                                    StatusCode::OK,
                                    None,
                                    None,
                                );
                                let stream = ProtoStream::Vllm(
                                    AbortOnDropStream::new(
                                        streaming,
                                        dispatch.request_id.clone(),
                                        client,
                                    )
                                    .with_release_drain_bound(Duration::from_millis(50)),
                                );
                                let chat_req: ChatCompletionRequest =
                                    serde_json::from_value(serde_json::json!({
                                        "model": MODEL,
                                        "messages": [],
                                        "stream": true,
                                    }))
                                    .expect("chat request");
                                let tokenizer: Arc<dyn Tokenizer> = Arc::new(MockTokenizer::new());
                                let response = Arc::new(StreamingProcessor::new(
                                    metrics_labels::BACKEND_REGULAR,
                                ))
                                .process_streaming_response(
                                    ExecutionResult::Single {
                                        stream,
                                        dispatch_start: Instant::now(),
                                    },
                                    ChatResponseSpec::from(&chat_req),
                                    dispatch,
                                    tokenizer,
                                    false,
                                    None,
                                    Some(load_guards),
                                    source,
                                )
                                .await;
                                Metrics::record_router_duration(
                                    metrics_labels::ROUTER_GRPC,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_GRPC,
                                    MODEL,
                                    metrics_labels::ENDPOINT_CHAT,
                                    Duration::from_millis(5),
                                );
                                response
                            })
                            .await
                        }
                    }
                }),
            )
            .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();
        let turning = {
            let mut frame = pin!(body.frame());
            let (parked, wake) = poll_noting(frame.as_mut());
            assert!(
                parked.is_pending(),
                "gRPC stream has not emitted first token"
            );

            let turning = arrival(&registry, &policies);
            until("put-out wakes gRPC stream", || wake.woken()).await;
            let (ended, _) = poll_noting(frame.as_mut());
            let Poll::Ready(Some(Ok(event))) = ended else {
                panic!("expected policy_preempted SSE frame");
            };
            assert_policy_preempted_sse_frame(event.data_ref().expect("data frame"));
            turning
        };
        assert!(body.frame().await.is_none(), "no [DONE] after error");
        until("gRPC reading drops upstream stream", || {
            frame_tx.is_closed()
        })
        .await;
        tokio::task::yield_now().await;
        placed_at_its_turn(turning, &registry, &policies).await;
        server.abort();
    });

    assert!(
        worker_check.circuit_breaker_can_execute(),
        "preemption must not trip the gRPC worker circuit breaker"
    );
    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}\n{rendered}");
    assert!(http_rows[0].contains(r#"status_code="200""#));
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));
    assert!(http_rows[0].ends_with(" 1"));

    let router_err = metric_lines(&rendered, "smg_router_request_errors_total{");
    assert_eq!(router_err.len(), 1, "{router_err:?}\n{rendered}");
    assert!(router_err[0].contains(r#"router_type="grpc""#));
    assert!(router_err[0].contains(r#"error_type="unavailable""#));
    assert!(router_err[0].contains(r#"reason="overload_shed""#));
    assert!(router_err[0].ends_with(" 1"));

    assert!(
        metric_lines(&rendered, "smg_worker_errors_total{").is_empty(),
        "preemption must not record worker errors:\n{rendered}"
    );
    assert!(
        !rendered.contains("smg_router_request_duration_seconds"),
        "post-head preemption must not record success duration:\n{rendered}"
    );
}

#[test]
fn messages_stream_preempted_after_200_head_emits_anthropic_error_event() {
    use axum::{http::Request, routing::post, Router};
    use openai_protocol::messages::MessageStreamEvent;
    use tower::ServiceExt;

    use crate::{
        middleware::HttpMetricsLayer, observability::inflight_tracker::InFlightRequestTracker,
    };

    let rendered = run_with_metrics(|| async {
        let (registry, policies) = with_the_right();
        let keep_tx = Arc::new(std::sync::Mutex::new(None));
        let app = Router::new()
            .route(
                "/v1/messages",
                post({
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let keep_tx = Arc::clone(&keep_tx);
                    move || {
                        let registry = Arc::clone(&registry);
                        let policies = policies.clone();
                        let keep_tx = Arc::clone(&keep_tx);
                        async move {
                            let inner_policies = policies.clone();
                            watched(&policies, async move {
                                let hold = RequestHold::default();
                                let placed = ask_as(&registry, &inner_policies, ("", UNDER), &hold)
                                    .expect("placed");
                                let (tx, response) = stream_over(placed);
                                *keep_tx.lock().expect("tx") = Some(tx);
                                response
                            })
                            .await
                        }
                    }
                }),
            )
            .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/messages")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();
        let turning = {
            let mut frame = pin!(body.frame());
            let (parked, wake) = poll_noting(frame.as_mut());
            assert!(parked.is_pending());

            let turning = arrival(&registry, &policies);
            until("put-out wakes Messages stream", || wake.woken()).await;
            let (ended, _) = poll_noting(frame.as_mut());
            let Poll::Ready(Some(Ok(event))) = ended else {
                panic!("expected Anthropic error SSE frame");
            };
            let text = std::str::from_utf8(event.data_ref().expect("data")).expect("utf-8");
            let data = text
                .strip_prefix("event: error\ndata: ")
                .and_then(|rest| rest.strip_suffix("\n\n"))
                .unwrap_or_else(|| panic!("expected Anthropic SSE error event, got {text:?}"));
            assert!(!text.contains("[DONE]"), "{text:?}");
            assert!(!text.contains("message_stop"), "{text:?}");
            match serde_json::from_str::<MessageStreamEvent>(data)
                .expect("valid MessageStreamEvent")
            {
                MessageStreamEvent::Error { error } => {
                    assert_eq!(error.error_type, "overloaded_error");
                    let details = error.details.expect("error details");
                    assert_eq!(details.error_code, PREEMPTED_CODE);
                }
                other => panic!("expected Error event, got {other:?}"),
            }
            turning
        };
        assert!(body.frame().await.is_none());
        drop(keep_tx);
        placed_at_its_turn(turning, &registry, &policies).await;
    });

    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}\n{rendered}");
    assert!(http_rows[0].contains(r#"path="/v1/messages""#));
    assert!(http_rows[0].contains(r#"status_code="200""#));
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));
}

#[test]
fn keep_alive_non_sse_errored_head_and_empty_frame_edge_cases_under_post_head_preemption() {
    use axum::{http::Request, routing::post, Router};
    use http::header::CONTENT_TYPE;
    use tower::ServiceExt;

    use crate::{
        middleware::{HttpMetricsLayer, SseKeepAlive},
        observability::{
            inflight_tracker::InFlightRequestTracker,
            metrics::{metrics_labels, Metrics},
        },
        routers::error,
    };

    // 1. Keep-alive racing preemption emits policy_preempted instead of `: ping`.
    let rendered = run_with_metrics(|| async {
        let (registry, policies) = with_the_right();
        let keep_tx = Arc::new(std::sync::Mutex::new(None));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post({
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let keep_tx = Arc::clone(&keep_tx);
                    move || {
                        let registry = Arc::clone(&registry);
                        let policies = policies.clone();
                        let keep_tx = Arc::clone(&keep_tx);
                        async move {
                            let inner_policies = policies.clone();
                            watched(&policies, async move {
                                let hold = RequestHold::default();
                                let placed = ask_as(&registry, &inner_policies, ("", UNDER), &hold)
                                    .expect("placed");
                                let (tx, response) = stream_over(placed);
                                *keep_tx.lock().expect("tx") = Some(tx);
                                response
                            })
                            .await
                        }
                    }
                }),
            )
            .route_layer(SseKeepAlive::every_secs(1).layer())
            .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        let mut body = response.into_body();
        let mut frame = pin!(body.frame());
        let (parked, _) = poll_noting(frame.as_mut());
        assert!(parked.is_pending());
        let turning = arrival(&registry, &policies);
        tokio::time::advance(Duration::from_secs(2)).await;
        let event = frame.await.expect("error frame").expect("ok frame");
        assert_policy_preempted_sse_frame(event.data_ref().expect("data"));
        assert!(body.frame().await.is_none());
        drop(keep_tx);
        placed_at_its_turn(turning, &registry, &policies).await;
    });
    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}");
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));

    // 2. Non-SSE 200 body preempted after head cuts with a body error instead of SSE text.
    let rendered = run_with_metrics(|| async {
        let (registry, policies) = with_the_right();
        let keep_tx = Arc::new(std::sync::Mutex::new(None));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post({
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let keep_tx = Arc::clone(&keep_tx);
                    move || {
                        let registry = Arc::clone(&registry);
                        let policies = policies.clone();
                        let keep_tx = Arc::clone(&keep_tx);
                        async move {
                            let inner_policies = policies.clone();
                            watched(&policies, async move {
                                let hold = RequestHold::default();
                                let placed = ask_as(&registry, &inner_policies, ("", UNDER), &hold)
                                    .expect("placed");
                                let (tx, frames) = mpsc::channel::<Result<Bytes, Infallible>>(1);
                                *keep_tx.lock().expect("tx") = Some(tx);
                                let stream = ReceiverStream::new(frames).map(move |f| {
                                    let _kept: &Placed = &placed;
                                    f
                                });
                                Response::builder()
                                    .status(StatusCode::OK)
                                    .header(CONTENT_TYPE, "application/json")
                                    .body(Body::from_stream(stream))
                                    .expect("json response")
                            })
                            .await
                        }
                    }
                }),
            )
            .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        let mut body = response.into_body();
        let mut frame = pin!(body.frame());
        let (parked, wake) = poll_noting(frame.as_mut());
        assert!(parked.is_pending());
        let turning = arrival(&registry, &policies);
        until("put-out wakes non-SSE body", || wake.woken()).await;
        let (ended, _) = poll_noting(frame.as_mut());
        assert!(
            matches!(ended, Poll::Ready(Some(Err(_)))),
            "non-SSE body must cut with error, not SSE payload"
        );
        drop(keep_tx);
        placed_at_its_turn(turning, &registry, &policies).await;
    });
    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}");
    assert!(http_rows[0].contains(r#"status_code="200""#));
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));

    // 3. Already-errored 500 head does not double-count smg_router_request_errors_total.
    let rendered = run_with_metrics(|| async {
        let (registry, policies) = with_the_right();
        let keep_tx = Arc::new(std::sync::Mutex::new(None));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post({
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let keep_tx = Arc::clone(&keep_tx);
                    move || {
                        let registry = Arc::clone(&registry);
                        let policies = policies.clone();
                        let keep_tx = Arc::clone(&keep_tx);
                        async move {
                            let inner_policies = policies.clone();
                            watched(&policies, async move {
                                Metrics::record_router_request(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    "m",
                                    metrics_labels::ENDPOINT_CHAT,
                                    "true",
                                );
                                let hold = RequestHold::default();
                                let placed = ask_as(&registry, &inner_policies, ("", UNDER), &hold)
                                    .expect("placed");
                                let (tx, frames) = mpsc::channel::<Result<Bytes, Infallible>>(1);
                                *keep_tx.lock().expect("tx") = Some(tx);
                                let stream = ReceiverStream::new(frames).map(move |f| {
                                    let _kept: &Placed = &placed;
                                    f
                                });
                                Metrics::record_router_error(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    "m",
                                    metrics_labels::ENDPOINT_CHAT,
                                    metrics_labels::ERROR_BACKEND,
                                    metrics_labels::REASON_INTERNAL,
                                );
                                let (parts, _) =
                                    error::internal_error("backend_failure", "boom").into_parts();
                                Response::from_parts(parts, Body::from_stream(stream))
                            })
                            .await
                        }
                    }
                }),
            )
            .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let mut body = response.into_body();
        let mut frame = pin!(body.frame());
        let (parked, wake) = poll_noting(frame.as_mut());
        assert!(parked.is_pending());
        let turning = arrival(&registry, &policies);
        until("put-out wakes 500 body", || wake.woken()).await;
        let (ended, _) = poll_noting(frame.as_mut());
        assert!(matches!(ended, Poll::Ready(Some(Err(_)))));
        drop(keep_tx);
        placed_at_its_turn(turning, &registry, &policies).await;
    });
    let router_err = metric_lines(&rendered, "smg_router_request_errors_total{");
    assert_eq!(
        router_err.len(),
        1,
        "must not double-count router errors on already-errored head: {router_err:?}\n{rendered}"
    );
    assert!(router_err[0].contains(r#"error_type="backend_error""#));
    assert!(router_err[0].ends_with(" 1"));

    // 4. An empty 0-byte data frame must not prematurely commit Preemptible.
    let rendered = run_with_metrics(|| async {
        let (registry, policies) = with_the_right();
        let mut worker = None;
        let work = async {
            let hold = RequestHold::default();
            let placed = ask_as(&registry, &policies, ("", UNDER), &hold).expect("placed");
            let (frames, head) = stream_over(placed);
            worker = Some(frames);
            head
        };
        let head = watched(&policies, work).await;
        let worker = worker.expect("worker");
        let mut body = at_the_edge(head).into_body();
        worker.send(Ok(Bytes::new())).await.expect("empty chunk");
        let empty = body.frame().await.expect("empty frame").expect("ok");
        assert!(empty.data_ref().expect("data").is_empty());

        let turning = {
            let mut frame = pin!(body.frame());
            let (parked, wake) = poll_noting(frame.as_mut());
            assert!(parked.is_pending());
            let turning = arrival(&registry, &policies);
            until("put-out still wakes after 0-byte frame", || wake.woken()).await;
            let (ended, _) = poll_noting(frame.as_mut());
            let Poll::Ready(Some(Ok(event))) = ended else {
                panic!("expected policy_preempted SSE frame");
            };
            assert_policy_preempted_sse_frame(event.data_ref().expect("data"));
            turning
        };
        assert!(body.frame().await.is_none());
        placed_at_its_turn(turning, &registry, &policies).await;
    });
    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}");
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));
}

#[test]
fn a_stream_closed_by_worker_after_preemption_still_emits_policy_preempted() {
    use crate::observability::metrics::{metrics_labels, Metrics};

    let rendered = run_with_metrics(|| async {
        let (registry, policies) = with_the_right();
        let mut worker = None;
        let work = async {
            Metrics::record_router_request(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                MODEL,
                metrics_labels::ENDPOINT_CHAT,
                "true",
            );
            let hold = RequestHold::default();
            let placed = ask_as(&registry, &policies, ("", UNDER), &hold).expect("placed");
            let (frames, head) = stream_over(placed);
            worker = Some(frames);
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                MODEL,
                metrics_labels::ENDPOINT_CHAT,
                Duration::from_millis(5),
            );
            head
        };
        let head = watched(&policies, work).await;
        let worker = worker.expect("worker");
        let mut body = at_the_edge(head).into_body();
        let turning = {
            let mut frame = pin!(body.frame());
            let (parked, _) = poll_noting(frame.as_mut());
            assert!(parked.is_pending());
            let turning = arrival(&registry, &policies);
            drop(worker);
            let event = frame
                .await
                .expect("preemption before EOF must emit policy_preempted, not clean EOF")
                .expect("ok frame");
            assert_policy_preempted_sse_frame(event.data_ref().expect("data"));
            turning
        };
        assert!(body.frame().await.is_none());
        placed_at_its_turn(turning, &registry, &policies).await;
    });

    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}\n{rendered}");
    assert!(http_rows[0].contains(r#"status_code="200""#));
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));

    let router_err = metric_lines(&rendered, "smg_router_request_errors_total{");
    assert_eq!(router_err.len(), 1, "{router_err:?}\n{rendered}");
    assert!(router_err[0].contains(r#"reason="overload_shed""#));
    assert!(
        !rendered.contains("smg_router_request_duration_seconds"),
        "preempted stream must not record success duration:\n{rendered}"
    );
}

#[test]
fn responses_stream_preempted_after_200_head_emits_typed_responses_error_event() {
    use axum::{http::Request, routing::post, Router};
    use tower::ServiceExt;

    use crate::{
        middleware::HttpMetricsLayer,
        observability::{
            inflight_tracker::InFlightRequestTracker,
            metrics::{metrics_labels, Metrics},
        },
    };

    let rendered = run_with_metrics(|| async {
        let (registry, policies) = with_the_right();
        let keep_tx = Arc::new(std::sync::Mutex::new(None));
        let app = Router::new()
            .route(
                "/v1/responses",
                post({
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let keep_tx = Arc::clone(&keep_tx);
                    move || {
                        let registry = Arc::clone(&registry);
                        let policies = policies.clone();
                        let keep_tx = Arc::clone(&keep_tx);
                        async move {
                            let inner_policies = policies.clone();
                            watched(&policies, async move {
                                Metrics::record_router_request(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    MODEL,
                                    metrics_labels::ENDPOINT_RESPONSES,
                                    "true",
                                );
                                let hold = RequestHold::default();
                                let placed = ask_as(&registry, &inner_policies, ("", UNDER), &hold)
                                    .expect("placed");
                                let (tx, response) = stream_over(placed);
                                *keep_tx.lock().expect("tx") = Some(tx);
                                Metrics::record_router_duration(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    MODEL,
                                    metrics_labels::ENDPOINT_RESPONSES,
                                    Duration::from_millis(5),
                                );
                                response
                            })
                            .await
                        }
                    }
                }),
            )
            .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/responses")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        assert_eq!(response.status(), StatusCode::OK);
        let mut body = response.into_body();
        let turning = {
            let mut frame = pin!(body.frame());
            let (parked, wake) = poll_noting(frame.as_mut());
            assert!(parked.is_pending());
            let turning = arrival(&registry, &policies);
            until("put-out wakes Responses stream", || wake.woken()).await;
            let (ended, _) = poll_noting(frame.as_mut());
            let Poll::Ready(Some(Ok(event))) = ended else {
                panic!("expected typed Responses error SSE frame");
            };
            let text = std::str::from_utf8(event.data_ref().expect("data")).expect("utf-8");
            assert!(!text.contains("[DONE]"), "{text:?}");
            let data = text
                .strip_prefix("data: ")
                .and_then(|rest| rest.strip_suffix("\n\n"))
                .unwrap_or_else(|| panic!("expected Responses SSE data frame, got {text:?}"));
            let value: serde_json::Value = serde_json::from_str(data).expect("valid JSON");
            assert_eq!(value["type"], "error", "{value}");
            assert_eq!(value["code"], PREEMPTED_CODE, "{value}");
            assert_eq!(value["message"], PREEMPTED_MESSAGE, "{value}");
            assert!(value["param"].is_null(), "{value}");
            assert_eq!(value["sequence_number"], 0, "{value}");
            turning
        };
        assert!(body.frame().await.is_none());
        drop(keep_tx);
        placed_at_its_turn(turning, &registry, &policies).await;
    });

    let http_rows = metric_lines(&rendered, "smg_http_responses_total{");
    assert_eq!(http_rows.len(), 1, "{http_rows:?}\n{rendered}");
    assert!(http_rows[0].contains(r#"path="/v1/responses""#));
    assert!(http_rows[0].contains(r#"status_code="200""#));
    assert!(http_rows[0].contains(r#"error_code="stream_error""#));

    let router_err = metric_lines(&rendered, "smg_router_request_errors_total{");
    assert_eq!(router_err.len(), 1, "{router_err:?}\n{rendered}");
    assert!(router_err[0].contains(r#"endpoint="responses""#));
    assert!(router_err[0].contains(r#"reason="overload_shed""#));
    assert!(
        !rendered.contains("smg_router_request_duration_seconds"),
        "preempted Responses stream must not record success duration:\n{rendered}"
    );
}

#[test]
fn upstream_cut_racing_post_head_preemption_records_one_router_error_and_preserves_worker_diagnostics(
) {
    use axum::{http::Request, routing::post, Router};
    use http::{header::CONTENT_TYPE, HeaderMap};
    use smg_worker::{
        health::circuit_breaker::CircuitBreakerConfig,
        identity::basic::Worker,
        test_support::{no_health_check, RefusedAddress},
    };
    use tower::ServiceExt;

    use crate::{
        middleware::HttpMetricsLayer,
        observability::{
            inflight_tracker::InFlightRequestTracker,
            metrics::{metrics_labels, Metrics},
        },
        routers::{
            grpc::{
                backend_client::BasicWorkerBuilder,
                context::{DispatchMetadata, WorkerSelection},
                utils::{StreamFailure, StreamSource},
            },
            http::{
                stream_failure::RelaySource,
                stream_relay::{relay_streaming_body, ChunkMode, Relay},
            },
        },
        server::http_client_builder,
    };

    // 1. HTTP relay upstream error recorded before EdgeBody commits under post-head preemption.
    let worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("http://127.0.0.1:9003")
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .health_config(no_health_check())
            .build(),
    );
    let worker_check = Arc::clone(&worker);
    let rendered = run_with_metrics_live(move || async move {
        let refused = RefusedAddress::reserve();
        let reqwest_err = http_client_builder()
            .no_proxy()
            .build()
            .expect("client")
            .get(format!("http://{}/v1/chat/completions", refused.addr()))
            .send()
            .await
            .expect_err("connection refused");

        let (registry, policies) = with_the_right();
        let (upstream_tx, upstream_rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(1);
        let upstream_rx = Arc::new(std::sync::Mutex::new(Some(upstream_rx)));
        let app = Router::new()
            .route(
                "/v1/chat/completions",
                post({
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let worker = Arc::clone(&worker);
                    let upstream_rx = Arc::clone(&upstream_rx);
                    move || {
                        let registry = Arc::clone(&registry);
                        let policies = policies.clone();
                        let worker = Arc::clone(&worker);
                        let rx = upstream_rx.lock().expect("rx").take().expect("once");
                        async move {
                            let inner_policies = policies.clone();
                            watched(&policies, async move {
                                Metrics::record_router_request(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    MODEL,
                                    metrics_labels::ENDPOINT_CHAT,
                                    "true",
                                );
                                let hold = RequestHold::default();
                                let placed = ask_as(&registry, &inner_policies, ("", UNDER), &hold)
                                    .expect("placed");
                                let mut headers = HeaderMap::new();
                                headers.insert(
                                    CONTENT_TYPE,
                                    HeaderValue::from_static("text/event-stream"),
                                );
                                let guard = placed.guard_keeping_end(None);
                                let end = RequestEnd::of(&guard);
                                let response = relay_streaming_body(
                                    ReceiverStream::new(rx),
                                    Relay {
                                        status: StatusCode::OK,
                                        upstream_sse: true,
                                        source: RelaySource::new(
                                            MODEL,
                                            "/v1/chat/completions",
                                            Arc::clone(&worker),
                                        ),
                                        guard,
                                        end,
                                        headers,
                                        mode: ChunkMode::Plain,
                                        usage: None,
                                    },
                                );
                                Metrics::record_router_duration(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    MODEL,
                                    metrics_labels::ENDPOINT_CHAT,
                                    Duration::from_millis(5),
                                );
                                response
                            })
                            .await
                        }
                    }
                }),
            )
            .layer(HttpMetricsLayer::new(InFlightRequestTracker::new()));

        let response = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions")
                    .body(Body::empty())
                    .expect("request"),
            )
            .await
            .expect("response");
        let mut body = response.into_body();
        // Upstream cuts and runs RelaySource::account before preemption wins and EdgeBody polls.
        upstream_tx.send(Err(reqwest_err)).await.expect("send err");
        until("relay records worker breaker failure", || {
            !worker_check.circuit_breaker_can_execute()
        })
        .await;

        let turning = arrival(&registry, &policies);
        let event = body
            .frame()
            .await
            .expect("policy_preempted frame")
            .expect("ok frame");
        assert_policy_preempted_sse_frame(event.data_ref().expect("data"));
        assert!(body.frame().await.is_none());
        placed_at_its_turn(turning, &registry, &policies).await;
    });

    let router_err = metric_lines(&rendered, "smg_router_request_errors_total{");
    assert_eq!(
        router_err.len(),
        1,
        "upstream cut racing preemption must record one router error, not two: {router_err:?}\n{rendered}"
    );
    assert!(router_err[0].ends_with(" 1"), "{router_err:?}");
    let worker_err = metric_lines(&rendered, "smg_worker_errors_total{");
    assert_eq!(
        worker_err.len(),
        1,
        "worker error diagnostics must stay intact: {worker_err:?}\n{rendered}"
    );
    assert!(
        !rendered.contains("smg_router_request_duration_seconds"),
        "preempted stream must not record success duration:\n{rendered}"
    );

    // 2. gRPC StreamSource upstream failure racing post-head preemption records one router error.
    let grpc_worker: Arc<dyn Worker> = Arc::new(
        BasicWorkerBuilder::new("grpc://127.0.0.1:9004")
            .circuit_breaker_config(CircuitBreakerConfig {
                failure_threshold: 1,
                ..Default::default()
            })
            .health_config(no_health_check())
            .build(),
    );
    let grpc_worker_check = Arc::clone(&grpc_worker);
    let rendered = run_with_metrics(move || async move {
        let (registry, policies) = with_the_right();
        let source_slot = Arc::new(std::sync::Mutex::new(None));
        let mut frames_tx = None;
        let head = watched(&policies, async {
            Metrics::record_router_request(
                metrics_labels::ROUTER_GRPC,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_GRPC,
                MODEL,
                metrics_labels::ENDPOINT_CHAT,
                "true",
            );
            let hold = RequestHold::default();
            let placed = ask_as(&registry, &policies, ("", UNDER), &hold).expect("placed");
            let selection = WorkerSelection::Single {
                worker: Arc::clone(&grpc_worker).into(),
            };
            let dispatch = DispatchMetadata {
                request_id: "chatcmpl-race-grpc".to_string(),
                model: MODEL.to_string(),
                created: 1,
                weight_version: None,
                selection: None,
            };
            *source_slot.lock().expect("slot") = Some(StreamSource::new(
                Some(&selection),
                &dispatch,
                metrics_labels::ENDPOINT_CHAT,
            ));
            let (tx, head) = stream_over(placed);
            frames_tx = Some(tx);
            Metrics::record_router_duration(
                metrics_labels::ROUTER_GRPC,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_GRPC,
                MODEL,
                metrics_labels::ENDPOINT_CHAT,
                Duration::from_millis(5),
            );
            head
        })
        .await;
        let source = source_slot.lock().expect("slot").take().expect("source");
        let _frames_tx = frames_tx.expect("tx");
        let mut body = at_the_edge(head).into_body();
        let turning = {
            let mut frame = pin!(body.frame());
            let (parked, wake) = poll_noting(frame.as_mut());
            assert!(parked.is_pending());
            let turning = arrival(&registry, &policies);
            until("put-out wakes gRPC stream", || wake.woken()).await;
            let (ended, _) = poll_noting(frame.as_mut());
            let Poll::Ready(Some(Ok(event))) = ended else {
                panic!("expected policy_preempted frame");
            };
            assert_policy_preempted_sse_frame(event.data_ref().expect("data"));
            turning
        };
        // Reader finishes accounting its concurrent upstream failure after EdgeBody preempted.
        source.account(&StreamFailure::upstream(
            tonic::Status::unavailable("engine reset"),
            0,
        ));
        assert!(body.frame().await.is_none());
        placed_at_its_turn(turning, &registry, &policies).await;
    });

    assert!(
        !grpc_worker_check.circuit_breaker_can_execute(),
        "concurrent gRPC upstream failure must still trip worker breaker"
    );
    let router_err = metric_lines(&rendered, "smg_router_request_errors_total{");
    assert_eq!(
        router_err.len(),
        1,
        "gRPC failure racing preemption must record one router error: {router_err:?}\n{rendered}"
    );
    assert!(router_err[0].contains(r#"reason="overload_shed""#));
    assert!(router_err[0].ends_with(" 1"));
    let worker_err = metric_lines(&rendered, "smg_worker_errors_total{");
    assert_eq!(
        worker_err.len(),
        1,
        "gRPC worker error metric must stay intact: {worker_err:?}\n{rendered}"
    );
}

#[test]
fn non_preempted_watched_stream_emits_deferred_head_duration_on_first_frame() {
    use crate::observability::metrics::{metrics_labels, Metrics};

    let rendered = run_with_metrics(|| async {
        let (registry, policies) = with_the_right();
        let mut worker = None;
        let head = watched(&policies, async {
            Metrics::record_router_request(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                MODEL,
                metrics_labels::ENDPOINT_CHAT,
                "true",
            );
            let hold = RequestHold::default();
            let placed = ask_as(&registry, &policies, ("", UNDER), &hold).expect("placed");
            let (tx, head) = stream_over(placed);
            worker = Some(tx);
            Metrics::record_router_duration(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                MODEL,
                metrics_labels::ENDPOINT_CHAT,
                Duration::from_millis(12),
            );
            head
        })
        .await;
        let worker = worker.expect("worker");
        let mut body = at_the_edge(head).into_body();
        worker
            .send(Ok(Bytes::from_static(b"data: ok\n\n")))
            .await
            .expect("send");
        let frame = body.frame().await.expect("frame").expect("ok");
        assert_eq!(
            frame.data_ref().map(Bytes::as_ref),
            Some(&b"data: ok\n\n"[..])
        );
        drop(worker);
        assert!(body.frame().await.is_none());
    });

    assert!(
        metric_lines(&rendered, "smg_router_request_errors_total{").is_empty(),
        "non-preempted stream must record no router errors:\n{rendered}"
    );
    let durations = metric_lines(&rendered, "smg_router_request_duration_seconds_count{");
    assert_eq!(durations.len(), 1, "{durations:?}\n{rendered}");
    assert!(durations[0].ends_with(" 1"));
}
