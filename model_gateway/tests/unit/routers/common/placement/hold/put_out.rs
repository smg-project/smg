//! Preemption before a response's first byte yields a 503 under `policy_preempted`, even on a
//! streaming response whose head is ready before its first data frame.

use std::{
    cell::RefCell,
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
    (worker, Response::new(Body::from_stream(frames)))
}

#[tokio::test(start_paused = true)]
async fn a_stream_put_out_before_its_first_byte_answers_503() {
    let (registry, policies) = with_the_right();
    let worker = RefCell::new(None);
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        *worker.borrow_mut() = Some(frames);
        head
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, wake) = poll_noting(victim.as_mut());
    assert!(
        parked.is_pending(),
        "the watch holds the 200 head until the first frame arrives"
    );
    let began = tokio::time::Instant::now();
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("the watch answers a preempted stream with 503");
    };
    let waited = began.elapsed();
    assert!(
        waited < Duration::from_secs(1),
        "inside a second: {waited:?}"
    );
    assert_put_out(&refusal);
    assert!(
        worker.borrow().as_ref().expect("the work ran").is_closed(),
        "preemption drops the backend stream"
    );
    let counted = format!(r#"{PUT_OUT_ROWS}admission="batch",band="other",by_band="{OVER}"}} 1"#);
    assert_eq!(put_out_rows(&policies), [counted]);
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_stream_put_out_before_its_first_byte_on_a_fallible_path_answers_503() {
    let (registry, policies) = with_the_right();
    let worker = RefCell::new(None);
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        *worker.borrow_mut() = Some(frames);
        Ok::<Response, &'static str>(head)
    };
    let mut victim = pin!(watched_result(&policies, work));
    let (parked, wake) = poll_noting(victim.as_mut());
    assert!(
        parked.is_pending(),
        "the fallible watch holds the 200 head until the first frame arrives"
    );
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(Ok(refusal)) = answer else {
        panic!("the fallible watch answers a preempted stream with Ok(503)");
    };
    assert_put_out(&refusal);
    assert!(
        worker.borrow().as_ref().expect("the work ran").is_closed(),
        "preemption drops the backend stream"
    );
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_stream_put_out_ahead_of_a_ready_first_frame_answers_503() {
    let (registry, policies) = under_always();
    let worker = RefCell::new(None);
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        *worker.borrow_mut() = Some(frames);
        head
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the worker sent no frame yet");
    let worker = worker.borrow_mut().take().expect("the work ran");
    let turning = arrival(&registry, &policies);
    let first = Bytes::from_static(b"data: 1\n\n");
    worker.send(Ok(first)).await.expect("the body's end stands");
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("a stream preempted ahead of a ready first frame must answer 503");
    };
    assert_put_out(&refusal);
    assert!(worker.is_closed(), "preemption drops the backend stream");
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_stream_skipping_an_empty_frame_still_preempts_with_503_before_real_bytes() {
    let (registry, policies) = with_the_right();
    let worker = RefCell::new(None);
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        *worker.borrow_mut() = Some(frames);
        head
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the worker sent no frame yet");
    let worker = worker.borrow_mut().take().expect("the work ran");
    worker
        .send(Ok(Bytes::new()))
        .await
        .expect("empty data frame sent");
    let (parked, wake) = poll_noting(victim.as_mut());
    assert!(
        parked.is_pending(),
        "an empty 0-byte frame must not commit the 200 head"
    );
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let (answer, _) = poll_noting(victim.as_mut());
    let Poll::Ready(refusal) = answer else {
        panic!("a stream preempted after only empty frames must answer 503");
    };
    assert_put_out(&refusal);
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_stream_whose_first_frame_went_is_not_put_out() {
    let (registry, policies) = under_always();
    let worker = RefCell::new(None);
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        *worker.borrow_mut() = Some(frames);
        head
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, _) = poll_noting(victim.as_mut());
    assert!(parked.is_pending(), "the worker sent no frame yet");
    let worker = worker.borrow_mut().take().expect("the work ran");
    let first = Bytes::from_static(b"data: 1\n\n");
    worker
        .send(Ok(first.clone()))
        .await
        .expect("the body reads");
    let head = victim.await;
    assert_eq!(head.status(), StatusCode::OK);
    let mut body = at_the_edge(head).into_body();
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

#[tokio::test(start_paused = true)]
async fn a_stream_that_ends_empty_or_errors_without_preemption_keeps_its_outcome() {
    let (registry, policies) = with_the_right();
    let worker = RefCell::new(None);
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, head) = stream_over(placed.expect("the load limit has room"));
        *worker.borrow_mut() = Some(frames);
        head
    };
    let mut empty_stream = pin!(watched(&policies, work));
    assert!(poll_noting(empty_stream.as_mut()).0.is_pending());
    drop(worker.borrow_mut().take());
    let head = empty_stream.await;
    assert_eq!(head.status(), StatusCode::OK);
    let mut body = at_the_edge(head).into_body();
    assert!(
        body.frame().await.is_none(),
        "clean empty stream stays 200 empty"
    );

    let err_work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let placed = placed.expect("the load limit has room");
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(1);
        tx.send(Err(std::io::Error::other("upstream reset")))
            .await
            .expect("send error frame");
        let frames = ReceiverStream::new(rx).map(move |frame| {
            let _kept: &Placed = &placed;
            frame
        });
        Response::new(Body::from_stream(frames))
    };
    let head = watched(&policies, err_work).await;
    assert_eq!(head.status(), StatusCode::OK);
    let mut body = at_the_edge(head).into_body();
    let frame = body.frame().await.expect("error frame surfaces");
    assert!(frame.is_err(), "first-frame body error propagates");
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
