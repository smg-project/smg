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
    let policies = engine_registry();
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
    let policies = engine_registry();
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
    let policies = engine_registry();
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

struct HintedPendingBody {
    rx: mpsc::Receiver<Result<Bytes, Infallible>>,
    _placed: Placed,
    lower: u64,
    upper: u64,
}

impl HttpBody for HintedPendingBody {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match Pin::new(&mut self.rx).poll_recv(cx) {
            Poll::Ready(Some(Ok(bytes))) => {
                let len = bytes.len() as u64;
                self.lower = self.lower.saturating_sub(len);
                self.upper = self.upper.saturating_sub(len);
                Poll::Ready(Some(Ok(Frame::data(bytes))))
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }

    fn size_hint(&self) -> SizeHint {
        let mut hint = SizeHint::new();
        hint.set_lower(self.lower);
        hint.set_upper(self.upper);
        hint
    }
}

#[tokio::test(start_paused = true)]
async fn a_stalled_error_stream_stays_preemptible_before_its_first_byte() {
    let (registry, policies) = with_the_right();
    let worker = RefCell::new(None);
    let work = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, mut response) = stream_over(placed.expect("the load limit has room"));
        *response.status_mut() = StatusCode::BAD_REQUEST;
        *worker.borrow_mut() = Some(frames);
        response
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, wake) = poll_noting(victim.as_mut());
    assert!(
        parked.is_pending(),
        "a stalled 400 error stream must stay preemptible before its first byte"
    );
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let Poll::Ready(refusal) = poll_noting(victim.as_mut()).0 else {
        panic!("preempting a stalled 400 error stream must answer 503");
    };
    assert_put_out(&refusal);
    assert!(
        worker.borrow().as_ref().expect("the work ran").is_closed(),
        "preemption drops the stalled error stream and releases its load guard"
    );
    placed_at_its_turn(turning, &registry, &policies).await;

    let worker = RefCell::new(None);
    let error_delivers = async {
        let hold = RequestHold::default();
        let placed = ask_as(&registry, &policies, ("", UNDER), &hold);
        let (frames, mut response) = stream_over(placed.expect("the load limit has room"));
        *response.status_mut() = StatusCode::BAD_REQUEST;
        *worker.borrow_mut() = Some(frames);
        response
    };
    let mut delivered = pin!(watched(&policies, error_delivers));
    assert!(poll_noting(delivered.as_mut()).0.is_pending());
    let tx = worker.borrow_mut().take().expect("the work ran");
    tx.send(Ok(Bytes::from_static(b"bad"))).await.expect("send");
    drop(tx);
    let response = delivered.await;
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = response
        .into_body()
        .collect()
        .await
        .expect("body")
        .to_bytes();
    assert_eq!(&body[..], b"bad");
}

#[tokio::test(start_paused = true)]
async fn a_pending_body_with_an_exact_size_hint_stays_preemptible_before_its_first_byte() {
    let (registry, policies) = with_the_right();
    let worker = RefCell::new(None);
    let exact_work = async {
        let hold = RequestHold::default();
        let placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        let (tx, rx) = mpsc::channel(1);
        *worker.borrow_mut() = Some(tx);
        Response::new(Body::new(HintedPendingBody {
            rx,
            _placed: placed,
            lower: 4,
            upper: 4,
        }))
    };
    let mut exact_victim = pin!(watched(&policies, exact_work));
    let (parked, wake) = poll_noting(exact_victim.as_mut());
    assert!(
        parked.is_pending(),
        "a pending body with an exact size hint must stay preemptible before its first byte"
    );
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let Poll::Ready(refusal) = poll_noting(exact_victim.as_mut()).0 else {
        panic!("preempting a pending exact-hint body must answer 503");
    };
    assert_put_out(&refusal);
    assert!(
        worker.borrow().as_ref().expect("the work ran").is_closed(),
        "preemption drops the pending exact-hint body"
    );
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test(start_paused = true)]
async fn a_bounded_streaming_body_replays_its_first_frame_without_panicking_on_size_hint() {
    let (registry, policies) = with_the_right();
    let worker = RefCell::new(None);
    let work = async {
        let hold = RequestHold::default();
        let placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        let (tx, rx) = mpsc::channel(1);
        *worker.borrow_mut() = Some(tx);
        Response::new(Body::new(HintedPendingBody {
            rx,
            _placed: placed,
            lower: 0,
            upper: 4,
        }))
    };
    let mut victim = pin!(watched(&policies, work));
    assert!(poll_noting(victim.as_mut()).0.is_pending());
    let tx = worker.borrow_mut().take().expect("the work ran");
    tx.send(Ok(Bytes::from_static(b"abcd")))
        .await
        .expect("send");
    drop(tx);
    let head = victim.await;
    assert_eq!(head.status(), StatusCode::OK);
    let hint = head.body().size_hint();
    assert_eq!(hint.lower(), 4);
    assert_eq!(hint.upper(), Some(4));
    let mut body = at_the_edge(head).into_body();
    let first = body.frame().await.expect("frame").expect("ok");
    assert_eq!(first.into_data().ok(), Some(Bytes::from_static(b"abcd")));
    assert!(body.frame().await.is_none());
}

#[tokio::test(start_paused = true)]
async fn a_silent_sse_stream_releases_at_the_keep_alive_deadline_and_commits() {
    use std::sync::Mutex;

    use axum::{
        extract::Request,
        http::{header::CONTENT_TYPE, Method},
        routing::post,
        Router,
    };
    use tower::ServiceExt;

    use crate::middleware::SseKeepAlive;

    const SECS: u64 = 15;
    type FrameTx = mpsc::Sender<Result<Bytes, Infallible>>;
    type FrameSlot = Arc<Mutex<Option<FrameTx>>>;

    let sse_app = |secs: u64,
                   registry: Arc<WorkerRegistry>,
                   policies: Arc<PolicyRegistry>,
                   slot: FrameSlot| {
        let make = move || {
            let registry = Arc::clone(&registry);
            let policies = Arc::clone(&policies);
            let slot = Arc::clone(&slot);
            move || {
                let registry = Arc::clone(&registry);
                let policies = Arc::clone(&policies);
                let slot = Arc::clone(&slot);
                async move {
                    let work_policies = Arc::clone(&policies);
                    let work = async move {
                        let hold = RequestHold::default();
                        let placed = ask_as(&registry, &work_policies, ("", UNDER), &hold)
                            .expect("the load limit has room");
                        let (tx, mut response) = stream_over(placed);
                        response
                            .headers_mut()
                            .insert(CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
                        *slot.lock().expect("slot") = Some(tx);
                        response
                    };
                    watched(&policies, work).await
                }
            }
        };
        Router::new()
            .route("/v1/chat/completions", post(make()))
            .route("/v1/messages", post(make()))
            .route_layer(SseKeepAlive::every_secs(secs).layer())
    };

    let post_req = |path: &str| {
        Request::builder()
            .method(Method::POST)
            .uri(path)
            .body(Body::empty())
            .expect("request")
    };

    let (registry, policies) = under_always();
    let policies = Arc::new(policies);
    let slot = Arc::new(Mutex::new(None));
    let app = sse_app(
        SECS,
        Arc::clone(&registry),
        Arc::clone(&policies),
        Arc::clone(&slot),
    );

    let mut pending = pin!(app.clone().oneshot(post_req("/v1/chat/completions")));
    assert!(
        poll_noting(pending.as_mut()).0.is_pending(),
        "silent SSE stream holds the 200 head before keep-alive fires"
    );
    tokio::time::sleep(Duration::from_secs(SECS - 1)).await;
    assert!(
        poll_noting(pending.as_mut()).0.is_pending(),
        "silent SSE stream stays held just before the keep-alive deadline"
    );
    let head = tokio::time::timeout(Duration::from_secs(2), pending)
        .await
        .expect("silent SSE stream must release at the keep-alive deadline")
        .expect("service ok");
    assert_eq!(head.status(), StatusCode::OK);
    let mut body = at_the_edge(head).into_body();
    let first = tokio::time::timeout(Duration::ZERO, body.frame())
        .await
        .expect("keep-alive ping must arrive immediately with the released head")
        .expect("ping frame")
        .expect("ok");
    assert_eq!(
        first.into_data().ok(),
        Some(Bytes::from_static(b": ping\n\n"))
    );

    let mut turning = arrival(&registry, &policies);
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(
        futures::poll!(&mut turning).is_pending(),
        "keep-alive release commits the placement so later arrivals wait"
    );
    assert!(put_out_rows(&policies).is_empty(), "nobody is put out");

    let second = tokio::time::timeout(Duration::from_secs(SECS + 1), body.frame())
        .await
        .expect("EdgeBody continues emitting keep-alive pings on schedule")
        .expect("second ping")
        .expect("ok");
    assert_eq!(
        second.into_data().ok(),
        Some(Bytes::from_static(b": ping\n\n"))
    );

    let tx = slot.lock().expect("slot").take().expect("worker sender");
    tx.send(Ok(Bytes::from_static(b"data: 1\n\n")))
        .await
        .expect("send chunk");
    let data = tokio::time::timeout(Duration::from_secs(1), body.frame())
        .await
        .expect("upstream chunk arrives")
        .expect("chunk")
        .expect("ok");
    assert_eq!(
        data.into_data().ok(),
        Some(Bytes::from_static(b"data: 1\n\n"))
    );
    drop((tx, body));
    placed_at_its_turn(turning, &registry, &policies).await;

    let mut messages = pin!(app.clone().oneshot(post_req("/v1/messages")));
    assert!(poll_noting(messages.as_mut()).0.is_pending());
    let head = tokio::time::timeout(Duration::from_secs(SECS + 1), messages)
        .await
        .expect("messages stream releases at keep-alive deadline")
        .expect("service ok");
    let mut body = at_the_edge(head).into_body();
    let ping = tokio::time::timeout(Duration::ZERO, body.frame())
        .await
        .expect("messages ping immediate")
        .expect("frame")
        .expect("ok");
    assert_eq!(
        ping.into_data().ok(),
        Some(Bytes::from_static(
            b"event: ping\ndata: {\"type\":\"ping\"}\n\n"
        ))
    );
    drop((slot.lock().expect("slot").take(), body));

    let mut preempted_early = pin!(app.oneshot(post_req("/v1/chat/completions")));
    let (parked, wake) = poll_noting(preempted_early.as_mut());
    assert!(parked.is_pending());
    tokio::time::sleep(Duration::from_secs(SECS - 5)).await;
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let Poll::Ready(Ok(refusal)) = poll_noting(preempted_early.as_mut()).0 else {
        panic!("preemption before keep-alive deadline must still answer 503");
    };
    assert_put_out(&refusal);
    drop(slot.lock().expect("slot").take());
    placed_at_its_turn(turning, &registry, &policies).await;

    let disabled = sse_app(
        0,
        Arc::clone(&registry),
        Arc::clone(&policies),
        Arc::clone(&slot),
    );
    let mut silent = pin!(disabled.oneshot(post_req("/v1/chat/completions")));
    assert!(poll_noting(silent.as_mut()).0.is_pending());
    tokio::time::sleep(Duration::from_secs(60)).await;
    let (parked, wake) = poll_noting(silent.as_mut());
    assert!(
        parked.is_pending(),
        "keep-alive disabled (0) keeps silent stream preemptible"
    );
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let Poll::Ready(Ok(refusal)) = poll_noting(silent.as_mut()).0 else {
        panic!("preempting a silent stream with keep-alive disabled must answer 503");
    };
    assert_put_out(&refusal);
    drop(slot.lock().expect("slot").take());
    placed_at_its_turn(turning, &registry, &policies).await;
}

#[tokio::test]
#[should_panic(expected = "PendingFirstFrame polled after completion")]
async fn a_completed_pending_first_frame_panics_on_repoll_instead_of_fabricating_503() {
    let (registry, policies) = with_the_right();
    let work = async {
        let hold = RequestHold::default();
        let _placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        let wait = take_preemptible().expect("preemptible wait");
        let mut pending = PendingFirstFrame::new(head(StatusCode::OK), wait);
        let ready = std::future::poll_fn(|cx| pending.poll(cx)).await;
        assert_eq!(ready.status(), StatusCode::OK);
        let _ = std::future::poll_fn(|cx| pending.poll(cx)).await;
        head(StatusCode::OK)
    };
    let _ = watched(&policies, work).await;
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

#[tokio::test(start_paused = true)]
async fn a_stream_preempted_before_first_byte_records_unavailable_overload_shed_and_commit_emits_deferred(
) {
    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::observability::metrics::{metrics_labels, Metrics};

    let (registry, policies) = with_the_right();
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    let worker = RefCell::new(None);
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
        let placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        let (frames, response) = stream_over(placed);
        *worker.borrow_mut() = Some(frames);
        Metrics::record_router_duration(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_CHAT,
            Duration::from_millis(10),
        );
        response
    };
    let mut victim = pin!(watched(&policies, work));
    let (parked, wake) = ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
    assert!(parked.is_pending());
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let (answer, _) = ::metrics::with_local_recorder(&recorder, || poll_noting(victim.as_mut()));
    let Poll::Ready(refusal) = answer else {
        panic!("preemption during PendingFirstFrame must answer 503");
    };
    assert_put_out(&refusal);
    placed_at_its_turn(turning, &registry, &policies).await;

    let page = handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{page}");
    assert!(rows[0].contains(r#"error_type="unavailable""#), "{rows:?}");
    assert!(rows[0].contains(r#"reason="overload_shed""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
    assert!(
        !page.contains("smg_router_request_duration_seconds"),
        "preempted stream must not emit deferred duration:\n{page}"
    );

    let (registry, policies) = with_the_right();
    let commit_recorder = PrometheusBuilder::new().build_recorder();
    let commit_handle = commit_recorder.handle();
    let worker = RefCell::new(None);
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
        let placed =
            ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
        let (frames, response) = stream_over(placed);
        *worker.borrow_mut() = Some(frames);
        Metrics::record_router_duration(
            metrics_labels::ROUTER_HTTP,
            metrics_labels::BACKEND_REGULAR,
            metrics_labels::CONNECTION_HTTP,
            "m",
            metrics_labels::ENDPOINT_CHAT,
            Duration::from_millis(10),
        );
        response
    };
    let mut delivered = pin!(watched(&policies, work));
    let (parked, _) =
        ::metrics::with_local_recorder(&commit_recorder, || poll_noting(delivered.as_mut()));
    assert!(parked.is_pending());
    let tx = worker.borrow_mut().take().expect("the work ran");
    tx.send(Ok(Bytes::from_static(b"data: ok\n\n")))
        .await
        .expect("send first frame");
    drop(tx);
    let (answer, _) =
        ::metrics::with_local_recorder(&commit_recorder, || poll_noting(delivered.as_mut()));
    let Poll::Ready(ok) = answer else {
        panic!("first frame commits PendingFirstFrame");
    };
    assert_eq!(ok.status(), StatusCode::OK);
    let page = commit_handle.render();
    assert!(
        !page.contains("smg_router_request_errors_total{"),
        "committed stream must record no router error:\n{page}"
    );
    let durations: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_duration_seconds_count{"))
        .collect();
    assert_eq!(durations.len(), 1, "{durations:?}\n{page}");
    assert!(durations[0].ends_with(" 1"), "{durations:?}");
}

#[test]
fn a_stream_relay_reset_racing_preemption_records_only_the_winning_router_error() {
    use std::rc::Rc;

    use metrics_exporter_prometheus::PrometheusBuilder;
    use smg_worker::test_support::RefusedAddress;

    use crate::{
        observability::metrics::{metrics_labels, Metrics},
        routers::http::{
            stream_failure::RelaySource,
            stream_relay::{relay_streaming_body, ChunkMode, Relay},
        },
        server::http_client_builder,
    };

    type UpstreamTx = mpsc::Sender<Result<Bytes, reqwest::Error>>;
    type LateRelay = Pin<Box<dyn Future<Output = ()>>>;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    let refused_err = || async {
        let refused = RefusedAddress::reserve();
        http_client_builder()
            .no_proxy()
            .build()
            .expect("http client")
            .get(format!("http://{}/v1/chat/completions", refused.addr()))
            .send()
            .await
            .expect_err("refused loopback connection")
    };

    let start_stream = |registry: &Arc<WorkerRegistry>,
                        policies: &PolicyRegistry,
                        upstream: Rc<RefCell<Option<UpstreamTx>>>| {
        let registry = Arc::clone(registry);
        let policies = policies.clone();
        async move {
            Metrics::record_router_request(
                metrics_labels::ROUTER_HTTP,
                metrics_labels::BACKEND_REGULAR,
                metrics_labels::CONNECTION_HTTP,
                "m",
                metrics_labels::ENDPOINT_CHAT,
                "true",
            );
            let hold = RequestHold::default();
            let placed =
                ask_as(&registry, &policies, ("", UNDER), &hold).expect("the load limit has room");
            let guard = placed.guard_keeping_end(None);
            let end = RequestEnd::of(&guard);
            let source = RelaySource::new("m", "/v1/chat/completions", Arc::clone(placed.worker()));
            let (tx, rx) = mpsc::channel::<Result<Bytes, reqwest::Error>>(4);
            *upstream.borrow_mut() = Some(tx);
            let mut headers = HeaderMap::new();
            headers.insert(
                http::header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            );
            let response = relay_streaming_body(
                ReceiverStream::new(rx),
                Relay {
                    status: StatusCode::OK,
                    upstream_sse: true,
                    source,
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
                Duration::from_millis(10),
            );
            response
        }
    };

    // Case 1: eviction fires after 200 head and the spawned relay processes an upstream
    // connection reset before PendingFirstFrame polls again. Preemption wins: only
    // unavailable/overload_shed is recorded, while worker failure accounting stays separate.
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    ::metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let (registry, policies) = with_the_right();
            let upstream = Rc::new(RefCell::new(None));
            let mut victim = pin!(watched(
                &policies,
                start_stream(&registry, &policies, Rc::clone(&upstream)),
            ));
            let (parked, wake) = poll_noting(victim.as_mut());
            assert!(parked.is_pending());
            let turning = arrival(&registry, &policies);
            until("the put-out's own wake", || wake.woken()).await;

            let tx = upstream.borrow_mut().take().expect("relay started");
            tx.send(Err(refused_err().await))
                .await
                .expect("send upstream reset");
            until(
                "spawned relay accounts upstream reset before watch polls again",
                || {
                    handle.render().lines().any(|line| {
                        line.starts_with("smg_worker_errors_total{") && line.ends_with(" 1")
                    })
                },
            )
            .await;

            let (answer, _) = poll_noting(victim.as_mut());
            let Poll::Ready(refusal) = answer else {
                panic!("preemption must win when PendingFirstFrame polls after eviction");
            };
            assert_put_out(&refusal);
            placed_at_its_turn(turning, &registry, &policies).await;
        });
    });
    let page = handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(
        rows.len(),
        1,
        "preempted stream with concurrent relay reset must record only 1 router error:\n{page}"
    );
    assert!(rows[0].contains(r#"error_type="unavailable""#), "{rows:?}");
    assert!(rows[0].contains(r#"reason="overload_shed""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
    assert!(
        !page.contains("smg_router_request_duration_seconds"),
        "preempted stream must not emit deferred duration:\n{page}"
    );
    let worker_rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_worker_errors_total{"))
        .collect();
    assert_eq!(worker_rows.len(), 1, "{worker_rows:?}\n{page}");
    assert!(worker_rows[0].ends_with(" 1"), "{worker_rows:?}");

    // Case 2: no eviction; upstream resets before the first byte so PendingFirstFrame commits
    // the relay's SSE error event and publishes the deferred backend error once.
    let err_recorder = PrometheusBuilder::new().build_recorder();
    let err_handle = err_recorder.handle();
    ::metrics::with_local_recorder(&err_recorder, || {
        runtime.block_on(async {
            let (registry, policies) = with_the_right();
            let upstream = Rc::new(RefCell::new(None));
            let mut delivered = pin!(watched(
                &policies,
                start_stream(&registry, &policies, Rc::clone(&upstream)),
            ));
            let (parked, wake) = poll_noting(delivered.as_mut());
            assert!(parked.is_pending());

            let tx = upstream.borrow_mut().take().expect("relay started");
            tx.send(Err(refused_err().await))
                .await
                .expect("send upstream reset");
            until("relay queues SSE error event", || wake.woken()).await;
            let before_commit = err_handle.render();
            assert!(
                before_commit.lines().any(|line| {
                    line.starts_with("smg_worker_errors_total{") && line.ends_with(" 1")
                }),
                "relay must have accounted the upstream reset before commit:\n{before_commit}"
            );
            assert!(
                !before_commit.contains("smg_router_request_errors_total{"),
                "relay router error must stay held until PendingFirstFrame commits:\n{before_commit}"
            );
            assert!(
                !before_commit.contains("smg_router_request_duration_seconds"),
                "head duration must stay held until PendingFirstFrame commits:\n{before_commit}"
            );

            let (answer, _) = poll_noting(delivered.as_mut());
            let Poll::Ready(ok) = answer else {
                panic!("relay error event must commit PendingFirstFrame without preemption");
            };
            assert_eq!(ok.status(), StatusCode::OK);
            let body = ok
                .into_body()
                .collect()
                .await
                .expect("collect SSE error event")
                .to_bytes();
            assert!(
                body.starts_with(b"data: {\"error\":"),
                "unexpected body: {}",
                String::from_utf8_lossy(&body)
            );
        });
    });
    let page = err_handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{page}");
    assert!(
        rows[0].contains(r#"error_type="backend_error""#),
        "{rows:?}"
    );
    assert!(
        rows[0].contains(r#"reason="transport_disconnect""#),
        "{rows:?}"
    );
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
    assert!(
        !page.contains("smg_router_request_duration_seconds"),
        "pre-first-byte relay error must replace head duration in the single outcome slot:\n{page}"
    );

    // Case 3: first byte commits normally, then a mid-stream reset still records backend_error.
    let mid_recorder = PrometheusBuilder::new().build_recorder();
    let mid_handle = mid_recorder.handle();
    ::metrics::with_local_recorder(&mid_recorder, || {
        runtime.block_on(async {
            let (registry, policies) = with_the_right();
            let upstream = Rc::new(RefCell::new(None));
            let mut delivered = pin!(watched(
                &policies,
                start_stream(&registry, &policies, Rc::clone(&upstream)),
            ));
            let (parked, wake) = poll_noting(delivered.as_mut());
            assert!(parked.is_pending());

            let tx = upstream.borrow_mut().take().expect("relay started");
            tx.send(Ok(Bytes::from_static(b"data: ok\n\n")))
                .await
                .expect("send first SSE chunk");
            until("first SSE frame wakes watch", || wake.woken()).await;
            let before_commit = mid_handle.render();
            assert!(
                !before_commit.contains("smg_router_request_errors_total{"),
                "no router error before first-frame commit:\n{before_commit}"
            );
            assert!(
                !before_commit.contains("smg_router_request_duration_seconds"),
                "head duration must stay held until PendingFirstFrame commits:\n{before_commit}"
            );

            let (answer, _) = poll_noting(delivered.as_mut());
            let Poll::Ready(ok) = answer else {
                panic!("first frame must commit PendingFirstFrame");
            };
            assert_eq!(ok.status(), StatusCode::OK);
            let committed = mid_handle.render();
            assert!(
                !committed.contains("smg_router_request_errors_total{"),
                "committed stream has no error before mid-stream reset:\n{committed}"
            );
            assert!(
                committed.lines().any(|line| {
                    line.starts_with("smg_router_request_duration_seconds_count{")
                        && line.ends_with(" 1")
                }),
                "first-frame commit must emit the single-slot head duration:\n{committed}"
            );

            tx.send(Err(refused_err().await))
                .await
                .expect("send mid-stream reset");
            drop(tx);
            let body = ok
                .into_body()
                .collect()
                .await
                .expect("collect mid-stream error body")
                .to_bytes();
            assert!(
                body.starts_with(b"data: ok\n\n"),
                "unexpected body: {}",
                String::from_utf8_lossy(&body)
            );
            until("mid-stream worker error recorded", || {
                mid_handle.render().lines().any(|line| {
                    line.starts_with("smg_worker_errors_total{") && line.ends_with(" 1")
                })
            })
            .await;
        });
    });
    let page = mid_handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{page}");
    assert!(
        rows[0].contains(r#"error_type="backend_error""#),
        "{rows:?}"
    );
    assert!(
        rows[0].contains(r#"reason="transport_disconnect""#),
        "{rows:?}"
    );
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
    let durations: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_duration_seconds_count{"))
        .collect();
    assert_eq!(durations.len(), 1, "{durations:?}\n{page}");
    assert!(durations[0].ends_with(" 1"), "{durations:?}");

    // Case 4: preemption finalizes first, and a late scoped relay error after preemption
    // still suppresses the duplicate router error while keeping worker accounting separate.
    let late_recorder = PrometheusBuilder::new().build_recorder();
    let late_handle = late_recorder.handle();
    ::metrics::with_local_recorder(&late_recorder, || {
        runtime.block_on(async {
            use crate::routers::http::stream_failure::UpstreamCut;

            let (registry, policies) = with_the_right();
            let late_relay: Rc<RefCell<Option<LateRelay>>> = Rc::new(RefCell::new(None));
            let worker = RefCell::new(None);
            let err = refused_err().await;
            let work = {
                let registry = Arc::clone(&registry);
                let policies = policies.clone();
                let late_relay = Rc::clone(&late_relay);
                let worker = &worker;
                async move {
                    Metrics::record_router_request(
                        metrics_labels::ROUTER_HTTP,
                        metrics_labels::BACKEND_REGULAR,
                        metrics_labels::CONNECTION_HTTP,
                        "m",
                        metrics_labels::ENDPOINT_CHAT,
                        "true",
                    );
                    let hold = RequestHold::default();
                    let placed = ask_as(&registry, &policies, ("", UNDER), &hold)
                        .expect("the load limit has room");
                    let source =
                        RelaySource::new("m", "/v1/chat/completions", Arc::clone(placed.worker()));
                    let cut = UpstreamCut::of(&err);
                    *late_relay.borrow_mut() = Some(Box::pin(scope_relay_outcome(async move {
                        source.account(&cut, 0);
                    })));
                    let (frames, response) = stream_over(placed);
                    *worker.borrow_mut() = Some(frames);
                    response
                }
            };
            let mut victim = pin!(watched(&policies, work));
            let (parked, wake) = poll_noting(victim.as_mut());
            assert!(parked.is_pending());
            let turning = arrival(&registry, &policies);
            until("the put-out's own wake", || wake.woken()).await;
            let (answer, _) = poll_noting(victim.as_mut());
            let Poll::Ready(refusal) = answer else {
                panic!("preemption must resolve victim");
            };
            assert_put_out(&refusal);
            placed_at_its_turn(turning, &registry, &policies).await;

            let late = late_relay.borrow_mut().take().expect("late relay captured");
            late.await;
        });
    });
    let page = late_handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{page}");
    assert!(rows[0].contains(r#"error_type="unavailable""#), "{rows:?}");
    assert!(rows[0].contains(r#"reason="overload_shed""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
    let worker_rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_worker_errors_total{"))
        .collect();
    assert_eq!(worker_rows.len(), 1, "{worker_rows:?}\n{page}");
    assert!(worker_rows[0].ends_with(" 1"), "{worker_rows:?}");
}

#[test]
fn a_scoped_relay_duration_is_held_until_commit_and_suppressed_on_preemption() {
    use std::rc::Rc;

    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::observability::metrics::{metrics_labels, Metrics};

    type RelayTask = Pin<Box<dyn Future<Output = ()>>>;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    let run_case = |preempt: bool| {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        ::metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let (registry, policies) = with_the_right();
                let relay_task: Rc<RefCell<Option<RelayTask>>> = Rc::new(RefCell::new(None));
                let worker = RefCell::new(None);
                let work = {
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let relay_task = Rc::clone(&relay_task);
                    let worker = &worker;
                    async move {
                        Metrics::record_router_request(
                            metrics_labels::ROUTER_HTTP,
                            metrics_labels::BACKEND_REGULAR,
                            metrics_labels::CONNECTION_HTTP,
                            "m",
                            metrics_labels::ENDPOINT_AUDIO_TRANSCRIPTIONS,
                            "true",
                        );
                        let hold = RequestHold::default();
                        let placed = ask_as(&registry, &policies, ("", UNDER), &hold)
                            .expect("the load limit has room");
                        *relay_task.borrow_mut() = Some(Box::pin(scope_relay_outcome(async {
                            Metrics::record_router_duration(
                                metrics_labels::ROUTER_HTTP,
                                metrics_labels::BACKEND_REGULAR,
                                metrics_labels::CONNECTION_HTTP,
                                "m",
                                metrics_labels::ENDPOINT_AUDIO_TRANSCRIPTIONS,
                                Duration::from_millis(12),
                            );
                        })));
                        let (frames, response) = stream_over(placed);
                        *worker.borrow_mut() = Some(frames);
                        response
                    }
                };
                let mut watch = pin!(watched(&policies, work));
                let (parked, wake) = poll_noting(watch.as_mut());
                assert!(parked.is_pending());

                let relay = relay_task.borrow_mut().take().expect("relay task captured");
                relay.await;
                assert!(
                    !handle
                        .render()
                        .contains("smg_router_request_duration_seconds"),
                    "scoped relay duration must stay held while PendingFirstFrame is pending:\n{}",
                    handle.render()
                );

                if preempt {
                    let turning = arrival(&registry, &policies);
                    until("the put-out's own wake", || wake.woken()).await;
                    let (answer, _) = poll_noting(watch.as_mut());
                    let Poll::Ready(refusal) = answer else {
                        panic!("preemption must resolve watch");
                    };
                    assert_put_out(&refusal);
                    placed_at_its_turn(turning, &registry, &policies).await;
                } else {
                    let frames = worker.borrow_mut().take().expect("worker stream");
                    frames
                        .send(Ok(Bytes::from_static(b"data: ok\n\n")))
                        .await
                        .expect("send first frame");
                    until("first frame wakes watch", || wake.woken()).await;
                    let (answer, _) = poll_noting(watch.as_mut());
                    let Poll::Ready(ok) = answer else {
                        panic!("first frame must commit watch");
                    };
                    assert_eq!(ok.status(), StatusCode::OK);
                }
            });
        });
        handle.render()
    };

    let preempted_page = run_case(true);
    let err_rows: Vec<&str> = preempted_page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(err_rows.len(), 1, "{err_rows:?}\n{preempted_page}");
    assert!(
        err_rows[0].contains(r#"reason="overload_shed""#),
        "{err_rows:?}"
    );
    assert!(
        !preempted_page.contains("smg_router_request_duration_seconds"),
        "preempted stream must suppress deferred relay duration:\n{preempted_page}"
    );

    let committed_page = run_case(false);
    let dur_rows: Vec<&str> = committed_page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_duration_seconds_count{"))
        .collect();
    assert_eq!(dur_rows.len(), 1, "{dur_rows:?}\n{committed_page}");
    assert!(dur_rows[0].ends_with(" 1"), "{dur_rows:?}");
    assert!(
        !committed_page.contains("smg_router_request_errors_total{"),
        "committed stream must record no router error:\n{committed_page}"
    );
}

#[test]
fn a_driven_grpc_stream_preempted_during_failure_probe_records_only_overload_shed() {
    use metrics_exporter_prometheus::PrometheusBuilder;
    use tokio::sync::{oneshot, Notify};

    use crate::{
        observability::metrics::{metrics_labels, Metrics},
        routers::grpc::common::responses::{build_sse_response_driven, driven_channel, ReadingEnd},
    };

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    // Case 1: preemption drops DrivenBody while reading awaits an error probe; DrivenBody::drop
    // spawns reading, which then accounts its engine error. Only overload_shed must be recorded.
    let recorder = PrometheusBuilder::new().build_recorder();
    let handle = recorder.handle();
    ::metrics::with_local_recorder(&recorder, || {
        runtime.block_on(async {
            let (registry, policies) = with_the_right();
            let probe = Arc::new(Notify::new());
            let (done_tx, done_rx) = oneshot::channel::<()>();
            let work = {
                let registry = Arc::clone(&registry);
                let policies = policies.clone();
                let probe = Arc::clone(&probe);
                async move {
                    Metrics::record_router_request(
                        metrics_labels::ROUTER_GRPC,
                        metrics_labels::BACKEND_REGULAR,
                        metrics_labels::CONNECTION_GRPC,
                        "m",
                        metrics_labels::ENDPOINT_CHAT,
                        "true",
                    );
                    let hold = RequestHold::default();
                    let placed = ask_as(&registry, &policies, ("", UNDER), &hold)
                        .expect("the load limit has room");
                    let (tx, rx) = driven_channel();
                    let reading = async move {
                        let _keep_open = tx;
                        probe.notified().await;
                        Metrics::record_router_error(
                            metrics_labels::ROUTER_GRPC,
                            metrics_labels::BACKEND_REGULAR,
                            metrics_labels::CONNECTION_GRPC,
                            "m",
                            metrics_labels::ENDPOINT_CHAT,
                            "engine_error",
                            "engine_error",
                        );
                        let _ = done_tx.send(());
                        ReadingEnd::Failed
                    };
                    let response =
                        build_sse_response_driven(Box::pin(reading), rx, placed.guard(None));
                    Metrics::record_router_duration(
                        metrics_labels::ROUTER_GRPC,
                        metrics_labels::BACKEND_REGULAR,
                        metrics_labels::CONNECTION_GRPC,
                        "m",
                        metrics_labels::ENDPOINT_CHAT,
                        Duration::from_millis(10),
                    );
                    response
                }
            };
            let mut victim = pin!(watched(&policies, work));
            let (parked, wake) = poll_noting(victim.as_mut());
            assert!(parked.is_pending());

            let turning = arrival(&registry, &policies);
            until("the put-out's own wake", || wake.woken()).await;
            let (answer, _) = poll_noting(victim.as_mut());
            let Poll::Ready(refusal) = answer else {
                panic!("preemption must resolve DrivenBody stream");
            };
            assert_put_out(&refusal);
            placed_at_its_turn(turning, &registry, &policies).await;

            probe.notify_one();
            tokio::time::timeout(Duration::from_secs(5), done_rx)
                .await
                .expect("detached reading ends in time")
                .expect("detached reading reports its end");
        });
    });
    let page = handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(
        rows.len(),
        1,
        "preempted DrivenBody stream must record only 1 router error:\n{page}"
    );
    assert!(rows[0].contains(r#"error_type="unavailable""#), "{rows:?}");
    assert!(rows[0].contains(r#"reason="overload_shed""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
    assert!(
        !page.contains("smg_router_request_duration_seconds"),
        "preempted DrivenBody stream must not emit deferred duration:\n{page}"
    );

    // Case 2: first frame commits, then DrivenBody drops and its spawned reading records a
    // post-commit error normally.
    let mid_recorder = PrometheusBuilder::new().build_recorder();
    let mid_handle = mid_recorder.handle();
    ::metrics::with_local_recorder(&mid_recorder, || {
        runtime.block_on(async {
            let (registry, policies) = with_the_right();
            let probe = Arc::new(Notify::new());
            let (done_tx, done_rx) = oneshot::channel::<()>();
            let work = {
                let registry = Arc::clone(&registry);
                let policies = policies.clone();
                let probe = Arc::clone(&probe);
                async move {
                    Metrics::record_router_request(
                        metrics_labels::ROUTER_GRPC,
                        metrics_labels::BACKEND_REGULAR,
                        metrics_labels::CONNECTION_GRPC,
                        "m",
                        metrics_labels::ENDPOINT_CHAT,
                        "true",
                    );
                    let hold = RequestHold::default();
                    let placed = ask_as(&registry, &policies, ("", UNDER), &hold)
                        .expect("the load limit has room");
                    let (tx, rx) = driven_channel();
                    let reading = async move {
                        tx.send(Ok(Bytes::from_static(b"data: ok\n\n")))
                            .await
                            .expect("first frame queued");
                        probe.notified().await;
                        Metrics::record_router_error(
                            metrics_labels::ROUTER_GRPC,
                            metrics_labels::BACKEND_REGULAR,
                            metrics_labels::CONNECTION_GRPC,
                            "m",
                            metrics_labels::ENDPOINT_CHAT,
                            "engine_error",
                            "engine_error",
                        );
                        let _ = done_tx.send(());
                        ReadingEnd::Failed
                    };
                    let response =
                        build_sse_response_driven(Box::pin(reading), rx, placed.guard(None));
                    Metrics::record_router_duration(
                        metrics_labels::ROUTER_GRPC,
                        metrics_labels::BACKEND_REGULAR,
                        metrics_labels::CONNECTION_GRPC,
                        "m",
                        metrics_labels::ENDPOINT_CHAT,
                        Duration::from_millis(10),
                    );
                    response
                }
            };
            let mut delivered = pin!(watched(&policies, work));
            let (answer, _) = poll_noting(delivered.as_mut());
            let Poll::Ready(ok) = answer else {
                panic!("ready first frame must commit DrivenBody");
            };
            assert_eq!(ok.status(), StatusCode::OK);
            drop(ok);

            probe.notify_one();
            tokio::time::timeout(Duration::from_secs(5), done_rx)
                .await
                .expect("detached reading ends in time")
                .expect("detached reading reports its end");
        });
    });
    let page = mid_handle.render();
    let rows: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_errors_total{"))
        .collect();
    assert_eq!(rows.len(), 1, "{rows:?}\n{page}");
    assert!(rows[0].contains(r#"error_type="engine_error""#), "{rows:?}");
    assert!(rows[0].ends_with(" 1"), "{rows:?}");
    let durations: Vec<&str> = page
        .lines()
        .filter(|line| line.starts_with("smg_router_request_duration_seconds_count{"))
        .collect();
    assert_eq!(durations.len(), 1, "{durations:?}\n{page}");
    assert!(durations[0].ends_with(" 1"), "{durations:?}");
}

#[test]
fn cancelled_pending_watch_suppresses_late_router_error_and_runs_cleanup() {
    use std::{
        rc::Rc,
        sync::atomic::{AtomicBool, Ordering},
    };

    use metrics_exporter_prometheus::PrometheusBuilder;

    use crate::observability::metrics::{metrics_labels, Metrics};

    type RelayTask = Pin<Box<dyn Future<Output = ()>>>;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("current_thread runtime");

    for report_before_cancel in [true, false] {
        let recorder = PrometheusBuilder::new().build_recorder();
        let handle = recorder.handle();
        let cleanup_ran = Arc::new(AtomicBool::new(false));
        ::metrics::with_local_recorder(&recorder, || {
            runtime.block_on(async {
                let (registry, policies) = with_the_right();
                let relay_task: Rc<RefCell<Option<RelayTask>>> = Rc::new(RefCell::new(None));
                let worker = RefCell::new(None);
                let cleanup = Arc::clone(&cleanup_ran);
                let work = {
                    let registry = Arc::clone(&registry);
                    let policies = policies.clone();
                    let relay_task = Rc::clone(&relay_task);
                    let worker = &worker;
                    async move {
                        Metrics::record_router_request(
                            metrics_labels::ROUTER_HTTP,
                            metrics_labels::BACKEND_REGULAR,
                            metrics_labels::CONNECTION_HTTP,
                            "m",
                            metrics_labels::ENDPOINT_CHAT,
                            "true",
                        );
                        let hold = RequestHold::default();
                        let placed = ask_as(&registry, &policies, ("", UNDER), &hold)
                            .expect("the load limit has room");
                        *relay_task.borrow_mut() =
                            Some(Box::pin(scope_relay_outcome(async move {
                                Metrics::record_router_error(
                                    metrics_labels::ROUTER_HTTP,
                                    metrics_labels::BACKEND_REGULAR,
                                    metrics_labels::CONNECTION_HTTP,
                                    "m",
                                    metrics_labels::ENDPOINT_CHAT,
                                    "upstream_reset",
                                    "stream_error",
                                );
                                on_relay_commit(move || {
                                    cleanup.store(true, Ordering::SeqCst);
                                });
                            })));
                        let (frames, response) = stream_over(placed);
                        *worker.borrow_mut() = Some(frames);
                        response
                    }
                };
                let mut watch = Box::pin(watched(&policies, work));
                let (parked, _) = poll_noting(watch.as_mut());
                assert!(parked.is_pending());

                let relay = relay_task.borrow_mut().take().expect("relay task captured");
                if report_before_cancel {
                    relay.await;
                    assert!(
                        !cleanup_ran.load(Ordering::SeqCst),
                        "cleanup must stay deferred while watch is still pending"
                    );
                    drop(watch);
                } else {
                    drop(watch);
                    relay.await;
                }
            });
        });
        assert!(
            cleanup_ran.load(Ordering::SeqCst),
            "disconnect cleanup must run on cancel (report_before_cancel={report_before_cancel})"
        );
        let page = handle.render();
        assert!(
            !page.contains("smg_router_request_errors_total{"),
            "cancelled pending watch must suppress router error regardless of relay scheduling \
             (report_before_cancel={report_before_cancel}):\n{page}"
        );
    }
}
