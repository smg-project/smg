//! A placed request that an arrival puts out, over the gateway's own
//! engine. The spec's queue of the band -100 holds the right
//! (`can_preempt`), and the bands under it are its victims. A route's work
//! runs under its handler's watch ([`watched`]), which takes the wait that
//! a placing call leaves.
//!
//! Put out ahead of its answer's head, a request reads the 503 of its own
//! code, with the header that tells a preemption from an overload and the
//! engine's hint of one second. A pair is put out whole and reads the
//! same. Put out behind its head, a stream ends with no frame, and its head
//! stays as it left. A stream whose first frame went is not put out. In
//! each case the arrival takes a ticket and is placed at its turn.
//!
//! Two cases stand on the put-out's own wake. The worker is silent: no byte
//! and no frame of it wakes the watch or the body, and no keep-alive is
//! handed. The case polls the watch, or the body, once under a waker that
//! notes its wake, and polls it again only behind that wake.
//!
//! Three cases are of a race that the put-out wins. A head that stands
//! ready beside it goes nowhere: the watch answers the 503. So it does
//! where the work places its request again in the poll that hears of the
//! put-out: the first call's wait stays in its cell. A first frame that
//! stands ready behind it is not sent: the body ends with no frame.
//!
//! Two cases are of the one placing call that a watch lists, the request's
//! first that places. A call that placed nothing leaves the watch open: a
//! request placed at its ticket's turn is listed, and is put out. A second
//! call behind one that placed is the plain call: nobody puts its placement
//! out.
//!
//! Three cases are of work that no later ask of the client takes back
//! ([`committed`]). A request that came to it is put out no more. One that
//! an arrival put out ahead of it runs none of it, as a tool loop runs no
//! tool. A route that says so ahead of its first placing call is never
//! listed, as a background response is.
//!
//! Two more are of what is not listed. Under a spec that gives no band the
//! right, and in a gateway with no engine, a watch lends no cell. A request
//! placed outside a watch is never put out: nobody would hear it.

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

/// The band of the cases' victim: it lies under the queue that holds the
/// right.
const UNDER: i32 = -200;

/// The band of the cases' arrival: its queue holds the right.
const OVER: i32 = -100;

/// The series of the requests that an arrival put out, up to its labels.
const PUT_OUT_ROWS: &str = "smg_policy_admission_preempted_total{";

/// A gateway's one regular worker, under a spec whose queue of the band
/// -100 may put a placed request of a lower band out.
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

/// A waker that notes its wake.
#[derive(Default)]
struct Noted(AtomicBool);

impl Wake for Noted {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::Release);
    }
}

impl Noted {
    /// Whether the waker was woken.
    fn woken(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// One poll of `parked` under a waker of its own, which notes its wake.
/// Nothing else polls `parked`, so a wake of that waker is the wake that
/// the parked future asked for.
fn poll_noting<F: Future>(parked: Pin<&mut F>) -> (Poll<F::Output>, Arc<Noted>) {
    let noted = Arc::new(Noted::default());
    let waker = Waker::from(Arc::clone(&noted));
    let polled = parked.poll(&mut Context::from_waker(&waker));
    (polled, noted)
}

/// The arrival: a request of the band that holds the right asks while the
/// worker's one send is taken. It is not placed: it takes a ticket, as any
/// held request does, and its wait is handed back.
fn arrival(registry: &WorkerRegistry, policies: &PolicyRegistry) -> Turning {
    let hold = RequestHold::default();
    let asked = ask_as(registry, policies, ("", OVER), &hold);
    assert!(asked.is_err(), "the load limit is full");
    assert!(hold.waits(), "the arrival takes a ticket");
    turn(hold, policies).expect("the arrival waits")
}

/// The arrival's turn comes, and it is placed with its ticket.
async fn placed_at_its_turn(
    turning: Turning,
    registry: &WorkerRegistry,
    policies: &PolicyRegistry,
) {
    let hold = turning.await.expect("the arrival's turn comes");
    let placed = ask_as(registry, policies, ("", OVER), &hold);
    assert!(placed.is_ok(), "the arrival is placed at its turn");
}

/// The rows of the engine's page of series that count requests put out.
fn put_out_rows(policies: &PolicyRegistry) -> Vec<String> {
    let mut page = String::new();
    let engine = policies.engine().expect("the gateway's engine");
    engine.render_series(&mut page);
    let rows = page.lines().filter(|row| row.starts_with(PUT_OUT_ROWS));
    rows.map(str::to_owned).collect()
}

/// The answer of a request that was put out: the 503 under its own code,
/// with the engine's hint of one second and the header that tells a
/// preemption from an overload.
fn assert_put_out(refusal: &Response) {
    let unavailable = StatusCode::SERVICE_UNAVAILABLE;
    assert_eq!(read(refusal), (unavailable, PREEMPTED_CODE, Some("1")));
    let marked = refusal.headers().get(HEADER_X_SMG_PREEMPTED);
    let marked = marked.map(|sent| sent.to_str().expect("a word"));
    assert_eq!(marked, Some("true"));
}

/// A request that an arrival puts out ahead of its answer's head reads the
/// 503 of its own code, and its worker need send nothing for that. The
/// victim's work places its request and then hears no byte of its worker,
/// for ever. The arrival finds the load limit full, puts the victim out and
/// takes a ticket. The put-out's own wake wakes the watch: nothing else
/// polls it. The watch answers 503 under `policy_preempted`, with
/// `Retry-After: 1` and `X-SMG-Preempted: true`, inside a second of the
/// case's clock. The engine's page counts the one request, by its band's
/// label and by the arrival's band, and the arrival is placed at its turn.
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

/// A pair is put out whole, and reads the same answer. The spec holds a
/// pair behind the one send of its prefill worker, and its queue of the
/// band -100 holds the right. A pair of a lower band is placed under a
/// watch and hears nothing of its workers. A pair of the band -100 puts it
/// out and takes a ticket. The watch answers the 503 of the code
/// `policy_preempted`, and the arrival's pair is placed at its turn.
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

/// A request that is put out while its answer's head stands ready reads
/// the 503 all the same: no byte of that answer went. The victim's work
/// places its request and waits for its worker's head. The arrival puts the
/// request out, and the worker's head comes before the watch runs again.
/// The watch lets that head go with the work, and answers the 503 of the
/// code `policy_preempted`. The arrival is placed at its turn.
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

/// A request that is put out reads the 503 also where its work places it
/// again in the poll that hears of the put-out. The victim's work places
/// its request and waits for a signal. The arrival puts the request out.
/// The signal comes ahead of the watch's next poll: the work lets its
/// placement go and asks again, as a retry on another worker does, before
/// the watch looks at its wait. The first call's wait stays in its cell:
/// the watch answers the 503 of the code `policy_preempted`, the work goes
/// with what its second call left, and the arrival is placed at its turn.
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

/// A call that placed nothing leaves the watch open: a request that is
/// placed at its ticket's turn is listed, and an arrival puts it out. A
/// request with no watch about it holds the worker's one send. The victim's
/// work asks under its watch, finds the load limit full, takes a ticket and
/// waits for its turn. The first request ends, the victim's turn comes, and
/// its second placing call places it: the first of its watch that places.
/// The arrival then puts it out, and the watch answers the 503 of the code
/// `policy_preempted`. The arrival is placed at its turn.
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

/// A watch lists one placing call, the request's first that places: a
/// second call behind it is the plain call, and nobody puts its placement
/// out. The work places its request, lets that placement go and places
/// again, as a retry on another worker does. The arrival finds the load
/// limit full and nobody to put out: it takes a ticket and waits, nothing
/// wakes the watch, and the engine's page counts no request put out. The
/// work then answers its own head, and the arrival is placed once the
/// second placement ends.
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

/// A request that came to work no later ask takes back is put out no more.
/// The work calls [`committed`] as a tool loop does ahead of its first tool.
/// The arrival finds the load limit full and nobody to put out: it
/// takes a ticket and waits, nothing wakes the watch, and the engine's page
/// counts no request put out. The work then answers its own head, and the
/// arrival is placed once the placement ends.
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

/// A request that an arrival put out ahead of such work runs none of it.
/// The victim's work places its request and waits for its worker. The
/// arrival puts the request out, and the worker's answer comes ahead of the
/// watch's next poll, as a tool loop's first model call may. The work lets
/// its placement go and asks before its next act ([`committed`]): it reads
/// that it was put out, and runs no tool. The watch answers the 503 of the
/// code `policy_preempted`, and the arrival is placed at its turn.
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

/// A route that says so ahead of its first placing call is never listed,
/// as a background response is: its work runs on behind its answer. The
/// work says it ([`committed`]) and then places its request. The arrival
/// finds nobody to put out: it takes a ticket and waits, and the engine's
/// page counts no request put out. The arrival is placed once the
/// placement ends.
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

/// The head of an answer with no body, under `status`.
fn head(status: StatusCode) -> Response {
    let mut head = Response::new(Body::empty());
    *head.status_mut() = status;
    head
}

/// Whether a route's work under the watch of `policies` finds the cell
/// that a placing call leaves its wait in.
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

/// A watch lends its cell under a spec that gives a band the right, and
/// under no other. Under the cases' spec with the right the work finds the
/// cell. Under the same spec without the word it finds none, and so does
/// the work of a gateway that started no engine: each runs alone.
#[tokio::test]
async fn a_watch_lends_its_cell_under_a_spec_with_the_right_alone() {
    let (_registry, policies) = with_the_right();
    assert!(lends_a_cell(&policies).await, "the right lends the cell");
    let (_registry, policies) = banded(serde_json::json!({}));
    assert!(!lends_a_cell(&policies).await, "no right, no cell");
    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    assert!(!lends_a_cell(&policies).await, "no engine, no cell");
}

/// A request placed outside a watch is never put out: nobody would hear
/// it. The spec gives the band -100 the right, and a request of a lower
/// band takes the worker's one send with no watch about it. The arrival
/// takes a ticket and waits on: the placed request keeps its send, and the
/// engine's page counts no request put out. The arrival is placed once
/// that request ends.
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

/// The frames that a case's worker sends, and the answer's head over
/// them: a 200 whose body reads those frames and keeps `placed`, as a
/// route's stream keeps its placement until it ends.
fn stream_over(placed: Placed) -> (mpsc::Sender<Result<Bytes, Infallible>>, Response) {
    let (worker, frames) = mpsc::channel(1);
    let frames = ReceiverStream::new(frames).map(move |frame| {
        let _kept: &Placed = &placed;
        frame
    });
    (worker, Response::new(Body::from_stream(frames)))
}

/// A stream that an arrival puts out behind its head ends with no frame,
/// and its worker need send nothing for that. The victim's work places
/// its request and answers a 200 head over a body whose first frame never
/// comes: no keep-alive is handed. The watch leaves the request's wait to
/// the edge's body wrapper. The arrival puts the request out and takes a
/// ticket. The put-out's own wake wakes the body: nothing else polls it.
/// The body then ends with no frame, the head stays 200, and the arrival
/// is placed at its turn.
#[tokio::test(start_paused = true)]
async fn a_stream_put_out_behind_its_head_ends_with_no_frame() {
    let (registry, policies) = with_the_right();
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
    let mut frame = pin!(body.frame());
    let (parked, wake) = poll_noting(frame.as_mut());
    assert!(parked.is_pending(), "the worker sent no frame");
    let began = tokio::time::Instant::now();
    let turning = arrival(&registry, &policies);
    until("the put-out's own wake", || wake.woken()).await;
    let (ended, _) = poll_noting(frame.as_mut());
    assert!(
        matches!(ended, Poll::Ready(None)),
        "the body ends with no frame"
    );
    let waited = began.elapsed();
    assert!(
        waited < Duration::from_secs(1),
        "inside a second: {waited:?}"
    );
    assert!(worker.is_some(), "the worker's end stood open throughout");
    placed_at_its_turn(turning, &registry, &policies).await;
}

/// A stream that an arrival puts out sends no frame, also where its
/// worker's first frame stands ready. The victim's work answers a 200 head
/// over a body, and nobody reads the body yet. The arrival puts the request
/// out and takes a ticket. The worker's first frame then comes, and the
/// body's first read finds it: the frame is not sent, the body ends with no
/// frame, and the arrival is placed at its turn.
#[tokio::test(start_paused = true)]
async fn a_stream_put_out_ahead_of_a_ready_first_frame_sends_no_frame() {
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
    let turning = arrival(&registry, &policies);
    let first = Bytes::from_static(b"data: 1\n\n");
    worker.send(Ok(first)).await.expect("the body's end stands");
    let read = body.frame().await;
    assert!(read.is_none(), "the body ends with no frame");
    placed_at_its_turn(turning, &registry, &policies).await;
}

/// A stream whose first frame went is not put out. The victim's work
/// answers a 200 head over a body, and the body's first frame goes out.
/// The arrival then finds nobody to put out: it takes a ticket and waits,
/// the stream's next frame goes out too, and the engine's page counts no
/// request put out. The arrival is placed once the stream ends.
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
    // The first frame is out: the arrival finds nobody to put out.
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
