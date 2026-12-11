//! The cases of a load limit that judges each worker by itself, where a
//! controller decides: each case of the engine's own entry, played again
//! on a controller's deciding thread with the same answers. A gateway's
//! ask is the wire's frame, the serve's own task tells the load reports,
//! and a turn is one that the controller tells the gateway.

use serde_json::{json, Value};
use smg_worker::{load::state::one_rank_load_reqs_only, worker::WorkerLoadResponse};
use tokio::task::JoinHandle;

use super::*;
use crate::{
    engine::in_process::Turned,
    service::controller::lifecycle::tests::{a_dispatched, a_released},
};

/// The model of one more worker, which numbers the publications. Its
/// report tells which publication a load limit of that model has read,
/// where two publications state the same loads of the model's own workers.
const OTHER_MODEL: &str = "model-b";

/// One load limit: `capacity` for each worker, on the sum of `metrics`. It
/// reopens at the limit itself: a worker has room again as soon as its
/// load stands under it.
fn limit(capacity: u64, metrics: &[&str]) -> Value {
    let metrics: Vec<Value> = metrics.iter().map(|name| json!({ "name": name })).collect();
    json!({ "limit": capacity, "metrics": metrics, "reopen_at_percent": 100 })
}

/// The limit of most cases: 8 requests a worker, queued or sent since its
/// report.
fn queued_limit() -> Value {
    limit(8, &["load.queued", "sent.requests"])
}

/// A report of that many queued and running requests.
fn requests(queued: i32, running: i32) -> WorkerLoadResponse {
    let mut report = one_rank_load_reqs_only(queued, 0.0, 0.0);
    report.loads[0].num_running_reqs = running;
    report
}

/// A report of `count` queued requests, and none running.
fn queued(count: i32) -> WorkerLoadResponse {
    requests(count, 0)
}

/// A report of that many resident tokens, and no request.
fn resident(tokens: i64) -> WorkerLoadResponse {
    let mut report = one_rank_load_reqs_only(0, 0.0, 0.0);
    report.loads[0].num_resident_tokens = Some(tokens);
    report
}

/// The load reports of a case: the serve's task that tells them to the
/// engine, and the worker of another model whose report numbers each
/// publication.
struct Reports {
    other: WorkerId,
    publication: i32,
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

/// A controller over `workers` ready workers of the model, two or four,
/// under an admission that holds every priority under zero with `limits`,
/// and its load reports.
async fn reporting(workers: usize, limits: &[Value]) -> (Bed, Reports) {
    let mut document = PolicySpec::preset("round_robin").expect("the round_robin preset");
    document.view.max_report_age_ms = Some(60_000);
    let spec = holding_with(
        document,
        json!({ "single": limits }),
        StageRegistry::builtin(),
    );
    let mut bed = bed(Some(spec), true, (1, 8), []);
    let objects = &bed.reads.objects;
    let other_name = match workers {
        2 => {
            bed.workers.truncate(2);
            "w2"
        }
        4 => {
            let fourth = ready(
                &bed.store,
                objects,
                "w3",
                MODEL,
                Role::Single,
                WireModes::NONE,
            );
            bed.workers.push(fourth);
            "e0"
        }
        _ => panic!("a case needs two or four workers"),
    };
    let other = ready(
        &bed.store,
        objects,
        other_name,
        OTHER_MODEL,
        Role::Single,
        WireModes::NONE,
    );
    // Each model's first ask enters its workers in the admission. Releasing
    // those picks leaves every worker at zero sends for the first report.
    for request in [frame(0, 0), frame_for(OTHER_MODEL, 0, 0)] {
        let answer = bed.ask(request).await;
        release(&bed, &answer).await;
    }
    let (stop, stopped) = watch::channel(false);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(frame_loads::tell_engine(
        Arc::clone(&bed.store),
        bed.reads.loads.clone(),
        stopped,
    ));
    let reports = Reports {
        other,
        publication: 0,
        stop,
        task,
    };
    (bed, reports)
}

impl Reports {
    /// Publishes one report a worker of the model, marks each worker as a
    /// host's load monitor marks it at a report, and waits until the
    /// deciding thread has read the publication.
    async fn publish<const N: usize>(&mut self, bed: &Bed, loads: [WorkerLoadResponse; N]) {
        assert_eq!(bed.workers.len(), N);
        self.publication += 1;
        let mut other = requests(self.publication, self.publication);
        other.loads[0].num_resident_tokens = Some(i64::from(self.publication));
        let workers = bed.workers.iter().copied().zip(loads);
        let objects = &bed.reads.objects;
        let registry = objects.registry();
        let reports = workers
            .chain([(self.other, other)])
            .map(|(id, report)| {
                let worker = objects.object_of(id).expect("the registered worker");
                let overloaded = worker.metadata().overload.is_overloaded(&report);
                registry.set_worker_overloaded(&worker, overloaded);
                (worker.url().to_owned(), report)
            })
            .collect();
        bed.loads
            .send_replace(LoadSnapshot::from_loads_for_test(reports));
        settled(|| {
            bed.store.deciding(|world| {
                let mut counted = 0;
                let mut publication = 0.0;
                let front = world.front();
                front.admission_load_limits(|limit| match limit.model {
                    MODEL => counted = limit.workers,
                    OTHER_MODEL => publication = limit.used,
                    _ => {}
                });
                counted as usize == N && publication == f64::from(self.publication)
            })
        })
        .await;
    }

    /// Ends the task that tells the reports.
    async fn stop(self) {
        self.stop.send_replace(true);
        timeout(PATIENCE, self.task)
            .await
            .expect("the load task heard its stop")
            .expect("the load task ended by itself");
    }
}

/// The ask of a gateway that holds its requests, for a request of a queued
/// priority with `tokens` prompt tokens.
fn held_frame(id: u8, tokens: u32) -> proto::DecideRequest {
    let mut request = frame(id, u64::from(id));
    let facts = request.facts.as_mut().expect("the frame's request facts");
    facts.priority = -100;
    facts.prompt_tokens = tokens;
    request.body_tokens = tokens;
    request.holds_requests = true;
    request
}

/// The ticket of an answer that has its request wait.
fn ticket(answer: &proto::DecideAnswer) -> u64 {
    let Outcome::Queue(queue) = outcome(answer) else {
        panic!("a queue answer with a ticket: {answer:?}");
    };
    assert_ne!(queue.ticket, 0, "the gateway can ask again with its ticket");
    queue.ticket
}

/// Asks for each request of `ids`, each of which must wait, and states
/// each one's ticket in its ask for the next time.
async fn waiting<const N: usize>(
    bed: &mut Bed,
    ids: [u8; N],
    tokens: u32,
) -> [proto::DecideRequest; N] {
    let mut requests = ids.map(|id| held_frame(id, tokens));
    let mut issued = BTreeSet::new();
    for request in &mut requests {
        let answer = bed.ask(request.clone()).await;
        let number = ticket(&answer);
        assert!(issued.insert(number), "each arrival takes its own ticket");
        request.ticket = Some(number);
    }
    requests
}

/// Asks again for a waiting request: it waits on, under its own ticket.
async fn still_waiting(bed: &mut Bed, request: proto::DecideRequest) {
    let number = request.ticket.expect("the waiting ticket");
    assert_eq!(ticket(&bed.ask(request).await), number);
}

/// The turns that the controller tells the gateway.
fn turns(bed: &Bed) -> Arc<Turned> {
    bed.store.deciding(|world| world.front().turned_of(GATEWAY))
}

/// The turns told to the gateway since the last read are those of
/// `requests`, in their order.
fn assert_turns<const N: usize>(turns: &Turned, requests: [&proto::DecideRequest; N]) {
    let expected = requests.map(|request| request.ticket.expect("the queued ticket"));
    assert_eq!(turns.take(), expected, "the turns told to the gateway");
}

/// The gateway says that it sent the request of `answer`.
async fn dispatch(bed: &Bed, answer: &proto::DecideAnswer) {
    let id = LeaseId(lease_of(answer).id);
    let frame = a_dispatched(id.0);
    let hand = Hand::new(GATEWAY);
    lifecycle::dispatched(&bed.store, &hand, &frame, Instant::now())
        .expect("a dispatch on the single side");
    settled(|| {
        let state = MemoryStore::get(&bed.store, GATEWAY, id).map(|record| record.state);
        matches!(state, Some(LeaseState::Dispatched { .. }))
    })
    .await;
}

/// The gateway gives the request of `answer` up ahead of its send.
async fn release(bed: &Bed, answer: &proto::DecideAnswer) {
    let id = LeaseId(lease_of(answer).id);
    let frame = a_released(id.0);
    lifecycle::released(&bed.store, &Hand::new(GATEWAY), &frame).expect("an unsent lease");
    settled(|| MemoryStore::get(&bed.store, GATEWAY, id).is_none()).await;
}

/// Four workers stand under a limit of 8 requests each, queued or sent
/// since their report. Two report 12 queued requests and two report 4. A
/// request of a queued priority passes, for two workers have room, and its
/// profile places it on one of them. So does the next.
#[tokio::test]
async fn a_request_passes_where_a_worker_has_room_and_goes_to_such_a_worker() {
    let (mut bed, mut reports) = reporting(4, &[queued_limit()]).await;
    reports.publish(&bed, [12, 12, 4, 4].map(queued)).await;
    for id in [1, 2] {
        let answer = bed.ask(held_frame(id, 0)).await;
        assert!(bed.workers[2..].contains(&picked(&answer)), "{answer:?}");
        dispatch(&bed, &answer).await;
    }
    reports.stop().await;
}

/// Four workers stand at their limit of 8, and four requests wait on
/// tickets. Then the third worker reports 7. One worker has room, so one
/// request goes: the first in line. It is placed on that worker, and its
/// send brings the worker to its limit again. Nobody else goes.
#[tokio::test]
async fn one_request_goes_where_one_worker_has_room() {
    let (mut bed, mut reports) = reporting(4, &[queued_limit()]).await;
    reports.publish(&bed, [8; 4].map(queued)).await;
    let turns = turns(&bed);
    let [first, second, third, fourth] = waiting(&mut bed, [1, 2, 3, 4], 0).await;
    reports.publish(&bed, [8, 8, 7, 8].map(queued)).await;
    assert_turns(&turns, [&first]);
    let answer = bed.ask(first).await;
    assert_eq!(picked(&answer), bed.workers[2], "the worker with room");
    dispatch(&bed, &answer).await;
    assert_turns(&turns, []);
    for request in [second, third, fourth] {
        still_waiting(&mut bed, request).await;
    }
    reports.stop().await;
}

/// A limit that reopens at itself gives a worker room again as soon as its
/// load stands under it. Two workers run 20 requests each under a limit of
/// 20, and two requests wait. A report of 20 again leaves both workers
/// overloaded. At 19 the first worker has room and one request goes,
/// though 19 stands over nine tenths of 20.
#[tokio::test]
async fn a_worker_under_its_limit_again_takes_a_request_with_no_rest() {
    let running_limit = limit(20, &["load.running", "sent.requests"]);
    let (mut bed, mut reports) = reporting(2, &[running_limit]).await;
    let running = |count| requests(0, count);
    reports.publish(&bed, [20; 2].map(running)).await;
    let turns = turns(&bed);
    let [first, second] = waiting(&mut bed, [1, 2], 0).await;
    reports.publish(&bed, [20; 2].map(running)).await;
    assert_turns(&turns, []);
    reports.publish(&bed, [19, 20].map(running)).await;
    assert_turns(&turns, [&first]);
    still_waiting(&mut bed, second).await;
    let answer = bed.ask(first).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    release(&bed, &answer).await;
    reports.stop().await;
}

/// One waiting request goes for each worker that has room, and the next
/// when that one has been placed. Four workers stand at their limit of 8,
/// and six requests wait. While no worker has room nobody goes. Then two
/// workers report an empty queue: two requests go, not six, though the two
/// workers have room for sixteen. The first is placed and sent, and the
/// third goes. The second is placed and given up ahead of its send, and
/// the fourth goes. The last two wait on.
#[tokio::test]
async fn one_turn_goes_out_for_each_worker_that_has_room() {
    let (mut bed, mut reports) = reporting(4, &[queued_limit()]).await;
    reports.publish(&bed, [8; 4].map(queued)).await;
    let turns = turns(&bed);
    let [first, second, third, fourth, fifth, sixth] =
        waiting(&mut bed, [1, 2, 3, 4, 5, 6], 0).await;
    reports.publish(&bed, [8; 4].map(queued)).await;
    assert_turns(&turns, []);
    reports.publish(&bed, [0, 0, 8, 8].map(queued)).await;
    assert_turns(&turns, [&first, &second]);

    let answer = bed.ask(first).await;
    assert!(bed.workers[..2].contains(&picked(&answer)), "{answer:?}");
    dispatch(&bed, &answer).await;
    assert_turns(&turns, [&third]);
    let answer = bed.ask(second).await;
    assert!(bed.workers[..2].contains(&picked(&answer)), "{answer:?}");
    release(&bed, &answer).await;
    assert_turns(&turns, [&fourth]);
    for request in [fifth, sixth] {
        still_waiting(&mut bed, request).await;
    }
    reports.stop().await;
}

/// A worker is overloaded where it stands over any one limit of its role.
/// Two workers stand under two limits: 4 requests running or sent, and 8
/// queued. The first reports 9 queued: it is over the second limit alone,
/// and the other worker takes the request. Then the other reports 4
/// running. Each worker is over one of its limits, so the next request
/// waits.
#[tokio::test]
async fn a_worker_over_one_of_two_limits_takes_nothing_while_another_takes_the_request() {
    let limits = [
        limit(4, &["load.running", "sent.requests"]),
        limit(8, &["load.queued"]),
    ];
    let (mut bed, mut reports) = reporting(2, &limits).await;
    reports
        .publish(&bed, [requests(9, 1), requests(2, 1)])
        .await;
    let answer = bed.ask(held_frame(1, 0)).await;
    assert_eq!(picked(&answer), bed.workers[1], "under both limits");
    dispatch(&bed, &answer).await;
    reports
        .publish(&bed, [requests(9, 1), requests(2, 4)])
        .await;
    ticket(&bed.ask(held_frame(2, 0)).await);
    reports.stop().await;
}

/// A limit in tokens opens the same way. Two workers hold 200,000 resident
/// tokens each under a limit of 200,000, and two requests of 150 tokens
/// wait. A report of 200,000 again leaves both workers overloaded. At
/// 199,999 the first worker has room and one request goes. Room is yes or
/// no: the request's 150 tokens play no part, and its lease states them.
#[tokio::test]
async fn a_limit_in_tokens_opens_as_soon_as_a_worker_stands_under_it() {
    let tokens = limit(200_000, &["load.resident_tokens", "sent.tokens"]);
    let (mut bed, mut reports) = reporting(2, &[tokens]).await;
    reports.publish(&bed, [200_000; 2].map(resident)).await;
    let turns = turns(&bed);
    let [first, second] = waiting(&mut bed, [1, 2], 150).await;
    reports.publish(&bed, [200_000; 2].map(resident)).await;
    assert_turns(&turns, []);
    reports
        .publish(&bed, [199_999, 200_000].map(resident))
        .await;
    assert_turns(&turns, [&first]);
    still_waiting(&mut bed, second).await;
    let answer = bed.ask(first).await;
    assert!(bed.workers.contains(&picked(&answer)), "{answer:?}");
    assert_eq!(lease_of(&answer).tokens, 150);
    release(&bed, &answer).await;
    reports.stop().await;
}
