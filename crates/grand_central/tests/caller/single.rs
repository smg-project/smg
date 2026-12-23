use std::{
    collections::{BTreeMap, HashMap},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Barrier, Mutex,
    },
    thread,
    time::Duration,
};

use http::{HeaderMap, HeaderValue};
use smg_grand_central::{
    document::{AppliedSpec, Assignment, PolicySettings, ScoreSpec},
    engine::{
        Candidate, Decision, RequestFacts, Scorer, ShedReason, Target, TieBand, Unplaced, WorkerId,
    },
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Membership, Outcome, ReleaseReason, Side},
};
use smg_worker::{
    identity::basic::Worker,
    load::state::one_rank_load,
    worker::{WorkerLoadResponse, WorkerStatus},
};
use tokio::{task::JoinHandle, time::sleep};

use crate::{
    program::{
        settings, Answer, Asked, InFlight, Program, Stated, ATTEMPTS, OWN_ANSWER, UNANSWERED,
    },
    served, started, under, url, worker, workers, MODEL,
};

const PLAIN: Asked<'static> = Asked {
    model: MODEL,
    headers: None,
    items: &[],
    tokens: None,
};

fn placed(program: &Program) -> InFlight {
    let placed = program.place(&PLAIN, Stated::default());
    placed.expect("a placement")
}

fn sends<'a>(answers: impl IntoIterator<Item = &'a Answer>) -> BTreeMap<&'a str, u32> {
    let mut times = BTreeMap::new();
    for address in answers.into_iter().flat_map(|answer| &answer.sent) {
        *times.entry(address.as_str()).or_insert(0) += 1;
    }
    times
}

#[test]
fn plain_requests_take_each_worker_in_turn() {
    let fleet = workers(3);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, served);
    let answers: Vec<Answer> = (0..9).map(|_| program.serve(&PLAIN)).collect();
    for answer in &answers {
        assert_eq!((answer.status, answer.sent.len()), (200, 1));
    }
    let times = sends(&answers);
    assert_eq!(times.into_values().collect::<Vec<_>>(), [3, 3, 3]);
}

#[test]
fn a_single_request_of_a_program_in_turn_is_sent_once() {
    let fleet = workers(3);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, served);
    let program = program.in_turn();
    let answers: Vec<Answer> = (0..9).map(|_| program.serve(&PLAIN)).collect();
    for answer in &answers {
        assert_eq!((answer.status, answer.sent.len()), (200, 1), "{answer:?}");
    }
    let times = sends(&answers);
    assert_eq!(times.into_values().collect::<Vec<_>>(), [3, 3, 3]);
}

#[test]
fn callers_that_ask_at_once_take_each_idle_worker_once() {
    const CALLERS: usize = 4;
    const ROUNDS: usize = 64;
    let fleet = workers(CALLERS * ROUNDS);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, served);
    let round = Barrier::new(CALLERS);
    let answers: Vec<Answer> = thread::scope(|scope| {
        let caller = || {
            let serve = |_| {
                round.wait();
                program.serve(&PLAIN)
            };
            (0..ROUNDS).map(serve).collect::<Vec<_>>()
        };
        let callers: Vec<_> = (0..CALLERS).map(|_| scope.spawn(caller)).collect();
        let joined = callers.into_iter().map(|caller| caller.join());
        joined
            .flat_map(|answers| answers.expect("a caller ends"))
            .collect()
    });
    let times = sends(&answers);
    let piled = times.values().filter(|&&times| times != 1).count();
    assert_eq!(
        (times.len(), piled),
        (fleet.len(), 0),
        "workers that took a request, and those that took more than one"
    );
}

#[test]
fn a_retry_names_the_worker_it_tried_and_goes_to_another() {
    let fleet = workers(2);
    let failing = url(0);
    let sends = move |worker: &dyn Worker| if worker.url() == failing { 502 } else { 200 };
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, sends);
    let answers: Vec<Answer> = (0..4).map(|_| program.serve(&PLAIN)).collect();
    assert!(answers.iter().all(|answer| answer.status == 200));
    let sent: Vec<&[String]> = answers.iter().map(|answer| &answer.sent[..]).collect();
    let (served, retried) = ([url(1)], [url(0), url(1)]);
    assert_eq!(sent, [&served[..], &retried[..], &served[..], &retried[..]]);

    let lone = workers(1);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &lone, |_| 502);
    let answer = program.serve(&PLAIN);
    assert_eq!(
        answer,
        Answer {
            sent: vec![url(0); ATTEMPTS],
            status: 502,
            unplaced: None,
        },
        "nothing else is left: the one worker takes the retries"
    );

    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &workers(2), |_| 404);
    let answer = program.serve(&PLAIN);
    assert_eq!((answer.status, answer.sent.len()), (404, 1));
}

/// Match `is_retryable_status` in `crates/external_router/src/retry.rs`. For a worker's own
/// 500, the exclusion rule in `caller/rule.rs` limits retries to other engines.
#[test]
fn a_send_is_asked_again_for_the_statuses_a_gateway_asks_again_for() {
    let again = [408, 429, 502, 503, 504].map(|status| (status, ATTEMPTS));
    let own = [(OWN_ANSWER, 2)];
    let once = [400, 404, 501, 505].map(|status| (status, 1));
    for (status, sends) in again.into_iter().chain(own).chain(once) {
        let fleet = workers(2);
        let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, move |_| status);
        let answer = program.serve(&PLAIN);
        assert_eq!(
            (answer.status, answer.sent.len()),
            (status, sends),
            "a send answered {status}"
        );
    }
}

/// An empty eligible list must match the classic router's 503 and one-second retry hint.
#[test]
fn a_worker_that_cannot_be_sent_to_takes_no_request() {
    let fleet = workers(4);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, served);
    fleet[1].set_status(WorkerStatus::NotReady);
    for _ in 0..64 {
        if !fleet[2].circuit_breaker_can_execute() {
            break;
        }
        fleet[2].record_circuit_breaker_outcome(false);
    }
    assert!(
        !fleet[2].circuit_breaker_can_execute(),
        "the breaker opened"
    );
    let answers: Vec<Answer> = (0..8).map(|_| program.serve(&PLAIN)).collect();
    let times = sends(&answers);
    let (first, last) = (url(0), url(3));
    let expected = BTreeMap::from([(first.as_str(), 4), (last.as_str(), 4)]);
    assert_eq!(times, expected, "the two workers that can be sent to");

    fleet[0].set_status(WorkerStatus::NotReady);
    fleet[3].set_status(WorkerStatus::NotReady);
    let answer = program.serve(&PLAIN);
    let no_worker = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(
        answer,
        Answer {
            sent: Vec::new(),
            status: 503,
            unplaced: Some(no_worker),
        }
    );
}

#[test]
fn the_requests_of_one_key_stay_on_its_worker() {
    const KEY: &str = "session-7";
    let fleet = workers(3);
    let manual = PolicySettings::Manual {
        eviction_interval_secs: 60,
        max_idle_secs: 14_400,
        assignment_mode: Assignment::MinLoad,
    };
    let counted = Arc::new(Mutex::new(Vec::new()));
    let counts = Arc::clone(&counted);
    let sends = move |worker: &dyn Worker| {
        let running = worker.routing_key_inflight(KEY);
        counts.lock().expect("no case panicked").push(running);
        200
    };
    let (program, _loads, _task) = under(manual, &fleet, sends);
    let keyed = |key: &str| {
        let mut headers = HeaderMap::new();
        let value = HeaderValue::from_str(key).expect("a header's value");
        headers.insert("x-smg-routing-key", value);
        headers
    };
    let (session, other) = (keyed(KEY), keyed("session-8"));
    let turn = Asked {
        headers: Some(&session),
        ..PLAIN
    };

    let first = program.serve(&turn);
    assert_eq!((first.status, first.sent.len()), (200, 1));
    let owner = fleet.iter().find(|worker| worker.url() == first.sent[0]);
    let owner = owner.expect("a worker of the fleet");
    owner.increment_load();
    for _ in 0..4 {
        assert_eq!(program.serve(&turn).sent, first.sent, "the key's worker");
    }
    let stranger = program.serve(&Asked {
        headers: Some(&other),
        ..PLAIN
    });
    assert_ne!(
        stranger.sent, first.sent,
        "a new key takes a lighter worker"
    );
    owner.decrement_load();

    let counted = counted.lock().expect("no case panicked");
    assert_eq!(counted.as_slice(), [1, 1, 1, 1, 1, 0]);
    assert_eq!(owner.routing_key_inflight(KEY), 0, "every request ended");
}

pub(crate) type Heard = Arc<Mutex<Vec<String>>>;

/// Dispatch must precede the send it describes.
#[derive(Debug)]
pub(crate) struct Hears(pub(crate) Heard);

impl Hears {
    fn heard(&self, word: String) {
        self.0.lock().expect("no case panicked").push(word);
    }

    fn of(word: &str, side: Side) -> String {
        match side {
            Side::Single => word.to_owned(),
            side => format!("{word} {side:?}"),
        }
    }
}

impl Lifecycle for Hears {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        self.heard(Self::of("issued", lease.side));
    }

    fn on_dispatched(&self, _: &Lease, _: &Target, side: Side, _: u32) {
        self.heard(Self::of("dispatched", side));
    }

    fn on_completed(&self, lease: &Lease, outcome: &Outcome) {
        let completed = Self::of("completed", lease.side);
        self.heard(format!(
            "{completed} {} {:?}",
            outcome.status, outcome.class
        ));
    }

    fn on_released(&self, lease: &Lease, reason: ReleaseReason) {
        let released = Self::of("released", lease.side);
        self.heard(format!("{released} {reason:?}"));
    }

    fn on_membership(&self, change: &Membership<'_>) {
        match change {
            Membership::Added(worker) => self.heard(joined(*worker)),
            Membership::Removed(worker) => self.heard(left(*worker)),
            _ => {}
        }
    }
}

fn joined(worker: WorkerId) -> String {
    format!("joined {}", worker.0)
}

fn left(worker: WorkerId) -> String {
    format!("left {}", worker.0)
}

impl Scorer for Hears {
    fn name(&self) -> &'static str {
        "hears"
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        out.fill(1.0);
        TieBand::NORMALIZED
    }
}

/// The flag fails just the next send. The task reads the full registry on its first step,
/// so drain initial joins before checking later events. Membership and placement must use
/// the same worker ID, derived from the worker's full address.
async fn hearing() -> (Program, Heard, Arc<AtomicBool>, JoinHandle<()>) {
    let heard = Heard::default();
    let kept = Arc::clone(&heard);
    let mut stages = StageRegistry::builtin();
    let added = stages.scorer("hears", move || Box::new(Hears(Arc::clone(&kept))));
    added.expect("a free name");
    let document = settings(PolicySettings::RoundRobin).policy_document();
    let mut document = document.expect("the settings have a document");
    let profile = document.profiles.get_mut("round_robin");
    let profile = profile.expect("the preset's profile");
    profile.score.push(ScoreSpec::from("hears"));
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let spec = spec.expect("the stages hold the scorer");
    let fails = Arc::new(AtomicBool::new(false));
    let (next, went) = (Arc::clone(&fails), Arc::clone(&heard));
    let sends = move |_: &dyn Worker| {
        let mut words = went.lock().expect("no case panicked");
        words.push("went out".to_owned());
        if next.swap(false, Ordering::Relaxed) {
            502
        } else {
            200
        }
    };
    let (program, _loads, task) = started(spec, &workers(2), sends);
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(task);
    sleep(Duration::from_millis(1)).await;
    let mut fleet = [0, 1].map(|at| joined(WorkerId::from_address(&url(at))));
    fleet.sort_unstable();
    let mut told = taken(&heard);
    told.sort_unstable();
    assert_eq!(told, fleet, "each worker's join");
    (program, heard, fails, task)
}

pub(crate) fn taken(heard: &Heard) -> Vec<String> {
    std::mem::take(&mut *heard.lock().expect("no case panicked"))
}

#[tokio::test(start_paused = true)]
async fn the_engine_hears_each_requests_end() {
    let (program, heard, fails, task) = hearing().await;
    assert_eq!(program.serve(&PLAIN).status, 200);
    let served = ["issued", "dispatched", "went out", "completed 200 Ok"];
    assert_eq!(taken(&heard), served);

    fails.store(true, Ordering::Relaxed);
    let answer = program.serve(&PLAIN);
    assert_eq!((answer.status, answer.sent.len()), (200, 2));
    assert_ne!(answer.sent[0], answer.sent[1], "the retry left the worker");
    let failed = [
        "issued",
        "dispatched",
        "went out",
        "completed 502 ServerError",
    ];
    assert_eq!(taken(&heard), [failed, served].concat());

    let unsent = placed(&program);
    drop(unsent);
    assert_eq!(taken(&heard), ["issued", "released Abandoned"]);

    let mut cut = placed(&program);
    cut.sent();
    drop(cut);
    let cancelled = taken(&heard);
    assert_eq!(cancelled[..2], ["issued", "dispatched"]);
    assert!(cancelled[2].ends_with("Cancelled"), "{cancelled:?}");
    assert_eq!(cancelled.len(), 3);

    let mut streamed = placed(&program);
    streamed.sent();
    let ended = thread::spawn(move || streamed.ended(Side::Single, 200));
    ended.join().expect("the stream's thread ends");
    assert_eq!(taken(&heard), ["issued", "dispatched", "completed 200 Ok"]);

    let ends = [
        (404, "404 ClientError"),
        (408, "408 Timeout"),
        (504, "504 Timeout"),
        (UNANSWERED, "502 ConnectFailed"),
    ];
    for (answered, end) in ends {
        let mut ended = placed(&program);
        ended.sent();
        ended.ended(Side::Single, answered);
        let completed = format!("completed {end}");
        assert_eq!(taken(&heard), ["issued", "dispatched", completed.as_str()]);
    }
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_worker_that_leaves_is_forgotten_under_the_address_it_states() {
    let (program, heard, _fails, task) = hearing().await;
    let bare = url(1);
    let bare = bare.strip_prefix("http://").expect("an http address");
    assert!(program.leave(bare), "the registry finds the worker");
    sleep(Duration::from_millis(1)).await;
    assert_eq!(taken(&heard), [left(WorkerId::from_address(&url(1)))]);
    assert!(!program.leave(&url(1)), "it left already");
    sleep(Duration::from_millis(1)).await;
    assert!(taken(&heard).is_empty(), "nothing left, nothing told");
    task.abort();
}

#[tokio::test(start_paused = true)]
async fn a_worker_that_joins_later_is_told_by_the_engines_task() {
    let (program, heard, _fails, task) = hearing().await;
    assert!(program.join(worker(2)), "a free address joins");
    assert!(taken(&heard).is_empty(), "the join itself tells nothing");
    sleep(Duration::from_millis(1)).await;
    assert_eq!(taken(&heard), [joined(WorkerId::from_address(&url(2)))]);

    task.abort();
    assert!(task.await.is_err_and(|ended| ended.is_cancelled()));
    assert!(program.leave(&url(0)), "a worker that joined leaves");
    sleep(Duration::from_millis(1)).await;
    assert!(taken(&heard).is_empty(), "no task, nothing told");
}

fn reports(workers: usize, short: usize) -> HashMap<String, WorkerLoadResponse> {
    (0..workers)
        .map(|at| {
            let queued = if at == short { 0 } else { 90_000 };
            (url(at), one_rank_load(queued, 0.1, 1_000.0))
        })
        .collect()
}

#[tokio::test(start_paused = true)]
async fn a_request_goes_by_the_newest_load_report() {
    let least_load = PolicySettings::LeastLoad {
        kv_pressure_weight: 0.15,
        mean_prefill_tokens: 1024,
        default_throughput: 2000.0,
    };
    let fleet = workers(4);
    let (program, loads, task) = under(least_load, &fleet, served);
    loads.publish(&reports(4, 2));
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(task);
    sleep(Duration::from_millis(1)).await;
    for turn in 0..8 {
        assert_eq!(program.serve(&PLAIN).sent, [url(2)], "turn {turn}");
    }

    loads.publish(&reports(4, 0));
    sleep(Duration::from_millis(1)).await;
    for turn in 0..8 {
        assert_eq!(program.serve(&PLAIN).sent, [url(0)], "turn {turn}");
    }
    task.abort();
}

#[test]
fn a_request_is_placed_over_the_generation_that_stands() {
    let fleet = workers(3);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, served);
    let before = program.published(MODEL).expect("the model has workers");
    let answers: Vec<Answer> = (0..3).map(|_| program.serve(&PLAIN)).collect();
    assert_eq!(sends(&answers).len(), 3, "every worker took a request");

    let leaving = url(1);
    let mut under_way = loop {
        let attempt = placed(&program);
        if attempt.placement.worker.url() == leaving {
            break attempt;
        }
    };
    under_way.sent();
    assert!(program.leave(&leaving), "a worker that joined leaves");
    let after = program.published(MODEL).expect("the model has workers");
    assert!(!Arc::ptr_eq(&before, &after), "the next generation stands");
    let answers: Vec<Answer> = (0..6).map(|_| program.serve(&PLAIN)).collect();
    let (first, last) = (url(0), url(2));
    let expected = BTreeMap::from([(first.as_str(), 3), (last.as_str(), 3)]);
    assert_eq!(sends(&answers), expected, "the worker that left takes none");
    under_way.ended(Side::Single, 200);
    drop(under_way);
    assert_eq!(fleet[1].load(), 0, "its request ended");

    assert!(program.join(worker(3)), "a free address joins");
    let answers: Vec<Answer> = (0..9).map(|_| program.serve(&PLAIN)).collect();
    let joined = url(3);
    let expected = BTreeMap::from([
        (first.as_str(), 3),
        (last.as_str(), 3),
        (joined.as_str(), 3),
    ]);
    assert_eq!(
        sends(&answers),
        expected,
        "the worker that joined takes its turn"
    );
}

#[test]
fn example_host_lends_routing_summaries_for_every_role() {
    use smg_worker::{
        identity::builder::BasicWorkerBuilder, model_card::ModelCard,
        test_support::no_health_check, worker::WorkerType,
    };

    let typed = |kind: WorkerType, name: &str| -> Arc<dyn Worker> {
        let worker = Arc::new(
            <BasicWorkerBuilder>::new(format!("http://{name}:8000"))
                .model(ModelCard::new(MODEL))
                .worker_type(kind)
                .health_config(no_health_check())
                .build(),
        );
        worker.set_status(WorkerStatus::Ready);
        worker
    };
    let fleet = [
        typed(WorkerType::Regular, "ex-reg"),
        typed(WorkerType::Prefill, "ex-pre"),
        typed(WorkerType::Decode, "ex-dec"),
        typed(WorkerType::Encode, "ex-enc"),
    ];
    let counts = || -> Vec<usize> {
        fleet
            .iter()
            .map(|w| {
                w.runtime_state()
                    .expect("basic worker runtime")
                    .live_routing_summary_count()
            })
            .collect()
    };
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, served);
    assert_eq!(
        counts(),
        vec![2, 2, 2, 2],
        "model and fleet generations attach role summaries in Lists::of before first cut"
    );
    assert_eq!(program.serve(&PLAIN).status, 200);
    assert_eq!(
        counts(),
        vec![2, 2, 2, 2],
        "Lists::cut reuses Lists::of summaries without reattaching"
    );
    let lists = program.published(MODEL).expect("the model has workers");
    let encode = lists.encode();
    let attached = [
        lists.lent().summary(),
        encode.pair.prefill.summary(),
        encode.pair.decode.summary(),
        encode.encoders.summary(),
    ];
    assert!(
        attached
            .iter()
            .all(|summary| summary.is_some_and(|s| s.len() == 1)),
        "each role list built by Lists::cut must carry its routing summary"
    );
}
