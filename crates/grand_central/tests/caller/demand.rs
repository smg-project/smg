//! The first attempt demands no wire. The retained request was built for its first worker's
//! runtime and transport, encoded together in one ID. Before any stage, retries narrow the
//! current generation to that ID. As in the gateway's `select_pass` without a strict target,
//! tried workers step aside only while an eligible untried worker remains on that wire.
//! An empty wire leaves no endpoint.

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc, OnceLock, Weak,
};

use smg_grand_central::{
    document::{DecodePick, LoadMetricSetting, PolicySettings},
    engine::{ShedReason, Unplaced},
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    test_support::no_health_check,
    worker::{ConnectionMode, RuntimeType, WorkerStatus, WorkerType},
};

use crate::{
    pair::{decode, in_turn, picked, prefill, PLAIN},
    program::{Answer, Program, ATTEMPTS, NO_WORKER},
    under, under_pairs, url, MODEL,
};

pub(crate) type Wire = (RuntimeType, ConnectionMode);

pub(crate) const GRPC: Wire = (RuntimeType::Unspecified, ConnectionMode::Grpc);

/// Even the first runtime and transport together need a nonzero ID. Zero means no wire.
pub(crate) const HTTP: Wire = (RuntimeType::Unspecified, ConnectionMode::Http);

const OTHER: Wire = (RuntimeType::Generic, ConnectionMode::Grpc);

/// Overlapping runtime and transport bits could make this wire indistinguishable from [`OTHER`].
const OTHER_HTTP: Wire = (RuntimeType::Generic, ConnectionMode::Http);

fn dialed(address: &str, kind: WorkerType, wire: Wire) -> Arc<dyn Worker> {
    let (runtime, transport) = wire;
    let worker = <BasicWorkerBuilder>::new(address)
        .model(ModelCard::new(MODEL))
        .worker_type(kind)
        .runtime_type(runtime)
        .connection_mode(transport)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

pub(crate) fn singles(wires: &[Wire]) -> Vec<Arc<dyn Worker>> {
    let at_place = wires.iter().enumerate();
    let single = |(at, wire): (usize, &Wire)| dialed(&url(at), WorkerType::Regular, *wire);
    at_place.map(single).collect()
}

fn failing_at(failing: String) -> impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static {
    move |worker: &dyn Worker| if worker.url() == failing { 502 } else { 200 }
}

/// A retry must skip the next worker in rotation if either part of its wire differs.
#[test]
fn a_retry_stays_on_the_wire_of_its_first_worker() {
    for (wire, another) in [
        (GRPC, HTTP),
        (GRPC, OTHER),
        (HTTP, GRPC),
        (OTHER, OTHER_HTTP),
    ] {
        let fleet = singles(&[wire, another, wire]);
        let sends = failing_at(url(0));
        let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, sends);
        let answers: Vec<Answer> = (0..6).map(|_| program.serve(&PLAIN)).collect();
        assert!(answers.iter().all(|answer| answer.status == 200));
        let retried = [url(0), url(2)];
        let mut met = 0;
        for answer in &answers {
            if answer.sent[0] == url(0) {
                assert_eq!(answer.sent, retried, "beside {another:?}: {answers:?}");
                met += 1;
            } else {
                assert_eq!(answer.sent.len(), 1, "beside {another:?}: {answers:?}");
            }
        }
        assert!(met > 0, "no request met the failing worker: {answers:?}");
        let firsts = |address: String| answers.iter().any(|answer| answer.sent[0] == address);
        assert!(firsts(url(1)) && firsts(url(2)), "{answers:?}");
    }
}

#[test]
fn a_wire_with_one_worker_keeps_it_for_the_retry() {
    let fleet = singles(&[GRPC, HTTP, OTHER]);
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, |_| 502);
    for _ in 0..3 {
        let answer = program.serve(&PLAIN);
        let expected = Answer {
            sent: vec![answer.sent[0].clone(); ATTEMPTS],
            status: 502,
            unplaced: None,
        };
        assert_eq!(answer, expected);
    }
}

#[test]
fn a_wire_with_no_worker_left_leaves_the_retry_no_endpoint() {
    let fleet = singles(&[GRPC, HTTP, OTHER]);
    let started: Arc<OnceLock<Program>> = Arc::new(OnceLock::new());
    let leaves: Weak<OnceLock<Program>> = Arc::downgrade(&started);
    let sends = move |worker: &dyn Worker| {
        let started = leaves.upgrade().expect("the case holds the program");
        let program = started.get().expect("the program is started");
        assert!(program.leave(worker.url()), "a worker that joined leaves");
        502
    };
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, sends);
    assert!(started.set(program).is_ok(), "the program is set once");
    let program = started.get().expect("the program is started");
    let answer = program.serve(&PLAIN);
    let no_endpoint = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "wires",
        retry_after_secs: 1,
        side: None,
    };
    assert_eq!(answer.sent.len(), 1, "{answer:?}");
    assert_eq!(answer.status, NO_WORKER);
    assert_eq!(answer.unplaced, Some(no_endpoint));
}

/// The first prefill pins both sides of the retry, even if its decode used HTTP instead of gRPC.
#[test]
fn a_pairs_retry_holds_both_sides_to_its_wire() {
    let fleet = [
        dialed(&prefill(0), WorkerType::Prefill, GRPC),
        dialed(&prefill(1), WorkerType::Prefill, GRPC),
        dialed(&decode(0), WorkerType::Decode, HTTP),
        dialed(&decode(1), WorkerType::Decode, GRPC),
    ];
    let sends = failing_at(prefill(0));
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &fleet, sends);
    let answers: Vec<Answer> = (0..4).map(|_| program.serve(&PLAIN)).collect();
    assert!(answers.iter().all(|answer| answer.status == 200));
    let mut met = 0;
    for answer in &answers {
        if answer.sent[0] == prefill(0) {
            assert_eq!(answer.sent[2..], [prefill(1), decode(1)], "{answers:?}");
            met += 1;
        } else {
            assert_eq!(answer.sent.len(), 2, "{answers:?}");
        }
    }
    assert!(met > 0, "no request met the failing prefill: {answers:?}");
    let beside_http = |answer: &Answer| answer.sent[..2] == [prefill(0), decode(0)];
    assert!(answers.iter().any(beside_http), "{answers:?}");
}

/// As in the gateway's `RequestAgain`, the second ask must stay pinned despite a lighter,
/// untried decode on another wire.
#[test]
fn a_pairs_retry_in_turn_holds_its_second_ask_to_its_wire() {
    let fleet = [
        dialed(&prefill(0), WorkerType::Prefill, GRPC),
        dialed(&decode(0), WorkerType::Decode, GRPC),
        dialed(&decode(1), WorkerType::Decode, HTTP),
    ];
    fleet[2].increment_load();
    let on_wire = Arc::clone(&fleet[1]);
    let prefills = AtomicUsize::new(0);
    let sends = move |worker: &dyn Worker| {
        if *worker.worker_type() != WorkerType::Prefill {
            return 200;
        }
        if prefills.fetch_add(1, Ordering::Relaxed) == 0 {
            return 502;
        }
        (0..3).for_each(|_| on_wire.increment_load());
        200
    };
    let fewest = PolicySettings::PowerOfTwo {
        load_metric: LoadMetricSetting::LeastRequests,
    };
    let document = picked(DecodePick::AfterPrefill, PolicySettings::RoundRobin, fewest);
    let (program, _loads, _task) = in_turn(&document, &fleet, sends);
    let answer = program.serve(&PLAIN);
    let expected = Answer {
        sent: vec![prefill(0), prefill(0), decode(0)],
        status: 200,
        unplaced: None,
    };
    assert_eq!(answer, expected);
}
