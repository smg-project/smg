//! Only after a definitive answer (the worker's own 500, [`OWN_ANSWER`]) does the program
//! pass a rule on each retry. It excludes the answering engine by base URL, including
//! untried ranks. Connect failures and timeouts alone exclude nobody.
//!
//! For pairs, only the first failure in send order determines the attempt's status and
//! can exclude its worker. The rule spares the partner. A side's status can reflect its
//! partner's work, so the gateway's HTTP `settle_attempt` may exclude the partner instead
//! if no available pair remains without the answering engine but one remains without the partner.
//!
//! With no available alternative its ledger admits, the gateway's `AttemptLedger::settle`
//! marks the definitive answer final before another selection. Within its attempt limit,
//! the example asks again. A shed under `admits` preserves that answer. Other sheds
//! return [`NO_WORKER`].

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use smg_grand_central::{
    document::{DecodePick, PolicySettings},
    engine::{ShedReason, Unplaced},
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    test_support::no_health_check,
    worker::{WorkerStatus, WorkerType},
};

use crate::{
    demand::{singles, GRPC, HTTP},
    pair::{decode, fleet, in_turn, picked, prefill, PLAIN},
    program::{Answer, ATTEMPTS, NOT_REACHED, NO_WORKER, OWN_ANSWER, UNANSWERED},
    under, under_pairs, url, worker, workers, MODEL,
};

fn times(answer: &Answer, engine: &str) -> usize {
    let sent = answer.sent.iter();
    sent.filter(|sent| sent.starts_with(engine)).count()
}

fn answering(own: String, idle: String) -> impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static {
    move |worker: &dyn Worker| match worker.url() {
        address if address == own => OWN_ANSWER,
        address if address == idle => 502,
        _ => 200,
    }
}

/// Once both workers have been tried, the rule still forces a new pick within the same
/// placement call if the engine picks the worker that gave the definitive answer.
#[test]
fn a_worker_that_answered_a_request_itself_takes_no_retry_of_it() {
    let fleet = workers(2);
    let sends = answering(url(0), url(1));
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, sends);
    for _ in 0..4 {
        let answer = program.serve(&PLAIN);
        let (status, sends) = (answer.status, answer.sent.len());
        assert_eq!((status, sends), (502, ATTEMPTS), "{answer:?}");
        assert_eq!(times(&answer, &url(0)), 1, "{answer:?}");
        assert_eq!(answer.unplaced, None);
    }
}

#[test]
fn a_request_no_other_worker_can_take_ends_with_the_workers_own_answer() {
    let ruled_out = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "admits",
        retry_after_secs: 1,
        side: None,
    };
    for size in [1, 2] {
        let fleet = workers(size);
        let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, |_| OWN_ANSWER);
        let mut answer = program.serve(&PLAIN);
        answer.sent.sort();
        let expected = Answer {
            sent: (0..size).map(url).collect(),
            status: OWN_ANSWER,
            unplaced: Some(ruled_out),
        };
        assert_eq!(answer, expected, "{size} workers, each sent to once");
    }
}

#[test]
fn a_send_no_worker_answered_refuses_nobody() {
    for (answered, read) in [(UNANSWERED, NOT_REACHED), (504, 504)] {
        let lone = workers(1);
        let sends = move |_: &dyn Worker| answered;
        let (program, _loads, _task) = under(PolicySettings::RoundRobin, &lone, sends);
        let expected = Answer {
            sent: vec![url(0); ATTEMPTS],
            status: read,
            unplaced: None,
        };
        let answer = program.serve(&PLAIN);
        assert_eq!(answer, expected, "a send that answered {answered}");
    }
}

/// The rule considers the whole model. If it admits only a worker excluded by health
/// or wire constraints, the shed names that filter.
#[test]
fn a_shed_for_another_cause_at_a_retry_is_answered_as_at_a_first_attempt() {
    let not_ready = workers(2);
    not_ready[1].set_status(WorkerStatus::NotReady);
    let causes = [(not_ready, "healthy"), (singles(&[GRPC, HTTP]), "wires")];
    for (fleet, emptied_by) in causes {
        let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, |_| OWN_ANSWER);
        let no_worker = Unplaced::Shed {
            reason: ShedReason::NoEndpoints,
            emptied_by,
            retry_after_secs: 1,
            side: None,
        };
        let answer = program.serve(&PLAIN);
        assert_eq!(answer.sent.len(), 1, "under {emptied_by}: {answer:?}");
        assert_eq!(answer.status, NO_WORKER, "under {emptied_by}");
        assert_eq!(answer.unplaced, Some(no_worker));
    }
}

#[test]
fn a_ranks_answer_stands_for_its_engine() {
    const ENGINE: &str = "http://engine-0:8000";
    let rank = |rank: usize| -> Arc<dyn Worker> {
        let worker = <BasicWorkerBuilder>::new(ENGINE)
            .model(ModelCard::new(MODEL))
            .dp_config(rank, 2)
            .health_config(no_health_check())
            .build();
        worker.set_status(WorkerStatus::Ready);
        Arc::new(worker)
    };
    let fleet = [rank(0), rank(1), worker(2)];
    let sends = |worker: &dyn Worker| {
        if worker.base_url() == ENGINE {
            OWN_ANSWER
        } else {
            502
        }
    };
    let (program, _loads, _task) = under(PolicySettings::RoundRobin, &fleet, sends);
    for _ in 0..6 {
        let answer = program.serve(&PLAIN);
        let (status, sends) = (answer.status, answer.sent.len());
        assert_eq!((status, sends), (502, ATTEMPTS), "{answer:?}");
        assert_eq!(times(&answer, ENGINE), 1, "{answer:?}");
    }
}

#[test]
fn a_pairs_side_that_answered_itself_is_refused_and_its_partner_is_not() {
    let fleet = fleet(2, 1);
    let sends = answering(prefill(0), prefill(1));
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &fleet, sends);
    for _ in 0..4 {
        let answer = program.serve(&PLAIN);
        let (status, sends) = (answer.status, answer.sent.len());
        assert_eq!((status, sends), (502, 2 * ATTEMPTS), "{answer:?}");
        assert_eq!(times(&answer, &prefill(0)), 1, "{answer:?}");
        assert_eq!(times(&answer, &decode(0)), ATTEMPTS, "{answer:?}");
    }
}

#[test]
fn a_pairs_decode_that_answered_itself_is_refused_and_its_prefill_is_not() {
    let fleet = fleet(1, 2);
    let sends = answering(decode(0), decode(1));
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &fleet, sends);
    for _ in 0..4 {
        let answer = program.serve(&PLAIN);
        let (status, sends) = (answer.status, answer.sent.len());
        assert_eq!((status, sends), (502, 2 * ATTEMPTS), "{answer:?}");
        assert_eq!(times(&answer, &decode(0)), 1, "{answer:?}");
        assert_eq!(times(&answer, &prefill(0)), ATTEMPTS, "{answer:?}");
    }
}

/// A decode's 500 after a failed prefill must leave the only decode available for the retry.
#[test]
fn a_decodes_answer_behind_a_failed_prefill_refuses_nobody() {
    let fleet = fleet(2, 1);
    let failed = AtomicBool::new(false);
    let sends = move |worker: &dyn Worker| {
        if *worker.worker_type() == WorkerType::Prefill {
            let fails = worker.url() == prefill(0);
            failed.store(fails, Ordering::Relaxed);
            return if fails { 502 } else { 200 };
        }
        if failed.load(Ordering::Relaxed) {
            OWN_ANSWER
        } else {
            200
        }
    };
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &fleet, sends);
    let answers: Vec<Answer> = (0..4).map(|_| program.serve(&PLAIN)).collect();
    let retried = [prefill(0), decode(0), prefill(1), decode(0)];
    let mut met = 0;
    for answer in &answers {
        assert_eq!(answer.status, 200, "{answers:?}");
        if answer.sent[0] == prefill(0) {
            assert_eq!(answer.sent, retried, "{answers:?}");
            met += 1;
        } else {
            assert_eq!(answer.sent.len(), 2, "{answers:?}");
        }
    }
    assert!(met > 0, "no request met the failing prefill: {answers:?}");
}

/// After a definitive answer, sequential retries pass the rule to both calls, as in `RequestAgain`.
#[test]
fn a_pair_in_turn_refuses_the_decode_that_answered_itself() {
    let fleet = fleet(1, 2);
    let sends = answering(decode(0), decode(1));
    let turns = PolicySettings::RoundRobin;
    let document = picked(DecodePick::AfterPrefill, turns.clone(), turns);
    let (program, _loads, _task) = in_turn(&document, &fleet, sends);
    for _ in 0..4 {
        let answer = program.serve(&PLAIN);
        let (status, sends) = (answer.status, answer.sent.len());
        assert_eq!((status, sends), (502, 2 * ATTEMPTS), "{answer:?}");
        assert_eq!(times(&answer, &decode(0)), 1, "{answer:?}");
        assert_eq!(times(&answer, &prefill(0)), ATTEMPTS, "{answer:?}");
    }
}

#[test]
fn a_pair_in_turn_refuses_the_prefill_that_answered_itself() {
    let fleet = fleet(2, 1);
    let sends = answering(prefill(0), prefill(1));
    let turns = PolicySettings::RoundRobin;
    let document = picked(DecodePick::AfterPrefill, turns.clone(), turns);
    let (program, _loads, _task) = in_turn(&document, &fleet, sends);
    for _ in 0..4 {
        let answer = program.serve(&PLAIN);
        let (status, sends) = (answer.status, answer.sent.len());
        assert_eq!((status, sends), (502, ATTEMPTS), "{answer:?}");
        assert_eq!(times(&answer, &prefill(0)), 1, "{answer:?}");
        assert_eq!(times(&answer, &decode(0)), 0, "{answer:?}");
    }
}
