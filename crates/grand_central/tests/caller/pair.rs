//! One placement names both workers from the same generation. Sending both sides at once
//! books both at placement regardless of `DecodePick`.
//!
//! In turn, a prefill status of 400 or higher suppresses the decode send and releases
//! any booked decode when the placement drops. After success, only a decode still marked
//! chosen gets a second ask. A decode booked with its prefill stays selected, as does
//! the decode picked by the gateway's classic policies.
//!
//! Retries mark both selected workers tried, even an unsent decode. Each side skips its
//! tried workers independently while it has an eligible untried alternative. A prefill
//! failure sets the attempt's status regardless of the decode's reply (see `caller/rule.rs`).

use std::{
    collections::BTreeMap,
    future::Future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use http::{HeaderMap, HeaderValue};
use smg_grand_central::{
    document::{
        AppliedSpec, Assignment, DecodePick, LoadMetricSetting, ModeSettings, PolicySettings,
        PolicySpec, RoutingSettings, ScoreSpec,
    },
    engine::{PairSide, ShedReason, Unplaced},
    stages::StageRegistry,
};
use smg_worker::{
    identity::basic::Worker,
    load::state::TestFeed,
    test_support::worker_with_model_aliases,
    worker::{WorkerStatus, WorkerType},
};
use tokio::time::sleep;

use crate::{
    program::{pair_settings, settings, Answer, Asked, Plan, Program, ATTEMPTS},
    served,
    single::{taken, Heard, Hears},
    started_as, under_pairs, MODEL,
};

pub(crate) const PLAIN: Asked<'static> = Asked {
    model: MODEL,
    headers: None,
    items: &[],
    tokens: None,
};

pub(crate) fn prefill(at: usize) -> String {
    format!("http://prefill-{at}:8000")
}

pub(crate) fn decode(at: usize) -> String {
    format!("http://decode-{at}:8000")
}

pub(crate) fn typed(address: &str, kind: WorkerType) -> Arc<dyn Worker> {
    let worker = worker_with_model_aliases(address, MODEL, &[], kind);
    worker.set_status(WorkerStatus::Ready);
    worker
}

pub(crate) fn fleet(prefills: usize, decodes: usize) -> Vec<Arc<dyn Worker>> {
    let prefills = (0..prefills).map(|at| typed(&prefill(at), WorkerType::Prefill));
    let decodes = (0..decodes).map(|at| typed(&decode(at), WorkerType::Decode));
    prefills.chain(decodes).collect()
}

pub(crate) fn sends<'a>(answers: impl IntoIterator<Item = &'a Answer>) -> BTreeMap<&'a str, u32> {
    let mut times = BTreeMap::new();
    for address in answers.into_iter().flat_map(|answer| &answer.sent) {
        *times.entry(address.as_str()).or_insert(0) += 1;
    }
    times
}

#[test]
fn a_pair_names_a_prefill_and_a_decode_and_each_side_takes_its_turn() {
    let fleet = fleet(2, 3);
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &fleet, served);
    let answers: Vec<Answer> = (0..6).map(|_| program.serve(&PLAIN)).collect();
    for answer in &answers {
        assert_eq!((answer.status, answer.sent.len()), (200, 2), "{answer:?}");
        assert!(answer.sent[0].contains("prefill"), "{answer:?}");
        assert!(answer.sent[1].contains("decode"), "{answer:?}");
    }
    let times = sends(&answers);
    let (first, second) = (prefill(0), prefill(1));
    let decodes = [decode(0), decode(1), decode(2)];
    let mut expected = BTreeMap::from([(first.as_str(), 3), (second.as_str(), 3)]);
    expected.extend(decodes.iter().map(|decode| (decode.as_str(), 2)));
    assert_eq!(times, expected);
}

#[test]
fn a_pairs_retry_names_both_workers_it_tried_and_steps_aside_from_each() {
    let fleet = fleet(2, 2);
    let failing = decode(0);
    let sends = move |worker: &dyn Worker| if worker.url() == failing { 502 } else { 200 };
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &fleet, sends);
    let answers: Vec<Answer> = (0..4).map(|_| program.serve(&PLAIN)).collect();
    assert!(answers.iter().all(|answer| answer.status == 200));
    let mut retried = 0;
    for answer in &answers {
        if answer.sent[1] != decode(0) {
            assert_eq!(answer.sent.len(), 2, "{answer:?}");
            continue;
        }
        retried += 1;
        assert_eq!(answer.sent.len(), 4, "{answer:?}");
        assert_eq!(answer.sent[3], decode(1), "the other decode");
        assert_ne!(answer.sent[2], answer.sent[0], "the other prefill");
    }
    assert_eq!(retried, 2, "every other first attempt meets the decode");

    let lone = self::fleet(1, 1);
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &lone, |_| 502);
    let answer = program.serve(&PLAIN);
    let pair = [prefill(0), decode(0)];
    assert_eq!(
        answer,
        Answer {
            sent: (0..ATTEMPTS).flat_map(|_| pair.clone()).collect(),
            status: 502,
            unplaced: None,
        },
        "nothing else is left: the one pair takes the retries"
    );

    // A 502 marks the prefill tried without excluding it under the rule in `caller/rule.rs`.
    let failing = prefill(0);
    let sends = move |worker: &dyn Worker| if worker.url() == failing { 502 } else { 200 };
    let (program, _loads, _task) =
        under_pairs(PolicySettings::RoundRobin, &self::fleet(2, 1), sends);
    let answers: Vec<Answer> = (0..2).map(|_| program.serve(&PLAIN)).collect();
    assert!(answers.iter().all(|answer| answer.status == 200));
    let asked_again: Vec<&Answer> = answers
        .iter()
        .filter(|answer| answer.sent.len() == 4)
        .collect();
    let [answer] = asked_again[..] else {
        panic!("one of the two requests meets the failing prefill: {answers:?}");
    };
    let sent = [prefill(0), decode(0), prefill(1), decode(0)];
    assert_eq!(
        answer.sent, sent,
        "the one decode stays, the prefill steps aside"
    );
}

/// Both refusals name the decode side. Only a list emptied by filtering names the filter.
#[test]
fn a_side_that_cannot_be_sent_to_takes_no_request() {
    let fleet = fleet(2, 3);
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &fleet, served);
    let (broken, down) = (&fleet[1], &fleet[3]);
    down.set_status(WorkerStatus::NotReady);
    for _ in 0..64 {
        if !broken.circuit_breaker_can_execute() {
            break;
        }
        broken.record_circuit_breaker_outcome(false);
    }
    assert!(!broken.circuit_breaker_can_execute(), "the breaker opened");
    let answers: Vec<Answer> = (0..8).map(|_| program.serve(&PLAIN)).collect();
    let times = sends(&answers);
    let (only, first, last) = (prefill(0), decode(0), decode(2));
    let expected = BTreeMap::from([(only.as_str(), 8), (first.as_str(), 4), (last.as_str(), 4)]);
    assert_eq!(times, expected, "the workers that can be sent to");

    fleet[2].set_status(WorkerStatus::NotReady);
    fleet[4].set_status(WorkerStatus::NotReady);
    let answer = program.serve(&PLAIN);
    let no_decode = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "healthy",
        retry_after_secs: 1,
        side: Some(PairSide::Decode),
    };
    assert_eq!(
        answer,
        Answer {
            sent: Vec::new(),
            status: 503,
            unplaced: Some(no_decode),
        }
    );

    let prefills = self::fleet(2, 0);
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &prefills, served);
    let answer = program.serve(&PLAIN);
    let no_list = Unplaced::Shed {
        reason: ShedReason::NoEndpoints,
        emptied_by: "none",
        retry_after_secs: 1,
        side: Some(PairSide::Decode),
    };
    assert_eq!(
        answer,
        Answer {
            sent: Vec::new(),
            status: 503,
            unplaced: Some(no_list),
        }
    );
}

/// When both sides go out at once, both dispatches precede either send. Each side completes
/// with its own status, even when the other side determines the attempt's answer.
#[tokio::test(start_paused = true)]
async fn the_engine_hears_both_sides_of_a_pair() {
    for when in [DecodePick::WithPrefill, DecodePick::AfterPrefill] {
        let heard = Heard::default();
        let kept = Arc::clone(&heard);
        let mut stages = StageRegistry::builtin();
        let added = stages.scorer("hears", move || Box::new(Hears(Arc::clone(&kept))));
        added.expect("a free name");
        let settings = pair_settings(PolicySettings::RoundRobin);
        let document = settings.policy_document();
        let mut document = document.expect("the settings have a document");
        document.plans.pd_pair.decode = when;
        let profile = document.profiles.get_mut("decode");
        let profile = profile.expect("the decode side's profile");
        profile.score.push(ScoreSpec::from("hears"));
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let spec = spec.expect("the stages hold the scorer");
        let fails = Arc::new(AtomicBool::new(false));
        let (next, went) = (Arc::clone(&fails), Arc::clone(&heard));
        let sends = move |worker: &dyn Worker| {
            let mut words = went.lock().expect("no case panicked");
            words.push("went out".to_owned());
            let decode = *worker.worker_type() == WorkerType::Decode;
            if decode && next.swap(false, Ordering::Relaxed) {
                502
            } else {
                200
            }
        };
        let (program, _loads, task) = started_as(Plan::Pair, spec, &fleet(2, 2), sends);
        #[expect(
            clippy::disallowed_methods,
            reason = "the case holds the task's handle and ends the task"
        )]
        let task = tokio::spawn(task);
        sleep(Duration::from_millis(1)).await;
        let told = taken(&heard);
        assert_eq!(told.len(), 4, "each worker's join: {told:?}");

        assert_eq!(program.serve(&PLAIN).status, 200);
        let said = |decode: &'static str| {
            [
                "issued Prefill",
                "issued Decode",
                "dispatched Prefill",
                "dispatched Decode",
                "went out",
                "completed Prefill 200 Ok",
                "went out",
                decode,
            ]
        };
        let served = said("completed Decode 200 Ok");
        assert_eq!(taken(&heard), served, "the decode picked {when:?}");

        fails.store(true, Ordering::Relaxed);
        let answer = program.serve(&PLAIN);
        assert_eq!((answer.status, answer.sent.len()), (200, 4));
        let failed = said("completed Decode 502 ServerError");
        assert_eq!(taken(&heard), [failed, served].concat());
        task.abort();
    }
}

/// Both lists must come from the generation published after the membership change.
#[test]
fn a_pair_is_placed_over_the_generation_that_stands() {
    let fleet = fleet(1, 2);
    let (program, _loads, _task) = under_pairs(PolicySettings::RoundRobin, &fleet, served);
    let before = program.published(MODEL).expect("the model's generation");
    let answers: Vec<Answer> = (0..4).map(|_| program.serve(&PLAIN)).collect();
    let (first, second) = (decode(0), decode(1));
    let only = prefill(0);
    let expected = BTreeMap::from([
        (only.as_str(), 4),
        (first.as_str(), 2),
        (second.as_str(), 2),
    ]);
    assert_eq!(sends(&answers), expected);

    assert!(program.leave(&decode(0)), "a decode that joined leaves");
    let after = program.published(MODEL).expect("the model's generation");
    assert!(!Arc::ptr_eq(&before, &after), "the next generation");
    let answers: Vec<Answer> = (0..4).map(|_| program.serve(&PLAIN)).collect();
    let expected = BTreeMap::from([(only.as_str(), 4), (second.as_str(), 4)]);
    assert_eq!(sends(&answers), expected, "the decode that is left");

    let joined = prefill(1);
    assert!(program.join(typed(&joined, WorkerType::Prefill)));
    let answers: Vec<Answer> = (0..4).map(|_| program.serve(&PLAIN)).collect();
    let times = sends(&answers);
    assert_eq!(times.get(joined.as_str()), Some(&2), "{times:?}");
}

/// The spec sets decode timing (`plans.pd-pair.decode`). Gateway settings default to
/// booking both sides together and expose no switch for this.
pub(crate) fn picked(
    when: DecodePick,
    prefill: PolicySettings,
    decode: PolicySettings,
) -> PolicySpec {
    let settings = RoutingSettings {
        mode: ModeSettings::PrefillDecode {
            prefill_policy: None,
            decode_policy: Some(decode),
        },
        ..settings(prefill)
    };
    let document = settings.policy_document();
    let mut document = document.expect("the settings have a document");
    document.plans.pd_pair.decode = when;
    document
}

pub(crate) fn in_turn(
    document: &PolicySpec,
    fleet: &[Arc<dyn Worker>],
    sends: impl Fn(&dyn Worker) -> u16 + Send + Sync + 'static,
) -> (Program, TestFeed, impl Future<Output = ()> + Send + 'static) {
    let spec = AppliedSpec::validate(document).expect("the document validates");
    let (program, loads, task) = started_as(Plan::Pair, spec, fleet, sends);
    (program.in_turn(), loads, task)
}

/// The decode guard counts from placement. If the second ask changes the decode, its
/// count under the routing key must move too.
#[test]
fn a_decode_asked_again_is_picked_as_the_decodes_stand_behind_the_prefills_answer() {
    const KEY: &str = "session-7";
    let fewest = PolicySettings::PowerOfTwo {
        load_metric: LoadMetricSetting::LeastRequests,
    };
    // At the decode send, each tuple counts all in-flight requests and those under this key.
    let turns = [
        (DecodePick::AfterPrefill, 1, [(3, 0), (2, 1)]),
        (DecodePick::WithPrefill, 0, [(4, 1), (1, 0)]),
    ];
    for (when, sent_to, at_decode) in turns {
        let fleet = fleet(1, 2);
        let (idle, busy) = (Arc::clone(&fleet[1]), Arc::clone(&fleet[2]));
        busy.increment_load();
        // Sample the prefill send before adding load to the first decode.
        let counted = Arc::new(Mutex::new(Vec::new()));
        let counts = Arc::clone(&counted);
        let sends = move |worker: &dyn Worker| {
            let running = [&idle, &busy].map(|decode| {
                let under_key = decode.routing_key_inflight(KEY);
                (decode.load(), under_key)
            });
            counts.lock().expect("no case panicked").push(running);
            if *worker.worker_type() == WorkerType::Prefill {
                (0..3).for_each(|_| idle.increment_load());
            }
            200
        };
        // Expose the header to the prefill policy so the placement carries the key to the guards.
        let hashed = PolicySettings::ConsistentHashing;
        let mut document = picked(when, hashed, fewest.clone());
        document.view.headers.push("x-smg-routing-key".to_owned());
        let (program, _loads, _task) = in_turn(&document, &fleet, sends);
        let mut headers = HeaderMap::new();
        headers.insert("x-smg-routing-key", HeaderValue::from_static(KEY));
        let asked = Asked {
            headers: Some(&headers),
            ..PLAIN
        };
        let answer = program.serve(&asked);
        assert_eq!(
            answer,
            Answer {
                sent: vec![prefill(0), decode(sent_to)],
                status: 200,
                unplaced: None,
            },
            "the decode picked {when:?}"
        );
        let counted = counted.lock().expect("no case panicked");
        assert_eq!(
            counted.as_slice(),
            [[(1, 1), (1, 0)], at_decode],
            "at the prefill's send and at the decode's, picked {when:?}"
        );
    }
}

/// The first decode guard spans the second ask. With the same key, `counted_on_decode`
/// discounts this request so one other request doesn't make the count reach two.
#[test]
fn a_decode_asked_again_is_read_without_the_request_its_guard_counts_there() {
    const KEY: &str = "session-7";
    let manual = PolicySettings::Manual {
        eviction_interval_secs: 60,
        max_idle_secs: 14_400,
        assignment_mode: Assignment::MinLoad,
    };
    let document = pair_settings(manual).policy_document();
    let mut document = document.expect("the settings have a document");
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    for rule in document.sessions.values_mut() {
        rule.inflight_cap = 2;
    }
    let fleet = fleet(1, 2);
    let (first, other) = (Arc::clone(&fleet[1]), &fleet[2]);
    other.increment_load();
    let sends = move |worker: &dyn Worker| {
        if *worker.worker_type() == WorkerType::Prefill {
            first.increment_load();
            first.increment_routing_key_load(KEY);
        }
        200
    };
    let (program, _loads, _task) = in_turn(&document, &fleet, sends);
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-routing-key", HeaderValue::from_static(KEY));
    let asked = Asked {
        headers: Some(&headers),
        ..PLAIN
    };
    let answer = program.serve(&asked);
    assert_eq!(
        answer,
        Answer {
            sent: vec![prefill(0), decode(0)],
            status: 200,
            unplaced: None,
        },
        "the request stays on its first decode"
    );
}

#[test]
fn a_pair_in_turn_under_a_document_that_books_both_sides_takes_its_turns() {
    let fleet = fleet(2, 3);
    let turns = PolicySettings::RoundRobin;
    let document = picked(DecodePick::WithPrefill, turns.clone(), turns);
    let (program, _loads, _task) = in_turn(&document, &fleet, served);
    let answers: Vec<Answer> = (0..6).map(|_| program.serve(&PLAIN)).collect();
    for answer in &answers {
        assert_eq!((answer.status, answer.sent.len()), (200, 2), "{answer:?}");
        assert!(answer.sent[0].contains("prefill"), "{answer:?}");
        assert!(answer.sent[1].contains("decode"), "{answer:?}");
    }
    let (first, second) = (prefill(0), prefill(1));
    let decodes = [decode(0), decode(1), decode(2)];
    let mut expected = BTreeMap::from([(first.as_str(), 3), (second.as_str(), 3)]);
    expected.extend(decodes.iter().map(|decode| (decode.as_str(), 2)));
    assert_eq!(sends(&answers), expected);
}

/// In turn, prefill completion releases its guard before the decode send under either
/// decode setting. Sending both at once keeps the guard through both sends.
#[test]
fn a_prefill_that_answered_in_turn_holds_the_request_no_more() {
    let turns = PolicySettings::RoundRobin;
    let served = [
        (true, DecodePick::AfterPrefill, [1, 0]),
        (true, DecodePick::WithPrefill, [1, 0]),
        (false, DecodePick::WithPrefill, [1, 1]),
    ];
    for (by_turn, when, expected) in served {
        let fleet = fleet(1, 1);
        let one = Arc::clone(&fleet[0]);
        let counted = Arc::new(Mutex::new(Vec::new()));
        let counts = Arc::clone(&counted);
        let sends = move |_: &dyn Worker| {
            counts.lock().expect("no case panicked").push(one.load());
            200
        };
        let document = picked(when, turns.clone(), turns.clone());
        let spec = AppliedSpec::validate(&document).expect("the document validates");
        let (program, _loads, _task) = started_as(Plan::Pair, spec, &fleet, sends);
        let program = if by_turn { program.in_turn() } else { program };
        assert_eq!(program.serve(&PLAIN).sent, [prefill(0), decode(0)]);
        let counted = counted.lock().expect("no case panicked");
        assert_eq!(
            counted.as_slice(),
            expected,
            "in turn: {by_turn}, the decode picked {when:?}"
        );
    }
}

/// Even an unsent decode counts the request during prefill. Its guard ends with the attempt.
#[test]
fn a_prefill_that_fails_in_turn_sends_no_decode() {
    let fleet = fleet(2, 1);
    let (failing, one) = (prefill(0), Arc::clone(&fleet[2]));
    let counted = Arc::new(Mutex::new(Vec::new()));
    let counts = Arc::clone(&counted);
    let sends = move |worker: &dyn Worker| {
        counts.lock().expect("no case panicked").push(one.load());
        if worker.url() == failing {
            429
        } else {
            200
        }
    };
    let turns = PolicySettings::RoundRobin;
    let document = picked(DecodePick::AfterPrefill, turns.clone(), turns);
    let (program, _loads, _task) = in_turn(&document, &fleet, sends);
    let answers: Vec<Answer> = (0..2).map(|_| program.serve(&PLAIN)).collect();
    assert!(answers.iter().all(|answer| answer.status == 200));
    let asked_again: Vec<&Answer> = answers
        .iter()
        .filter(|answer| answer.sent.len() == 3)
        .collect();
    let [answer] = asked_again[..] else {
        panic!("one of the two requests meets the failing prefill: {answers:?}");
    };
    assert_eq!(answer.sent, [prefill(0), prefill(1), decode(0)]);
    let counted = counted.lock().expect("no case panicked");
    assert_eq!(counted.as_slice(), [1; 5]);
    assert_eq!(fleet[2].load(), 0, "every guard ended with its attempt");
}

/// The second ask needs the retry's tried list too, or it would pick the lighter decode again.
#[test]
fn a_retry_in_turn_names_the_decode_it_did_not_try_at_its_second_ask() {
    let fewest = PolicySettings::PowerOfTwo {
        load_metric: LoadMetricSetting::LeastRequests,
    };
    let document = picked(DecodePick::AfterPrefill, PolicySettings::RoundRobin, fewest);
    let fleet = fleet(1, 2);
    fleet[2].increment_load();
    let failing = decode(0);
    let sends = move |worker: &dyn Worker| if worker.url() == failing { 502 } else { 200 };
    let (program, _loads, _task) = in_turn(&document, &fleet, sends);
    let answer = program.serve(&PLAIN);
    assert_eq!(
        answer,
        Answer {
            sent: vec![prefill(0), decode(0), prefill(0), decode(1)],
            status: 200,
            unplaced: None,
        }
    );
}

/// Creating the guard sends no event. A successful second ask issues the decode before
/// prefill completion. The route reports decode dispatch after that completion.
#[tokio::test(start_paused = true)]
async fn the_engine_hears_a_decode_asked_again_at_its_ask_its_send_and_its_end() {
    for when in [DecodePick::AfterPrefill, DecodePick::WithPrefill] {
        let heard = Heard::default();
        let kept = Arc::clone(&heard);
        let mut stages = StageRegistry::builtin();
        let added = stages.scorer("hears", move || Box::new(Hears(Arc::clone(&kept))));
        added.expect("a free name");
        let turns = PolicySettings::RoundRobin;
        let mut document = picked(when, turns.clone(), turns);
        let profile = document.profiles.get_mut("decode");
        let profile = profile.expect("the decode side's profile");
        profile.score.push(ScoreSpec::from("hears"));
        let spec = AppliedSpec::validate_in(&document, &stages, &[]);
        let spec = spec.expect("the stages hold the scorer");
        let fleet = fleet(1, 1);
        let fails = Arc::new(AtomicBool::new(false));
        let stalls = Arc::new(AtomicBool::new(false));
        let (next, went) = (Arc::clone(&fails), Arc::clone(&heard));
        let (stalled, one) = (Arc::clone(&stalls), Arc::clone(&fleet[1]));
        let sends = move |worker: &dyn Worker| {
            let mut words = went.lock().expect("no case panicked");
            words.push("went out".to_owned());
            let prefill = *worker.worker_type() == WorkerType::Prefill;
            if prefill && stalled.swap(false, Ordering::Relaxed) {
                one.set_status(WorkerStatus::NotReady);
            }
            // A 502 lets the lone prefill retry. Its own 500 would end the request.
            if prefill && next.swap(false, Ordering::Relaxed) {
                502
            } else {
                200
            }
        };
        let (program, _loads, task) = started_as(Plan::Pair, spec, &fleet, sends);
        let program = program.in_turn();
        #[expect(
            clippy::disallowed_methods,
            reason = "the case holds the task's handle and ends the task"
        )]
        let task = tokio::spawn(task);
        sleep(Duration::from_millis(1)).await;
        let told = taken(&heard);
        assert_eq!(told.len(), 2, "each worker's join: {told:?}");

        assert_eq!(program.serve(&PLAIN).status, 200);
        let served: &[&str] = match when {
            DecodePick::AfterPrefill => &[
                "issued Prefill",
                "dispatched Prefill",
                "went out",
                "issued Decode",
                "completed Prefill 200 Ok",
                "dispatched Decode",
                "went out",
                "completed Decode 200 Ok",
            ],
            _ => &[
                "issued Prefill",
                "issued Decode",
                "dispatched Prefill",
                "went out",
                "dispatched Decode",
                "completed Prefill 200 Ok",
                "went out",
                "completed Decode 200 Ok",
            ],
        };
        assert_eq!(taken(&heard), served, "picked {when:?}");

        // The lone decode is unready, so the second ask sheds without issuing a side. Picking a
        // decode that can't be sent to would issue and release one (`Unplaced::NoWorkers`).
        // On fallback, dispatch of the original decode is reported before prefill completion.
        if matches!(when, DecodePick::AfterPrefill) {
            stalls.store(true, Ordering::Relaxed);
            assert_eq!(program.serve(&PLAIN).status, 200);
            fleet[1].set_status(WorkerStatus::Ready);
            let none_taken = [
                "issued Prefill",
                "dispatched Prefill",
                "went out",
                "issued Decode",
                "dispatched Decode",
                "completed Prefill 200 Ok",
                "went out",
                "completed Decode 200 Ok",
            ];
            assert_eq!(taken(&heard), none_taken, "an ask that took none");
        }

        fails.store(true, Ordering::Relaxed);
        let answer = program.serve(&PLAIN);
        assert_eq!((answer.status, answer.sent.len()), (200, 3));
        let failed: &[&str] = match when {
            DecodePick::AfterPrefill => &[
                "issued Prefill",
                "dispatched Prefill",
                "went out",
                "completed Prefill 502 ServerError",
            ],
            _ => &[
                "issued Prefill",
                "issued Decode",
                "dispatched Prefill",
                "went out",
                "completed Prefill 502 ServerError",
                "released Decode Abandoned",
            ],
        };
        assert_eq!(taken(&heard), [failed, served].concat(), "picked {when:?}");
        task.abort();
    }
}
