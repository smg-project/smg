//! The classic constraint-decider rows: a pool of regular workers and a
//! list of requests, a retry among them naming the worker its first
//! attempt's constraint was decided on. A row holds the gateway's answer to
//! each request: the workers it may be placed on, or its refusal.
//!
//! The rows replay on the hard demands' bed ([`Bed`]). Each worker states
//! its decoding class as a number ([`Deciders`]), and a retry demands the
//! number of its first attempt's worker ([`Demands`]). The replay reads
//! the gateway's readings a row records and none of the labels beside them.

use serde::Deserialize;
use smg_grand_central::engine::{
    Constraints, DemandFacts, Demands, ShedReason, BINDING, PROFILE_OVERRIDE,
};

use super::demand_bed::{
    self, pool_refusal, wire_of, Answer, Bed, Pooled, Refusal, Replayed, State,
};

/// What these rows record, as a sheet's head names it: the workers that
/// decide a retry's constraint as its first attempt's worker did.
pub const POLICY: &str = "constraint-decider";

#[derive(Debug, Deserialize)]
struct Worker {
    transport: String,
    state: State,
    policy: String,
    whole_turn: bool,
    vocabulary: String,
}

#[derive(Debug, Deserialize)]
struct Asked {
    /// The place of the worker the first attempt's constraint was decided
    /// on; absent on a first attempt.
    decided_on: Option<usize>,
}

/// The numbers of a row's decoding classes, from 1: `0` states none. Two
/// workers share a class where the gateway says they decide a constraint
/// alike: one policy, one whole-turn reading, and one vocabulary where the
/// turn is whole.
#[derive(Default)]
struct Deciders(Vec<(String, bool, Option<String>)>);

impl Deciders {
    fn number(&mut self, worker: &Worker) -> Result<u8, String> {
        let vocabulary = worker.whole_turn.then(|| worker.vocabulary.clone());
        let class = (worker.policy.clone(), worker.whole_turn, vocabulary);
        let at = match self.0.iter().position(|known| *known == class) {
            Some(at) => at,
            None => {
                self.0.push(class);
                self.0.len() - 1
            }
        };
        u8::try_from(at + 1).map_err(|_| format!("{} decoding classes in one row", at + 1))
    }
}

/// The gateway's words for a shed. It answers the engine's decline of the
/// request's binding or profile first. Then it judges overload over the
/// pool's ready workers, whatever their decoding class: `pool_shed` is
/// shedding on, a ready worker, and every ready worker over. Short of that,
/// a saturated shed finds no worker available, and any other shed is the
/// pool's ([`pool_refusal`]).
fn refusal(pool_shed: bool, reason: ShedReason, emptied_by: &str) -> Refusal {
    if reason == ShedReason::PolicyDeclined && emptied_by == BINDING {
        Refusal::of(501, "no_policy_plan_for_model")
    } else if reason == ShedReason::PolicyDeclined && emptied_by == PROFILE_OVERRIDE {
        Refusal::of(400, "unknown_policy_profile")
    } else if pool_shed {
        Refusal::of(503, "worker_overload_protection_shed")
    } else if reason == ShedReason::Saturated {
        Refusal::of(503, "no_available_workers")
    } else {
        pool_refusal(reason, emptied_by)
    }
}

#[derive(Debug, Deserialize)]
pub struct Row {
    name: String,
    /// Whether a pool whose ready workers are all over their thresholds is shed.
    shed: bool,
    workers: Vec<Worker>,
    requests: Vec<Asked>,
    answers: Vec<Answer>,
}

impl Replayed for Row {
    fn name(&self) -> &str {
        &self.name
    }

    fn recorded(&self) -> &[Answer] {
        &self.answers
    }

    fn replay(&self) -> Result<Vec<Answer>, String> {
        let mut deciders = Deciders::default();
        let mut pooled = Vec::with_capacity(self.workers.len());
        for worker in &self.workers {
            let mut facts = DemandFacts::default();
            facts.decoding = deciders.number(worker)?;
            pooled.push(Pooled {
                wire_modes: wire_of(&worker.transport)?,
                state: worker.state,
                vision: false,
                facts,
            });
        }
        let pool_shed = self.shed
            && self.workers.iter().any(|w| w.state == State::Over)
            && self.workers.iter().all(|w| w.state != State::Free);
        let mut bed = Bed::new(self.shed, &pooled)?;
        let mut answers = Vec::with_capacity(self.requests.len());
        for asked in &self.requests {
            let mut demands = Demands::default();
            if let Some(place) = asked.decided_on {
                let decided = pooled.get(place).ok_or("a decider of no place")?;
                demands.decoding = decided.facts.decoding;
            }
            let mut constraints = Constraints::default();
            constraints.demands = demands;
            let words = |reason, emptied_by: &str| refusal(pool_shed, reason, emptied_by);
            answers.push(bed.answer(constraints, words)?);
        }
        Ok(answers)
    }
}

/// The rows of a sheet replayed: how many, and what did not replay.
pub fn replay_rows(text: &str, source: &str) -> (usize, Vec<String>) {
    demand_bed::replay_rows::<Row>(text, source, POLICY)
}

/// The recorded sheet, whole: its rows are few.
pub const INLINE: &str = r#"{
  "recorded_from": "a4935a5acd15151641b1988e234016a95fd172da",
  "policy": "constraint-decider",
  "rows": [
    {
      "name": "a-retry-stays-on-the-workers-that-decide-the-constraint-alike",
      "shed": false,
      "workers": [
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "policy": "requested", "whole_turn": false, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "constrained_decoding": "always", "constrained_decoding_start": "after_reasoning", "policy": "always", "whole_turn": false, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "structural_tag_vocabulary": "older", "policy": "always", "whole_turn": true, "vocabulary": "older"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "constrained_decoding": "always", "policy": "always", "whole_turn": false, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "constrained_decoding": "always", "constrained_decoding_start": "after_reasoning", "structural_tag_vocabulary": "older", "policy": "always", "whole_turn": false, "vocabulary": "older"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "structural_tag_vocabulary": "older", "policy": "always", "whole_turn": true, "vocabulary": "older"}
      ],
      "requests": [
        {},
        {"decided_on": 0},
        {"decided_on": 1},
        {"decided_on": 2},
        {"decided_on": 4},
        {"decided_on": 5},
        {"decided_on": 6}
      ],
      "answers": [
        {"placed": [0, 1, 2, 3, 4, 5, 6, 7]},
        {"placed": [0, 3]},
        {"placed": [1]},
        {"placed": [2, 5, 6]},
        {"placed": [4, 7]},
        {"placed": [2, 5, 6]},
        {"placed": [2, 5, 6]}
      ]
    },
    {
      "name": "the-one-worker-that-decides-alike-is-down",
      "shed": false,
      "workers": [
        {"runtime": "tokenspeed", "transport": "grpc", "state": "down", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "policy": "requested", "whole_turn": false, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "constrained_decoding": "always", "constrained_decoding_start": "after_reasoning", "policy": "always", "whole_turn": false, "vocabulary": "current"}
      ],
      "requests": [
        {"decided_on": 0},
        {"decided_on": 1}
      ],
      "answers": [
        {"refused": {"status": 503, "code": "no_available_workers", "retry_after": true, "message": "All workers for model 'm' are unavailable (unhealthy or circuit breaker open)"}},
        {"placed": [1]}
      ]
    },
    {
      "name": "the-workers-that-decide-alike-are-over-their-thresholds",
      "shed": false,
      "workers": [
        {"runtime": "tokenspeed", "transport": "grpc", "state": "over", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "over", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "policy": "requested", "whole_turn": false, "vocabulary": "current"}
      ],
      "requests": [
        {"decided_on": 0},
        {"decided_on": 2}
      ],
      "answers": [
        {"placed": [0, 1]},
        {"placed": [2]}
      ]
    },
    {
      "name": "the-workers-that-decide-alike-are-over-and-shedding-is-on",
      "shed": true,
      "workers": [
        {"runtime": "tokenspeed", "transport": "grpc", "state": "over", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "over", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "free", "policy": "requested", "whole_turn": false, "vocabulary": "current"}
      ],
      "requests": [
        {"decided_on": 0},
        {"decided_on": 2}
      ],
      "answers": [
        {"refused": {"status": 503, "code": "no_available_workers", "retry_after": true, "message": "All workers for model 'm' are unavailable (unhealthy or circuit breaker open)"}},
        {"placed": [2]}
      ]
    },
    {
      "name": "a-pool-over-on-every-worker-is-shed-whoever-decides-alike",
      "shed": true,
      "workers": [
        {"runtime": "tokenspeed", "transport": "grpc", "state": "over", "constrained_decoding": "always", "constrained_decoding_start": "first_token", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"runtime": "tokenspeed", "transport": "grpc", "state": "over", "policy": "requested", "whole_turn": false, "vocabulary": "current"}
      ],
      "requests": [
        {"decided_on": 0},
        {"decided_on": 1},
        {}
      ],
      "answers": [
        {"refused": {"status": 503, "code": "worker_overload_protection_shed", "retry_after": true, "message": "All workers for model 'm' are overloaded"}},
        {"refused": {"status": 503, "code": "worker_overload_protection_shed", "retry_after": true, "message": "All workers for model 'm' are overloaded"}},
        {"refused": {"status": 503, "code": "worker_overload_protection_shed", "retry_after": true, "message": "All workers for model 'm' are overloaded"}}
      ]
    }
  ]
}"#;

/// A pool whose ready workers are all over is shed, though a worker is down.
#[test]
fn a_down_worker_does_not_keep_an_over_pool_from_its_shed() {
    let sheet = r#"{"recorded_from": "a commit", "policy": "constraint-decider", "rows": [{
      "name": "the-decider-is-over-and-the-other-worker-is-down",
      "shed": true,
      "workers": [
        {"transport": "grpc", "state": "over", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"transport": "grpc", "state": "down", "policy": "requested", "whole_turn": false, "vocabulary": "current"}
      ],
      "requests": [{"decided_on": 0}, {}],
      "answers": [
        {"refused": {"status": 503, "code": "worker_overload_protection_shed"}},
        {"refused": {"status": 503, "code": "worker_overload_protection_shed"}}
      ]
    }]}"#;
    let (rows, defects) = replay_rows(sheet, "the row");
    assert_eq!(rows, 1);
    assert!(defects.is_empty(), "{defects:#?}");
}

/// A retry whose decider is down is shed where every ready worker is over.
#[test]
fn a_retry_whose_decider_is_down_is_shed_with_an_over_pool() {
    let sheet = r#"{"recorded_from": "a commit", "policy": "constraint-decider", "rows": [{
      "name": "the-decider-is-down-and-the-other-worker-is-over",
      "shed": true,
      "workers": [
        {"transport": "grpc", "state": "down", "policy": "always", "whole_turn": true, "vocabulary": "current"},
        {"transport": "grpc", "state": "over", "policy": "requested", "whole_turn": false, "vocabulary": "current"}
      ],
      "requests": [{"decided_on": 0}],
      "answers": [{"refused": {"status": 503, "code": "worker_overload_protection_shed"}}]
    }]}"#;
    let (rows, defects) = replay_rows(sheet, "the row");
    assert_eq!(rows, 1);
    assert!(defects.is_empty(), "{defects:#?}");
}

/// Each shed in the gateway's words, on a pool shed as over and on one not.
#[test]
fn a_shed_takes_the_gateways_words_in_the_gateways_order() {
    use ShedReason::{NoEndpoints, PolicyDeclined, Saturated};
    const OVERLOADED: (u16, &str) = (503, "worker_overload_protection_shed");
    const UNAVAILABLE: (u16, &str) = (503, "no_available_workers");
    const NO_MODEL: (u16, &str) = (404, "model_not_found");
    const NO_PLAN: (u16, &str) = (501, "no_policy_plan_for_model");
    const UNKNOWN_PROFILE: (u16, &str) = (400, "unknown_policy_profile");
    let table = [
        (true, Saturated, "overload", OVERLOADED),
        (true, NoEndpoints, "constraints", OVERLOADED),
        (true, PolicyDeclined, BINDING, NO_PLAN),
        (true, PolicyDeclined, PROFILE_OVERRIDE, UNKNOWN_PROFILE),
        (false, Saturated, "overload", UNAVAILABLE),
        (false, NoEndpoints, "constraints", UNAVAILABLE),
        (false, NoEndpoints, "none", NO_MODEL),
        (false, PolicyDeclined, BINDING, NO_PLAN),
    ];
    for (pool_shed, reason, emptied_by, (status, code)) in table {
        assert_eq!(
            refusal(pool_shed, reason, emptied_by),
            Refusal::of(status, code),
            "{reason:?} under {emptied_by}, pool shed {pool_shed}"
        );
    }
}
