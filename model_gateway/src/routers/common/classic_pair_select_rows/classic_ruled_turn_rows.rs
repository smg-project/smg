//! Records round-robin turns for `select_single` on a ready, idle pool of regular workers.
//! `accepted_by` applies the request's filter before the policy runs. Narrowing the list
//! drops its name, so each distinct narrowed set rotates independently. A filter that
//! refuses nobody shares the whole list's counter with unfiltered requests.
//!
//! New sets start at a shared counter, so replay may start a rotation on a different worker.
//! Choose enough rounds for every share to be whole regardless of the starting worker.
//! All 20 recordings from fresh pools and policies must agree.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_pair_select_rows::classic_ruled_turn_rows -- --ignored --nocapture
//! ```

use std::sync::Arc;

use openai_protocol::{
    model_card::ModelCard,
    worker::{WorkerSpec, WorkerStatus},
};
use serde::Serialize;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerType},
    test_support::no_health_check,
};

use super::{config_of, write, MODEL};
use crate::{
    policies::PolicyRegistry,
    routers::{
        common::{
            placement::{select_single, CandidateFilter, PlacementInputs, Stated},
            snapshot::{RoutingPool, WorkerRegistry},
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const ROUNDS: usize = 600;
const SHOWN: usize = 12;
const TIMES: usize = 20;

/// `None` means no filter. A filter rejects exactly the listed pool indices.
#[derive(Clone, Serialize)]
struct Asked {
    #[serde(skip_serializing_if = "Option::is_none")]
    refused: Option<Vec<usize>>,
}

const fn plain() -> Asked {
    Asked { refused: None }
}

fn ruled(refused: &[usize]) -> Asked {
    Asked {
        refused: Some(refused.to_vec()),
    }
}

/// `first[round][request]` is a pool index. `shares[request][worker]` counts rounds
/// in which that worker took that request.
#[derive(Serialize)]
struct Row {
    name: &'static str,
    workers: usize,
    round: Vec<Asked>,
    rounds: usize,
    first: Vec<Vec<usize>>,
    shares: Vec<Vec<usize>>,
}

struct Turns {
    name: &'static str,
    workers: usize,
    round: Vec<Asked>,
}

fn single_worker(place: usize) -> Arc<dyn Worker> {
    let worker = BasicWorkerBuilder::from_spec(WorkerSpec::new(format!("http://w{place}:8000")))
        .model(ModelCard::new(MODEL))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check())
        .build();
    worker.set_status(WorkerStatus::Ready);
    Arc::new(worker)
}

impl Turns {
    fn placed(&self) -> Vec<Vec<usize>> {
        let registry = WorkerRegistry::new();
        let pool: Vec<Arc<dyn Worker>> = (0..self.workers)
            .map(|place| {
                let worker = single_worker(place);
                registry
                    .register(Arc::clone(&worker))
                    .expect("the worker registers");
                worker
            })
            .collect();
        let policies = PolicyRegistry::new(config_of("round_robin"));
        let ask = |asked: &Asked| {
            let refused: Vec<&str> = asked
                .refused
                .iter()
                .flatten()
                .map(|&place| pool[place].url())
                .collect();
            let rule = |worker: &dyn Worker| !refused.contains(&worker.url());
            let inputs = PlacementInputs {
                candidate_filter: asked
                    .refused
                    .is_some()
                    .then_some(&rule as CandidateFilter<'_>),
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &registry,
                &policies,
                MODEL,
                RoutingPool::HttpRegular,
                None,
                inputs,
                Stated::nothing,
            )
            .expect("every request of this sheet is placed");
            let at = |worker: &Arc<dyn Worker>| worker.url() == placed.worker().url();
            pool.iter().position(at).expect("a worker of the row")
        };
        (0..ROUNDS)
            .map(|_| self.round.iter().map(&ask).collect())
            .collect()
    }

    fn recorded(self) -> Row {
        let placed = self.placed();
        for _ in 1..TIMES {
            assert_eq!(self.placed(), placed, "{}: a recording differs", self.name);
        }
        let mut shares = vec![vec![0; self.workers]; self.round.len()];
        for round in &placed {
            for (request, &place) in round.iter().enumerate() {
                shares[request][place] += 1;
            }
        }
        Row {
            name: self.name,
            workers: self.workers,
            round: self.round,
            rounds: ROUNDS,
            first: placed[..SHOWN].to_vec(),
            shares,
        }
    }
}

fn rows() -> Vec<Row> {
    let turns = |name, workers, round: Vec<Asked>| {
        Turns {
            name,
            workers,
            round,
        }
        .recorded()
    };
    vec![
        turns(
            "ruled-requests-turn-among-the-workers-their-rule-takes",
            3,
            vec![ruled(&[0])],
        ),
        turns(
            "a-rule-that-refuses-the-last-worker-turns-the-first-two",
            3,
            vec![ruled(&[2])],
        ),
        turns(
            "a-plain-request-and-a-ruled-one-keep-their-own-turns",
            3,
            vec![plain(), ruled(&[0])],
        ),
        turns(
            "two-plain-requests-and-a-ruled-one-keep-their-own-turns",
            3,
            vec![plain(), plain(), ruled(&[0])],
        ),
        turns(
            "a-rule-that-takes-every-worker-takes-the-lists-turn",
            3,
            vec![plain(), ruled(&[])],
        ),
        turns(
            "two-rules-turn-two-rotations",
            3,
            vec![ruled(&[0]), ruled(&[2])],
        ),
        turns(
            "a-rule-that-takes-one-worker-leaves-the-plain-requests-their-turns",
            3,
            vec![plain(), ruled(&[0, 1])],
        ),
        turns(
            "a-rule-that-refuses-two-of-five-turns-the-three-it-takes",
            5,
            vec![plain(), ruled(&[1, 3])],
        ),
    ]
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_ruled_turn_rows() {
    write("ruled_turns.json", "ruled-turns", rows());
}
