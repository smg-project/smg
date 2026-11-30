//! The recorder of round robin's turns under a request's own rule: a pool
//! of regular workers, each ready and holding nothing, and one round of
//! requests placed again and again by the gateway's selection of one worker
//! (`select_single` over the regular pool). A request of the round states
//! no rule, or a candidate filter that refuses the workers at the places it
//! names. The pair placement recorder ([`super`]) lends its model and its
//! writer; the rows are of a shape of their own, on a sheet of their own.
//!
//! The selection narrows a request's candidates by its filter ahead of its
//! policy (`accepted_by` in `placement.rs`). A list a filter narrowed has
//! no name, and round robin steps a list's own counter for a list named
//! whole alone (`policies/round_robin.rs`): a narrowed set turns a rotation
//! of its own. So a request under a rule takes no turn of the whole list,
//! and the requests with no rule keep the list's turns to themselves. A
//! filter that refuses nobody narrows nothing, and its request takes the
//! list's turn.
//!
//! A row holds the workers its first rounds went to, a round a line, and
//! of each request of the round how many of the row's rounds each worker
//! took. A fresh policy starts a set it sees first at a count all its sets
//! share, so a row's first worker is this recording's own: the rounds are
//! as many as leave every share whole, wherever a rotation starts.
//!
//! A row is recorded twenty times from a fresh pool and a fresh policy and
//! must come out the same each time. To record this sheet again:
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

/// The rounds a row places.
const ROUNDS: usize = 600;
/// The first rounds a row writes down whole.
const SHOWN: usize = 12;
/// The recordings a row must come out the same in.
const TIMES: usize = 20;

/// One request of a round: it states no rule, or a candidate filter that
/// refuses the workers at these places of the row's pool and no other.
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

/// A recorded row: the pool's size, the round, how many rounds were
/// placed, the workers the first of them went to, and of each request of
/// the round how many rounds each worker took.
#[derive(Serialize)]
struct Row {
    name: &'static str,
    workers: usize,
    round: Vec<Asked>,
    rounds: usize,
    first: Vec<Vec<usize>>,
    shares: Vec<Vec<usize>>,
}

/// A row before its answers are recorded.
struct Turns {
    name: &'static str,
    workers: usize,
    round: Vec<Asked>,
}

/// One worker of a row: a regular worker over HTTP, ready.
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
    /// Every round of the row from a fresh pool under a fresh policy: the
    /// place, in the row's pool, of the worker each request went to.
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
        // The two workers a rule takes share its requests, turn about.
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
        // A ruled request takes no turn of the whole list: the requests
        // with no rule go round all three workers beside it.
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
        // A filter that refuses nobody narrows nothing.
        turns(
            "a-rule-that-takes-every-worker-takes-the-lists-turn",
            3,
            vec![plain(), ruled(&[])],
        ),
        // Each narrowed set turns a rotation of its own.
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
