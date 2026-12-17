//! Records single requests, token counts and pairs sharing one registry and sticky map,
//! as in `create_igw_routers`. See [`super::classic_pair_sticky_rows`] for key precedence,
//! pin order, the per-worker cap and the sampling rule.
//!
//! In HTTP prefill/decode routing, `route_messages_count_tokens` uses the single role
//! over prefills. Only the header can supply its key. Regular requests use the same
//! role over single workers, so one key can pin a worker in each pool for that role.
//! A pair's prefill pin is separate, but both roles share the worker's count for the key.
//!
//! ```text
//! CLASSIC_ROWS_OUT=<dir> CLASSIC_ROWS_COMMIT=<commit> \
//!   cargo test -p smg --lib classic_pair_select_rows::classic_sticky_families_rows -- --ignored --nocapture
//! ```

use std::sync::Arc;

use axum::http::HeaderMap;
use openai_protocol::{
    model_card::ModelCard,
    worker::{WorkerModels, WorkerSpec, WorkerStatus},
};
use serde::Serialize;
use smg_worker::{
    identity::basic::{ConnectionMode, Worker, WorkerType},
    test_support::no_health_check,
};

use super::{config_of, member, write, Answer, Bed, Cell, Member, State, MODEL};
use crate::{
    config::types::{ManualAssignmentMode, RoutingKeyOverrideConfig},
    policies::{PolicyFactory, PolicyRegistry},
    routers::{
        common::{
            placement::{select_pair, select_single, PlacementInputs, Stated},
            snapshot::RoutingPool,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
};

const BY_COUNT: &str = "power_of_two:least_requests";

const OTHER: &str = "n";

#[derive(Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum Pool {
    Single,
    Prefill,
    Decode,
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// `key` comes from the header and `id` is the caller's ID-derived key, as for a pair.
    Single {
        key: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'static str>,
        model: &'static str,
    },
    Count {
        key: Option<&'static str>,
        model: &'static str,
    },
    Pair {
        key: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'static str>,
        model: &'static str,
    },
    Down(Pool, usize),
    Up(Pool, usize),
    /// Replace the pool's in-flight request counts in worker order for subsequent steps.
    Loads(Pool, Vec<u32>),
    /// Set the cap's per-worker counts for this key and pool for subsequent steps.
    Held {
        key: &'static str,
        pool: Pool,
        on: Vec<u32>,
    },
}

#[derive(Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Went {
    /// Pool index among regular workers for a single request or prefills for a token count.
    Worker(usize),
    /// A pair: the prefill's place in its pool, then the decode's.
    Pair(usize, usize),
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    /// Where each request went, in order.
    Sequence(Vec<Went>),
    /// Counts by worker for the last request of each draw, which must be a single request.
    Counts { draws: u32, workers: Vec<u32> },
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    /// The main policy places both single requests and token counts.
    policy: &'static str,
    prefill_policy: &'static str,
    decode_policy: &'static str,
    /// The sticky map's assignment mode, in its configuration spelling.
    assignment: &'static str,
    singles: Vec<Member>,
    prefills: Vec<Member>,
    decodes: Vec<Member>,
    steps: Vec<Step>,
    outcome: Outcome,
}

struct Families {
    cell: Cell,
    policy: &'static str,
    assignment: &'static str,
    singles: Vec<Member>,
    steps: Vec<Step>,
}

fn single_worker(place: usize, member: Member) -> Arc<dyn Worker> {
    let cards = [MODEL, OTHER].map(ModelCard::new).to_vec();
    let worker = BasicWorkerBuilder::from_spec(WorkerSpec::new(format!("http://s{place}:8000")))
        .models(WorkerModels::Multi(cards))
        .worker_type(WorkerType::Regular)
        .connection_mode(ConnectionMode::Http)
        .health_config(no_health_check())
        .build();
    while worker.load() < member.in_flight as usize {
        worker.increment_load();
    }
    worker.set_status(if member.state == State::Down {
        WorkerStatus::NotReady
    } else {
        WorkerStatus::Ready
    });
    Arc::new(worker)
}

impl Families {
    fn bed(&self) -> (Bed, Vec<Arc<dyn Worker>>) {
        let mut bed = Bed::serving(&self.cell, &[MODEL, OTHER]);
        let singles: Vec<Arc<dyn Worker>> = self
            .singles
            .iter()
            .enumerate()
            .map(|(place, &member)| {
                let worker = single_worker(place, member);
                bed.registry
                    .register(Arc::clone(&worker))
                    .expect("the worker registers");
                worker
            })
            .collect();
        let assignment_mode = match self.assignment {
            "random" => ManualAssignmentMode::Random,
            "min_load" => ManualAssignmentMode::MinLoad,
            "min_group" => ManualAssignmentMode::MinGroup,
            "delegate" => ManualAssignmentMode::Delegate,
            other => panic!("{}: no assignment mode {other}", self.cell.name),
        };
        bed.policies = PolicyRegistry::with_override(
            config_of(self.policy),
            RoutingKeyOverrideConfig {
                enabled: true,
                eviction_interval_secs: 0,
                max_idle_secs: 0,
                assignment_mode,
                ..RoutingKeyOverrideConfig::default()
            },
        );
        let side = |policy: &str| PolicyFactory::create_from_config(&config_of(policy));
        bed.policies
            .set_prefill_policy(side(self.cell.prefill_policy));
        bed.policies
            .set_decode_policy(side(self.cell.decode_policy));
        (bed, singles)
    }

    fn step(bed: &Bed, singles: &[Arc<dyn Worker>], step: &Step) -> Option<Went> {
        let pool = |pool: Pool| match pool {
            Pool::Single => singles,
            Pool::Prefill => bed.prefills.as_slice(),
            Pool::Decode => bed.decodes.as_slice(),
        };
        let keyed = |key: &Option<&'static str>| {
            let mut headers = HeaderMap::new();
            if let Some(key) = key {
                headers.insert("x-smg-routing-key", key.parse().expect("the key's text"));
            }
            headers
        };
        // `list` must match the pool selected by `among` so the recorded index is pool-relative.
        let alone = |among: RoutingPool,
                     list: &[Arc<dyn Worker>],
                     key: &Option<&'static str>,
                     id: Option<&'static str>,
                     model: &str| {
            let headers = keyed(key);
            let inputs = PlacementInputs {
                headers: Some(&headers),
                rid_key: id,
                ..PlacementInputs::default()
            };
            let placed = select_single(
                &bed.registry,
                &bed.policies,
                model,
                among,
                None,
                inputs,
                Stated::nothing,
            )
            .expect("every single request of this sheet is placed");
            let at = |worker: &Arc<dyn Worker>| worker.url() == placed.worker().url();
            Went::Worker(list.iter().position(at).expect("a worker of the row"))
        };
        match step {
            Step::Single { key, id, model } => {
                Some(alone(RoutingPool::HttpRegular, singles, key, *id, model))
            }
            Step::Count { key, model } => Some(alone(
                RoutingPool::HttpPrefill,
                &bed.prefills,
                key,
                None,
                model,
            )),
            Step::Pair { key, id, model } => {
                let headers = keyed(key);
                let inputs = PlacementInputs {
                    headers: Some(&headers),
                    rid_key: *id,
                    ..PlacementInputs::default()
                };
                let placed = select_pair(
                    &bed.registry,
                    &bed.policies,
                    model,
                    &bed.pairs,
                    None,
                    None,
                    inputs,
                    Stated::nothing,
                    None,
                );
                match bed.answer(&placed) {
                    Answer::Pair(prefill, decode) => Some(Went::Pair(prefill, decode)),
                    Answer::None { .. } => panic!("every pair of this sheet is placed"),
                }
            }
            Step::Down(of, place) => {
                pool(*of)[*place].set_status(WorkerStatus::NotReady);
                None
            }
            Step::Up(of, place) => {
                pool(*of)[*place].set_status(WorkerStatus::Ready);
                None
            }
            Step::Loads(of, loads) => {
                for (worker, &want) in pool(*of).iter().zip(loads) {
                    while worker.load() < want as usize {
                        worker.increment_load();
                    }
                    while worker.load() > want as usize {
                        worker.decrement_load();
                    }
                }
                None
            }
            Step::Held { key, pool: of, on } => {
                for (worker, &want) in pool(*of).iter().zip(on) {
                    while worker.routing_key_inflight(key) < want as usize {
                        worker.increment_routing_key_load(key);
                    }
                    while worker.routing_key_inflight(key) > want as usize {
                        worker.decrement_routing_key_load(key);
                    }
                }
                None
            }
        }
    }

    fn run(&self) -> Vec<Went> {
        let (bed, singles) = self.bed();
        self.steps
            .iter()
            .filter_map(|step| Self::step(&bed, &singles, step))
            .collect()
    }

    fn row(self, outcome: Outcome) -> Row {
        Row {
            name: self.cell.name,
            policy: self.policy,
            prefill_policy: self.cell.prefill_policy,
            decode_policy: self.cell.decode_policy,
            assignment: self.assignment,
            singles: self.singles,
            prefills: self.cell.prefills,
            decodes: self.cell.decodes,
            steps: self.steps,
            outcome,
        }
    }

    fn sequence(self) -> Row {
        let first = self.run();
        for _ in 0..19 {
            assert!(
                self.run() == first,
                "{}: a sequence row must not depend on a draw",
                self.cell.name
            );
        }
        self.row(Outcome::Sequence(first))
    }

    fn drawn(self) -> Row {
        const DRAWS: u32 = 600_000;
        let mut workers = vec![0u32; self.singles.len()];
        for _ in 0..DRAWS {
            match self.run().pop() {
                Some(Went::Worker(place)) => workers[place] += 1,
                _ => panic!("{}: a drawn row ends with a single request", self.cell.name),
            }
        }
        self.row(Outcome::Counts {
            draws: DRAWS,
            workers,
        })
    }
}

fn open(
    name: &'static str,
    policies: [&'static str; 3],
    assignment: &'static str,
    in_flight: [[u32; 3]; 3],
    steps: Vec<Step>,
) -> Families {
    let pool = |loads: [u32; 3]| {
        loads
            .iter()
            .map(|&in_flight| member(in_flight, State::Free, None))
            .collect()
    };
    let [policy, prefill_policy, decode_policy] = policies;
    let [singles, prefills, decodes] = in_flight;
    Families {
        cell: Cell {
            name,
            prefill_policy,
            decode_policy,
            shed: false,
            prefill_bound: None,
            wire: None,
            prefills: pool(prefills),
            decodes: pool(decodes),
        },
        policy,
        assignment,
        singles: pool(singles),
        steps,
    }
}

fn single(key: &'static str) -> Step {
    single_of(key, MODEL)
}

fn single_of(key: &'static str, model: &'static str) -> Step {
    Step::Single {
        key: Some(key),
        id: None,
        model,
    }
}

fn single_by_id(key: Option<&'static str>, id: &'static str) -> Step {
    Step::Single {
        key,
        id: Some(id),
        model: MODEL,
    }
}

fn count(key: &'static str) -> Step {
    Step::Count {
        key: Some(key),
        model: MODEL,
    }
}

fn pair(key: &'static str) -> Step {
    pair_of(key, MODEL)
}

fn pair_of(key: &'static str, model: &'static str) -> Step {
    Step::Pair {
        key: Some(key),
        id: None,
        model,
    }
}

fn loads(pool: Pool, loads: [u32; 3]) -> Step {
    Step::Loads(pool, loads.to_vec())
}

fn held(key: &'static str, pool: Pool, on: [u32; 3]) -> Step {
    Step::Held {
        key,
        pool,
        on: on.to_vec(),
    }
}

fn rows() -> Vec<Row> {
    use Pool::{Decode, Prefill, Single};
    use Step::{Down, Up};
    const DELEGATE: &str = "delegate";
    const COUNTS: [&str; 3] = [BY_COUNT, BY_COUNT, BY_COUNT];
    const DRAWS: [&str; 3] = ["random", "random", "random"];
    const SECOND: [[u32; 3]; 3] = [[3, 1, 2], [3, 1, 2], [2, 0, 1]];
    const SECOND_BY_ONE: [[u32; 3]; 3] = [[1, 0, 2], [1, 0, 2], [1, 0, 2]];
    vec![
        open(
            "sticky-families-delegate-a-key-keeps-its-worker-and-its-pair-past-the-loads",
            COUNTS,
            DELEGATE,
            SECOND,
            vec![
                single("k1"),
                pair("k1"),
                loads(Single, [0, 5, 2]),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                single("k1"),
                pair("k1"),
                single("k2"),
                pair("k2"),
                single("k1"),
                pair("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-families-a-request-with-no-key-is-each-policys-own",
            COUNTS,
            DELEGATE,
            SECOND,
            vec![
                Step::Single {
                    key: None,
                    id: None,
                    model: MODEL,
                },
                Step::Pair {
                    key: None,
                    id: None,
                    model: MODEL,
                },
                loads(Single, [0, 5, 2]),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                Step::Single {
                    key: None,
                    id: None,
                    model: MODEL,
                },
                Step::Pair {
                    key: None,
                    id: None,
                    model: MODEL,
                },
            ],
        )
        .sequence(),
        open(
            "sticky-families-one-key-pins-apart-under-two-models",
            COUNTS,
            DELEGATE,
            SECOND,
            vec![
                single_of("k1", MODEL),
                pair_of("k1", MODEL),
                loads(Single, [0, 5, 2]),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                single_of("k1", OTHER),
                pair_of("k1", OTHER),
                loads(Single, [9, 9, 0]),
                loads(Prefill, [9, 9, 0]),
                loads(Decode, [9, 9, 0]),
                single_of("k1", MODEL),
                pair_of("k1", MODEL),
                single_of("k1", OTHER),
                pair_of("k1", OTHER),
            ],
        )
        .sequence(),
        open(
            "sticky-families-a-key-from-a-single-requests-id-pins-as-a-headers-does-and-behind-it",
            COUNTS,
            DELEGATE,
            SECOND,
            vec![
                single("k1"),
                loads(Single, [0, 5, 2]),
                single_by_id(None, "k2"),
                loads(Single, [9, 9, 0]),
                single_by_id(None, "k1"),
                single_by_id(Some("k1"), "k2"),
                single_by_id(Some("k3"), "k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-families-delegate-a-token-count-pins-beside-the-keys-single-request",
            COUNTS,
            DELEGATE,
            SECOND,
            vec![
                single("k1"),
                count("k1"),
                loads(Single, [0, 5, 2]),
                loads(Prefill, [0, 5, 2]),
                single("k1"),
                count("k1"),
                count("k2"),
                single("k2"),
                count("k1"),
                single("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-families-a-token-count-and-a-pairs-prefill-pin-apart-on-one-pool",
            COUNTS,
            DELEGATE,
            SECOND,
            vec![
                pair("k1"),
                loads(Prefill, [0, 5, 2]),
                count("k1"),
                pair("k1"),
                loads(Prefill, [9, 9, 0]),
                count("k1"),
                pair("k1"),
            ],
        )
        .sequence(),
        // Two requests for this key saturate both roles on the same prefill. Each policy
        // picks a prefill holding none for the key, and the decode keeps its pin.
        open(
            "sticky-families-a-prefills-count-of-the-key-is-one-for-a-token-count-and-a-pair",
            COUNTS,
            DELEGATE,
            SECOND_BY_ONE,
            vec![
                pair("k1"),
                count("k1"),
                held("k1", Prefill, [0, 2, 0]),
                loads(Prefill, [0, 3, 2]),
                count("k1"),
                pair("k1"),
                held("k1", Prefill, [0, 0, 0]),
                loads(Prefill, [9, 0, 9]),
                count("k1"),
                pair("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-families-a-single-workers-cap-moves-the-single-request-alone",
            COUNTS,
            DELEGATE,
            SECOND_BY_ONE,
            vec![
                single("k1"),
                pair("k1"),
                held("k1", Single, [0, 2, 0]),
                loads(Single, [0, 3, 2]),
                single("k1"),
                pair("k1"),
                held("k1", Single, [0, 0, 0]),
                loads(Single, [9, 0, 9]),
                single("k1"),
                pair("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-families-delegate-a-single-worker-down-moves-its-pin-for-good-and-no-side",
            COUNTS,
            DELEGATE,
            SECOND_BY_ONE,
            vec![
                single("k1"),
                pair("k1"),
                Down(Single, 1),
                single("k1"),
                pair("k1"),
                Up(Single, 1),
                single("k1"),
                pair("k1"),
            ],
        )
        .sequence(),
        // The single worker stays pinned when the shared prefill goes down.
        open(
            "sticky-families-delegate-a-prefill-down-moves-the-pairs-prefill-and-the-token-count",
            COUNTS,
            DELEGATE,
            SECOND_BY_ONE,
            vec![
                single("k1"),
                pair("k1"),
                count("k1"),
                Down(Prefill, 1),
                pair("k1"),
                count("k1"),
                single("k1"),
                Up(Prefill, 1),
                pair("k1"),
                count("k1"),
            ],
        )
        .sequence(),
        // The token count's prefill joins behind the key's single worker under map assignment.
        open(
            "sticky-families-min-load-a-new-key-takes-each-pools-least-load-and-keeps-it",
            DRAWS,
            "min_load",
            SECOND,
            vec![
                single("k1"),
                count("k1"),
                pair("k1"),
                loads(Single, [0, 5, 2]),
                loads(Prefill, [0, 5, 2]),
                loads(Decode, [0, 5, 1]),
                single("k1"),
                count("k1"),
                pair("k1"),
                single("k2"),
                count("k2"),
                pair("k2"),
            ],
        )
        .sequence(),
        open(
            "sticky-families-min-load-a-single-worker-down-lends-the-key-another-until-it-is-back",
            DRAWS,
            "min_load",
            SECOND_BY_ONE,
            vec![
                single("k1"),
                pair("k1"),
                Down(Single, 1),
                single("k1"),
                pair("k1"),
                Up(Single, 1),
                single("k1"),
                pair("k1"),
            ],
        )
        .sequence(),
        open(
            "sticky-families-min-group-a-new-key-takes-each-pools-fewest-keys",
            DRAWS,
            "min_group",
            [[0, 5, 0], [0, 5, 0], [5, 0, 0]],
            vec![
                held("x1", Single, [1, 0, 1]),
                held("x2", Single, [1, 0, 0]),
                held("x1", Prefill, [1, 0, 1]),
                held("x2", Prefill, [0, 0, 1]),
                held("x1", Decode, [1, 1, 0]),
                held("x2", Decode, [0, 1, 0]),
                single("k1"),
                count("k1"),
                pair("k1"),
                single("k1"),
                count("k1"),
                pair("k1"),
            ],
        )
        .sequence(),
        // The pair's pins do not constrain the random draw among single workers.
        open(
            "sticky-families-random-a-keys-single-request-is-drawn-beside-its-pair",
            COUNTS,
            "random",
            SECOND,
            vec![pair("k1"), single("k1")],
        )
        .drawn(),
    ]
}

/// Both models reuse one pair index, but gateway lookup excludes workers missing the model.
#[test]
fn every_pool_of_a_row_serves_the_sheets_two_models() {
    let row = open("a-bed", [BY_COUNT; 3], "delegate", [[0; 3]; 3], Vec::new());
    let (bed, singles) = row.bed();
    let pools = singles.iter().chain(&bed.prefills).chain(&bed.decodes);
    for worker in pools {
        for model in [MODEL, OTHER] {
            assert!(worker.supports_model(model), "{}: {model}", worker.url());
        }
    }
}

#[test]
#[ignore = "records the classic rows into CLASSIC_ROWS_OUT"]
fn record_the_classic_sticky_families_rows() {
    write("sticky_families.json", "sticky-families", rows());
}
