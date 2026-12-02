//! The recorder of the sticky routing-key override where one key comes as a
//! single request and as a pair: a pool of single workers beside a prefill
//! pool and a decode pool of the pair placement recorder's own shape
//! ([`super`]), under one registry and one sticky map, as a gateway of many
//! routers holds them (`create_igw_routers` in `routers/factory.rs`). Every
//! worker of the three pools serves the sheet's two models. A row
//! names the main policy, which places a single request, the two side
//! policies, the override's assignment mode, and a sequence of steps: a
//! single request, a token count, a pair, a worker that stops or starts
//! being routable, the requests a pool holds, and the requests of one key
//! in flight on a pool's workers. Each request is answered by the worker or
//! the pair it was placed on.
//!
//! A single request is placed among the single workers
//! (`select_single` over the regular pool). A token count is a single
//! request too, placed among the prefill workers
//! (`route_messages_count_tokens` in `routers/http/pd_router.rs`): its key
//! travels in the header alone. A pair asks the registry once a role
//! (`pair_pass` in `placement.rs`).
//!
//! The override tags a key by its model and its role, single, prefill or
//! decode (`PolicyRegistry::select_sticky`), so one key holds three pins
//! apart in one map, and a single request and a token count read one of
//! them over two pools. The count a cap reads is the worker's own count of
//! the key's text, whatever the role of the requests that hold it: a step
//! states it a pool at a time.
//!
//! A sequence row is recorded twenty times from fresh pools, fresh policies
//! and a fresh map and must come out the same each time; a drawn row
//! records how often each single worker took the row's last request over
//! its draws.
//!
//! To record this sheet again:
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

/// The fewest requests in flight decides: no draw, no state.
const BY_COUNT: &str = "power_of_two:least_requests";

/// A second model every worker of a row serves beside the sheet's own.
const OTHER: &str = "n";

/// A pool of the row.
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
    /// One single request, placed among the single workers: the routing
    /// key its header carries, if it carries one, the key of its own id,
    /// if it states one, and its model.
    Single {
        key: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'static str>,
        model: &'static str,
    },
    /// One token count, a single request placed among the prefill
    /// workers: the routing key its header carries, and its model.
    Count {
        key: Option<&'static str>,
        model: &'static str,
    },
    /// One pair: its key, the key of its own id and its model, as a single
    /// request states them.
    Pair {
        key: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        id: Option<&'static str>,
        model: &'static str,
    },
    /// A worker of a pool stops being routable.
    Down(Pool, usize),
    /// The worker is routable again.
    Up(Pool, usize),
    /// The requests the router holds on each worker of a pool, from here
    /// on.
    Loads(Pool, Vec<u32>),
    /// The requests of one routing key in flight on each worker of a pool,
    /// from here on: the count the override's cap reads.
    Held {
        key: &'static str,
        pool: Pool,
        on: Vec<u32>,
    },
}

/// Where one request went.
#[derive(Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Went {
    /// A single request or a token count: the worker's place in the pool
    /// it was placed among.
    Worker(usize),
    /// A pair: the prefill's place in its pool, then the decode's.
    Pair(usize, usize),
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    /// Where each request went, in order.
    Sequence(Vec<Went>),
    /// How often each single worker took the row's last request, a single
    /// one, over `draws` runs of the row.
    Counts { draws: u32, workers: Vec<u32> },
}

#[derive(Serialize)]
struct Row {
    name: &'static str,
    /// The main policy, in its configuration spelling: it places a single
    /// request and a token count.
    policy: &'static str,
    /// Each side's policy, in its configuration spelling.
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

/// A row before its outcome is recorded.
struct Families {
    cell: Cell,
    policy: &'static str,
    assignment: &'static str,
    singles: Vec<Member>,
    steps: Vec<Step>,
}

/// One single worker of a row: a regular worker over HTTP that serves the
/// sheet's two models, in the row's starting state.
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
    /// The pair placement recorder's bed in the row's starting state with
    /// the row's single workers registered beside its two pools, and its
    /// registry built again with the override on: a fresh map under the
    /// row's assignment mode, the row's main policy and its two side
    /// policies.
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
        // No eviction task: a row runs far inside any idle time.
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

    /// One step; a request answers where it was placed.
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
        // A single request of `model` placed among `among`, a pool of the
        // registry: the worker's place in `list`.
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

    /// The row's requests, one after another: the same answers in each of
    /// twenty recordings.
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

    /// The row drawn 600,000 times: how often each single worker took its
    /// last request. A replay draws a hundredth of that, so one deviation
    /// of the recording is a tenth of a replay's.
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

/// Three single workers, three prefills and three decodes that name no
/// transport, each by its requests in flight: every prefill pairs with
/// every decode. `policies` are the main policy's and the two sides'.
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

/// A single request of `key` for the sheet's model.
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

/// A single request whose header carries `key`, if it carries one, and
/// whose own id gives `id`.
fn single_by_id(key: Option<&'static str>, id: &'static str) -> Step {
    Step::Single {
        key,
        id: Some(id),
        model: MODEL,
    }
}

/// A token count of `key` for the sheet's model.
fn count(key: &'static str) -> Step {
    Step::Count {
        key: Some(key),
        model: MODEL,
    }
}

/// A pair of `key` for the sheet's model.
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
    // Policies that draw: a row whose answers do not draw shows that no
    // policy was asked.
    const DRAWS: [&str; 3] = ["random", "random", "random"];
    // Each pool with its second worker the least loaded.
    const SECOND: [[u32; 3]; 3] = [[3, 1, 2], [3, 1, 2], [2, 0, 1]];
    const SECOND_BY_ONE: [[u32; 3]; 3] = [[1, 0, 2], [1, 0, 2], [1, 0, 2]];
    vec![
        // The pins: a key keeps its single worker and its pair, each under
        // a pin of its own, whatever the loads say behind its first
        // requests.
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
        // A request with no key is its policy's own, single or paired, and
        // pins nothing.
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
        // One key under two models pins a single worker and a pair for
        // each.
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
        // A key from a single request's own id pins as a header's key
        // does, and a header's key goes ahead of the id's.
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
        // A token count is a single request among the prefill workers: it
        // reads the pin a single request reads, over another pool, and the
        // key holds a worker of each.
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
        // A token count's pin is no pin of the pair's prefill, and the
        // pair's is none of the count's: the two roles pin apart on one
        // pool.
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
        // One worker, two roles, one count: two of the key's requests in
        // flight on a prefill worker place the key's token count again and
        // the pair's prefill again, each to its policy's pick, which holds
        // none of them. The decode keeps its pin.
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
        // The cap on a single worker moves the single request alone: the
        // pair keeps both pins.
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
        // A pinned single worker that stops being routable: under
        // `delegate` the single request is placed again and the new worker
        // leads the key's pins for good. No side of the pair moves.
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
        // A prefill that stops being routable moves the pair's prefill and
        // the key's token count, each under its own pin, and no single
        // worker.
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
        // The map's own modes place a key seen first in each pool, and the
        // policies, which draw, are asked nothing. A token count joins
        // behind the key's single worker.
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
        // Under the map's own assignment the worker placed next joins
        // behind the first, which leads again once it is routable.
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
        // The fewest keys in flight decide in each pool, whatever the
        // loads: the keys other requests hold on each worker are stated
        // first.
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
        // Under the `random` mode a key's single request is drawn among
        // the single workers, whatever pair the key holds.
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

/// Every worker of a row's three pools serves the sheet's two models. The
/// gateway's own lookup gives a pair of a model the workers that serve it
/// alone, while this recorder hands every pair the bed's one index: a pool
/// that served one model would record the other's pairs over workers the
/// gateway never gives them.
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
