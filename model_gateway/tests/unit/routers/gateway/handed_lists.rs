//! The lists that a gateway hands its engine for the load limits are those that its requests lend.

use std::{
    collections::{BTreeMap, HashMap},
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
    time::Instant,
};

use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use smg_grand_central::{
    document::PolicySpec,
    engine::{DecisionEngine, EncodeItems, Identity, InProcess, MediaCounts, References},
    store::{EncodeHandoff, EncodeOffer},
};
use smg_worker::{
    identity::basic::{RuntimeType, WorkerType},
    load::state::{one_rank_load_reqs_only, TestFeed},
};

use super::super::*;
use crate::{
    config::types::{PolicyConfig, RouterConfig},
    routers::{
        common::{
            placement::{hold::engine_under, EncodeAsk, NoEncode, PlacementInputs, Stated},
            snapshot::RegistryLists,
        },
        grpc::backend_client::BasicWorkerBuilder,
        http::pd_router::PDRouter,
    },
};

const MODEL: &str = "m";
const OTHER: &str = "other";

#[derive(Debug)]
struct Named(RouterId);

#[async_trait]
impl RouterTrait for Named {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn router_type(&self) -> &'static str {
        let ids = ROUTER_FAMILIES.iter().map(|family| &family.router);
        let own = ids.enumerate().find(|(_, id)| **id == self.0);
        FAMILIES[own.expect("a family's router").0]
    }
}

/// The names of [`ROUTER_FAMILIES`], in its order.
const FAMILIES: [&str; 5] = ["epd", "grpc-pair", "http-pair", "grpc", "http"];

fn worker(at: usize, mode: ConnectionMode, role: WorkerType, cards: Vec<ModelCard>) -> WorkerOf {
    BasicWorkerBuilder::new(url(at))
        .connection_mode(mode)
        .worker_type(role)
        .runtime_type(RuntimeType::Sglang)
        .models(cards)
        .status(WorkerStatus::Ready)
}

type WorkerOf = BasicWorkerBuilder;

fn url(at: usize) -> String {
    format!("http://worker-{at}:8000")
}

/// A gateway of every router, or of the one that `only` names, with no engine yet.
fn gateway(registry: Arc<WorkerRegistry>, only: Option<&RouterId>) -> Gateway {
    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    let mut gateway = Gateway::new(registry).with_policies(policies);
    gateway.enable_igw = only.is_none();
    for family in &ROUTER_FAMILIES {
        if only.is_none_or(|only| *only == family.router) {
            let router = Arc::new(Named(family.router.clone()));
            gateway.register_router(family.router.clone(), router);
        }
    }
    gateway
}

fn policies(gateway: &Gateway) -> &Arc<PolicyRegistry> {
    gateway.policies.as_ref().expect("the gateway's policies")
}

/// The gateway's engine under `document`, with each worker's queue of [`queued`].
fn hosted(
    gateway: &Gateway,
    document: &PolicySpec,
    reports: usize,
) -> (&'static InProcess, TestFeed) {
    let engine = engine_under(&gateway.worker_registry, document);
    policies(gateway).set_engine(engine);
    let feed = TestFeed::attached_to(|loads| engine.set_loads(loads.expect("the feed's channel")));
    let report = |at| (url(at), one_rank_load_reqs_only(queued(at), 0.0, 0.0));
    feed.publish(&HashMap::from_iter((0..reports).map(report)));
    (engine, feed)
}

/// Each worker's queue is a power of two of its own, so a sum of queues names its workers.
fn queued(at: usize) -> i32 {
    1 << at
}

fn lists(gateway: &Gateway, only: Option<RouterId>) -> Arc<RegistryLists> {
    let registry = Arc::clone(&gateway.worker_registry);
    Arc::new(RegistryLists(
        registry,
        Arc::downgrade(policies(gateway)),
        only,
    ))
}

type Rows = BTreeMap<(String, String, String), (u32, u64)>;

/// The workers that each load limit counts, by admission, model and role: how many, and the sum of
/// their queues.
fn counted(engine: &InProcess) -> Rows {
    let mut rows = Rows::new();
    engine.admission_load_limits(|row| {
        if row.workers > 0 {
            let key = [row.admission, row.model, row.role].map(str::to_owned);
            rows.insert(key.into(), (row.workers, row.used as u64));
        }
    });
    rows
}

/// A request at the router that `family` names.
#[derive(Clone, Copy, Debug)]
struct Asked {
    family: &'static str,
    model: &'static str,
    tokens: usize,
    image: bool,
}

/// Places the request as its router does, over the lists that the router reads.
fn place(gateway: &Gateway, engine: &'static InProcess, asked: Asked) -> bool {
    let (registry, policies) = (&*gateway.worker_registry, &**policies(gateway));
    let snapshot = registry.get_canonical_routing_snapshot(asked.model);
    let tokens = vec![7; asked.tokens];
    let inputs = PlacementInputs {
        tokens: Some(&tokens),
        ..Default::default()
    };
    let single = |pool| {
        let stated = Stated::nothing;
        placement::select_single(registry, policies, asked.model, pool, None, inputs, stated)
    };
    let mode = policies.pd_pairing_mode();
    let pairs = match asked.family {
        "http" => return single(RoutingPool::HttpRegular).is_ok(),
        "grpc" => return single(RoutingPool::GrpcPipelineRegular).is_ok(),
        "http-pair" => PDRouter::pairs_of(registry, mode, asked.model),
        _ => snapshot.pd_pairs(PdWire::Grpc, mode),
    };
    let keys = [Identity::plain("an image")];
    let columns = snapshot.encode_columns(false, false, |_| {
        let mut offer = EncodeOffer::default();
        offer.handoff = EncodeHandoff::Rendezvous;
        offer
    });
    let mut items = EncodeItems::default();
    items.keys = &keys;
    let encode = EncodeAsk {
        generation: &snapshot,
        columns,
        items,
        media: MediaCounts::default(),
        references: References::None,
        kept: None,
    };
    if asked.image {
        let placed = placement::pair_and_encoders_by_engine(
            engine,
            registry,
            policies,
            asked.model,
            &pairs,
            None,
            None,
            inputs,
            Stated::nothing,
            Some(encode),
            |_| {},
            None,
        );
        return placed.is_ok();
    }
    let placed = placement::pair_and_encoders_by_engine(
        engine,
        registry,
        policies,
        asked.model,
        &pairs,
        None,
        None,
        inputs,
        Stated::nothing,
        None::<NoEncode>,
        |_| {},
        None,
    );
    placed.is_ok()
}

/// The families whose router a request of `model` can reach.
fn reached(gateway: &Gateway, model: &str) -> Vec<&'static str> {
    let asked = (model != UNKNOWN_MODEL_ID).then_some(model);
    let snapshot = gateway.worker_registry.get_routing_snapshot(model);
    let weights = gateway.family_weights(|pool| snapshot.pool(pool).len());
    let weights = gateway.by_labelled_workers(asked, &snapshot, weights);
    if gateway.enable_igw && weights.iter().any(|weight| *weight > 0) {
        let drawn = FAMILIES.into_iter().zip(weights);
        return drawn
            .filter(|(_, weight)| *weight > 0)
            .map(|(name, _)| name)
            .collect();
    }
    let router = gateway.select_router_for_request(asked);
    router
        .map(|router| router.router_type())
        .into_iter()
        .collect()
}

const POOLS: [(ConnectionMode, WorkerType); 7] = [
    (ConnectionMode::Http, WorkerType::Regular),
    (ConnectionMode::Grpc, WorkerType::Regular),
    (ConnectionMode::Http, WorkerType::Prefill),
    (ConnectionMode::Http, WorkerType::Decode),
    (ConnectionMode::Grpc, WorkerType::Prefill),
    (ConnectionMode::Grpc, WorkerType::Decode),
    (ConnectionMode::Grpc, WorkerType::Encode),
];

/// At most two workers in each pool, each of one model, of both or of none that it names.
fn fleet(rng: &mut StdRng) -> Arc<WorkerRegistry> {
    let registry = WorkerRegistry::new();
    let named = |models: &[&str]| models.iter().map(|model| ModelCard::new(*model)).collect();
    for (pool, (mode, role)) in POOLS.into_iter().enumerate() {
        for second in 0..2 {
            let cards = match rng.random_range(0..if second == 0 { 4 } else { 8 }) {
                0 | 1 => named(&[MODEL]),
                2 => named(&[OTHER]),
                3 if second == 0 => named(&[MODEL, OTHER]),
                3 => Vec::new(),
                _ => continue,
            };
            if second == 0 && rng.random_bool(0.35) {
                continue;
            }
            let worker = worker(2 * pool + second, mode, role, cards);
            let worker = if rng.random_bool(0.7) {
                worker.label("tier", "gold")
            } else {
                worker
            };
            registry
                .register(Arc::new(worker.build()))
                .expect("a free address");
        }
    }
    Arc::new(registry)
}

/// Bindings by plan, and whether each takes prompts of eight tokens and more alone. A document is
/// refused where a fact of the request would choose between a `single` plan and a pair's.
fn document(rng: &mut StdRng, generation: u64) -> PolicySpec {
    let plans: &[(&str, bool)] = [
        &[("single", false)][..],
        &[("single", true), ("single", false)],
        &[("pd-pair", false)],
        &[("pd-pair", true), ("pd-pair", false)],
        &[("pd-pair", false), ("single", false)],
        &[("pd-pair", true), ("pd-pair", false), ("single", false)],
        &[("epd", false)],
        &[("epd", false), ("single", false)],
        &[("epd", true), ("epd", false), ("single", false)],
    ][rng.random_range(0..9)];
    let model = if rng.random_bool(0.5) { MODEL } else { "*" };
    let gold = |own: bool| {
        if own {
            r#","labels":["tier=gold"]"#
        } else {
            ""
        }
    };
    let (single, pair) = (gold(rng.random_bool(0.3)), gold(rng.random_bool(0.3)));
    let bindings = plans.iter().map(|&(plan, sized)| {
        let size = if sized {
            r#","prompt_tokens":{"min":8}"#
        } else {
            ""
        };
        let sides = match plan {
            "single" => format!(r#""profile":"p","admission":"one"{single}"#),
            "pd-pair" => format!(
                r#""plan":"pd-pair","profile":{{"prefill":"p","decode":"p"}},"admission":"two"{pair}"#
            ),
            _ => format!(
                r#""plan":"epd","profile":{{"encode":"p","prefill":"p","decode":"p"}},"admission":"three"{pair}"#
            ),
        };
        format!(r#"{{"match":{{"model":"{model}"{size}}},{sides}}}"#)
    });
    let bindings = bindings.collect::<Vec<_>>().join(",");
    let limit = r#"[{"limit":1000000,"metrics":[{"name":"load.queued"}]}]"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},
            "view":{{"labels":["tier=gold"]}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{
                "one":{{"load_limits":{{"single":{limit}}}}},
                "two":{{"load_limits":{{"prefill":{limit},"decode":{limit}}}}},
                "three":{{"load_limits":{{"encode":{limit},"prefill":{limit},"decode":{limit}}}}}}},
            "bindings":[{bindings}]}}"#
    );
    serde_json::from_str(&text).expect("a policy document")
}

/// What a request lends and the gateway does not hand. No draw makes one.
const ALLOWED: [&str; 4] = [
    "a request that no binding places lends its list ahead of its refusal",
    "a token count of the HTTP pair router lends the prefills as a list of single requests",
    "a waiting request whose model's name became an alias lends the other model's list",
    "a request that finds no worker lends an empty list",
];

/// Random fleets under random documents, each pushed behind the last. Every request that a router
/// can reach and the document places is asked: the load limits count the workers of the lists they
/// lend. The registry then publishes each list anew, and the engine checks once with no request:
/// the load limits count the same workers, no more and no fewer.
#[tokio::test(start_paused = true)]
async fn a_load_limit_counts_the_same_workers_by_the_lists_handed_as_by_those_lent() {
    let (mut placed_at, mut wrong) = (BTreeMap::new(), Vec::new());
    for seed in 0..240 {
        let mut rng = StdRng::seed_from_u64(seed);
        let registry = fleet(&mut rng);
        let only = ROUTER_FAMILIES.get(rng.random_range(0..10));
        let only = only.map(|family| family.router.clone());
        let real = gateway(Arc::clone(&registry), only.as_ref());
        let probe = gateway(Arc::clone(&registry), only.as_ref());
        let first = document(&mut rng, 1);
        let ((engine, _feed), (judge, _)) = (hosted(&real, &first, 14), hosted(&probe, &first, 14));
        engine.set_lists(lists(&real, only.clone()));
        for generation in 1..4 {
            let mut spec = first.clone();
            if generation > 1 {
                spec = document(&mut rng, generation);
                let config = RouterConfig::default();
                for engine in [engine, judge] {
                    let next = config.hosted_policy(&spec, &config.stage_table(None));
                    engine
                        .apply(next.expect("a valid document"))
                        .expect("a later one");
                }
            }
            for _ in 0..8 {
                tokio::task::yield_now().await;
            }
            for model in [MODEL, OTHER, UNKNOWN_MODEL_ID] {
                for family in reached(&real, model) {
                    for (tokens, image) in [(1, false), (16, false), (1, true), (16, true)] {
                        let asked = Asked {
                            family,
                            model,
                            tokens,
                            image,
                        };
                        if (image && family != "epd") || !place(&probe, judge, asked) {
                            continue;
                        }
                        place(&real, engine, asked);
                        *placed_at.entry((family, image)).or_insert(0) += 1;
                    }
                }
            }
            let lent = counted(engine);
            registry.publish_again();
            engine.sweep(Instant::now());
            let fleet: Vec<_> = registry
                .get_all()
                .iter()
                .map(|worker| {
                    let of = worker.metadata();
                    (
                        worker.url().to_owned(),
                        of.spec.worker_type,
                        worker.model_id().to_owned(),
                    )
                })
                .collect();
            let case = format!("seed {seed}, {only:?}, {:?}, {fleet:?}", spec.bindings);
            let handed = counted(engine);
            if handed != lent {
                wrong.push(format!("{case}: handed {handed:?}, lent {lent:?}"));
            }
        }
    }
    let (count, first) = (wrong.len(), wrong.first());
    assert_eq!(first, None, "{count} draws; allowed alone: {ALLOWED:#?}");
    let kinds = placed_at.len();
    assert_eq!(kinds, 6, "each router placed requests: {placed_at:?}");
    assert!(
        placed_at.values().all(|placed| *placed > 10),
        "{placed_at:?}"
    );
}

/// Every gRPC pair is full. An HTTP decode is idle, and the one HTTP prefill lacks the label that the
/// document asks, so no request can take that decode.
#[tokio::test(start_paused = true)]
async fn an_idle_decode_whose_prefills_lack_the_label_gives_no_room_to_another_routers_pair() {
    use ConnectionMode::{Grpc, Http};
    use WorkerType::{Decode, Prefill};

    let registry = Arc::new(WorkerRegistry::new());
    let fleet = [
        (0, Http, Decode, true),
        (1, Grpc, Prefill, true),
        (2, Http, Prefill, false),
        (3, Grpc, Decode, true),
    ];
    for (at, mode, role, gold) in fleet {
        let mut worker = worker(at, mode, role, vec![ModelCard::new(MODEL)]);
        if gold {
            worker = worker.label("tier", "gold");
        }
        registry
            .register(Arc::new(worker.build()))
            .expect("a free address");
    }
    let gateway = gateway(Arc::clone(&registry), None);
    let limit = r#"[{"limit":4,"metrics":[{"name":"load.queued"},{"name":"sent.requests"}]}]"#;
    let document: PolicySpec = serde_json::from_str(&format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"*":{{"max_priority":100}}}},
            "view":{{"labels":["tier=gold"]}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{"batch":{{
                "load_limits":{{"prefill":{limit},"decode":{limit}}},
                "scheduler":{{"retry_after_s":{{"min":3,"max":3}},
                    "queues":[{{"priority":0,"size":8,"timeout_ms":60000}}]}}}}}},
            "bindings":[{{"match":{{"model":"*"}},"labels":["tier=gold"],"plan":"pd-pair",
                "profile":{{"prefill":"p","decode":"p"}},"admission":"batch"}}]}}"#
    ))
    .expect("a policy document");
    let (engine, _feed) = hosted(&gateway, &document, 4);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    assert_eq!(reached(&gateway, MODEL), ["grpc-pair"]);
    let policies = policies(&gateway);
    let hold = placement::RequestHold::default();
    let snapshot = registry.get_canonical_routing_snapshot(MODEL);
    let pairs = snapshot.pd_pairs(PdWire::Grpc, policies.pd_pairing_mode());
    let inputs = PlacementInputs {
        hold: Some(&hold),
        ..Default::default()
    };
    let stated = Stated::nothing;
    let asked = placement::select_pair(
        &registry, policies, MODEL, &pairs, None, None, inputs, stated, None,
    );
    assert!(asked.is_err(), "the gRPC decode is full");
    drop((snapshot, pairs));
    let mut wait = Box::pin(placement::turn(hold, policies).expect("it waits"));

    engine.set_lists(lists(&gateway, None));
    registry.publish_again();
    for _ in 0..2 {
        engine.sweep(Instant::now());
        let mut cx = Context::from_waker(Waker::noop());
        assert!(wait.as_mut().poll(&mut cx).is_pending(), "it waits on");
    }
    let counted: Vec<_> = counted(engine).into_values().collect();
    assert_eq!(counted, [(1, 8), (1, 2)], "the gRPC decode and prefill");
}

/// `m` loses its last worker while requests wait, and a full worker of another model takes the name
/// over as an alias. One request has a turn with nothing booked, and brings that model's list.
#[tokio::test(start_paused = true)]
async fn a_name_taken_over_as_an_alias_turns_one_waiting_request_and_not_all() {
    let registry = Arc::new(WorkerRegistry::new());
    let single = |at, card| {
        let worker = worker(at, ConnectionMode::Http, WorkerType::Regular, vec![card]);
        registry
            .register(Arc::new(worker.build()))
            .expect("a free address")
    };
    let own = single(1, ModelCard::new(MODEL));
    let gateway = gateway(Arc::clone(&registry), None);
    let document: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{"*":{"max_priority":100}},
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{
                "load_limits":{"single":[{"limit":1,
                    "metrics":[{"name":"load.queued"},{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":3,"max":3},
                    "queues":[{"priority":0,"size":8,"timeout_ms":60000}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    )
    .expect("a policy document");
    let (engine, _feed) = hosted(&gateway, &document, 3);
    for _ in 0..8 {
        tokio::task::yield_now().await;
    }
    let policies = policies(&gateway);
    let ask = |hold: &placement::RequestHold| {
        let inputs = PlacementInputs {
            hold: Some(hold),
            ..Default::default()
        };
        let (pool, stated) = (RoutingPool::HttpRegular, Stated::nothing);
        placement::select_single(&registry, policies, MODEL, pool, None, inputs, stated).is_ok()
    };
    let mut waits: Vec<Pin<Box<dyn Future<Output = _>>>> = Vec::new();
    for _ in 0..4 {
        let hold = placement::RequestHold::default();
        assert!(!ask(&hold), "the worker is full");
        waits.push(Box::pin(placement::turn(hold, policies).expect("it waits")));
    }
    engine.set_lists(lists(&gateway, None));
    registry.remove(&own).expect("the last worker of the model");
    single(2, ModelCard::new(OTHER).with_alias(MODEL));

    let mut turned = Vec::new();
    for check in ["the first", "the second"] {
        engine.sweep(Instant::now());
        let mut cx = Context::from_waker(Waker::noop());
        waits.retain_mut(|wait| match wait.as_mut().poll(&mut cx) {
            Poll::Pending => true,
            Poll::Ready(turn) => {
                turned.push(turn.expect("a turn"));
                false
            }
        });
        assert_eq!(turned.len(), 1, "{check} check");
        ask(&turned[0]);
    }
}
