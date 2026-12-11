//! The draw of a router family beside a family that can serve no request.
//! Such a family has a pool with no ready worker, and each of its requests
//! uses that pool. It takes no request of a named model. The other
//! families keep their weights. If no family is left, the weights do not
//! change.

use std::collections::BTreeSet;

use axum::http::StatusCode;
use openai_protocol::{model_card::ModelCard, worker::WorkerStatus};
use smg_worker::{
    health::circuit_breaker::CircuitBreakerConfig,
    identity::basic::{RuntimeType, WorkerType},
    runtime::StallReason,
};

use super::{
    labelled_draw::{drawn, igw, Named, BOTH, HELD_TO_GOLD, MODEL},
    tests::{answered_by, test_tenant_meta},
    *,
};
use crate::routers::{factory::router_ids, grpc::backend_client::BasicWorkerBuilder};

/// The state of a worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Ready,
    NotReady,
    Pending,
    Stalled,
    Overloaded,
    CircuitOpen,
}

/// A worker: its wire, its role and its state.
type Member = (ConnectionMode, WorkerType, State);

const HTTP: ConnectionMode = ConnectionMode::Http;
const GRPC: ConnectionMode = ConnectionMode::Grpc;

/// The five families, by the names that their routers answer.
const FAMILIES: [(RouterId, &str); 5] = [
    (router_ids::GRPC_EPD, "epd"),
    (router_ids::GRPC_PD, "grpc-pair"),
    (router_ids::HTTP_PD, "pair"),
    (router_ids::GRPC_REGULAR, "grpc"),
    (router_ids::HTTP_REGULAR, "http"),
];

/// A fleet of workers of [`MODEL`], and the gateway that serves it.
#[derive(Default)]
struct Fleet<'a> {
    workers: &'a [Member],
    /// The indexes of the workers that carry `tier=gold`.
    gold: &'a [usize],
    /// The indexes of the workers that run vLLM. The others run SGLang.
    vllm: &'a [usize],
    /// The policy spec of the gateway's engine, if it has one.
    spec: Option<&'a str>,
    /// The families whose routers are not mounted.
    unmounted: &'a [&'static str],
}

impl Fleet<'_> {
    /// A gateway in IGW mode, with the routers of the families, each named
    /// for its family, behind a default router named `fallback`.
    fn gateway(&self) -> Gateway {
        let registry = Arc::new(WorkerRegistry::new());
        for (at, &(wire, role, state)) in self.workers.iter().enumerate() {
            let status = match state {
                State::NotReady => WorkerStatus::NotReady,
                State::Pending => WorkerStatus::Pending,
                _ => WorkerStatus::Ready,
            };
            let runtime = if self.vllm.contains(&at) {
                RuntimeType::Vllm
            } else {
                RuntimeType::Sglang
            };
            let url = format!("http://worker-{at}:8000");
            let worker = BasicWorkerBuilder::new(&url)
                .connection_mode(wire)
                .worker_type(role)
                .runtime_type(runtime)
                .model(ModelCard::new(MODEL))
                .circuit_breaker_config(CircuitBreakerConfig::default())
                .status(status);
            let worker = if self.gold.contains(&at) {
                worker.label("tier", "gold")
            } else {
                worker
            };
            registry.register(Arc::new(worker.build())).unwrap();
            let worker = registry.get_by_url(&url).unwrap();
            match state {
                State::Stalled => {
                    worker.set_stall(Some(StallReason::Unreachable));
                }
                State::Overloaded => {
                    worker.set_overloaded(true);
                }
                State::CircuitOpen => {
                    for _ in 0..CircuitBreakerConfig::default().failure_threshold {
                        worker.record_circuit_breaker_outcome(false);
                    }
                }
                State::Ready | State::NotReady | State::Pending => {}
            }
            // Each veto keeps the worker out of a first selection.
            assert_eq!(worker.is_available(), state == State::Ready, "{state:?}");
        }
        let gateway = igw(registry, self.spec);
        for (id, name) in FAMILIES {
            if !self.unmounted.contains(&name) {
                gateway.register_router(id, Arc::new(Named(name)));
            }
        }
        gateway
    }
}

/// A gateway over `workers`, with no label and no engine.
fn gateway(workers: &[Member]) -> Gateway {
    Fleet {
        workers,
        ..Fleet::default()
    }
    .gateway()
}

/// The families that the draws for [`MODEL`] name, over `workers`.
fn families(workers: &[Member]) -> BTreeSet<&'static str> {
    drawn(&gateway(workers), Some(MODEL)).0
}

/// The fleet of #8379: an HTTP worker that is not ready and a ready gRPC
/// worker. By registered workers alone, the HTTP family takes half of the
/// requests and refuses them with a 503. Now the gRPC family takes all of
/// them.
///
/// A worker that is not ready, or pending, can serve no request. A pair
/// family with no ready prefill worker, or no ready decode worker, can
/// serve no request. The EPD family is the same.
#[test]
fn a_family_with_no_ready_worker_takes_no_request() {
    use State::{NotReady, Pending, Ready};
    use WorkerType::{Decode, Encode, Prefill, Regular};
    for (workers, expected) in [
        (
            &[(HTTP, Regular, NotReady), (GRPC, Regular, Ready)][..],
            "grpc",
        ),
        (&[(HTTP, Regular, Pending), (GRPC, Regular, Ready)], "grpc"),
        (&[(HTTP, Regular, Ready), (GRPC, Regular, NotReady)], "http"),
        (
            &[
                (HTTP, Prefill, NotReady),
                (HTTP, Decode, Ready),
                (GRPC, Regular, Ready),
            ],
            "grpc",
        ),
        (
            &[
                (HTTP, Prefill, Ready),
                (HTTP, Decode, NotReady),
                (GRPC, Regular, Ready),
            ],
            "grpc",
        ),
        (
            &[
                (GRPC, Prefill, NotReady),
                (GRPC, Decode, Ready),
                (HTTP, Regular, Ready),
            ],
            "http",
        ),
        (
            &[
                (GRPC, Encode, Ready),
                (GRPC, Prefill, Ready),
                (GRPC, Decode, NotReady),
                (HTTP, Regular, Ready),
            ],
            "http",
        ),
    ] {
        assert_eq!(families(workers), BTreeSet::from([expected]), "{workers:?}");
    }
}

/// The families that are left keep their weights. They are not weighed by
/// their ready workers.
///
/// 3 ready HTTP workers. 3 gRPC workers, of which 1 is ready. An HTTP pair
/// family with no ready prefill worker and 5 decode workers. HTTP and gRPC
/// take half each: 1,024 of 2,048. By the ready workers, HTTP would take 3
/// of 4: 1,536. By registered workers alone, the pair family takes half,
/// and HTTP takes 1 of 4.
#[test]
fn the_families_that_are_left_keep_their_weights() {
    use State::{NotReady, Ready};
    use WorkerType::{Decode, Prefill, Regular};
    let mut workers = vec![(HTTP, Regular, Ready); 3];
    workers.extend([
        (GRPC, Regular, Ready),
        (GRPC, Regular, NotReady),
        (GRPC, Regular, NotReady),
    ]);
    workers.push((HTTP, Prefill, NotReady));
    workers.extend([(HTTP, Decode, Ready); 5]);
    let (names, http) = drawn(&gateway(&workers), Some(MODEL));
    assert_eq!(names, BTreeSet::from(BOTH));
    // Half of 2,048 within nine standard deviations.
    assert!((820..=1228).contains(&http), "{http} of 2,048");
}

/// A stalled, overloaded or circuit-open worker is ready, so its family
/// keeps its weight.
#[test]
fn a_family_with_a_vetoed_ready_worker_keeps_its_weight() {
    for state in [State::Stalled, State::Overloaded, State::CircuitOpen] {
        let workers = [
            (HTTP, WorkerType::Regular, State::Ready),
            (GRPC, WorkerType::Regular, state),
        ];
        assert_eq!(families(&workers), BTreeSet::from(BOTH), "{state:?}");
    }
}

/// A request without media uses no encode worker. So an EPD family whose
/// encode workers are not ready keeps its weight: its pair serves text.
#[test]
fn an_epd_family_with_no_ready_encode_worker_keeps_its_weight() {
    use State::{NotReady, Ready};
    use WorkerType::{Decode, Encode, Prefill, Regular};
    let workers = [
        (GRPC, Encode, NotReady),
        (GRPC, Prefill, Ready),
        (GRPC, Decode, Ready),
        (HTTP, Regular, Ready),
    ];
    assert_eq!(families(&workers), BTreeSet::from(["epd", "http"]));
}

/// If no family has a ready worker, the weights do not change. A router of
/// the model refuses the request, not the default router.
#[test]
fn a_fleet_with_no_ready_worker_keeps_the_weights() {
    let workers = [
        (HTTP, WorkerType::Regular, State::NotReady),
        (GRPC, WorkerType::Regular, State::NotReady),
    ];
    assert_eq!(families(&workers), BTreeSet::from(BOTH));
}

/// A request that names no model, such as a cancel, keeps the weights.
#[test]
fn a_request_that_names_no_model_keeps_the_weights() {
    let workers = [
        (HTTP, WorkerType::Regular, State::NotReady),
        (GRPC, WorkerType::Regular, State::Ready),
    ];
    let (names, _) = drawn(&gateway(&workers), None);
    assert_eq!(names, BTreeSet::from(BOTH));
}

/// Under a binding that lists labels, the draw drops a family after it
/// weighs the families by their labelled workers. The labelled count reads
/// no health, so by it alone a family whose labelled worker is not ready
/// takes half of the requests.
///
/// The families that are left keep their labelled weights: 1 HTTP and 2
/// gRPC labelled workers, of which 1 is ready on each side. HTTP takes 1 of
/// 3: 683 of 2,048. By their pools' sizes, HTTP would take 2 of 3. By the
/// ready workers, it would take half.
#[test]
fn under_a_labelled_binding_a_family_with_no_ready_worker_takes_no_request() {
    use State::{NotReady, Ready};
    use WorkerType::Regular;
    let held = Fleet {
        workers: &[(HTTP, Regular, NotReady), (GRPC, Regular, Ready)],
        gold: &[0, 1],
        spec: Some(HELD_TO_GOLD),
        ..Fleet::default()
    };
    assert_eq!(
        drawn(&held.gateway(), Some(MODEL)).0,
        BTreeSet::from(["grpc"])
    );

    let held = Fleet {
        workers: &[
            (HTTP, Regular, Ready),
            (HTTP, Regular, NotReady),
            (HTTP, Regular, NotReady),
            (HTTP, Regular, NotReady),
            (GRPC, Regular, Ready),
            (GRPC, Regular, NotReady),
        ],
        gold: &[0, 4, 5],
        spec: Some(HELD_TO_GOLD),
        ..Fleet::default()
    };
    let (names, http) = drawn(&held.gateway(), Some(MODEL));
    assert_eq!(names, BTreeSet::from(BOTH));
    // 1 of 3 of 2,048 within nine standard deviations.
    assert!((491..=875).contains(&http), "{http} of 2,048");
}

/// The adapter draw counts only SGLang gRPC workers. A family with no ready
/// one takes no adapter request, also beside a ready vLLM worker.
#[test]
fn the_adapter_draw_takes_no_family_with_no_ready_worker() {
    use State::{NotReady, Ready};
    use WorkerType::{Decode, Prefill, Regular};
    let fleet = Fleet {
        workers: &[
            (GRPC, Regular, NotReady),
            (GRPC, Regular, Ready),
            (GRPC, Prefill, Ready),
            (GRPC, Decode, Ready),
        ],
        vllm: &[1],
        ..Fleet::default()
    };
    let gateway = fleet.gateway();
    for _ in 0..256 {
        let router = gateway.select_lora_router(MODEL).expect("a router");
        assert_eq!(router.router_type(), "grpc-pair");
    }
}

/// The routers that 64 decisions for [`MODEL`] go to, by their names.
async fn decided_by(gateway: &Gateway) -> BTreeSet<String> {
    let meta = test_tenant_meta();
    let mut names = BTreeSet::new();
    for _ in 0..64 {
        let body = serde_json::from_value(serde_json::json!({
            "model": MODEL, "input": "evidence",
            "questions": [{"type": "predicate", "instructions": "Is it evidence?"}]
        }))
        .unwrap();
        let answer = gateway.route_decisions(None, &meta, body, MODEL).await;
        let (status, name) = answered_by(answer).await;
        assert_eq!(status, StatusCode::OK);
        names.insert(name);
    }
    names
}

/// The decisions draw counts the HTTP regular workers and the SGLang gRPC
/// regular workers. A family with no ready one takes no decision, also
/// beside a ready vLLM worker.
///
/// A family whose router is not mounted is not left. So beside it, a
/// family with no ready worker still takes the decisions, and its router
/// refuses them.
#[tokio::test]
async fn the_decisions_draw_takes_no_family_with_no_ready_worker() {
    use State::{NotReady, Ready};
    use WorkerType::Regular;
    let grpc = Fleet {
        workers: &[(HTTP, Regular, NotReady), (GRPC, Regular, Ready)],
        ..Fleet::default()
    };
    let http = Fleet {
        workers: &[
            (HTTP, Regular, Ready),
            (GRPC, Regular, NotReady),
            (GRPC, Regular, Ready),
        ],
        vllm: &[2],
        ..Fleet::default()
    };
    let unmounted = Fleet {
        workers: &[(HTTP, Regular, Ready), (GRPC, Regular, NotReady)],
        unmounted: &["http"],
        ..Fleet::default()
    };
    for (fleet, expected) in [(grpc, "grpc"), (http, "http"), (unmounted, "grpc")] {
        let decided = decided_by(&fleet.gateway()).await;
        assert_eq!(
            decided,
            BTreeSet::from([expected.to_string()]),
            "{expected}"
        );
    }
}

/// The routers that 64 token counts for [`MODEL`] go to, by their names.
async fn counted_by(gateway: &Gateway) -> BTreeSet<String> {
    let meta = test_tenant_meta();
    let mut names = BTreeSet::new();
    for _ in 0..64 {
        let body = serde_json::from_value(serde_json::json!({
            "model": MODEL, "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        let answer = gateway
            .route_messages_count_tokens(None, &meta, body, MODEL)
            .await;
        let (status, name) = answered_by(answer).await;
        assert_eq!(status, StatusCode::OK);
        names.insert(name);
    }
    names
}

/// An HTTP family sends a token count to a worker, so one with no ready
/// worker takes no count. A pair family needs a ready prefill worker
/// only. A gRPC family counts with its tokenizer, so it keeps its weight
/// while its workers are not ready.
#[tokio::test]
async fn the_count_draw_takes_no_http_family_with_no_ready_worker() {
    use State::{NotReady, Ready};
    use WorkerType::{Decode, Prefill, Regular};
    let cases: [(&[Member], &[&str]); 4] = [
        (
            &[(HTTP, Regular, NotReady), (GRPC, Regular, Ready)],
            &["grpc"],
        ),
        (
            &[
                (HTTP, Prefill, NotReady),
                (HTTP, Decode, Ready),
                (GRPC, Regular, Ready),
            ],
            &["grpc"],
        ),
        (
            &[
                (HTTP, Prefill, Ready),
                (HTTP, Decode, NotReady),
                (GRPC, Regular, Ready),
            ],
            &["grpc", "pair"],
        ),
        (
            &[(HTTP, Regular, Ready), (GRPC, Regular, NotReady)],
            &["grpc", "http"],
        ),
    ];
    for (workers, expected) in cases {
        let counted = counted_by(&gateway(workers)).await;
        let expected: BTreeSet<String> = expected.iter().map(|name| name.to_string()).collect();
        assert_eq!(counted, expected, "{workers:?}");
    }
}
