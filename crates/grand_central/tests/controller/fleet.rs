//! End-to-end tests with the binary's controller on ephemeral ports, mock engines and
//! the generated client in one process. Cases in `fleet_cases/` share these helpers.
//! Each case has an outer timeout and named bounds on individual waits.
//!
//! The controller updates health, load and KV state. The harness observes engines
//! independently for comparison.

#[expect(
    dead_code,
    reason = "this binary's engines run on runtimes of their own; the engine served on the test's runtime is the load path's"
)]
#[path = "../common/engines.rs"]
mod engines;
#[path = "../common/fleet.rs"]
mod fleet;
#[cfg(feature = "wasm")]
#[expect(
    dead_code,
    reason = "this binary serves the plugin in its honest behaviour and reads nothing it was sent"
)]
#[expect(
    clippy::expect_used,
    reason = "the served plugin runs inside the case; a failure there is the case's failure"
)]
#[path = "../support/grpc_plugin.rs"]
mod grpc_plugin;
#[expect(dead_code, reason = "this binary reads no admin page")]
#[path = "../common/net.rs"]
mod net;
#[path = "../common/pair.rs"]
mod pair;
#[expect(
    dead_code,
    reason = "this binary takes the folder of a case's lease file; the other helpers are the replicas cases'"
)]
#[expect(
    clippy::expect_used,
    reason = "the replicas cases' helpers run inside a case; a failure there is the case's failure"
)]
#[path = "../common/replicas.rs"]
mod replicas;
#[cfg(feature = "wasm")]
#[expect(
    dead_code,
    reason = "this binary loads the record guest in its honest mode and nothing else of the module"
)]
#[expect(
    clippy::expect_used,
    reason = "the guest's assembly runs inside the case; a failure there is the case's failure"
)]
#[path = "../support/wasm_guest.rs"]
mod wasm_guest;

use std::time::{Duration, Instant};

#[cfg(feature = "wasm")]
use fleet::PROBE_INTERVAL;
use fleet::{within, Harness, Shape, GATEWAY, POLL_INTERVAL, ROOM};
use openai_protocol::worker::RuntimeType;
use smg_grand_central::{
    engine::Role,
    service::{
        client::{self, Answer, Link},
        proto::{
            busy, decision::Outcome, identity::Form, released, DecideRequest, Decision, Identity,
            Lease, Released, RequestFacts,
        },
    },
};
use tonic::{transport::Endpoint, Code};

#[path = "fleet_cases/clients.rs"]
mod clients;
#[path = "fleet_cases/pair_plan.rs"]
mod pair_plan;
#[path = "fleet_cases/routing.rs"]
mod routing;
#[path = "fleet_cases/takeover.rs"]
mod takeover;
#[path = "fleet_cases/watch.rs"]
mod watch;
#[path = "fleet_cases/wire.rs"]
mod wire;

const MODEL: &str = "fleet-model";

/// The model of the engines whose load reports count resident tokens.
const COUNTED: &str = "fleet-counted-model";

const SIZED: &str = "fleet-sized-model";

const FLEET: [Shape; 10] = [
    Shape {
        model: MODEL,
        role: Role::Single,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: MODEL,
        role: Role::Single,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: MODEL,
        role: Role::Single,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: MODEL,
        role: Role::Single,
        ranks: 1,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: MODEL,
        role: Role::Single,
        ranks: 2,
        runtime: RuntimeType::Vllm,
    },
    Shape {
        model: COUNTED,
        role: Role::Single,
        ranks: 1,
        runtime: RuntimeType::TokenSpeed,
    },
    Shape {
        model: COUNTED,
        role: Role::Single,
        ranks: 1,
        runtime: RuntimeType::TokenSpeed,
    },
    Shape {
        model: SIZED,
        role: Role::Prefill,
        ranks: 1,
        runtime: RuntimeType::TokenSpeed,
    },
    Shape {
        model: SIZED,
        role: Role::Prefill,
        ranks: 1,
        runtime: RuntimeType::TokenSpeed,
    },
    Shape {
        model: SIZED,
        role: Role::Prefill,
        ranks: 1,
        runtime: RuntimeType::TokenSpeed,
    },
];

/// The requests the case holds on one engine.
const HELD: u32 = 3;

/// An omitted budget means no time remains.
fn ask(id: &[u8]) -> DecideRequest {
    let mut decide_request = DecideRequest::default();
    decide_request.request_id = id.to_vec();
    decide_request.facts = Some({
        let mut request_facts = RequestFacts::default();
        MODEL.clone_into(&mut request_facts.model);
        request_facts.budget_micros = 5_000_000;
        request_facts
    });
    decide_request.constraints = None;
    decide_request.again = false;
    decide_request
}

/// The asks an assertion makes where one draw could hide what it reads.
const ASKS: u64 = 64;

/// A pick's first target: the row of the fleet it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Picked {
    engine: usize,
    rank: u16,
    /// The row's id, as a retry names it.
    id: u64,
}

fn nth(run: &str, n: u64) -> DecideRequest {
    let mut ask = ask(format!("{run}-{n}").as_bytes());
    if let Some(facts) = &mut ask.facts {
        facts.seed = n;
    }
    ask
}

/// Decisions and pool reads use the monitor's snapshot. Wait for samples at or after
/// `since` on every registered rank of the selected engines.
async fn monitored(
    harness: &Harness,
    engines: &[usize],
    since: Instant,
) -> Result<Duration, String> {
    within(
        "the load monitor polls each engine again",
        POLL_INTERVAL + ROOM,
        || harness.monitored(engines, since),
    )
    .await
}

fn keyed(mut ask: DecideRequest, key: u64) -> DecideRequest {
    if let Some(facts) = &mut ask.facts {
        facts.session_key = Some({
            let mut identity = Identity::default();
            identity.form = Some(Form::Hash(key));
            identity
        });
    }
    ask
}

/// The contract uses FNV-1a over the key bytes and maps zero to one.
fn print_of(key: &str) -> u64 {
    let print = key.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |print, byte| {
        (print ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    print.max(1)
}

/// The single-phase session formula scopes the key fingerprint to the model.
fn session_of(key: &str, model: &str) -> u64 {
    const MIX: u64 = 0x9e37_79b9_7f4a_7c15;
    let scope = print_of(model) ^ MIX;
    let mut value = print_of(key) ^ scope.wrapping_mul(MIX);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^= value >> 31;
    value.max(1)
}

fn for_model(mut ask: DecideRequest, model: &str) -> DecideRequest {
    if let Some(facts) = &mut ask.facts {
        model.clone_into(&mut facts.model);
    }
    ask
}

/// The caller keeps or releases the leases. Each must name a session exactly when
/// the request states a routing key.
async fn leased(harness: &mut Harness, ask: DecideRequest) -> Result<(Picked, Vec<u64>), String> {
    let keyed = ask
        .facts
        .as_ref()
        .is_some_and(|facts| facts.session_key.is_some());
    let answer = answered(harness, ask).await;
    let Ok(Answer::Decision(
        Decision {
            leases,
            outcome: Some(Outcome::Pick(pick)),
            ..
        },
        _,
    )) = &answer
    else {
        return Err(format!("no pick: {answer:?}"));
    };
    if let Some(lease) = leases
        .iter()
        .find(|lease| (lease.session_key != 0) != keyed)
    {
        return Err(format!(
            "a lease names a session where its ask states a key, and there alone: {lease:?}"
        ));
    }
    let leases = leases.iter().map(|lease| lease.id).collect();
    let target = pick.targets.first().ok_or("a pick with no target")?;
    Ok((row_of(harness, target.id, target.dp_rank)?, leases))
}

const AGAIN: Duration = Duration::from_millis(25);

/// Loss of leadership or a new term can end the session. The gateway reopens it.
fn ended(error: &client::Error) -> bool {
    matches!(error, client::Error::Status(status) if status.code() == Code::Aborted)
}

/// A busy lease store can delay renewal past the deadline, suspending leadership
/// until a timely renewal. Like a gateway, retry `NotLeader` within `ROOM` for file
/// elections. Self-leading cases count sends, so ask only once.
async fn answered(harness: &mut Harness, ask: DecideRequest) -> Result<Answer, client::Error> {
    let began = Instant::now();
    loop {
        match harness.client().decide(ask.clone()).await {
            Ok(Answer::Busy(busy))
                if harness.elects()
                    && busy.reason() == busy::Reason::NotLeader
                    && began.elapsed() < ROOM =>
            {
                tokio::time::sleep(AGAIN).await;
            }
            answer => return answer,
        }
    }
}

/// `left` is the gateway's expected lease count in the store after release.
async fn given_up(harness: &mut Harness, leases: &[u64], left: usize) -> Result<(), String> {
    for &lease in leases {
        let released = {
            let mut built = Released::default();
            built.what = Some(released::What::LeaseId(lease));
            built.reason = released::Reason::ClientGone.into();
            built
        };
        let reported = match harness.client().released(released).await {
            // Missing the renewal deadline can end sessions between reports.
            // Box the large redial future so it doesn't inflate every pick.
            Err(error) if harness.elects() && ended(&error) => {
                Box::pin(harness.redial()).await?;
                harness.client().released(released).await
            }
            reported => reported,
        };
        reported.map_err(|status| format!("a lease is not given up: {status:?}"))?;
    }
    // The session processes reports asynchronously. Poll every millisecond here
    // because the harness's 25 ms interval would apply to each pick.
    let gone = async {
        while harness.leases(GATEWAY) != left {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    };
    tokio::time::timeout(ROOM, gone)
        .await
        .map_err(|_| format!("the leases given up leave the store's file: not within {ROOM:?}"))
}

/// A lease counts as an in-flight request on its worker. Restore the gateway's lease
/// count before the next ask so count-based assertions see no extra work.
async fn picked(harness: &mut Harness, ask: DecideRequest) -> Result<Picked, String> {
    let before = harness.leases(GATEWAY);
    let (row, leases) = leased(harness, ask).await?;
    given_up(harness, &leases, before).await?;
    Ok(row)
}

/// Dispatch keeps the row booked until the caller releases the lease.
async fn kept(harness: &mut Harness, ask: DecideRequest) -> Result<(Picked, u64), String> {
    let (row, leases) = leased(harness, ask).await?;
    let &[lease] = leases.as_slice() else {
        return Err(format!("a pick to keep carries one lease: {leases:?}"));
    };
    harness.dispatch(lease).await?;
    Ok((row, lease))
}

fn row_of(harness: &Harness, id: u64, dp_rank: u32) -> Result<Picked, String> {
    match harness.named(id) {
        Some((engine, rank)) if dp_rank == u32::from(rank) => Ok(Picked { engine, rank, id }),
        _ => Err(format!(
            "a target that is no row of the fleet: {id} at rank {dp_rank}"
        )),
    }
}

/// The whole case's bound: its waits sum to seconds on an idle host.
const CASE: Duration = Duration::from_secs(180);

/// Ready workers under a controller that leads itself.
async fn linked_fleet(gateway: &str, workers: usize) -> Result<(Harness, Link), String> {
    let mut harness = Harness::start().await?;
    harness.apply("round_robin")?;
    linked(harness, gateway, workers).await
}

/// Connect after the workers are healthy, even if the harness has no spec.
async fn linked(
    mut harness: Harness,
    gateway: &str,
    workers: usize,
) -> Result<(Harness, Link), String> {
    harness.register(&FLEET[..workers]).await?;
    harness.feed();
    within("the workers are ready", ROOM, || {
        harness
            .pool(MODEL, Role::Single)
            .is_ok_and(|pool| pool.len() == workers && pool.iter().all(|row| row.healthy))
    })
    .await?;
    let endpoint = Endpoint::from_shared(format!("http://{}", harness.gateway()))
        .map_err(|error| error.to_string())?;
    let link = Box::pin(Link::connect(endpoint, gateway))
        .await
        .map_err(|error| error.to_string())?;
    Ok((harness, link))
}

async fn linked_pick(link: &Link, request: DecideRequest) -> Result<Lease, String> {
    let answer = link.ask(request, ROOM).await;
    let Ok((
        Decision {
            leases,
            outcome: Some(Outcome::Pick(_)),
            ..
        },
        _,
    )) = answer
    else {
        return Err(format!("no pick: {answer:?}"));
    };
    let [lease] = leases.as_slice() else {
        return Err(format!("a pick with the wrong leases: {leases:?}"));
    };
    Ok(*lease)
}

#[cfg(feature = "wasm")]
mod hosted {
    use std::{collections::HashSet, sync::Arc};

    use smg_grand_central::{
        engine::{Candidate, Scorer, TieBand},
        plugins::{
            grpc::{self, GrpcPluginSpec, GrpcScorer, Transport},
            shared::OpenDecisions,
            wasm::{self, PluginSpec, WasmScorer},
        },
        stages::{Lifecycle, StageRegistry},
    };

    use super::{
        for_model, given_up, grpc_plugin::TestPlugin, kept, nth, picked, wasm_guest, within,
        Harness, Role, Shape, ASKS, CASE, COUNTED, FLEET, MODEL, POLL_INTERVAL, PROBE_INTERVAL,
        ROOM,
    };

    const SERVED: &str = "fleet-served-model";

    const GUEST: &str = "fewest-in-flight";

    const REMOTE: &str = "fewest-in-flight-served";

    const NAMESPACED: &str = "of-namespace";

    /// A scheduling delay can exhaust the guest's wall-clock init budget or make a plugin
    /// stage step aside. Retry the load or the round of asks in that case.
    const TRIES: u64 = 10;

    /// Stock stages see the namespace only through block hashes folded by the gateway.
    /// This scorer reads the namespace seed directly.
    #[derive(Debug)]
    struct OfNamespace;

    impl Lifecycle for OfNamespace {}

    impl Scorer for OfNamespace {
        fn name(&self) -> &'static str {
            NAMESPACED
        }

        fn score(
            &self,
            facts: &smg_grand_central::engine::RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            out: &mut [f32],
        ) -> TieBand {
            let rows = out.len().max(1);
            let turn = usize::try_from(facts.namespace_seed).map_or(0, |seed| seed % rows);
            for (place, score) in out.iter_mut().enumerate() {
                *score = if place == turn { 1.0 } else { 0.0 };
            }
            TieBand::NORMALIZED
        }
    }

    fn document() -> String {
        format!(
            r#"{{ "apiVersion": "smg.policy/v1",
  "profiles": {{
    "namespaced": {{ "filter": ["healthy"], "score": ["{NAMESPACED}"], "pick": "best" }},
    "guest": {{ "filter": ["healthy"], "score": ["{GUEST}"], "pick": "best" }},
    "served": {{ "filter": ["healthy"], "score": ["{REMOTE}"], "pick": "best" }}
  }},
  "bindings": [
    {{ "match": {{ "model": "{COUNTED}" }}, "profile": "guest" }},
    {{ "match": {{ "model": "{SERVED}" }}, "profile": "served" }},
    {{ "profile": "namespaced" }}
  ] }}"#
        )
    }

    fn ranks(shapes: &[Shape], model: &str) -> usize {
        shapes
            .iter()
            .filter(|shape| shape.model == model)
            .map(|shape| usize::from(shape.ranks))
            .sum()
    }

    /// Both plugins score by requests in flight. Count only calls the plugin answered,
    /// using the first ask to set the expected count per decision for this round.
    /// A cold thread or scheduling delay can make the stage step aside and tie all rows.
    /// Retry incomplete rounds, but check the final round even if incomplete.
    async fn passes_over_a_held_row(
        harness: &mut Harness,
        model: &str,
        answered: impl Fn() -> u64,
    ) -> Result<(), String> {
        let (held, lease) = kept(harness, for_model(nth(model, 0), model)).await?;
        let mut round = 0;
        let (each, calls, named) = loop {
            round += 1;
            let before = answered();
            let mut each = 0;
            let mut named = false;
            for n in 0..ASKS {
                let ask = for_model(nth(model, round * ASKS + n), model);
                named |= picked(harness, ask).await? == held;
                if n == 0 {
                    each = answered() - before;
                }
            }
            let calls = answered() - before;
            if (each != 0 && calls == each * ASKS) || round == TRIES {
                break (each, calls, named);
            }
        };
        given_up(harness, &[lease], 0).await?;
        if each == 0 || calls != each * ASKS {
            return Err(format!(
                "the plugin answered {calls} calls over the {ASKS} asks of its last round of {TRIES}, {each} at the first"
            ));
        }
        if named {
            return Err("an ask named the row that holds a lease".to_owned());
        }
        Ok(())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_hosts_own_stages_decide_over_the_fleet() {
        let case = async {
            // As in a host build, share one open decision count across both runtimes
            // and register both plugins before binding the controller.
            let open = OpenDecisions::new();
            let runtime = Arc::new(wasm::Runtime::new(&open).expect("a runtime"));
            let mut spec = PluginSpec::new(GUEST, wasm_guest::record_guest());
            spec.config = vec![wasm_guest::mode::LEAST_IN_FLIGHT];
            // Give both plugins the ask's budget. A scheduling delay past the default
            // budget would count as a plugin failure.
            spec.budget_micros = 5_000_000;
            // The guest adds to its counters by id: each id has a name.
            spec.metrics = (0..=wasm_guest::counter::PICK_RANDOM)
                .map(|id| format!("counter-{id}"))
                .collect();
            let mut load = wasm::Plugin::load(&runtime, spec.clone());
            for _ in 1..TRIES {
                if load.is_ok() {
                    break;
                }
                load = wasm::Plugin::load(&runtime, spec.clone());
            }
            let guest = load.expect("the guest loads");

            let plugin = TestPlugin::serve();
            let runtime = grpc::Runtime::new(&open).expect("a runtime");
            let socket = Transport::Unix {
                path: plugin.socket.clone(),
                peer_uid: None,
            };
            let mut spec = GrpcPluginSpec::new(REMOTE, socket);
            // Allow extra time for connect and hello on a busy host.
            spec.connect_micros = 5_000_000;
            spec.budget_micros = 5_000_000;
            let served = grpc::Plugin::load(&runtime, spec).expect("the served plugin loads");

            let mut catalog = StageRegistry::builtin();
            catalog
                .scorer(NAMESPACED, || Box::new(OfNamespace))
                .expect("a free name");
            let bound = Arc::clone(&guest);
            catalog
                .scorer(guest.name(), move || {
                    Box::new(WasmScorer::new(bound.bind(), None))
                })
                .expect("a free name");
            let bound = Arc::clone(&served);
            catalog
                .scorer(served.name(), move || {
                    Box::new(GrpcScorer::new(bound.bind(), None))
                })
                .expect("a free name");
            let dir = tempfile::tempdir().expect("a temp dir");
            let file = dir.path().join("policy.json");
            std::fs::write(&file, document()).expect("the document's file");
            let mut harness = Harness::start_hosting(catalog, &file)
                .await
                .expect("a controller of a host's own build starts on its document");

            let mut shapes = FLEET.to_vec();
            shapes.extend(
                [Shape {
                    model: SERVED,
                    ..FLEET[0]
                }; 2],
            );
            harness
                .register(&shapes)
                .await
                .expect("the fleet registers");
            harness.feed();
            within(
                "every rank of the three pools is healthy",
                PROBE_INTERVAL + POLL_INTERVAL + ROOM,
                || {
                    [MODEL, COUNTED, SERVED].into_iter().all(|model| {
                        harness.pool(model, Role::Single).is_ok_and(|pool| {
                            pool.len() == ranks(&shapes, model)
                                && pool.iter().all(|row| row.healthy)
                        })
                    })
                },
            )
            .await
            .expect("the fleet turns ready");

            let rows = ranks(&shapes, MODEL);
            let mut homes = HashSet::new();
            for namespace in (0u64..).take(rows) {
                let mut met = HashSet::new();
                for draw in 0..4 {
                    let mut ask = nth("namespace", 4 * namespace + draw);
                    if let Some(facts) = &mut ask.facts {
                        facts.namespace_seed = namespace;
                    }
                    let row = picked(&mut harness, ask)
                        .await
                        .expect("a pick answers an ask over a ready fleet");
                    met.insert(row);
                }
                assert_eq!(
                    met.len(),
                    1,
                    "requests of one cache namespace meet on one row: {met:?}"
                );
                homes.extend(met);
            }
            assert_eq!(
                homes.len(),
                rows,
                "each cache namespace has a row of its own under the host's scorer: {homes:?}"
            );

            passes_over_a_held_row(&mut harness, COUNTED, || guest.stats().answered)
                .await
                .expect("the guest passes over the row that holds a lease");
            passes_over_a_held_row(&mut harness, SERVED, || served.stats().answered)
                .await
                .expect("the served plugin passes over the row that holds a lease");

            harness.stop().await.expect("a clean stop");
        };
        tokio::time::timeout(CASE, Box::pin(case))
            .await
            .expect("the case ends inside its outer bound");
    }
}
