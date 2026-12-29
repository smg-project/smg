use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use smg_worker::{
    common_proto::EngineLoad,
    identity::basic::Worker,
    load::state::LoadSnapshot,
    runtime::PoolRoutingSummary,
    test_support::{BasicWorkerBuilder, LoadReaders, WorkerMonitor, WorkerRegistry},
    worker::{ConnectionMode, RuntimeType, WorkerStatus, WorkerType},
};

use super::{engine_of, hosted};
use crate::{
    document::spec::{AppliedSpec, PolicySpec},
    engine::{
        decision::{Decision, Target},
        framework::{EncodeItems, EncodePlaced},
        records::worker_id,
        view::{Constraints, FixedFacts, Identity, MediaCounts, Phase, RequestFacts},
        Decided, Decides, DecisionEngine, EncodeLists, EncoderFacts, Engine, InProcess, LendsLists,
        PairAdmission, PairLists, PartnerClasses, PublishedList, Request, RequestMaker,
        WorkerLists,
    },
    stages::lifecycle::Lifecycle,
    store::GatewayId,
    tracking::lease::{Lease, Side},
};

struct Ask<'a> {
    singles: &'a PublishedList,
    pair: Option<PairLists<'a>>,
    loads: &'a Arc<LoadSnapshot>,
}

fn request<'a>(phase: Phase, media: MediaCounts) -> Request<'a> {
    Request {
        id: b"road",
        facts: RequestFacts {
            model: "m",
            phase,
            prompt_tokens: 1,
            session_key: Identity::plain("s"),
            media,
            ..RequestFacts::default()
        },
        constraints: Constraints::default(),
    }
}

impl RequestMaker for Ask<'_> {
    fn model(&self) -> &str {
        "m"
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        let phase = self.pair.map_or(Phase::Single, |_| Phase::Prefill);
        request(phase, MediaCounts::NONE)
    }

    fn loads(&self) -> Option<&Arc<LoadSnapshot>> {
        Some(self.loads)
    }
}

impl LendsLists for Ask<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        match self.pair {
            Some(pair) => WorkerLists::Pair(pair),
            None => WorkerLists::Single(self.singles.lent()),
        }
    }
}

#[derive(Debug)]
struct Gates;

impl PairAdmission for Gates {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

type Tell = fn(&Engine, &Lease, &Target);

const SENT: Tell = |engine, lease, target| engine.on_dispatched(lease, target, Side::Single, 0);

/// Each worker but the last owes the 4,000 tokens it was sent 5 ms before its estimate of them
/// arrived, 8,000 if they count twice; the last measures 6,000.
struct Bed {
    engine: &'static InProcess,
    workers: Vec<Arc<dyn Worker>>,
    decode: Arc<dyn Worker>,
    monitor: Arc<WorkerMonitor>,
    loads: Arc<LoadSnapshot>,
    now: Instant,
}

impl Bed {
    fn under(
        size: usize,
        profiles: &Value,
        bindings: &Value,
        (ty, tell): (WorkerType, Tell),
    ) -> Self {
        let document: PolicySpec = serde_json::from_value(json!({
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "profiles": profiles,
            "bindings": bindings
        }))
        .expect("a document");
        let engine = hosted(engine_of(&document));
        let registry = Arc::new(WorkerRegistry::new());
        let made = |name: &str, ty| {
            let worker: Arc<dyn Worker> = Arc::new(
                BasicWorkerBuilder::new(format!("grpc://road-{name}.invalid:50051"))
                    .worker_type(ty)
                    .connection_mode(ConnectionMode::Grpc)
                    .runtime_type(RuntimeType::Vllm)
                    .build(),
            );
            worker.set_status(WorkerStatus::Ready);
            registry.register(Arc::clone(&worker)).expect("registered");
            worker
        };
        let workers: Vec<_> = (0..size).map(|at| made(&at.to_string(), ty)).collect();
        let decode = made("decode", WorkerType::Decode);
        let monitor = Arc::new(WorkerMonitor::new(
            Arc::clone(&registry),
            Arc::new(LoadReaders::Aware),
            1,
            false,
            false,
        ));
        let sent = Instant::now() + Duration::from_secs(5);
        let arrived = sent + Duration::from_millis(5);
        let estimate = EngineLoad {
            waiting_uncached_tokens: Some(4_000),
            dp_rank_count: Some(0),
            dp_rank_mask: Some(0b1),
            ..EngineLoad::default()
        };
        let measured = EngineLoad {
            waiting_requests: 1,
            waiting_uncached_tokens: Some(6_000),
            dp_rank_count: Some(1),
            ..EngineLoad::default()
        };
        for (at, worker) in workers.iter().enumerate() {
            let record = if at + 1 < size { &estimate } else { &measured };
            monitor.apply_pushed_load(worker, 0, record, arrived);
            worker.increment_load();
        }
        monitor.flush_pushed_for_test();
        let lease = Lease {
            issued_micros: engine.clock().micros(sent),
            tokens: 4_000,
            ..Lease::default()
        };
        for worker in &workers[..size - 1] {
            let target = Target {
                position: 0,
                id: worker_id(worker.as_ref()),
                dp_rank: 0,
                pair: None,
            };
            engine.with_spec(|spec| tell(spec.engine(), &lease, &target));
        }
        Self {
            engine,
            workers,
            decode,
            loads: monitor.load_snapshot(),
            monitor,
            now: arrived + Duration::from_millis(1),
        }
    }

    fn is_estimated(&self, picked: Option<u32>) -> bool {
        picked.is_some_and(|at| at as usize + 1 < self.workers.len())
    }

    fn picks_single(&self) -> Option<u32> {
        let ask = Ask {
            singles: &PublishedList::new(Arc::from(self.workers.clone())),
            pair: None,
            loads: &self.loads,
        };
        let decided = self.engine.decide_under(GatewayId::LOCAL, &ask, self.now);
        match decided.expect("a decision") {
            Decided::Alone(pick) => Some(pick.place),
            Decided::Whole(decided, _) => first_of(&decided.decision),
        }
    }
}

fn first_of(decision: &Decision) -> Option<u32> {
    Some(decision.pick()?.targets.first()?.position)
}

#[tokio::test]
async fn each_road_of_a_single_decision_owes_an_estimated_token_once() {
    let least_load = |pick: &str| json!({ "score": ["least-load"], "pick": pick });
    let turns = json!({ "pick": "round-robin" });
    let keyed = json!({ "score": ["session-affinity", "least-load"], "pick": "best" });
    let any = json!({ "model": "*" });
    for (road, profiles, bindings) in [
        (
            "a whole pass",
            json!({ "p": least_load("best") }),
            json!([{ "match": any, "profile": "p" }]),
        ),
        (
            "a draw",
            json!({ "p": least_load("power-of-two") }),
            json!([{ "match": any, "profile": "p" }]),
        ),
        (
            "a key",
            json!({ "p": keyed }),
            json!([{ "match": any, "profile": "p" }]),
        ),
        (
            "a canary",
            json!({ "p": turns, "next": least_load("best") }),
            json!([{
                "match": any,
                "profile": "p",
                "canary": { "profile": "next", "percent": 100 }
            }]),
        ),
        (
            "a compared profile",
            json!({ "p": least_load("best"), "next": turns }),
            json!([{ "match": any, "profile": "p", "compare": "next" }]),
        ),
        (
            "a compared profile of a binding by size",
            json!({ "p": least_load("best"), "next": turns, "last": turns }),
            json!([
                {
                    "match": { "model": "*", "prompt_tokens": { "max": 100 } },
                    "profile": "p",
                    "compare": "next"
                },
                { "match": any, "profile": "last" }
            ]),
        ),
    ] {
        for size in [2, 3] {
            let bed = Bed::under(size, &profiles, &bindings, (WorkerType::Regular, SENT));
            let picked = bed.picks_single();
            assert!(bed.is_estimated(picked), "{road} of {size}: {picked:?}");
        }
    }
}

/// Its gateway has not sent it, so the 4,000 tokens of the estimate are another request's.
#[cfg(feature = "controller")]
#[tokio::test]
async fn a_single_counted_at_its_issue_is_owed_beside_an_estimate() {
    let profiles = json!({ "p": { "score": ["least-load"], "pick": "best" } });
    let bindings = json!([{ "match": { "model": "*" }, "profile": "p" }]);
    let issued: Tell = |engine, lease, target| {
        engine.single_issued(lease, target, || true, || 0);
    };
    for (tell, once) in [(issued, false), (SENT, true)] {
        for size in [2, 3] {
            let bed = Bed::under(size, &profiles, &bindings, (WorkerType::Regular, tell));
            let picked = bed.picks_single();
            assert_eq!(bed.is_estimated(picked), once, "of {size}: {picked:?}");
        }
    }
}

#[tokio::test]
async fn the_prefill_of_a_pair_and_of_an_encode_request_owes_an_estimated_token_once() {
    let profiles = json!({
        "p": { "score": ["least-load"], "pick": "best" },
        "turns": { "pick": "round-robin" }
    });
    let sent: Tell = |engine, lease, target| engine.on_dispatched(lease, target, Side::Prefill, 0);
    let prefill = (WorkerType::Prefill, sent);
    let classes = PartnerClasses::number(1, [&[0u32][..]; 3]);
    for plan in ["pd-pair", "epd"] {
        let mut sides = json!({ "prefill": "p", "decode": "turns" });
        if plan == "epd" {
            sides["encode"] = json!("turns");
        }
        let bindings = json!([{ "match": { "model": "*" }, "plan": plan, "profile": sides }]);
        let bed = Bed::under(3, &profiles, &bindings, prefill);
        let prefills = PublishedList::new(Arc::from(bed.workers.clone()));
        let decodes = PublishedList::new(Arc::from([Arc::clone(&bed.decode)]));
        let pair = PairLists::of(prefills.lent(), decodes.lent(), &classes, &Gates);
        let picked = if plan == "epd" {
            let encoders =
                PublishedList::with_facts(Arc::from([Arc::clone(&bed.decode)]), |_| FixedFacts {
                    vision: true,
                    ..FixedFacts::default()
                });
            let facts = [EncoderFacts {
                class: 1,
                ..EncoderFacts::default()
            }];
            let lists = EncodeLists::of(pair, encoders.lent(), &facts, &[1; 3]);
            let one_image = MediaCounts {
                images: 1,
                ..MediaCounts::NONE
            };
            let mut request = request(Phase::Prefill, one_image);
            let items = EncodeItems {
                keys: &[Identity::plain("image")],
                ..EncodeItems::default()
            };
            let mut placed = EncodePlaced::default();
            let loads = Some(&bed.loads);
            first_of(&lists.decide(bed.engine, loads, bed.now, &mut request, items, &mut placed))
        } else {
            let ask = Ask {
                singles: &prefills,
                pair: Some(pair),
                loads: &bed.loads,
            };
            let decided = bed.engine.decide_under(GatewayId::LOCAL, &ask, bed.now);
            let whole = decided.expect("a decision").whole().expect("a pair").0;
            first_of(&whole.decision)
        };
        assert!(bed.is_estimated(picked), "{plan}: {picked:?}");
    }
}

#[tokio::test]
async fn a_place_drawn_with_or_without_a_rule_owes_an_estimated_token_once() {
    let profiles = json!({ "p": { "score": ["least-load"], "pick": "power-of-two" } });
    let bindings = json!([{ "match": { "model": "*" }, "profile": "p" }]);
    let bed = Bed::under(16, &profiles, &bindings, (WorkerType::Regular, SENT));
    bed.engine.set_loads(bed.monitor.subscribe());
    #[expect(
        clippy::disallowed_methods,
        reason = "the case holds the task's handle and ends the task"
    )]
    let task = tokio::spawn(bed.engine.run());
    while bed.engine.loads.newest().is_none() {
        tokio::task::yield_now().await;
    }

    let summary = PoolRoutingSummary::from_workers(&bed.workers);
    let members = PublishedList::with_summary(Arc::from(bed.workers.clone()), summary);
    let loaded = bed.engine.loaded();
    let own = loaded.members_of(members.lent());
    for seed in 0..64 {
        let facts = RequestFacts {
            model: "m",
            seed,
            ..RequestFacts::default()
        };
        let (profile, _) = loaded.document.spec.engine().drawn_profile_of(&facts);
        let profile = profile.expect("a profile that draws");
        let (mut plain, mut ruled) = (facts, facts);
        let drawn = loaded.place_drawn(own, profile, &mut plain, bed.now);
        let place = drawn.expect("a place").0.position;
        assert_ne!(place, 15, "seed {seed}: the measured worker");
        let drawn = loaded.place_drawn_ruled(own, profile, &mut ruled, bed.now, &|_| true);
        let place = drawn.expect("a place").position;
        assert_ne!(place, 15, "seed {seed}: the measured worker, under a rule");
    }
    task.abort();
}
