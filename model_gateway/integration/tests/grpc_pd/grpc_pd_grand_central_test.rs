//! On the sequential gRPC route, `Hears` and the mock engines share one event log (`Heard`).
//! The gateway reports dispatch at send, before the engine takes the call. A dispatched
//! decode lease ends with the request.
//!
//! A move after prefill requires a client the gateway already holds. To make B eligible,
//! first send a request that picks B at the initial decision.

use std::{
    fmt,
    sync::{Arc, Mutex},
    time::Duration,
};

use axum::http::StatusCode;
use common::{
    decode_stream::{chunk, complete, complete_with},
    engine_answers::{VllmAnswers, VllmGenerateStream},
    grpc_harness::{
        build_grpc_router, grpc_router, grpc_router_config, grpc_test_context, grpc_worker,
        serve_engine,
    },
};
use openai_protocol::model_card::ModelCard;
use smg::{
    app_context::AppContext, config::RouterConfig, middleware::TenantRequestMeta,
    routers::RouterTrait, tenant::TenantKey,
};
use smg_grand_central::{
    document::{DecodePick, PolicySpec},
    engine::{worker_id, Candidate, Decision, RequestFacts, Scorer, Target, TieBand, WorkerId},
    stages::{Lifecycle, StageRegistry},
    tracking::{EventSet, Lease, Outcome, ReleaseReason, Side},
};
use smg_grpc_client::vllm_proto as proto;
use smg_worker::identity::basic::{RuntimeType, Worker, WorkerType};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};
use tracing_subscriber::layer::SubscriberExt;

use crate::common;

const MODEL: &str = "pd-grand-central-engine-test-model";
const STAGE: &str = "hears";
/// The mock tokenizer knows token IDs 1 through 3.
const OUTPUT_TOKENS: u32 = 3;
/// Leave time to record events while prefill is in flight.
const PREFILL_HOLD: Duration = Duration::from_millis(50);

type Heard = Arc<Mutex<Vec<String>>>;

/// The decode the test's stage ranks first, where a case names one.
type Preferred = Arc<Mutex<Option<WorkerId>>>;

#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
fn note(heard: &Heard, word: String) {
    heard.lock().expect("the record").push(word);
}

#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
fn prefer(preferred: &Preferred, decode: Option<WorkerId>) {
    *preferred.lock().expect("the preference") = decode;
}

/// Without a preferred decode all candidates tie. Although only the decode profile uses
/// this scorer, it hears lease events for both sides.
#[derive(Debug)]
struct Hears {
    heard: Heard,
    preferred: Preferred,
}

impl Lifecycle for Hears {
    fn hears(&self) -> EventSet {
        EventSet::LEASE
    }

    fn on_decision_issued(&self, lease: &Lease, _: &Decision) {
        note(&self.heard, format!("issued {:?}", lease.side));
    }

    fn on_dispatched(&self, lease: &Lease, _: &Target, _: Side, _: u32) {
        note(&self.heard, format!("dispatched {:?}", lease.side));
    }

    fn on_completed(&self, lease: &Lease, _: &Outcome) {
        note(&self.heard, format!("ended {:?}", lease.side));
    }

    fn on_released(&self, lease: &Lease, _: ReleaseReason) {
        note(&self.heard, format!("released {:?}", lease.side));
    }
}

impl Scorer for Hears {
    fn name(&self) -> &'static str {
        STAGE
    }

    #[expect(clippy::expect_used, reason = "test helper: failures should panic")]
    fn score(
        &self,
        _: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        let preferred = *self.preferred.lock().expect("the preference");
        for (row, score) in kept.iter().zip(out.iter_mut()) {
            let candidate = candidates.get(*row as usize).map(|candidate| candidate.id);
            *score = if preferred.is_some() && candidate == preferred {
                1.0
            } else {
                0.0
            };
        }
        TieBand::NORMALIZED
    }
}

/// When set, `then` takes effect just before prefill answers, between the two decode picks.
#[derive(Clone)]
struct Prefill {
    heard: Heard,
    preferred: Preferred,
    then: Option<WorkerId>,
}

#[tonic::async_trait]
impl VllmAnswers for Prefill {
    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        let (tx, rx) = mpsc::channel(2);
        tokio::time::sleep(PREFILL_HOLD).await;
        if self.then.is_some() {
            prefer(&self.preferred, self.then);
        }
        note(&self.heard, "the prefill answered".to_owned());
        let _ = tx.try_send(Ok(complete_with("stop", Vec::new())));
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

type Again = Arc<Mutex<Option<(Arc<AppContext>, Arc<dyn Worker>)>>>;

/// When armed, replace the prefill worker at the same address during the call, before
/// the hold and answer.
#[derive(Clone)]
struct RegisteredAgain {
    prefill: Prefill,
    again: Again,
}

#[tonic::async_trait]
impl VllmAnswers for RegisteredAgain {
    async fn generate(
        &self,
        request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        let armed = self.again.lock().ok().and_then(|mut armed| armed.take());
        if let Some((gateway, worker)) = armed {
            gateway.worker_registry.register_or_replace(worker);
            let word = "the prefill was registered again";
            note(&self.prefill.heard, word.to_owned());
        }
        self.prefill.generate(request).await
    }
}

const DECODE_STANDS: &str = "A pair's decode stands as first decided";

/// Match the gateway's `DECODE_STANDS` message before accepting an `unplaced` field.
#[derive(Clone, Default)]
struct Refusals(Arc<Mutex<Vec<String>>>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for Refusals {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        #[derive(Default)]
        struct Said {
            word: String,
            unplaced: Option<String>,
        }
        impl tracing::field::Visit for Said {
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn fmt::Debug) {
                match field.name() {
                    "message" => self.word = format!("{value:?}"),
                    "unplaced" => self.unplaced = Some(format!("{value:?}")),
                    _ => {}
                }
            }
        }
        let mut said = Said::default();
        event.record(&mut said);
        if said.word != DECODE_STANDS {
            return;
        }
        if let (Some(refusal), Ok(mut refusals)) = (said.unplaced, self.0.lock()) {
            refusals.push(refusal);
        }
    }
}

#[derive(Clone)]
struct Decode(Heard, &'static str);

#[tonic::async_trait]
impl VllmAnswers for Decode {
    async fn generate(
        &self,
        _request: Request<proto::GenerateRequest>,
    ) -> Result<Response<VllmGenerateStream>, Status> {
        note(&self.0, format!("{} was asked", self.1));
        let (tx, rx) = mpsc::channel(8);
        for id in 1..=OUTPUT_TOKENS {
            let _ = tx.try_send(Ok(chunk(id)));
        }
        let _ = tx.try_send(Ok(complete("stop", OUTPUT_TOKENS)));
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
fn stages_hearing(heard: &Heard, preferred: &Preferred) -> StageRegistry {
    let (heard, preferred) = (Arc::clone(heard), Arc::clone(preferred));
    let mut stages = StageRegistry::builtin();
    let hears = move || -> Box<dyn Scorer> {
        Box::new(Hears {
            heard: Arc::clone(&heard),
            preferred: Arc::clone(&preferred),
        })
    };
    stages.scorer(STAGE, hears).expect("a free name");
    stages
}

/// The default `WithPrefill` books both sides, so the gateway skips a second decode decision.
/// `AfterPrefill` names a decode but books only prefill at first. Once prefill answers,
/// the gateway asks Grand Central to pick decode again.
#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
fn pair_config(decode_pick: DecodePick) -> RouterConfig {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    let decode = document.profiles.get_mut("decode");
    let decode = decode.expect("the decode side's profile");
    decode.score = vec![STAGE.into()];
    decode.pick = "best".into();
    document.plans.pd_pair.decode = decode_pick;
    // Startup rejects routing settings that imply a different policy spec.
    let mut config = grpc_router_config()
        .prefill_decode_mode(vec![], vec![])
        .random_policy()
        .grand_central(true)
        .build_unchecked();
    config.policy_spec = Some(document);
    config
}

fn worker(port: u16, worker_type: WorkerType) -> Arc<dyn Worker> {
    let card = ModelCard::new(MODEL);
    Arc::new(grpc_worker(port, worker_type, RuntimeType::Vllm, card).build())
}

/// This route rejects the unsupported KV connector before sending either side.
fn unspoken_worker(port: u16, worker_type: WorkerType) -> Arc<dyn Worker> {
    let card = ModelCard::new(MODEL);
    let worker = grpc_worker(port, worker_type, RuntimeType::Vllm, card);
    Arc::new(worker.kv_connector("MoRIIOConnector").build())
}

#[expect(clippy::unwrap_used, reason = "test helper: failures should panic")]
async fn answered(router: &dyn RouterTrait) -> StatusCode {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 8,
        "stream": false,
    }))
    .unwrap();
    let tenant = TenantRequestMeta::new(TenantKey::new("pd-grand-central-engine-test-tenant"));
    let response = router
        .route_chat(None, &tenant, Arc::new(request), MODEL)
        .await;
    response.status()
}

#[expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "test helper: failures should panic"
)]
async fn chat(router: &dyn RouterTrait, heard: &Heard) -> serde_json::Value {
    let request = serde_json::from_value(serde_json::json!({
        "model": MODEL,
        "messages": [{"role": "user", "content": "Hello world"}],
        "max_tokens": 8,
        "stream": false,
    }))
    .unwrap();
    let tenant = TenantRequestMeta::new(TenantKey::new("pd-grand-central-engine-test-tenant"));
    let response = router
        .route_chat(None, &tenant, Arc::new(request), MODEL)
        .await;
    let status = response.status();
    let body = axum::body::to_bytes(response.into_body(), 1 << 20).await;
    let body = body.expect("the response's body");
    let said = heard.lock().expect("the record").clone();
    assert_eq!(
        status,
        StatusCode::OK,
        "{said:?}: {}",
        String::from_utf8_lossy(&body)
    );
    serde_json::from_slice(&body).expect("a JSON answer")
}

#[expect(clippy::expect_used, reason = "test helper: failures should panic")]
async fn one_pair_through_the_sequential_route(decode_pick: DecodePick) -> Vec<String> {
    let (heard, preferred) = (Heard::default(), Preferred::default());
    let prefill = Prefill {
        heard: Arc::clone(&heard),
        preferred: Arc::clone(&preferred),
        then: None,
    };
    let prefill = serve_engine(prefill.into_server()).await;
    let decode = serve_engine(Decode(Arc::clone(&heard), "the decode").into_server()).await;
    let workers = vec![
        worker(prefill, WorkerType::Prefill),
        worker(decode, WorkerType::Decode),
    ];
    common::with_policy_stages(stages_hearing(&heard, &preferred), async {
        let router = build_grpc_router(pair_config(decode_pick), MODEL, workers).await;
        chat(router.as_ref(), &heard).await;
    })
    .await;
    let said = heard.lock().expect("the record");
    said.clone()
}

/// With `AfterPrefill`, issuing decode lets the stage see prefill end before decode dispatch.
#[tokio::test]
async fn a_sequential_pair_asks_its_decode_again_and_tells_the_engine_each_side() {
    let said = one_pair_through_the_sequential_route(DecodePick::AfterPrefill).await;
    assert_eq!(
        said,
        [
            "issued Prefill",
            "dispatched Prefill",
            "the prefill answered",
            "issued Decode",
            "ended Prefill",
            "dispatched Decode",
            "the decode was asked",
            "ended Decode",
        ]
    );
}

#[tokio::test]
async fn a_sequential_pair_booked_with_its_prefill_sends_the_first_decode() {
    let said = one_pair_through_the_sequential_route(DecodePick::WithPrefill).await;
    assert_eq!(
        said,
        [
            "issued Prefill",
            "issued Decode",
            "dispatched Prefill",
            "the prefill answered",
            "ended Prefill",
            "dispatched Decode",
            "the decode was asked",
            "ended Decode",
        ]
    );
}

#[tokio::test]
async fn a_sequential_pair_whose_decode_moves_is_served_by_the_decode_it_moved_to() {
    let (heard, preferred) = (Heard::default(), Preferred::default());
    let decode_a = serve_engine(Decode(Arc::clone(&heard), "decode A").into_server()).await;
    let decode_b = serve_engine(Decode(Arc::clone(&heard), "decode B").into_server()).await;
    let [decode_a, decode_b] = [decode_a, decode_b].map(|port| worker(port, WorkerType::Decode));
    let (a, b) = (worker_id(decode_a.as_ref()), worker_id(decode_b.as_ref()));
    let prefill = Prefill {
        heard: Arc::clone(&heard),
        preferred: Arc::clone(&preferred),
        then: Some(b),
    };
    let prefill = serve_engine(prefill.into_server()).await;
    let workers = vec![
        worker(prefill, WorkerType::Prefill),
        Arc::clone(&decode_a),
        Arc::clone(&decode_b),
    ];

    common::with_policy_stages(stages_hearing(&heard, &preferred), async {
        let config = pair_config(DecodePick::AfterPrefill);
        let router = build_grpc_router(config, MODEL, workers).await;
        prefer(&preferred, Some(b));
        chat(router.as_ref(), &heard).await;
        prefer(&preferred, Some(a));
        chat(router.as_ref(), &heard).await;
    })
    .await;

    let served_by_b = [
        "issued Prefill",
        "dispatched Prefill",
        "the prefill answered",
        "issued Decode",
        "ended Prefill",
        "dispatched Decode",
        "decode B was asked",
        "ended Decode",
    ];
    let said = heard.lock().expect("the record").clone();
    assert_eq!(said, [served_by_b, served_by_b].concat());
    assert_eq!((decode_a.load(), decode_b.load()), (0, 0));
}

/// After replacement the second pick issues no decode lease. Grand Central books A when
/// the gateway reports dispatch. Only then can the prefill lease end.
#[tokio::test]
async fn a_sequential_pair_whose_prefill_was_registered_again_is_served_by_its_first_decode() {
    // With only the local capture, a callsite first reached on another test thread can
    // cache that thread's lack of interest. Try to add a silent global subscriber without
    // changing the process logger.
    let quiet = tracing_subscriber::registry().with(tracing_subscriber::filter::LevelFilter::OFF);
    let _ = tracing::subscriber::set_global_default(quiet);
    let refusals = Refusals::default();
    let capture = tracing_subscriber::registry().with(refusals.clone());
    let _captured = tracing::subscriber::set_default(capture);

    let (heard, preferred) = (Heard::default(), Preferred::default());
    let decode_a = serve_engine(Decode(Arc::clone(&heard), "decode A").into_server()).await;
    let decode_b = serve_engine(Decode(Arc::clone(&heard), "decode B").into_server()).await;
    let [decode_a, decode_b] = [decode_a, decode_b].map(|port| worker(port, WorkerType::Decode));
    let (a, b) = (worker_id(decode_a.as_ref()), worker_id(decode_b.as_ref()));
    let again = Again::default();
    let prefill = RegisteredAgain {
        prefill: Prefill {
            heard: Arc::clone(&heard),
            preferred: Arc::clone(&preferred),
            then: Some(b),
        },
        again: Arc::clone(&again),
    };
    let prefill = serve_engine(prefill.into_server()).await;
    let first = worker(prefill, WorkerType::Prefill);
    let registered = worker(prefill, WorkerType::Prefill);
    let workers = vec![
        Arc::clone(&first),
        Arc::clone(&decode_a),
        Arc::clone(&decode_b),
    ];

    common::with_policy_stages(stages_hearing(&heard, &preferred), async {
        let config = pair_config(DecodePick::AfterPrefill);
        let gateway = grpc_test_context(config, MODEL).await;
        let router = grpc_router(&gateway, workers).await;
        prefer(&preferred, Some(b));
        chat(router.as_ref(), &heard).await;
        heard.lock().expect("the record").clear();
        *again.lock().expect("the slot") = Some((Arc::clone(&gateway), Arc::clone(&registered)));
        prefer(&preferred, Some(a));
        chat(router.as_ref(), &heard).await;
    })
    .await;

    let said = heard.lock().expect("the record").clone();
    assert_eq!(
        said,
        [
            "issued Prefill",
            "dispatched Prefill",
            "the prefill was registered again",
            "the prefill answered",
            "issued Decode",
            "dispatched Decode",
            "ended Prefill",
            "decode A was asked",
            "ended Decode",
        ]
    );
    let refused = refusals.0.lock().expect("the refusals").clone();
    assert_eq!(
        refused.len(),
        1,
        "one decode call took no decode: {refused:?}"
    );
    assert!(refused[0].contains("NoEndpoints"), "{refused:?}");
    assert!(refused[0].contains("prefill-gone"), "{refused:?}");
    assert_eq!((decode_a.load(), decode_b.load()), (0, 0));
    // Registration passes the original load counter to the replacement.
    assert_eq!((first.load(), registered.load()), (0, 0));
}

/// When choosing again, `power_of_two` must discount the request still counted on A.
/// Otherwise A ties with B, which holds one other request.
#[tokio::test]
async fn a_decode_asked_again_is_not_counted_against_itself() {
    let heard = Heard::default();
    let prefill = Prefill {
        heard: Arc::clone(&heard),
        preferred: Preferred::default(),
        then: None,
    };
    let prefill = serve_engine(prefill.into_server()).await;
    let decode_a = serve_engine(Decode(Arc::clone(&heard), "decode A").into_server()).await;
    let decode_b = serve_engine(Decode(Arc::clone(&heard), "decode B").into_server()).await;
    let [decode_a, decode_b] = [decode_a, decode_b].map(|port| worker(port, WorkerType::Decode));
    let workers = vec![
        worker(prefill, WorkerType::Prefill),
        Arc::clone(&decode_a),
        Arc::clone(&decode_b),
    ];
    let mut config = pair_config(DecodePick::AfterPrefill);
    let document = PolicySpec::pair_presets("round_robin", "power_of_two");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    config.policy_spec = Some(document);
    let router = build_grpc_router(config, MODEL, workers).await;
    for busy in [&decode_a, &decode_b] {
        busy.increment_load();
        chat(router.as_ref(), &heard).await;
        busy.decrement_load();
    }
    heard.lock().expect("the record").clear();

    decode_b.increment_load();
    for _ in 0..8 {
        chat(router.as_ref(), &heard).await;
    }
    decode_b.decrement_load();

    let said = heard.lock().expect("the record").clone();
    let moved = said.iter().filter(|word| *word == "decode B was asked");
    assert_eq!(moved.count(), 0, "{said:?}");
}

/// The slot claimed before prefill counts as free only on A. With one slot taken on B and a
/// batch waiting for both, `has-room` must exclude B even though a direct try would succeed.
#[tokio::test]
async fn a_decode_asked_again_has_the_room_its_request_holds() {
    let (heard, preferred) = (Heard::default(), Preferred::default());
    let prefill = Prefill {
        heard: Arc::clone(&heard),
        preferred: Arc::clone(&preferred),
        then: None,
    };
    let prefill = serve_engine(prefill.into_server()).await;
    let decode_a = serve_engine(Decode(Arc::clone(&heard), "decode A").into_server()).await;
    let decode_b = serve_engine(Decode(Arc::clone(&heard), "decode B").into_server()).await;
    let of_rooms = |port, rooms: &str| -> Arc<dyn Worker> {
        let card = ModelCard::new(MODEL);
        let decode = grpc_worker(port, WorkerType::Decode, RuntimeType::Vllm, card);
        Arc::new(decode.label("max_running_requests", rooms).build())
    };
    let (decode_a, decode_b) = (of_rooms(decode_a, "1"), of_rooms(decode_b, "2"));
    let (a, b) = (worker_id(decode_a.as_ref()), worker_id(decode_b.as_ref()));
    let prefill = worker(prefill, WorkerType::Prefill);
    let workers = vec![prefill, decode_a, Arc::clone(&decode_b)];

    common::with_policy_stages(stages_hearing(&heard, &preferred), async {
        let config = pair_config(DecodePick::AfterPrefill);
        let router = build_grpc_router(config, MODEL, workers).await;
        prefer(&preferred, Some(b));
        chat(router.as_ref(), &heard).await;
        heard.lock().expect("the record").clear();

        prefer(&preferred, Some(a));
        for _ in 0..4 {
            chat(router.as_ref(), &heard).await;
        }

        assert!(decode_b.try_admit_pd(1, 2), "one of B's two rooms");
        let _waits = decode_b.pd_enqueue(2);
        prefer(&preferred, Some(b));
        chat(router.as_ref(), &heard).await;
    })
    .await;

    let said = heard.lock().expect("the record").clone();
    let moved = said.iter().filter(|word| *word == "decode B was asked");
    assert_eq!(moved.count(), 0, "{said:?}");
}

#[tokio::test]
async fn a_pair_whose_decode_moved_states_the_weight_version_of_its_decode() {
    let (heard, preferred) = (Heard::default(), Preferred::default());
    let decode_a = serve_engine(Decode(Arc::clone(&heard), "decode A").into_server()).await;
    let decode_b = serve_engine(Decode(Arc::clone(&heard), "decode B").into_server()).await;
    let of_version = |port, version: &str| -> Arc<dyn Worker> {
        let card = ModelCard::new(MODEL);
        let decode = grpc_worker(port, WorkerType::Decode, RuntimeType::Vllm, card);
        Arc::new(decode.label("weight_version", version).build())
    };
    let decode_a = of_version(decode_a, "version-a");
    let decode_b = of_version(decode_b, "version-b");
    let (a, b) = (worker_id(decode_a.as_ref()), worker_id(decode_b.as_ref()));
    let prefill = Prefill {
        heard: Arc::clone(&heard),
        preferred: Arc::clone(&preferred),
        then: Some(b),
    };
    let prefill = serve_engine(prefill.into_server()).await;
    let workers = vec![worker(prefill, WorkerType::Prefill), decode_a, decode_b];

    let (stayed, moved) = common::with_policy_stages(stages_hearing(&heard, &preferred), async {
        let config = pair_config(DecodePick::AfterPrefill);
        let router = build_grpc_router(config, MODEL, workers).await;
        prefer(&preferred, Some(b));
        let stayed = chat(router.as_ref(), &heard).await;
        prefer(&preferred, Some(a));
        let moved = chat(router.as_ref(), &heard).await;
        (stayed, moved)
    })
    .await;

    let asked: Vec<String> = {
        let said = heard.lock().expect("the record");
        let asked = said.iter().filter(|word| word.ends_with("was asked"));
        asked.cloned().collect()
    };
    assert_eq!(asked, ["decode B was asked", "decode B was asked"]);
    assert_eq!(stayed["system_fingerprint"], "version-b");
    assert_eq!(
        moved["system_fingerprint"], "version-b",
        "the answer of a decode that moved states its own version"
    );
}

/// Selection already counts prefill. Refusal before send must release every booked side.
#[tokio::test]
async fn a_pair_refused_ahead_of_its_prefills_send_is_heard_as_a_release() {
    for (decode_pick, told) in [
        (
            DecodePick::AfterPrefill,
            &["issued Prefill", "released Prefill"][..],
        ),
        (
            DecodePick::WithPrefill,
            &[
                "issued Prefill",
                "issued Decode",
                "released Prefill",
                "released Decode",
            ][..],
        ),
    ] {
        let (heard, preferred) = (Heard::default(), Preferred::default());
        let prefill = Prefill {
            heard: Arc::clone(&heard),
            preferred: Arc::clone(&preferred),
            then: None,
        };
        let prefill = serve_engine(prefill.into_server()).await;
        let decode = serve_engine(Decode(Arc::clone(&heard), "the decode").into_server()).await;
        let prefill = unspoken_worker(prefill, WorkerType::Prefill);
        let decode = unspoken_worker(decode, WorkerType::Decode);
        let workers = vec![Arc::clone(&prefill), Arc::clone(&decode)];

        let status = common::with_policy_stages(stages_hearing(&heard, &preferred), async {
            let router = build_grpc_router(pair_config(decode_pick), MODEL, workers).await;
            answered(router.as_ref()).await
        })
        .await;
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{decode_pick:?}");
        let said = heard.lock().expect("the record").clone();
        assert_eq!(said, told, "{decode_pick:?}");
        assert_eq!((prefill.load(), decode.load()), (0, 0), "{decode_pick:?}");
    }
}
