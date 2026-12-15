//! As on the regular route, the pair route passes the body's ID to Grand Central.
//! The spec determines the key. Retained decisions are indexed by the stated ID.

use std::sync::{Mutex, PoisonError};

use serde_json::json;
use smg_grand_central::{
    document::{AppliedSpec, DecodePick, KeySourceSpec, PolicySpec, RoutingKeySpec},
    engine::{fingerprint, Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
};

use super::{
    tests::{
        create_test_pd_router, register_fleet, sequential_pair, spawn_stub, Shape, PENDING_ANSWER,
    },
    *,
};
use crate::{
    app_context::AppContextBuilder,
    config::{
        types::{RouterConfig, RoutingKeyOverrideConfig, RoutingMode},
        PolicyConfig,
    },
    routers::{
        common::{
            header_utils::ROUTING_KEY_HINT_MAX_BYTES, placement::tests::engine_on,
            snapshot::WorkerMonitor,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

// The stage registry and the supplied spec must use the same scorer name.

const STAGE: &str = "notes-the-key";

/// The id the first case's body states: a conversation's second turn.
const OWN_ID: &str = "conversation-1_t2";

const PREFILL_ANSWER: &str =
    r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#;

const CHAT_ANSWER: &str = r#"{"object":"chat.completion"}"#;

/// Scorer and server observations in order.
pub(super) type Said = Arc<Mutex<Vec<String>>>;

pub(super) fn say(said: &Said, word: impl Into<String>) {
    let mut said = said.lock().unwrap_or_else(PoisonError::into_inner);
    said.push(word.into());
}

fn keyed_by(key: &str) -> String {
    format!("key {}", fingerprint(key.as_bytes()))
}

/// The engine reports a zero hash for a missing key.
#[derive(Debug)]
struct NotesKey(Said);

impl Lifecycle for NotesKey {}

impl Scorer for NotesKey {
    fn name(&self) -> &'static str {
        STAGE
    }

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        _: &[Candidate],
        _: &[u32],
        out: &mut [f32],
    ) -> TieBand {
        say(&self.0, format!("key {}", facts.session_key.hash));
        out.fill(1.0);
        TieBand::NORMALIZED
    }
}

/// With the sticky override off, the route derives no key from the ID. The engine needs
/// the ID itself. This spec uses the full ID alone, including the turn, and retains every
/// decision named by an ID.
fn pair_router_keyed_by_id(stages: &StageRegistry) -> (PDRouter, WorkerMonitor) {
    let document = PolicySpec::pair_presets("round_robin", "round_robin");
    let mut document = document.expect("the pair presets");
    document.generation = 1;
    let side = document.profiles.get_mut("decode");
    let side = side.expect("the decode side's profile");
    side.score = vec![STAGE.into()];
    side.pick = "best".into();
    document.plans.pd_pair.decode = DecodePick::AfterPrefill;
    document.explain.sample = 1;
    let mut source = KeySourceSpec::default();
    source.rid = true;
    document.view.routing_key = Some(RoutingKeySpec::of(vec![source]));
    pair_router_under(document, Some(stages))
}

/// Use gateway startup validation with `stages` or the default table. The engine reads the
/// returned load monitor.
pub(super) fn pair_router_under(
    document: PolicySpec,
    stages: Option<&StageRegistry>,
) -> (PDRouter, WorkerMonitor) {
    let config = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        grand_central: true,
        policy_spec: Some(document),
        ..RouterConfig::default()
    };
    let router = PDRouter {
        policy_registry: Arc::new(PolicyRegistry::of_config(&config)),
        ..create_test_pd_router()
    };
    let monitor = WorkerMonitor::new(
        Arc::clone(&router.worker_registry),
        Arc::clone(&router.policy_registry),
        1,
        false,
        true,
    );
    AppContextBuilder::start_engine_by_hand(
        &config,
        stages,
        &router.policy_registry,
        &router.worker_registry,
        &monitor,
    )
    .expect("the gateway's own start takes the document");
    (router, monitor)
}

async fn spawn_answering(said: &Said, word: Option<&'static str>, reply: &'static str) -> String {
    let said = Arc::clone(said);
    spawn_stub(axum::Router::new().fallback(axum::routing::any(move || {
        let said = Arc::clone(&said);
        async move {
            if let Some(word) = word {
                say(&said, word);
            }
            ([(CONTENT_TYPE, "application/json")], reply)
        }
    })))
    .await
}

/// A decode engine of the runtime whose pair goes out prefill first, ready.
fn decode_row(url: &str) -> Arc<dyn Worker> {
    let row = BasicWorkerBuilder::new(url)
        .worker_type(WorkerType::Decode)
        .runtime_type(RuntimeType::Vllm);
    let row: Arc<dyn Worker> = Arc::new(row.build());
    row.set_status(openai_protocol::worker::WorkerStatus::Ready);
    row
}

/// The initial decision and the one after prefill each call the decode scorer at least once.
#[tokio::test]
async fn the_engine_keys_a_pair_by_the_id_its_body_states() {
    for admission in [false, true] {
        let said = Said::default();
        let answers = Some("the prefill answers");
        let prefill_url = spawn_answering(&said, answers, PREFILL_ANSWER).await;
        let one_url = spawn_answering(&said, None, CHAT_ANSWER).await;
        let other_url = spawn_answering(&said, None, CHAT_ANSWER).await;
        let heard = Arc::clone(&said);
        let mut stages = StageRegistry::builtin();
        let noting = move || -> Box<dyn Scorer> { Box::new(NotesKey(Arc::clone(&heard))) };
        stages.scorer(STAGE, noting).expect("a free name");
        let (mut router, _monitor) = pair_router_keyed_by_id(&stages);
        if admission {
            router.prefill_admission = Some(Arc::new(PrefillAdmission::new(1, 1, PENDING_ANSWER)));
        }
        let [prefill, one] = sequential_pair(prefill_url, one_url);
        for worker in [prefill, one, decode_row(&other_url)] {
            router.worker_registry.register_or_replace(worker);
        }

        let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
        let chat: ChatCompletionRequest = serde_json::from_value(json!({
            "model": "m",
            "rid": OWN_ID,
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .expect("valid chat request");
        let response = router
            .route_chat(None, &tenant, Arc::new(chat), UNKNOWN_MODEL_ID)
            .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX).await;
        drop(body.expect("the decode's answer"));

        let order = said.lock().unwrap_or_else(PoisonError::into_inner).clone();
        let answered_at = order.iter().position(|word| word == "the prefill answers");
        let (before, behind) = order.split_at(answered_at.expect("the prefill went first"));
        for side in [before, behind] {
            let keys: Vec<&String> = side.iter().filter(|word| word.starts_with("key")).collect();
            assert!(!keys.is_empty(), "admission {admission}: {order:?}");
            assert!(
                keys.iter().all(|word| **word == keyed_by(OWN_ID)),
                "admission {admission}: {order:?}"
            );
        }
        let engine = router.policy_registry.engine();
        let kept = engine.expect("the gateway's own engine");
        let kept = kept.explained(OWN_ID.as_bytes());
        assert!(
            kept.is_some(),
            "admission {admission}: no decision under the id"
        );
    }
}

// With the sticky override on, gateway startup accepts only the spec generated from flags.

/// Install the engine by hand to model a controller push, which can preserve lineage.
/// These workers are for selection only.
fn pair_router_with_the_override_on(keeps_lineage: bool) -> PDRouter {
    let settings = RouterConfig {
        mode: RoutingMode::PrefillDecode {
            prefill_urls: Vec::new(),
            decode_urls: Vec::new(),
            prefill_policy: None,
            decode_policy: None,
        },
        policy: PolicyConfig::ConsistentHashing,
        routing_key_override: RoutingKeyOverrideConfig {
            enabled: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let policies = PolicyRegistry::for_engine(
        settings.policy.clone(),
        settings.routing_key_override.clone(),
    );
    let mut document = settings.policy_document().expect("the settings' document");
    if keeps_lineage {
        let key = document.view.routing_key.as_mut().expect("the ring's key");
        key.strip_lineage = false;
    }
    engine_on(
        &policies,
        AppliedSpec::validate(&document).expect("a valid document"),
    );
    let router = PDRouter {
        policy_registry: Arc::new(policies),
        ..create_test_pd_router()
    };
    let decodes = [
        "http://decode-1:1",
        "http://decode-2:1",
        "http://decode-3:1",
    ];
    register_fleet(&router, Shape::Sequential, "http://prefill:1", &decodes);
    router
}

/// Match the route's inputs. Both fields carry the derived key, but the reader supplies the
/// body ID. Read the decode's total keyed load and count for `key` while the guards hold.
async fn keyed(router: &PDRouter, id: &str, key: &str) -> (usize, usize) {
    let policies = &router.policy_registry;
    let rid_key = policies.derive_rid_key(Some(id));
    let inputs = PlacementInputs {
        rid_key,
        rid: rid_key,
        ..Default::default()
    };
    let selected = router
        .select_pd_pair_with_admission(
            UNKNOWN_MODEL_ID,
            inputs,
            policies.sticky_key(None, rid_key),
            placement::Stated::nothing,
            || Some(id.to_owned()),
        )
        .await;
    let ((_, decode), guards) = selected.expect("the engine places the pair");
    let counts = (decode.routing_key_load(), decode.routing_key_inflight(key));
    drop(guards);
    counts
}

/// The route and generated spec must agree on the byte cap and preserve a suffix-only ID.
#[tokio::test]
async fn a_pair_keys_as_before_at_the_edges_of_the_classic_key() {
    let router = pair_router_with_the_override_on(false);
    let over_the_cap = "k".repeat(ROUTING_KEY_HINT_MAX_BYTES + 1);
    assert_eq!(keyed(&router, &over_the_cap, &over_the_cap).await, (0, 0));
    assert_eq!(keyed(&router, "_t2", "_t2").await, (1, 1));
}

/// Passing the derived key as the ID would strip a second turn suffix.
#[tokio::test]
async fn a_pair_of_two_turn_suffixes_keys_as_the_classic_override_keys_it() {
    let router = pair_router_with_the_override_on(false);
    let id = "conversation_t1_t2";
    let classic = router.policy_registry.derive_rid_key(Some(id));
    assert_eq!(classic, Some("conversation_t1"));
    assert_eq!(keyed(&router, id, "conversation_t1").await, (1, 1));
}

/// Passing the derived key would merge turns even when the spec preserves lineage.
#[tokio::test]
async fn a_pair_keys_turn_by_turn_under_a_document_that_keeps_the_lineage() {
    let router = pair_router_with_the_override_on(true);
    let id = "conversation-1_t2";
    let classic = router.policy_registry.derive_rid_key(Some(id));
    assert_eq!(classic, Some("conversation-1"));
    assert_eq!(keyed(&router, id, id).await, (1, 1));
}
