//! The id a pair's request states to Grand Central on the pair route. The
//! engine is stated the body's own id, as the regular route states it, and
//! derives the request's key of it by its document's rule. The first
//! case's gateway starts the engine by its own start, under a supplied
//! document. The next three stand with the sticky override on, under the
//! document the gateway's settings make or one that keeps the lineage.
//!
//! The last case keys a pair by a header. Under a supplied document whose
//! bindings state a routing key each, beside a match on the request, a
//! pair is decoded by the key of its own binding.

use std::{
    collections::BTreeSet,
    sync::{Mutex, PoisonError},
};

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

// ---- under a supplied spec -----------------------------------------------------------------

/// The case's stage, as its table and its document name it.
const STAGE: &str = "notes-the-key";

/// The id the first case's body states: a conversation's second turn.
const OWN_ID: &str = "conversation-1_t2";

/// What a prefill engine answers a pair that goes out prefill first.
const PREFILL_ANSWER: &str =
    r#"{"kv_transfer_params":{"remote_engine_id":"eng0","remote_block_ids":[1,2]}}"#;

/// What a decode engine answers a chat.
const CHAT_ANSWER: &str = r#"{"object":"chat.completion"}"#;

/// What the scorer and the prefill's server said, in the order they said
/// it.
type Said = Arc<Mutex<Vec<String>>>;

fn say(said: &Said, word: impl Into<String>) {
    let mut said = said.lock().unwrap_or_else(PoisonError::into_inner);
    said.push(word.into());
}

/// The word [`NotesKey`] writes down for a request keyed by `key`.
fn keyed_by(key: &str) -> String {
    format!("key {}", fingerprint(key.as_bytes()))
}

/// A scorer that writes down the fingerprint of each request's key, as the
/// engine derived the key of the id it was stated. A request with no key
/// reads zero.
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

/// A pair router of a gateway that runs Grand Central under a supplied
/// document, and the load monitor its engine reads. The document is the
/// stock pair document with four things of the case's own: its bindings
/// read a request's key from the body's own id alone and take no lineage
/// off, [`STAGE`] alone ranks the decode side, the decode is picked behind
/// the prefill, and the engine keeps every decision an id names. The
/// gateway's sticky override is off, so the route derives no key of the
/// id: beside that override the gateway's start takes a supplied document
/// only where it is the one the flags make.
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
    for binding in &mut document.bindings {
        let mut source = KeySourceSpec::default();
        source.rid = true;
        binding.routing_key = Some(RoutingKeySpec::of(vec![source]));
    }
    pair_router_under(document, Some(stages))
}

/// A pair router of a gateway that runs Grand Central under the supplied
/// `document`, and the load monitor its engine reads. The gateway's own
/// start checks the document and starts the engine, over `stages` or over
/// the gateway's own table.
fn pair_router_under(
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

/// A server that answers `reply`, and writes `word` down for each request
/// where it is given one.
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

/// Under a supplied spec whose bindings read a request's key from the
/// body's own id, the engine keys a pair by the id its body states, whole:
/// the document takes no lineage off, so the turn stays. The decode side's
/// scorer is asked at the pair's first decision and again behind the
/// prefill's answer, and each request it is shown is keyed by that id. How
/// often one decision asks its scorer is the engine's own, so each side of
/// the prefill's answer holds one ask or more.
///
/// The gateway's sticky override is off, so the route derives no key of
/// the id: stated that key in the id's place, the engine keyed no pair. It
/// holds under prefill admission too.
///
/// The decision the engine kept of the pair is found by that id too, as a
/// single request's is: the id a request states is what its kept decision
/// is filed under.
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

// ---- with the sticky override on -----------------------------------------------------------

/// A pair router of a gateway that runs Grand Central with its sticky
/// override on, under the document its own settings make:
/// `consistent_hashing` sides. Where `keeps_lineage` is set the document
/// differs in one thing: its bindings take no lineage off a key. A gateway
/// runs such a document beside the override where a controller pushes it:
/// its own start takes none there but the one its flags make. So the engine
/// is set by hand. One prefill engine and three decode engines stand in
/// the registry, and no request is sent to any.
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
        let bindings = document.bindings.iter_mut();
        for key in bindings.filter_map(|binding| binding.routing_key.as_mut()) {
            key.strip_lineage = false;
        }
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

/// How the pair's selection keys a request whose body states `id`: the
/// decode worker's count of keyed requests in flight, and its count under
/// `key`, both read while the pair's guards hold. The inputs are the
/// attempt's own: the key the route derives of the id, which it states as
/// the id too, and the body's own id by its reader.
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

/// Under the document the gateway's own settings make, a pair keys as it
/// did at the two edges of the classic key. An id over the key's byte cap
/// gives no key: the route derives none, and the engine passes the id over
/// by the same bound. An id that is nothing but a suffix keys as itself,
/// by the route's rule and by the document's.
#[tokio::test]
async fn a_pair_keys_as_before_at_the_edges_of_the_classic_key() {
    let router = pair_router_with_the_override_on(false);
    let over_the_cap = "k".repeat(ROUTING_KEY_HINT_MAX_BYTES + 1);
    assert_eq!(keyed(&router, &over_the_cap, &over_the_cap).await, (0, 0));
    assert_eq!(keyed(&router, "_t2", "_t2").await, (1, 1));
}

/// Under that document a pair whose id holds two turn suffixes keys as the
/// classic override keys it: the document's rule takes one suffix off the
/// id the body states. Stated the route's derived key in the id's place,
/// the engine took the second suffix off too, and keyed the pair one level
/// coarser.
#[tokio::test]
async fn a_pair_of_two_turn_suffixes_keys_as_the_classic_override_keys_it() {
    let router = pair_router_with_the_override_on(false);
    let id = "conversation_t1_t2";
    let classic = router.policy_registry.derive_rid_key(Some(id));
    assert_eq!(classic, Some("conversation_t1"));
    assert_eq!(keyed(&router, id, "conversation_t1").await, (1, 1));
}

/// Under a document that keeps the lineage, with the override on, the
/// engine keys a pair turn by turn: by the id its body states, whole.
/// Stated the route's derived key in the id's place, which has lost the
/// turn, the engine keyed every turn of a conversation as one.
#[tokio::test]
async fn a_pair_keys_turn_by_turn_under_a_document_that_keeps_the_lineage() {
    let router = pair_router_with_the_override_on(true);
    let id = "conversation-1_t2";
    let classic = router.policy_registry.derive_rid_key(Some(id));
    assert_eq!(classic, Some("conversation-1"));
    assert_eq!(keyed(&router, id, id).await, (1, 1));
}

// ---- a key of a binding's own, beside a match on the request -------------------------------

/// The rows of the cases that key a pair by its own binding. A row names
/// what its pairs carry under `x-tier`, or nothing, then the header their
/// own binding keys them by, then the header the other binding keys by.
pub(super) const KEYED_ROWS: [(Option<&str>, &str, &str); 2] = [
    (Some("talk"), "x-talk", "x-chat"),
    (None, "x-chat", "x-talk"),
];

/// A spec whose two `pd-pair` bindings state a routing key each, told
/// apart by a header of the request. A pair under `x-tier: talk` is keyed
/// by the header `x-talk`, and every other pair by `x-chat`. Each binding
/// decodes by the hash ring over its key, and takes its prefills in turn.
pub(super) fn keyed_by_binding() -> PolicySpec {
    let sides = r#""plan":"pd-pair","profiles":{"prefill":"turns","decode":"ring"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-tier","x-talk","x-chat"]}},
            "profiles":{{"turns":{{"pick":"round-robin"}},
                        "ring":{{"score":["consistent-hash"],"pick":"best"}}}},
            "bindings":[
                {{"match":{{"model":"*","header":{{"name":"x-tier","values":["talk"]}}}},
                  {sides},"routing_key":{{"sources":[{{"header":"x-talk"}}]}}}},
                {{"match":{{"model":"*"}},
                  {sides},"routing_key":{{"sources":[{{"header":"x-chat"}}]}}}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// The headers of the pair `n` of a row: the row's value of `x-tier` where
/// it has one, one value under the header `kept`, the same for the whole
/// row, and a value of the pair's own under the header `varied`.
pub(super) fn stating(
    tier: Option<&'static str>,
    kept: &'static str,
    varied: &'static str,
    n: usize,
) -> HeaderMap {
    let mut stated = HeaderMap::new();
    if let Some(tier) = tier {
        stated.insert("x-tier", HeaderValue::from_static(tier));
    }
    stated.insert(kept, HeaderValue::from_static("one"));
    let own = format!("{varied}-{n}");
    stated.insert(varied, own.parse().expect("a header value"));
    stated
}

/// The decode engine of one pair whose request carries `stated`, by its
/// address. The pair is selected as the route selects it, and let go.
async fn decode_under(router: &PDRouter, stated: &HeaderMap) -> String {
    let inputs = PlacementInputs {
        headers: Some(stated),
        ..Default::default()
    };
    let nothing = placement::Stated::nothing;
    let selected = router
        .select_pd_pair_with_admission(UNKNOWN_MODEL_ID, inputs, None, nothing, || None)
        .await;
    let ((_, decode), guards) = selected.expect("the engine places the pair");
    drop(guards);
    decode.url().to_owned()
}

/// Under a supplied spec whose two `pd-pair` bindings state a routing key
/// each, beside a match on a header of the request, the engine decodes a
/// pair of the pair route by the key of the pair's own binding. The
/// gateway's own start takes the spec. Every pair carries a value under
/// both key headers. Sixteen pairs of one key keep one decode, whatever
/// the other header says, and sixteen keys take more than one.
#[tokio::test]
async fn a_pair_is_decoded_by_the_key_of_its_own_binding_beside_a_request_match() {
    let (router, _monitor) = pair_router_under(keyed_by_binding(), None);
    let decodes = [
        "http://decode-1:1",
        "http://decode-2:1",
        "http://decode-3:1",
    ];
    register_fleet(&router, Shape::Sequential, "http://prefill:1", &decodes);
    for (tier, own, other) in KEYED_ROWS {
        for (kept, varied) in [(own, other), (other, own)] {
            let mut decoded = BTreeSet::new();
            for n in 0..16 {
                let stated = stating(tier, kept, varied, n);
                decoded.insert(decode_under(&router, &stated).await);
            }
            let row = format!("x-tier: {tier:?}, one value of {kept}");
            assert_eq!(decoded.len() == 1, kept == own, "{row}: {decoded:?}");
        }
    }
}
