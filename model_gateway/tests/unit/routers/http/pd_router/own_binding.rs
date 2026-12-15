//! Binding selection on the PD route with the gateway's own engine.

use std::{collections::BTreeSet, sync::PoisonError, time::Duration};

use serde_json::json;
use smg_grand_central::{
    document::PolicySpec,
    engine::{Candidate, InProcess, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
};
use smg_grpc_client::common_proto::{
    kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch,
};

use super::{
    stated_id::{pair_router_under, say, Said},
    tests::{create_test_pd_router, register_fleet, spawn_recording_stub, Shape},
    *,
};
use crate::{
    config::types::RouterConfig,
    policies::{
        kv_index::{
            event_monitor::{bench_support::IndexFeed, KvEventMonitor},
            index_backend::KvIndex,
        },
        EngineCaches,
    },
    routers::common::place_request::PROFILE_HEADER,
    tenant::TenantKey,
};

// Both headers carry values so the test can distinguish which key controls the decode.

/// Optional `x-tier`, the matching binding's key header, then the other binding's key header.
pub(super) const KEYED_ROWS: [(Option<&str>, &str, &str); 2] = [
    (Some("talk"), "x-talk", "x-chat"),
    (None, "x-chat", "x-talk"),
];

/// `x-tier: talk` selects `x-talk` for the decode ring. Other requests use `x-chat`.
pub(super) fn keyed_by_binding() -> PolicySpec {
    let sides = r#""plan":"pd-pair","profile":{"prefill":"turns","decode":"ring"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-tier","x-talk","x-chat"]}},
            "profiles":{{"turns":{{"pick":"round-robin"}},
                        "ring":{{"score":["consistent-hash"],"pick":"best"}}}},
            "sessions":{{
                "talk":{{"sticky_header":"x-talk","inflight_cap":65535,"sides":["decode"]}},
                "chat":{{"sticky_header":"x-chat","inflight_cap":65535,"sides":["decode"]}}}},
            "bindings":[
                {{"match":{{"model":"*","header":{{"name":"x-tier","values":["talk"]}}}},
                  {sides},"sessions":"talk"}},
                {{"match":{{"model":"*"}},{sides},"sessions":"chat"}}]}}"#
    );
    serde_json::from_str(&text).expect("a policy spec")
}

/// Keep one key fixed across the row and vary the other per pair.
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

// The cold binding starts at two blocks' worth of uncached tokens.

/// Tokens per block in the model's cache index.
const BLOCK: usize = 16;
const BOUND: usize = 2 * BLOCK;

#[derive(Debug)]
struct SaysProfile(Said, &'static str);

impl Lifecycle for SaysProfile {}

impl Scorer for SaysProfile {
    fn name(&self) -> &'static str {
        self.1
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        say(&self.0, self.1);
        out.fill(1.0);
        TieBand::NORMALIZED
    }
}

/// The policy registry must expose the spec's prompt requirements to the route. Supply the
/// event monitor as in `AppContextBuilder::engine_caches`. Addresses list both prefills first.
/// With `named`, only the warm binding allows an override, which selects both sides.
async fn estimating_router(named: bool) -> (PDRouter, Said, Arc<KvIndex>, [String; 4]) {
    let said = Said::default();
    let mut stages = StageRegistry::builtin();
    for word in ["cold", "warm", "named"] {
        let heard = Arc::clone(&said);
        let says = move || -> Box<dyn Scorer> { Box::new(SaysProfile(Arc::clone(&heard), word)) };
        stages.scorer(word, says).expect("a free name");
    }
    let sides = |prefill: &str| {
        format!(r#""plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"second"}}"#)
    };
    let takes_a_name = if named {
        r#","override":"allowed""#
    } else {
        ""
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"cold":{{"score":["cold"],"pick":"best"}},
                         "warm":{{"score":["warm"],"pick":"best"}},
                         "named":{{"score":["named"],"pick":"best"}},
                         "second":{{"pick":"round-robin"}}}},
            "bindings":[
                {{"match":{{"model":"*","uncached_tokens":{{"min":{BOUND}}}}},{cold}}},
                {{"match":{{"model":"*"}},{warm}{takes_a_name}}}]}}"#,
        cold = sides("cold"),
        warm = sides("warm"),
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let config = RouterConfig::default();
    let table = config.stage_table(Some(stages));
    let spec = config
        .hosted_policy(&document, &table)
        .unwrap_or_else(|refused| panic!("the gateway's own check takes the spec: {refused}"));

    let (policy, key_override) = (config.policy.clone(), config.routing_key_override.clone());
    let policies = PolicyRegistry::for_engine(policy, key_override);
    let events = Arc::new(KvEventMonitor::new());
    let index = Arc::new(KvIndex::chain());
    events.set_index(UNKNOWN_MODEL_ID, Arc::clone(&index));
    events.set_block_size(UNKNOWN_MODEL_ID, BLOCK);
    let engine = InProcess::new(spec);
    let caches = EngineCaches::of(Some(events), policies.lent_cell(), false);
    let caches = caches.expect("the monitor's caches");
    engine.affinity().set_indexes(Arc::new(caches));
    policies.set_engine(Box::leak(Box::new(engine)));
    let router = PDRouter {
        policy_registry: Arc::new(policies),
        ..create_test_pd_router()
    };
    let mut workers = Vec::new();
    for _ in 0..4 {
        workers.push(spawn_recording_stub("{}").await.0);
    }
    let workers: [String; 4] = workers.try_into().expect("four servers");
    for (prefill, decode) in [(0, 2), (1, 3)] {
        let decodes = [workers[decode].as_str()];
        register_fleet(&router, Shape::Parallel, &workers[prefill], &decodes);
    }
    (router, said, index, workers)
}

/// Token IDs must match the first block of the test prompts.
fn stores_first_block(index: &KvIndex, url: &str) {
    let held = KvBlock {
        block_hash: 1,
        token_ids: vec![7; BLOCK],
        block_size: i32::try_from(BLOCK).expect("a block's size"),
        ..Default::default()
    };
    let stored = KvCacheEvent {
        event_id: 1,
        data: Some(Data::Stored(KvBlocksStored {
            blocks: vec![held],
            ..Default::default()
        })),
    };
    let batch = KvEventBatch {
        events: vec![stored],
        ..Default::default()
    };
    let mut feed = IndexFeed::new(index, url).expect("a free worker number");
    feed.apply(index, &batch);
}

/// The holders table lasts one second. A busy machine may take longer to refresh it.
const READ_WITHIN: Duration = Duration::from_secs(10);

async fn decided_by(
    router: &PDRouter,
    said: &Said,
    stated: Option<&HeaderMap>,
    body: Value,
) -> Vec<String> {
    let tenant = TenantRequestMeta::new(TenantKey::new("test-tenant"));
    let body: GenerateRequest = serde_json::from_value(body).expect("a generate request");
    let answered = router.route_generate(stated, &tenant, body, UNKNOWN_MODEL_ID);
    let answered = answered.await;
    assert_eq!(answered.status(), StatusCode::OK);
    let whole = axum::body::to_bytes(answered.into_body(), usize::MAX).await;
    drop(whole.expect("the decode's answer"));
    let mut words = std::mem::take(&mut *said.lock().unwrap_or_else(PoisonError::into_inner));
    words.dedup();
    words
}

/// Only blocks held by prefills reduce the estimate for token IDs. Text has no indexed IDs,
/// so the full prompt counts at four bytes per token.
#[tokio::test]
async fn a_pair_takes_the_binding_its_estimated_uncached_tokens_name() {
    let (router, said, index, workers) = estimating_router(false).await;
    let ids = |tokens: usize| json!({ "input_ids": vec![7; tokens] });
    let text = |bytes: usize| json!({ "text": "x".repeat(bytes) });
    let decided = |body| decided_by(&router, &said, None, body);
    assert_eq!(decided(ids(BOUND)).await, ["cold"], "no block is held");
    assert_eq!(decided(ids(BOUND - 1)).await, ["warm"], "no block is held");
    // The first block in the model's index forces a fresh lookup on the next request.
    stores_first_block(&index, &workers[2]);
    assert_eq!(decided(ids(BOUND)).await, ["cold"], "a decode holds it");
    stores_first_block(&index, &workers[1]);
    let mut last = Vec::new();
    let read = async {
        loop {
            last = decided(ids(BOUND)).await;
            if last == ["warm"] {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    let read = tokio::time::timeout(READ_WITHIN, read).await;
    assert!(read.is_ok(), "a prefill's block is read: last {last:?}");
    let past = decided(ids(BOUND + BLOCK)).await;
    assert_eq!(past, ["cold"], "a block past it");
    let under = decided(ids(BOUND + BLOCK - 1)).await;
    assert_eq!(under, ["warm"], "under the bound past the block");
    let at_bound = decided(text(4 * BOUND)).await;
    assert_eq!(at_bound, ["cold"], "text at the bound");
    let under = decided(text(4 * BOUND - 1)).await;
    assert_eq!(under, ["warm"], "text under it");
}

#[tokio::test]
async fn a_pair_that_names_its_profile_takes_the_binding_its_estimate_names() {
    let (router, said, _index, _workers) = estimating_router(true).await;
    let mut naming = HeaderMap::new();
    naming.insert(PROFILE_HEADER.clone(), HeaderValue::from_static("named"));
    let ids = |tokens: usize| json!({ "input_ids": vec![7; tokens] });
    let decided = |stated, body| decided_by(&router, &said, stated, body);
    let at_bound = decided(Some(&naming), ids(BOUND)).await;
    assert_eq!(at_bound, ["cold"], "the first binding takes no name");
    let under = decided(Some(&naming), ids(BOUND - 1)).await;
    assert_eq!(under, ["named"], "the last binding takes the name");
    let unnamed = decided(None, ids(BOUND - 1)).await;
    assert_eq!(unnamed, ["warm"], "no name under the last binding");
}
