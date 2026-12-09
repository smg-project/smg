//! The cases of the binding a pair's request takes on the pair route, in a
//! gateway alone. Under a supplied document whose bindings state a sessions
//! rule each, beside a match on the request, a pair is decoded by the key of
//! its own binding. Under a spec whose two bindings the estimate of a
//! prompt's uncached tokens tells apart, a generate request of token ids,
//! and one of text, takes the binding its estimate names. So does a pair
//! that names its profile, under a last binding that takes a name.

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

// ---- a sessions key beside a match on the request -------------------------------

/// The rows of the cases that key a pair by its own binding. A row names
/// what its pairs carry under `x-tier`, or nothing, then the header their
/// own binding keys them by, then the header the other binding keys by.
pub(super) const KEYED_ROWS: [(Option<&str>, &str, &str); 2] = [
    (Some("talk"), "x-talk", "x-chat"),
    (None, "x-chat", "x-talk"),
];

/// A spec whose two `pd-pair` bindings name a sessions rule each, told
/// apart by a header of the request. A pair under `x-tier: talk` is keyed
/// by the header `x-talk`, and every other pair by `x-chat`. Each binding
/// decodes by the hash ring over its key, and takes its prefills in turn.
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

/// Under a supplied spec whose two `pd-pair` bindings state a sessions rule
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

// ---- a match by the estimate of a prompt's uncached tokens ---------------------------------

/// The block size of the model's index of cache events in tokens, and the
/// bound of the first binding's estimate under [`estimating_router`]: two
/// blocks.
const BLOCK: usize = 16;
const BOUND: usize = 2 * BLOCK;

/// A scorer that ranks every worker alike and says its profile's name for
/// each request it is shown.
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

/// A pair router over two prefills and two decodes, each a server that
/// answers, under a spec whose two `pd-pair` bindings are told apart by the
/// estimate of a prompt's uncached tokens. A pair estimated at [`BOUND`]
/// tokens or more takes the first binding, whose prefill profile says
/// `cold`. Every other pair takes the second, whose prefill profile says
/// `warm`. The spec is checked as a gateway checks the one it hosts, over
/// its own table with those scorers more.
///
/// With `named` the last binding lets a request name its profile
/// (`override: allowed`). The spec holds a third profile for such a name,
/// whose scorer says `named`: one name decides both sides of a pair.
///
/// The registry is the one a gateway makes where Grand Central places its
/// requests: its pair sides answer what the spec in force reads of a
/// request, so the route reads each body's prompt. The engine is set by
/// hand, with the caches that a gateway's start hands its own
/// (`AppContext::engine_caches`): the monitor of the workers' cache events,
/// which keeps the model's index and its block size. The index is handed
/// back with what the two profiles said and the four workers' addresses,
/// the two prefills first.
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

/// The cache events of the worker at `url` store the first block of the
/// token prompts that [`decided_by`] sends: the index learns that the
/// worker holds it.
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

/// How long the case waits for a list's holders to be read again: the
/// engine reads them off a table that stands for a second, and a busy
/// machine may take longer.
const READ_WITHIN: Duration = Duration::from_secs(10);

/// The profiles that say a word for one generate request of `body`
/// through the pair route, answered whole. The request carries `stated`,
/// its headers.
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

/// The estimate of a prompt's uncached tokens chooses a pair's binding on
/// the pair route. A generate request of token ids states them, and the
/// engine reads the estimate off the workers' cache events, over the
/// pair's prefills. While no prefill holds a block a prompt is estimated
/// whole: a pair at the bound takes the first binding, and a shorter one
/// the second. A decode that stores the prompt's first block changes
/// nothing: what a decode holds is not read. Once a prefill's events store
/// that block the estimate is what lies past it: the pair at the bound
/// takes the second binding, and a pair one block longer the first. The
/// engine reads a list's holders off a table that stands for a second, so
/// the pair at the bound is asked again until the prefill's block is read.
/// A wait that runs out says the pair's last reading.
///
/// A generate request of text states its text. The engine sizes it at four
/// bytes a token and estimates it whole, whatever a prefill holds: the
/// index holds blocks of token ids.
#[tokio::test]
async fn a_pair_takes_the_binding_its_estimated_uncached_tokens_name() {
    let (router, said, index, workers) = estimating_router(false).await;
    let ids = |tokens: usize| json!({ "input_ids": vec![7; tokens] });
    let text = |bytes: usize| json!({ "text": "x".repeat(bytes) });
    let decided = |body| decided_by(&router, &said, None, body);
    // No prefill holds a block: a prompt is estimated whole.
    assert_eq!(decided(ids(BOUND)).await, ["cold"], "no block is held");
    assert_eq!(decided(ids(BOUND - 1)).await, ["warm"], "no block is held");
    // A decode's events store the first block: nothing is read of it. The
    // model's first block reads the list's table again at once, so this
    // ask reads a fresh table and needs no wait.
    stores_first_block(&index, &workers[2]);
    assert_eq!(decided(ids(BOUND)).await, ["cold"], "a decode holds it");
    // A prefill's events store it: the estimate lies past the block, once
    // the list's table of holders is read again.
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
    // Text is sized at four bytes a token and estimated whole.
    let at_bound = decided(text(4 * BOUND)).await;
    assert_eq!(at_bound, ["cold"], "text at the bound");
    let under = decided(text(4 * BOUND - 1)).await;
    assert_eq!(under, ["warm"], "text under it");
}

/// A pair that names its profile is placed under the binding its estimate
/// names. The last binding lets a request name its profile, and the first
/// takes no name. A prompt at the bound is the first binding's: its prefill
/// profile says `cold`, whatever the request names. A shorter prompt is the
/// last binding's, and the profile it names decides both of its sides. With
/// no name that binding's own prefill profile says `warm`.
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
