//! For caller matches, a pair's first selection uses the request's input. After the build drops
//! the body, retries reread the caller and priority header from the dispatch context. Changing
//! the tenant can change the binding. The retained plan supplies the retry's prompt.

use openai_protocol::model_card::ModelCard;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{Candidate, InProcess, RequestFacts, Scorer, ShadowKind, ShadowSide, TieBand},
    stages::{Lifecycle, StageRegistry},
};
use smg_grpc_client::common_proto::{
    kv_cache_event::Data, KvBlock, KvBlocksStored, KvCacheEvent, KvEventBatch,
};
use smg_worker::{identity::basic::ConnectionMode, test_support::no_health_check};

use super::{
    tests::{prepared_ctx_of, register_pd_workers, retained_plan, round_robin_pd_stage},
    *,
};
use crate::{
    config::RouterConfig,
    middleware::TenantRequestMeta,
    policies::{
        kv_index::{
            event_monitor::{bench_support::IndexFeed, KvEventMonitor},
            index_backend::KvIndex,
        },
        EngineCaches,
    },
    routers::{
        common::{
            place_request::callers::{asking, Said, OWN_TENANT},
            placement::tests::engine_on,
        },
        grpc::backend_client::BasicWorkerBuilder,
    },
    tenant::TenantKey,
};

const MODEL: &str = "test-model";

/// Record the profile without favoring any worker.
#[derive(Debug)]
pub(super) struct SaysProfile(pub(super) Said, pub(super) &'static str);

impl Lifecycle for SaysProfile {}

impl Scorer for SaysProfile {
    fn name(&self) -> &'static str {
        self.1
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        self.0.lock().expect("the profiles said").push(self.1);
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

/// `own` takes precedence. Other pairs above `default` match `high` even without tenant metadata.
fn pair_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let sides = |prefill: &str| {
        format!(r#""plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"decode"}}"#)
    };
    let bindings = format!(
        r#"{{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},{own}}},
           {{"match":{{"model":"*","priority":{{"min":1}}}},{high}}},
           {{"match":{{"model":"*"}},{rest}}}"#,
        own = sides("own"),
        high = sides("high"),
        rest = sides("rest"),
    );
    pair_stage_under(StageRegistry::stating_tenants, &bindings)
}

/// Only `own`, `high` and `rest` record names. The `decode` profile is silent on either side.
/// The wildcard caps priority at 200 even for `OWN_TENANT`, which has no explicit cap.
fn pair_stage_under(
    table: impl FnOnce(StageRegistry) -> StageRegistry,
    bindings: &str,
) -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let said = Said::default();
    let mut stages = StageRegistry::builtin();
    for word in ["own", "high", "rest"] {
        let heard = Arc::clone(&said);
        let says = move || -> Box<dyn Scorer> { Box::new(SaysProfile(Arc::clone(&heard), word)) };
        stages.scorer(word, says).expect("a free name");
    }
    let stages = table(stages);
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"{OWN_TENANT}":{{}},"*":{{"max_priority":200}}}},
            "profiles":{{"own":{{"score":["own"],"pick":"best"}},
                         "high":{{"score":["high"],"pick":"best"}},
                         "rest":{{"score":["rest"],"pick":"best"}},
                         "decode":{{"pick":"round-robin"}}}},
            "bindings":[{bindings}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    engine_on(
        &stage.policy_registry,
        spec.expect("the table takes the spec"),
    );
    (stage, registry, said)
}

/// With `budget`, the output limit gives the pair a budget to state alongside the caller.
fn pair_ctx(
    registry: &Arc<WorkerRegistry>,
    tenant: Option<&str>,
    class: Option<&'static str>,
    budget: bool,
) -> RequestContext {
    let mut body = serde_json::json!({"model": MODEL, "text": "Hello"});
    if budget {
        body["sampling_params"] = serde_json::json!({"max_new_tokens": 16});
    }
    let mut ctx = prepared_ctx_of(Arc::clone(registry), None, body);
    ctx.input.tenant_request_meta = tenant.map(|key| TenantRequestMeta::new(TenantKey::new(key)));
    ctx.input.headers = class.map(asking);
    ctx
}

/// Collapse consecutive repeats since the engine may call a scorer more than once per decision.
pub(super) fn said_since(said: &Said) -> Vec<&'static str> {
    let mut words = std::mem::take(&mut *said.lock().expect("the profiles said"));
    words.dedup();
    words
}

#[tokio::test]
async fn a_pairs_first_selection_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = pair_stage();
    for budget in [false, true] {
        for (tenant, class, profile) in [
            (Some(OWN_TENANT), None, "own"),
            (Some(OWN_TENANT), Some("interactive"), "own"),
            (Some("auth:other"), None, "rest"),
            (Some("auth:other"), Some("interactive"), "high"),
            (None, Some("interactive"), "high"),
            (None, None, "rest"),
        ] {
            let mut ctx = pair_ctx(&registry, tenant, class, budget);
            stage.execute(&mut ctx).await.expect("a pair");
            let row = format!("{tenant:?} {class:?}, a budget: {budget}");
            assert_eq!(said_since(&said), [profile], "{row}");
        }
    }
}

/// On retry, the demand's budget, if present, applies over the limit kept by the first decode.
#[tokio::test]
async fn a_pairs_retry_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = pair_stage();
    let plan = retained_plan(&[1, 2, 3]);
    for budget in [false, true] {
        for (tenant, class, profile) in [
            (OWN_TENANT, None, "own"),
            ("auth:other", Some("interactive"), "high"),
            ("auth:other", None, "rest"),
        ] {
            let mut first = pair_ctx(&registry, Some(tenant), class, budget);
            stage.execute(&mut first).await.expect("a pair");
            let row = format!("{tenant} {class:?}, a budget: {budget}");
            assert_eq!(said_since(&said), [profile], "{row}");

            let mut retry = Box::new(first).into_dispatch().expect("the build");
            for attempt in 1..=2 {
                stage.reselect(&mut retry, &plan).await.expect("a retry");
                assert_eq!(said_since(&said), [profile], "{row}, retry {attempt}");
            }

            let (next, next_profile) = match tenant {
                OWN_TENANT => ("auth:third", "rest"),
                _ => (OWN_TENANT, "own"),
            };
            retry.caller = Some(TenantRequestMeta::new(TenantKey::new(next)));
            retry.headers = None;
            stage.reselect(&mut retry, &plan).await.expect("a retry");
            assert_eq!(said_since(&said), [next_profile], "{row}, as {next}");
        }
    }
}

#[tokio::test]
async fn a_pairs_canary_by_tenants_takes_its_tenants_pairs_and_no_others() {
    let bindings = format!(
        r#"{{"match":{{"model":"*"}},
            "plan":"pd-pair","profile":{{"prefill":"rest","decode":"decode"}},
            "canary":{{"profile":{{"prefill":"own","decode":"high"}},
                       "tenants":["{OWN_TENANT}"]}}}}"#
    );
    let own = |stages: StageRegistry| RouterConfig::default().stage_table(Some(stages));
    let (stage, registry, said) = pair_stage_under(own, &bindings);
    let plan = retained_plan(&[1, 2, 3]);
    let rows: [(Option<&str>, &[&str]); 3] = [
        (Some(OWN_TENANT), &["own", "high"]),
        (Some("auth:other"), &["rest"]),
        (None, &["rest"]),
    ];
    for (tenant, profiles) in rows {
        let mut first = pair_ctx(&registry, tenant, None, false);
        stage.execute(&mut first).await.expect("a pair");
        assert_eq!(said_since(&said), profiles, "{tenant:?}");

        let mut retry = Box::new(first).into_dispatch().expect("the build");
        stage.reselect(&mut retry, &plan).await.expect("a retry");
        assert_eq!(said_since(&said), profiles, "{tenant:?}, the retry");
    }
}

/// Both prefills use the silent `decode` profile, so the recorded name identifies the decode.
#[tokio::test]
async fn a_canarys_pair_beside_two_decode_profiles_is_decided_by_its_own_binding() {
    let bindings = format!(
        r#"{{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},
            "plan":"pd-pair","profile":{{"prefill":"decode","decode":"high"}},
            "canary":{{"profile":{{"decode":"own"}},"tenants":["{OWN_TENANT}"]}}}},
           {{"match":{{"model":"*"}},
            "plan":"pd-pair","profile":{{"prefill":"decode","decode":"rest"}}}}"#
    );
    let own = |stages: StageRegistry| RouterConfig::default().stage_table(Some(stages));
    let (stage, registry, said) = pair_stage_under(own, &bindings);
    let rows = [
        (8, Some(OWN_TENANT), "own"),
        (8, Some("auth:other"), "high"),
        (7, Some(OWN_TENANT), "rest"),
        (7, None, "rest"),
    ];
    for (tokens, tenant, profile) in rows {
        let mut first = pair_ctx(&registry, tenant, None, false);
        first.state.preparation = Some(PreparationOutput::Generate {
            original_text: None,
            token_ids: vec![7; tokens],
        });
        stage.execute(&mut first).await.expect("a pair");
        let row = format!("{tokens} token ids, {tenant:?}");
        assert_eq!(said_since(&said), [profile], "{row}");

        let plan = retained_plan(&vec![7; tokens]);
        let mut retry = Box::new(first).into_dispatch().expect("the build");
        stage.reselect(&mut retry, &plan).await.expect("a retry");
        assert_eq!(said_since(&said), [profile], "{row}, the retry");
    }
}

const PREFILLS: [&str; 2] = ["grpc://127.0.0.1:8000", "grpc://127.0.0.1:8001"];
const DECODES: [&str; 2] = ["grpc://127.0.0.1:8100", "grpc://127.0.0.1:8101"];

fn host(stage: &WorkerSelectionStage, text: &str) {
    host_saying(stage, text, &[]);
}

async fn placed_pair(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    tokens: usize,
    key: Option<&str>,
) -> (String, String) {
    let stated: Vec<_> = key.map(|key| ("x-talk", key)).into_iter().collect();
    placed_stating(stage, registry, tokens, &stated).await
}

/// Return the worker URLs in (prefill, decode) order.
async fn placed_stating(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    tokens: usize,
    stated: &[(&'static str, &str)],
) -> (String, String) {
    let mut ctx = pair_ctx(registry, None, None, false);
    ctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; tokens],
    });
    ctx.input.headers = (!stated.is_empty()).then(|| {
        let mut headers = HeaderMap::new();
        for &(name, value) in stated {
            headers.insert(name, value.parse().expect("a header value"));
        }
        headers
    });
    stage.execute(&mut ctx).await.expect("a pair");
    match ctx.state.workers.as_ref().expect("a selection") {
        WorkerSelection::Disaggregated {
            prefill, decode, ..
        } => (prefill.url().to_owned(), decode.worker().url().to_owned()),
        WorkerSelection::Single { .. } => panic!("a pair"),
    }
}

/// Both sides have a free alternative to their gold worker. Short prompts have no label constraint.
fn gold_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    let sides = [
        (PREFILLS, WorkerType::Prefill, [false, true]),
        (DECODES, WorkerType::Decode, [true, false]),
    ];
    for (urls, side, gold) in sides {
        for (url, gold) in urls.into_iter().zip(gold) {
            let worker = BasicWorkerBuilder::new(url)
                .model(ModelCard::new(MODEL))
                .worker_type(side)
                .connection_mode(ConnectionMode::Grpc)
                .health_config(no_health_check());
            let worker = if gold {
                worker.label("tier", "gold")
            } else {
                worker
            };
            let registered = registry.register(Arc::new(worker.build()));
            registered.expect("a worker registers");
        }
    }
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let sides = r#""plan":"pd-pair","profile":{"prefill":"first","decode":"second"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"labels":["tier=gold"]}},
            "profiles":{{"first":{{"pick":"round-robin"}},
                         "second":{{"pick":"round-robin"}}}},
            "bindings":[
                {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},
                  "labels":["tier=gold"],{sides}}},
                {{"match":{{"model":"*"}},{sides}}}]}}"#
    );
    host(&stage, &text);
    (stage, registry)
}

#[tokio::test]
async fn a_long_prompts_pair_is_held_to_the_labels_of_its_own_binding() {
    let (stage, registry) = gold_stage();
    let gold = (PREFILLS[1].to_owned(), DECODES[0].to_owned());
    for turn in 0..4 {
        let pair = placed_pair(&stage, &registry, 8, None).await;
        assert_eq!(pair, gold, "a long prompt, turn {turn}");
    }
    let (mut prefills, mut decodes) = (Vec::new(), Vec::new());
    for _ in 0..4 {
        let (prefill, decode) = placed_pair(&stage, &registry, 7, None).await;
        prefills.push(prefill);
        decodes.push(decode);
    }
    for mut side in [prefills, decodes] {
        side.sort_unstable();
        side.dedup();
        assert_eq!(side.len(), 2, "a short prompt takes both in turn");
    }
}

/// An `inflight_cap` of 65535 leaves sessions uncapped here and in [`ringed_stage`].
fn shadowed_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"]},
        "profiles":{"first":{"pick":"round-robin"},
                    "second":{"pick":"round-robin"},
                    "twin":{"pick":"round-robin"}},
        "sessions":{"sticky":{"sticky_header":"x-talk","inflight_cap":65535}},
        "bindings":[{"match":{"model":"*"},
            "plan":"pd-pair","profile":{"prefill":"first","decode":"second"},
            "sessions":"sticky",
            "shadow":{"prefill":"twin","decode":"twin"}}]}"#;
    host(&stage, text);
    (stage, registry)
}

/// For binding `place`, return prefill then decode counts as (agreed, other worker, rest).
/// The last count includes skips. These tests expect one decision over both lists per pair,
/// including in encode mode, and no shadow counts for other sides of that binding.
pub(super) fn side_shadows(stage: &WorkerSelectionStage, place: u32) -> [[u64; 3]; 2] {
    let engine = stage.policy_registry.engine().expect("the engine");
    let mut counted = [[0; 3]; 2];
    let _ = engine.shadow_counts(|count| {
        let side = match count.side {
            _ if count.binding != place => return,
            ShadowSide::Prefill => &mut counted[0],
            ShadowSide::Decode => &mut counted[1],
            other => return assert_eq!(count.count, 0, "{other:?} counts none"),
        };
        let kind = match count.kind {
            ShadowKind::Agreed => &mut side[0],
            ShadowKind::OtherTarget => &mut side[1],
            _ => &mut side[2],
        };
        *kind += count.count;
    });
    counted
}

/// `named` enables both sides' shadows per binding, long prompts first.
fn shadowed_by_size_stage(named: [bool; 2]) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let sides = |named: bool| {
        let shadow = r#","shadow":{"prefill":"twin","decode":"twin"}"#;
        let shadow = if named { shadow } else { "" };
        format!(r#""plan":"pd-pair","profile":{{"prefill":"first","decode":"second"}}{shadow}"#)
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"first":{{"pick":"round-robin"}},
                         "second":{{"pick":"round-robin"}},
                         "twin":{{"pick":"round-robin"}}}},
            "bindings":[
                {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},{long}}},
                {{"match":{{"model":"*"}},{rest}}}]}}"#,
        long = sides(named[0]),
        rest = sides(named[1]),
    );
    host(&stage, &text);
    (stage, registry)
}

/// A binding without shadows borrows none from the other binding, even on retry.
#[tokio::test]
async fn a_pairs_shadows_beside_a_match_are_counted_under_its_own_binding() {
    let rows = [
        ([true, true], 8, [1, 0]),
        ([true, true], 7, [0, 1]),
        ([true, false], 8, [1, 0]),
        ([true, false], 7, [0, 0]),
        ([false, true], 8, [0, 0]),
        ([false, true], 7, [0, 1]),
    ];
    for (named, tokens, asked) in rows {
        let (stage, registry) = shadowed_by_size_stage(named);
        let row = format!("{named:?}, {tokens} token ids");
        let counted = |pairs: u64, what: &str| {
            for (place, asked) in (0..).zip(asked) {
                for [agreed, other, rest] in side_shadows(&stage, place) {
                    let read = (agreed + other, rest);
                    assert_eq!(read, (asked * pairs, 0), "{row}, {what}, binding {place}");
                }
            }
        };
        let mut first = pair_ctx(&registry, None, None, false);
        first.state.preparation = Some(PreparationOutput::Generate {
            original_text: None,
            token_ids: vec![7; tokens],
        });
        stage.execute(&mut first).await.expect("a pair");
        counted(1, "the first selection");

        let plan = retained_plan(&vec![7; tokens]);
        let mut retry = Box::new(first).into_dispatch().expect("the build");
        stage.reselect(&mut retry, &plan).await.expect("a retry");
        counted(2, "the retry");
    }
}

/// Shadows follow pins, use their own stages for a new key and still run without a key.
#[tokio::test]
async fn a_pairs_shadows_are_counted_beside_the_sides_its_sessions_rule_places() {
    let (stage, registry) = shadowed_stage();
    let first = placed_pair(&stage, &registry, 3, Some("a")).await;
    let unpinned = side_shadows(&stage, 0);
    for [agreed, other, rest] in unpinned {
        assert_eq!((agreed + other, rest), (1, 0), "no pin: {unpinned:?}");
    }

    let next = placed_pair(&stage, &registry, 3, Some("a")).await;
    assert_eq!(next, first, "the key's next pair follows its pins");
    let pinned = side_shadows(&stage, 0);
    for ([agreed, other, rest], [before, others, _]) in pinned.into_iter().zip(unpinned) {
        let grew = (agreed, other, rest) == (before + 1, others, 0);
        assert!(grew, "the pins: {unpinned:?} then {pinned:?}");
    }

    placed_pair(&stage, &registry, 3, None).await;
    let unkeyed = side_shadows(&stage, 0);
    for [agreed, other, rest] in unkeyed {
        assert_eq!((agreed + other, rest), (3, 0), "no key: {unkeyed:?}");
    }
}

fn host_saying(stage: &WorkerSelectionStage, text: &str, says: &[&'static str]) -> Said {
    let (spec, said) = hosted_spec(text, says);
    engine_on(&stage.policy_registry, spec);
    said
}

/// Use the gateway's own validation table augmented with [`SaysProfile`] for each name in `says`.
fn hosted_spec(text: &str, says: &[&'static str]) -> (AppliedSpec, Said) {
    let said = Said::default();
    let mut stages = StageRegistry::builtin();
    for &word in says {
        let heard = Arc::clone(&said);
        let scorer = move || -> Box<dyn Scorer> { Box::new(SaysProfile(Arc::clone(&heard), word)) };
        stages.scorer(word, scorer).expect("a free name");
    }
    let document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    let config = RouterConfig::default();
    let table = config.stage_table(Some(stages));
    let spec = config
        .hosted_policy(&document, &table)
        .unwrap_or_else(|refused| panic!("the gateway's own check takes the spec: {refused}"));
    (spec, said)
}

/// With both canaries at 100%, their decode profiles should handle every pair in this test.
fn canaried_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let sides = |canary: &str| {
        format!(
            r#""plan":"pd-pair","profile":{{"prefill":"first","decode":"own"}},
               "canary":{{"profile":{{"decode":"{canary}"}},"percent":100}}"#
        )
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"first":{{"pick":"round-robin"}},
                         "own":{{"score":["own"],"pick":"best"}},
                         "long":{{"score":["long"],"pick":"best"}},
                         "short":{{"score":["short"],"pick":"best"}}}},
            "bindings":[
                {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},{long}}},
                {{"match":{{"model":"*"}},{short}}}]}}"#,
        long = sides("long"),
        short = sides("short"),
    );
    let said = host_saying(&stage, &text, &["own", "long", "short"]);
    (stage, registry, said)
}

#[tokio::test]
async fn a_canarys_pair_is_decoded_by_the_profile_of_its_own_bindings_canary() {
    let (stage, registry, said) = canaried_stage();
    for (tokens, profile) in [(8, "long"), (7, "short"), (8, "long"), (7, "short")] {
        placed_pair(&stage, &registry, tokens, None).await;
        assert_eq!(said_since(&said), [profile], "{tokens} token ids");
    }
}

fn ringed_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let rule = r#""sessions":"sticky""#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-talk"]}},
            "profiles":{{"first":{{"pick":"round-robin"}},
                         "second":{{"pick":"round-robin"}},
                         "ring":{{"score":["consistent-hash"],"pick":"best"}}}},
            "sessions":{{"sticky":{{"sticky_header":"x-talk","inflight_cap":65535}}}},
            "bindings":[
                {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},"plan":"pd-pair",
                  "profile":{{"prefill":"first","decode":"ring"}},{rule}}},
                {{"match":{{"model":"*"}},"plan":"pd-pair",
                  "profile":{{"prefill":"first","decode":"second"}},{rule}}}]}}"#
    );
    host(&stage, &text);
    (stage, registry)
}

fn workers_of(placed: &[(String, String)], decodes: bool) -> usize {
    let side = |(prefill, decode): &(String, String)| {
        let worker = if decodes { decode } else { prefill };
        worker.clone()
    };
    let mut took: Vec<String> = placed.iter().map(side).collect();
    took.sort_unstable();
    took.dedup();
    took.len()
}

/// Fresh keys keep session pins from masking either side's choice.
#[tokio::test]
async fn a_long_prompts_pair_is_decoded_where_its_key_stands_on_the_ring() {
    let (stage, registry) = ringed_stage();
    let ring = stage.policy_registry.hash_ring(&registry, MODEL);
    let ring = ring.expect("the model's ring");
    let mut long = Vec::new();
    for n in 0..16 {
        let key = format!("talk-{n}");
        let owner = ring.find_healthy_url(&key, |url| DECODES.contains(&url));
        let pair = placed_pair(&stage, &registry, 8, Some(key.as_str())).await;
        assert_eq!(Some(pair.1.as_str()), owner, "the ring's decode of {key}");
        long.push(pair);
    }
    assert_eq!(workers_of(&long, true), 2, "the keys' decodes: {long:?}");
    assert_eq!(workers_of(&long, false), 2, "their prefills: {long:?}");

    let mut short = Vec::new();
    for n in 0..4 {
        let key = format!("short-{n}");
        let (_, decode) = placed_pair(&stage, &registry, 7, Some(key.as_str())).await;
        short.push(decode);
    }
    assert_ne!(short[0], short[1], "a short prompt's decodes: {short:?}");
    assert_eq!(short[..2], short[2..], "taken in turn: {short:?}");
}

fn keyed_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let sides = |rule: &str| {
        format!(
            r#""plan":"pd-pair","profile":{{"prefill":"first","decode":"ring"}},
               "sessions":"{rule}""#
        )
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-talk","x-chat"]}},
            "profiles":{{"first":{{"pick":"round-robin"}},
                         "ring":{{"score":["consistent-hash"],"pick":"best"}}}},
            "sessions":{{"talk":{{"sticky_header":"x-talk","sides":["decode"]}},
                         "chat":{{"sticky_header":"x-chat","sides":["decode"]}}}},
            "bindings":[
                {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},{long}}},
                {{"match":{{"model":"*"}},{short}}}]}}"#,
        long = sides("talk"),
        short = sides("chat"),
    );
    host(&stage, &text);
    (stage, registry)
}

/// Both headers are present so a lookup by the wrong sessions rule can pick a different decode.
#[tokio::test]
async fn a_pair_is_decoded_where_the_key_of_its_own_binding_stands_on_the_ring() {
    let (stage, registry) = keyed_stage();
    let ring = stage.policy_registry.hash_ring(&registry, MODEL);
    let ring = ring.expect("the model's ring");
    for (tokens, long) in [(8, true), (7, false)] {
        let mut placed = Vec::new();
        for n in 0..16 {
            let (talk, chat) = (format!("talk-{n}"), format!("chat-{n}"));
            let stated = [("x-talk", talk.as_str()), ("x-chat", chat.as_str())];
            let key = if long { &talk } else { &chat };
            let owner = ring.find_healthy_url(key, |url| DECODES.contains(&url));
            let pair = placed_stating(&stage, &registry, tokens, &stated).await;
            assert_eq!(Some(pair.1.as_str()), owner, "the ring's decode of {key}");
            placed.push(pair);
        }
        assert_eq!(workers_of(&placed, true), 2, "the decodes: {placed:?}");
    }
}

/// Tokens per cache block. Pair and encode tests share this size and the `BOUND` threshold.
pub(super) const BLOCK: usize = 16;
pub(super) const BOUND: usize = 2 * BLOCK;

fn estimating_stage() -> (
    WorkerSelectionStage,
    Arc<WorkerRegistry>,
    Said,
    Arc<KvIndex>,
) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let sides = |prefill: &str| {
        format!(r#""plan":"pd-pair","profile":{{"prefill":"{prefill}","decode":"second"}}"#)
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"cold":{{"score":["cold"],"pick":"best"}},
                         "warm":{{"score":["warm"],"pick":"best"}},
                         "second":{{"pick":"round-robin"}}}},
            "bindings":[
                {{"match":{{"model":"*","uncached_tokens":{{"min":{BOUND}}}}},{cold}}},
                {{"match":{{"model":"*"}},{warm}}}]}}"#,
        cold = sides("cold"),
        warm = sides("warm"),
    );
    let (spec, said) = hosted_spec(&text, &["cold", "warm"]);
    let policies = &stage.policy_registry;
    let engine = InProcess::new(spec);
    let index = index_handed_to(&engine, policies, MODEL);
    policies.set_engine(Box::leak(Box::new(engine)));
    (stage, registry, said, index)
}

/// Use the gateway's `AppContext::engine_caches` wiring so pair and encode tests read the
/// same kind of cache-event index.
pub(super) fn index_handed_to(
    engine: &InProcess,
    policies: &PolicyRegistry,
    model: &str,
) -> Arc<KvIndex> {
    let events = Arc::new(KvEventMonitor::new());
    let index = Arc::new(KvIndex::chain());
    events.set_index(model, Arc::clone(&index));
    events.set_block_size(model, BLOCK);
    let caches = EngineCaches::of(Some(events), policies.lent_cell(), false);
    let caches = caches.expect("the monitor's caches");
    engine.affinity().set_indexes(Arc::new(caches));
    index
}

fn stores_first_block(index: &KvIndex, url: &str) {
    stores_blocks(index, url, 1);
}

/// The chain must match the prefix of token ID 7 repeated in the pair and encode prompts.
pub(super) fn stores_blocks(index: &KvIndex, url: &str, blocks: i64) {
    let held = |block_hash| KvBlock {
        block_hash,
        token_ids: vec![7; BLOCK],
        block_size: i32::try_from(BLOCK).expect("a block's size"),
        ..Default::default()
    };
    let stored = KvCacheEvent {
        event_id: 1,
        data: Some(Data::Stored(KvBlocksStored {
            blocks: (1..=blocks).map(held).collect(),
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

/// The engine caches the table of block holders for one second. Allow for a busy machine.
pub(super) const READ_WITHIN: Duration = Duration::from_secs(10);

async fn decided_by(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    said: &Said,
    tokens: usize,
) -> Vec<&'static str> {
    placed_pair(stage, registry, tokens, None).await;
    said_since(said)
}

/// The estimate counts the whole prompt unless a prefill holds a prefix. Decode blocks don't count.
#[tokio::test]
async fn a_pair_takes_the_binding_its_estimated_uncached_tokens_name() {
    let (stage, registry, said, index) = estimating_stage();
    let decided = |tokens| decided_by(&stage, &registry, &said, tokens);
    assert_eq!(decided(BOUND).await, ["cold"], "no block is held");
    assert_eq!(decided(BOUND - 1).await, ["warm"], "no block is held");
    stores_first_block(&index, DECODES[0]);
    assert_eq!(decided(BOUND).await, ["cold"], "a decode holds the block");
    // Once the list of holders refreshes, the estimate excludes the prefill's cached block.
    stores_first_block(&index, PREFILLS[1]);
    let mut last = Vec::new();
    let read = async {
        loop {
            last = decided(BOUND).await;
            if last == ["warm"] {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    };
    let read = tokio::time::timeout(READ_WITHIN, read).await;
    assert!(read.is_ok(), "a prefill's block is read: last {last:?}");
    assert_eq!(decided(BOUND + BLOCK).await, ["cold"], "one block past it");
    assert_eq!(
        decided(BOUND + BLOCK - 1).await,
        ["warm"],
        "under the bound"
    );
}
