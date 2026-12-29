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
    tests::{prepared_ctx_of, register_pd_workers, retained_plan, stage_without_engine},
    *,
};
use crate::{
    config::RouterConfig,
    engine_host::lent_trees::EngineCaches,
    kv_events::{
        event_monitor::{bench_support::IndexFeed, KvEventMonitor},
        index_backend::KvIndex,
    },
    middleware::TenantRequestMeta,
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

/// The wildcard caps priority at 200 even for `OWN_TENANT`, which has no explicit cap.
fn pair_stage_under(
    table: impl FnOnce(StageRegistry) -> StageRegistry,
    bindings: &str,
) -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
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
    let stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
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
    let stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
    let text = r#"{"apiVersion":"smg.policy/v1","generation":1,
        "view":{"headers":["x-talk"],"routing_key":{"sources":[{"header":"x-talk"}]}},
        "profiles":{"first":{"pick":"round-robin"},
                    "second":{"pick":"round-robin"},
                    "twin":{"pick":"round-robin"}},
        "sessions":{"sticky":{"inflight_cap":65535}},
        "bindings":[{"match":{"model":"*"},
            "plan":"pd-pair","profile":{"prefill":"first","decode":"second"},
            "sessions":"sticky",
            "compare":{"prefill":"twin","decode":"twin"}}]}"#;
    host(&stage, text);
    (stage, registry)
}

/// Counts are prefill then decode as (agreed, other worker, rest); the last includes skips.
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

fn shadowed_by_size_stage(named: [bool; 2]) -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
    let sides = |named: bool| {
        let shadow = r#","compare":{"prefill":"twin","decode":"twin"}"#;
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

fn canaried_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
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
    let stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
    let rule = r#""sessions":"sticky""#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-talk"],"routing_key":{{"sources":[{{"header":"x-talk"}}]}}}},
            "profiles":{{"first":{{"pick":"round-robin"}},
                         "second":{{"pick":"round-robin"}},
                         "ring":{{"score":["consistent-hash"],"pick":"best"}}}},
            "sessions":{{"sticky":{{"inflight_cap":65535}}}},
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
    let stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
    let sides = |rule: &str| {
        format!(
            r#""plan":"pd-pair","profile":{{"prefill":"first","decode":"ring"}},
               "sessions":"{rule}""#
        )
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-talk","x-chat"],"routing_key":{{"sources":[{{"header":"x-talk"}},{{"header":"x-chat"}}]}}}},
            "profiles":{{"first":{{"pick":"round-robin"}},
                         "ring":{{"score":["consistent-hash"],"pick":"best"}}}},
            "sessions":{{"talk":{{"sides":["decode"]}},
                         "chat":{{"sides":["decode"]}}}},
            "bindings":[
                {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},{long}}},
                {{"match":{{"model":"*"}},{short}}}]}}"#,
        long = sides("talk"),
        short = sides("chat"),
    );
    host(&stage, &text);
    (stage, registry)
}

#[tokio::test]
async fn a_pair_is_decoded_where_the_key_of_its_own_binding_stands_on_the_ring() {
    let (stage, registry) = keyed_stage();
    let ring = stage.policy_registry.hash_ring(&registry, MODEL);
    let ring = ring.expect("the model's ring");
    for (tokens, long) in [(8, true), (7, false)] {
        let mut placed = Vec::new();
        for n in 0..16 {
            let (talk, chat) = (format!("talk-{n}"), format!("chat-{n}"));
            let both = [("x-talk", talk.as_str()), ("x-chat", chat.as_str())];
            let fallback = [("x-chat", chat.as_str())];
            let (stated, key) = if long {
                (&both[..], &talk)
            } else {
                (&fallback[..], &chat)
            };
            let owner = ring.find_healthy_url(key, |url| DECODES.contains(&url));
            let pair = placed_stating(&stage, &registry, tokens, stated).await;
            assert_eq!(Some(pair.1.as_str()), owner, "the ring's decode of {key}");
            placed.push(pair);
        }
        assert_eq!(workers_of(&placed, true), 2, "the decodes: {placed:?}");
    }
}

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
    let stage = stage_without_engine(Arc::clone(&registry), WorkerSelectionMode::PrefillDecode);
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

#[tokio::test]
async fn a_pair_takes_the_binding_its_estimated_uncached_tokens_name() {
    let (stage, registry, said, index) = estimating_stage();
    let decided = |tokens| decided_by(&stage, &registry, &said, tokens);
    assert_eq!(decided(BOUND).await, ["cold"], "no block is held");
    assert_eq!(decided(BOUND - 1).await, ["warm"], "no block is held");
    stores_first_block(&index, DECODES[0]);
    assert_eq!(decided(BOUND).await, ["cold"], "a decode holds the block");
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

#[tokio::test]
async fn grpc_pd_worker_selection_bidirectional_overflow_and_load_guard_lifecycle() {
    use smg_grand_central::engine::{Members, WorkerData};
    use smg_worker::{
        labels::SUPPORTS_LOCAL_OVERFLOW_LABEL,
        load::state::{one_rank_load_reqs_only, LoadSnapshot},
    };
    use tokio::sync::watch;

    use crate::{
        config::PolicyConfig,
        routers::{
            common::{
                pair_index::PdWire,
                placement::{select_pair, PlacementInputs, Stated},
            },
            grpc::context::{CompletionItem, LoadGuards},
        },
    };

    let registry = Arc::new(WorkerRegistry::new());
    for i in 0..2 {
        let prefill = BasicWorkerBuilder::new(format!("grpc://prefill-{i}:30000"))
            .worker_type(WorkerType::Prefill)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(MODEL))
            .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
            .health_config(no_health_check())
            .build();
        let decode = BasicWorkerBuilder::new(format!("grpc://decode-{i}:30001"))
            .worker_type(WorkerType::Decode)
            .connection_mode(ConnectionMode::Grpc)
            .model(ModelCard::new(MODEL))
            .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
            .health_config(no_health_check())
            .build();
        registry.register(Arc::new(prefill)).unwrap();
        registry.register(Arc::new(decode)).unwrap();
    }
    let prefills: Vec<Arc<dyn Worker>> = registry.get_workers_filtered(
        Some(MODEL),
        Some(WorkerType::Prefill),
        Some(ConnectionMode::Grpc),
        None,
        false,
    );
    let decodes: Vec<Arc<dyn Worker>> = registry.get_workers_filtered(
        Some(MODEL),
        Some(WorkerType::Decode),
        Some(ConnectionMode::Grpc),
        None,
        false,
    );
    assert_eq!((prefills.len(), decodes.len()), (2, 2));

    let load_snapshot = |p_loads: [(i32, f64); 2], d_loads: [(i32, f64); 2]| {
        let mut entries = Vec::with_capacity(4);
        for (worker, (queued, kv)) in prefills.iter().zip(p_loads) {
            entries.push((
                worker.url().to_owned(),
                one_rank_load_reqs_only(queued, kv, 0.0),
            ));
        }
        for (worker, (queued, kv)) in decodes.iter().zip(d_loads) {
            entries.push((
                worker.url().to_owned(),
                one_rank_load_reqs_only(queued, kv, 0.0),
            ));
        }
        LoadSnapshot::from_loads_for_test(entries)
    };

    let (feed, loads) = watch::channel(load_snapshot(
        [(0, 0.20), (0, 0.30)],
        [(0, 0.20), (0, 0.30)],
    ));
    let doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 3,
                        "max_overflow_prompt_tokens": 16,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": {
                "rr": { "filter": ["healthy"], "pick": "round-robin" }
            },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" } }
            ]
        }"#,
    )
    .expect("valid overflow spec");
    let config = RouterConfig::default();
    let spec = config
        .hosted_policy(&doc, &config.stage_table(None))
        .expect("hosted overflow spec");
    let members = Arc::clone(&registry) as Arc<dyn Members>;
    let data = WorkerData::of(members, Some(loads), None);
    let (engine, task) = InProcess::start(spec, data);
    let mut task = std::pin::pin!(task);
    assert!(futures::poll!(&mut task).is_pending());

    let policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    policies.set_engine(engine);
    let prefill_admission = Arc::new(PrefillAdmission::new(3, 16, Duration::from_secs(1)));
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::clone(&policies),
        WorkerSelectionMode::PrefillDecode,
        Some(prefill_admission),
    );

    let select_tokens = |tokens: usize| {
        let registry = Arc::clone(&registry);
        let stage = &stage;
        async move {
            let mut ctx = prepared_ctx_of(
                registry,
                None,
                serde_json::json!({ "model": MODEL, "text": "hi" }),
            );
            ctx.state.preparation = Some(PreparationOutput::Generate {
                original_text: None,
                token_ids: vec![7; tokens],
            });
            stage.execute(&mut ctx).await.expect("selection succeeds");
            (
                ctx.state.workers.expect("workers"),
                ctx.state.pd_prefill_guard,
            )
        }
    };

    let (workers, guard) = select_tokens(8).await;
    assert!(matches!(workers, WorkerSelection::Disaggregated { .. }));
    assert!(guard.is_some());
    drop(guard);

    let _p0_guards: Vec<_> = (0..3)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&prefills[0]), None))
        .collect();
    let _p1_guards: Vec<_> = (0..3)
        .map(|_| WorkerLoadGuard::with_key(Arc::clone(&prefills[1]), None))
        .collect();
    feed.send(load_snapshot(
        [(3, 0.25), (3, 0.25)],
        [(0, 0.35), (0, 0.15)],
    ))
    .unwrap();
    let _ = futures::poll!(&mut task);
    let (workers, guard) = select_tokens(16).await;
    assert!(guard.is_none());
    let WorkerSelection::Single { worker } = &workers else {
        panic!("expected WorkerSelection::Single on P->D overflow");
    };
    assert_eq!(worker.url(), decodes[1].url());
    assert_eq!(decodes[1].load(), 0);
    {
        let _load_guard = LoadGuards::new(&workers, None);
        assert_eq!(decodes[1].load(), 1);
    }
    assert_eq!(decodes[1].load(), 0);

    // Pair-only callers (`select_pair` / HTTP PD) stay paired under overflow saturation.
    let pairs = registry
        .get_routing_snapshot(MODEL)
        .pd_pairs(PdWire::Grpc, policies.pd_pairing_mode());
    let pair = select_pair(
        &registry,
        &policies,
        MODEL,
        &pairs,
        None,
        None,
        PlacementInputs {
            tokens: Some(&[7; 8]),
            ..PlacementInputs::default()
        },
        Stated::nothing,
        None,
    )
    .expect("pair-only caller stays paired instead of returning 503");
    assert_eq!(pair.prefill.worker_type(), &WorkerType::Prefill);
    assert_eq!(pair.decode.worker_type(), &WorkerType::Decode);

    drop(_p0_guards);
    drop(_p1_guards);
    let (workers, guard) = select_tokens(17).await;
    assert!(matches!(workers, WorkerSelection::Disaggregated { .. }));
    assert!(guard.is_some());
    drop(guard);

    // Multi-prompt batch with short first item (4) + long second item (20) stays paired.
    let mut bctx = prepared_ctx_of(
        Arc::clone(&registry),
        None,
        serde_json::json!({ "model": MODEL, "text": "hi" }),
    );
    bctx.state.preparation = Some(PreparationOutput::Completion {
        items: vec![
            CompletionItem {
                text: "a".to_string(),
                token_ids: vec![1; 4],
            },
            CompletionItem {
                text: "b".to_string(),
                token_ids: vec![2; 20],
            },
        ],
        joined_routing_text: Some("a b".to_string()),
    });
    stage.execute(&mut bctx).await.expect("batch selects");
    assert!(
        matches!(
            bctx.state.workers,
            Some(WorkerSelection::Disaggregated { .. })
        ),
        "batch whose total tokens exceed max_overflow_prompt_tokens must stay paired"
    );
    drop(bctx);

    feed.send(load_snapshot(
        [(0, 0.50), (0, 0.20)],
        [(2, 0.72), (2, 0.85)],
    ))
    .unwrap();
    let _ = futures::poll!(&mut task);
    let (workers, guard) = select_tokens(64).await;
    assert!(guard.is_none());
    let WorkerSelection::Single { worker } = &workers else {
        panic!("expected WorkerSelection::Single on D->P overflow");
    };
    assert_eq!(worker.url(), prefills[1].url());
    assert_eq!(prefills[1].load(), 0);
    {
        let _load_guard = LoadGuards::new(&workers, None);
        assert_eq!(prefills[1].load(), 1);
    }
    assert_eq!(prefills[1].load(), 0);

    // Disaggregated-only workers (without supports_local_overflow label) never take local picks.
    let plain_registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&plain_registry, MODEL, 2);
    let plain_prefills = plain_registry.get_workers_filtered(
        Some(MODEL),
        Some(WorkerType::Prefill),
        Some(ConnectionMode::Grpc),
        None,
        false,
    );
    let plain_decodes = plain_registry.get_workers_filtered(
        Some(MODEL),
        Some(WorkerType::Decode),
        Some(ConnectionMode::Grpc),
        None,
        false,
    );
    let plain_entries: Vec<_> = plain_prefills
        .iter()
        .map(|w| (w.url().to_owned(), one_rank_load_reqs_only(5, 0.20, 0.0)))
        .chain(
            plain_decodes
                .iter()
                .map(|w| (w.url().to_owned(), one_rank_load_reqs_only(0, 0.10, 0.0))),
        )
        .collect();
    let (_plain_feed, plain_loads) =
        watch::channel(LoadSnapshot::from_loads_for_test(plain_entries));
    let plain_spec = config
        .hosted_policy(&doc, &config.stage_table(None))
        .expect("hosted spec");
    let plain_members = Arc::clone(&plain_registry) as Arc<dyn Members>;
    let (plain_engine, plain_task) = InProcess::start(
        plain_spec,
        WorkerData::of(plain_members, Some(plain_loads), None),
    );
    let mut plain_task = std::pin::pin!(plain_task);
    assert!(futures::poll!(&mut plain_task).is_pending());
    let plain_policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    plain_policies.set_engine(plain_engine);
    let plain_stage = WorkerSelectionStage::new(
        Arc::clone(&plain_registry),
        plain_policies,
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let mut pctx = prepared_ctx_of(
        plain_registry,
        None,
        serde_json::json!({ "model": MODEL, "text": "hi" }),
    );
    pctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; 8],
    });
    plain_stage.execute(&mut pctx).await.expect("plain selects");
    assert!(
        matches!(
            pctx.state.workers,
            Some(WorkerSelection::Disaggregated { .. })
        ),
        "workers without supports_local_overflow label must remain paired"
    );

    // Enforcing admission booking: local overflow (`Side::Single`) releases on cancel and completion.
    let admit_doc: PolicySpec = serde_json::from_str(
        r#"{
            "apiVersion": "smg.policy/v1",
            "generation": 1,
            "plans": {
                "pd-pair": {
                    "overflow": {
                        "prefill_load_threshold": 3,
                        "max_overflow_prompt_tokens": 16,
                        "decode_kv_ceiling_permille": 450,
                        "decode_surge_kv_threshold_permille": 680,
                        "prefill_kv_ceiling_permille": 650
                    }
                }
            },
            "profiles": { "rr": { "filter": ["healthy"], "pick": "round-robin" } },
            "admissions": {
                "cap": {
                    "load_limits": {
                        "prefill": [{ "limit": 1, "metrics": [{ "name": "sent.requests" }] }]
                    },
                    "scheduler": {
                        "retry_after_s": { "min": 1, "max": 1 },
                        "queues": [{ "priority": 0, "size": 1, "timeout_ms": 200 }]
                    }
                }
            },
            "bindings": [
                { "match": { "model": "*" }, "plan": "pd-pair", "profile": { "prefill": "rr", "decode": "rr" }, "admission": "cap" }
            ]
        }"#,
    )
    .expect("valid enforcing overflow spec");
    let (admit_feed, admit_loads) = watch::channel(load_snapshot(
        [(4, 0.25), (4, 0.25)],
        [(0, 0.35), (0, 0.15)],
    ));
    let admit_spec = config
        .hosted_policy(&admit_doc, &config.stage_table(None))
        .expect("hosted enforcing spec");
    let admit_members = Arc::clone(&registry) as Arc<dyn Members>;
    let (admit_engine, admit_task) = InProcess::start(
        admit_spec,
        WorkerData::of(admit_members, Some(admit_loads), None),
    );
    let mut admit_task = std::pin::pin!(admit_task);
    assert!(futures::poll!(&mut admit_task).is_pending());
    let admit_policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    admit_policies.set_engine(admit_engine);
    let admit_stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        admit_policies,
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let run_admit = || {
        let registry = Arc::clone(&registry);
        let stage = &admit_stage;
        async move {
            let mut ctx = prepared_ctx_of(
                registry,
                None,
                serde_json::json!({ "model": MODEL, "text": "hi" }),
            );
            ctx.state.preparation = Some(PreparationOutput::Generate {
                original_text: None,
                token_ids: vec![7; 8],
            });
            stage.execute(&mut ctx).await.expect("admitted local pick");
            ctx.state.workers.expect("workers")
        }
    };
    let first = run_admit().await;
    assert!(matches!(first, WorkerSelection::Single { .. }));
    drop(first); // Cancelled before dispatch must release Key::Seed booking.
    let second = run_admit().await;
    let WorkerSelection::Single { worker } = second else {
        panic!("expected local overflow after cancellation release");
    };
    let guard = worker.guard(None);
    worker.ended(200, || true);
    drop(guard);
    drop(worker); // Completed dispatch must also release Key::Seed booking.
    let third = run_admit().await;
    assert!(matches!(third, WorkerSelection::Single { .. }));
    drop(third);
    drop(admit_feed);

    // Combined-phase gateway check: D->P must not overflow an 8K output request onto a 4K prefill.
    let window_registry = Arc::new(WorkerRegistry::new());
    let narrow_prefill = BasicWorkerBuilder::new("grpc://narrow-p:30000")
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new(MODEL).with_context_length(4_096))
        .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
        .health_config(no_health_check())
        .build();
    let wide_decode = BasicWorkerBuilder::new("grpc://wide-d:30001")
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Grpc)
        .model(ModelCard::new(MODEL).with_context_length(32_768))
        .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
        .health_config(no_health_check())
        .build();
    window_registry.register(Arc::new(narrow_prefill)).unwrap();
    window_registry.register(Arc::new(wide_decode)).unwrap();
    let (_w_feed, w_loads) = watch::channel(LoadSnapshot::from_loads_for_test(vec![
        (
            "grpc://narrow-p:30000".to_owned(),
            one_rank_load_reqs_only(0, 0.20, 0.0),
        ),
        (
            "grpc://wide-d:30001".to_owned(),
            one_rank_load_reqs_only(2, 0.85, 0.0),
        ),
    ]));
    let w_spec = config
        .hosted_policy(&doc, &config.stage_table(None))
        .expect("hosted window spec");
    let w_members = Arc::clone(&window_registry) as Arc<dyn Members>;
    let (w_engine, w_task) =
        InProcess::start(w_spec, WorkerData::of(w_members, Some(w_loads), None));
    let mut w_task = std::pin::pin!(w_task);
    assert!(futures::poll!(&mut w_task).is_pending());
    let w_policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    w_policies.set_engine(w_engine);
    let w_stage = WorkerSelectionStage::new(
        Arc::clone(&window_registry),
        w_policies,
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let mut wctx = prepared_ctx_of(
        window_registry,
        None,
        serde_json::json!({
            "model": MODEL,
            "text": "hi",
            "sampling_params": { "max_new_tokens": 8192 }
        }),
    );
    wctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; 64],
    });
    w_stage
        .execute(&mut wctx)
        .await
        .expect("stays paired instead of overflowing onto narrow prefill");
    assert!(
        matches!(
            wctx.state.workers,
            Some(WorkerSelection::Disaggregated { .. })
        ),
        "D->P must retain pair when prefill context window cannot hold max_new_tokens"
    );

    // Combined-phase gateway check: P->D must not overflow an image request onto a language-only decode.
    let vision_registry = Arc::new(WorkerRegistry::new());
    let vision_prefill = BasicWorkerBuilder::new("grpc://vision-p:30000")
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new(MODEL))
        .label("supports_vision", "true")
        .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
        .health_config(no_health_check())
        .build();
    let lang_decode = BasicWorkerBuilder::new("grpc://lang-d:30001")
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Grpc)
        .runtime_type(RuntimeType::Sglang)
        .model(ModelCard::new(MODEL))
        .label("supports_vision", "false")
        .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
        .health_config(no_health_check())
        .build();
    vision_registry.register(Arc::new(vision_prefill)).unwrap();
    vision_registry.register(Arc::new(lang_decode)).unwrap();
    let (_v_feed, v_loads) = watch::channel(LoadSnapshot::from_loads_for_test(vec![
        (
            "grpc://vision-p:30000".to_owned(),
            one_rank_load_reqs_only(5, 0.25, 0.0),
        ),
        (
            "grpc://lang-d:30001".to_owned(),
            one_rank_load_reqs_only(0, 0.10, 0.0),
        ),
    ]));
    let v_spec = config
        .hosted_policy(&doc, &config.stage_table(None))
        .expect("hosted vision spec");
    let v_members = Arc::clone(&vision_registry) as Arc<dyn Members>;
    let (v_engine, v_task) =
        InProcess::start(v_spec, WorkerData::of(v_members, Some(v_loads), None));
    let mut v_task = std::pin::pin!(v_task);
    assert!(futures::poll!(&mut v_task).is_pending());
    let v_policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    v_policies.set_engine(v_engine);
    let v_stage = WorkerSelectionStage::new(
        Arc::clone(&vision_registry),
        v_policies,
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let mut vctx = prepared_ctx_of(
        vision_registry,
        None,
        serde_json::json!({ "model": MODEL, "text": "describe" }),
    );
    vctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; 8],
    });
    vctx.state.multimodal_intermediate = Some(tests::image_intermediate(None));
    v_stage
        .execute(&mut vctx)
        .await
        .expect("stays paired instead of overflowing image onto language-only decode");
    assert!(
        matches!(
            vctx.state.workers,
            Some(WorkerSelection::Disaggregated { .. })
        ),
        "P->D must retain pair when decode lacks vision capability"
    );

    // Direct ZMQ PD pool: D->P must not overflow an 8K output request onto a 4K ZMQ prefill.
    let zmq_registry = Arc::new(WorkerRegistry::new());
    let zmq_narrow_prefill = BasicWorkerBuilder::new("zmq://narrow-p:30000")
        .worker_type(WorkerType::Prefill)
        .connection_mode(ConnectionMode::Zmq)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL).with_context_length(4_096))
        .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
        .health_config(no_health_check())
        .build();
    let zmq_wide_decode = BasicWorkerBuilder::new("zmq://wide-d:30001")
        .worker_type(WorkerType::Decode)
        .connection_mode(ConnectionMode::Zmq)
        .runtime_type(RuntimeType::TokenSpeed)
        .model(ModelCard::new(MODEL).with_context_length(32_768))
        .label(SUPPORTS_LOCAL_OVERFLOW_LABEL, "true")
        .health_config(no_health_check())
        .build();
    zmq_registry.register(Arc::new(zmq_narrow_prefill)).unwrap();
    zmq_registry.register(Arc::new(zmq_wide_decode)).unwrap();
    let (_z_feed, z_loads) = watch::channel(LoadSnapshot::from_loads_for_test(vec![
        (
            "zmq://narrow-p:30000".to_owned(),
            one_rank_load_reqs_only(0, 0.20, 0.0),
        ),
        (
            "zmq://wide-d:30001".to_owned(),
            one_rank_load_reqs_only(2, 0.85, 0.0),
        ),
    ]));
    let z_spec = config
        .hosted_policy(&doc, &config.stage_table(None))
        .expect("hosted zmq spec");
    let z_members = Arc::clone(&zmq_registry) as Arc<dyn Members>;
    let (z_engine, z_task) =
        InProcess::start(z_spec, WorkerData::of(z_members, Some(z_loads), None));
    let mut z_task = std::pin::pin!(z_task);
    assert!(futures::poll!(&mut z_task).is_pending());
    let z_policies = Arc::new(PolicyRegistry::new(PolicyConfig::RoundRobin));
    z_policies.set_engine(z_engine);
    let z_stage = WorkerSelectionStage::new(
        Arc::clone(&zmq_registry),
        z_policies,
        WorkerSelectionMode::PrefillDecode,
        None,
    );
    let mut zctx = prepared_ctx_of(
        zmq_registry,
        None,
        serde_json::json!({
            "model": MODEL,
            "text": "hi",
            "sampling_params": { "max_new_tokens": 8192 }
        }),
    );
    zctx.state.preparation = Some(PreparationOutput::Generate {
        original_text: None,
        token_ids: vec![7; 64],
    });
    z_stage
        .execute(&mut zctx)
        .await
        .expect("ZMQ pool stays paired instead of overflowing onto narrow ZMQ prefill");
    let z_workers = zctx.state.workers.as_ref().expect("selected ZMQ workers");
    assert!(
        matches!(z_workers, WorkerSelection::Disaggregated { .. }),
        "D->P must retain ZMQ pair when prefill window cannot hold max_new_tokens"
    );
    use crate::routers::grpc::common::stages::{enforce_context_length, enforce_output_budget};
    assert!(
        enforce_context_length(zctx.state.preparation.as_ref().unwrap(), z_workers, MODEL).is_ok()
    );
    assert!(enforce_output_budget(&zctx.input.request_type, z_workers, MODEL).is_ok());

    drop(feed);
}
