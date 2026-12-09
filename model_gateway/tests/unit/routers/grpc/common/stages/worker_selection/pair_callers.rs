//! The cases of a pair's caller stated to Grand Central by the pair
//! selection: a first selection off the request's input, and a retry off
//! the meta its context kept, under the limit the decode's first answer
//! kept. The spec in force gives one tenant a prefill profile of its own,
//! and the bands over `default` another.
//!
//! The last seven cases hold seven shapes a `pd-pair` binding takes:
//! labels of its own beside a match on the prompt's size, a shadow for each
//! side beside such a match, such a shadow under a sessions rule, a
//! canary's decode profile chosen by the prompt's size, a ring on its
//! decode side beside such a match, a routing key of its own beside such a
//! match, and a match on the estimate of a prompt's uncached tokens. Each
//! spec is checked by the gateway's own check over its own table, and
//! pairs are placed under it.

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
    middleware::{
        scheduler::{Class, StaticTenantPolicyResolver},
        TenantRequestMeta,
    },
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

/// A scorer that ranks every worker alike and says its profile's name for
/// each request it is shown. The encode mode's cases of a caller take it
/// too.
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

/// A pair stage over two prefills and two decodes of [`MODEL`], whose
/// engine finds a pair's binding by the pair's caller. The spec's three
/// `pd-pair` bindings differ in their prefill profile: the pairs of
/// [`OWN_TENANT`] go to `own`, every other pair in the band of
/// `interactive` or over it to `high`, and the rest to `rest`. Each
/// profile's scorer says its name. The catalog is that of a gateway whose
/// scheduler is on, and every tenant's highest class is `system`.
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
    let stating = |stages: StageRegistry| stages.stating_tenants().stating_priorities();
    pair_stage_under(stating, &bindings)
}

/// A pair stage over two prefills and two decodes of [`MODEL`], under the
/// spec of `bindings`. Its profiles are `own`, `high` and `rest`, each with
/// a scorer that says its name, and `decode`, which says nothing. The spec
/// is checked over the table `table` makes of the stock stages and those
/// scorers. Every tenant's highest class is `system`.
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
            "tenants":{{"{OWN_TENANT}":{{}}}},
            "profiles":{{"own":{{"score":["own"],"pick":"best"}},
                         "high":{{"score":["high"],"pick":"best"}},
                         "rest":{{"score":["rest"],"pick":"best"}},
                         "decode":{{"pick":"round-robin"}}}},
            "bindings":[{bindings}]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    let policies = &stage.policy_registry;
    let classes = StaticTenantPolicyResolver::with_default(Class::System);
    policies.callers().set_classes(classes);
    engine_on(policies, spec.expect("the table takes the spec"));
    (stage, registry, said)
}

/// A generate request's context for [`MODEL`], of the caller `tenant` in
/// the class `class`. Where `budget`, its body states an output limit: the
/// pair's demand then holds a budget, which the selection states beside the
/// caller.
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

/// What the profiles said since the last read, a name once where it was
/// said in a row: how often one decision asks its scorer is the engine's
/// own.
pub(super) fn said_since(said: &Said) -> Vec<&'static str> {
    let mut words = std::mem::take(&mut *said.lock().expect("the profiles said"));
    words.dedup();
    words
}

/// A pair's first selection states the request's caller off its input, with
/// a budget and with none: the tenant's own profile takes the pairs of its
/// tenant and no other's, and the bands' profile another tenant's pair in a
/// band over `default`. A pair whose input holds no meta states no caller.
#[tokio::test]
async fn a_pairs_first_selection_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = pair_stage();
    for budget in [false, true] {
        for (tenant, class, profile) in [
            (Some(OWN_TENANT), None, "own"),
            (Some(OWN_TENANT), Some("interactive"), "own"),
            (Some("auth:other"), None, "rest"),
            (Some("auth:other"), Some("interactive"), "high"),
            (None, Some("interactive"), "rest"),
        ] {
            let mut ctx = pair_ctx(&registry, tenant, class, budget);
            stage.execute(&mut ctx).await.expect("a pair");
            let row = format!("{tenant:?} {class:?}, a budget: {budget}");
            assert_eq!(said_since(&said), [profile], "{row}");
        }
    }
}

/// A pair's retry holds the request no more. It states the body's limit
/// as the decode's first answer kept it, under the budget the demand
/// holds, and the caller again off the meta the build kept. So the binding
/// its caller names decides each retry as it decided the first attempt.
/// The caller is read where the retry is made, as a single retry reads it:
/// a retry whose meta names another tenant goes by that tenant's binding.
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

/// A pair's canary by `tenants` takes its tenants' pairs through the pair
/// stage, and no other tenant's: the stage states its request's caller
/// where the engine decides. The table is this gateway's own
/// (`RouterConfig::stage_table`), which takes such a canary. The canary
/// lists one tenant and names both sides: `own` for the prefill and `high`
/// for the decode. The binding's own prefill profile is `rest`, and its
/// decode profile says nothing.
///
/// A pair of the listed tenant is the canary's on both sides, at its first
/// selection and at its retry: the retry states the caller again where it
/// is made. A pair of another tenant, and one that states no caller, is
/// the binding's own at both.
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

/// Beside a pair's canary two `pd-pair` bindings that match on a fact of
/// the request name a decode profile each, and the stage places a pair
/// under such a spec. A prompt of eight token ids or more takes the first
/// binding: its decode profile is `high`, and its canary lists one tenant
/// and names the decode profile `own`. Every other pair takes the second
/// binding, whose decode profile is `rest`. Both prefill sides say
/// nothing. The table is this gateway's own (`RouterConfig::stage_table`).
///
/// A long prompt of the listed tenant is the canary's on its decode side.
/// A long prompt of another tenant is decided by its own binding's decode
/// profile, and a short prompt by the other binding's, whoever sends it.
/// Each retry states its plan's prompt and its caller again, and reads
/// the same.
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

/// The addresses of the two prefills and of the two decodes that the cases
/// below place a pair over.
const PREFILLS: [&str; 2] = ["grpc://127.0.0.1:8000", "grpc://127.0.0.1:8001"];
const DECODES: [&str; 2] = ["grpc://127.0.0.1:8100", "grpc://127.0.0.1:8101"];

/// Puts the spec of `text` in force on `stage`. The spec is checked as a
/// gateway checks the one it hosts (`RouterConfig::hosted_policy`), over
/// the gateway's own table of stages ([`host_saying`] with no scorer
/// more).
fn host(stage: &WorkerSelectionStage, text: &str) {
    host_saying(stage, text, &[]);
}

/// The prefill and the decode that one pair of `tokens` token ids is
/// placed on, by their addresses. With `key` the request carries it under
/// the header `x-talk`.
async fn placed_pair(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    tokens: usize,
    key: Option<&str>,
) -> (String, String) {
    let stated: Vec<_> = key.map(|key| ("x-talk", key)).into_iter().collect();
    placed_stating(stage, registry, tokens, &stated).await
}

/// The prefill and the decode that one pair of `tokens` token ids is
/// placed on, by their addresses. The request carries each value of
/// `stated` under its header.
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

/// A pair stage over two prefills and two decodes of [`MODEL`], where the
/// second prefill and the first decode carry the label `tier=gold`. The
/// spec's two `pd-pair` bindings list labels of their own: a prompt of
/// eight token ids or more is held to the workers that carry the label,
/// and every other pair to none. Each side takes its workers in turn.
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

/// A fact of the request chooses the labels a pair is held to: those of
/// the binding its prompt's size names. A prompt of eight token ids is
/// placed on the prefill and the decode that carry the label at every
/// turn, though the other worker of each side is as free. A shorter
/// prompt's binding lists no label, and its pairs take each side's two
/// workers in turn.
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

/// A pair stage over two prefills and two decodes of [`MODEL`], under a
/// spec whose one `pd-pair` binding names a sessions rule and a shadow
/// for each side. The rule keys a pair by the header `x-talk`, leaves a
/// new key to each side's profile and holds no cap. The live profiles and
/// the shadows' one take their workers in turn.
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

/// What the engine of `stage` counted of the shadows of a pair's two
/// sides at the pair's first decision, the prefill's first, under the
/// binding at `place` of its spec. Each side's three counts are the shadow
/// decisions that agreed with the live side, those that named another
/// worker, and every other. The stage decides a pair once, over its two
/// lists: a count beside any other decision fails the case. The encode
/// mode's cases read an encode request's pair so too.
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

/// A pair stage over two prefills and two decodes of [`MODEL`], under a
/// spec that splits the model's pairs by the prompt's size: a prompt of
/// eight token ids or more takes the first `pd-pair` binding, and every
/// other pair the second. `named` says which of the two names a shadow
/// for each side, the first then the second. The live profiles and the
/// shadows' one take their workers in turn.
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

/// Beside a match on the prompt's size, a pair's sides ask the shadows of
/// the binding its request takes, through the stage, and each word is
/// counted under that binding's place. Where both bindings name a shadow
/// for each side, a long prompt's pair and a short prompt's count apart. A
/// pair of a binding that names none asks none, whichever of the two
/// names them. A retry states its prompt's size off the plan it kept, and
/// asks the shadows of the same binding once more. No side's shadow is
/// counted as skipped.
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

/// A pair's shadows under a sessions rule are counted by their own word,
/// through the stage. The first pair of a key finds no pin: each side is
/// placed by its profile, and its shadow decides by its own stages. The
/// key's next pair follows the pins on both sides, and each side's shadow
/// follows them as its live side does, so it agrees. A pair with no key is
/// placed by its sides' profiles, and both shadows are asked. No side's
/// shadow is counted as skipped.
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

/// Puts the spec of `text` in force on `stage`, checked as a gateway checks
/// the one it hosts. The table is the gateway's own with one scorer more
/// for each word of `says`: a scorer that says its word for each request it
/// is shown ([`SaysProfile`]). What they said is handed back.
fn host_saying(stage: &WorkerSelectionStage, text: &str, says: &[&'static str]) -> Said {
    let (spec, said) = hosted_spec(text, says);
    engine_on(&stage.policy_registry, spec);
    said
}

/// The spec of `text` as a gateway checks the one it hosts
/// (`RouterConfig::hosted_policy`), over the gateway's own table with one
/// scorer more for each word of `says` ([`SaysProfile`]), and what those
/// scorers said.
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

/// A pair stage over two prefills and two decodes of [`MODEL`], under a
/// spec whose two `pd-pair` bindings are told apart by the prompt's size
/// and name a canary each. Every pair is its binding's canary's. The
/// canary of a prompt of eight token ids or more names the decode profile
/// `long`, and the other binding's canary names `short`. Both bindings'
/// own decode profile is `own`. Each of the three says its name.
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

/// A fact of the request chooses a canary's decode profile, through the
/// stage. Two `pd-pair` bindings told apart by the prompt's size name a
/// canary each, and each canary names a decode profile of its own. A pair
/// of eight token ids is decoded by the profile of its own binding's
/// canary, and a shorter pair by the other canary's. The bindings' own
/// decode profile decides no pair: every pair is a canary's.
#[tokio::test]
async fn a_canarys_pair_is_decoded_by_the_profile_of_its_own_bindings_canary() {
    let (stage, registry, said) = canaried_stage();
    for (tokens, profile) in [(8, "long"), (7, "short"), (8, "long"), (7, "short")] {
        placed_pair(&stage, &registry, tokens, None).await;
        assert_eq!(said_since(&said), [profile], "{tokens} token ids");
    }
}

/// A pair stage over two prefills and two decodes of [`MODEL`], under a
/// spec whose two `pd-pair` bindings are told apart by the prompt's size.
/// A prompt of eight token ids or more is decoded by the hash ring, from
/// where its key stands. Both bindings name the same sessions rule, which
/// reads the header `x-talk` and holds no cap. Every other profile takes
/// its workers in turn.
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

/// How many workers the pairs of `placed` took on one side: their decodes,
/// or their prefills.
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

/// A ring on a pair's decode side stands beside a match on the request,
/// through the stage. Every pair here is its key's first, so both of its
/// sides are their profiles' own. A prompt of eight token ids is decoded
/// where its key stands on the gateway's own ring of the model: each of
/// sixteen keys goes to the decode a lookup of that ring finds for it, and
/// the keys take both decodes. Their prefills take both workers in turn. A
/// shorter prompt is the other binding's, whose decode profile takes the
/// decodes in turn whatever the key.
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

/// A pair stage over two prefills and two decodes of [`MODEL`], under a
/// spec whose two `pd-pair` bindings are told apart by the prompt's size
/// and state a routing key each. A prompt of eight token ids or more is
/// keyed by the header `x-talk`, and every other pair by `x-chat`. Both
/// bindings decode by the hash ring, from where the pair's key stands, and
/// take their prefills in turn.
fn keyed_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>) {
    let registry = Arc::new(WorkerRegistry::new());
    register_pd_workers(&registry, MODEL, 2);
    let stage = round_robin_pd_stage(Arc::clone(&registry));
    let sides = |header: &str| {
        format!(
            r#""plan":"pd-pair","profile":{{"prefill":"first","decode":"ring"}},
               "routing_key":{{"sources":[{{"header":"{header}"}}]}}"#
        )
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "view":{{"headers":["x-talk","x-chat"]}},
            "profiles":{{"first":{{"pick":"round-robin"}},
                         "ring":{{"score":["consistent-hash"],"pick":"best"}}}},
            "bindings":[
                {{"match":{{"model":"*","prompt_tokens":{{"min":8}}}},{long}}},
                {{"match":{{"model":"*"}},{short}}}]}}"#,
        long = sides("x-talk"),
        short = sides("x-chat"),
    );
    host(&stage, &text);
    (stage, registry)
}

/// A routing key that a `pd-pair` binding states beside a match on the
/// request is read off the pair's own binding, through the stage. Each
/// pair here carries a value under both bindings' headers. A prompt of
/// eight token ids is decoded where the value of `x-talk` stands on the
/// gateway's own ring of the model, and a shorter prompt where the value
/// of `x-chat` stands: the other binding's header is no key of the pair.
/// The sixteen keys of each binding take both decodes.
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

/// The block size of the model's index of cache events in tokens, and the
/// bound of the first binding's estimate under [`estimating_stage`]: two
/// blocks. The encode mode's case of the estimate takes both.
pub(super) const BLOCK: usize = 16;
pub(super) const BOUND: usize = 2 * BLOCK;

/// A pair stage over two prefills and two decodes of [`MODEL`], under a
/// spec whose two `pd-pair` bindings are told apart by the estimate of a
/// prompt's uncached tokens. A pair estimated at [`BOUND`] tokens or more
/// takes the first binding, whose prefill profile says `cold`. Every other
/// pair takes the second, whose prefill profile says `warm`. The engine is
/// handed the model's index by [`index_handed_to`], and the index is
/// handed back with what the two profiles said.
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

/// Hands `engine` the caches that a gateway's start hands its own
/// (`AppContext::engine_caches`): the monitor of the workers' cache
/// events, which keeps `model`'s index of chains and its block size of
/// [`BLOCK`] tokens. The index is handed back. The encode mode's case of
/// the estimate takes it too, so the two cases stand on one wiring.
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

/// The cache events of the worker at `url` store the first block of the
/// prompts that [`placed_pair`] sends: the index learns that the worker
/// holds it.
fn stores_first_block(index: &KvIndex, url: &str) {
    stores_blocks(index, url, 1);
}

/// The cache events of the worker at `url` store the first `blocks` blocks
/// of a prompt of the token id seven, as one chain in one event: the index
/// learns that the worker holds them. The encode mode's case of the
/// estimate sends such prompts too.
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

/// How long a case waits for a list's holders to be read again: the
/// engine reads them off a table that stands for a second, and a busy
/// machine may take longer.
pub(super) const READ_WITHIN: Duration = Duration::from_secs(10);

/// The prefill profile that decides one pair of `tokens` token ids.
async fn decided_by(
    stage: &WorkerSelectionStage,
    registry: &Arc<WorkerRegistry>,
    said: &Said,
    tokens: usize,
) -> Vec<&'static str> {
    placed_pair(stage, registry, tokens, None).await;
    said_since(said)
}

/// The estimate of a prompt's uncached tokens chooses a pair's binding,
/// through the stage. The engine reads the estimate off the workers' cache
/// events, over the pair's prefills. While no prefill holds a block a
/// prompt is estimated whole: a pair at the bound takes the first binding,
/// and a shorter one the second. A decode that stores the prompt's first
/// block changes nothing: what a decode holds is not read. Once a
/// prefill's events store that block the estimate is what lies past it:
/// the pair at the bound takes the second binding, and a pair one block
/// longer the first. The engine reads a list's holders off a table that
/// stands for a second, so the pair at the bound is asked again until the
/// prefill's block is read. A wait that runs out says the pair's last
/// reading.
#[tokio::test]
async fn a_pair_takes_the_binding_its_estimated_uncached_tokens_name() {
    let (stage, registry, said, index) = estimating_stage();
    let decided = |tokens| decided_by(&stage, &registry, &said, tokens);
    // No prefill holds a block: a prompt is estimated whole.
    assert_eq!(decided(BOUND).await, ["cold"], "no block is held");
    assert_eq!(decided(BOUND - 1).await, ["warm"], "no block is held");
    // A decode's events store the first block: nothing is read of it.
    stores_first_block(&index, DECODES[0]);
    assert_eq!(decided(BOUND).await, ["cold"], "a decode holds the block");
    // A prefill's events store it: the estimate lies past the block, once
    // the list's table of holders is read again.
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
