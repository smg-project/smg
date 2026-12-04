//! The cases of a pair's caller stated to Grand Central by the pair
//! selection: a first selection off the request's input, and a retry off
//! the meta its context kept, under the limit the decode's first answer
//! kept. The spec in force gives one tenant a prefill profile of its own,
//! and the bands over `default` another.

use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
};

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
    routers::common::{
        place_request::callers::{asking, Said, OWN_TENANT},
        placement::tests::engine_on,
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
        format!(r#""plan":"pd-pair","profiles":{{"prefill":"{prefill}","decode":"decode"}}"#)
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
            "plan":"pd-pair","profiles":{{"prefill":"rest","decode":"decode"}},
            "canary":{{"profiles":{{"prefill":"own","decode":"high"}},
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
