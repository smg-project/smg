//! The cases of an encode request's caller stated to Grand Central by the
//! encode mode's selection: a first selection off the request's input, with
//! an item and with none, and a retry off the meta its context kept. The
//! spec in force is checked by the gateway's own check over its own table.
//! Its `epd` bindings give one tenant a prefill profile of its own, and the
//! bands over `default` another.

use smg_grand_central::{document::PolicySpec, engine::Scorer, stages::StageRegistry};

use super::{
    pair_callers::{said_since, SaysProfile},
    tests::{ec_registry, image_intermediate, prepared_ctx, retained_plan},
    *,
};
use crate::{
    config::{
        types::{PolicyConfig, RoutingKeyOverrideConfig, RoutingMode},
        RouterConfig,
    },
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

/// An encode stage over one encoder, one prefill and one decode of
/// [`MODEL`], whose engine finds an encode request's binding by the
/// request's caller. The spec's three `epd` bindings differ in their
/// prefill profile: the requests of [`OWN_TENANT`] go to `own`, every other
/// request in the band of `interactive` or over it to `high`, and the rest
/// to `rest`. Each of the three profiles holds a scorer that says its name.
///
/// The spec is checked as a gateway checks the one it hosts
/// (`RouterConfig::hosted_policy`), over the table of a gateway in the
/// encode mode whose scheduler is on (`RouterConfig::stage_table`): the
/// check takes a tenant and a band in the `match` of an `epd` binding.
/// Every tenant's highest class is `system`.
fn encode_stage() -> (WorkerSelectionStage, Arc<WorkerRegistry>, Said) {
    let registry = ec_registry(
        MODEL,
        &[
            (9160, WorkerType::Encode, "ECCPUConnector"),
            (9161, WorkerType::Prefill, "ECCPUConnector"),
            (9162, WorkerType::Decode, "ECCPUConnector"),
        ],
    );
    let said = Said::default();
    let mut stages = StageRegistry::builtin();
    for word in ["own", "high", "rest"] {
        let heard = Arc::clone(&said);
        let says = move || -> Box<dyn Scorer> { Box::new(SaysProfile(Arc::clone(&heard), word)) };
        stages.scorer(word, says).expect("a free name");
    }
    let sides = |prefill: &str| {
        let profiles = format!(r#"{{"encode":"items","prefill":"{prefill}","decode":"later"}}"#);
        format!(r#""plan":"epd","profiles":{profiles}"#)
    };
    let turns = r#"{"filter":["healthy"],"pick":"round-robin"}"#;
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"own":{{"score":["own"],"pick":"best"}},
                         "high":{{"score":["high"],"pick":"best"}},
                         "rest":{{"score":["rest"],"pick":"best"}},
                         "items":{turns},"later":{turns}}},
            "bindings":[
              {{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},{own}}},
              {{"match":{{"model":"*","priority":{{"min":1}}}},{high}}},
              {{"match":{{"model":"*"}},{rest}}}]}}"#,
        own = sides("own"),
        high = sides("high"),
        rest = sides("rest"),
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let config = RouterConfig {
        mode: RoutingMode::EncodePrefillDecode {
            encode_urls: vec![],
            prefill_urls: vec![],
            decode_urls: vec![],
            encode_policy: None,
            prefill_policy: None,
            decode_policy: None,
        },
        policy: PolicyConfig::RoundRobin,
        connection_mode: ConnectionMode::Grpc,
        priority_scheduler_enabled: true,
        ..RouterConfig::default()
    };
    let table = config.stage_table(Some(stages));
    let spec = config
        .hosted_policy(&document, &table)
        .unwrap_or_else(|refused| panic!("the gateway's own check takes the spec: {refused}"));
    let policies = PolicyRegistry::for_engine(
        PolicyConfig::RoundRobin,
        RoutingKeyOverrideConfig::default(),
    );
    let classes = StaticTenantPolicyResolver::with_default(Class::System);
    policies.callers().set_classes(classes);
    engine_on(&policies, spec);
    let stage = WorkerSelectionStage::new(
        Arc::clone(&registry),
        Arc::new(policies),
        WorkerSelectionMode::EncodePrefillDecode,
        None,
    );
    (stage, registry, said)
}

/// A generate request's context for [`MODEL`], of the caller `tenant` in
/// the class `class`. Where `pictured`, it carries an image: the engine's
/// encode pass places an encoder for it. With none the request is its pair
/// alone.
fn encode_ctx(
    registry: &Arc<WorkerRegistry>,
    tenant: Option<&str>,
    class: Option<&'static str>,
    pictured: bool,
) -> RequestContext {
    let mut ctx = prepared_ctx(Arc::clone(registry), None);
    ctx.input.tenant_request_meta = tenant.map(|key| TenantRequestMeta::new(TenantKey::new(key)));
    ctx.input.headers = class.map(asking);
    if pictured {
        ctx.state.multimodal_intermediate = Some(image_intermediate(None));
    }
    ctx
}

/// How many encoders the selection of `ctx` names.
fn encoders_of(ctx: &RequestContext) -> usize {
    match ctx.state.workers.as_ref().expect("a selection") {
        WorkerSelection::Disaggregated {
            encode_assignments: Some(encoders),
            ..
        } => encoders.len(),
        WorkerSelection::Disaggregated { .. } => 0,
        WorkerSelection::Single { .. } => panic!("a pair"),
    }
}

/// An encode request's first selection states the request's caller off its
/// input, with an image and with none: the tenant's own profile takes the
/// requests of its tenant and no other's, and the bands' profile another
/// tenant's request in a band over `default`. A request whose input holds
/// no meta states no caller. A request that carries an image is placed an
/// encoder, and one that carries none is not.
#[tokio::test]
async fn an_encode_requests_first_selection_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = encode_stage();
    for pictured in [true, false] {
        for (tenant, class, profile) in [
            (Some(OWN_TENANT), None, "own"),
            (Some(OWN_TENANT), Some("interactive"), "own"),
            (Some("auth:other"), None, "rest"),
            (Some("auth:other"), Some("interactive"), "high"),
            (None, Some("interactive"), "rest"),
        ] {
            let mut ctx = encode_ctx(&registry, tenant, class, pictured);
            stage.execute(&mut ctx).await.expect("a placement");
            let row = format!("{tenant:?} {class:?}, an image: {pictured}");
            assert_eq!(said_since(&said), [profile], "{row}");
            assert_eq!(encoders_of(&ctx), usize::from(pictured), "{row}");
        }
    }
}

/// An encode request's retry selects its pair alone, and holds the request
/// no more. It states the caller again off the meta the build kept, so the
/// binding its caller names decides each retry as it decided the first
/// attempt. The caller is read where the retry is made, as a pair's retry
/// reads it: a retry whose meta names another tenant goes by that tenant's
/// binding.
#[tokio::test]
async fn an_encode_requests_retry_is_decided_by_the_binding_its_caller_names() {
    let (stage, registry, said) = encode_stage();
    let plan = retained_plan(&[1, 2, 3]);
    for pictured in [true, false] {
        for (tenant, class, profile) in [
            (OWN_TENANT, None, "own"),
            ("auth:other", Some("interactive"), "high"),
            ("auth:other", None, "rest"),
        ] {
            let mut first = encode_ctx(&registry, Some(tenant), class, pictured);
            stage.execute(&mut first).await.expect("a placement");
            let row = format!("{tenant} {class:?}, an image: {pictured}");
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
