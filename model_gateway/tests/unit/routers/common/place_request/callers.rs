//! The cases of what this gateway states of a request's caller where Grand
//! Central decides ([`Callers`]), and the engine the routes' cases of a
//! caller share ([`callers_engine_on`]): its spec gives one tenant a
//! profile of its own, and the bands over `default` another.

use std::sync::{Mutex, OnceLock};

use axum::http::HeaderValue;
use llm_tokenizer::registry::TokenizerRegistry;
use smg_data_connector::{
    MemoryConversationItemStorage, MemoryConversationStorage, MemoryResponseStorage,
};
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
    tracking::EventSet,
};
use tracing_test::traced_test;

use super::*;
use crate::{
    app_context::{AppContext, AppContextBuildError, AppContextBuilder},
    config::types::{PolicyConfig, RouterConfig, TenantApiKeyEntry},
    middleware::AuthConfig,
    routers::{
        common::{placement::tests::engine_on, snapshot::WorkerRegistry},
        gateway::Gateway,
    },
    server::{build_app, health::ProbeState, http_client, AppState},
    tenant::{TenantKey, MAX_TENANT_ID_LEN},
};

/// The profiles that decided a case's requests, by name and in order.
pub(crate) type Said = Arc<Mutex<Vec<&'static str>>>;

/// A scorer that ranks every worker alike and says its own name for each
/// request it ranks: the word of the profile whose binding took the
/// request. Where `leased`, it takes every word of a lease. A spec with
/// such a stage leases every request, whichever profile decides it: the
/// engine is then owed each request's events.
#[derive(Debug)]
struct Says {
    said: Said,
    word: &'static str,
    leased: bool,
}

impl Lifecycle for Says {
    fn hears(&self) -> EventSet {
        if self.leased {
            EventSet::LEASE
        } else {
            EventSet::NONE
        }
    }
}

impl Scorer for Says {
    fn name(&self) -> &'static str {
        self.word
    }

    fn score(&self, _: &RequestFacts<'_>, _: &[Candidate], _: &[u32], out: &mut [f32]) -> TieBand {
        self.said.lock().expect("the profiles said").push(self.word);
        out.fill(0.0);
        TieBand::NORMALIZED
    }
}

/// The tenant whose requests [`callers_engine_on`]'s spec binds to the
/// profile `own`.
pub(crate) const OWN_TENANT: &str = "auth:acme";

/// A request's headers with `class` as its priority header.
pub(crate) fn asking(class: &'static str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("x-smg-priority", HeaderValue::from_static(class));
    headers
}

/// The gateway states a request's tenant to the engine.
fn catalog() -> StageRegistry {
    StageRegistry::builtin().stating_tenants()
}

/// The document of `generation` and its checked form. It gives [`OWN_TENANT`]
/// the profile `own`, any other request above zero `high`, and the rest
/// `rest`. Each profile says its name into `said` and hears a lease's
/// words where `leased` ([`Says`]). Where `by_callers` is false the
/// document keeps only the last binding and reads no caller.
fn numbered(
    said: &Said,
    leased: bool,
    generation: u64,
    by_callers: bool,
) -> (PolicySpec, AppliedSpec) {
    let mut stages = catalog();
    for word in ["own", "high", "rest"] {
        let said = Arc::clone(said);
        let says = move || -> Box<dyn Scorer> {
            Box::new(Says {
                said: Arc::clone(&said),
                word,
                leased,
            })
        };
        stages.scorer(word, says).expect("a free name");
    }
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "tenants":{{"*":{{"max_priority":200}}}},
            "profiles":{{"own":{{"score":["own"],"pick":"best"}},
                         "high":{{"score":["high"],"pick":"best"}},
                         "rest":{{"score":["rest"],"pick":"best"}}}},
            "bindings":[
              {{"match":{{"model":"*","tenant":"{OWN_TENANT}"}},"profile":"own"}},
              {{"match":{{"model":"*","priority":{{"min":1}}}},"profile":"high"}},
              {{"match":{{"model":"*"}},"profile":"rest"}}]}}"#
    );
    let mut document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    document.generation = generation;
    if by_callers {
        document.tenants.entry(OWN_TENANT.to_owned()).or_default();
    } else {
        document.tenants.clear();
        document.bindings = document.bindings.split_off(2);
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    (document, spec.expect("the catalog states a tenant"))
}

/// Hands `policies` an engine over a spec that gives [`OWN_TENANT`] the
/// profile `own` and the bands over `default` the profile `high`
/// ([`numbered`]). The spec caps every tenant at 200.
/// Its stages hear nothing: the engine is owed no request's events.
/// Answers what its profiles said.
pub(crate) fn callers_engine_on(policies: &PolicyRegistry) -> Said {
    callers_engine(policies, false, true)
}

/// [`callers_engine_on`] over the spec whose stages take a lease's words:
/// the engine is owed the events of every request it decides.
pub(crate) fn leasing_callers_engine_on(policies: &PolicyRegistry) -> Said {
    callers_engine(policies, true, true)
}

/// [`callers_engine_on`] over the spec's last binding alone: a spec that
/// matches by no caller.
pub(crate) fn unmatched_engine_on(policies: &PolicyRegistry) -> Said {
    callers_engine(policies, false, false)
}

/// The whole spec of [`callers_engine_on`] under the next number, with its
/// document: what a controller pushes behind [`unmatched_engine_on`]'s
/// spec. Its profiles say into `said`.
pub(crate) fn callers_spec_behind(said: &Said) -> (PolicySpec, AppliedSpec) {
    numbered(said, false, 2, true)
}

fn callers_engine(policies: &PolicyRegistry, leased: bool, by_callers: bool) -> Said {
    let said = Said::default();
    engine_on(policies, numbered(&said, leased, 1, by_callers).1);
    said
}

/// What [`Callers`] reads off a spec whose first binding matches by
/// `matcher` beside its model: the fields of a JSON object, each behind a
/// comma.
fn reading(matcher: &str) -> Callers {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{{"match":{{"model":"*"{matcher}}},"profile":"p"}},
                        {{"match":{{"model":"*"}},"profile":"p"}}]}}"#
    );
    read_off(&text)
}

/// What [`Callers`] reads off the spec that `text` writes, with each
/// tenant that a binding names listed under `tenants`.
fn read_off(text: &str) -> Callers {
    let callers = Callers::default();
    callers.read_spec(&applied(text));
    callers
}

/// The spec that `text` writes, checked over the gateway's catalog, with
/// each tenant that a binding names listed under `tenants`.
fn applied(text: &str) -> AppliedSpec {
    let mut document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    for binding in &document.bindings {
        if let Some(tenant) = &binding.matcher.tenant {
            document.tenants.entry(tenant.clone()).or_default();
        }
    }
    AppliedSpec::validate_in(&document, &catalog(), &[]).expect("a valid spec")
}

/// A pushed spec that caps a named tenant comes in force behind one that
/// reads no tenant. Its word joins the callers' ahead of the put, so a
/// request decided between the put and the word's refresh states its
/// tenant: it never meets the new spec as a request of no tenant, which
/// would take the cap of `"*"`. Behind the refresh the word is the new
/// spec's alone, so the old spec's word stands until then the other way.
#[test]
fn a_spec_to_come_joins_the_word_ahead_of_its_put() {
    let spec = |tenants: &str| {
        applied(&format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "tenants":{{{tenants}}},
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        ))
    };
    let starred = spec(r#""*":{"max_priority":100}"#);
    let named = spec(r#""auth:acme":{"max_priority":-100},"*":{"max_priority":100}"#);
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let stated = Stated::of_limit(Some(64));
    let own = stated.of_caller(fingerprint(OWN_TENANT.as_bytes()), 0);
    let callers = Callers::default();
    callers.read_spec(&starred);
    assert_eq!(callers.states(stated, Some(&meta)), stated, "no tenant");
    callers.read_spec_too(&named);
    assert_eq!(callers.states(stated, Some(&meta)), own, "ahead of the put");
    callers.read_spec(&named);
    assert_eq!(callers.states(stated, Some(&meta)), own, "behind it");
    callers.read_spec_too(&starred);
    assert_eq!(callers.states(stated, Some(&meta)), own, "the old word");
    callers.read_spec(&starred);
    assert_eq!(callers.states(stated, Some(&meta)), stated, "the new one");
}

/// Sets by hand the word [`Callers::read_spec`] stores under a spec whose
/// admission states a limit of tokens, beside what `callers` read already.
/// A spec sets it by an admission that is on and states such a limit
/// ([`AppliedSpec::limits_tokens`]); the cases of what a route states
/// under one set it here.
fn limiting(callers: &Callers) {
    callers.asked.fetch_or(Callers::SIZES, Ordering::Release);
}

/// [`limiting`] on the registry's own callers, for a route's case: every
/// later request of `policies` is decided as under a limit of tokens,
/// until its spec is read again.
pub(crate) fn limiting_tokens_on(policies: &PolicyRegistry) {
    limiting(policies.callers());
}

const BY_TENANT: &str = r#","tenant":"auth:acme""#;
const BY_BAND: &str = r#","priority":{"min":1}"#;

/// A match by model, prompt size or priority alone leaves the caller's
/// meta unread. The route keeps its output limit and can send the body
/// on unread under each of these specs.
#[test]
fn a_match_that_needs_no_tenant_leaves_the_callers_meta_unread() {
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let stated = Stated::of_limit(Some(64));
    for matcher in ["", r#","prompt_tokens":{"min":8}"#, BY_BAND] {
        let callers = reading(matcher);
        let answer = callers.states(stated, Some(&meta));
        assert_eq!(answer, stated, "{matcher}");
        let unasked = || panic!("no caller is looked up");
        let answer = callers.states_by(stated, unasked);
        assert_eq!(answer, stated, "{matcher}");
        let unwalked = || panic!("no body is walked");
        let answer = callers.states_sized(stated, Some(&meta), unwalked);
        assert_eq!(answer, stated, "{matcher}");
        let unasked = || panic!("no caller is looked up");
        let answer = callers.states_unread(stated, unasked);
        assert_eq!(answer, Some(stated), "{matcher}");
    }
}

/// Under a limit of tokens a route that holds its request's body states
/// the body's own size, beside the caller's facts the spec matches by, and
/// a route that would send the body on unread states nothing: its request
/// is handed back. A route that holds no body states its caller as
/// before. Under a spec that matches by a caller and limits no tokens, no
/// body is walked.
#[test]
fn under_a_limit_of_tokens_a_route_states_its_bodys_size() {
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let stated = Stated::of_limit(Some(64));
    let own = fingerprint(OWN_TENANT.as_bytes());
    let size = || 48;
    let unasked = || panic!("no caller is looked up");

    let limited = reading("");
    limiting(&limited);
    let answer = limited.states_sized(stated, Some(&meta), size);
    assert_eq!(answer, stated.sized(48));
    assert_eq!(limited.states_unread(stated, unasked), None);
    assert_eq!(limited.states(stated, Some(&meta)), stated);

    let by_tenant = reading(BY_TENANT);
    let unwalked = || panic!("no body is walked");
    let answer = by_tenant.states_sized(stated, Some(&meta), unwalked);
    assert_eq!(answer, stated.of_caller(own, 0));
    let caller = || Some(&meta);
    let answer = by_tenant.states_unread(stated, caller);
    assert_eq!(answer, Some(stated.of_caller(own, 0)));

    limiting(&by_tenant);
    let answer = by_tenant.states_sized(stated, Some(&meta), size);
    assert_eq!(answer, stated.sized(48).of_caller(own, 0));
    assert_eq!(by_tenant.states_unread(stated, unasked), None);
}

/// Reading the next spec replaces the tenant and size bits together. A
/// spec that reads a tenant and limits no tokens clears the size bit.
#[test]
fn a_spec_read_again_stores_its_limits_word_with_its_callers() {
    let callers = reading(BY_TENANT);
    limiting(&callers);
    let stated = Stated::nothing();
    let unasked = || panic!("no caller is looked up");
    assert_eq!(callers.states_unread(stated, unasked), None);
    let (_, next) = numbered(&Said::default(), false, 2, true);
    callers.read_spec(&next);
    let unwalked = || panic!("no body is walked");
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let answer = callers.states_sized(stated, Some(&meta), unwalked);
    assert_eq!(answer.tenant, fingerprint(OWN_TENANT.as_bytes()));
}

/// A binding that matches by a tenant gets its key's fingerprint. The
/// route keeps its output limit and states priority zero. A route with
/// no meta states no tenant.
#[test]
fn a_request_states_its_tenant_to_a_binding_that_reads_it() {
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let stated = Stated::of_limit(Some(64));
    let own = fingerprint(OWN_TENANT.as_bytes());
    let callers = reading(BY_TENANT);
    assert_eq!(
        callers.states(stated, Some(&meta)),
        stated.of_caller(own, 0)
    );
    assert_eq!(callers.states(stated, None), stated);
}

/// An admission that holds by priority alone leaves the tenant unread.
/// The engine reads the priority header when it decides the request.
#[test]
fn an_admission_that_holds_by_priority_alone_needs_no_caller_meta() {
    let callers = read_off(
        r#"{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{"p":{"filter":["healthy"],"pick":"round-robin"}},
            "admissions":{"batch":{
                "load_limits":{"single":[{"limit":2,"metrics":[{"name":"sent.requests"}]}]},
                "scheduler":{"retry_after_s":{"min":1,"max":2},
                    "queues":[{"priority":-1,"size":8,"timeout_ms":1000}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"p","admission":"batch"}]}"#,
    );
    let stated = Stated::of_limit(Some(64));
    let answer = callers.states_by(stated, || panic!("no tenant is looked up"));
    assert_eq!(answer, stated);
}

/// A spec that writes a cap under a tenant's id reads its fingerprint
/// even when the binding matches by model alone. A wildcard cap applies
/// to every request and needs no tenant lookup, and neither does an
/// entry that only lists its tenant.
#[test]
fn a_request_states_its_tenant_to_a_spec_that_caps_a_named_tenant() {
    let reading = |tenants: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "tenants":{{{tenants}}},
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        );
        read_off(&text)
    };
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let stated = Stated::of_limit(Some(64));
    let own = fingerprint(OWN_TENANT.as_bytes());
    let bound = reading(r#""auth:acme":{"max_priority":0}"#);
    assert_eq!(bound.states(stated, Some(&meta)), stated.of_caller(own, 0));
    for tenants in ["", r#""*":{"max_priority":200}"#, r#""auth:acme":{}"#] {
        let answer = reading(tenants).states_by(stated, || panic!("no tenant is looked up"));
        assert_eq!(answer, stated, "{tenants}");
    }
}

/// The call a route hands its placement states the output limit with the
/// tenant its spec reads. Under a registry whose engine was never set,
/// as a classic gateway's, the call states the route's limit alone.
#[test]
fn a_routes_call_states_its_own_words_with_its_callers() {
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let own = fingerprint(OWN_TENANT.as_bytes());
    let limit = || Stated::of_limit(Some(64));

    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let call = stating(&policies, Some(&meta), limit);
    assert_eq!(call(), limit());

    let _said = callers_engine_on(&policies);
    let call = stating(&policies, Some(&meta), limit);
    assert_eq!(call(), limit().of_caller(own, 0));
    let call = stating(&policies, None, Stated::nothing);
    assert_eq!(call(), Stated::nothing());
}

#[test]
#[traced_test]
fn the_registry_leaves_a_supplied_specs_caps_to_the_engine() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let gone = dir.path().join("priority-scheduler.yaml");
    for scheduler in [true, false] {
        let tenants = r#""auth:acme":{"max_priority":100}"#;
        let (document, spec) = queued_under(tenants, &["held"], &CUT, 1);
        let config = RouterConfig {
            grand_central: true,
            policy_spec: Some(document),
            priority_scheduler_enabled: scheduler,
            priority_scheduler_config: Some(gone.to_string_lossy().into_owned()),
            ..RouterConfig::default()
        };
        let policies = PolicyRegistry::of_config(&config);
        policies.callers().read_spec(&spec);
        let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
        let stated = policies.callers().states(Stated::nothing(), Some(&meta));
        assert_eq!(
            stated,
            Stated::nothing().of_caller(fingerprint(OWN_TENANT.as_bytes()), 0)
        );
    }
    assert!(!logs_contain("priority_scheduler_config"));
    assert!(!logs_contain("priority scheduler's settings"));
}

/// A spec with one admission and binding per name, the last for every model;
/// each of `queues` is a queue's field prefix, `""` for the top queue.
fn queued(admissions: &[&str], queues: &[&str], generation: u64) -> (PolicySpec, AppliedSpec) {
    queued_under("", admissions, queues, generation)
}

/// [`queued`] with `tenants` as the spec's `tenants` section.
fn queued_under(
    tenants: &str,
    admissions: &[&str],
    queues: &[&str],
    generation: u64,
) -> (PolicySpec, AppliedSpec) {
    let queue = |priority: &&str| format!(r#"{{{priority}"size":8,"timeout_ms":1000}}"#);
    let queues = queues.iter().map(queue).collect::<Vec<_>>().join(",");
    let admission = |name: &&str| {
        format!(
            r#""{name}":{{"load_limits":{{"single":[{{"limit":2,"metrics":[{{"name":"sent.requests"}}]}}]}},
                "scheduler":{{"retry_after_s":{{"min":1,"max":2}},"queues":[{queues}]}}}}"#
        )
    };
    let last = admissions.len() - 1;
    let binding = |(at, name): (usize, &&str)| {
        let model = if at == last {
            "*".to_owned()
        } else {
            format!("m{at}")
        };
        format!(r#"{{"match":{{"model":"{model}"}},"profile":"p","admission":"{name}"}}"#)
    };
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":{generation},"tenants":{{{tenants}}},
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "admissions":{{{}}},"bindings":[{}]}}"#,
        admissions
            .iter()
            .map(admission)
            .collect::<Vec<_>>()
            .join(","),
        admissions
            .iter()
            .enumerate()
            .map(binding)
            .collect::<Vec<_>>()
            .join(",")
    );
    let document: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let spec = AppliedSpec::validate_in(&document, &catalog(), &[]).expect("a valid spec");
    (document, spec)
}

/// Queues of band 0 and over it: the upper one is out of reach under `default`.
const CUT: [&str; 2] = [r#""priority":0,"#, ""];

/// The lines of `lines` that warn that a queue is out of reach.
fn out_of_reach<'a>(lines: &'a [&'a str]) -> impl Iterator<Item = &'a &'a str> {
    let said = "each have a priority queue";
    lines.iter().filter(move |line| line.contains(said))
}

fn check_warnings<'a>(
    lines: &[&str],
    expected: impl IntoIterator<Item = (&'a str, Option<&'a str>)>,
) -> Result<(), String> {
    let mut wrong = Vec::new();
    for (name, reason) in expected {
        let named = format!("`{name}`");
        let warnings: Vec<_> = out_of_reach(lines)
            .filter(|line| line.contains(&named))
            .collect();
        match (reason, &warnings[..]) {
            (None, []) => {}
            (Some(reason), [line]) if line.contains(reason) => {}
            _ => wrong.push(format!("{name} ({reason:?}): {warnings:?}")),
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

fn policies_with_serving_keys(config: &RouterConfig) -> PolicyRegistry {
    let policies = PolicyRegistry::of_config(config);
    let auth = AuthConfig::with_tenant_keys(config.api_key.clone(), &config.tenant_api_keys);
    policies.callers().follow_serving_keys(auth, None);
    policies
}

/// At the start and behind each push; a spec of one queue is not warned.
#[test]
#[traced_test]
fn a_queue_over_the_default_cap_is_warned_once_for_each_spec_that_has_one() {
    let policies = policies_with_serving_keys(&RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    });
    engine_on(&policies, queued(&["held"], &CUT, 1).1);
    let workers = WorkerRegistry::new();
    let engine = policies.engine().expect("the engine of the start");
    let tenants = r#""auth:acme":{"max_priority":100}"#;
    let (document, stale) = queued_under(tenants, &["stale"], &CUT, 1);
    assert!(policies
        .put_pushed(engine, &workers, document, stale)
        .is_err());
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let stated = policies.callers().states(Stated::nothing(), Some(&meta));
    assert_eq!(
        stated,
        Stated::nothing(),
        "the spec in force reads no tenant"
    );
    for (generation, queues) in [
        (2, &[""][..]),
        (3, &[r#""priority":0,"#, r#""priority":100,"#]),
    ] {
        let (document, spec) = queued(&["held"], queues, generation);
        let put = policies.put_pushed(engine, &workers, document, spec);
        assert!(put.is_ok(), "the engine's next number");
    }
    logs_assert(|lines: &[&str]| match out_of_reach(lines).count() {
        2 => Ok(()),
        said => Err(format!(
            "{said} warnings of three specs, two of them cut off"
        )),
    });
}

/// One warning names every admission with a queue out of reach.
#[test]
#[traced_test]
fn one_warning_names_every_admission_cut_off() {
    let policies = policies_with_serving_keys(&RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    });
    engine_on(&policies, queued(&["first", "second"], &CUT, 1).1);
    logs_assert(|lines: &[&str]| {
        let said: Vec<_> = out_of_reach(lines).collect();
        match said[..] {
            [line] if line.contains("`first`") && line.contains("`second`") => Ok(()),
            _ => Err(format!("not one line naming both admissions: {said:?}")),
        }
    });
}

fn tenant_keys(ids: &[&str]) -> Vec<TenantApiKeyEntry> {
    ids.iter()
        .map(|id| TenantApiKeyEntry {
            tenant_id: (*id).to_owned(),
            key: format!("fixture-{id}"),
        })
        .collect()
}

#[test]
#[traced_test]
fn a_cap_that_reaches_every_queue_is_not_warned() {
    for (tenants, queues) in [
        (r#""*":{"max_priority":100}"#, &CUT[..]),
        (r#""auth:acme":{"max_priority":100}"#, &CUT[..]),
        ("", &[r#""priority":-1,"#, ""][..]),
    ] {
        let policies = policies_with_serving_keys(&RouterConfig {
            grand_central: true,
            tenant_api_keys: tenant_keys(&["acme"]),
            priority_scheduler_default_max_class: "bulk".to_owned(),
            ..RouterConfig::default()
        });
        engine_on(&policies, queued_under(tenants, &["held"], queues, 1).1);
    }
    assert!(!logs_contain("each have a priority queue"));
}

#[test]
#[traced_test]
fn only_a_tenant_the_gateway_can_resolve_can_raise_the_band() {
    let open = RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    };
    let mut trusted = open.clone();
    trusted.tenant_resolution.trust_tenant_header = true;
    let named = RouterConfig {
        tenant_api_keys: tenant_keys(&["acme"]),
        ..trusted.clone()
    };
    let shared = RouterConfig {
        api_key: Some("fixture-shared".to_owned()),
        ..open.clone()
    };
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer fixture-shared"),
    );
    let key = AuthConfig::new(shared.api_key.clone())
        .require_tenant(&headers)
        .expect("the shared key's tenant");
    let at_limit = format!("header:{}", "a".repeat(MAX_TENANT_ID_LEN));
    let over_limit = format!("{at_limit}a");
    let rows = [
        ("no_auth", &open, "auth:acme", false),
        ("matching", &named, "auth:acme", true),
        ("other", &named, "auth:other", false),
        ("shared", &shared, key.as_str(), true),
        ("shared_only", &shared, "auth:acme", false),
        ("auth_first", &named, "header:acme", false),
        ("auth_over_ip", &named, "ip:192.0.2.1", false),
        ("ip", &open, "ip:192.0.2.1", true),
        ("header_untrusted", &open, "header:acme", false),
        ("header_at_limit", &trusted, at_limit.as_str(), true),
        ("header_over_limit", &trusted, over_limit.as_str(), false),
    ];
    let mut expected = Vec::new();
    for (name, config, tenant, reachable) in rows {
        let tenants = format!(r#""{tenant}":{{"max_priority":100}},"*":{{"max_priority":0}}"#);
        let policies = policies_with_serving_keys(config);
        engine_on(&policies, queued_under(&tenants, &[name], &CUT, 1).1);
        expected.push((name, (!reachable).then_some("above 0")));
    }
    logs_assert(|lines| check_warnings(lines, expected.iter().copied()));
}

#[test]
#[traced_test]
fn a_tenant_added_by_a_key_reload_keeps_its_priority_override() {
    let tenants = r#""auth:acme":{"max_priority":100}"#;
    let config = RouterConfig {
        tenant_api_keys: tenant_keys(&["other"]),
        grand_central: true,
        ..RouterConfig::default()
    };
    let auth = AuthConfig::with_tenant_keys(None, &config.tenant_api_keys);
    let policies = PolicyRegistry::of_config(&config);
    policies.callers().follow_serving_keys(auth.clone(), None);
    engine_on(
        &policies,
        queued_under(tenants, &["before_reload"], &CUT, 1).1,
    );

    auth.replace(AuthConfig::key_map(None, &tenant_keys(&["acme"])));
    let mut headers = asking("system");
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer fixture-acme"),
    );
    let tenant = auth.require_tenant(&headers).expect("the new tenant");
    let caller = RouteRequestMeta::new(tenant);
    let stated = policies.callers().states(Stated::nothing(), Some(&caller));
    assert_eq!(
        stated,
        Stated::nothing().of_caller(fingerprint(OWN_TENANT.as_bytes()), 0)
    );

    let engine = policies.engine().expect("the engine of the start");
    let (document, spec) = queued_under(tenants, &["after_reload"], &CUT, 2);
    let put = policies.put_pushed(engine, &WorkerRegistry::new(), document, spec);
    assert!(put.is_ok(), "the engine's next number");
    let expected = [("before_reload", Some("above 0")), ("after_reload", None)];
    logs_assert(|lines| check_warnings(lines, expected));
}

fn context_builder(config: RouterConfig, policies: &Arc<PolicyRegistry>) -> AppContextBuilder {
    AppContext::builder()
        .client(http_client())
        .worker_registry(Arc::new(WorkerRegistry::new()))
        .policy_registry(Arc::clone(policies))
        .router_config(config)
        .response_storage(Arc::new(MemoryResponseStorage::new()))
        .conversation_storage(Arc::new(MemoryConversationStorage::new()))
        .conversation_item_storage(Arc::new(MemoryConversationItemStorage::new()))
        .worker_monitor(None)
        .worker_job_queue(Arc::new(OnceLock::new()))
        .workflow_engines(Arc::new(OnceLock::new()))
        .mcp_orchestrator(Arc::new(OnceLock::new()))
}

fn app_state(builder: AppContextBuilder) -> Arc<AppState> {
    let context = Arc::new(
        builder
            .tokenizer_registry(Arc::new(TokenizerRegistry::new()))
            .build()
            .expect("an app context"),
    );
    Arc::new(AppState {
        router: Arc::new(Gateway::new(context.worker_registry.clone())),
        probe_state: ProbeState::new(context.inflight_tracker.clone()),
        context,
        admission_queue: None,
        gateway: None,
        mesh_handler: None,
        mesh_adapters: None,
        secret_sources: Default::default(),
        secrets: None,
    })
}

#[tokio::test]
#[traced_test]
async fn queue_warnings_follow_only_successfully_built_routes() {
    enum Rebuild {
        None,
        Routes,
        ReloadThenRoutes,
        InvalidRoutes,
        InvalidContext,
    }

    let rows = [
        ("reachable", "other", "acme", Rebuild::None, false),
        ("unreachable", "acme", "other", Rebuild::None, true),
        ("same_tenants", "other", "other", Rebuild::Routes, true),
        ("replaced", "acme", "acme", Rebuild::Routes, true),
        ("reloaded", "acme", "acme", Rebuild::ReloadThenRoutes, true),
        (
            "invalid_routes",
            "acme",
            "acme",
            Rebuild::InvalidRoutes,
            false,
        ),
        (
            "invalid_context",
            "acme",
            "acme",
            Rebuild::InvalidContext,
            false,
        ),
    ];
    let auth_for = |tenant| AuthConfig::with_tenant_keys(None, &tenant_keys(&[tenant]));
    let build = |state, auth| {
        build_app(
            state,
            auth,
            AuthConfig::new(None),
            None,
            1 << 20,
            vec![],
            vec![],
        )
    };
    let tenants = r#""auth:acme":{"max_priority":100}"#;
    let mut expected = Vec::new();
    for (name, configured, serving, rebuild, warns) in rows {
        let config = RouterConfig {
            tenant_api_keys: tenant_keys(&[configured]),
            grand_central: true,
            ..RouterConfig::default()
        };
        let policies = Arc::new(PolicyRegistry::of_config(&config));
        let startup = format!("{name}_startup");
        engine_on(&policies, queued_under(tenants, &[&startup], &CUT, 1).1);
        let state = app_state(context_builder(config.clone(), &policies));
        let mut replacement = config;
        replacement.tenant_api_keys = tenant_keys(&["other"]);
        replacement.tenant_resolution.tenant_header_name = "invalid header".to_owned();
        let invalid = matches!(rebuild, Rebuild::InvalidRoutes)
            .then(|| app_state(context_builder(replacement.clone(), &policies)));
        let auth = auth_for(serving);
        let _routes = build(Arc::clone(&state), auth.clone()).expect("the routes build");
        match rebuild {
            Rebuild::None => {}
            Rebuild::Routes => {
                let _routes =
                    build(state, auth_for("other")).expect("the replacement routes build");
            }
            Rebuild::ReloadThenRoutes => {
                auth.replace(AuthConfig::key_map(None, &tenant_keys(&["other"])));
                let _routes = build(state, auth).expect("the routes build with reloaded keys");
            }
            Rebuild::InvalidRoutes => {
                assert!(build(invalid.expect("invalid route state"), auth_for("other")).is_err());
            }
            Rebuild::InvalidContext => {
                let result = context_builder(replacement, &policies).build();
                assert!(matches!(
                    result,
                    Err(AppContextBuildError::MissingField("tokenizer_registry"))
                ));
            }
        }

        let pushed = format!("{name}_pushed");
        let engine = policies.engine().expect("the engine of the start");
        let (document, spec) = queued_under(tenants, &[&pushed], &CUT, 2);
        let put = policies.put_pushed(engine, &WorkerRegistry::new(), document, spec);
        assert!(put.is_ok(), "the engine's next number");
        expected.extend([startup, pushed].map(|admission| (admission, warns.then_some("above 0"))));
    }
    logs_assert(|lines| {
        check_warnings(
            lines,
            expected
                .iter()
                .map(|(name, reason)| (name.as_str(), *reason)),
        )
    });
}

/// A push can lower the wildcard cap while both queues keep their priorities.
#[test]
#[traced_test]
fn every_spec_with_a_queue_out_of_reach_is_warned_with_its_reason() {
    let workers = WorkerRegistry::new();
    let mut rows = Vec::new();
    let lowered = r#""*":{"max_priority":-100}"#;
    for (pushed, tenants, band) in [(true, lowered, -100), (false, "", 0)] {
        for (lower, cut) in [(band - 1, false), (band, true), (band + 1, true)] {
            let name = format!("r{}", rows.len());
            let policies = policies_with_serving_keys(&RouterConfig {
                grand_central: true,
                priority_scheduler_default_max_class: "system".to_owned(),
                ..RouterConfig::default()
            });
            let lower = format!(r#""priority":{lower},"#);
            let queues = [lower.as_str(), ""];
            let (document, spec) = queued_under(tenants, &[&name], &queues, 2);
            if pushed {
                engine_on(&policies, queued(&[&name], &queues, 1).1);
                let engine = policies.engine().expect("the engine of the start");
                let put = policies.put_pushed(engine, &workers, document, spec);
                assert!(put.is_ok(), "the engine's next number");
            } else {
                engine_on(&policies, spec);
            }
            rows.push((name, cut, band));
        }
    }
    logs_assert(|lines: &[&str]| {
        for (name, cut, band) in &rows {
            let named = format!("`{name}`");
            let said: Vec<_> = out_of_reach(lines)
                .filter(|line| line.contains(&named))
                .collect();
            let above = format!("above {band}");
            match (cut, &said[..]) {
                (false, []) => {}
                (true, [line])
                    if line.contains("no new request reaches under this spec")
                        && line.contains("serving identities in force")
                        && line.contains(&above)
                        && line.contains("max_priority")
                        && line.contains("view.priority")
                        && !line.contains("--priority-scheduler") => {}
                _ => return Err(format!("{name} (cut: {cut}, {above}): {said:?}")),
            }
        }
        Ok(())
    });
}

#[test]
#[traced_test]
fn a_queue_is_warned_of_only_over_the_highest_band_a_request_reaches() {
    let policies = policies_with_serving_keys(&RouterConfig {
        grand_central: true,
        tenant_api_keys: tenant_keys(&["gold", "silver"]),
        ..RouterConfig::default()
    });
    let capped = r#""auth:gold":{"max_priority":50},"*":{"max_priority":0}"#;
    let higher = r#""auth:gold":{"priority":80,"max_priority":90},"*":{"max_priority":0}"#;
    let inherited = r#""auth:gold":{},"*":{"priority":75,"max_priority":80}"#;
    let probe = r#""auth:gold":{"max_priority":-10},"auth:silver":{"max_priority":-20},"*":{"max_priority":90}"#;
    let rows = [
        (
            "header",
            r#""*":{"max_priority":100}"#,
            70,
            Some("above 70"),
        ),
        ("cap", capped, 50, Some("above 50")),
        ("below_cap", capped, 49, None),
        ("own", higher, 79, None),
        ("above_own", higher, 80, Some("above 80")),
        ("inherited", inherited, 75, Some("above 75")),
        ("default_cap", "", 4, Some("above 4")),
        ("probe", probe, 4, Some("above 4")),
        ("below_probe", probe, 3, None),
        (
            "negative",
            r#""*":{"max_priority":-5}"#,
            -5,
            Some("above -5"),
        ),
    ];
    for (generation, (name, tenants, lower, _)) in (1..).zip(rows) {
        let lower = format!(r#""priority":{lower},"#);
        let (mut document, _) = queued_under(tenants, &[name], &[&lower, ""], generation);
        document.view.priority = serde_json::from_str(
            r#"{"header":"x-urgency","values":{"rush":70,"slow":-10},"default":4}"#,
        )
        .expect("a custom priority table");
        let spec = AppliedSpec::validate_in(&document, &catalog(), &[]).expect("a valid spec");
        policies.callers().read_spec(&spec);
    }
    logs_assert(|lines| check_warnings(lines, rows.map(|(name, .., reason)| (name, reason))));
}
