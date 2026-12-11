//! The cases of what this gateway states of a request's caller where Grand
//! Central decides ([`Callers`]), and the engine the routes' cases of a
//! caller share ([`callers_engine_on`]): its spec gives one tenant a
//! profile of its own, and the bands over `default` another.

use std::sync::Mutex;

use axum::http::HeaderValue;
use smg_grand_central::{
    document::{AppliedSpec, PolicySpec},
    engine::{Candidate, RequestFacts, Scorer, TieBand},
    stages::{Lifecycle, StageRegistry},
    tracking::EventSet,
};

use super::*;
use crate::{
    config::types::PolicyConfig, routers::common::placement::tests::engine_on, tenant::TenantKey,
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
                "load_limits":[{"used":{"sent.requests":1},"capacity_per_worker":2}],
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
