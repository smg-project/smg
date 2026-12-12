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
use tracing_test::traced_test;

use super::*;
use crate::{
    config::types::{PolicyConfig, RouterConfig, TenantApiKeyEntry},
    middleware::AuthConfig,
    routers::common::{placement::tests::engine_on, snapshot::WorkerRegistry},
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
    headers.insert(PRIORITY_HEADER, HeaderValue::from_static(class));
    headers
}

/// The catalog of a gateway: it states a request's tenant and its band.
fn catalog() -> StageRegistry {
    StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities()
}

/// A spec that binds the requests of [`OWN_TENANT`] to the profile `own`,
/// every other request in the band of `interactive` or over it to `high`,
/// and the rest to `rest`. Each profile says its name into `said` where it
/// decides ([`Says`]). Where `leased`, its stages take a lease's words, so
/// the engine is owed the events of every request and each answer keeps
/// the engine's side. Else they hear nothing, and no answer keeps one.
fn callers_spec(said: &Said, leased: bool) -> AppliedSpec {
    numbered(said, leased, 1, true).1
}

/// The document of [`callers_spec`] under the number `generation`, with
/// its checked form. Where not `by_callers` it keeps its last binding
/// alone: a spec that matches by no caller, whose one profile says `rest`.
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
        document.bindings = document.bindings.split_off(2);
    }
    let spec = AppliedSpec::validate_in(&document, &stages, &[]);
    (document, spec.expect("the catalog states both"))
}

/// Hands `policies` an engine over a spec that gives [`OWN_TENANT`] the
/// profile `own` and the bands over `default` the profile `high`
/// ([`callers_spec`]), with every tenant's highest class at `system`.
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
    let classes = StaticTenantPolicyResolver::with_default(Class::System);
    policies.callers().set_classes(classes);
    engine_on(policies, numbered(&said, leased, 1, by_callers).1);
    said
}

/// What [`Callers`] reads off a spec whose first binding matches by
/// `matcher` beside its model: the fields of a JSON object, each behind a
/// comma. Every tenant's highest class is `highest`.
fn reading(matcher: &str, highest: Class) -> Callers {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{{"match":{{"model":"*"{matcher}}},"profile":"p"}},
                        {{"match":{{"model":"*"}},"profile":"p"}}]}}"#
    );
    read_off(&text, highest)
}

/// What [`Callers`] reads off the spec that `text` writes, with every
/// tenant's highest class at `highest`.
fn read_off(text: &str, highest: Class) -> Callers {
    let mut document: PolicySpec = serde_json::from_str(text).expect("a policy spec");
    for binding in &document.bindings {
        if let Some(tenant) = &binding.matcher.tenant {
            document.tenants.entry(tenant.clone()).or_default();
        }
    }
    let spec = AppliedSpec::validate_in(&document, &catalog(), &[]).expect("a valid spec");
    let callers = Callers::default();
    callers.read_spec(&spec);
    callers.set_classes(StaticTenantPolicyResolver::with_default(highest));
    callers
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

/// Under a spec that matches by no caller a request states none: the
/// record comes back as it went, whatever the request's headers and its
/// meta hold, and a route that looks its meta up is not asked for it. A
/// spec that matches by a prompt size is such a spec. No spec limits
/// tokens yet, so no body is walked for its size, and a route that sends
/// a body on unread still states its request.
#[test]
fn a_spec_that_matches_by_no_caller_reads_none() {
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let headers = asking("system");
    let stated = Stated::of_limit(Some(64));
    for matcher in ["", r#","prompt_tokens":{"min":8}"#] {
        let callers = reading(matcher, Class::System);
        let answer = callers.states(stated, Some(&headers), Some(&meta));
        assert_eq!(answer, stated, "{matcher}");
        let unasked = || panic!("no caller is looked up");
        let answer = callers.states_by(stated, Some(&headers), unasked);
        assert_eq!(answer, stated, "{matcher}");
        let unwalked = || panic!("no body is walked");
        let answer = callers.states_sized(stated, Some(&headers), Some(&meta), unwalked);
        assert_eq!(answer, stated, "{matcher}");
        let unasked = || panic!("no caller is looked up");
        let answer = callers.states_unread(stated, Some(&headers), unasked);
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
    let headers = asking("interactive");
    let stated = Stated::of_limit(Some(64));
    let own = fingerprint(OWN_TENANT.as_bytes());
    let size = || 48;
    let unasked = || panic!("no caller is looked up");

    let limited = reading("", Class::System);
    limiting(&limited);
    let answer = limited.states_sized(stated, Some(&headers), Some(&meta), size);
    assert_eq!(answer, stated.sized(48));
    assert_eq!(limited.states_unread(stated, Some(&headers), unasked), None);
    assert_eq!(limited.states(stated, Some(&headers), Some(&meta)), stated);

    let by_tenant = reading(BY_TENANT, Class::System);
    let unwalked = || panic!("no body is walked");
    let answer = by_tenant.states_sized(stated, Some(&headers), Some(&meta), unwalked);
    assert_eq!(answer, stated.of_caller(own, 0));
    let caller = || Some(&meta);
    let answer = by_tenant.states_unread(stated, Some(&headers), caller);
    assert_eq!(answer, Some(stated.of_caller(own, 0)));

    limiting(&by_tenant);
    let answer = by_tenant.states_sized(stated, Some(&headers), Some(&meta), size);
    assert_eq!(answer, stated.sized(48).of_caller(own, 0));
    assert_eq!(
        by_tenant.states_unread(stated, Some(&headers), unasked),
        None
    );
}

/// The word of a limit of tokens is the spec's own: a spec read again
/// stores its three answers together, so the word set by hand goes with
/// the next read of a spec that limits none.
#[test]
fn a_spec_read_again_stores_its_limits_word_with_its_callers() {
    let callers = reading(BY_TENANT, Class::System);
    limiting(&callers);
    let stated = Stated::nothing();
    let unasked = || panic!("no caller is looked up");
    assert_eq!(callers.states_unread(stated, None, unasked), None);
    callers.read_spec(&callers_spec(&Said::default(), false));
    let unwalked = || panic!("no body is walked");
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let answer = callers.states_sized(stated, None, Some(&meta), unwalked);
    assert_eq!(answer.tenant, fingerprint(OWN_TENANT.as_bytes()));
}

/// A request states the facts of its caller the spec matches by, and no
/// other, beside what its route stated: the fingerprint of its tenant key
/// under a spec that matches by a tenant, its band under one that matches
/// by a band. A request whose route holds no meta states no caller.
#[test]
fn a_request_states_the_facts_of_its_caller_the_spec_matches_by() {
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let headers = asking("interactive");
    let stated = Stated::of_limit(Some(64));
    let own = fingerprint(OWN_TENANT.as_bytes());

    let by_tenant = reading(BY_TENANT, Class::System);
    let answer = by_tenant.states(stated, Some(&headers), Some(&meta));
    assert_eq!(answer, stated.of_caller(own, 0));
    assert_eq!(by_tenant.states(stated, Some(&headers), None), stated);

    let by_band = reading(BY_BAND, Class::System);
    let answer = by_band.states(stated, Some(&headers), Some(&meta));
    assert_eq!(answer, stated.of_caller(0, 100));
    assert_eq!(by_band.states(stated, None, Some(&meta)), stated);
    assert_eq!(by_band.states(stated, Some(&headers), None), stated);
}

/// An admission that is on judges a request by its band, so a request
/// states its band under such a spec though no binding matches by one:
/// here a request that asks `bulk`. Under the same spec with the
/// admission off, since no binding names it, a request states no caller.
#[test]
fn a_request_states_its_band_to_an_admission_that_is_on() {
    let reading = |named: bool| {
        let admission = if named { r#","admission":"batch""# } else { "" };
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "admissions":{{"batch":{{
                    "load_limits":{{"single":[{{"limit":2,"metrics":[{{"name":"sent.requests"}}]}}]}},
                    "scheduler":{{"retry_after_s":{{"min":1,"max":2}},
                        "queues":[{{"priority":-1,"size":8,"timeout_ms":1000}}]}}}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"{admission}}}]}}"#
        );
        read_off(&text, Class::System)
    };
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let headers = asking("bulk");
    let stated = Stated::of_limit(Some(64));
    let answer = reading(true).states(stated, Some(&headers), Some(&meta));
    assert_eq!(answer, stated.of_caller(0, -100));
    let answer = reading(false).states(stated, Some(&headers), Some(&meta));
    assert_eq!(answer, stated);
}

/// A spec that writes `tenants` has its engine cut a request's band by its
/// tenant, so a request states both facts under such a spec though no
/// binding matches by either: its tenant's fingerprint, and its band as
/// its header asks it. The cut is the engine's: the band stated here
/// stands over its tenant's highest. Under the same spec with the section
/// empty a request states no caller.
#[test]
fn a_request_states_its_tenant_and_its_band_to_a_spec_that_writes_tenants() {
    let reading = |tenants: &str| {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "tenants":{{{tenants}}},
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[{{"match":{{"model":"*"}},"profile":"p"}}]}}"#
        );
        read_off(&text, Class::System)
    };
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let headers = asking("interactive");
    let stated = Stated::of_limit(Some(64));
    let own = fingerprint(OWN_TENANT.as_bytes());
    let bound = reading(r#""auth:acme":{"max_priority":0}"#);
    let answer = bound.states(stated, Some(&headers), Some(&meta));
    assert_eq!(answer, stated.of_caller(own, 100));
    let answer = reading("").states(stated, Some(&headers), Some(&meta));
    assert_eq!(answer, stated);
}

/// The band a request states is the class of its priority header under
/// its tenant's highest class, by its number: no header lifts a request
/// over its tenant's clamp, and an unknown word is `default`'s. With no
/// word of the scheduler's classes every request is in band zero.
#[test]
fn a_band_is_the_headers_class_under_the_tenants_highest() {
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    for (highest, header, band) in [
        (Class::System, "system", 200),
        (Class::Interactive, "system", 100),
        (Class::Default, "interactive", 0),
        (Class::Bulk, "system", -100),
        (Class::System, "bulk", -100),
        (Class::System, "urgent", 0),
    ] {
        let callers = reading(BY_BAND, highest);
        let stated = callers.states(Stated::nothing(), Some(&asking(header)), Some(&meta));
        assert_eq!(stated.priority, band, "{header} under {highest:?}");
        assert_eq!(stated.tenant, 0);
    }

    let unset = Callers::default();
    unset.read_spec(&callers_spec(&Said::default(), false));
    let stated = unset.states(Stated::nothing(), Some(&asking("system")), Some(&meta));
    assert_eq!(stated.priority, 0);
}

/// The call a route hands its placement states the route's own words with
/// its caller's, read where the call is made. Under a registry whose
/// engine was never set, as a classic gateway's, the call states the
/// route's words alone.
#[test]
fn a_routes_call_states_its_own_words_with_its_callers() {
    let meta = RouteRequestMeta::new(TenantKey::new(OWN_TENANT));
    let headers = asking("interactive");
    let own = fingerprint(OWN_TENANT.as_bytes());
    let limit = || Stated::of_limit(Some(64));

    let policies = PolicyRegistry::new(PolicyConfig::RoundRobin);
    let call = stating(&policies, Some(&headers), Some(&meta), limit);
    assert_eq!(call(), limit());

    let _said = callers_engine_on(&policies);
    let call = stating(&policies, Some(&headers), Some(&meta), limit);
    assert_eq!(call(), limit().of_caller(own, 100));
    let call = stating(&policies, None, None, Stated::nothing);
    assert_eq!(call(), Stated::nothing());
}

/// The registry of a gateway whose engine decides takes the scheduler's
/// word of each tenant's highest class at its start, with the scheduler on
/// or off: a band is read under it either way. Here a request that asks
/// `system` is held to its tenant's `interactive`.
#[test]
fn the_registry_reads_a_band_under_the_schedulers_classes() {
    let band = |scheduler: bool| {
        let config = RouterConfig {
            grand_central: true,
            priority_scheduler_enabled: scheduler,
            priority_scheduler_default_max_class: "interactive".to_owned(),
            ..RouterConfig::default()
        };
        let policies = PolicyRegistry::of_config(&config);
        engine_on(&policies, callers_spec(&Said::default(), false));
        let meta = RouteRequestMeta::new(TenantKey::new("auth:other"));
        let headers = asking("system");
        let callers = policies.callers();
        let stated = callers.states(Stated::nothing(), Some(&headers), Some(&meta));
        stated.priority
    };
    assert_eq!(band(true), 100);
    assert_eq!(band(false), 100);
}

/// The file can disappear after validation. A spec's tenant caps can still lower band 0.
#[test]
#[traced_test]
fn a_failed_read_of_the_schedulers_settings_is_said_in_one_line() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let gone = dir.path().join("priority-scheduler.yaml");
    for scheduler in [true, false] {
        let config = RouterConfig {
            grand_central: true,
            priority_scheduler_enabled: scheduler,
            priority_scheduler_config: Some(gone.to_string_lossy().into_owned()),
            ..RouterConfig::default()
        };
        let policies = PolicyRegistry::of_config(&config);
        engine_on(&policies, callers_spec(&Said::default(), false));
        let meta = RouteRequestMeta::new(TenantKey::new("auth:other"));
        let headers = asking("system");
        let callers = policies.callers();
        let stated = callers.states(Stated::nothing(), Some(&headers), Some(&meta));
        assert_eq!(stated.priority, 0, "{scheduler}");
    }
    logs_assert(|lines: &[&str]| {
        let said = "the gateway states band 0 before the spec applies tenant caps";
        let said = lines.iter().filter(|line| line.contains(said));
        match said
            .filter(|line| line.contains("priority_scheduler_config"))
            .count()
        {
            2 => Ok(()),
            said => Err(format!("{said} lines of two starts")),
        }
    });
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

/// At the start and behind each push; a spec of one queue is not warned.
#[test]
#[traced_test]
fn a_queue_over_the_default_cap_is_warned_once_for_each_spec_that_has_one() {
    let policies = PolicyRegistry::of_config(&RouterConfig {
        grand_central: true,
        ..RouterConfig::default()
    });
    engine_on(&policies, queued(&["held"], &CUT, 1).1);
    let workers = WorkerRegistry::new();
    let engine = policies.engine().expect("the engine of the start");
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
    let policies = PolicyRegistry::of_config(&RouterConfig {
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

/// A raised flag, a raised tenant's `max_class`, or a top queue at band 0.
#[test]
#[traced_test]
fn a_cap_that_reaches_every_queue_is_not_warned() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let raised = dir.path().join("priority-scheduler.yaml");
    let tenants = "tenant_policies:\n  \"auth:acme\":\n    max_class: interactive\n";
    std::fs::write(&raised, tenants).expect("the settings file");
    let raised = Some(raised.to_string_lossy().into_owned());
    for (max_class, file, queues) in [
        ("interactive", None, &CUT[..]),
        ("default", raised, &CUT[..]),
        ("default", None, &[r#""priority":-1,"#, ""][..]),
    ] {
        let policies = PolicyRegistry::of_config(&RouterConfig {
            grand_central: true,
            tenant_api_keys: tenant_keys(&["acme"]),
            priority_scheduler_default_max_class: max_class.to_owned(),
            priority_scheduler_config: file,
            ..RouterConfig::default()
        });
        engine_on(&policies, queued(&["held"], queues, 1).1);
    }
    logs_assert(|lines: &[&str]| {
        let unread = "the priority scheduler's settings were not read";
        let unread = lines.iter().filter(|line| line.contains(unread)).count();
        match (out_of_reach(lines).count(), unread) {
            (0, 0) => Ok(()),
            (said, unread) => Err(format!("{said} warnings and {unread} unread settings")),
        }
    });
}

#[test]
#[traced_test]
fn only_a_tenant_the_gateway_can_resolve_can_raise_the_band() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("scheduler.yaml");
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
        ("header_at_limit", &trusted, at_limit.as_str(), true),
        ("header_over_limit", &trusted, over_limit.as_str(), false),
    ];
    let mut expected = Vec::new();
    for (name, config, tenant, reachable) in rows {
        let settings = format!("tenant_policies:\n  \"{tenant}\": {{ max_class: interactive }}\n");
        std::fs::write(&file, settings).expect("the settings file");
        let path = Some(file.to_string_lossy().into_owned());
        let tenants = |band| format!(r#""{tenant}":{{}},"*":{{"max_priority":{band}}}"#);
        for (source, flag, file, spec, band) in [
            ("override", "default", path, String::new(), 0),
            ("spec", "interactive", None, tenants(0), 0),
            ("unread", "invalid", None, tenants(-100), -100),
        ] {
            let admission = format!("{name}_{source}");
            let policies = PolicyRegistry::of_config(&RouterConfig {
                priority_scheduler_default_max_class: flag.to_owned(),
                priority_scheduler_config: file,
                ..config.clone()
            });
            let lower = format!(r#""priority":{band},"#);
            engine_on(
                &policies,
                queued_under(&spec, &[&admission], &[&lower, ""], 1).1,
            );
            expected.push((admission, (!reachable).then(|| format!("above {band}"))));
        }
    }
    logs_assert(|lines: &[&str]| {
        let rows = expected
            .iter()
            .map(|(name, reason)| (name.as_str(), reason.as_deref()));
        check_warnings(lines, rows)
    });
}

#[test]
#[traced_test]
fn a_tenant_added_by_a_key_reload_keeps_its_priority_override() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("scheduler.yaml");
    let settings = "tenant_policies:\n  \"auth:acme\": { max_class: interactive }\n";
    std::fs::write(&file, settings).expect("the settings file");
    let config = RouterConfig {
        tenant_api_keys: tenant_keys(&["other"]),
        priority_scheduler_config: Some(file.to_string_lossy().into_owned()),
        grand_central: true,
        ..RouterConfig::default()
    };
    let auth = AuthConfig::with_tenant_keys(None, &config.tenant_api_keys);
    let policies = PolicyRegistry::of_config(&config);
    policies.callers().follow_serving_keys(auth.clone());
    engine_on(&policies, queued(&["before_reload"], &CUT, 1).1);

    auth.replace(AuthConfig::key_map(None, &tenant_keys(&["acme"])));
    let mut headers = asking("system");
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer fixture-acme"),
    );
    let tenant = auth.require_tenant(&headers).expect("the new tenant");
    let caller = RouteRequestMeta::new(tenant);
    let stated = policies
        .callers()
        .states(Stated::nothing(), Some(&headers), Some(&caller));
    assert_eq!(stated.priority, Class::Interactive.band());

    // The next spec is checked against the keys the reload put in force.
    let engine = policies.engine().expect("the engine of the start");
    let (document, spec) = queued(&["after_reload"], &CUT, 2);
    let put = policies.put_pushed(engine, &WorkerRegistry::new(), document, spec);
    assert!(put.is_ok(), "the engine's next number");
    let expected = [("before_reload", Some("above 0")), ("after_reload", None)];
    logs_assert(|lines| check_warnings(lines, expected));
}

/// A key no tenant resolves to, as `"*"`.
#[test]
#[traced_test]
fn a_tenant_key_no_caller_holds_does_not_raise_the_cap() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let file = dir.path().join("priority-scheduler.yaml");
    let tenants = "tenant_policies:\n  \"*\":\n    max_class: system\n";
    std::fs::write(&file, tenants).expect("the settings file");
    let policies = PolicyRegistry::of_config(&RouterConfig {
        grand_central: true,
        priority_scheduler_config: Some(file.to_string_lossy().into_owned()),
        ..RouterConfig::default()
    });
    engine_on(&policies, queued(&["held"], &CUT, 1).1);
    logs_assert(|lines: &[&str]| match out_of_reach(lines).count() {
        1 => Ok(()),
        said => Err(format!("{said} warnings under a key no caller holds")),
    });
}

/// A push can lower the wildcard cap while both queues keep their priorities.
#[test]
#[traced_test]
fn every_spec_with_a_queue_out_of_reach_is_warned_with_its_reason() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let gone = dir.path().join("gone.yaml").to_string_lossy().into_owned();
    let workers = WorkerRegistry::new();
    let mut rows = Vec::new();
    let lowered = r#""*":{"max_priority":-100}"#;
    for read in [true, false] {
        for (pushed, tenants, band) in [(true, lowered, -100), (false, "", 0)] {
            for (lower, cut) in [(band - 1, false), (band, true), (band + 1, true)] {
                let name = format!("r{}", rows.len());
                let policies = PolicyRegistry::of_config(&RouterConfig {
                    grand_central: true,
                    priority_scheduler_config: (!read).then(|| gone.clone()),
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
                let why = if read {
                    "--priority-scheduler-default-max-class"
                } else {
                    "were not read"
                };
                rows.push((name, cut, band, why));
            }
        }
    }
    logs_assert(|lines: &[&str]| {
        for (name, cut, band, why) in &rows {
            let named = format!("`{name}`");
            let said: Vec<_> = out_of_reach(lines)
                .filter(|line| line.contains(&named))
                .collect();
            let scope = "no new request reaches under this spec";
            let identities = "serving identities in force";
            let above = format!("above {band}");
            match (cut, &said[..]) {
                (false, []) => {}
                (true, [line]) if !line.contains(scope) => {
                    return Err(format!("{name} must say '{scope}': {line}"));
                }
                (true, [line]) if !line.contains(identities) => {
                    return Err(format!("{name} must say '{identities}': {line}"));
                }
                (true, [line]) if line.contains(&above) && line.contains(why) => {}
                _ => return Err(format!("{name} (cut: {cut}, {above}, {why}): {said:?}")),
            }
        }
        Ok(())
    });
}

/// Each tenant has its own class and cap. Only the wildcard caps a callerless request.
#[test]
#[traced_test]
fn a_queue_is_warned_of_only_over_the_highest_band_a_request_reaches() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let acme = "tenant_policies:\n  \"header:acme\":\n    max_class: interactive\n";
    let gold_interactive = "tenant_policies:\n  \"auth:gold\":\n    max_class: interactive\n";
    let gold_bulk = "tenant_policies:\n  \"auth:gold\":\n    max_class: bulk\n";
    let two_overrides = r#"tenant_policies:
  "auth:gold": { max_class: system }
  "auth:silver": { max_class: interactive }
"#;
    let both = &["gold", "silver"][..];
    let header_off = ("default", Some(acme), false, &[][..]);
    let header_on = ("default", Some(acme), true, &[][..]);
    let interactive = ("interactive", None, false, both);
    let bulk = ("bulk", None, false, both);
    let gold_raised = ("default", Some(gold_interactive), false, both);
    let gold_lowered = ("interactive", Some(gold_bulk), false, both);

    let all_at_0 = r#""*":{"max_priority":0}"#;
    let ip_at_100 = r#""ip:192.0.2.1":{"max_priority":100},"*":{"max_priority":0}"#;
    let ip_at_0 = r#""ip:192.0.2.1":{"max_priority":0},"*":{"max_priority":-100}"#;
    let gold_at_100 = r#""auth:gold":{"max_priority":100},"*":{"max_priority":0}"#;
    let silver_at_100 = r#""auth:silver":{"max_priority":100},"*":{"max_priority":0}"#;
    let silver_at_200 = r#""auth:silver":{"max_priority":200},"*":{"max_priority":0}"#;
    let gold_at_0 = r#""auth:gold":{"max_priority":0},"*":{"max_priority":-100}"#;
    let probe_cap = r#""auth:gold":{"max_priority":0},"*":{"max_priority":-50}"#;
    let silver_uncapped =
        r#""auth:gold":{"max_priority":100},"auth:silver":{},"*":{"max_priority":0}"#;
    let no_wildcard = r#""auth:gold":{"max_priority":0}"#;
    let only_gold_cut = r#""auth:gold":{"max_priority":0},"*":{"max_priority":100}"#;
    let gold_uncapped = r#""auth:gold":{},"*":{"max_priority":0}"#;
    let gold_at_50 = r#""auth:gold":{"max_priority":50},"*":{"max_priority":-100}"#;

    let above_0 = Some("above 0");
    // Name, gateway (flag, settings, header trusted, tenant IDs), spec tenants, lower queue, warning.
    let rows = [
        ("header_untrusted", header_off, "", 0, above_0),
        ("header_trusted", header_on, "", 0, None),
        ("header_and_ip", header_on, ip_at_100, 0, above_0),
        ("cut_by_every_other", interactive, all_at_0, 0, above_0),
        ("cut_but_gold", interactive, gold_at_100, 0, None),
        ("same_tenant", gold_raised, gold_at_100, 0, None),
        ("different_tenants", gold_raised, silver_at_100, 0, above_0),
        (
            "silver_reaches_higher",
            ("default", Some(two_overrides), false, both),
            silver_at_200,
            100,
            Some("above 100"),
        ),
        ("gold_capped", gold_raised, only_gold_cut, 0, above_0),
        ("no_wildcard", gold_raised, no_wildcard, 0, above_0),
        ("unlisted_tenant", interactive, no_wildcard, 0, None),
        ("header_uses_wildcard", header_on, only_gold_cut, 0, None),
        ("default_uses_wildcard", interactive, only_gold_cut, 0, None),
        ("lower_override", gold_lowered, gold_at_100, 0, above_0),
        (
            "only_tenant_lowered",
            ("interactive", Some(gold_bulk), false, &["gold"][..]),
            "",
            0,
            above_0,
        ),
        (
            "only_tenant_capped",
            ("interactive", None, false, &["gold"][..]),
            no_wildcard,
            0,
            above_0,
        ),
        ("silver_default", gold_lowered, silver_uncapped, 0, None),
        ("named_without_a_cap", interactive, gold_uncapped, 0, None),
        ("probe_capped", bulk, gold_at_0, -100, Some("above -100")),
        (
            "open_probe_capped",
            ("bulk", None, false, &[][..]),
            ip_at_0,
            -100,
            Some("above -100"),
        ),
        ("probe_highest", bulk, probe_cap, -50, Some("above -50")),
        (
            "cap_between_classes",
            ("bulk", Some(gold_interactive), false, both),
            gold_at_50,
            50,
            Some("above 50"),
        ),
        ("bulk_no_caller", bulk, "", -100, None),
        ("bulk_over_0", bulk, "", 0, above_0),
        (
            "system",
            ("system", None, false, both),
            "",
            200,
            Some("lower the priority of the queue that takes band 200"),
        ),
        (
            "flag_unread",
            ("nonsense", None, false, both),
            "",
            0,
            Some("the warning at start names"),
        ),
    ];
    for (name, (flag, settings, trusted, ids), tenants, lower, _) in rows {
        let file = settings.map(|settings| {
            let file = dir.path().join(format!("{name}.yaml"));
            std::fs::write(&file, settings).expect("the settings file");
            file.to_string_lossy().into_owned()
        });
        let mut config = RouterConfig {
            grand_central: true,
            tenant_api_keys: tenant_keys(ids),
            priority_scheduler_default_max_class: flag.to_owned(),
            priority_scheduler_config: file,
            ..RouterConfig::default()
        };
        config.tenant_resolution.trust_tenant_header = trusted;
        let policies = PolicyRegistry::of_config(&config);
        let lower = format!(r#""priority":{lower},"#);
        engine_on(
            &policies,
            queued_under(tenants, &[name], &[&lower, ""], 1).1,
        );
    }
    logs_assert(|lines: &[&str]| {
        check_warnings(lines, rows.map(|(name, .., reason)| (name, reason)))
    });
}
