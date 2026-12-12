//! The cases of a policy spec that matches by a request's caller, as this
//! gateway's start checks it: the tenant keys and the priority ranges it
//! takes, and each one it refuses, by field, value and reason.

use smg_grand_central::document::{CanarySpec, ProfileNames};

use super::*;

/// A spec whose first binding matches by `matcher`, the fields of a JSON
/// object, ahead of a binding that takes every request.
fn matching(matcher: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
            "bindings":[{{"match":{{"model":"*",{matcher}}},"profile":"p"}},
                        {{"match":{{"model":"*"}},"profile":"p"}}]}}"#
    );
    let mut spec: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    if let Some(tenant) = &spec.bindings[0].matcher.tenant {
        spec.tenants.entry(tenant.clone()).or_default();
    }
    spec
}

/// A gateway's settings with its priority scheduler on or off, and its
/// tenant header trusted or not.
fn gateway(scheduler: bool, trusts_header: bool) -> RouterConfig {
    let mut config = RouterConfig {
        priority_scheduler_enabled: scheduler,
        ..RouterConfig::default()
    };
    config.tenant_resolution.trust_tenant_header = trusts_header;
    config
}

/// What the start answers `spec` under `config`, over the gateway's own
/// catalog ([`RouterConfig::stage_table`]).
fn hosted(config: &RouterConfig, spec: &PolicySpec) -> Result<(), SpecError> {
    let stages = config.stage_table(None);
    config.hosted_policy(spec, &stages).map(|_| ())
}

/// The refusal of the first binding's `field` at `value` for `reason`.
fn refused(field: &str, value: &str, reason: &'static str) -> Result<(), SpecError> {
    Err(SpecError::BadField {
        path: format!("bindings[0].match.{field}"),
        value: value.to_owned(),
        reason,
    })
}

/// A gateway takes a `match.tenant` that is a key its own check resolves a
/// request to: an authenticated caller's, an address's and the anonymous
/// one, with its scheduler on or off, and a tenant header's while that
/// header is trusted.
#[test]
fn a_spec_matches_by_a_tenant_key_this_gateway_resolves() {
    for scheduler in [false, true] {
        let config = gateway(scheduler, false);
        for key in ["auth:acme", "ip:10.0.0.1", "anonymous"] {
            let spec = matching(&format!(r#""tenant":"{key}""#));
            assert_eq!(hosted(&config, &spec), Ok(()), "{key}");
        }
    }
    let spec = matching(r#""tenant":"header:acme""#);
    assert_eq!(hosted(&gateway(false, true), &spec), Ok(()));
}

/// A `match.tenant` no request resolves to is refused at the start, by
/// the field's path, its value and the reason: a text that is no tenant
/// key, and a `header:` key while the tenant header is not trusted. The
/// refusal reads as one sentence.
#[test]
fn a_tenant_no_request_resolves_to_is_refused_by_its_path() {
    for key in ["acme", "auth:", "ip:not-an-address", "tenant:acme"] {
        let spec = matching(&format!(r#""tenant":"{key}""#));
        let answer = hosted(&gateway(true, true), &spec);
        assert_eq!(answer, refused("tenant", key, NO_TENANT_KEY), "{key}");
    }
    let spec = matching(r#""tenant":"header:acme""#);
    let answer = hosted(&gateway(true, false), &spec);
    assert_eq!(
        answer,
        refused("tenant", "header:acme", HEADER_KEY_UNTRUSTED)
    );
    let said = answer.expect_err("a refusal").to_string();
    let begins = "bindings[0].match.tenant = header:acme is not a key any request resolves to";
    assert!(said.starts_with(begins), "{said}");
}

/// A `match.priority` is taken where the range holds a class's band, by
/// the numbers the plugin contract names: bulk is -100, default 0,
/// interactive 100 and system 200. A range that holds none of the four is
/// refused, by the field's path, its value and the reason: one under the
/// lowest band, one over the highest and one between two. Each answer is
/// the same with the priority scheduler on and off: the gateway states a
/// request's band either way.
#[test]
fn a_priority_match_is_taken_over_a_class_band_with_the_scheduler_on_or_off() {
    for scheduler in [true, false] {
        let config = gateway(scheduler, false);
        for range in [
            r#"{"min":1}"#,
            r#"{"max":-1}"#,
            r#"{"min":200,"max":900}"#,
            r#"{"min":-700,"max":-100}"#,
            r#"{"min":100,"max":100}"#,
        ] {
            let spec = matching(&format!(r#""priority":{range}"#));
            assert_eq!(hosted(&config, &spec), Ok(()), "{range}, {scheduler}");
        }
        for range in [
            r#"{"min":201}"#,
            r#"{"max":-101}"#,
            r#"{"min":1,"max":99}"#,
            r#"{"min":-99,"max":-1}"#,
        ] {
            let spec = matching(&format!(r#""priority":{range}"#));
            let answer = hosted(&config, &spec);
            let refusal = refused("priority", range, NO_BAND_IN_RANGE);
            assert_eq!(answer, refusal, "{range}, {scheduler}");
        }
    }
}

/// A spec whose one binding names a canary by `tenants`, the ids of a JSON
/// list.
fn canary_of(tenants: &str) -> PolicySpec {
    let text = format!(
        r#"{{"apiVersion":"smg.policy/v1","generation":1,
            "profiles":{{"live":{{"filter":["healthy"],"pick":"round-robin"}},
                         "next":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"live",
                          "canary":{{"profile":"next","tenants":{tenants}}}}}]}}"#
    );
    let mut spec: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
    let canary = spec.bindings[0].canary.as_ref().expect("a canary");
    for tenant in &canary.tenants {
        spec.tenants.entry(tenant.clone()).or_default();
    }
    spec
}

/// A canary by `tenants` is checked as a `match.tenant` is. Over this
/// gateway's catalog the start takes one whose ids are tenant keys, and
/// the gateway states a request's tenant under it: the engine says the
/// spec reads the tenant, and a route's reader hands the key's
/// fingerprint. An id no request resolves to is refused by the canary's
/// own path, by the two rules of a `match.tenant`. Over the stock table,
/// which says no tenant is stated, the crate's check refuses the field.
#[test]
fn a_canary_by_tenants_is_held_to_the_keys_this_gateway_resolves() {
    use crate::{
        routers::common::{place_request::Callers, placement::Stated},
        tenant::{RouteRequestMeta, TenantKey},
    };

    let config = gateway(false, false);
    let stages = config.stage_table(None);
    let by_keys = canary_of(r#"["auth:acme","anonymous"]"#);
    let taken = config.hosted_policy(&by_keys, &stages);
    let taken = taken.expect("a canary by tenant keys");
    assert_eq!(taken.engine().asks_of_callers(), (true, false));
    let callers = Callers::default();
    callers.read_spec(&taken);
    let acme = RouteRequestMeta::new(TenantKey::new("auth:acme"));
    let stated = callers.states(Stated::nothing(), None, Some(&acme));
    let fingerprint = smg_grand_central::engine::fingerprint(b"auth:acme");
    assert_eq!(stated.tenant, fingerprint);

    for (ids, id, reason) in [
        (r#"["auth:acme","acme"]"#, "acme", NO_TENANT_KEY),
        (r#"["header:acme"]"#, "header:acme", HEADER_KEY_UNTRUSTED),
    ] {
        let refusal = Err(SpecError::BadField {
            path: "bindings[0].canary.tenants".to_owned(),
            value: id.to_owned(),
            reason,
        });
        assert_eq!(hosted(&config, &canary_of(ids)), refusal, "{ids}");
    }
    let by_header = canary_of(r#"["header:acme"]"#);
    assert_eq!(hosted(&gateway(false, true), &by_header), Ok(()));

    let stock = config.hosted_policy(&by_keys, &StageRegistry::builtin());
    let (stock, path) = (stock.err(), "bindings[0].canary.tenants");
    assert!(
        matches!(&stock, Some(SpecError::NotInBuild { path: at, .. }) if at == path),
        "{stock:?}"
    );
}

/// `spec`, whose one binding places a pair, with a canary on its decode
/// side that takes the pairs `by` names: the fields of a JSON object.
fn decode_canary(mut spec: PolicySpec, by: &str) -> PolicySpec {
    spec.generation = 1;
    let mut next = spec.profiles["decode"].clone();
    next.pick = "random".into();
    spec.profiles.insert("next".to_owned(), next);
    let canary = format!(r#"{{"profile":{{"decode":"next"}},{by}}}"#);
    let canary: CanarySpec = serde_json::from_str(&canary).expect("a canary");
    for tenant in &canary.tenants {
        spec.tenants.entry(tenant.clone()).or_default();
    }
    spec.bindings[0].canary = Some(canary);
    spec
}

/// A spec whose one binding places a pair under `pd-pair`, with a canary
/// on its decode side ([`decode_canary`]).
fn pair_canary(by: &str) -> PolicySpec {
    let spec = PolicySpec::pair_presets("round_robin", "round_robin");
    decode_canary(spec.expect("presets"), by)
}

/// A spec whose one binding places an encode request under `epd`, with a
/// canary on its pair's decode side ([`decode_canary`]). Its view lists
/// the header `x-canary`.
fn epd_canary(by: &str) -> PolicySpec {
    let spec = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let mut spec = decode_canary(spec.expect("presets"), by);
    spec.view.headers.push("x-canary".to_owned());
    spec
}

/// A pair's canary by `tenants` is checked as a single binding's is: this
/// gateway's pair routes state their request's caller too. The start takes
/// one whose ids are tenant keys, as it takes a pair's canary by a share,
/// and the engine says the spec reads the tenant. An id no request
/// resolves to is refused by the canary's own path, by the two rules of a
/// `match.tenant`.
#[test]
fn a_pairs_canary_by_tenants_is_held_to_the_keys_this_gateway_resolves() {
    let config = gateway(false, false);
    assert_eq!(hosted(&config, &pair_canary(r#""percent":10"#)), Ok(()));

    let stages = config.stage_table(None);
    let by_keys = pair_canary(r#""tenants":["auth:acme","anonymous"]"#);
    let taken = config.hosted_policy(&by_keys, &stages);
    let taken = taken.expect("a pair's canary by tenant keys");
    assert_eq!(taken.engine().asks_of_callers(), (true, false));

    for (ids, id, reason) in [
        (r#"["auth:acme","acme"]"#, "acme", NO_TENANT_KEY),
        (r#"["header:acme"]"#, "header:acme", HEADER_KEY_UNTRUSTED),
    ] {
        let refusal = Err(SpecError::BadField {
            path: "bindings[0].canary.tenants".to_owned(),
            value: id.to_owned(),
            reason,
        });
        let by_ids = pair_canary(&format!(r#""tenants":{ids}"#));
        assert_eq!(hosted(&config, &by_ids), refusal, "{ids}");
    }
}

/// An `epd` binding's canary by a share and one by a header are taken at
/// the start: this gateway's catalog says the word, and neither reads a
/// caller. One by `tenants` is checked as a pair's is: this gateway's
/// encode route states its request's caller too. The start takes one whose
/// ids are tenant keys, and the engine says the spec reads the tenant. An
/// id no request resolves to is refused by the canary's own path, by the
/// two rules of a `match.tenant`.
#[test]
fn an_epd_canary_is_taken_by_a_share_a_header_or_tenant_keys() {
    let config = gateway(false, false);
    for by in [r#""percent":10"#, r#""header":{"name":"x-canary"}"#] {
        assert_eq!(hosted(&config, &epd_canary(by)), Ok(()), "{by}");
    }

    let stages = config.stage_table(None);
    let by_keys = epd_canary(r#""tenants":["auth:acme","anonymous"]"#);
    let taken = config.hosted_policy(&by_keys, &stages);
    let taken = taken.expect("an epd binding's canary by tenant keys");
    assert_eq!(taken.engine().asks_of_callers(), (true, false));

    for (ids, id, reason) in [
        (r#"["auth:acme","acme"]"#, "acme", NO_TENANT_KEY),
        (r#"["header:acme"]"#, "header:acme", HEADER_KEY_UNTRUSTED),
    ] {
        let refusal = Err(SpecError::BadField {
            path: "bindings[0].canary.tenants".to_owned(),
            value: id.to_owned(),
            reason,
        });
        let by_ids = epd_canary(&format!(r#""tenants":{ids}"#));
        assert_eq!(hosted(&config, &by_ids), refusal, "{ids}");
    }

    // A fault of the document's own check is answered under such a canary
    // as under every other.
    let mut stray = by_keys;
    let canary = stray.bindings[0].canary.as_mut().expect("the canary");
    let ProfileNames::Sides(sides) = &mut canary.profile else {
        panic!("a pair's canary names its profiles by side");
    };
    sides.insert("decode".to_owned(), "nope".to_owned());
    let answer = hosted(&config, &stray);
    assert!(
        matches!(answer, Err(SpecError::UnknownProfileAt { .. })),
        "{answer:?}"
    );
}

/// A spec that matches by no caller is checked as it was: over the stock
/// table and over this gateway's catalog alike, with the scheduler on or
/// off. The catalog says the gateway states a tenant and a band either
/// way: over it the crate's own check takes a tenant match and a priority
/// match.
#[test]
fn the_catalog_says_what_this_gateway_states_of_a_caller() {
    let by_size = matching(r#""prompt_tokens":{"min":8}"#);
    let by_band = matching(r#""priority":{"min":1}"#);
    let by_tenant = matching(r#""tenant":"auth:acme""#);
    let checked = |spec: &PolicySpec, stages: &StageRegistry| {
        AppliedSpec::validate_in(spec, stages, &[]).is_ok()
    };
    for scheduler in [false, true] {
        let config = gateway(scheduler, false);
        assert_eq!(hosted(&config, &by_size), Ok(()));
        let stock = StageRegistry::builtin();
        assert!(config.hosted_policy(&by_size, &stock).is_ok());
        assert!(!checked(&by_tenant, &stock) && !checked(&by_band, &stock));

        let catalog = config.stage_table(None);
        assert!(checked(&by_tenant, &catalog));
        assert!(checked(&by_band, &catalog), "{scheduler}");
    }
}

/// A `match.priority` whose `min` is above its `max` holds no band either.
/// The gateway's answer leaves it to the document's own check, which names
/// the bound that is wrong.
#[test]
fn an_inverted_priority_range_is_refused_by_the_documents_own_check() {
    for (range, min) in [
        (r#"{"min":200,"max":100}"#, "200"),
        (r#"{"min":2,"max":1}"#, "2"),
    ] {
        let spec = matching(&format!(r#""priority":{range}"#));
        let refusal = Err(SpecError::BadField {
            path: "bindings[0].match.priority.min".to_owned(),
            value: min.to_owned(),
            reason: "at or below max",
        });
        assert_eq!(hosted(&gateway(true, false), &spec), refusal, "{range}");
    }
}

/// A judge the host's own table brings stays, ahead of what the gateway's
/// table says: a spec the host refuses is refused in the host's words, and
/// one it takes still meets the gateway's check of a caller.
#[test]
fn a_hosts_own_judge_is_asked_ahead_of_the_gateways() {
    let hosts = |spec: &PolicySpec| match spec.generation {
        7 => Err(SpecError::BadField {
            path: "generation".to_owned(),
            value: "7".to_owned(),
            reason: "a number this host runs",
        }),
        _ => Ok(()),
    };
    let config = gateway(true, false);
    let stages = config.stage_table(Some(StageRegistry::builtin().judged_by(hosts)));
    let hosted = |spec: &PolicySpec| config.hosted_policy(spec, &stages).map(|_| ());

    let mut spec = matching(r#""tenant":"auth:acme""#);
    assert_eq!(hosted(&spec), Ok(()));
    spec.generation = 7;
    let said = hosted(&spec).expect_err("the host's refusal").to_string();
    assert_eq!(said, "generation = 7 is not a number this host runs");

    let unresolved = matching(r#""tenant":"acme""#);
    assert_eq!(
        hosted(&unresolved),
        refused("tenant", "acme", NO_TENANT_KEY)
    );
}

/// A gateway's spec can hold a pair's plan beside a binding that matches
/// by a tenant, and a pair's own binding can match by one: a pair's
/// request states its caller as a single request does. The gateway's check
/// of a caller reads a pair's binding too: a tenant no request resolves to
/// is refused there, by the field's path.
#[test]
fn a_pairs_plan_stands_beside_a_single_binding_that_matches_by_a_tenant() {
    let spec = |pairs: &str| -> PolicySpec {
        let text = format!(
            r#"{{"apiVersion":"smg.policy/v1","generation":1,
                "profiles":{{"p":{{"filter":["healthy"],"pick":"round-robin"}}}},
                "bindings":[{{"match":{{"model":"chat-*","tenant":"auth:acme"}},"profile":"p"}},
                            {{"match":{{"model":"chat-*"}},"profile":"p"}},
                            {{"match":{{"model":"pair-*"{pairs}}},"plan":"pd-pair",
                              "profile":{{"prefill":"p","decode":"p"}}}}]}}"#
        );
        let mut spec: PolicySpec = serde_json::from_str(&text).expect("a policy spec");
        for binding in &spec.bindings {
            if let Some(tenant) = &binding.matcher.tenant {
                spec.tenants.entry(tenant.clone()).or_default();
            }
        }
        spec
    };
    let config = gateway(false, false);
    assert_eq!(hosted(&config, &spec("")), Ok(()));
    assert_eq!(hosted(&config, &spec(r#","tenant":"auth:acme""#)), Ok(()));

    let refusal = SpecError::BadField {
        path: "bindings[2].match.tenant".to_owned(),
        value: "acme".to_owned(),
        reason: NO_TENANT_KEY,
    };
    let unresolved = hosted(&config, &spec(r#","tenant":"acme""#));
    assert_eq!(unresolved, Err(refusal));
}
