//! The cases of the amounts that a rate limit states for a named tenant:
//! the id an entry is written under, its amounts at their bounds, the
//! words a limit no longer takes, and the hosts that run such a limit.

use serde_json::json;

use super::*;
use crate::document::spec::TenantSpec;

/// `document` with the tenants `gold` and `free` listed, neither under a
/// highest band.
fn listing_tenants(mut document: PolicySpec) -> PolicySpec {
    for id in ["gold", "free"] {
        document
            .tenants
            .insert(id.to_owned(), TenantSpec::default());
    }
    document
}

/// A document that lists the tenants `gold` and `free`, and whose admission
/// `held` states the one rate limit `limit`. No binding names the
/// admission, so every build checks the limit's shape.
fn limited(limit: Value) -> PolicySpec {
    listing_tenants(listing(json!({ "rate_limits": [limit] })))
}

/// What a build lacks at `path`, as the validator says it.
fn lacks(path: &str, what: &'static str) -> SpecError {
    SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    }
}

/// A limit states amounts of its own for a tenant that the document lists:
/// one at least, each from 1. The document writes an entry back as it was
/// written, and a limit that names no tenant writes no `tenants`.
#[test]
fn a_limit_states_amounts_of_its_own_for_a_listed_tenant() {
    let written = json!({
        "requests_per_minute": 60,
        "tenants": {
            "free": { "tokens_per_minute": 1 },
            "gold": { "requests_per_minute": 600, "output_tokens_per_minute": 9000 }
        }
    });
    let document = limited(written.clone());
    assert!(document.validate().is_ok());
    let held = &document.admissions["held"].rate_limits[0];
    let gold = held.tenants["gold"];
    assert_eq!(gold.requests_per_minute, Some(600));
    assert_eq!(gold.tokens_per_minute, None, "left to the limit");
    assert_eq!(serde_json::to_value(held).expect("JSON"), written);

    let plain = json!({ "requests_per_minute": 60 });
    let unnamed = limited(plain.clone());
    let held = &unnamed.admissions["held"].rate_limits[0];
    assert_eq!(serde_json::to_value(held).expect("JSON"), plain);
}

/// An entry is refused at its own path: under the id `*`, under an id that
/// the document's `tenants` does not list, with no amount, and with an
/// amount of zero. The largest amount is taken. An id written twice is
/// refused where the document is read.
#[test]
fn an_entry_is_held_to_a_listed_id_and_to_an_amount_from_one() {
    let entry = |id: &str, own: Value| {
        limited(json!({ "requests_per_minute": 60, "tenants": { id: own } }))
    };
    let one = json!({ "requests_per_minute": 1 });
    let path = "admissions.held.rate_limits[0].tenants";
    for id in ["*", "silver", ""] {
        let refused = entry(id, one.clone());
        assert_eq!(refused_field(&refused), bad(path, id), "{id:?}");
        let said = refusal(&refused).to_string();
        let held_to = "the id of a tenant that the document's `tenants` lists, and not `*`";
        assert!(said.contains(held_to), "{said}");
    }
    let told = bad("admissions.held.rate_limits[0].tenants.gold", "no amount");
    assert_eq!(refused_field(&entry("gold", json!({}))), told);
    for amount in [
        "requests_per_minute",
        "tokens_per_minute",
        "output_tokens_per_minute",
    ] {
        let zero = entry("gold", json!({ amount: 0 }));
        let path = format!("admissions.held.rate_limits[0].tenants.gold.{amount}");
        assert_eq!(refused_field(&zero), bad(&path, "0"), "{amount}");
        let most = entry("gold", json!({ amount: u32::MAX }));
        assert!(most.validate().is_ok(), "{amount}");
    }
    let twice = r#"{"rate_limits":[{"requests_per_minute":60,"tenants":{
        "gold":{"requests_per_minute":1},"gold":{"requests_per_minute":2}}}]}"#;
    assert!(serde_json::from_str::<Admission>(twice).is_err());
}

/// A limit takes no `by` and no `mode`, and no amount of the tokens that a
/// worker holds or lacks. Each is an unknown key where the document is
/// read, in a limit and in a tenant's entry.
#[test]
fn a_limit_takes_none_of_the_words_that_left_it() {
    let gone = [
        ("by", json!("tenant")),
        ("by", json!("admission")),
        ("mode", json!("enforce")),
        ("mode", json!("count-only")),
        ("cached_tokens_per_minute", json!(600)),
        ("uncached_tokens_per_minute", json!(600)),
    ];
    for (word, value) in gone {
        let mut limit = json!({ "requests_per_minute": 60 });
        limit[word] = value.clone();
        let read = serde_json::from_value::<Admission>(json!({ "rate_limits": [limit] }));
        let said = read.expect_err("an unknown key").to_string();
        let unknown = format!("unknown field `{word}`");
        assert!(said.contains(&unknown), "{word}: {said}");
        let entry = json!({ "requests_per_minute": 60, "tenants": { "gold": { word: value } } });
        let read = serde_json::from_value::<Admission>(json!({ "rate_limits": [entry] }));
        let said = read.expect_err("an unknown key").to_string();
        assert!(said.contains(&unknown), "{word} in an entry: {said}");
    }
}

/// A named tenant's amount is held to the admission's `share` as the
/// limit's own is: one that the share brings under 1 is refused at the
/// entry's own path.
#[test]
fn an_entrys_amount_that_the_share_brings_under_one_is_refused_at_its_path() {
    let on = |share: f64| {
        let limit = json!({
            "requests_per_minute": 600,
            "tenants": { "gold": { "tokens_per_minute": 9 } }
        });
        listing_tenants(holding(json!({ "share": share, "rate_limits": [limit] })))
    };
    let host = StageRegistry::builtin().stating_tenants();
    #[cfg(feature = "in-process")]
    assert!(on(1.0).validate_in(&host, &[]).is_ok());
    // A tenth of the tenant's nine tokens is under one.
    let refused = on(0.1).validate_in(&host, &[]);
    let path = "admissions.held.rate_limits[0].tenants.gold.tokens_per_minute";
    assert_eq!(
        refused.expect_err("a budget under one token"),
        lacks(path, AMOUNT_UNDER_ONE)
    );
}

/// A host that states no request's tenant is refused the amounts that a
/// limit states for a tenant, at the first limit that names one. It runs
/// the same limits with no entry, and a host that states tenants runs
/// both. Neither needs bands for tenants that state no highest band.
#[cfg(feature = "in-process")]
#[test]
fn a_host_that_states_no_tenant_is_refused_a_tenants_own_amounts() {
    let on = |limits: Value| listing_tenants(holding(json!({ "rate_limits": limits })));
    let plain = json!({ "requests_per_minute": 600 });
    let named = json!({
        "tokens_per_minute": 9000,
        "tenants": { "gold": { "tokens_per_minute": 90000 } }
    });
    let stock = StageRegistry::builtin();
    let stating = StageRegistry::builtin().stating_tenants();
    let entries = on(json!([plain.clone(), named.clone()]));
    let refused = entries.validate_in(&stock, &[]);
    let path = "admissions.held.rate_limits[1].tenants";
    assert_eq!(
        refused.expect_err("the host states no tenant"),
        lacks(path, TENANTS_WITH_NO_TENANT)
    );
    assert!(entries.validate_in(&stating, &[]).is_ok());
    let none = on(json!([plain]));
    for host in [&stock, &stating] {
        assert!(none.validate_in(host, &[]).is_ok());
    }
    // An admission that is off states its entries under any host.
    assert!(limited(named).validate().is_ok());
}
