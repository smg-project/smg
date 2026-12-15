//! A binding's `match.tenant` and a tenant's band cap choose the admission whose limits
//! count a request. Two bindings that name one admission draw on one budget.

use super::*;
use crate::engine::view::fingerprint;

/// The model of the binding that only `batch` counts besides the cases' model.
const OTHER: &str = "other";

/// `research` counts the tenant `auth:research`, `top` the bands from 6 up, and
/// `batch` every other request, of the model `other` too. `high` names the
/// admission of the bands from 6 up. Each tenant has two requests a minute, and
/// `batch` three for all. Every limit only counts. `acme` is held to the band 0,
/// every other tenant to 100.
fn by_tenant(high: &str) -> &'static InProcess {
    let turns = json!({ "filter": ["healthy"], "pick": "round-robin" });
    let own = json!({ "rate_limits": [{ "shared": false, "requests_per_minute": 2 }] });
    let batch = json!({ "rate_limits": [
        { "shared": false, "requests_per_minute": 2 },
        { "shared": true, "requests_per_minute": 3 },
    ] });
    let bound = |admission: &str, matcher: Value| json!({ "match": matcher, "profile": "default", "admission": admission });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": { "default": turns },
        "admissions": { "research": own, "top": own, "batch": batch },
        "tenants": {
            "auth:research": {},
            "acme": { "max_priority": 0 },
            "*": { "max_priority": 100 },
        },
        "bindings": [
            bound("research", json!({ "model": "*", "tenant": "auth:research" })),
            bound(high, json!({ "model": "*", "priority": { "min": 6 } })),
            bound("batch", json!({ "model": OTHER })),
            bound("batch", json!({ "model": "*" })),
        ],
    });
    let document: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    hosted(&document)
}

/// Each admission's rows by name, then by the limit's place.
fn rows(engine: &InProcess) -> Vec<(String, usize, [u64; 5], usize)> {
    let mut rows = capped_of(engine);
    rows.sort();
    rows
}

/// Place one first decision of `model` for the tenant by name or by fingerprint.
fn placer(engine: &'static InProcess) -> impl Fn(&str, Option<&str>, u64, i32) {
    let members = PublishedList::new(pool(2));
    move |model, tenant, tenant_hash, priority| {
        let request = PlaceRequest {
            tenant,
            tenant_hash,
            priority,
            ..PlaceRequest::of(model, WorkerLists::Single(members.lent()))
        };
        drop(engine.place(&request).expect("a placement"));
    }
}

/// rate-limit-tenants.md, "One tenant's own budget": the first binding that matches
/// decides, so `research` alone counts its tenant, by name or by fingerprint. A request
/// of no tenant matches no tenant's binding, passes a limit by tenant uncounted, and
/// a shared limit still counts it.
#[test]
fn a_tenants_own_binding_counts_it_under_its_own_admission_alone() {
    let engine = by_tenant("top");
    let place = placer(engine);
    for _ in 0..2 {
        place(MODEL, Some("auth:research"), 0, 0);
    }
    place(MODEL, None, fingerprint(b"auth:research"), 0);
    place(MODEL, Some("a"), 0, 0);
    place(MODEL, None, 0, 0);
    let row = |name: &str, place, results, counters| (name.to_owned(), place, results, counters);
    assert_eq!(
        rows(engine),
        [
            row("batch", 0, [1, 0, 0, 1, 0], 1),
            row("batch", 1, [2, 0, 0, 0, 0], 1),
            row("research", 0, [2, 0, 1, 0, 0], 1),
            row("top", 0, [0; 5], 0),
        ],
        "research counts its tenant's three, one over; batch counts `a` and the request of no tenant"
    );
}

/// tenant_cut.rs: a band is cut to its tenant's cap before a binding reads it, so the
/// limits of the binding it falls to count it, by name or by fingerprint.
#[test]
fn a_band_cut_by_its_tenant_is_counted_under_the_binding_it_falls_to() {
    let engine = by_tenant("top");
    let place = placer(engine);
    place(MODEL, Some("acme"), 0, 9);
    place(MODEL, None, fingerprint(b"acme"), 9);
    place(MODEL, Some("free"), 0, 9);
    let row = |name: &str, place, results, counters| (name.to_owned(), place, results, counters);
    assert_eq!(
        rows(engine),
        [
            row("batch", 0, [2, 0, 0, 0, 0], 1),
            row("batch", 1, [2, 0, 0, 0, 0], 1),
            row("research", 0, [0; 5], 0),
            row("top", 0, [1, 0, 0, 0, 0], 1),
        ],
        "acme asks the band 9 and is cut to 0: batch counts it twice, top only `free`"
    );
}

/// rate-limit-tenants.md, "A rate limit and a load limit": a rate limit counts over every
/// model and band that its admission's bindings match, so a tenant has one budget there.
/// No binding names `top`, so it is off and has no row.
#[test]
fn bindings_that_name_one_admission_draw_on_one_budget_of_a_tenant() {
    let engine = by_tenant("batch");
    let place = placer(engine);
    place(MODEL, Some("a"), 0, 9);
    place(OTHER, Some("a"), 0, 0);
    place(MODEL, Some("a"), 0, 0);
    let row = |name: &str, place, results, counters| (name.to_owned(), place, results, counters);
    assert_eq!(
        rows(engine),
        [
            row("batch", 0, [2, 0, 1, 0, 0], 1),
            row("batch", 1, [3, 0, 0, 0, 0], 1),
            row("research", 0, [0; 5], 0),
        ],
        "three bindings, one counter of `a`: its third request finds no room"
    );
}
