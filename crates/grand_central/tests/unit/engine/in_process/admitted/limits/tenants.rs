use super::*;
use crate::engine::view::fingerprint;

const OTHER: &str = "other";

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

fn rows(engine: &InProcess) -> Vec<(String, usize, [u64; 5], usize)> {
    let mut rows = capped_of(engine);
    rows.sort();
    rows
}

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
