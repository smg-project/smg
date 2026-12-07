//! The cases of the table of a document's `tenants`: whose band a request
//! reads by its tenant, and what the band it states is cut to.

use super::super::*;
use crate::{
    document::spec::PolicySpec, engine::view::fingerprint, stages::registry::StageRegistry,
};

/// The section that the JSON object `written` states.
fn section(written: &str) -> BTreeMap<String, TenantSpec> {
    serde_json::from_str(written).expect("a well-formed section")
}

/// The table of that section.
fn bands(written: &str) -> Arc<TenantBands> {
    TenantBands::of(&section(written)).expect("a section with an entry")
}

/// The engine of a document of one profile and one binding, with the
/// members `more` behind them, under a host that states each request's
/// tenant and its priority band.
fn engine(more: &str) -> Engine {
    let written = format!(
        r#"{{"apiVersion":"smg.policy/v1",
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[{{"match":{{"model":"*"}},"profile":"turns"}}]{more}}}"#
    );
    let document: PolicySpec = serde_json::from_str(&written).expect("a well-formed document");
    let catalog = StageRegistry::builtin()
        .stating_tenants()
        .stating_priorities();
    let engine = document.validate_in(&catalog, &[]);
    engine.expect("the document validates")
}

/// An engine answers for its document's `tenants` itself. One whose
/// document writes the section says that it cuts bands, and cuts a
/// request's band by it. One whose document writes none says so, and
/// hands each band back as it was stated.
#[test]
fn an_engine_cuts_by_its_documents_tenants_and_cuts_nothing_without_them() {
    let bound = engine(r#","tenants":{"acme":{"max_priority":-1}}"#);
    assert!(bound.cuts_bands());
    assert_eq!(bound.cut_band(Identity::plain("acme"), 3), -1);
    assert_eq!(bound.cut_band(Identity::plain("other"), 3), 3);
    let free = engine("");
    assert!(!free.cuts_bands());
    assert_eq!(free.cut_band(Identity::plain("acme"), 3), 3);
}

/// A request's band is cut to the highest band of the tenant that the
/// section names, and never raised to it. An entry that states no band
/// bounds nothing. Every other request reads the band of `"*"`: one of
/// another tenant, and one of no tenant.
#[test]
fn a_band_is_cut_to_its_tenants_highest_and_every_other_to_the_stars() {
    let bands = bands(r#"{"acme":{"max_priority":-1},"free":{},"*":{"max_priority":5}}"#);
    let of = Identity::plain;
    assert_eq!(bands.cut(of("acme"), 3), -1);
    assert_eq!(bands.cut(of("acme"), -1), -1, "at its highest");
    assert_eq!(bands.cut(of("acme"), -7), -7, "a lower band stands");
    let widest = i32::MAX;
    assert_eq!(bands.cut(of("free"), widest), widest, "not the star's");
    assert_eq!(bands.cut(of("other"), 9), 5);
    assert_eq!(bands.cut(of("other"), 5), 5);
    assert_eq!(bands.cut(Identity::NONE, 9), 5, "no tenant lifts no bound");
    // The key names no tenant: a request of a tenant `*` is one that no
    // id names.
    assert_eq!(bands.cut(of("*"), 9), 5);
}

/// A section with no key `"*"` bounds the tenants it names alone. One
/// that writes the key alone bounds every request. A section with no
/// entry holds no table.
#[test]
fn a_section_without_the_star_bounds_the_tenants_it_names_alone() {
    let named = bands(r#"{"acme":{"max_priority":0}}"#);
    assert_eq!(named.cut(Identity::plain("acme"), 4), 0);
    assert_eq!(named.cut(Identity::plain("other"), 4), 4);
    assert_eq!(named.cut(Identity::NONE, 4), 4);
    let star = bands(r#"{"*":{"max_priority":0}}"#);
    assert_eq!(star.cut(Identity::plain("acme"), 4), 0);
    assert_eq!(star.cut(Identity::NONE, 4), 0);
    assert!(TenantBands::of(&BTreeMap::new()).is_none());
}

/// A request that states its tenant's fingerprint alone reads that
/// tenant's band. Among the most ids a section lists, each is found.
#[test]
fn a_tenant_is_found_by_its_fingerprint_alone_among_the_most_ids() {
    let listed = |at: i32| {
        let entry = TenantSpec {
            max_priority: Some(at),
        };
        (format!("tenant-{at}"), entry)
    };
    let tenants: BTreeMap<String, TenantSpec> = (0..1_024).map(listed).collect();
    let bands = TenantBands::of(&tenants).expect("a section with entries");
    for at in [0, 1, 511, 1_023] {
        let id = format!("tenant-{at}");
        assert_eq!(bands.cut(Identity::plain(&id), i32::MAX), at, "{id}");
        let hashed = Identity::hashed(fingerprint(id.as_bytes()));
        assert_eq!(bands.cut(hashed, i32::MAX), at, "{id} by its fingerprint");
    }
    assert_eq!(bands.cut(Identity::plain("tenant-1024"), 7), 7);
}

/// Two ids of one fingerprint are told apart by their text, byte for
/// byte. A request that states the fingerprint alone reads the first of
/// the two. One that states another text of that fingerprint is of no
/// tenant that the section names.
#[test]
fn two_ids_of_one_fingerprint_are_told_apart_by_their_text() {
    // No two ids of one fingerprint are at hand: the rows' are forged.
    let row = |hash, id: &str, highest| {
        let mut tenant = Tenant::of(id);
        tenant.hash = hash;
        (tenant, Some(highest))
    };
    let named = [row(7, "first", 1), row(7, "second", 2), row(9, "third", 3)];
    let bands = TenantBands {
        named: Box::new(named),
        others: Some(8),
    };
    let stated = |hash, plain| Identity { hash, plain };
    assert_eq!(bands.cut(stated(7, Some("first")), 9), 1);
    assert_eq!(bands.cut(stated(7, Some("second")), 9), 2);
    assert_eq!(bands.cut(stated(7, None), 9), 1, "the first of the two");
    assert_eq!(bands.cut(stated(7, Some("other")), 9), 8, "another text");
    assert_eq!(bands.cut(stated(9, Some("third")), 9), 3);
    assert_eq!(bands.cut(stated(8, None), 9), 8, "between two fingerprints");
}
