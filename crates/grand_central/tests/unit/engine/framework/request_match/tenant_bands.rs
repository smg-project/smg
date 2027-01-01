use super::super::*;
use crate::{
    document::spec::PolicySpec,
    engine::{
        framework::limits::TENANTS, view::fingerprint, Candidate, HeaderRead, Picker, RequestFacts,
        Targets, TieBand,
    },
    stages::{registry::StageRegistry, Lifecycle},
};

fn section(written: &str) -> BTreeMap<String, TenantSpec> {
    serde_json::from_str(written).expect("a well-formed section")
}

fn bands(written: &str) -> TenantBands {
    TenantBands::of(&section(written), &PrioritySpec::default())
}

fn example() -> TenantBands {
    let priority = r#"{"header":"x-importance","values":{"high":100,"normal":0,"low":-100}}"#;
    let priority: PrioritySpec = serde_json::from_str(priority).expect("a well-formed table");
    let tenants =
        r#"{"team-a":{"max_priority":100},"team-b":{"priority":50},"*":{"max_priority":50}}"#;
    TenantBands::of(&section(tenants), &priority)
}

fn engine(matched: &str, more: &str) -> Engine {
    let written = format!(
        r#"{{"apiVersion":"smg.policy/v1",
            "profiles":{{"turns":{{"filter":["healthy"],"pick":"random"}}}},
            "bindings":[{{"match":{{"model":"*"{matched}}},"profile":"turns"}}]{more}}}"#
    );
    let document: PolicySpec = serde_json::from_str(&written).expect("a well-formed document");
    let catalog = StageRegistry::builtin().stating_tenants();
    let engine = document.validate_in(&catalog, &[]);
    engine.expect("the document validates")
}

#[test]
fn an_engine_holds_the_table_under_a_document_that_states_a_priority_or_reads_one() {
    let admitted = r#"{"apiVersion":"smg.policy/v1",
        "profiles":{"turns":{"filter":["healthy"],"pick":"random"}},
        "admissions":{"batch":{
            "load_limits":{"single":[{"limit":2,"metrics":[{"name":"sent.requests"}]}]},
            "scheduler":{"retry_after_s":{"min":1,"max":2},
                "queues":[{"priority":-1,"size":8,"timeout_ms":1000}]}}},
        "bindings":[{"match":{"model":"*"},"profile":"turns","admission":"batch"}]}"#;
    let admitted: PolicySpec = serde_json::from_str(admitted).expect("a well-formed document");
    let admitted = admitted.validate_in(&StageRegistry::builtin().holding_requests(), &[]);
    let admitted = admitted.expect("the document validates");
    assert!(admitted.cuts_bands());
    assert_eq!(admitted.asks_of_callers(), (false, true));
    assert_eq!(admitted.cut_band(Identity::NONE, 3), 3, "no cap written");
    let bound = engine("", r#","tenants":{"acme":{"max_priority":-1}}"#);
    assert!(bound.cuts_bands());
    assert_eq!(bound.cut_band(Identity::plain("acme"), 3), -1);
    assert_eq!(
        bound.cut_band(Identity::plain("other"), 3),
        3,
        "no wildcard cap"
    );
    let tabled = engine("", r#","view":{"priority":{"default":2}}"#);
    assert!(tabled.cuts_bands());
    assert_eq!(tabled.cut_band(Identity::NONE, 3), 3);
    let none: &dyn HeaderRead = &();
    assert_eq!(tabled.asked_and_cut_band(Identity::NONE, 0, &none), (2, 2));
    let matched = engine(r#","priority":{"max":-1}"#, "");
    assert!(matched.cuts_bands());
    assert_eq!(matched.cut_band(Identity::NONE, 3), 3);
    let plain = r#"{"apiVersion":"smg.policy/v1",
        "profiles":{"turns":{"filter":["healthy"],"pick":"random"}},
        "bindings":[{"match":{"model":"*"},"profile":"turns"}]}"#;
    let plain: PolicySpec = serde_json::from_str(plain).expect("a well-formed document");
    let held = plain.validate_in(&StageRegistry::builtin().holding_requests(), &[]);
    assert!(
        !held.expect("the document validates").cuts_bands(),
        "a local host that holds requests needs no table for a plain spec"
    );
    let remote_plain = plain.validate_in(&StageRegistry::builtin().asking_controller(), &[]);
    assert!(
        !remote_plain.expect("the document validates").cuts_bands(),
        "a plain spec needs no table even under a controller"
    );

    let load_only = r#"{"apiVersion":"smg.policy/v1",
        "profiles":{"turns":{"filter":["healthy"],"pick":"random"}},
        "admissions":{"worker_load":{
            "load_limits":{"single":[{"limit":8,"metrics":[{"name":"load.queued"}]}]}}},
        "bindings":[{"match":{"model":"*"},"profile":"turns","admission":"worker_load"}]}"#;
    let load_only: PolicySpec = serde_json::from_str(load_only).expect("a well-formed document");
    let local_load = load_only
        .validate_in(&StageRegistry::builtin().holding_requests(), &[])
        .expect("the document validates");
    assert!(
        !local_load.cuts_bands(),
        "built-in load limits alone read no band locally"
    );
    let remote_load = load_only
        .validate_in(&StageRegistry::builtin().asking_controller(), &[])
        .expect("the document validates");
    assert!(
        remote_load.cuts_bands(),
        "a controller-backed host keeps the table for load-limited specs"
    );
    let bulk: &dyn HeaderRead = &[("x-smg-priority", "bulk")];
    assert_eq!(remote_load.asked_band(Identity::NONE, 0, &bulk), -100);

    #[derive(Debug)]
    struct CustomPick;
    impl Lifecycle for CustomPick {}
    impl Picker for CustomPick {
        fn name(&self) -> &'static str {
            "custom-pick"
        }
        fn pick(
            &self,
            _: &RequestFacts<'_>,
            _: &[Candidate],
            _: &[u32],
            _: &[f32],
            _: TieBand,
            _: &mut Targets,
        ) {
        }
    }
    let mut with_picker = StageRegistry::builtin();
    with_picker
        .picker("custom-pick", || Box::new(CustomPick))
        .expect("custom picker registers");
    let picker_plain: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1",
            "profiles":{"turns":{"filter":["healthy"],"pick":"custom-pick"}},
            "bindings":[{"match":{"model":"*"},"profile":"turns"}]}"#,
    )
    .expect("a well-formed document");
    let picker_plain = picker_plain
        .validate_in(&with_picker, &[])
        .expect("picker-only spec validates");
    assert!(
        !picker_plain.cuts_bands(),
        "a custom stage without load limits preserves host priority pass-through"
    );
    assert_eq!(picker_plain.cut_band(Identity::NONE, 9), 9);

    let picker_load: PolicySpec = serde_json::from_str(
        r#"{"apiVersion":"smg.policy/v1",
            "profiles":{"turns":{"filter":["healthy"],"pick":"custom-pick"}},
            "admissions":{"worker_load":{
                "load_limits":{"single":[{"limit":8,"metrics":[{"name":"load.queued"}]}]}}},
            "bindings":[{"match":{"model":"*"},"profile":"turns","admission":"worker_load"}]}"#,
    )
    .expect("a well-formed document");
    let picker_load = picker_load
        .validate_in(&with_picker, &[])
        .expect("picker + load-limit spec validates");
    assert!(
        picker_load.cuts_bands(),
        "a custom stage with load limits keeps the priority table"
    );
    assert_eq!(picker_load.asked_band(Identity::NONE, 0, &bulk), -100);
    for more in ["", r#","tenants":{"acme":{}}"#] {
        let free = engine("", more);
        assert!(!free.cuts_bands(), "{more}");
        assert_eq!(free.cut_band(Identity::plain("acme"), 3), 3, "{more}");
    }
}

#[test]
fn a_document_reads_the_tenant_whose_entry_states_a_priority() {
    for stated in [r#""max_priority":5"#, r#""priority":-5"#] {
        let named = engine("", &format!(r#","tenants":{{"acme":{{{stated}}}}}"#));
        assert_eq!(named.asks_of_callers(), (true, true), "{stated}");
    }
    let star = engine("", r#","tenants":{"*":{"max_priority":5}}"#);
    assert_eq!(star.asks_of_callers(), (false, true));
    let listed = engine("", r#","tenants":{"acme":{}}"#);
    assert_eq!(listed.asks_of_callers(), (false, false));
    assert_eq!(engine("", "").asks_of_callers(), (false, false));
}

#[test]
fn a_band_is_cut_to_its_tenants_cap_and_every_other_to_the_stars() {
    let bands = bands(r#"{"acme":{"max_priority":-1},"free":{},"*":{"max_priority":5}}"#);
    let of = Identity::plain;
    assert_eq!(bands.cut(of("acme"), 3), -1);
    assert_eq!(bands.cut(of("acme"), -1), -1, "at its cap");
    assert_eq!(bands.cut(of("acme"), -7), -7, "a lower band stands");
    assert_eq!(
        bands.cut(of("free"), i32::MAX),
        5,
        "listing a tenant lifts no cap"
    );
    assert_eq!(bands.cut(of("other"), 9), 5);
    assert_eq!(bands.cut(of("other"), 5), 5);
    assert_eq!(bands.cut(Identity::NONE, 9), 5, "no tenant lifts no cap");
    // `*` is a fallback key even for a request whose tenant ID is literally `*`.
    assert_eq!(bands.cut(of("*"), 9), 5);
}

#[test]
fn a_tenant_with_no_cap_is_not_cut_by_the_tables_default() {
    let named = bands(r#"{"acme":{"max_priority":4}}"#);
    assert_eq!(named.cut(Identity::plain("acme"), 9), 4);
    assert_eq!(named.cut(Identity::plain("other"), 9), 9);
    assert_eq!(named.cut(Identity::NONE, 9), 9);
    assert_eq!(named.cut(Identity::NONE, -3), -3, "a lower band stands");
    let none = TenantBands::of(&BTreeMap::new(), &PrioritySpec::default());
    assert_eq!(none.cut(Identity::plain("acme"), 9), 9);
    let raised: PrioritySpec = serde_json::from_str(r#"{"default":2}"#).expect("a table");
    let raised = TenantBands::of(&BTreeMap::new(), &raised);
    assert_eq!(raised.cut(Identity::NONE, 9), 9);
    assert_eq!(raised.asked_and_cut(Identity::NONE, 0, None), (2, 2));
}

#[test]
fn the_band_a_request_asks_is_the_first_stated_of_four() {
    let bands = example();
    let of = Identity::plain;
    assert_eq!(bands.asked(of("team-b"), 7, Some(b"high")), 100);
    assert_eq!(bands.asked(of("team-b"), 7, Some(b" High\t")), 100);
    assert_eq!(
        bands.asked(of("team-b"), 7, Some(b"normal")),
        0,
        "zero is a value"
    );
    assert_eq!(
        bands.asked(of("team-b"), 7, Some(b"urgent")),
        7,
        "not of the table"
    );
    assert_eq!(
        bands.asked(of("team-b"), 7, Some(&[0xff, 0xfe])),
        7,
        "no text"
    );
    assert_eq!(bands.asked(of("team-b"), 7, None), 7);
    assert_eq!(bands.asked(of("team-b"), 0, None), 50, "its tenant's own");
    assert_eq!(bands.asked(of("team-a"), 0, None), 0, "the default");
    assert_eq!(bands.asked(Identity::NONE, 0, None), 0);
}

#[test]
fn the_unwritten_table_reads_the_four_built_in_values() {
    let stock = bands("{}");
    let values = [
        ("system", 200),
        (" Interactive ", 100),
        ("DEFAULT", 0),
        ("bulk\t", -100),
    ];
    for (value, band) in values {
        let asked = stock.asked(Identity::NONE, 7, Some(value.as_bytes()));
        assert_eq!(asked, band, "{value:?}");
    }
}

#[test]
fn the_design_pages_example_reads_row_for_row() {
    let bands = example();
    let made = |tenant: &str, header: Option<&str>| {
        let tenant = Identity::plain(tenant);
        let header = header.map(str::as_bytes);
        let asked = bands.asked(tenant, 0, header);
        let cut = bands.cut(tenant, asked);
        assert_eq!(bands.asked_and_cut(tenant, 0, header), (asked, cut));
        assert_eq!(
            bands.asked_and_cut(tenant, 7, header).0,
            bands.asked(tenant, 7, header)
        );
        cut
    };
    assert_eq!(made("team-a", Some("high")), 100, "its own entry lets it");
    assert_eq!(made("team-b", Some("high")), 50, "the cap of the star");
    assert_eq!(made("team-b", None), 50, "its own priority");
    assert_eq!(made("other", Some("high")), 50);
    assert_eq!(
        made("other", Some("low")),
        -100,
        "a request may lower itself"
    );
    assert_eq!(made("other", None), 0, "the table's default");
}

#[test]
fn a_priority_read_from_the_star_is_asked_whole_and_cut_to_the_entrys_cap() {
    let bands = bands(r#"{"*":{"priority":40,"max_priority":50},"low":{"max_priority":10}}"#);
    let low = Identity::plain("low");
    assert_eq!(bands.asked(low, 0, None), 40);
    assert_eq!(bands.cut(low, 40), 10);
    assert_eq!(bands.asked(Identity::plain("other"), 0, None), 40);
    assert_eq!(bands.asked(Identity::NONE, 0, None), 40);
}

#[test]
fn the_table_reads_its_header_by_its_name() {
    let headers = [("x-smg-priority", "bulk"), ("x-importance", "high")];
    let headers: &dyn HeaderRead = &headers;
    let stock = bands("{}");
    assert_eq!(stock.stated_by(&headers), Some(&b"bulk"[..]));
    assert_eq!(
        stock.asked(Identity::NONE, 0, stock.stated_by(&headers)),
        -100
    );
    let own = example();
    assert_eq!(own.stated_by(&headers), Some(&b"high"[..]));
    let none: &dyn HeaderRead = &();
    assert_eq!(own.stated_by(&none), None);
}

#[test]
fn the_values_no_request_can_claim_stand_above_every_cap() {
    let unclaimed = |written: &str| {
        let bands = bands(written);
        bands
            .unclaimed()
            .map(|(value, _)| value.to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(unclaimed("{}"), [""; 0]);
    assert_eq!(
        unclaimed(r#"{"*":{"max_priority":0}}"#),
        ["interactive", "system"]
    );
    assert_eq!(unclaimed(r#"{"*":{"max_priority":100}}"#), ["system"]);
    assert_eq!(
        unclaimed(r#"{"*":{"max_priority":0},"acme":{"max_priority":200}}"#),
        [""; 0]
    );
    assert_eq!(
        unclaimed(r#"{"*":{"max_priority":0},"acme":{"max_priority":100}}"#),
        ["system"]
    );
    assert_eq!(unclaimed(r#"{"acme":{"max_priority":-100}}"#), [""; 0]);
    assert_eq!(
        unclaimed(r#"{"*":{"max_priority":-100}}"#),
        ["default", "interactive", "system"]
    );
}

#[test]
fn a_tenant_is_found_by_its_fingerprint_alone_among_the_most_ids() {
    let most = i32::try_from(TENANTS).expect("the bound fits a number");
    let listed = |at: i32| {
        let entry = TenantSpec {
            max_priority: Some(at),
            ..Default::default()
        };
        (format!("tenant-{at}"), entry)
    };
    let tenants: BTreeMap<String, TenantSpec> = (0..most).map(listed).collect();
    let bands = TenantBands::of(&tenants, &PrioritySpec::default());
    for at in [0, 1, most / 2, most - 1] {
        let id = format!("tenant-{at}");
        assert_eq!(bands.cut(Identity::plain(&id), i32::MAX), at, "{id}");
        let hashed = Identity::hashed(fingerprint(id.as_bytes()));
        assert_eq!(bands.cut(hashed, i32::MAX), at, "{id} by its fingerprint");
    }
    let past = format!("tenant-{most}");
    assert_eq!(bands.cut(Identity::plain(&past), 7), 7, "no wildcard cap");
}

#[test]
fn two_ids_of_one_fingerprint_are_told_apart_by_their_text() {
    // No two ids of one fingerprint are at hand: the rows' are forged.
    let capped = |cap| Band { own: 0, cap };
    let row = |hash, id: &str, cap| {
        let mut tenant = Tenant::of(id);
        tenant.hash = hash;
        (tenant, capped(cap))
    };
    let named = [row(7, "first", 1), row(7, "second", 2), row(9, "third", 3)];
    let bands = TenantBands {
        named: Box::new(named),
        others: capped(8),
        ..bands("{}")
    };
    let stated = |hash, plain| Identity { hash, plain };
    assert_eq!(bands.cut(stated(7, Some("first")), 9), 1);
    assert_eq!(bands.cut(stated(7, Some("second")), 9), 2);
    assert_eq!(bands.cut(stated(7, None), 9), 1, "the first of the two");
    assert_eq!(bands.cut(stated(7, Some("other")), 9), 8, "another text");
    assert_eq!(bands.cut(stated(9, Some("third")), 9), 3);
    assert_eq!(bands.cut(stated(8, None), 9), 8, "between two fingerprints");
}

#[test]
fn omitted_tenants_leaves_declared_priorities_uncapped_and_keeps_explicit_caps() {
    let of = Identity::plain;
    let open = bands("{}");
    assert_eq!(open.least_cap(), i32::MAX);
    assert_eq!(open.unclaimed().count(), 0);
    for (header, expected) in [
        (Some(&b"interactive"[..]), 100),
        (Some(&b"system"[..]), 200),
        (Some(&b"bulk"[..]), -100),
        (Some(&b"99999"[..]), 0),
        (None, 0),
    ] {
        assert_eq!(
            open.asked_and_cut(Identity::NONE, 0, header),
            (expected, expected),
            "{header:?}"
        );
    }

    let neg: PrioritySpec = serde_json::from_str(r#"{"default":-50}"#).expect("a table");
    let neg = TenantBands::of(&BTreeMap::new(), &neg);
    assert_eq!(neg.asked_and_cut(Identity::NONE, 0, None), (-50, -50));
    assert_eq!(
        neg.asked_and_cut(Identity::NONE, 0, Some(b"default")),
        (0, 0)
    );
    assert_eq!(
        neg.asked_and_cut(Identity::NONE, 0, Some(b"interactive")),
        (100, 100)
    );
    assert_eq!(
        neg.asked_and_cut(Identity::NONE, 0, Some(b"bulk")),
        (-100, -100)
    );

    let custom: PrioritySpec =
        serde_json::from_str(r#"{"values":{"vip":500,"low":-50},"default":10}"#).expect("a table");
    let custom = TenantBands::of(&BTreeMap::new(), &custom);
    assert_eq!(
        custom.asked_and_cut(Identity::NONE, 0, Some(b"vip")),
        (500, 500)
    );
    assert_eq!(
        custom.asked_and_cut(Identity::NONE, 0, Some(b"bogus")),
        (10, 10)
    );
    assert_eq!(custom.asked_and_cut(Identity::NONE, 0, None), (10, 10));

    let named_only = bands(r#"{"acme":{"max_priority":0}}"#);
    assert_eq!(named_only.least_cap(), 0);
    assert_eq!(named_only.unclaimed().count(), 0);
    assert_eq!(
        named_only.asked_and_cut(of("acme"), 0, Some(b"interactive")),
        (100, 0)
    );
    assert_eq!(
        named_only.asked_and_cut(of("acme"), 0, Some(b"bulk")),
        (-100, -100)
    );
    assert_eq!(
        named_only.asked_and_cut(of("other"), 0, Some(b"interactive")),
        (100, 100)
    );
    assert_eq!(
        named_only.asked_and_cut(Identity::NONE, 0, Some(b"system")),
        (200, 200)
    );

    let capped = bands(r#"{"acme":{"max_priority":0},"*":{"max_priority":100}}"#);
    assert_eq!(
        capped.asked_and_cut(of("acme"), 0, Some(b"interactive")),
        (100, 0)
    );
    assert_eq!(
        capped.asked_and_cut(of("other"), 0, Some(b"interactive")),
        (100, 100)
    );
    assert_eq!(
        capped.asked_and_cut(of("other"), 0, Some(b"system")),
        (200, 100)
    );
    let unclaimed: Vec<_> = capped.unclaimed().collect();
    assert_eq!(unclaimed, [("system", 200)]);
}
