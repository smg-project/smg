//! The cases of the `overload_limits` section's checks, and of the hosts
//! that take it.

use serde_json::{json, Value};

use super::UNJUDGED;
use crate::document::spec::{OverloadLimitsSpec, PolicySpec, SpecError};
#[cfg(feature = "in-process")]
use crate::stages::registry::StageRegistry;

/// The round-robin preset with the signal `kv_tokens_used` declared and
/// `section` as its `overload_limits`.
fn limited(section: Value) -> PolicySpec {
    let mut document = PolicySpec::preset("round_robin").expect("a built-in preset");
    document.signals.insert(
        "kv_tokens_used".to_owned(),
        serde_json::from_value(json!({ "unit": "tokens" })).expect("a well-formed signal"),
    );
    document.overload_limits =
        serde_json::from_value::<OverloadLimitsSpec>(section).expect("a well-formed section");
    document
}

/// What a host that judges the limits is answered for `document`.
#[cfg(feature = "in-process")]
fn judged(document: &PolicySpec) -> Result<(), SpecError> {
    let catalog = StageRegistry::builtin().judging_overload_limits();
    document.validate_in(&catalog, &[]).map(|_| ())
}

/// The path and the reason of the field `document` is refused by.
#[cfg(feature = "in-process")]
fn refused(document: &PolicySpec) -> (String, &'static str) {
    match judged(document) {
        Err(SpecError::BadField { path, reason, .. }) => (path, reason),
        Err(other) => panic!("another refusal: {other}"),
        Ok(()) => panic!("the document validates"),
    }
}

/// A limit of each kind a report states: a `load.` field against a
/// number, a declared signal, and a reopen share with a headroom.
#[cfg(feature = "in-process")]
#[test]
fn limits_over_the_report_validate_under_a_host_that_judges_them() {
    let document = limited(json!({
        "prefill": [
            { "used": { "load.queued": 1 }, "capacity": 48 },
            { "used": { "load.active_kv_permille": 1 }, "capacity": 950 },
        ],
        "decode": [{
            "used": { "signal.kv_tokens_used": 1 },
            "capacity": 900000,
            "headroom": 0.05,
            "reopen": 0.9,
        }],
    }));
    judged(&document).expect("the limits validate");
}

/// Under the stock catalog, whose host builds no worker from the
/// document, a section that lists a limit is not in the build: no worker
/// would be judged by it. One that lists none is no section at all.
#[test]
fn a_host_that_judges_no_limits_refuses_the_section_as_not_in_its_build() {
    let document = limited(json!({ "decode": [{ "used": { "load.queued": 1 }, "capacity": 8 }] }));
    match document.validate() {
        Err(SpecError::NotInBuild { path, what }) => {
            assert_eq!((path.as_str(), what), ("overload_limits", UNJUDGED));
        }
        other => panic!("not refused as not in the build: {other:?}"),
    }
    limited(json!({}))
        .validate()
        .expect("an empty section asks nothing");
}

/// A limit is judged at a worker's report: a send of the host's, a
/// request's value or a candidate's count is no name of a report.
#[cfg(feature = "in-process")]
#[test]
fn a_name_no_report_states_is_refused_by_its_path() {
    for name in [
        "sent.tokens",
        "sent.requests",
        "candidate.in_flight",
        "request.tokens",
    ] {
        let document = limited(json!({ "regular": [{ "used": { name: 1 }, "capacity": 8 }] }));
        let (path, _) = refused(&document);
        assert_eq!(path, "overload_limits.regular[0].used", "{name}");
    }
    let undeclared =
        limited(json!({ "prefill": [{ "used": { "signal.nowhere": 1 }, "capacity": 8 }] }));
    assert_eq!(
        refused(&undeclared),
        (
            "overload_limits.prefill[0].used".to_owned(),
            "a signal the document declares"
        )
    );
}

/// Each number of a limit is refused out of its range, by its field.
#[cfg(feature = "in-process")]
#[test]
fn numbers_out_of_range_are_refused_by_their_field() {
    let one = |limit: Value| limited(json!({ "decode": [limit] }));
    let cases = [
        (json!({ "used": {}, "capacity": 8 }), "used"),
        (
            json!({ "used": { "load.queued": 0 }, "capacity": 8 }),
            "used",
        ),
        (
            json!({ "used": { "load.queued": 1 }, "capacity": 0 }),
            "capacity",
        ),
        (
            json!({ "used": { "load.queued": 1 }, "capacity": "signal.nowhere" }),
            "capacity",
        ),
        (
            json!({ "used": { "load.queued": 1 }, "capacity": 8, "headroom": 1.0 }),
            "headroom",
        ),
        (
            json!({ "used": { "load.queued": 1 }, "capacity": 8, "headroom": -0.1 }),
            "headroom",
        ),
        (
            json!({ "used": { "load.queued": 1 }, "capacity": 8, "reopen": 0.0 }),
            "reopen",
        ),
        (
            json!({ "used": { "load.queued": 1 }, "capacity": 8, "reopen": 1.5 }),
            "reopen",
        ),
    ];
    for (limit, field) in cases {
        let (path, _) = refused(&one(limit.clone()));
        assert_eq!(
            path,
            format!("overload_limits.decode[0].{field}"),
            "{limit}"
        );
    }
}

/// A role lists at most four limits.
#[cfg(feature = "in-process")]
#[test]
fn a_fifth_limit_of_a_role_is_refused() {
    let limit = json!({ "used": { "load.queued": 1 }, "capacity": 8 });
    let five = limited(json!({ "encode": vec![limit; 5] }));
    let refusal = (
        "overload_limits.encode".to_owned(),
        "a list of at most 4 limits",
    );
    assert_eq!(refused(&five), refusal);
    // The limits are built by the same bound, checked or not.
    match five.role_overload_limits() {
        Err(SpecError::BadField { path, reason, .. }) => assert_eq!((path, reason), refusal),
        other => panic!("five limits are built: {other:?}"),
    }
}

/// The section is closed: a role it does not know, and a field a limit
/// does not have, are refused as the document is read.
#[test]
fn an_unknown_role_or_field_is_refused_on_reading() {
    let role = serde_json::from_value::<OverloadLimitsSpec>(json!({ "pair": [] }));
    assert!(role.is_err());
    let field = serde_json::from_value::<OverloadLimitsSpec>(json!({
        "decode": [{ "used": { "load.queued": 1 }, "capacity": 8, "line": 4 }]
    }));
    assert!(field.is_err());
}

/// The signals a section reads are named once each, from a sum or a
/// capacity, without their prefix: with the section, what a host builds a
/// worker's limits from.
#[test]
fn the_section_names_each_signal_it_reads_once() {
    let section: OverloadLimitsSpec = serde_json::from_value(json!({
        "prefill": [{ "used": { "load.queued": 1, "signal.held": 2 }, "capacity": "signal.size" }],
        "decode": [{ "used": { "signal.held": 1 }, "capacity": 8 }],
    }))
    .expect("a well-formed section");
    let names: Vec<&str> = section.signal_names().into_iter().collect();
    assert_eq!(names, ["held", "size"]);
    assert!(OverloadLimitsSpec::default().signal_names().is_empty());
}
