use serde_json::{json, Value};

use super::*;
use crate::{document::spec::LOAD_LIMITS_LISTED, stages::registry::StageRegistry};

mod bands;
mod bindings;
mod load_limits;
mod rate_limits;
mod refusal;
mod sent_metrics;
mod share;
mod tenant_amounts;

/// The least admission as a document writes it: one load limit that counts sends, and a scheduler
/// with the retry range and one queue at priority -1 that states its size and longest wait.
fn least() -> Value {
    json!({
        "load_limits": { "single": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
        }
    })
}

fn admission(changed: Value) -> Value {
    let mut written = least();
    for (field, value) in changed.as_object().expect("an object of fields") {
        written[field] = value.clone();
    }
    written
}

fn scheduled(changed: Value) -> Value {
    let mut written = least();
    for (field, value) in changed.as_object().expect("an object of fields") {
        written["scheduler"][field] = value.clone();
    }
    written
}

fn queued(changed: Value) -> Value {
    let mut written = least();
    for (field, value) in changed.as_object().expect("an object of fields") {
        written["scheduler"]["queues"][0][field] = value.clone();
    }
    written
}

fn load_limit(changed: Value) -> Value {
    let mut written = least();
    for (field, value) in changed.as_object().expect("an object of fields") {
        written["load_limits"]["single"][0][field] = value.clone();
    }
    written
}

fn under_role(role: &str, mut written: Value) -> Value {
    let listed = written["load_limits"]["single"].take();
    written["load_limits"] = json!({ role: listed });
    written
}

fn document(admissions: Value, bindings: Value) -> PolicySpec {
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "p": { "score": ["least-load"], "pick": "best" },
            "d": { "score": ["least-load"], "pick": "best" }
        },
        "admissions": admissions,
        "bindings": bindings
    });
    serde_json::from_value(written).expect("a well-formed document")
}

fn holding(admission: Value) -> PolicySpec {
    let binding = json!({ "profile": "p", "admission": "held" });
    document(json!({ "held": admission }), json!([binding]))
}

fn listing(admission: Value) -> PolicySpec {
    document(json!({ "held": admission }), json!([{ "profile": "p" }]))
}

/// Whether `document` is taken under `host` in a build with the engine over worker lists. A build
/// without it runs no admission that a binding names, and refuses such a document.
fn taken_where_built(document: &PolicySpec, host: &StageRegistry) -> bool {
    let taken = document.validate_in(host, &[]);
    if cfg!(feature = "in-process") {
        taken.is_ok()
    } else {
        taken.is_err()
    }
}

fn refused_where_built(document: &PolicySpec, host: &StageRegistry, told: &SpecError) {
    let refused = document.validate_in(host, &[]);
    let refused = refused.expect_err("a refused document");
    if cfg!(feature = "in-process") {
        assert_eq!(&refused, told);
    } else {
        assert!(matches!(refused, SpecError::NotInBuild { .. }), "{refused}");
    }
}

fn holding_host() -> StageRegistry {
    let host = StageRegistry::builtin();
    #[cfg(feature = "in-process")]
    let host = host.holding_requests();
    host
}

fn refusal(document: &PolicySpec) -> SpecError {
    document.validate().expect_err("a refused document")
}

fn refused_field(document: &PolicySpec) -> (String, String) {
    match refusal(document) {
        SpecError::BadField { path, value, .. } => (path, value),
        other => (other.field_path(), other.to_string()),
    }
}

fn bad(path: &str, value: &str) -> (String, String) {
    (path.to_owned(), value.to_owned())
}

#[test]
fn an_admission_that_is_off_validates_and_is_written_back_as_written() {
    let unnamed = listing(least());
    assert!(unnamed.validate().is_ok());
    let held = &unnamed.admissions["held"];
    assert!(held.holds());
    let scheduler = held.scheduler.as_ref().expect("a scheduler");
    assert_eq!(scheduler.queues[0].priority, Some(-1));
    assert_eq!(held.load_limits.keys().collect::<Vec<_>>(), ["single"]);
    assert_eq!(serde_json::to_value(held).expect("JSON"), least());
    let written = json!({
        "share": "auto",
        "load_limits": { "single": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }], "headroom_percent": 0, "reopen_at_percent": 90 }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000, "limit_percent": 100 }]
        }
    });
    assert_eq!(&listing(written).admissions["held"], held);
    let mut unscheduled = least();
    unscheduled
        .as_object_mut()
        .expect("an object")
        .remove("scheduler");
    assert!(!listing(unscheduled).admissions["held"].holds());
}

#[test]
fn an_admission_that_is_on_is_refused_by_what_its_host_lacks() {
    let on = holding(least());
    let mut unscheduled = least();
    unscheduled
        .as_object_mut()
        .expect("an object")
        .remove("scheduler");
    let bare = holding(unscheduled);
    let refused = |document: &PolicySpec, catalog: &StageRegistry| {
        let checked = document.validate_in(catalog, &[]);
        checked.expect_err("a refused document")
    };
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    // The stock catalog holds no request: a written scheduler is refused.
    let stock = StageRegistry::builtin();
    let told = lacks("admissions.held.scheduler", SCHEDULER_WITH_NO_HOLD);
    assert_eq!(refusal(&on), told);
    assert_eq!(refused(&on, &stock), told);
    #[cfg(feature = "in-process")]
    assert!(bare.validate().is_ok());
    #[cfg(not(feature = "in-process"))]
    {
        let told = lacks("admissions.held", ADMISSION_ON);
        assert_eq!(refusal(&bare), told);
    }
    let keyed = StageRegistry::builtin().keying_by_binding();
    let told = lacks("admissions.held.scheduler", SCHEDULER_WITH_NO_HOLD);
    assert_eq!(refused(&on, &keyed), told);
    #[cfg(feature = "in-process")]
    assert!(bare.validate_in(&keyed, &[]).is_ok());
    // A fault of shape outranks what the build lacks.
    let misshapen = holding(queued(json!({ "size": 0 })));
    assert_eq!(
        refused_field(&misshapen),
        bad("admissions.held.scheduler.queues[0].size", "0")
    );
}

#[cfg(feature = "in-process")]
#[test]
fn an_admission_in_enforce_under_a_host_that_holds_is_taken() {
    let holds = StageRegistry::builtin().holding_requests();
    let on = holding(least());
    let taken = on.validate_in(&holds, &[]);
    let taken = taken.expect("the host holds requests");
    let admitted = taken.admitted();
    assert!(admitted.is_some_and(|admitted| admitted.holds()));
}

#[test]
fn each_range_of_an_admission_is_held_at_its_edge() {
    let listed = |count: usize| vec![least()["load_limits"]["single"][0].clone(); count];
    let outside = [
        (
            admission(json!({ "load_limits": {} })),
            "scheduler",
            "written",
        ),
        (
            admission(json!({ "load_limits": { "single": listed(7) } })),
            "load_limits",
            "7 load limits",
        ),
        (
            admission(json!({ "load_limits": { "single": listed(4), "decode": listed(3) } })),
            "load_limits",
            "7 load limits",
        ),
        (
            queued(json!({ "timeout_ms": null })),
            "scheduler.queues[0].timeout_ms",
            "unset",
        ),
        (
            queued(json!({ "timeout_ms": 0 })),
            "scheduler.queues[0].timeout_ms",
            "0",
        ),
        (
            queued(json!({ "timeout_ms": 3_600_000 })),
            "scheduler.queues[0].timeout_ms",
            "3600000",
        ),
        (
            queued(json!({ "size": null })),
            "scheduler.queues[0].size",
            "unset",
        ),
        (
            queued(json!({ "size": 0 })),
            "scheduler.queues[0].size",
            "0",
        ),
        (scheduled(json!({ "size": 0 })), "scheduler.size", "0"),
        (
            scheduled(json!({ "retry_after_s": null })),
            "scheduler.retry_after_s",
            "unset",
        ),
        (
            scheduled(json!({ "retry_after_s": {} })),
            "scheduler.retry_after_s",
            "{}",
        ),
        (
            scheduled(json!({ "retry_after_s": { "min": 1 } })),
            "scheduler.retry_after_s",
            "{ min: 1 }",
        ),
        (
            scheduled(json!({ "retry_after_s": { "max": 2 } })),
            "scheduler.retry_after_s",
            "{ max: 2 }",
        ),
        (
            scheduled(json!({ "retry_after_s": { "min": 0, "max": 2 } })),
            "scheduler.retry_after_s.min",
            "0",
        ),
        (
            scheduled(json!({ "retry_after_s": { "min": 1, "max": 0 } })),
            "scheduler.retry_after_s.max",
            "0",
        ),
        (
            scheduled(json!({ "retry_after_s": { "min": 3, "max": 2 } })),
            "scheduler.retry_after_s.min",
            "3",
        ),
        // A written 0 is the read's to refuse: the field reads 0 under `auto`.
        (admission(json!({ "share": -0.5 })), "share", "-0.5"),
        (admission(json!({ "share": 1.5 })), "share", "1.5"),
    ];
    for (written, field, value) in outside {
        let path = format!("admissions.held.{field}");
        let document = listing(written.clone());
        assert_eq!(refused_field(&document), bad(&path, value), "{written}");
    }
    for field in ["timeout_ms", "size"] {
        let mut lacking = least();
        let queue = lacking["scheduler"]["queues"][0].as_object_mut();
        queue.expect("an object of fields").remove(field);
        let path = format!("admissions.held.scheduler.queues[0].{field}");
        let document = listing(lacking);
        assert_eq!(refused_field(&document), bad(&path, "unset"), "{field}");
    }
    let mut lacking = least();
    let scheduler = lacking["scheduler"].as_object_mut();
    scheduler
        .expect("an object of fields")
        .remove("retry_after_s");
    let told = bad("admissions.held.scheduler.retry_after_s", "unset");
    assert_eq!(refused_field(&listing(lacking)), told);
    let at_the_edge = [
        queued(json!({ "priority": i32::MIN })),
        queued(json!({ "priority": i32::MAX })),
        admission(json!({ "load_limits": { "single": listed(6) } })),
        admission(json!({ "load_limits": { "single": listed(3), "decode": listed(3) } })),
        queued(json!({ "timeout_ms": 1 })),
        queued(json!({ "timeout_ms": 3_599_999 })),
        queued(json!({ "size": 1 })),
        queued(json!({ "size": 65_535 })),
        scheduled(json!({ "size": 8 })),
        scheduled(json!({ "size": 65_535 })),
        scheduled(json!({ "retry_after_s": { "min": 1, "max": 1 } })),
        scheduled(json!({ "retry_after_s": { "min": 65_535, "max": 65_535 } })),
        admission(json!({ "share": 1.0 })),
        admission(json!({ "share": 0.25 })),
    ];
    for written in at_the_edge {
        let document = listing(written.clone());
        assert!(document.validate().is_ok(), "{written}");
    }
}

#[test]
fn a_written_scheduler_enforces_without_mode_and_rejects_mode() {
    let unnamed = listing(least());
    assert!(unnamed.admissions["held"].holds());
    for mode in ["count-only", "enforce"] {
        let with_mode = scheduled(json!({ "mode": mode }));
        let err = serde_json::from_value::<Admission>(with_mode)
            .expect_err("scheduler.mode must be rejected");
        assert!(err.to_string().contains("unknown field `mode`"), "{err}");
    }
    let stock = StageRegistry::builtin();
    let err = holding(least())
        .validate_in(&stock, &[])
        .expect_err("a written scheduler needs a host that holds requests");
    assert_eq!(err.field_path(), "admissions.held.scheduler");
}
