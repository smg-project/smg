//! An admission's own fields and what its host must hold for it. The files beside this one hold
//! the cases of its queues, load limits, rate limits, bindings and `share`.

use serde_json::{json, Value};

use super::*;
use crate::stages::registry::StageRegistry;

mod bands;
mod bindings;
mod load_limits;
mod rate_limits;
mod refusal;
mod sent_metrics;
mod share;

/// The least admission as a document writes it: one load limit that counts
/// sends, and a scheduler with the retry range and one queue of the bands
/// under 0, which states its size and its longest wait.
fn least() -> Value {
    json!({
        "load_limits": { "single": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }] }] },
        "scheduler": {
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000 }]
        }
    })
}

/// The least admission with each field of `changed` written over it.
fn admission(changed: Value) -> Value {
    let mut written = least();
    for (field, value) in changed.as_object().expect("an object of fields") {
        written[field] = value.clone();
    }
    written
}

/// The least admission with each field of `changed` written over its
/// scheduler.
fn scheduled(changed: Value) -> Value {
    let mut written = least();
    for (field, value) in changed.as_object().expect("an object of fields") {
        written["scheduler"][field] = value.clone();
    }
    written
}

/// The least admission with each field of `changed` written over its one
/// queue.
fn queued(changed: Value) -> Value {
    let mut written = least();
    for (field, value) in changed.as_object().expect("an object of fields") {
        written["scheduler"]["queues"][0][field] = value.clone();
    }
    written
}

/// The least admission with each field of `changed` written over its one
/// load limit.
fn load_limit(changed: Value) -> Value {
    let mut written = least();
    for (field, value) in changed.as_object().expect("an object of fields") {
        written["load_limits"]["single"][0][field] = value.clone();
    }
    written
}

/// The admission `written` with the load limits of its `single` role under `role`.
fn under_role(role: &str, mut written: Value) -> Value {
    let listed = written["load_limits"]["single"].take();
    written["load_limits"] = json!({ role: listed });
    written
}

/// A document of two profiles, the admissions `admissions` and the
/// bindings `bindings`, under a view that states an age limit of load
/// reports.
fn document(admissions: Value, bindings: Value) -> PolicySpec {
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "view": { "max_report_age_ms": 15000 },
        "profiles": {
            "p": { "score": ["least-load"], "pick": "best" },
            "d": { "score": ["least-load"], "pick": "best" }
        },
        "admissions": admissions,
        "bindings": bindings
    });
    serde_json::from_value(written).expect("a well-formed document")
}

/// A document whose one binding names the admission `held`, written as
/// `admission`: the admission is on.
fn holding(admission: Value) -> PolicySpec {
    let binding = json!({ "profile": "p", "admission": "held" });
    document(json!({ "held": admission }), json!([binding]))
}

/// A document that lists the admission `held`, written as `admission`,
/// and whose one binding names none: the admission is off.
fn listing(admission: Value) -> PolicySpec {
    document(json!({ "held": admission }), json!([{ "profile": "p" }]))
}

/// Whether `document` is taken under `host` in a build with the engine
/// over worker lists. A build without that engine runs no admission that a
/// binding names, and refuses such a document.
fn taken_where_built(document: &PolicySpec, host: &StageRegistry) -> bool {
    let taken = document.validate_in(host, &[]);
    if cfg!(feature = "in-process") {
        taken.is_ok()
    } else {
        taken.is_err()
    }
}

/// Holds `document` to be refused under `host` as `told`, in a build with
/// the engine over worker lists. A build without that engine runs no
/// admission that a binding names: it refuses such a document as not in
/// this build, ahead of every word that two bindings state apart.
fn refused_where_built(document: &PolicySpec, host: &StageRegistry, told: &SpecError) {
    let refused = document.validate_in(host, &[]);
    let refused = refused.expect_err("a refused document");
    if cfg!(feature = "in-process") {
        assert_eq!(&refused, told);
    } else {
        assert!(matches!(refused, SpecError::NotInBuild { .. }), "{refused}");
    }
}

/// The stock validator's refusal of `document`.
fn refusal(document: &PolicySpec) -> SpecError {
    document.validate().expect_err("a refused document")
}

/// The path and the value of the field `document` is refused at, where
/// the refusal is of a field out of its range. Any other refusal answers
/// its path and its whole sentence, which no case expects.
fn refused_field(document: &PolicySpec) -> (String, String) {
    match refusal(document) {
        SpecError::BadField { path, value, .. } => (path, value),
        other => (other.field_path(), other.to_string()),
    }
}

/// A field's refusal, as [`refused_field`] answers it.
fn bad(path: &str, value: &str) -> (String, String) {
    (path.to_owned(), value.to_owned())
}

/// An admission that no binding names is off. It validates, and the
/// document writes it back as it was written: a field left out where it is
/// the default stays out. Its scheduler holds under `enforce` alone.
#[test]
fn an_admission_that_is_off_validates_and_is_written_back_as_written() {
    let unnamed = listing(least());
    assert!(unnamed.validate().is_ok());
    let held = &unnamed.admissions["held"];
    assert!(!held.holds());
    let scheduler = held.scheduler.as_ref().expect("a scheduler");
    assert_eq!(scheduler.mode, AdmissionMode::CountOnly);
    assert_eq!(scheduler.queues[0].priority, Some(-1));
    assert_eq!(held.load_limits.keys().collect::<Vec<_>>(), ["single"]);
    assert_eq!(serde_json::to_value(held).expect("JSON"), least());
    // Each default, written out, reads as the same admission.
    let written = json!({
        "share": "auto",
        "load_limits": { "single": [{ "limit": 4.0, "metrics": [{ "name": "sent.requests" }], "headroom_percent": 0, "reopen_at_percent": 90 }] },
        "scheduler": {
            "mode": "count-only",
            "retry_after_s": { "min": 1, "max": 2 },
            "queues": [{ "priority": -1, "size": 8, "timeout_ms": 1000, "reserved_share": 0.0 }]
        }
    });
    assert_eq!(&listing(written).admissions["held"], held);
    let on = scheduled(json!({ "mode": "enforce" }));
    assert!(listing(on).admissions["held"].holds());
}

/// An admission that a binding names is on, and asks one word of its
/// host, behind every check of its shape: a host that holds no request is
/// told so at an `enforce`. The engine over worker lists reads a request's
/// priority band itself, so it runs `count-only` under every host. A build
/// without that engine runs no admission: one that is on is refused there
/// as not in this build. A host that says `keying_by_binding`, as a gateway
/// and the standalone controller do, is answered as any other.
#[test]
fn an_admission_that_is_on_is_refused_by_what_its_host_lacks() {
    let on = |mode: &str| holding(scheduled(json!({ "mode": mode })));
    let refused = |document: &PolicySpec, catalog: &StageRegistry| {
        let checked = document.validate_in(catalog, &[]);
        checked.expect_err("a refused document")
    };
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    // The stock catalog holds no request.
    let stock = StageRegistry::builtin();
    let told = lacks("admissions.held.scheduler.mode", ENFORCE_WITH_NO_HOLD);
    assert_eq!(refusal(&on("enforce")), told);
    assert_eq!(refused(&on("enforce"), &stock), told);
    #[cfg(feature = "in-process")]
    assert!(on("count-only").validate().is_ok());
    #[cfg(not(feature = "in-process"))]
    {
        let told = lacks("admissions.held", ADMISSION_ON);
        assert_eq!(refusal(&on("count-only")), told);
    }
    // A host that says `keying_by_binding`, as a gateway and the
    // standalone controller do, runs `count-only` like any other, and is
    // told at an `enforce` that it holds no request.
    let keyed = StageRegistry::builtin().keying_by_binding();
    let told = lacks("admissions.held.scheduler.mode", ENFORCE_WITH_NO_HOLD);
    assert_eq!(refused(&on("enforce"), &keyed), told);
    #[cfg(feature = "in-process")]
    assert!(on("count-only").validate_in(&keyed, &[]).is_ok());
    // A fault of shape outranks what the build lacks.
    let misshapen = holding(queued(json!({ "size": 0 })));
    assert_eq!(
        refused_field(&misshapen),
        bad("admissions.held.scheduler.queues[0].size", "0")
    );
}

/// Under a host that holds requests, an admission in `enforce` is taken:
/// the engine over worker lists holds its requests.
#[cfg(feature = "in-process")]
#[test]
fn an_admission_in_enforce_under_a_host_that_holds_is_taken() {
    let holds = StageRegistry::builtin().holding_requests();
    let on = holding(scheduled(json!({ "mode": "enforce" })));
    let taken = on.validate_in(&holds, &[]);
    let taken = taken.expect("the host holds requests");
    let admitted = taken.admitted();
    assert!(admitted.is_some_and(|admitted| admitted.holds()));
}

/// Each range the schema states for an admission is the validator's too:
/// the value one step outside is refused at the field's path, and the
/// value at the edge is taken.
#[test]
fn each_range_of_an_admission_is_held_at_its_edge() {
    let listed = |count: usize| vec![least()["load_limits"]["single"][0].clone(); count];
    let outside = [
        // With no load limit the admission holds no request: the scheduler
        // it writes is refused.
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
        // The count is over all roles.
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
        // A written 0 is the read's to refuse: the field reads 0 under
        // `auto`.
        (admission(json!({ "share": -0.5 })), "share", "-0.5"),
        (admission(json!({ "share": 1.5 })), "share", "1.5"),
    ];
    for (written, field, value) in outside {
        let path = format!("admissions.held.{field}");
        let document = listing(written.clone());
        assert_eq!(refused_field(&document), bad(&path, value), "{written}");
    }
    // A word of the hold left out is refused by its path, as the key with
    // nothing under it is: no word of an admission with a load limit is missing
    // where it is read.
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
        // A queue's priority is any whole number that a band may be.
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

/// A word that left the layout is refused first, by its old path, with the
/// value as the document writes it, in a sentence that names the word's
/// new place: at its old default too, and ahead of every word of the new
/// layout. Among several the first of the layout's old order is told. A
/// print of such a document keeps the word, so a copy that is printed and
/// read again is refused as the document is.
#[test]
fn each_word_that_left_the_layout_is_refused_by_its_old_path() {
    let left = [
        (
            json!({ "mode": "count-only" }),
            "mode",
            "count-only",
            "`scheduler.mode`",
        ),
        (
            json!({ "priority": { "max": -1 } }),
            "priority",
            "{ max: -1 }",
            "`scheduler.queues[N].priority`",
        ),
        (
            json!({ "queue_size": 8 }),
            "queue_size",
            "8",
            "`scheduler.size`",
        ),
        (
            json!({ "queue_timeout_ms": 1000 }),
            "queue_timeout_ms",
            "1000",
            "`timeout_ms`",
        ),
        (
            json!({ "retry_after_s": { "min": 1 } }),
            "retry_after_s",
            "{ min: 1 }",
            "`scheduler.retry_after_s`",
        ),
        (
            json!({ "bands": [{ "priority": { "max": -1 } }] }),
            "bands",
            "1 entry",
            "`scheduler.queues`",
        ),
    ];
    for (written, word, value, place) in left {
        let path = format!("admissions.held.{word}");
        // Beside the new layout's words, and in an admission that writes
        // the old word alone: the old word is told, never an unset one.
        for document in [
            listing(admission(written.clone())),
            listing(written.clone()),
        ] {
            assert_eq!(refused_field(&document), bad(&path, value), "{written}");
            let words = refusal(&document).to_string();
            assert!(words.contains(place), "{words}");
            // A print of the document keeps the word, as its text: a copy
            // that is printed and read again is refused as the document is.
            let printed = serde_json::to_string(&document).expect("JSON");
            let copy: PolicySpec = serde_json::from_str(&printed).expect("a well-formed copy");
            assert_eq!(refused_field(&copy), bad(&path, value), "{printed}");
        }
    }
    // The first of several, in the order the old layout listed them.
    let several = admission(json!({ "bands": [], "queue_size": 8 }));
    let told = bad("admissions.held.queue_size", "8");
    assert_eq!(refused_field(&listing(several)), told);
    // An old word inside a queue is a word no queue has: the reader
    // refuses it as any unknown one.
    let inside = queued(json!({ "queue_size": 8 }));
    assert!(serde_json::from_value::<Admission>(inside).is_err());
}
