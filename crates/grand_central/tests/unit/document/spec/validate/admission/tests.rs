//! Admission fields, rate limits, host requirements and binding rules.

use serde_json::{json, Value};

use super::*;
use crate::stages::registry::StageRegistry;

mod bands;
mod refusal;

/// The least admission as a document writes it: one load limit that counts
/// sends, and a scheduler with the retry range and one queue of the bands
/// under 0, which states its size and its longest wait.
fn least() -> Value {
    json!({
        "load_limits": [{ "used": { "sent.requests": 1.0 }, "capacity_per_worker": 4.0 }],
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
        written["load_limits"][0][field] = value.clone();
    }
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

/// The stock stages under a host that states each request's priority
/// band: what an admission with a load limit that a binding names asks of
/// its host.
fn banded_host() -> StageRegistry {
    StageRegistry::builtin().stating_priorities()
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
    assert_eq!(held.load_limits[0].pool, None);
    assert_eq!(serde_json::to_value(held).expect("JSON"), least());
    // Each default, written out, reads as the same admission.
    let written = json!({
        "share": "auto",
        "load_limits": [{ "used": { "sent.requests": 1.0 }, "capacity_per_worker": 4.0, "headroom": 0.0, "reopen": 0.9 }],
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

/// An admission that a binding names is on, and asks two words of its
/// host, behind every check of its shape. A host that states no priority
/// band is told so at the admission, and a host that holds no request is
/// told so at an `enforce`. Under a host that states bands the engine over
/// worker lists runs `count-only`. A build without that engine runs no
/// admission: one that is on is refused there as not in this build. A host
/// that says `keying_by_binding`, as a gateway and the standalone
/// controller do, is answered as any other.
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
    // The stock catalog states no band.
    for mode in ["count-only", "enforce"] {
        let told = lacks("admissions.held", ON_WITH_NO_BANDS);
        assert_eq!(refusal(&on(mode)), told, "{mode}");
    }
    let bands = StageRegistry::builtin().stating_priorities();
    let told = lacks("admissions.held.scheduler.mode", ENFORCE_WITH_NO_HOLD);
    assert_eq!(refused(&on("enforce"), &bands), told);
    #[cfg(feature = "in-process")]
    assert!(on("count-only").validate_in(&bands, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    {
        let told = lacks("admissions.held", ADMISSION_ON);
        assert_eq!(refused(&on("count-only"), &bands), told);
    }
    // A host that says `keying_by_binding`, as a gateway and the
    // standalone controller do, runs `count-only` like any other, and is
    // told at an `enforce` that it holds no request.
    let keyed = StageRegistry::builtin()
        .stating_priorities()
        .keying_by_binding();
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

/// Under a host that states bands and holds requests, an admission in
/// `enforce` is taken: the engine over worker lists holds its requests.
#[cfg(feature = "in-process")]
#[test]
fn an_admission_in_enforce_under_a_host_that_holds_is_taken() {
    let holds = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let on = holding(scheduled(json!({ "mode": "enforce" })));
    let taken = on
        .validate_in(&holds, &[])
        .expect("the host holds requests");
    let admitted = taken.admitted();
    assert!(admitted.is_some_and(|admitted| admitted.holds()));
}

/// Each range the schema states for an admission is the validator's too:
/// the value one step outside is refused at the field's path, and the
/// value at the edge is taken.
#[test]
fn each_range_of_an_admission_is_held_at_its_edge() {
    let five: Vec<Value> = vec![least()["load_limits"][0].clone(); 5];
    let outside = [
        // With no load limit the admission holds no request: the scheduler
        // it writes is refused.
        (
            admission(json!({ "load_limits": [] })),
            "scheduler",
            "written",
        ),
        (
            admission(json!({ "load_limits": five })),
            "load_limits",
            "5 load limits",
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
    let four: Vec<Value> = vec![least()["load_limits"][0].clone(); 4];
    let at_the_edge = [
        // A queue's priority is any whole number that a band may be.
        queued(json!({ "priority": i32::MIN })),
        queued(json!({ "priority": i32::MAX })),
        admission(json!({ "load_limits": four })),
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

/// A load limit's fields, each at an edge. A load limit reads the workers
/// of a pool: a name of a request's own value or of a candidate's is
/// refused, and so is a `sent.` term under zero. One worker's capacity has
/// no default: a load limit that leaves it out is refused by its path. One
/// load limit of an admission at least names a `sent.` term.
#[test]
fn each_field_of_a_load_limit_is_held_at_its_edge() {
    let counted = |more: Value| {
        let mut used = json!({ "sent.requests": 1.0 });
        for (name, coefficient) in more.as_object().expect("terms") {
            used[name] = coefficient.clone();
        }
        json!({ "used": used })
    };
    let outside = [
        (json!({ "pool": "left" }), "pool", "left"),
        (json!({ "used": {} }), "used", "{}"),
        (
            counted(json!({ "request.prompt_tokens": 1.0 })),
            "used",
            "request.prompt_tokens",
        ),
        (
            counted(json!({ "candidate.in_flight": 1.0 })),
            "used",
            "candidate.in_flight",
        ),
        (
            counted(json!({ "load.unread": 1.0 })),
            "used",
            "load.unread",
        ),
        (
            counted(json!({ "signal.undeclared": 1.0 })),
            "used",
            "signal.undeclared",
        ),
        (
            counted(json!({ "sent.requests": 0.0 })),
            "used.sent.requests",
            "0",
        ),
        (
            counted(json!({ "sent.requests": -1.0 })),
            "used.sent.requests",
            "-1",
        ),
        (
            counted(json!({ "load.queued": 0.0 })),
            "used.load.queued",
            "0",
        ),
        (
            json!({ "capacity_per_worker": null }),
            "capacity_per_worker",
            "unset",
        ),
        (
            json!({ "capacity_per_worker": 0.0 }),
            "capacity_per_worker",
            "0",
        ),
        (
            json!({ "capacity_per_worker": "queued" }),
            "capacity_per_worker",
            "queued",
        ),
        (
            json!({ "capacity_per_worker": "signal.undeclared" }),
            "capacity_per_worker",
            "signal.undeclared",
        ),
        (json!({ "headroom": -0.5 }), "headroom", "-0.5"),
        (json!({ "headroom": 1.0 }), "headroom", "1"),
        (json!({ "reopen": 0.0 }), "reopen", "0"),
        (json!({ "reopen": 1.5 }), "reopen", "1.5"),
    ];
    for (changed, field, value) in outside {
        let path = format!("admissions.held.load_limits[0].{field}");
        let document = listing(load_limit(changed.clone()));
        assert_eq!(refused_field(&document), bad(&path, value), "{changed}");
    }
    let at_the_edge = [
        json!({ "pool": "single" }),
        counted(json!({ "load.queued": -1.0 })),
        counted(json!({ "sent.tokens": 0.001 })),
        json!({ "capacity_per_worker": 0.001 }),
        json!({ "headroom": 0.0 }),
        json!({ "headroom": 0.99 }),
        json!({ "reopen": 1.0 }),
        json!({ "reopen": 0.01 }),
    ];
    for changed in at_the_edge {
        let document = listing(load_limit(changed.clone()));
        assert!(document.validate().is_ok(), "{changed}");
    }
    // The capacity left out is read as the key with nothing under it: the
    // document parses, and the validator tells the word.
    let mut lacking = least();
    let limit = lacking["load_limits"][0].as_object_mut();
    limit
        .expect("an object of fields")
        .remove("capacity_per_worker");
    let told = bad(
        "admissions.held.load_limits[0].capacity_per_worker",
        "unset",
    );
    assert_eq!(refused_field(&listing(lacking)), told);
    // No load limit counts the engine's own sends.
    let uncounted = listing(load_limit(json!({ "used": { "load.queued": 1.0 } })));
    let told = bad("admissions.held.load_limits", "no `sent.` term");
    assert_eq!(refused_field(&uncounted), told);
}

/// A report that grew stale closes a load limit's gate, so a load limit
/// that reads a load report needs the view's age limit, and a load limit
/// that reads a signal, in its sum or as its capacity, needs that signal's.
/// The check is of an admission's shape: it holds for one that no binding
/// names.
#[test]
fn a_load_limit_that_reads_a_report_needs_its_age_limit() {
    let under = |signals: Value, admissions: Value| -> PolicySpec {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "signals": signals,
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": admissions
        });
        serde_json::from_value(written).expect("a well-formed document")
    };
    let reads_load = load_limit(json!({ "used": { "load.queued": 1.0, "sent.requests": 1.0 } }));
    let no_limit = under(json!({}), json!({ "held": reads_load.clone() }));
    assert_eq!(
        refused_field(&no_limit),
        bad("view.max_report_age_ms", "unset")
    );
    assert!(listing(reads_load).validate().is_ok());
    let aged = json!({ "room": { "unit": "tokens", "max_age_ms": 4000 } });
    let ageless = json!({ "room": { "unit": "tokens" } });
    let reads = [
        json!({ "used": { "signal.room": 1.0, "sent.requests": 1.0 } }),
        json!({ "capacity_per_worker": "signal.room" }),
    ];
    for read in reads {
        let admissions = json!({ "held": load_limit(read.clone()) });
        let no_limit = under(ageless.clone(), admissions.clone());
        let told = bad("signals.room.max_age_ms", "unset");
        assert_eq!(refused_field(&no_limit), told, "{read}");
        assert!(under(aged.clone(), admissions).validate().is_ok(), "{read}");
    }
}

/// An empty list of limits holds no limit: it reads as the key left out,
/// and so does the key with nothing under it, down to the document's bytes
/// and its digest.
#[test]
fn an_empty_list_of_limits_reads_as_left_out() {
    let plain = listing(least());
    let digest = plain.digest().expect("a digest").to_string();
    let bytes = serde_json::to_string(&plain).expect("JSON");
    for written in [json!([]), Value::Null] {
        let empty = listing(admission(json!({ "rate_limits": written })));
        assert!(empty.validate().is_ok(), "{written}");
        assert!(empty.admissions["held"].rate_limits.is_empty(), "{written}");
        assert_eq!(empty.digest().expect("a digest").to_string(), digest);
        assert_eq!(serde_json::to_string(&empty).expect("JSON"), bytes);
    }
}

#[cfg(feature = "in-process")]
#[test]
fn shared_true_keeps_one_budget_for_every_tenant() {
    use crate::engine::{framework::limits::judge, Engine};

    let host = StageRegistry::builtin().stating_tenants();
    let build = |key: &str, value: Value| {
        let limit = json!({ key: value, "requests_per_minute": 1, "mode": "enforce" });
        let document = holding(json!({ "rate_limits": [limit] }));
        document.validate_in(&host, &[]).expect("a valid limit")
    };
    let refused = |engine: &Engine, tenant| {
        let admitted = engine.admitted().expect("an active admission");
        let (limits, enforces, _) = admitted.limited_of(0).expect("the binding's limits");
        judge(limits, enforces, tenant, 0, 0, |_| ()).is_some()
    };
    for (by, shared) in [("admission", true), ("tenant", false)] {
        let before = build("by", json!(by));
        assert!(!refused(&before, 1));
        let after = build("shared", json!(shared));
        after.succeed(&before);
        assert_eq!(after.asks_of_callers(), (!shared, false));
        assert!(refused(&after, 1));
        assert_eq!(refused(&after, 2), shared);
        assert_eq!(refused(&after, 0), shared);

        let changed = build("shared", json!(!shared));
        changed.succeed(&after);
        assert!(!refused(&changed, 1));
    }
}

#[cfg(feature = "in-process")]
#[test]
fn a_shared_limit_charges_cached_and_uncached_estimates_across_tenants() {
    use crate::engine::framework::limits::{judge_estimated, Held};

    let document = holding(json!({ "rate_limits": [{
        "shared": true, "mode": "enforce",
        "uncached_tokens_per_minute": 6, "cached_tokens_per_minute": 5
    }] }));
    let engine = document.validate().expect("a shared limit needs no tenant");
    let admitted = engine.admitted().expect("an active admission");
    assert!(admitted.takes_estimates());
    let (limits, _, _) = admitted.limited_of(0).expect("the binding's limits");
    let charge = |tenant, tokens, cached| {
        judge_estimated(limits, tenant, Held::of(tokens, cached), 0, |_| ())
    };
    assert_eq!(charge(1, 10, 4), Ok(1));
    assert!(charge(2, 1, 0).is_err(), "no uncached tokens remain");
    assert_eq!(charge(2, 1, 1), Ok(1), "one cached token remains");
    assert!(charge(3, 1, 1).is_err(), "no cached tokens remain");
}

#[test]
fn a_limit_refuses_two_scope_keys() {
    let read = serde_yaml::from_str::<AdmissionRateLimit>;
    let conflict = "cannot set both `shared` and `by`";
    for keys in [
        "shared: false\nby: tenant",
        "by: admission\nshared: true",
        "shared: true\nby: tenant",
        "by: admission\nshared: false",
    ] {
        let error = read(keys).expect_err("two scope keys").to_string();
        assert!(error.contains(conflict), "{keys} gave {error}");
    }
    for key in [
        "shared: false\nshared: true",
        "by: tenant\nby: admission",
        "shared: 1",
        "shared: admission",
        "shared: 'true'",
        "shared: null",
        "by: true",
        "by: null",
    ] {
        assert!(read(key).is_err(), "{key}");
    }
}

#[test]
fn a_limit_states_four_words_and_is_written_back_as_written() {
    let limits = json!([
        { "requests_per_minute": 600, "tokens_per_minute": 2_000_000, "mode": "enforce" },
        { "shared": true, "tokens_per_minute": 30_000_000 }
    ]);
    let both = listing(admission(json!({ "rate_limits": limits })));
    assert!(both.validate().is_ok());
    let alone = listing(json!({ "rate_limits": limits }));
    assert!(alone.validate().is_ok());
    let held = &alone.admissions["held"];
    assert!(held.load_limits.is_empty() && held.scheduler.is_none());
    assert_eq!(held.rate_limits.len(), 2);
    let (by_tenant, by_admission) = (&held.rate_limits[0], &held.rate_limits[1]);
    assert_eq!(by_tenant.by, RateLimitBy::Tenant);
    assert_eq!(by_tenant.requests_per_minute, Some(600));
    assert_eq!(by_tenant.tokens_per_minute, Some(2_000_000));
    assert_eq!(by_tenant.mode, AdmissionMode::Enforce);
    assert_eq!(by_admission.by, RateLimitBy::Admission);
    assert_eq!(by_admission.requests_per_minute, None);
    assert_eq!(by_admission.mode, AdmissionMode::CountOnly);
    let back = serde_json::to_value(held).expect("JSON");
    assert_eq!(back, json!({ "rate_limits": limits }));
    let written = json!({ "rate_limits": [
        { "by": "tenant", "requests_per_minute": 600, "tokens_per_minute": 2_000_000, "mode": "enforce" },
        { "by": "admission", "tokens_per_minute": 30_000_000, "mode": "count-only" }
    ]});
    let legacy = &listing(written).admissions["held"];
    assert_eq!(legacy, held);
    assert_eq!(serde_json::to_value(legacy).expect("JSON"), back);
    // A word no limit has is refused where the document is read.
    let unknown = json!({ "rate_limits": [{ "requests_per_minute": 1, "per": "tenant" }] });
    assert!(serde_json::from_value::<Admission>(unknown).is_err());
}

/// Each bound of a limit is the validator's: a fifth limit is refused at
/// the list, a limit with no amount at its place, and an amount of zero at
/// its own path. The largest amount is taken, and one above it is refused
/// where the document is read.
#[test]
fn each_bound_of_a_limit_is_held_at_its_path() {
    let limit = |written: Value| listing(json!({ "rate_limits": [written] }));
    let one = json!({ "by": "admission", "requests_per_minute": 1 });
    let four = listing(json!({ "rate_limits": vec![one.clone(); 4] }));
    assert!(four.validate().is_ok());
    let five = listing(json!({ "rate_limits": vec![one; 5] }));
    assert_eq!(
        refused_field(&five),
        bad("admissions.held.rate_limits", "5 rate limits")
    );
    for empty in [json!({}), json!({ "by": "admission", "mode": "enforce" })] {
        let told = bad("admissions.held.rate_limits[0]", "no amount");
        assert_eq!(refused_field(&limit(empty.clone())), told, "{empty}");
    }
    for amount in ["requests_per_minute", "tokens_per_minute"] {
        let zero = limit(json!({ "by": "admission", amount: 0 }));
        let path = format!("admissions.held.rate_limits[0].{amount}");
        assert_eq!(refused_field(&zero), bad(&path, "0"), "{amount}");
        let most = limit(json!({ "by": "admission", amount: u32::MAX }));
        assert!(most.validate().is_ok(), "{amount}");
        let over = json!({ "rate_limits": [{ amount: u64::from(u32::MAX) + 1 }] });
        assert!(
            serde_json::from_value::<Admission>(over).is_err(),
            "{amount}"
        );
    }
    // The second limit's fault is named at its own place.
    let second = listing(json!({ "rate_limits": [
        { "by": "admission", "tokens_per_minute": 1 },
        { "by": "admission", "tokens_per_minute": 0 }
    ]}));
    let told = bad("admissions.held.rate_limits[1].tokens_per_minute", "0");
    assert_eq!(refused_field(&second), told);
}

/// Omitting the 60-second default preserves the digest across both scope spellings.
#[test]
fn a_limits_seconds_of_burst_are_held_from_one_to_sixty_at_their_path() {
    // No binding names the admission: the word's shape is checked in every
    // build, also in one that runs no limit.
    let stating =
        |seconds: Value| json!({ "shared": true, "requests_per_minute": 600, "burst_s": seconds });
    let limit = |written: Value| listing(json!({ "rate_limits": [written] }));
    let none = limit(json!({ "by": "admission", "requests_per_minute": 600 }));
    assert!(none.validate().is_ok());
    let unstated = &none.admissions["held"].rate_limits[0];
    assert_eq!(unstated.burst_s, 60);
    for seconds in [1, 30, 59] {
        let taken = limit(stating(json!(seconds)));
        assert!(taken.validate().is_ok(), "{seconds}");
        let held = &taken.admissions["held"].rate_limits[0];
        assert_eq!(held.burst_s, seconds);
        let back = serde_json::to_value(held).expect("JSON");
        assert_eq!(back, stating(json!(seconds)), "{seconds}");
    }
    let sixty = limit(stating(json!(60)));
    assert!(sixty.validate().is_ok());
    assert_eq!(&sixty.admissions["held"].rate_limits[0], unstated);
    let bytes = |document: &PolicySpec| serde_json::to_string(document).expect("JSON");
    assert_eq!(bytes(&sixty), bytes(&none));
    let digest = |document: &PolicySpec| document.digest().expect("a digest").to_string();
    assert_eq!(digest(&sixty), digest(&none));

    let path = "admissions.held.rate_limits[0].burst_s";
    for outside in [0, 61, 300, u32::MAX] {
        let refused = limit(stating(json!(outside)));
        let told = bad(path, &outside.to_string());
        assert_eq!(refused_field(&refused), told, "{outside}");
        // The refusal says the word and what the word is held to.
        let said = refusal(&refused).to_string();
        let held_to = "a whole number of seconds from 1 to 60";
        assert!(said.contains(path) && said.contains(held_to), "{said}");
    }
    let no_count = [
        json!(u64::from(u32::MAX) + 1),
        json!(-1),
        json!(1.5),
        json!("1"),
    ];
    for unread in no_count {
        let written = json!({ "rate_limits": [stating(unread.clone())] });
        assert!(
            serde_json::from_value::<Admission>(written).is_err(),
            "{unread}"
        );
    }
    // The second limit's fault is named at its own place.
    let second = holding(json!({ "rate_limits": [stating(json!(1)), stating(json!(0))] }));
    let told = bad("admissions.held.rate_limits[1].burst_s", "0");
    assert_eq!(refused_field(&second), told);
}

/// The six amounts keep the order used for refusals.
#[test]
fn a_limit_states_a_budget_for_each_kind_of_token() {
    let limits = json!([
        {
            "requests_per_minute": 600,
            "uncached_tokens_per_minute": 3_000_000,
            "cached_tokens_per_minute": 30_000_000,
            "output_tokens_per_minute": 400_000,
            "input_tokens_per_minute": 20_000_000,
            "mode": "enforce"
        },
        { "shared": true, "output_tokens_per_minute": 9 },
        {
            "shared": true, "requests_per_minute": 1, "tokens_per_minute": 2,
            "output_tokens_per_minute": 3, "uncached_tokens_per_minute": 4,
            "cached_tokens_per_minute": 5, "input_tokens_per_minute": 6
        }
    ]);
    let alone = listing(json!({ "rate_limits": limits }));
    assert!(alone.validate().is_ok());
    let held = &alone.admissions["held"];
    let (by_tenant, by_admission) = (&held.rate_limits[0], &held.rate_limits[1]);
    assert_eq!(by_tenant.uncached_tokens_per_minute, Some(3_000_000));
    assert_eq!(by_tenant.cached_tokens_per_minute, Some(30_000_000));
    assert_eq!(by_tenant.output_tokens_per_minute, Some(400_000));
    assert_eq!(by_tenant.input_tokens_per_minute, Some(20_000_000));
    assert_eq!(by_tenant.tokens_per_minute, None);
    assert_eq!(by_admission.output_tokens_per_minute, Some(9));
    assert_eq!(
        held.rate_limits[2].amounts().map(|(_, amount)| amount),
        [Some(1), Some(2), Some(3), Some(4), Some(5), Some(6)]
    );
    assert!(by_tenant.counts_tokens() && by_admission.counts_tokens());
    let of_requests: AdmissionRateLimit =
        serde_json::from_value(json!({ "requests_per_minute": 1 })).expect("a limit");
    assert!(!of_requests.counts_tokens());
    let back = serde_json::to_value(held).expect("JSON");
    assert_eq!(back, json!({ "rate_limits": limits }));

    let limit = |written: Value| listing(json!({ "rate_limits": [written] }));
    for amount in [
        "uncached_tokens_per_minute",
        "cached_tokens_per_minute",
        "output_tokens_per_minute",
        "input_tokens_per_minute",
    ] {
        let zero = limit(json!({ "by": "admission", amount: 0 }));
        let path = format!("admissions.held.rate_limits[0].{amount}");
        assert_eq!(refused_field(&zero), bad(&path, "0"), "{amount}");
        let most = limit(json!({ "by": "admission", amount: u32::MAX }));
        assert!(most.validate().is_ok(), "{amount}");
        let over = json!({ "rate_limits": [{ amount: u64::from(u32::MAX) + 1 }] });
        assert!(
            serde_json::from_value::<Admission>(over).is_err(),
            "{amount}"
        );
    }
}

/// A kind's budget of a limit that is on is counted where the engine over
/// worker lists is built. In `enforce` it is held to the rule of every
/// amount: one that the admission's `share`, written as a number, brings
/// under 1 is told at the limit's `mode`. A host whose requests are made
/// of frames counts it too:
/// the end that states a request's tokens corrects each kind there. A
/// limit with no kind is counted there as it was.
#[test]
fn a_kinds_budget_of_an_admission_that_is_on_is_counted_or_told_what_lacks() {
    let on = |share: f64, limits: &Value| holding(json!({ "share": share, "rate_limits": limits }));
    let refused = |document: &PolicySpec, catalog: &StageRegistry| {
        let checked = document.validate_in(catalog, &[]);
        checked.expect_err("a refused document")
    };
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    let limits = json!([
        { "by": "admission", "requests_per_minute": 600 },
        {
            "by": "admission",
            "tokens_per_minute": 1000,
            "cached_tokens_per_minute": 9,
            "output_tokens_per_minute": 50,
            "mode": "enforce"
        }
    ]);
    let stock = StageRegistry::builtin();
    #[cfg(feature = "in-process")]
    assert!(on(1.0, &limits).validate_in(&stock, &[]).is_ok());
    // At a tenth of the share nine cached tokens are under one.
    let told = lacks("admissions.held.rate_limits[1].mode", ENFORCED_UNDER_ONE);
    assert_eq!(refused(&on(0.1, &limits), &stock), told);
    #[cfg(feature = "controller")]
    {
        let frames = StageRegistry::builtin().stating_places_by_frames();
        let plain = json!([{ "by": "admission", "tokens_per_minute": 1000 }]);
        for written in [&limits, &plain] {
            assert!(on(1.0, written).validate_in(&frames, &[]).is_ok());
        }
    }
    // An admission that is off states a kind under any host.
    assert!(listing(json!({ "rate_limits": limits })).validate().is_ok());
}

/// Each host trues up a request with an item to encode at the end of its
/// pair's decode, so each takes a kind's budget in an admission that is on
/// and that a binding of the plan `epd` names, beside a binding of another
/// plan too: a host's own process, and a host whose requests are made of
/// frames. A limit with no kind is counted under such a binding as it was.
///
/// An admission that bindings of other plans alone name states a kind
/// under each host too: the good end of a pair's decode corrects each
/// kind.
#[cfg(feature = "in-process")]
#[test]
fn a_kinds_budget_under_an_epd_binding_is_counted_under_each_host() {
    let stock = StageRegistry::builtin();
    #[cfg(feature = "controller")]
    let frames = StageRegistry::builtin().stating_places_by_frames();
    let by_kind = json!([
        { "by": "admission", "requests_per_minute": 600 },
        { "by": "admission", "output_tokens_per_minute": 50 }
    ]);
    let held = |limits: &Value| json!({ "held": { "rate_limits": limits } });
    let epd = json!({
        "match": { "model": "m" },
        "plan": "epd",
        "profile": { "encode": "p", "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let pair = json!({
        "match": { "model": "n" },
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let single = json!({ "profile": "p", "admission": "held" });
    let plain = json!([{ "by": "admission", "tokens_per_minute": 1000 }]);
    // Under an `epd` binding, then under bindings of other plans alone.
    for bindings in [
        json!([epd]),
        json!([epd, single]),
        json!([pair, epd]),
        json!([pair, epd, single]),
        json!([pair]),
        json!([pair, single]),
    ] {
        for limits in [&by_kind, &plain] {
            let written = document(held(limits), bindings.clone());
            let own = written.validate_in(&stock, &[]);
            assert!(own.is_ok(), "{bindings} under {limits}: {:?}", own.err());
            #[cfg(feature = "controller")]
            {
                let served = written.validate_in(&frames, &[]);
                assert!(
                    served.is_ok(),
                    "{bindings} under {limits}: {:?}",
                    served.err()
                );
            }
        }
    }
    // An admission that no binding names is off: it states a kind beside
    // such a binding too.
    let off = json!({ "held": { "rate_limits": by_kind } });
    let unnamed = |mut binding: Value| {
        let fields = binding.as_object_mut().expect("a binding's fields");
        fields.remove("admission");
        binding
    };
    let beside = document(off, json!([unnamed(epd), unnamed(single)]));
    assert!(beside.validate().is_ok());
}

/// An admission states load limits, rate limits or both. With no load limit
/// the hold's rules fall away: it states no scheduler, and no load limit
/// names a `sent.` term. An admission that no binding names may state
/// neither, and one that a binding names with neither is refused by its
/// name.
#[test]
fn an_admission_states_load_limits_rate_limits_or_both() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    for written in [
        json!({ "rate_limits": limits }),
        admission(json!({ "rate_limits": limits })),
        json!({ "share": 0.5, "rate_limits": limits }),
        json!({}),
    ] {
        assert!(listing(written.clone()).validate().is_ok(), "{written}");
    }
    let bare = holding(json!({}));
    let told = bad(
        "admissions.held",
        "on, with no load limit and no rate limit",
    );
    assert_eq!(refused_field(&bare), told);
    // The share is held to its range with no load limit too.
    let none = listing(json!({ "share": 1.5, "rate_limits": [{ "requests_per_minute": 1 }] }));
    assert_eq!(refused_field(&none), bad("admissions.held.share", "1.5"));
}

/// A load limit and a scheduler come together. A scheduler says nothing in
/// an admission with no load limit: it is refused where it is written,
/// whatever it states, beside a rate limit or with no limit at all. And an
/// admission with a load limit that states no scheduler is refused at the
/// scheduler's path.
#[test]
fn a_load_limit_and_a_scheduler_come_together() {
    let alone = |scheduler: Value| {
        listing(json!({
            "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }],
            "scheduler": scheduler
        }))
    };
    let path = "admissions.held.scheduler";
    for scheduler in [
        least()["scheduler"].clone(),
        json!({ "mode": "enforce" }),
        json!({ "mode": "count-only" }),
        json!({}),
    ] {
        let refused = refusal(&alone(scheduler.clone()));
        assert_eq!(refused.field_path(), path, "{scheduler}");
        let words = refused.to_string();
        assert!(words.contains("the admission states none"), "{words}");
    }
    // An admission with no limit either is held to the same word.
    let empty = listing(json!({ "scheduler": least()["scheduler"] }));
    assert_eq!(refusal(&empty).field_path(), path);
    // The key with nothing under it reads as the key left out.
    assert!(alone(Value::Null).validate().is_ok());
    // A load limit with no scheduler.
    let mut bare = least();
    let fields = bare.as_object_mut().expect("an object of fields");
    fields.remove("scheduler");
    let bare = listing(bare);
    assert_eq!(refused_field(&bare), bad(path, "unset"));
    let words = refusal(&bare).to_string();
    let states = "an admission with a load limit states one";
    assert!(words.contains(states), "{words}");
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
    // A load limit's old word, beside its new one and alone.
    let path = "admissions.held.load_limits[0].capacity";
    let beside = listing(load_limit(json!({ "capacity": 4 })));
    assert_eq!(refused_field(&beside), bad(path, "4"));
    let mut alone = least();
    alone["load_limits"] = json!([{ "used": { "sent.requests": 1.0 }, "capacity": 4 }]);
    let alone = listing(alone);
    assert_eq!(refused_field(&alone), bad(path, "4"));
    let words = refusal(&alone).to_string();
    assert!(words.contains("`capacity_per_worker`"), "{words}");
    let printed = serde_json::to_string(&alone).expect("JSON");
    let copy: PolicySpec = serde_json::from_str(&printed).expect("a well-formed copy");
    assert_eq!(refused_field(&copy), bad(path, "4"), "{printed}");
    // The first of several, in the order the old layout listed them.
    let several = admission(json!({ "bands": [], "queue_size": 8 }));
    let told = bad("admissions.held.queue_size", "8");
    assert_eq!(refused_field(&listing(several)), told);
    // An old word inside a queue is a word no queue has: the reader
    // refuses it as any unknown one.
    let inside = queued(json!({ "queue_size": 8 }));
    assert!(serde_json::from_value::<Admission>(inside).is_err());
}

/// An admission of the old layout with a load limit wrote its cap, its
/// longest wait and its retry range: none had a default. It wrote no range
/// of bands where it held the bands under 0, the old default. So every such
/// admission meets the cap's refusal, and that sentence names the priority
/// that holds the old bands. It names it every time, beside the new
/// layout's words too: an old range is refused ahead of the cap, so no
/// document that meets the cap's refusal still writes one. A queue that
/// writes the named priority holds the bands under 0, as before. A queue
/// that leaves its priority out holds band 0 and every band above it too.
#[test]
fn the_old_caps_refusal_names_the_priority_that_holds_the_old_bands() {
    let old = json!({
        "load_limits": [{ "used": { "sent.requests": 1.0 }, "capacity": 4 }],
        "queue_size": 8,
        "queue_timeout_ms": 1000,
        "retry_after_s": { "min": 1, "max": 2 }
    });
    let told = "admissions.held.queue_size = 8 is not left out: a queue under `scheduler.queues` \
                states its `size` and holds its `priority` and every number under it, every \
                priority where it states none; an admission of the old layout that wrote no \
                `priority` held the bands under 0, and its queue writes `priority: -1`; the cap \
                over all queues is `scheduler.size`";
    let beside = admission(json!({ "queue_size": 8 }));
    for document in [listing(old), listing(beside)] {
        assert_eq!(refusal(&document).to_string(), told);
    }
    // The priority between the sentence's ticks, as a queue writes it.
    let named = "priority: -1";
    assert!(told.contains(&format!("`{named}`")), "{told}");
    let queue = |priority: &str| -> AdmissionQueue {
        let written = format!("{{ {priority}size: 8, timeout_ms: 1000 }}");
        serde_yaml::from_str(&written).expect("a well-formed queue")
    };
    let bands = |queue: AdmissionQueue| bands_of(std::slice::from_ref(&queue), &queue);
    assert_eq!(bands(queue(&format!("{named}, "))), (i32::MIN, -1));
    assert_eq!(bands(queue("")), (i32::MIN, i32::MAX));
}

/// An unbound per-tenant limit needs no tenant information from its host.
#[test]
fn an_admission_of_rate_limits_alone_that_a_binding_names_is_on() {
    let stock = StageRegistry::builtin();
    let told = SpecError::NotInBuild {
        path: "admissions.held.rate_limits[0].shared".to_owned(),
        what: BY_TENANT_WITH_NO_TENANT,
    };
    for limit in [
        json!({ "tokens_per_minute": 2_000_000 }),
        json!({ "shared": false, "tokens_per_minute": 2_000_000 }),
        json!({ "by": "tenant", "tokens_per_minute": 2_000_000 }),
    ] {
        let limits = json!({ "rate_limits": [limit] });
        let named = holding(limits.clone()).validate_in(&stock, &[]);
        assert_eq!(named.expect_err("a refused document"), told, "{limit}");
        assert!(listing(limits).validate_in(&stock, &[]).is_ok(), "{limit}");
    }
}

/// A shared limit needs no tenant information, even in enforce mode.
#[test]
fn a_limit_of_an_admission_that_is_on_is_counted_or_told_what_lacks() {
    let on = |limits: Value| holding(json!({ "rate_limits": limits }));
    let refused = |document: &PolicySpec, catalog: &StageRegistry| {
        let checked = document.validate_in(catalog, &[]);
        checked.expect_err("a refused document")
    };
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    let by_admission = on(json!([{ "shared": true, "requests_per_minute": 600 }]));
    let by_tenant = on(json!([
        { "by": "admission", "requests_per_minute": 600 },
        { "tokens_per_minute": 2_000_000 }
    ]));
    // The stock catalog states no band and no tenant.
    let stock = StageRegistry::builtin();
    #[cfg(not(feature = "in-process"))]
    let uncounted = || lacks("admissions.held.rate_limits", LIMIT_ON);
    #[cfg(feature = "in-process")]
    assert!(by_admission.validate_in(&stock, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&by_admission, &stock), uncounted());
    let unstated = lacks(
        "admissions.held.rate_limits[1].shared",
        BY_TENANT_WITH_NO_TENANT,
    );
    assert_eq!(refused(&by_tenant, &stock), unstated);
    let tenants = || StageRegistry::builtin().stating_tenants();
    #[cfg(feature = "in-process")]
    assert!(by_tenant.validate_in(&tenants(), &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&by_tenant, &tenants()), uncounted());
    // A host that reads no `share` counts a limit too, as the standalone
    // controller does.
    let served = tenants().reading_no_share();
    for limited in [&by_admission, &by_tenant] {
        #[cfg(feature = "in-process")]
        assert!(limited.validate_in(&served, &[]).is_ok());
        #[cfg(not(feature = "in-process"))]
        assert_eq!(refused(limited, &served), uncounted());
    }
    // A limit in `enforce` is taken as one in `count-only` is, under either
    // host.
    let enforced = |share: f64| {
        let limits = json!([
            { "by": "admission", "requests_per_minute": 600 },
            { "by": "admission", "tokens_per_minute": 9, "mode": "enforce" },
            { "by": "admission", "requests_per_minute": 2, "mode": "enforce" }
        ]);
        holding(json!({ "share": share, "rate_limits": limits }))
    };
    #[cfg(feature = "in-process")]
    assert!(enforced(1.0).validate_in(&stock, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&enforced(1.0), &stock), uncounted());
    #[cfg(feature = "in-process")]
    assert!(enforced(1.0).validate_in(&served, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&enforced(1.0), &served), uncounted());
    // At a share of a half, two requests are one and nine tokens are four
    // and a half: taken. At a share of a tenth nine tokens are under one:
    // that limit is told so at its own `mode` under either host, the first
    // of them where two are: a host that reads no `share` keeps that
    // refusal. A limit in `count-only` of such an amount is counted.
    #[cfg(feature = "in-process")]
    assert!(enforced(0.5).validate_in(&stock, &[]).is_ok());
    let told = lacks("admissions.held.rate_limits[1].mode", ENFORCED_UNDER_ONE);
    assert_eq!(refused(&enforced(0.1), &stock), told);
    assert_eq!(refused(&enforced(0.1), &served), told);
    let in_count_only = holding(json!({
        "share": 0.1,
        "rate_limits": [{ "by": "admission", "requests_per_minute": 2 }],
    }));
    #[cfg(feature = "in-process")]
    assert!(in_count_only.validate_in(&stock, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&in_count_only, &stock), uncounted());
    // An admission that is off states a limit by tenant under either host.
    let off = listing(json!({ "rate_limits": [{ "tokens_per_minute": 2_000_000 }] }));
    assert!(off.validate().is_ok());
    // With a load limit the hold's own words come first, then the rate limit's.
    let held = |catalog: &StageRegistry| {
        let limits = json!([{ "by": "admission", "requests_per_minute": 1 }]);
        let both = admission(json!({ "rate_limits": limits }));
        refused(&holding(both), catalog)
    };
    let banded = lacks("admissions.held", ON_WITH_NO_BANDS);
    assert_eq!(held(&stock), banded);
    let bands = || StageRegistry::builtin().stating_priorities();
    #[cfg(not(feature = "in-process"))]
    assert_eq!(held(&bands()), uncounted());
    #[cfg(feature = "in-process")]
    {
        let limits = json!([{ "by": "admission", "requests_per_minute": 1 }]);
        let both = holding(admission(json!({ "rate_limits": limits })));
        assert!(both.validate_in(&bands(), &[]).is_ok());
        // A host that reads no `share` takes the rate limit beside the load
        // limit too.
        assert!(both.validate_in(&bands().reading_no_share(), &[]).is_ok());
    }
    // A fault of shape outranks what the build lacks.
    let misshapen = on(json!([{ "by": "admission" }]));
    let told = bad("admissions.held.rate_limits[0]", "no amount");
    assert_eq!(refused_field(&misshapen), told);
}

/// An admission with no load limit keeps no order: two of them stand among the
/// bindings of one model and one plan, and one stands beside a hold. The
/// profiles of its bindings may keep two tallies of sends. An admission
/// with a load limit and a rate limit keeps its order, as any hold does.
#[test]
fn an_admission_with_no_load_limit_keeps_no_order() {
    let limit = json!({ "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }] });
    let limited = admission(json!({ "rate_limits": limit["rate_limits"] }));
    let listed = json!({ "first": limit, "second": limit, "held": least(), "both": limited });
    let bound = |matcher: Value, admission: &str| json!({ "match": matcher, "profile": "p", "admission": admission });
    let small = |admission: &str| {
        let matcher = json!({ "model": "m", "prompt_tokens": { "max": 100 } });
        bound(matcher, admission)
    };
    let rest = |admission: &str| bound(json!({ "model": "m" }), admission);
    // Each admission is on, since a binding names it: a hold asks its host
    // for a request's band.
    let host = banded_host();
    for (earlier, later) in [("first", "second"), ("held", "second"), ("first", "both")] {
        let two = document(listed.clone(), json!([small(earlier), rest(later)]));
        assert!(taken_where_built(&two, &host), "{earlier} and {later}");
    }
    let holds = document(listed, json!([small("held"), rest("both")]));
    let apart = SpecError::NotAlikeInBuild {
        path: "bindings[1].admission".to_owned(),
        what: SECOND_ADMISSION,
        other: 0,
    };
    refused_where_built(&holds, &host, &apart);
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "p": { "score": ["least-load"], "pick": "best", "sent_ttl_ms": 2000 },
            "q": { "score": ["least-load"], "pick": "best", "sent_ttl_ms": 3000 }
        },
        "admissions": { "first": limit },
        "bindings": [
            {
                "match": { "model": "m", "prompt_tokens": { "max": 100 } },
                "profile": "p",
                "admission": "first"
            },
            { "match": { "model": "m" }, "profile": "q", "admission": "first" }
        ]
    });
    let tallies: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    assert!(taken_where_built(&tallies, &StageRegistry::builtin()));
}

/// One admission with no load limit can span bindings with different worker labels.
#[cfg(feature = "in-process")]
#[test]
fn the_bindings_of_an_admission_with_no_load_limit_state_other_labels() {
    let catalog = StageRegistry::builtin().holding_labels();
    let limit = json!({ "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }] });
    let written = json!({
        "apiVersion": "smg.policy/v1",
        "view": { "labels": ["tier", "zone"] },
        "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
        "admissions": { "first": limit },
        "bindings": [
            {
                "match": { "model": "m", "prompt_tokens": { "max": 100 } },
                "labels": ["tier"],
                "profile": "p",
                "admission": "first"
            },
            { "match": { "model": "m" }, "labels": ["zone"], "profile": "p", "admission": "first" }
        ]
    });
    let labelled: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    assert!(labelled.validate_in(&catalog, &[]).is_ok());
}

/// A document lists at most sixteen admissions. Their names follow the rules for
/// signal names. Each binding can name a listed admission.
#[test]
fn the_section_lists_sixteen_admissions_each_named_as_a_signal() {
    let listed = |count: usize| {
        let admissions = (0..count).map(|n| (format!("a{n}"), least()));
        let admissions: serde_json::Map<String, Value> = admissions.collect();
        document(Value::Object(admissions), json!([{ "profile": "p" }]))
    };
    assert!(listed(MAX_ADMISSIONS).validate().is_ok());
    assert_eq!(
        refusal(&listed(MAX_ADMISSIONS + 1)),
        SpecError::TooManyListed {
            path: "admissions",
            count: 17,
            max: 16,
        }
    );
    for name in ["Held", "1st", "a-b", ""] {
        let mut admissions = serde_json::Map::new();
        admissions.insert(name.to_owned(), least());
        let misnamed = document(Value::Object(admissions), json!([{ "profile": "p" }]));
        assert_eq!(refused_field(&misnamed), bad("admissions", name), "{name}");
    }
    let named = holding(least());
    assert_eq!(named.bindings[0].admission.as_deref(), Some("held"));
    assert!(taken_where_built(&named, &banded_host()));
    for name in ["other", ""] {
        let mut unlisted = named.clone();
        unlisted.bindings[0].admission = Some(name.to_owned());
        let told = bad("bindings[0].admission", &format!("{name:?}"));
        assert_eq!(refused_field(&unlisted), told, "{name}");
    }
    let binding = r#"{"profile":"p","admission":5}"#;
    let unread = serde_json::from_str::<BindingSpec>(binding).expect_err("a name is required");
    assert!(unread.to_string().contains("expected a string"), "{unread}");
}

/// A load limit reads a side of the plan of each binding that names its
/// admission: a pair's load limits name its sides, and a load limit that
/// names no pool reads the one side of `single`.
#[test]
fn a_load_limit_reads_a_side_of_each_plan_that_names_its_admission() {
    let pair = json!({
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let single = json!({ "profile": "p", "admission": "held" });
    let two_sides = admission(json!({ "load_limits": [
        { "pool": "prefill", "used": { "sent.tokens": 1.0 }, "capacity_per_worker": 200_000.0 },
        { "pool": "decode", "used": { "load.active_kv_permille": 1.0 }, "capacity_per_worker": 750.0 }
    ]}));
    let of_a_pair = document(json!({ "held": two_sides.clone() }), json!([pair.clone()]));
    assert!(taken_where_built(&of_a_pair, &banded_host()));
    let lacks = document(json!({ "held": two_sides }), json!([single]));
    let told = "\"held\", whose load_limits[0] reads the prefill pool";
    assert_eq!(refused_field(&lacks), bad("bindings[0].admission", told));
    let unnamed = document(json!({ "held": least() }), json!([pair]));
    let told = "\"held\", whose load_limits[0] names no pool";
    assert_eq!(refused_field(&unnamed), bad("bindings[0].admission", told));
}

/// The bindings of one plan that take requests of one model name one
/// admission among them: each names it, or names none. Two names are
/// refused at the later binding, with the earlier binding's position.
#[test]
fn the_bindings_of_one_plan_name_one_admission_among_them() {
    let two = json!({ "first": least(), "second": least() });
    let bound = |matcher: Value, admission: Value| json!({ "match": matcher, "profile": "p", "admission": admission });
    let small = bound(
        json!({ "model": "m", "prompt_tokens": { "max": 100 } }),
        json!("first"),
    );
    let rest = |admission: Value| bound(json!({ "model": "m" }), admission);
    let apart = SpecError::NotAlikeInBuild {
        path: "bindings[1].admission".to_owned(),
        what: SECOND_ADMISSION,
        other: 0,
    };
    // Each admission is on, since a binding names it: a hold asks its host
    // for a request's band, and what a host lacks is told ahead of what
    // two bindings state apart.
    let host = banded_host();
    let both = document(two.clone(), json!([small.clone(), rest(json!("second"))]));
    refused_where_built(&both, &host, &apart);
    let one = document(two.clone(), json!([small.clone(), rest(json!("first"))]));
    assert!(taken_where_built(&one, &banded_host()));
    let none = document(two.clone(), json!([small, rest(Value::Null)]));
    assert!(taken_where_built(&none, &banded_host()));
    // The binding of `m` asks nothing: the one of every model takes no
    // request of `m`.
    let own = bound(json!({ "model": "m" }), json!("first"));
    let any = bound(json!({ "model": "*" }), json!("second"));
    let apart_by_model = document(two, json!([own, any]));
    assert!(taken_where_built(&apart_by_model, &banded_host()));
}

/// One model with a pair binding and a single binding: each names its own
/// admission, or the single one names none. The rule of one admission is
/// over the bindings of one plan.
#[test]
fn a_pair_binding_and_a_single_binding_of_one_model_each_name_their_own() {
    let admissions = json!({
        "pairs": admission(json!({ "load_limits": [
            { "pool": "prefill", "used": { "sent.tokens": 1.0 }, "capacity_per_worker": 200_000.0 }
        ]})),
        "singles": least()
    });
    let pair = json!({
        "match": { "model": "m" },
        "plan": "pd-pair",
        "profile": { "prefill": "p", "decode": "d" },
        "admission": "pairs"
    });
    for own in [json!("singles"), Value::Null] {
        let single = json!({ "match": { "model": "m" }, "profile": "p", "admission": own });
        let document = document(admissions.clone(), json!([pair.clone(), single]));
        assert!(taken_where_built(&document, &banded_host()), "{own}");
    }
}

/// The bindings of one admission that take requests of one model keep one
/// tally of sends on each side: profiles that state another `sent_ttl_ms`
/// are refused at the later binding.
#[test]
fn the_profiles_of_one_admission_keep_one_tally_a_side() {
    let under = |later_ttl: Value| -> PolicySpec {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "profiles": {
                "p": { "score": ["least-load"], "pick": "best", "sent_ttl_ms": 2000 },
                "q": { "score": ["least-load"], "pick": "best", "sent_ttl_ms": later_ttl }
            },
            "admissions": { "held": least() },
            "bindings": [
                {
                    "match": { "model": "m", "prompt_tokens": { "max": 100 } },
                    "profile": "p",
                    "admission": "held"
                },
                { "match": { "model": "m" }, "profile": "q", "admission": "held" }
            ]
        });
        serde_json::from_value(written).expect("a well-formed document")
    };
    let host = banded_host();
    assert!(taken_where_built(&under(json!(2000)), &host));
    // The admission is on, since a binding names it, and the engine over
    // worker lists keeps one count of sends a side for it: a second one is
    // told at the later binding. A build without that engine runs no
    // admission, and says that first.
    let refused = under(json!(3000)).validate_in(&host, &[]);
    let refused = refused.expect_err("a refused document");
    if cfg!(feature = "in-process") {
        assert_eq!(refused.field_path(), "bindings[1].admission");
        assert!(refused.to_string().contains("`sent_ttl_ms`"), "{refused}");
    } else {
        assert!(matches!(refused, SpecError::NotInBuild { .. }), "{refused}");
    }
}

/// Two bindings of a plan of several sides that take requests of one
/// model may list other labels: each of a pair's decisions holds its
/// sides to the labels of its request's own binding, and an encode
/// request's holds its three lists to them. Beside an admission that is
/// on they may not: the bindings of one admission read the same workers,
/// under either plan as under one profile, and the later one is refused
/// at its `admission`.
#[cfg(feature = "in-process")]
#[test]
fn the_pair_bindings_of_one_admission_state_the_same_labels() {
    let catalog = banded_host().holding_labels();
    let under = |plan: &str, admission: Option<&str>, later: &str| -> PolicySpec {
        let pair = |matcher: Value, label: &str| {
            let mut binding = json!({
                "match": matcher,
                "labels": [label],
                "plan": plan,
                "profile": { "prefill": "p", "decode": "d" }
            });
            if plan == "epd" {
                binding["profile"]["encode"] = json!("p");
            }
            if let Some(name) = admission {
                binding["admission"] = json!(name);
            }
            binding
        };
        let sized = json!({ "model": "m", "prompt_tokens": { "max": 100 } });
        let rest = json!({ "model": "m" });
        // A pair's admission reads a side of its plan: the prefills here.
        let admissions = match admission {
            Some(name) => json!({ name: load_limit(json!({ "pool": "prefill" })) }),
            None => json!({}),
        };
        let mut written = document(admissions, json!([pair(sized, "tier"), pair(rest, later)]));
        written.view.labels = vec!["tier".to_owned(), "zone".to_owned()];
        written
    };
    let refused = |document: PolicySpec| document.validate_in(&catalog, &[]).err();
    for plan in ["pd-pair", "epd"] {
        assert_eq!(refused(under(plan, None, "zone")), None, "{plan}");
        assert_eq!(refused(under(plan, Some("held"), "tier")), None, "{plan}");
        let other = refused(under(plan, Some("held"), "zone"));
        let labels = SpecError::NotAlikeInBuild {
            path: "bindings[1].admission".to_owned(),
            what: OTHER_LABELS,
            other: 0,
        };
        assert_eq!(other, Some(labels), "{plan}");
    }
}

/// The bindings of one admission that take requests of one model state
/// the same `labels`: they read the same workers. The labels are a
/// set, so the order they are listed in says nothing.
#[cfg(feature = "in-process")]
#[test]
fn the_bindings_of_one_admission_state_the_same_labels() {
    let catalog = banded_host().holding_labels();
    let under = |first: &[&str], later: &[&str]| -> PolicySpec {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": { "labels": ["tier", "zone"] },
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": { "held": least() },
            "bindings": [
                {
                    "match": { "model": "m", "prompt_tokens": { "max": 100 } },
                    "labels": first,
                    "profile": "p",
                    "admission": "held"
                },
                { "match": { "model": "m" }, "labels": later, "profile": "p", "admission": "held" }
            ]
        });
        serde_json::from_value(written).expect("a well-formed document")
    };
    assert!(under(&["tier"], &["tier"])
        .validate_in(&catalog, &[])
        .is_ok());
    assert!(under(&["tier", "zone"], &["zone", "tier"])
        .validate_in(&catalog, &[])
        .is_ok());
    assert_eq!(
        under(&["tier"], &["zone"])
            .validate_in(&catalog, &[])
            .expect_err("refused"),
        SpecError::NotAlikeInBuild {
            path: "bindings[1].admission".to_owned(),
            what: OTHER_LABELS,
            other: 0,
        }
    );
}

/// A load limit takes one name more than a stage's rule does,
/// `sent.uncached_tokens`: the tokens of the side's sends that their
/// workers still have to prefill. It is a `sent.` term: a load limit that
/// names it alone counts the engine's own sends, and its coefficient is
/// held as theirs. The name is taken where the host's engine sizes a held
/// request by its estimate, the engine over worker lists: on a load limit
/// of the `single` side, in a host's own process and in a host that reads
/// no `share`, as the standalone service is, and on one of either side of
/// a pair where bindings of the plans `pd-pair` and `epd` alone name its
/// admission and the host's requests are not made of frames: a request
/// with an item to encode is sized as its pair is. Everywhere else it is
/// refused as any name that a load limit does not know, at the same path
/// and in the same kind: on a load limit of the encoders, on one of a
/// pair's side in an admission that a binding of the plan `single` names
/// or in a host whose requests are made of frames, as the standalone
/// service's are, and in a build without that engine. The reason says
/// which load limit takes the name.
#[test]
fn a_load_limit_of_the_single_side_or_of_a_pairs_names_the_tokens_left_to_prefill() {
    let named = |pool: Option<&str>, coefficient: f64| {
        let mut changed = json!({ "used": { "sent.uncached_tokens": coefficient } });
        if let Some(pool) = pool {
            changed["pool"] = json!(pool);
        }
        load_limit(changed)
    };
    let single = |pool: Option<&str>, coefficient: f64| holding(named(pool, coefficient));
    // One binding of `plan` that names the admission `held`.
    let binding = |plan: &str| {
        let mut binding = json!({
            "plan": plan,
            "profile": { "prefill": "p", "decode": "d" },
            "admission": "held"
        });
        if plan == "epd" {
            binding["profile"]["encode"] = json!("p");
        }
        binding
    };
    // The bindings `bindings`, whose admission's one load limit reads `pool`.
    let bound =
        |pool: &str, bindings: Value| document(json!({ "held": named(Some(pool), 1.0) }), bindings);
    let paired = |plan: &str, pool: &str| bound(pool, json!([binding(plan)]));
    // The admission of a binding of `plan` that a binding of the plan
    // `single` names too, for another model.
    let mixed = |plan: &str, pool: &str| {
        let alone = json!({ "match": { "model": "solo" }, "profile": "p", "admission": "held" });
        bound(pool, json!([alone, binding(plan)]))
    };
    let unknown = bad(
        "admissions.held.load_limits[0].used",
        "sent.uncached_tokens",
    );
    for side in ["prefill", "decode", "encode"] {
        assert_eq!(refused_field(&single(Some(side), 1.0)), unknown, "{side}");
    }
    for plan in ["pd-pair", "epd"] {
        for side in ["prefill", "decode"] {
            let refused = refused_field(&mixed(plan, side));
            assert_eq!(refused, unknown, "{plan}, {side}, mixed");
        }
        // No count takes an encoder's send.
        let refused = refused_field(&paired(plan, "encode"));
        assert_eq!(refused, unknown, "{plan}, encode");
    }
    let said = paired("epd", "encode").validate().expect_err("refused");
    let said = said.to_string();
    assert!(said.contains("a load limit of the `single` side"), "{said}");
    #[cfg(not(feature = "in-process"))]
    {
        assert_eq!(refused_field(&single(None, 1.0)), unknown);
        for (plan, side) in [
            ("pd-pair", "prefill"),
            ("pd-pair", "decode"),
            ("epd", "prefill"),
            ("epd", "decode"),
        ] {
            let refused = refused_field(&paired(plan, side));
            assert_eq!(refused, unknown, "{plan}, {side}");
        }
    }
    #[cfg(feature = "in-process")]
    {
        // The admission is on, since a binding names it: its host states
        // a request's band.
        let host = banded_host();
        for side in [None, Some("single")] {
            let taken = single(side, 1.0).validate_in(&host, &[]);
            assert!(taken.is_ok(), "{side:?}: {:?}", taken.err());
        }
        for side in ["prefill", "decode"] {
            for plan in ["pd-pair", "epd"] {
                let taken = paired(plan, side).validate_in(&host, &[]);
                assert!(taken.is_ok(), "{plan}, {side}: {:?}", taken.err());
            }
            // The admission of a `pd-pair` binding that an `epd` binding
            // names too, for another model.
            let mut encode = binding("epd");
            encode["match"] = json!({ "model": "seen" });
            let both = bound(side, json!([encode, binding("pd-pair")]));
            let taken = both.validate_in(&host, &[]);
            assert!(taken.is_ok(), "{side}, both plans: {:?}", taken.err());
        }
        // A load limit of the `single` side reads no side of a pair's plan
        // or of an encode request's, and such a binding refuses its
        // admission: the name reaches their requests by their own sides
        // alone.
        for plan in ["pd-pair", "epd"] {
            let written = json!({ "held": named(None, 1.0) });
            let (path, _) = refused_field(&document(written, json!([binding(plan)])));
            assert_eq!(path, "bindings[0].admission", "{plan}");
        }
        let path = "admissions.held.load_limits[0].used.sent.uncached_tokens";
        for (coefficient, written) in [(0.0, "0"), (-1.0, "-1")] {
            let document = single(None, coefficient);
            assert_eq!(refused_field(&document), bad(path, written));
        }
        // A host that reads no `share` takes the name on the same side,
        // and refuses it on the others.
        let serves = banded_host().reading_no_share();
        for side in [None, Some("single")] {
            let taken = single(side, 1.0).validate_in(&serves, &[]);
            assert!(taken.is_ok(), "{side:?} under a host that reads no share");
        }
        let refused_in = |document: PolicySpec, host: &StageRegistry| match document
            .validate_in(host, &[])
            .expect_err("a refused document")
        {
            SpecError::BadField { path, value, .. } => (path, value),
            other => (other.field_path(), other.to_string()),
        };
        for side in ["prefill", "decode", "encode"] {
            let refused = refused_in(single(Some(side), 1.0), &serves);
            assert_eq!(refused, unknown, "{side} under a host that reads no share");
        }
        // A host whose requests are made of frames, as the standalone
        // service's are, sizes no pair and no request with an item to
        // encode: it refuses the name on a pair's sides too, where bindings
        // of the plans `pd-pair` and `epd` alone name the admission.
        #[cfg(feature = "controller")]
        for (plan, side) in [
            ("pd-pair", "prefill"),
            ("pd-pair", "decode"),
            ("epd", "prefill"),
            ("epd", "decode"),
        ] {
            let frames = StageRegistry::builtin()
                .reading_no_share()
                .stating_places_by_frames();
            let refused = refused_in(paired(plan, side), &frames);
            assert_eq!(refused, unknown, "{plan}, {side} under a host of frames");
        }
    }
}

/// An admission's `share` is a number above 0, at most 1, or the word
/// `auto`, which a `share` left out reads as too. Under `auto` the field
/// reads 0, and the admission says that its part follows the count of
/// hosts. A number reads as itself, and 1 is the whole. A number outside
/// the range is refused at the admission's `share` under every host,
/// whether a binding names the admission or none does. The read of the key
/// takes no other word, and no written 0, which would read as the word.
#[test]
fn a_share_is_a_number_or_auto_which_a_share_left_out_is_too() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let sharing = |share: Value| holding(json!({ "share": share, "rate_limits": limits }));
    let left_out = holding(json!({ "rate_limits": limits }));
    for auto in [&sharing(json!("auto")), &left_out] {
        let held = &auto.admissions["held"];
        assert!(held.share_is_auto());
        assert_eq!(held.share.to_bits(), 0.0_f64.to_bits());
    }
    for (number, written) in [(json!(0.5), 0.5_f64), (json!(1), 1.0), (json!(1.0), 1.0)] {
        let numbered = sharing(number);
        let held = &numbered.admissions["held"];
        assert!(!held.share_is_auto(), "{written}");
        assert_eq!(held.share.to_bits(), written.to_bits());
    }
    let hosts = || {
        [
            StageRegistry::builtin(),
            StageRegistry::builtin().stating_hosts(),
            StageRegistry::builtin().reading_no_share(),
        ]
    };
    for (number, value) in [(json!(1.5), "1.5"), (json!(-0.5), "-0.5"), (json!(2), "2")] {
        let refusal = SpecError::BadField {
            path: "admissions.held.share".to_owned(),
            value: value.to_owned(),
            reason: SHARE_FORM,
        };
        let on = sharing(number.clone());
        let off = listing(json!({ "share": number, "rate_limits": limits }));
        for host in hosts() {
            for document in [&on, &off] {
                let refused = document.validate_in(&host, &[]);
                assert_eq!(refused.expect_err("a refused share"), refusal, "{value}");
            }
        }
    }
    // The read takes no word but `auto`, no 0 in any of its forms, and
    // nothing that is neither a number nor a word.
    let takes = "expected a number above 0, at most 1, or the word `auto`";
    for other in [
        json!("half"),
        json!("Auto"),
        json!(""),
        json!(0),
        json!(0.0),
        json!(-0.0),
        json!(true),
        json!(null),
        json!([0.5]),
        json!({ "auto": 1 }),
    ] {
        let written = admission(json!({ "share": other }));
        let refused = serde_json::from_value::<Admission>(written);
        let refused = refused.expect_err("no share").to_string();
        assert!(refused.contains(takes), "{other}: {refused}");
    }
}

/// No host refuses `auto`. A host that states its count of hosts follows
/// it: an admission that is on and has the share, the word written or the
/// key left out, awaits the first count. A host that states none is one
/// host alone: the admission is built at the whole and awaits nothing, and
/// the engine keeps the word that the host stands alone. A host that reads
/// no share judges at the whole, and keeps no such word. A `share` that is
/// a number asks nothing of any host.
#[cfg(feature = "in-process")]
#[test]
fn no_host_refuses_auto_and_a_host_that_states_no_count_is_alone() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let written = holding(json!({ "share": "auto", "rate_limits": limits }));
    let left_out = holding(json!({ "rate_limits": limits }));
    let held = holding(admission(json!({ "share": "auto" })));
    let numbered = holding(admission(json!({ "share": 0.5 })));
    // Whether the engine awaits a count under `document`, and whether it
    // holds that its host stands alone.
    let kept = |document: &PolicySpec, host: StageRegistry| {
        let built = document.validate_in(&host, &[]);
        let built = built.expect("no host refuses the share");
        let admitted = built.admitted().expect("an admission is on");
        (admitted.awaits_hosts(), admitted.alone())
    };
    for document in [&written, &left_out, &held] {
        assert_eq!(kept(document, banded_host()), (false, true));
        let stating = banded_host().stating_hosts();
        assert_eq!(kept(document, stating), (true, false));
        let unread = banded_host().reading_no_share();
        assert_eq!(kept(document, unread), (false, false));
        let unread = banded_host().reading_no_share().stating_hosts();
        assert_eq!(kept(document, unread), (false, false));
    }
    for host in [banded_host(), banded_host().stating_hosts()] {
        assert_eq!(kept(&numbered, host), (false, false), "a number");
    }
    let off = listing(admission(json!({ "share": "auto" })));
    assert!(off.validate().is_ok());
}

/// The check of a limit in `enforce` whose amount times `share` is under 1
/// reads a number alone. Under `auto`, written or left out, no count is
/// known where a document is checked: such a limit is taken, and passes
/// one request on each full counter where the count brings its part under
/// one.
#[test]
fn a_limit_in_enforce_under_auto_is_not_held_to_one_request_a_host() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 2, "mode": "enforce" }]);
    let sharing = |share: Value| holding(json!({ "share": share, "rate_limits": limits }));
    let stating = StageRegistry::builtin().stating_hosts();
    assert!(taken_where_built(&sharing(json!("auto")), &stating));
    let left_out = holding(json!({ "rate_limits": limits }));
    assert!(taken_where_built(&left_out, &stating));
    let told = SpecError::NotInBuild {
        path: "admissions.held.rate_limits[0].mode".to_owned(),
        what: ENFORCED_UNDER_ONE,
    };
    let refused = sharing(json!(0.25)).validate_in(&stating, &[]);
    assert_eq!(refused.expect_err("under one request a host"), told);
}

/// A document writes its `share` back as it stands: a number, or nothing
/// under `auto`, which is the default. The word and a key left out read
/// as one admission. A program states a number by writing it into the
/// field: 1 is the whole, and it stays written. A program that writes 0
/// there states `auto`.
#[test]
fn a_share_is_written_back_as_it_stands() {
    let read = |share: Option<Value>| {
        let changed = share.map_or_else(|| json!({}), |share| json!({ "share": share }));
        serde_json::from_value::<Admission>(admission(changed)).expect("an admission")
    };
    let written = |admission: &Admission| {
        let value = serde_json::to_value(admission).expect("a value");
        value.get("share").cloned()
    };
    let (auto, left_out) = (read(Some(json!("auto"))), read(None));
    assert_eq!(auto, left_out, "the word is the default");
    assert_eq!(written(&auto), None, "the default stays out");
    assert_eq!(written(&read(Some(json!(0.25)))), Some(json!(0.25)));
    assert_eq!(written(&read(Some(json!(1)))), Some(json!(1.0)));
    assert_ne!(
        auto,
        read(Some(json!(1))),
        "the word is not the whole share"
    );
    let again = serde_json::to_value(&auto).expect("a value");
    let again: Admission = serde_json::from_value(again).expect("an admission");
    assert_eq!(again, auto);
    assert!(again.share_is_auto());
    // A program states the whole by writing 1, and any other part by its
    // number.
    let mut whole = auto.clone();
    whole.share = 1.0;
    assert!(!whole.share_is_auto());
    assert_eq!(written(&whole), Some(json!(1.0)));
    assert_eq!(whole, read(Some(json!(1))));
    let mut moved = auto.clone();
    moved.share = 0.5;
    assert!(!moved.share_is_auto());
    assert_eq!(written(&moved), Some(json!(0.5)));
    // And `auto` by writing 0.
    let mut numbered = read(Some(json!(0.25)));
    numbered.share = 0.0;
    assert!(numbered.share_is_auto());
    assert_eq!(written(&numbered), None);
    assert_eq!(numbered, auto);
}
