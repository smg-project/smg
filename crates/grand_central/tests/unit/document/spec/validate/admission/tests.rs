//! The cases of a document's `admissions` and of a binding's `admission`:
//! the forms a binding writes, each field at an edge of its range, a
//! limit's four words and their bounds, the refusals the policy spec page
//! lists and the three words the bindings of one model state alike.

use serde_json::{json, Value};

use super::*;
use crate::{
    document::spec::{tests::doc, AdmissionSpec},
    stages::registry::StageRegistry,
};

mod bands;

/// The least admission as a document writes it: one load limit that counts
/// sends, the longest wait, the cap and the retry range.
fn least() -> Value {
    json!({
        "load_limits": [{ "used": { "sent.requests": 1.0 }, "capacity": 4.0 }],
        "queue_timeout_ms": 1000,
        "queue_size": 8,
        "retry_after_s": { "min": 1, "max": 2 }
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
/// `admission`.
fn holding(admission: Value) -> PolicySpec {
    let binding = json!({ "profile": "p", "admission": "held" });
    document(json!({ "held": admission }), json!([binding]))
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

/// An admission that is off validates, named by a binding or by none, and
/// the document writes it back as it was written: a field left out where
/// it is the default stays out.
#[test]
fn an_admission_that_is_off_validates_and_is_written_back_as_written() {
    let named = holding(least());
    assert!(named.validate().is_ok());
    let unnamed = document(json!({ "held": least() }), json!([{ "profile": "p" }]));
    assert!(unnamed.validate().is_ok());
    let held = &named.admissions["held"];
    assert!(!held.enabled && !held.holds());
    assert_eq!(held.mode, AdmissionMode::CountOnly);
    assert_eq!((held.priority.min, held.priority.max), (None, Some(-1)));
    assert_eq!(held.load_limits[0].pool, None);
    assert_eq!(serde_json::to_value(held).expect("JSON"), least());
    // Each default, written out, reads as the same admission.
    let written = admission(json!({
        "enabled": false,
        "mode": "count-only",
        "priority": { "max": -1 },
        "share": 1.0,
        "load_limits": [{ "used": { "sent.requests": 1.0 }, "capacity": 4.0, "headroom": 0.0, "reopen": 0.9 }]
    }));
    assert_eq!(&holding(written).admissions["held"], held);
    let on = admission(json!({ "enabled": true, "mode": "enforce" }));
    assert!(holding(on).admissions["held"].holds());
    let judged = admission(json!({ "enabled": true }));
    assert!(!holding(judged).admissions["held"].holds());
}

/// An admission that is on asks two words of its host, behind every check
/// of its shape. A host that states no priority band is told so at
/// `enabled`, and a host that holds no request is told so at an `enforce`.
/// Under a host that states bands the engine over worker lists runs
/// `count-only`. A build without that engine runs no admission: one that is
/// on is refused there as not in this build. A host that says
/// `keying_by_binding`, as a gateway and the standalone controller do, is
/// answered as any other.
#[test]
fn an_admission_that_is_on_is_refused_by_what_its_host_lacks() {
    let on = |mode: &str| holding(admission(json!({ "enabled": true, "mode": mode })));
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
        let told = lacks("admissions.held.enabled", ON_WITH_NO_BANDS);
        assert_eq!(refusal(&on(mode)), told, "{mode}");
    }
    let bands = StageRegistry::builtin().stating_priorities();
    let told = lacks("admissions.held.mode", ENFORCE_WITH_NO_HOLD);
    assert_eq!(refused(&on("enforce"), &bands), told);
    #[cfg(feature = "in-process")]
    assert!(on("count-only").validate_in(&bands, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    {
        let told = lacks("admissions.held.enabled", ADMISSION_ON);
        assert_eq!(refused(&on("count-only"), &bands), told);
    }
    // A host that says `keying_by_binding`, as a gateway and the
    // standalone controller do, runs `count-only` like any other, and is
    // told at an `enforce` that it holds no request.
    let keyed = StageRegistry::builtin()
        .stating_priorities()
        .keying_by_binding();
    let told = lacks("admissions.held.mode", ENFORCE_WITH_NO_HOLD);
    assert_eq!(refused(&on("enforce"), &keyed), told);
    #[cfg(feature = "in-process")]
    assert!(on("count-only").validate_in(&keyed, &[]).is_ok());
    // A fault of shape outranks what the build lacks.
    let misshapen = holding(admission(json!({ "enabled": true, "queue_size": 0 })));
    assert_eq!(
        refused_field(&misshapen),
        bad("admissions.held.queue_size", "0")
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
    let on = holding(admission(json!({ "enabled": true, "mode": "enforce" })));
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
        (json!({ "priority": {} }), "priority", "{}"),
        (
            json!({ "priority": { "min": 1, "max": 0 } }),
            "priority.min",
            "1",
        ),
        // With no load limit the admission holds no request: the first word of
        // the hold it writes is refused.
        (json!({ "load_limits": [] }), "queue_timeout_ms", "1000"),
        (
            json!({ "load_limits": five }),
            "load_limits",
            "5 load limits",
        ),
        (
            json!({ "queue_timeout_ms": null }),
            "queue_timeout_ms",
            "unset",
        ),
        (json!({ "queue_timeout_ms": 0 }), "queue_timeout_ms", "0"),
        (
            json!({ "queue_timeout_ms": 3_600_000 }),
            "queue_timeout_ms",
            "3600000",
        ),
        (json!({ "queue_size": null }), "queue_size", "unset"),
        (json!({ "queue_size": 0 }), "queue_size", "0"),
        (json!({ "retry_after_s": null }), "retry_after_s", "unset"),
        (json!({ "retry_after_s": {} }), "retry_after_s", "{}"),
        (
            json!({ "retry_after_s": { "min": 1 } }),
            "retry_after_s",
            "{ min: 1 }",
        ),
        (
            json!({ "retry_after_s": { "max": 2 } }),
            "retry_after_s",
            "{ max: 2 }",
        ),
        (
            json!({ "retry_after_s": { "min": 0, "max": 2 } }),
            "retry_after_s.min",
            "0",
        ),
        (
            json!({ "retry_after_s": { "min": 1, "max": 0 } }),
            "retry_after_s.max",
            "0",
        ),
        (
            json!({ "retry_after_s": { "min": 3, "max": 2 } }),
            "retry_after_s.min",
            "3",
        ),
        (json!({ "share": 0.0 }), "share", "0"),
        (json!({ "share": 1.5 }), "share", "1.5"),
    ];
    for (changed, field, value) in outside {
        let path = format!("admissions.held.{field}");
        let document = holding(admission(changed.clone()));
        assert_eq!(refused_field(&document), bad(&path, value), "{changed}");
    }
    // A word of the hold left out is refused by its path, as the key with
    // nothing under it is: no word of an admission with a load limit is missing
    // where it is read.
    for field in ["queue_timeout_ms", "queue_size", "retry_after_s"] {
        let mut lacking = least();
        let fields = lacking.as_object_mut().expect("an object of fields");
        fields.remove(field);
        let path = format!("admissions.held.{field}");
        let document = holding(lacking);
        assert_eq!(refused_field(&document), bad(&path, "unset"), "{field}");
    }
    let four: Vec<Value> = vec![least()["load_limits"][0].clone(); 4];
    let at_the_edge = [
        json!({ "priority": { "min": -5 } }),
        json!({ "priority": { "min": 0, "max": 0 } }),
        json!({ "load_limits": four }),
        json!({ "queue_timeout_ms": 1 }),
        json!({ "queue_timeout_ms": 3_599_999 }),
        json!({ "queue_size": 1 }),
        json!({ "queue_size": 65_535 }),
        json!({ "retry_after_s": { "min": 1, "max": 1 } }),
        json!({ "retry_after_s": { "min": 65_535, "max": 65_535 } }),
        json!({ "share": 1.0 }),
        json!({ "share": 0.25 }),
    ];
    for changed in at_the_edge {
        let document = holding(admission(changed.clone()));
        assert!(document.validate().is_ok(), "{changed}");
    }
}

/// A load limit's fields, each at an edge. A load limit reads the workers
/// of a pool: a name of a request's own value or of a candidate's is
/// refused, and so is a `sent.` term under zero. One load limit of an
/// admission at least names a `sent.` term.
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
        (json!({ "capacity": 0.0 }), "capacity", "0"),
        (json!({ "capacity": "queued" }), "capacity", "queued"),
        (
            json!({ "capacity": "signal.undeclared" }),
            "capacity",
            "signal.undeclared",
        ),
        (json!({ "headroom": -0.5 }), "headroom", "-0.5"),
        (json!({ "headroom": 1.0 }), "headroom", "1"),
        (json!({ "reopen": 0.0 }), "reopen", "0"),
        (json!({ "reopen": 1.5 }), "reopen", "1.5"),
    ];
    for (changed, field, value) in outside {
        let path = format!("admissions.held.load_limits[0].{field}");
        let document = holding(load_limit(changed.clone()));
        assert_eq!(refused_field(&document), bad(&path, value), "{changed}");
    }
    let at_the_edge = [
        json!({ "pool": "single" }),
        counted(json!({ "load.queued": -1.0 })),
        counted(json!({ "sent.tokens": 0.001 })),
        json!({ "capacity": 0.001 }),
        json!({ "headroom": 0.0 }),
        json!({ "headroom": 0.99 }),
        json!({ "reopen": 1.0 }),
        json!({ "reopen": 0.01 }),
    ];
    for changed in at_the_edge {
        let document = holding(load_limit(changed.clone()));
        assert!(document.validate().is_ok(), "{changed}");
    }
    // No load limit counts the engine's own sends.
    let uncounted = holding(load_limit(json!({ "used": { "load.queued": 1.0 } })));
    let told = bad("admissions.held.load_limits", "no `sent.` term");
    assert_eq!(refused_field(&uncounted), told);
}

/// A report that grew stale closes a load limit's gate, so a load limit
/// that reads a load report needs the view's age limit, and a load limit
/// that reads a signal, in its sum or as its capacity, needs that signal's.
/// The check is of an admission's shape: it holds for one that is off and
/// that no binding names.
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
    assert!(holding(reads_load).validate().is_ok());
    let aged = json!({ "room": { "unit": "tokens", "max_age_ms": 4000 } });
    let ageless = json!({ "room": { "unit": "tokens" } });
    let reads = [
        json!({ "used": { "signal.room": 1.0, "sent.requests": 1.0 } }),
        json!({ "capacity": "signal.room" }),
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
    let plain = holding(least());
    let digest = plain.digest().expect("a digest").to_string();
    let bytes = serde_json::to_string(&plain).expect("JSON");
    for written in [json!([]), Value::Null] {
        let empty = holding(admission(json!({ "rate_limits": written })));
        assert!(empty.validate().is_ok(), "{written}");
        assert!(empty.admissions["held"].rate_limits.is_empty(), "{written}");
        assert_eq!(empty.digest().expect("a digest").to_string(), digest);
        assert_eq!(serde_json::to_string(&empty).expect("JSON"), bytes);
    }
}

/// A limit states four words: whose budget it is, an amount of requests, an
/// amount of tokens and its mode. An admission that is off validates with
/// its rate limits, beside its load limits or alone, and the document
/// writes each rate limit back as it was written: a word left out where it
/// is the default stays out.
#[test]
fn a_limit_states_four_words_and_is_written_back_as_written() {
    let limits = json!([
        { "requests_per_minute": 600, "tokens_per_minute": 2_000_000, "mode": "enforce" },
        { "by": "admission", "tokens_per_minute": 30_000_000 }
    ]);
    let both = holding(admission(json!({ "rate_limits": limits })));
    assert!(both.validate().is_ok());
    let alone = holding(json!({ "rate_limits": limits }));
    assert!(alone.validate().is_ok());
    let held = &alone.admissions["held"];
    assert!(held.load_limits.is_empty() && !held.enabled);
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
    // Each default, written out, reads as the same limit.
    let written = json!({ "rate_limits": [
        { "by": "tenant", "requests_per_minute": 600, "tokens_per_minute": 2_000_000, "mode": "enforce" },
        { "by": "admission", "tokens_per_minute": 30_000_000, "mode": "count-only" }
    ]});
    assert_eq!(&holding(written).admissions["held"], held);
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
    let limit = |written: Value| holding(json!({ "rate_limits": [written] }));
    let one = json!({ "by": "admission", "requests_per_minute": 1 });
    let four = holding(json!({ "rate_limits": vec![one.clone(); 4] }));
    assert!(four.validate().is_ok());
    let five = holding(json!({ "rate_limits": vec![one; 5] }));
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
    let second = holding(json!({ "rate_limits": [
        { "by": "admission", "tokens_per_minute": 1 },
        { "by": "admission", "tokens_per_minute": 0 }
    ]}));
    let told = bad("admissions.held.rate_limits[1].tokens_per_minute", "0");
    assert_eq!(refused_field(&second), told);
}

/// A limit may state a budget for each kind of token, alone or beside its
/// two amounts: the uncached input's, the cached input's and the output's.
/// Each is an amount: a limit of one kind alone states one, and the
/// document writes the limit back as it was written. Each is held to the
/// bounds of an amount, at its own path.
#[test]
fn a_limit_states_a_budget_for_each_kind_of_token() {
    let limits = json!([
        {
            "requests_per_minute": 600,
            "uncached_tokens_per_minute": 3_000_000,
            "cached_tokens_per_minute": 30_000_000,
            "output_tokens_per_minute": 400_000,
            "mode": "enforce"
        },
        { "by": "admission", "output_tokens_per_minute": 9 }
    ]);
    let alone = holding(json!({ "rate_limits": limits }));
    assert!(alone.validate().is_ok());
    let held = &alone.admissions["held"];
    let (by_tenant, by_admission) = (&held.rate_limits[0], &held.rate_limits[1]);
    assert_eq!(by_tenant.uncached_tokens_per_minute, Some(3_000_000));
    assert_eq!(by_tenant.cached_tokens_per_minute, Some(30_000_000));
    assert_eq!(by_tenant.output_tokens_per_minute, Some(400_000));
    assert_eq!(by_tenant.tokens_per_minute, None);
    assert_eq!(by_admission.output_tokens_per_minute, Some(9));
    assert!(by_tenant.counts_tokens() && by_admission.counts_tokens());
    assert_eq!(by_tenant.first_kind(), Some("output_tokens_per_minute"));
    let of_requests: AdmissionRateLimit =
        serde_json::from_value(json!({ "requests_per_minute": 1 })).expect("a limit");
    assert!(!of_requests.counts_tokens() && of_requests.first_kind().is_none());
    let back = serde_json::to_value(held).expect("JSON");
    assert_eq!(back, json!({ "rate_limits": limits }));

    let limit = |written: Value| holding(json!({ "rate_limits": [written] }));
    for amount in [
        "uncached_tokens_per_minute",
        "cached_tokens_per_minute",
        "output_tokens_per_minute",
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
/// amount: one that the admission's `share` brings under 1 is told at the
/// limit's `mode`. A host whose requests are made of frames counts it too:
/// the end that states a request's tokens corrects each kind there. A
/// limit with no kind is counted there as it was.
#[test]
fn a_kinds_budget_of_an_admission_that_is_on_is_counted_or_told_what_lacks() {
    let on = |share: f64, limits: &Value| {
        holding(json!({ "enabled": true, "share": share, "rate_limits": limits }))
    };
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
    assert!(holding(json!({ "rate_limits": limits })).validate().is_ok());
}

/// A host's own process trues up a request with an item to encode at its
/// decode's end, so it takes a kind's budget in an admission that is on
/// and that a binding of the plan `epd` names. A host whose requests are
/// made of frames charges such a request and does not true it up: a kind's
/// budget would take its body whole and nothing of what its end tells.
/// There the admission is told of the first kind's word of its first limit
/// that states one, by its path, as not in this build: beside a binding of
/// another plan too. A limit with no kind is counted under such a binding
/// as it was.
///
/// An admission that bindings of other plans alone name states a kind
/// under each host. A host whose requests are made of frames counts one
/// under a pair's binding too: the good end of a pair's decode corrects
/// each kind there.
#[cfg(feature = "in-process")]
#[test]
fn a_kinds_budget_under_an_epd_binding_is_told_where_requests_are_made_of_frames() {
    let stock = StageRegistry::builtin();
    #[cfg(feature = "controller")]
    let frames = StageRegistry::builtin().stating_places_by_frames();
    let by_kind = json!([
        { "by": "admission", "requests_per_minute": 600 },
        { "by": "admission", "output_tokens_per_minute": 50 }
    ]);
    let held = |limits: &Value| json!({ "held": { "enabled": true, "rate_limits": limits } });
    let epd = json!({
        "match": { "model": "m" },
        "plan": "epd",
        "profiles": { "encode": "p", "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let pair = json!({
        "match": { "model": "n" },
        "plan": "pd-pair",
        "profiles": { "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let single = json!({ "profile": "p", "admission": "held" });
    let plain = json!([{ "by": "admission", "tokens_per_minute": 1000 }]);
    for bindings in [
        json!([epd]),
        json!([epd, single]),
        json!([pair, epd]),
        json!([pair, epd, single]),
    ] {
        let written = document(held(&by_kind), bindings.clone());
        assert!(written.validate_in(&stock, &[]).is_ok(), "{bindings}");
        #[cfg(feature = "controller")]
        {
            let told = SpecError::NotInBuild {
                path: "admissions.held.rate_limits[1].output_tokens_per_minute".to_owned(),
                what: KIND_ON_EPD_BY_FRAMES,
            };
            let checked = written.validate_in(&frames, &[]);
            assert_eq!(checked.err(), Some(told), "{bindings}");
            let counted = document(held(&plain), bindings.clone());
            assert!(counted.validate_in(&frames, &[]).is_ok(), "{bindings}");
        }
    }
    // Bindings of other plans alone: each host counts a kind's budget, a
    // pair's under a host of frames too.
    for bindings in [json!([pair]), json!([pair, single])] {
        let others = document(held(&by_kind), bindings.clone());
        assert!(others.validate_in(&stock, &[]).is_ok(), "{bindings}");
        #[cfg(feature = "controller")]
        assert!(others.validate_in(&frames, &[]).is_ok(), "{bindings}");
    }
    let counted = document(held(&plain), json!([epd, single]));
    assert!(counted.validate_in(&stock, &[]).is_ok());
    // An admission that is off states a kind under such a binding too.
    let off = json!({ "held": { "rate_limits": by_kind } });
    assert!(document(off, json!([epd, single])).validate().is_ok());
}

/// An admission states load limits, rate limits or both. With no load limit
/// the hold's rules fall away: the longest wait, the cap and the retry
/// range are left out, and no load limit names a `sent.` term. An admission
/// that is off may state neither, and one that is on with neither is
/// refused by its name.
#[test]
fn an_admission_states_load_limits_rate_limits_or_both() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    for written in [
        json!({ "rate_limits": limits }),
        admission(json!({ "rate_limits": limits })),
        json!({ "share": 0.5, "rate_limits": limits }),
        json!({}),
    ] {
        assert!(holding(written.clone()).validate().is_ok(), "{written}");
    }
    let bare = holding(json!({ "enabled": true }));
    let told = bad(
        "admissions.held",
        "on, with no load limit and no rate limit",
    );
    assert_eq!(refused_field(&bare), told);
    // The share is held to its range with no load limit too.
    let none = holding(json!({ "share": 0.0, "rate_limits": [{ "requests_per_minute": 1 }] }));
    assert_eq!(refused_field(&none), bad("admissions.held.share", "0"));
}

/// A word of the hold says nothing in an admission with no load limit: the
/// longest wait, the cap and the retry range are refused where they are
/// written, and the mode and the bands where they are not at their
/// defaults.
#[test]
fn a_word_of_the_hold_is_refused_in_an_admission_with_no_load_limit() {
    let alone = |changed: Value| {
        let mut written =
            json!({ "rate_limits": [{ "by": "admission", "requests_per_minute": 600 }] });
        for (field, value) in changed.as_object().expect("an object of fields") {
            written[field] = value.clone();
        }
        holding(written)
    };
    let refused = [
        (json!({ "mode": "enforce" }), "mode", "enforce"),
        (
            json!({ "priority": { "max": 0 } }),
            "priority",
            "{ max: 0 }",
        ),
        (
            json!({ "queue_timeout_ms": 1000 }),
            "queue_timeout_ms",
            "1000",
        ),
        (json!({ "queue_size": 8 }), "queue_size", "8"),
        (
            json!({ "retry_after_s": { "min": 1, "max": 2 } }),
            "retry_after_s",
            "{ min: 1, max: 2 }",
        ),
    ];
    for (changed, field, value) in refused {
        let path = format!("admissions.held.{field}");
        assert_eq!(refused_field(&alone(changed)), bad(&path, value), "{field}");
    }
    // Each default, written out, is taken.
    let defaults = alone(json!({ "mode": "count-only", "priority": { "max": -1 } }));
    assert!(defaults.validate().is_ok());
    // An admission with no limit either is held to the same words.
    let empty = holding(json!({ "queue_size": 8 }));
    assert_eq!(
        refused_field(&empty),
        bad("admissions.held.queue_size", "8")
    );
}

/// The engine over worker lists counts a limit of an admission that is
/// on, in either mode. A build without that engine counts none, and is
/// told so at `rate_limits`, as not in this build, behind every check of the
/// limit's shape. A host that reads no `share` counts a rate limit as every
/// other does, alone and beside a load limit: the standalone controller is such
/// a host. A limit in `enforce` is taken,
/// but for one with an amount that the admission's `share` brings under 1:
/// it would refuse every request, and is told so at its own `mode`, by a
/// host that reads no `share` as by every other. A limit by tenant under a
/// host that states no tenant is told so first, at its `by`. The band is
/// the hold's word, so an admission with no load limit asks no host for one.
#[test]
fn a_limit_of_an_admission_that_is_on_is_counted_or_told_what_lacks() {
    let on = |limits: Value| holding(json!({ "enabled": true, "rate_limits": limits }));
    let refused = |document: &PolicySpec, catalog: &StageRegistry| {
        let checked = document.validate_in(catalog, &[]);
        checked.expect_err("a refused document")
    };
    let lacks = |path: &str, what| SpecError::NotInBuild {
        path: path.to_owned(),
        what,
    };
    let by_admission = on(json!([{ "by": "admission", "requests_per_minute": 600 }]));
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
        "admissions.held.rate_limits[1].by",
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
        holding(json!({ "enabled": true, "share": share, "rate_limits": limits }))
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
    // that limit would refuse every request, and is told so at its own
    // `mode` under either host, the first of them where two are: a host
    // that reads no `share` keeps that refusal. A limit in `count-only` of
    // such an amount is counted.
    #[cfg(feature = "in-process")]
    assert!(enforced(0.5).validate_in(&stock, &[]).is_ok());
    let told = lacks("admissions.held.rate_limits[1].mode", ENFORCED_UNDER_ONE);
    assert_eq!(refused(&enforced(0.1), &stock), told);
    assert_eq!(refused(&enforced(0.1), &served), told);
    let in_count_only = holding(json!({
        "enabled": true,
        "share": 0.1,
        "rate_limits": [{ "by": "admission", "requests_per_minute": 2 }],
    }));
    #[cfg(feature = "in-process")]
    assert!(in_count_only.validate_in(&stock, &[]).is_ok());
    #[cfg(not(feature = "in-process"))]
    assert_eq!(refused(&in_count_only, &stock), uncounted());
    // An admission that is off states a limit by tenant under either host.
    let off = holding(json!({ "rate_limits": [{ "tokens_per_minute": 2_000_000 }] }));
    assert!(off.validate().is_ok());
    // With a load limit the hold's own words come first, then the rate limit's.
    let held = |catalog: &StageRegistry| {
        let limits = json!([{ "by": "admission", "requests_per_minute": 1 }]);
        let both = admission(json!({ "enabled": true, "rate_limits": limits }));
        refused(&holding(both), catalog)
    };
    let banded = lacks("admissions.held.enabled", ON_WITH_NO_BANDS);
    assert_eq!(held(&stock), banded);
    let bands = || StageRegistry::builtin().stating_priorities();
    #[cfg(not(feature = "in-process"))]
    assert_eq!(held(&bands()), uncounted());
    #[cfg(feature = "in-process")]
    {
        let limits = json!([{ "by": "admission", "requests_per_minute": 1 }]);
        let both = holding(admission(json!({ "enabled": true, "rate_limits": limits })));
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
    for (earlier, later) in [("first", "second"), ("held", "second"), ("first", "both")] {
        let two = document(listed.clone(), json!([small(earlier), rest(later)]));
        assert!(two.validate().is_ok(), "{earlier} and {later}");
    }
    let holds = document(listed, json!([small("held"), rest("both")]));
    assert_eq!(
        refusal(&holds),
        SpecError::NotAlikeInBuild {
            path: "bindings[1].admission".to_owned(),
            what: SECOND_ADMISSION,
            other: 0,
        }
    );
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
    assert!(tallies.validate().is_ok());
}

/// The bindings of one admission with no load limit state other `match.labels`:
/// one budget may span different workers.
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
                "match": { "model": "m", "prompt_tokens": { "max": 100 }, "labels": ["tier"] },
                "profile": "p",
                "admission": "first"
            },
            { "match": { "model": "m", "labels": ["zone"] }, "profile": "p", "admission": "first" }
        ]
    });
    let labelled: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    assert!(labelled.validate_in(&catalog, &[]).is_ok());
}

/// A document lists sixteen admissions at the most, and each name is
/// written as a signal's.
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
}

/// A binding's `admission` reads a name of the section, and the forms
/// main reserved: `{ enabled: false }`, an empty block and the key with
/// nothing under it each name no admission. The block switched on keeps
/// its refusal's kind and its path, and its words name the new form. A
/// name the section does not list is refused at the binding's
/// `admission`, and so is the empty name.
#[test]
fn a_binding_writes_a_name_or_the_block_v1_reserved() {
    let bound = |admission: Value| {
        let binding = json!({ "profile": "p", "admission": admission });
        document(json!({ "held": least() }), json!([binding]))
    };
    let reserved = Some(BindingAdmission::Reserved(AdmissionSpec::default()));
    let forms = [
        (json!({ "enabled": false }), reserved.clone()),
        (json!({}), reserved),
        (Value::Null, None),
    ];
    for (written, read) in forms {
        let document = bound(written.clone());
        assert_eq!(document.bindings[0].admission, read, "{written}");
        assert!(document.validate().is_ok(), "{written}");
    }
    assert_eq!(
        refusal(&bound(json!({ "enabled": true }))),
        SpecError::Reserved {
            path: "bindings[0].admission.enabled".to_owned(),
            reason: RESERVED_ADMISSION_ON,
        }
    );
    let named = bound(json!("held"));
    let read = Some(BindingAdmission::Named("held".to_owned()));
    assert_eq!(named.bindings[0].admission, read);
    assert!(named.validate().is_ok());
    for name in ["other", ""] {
        let unlisted = bound(json!(name));
        let told = bad("bindings[0].admission", &format!("{name:?}"));
        assert_eq!(refused_field(&unlisted), told, "{name}");
    }
    // Neither a name nor a block: refused where the document is read.
    let binding = r#"{"profile":"p","admission":5}"#;
    let written = format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"p":{{"pick":"random"}}}},"bindings":[{binding}]}}"#
    );
    let unread = serde_json::from_str::<PolicySpec>(&written).expect_err("refused");
    let said = unread.to_string();
    assert!(said.contains("the name of an admission"), "{said}");
}

/// A document of today writes the bytes it wrote before the section: no
/// `admissions` key, and the reserved block as it was written. So its
/// digest stands, and a gateway and its controller of two releases read
/// one digest.
#[test]
fn a_document_of_today_keeps_its_bytes_and_its_digest() {
    let written = r#"{"apiVersion":"smg.policy/v1","profiles":{"p":{"pick":"random"}},"bindings":[{"match":{"model":"*"},"profile":"p","admission":{"enabled":false}}]}"#;
    let document = doc(written);
    assert!(document.validate().is_ok());
    assert_eq!(
        serde_json::to_string(&document).expect("JSON"),
        TODAYS_BYTES
    );
    let digest = document.digest().expect("a digest").to_string();
    assert_eq!(digest, TODAYS_DIGEST);
}

/// The bytes of [`a_document_of_today_keeps_its_bytes_and_its_digest`]'s
/// document, as the release before the section wrote them.
const TODAYS_BYTES: &str = r#"{"apiVersion":"smg.policy/v1","generation":0,"profiles":{"p":{"filter":[],"score":[],"pick":"random"}},"bindings":[{"match":{"model":"*","phase":[]},"profile":"p","admission":{"enabled":false}}]}"#;

/// That document's digest, as the release before the section stated it.
const TODAYS_DIGEST: &str =
    "sha256:72bb2d22da5453a37eb318d326feef8fbd6819143233be7eabf17e8d1d5a52d3";

/// A load limit reads a side of the plan of each binding that names its
/// admission: a pair's load limits name its sides, and a load limit that
/// names no pool reads the one side of `single`.
#[test]
fn a_load_limit_reads_a_side_of_each_plan_that_names_its_admission() {
    let pair = json!({
        "plan": "pd-pair",
        "profiles": { "prefill": "p", "decode": "d" },
        "admission": "held"
    });
    let single = json!({ "profile": "p", "admission": "held" });
    let two_sides = admission(json!({ "load_limits": [
        { "pool": "prefill", "used": { "sent.tokens": 1.0 }, "capacity": 200_000.0 },
        { "pool": "decode", "used": { "load.active_kv_permille": 1.0 }, "capacity": 750.0 }
    ]}));
    let of_a_pair = document(json!({ "held": two_sides.clone() }), json!([pair.clone()]));
    assert!(of_a_pair.validate().is_ok());
    let lacks = document(json!({ "held": two_sides }), json!([single]));
    let told = "\"held\", whose load_limits[0] reads the prefill pool";
    assert_eq!(refused_field(&lacks), bad("bindings[0].admission", told));
    let unnamed = document(json!({ "held": least() }), json!([pair]));
    let told = "\"held\", whose load_limits[0] names no pool";
    assert_eq!(refused_field(&unnamed), bad("bindings[0].admission", told));
}

/// The bindings of one plan that take requests of one model name one
/// admission among them: each names it, or names none. Two names are
/// refused at the later binding, with the earlier one's place. A binding
/// that asks nothing takes each request of its model at the phases it
/// covers, so one behind it shares a model's requests with it at another
/// phase alone.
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
    let both = document(two.clone(), json!([small.clone(), rest(json!("second"))]));
    assert_eq!(refusal(&both), apart);
    let one = document(two.clone(), json!([small.clone(), rest(json!("first"))]));
    assert!(one.validate().is_ok());
    let none = document(two.clone(), json!([small, rest(Value::Null)]));
    assert!(none.validate().is_ok());
    // The binding of `m` asks nothing: the one of every model takes no
    // request of `m`.
    let own = bound(json!({ "model": "m" }), json!("first"));
    let any = bound(json!({ "model": "*" }), json!("second"));
    assert!(document(two.clone(), json!([own, any])).validate().is_ok());
    // It covers one phase: the one behind it takes the model's requests
    // of the other phases.
    let of_a_phase = bound(json!({ "model": "m", "phase": ["single"] }), json!("first"));
    let of_the_rest = bound(json!({ "model": "m" }), json!("second"));
    let by_phase = document(two, json!([of_a_phase, of_the_rest]));
    assert_eq!(refusal(&by_phase), apart);
}

/// One model with a pair binding and a single binding: each names its own
/// admission, or the single one names none. The rule of one admission is
/// over the bindings of one plan.
#[test]
fn a_pair_binding_and_a_single_binding_of_one_model_each_name_their_own() {
    let admissions = json!({
        "pairs": admission(json!({ "load_limits": [
            { "pool": "prefill", "used": { "sent.tokens": 1.0 }, "capacity": 200_000.0 }
        ]})),
        "singles": least()
    });
    let pair = json!({
        "match": { "model": "m", "phase": ["prefill", "decode"] },
        "plan": "pd-pair",
        "profiles": { "prefill": "p", "decode": "d" },
        "admission": "pairs"
    });
    for own in [json!("singles"), Value::Null] {
        let single = json!({ "match": { "model": "m" }, "profile": "p", "admission": own });
        let document = document(admissions.clone(), json!([pair.clone(), single]));
        assert!(document.validate().is_ok(), "{own}");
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
    assert!(under(json!(2000)).validate().is_ok());
    assert_eq!(
        refusal(&under(json!(3000))),
        SpecError::NotAlikeInBuild {
            path: "bindings[1].admission".to_owned(),
            what: OTHER_TALLY,
            other: 0,
        }
    );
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
    let catalog = StageRegistry::builtin().holding_labels();
    let under = |plan: &str, admission: Option<&str>, later: &str| -> PolicySpec {
        let pair = |matcher: Value| {
            let mut binding = json!({
                "match": matcher,
                "plan": plan,
                "profiles": { "prefill": "p", "decode": "d" }
            });
            if plan == "epd" {
                binding["profiles"]["encode"] = json!("p");
            }
            if let Some(name) = admission {
                binding["admission"] = json!(name);
            }
            binding
        };
        let sized = json!({ "model": "m", "prompt_tokens": { "max": 100 }, "labels": ["tier"] });
        let rest = json!({ "model": "m", "labels": [later] });
        // A pair's admission reads a side of its plan: the prefills here.
        let admissions = match admission {
            Some(name) => json!({ name: load_limit(json!({ "pool": "prefill" })) }),
            None => json!({}),
        };
        let mut written = document(admissions, json!([pair(sized), pair(rest)]));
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
/// the same `match.labels`: they read the same workers. The labels are a
/// set, so the order they are listed in says nothing.
#[cfg(feature = "in-process")]
#[test]
fn the_bindings_of_one_admission_state_the_same_labels() {
    let catalog = StageRegistry::builtin().holding_labels();
    let under = |first: &[&str], later: &[&str]| -> PolicySpec {
        let written = json!({
            "apiVersion": "smg.policy/v1",
            "view": { "labels": ["tier", "zone"] },
            "profiles": { "p": { "score": ["least-load"], "pick": "best" } },
            "admissions": { "held": least() },
            "bindings": [
                {
                    "match": { "model": "m", "prompt_tokens": { "max": 100 }, "labels": first },
                    "profile": "p",
                    "admission": "held"
                },
                { "match": { "model": "m", "labels": later }, "profile": "p", "admission": "held" }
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
/// a pair where bindings of the plan `pd-pair` alone name its admission
/// and the host's requests are not made of frames. Everywhere else it is
/// refused as any name that a load limit does not know, at the same path
/// and in the same kind: on a load limit of the encoders, on one of a
/// pair's side in an admission that a binding of the plan `single` or
/// `epd` names or in a host whose requests are made of frames, as the
/// standalone service's are, and in a build without that engine. The
/// reason says which load limit takes the name.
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
    // One binding of `plan`, whose admission's one load limit reads `pool`.
    let paired = |plan: &str, pool: &str| {
        let mut binding = json!({
            "plan": plan,
            "profiles": { "prefill": "p", "decode": "d" },
            "admission": "held"
        });
        if plan == "epd" {
            binding["profiles"]["encode"] = json!("p");
        }
        document(json!({ "held": named(Some(pool), 1.0) }), json!([binding]))
    };
    // The admission of a `pd-pair` binding that a binding of the plan
    // `single` names too, for another model.
    let mixed = |pool: &str| {
        let pair = json!({
            "plan": "pd-pair",
            "profiles": { "prefill": "p", "decode": "d" },
            "admission": "held"
        });
        let alone = json!({ "match": { "model": "solo" }, "profile": "p", "admission": "held" });
        document(
            json!({ "held": named(Some(pool), 1.0) }),
            json!([alone, pair]),
        )
    };
    let unknown = bad(
        "admissions.held.load_limits[0].used",
        "sent.uncached_tokens",
    );
    for side in ["prefill", "decode", "encode"] {
        assert_eq!(refused_field(&single(Some(side), 1.0)), unknown, "{side}");
    }
    for side in ["prefill", "decode"] {
        assert_eq!(refused_field(&mixed(side)), unknown, "{side}, mixed");
    }
    for (plan, side) in [
        ("pd-pair", "encode"),
        ("epd", "prefill"),
        ("epd", "decode"),
        ("epd", "encode"),
    ] {
        assert_eq!(
            refused_field(&paired(plan, side)),
            unknown,
            "{plan}, {side}"
        );
    }
    let said = paired("epd", "prefill").validate().expect_err("refused");
    let said = said.to_string();
    assert!(said.contains("a load limit of the `single` side"), "{said}");
    #[cfg(not(feature = "in-process"))]
    {
        assert_eq!(refused_field(&single(None, 1.0)), unknown);
        for side in ["prefill", "decode"] {
            assert_eq!(refused_field(&paired("pd-pair", side)), unknown, "{side}");
        }
    }
    #[cfg(feature = "in-process")]
    {
        for side in [None, Some("single")] {
            assert!(single(side, 1.0).validate().is_ok(), "{side:?}");
        }
        for side in ["prefill", "decode"] {
            let taken = paired("pd-pair", side).validate();
            assert!(taken.is_ok(), "{side}: {:?}", taken.err());
        }
        let path = "admissions.held.load_limits[0].used.sent.uncached_tokens";
        for (coefficient, written) in [(0.0, "0"), (-1.0, "-1")] {
            let document = single(None, coefficient);
            assert_eq!(refused_field(&document), bad(path, written));
        }
        // A host that reads no `share` takes the name on the same side,
        // and refuses it on the others.
        let serves = StageRegistry::builtin().reading_no_share();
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
        // service's are, sizes no pair: it refuses the name on a pair's
        // sides too, where `pd-pair` bindings alone name the admission.
        #[cfg(feature = "controller")]
        for side in ["prefill", "decode"] {
            let frames = StageRegistry::builtin()
                .reading_no_share()
                .stating_places_by_frames();
            let refused = refused_in(paired("pd-pair", side), &frames);
            assert_eq!(refused, unknown, "{side} of a pair under a host of frames");
        }
    }
}
