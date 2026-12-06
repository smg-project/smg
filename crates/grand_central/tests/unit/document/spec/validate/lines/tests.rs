//! The cases of what the validator builds of the admissions that are on,
//! and of what it notes as not in this build.

use serde_json::{json, Value};

use super::SECOND_TALLY;
use crate::{
    document::spec::{
        AcrossRanks, Admission, AdmissionMode, AppliedSpec, BindingAdmission, PolicySpec,
        SignalSpec, SpecError,
    },
    engine::framework::{limits::Answer, ADMISSIONS},
    stages::registry::StageRegistry,
};

/// `document` under the generation 1, whose first binding names the
/// admission `batch`: on, under `log-only`, with `lines`.
fn admitting(mut document: PolicySpec, lines: Value) -> PolicySpec {
    let written = json!({
        "enabled": true,
        "lines": lines,
        "queue_timeout_ms": 1000,
        "queue_size": 8,
        "retry_after_s": { "min": 1, "max": 2 },
    });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    document
}

fn single() -> PolicySpec {
    PolicySpec::preset("round_robin").expect("a built-in preset")
}

/// A line that counts sends, each worker holding four.
fn sends() -> Value {
    json!([{ "used": { "sent.requests": 1 }, "capacity": 4 }])
}

/// What a host that states each request's priority band and holds a
/// binding's labels is answered for `document`.
fn validated(document: &PolicySpec) -> Result<AppliedSpec, SpecError> {
    let catalog = StageRegistry::builtin()
        .stating_priorities()
        .holding_labels();
    AppliedSpec::validate_in(document, &catalog, &[])
}

/// The path of what this build lacks under `document`, and its name.
fn lacks(document: &PolicySpec) -> (String, &'static str) {
    match validated(document) {
        Err(SpecError::NotInBuild { path, what }) => (path, what),
        Err(other) => panic!("another refusal: {other}"),
        Ok(_) => panic!("the document validates"),
    }
}

/// An admission that is on under `log-only` validates under a host that
/// states each request's band, and the engine keeps its lines. The
/// document then asks its host what the lines read: the load reports,
/// since a report ends the sends a line counts, and each request's size
/// where a line prices the sends by their tokens.
#[test]
fn a_log_only_admission_validates_and_asks_its_host_what_its_lines_read() {
    let mut plain = single();
    plain.generation = 1;
    let plain = validated(&plain).expect("the preset validates");
    assert!(plain.engine().admitted().is_none());
    assert!(!plain.needs().loads && !plain.needs().prompt_size);

    let counted = validated(&admitting(single(), sends())).expect("in this build");
    assert!(counted.engine().admitted().is_some());
    assert!(counted.needs().loads && !counted.needs().prompt_size);

    let by_tokens = json!([{ "used": { "sent.tokens": 1 }, "capacity": 4000 }]);
    let sized = validated(&admitting(single(), by_tokens)).expect("in this build");
    assert!(sized.needs().loads && sized.needs().prompt_size);
}

/// An admission that is off, and one that no binding names, builds
/// nothing: the engine keeps no line and the document asks nothing more of
/// its host. One that is off validates under any host.
#[test]
fn an_admission_that_is_off_or_unnamed_builds_nothing() {
    let mut off = admitting(single(), sends());
    for admission in off.admissions.values_mut() {
        admission.enabled = false;
        admission.mode = AdmissionMode::Enforce;
    }
    let stating_no_band = AppliedSpec::validate(&off);
    assert!(stating_no_band.is_ok(), "under a host that states no band");
    let mut unnamed = admitting(single(), sends());
    unnamed.bindings[0].admission = None;
    for document in [off, unnamed] {
        let applied = validated(&document).expect("nothing is on");
        assert!(applied.engine().admitted().is_none());
        assert!(!applied.needs().loads);
    }
}

/// An admission in `enforce` is built under a host that holds requests:
/// the engine keeps the words of its hold, and says that it holds. A
/// `share` under 1 is built with it: the step that holds requests reads
/// one. Under `log-only` the engine holds nothing.
#[test]
fn an_admission_in_enforce_is_built_under_a_host_that_holds_requests() {
    let on = admitting(single(), sends());
    let logged = validated(&on).expect("under log-only");
    let admitted = logged.engine().admitted();
    assert!(admitted.is_some_and(|admitted| !admitted.holds()));
    let mut enforce = on;
    for admission in enforce.admissions.values_mut() {
        admission.mode = AdmissionMode::Enforce;
        admission.share = 0.5;
    }
    let holds = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let held = AppliedSpec::validate_in(&enforce, &holds, &[]).expect("the host holds requests");
    let admitted = held.engine().admitted();
    assert!(admitted.is_some_and(|admitted| admitted.holds()));
}

/// An admission on a binding of the plan `epd` is taken under `log-only`.
/// Its lines read the pool of the binding's prefills and of its decodes,
/// as a pair's do, and the engine keeps them. One that holds requests is
/// taken under a host that holds requests, and the engine keeps the words
/// of its hold. A host that holds none is refused `enforce` by the
/// admission's `mode`, as under any plan.
#[test]
fn an_epd_bindings_admission_holds_requests_under_a_host_that_holds_them() {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let sides = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 4 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity": 4 },
    ]);
    let logged = admitting(presets.expect("presets"), sides);
    let taken = validated(&logged).expect("in this build");
    let admitted = taken.engine().admitted().expect("an admission is on");
    assert!(admitted.has_lines() && !admitted.holds());
    assert_eq!(admitted.of_binding(0), Some(0));

    let mut enforce = logged;
    for admission in enforce.admissions.values_mut() {
        admission.mode = AdmissionMode::Enforce;
    }
    let holds = StageRegistry::builtin()
        .stating_priorities()
        .holding_requests();
    let held = AppliedSpec::validate_in(&enforce, &holds, &[]);
    let held = held.expect("a host that holds requests");
    let admitted = held.engine().admitted().expect("an admission is on");
    assert!(admitted.has_lines() && admitted.holds());

    // A host that holds no request is refused `enforce` by the
    // admission's `mode`, as under any plan.
    let Err(refused) = validated(&enforce) else {
        panic!("a host that holds no request takes `enforce`");
    };
    let SpecError::NotInBuild { path, .. } = refused else {
        panic!("another refusal: {refused}");
    };
    assert_eq!(path, "admissions.batch.mode");
}

/// A line of the `encode` side is taken on a binding of the plan `epd`
/// where its sum reads what the encoders report: such a line only gates.
/// The document then asks its host for the load reports. A `sent.` term in
/// such a line is noted by the sum's path, with what this build does not
/// run.
#[test]
fn a_line_of_the_encode_side_is_taken_where_it_reads_reports() {
    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let sides = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 4 },
        { "pool": "encode", "used": { "load.queued": 1 }, "capacity": 4 },
    ]);
    let mut gated = admitting(presets.expect("presets"), sides);
    gated.view.max_report_age_ms = Some(15_000);
    let taken = validated(&gated).expect("in this build");
    let admitted = taken.engine().admitted().expect("an admission is on");
    assert!(admitted.has_lines() && !admitted.holds());
    assert!(taken.needs().loads, "a line reads the reports");
}

/// A line that names a signal, in its sum or as its capacity, is built.
/// No stage of the document reads a signal, so it asks its host no
/// cells beside a decision's rows: a line's values come with the load
/// reports, which the document asks already. So does a document whose
/// line names signals alone: the shape check holds every admission with
/// lines to one line that counts the engine's own sends, and that line
/// asks the reports.
#[test]
fn a_line_that_names_a_signal_is_built() {
    let declare = |mut document: PolicySpec| {
        let held = SignalSpec {
            unit: "tokens".into(),
            max_age_ms: Some(1_000),
            across_ranks: AcrossRanks::default(),
        };
        document.signals.insert("held".into(), held);
        document
    };
    let summed = json!([{ "used": { "sent.requests": 1, "signal.held": 1 }, "capacity": 4 }]);
    let bounded = json!([{ "used": { "sent.requests": 1 }, "capacity": "signal.held" }]);
    let alone = json!([
        { "used": { "sent.requests": 1 }, "capacity": 4 },
        { "used": { "signal.held": 1 }, "capacity": "signal.held" },
    ]);
    for lines in [summed, bounded, alone] {
        let document = declare(admitting(single(), lines));
        let built = validated(&document).expect("in this build");
        assert!(built.engine().admitted().is_some());
        let needs = built.needs();
        assert!(needs.loads && !needs.signal_cells);
    }
}

/// What this build does not run of an admission that is on is refused by
/// its path, as a thing that is not in this build: a line of the `encode`
/// pool whose sum names a `sent.` term, and two bindings whose profiles
/// keep two counts of sends on one side. A `share` under 1 beside
/// `log-only` is taken, and a binding that lists labels keeps its
/// admission.
#[test]
fn what_this_build_does_not_run_of_an_admission_is_noted_by_its_path() {
    let on = admitting(single(), sends());

    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let sides = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 4 },
        { "pool": "encode", "used": { "sent.requests": 1 }, "capacity": 4 },
    ]);
    // A line of the `encode` side only gates: no count takes an encoder's
    // send, so a `sent.` term in its sum is refused by the sum's path.
    let three_sided = admitting(presets.expect("presets"), sides);
    assert_eq!(
        lacks(&three_sided),
        (
            "admissions.batch.lines[1].used".to_owned(),
            super::ENCODE_LINE_COUNTS_SENDS
        )
    );

    // A share under 1 is a part of the room between a host's own sends
    // and what the reports state. The one judge of both modes reads it,
    // so the document is taken under `log-only`: its admission keeps a
    // booking, and the engine says so where the document is applied. At
    // the whole share it keeps none.
    let mut shared = on.clone();
    for admission in shared.admissions.values_mut() {
        admission.share = 0.5;
    }
    let books = |document: &PolicySpec| {
        let applied = validated(document).expect("in this build");
        let admitted = applied.engine().admitted();
        admitted.is_some_and(|admitted| admitted.holds())
    };
    assert!(books(&shared), "log-only at a share under 1");
    assert!(!books(&on), "log-only at the whole share");

    // A binding that lists labels keeps its admission: the lines count the
    // workers that the labels keep.
    let mut labelled = on;
    labelled.view.labels = vec!["tier=gold".to_owned()];
    labelled.bindings[0].matcher.labels = vec!["tier=gold".to_owned()];
    let built = validated(&labelled).expect("in this build");
    assert!(built.engine().admitted().is_some());

    // A second binding of the admission, for another model, whose profile
    // ends a send at another time: the line reads the first one's count.
    // A profile states that time where a stage of it reads the count.
    let presets = PolicySpec::preset("least_load").expect("a built-in preset");
    let mut two = admitting(presets, sends());
    let mut slow = two.profiles["least_load"].clone();
    slow.sent_ttl_ms = Some(9_000);
    two.profiles.insert("slow".to_owned(), slow);
    let mut second = two.bindings[0].clone();
    second.matcher.model = "slow-*".to_owned();
    second.profile = Some("slow".to_owned());
    two.bindings.insert(0, second);
    let at = "bindings[1].admission".to_owned();
    assert_eq!(lacks(&two), (at, SECOND_TALLY));
    // The same two under one time keep one count.
    for profile in two.profiles.values_mut() {
        profile.sent_ttl_ms = Some(9_000);
    }
    assert!(validated(&two).is_ok());
}

/// `document` under the generation 1, whose first binding names the
/// admission `batch`: on, with no line, under `limits` and the share
/// `share`.
fn limiting(mut document: PolicySpec, limits: Value, share: f64) -> PolicySpec {
    let written = json!({ "enabled": true, "limits": limits, "share": share });
    let admission: Admission = serde_json::from_value(written).expect("a well-formed admission");
    document.generation = 1;
    document.admissions.insert("batch".to_owned(), admission);
    document.bindings[0].admission = Some(BindingAdmission::Named("batch".to_owned()));
    document
}

/// An admission that states limits and no line is turned on with its
/// limits alone. The engine keeps them and no line, so the document asks
/// its host no report and no band, and the engine leases no send for a
/// line. The admission's `share` scales each budget: what a line lacks
/// under a share is noted of no admission without a line. Beside a
/// sessions rule that keeps its picks from the profile the admissions
/// keep no count of their own: a limit counts no send. A limit of tokens
/// asks each request's size, and a limit by tenant each request's tenant.
#[test]
fn an_admission_with_no_line_is_turned_on_with_its_limits_alone() {
    let requests = json!([{ "by": "admission", "requests_per_minute": 8 }]);
    let counted = validated(&limiting(single(), requests, 0.5)).expect("in this build");
    let engine = counted.engine();
    let admitted = engine.admitted().expect("an admission is on");
    assert!(admitted.has_limits() && !admitted.has_lines());
    assert!(
        admitted.named_at(0),
        "the binding names an admission that is on"
    );
    assert_eq!(
        admitted.of_binding(0),
        None,
        "and none that holds a request"
    );
    assert_eq!(
        engine.seat_flags() & ADMISSIONS,
        0,
        "no line: no lease and no count out of line"
    );
    assert!(!counted.needs().loads && !counted.needs().prompt_size);
    assert_eq!(engine.asks_of_callers(), (false, false));
    let limit = &admitted.limits_of(0)[0];
    let passed = |_: &u32| limit.charge(0, 0, 0) == Answer::Passed;
    assert_eq!(
        (0..8).filter(passed).count(),
        4,
        "half of eight requests a minute"
    );

    // The default key is the tenant: its host states each request's.
    let tokens = json!([{ "tokens_per_minute": 1000 }]);
    let catalog = StageRegistry::builtin().stating_tenants();
    let sized = AppliedSpec::validate_in(&limiting(single(), tokens, 1.0), &catalog, &[]);
    let sized = sized.expect("in this build");
    assert!(
        sized.needs().prompt_size,
        "a limit of tokens charges each request's size"
    );
    assert_eq!(
        sized.engine().asks_of_callers(),
        (true, false),
        "a limit by tenant reads each request's tenant"
    );

    // A line that counts sends asks a count of the admissions' own, for
    // the picks a sessions rule keeps from the profile. A limit counts no
    // send: an admission with no line keeps no such count, under such a
    // rule too.
    let requests = json!([{ "by": "admission", "requests_per_minute": 8 }]);
    let mut kept = limiting(single(), requests, 1.0);
    let rule = json!({ "sticky_header": "x-session-id", "rule_placed": "untold" });
    kept.view.headers = vec!["x-session-id".to_owned()];
    kept.bindings[0].sessions = Some(serde_json::from_value(rule).expect("a well-formed rule"));
    let kept = validated(&kept).expect("in this build");
    let admitted = kept.engine().admitted().expect("an admission is on");
    assert_eq!(admitted.untold_counts(), 0, "no line: no count of sends");
}

/// An admission of lines and limits is turned on with both: the engine
/// keeps its lines as before, and its limits beside them. A limit under
/// the plan `epd` is taken as a line is: an encode request is charged at
/// its first decision, as its pair is.
#[test]
fn an_admission_of_lines_and_limits_is_turned_on_with_both() {
    let mut both = admitting(single(), sends());
    let limits = json!([{ "by": "admission", "requests_per_minute": 8 }]);
    for admission in both.admissions.values_mut() {
        admission.limits = serde_json::from_value(limits.clone()).expect("well-formed limits");
    }
    let counted = validated(&both).expect("in this build");
    let engine = counted.engine();
    let admitted = engine.admitted().expect("an admission is on");
    assert!(admitted.has_limits() && admitted.has_lines());
    assert_eq!(admitted.of_binding(0), Some(0));
    assert_eq!(admitted.limits_of(0).len(), 1);
    assert_ne!(engine.seat_flags() & ADMISSIONS, 0);
    assert_eq!(
        engine.asks_of_callers(),
        (false, true),
        "the lines read the band"
    );

    let presets = PolicySpec::epd_presets("round_robin", "round_robin", "round_robin");
    let three_sided = limiting(presets.expect("presets"), limits, 1.0);
    let charged = validated(&three_sided).expect("in this build");
    let admitted = charged.engine().admitted();
    assert!(admitted.is_some_and(|admitted| admitted.has_limits() && !admitted.has_lines()));
}

/// A sessions rule that keeps its picks from the profile tells no count of
/// sends of them. A line that counts sends reads the admissions' own count
/// of them beside its side's: one count a pool, whatever the bindings say
/// of such a rule. So a spec that drops the rule keeps the count, and a
/// pick an earlier spec kept has a count to land in at its send.
#[test]
fn a_line_that_counts_sends_builds_the_admissions_own_count_of_them() {
    let keeps = |mut document: PolicySpec, binding: usize| {
        let rule = json!({ "sticky_header": "x-session-id", "rule_placed": "untold" });
        document.view.headers = vec!["x-session-id".to_owned()];
        let rule = serde_json::from_value(rule).expect("a well-formed rule");
        document.bindings[binding].sessions = Some(rule);
        document
    };
    let own_counts = |document: &PolicySpec| {
        let applied = validated(document).expect("the document validates");
        let admitted = applied.engine().admitted();
        admitted.expect("an admission that is on").untold_counts()
    };
    assert_eq!(own_counts(&keeps(admitting(single(), sends()), 0)), 1);
    let mut beside = admitting(single(), sends());
    let mut other = beside.bindings[0].clone();
    other.matcher.model = "other-*".to_owned();
    other.admission = None;
    beside.bindings.push(other);
    assert_eq!(
        own_counts(&keeps(beside, 1)),
        1,
        "the rule of a binding that names no admission"
    );
    assert_eq!(
        own_counts(&admitting(single(), sends())),
        1,
        "no rule keeps a pick, and the count stands"
    );
    // A pair's two pools keep a count each.
    let presets = PolicySpec::pair_presets("round_robin", "round_robin");
    let sides = json!([
        { "pool": "prefill", "used": { "sent.requests": 1 }, "capacity": 4 },
        { "pool": "decode", "used": { "sent.requests": 1 }, "capacity": 4 },
    ]);
    let pair = admitting(presets.expect("the pair presets"), sides);
    assert_eq!(own_counts(&keeps(pair, 0)), 2, "one count a pool");
}

/// A line that names the tokens left to prefill has the engine keep a
/// count of its side's sends under a floor: the mean prefill of the
/// profile that the side's first binding names, and that parameter's
/// default where the profile writes none. The lines size a request and a
/// send by it. The document asks its host for the load reports and for
/// each request's size, as a line that prices its sends by their tokens
/// does, and its sends are told with what their workers hold. A line of
/// `sent.tokens` sizes nothing.
#[cfg(feature = "in-process")]
#[test]
fn a_line_of_the_tokens_left_to_prefill_is_built_with_its_sides_floor() {
    let left = || json!([{ "used": { "sent.uncached_tokens": 1 }, "capacity": 4000 }]);
    let lines_of = |applied: &AppliedSpec| {
        let admitted = applied.engine().admitted();
        let admitted = admitted.expect("an admission is on");
        admitted.lines(0, "a-model").expect("the admission's lines")
    };
    let sized = validated(&admitting(single(), left())).expect("in this build");
    assert!(sized.needs().loads && sized.needs().prompt_size);
    assert!(sized.engine().credits_a_remainder(), "a send's holding");
    let lines = lines_of(&sized);
    assert!(lines.sized());
    assert_eq!(lines.left(4_096, 4_096), 1_024, "never under the floor");
    assert_eq!(lines.left(4_096, 1_000), 3_096, "less the holding");
    assert_eq!(lines.left(500, 0), 500, "never over the prompt");

    let written = json!({
        "apiVersion": "smg.policy/v1",
        "profiles": {
            "p": { "score": [{ "least-load": { "mean_prefill_tokens": 2048 } }], "pick": "best" }
        },
        "bindings": [{ "profile": "p" }]
    });
    let written: PolicySpec = serde_json::from_value(written).expect("a well-formed document");
    let floored = validated(&admitting(written, left())).expect("in this build");
    assert_eq!(lines_of(&floored).left(4_096, 4_096), 2_048, "its own");

    let by_tokens = json!([{ "used": { "sent.tokens": 1 }, "capacity": 4000 }]);
    let whole = validated(&admitting(single(), by_tokens)).expect("in this build");
    assert!(!lines_of(&whole).sized());
    assert!(!whole.engine().credits_a_remainder());
}
