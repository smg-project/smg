//! `prefer-labels`: soft worker-label preference with optional load-bounded
//! spillover (`cap`).

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use std::collections::BTreeMap;

use smg_grand_central::{
    document::{
        BorrowParams, Capacity, FilterSpec, FilterStage, LoadCapParams, PolicySpec,
        PreferLabelsParams, SpecError, API_VERSION,
    },
    engine::{
        Candidate, Constraints, Decision, Engine, LoadRow, PoolFacts, RequestFacts, Scratch,
        Target, WorkerId,
    },
    load::{SignalCell, SignalCells},
    stages::{Lifecycle, StageRegistry},
    tracking::{Lease, Side},
};

const NOW: u64 = 10_000_000;
const CAP_SIGNAL: &str = "kv_cap";
const USED_SIGNAL: &str = "kv_used";
const SIGNALS: usize = 2;

fn document_with(view: &str, signals: &str, profile: &str) -> PolicySpec {
    let mut parts = vec![format!("apiVersion: {API_VERSION}")];
    if !view.is_empty() {
        parts.push(format!("view: {view}"));
    }
    if !signals.is_empty() {
        parts.push(format!("signals: {signals}"));
    }
    parts.push(format!("profiles:\n  p: {profile}"));
    serde_yaml::from_str(&parts.join("\n")).expect("a policy document")
}

fn document(filters: &str) -> PolicySpec {
    document_with(
        r#"{ labels: ["pp_size=8", "zone=a"] }"#,
        "",
        &format!("{{ filter: [{filters}], pick: passthrough }}"),
    )
}

fn policy(filters: &str) -> Engine {
    document(filters).validate().expect("a valid policy")
}

fn refused(filters: &str) -> SpecError {
    document(filters).validate().expect_err("a refused policy")
}

fn row(position: u32, labels: u64, in_flight: u32) -> Candidate {
    let mut row = Candidate::default();
    row.position = position;
    row.id = WorkerId(u64::from(position) + 1);
    row.health.healthy = true;
    row.labels = labels;
    row.in_flight = in_flight;
    row.load_sampled_at_micros = NOW;
    row
}

fn row_with_load(position: u32, labels: u64, resident_tokens: u32) -> Candidate {
    let mut candidate = row(position, labels, 0);
    candidate.load = Some({
        let mut load = LoadRow::default();
        load.resident_tokens = resident_tokens;
        load.resident_counted = true;
        load
    });
    candidate
}

fn request<'a>(cells: Option<&'a SignalCells>) -> RequestFacts<'a> {
    let mut facts = RequestFacts::default();
    facts.now_micros = NOW;
    facts.signal_cells = cells;
    facts
}

fn kept(engine: &Engine, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Vec<u32> {
    let filter = &engine.profiles()[0].filters[0];
    let cx = Constraints::default();
    let mut kept: Vec<u32> = rows.iter().map(|row| row.position).collect();
    filter.retain(facts, rows, &cx, &mut kept);
    kept
}

fn picked(engine: &Engine, facts: &RequestFacts<'_>, rows: &[Candidate]) -> Option<WorkerId> {
    let mut pool = PoolFacts::default();
    pool.pool_size = rows.len() as u32;
    let decision = engine.decide(
        facts,
        &pool,
        rows,
        &Constraints::default(),
        &mut Scratch::new(),
    );
    assert!(
        !matches!(decision, Decision::Shed(_)),
        "a soft filter sheds nothing"
    );
    decision
        .pick()
        .and_then(|pick| pick.targets.first().map(|target| target.id))
}

#[test]
fn a_document_with_prefer_labels_round_trips_and_its_digest_ignores_key_order() {
    let rule = r#"{"prefer-labels":{"labels":["pp_size=8"],"without":["zone=a"],"cap":{"under":2,"used":{"candidate.in_flight":1,"load.resident_tokens":0.5}}}}"#;
    let spec = document(&format!(r#""healthy",{rule}"#));
    let FilterSpec::Params(FilterStage::PreferLabels(PreferLabelsParams {
        labels,
        without,
        cap: Some(LoadCapParams { used, under, .. }),
        ..
    })) = &spec.profiles["p"].filter[1]
    else {
        panic!("the rule reads as its typed form");
    };
    assert_eq!(labels, &["pp_size=8"]);
    assert_eq!(without, &["zone=a"]);
    assert_eq!(
        used,
        &BTreeMap::from([
            ("candidate.in_flight".to_string(), 1.0),
            ("load.resident_tokens".to_string(), 0.5),
        ])
    );
    assert_eq!(under, &Capacity::Fixed(2.0));

    let json = serde_json::to_string(&spec).expect("serializes");
    let from_json: PolicySpec = serde_json::from_str(&json).expect("json round trip");
    assert_eq!(from_json, spec);

    let yaml = serde_yaml::to_string(&spec).expect("yaml");
    let from_yaml: PolicySpec = serde_yaml::from_str(&yaml).expect("yaml round trip");
    assert_eq!(from_yaml, spec);

    let reordered = document(
        r#""healthy",{"prefer-labels":{"cap":{"used":{"load.resident_tokens":0.5,"candidate.in_flight":1},"under":2},"without":["zone=a"],"labels":["pp_size=8"]}}"#,
    );
    assert_eq!(
        reordered.digest().expect("digest"),
        spec.digest().expect("digest")
    );
    spec.validate().expect("validates");
}

#[test]
fn bare_null_empty_and_added_entries_are_refused() {
    // Bare name refused at the filter entry.
    assert_eq!(
        refused(r#""prefer-labels""#),
        SpecError::BadField {
            path: "profiles.p.filter[0]".to_owned(),
            value: "prefer-labels".to_owned(),
            reason: "a filter with its labels: { prefer-labels: { labels } } or { prefer-labels: { without } }",
        }
    );

    // YAML null under the key is refused at parse with the rule's own path.
    let yaml = format!(
        "apiVersion: {API_VERSION}\nview:\n  labels: [pp_size=8]\nprofiles:\n  p:\n    filter:\n      - prefer-labels:\n    pick: random\n"
    );
    let slipped = serde_yaml::from_str::<PolicySpec>(&yaml)
        .expect_err("null under prefer-labels")
        .to_string();
    assert!(
        slipped.starts_with("profiles.p.filter[0].prefer-labels: ")
            && slipped.contains("expected a rule with `labels` or `without`"),
        "{slipped}"
    );

    // JSON null under the key is refused the same way.
    let json_null = serde_json::from_str::<PolicySpec>(&format!(
        r#"{{"apiVersion":"{API_VERSION}","profiles":{{"p":{{"filter":[{{"prefer-labels":null}}],"pick":"random"}}}}}}"#
    ))
    .expect_err("json null")
    .to_string();
    assert!(
        json_null.contains("expected a rule with `labels` or `without`"),
        "{json_null}"
    );

    // Empty `{}` has neither `labels` nor `without`.
    assert_eq!(
        refused(r#"{"prefer-labels":{}}"#),
        SpecError::BadStage {
            path: "profiles.p.filter[0].prefer-labels".to_owned(),
            reason: "prefer-labels requires at least one selector in `labels` or `without`"
                .to_owned(),
        }
    );

    // FilterSpec::Added under a built-in typed filter name is refused.
    let mut built = document(r#""healthy""#);
    built
        .profiles
        .get_mut("p")
        .expect("profile")
        .filter
        .push(FilterSpec::Added {
            name: "prefer-labels".to_owned(),
            written: serde_json::json!({ "labels": ["pp_size=8"] }),
        });
    assert_eq!(
        built
            .validate_in(&StageRegistry::builtin(), &[])
            .map(|_| ()),
        Err(SpecError::BadField {
            path: "profiles.p.filter[1]".to_owned(),
            value: "prefer-labels".to_owned(),
            reason: "a filter added in code: a built-in's parameters are typed",
        })
    );
}

#[test]
fn label_selectors_must_be_unique_disjoint_and_listed_in_view_labels() {
    assert_eq!(
        refused(r#"{"prefer-labels":{"labels":["missing=1"]}}"#),
        SpecError::LabelNotListed {
            path: "profiles.p.filter[0].prefer-labels.labels[0]".to_owned(),
            name: "missing=1".to_owned(),
        }
    );
    assert_eq!(
        refused(r#"{"prefer-labels":{"without":["missing=1"]}}"#),
        SpecError::LabelNotListed {
            path: "profiles.p.filter[0].prefer-labels.without[0]".to_owned(),
            name: "missing=1".to_owned(),
        }
    );
    assert_eq!(
        refused(r#"{"prefer-labels":{"labels":["pp_size=8","pp_size=8"]}}"#),
        SpecError::Duplicate {
            path: "profiles.p.filter[0].prefer-labels.labels".to_owned(),
            name: "pp_size=8".to_owned(),
        }
    );
    assert_eq!(
        refused(r#"{"prefer-labels":{"without":["zone=a","zone=a"]}}"#),
        SpecError::Duplicate {
            path: "profiles.p.filter[0].prefer-labels.without".to_owned(),
            name: "zone=a".to_owned(),
        }
    );
    assert_eq!(
        refused(r#"{"prefer-labels":{"labels":["pp_size=8"],"without":["pp_size=8"]}}"#),
        SpecError::BadField {
            path: "profiles.p.filter[0].prefer-labels.without".to_owned(),
            value: "pp_size=8".to_owned(),
            reason: "disjoint from `labels`: no worker can both carry and lack one selector",
        }
    );
}

#[test]
fn cap_parameters_and_request_only_rules_are_validated() {
    let at = "profiles.p.filter[0].prefer-labels.cap";
    for (rule, field, written, why) in [
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{},"under":2}}"#,
            "used",
            "{}",
            "at least one field with its coefficient",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"load.nothing":1},"under":2}}"#,
            "used",
            "load.nothing",
            "a field this build reads",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"signal.missing":1},"under":2}}"#,
            "used",
            "signal.missing",
            "a signal the document declares",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":0},"under":2}}"#,
            "used.candidate.in_flight",
            "0",
            "a finite number other than zero, of magnitude at most 1e15",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1e16},"under":2}}"#,
            "used.candidate.in_flight",
            "10000000000000000",
            "a finite number other than zero, of magnitude at most 1e15",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1},"under":0}}"#,
            "under",
            "0",
            "a finite number above zero",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1},"under":-1}}"#,
            "under",
            "-1",
            "a finite number above zero",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1},"under":"signal.missing"}}"#,
            "under",
            "signal.missing",
            "a signal the document declares",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1},"under":"load.capacity"}}"#,
            "under",
            "load.capacity",
            "a declared signal, written signal.<name>",
        ),
        (
            r#"{"labels":["pp_size=8"],"cap":{"used":{"request.prompt_tokens":1,"request.max_output_tokens":1},"under":100}}"#,
            "used",
            "request.max_output_tokens",
            "at least one field or signal of the worker beside the request's own values",
        ),
    ] {
        let error = refused(&format!(r#"{{"prefer-labels":{rule}}}"#));
        assert_eq!(error.field_path(), format!("{at}.{field}"), "{rule}");
        assert!(
            matches!(&error, SpecError::BadField { value, reason, .. } if value == written && *reason == why),
            "{rule}: {error}"
        );
    }

    // Request-only `used` IS valid when `under` is a declared worker signal.
    let signal_cap = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        &format!("{{ {CAP_SIGNAL}: {{ unit: tokens }} }}"),
        &format!(
            r#"{{ filter: [{{ prefer-labels: {{ labels: ["pp_size=8"], cap: {{ used: {{ request.prompt_tokens: 1 }}, under: "signal.{CAP_SIGNAL}" }} }} }}], pick: random }}"#
        ),
    );
    let engine = signal_cap.validate().expect("signal under validates");
    assert!(engine.needs().signal_cells && engine.needs().prompt_size);

    // Duplicate key in `used` and unknown fields are refused at parse.
    for bad_json in [
        r#"{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1,"candidate.in_flight":2},"under":2}}"#,
        r#"{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1},"under":2,"extra":1}}"#,
        r#"{"labels":["pp_size=8"],"extra":1}"#,
    ] {
        let err = serde_json::from_str::<PolicySpec>(&format!(
            r#"{{"apiVersion":"{API_VERSION}","view":{{"labels":["pp_size=8"]}},"profiles":{{"p":{{"filter":[{{"prefer-labels":{bad_json}}}],"pick":"random"}}}}}}"#
        ))
        .expect_err("parse refusal");
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn sent_ttl_ms_and_needs_reflect_cap_terms() {
    let unbounded = policy(r#"{"prefer-labels":{"labels":["pp_size=8"]}}"#);
    assert!(!unbounded.needs().loads);
    assert!(!unbounded.needs().prompt_size);
    assert!(!unbounded.needs().signal_cells);
    let f = &unbounded.profiles()[0].filters[0];
    assert!(f.soft() && !f.row_wise() && !f.refuses_by_reports());

    // `sent_ttl_ms` without a `sent.` term is refused.
    let refused_ttl = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        "",
        r#"{ sent_ttl_ms: 50, filter: [{ prefer-labels: { labels: ["pp_size=8"], cap: { used: { candidate.in_flight: 1 }, under: 2 } } }], pick: random }"#,
    )
    .validate()
    .expect_err("sent_ttl_ms without sent term");
    assert_eq!(refused_ttl.field_path(), "profiles.p.sent_ttl_ms");

    // `sent_ttl_ms` with `sent.tokens` is accepted and sets `loads` + `prompt_size`.
    let with_sent = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        "",
        r#"{ sent_ttl_ms: 50, filter: [{ prefer-labels: { labels: ["pp_size=8"], cap: { used: { sent.tokens: 1 }, under: 100 } } }], pick: random }"#,
    )
    .validate()
    .expect("sent_ttl_ms with sent.tokens");
    assert!(with_sent.needs().loads && with_sent.needs().prompt_size);
    let f = &with_sent.profiles()[0].filters[0];
    assert!(f.soft() && !f.row_wise() && !f.refuses_by_reports());
}

#[test]
fn unbounded_prefer_labels_keeps_matching_and_falls_back_softly() {
    let with_pp = policy(r#"{"prefer-labels":{"labels":["pp_size=8"]}}"#);
    let rows = [row(0, 0b00, 0), row(1, 0b01, 0), row(2, 0b11, 0)];
    assert_eq!(kept(&with_pp, &request(None), &rows), [1, 2]);
    assert_eq!(picked(&with_pp, &request(None), &rows), Some(WorkerId(2)));

    // Without matching preferred rows, non-preferred rows remain untouched.
    let none_preferred = [row(0, 0b00, 0), row(1, 0b10, 0)];
    assert_eq!(kept(&with_pp, &request(None), &none_preferred), [0, 1]);
    assert_eq!(
        picked(&with_pp, &request(None), &none_preferred),
        Some(WorkerId(1))
    );

    // Combined `labels` and `without`: bit 0 set (`pp_size=8`) and bit 1 clear (`zone=a`).
    let combined = policy(r#"{"prefer-labels":{"labels":["pp_size=8"],"without":["zone=a"]}}"#);
    let mixed = [
        row(0, 0b00, 0),
        row(1, 0b01, 0),
        row(2, 0b10, 0),
        row(3, 0b11, 0),
    ];
    assert_eq!(kept(&combined, &request(None), &mixed), [1]);
}

#[test]
fn capped_prefer_labels_spills_over_and_falls_back_softly() {
    let engine = policy(
        r#"{"prefer-labels":{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1},"under":2}}}"#,
    );
    // Open preferred worker exists -> keeps only open preferred workers.
    let open = [row(0, 0b00, 0), row(1, 0b01, 2), row(2, 0b01, 1)];
    assert_eq!(kept(&engine, &request(None), &open), [2]);
    assert_eq!(picked(&engine, &request(None), &open), Some(WorkerId(3)));

    // All preferred workers at or above `under` -> spills over to non-preferred workers.
    let full = [row(0, 0b00, 3), row(1, 0b01, 2), row(2, 0b01, 2)];
    assert_eq!(kept(&engine, &request(None), &full), [0]);
    assert_eq!(picked(&engine, &request(None), &full), Some(WorkerId(1)));

    // No non-preferred workers and all preferred workers full -> keeps preferred workers softly.
    let only_full_preferred = [row(0, 0b01, 2), row(1, 0b01, 3)];
    assert_eq!(kept(&engine, &request(None), &only_full_preferred), [0, 1]);
    assert_eq!(
        picked(&engine, &request(None), &only_full_preferred),
        Some(WorkerId(1))
    );
}

#[test]
fn capped_prefer_labels_with_reports_signals_and_sends() {
    // Load report + max_report_age_ms cutoff: stale preferred report triggers spillover.
    const LIMIT_MS: u64 = 20;
    let mut spec = document(
        r#"{"prefer-labels":{"labels":["pp_size=8"],"cap":{"used":{"load.resident_tokens":1},"under":100}}}"#,
    );
    spec.view.max_report_age_ms = Some(LIMIT_MS);
    let limited = spec.validate().expect("validates");
    let mut stale_pref = row_with_load(0, 0b01, 10);
    stale_pref.load_sampled_at_micros = NOW - LIMIT_MS * 1_000 - 1;
    let general = row_with_load(1, 0b00, 500);
    assert_eq!(
        kept(&limited, &request(None), &[stale_pref, general]),
        [1],
        "stale preferred row cannot fit cap and spills to general"
    );

    // Signal cap + signal used.
    let sig_spec = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        &format!("{{ {CAP_SIGNAL}: {{ unit: tokens }}, {USED_SIGNAL}: {{ unit: tokens }} }}"),
        &format!(
            r#"{{ filter: [{{ prefer-labels: {{ labels: ["pp_size=8"], cap: {{ used: {{ "signal.{USED_SIGNAL}": 1 }}, under: "signal.{CAP_SIGNAL}" }} }} }}], pick: passthrough }}"#
        ),
    );
    let sig_engine = sig_spec.validate().expect("signal cap validates");
    let rows = [row(0, 0b00, 0), row(1, 0b01, 0)];
    // Preferred fits (50 < 100).
    let open_cells = SignalCells::new(
        vec![
            SignalCell::NONE,
            SignalCell::NONE,
            SignalCell::of(100.0, NOW),
            SignalCell::of(50.0, NOW),
        ],
        SIGNALS,
    );
    assert_eq!(kept(&sig_engine, &request(Some(&open_cells)), &rows), [1]);
    // Preferred at cap (100 >= 100) -> spills to general.
    let full_cells = SignalCells::new(
        vec![
            SignalCell::NONE,
            SignalCell::NONE,
            SignalCell::of(100.0, NOW),
            SignalCell::of(100.0, NOW),
        ],
        SIGNALS,
    );
    assert_eq!(kept(&sig_engine, &request(Some(&full_cells)), &rows), [0]);

    // DispatchCredit (`sent.requests`) with `sent_ttl_ms`.
    let sent_spec = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        "",
        r#"{ sent_ttl_ms: 25, filter: [{ prefer-labels: { labels: ["pp_size=8"], cap: { used: { sent.requests: 1 }, under: 1 } } }], pick: passthrough }"#,
    );
    let sent_engine = sent_spec.validate().expect("sent cap validates");
    let sent_rows = [row(0, 0b00, 0), row(1, 0b01, 0)];
    let mut lease = Lease::default();
    lease.issued_micros = NOW - 5_000;
    let mut target = Target::default();
    target.id = sent_rows[1].id;
    sent_engine.on_dispatched(&lease, &target, Side::Single, 0);
    assert_eq!(kept(&sent_engine, &request(None), &sent_rows), [0]);
    // After TTL expires, preferred worker is open again.
    let mut later = request(None);
    later.now_micros = NOW + 25_000;
    assert_eq!(kept(&sent_engine, &later, &sent_rows), [1]);
}

#[test]
fn borrow_round_trips_and_its_digest_ignores_key_order() {
    let rule = r#"{"prefer-labels":{"without":["pp_size=8"],"borrow":{"at_least":2,"under":1,"used":{"candidate.in_flight":1,"load.running":0.5}}}}"#;
    let spec = document(rule);
    let FilterSpec::Params(FilterStage::PreferLabels(PreferLabelsParams {
        labels,
        without,
        cap,
        borrow:
            Some(BorrowParams {
                used,
                at_least,
                under,
                ..
            }),
        ..
    })) = &spec.profiles["p"].filter[0]
    else {
        panic!("the borrow rule reads as its typed form");
    };
    assert!(labels.is_empty());
    assert_eq!(without, &["pp_size=8"]);
    assert!(cap.is_none());
    assert_eq!(at_least.to_bits(), 2.0_f64.to_bits());
    assert_eq!(
        used,
        &BTreeMap::from([
            ("candidate.in_flight".to_string(), 1.0),
            ("load.running".to_string(), 0.5),
        ])
    );
    assert_eq!(under, &Capacity::Fixed(1.0));

    let json = serde_json::to_string(&spec).expect("serializes");
    let from_json: PolicySpec = serde_json::from_str(&json).expect("json round trip");
    assert_eq!(from_json, spec);

    let yaml = serde_yaml::to_string(&spec).expect("yaml");
    let from_yaml: PolicySpec = serde_yaml::from_str(&yaml).expect("yaml round trip");
    assert_eq!(from_yaml, spec);

    let reordered = document(
        r#"{"prefer-labels":{"borrow":{"used":{"load.running":0.5,"candidate.in_flight":1},"under":1,"at_least":2},"without":["pp_size=8"]}}"#,
    );
    assert_eq!(
        reordered.digest().expect("digest"),
        spec.digest().expect("digest")
    );
    spec.validate().expect("validates");
}

#[test]
fn borrow_validation_refuses_cap_coexistence_bad_thresholds_and_request_only_rules() {
    assert_eq!(
        refused(
            r#"{"prefer-labels":{"labels":["pp_size=8"],"cap":{"used":{"candidate.in_flight":1},"under":2},"borrow":{"used":{"candidate.in_flight":1},"at_least":2,"under":1}}}"#
        ),
        SpecError::BadStage {
            path: "profiles.p.filter[0].prefer-labels".to_owned(),
            reason: "`cap` and `borrow` cannot both be set on one `prefer-labels` entry".to_owned(),
        }
    );

    let at = "profiles.p.filter[0].prefer-labels.borrow";
    for (rule, field, written, why) in [
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{},"at_least":2,"under":1}}"#,
            "used",
            "{}",
            "at least one field with its coefficient",
        ),
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{"load.nothing":1},"at_least":2,"under":1}}"#,
            "used",
            "load.nothing",
            "a field this build reads",
        ),
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{"signal.missing":1},"at_least":2,"under":1}}"#,
            "used",
            "signal.missing",
            "a signal the document declares",
        ),
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{"candidate.in_flight":0},"at_least":2,"under":1}}"#,
            "used.candidate.in_flight",
            "0",
            "a finite number other than zero, of magnitude at most 1e15",
        ),
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{"candidate.in_flight":1},"at_least":0,"under":1}}"#,
            "at_least",
            "0",
            "a finite number above zero",
        ),
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{"candidate.in_flight":1},"at_least":-2,"under":1}}"#,
            "at_least",
            "-2",
            "a finite number above zero",
        ),
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{"candidate.in_flight":1},"at_least":2,"under":0}}"#,
            "under",
            "0",
            "a finite number above zero",
        ),
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{"candidate.in_flight":1},"at_least":2,"under":"signal.missing"}}"#,
            "under",
            "signal.missing",
            "a signal the document declares",
        ),
        (
            r#"{"without":["pp_size=8"],"borrow":{"used":{"request.prompt_tokens":1},"at_least":2,"under":1}}"#,
            "used",
            "request.prompt_tokens",
            "at least one field or signal of the worker beside the request's own values",
        ),
    ] {
        let error = refused(&format!(r#"{{"prefer-labels":{rule}}}"#));
        assert_eq!(error.field_path(), format!("{at}.{field}"), "{rule}");
        assert!(
            matches!(&error, SpecError::BadField { value, reason, .. } if value == written && *reason == why),
            "{rule}: {error}"
        );
    }

    // Even when `under` is a signal, `at_least` is compared against preferred
    // workers, so request-only `used` must still be refused.
    let signal_under_req_only = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        &format!("{{ {CAP_SIGNAL}: {{ unit: tokens }} }}"),
        &format!(
            r#"{{ filter: [{{ prefer-labels: {{ without: ["pp_size=8"], borrow: {{ used: {{ request.prompt_tokens: 1 }}, at_least: 2, under: "signal.{CAP_SIGNAL}" }} }} }}], pick: random }}"#
        ),
    )
    .validate()
    .expect_err("request-only used under signal under must fail");
    assert_eq!(signal_under_req_only.field_path(), format!("{at}.used"));

    // Unknown field on `borrow` is refused at parse.
    let err = serde_json::from_str::<PolicySpec>(&format!(
        r#"{{"apiVersion":"{API_VERSION}","view":{{"labels":["pp_size=8"]}},"profiles":{{"p":{{"filter":[{{"prefer-labels":{{"without":["pp_size=8"],"borrow":{{"used":{{"candidate.in_flight":1}},"at_least":2,"under":1,"extra":true}}}}}}],"pick":"random"}}}}}}"#
    ))
    .expect_err("unknown field in borrow");
    assert!(err.to_string().contains("unknown field `extra`"), "{err}");
}

#[test]
fn borrow_sent_ttl_ms_needs_and_behavioral_routing() {
    let without_sent = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        "",
        r#"{ sent_ttl_ms: 50, filter: [{ prefer-labels: { without: ["pp_size=8"], borrow: { used: { candidate.in_flight: 1 }, at_least: 2, under: 1 } } }], pick: passthrough }"#,
    )
    .validate()
    .expect_err("sent_ttl_ms without sent term");
    assert_eq!(without_sent.field_path(), "profiles.p.sent_ttl_ms");

    let with_sent = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        "",
        r#"{ sent_ttl_ms: 50, filter: [{ prefer-labels: { without: ["pp_size=8"], borrow: { used: { sent.requests: 1 }, at_least: 2, under: 1 } } }], pick: passthrough }"#,
    )
    .validate()
    .expect("sent_ttl_ms with borrow sent.requests");
    assert!(with_sent.needs().loads && !with_sent.needs().prompt_size);
    let f = &with_sent.profiles()[0].filters[0];
    assert!(f.soft() && !f.row_wise() && !f.refuses_by_reports());

    // `without: [pp_size=8]` -> bit 0 clear (`main`) is preferred, bit 0 set (`long`) is borrowed.
    let engine = policy(
        r#"{"prefer-labels":{"without":["pp_size=8"],"borrow":{"used":{"candidate.in_flight":1},"at_least":2,"under":1}}}"#,
    );
    // Preferred has one worker below `at_least` -> no borrowing.
    let uncontested = [row(0, 0b00, 3), row(1, 0b00, 1), row(2, 0b01, 0)];
    assert_eq!(kept(&engine, &request(None), &uncontested), [0, 1]);

    // All preferred >= 2, long[0] at 0 (< 1) and long[1] at 1 -> borrows long[0] in ascending order.
    let borrowing = [
        row(0, 0b00, 2),
        row(1, 0b01, 0),
        row(2, 0b00, 2),
        row(3, 0b01, 1),
    ];
    assert_eq!(kept(&engine, &request(None), &borrowing), [0, 1, 2]);

    // Degraded (no preferred workers): keeps idle non-preferred, or falls back softly if all busy.
    let degraded_idle = [row(0, 0b01, 0), row(1, 0b01, 2)];
    assert_eq!(kept(&engine, &request(None), &degraded_idle), [0]);
    let degraded_busy = [row(0, 0b01, 2), row(1, 0b01, 3)];
    assert_eq!(kept(&engine, &request(None), &degraded_busy), [0, 1]);

    // Signal-backed `borrow` (`used` + `under`).
    let sig_engine = document_with(
        r#"{ labels: ["pp_size=8"] }"#,
        &format!("{{ {CAP_SIGNAL}: {{ unit: tokens }}, {USED_SIGNAL}: {{ unit: tokens }} }}"),
        &format!(
            r#"{{ filter: [{{ prefer-labels: {{ without: ["pp_size=8"], borrow: {{ used: {{ "signal.{USED_SIGNAL}": 1 }}, at_least: 100, under: "signal.{CAP_SIGNAL}" }} }} }}], pick: passthrough }}"#
        ),
    )
    .validate()
    .expect("signal borrow validates");
    let sig_rows = [row(0, 0b00, 0), row(1, 0b01, 0)];
    let busy_cells = SignalCells::new(
        vec![
            SignalCell::NONE,
            SignalCell::of(120.0, NOW),
            SignalCell::of(50.0, NOW),
            SignalCell::of(20.0, NOW),
        ],
        SIGNALS,
    );
    assert_eq!(
        kept(&sig_engine, &request(Some(&busy_cells)), &sig_rows),
        [0, 1]
    );
}
