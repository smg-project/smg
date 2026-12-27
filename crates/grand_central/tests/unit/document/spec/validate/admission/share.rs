use serde_json::json;

use super::*;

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

#[cfg(feature = "in-process")]
#[test]
fn no_host_refuses_auto_and_a_host_that_states_no_count_is_alone() {
    let limits = json!([{ "by": "admission", "requests_per_minute": 600 }]);
    let written = holding(json!({ "share": "auto", "rate_limits": limits }));
    let left_out = holding(json!({ "rate_limits": limits }));
    let held = holding(admission(json!({ "share": "auto" })));
    let numbered = holding(admission(json!({ "share": 0.5 })));
    let kept = |document: &PolicySpec, host: StageRegistry| {
        let built = document.validate_in(&host, &[]);
        let built = built.expect("no host refuses the share");
        let admitted = built.admitted().expect("an admission is on");
        (admitted.awaits_hosts(), admitted.alone())
    };
    for document in [&written, &left_out, &held] {
        assert_eq!(
            kept(document, StageRegistry::builtin().holding_requests()),
            (false, true)
        );
        let stating = StageRegistry::builtin().holding_requests().stating_hosts();
        assert_eq!(kept(document, stating), (true, false));
        let unread = StageRegistry::builtin()
            .holding_requests()
            .reading_no_share();
        assert_eq!(kept(document, unread), (false, false));
        let unread = StageRegistry::builtin()
            .holding_requests()
            .reading_no_share()
            .stating_hosts();
        assert_eq!(kept(document, unread), (false, false));
    }
    for host in [
        StageRegistry::builtin().holding_requests(),
        StageRegistry::builtin().holding_requests().stating_hosts(),
    ] {
        assert_eq!(kept(&numbered, host), (false, false), "a number");
    }
    let off = listing(admission(json!({ "share": "auto" })));
    assert!(off.validate().is_ok());
}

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
    let mut whole = auto.clone();
    whole.share = 1.0;
    assert!(!whole.share_is_auto());
    assert_eq!(written(&whole), Some(json!(1.0)));
    assert_eq!(whole, read(Some(json!(1))));
    let mut moved = auto.clone();
    moved.share = 0.5;
    assert!(!moved.share_is_auto());
    assert_eq!(written(&moved), Some(json!(0.5)));
    let mut numbered = read(Some(json!(0.25)));
    numbered.share = 0.0;
    assert!(numbered.share_is_auto());
    assert_eq!(written(&numbered), None);
    assert_eq!(numbered, auto);
}
