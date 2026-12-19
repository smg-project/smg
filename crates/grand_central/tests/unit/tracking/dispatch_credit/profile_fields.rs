//! Cases of a profile's two fields of the dispatch credit: a zero limit or
//! delay and one with no reader refused at the field, a document with no
//! reader, and the canonical form with and without them.

use super::*;

#[test]
fn a_zero_limit_is_refused_at_the_profiles_field() {
    let (catalog, _) = catalog();
    assert_eq!(
        document(Some(0)).validate_in(&catalog, &[]).err(),
        Some(SpecError::BadField {
            path: "profiles.work.sent_ttl_ms".into(),
            value: "0".into(),
            reason: "above zero",
        })
    );
}

#[test]
fn a_limit_without_a_reader_is_refused_at_the_profiles_field() {
    let mut document = PolicySpec::preset("random").expect("a preset");
    document
        .profiles
        .get_mut("random")
        .expect("the profile")
        .sent_ttl_ms = Some(71);
    assert_eq!(
        document.validate().err(),
        Some(SpecError::BadField {
            path: "profiles.random.sent_ttl_ms".into(),
            value: "71".into(),
            reason: "a limit a stage of this profile or a bound admission load limit reads",
        })
    );
}

#[test]
fn a_zero_report_delay_is_refused_at_the_profiles_field() {
    let (catalog, _) = catalog();
    assert_eq!(
        delayed(None, 0).validate_in(&catalog, &[]).err(),
        Some(SpecError::BadField {
            path: "profiles.work.sent_report_delay_ms".into(),
            value: "0".into(),
            reason: "above zero",
        })
    );
}

#[test]
fn a_report_delay_without_a_reader_is_refused_at_the_profiles_field() {
    let mut document = PolicySpec::preset("random").expect("a preset");
    document
        .profiles
        .get_mut("random")
        .expect("the profile")
        .sent_report_delay_ms = Some(71);
    assert_eq!(
        document.validate().err(),
        Some(SpecError::BadField {
            path: "profiles.random.sent_report_delay_ms".into(),
            value: "71".into(),
            reason: "a delay a stage of this profile or a bound admission load limit reads",
        })
    );
}

#[test]
fn a_document_with_no_reader_keeps_no_send_tallies() {
    let engine = PolicySpec::preset("random")
        .expect("a preset")
        .validate()
        .expect("a valid document");
    assert!(engine.sent_credits.is_empty());
    send(&engine, &row(173, 3), START, TOKENS);
    assert!(engine.sent_credits.is_empty());
}

#[test]
fn an_unset_limit_leaves_a_documents_canonical_form_and_digest_intact() {
    let canonical = format!(
        r#"{{"apiVersion":"{API_VERSION}","generation":0,"profiles":{{"work":{{"filter":["healthy"],"score":["least-requests"],"pick":"best"}}}},"bindings":[]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&canonical).expect("an existing document");
    assert_eq!(
        serde_json::to_string(&document).expect("the form"),
        canonical
    );
    assert_eq!(
        document.digest().expect("a digest").to_string(),
        "sha256:fb74e315e20d570138ef27e3dbcc2aa23ac26ab9bc329926a9ee2d3a99f203a0"
    );
    let mut v1_baseline = document;
    v1_baseline.view.max_block_hashes = 256;
    assert_eq!(
        v1_baseline.digest().expect("a digest").to_string(),
        "sha256:5d615ed114ca79046283cd72596dd3428baa2ec110170a5bb72ea4bc525b1ade"
    );
}

#[test]
fn a_written_report_delay_stands_in_a_documents_canonical_form() {
    let canonical = format!(
        r#"{{"apiVersion":"{API_VERSION}","generation":0,"profiles":{{"work":{{"filter":["healthy"],"score":["least-load"],"pick":"best","sent_report_delay_ms":5}}}},"bindings":[]}}"#
    );
    let document: PolicySpec = serde_json::from_str(&canonical).expect("a document");
    assert_eq!(
        serde_json::to_string(&document).expect("the form"),
        canonical
    );
    let profile = document.profiles.get(POOL).expect("the profile");
    assert_eq!(profile.sent_report_delay_ms, Some(5));
}
