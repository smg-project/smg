use super::{FilterSpec, PickSpec, PolicySpec, ScoreSpec};
use crate::document::spec::API_VERSION;

#[test]
fn added_stages_reject_nonfinite_yaml_floats_at_every_level() {
    for raw in [".nan", ".inf", "-.inf"] {
        for yaml in [
            format!("custom-stage:\n  threshold: {raw}\n"),
            format!("custom-stage:\n  nested:\n    weight: {raw}\n"),
            format!("custom-stage:\n  bounds:\n    - 0.5\n    - {raw}\n"),
        ] {
            let score_err = serde_yaml::from_str::<ScoreSpec>(&yaml)
                .expect_err(&format!("ScoreSpec must reject {raw}: {yaml}"));
            assert!(
                score_err.to_string().contains("finite"),
                "unexpected ScoreSpec error for {raw}: {score_err}"
            );

            let filter_err = serde_yaml::from_str::<FilterSpec>(&yaml)
                .expect_err(&format!("FilterSpec must reject {raw}: {yaml}"));
            assert!(
                filter_err.to_string().contains("finite"),
                "unexpected FilterSpec error for {raw}: {filter_err}"
            );

            let pick_err = serde_yaml::from_str::<PickSpec>(&yaml)
                .expect_err(&format!("PickSpec must reject {raw}: {yaml}"));
            assert!(
                pick_err.to_string().contains("finite"),
                "unexpected PickSpec error for {raw}: {pick_err}"
            );
        }

        let doc = format!(
            "apiVersion: {API_VERSION}\nprofiles:\n  default:\n    filter:\n      - custom-filter:\n          limit: {raw}\n    score:\n      - least-load\n    pick: best\n"
        );
        let doc_err = serde_yaml::from_str::<PolicySpec>(&doc)
            .expect_err(&format!("PolicySpec must reject {raw}"));
        assert!(
            doc_err.to_string().contains("finite"),
            "unexpected PolicySpec error for {raw}: {doc_err}"
        );
    }
}

#[test]
fn added_stages_preserve_finite_floats_and_explicit_null() {
    let yaml = "custom-stage:\n  zero: 0.0\n  rate: 0.25\n  neg: -3.5\n  big: 1.0e12\n  bounds:\n    - 0.5\n    - 1.5\n  absent: null\n  flag: true\n  label: ok\n  count: 7\n";
    let expected = serde_json::json!({
        "zero": 0.0,
        "rate": 0.25,
        "neg": -3.5,
        "big": 1.0e12,
        "bounds": [0.5, 1.5],
        "absent": null,
        "flag": true,
        "label": "ok",
        "count": 7,
    });

    let ScoreSpec::Added { name, written } = serde_yaml::from_str::<ScoreSpec>(yaml).unwrap()
    else {
        panic!("expected ScoreSpec::Added");
    };
    assert_eq!(name, "custom-stage");
    assert_eq!(written, expected);

    let FilterSpec::Added { name, written } = serde_yaml::from_str::<FilterSpec>(yaml).unwrap()
    else {
        panic!("expected FilterSpec::Added");
    };
    assert_eq!(name, "custom-stage");
    assert_eq!(written, expected);

    let PickSpec::Added { name, written } = serde_yaml::from_str::<PickSpec>(yaml).unwrap() else {
        panic!("expected PickSpec::Added");
    };
    assert_eq!(name, "custom-stage");
    assert_eq!(written, expected);

    let json = r#"{"custom-stage":{"rate":0.25,"absent":null}}"#;
    let ScoreSpec::Added { written, .. } = serde_json::from_str::<ScoreSpec>(json).unwrap() else {
        panic!("expected ScoreSpec::Added from JSON");
    };
    assert_eq!(written, serde_json::json!({"rate": 0.25, "absent": null}));
}
