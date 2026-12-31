use std::collections::{BTreeMap, HashMap};

use super::{pick_prost_fields, ServerInfo};
use crate::{sglang_proto, tokenspeed_proto};

const TWO_TO_63: f64 = 9_223_372_036_854_775_808.0;
const LARGEST_I64_F64: f64 = 9_223_372_036_854_774_784.0;

fn num(n: f64) -> prost_types::Value {
    prost_types::Value {
        kind: Some(prost_types::value::Kind::NumberValue(n)),
    }
}

fn prost_struct(entries: &[(&str, f64)]) -> prost_types::Struct {
    prost_types::Struct {
        fields: entries
            .iter()
            .map(|&(k, v)| (k.to_string(), num(v)))
            .collect::<BTreeMap<_, _>>(),
    }
}

#[test]
fn non_finite_numbers_are_omitted_by_pick_prost_fields_and_server_info() {
    let report = prost_struct(&[
        ("nan", f64::NAN),
        ("neg_nan", -f64::NAN),
        ("pos_inf", f64::INFINITY),
        ("neg_inf", f64::NEG_INFINITY),
        ("ok", 16.0),
    ]);
    let mut labels = HashMap::new();
    pick_prost_fields(
        &mut labels,
        &report,
        &["nan", "neg_nan", "pos_inf", "neg_inf", "ok"],
    );
    assert_eq!(labels.get("nan"), None);
    assert_eq!(labels.get("neg_nan"), None);
    assert_eq!(labels.get("pos_inf"), None);
    assert_eq!(labels.get("neg_inf"), None);
    assert_eq!(labels.get("ok").map(String::as_str), Some("16"));

    let sglang = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
        server_args: Some(prost_struct(&[
            ("tp_size", f64::NAN),
            ("dp_size", f64::INFINITY),
            ("pp_size", f64::NEG_INFINITY),
            ("page_size", 16.0),
        ])),
        ..Default::default()
    }))
    .to_labels();
    assert!(!sglang.contains_key("tp_size"));
    assert!(!sglang.contains_key("dp_size"));
    assert!(!sglang.contains_key("pp_size"));
    assert_eq!(sglang.get("page_size").map(String::as_str), Some("16"));

    let ts = ServerInfo::TokenSpeed(Box::new(tokenspeed_proto::GetServerInfoResponse {
        server_args: Some(prost_struct(&[
            ("context_length", f64::NAN),
            ("max_total_tokens", f64::INFINITY),
            ("vocab_size", 32000.0),
        ])),
        ..Default::default()
    }))
    .to_labels();
    assert!(!ts.contains_key("context_length"));
    assert!(!ts.contains_key("max_total_tokens"));
    assert_eq!(ts.get("vocab_size").map(String::as_str), Some("32000"));
}

#[test]
fn i64_out_of_range_floats_do_not_saturate_into_i64_bounds() {
    let below_i64_min = (-TWO_TO_63).next_down();
    let report = prost_struct(&[
        ("two_to_63", TWO_TO_63),
        ("huge_pos", 1e20),
        ("below_min", below_i64_min),
        ("huge_neg", -1e20),
    ]);
    let mut labels = HashMap::new();
    pick_prost_fields(
        &mut labels,
        &report,
        &["two_to_63", "huge_pos", "below_min", "huge_neg"],
    );
    assert_ne!(
        labels.get("two_to_63").map(String::as_str),
        Some("9223372036854775807"),
        "2^63 must not saturate to i64::MAX"
    );
    assert_eq!(
        labels.get("two_to_63").map(String::as_str),
        Some(TWO_TO_63.to_string().as_str())
    );
    assert_eq!(
        labels.get("huge_pos").map(String::as_str),
        Some(1e20_f64.to_string().as_str())
    );
    assert_ne!(
        labels.get("below_min").map(String::as_str),
        Some("-9223372036854775808"),
        "values below i64::MIN must not saturate to i64::MIN"
    );
    assert_eq!(
        labels.get("below_min").map(String::as_str),
        Some(below_i64_min.to_string().as_str())
    );
    assert_eq!(
        labels.get("huge_neg").map(String::as_str),
        Some((-1e20_f64).to_string().as_str())
    );

    let sglang = ServerInfo::Sglang(Box::new(sglang_proto::GetServerInfoResponse {
        server_args: Some(prost_struct(&[("max_total_tokens", TWO_TO_63)])),
        ..Default::default()
    }))
    .to_labels();
    assert_eq!(
        sglang.get("max_total_tokens").map(String::as_str),
        Some(TWO_TO_63.to_string().as_str())
    );
}

#[test]
fn exact_i64_boundaries_and_integers_format_without_float_rounding() {
    let report = prost_struct(&[
        ("largest_i64_f64", LARGEST_I64_F64),
        ("i64_min", -TWO_TO_63),
        ("neg_largest", -LARGEST_I64_F64),
        ("pos_one", 1.0),
        ("neg_one", -1.0),
        ("neg_int", -42.0),
        ("two_to_53", 9_007_199_254_740_992.0),
    ]);
    let mut labels = HashMap::new();
    pick_prost_fields(
        &mut labels,
        &report,
        &[
            "largest_i64_f64",
            "i64_min",
            "neg_largest",
            "pos_one",
            "neg_one",
            "neg_int",
            "two_to_53",
        ],
    );
    assert_eq!(
        labels.get("largest_i64_f64").map(String::as_str),
        Some("9223372036854774784")
    );
    assert_eq!(
        labels.get("i64_min").map(String::as_str),
        Some("-9223372036854775808")
    );
    assert_eq!(
        labels.get("neg_largest").map(String::as_str),
        Some("-9223372036854774784")
    );
    assert_eq!(labels.get("pos_one").map(String::as_str), Some("1"));
    assert_eq!(labels.get("neg_one").map(String::as_str), Some("-1"));
    assert_eq!(labels.get("neg_int").map(String::as_str), Some("-42"));
    assert_eq!(
        labels.get("two_to_53").map(String::as_str),
        Some("9007199254740992")
    );
}

#[test]
fn zeros_fractions_and_subnormals_preserve_unset_and_float_formatting() {
    let subnormal = f64::MIN_POSITIVE / 2.0;
    let report = prost_struct(&[
        ("pos_zero", 0.0),
        ("neg_zero", -0.0),
        ("pos_frac", 0.5),
        ("neg_frac", -0.5),
        ("mixed_pos", 1.25),
        ("mixed_neg", -3.75),
        ("subnormal", subnormal),
    ]);
    let mut labels = HashMap::new();
    pick_prost_fields(
        &mut labels,
        &report,
        &[
            "pos_zero",
            "neg_zero",
            "pos_frac",
            "neg_frac",
            "mixed_pos",
            "mixed_neg",
            "subnormal",
        ],
    );
    assert_eq!(labels.get("pos_zero"), None);
    assert_eq!(labels.get("neg_zero"), None);
    assert_eq!(labels.get("pos_frac").map(String::as_str), Some("0.5"));
    assert_eq!(labels.get("neg_frac").map(String::as_str), Some("-0.5"));
    assert_eq!(labels.get("mixed_pos").map(String::as_str), Some("1.25"));
    assert_eq!(labels.get("mixed_neg").map(String::as_str), Some("-3.75"));
    assert_eq!(
        labels.get("subnormal").map(String::as_str),
        Some(subnormal.to_string().as_str())
    );
}
