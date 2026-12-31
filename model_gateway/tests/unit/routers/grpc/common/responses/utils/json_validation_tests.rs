use serde::de::{
    value::{BoolDeserializer, BytesDeserializer, Error as ValueDeError},
    Deserialize, DeserializeSeed,
};
use serde_json::Value;

use super::{function_call_status, is_valid_json, KeyCheck, ValidJson};

#[test]
fn is_valid_json_matches_serde_json_value_across_valid_invalid_and_edge_cases() {
    let mut cases: Vec<String> = [
        // Empty and whitespace
        "",
        "   \t\r\n  ",
        // Valid primitives
        "null",
        "true",
        "false",
        "0",
        "-0",
        "42",
        "-42",
        "9223372036854775807",
        "-9223372036854775808",
        "18446744073709551615",
        "1.5",
        "-1e-10",
        "1e308",
        r#""""#,
        r#""hello""#,
        r#""🌊aé中""#,
        r#""a\nb\tc\r\f\b\"\\\/\u0041\uD83C\uDF0A""#,
        // Valid containers and duplicate keys
        "[]",
        "{}",
        "[1, true, null, \"x\", {\"k\": [1, 2, 3]}]",
        r#"{"k":1,"k":2,"nested":{"a":[null,false,-3.25]}}"#,
        " { \t \"a\" : [ 1 , 2 ] \r\n } ",
        // Truncated / syntax errors / trailing tokens
        "{",
        "[",
        r#"{"a": "b""#,
        r#"{"a": 1,"}"#,
        r#"{"a": 1,}"#,
        "[1,]",
        "{a:1}",
        "tr",
        "nu",
        "fa",
        concat!("tr", "u"),
        concat!("fal", "s"),
        "01",
        "-01",
        "1.",
        "1e",
        "1e+",
        ".5",
        "+1",
        "NaN",
        "Infinity",
        "\"\x00\"",
        "\"\n\"",
        r#""\x""#,
        r#""\u123""#,
        r#""\u123g""#,
        "{} 1",
        "true false",
        "123abc",
        "[1] [2]",
        // Lone UTF-16 surrogates (where IgnoredAny diverges from Value)
        r#""\uD800""#,
        r#""\uDC00""#,
        r#""\uD800\u0041""#,
        r#"{"\uD800":1}"#,
        r#"{"a":["\uD800"]}"#,
        // Out-of-range f64 numbers (where IgnoredAny diverges from Value)
        "1e309",
        "-1e400",
        r#"{"a":1e400}"#,
        "[1e309]",
        // serde_json private RawValue sentinel edge cases
        r#"{"$serde_json::private::RawValue":"123"}"#,
        r#"{"$serde_json::private::RawValue":"{\"nested\":true}"}"#,
        r#"{"$serde_json::private::RawValue":"not-json"}"#,
        r#"{"$serde_json::private::RawValue":123}"#,
        r#"{"$serde_json::private::RawValue":"null","extra":1}"#,
        r#"{"$serde_json::private::RawValue":" 123"}"#,
        r#"{"$serde_json::private::RawValue":"123\n"}"#,
        r#"{"$serde_json::private::RawValue":"\t123"}"#,
        r#"{"$serde_json::private::RawValue":"123\r"}"#,
        r#"{"a":1,"$serde_json::private::RawValue":"not-json"}"#,
        r#"{"a":1,"$serde_json::private::RawValue":" 123"}"#,
        r#"{"outer":{"$serde_json::private::RawValue":"not-json"}}"#,
        r#"{"outer":{"$serde_json::private::RawValue":" 123"}}"#,
        r#"{"outer":{"$serde_json::private::RawValue":"[1,2]"}}"#,
    ]
    .into_iter()
    .map(str::to_owned)
    .collect();

    // Exact recursion-depth boundary (128 passes, 129 fails under Value).
    for depth in [127usize, 128, 129] {
        cases.push(format!("{}{}", "[".repeat(depth), "]".repeat(depth)));
        cases.push(format!(
            "{}1{}",
            r#"{"a":"#.repeat(depth),
            "}".repeat(depth)
        ));
    }

    for input in &cases {
        let expected = serde_json::from_str::<Value>(input).is_ok();
        let got = is_valid_json(input);
        assert_eq!(got, expected, "parity mismatch on input: {input:?}");
        assert_eq!(
            function_call_status(Some("tool_calls"), input),
            if expected { "completed" } else { "incomplete" },
            "function_call_status mismatch on input: {input:?}"
        );
    }

    // Confirm why ValidJson is needed over IgnoredAny: IgnoredAny diverges from Value here.
    assert!(serde_json::from_str::<serde::de::IgnoredAny>(r#""\uD800""#).is_ok());
    assert!(!is_valid_json(r#""\uD800""#));
    assert!(serde_json::from_str::<serde::de::IgnoredAny>("1e309").is_ok());
    assert!(!is_valid_json("1e309"));
    let depth_129 = format!("{}{}", "[".repeat(129), "]".repeat(129));
    assert!(serde_json::from_str::<serde::de::IgnoredAny>(&depth_129).is_ok());
    assert!(!is_valid_json(&depth_129));
}

#[test]
fn validator_expecting_messages_describe_json_value_and_key() {
    let mut fallback = false;
    let val_err = ValidJson(&mut fallback)
        .deserialize(BytesDeserializer::<ValueDeError>::new(&[]))
        .expect_err("bytes must fail ValidJson");
    assert!(!fallback);
    assert!(
        val_err.to_string().contains("any valid JSON value"),
        "unexpected ValidJson error: {val_err}"
    );

    let key_err = KeyCheck::deserialize(BoolDeserializer::<ValueDeError>::new(true))
        .err()
        .expect("bool must fail KeyCheck");
    assert!(
        key_err.to_string().contains("a JSON object key"),
        "unexpected KeyCheck error: {key_err}"
    );

    // Fallback flag stays false for ordinary objects and non-first sentinel keys, and flips true
    // only on a first-key RawValue sentinel.
    for fast_input in [
        r#"{"a":1}"#,
        r#"{"a":1,"$serde_json::private::RawValue":"not-json"}"#,
    ] {
        let mut fallback = false;
        let mut de = serde_json::Deserializer::from_str(fast_input);
        assert!(ValidJson(&mut fallback).deserialize(&mut de).is_ok());
        assert!(de.end().is_ok());
        assert!(!fallback, "unexpected fallback on {fast_input}");
    }
    let mut fallback = false;
    let mut de = serde_json::Deserializer::from_str(r#"{"$serde_json::private::RawValue":"123"}"#);
    assert!(ValidJson(&mut fallback).deserialize(&mut de).is_err());
    assert!(fallback, "first-key sentinel must trigger Value fallback");
}

#[cfg(all(
    feature = "jemalloc-stats",
    not(target_env = "msvc"),
    not(target_env = "musl")
))]
#[test]
fn is_valid_json_avoids_value_dom_allocations_on_large_payloads() {
    use std::hint::black_box;

    use crate::routers::grpc::testing::bytes_allocated_during;

    // Prove the allocator counter is live before asserting zero allocations.
    assert!(
        bytes_allocated_during(|| {
            let probe = black_box(Vec::<u8>::with_capacity(256));
            black_box(probe);
        }) >= 256
    );

    let flat_64k = format!(r#"{{"payload":"{}"}}"#, "x".repeat(64 * 1024));
    let mut nested_64k = String::with_capacity(72 * 1024);
    nested_64k.push_str(r#"{"edits":["#);
    for i in 0..800 {
        if i > 0 {
            nested_64k.push(',');
        }
        nested_64k.push_str(&format!(
            r#"{{"id":{i},"ok":true,"score":0.5,"meta":{{"path":"src/file_{i}.rs","tag":"v1"}}}}"#
        ));
    }
    nested_64k.push_str("]}");

    // Baseline Value materialization allocates heavily on the 64 KiB nested payload.
    let value_bytes = bytes_allocated_during(|| {
        assert!(serde_json::from_str::<Value>(black_box(&nested_64k)).is_ok());
    });
    assert!(
        value_bytes > 100 * 1024,
        "expected Value DOM to allocate >100 KiB, got {value_bytes}"
    );

    // Flat and nested unescaped JSON allocate zero bytes.
    assert_eq!(
        bytes_allocated_during(|| {
            assert!(is_valid_json(black_box(&flat_64k)));
        }),
        0,
        "flat 64 KiB JSON must allocate 0 bytes"
    );
    assert_eq!(
        bytes_allocated_during(|| {
            assert!(is_valid_json(black_box(&nested_64k)));
        }),
        0,
        "nested 64 KiB JSON must allocate 0 bytes"
    );
    assert_eq!(
        bytes_allocated_during(|| {
            assert_eq!(
                function_call_status(Some("tool_calls"), black_box(&nested_64k)),
                "completed"
            );
        }),
        0,
        "function_call_status on nested 64 KiB JSON must allocate 0 bytes"
    );

    // 100k-deep invalid nesting stops at depth 128 without O(depth) heap growth.
    let deep_100k = format!("{}{}", "[".repeat(100_000), "]".repeat(100_000));
    let deep_bytes = bytes_allocated_during(|| {
        assert!(!is_valid_json(black_box(&deep_100k)));
    });
    assert!(
        deep_bytes <= 8192,
        "100k-deep nesting must stop at depth 128 with bounded error alloc, got {deep_bytes}"
    );
}
