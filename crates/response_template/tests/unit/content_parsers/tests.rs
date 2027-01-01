use serde_json::json;

use super::{cut_delimited, parse_sentinel_index, restore_delimited, Content, ContentParser};
use crate::error::Taint;

fn reference_restore_delimited(text: &str, captured: &[String]) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('\x01') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        let span = after.find('\x02').and_then(|end| {
            let digits = &after[..end];
            let i: usize = digits.parse().ok()?;
            let span = captured.get(i).filter(|_| i.to_string() == digits)?;
            Some((span, end))
        });
        match span {
            Some((span, end)) => {
                out.push_str(&serde_json::to_string(span).unwrap_or_default());
                rest = &after[end + 1..];
            }
            None => {
                out.push('\x01');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

#[test]
fn parse_sentinel_index_matches_canonical_decimal_roundtrip() {
    let max_str = usize::MAX.to_string();
    let cases = [
        "",
        "0",
        "00",
        "01",
        "007",
        "+0",
        "+1",
        "+10",
        "-0",
        "-1",
        " 0",
        "0 ",
        "1",
        "9",
        "10",
        "42",
        "100",
        "1a",
        "1_0",
        "1+0",
        &max_str,
        "999999999999999999999999999999999999",
    ];
    for digits in cases {
        let expected = digits
            .parse::<usize>()
            .ok()
            .filter(|i| i.to_string() == digits);
        assert_eq!(parse_sentinel_index(digits), expected, "digits={digits:?}");
    }
}

#[test]
fn cut_delimited_presizes_and_writes_sentinels_across_multidigit_spans() {
    let mut captured = Vec::new();
    let plain = "no delimiters present here";
    let unchanged = cut_delimited(plain, "<|", "|>", &mut captured);
    assert_eq!(unchanged, plain);
    assert!(unchanged.capacity() >= plain.len());
    assert!(captured.is_empty());

    let mut input = String::from("[");
    for i in 0..12 {
        if i > 0 {
            input.push_str(", ");
        }
        input.push_str("<|val-");
        input.push_str(&i.to_string());
        input.push_str("|>");
    }
    input.push_str(", <|unclosed");
    let cut = cut_delimited(&input, "<|", "|>", &mut captured);
    assert!(cut.capacity() >= input.len());
    assert_eq!(captured.len(), 12);
    assert_eq!(
        cut,
        "[\x010\x02, \x011\x02, \x012\x02, \x013\x02, \x014\x02, \x015\x02, \x016\x02, \x017\x02, \x018\x02, \x019\x02, \x0110\x02, \x0111\x02, <|unclosed"
    );
    assert_eq!(captured[0], "val-0");
    assert_eq!(captured[11], "val-11");

    let mut utf8_cap = Vec::new();
    let utf8_cut = cut_delimited("«»«é😀»", "«", "»", &mut utf8_cap);
    assert_eq!(utf8_cut, "\x010\x02\x011\x02");
    assert_eq!(utf8_cap, vec!["", "é😀"]);
}

#[test]
fn restore_delimited_matches_reference_across_canonical_noncanonical_and_escaped_spans() {
    let mut all_c0 = String::new();
    for b in 0u8..0x20 {
        all_c0.push(char::from(b));
    }
    let captured: Vec<String> = vec![
        "plain".into(),
        "quote\"slash\\end".into(),
        "line1\nline2\r\ttab\x08\x0c".into(),
        all_c0,
        "é😀日".into(),
        "\x012\x02".into(),
        String::new(),
        "seven".into(),
        "eight".into(),
        "nine".into(),
        "ten-span".into(),
        "eleven\"span\n".into(),
    ];

    let probe = concat!(
        "[\x010\x02, \x011\x02, \x012\x02, \x013\x02, \x014\x02, \x015\x02, \x016\x02, ",
        "\x0110\x02, \x0111\x02, ",
        "\x0100\x02, \x0101\x02, \x01+0\x02, \x01+1\x02, \x01-1\x02, \x01\x02, \x011a\x02, ",
        "\x0112\x02, \x0199999999999999999999999999999999\x02, ",
        "\x01\x010\x02, \x010"
    );
    let actual = restore_delimited(probe, &captured);
    let expected = reference_restore_delimited(probe, &captured);
    assert_eq!(actual, expected);

    // Non-canonical and out-of-range sentinels must remain untouched verbatim.
    assert!(actual.contains("\x0100\x02"));
    assert!(actual.contains("\x0101\x02"));
    assert!(actual.contains("\x01+0\x02"));
    assert!(actual.contains("\x01+1\x02"));
    assert!(actual.contains("\x01-1\x02"));
    assert!(actual.contains("\x0112\x02"));
    assert!(actual.ends_with("\x01\"plain\", \x010"));

    // End-to-end JSON dialect parse through Content::parse with 11 delimited spans.
    let args = json!({
        "unquoted_keys": true,
        "string_delims": [["<|\"|>", "<|\"|>"]]
    });
    let content = Content::new(ContentParser::Json, Some(&args)).expect("valid json content");
    let mut raw = String::from("{");
    for i in 0..11 {
        if i > 0 {
            raw.push(',');
        }
        raw.push_str(&format!("k{i}:<|\"|>v{i}\"\\\n\t\x00<|\"|>"));
    }
    raw.push('}');
    let mut taint = Taint::default();
    let parsed = content.parse(&raw, &mut taint).expect("parses as json");
    let obj = parsed.as_object().expect("json object");
    assert_eq!(obj.len(), 11);
    assert_eq!(obj["k0"], json!("v0\"\\\n\t\x00"));
    assert_eq!(obj["k10"], json!("v10\"\\\n\t\x00"));
}
