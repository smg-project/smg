use std::fmt::Write as _;

use super::*;
use crate::document::spec::ScoreSpec;

#[test]
fn a_files_form_is_read_off_its_name() {
    for (name, format) in [
        ("policy.yaml", Format::Yaml),
        ("policy.yml", Format::Yaml),
        ("policy", Format::Yaml),
        (".json", Format::Yaml),
        ("policy.json", Format::Json),
        ("POLICY.JSON", Format::Json),
        ("..data/policy.json", Format::Json),
    ] {
        assert_eq!(Format::of(Path::new(name)), format, "{name}");
    }
    assert_eq!(
        (Format::Yaml.as_str(), Format::Json.as_str()),
        ("yaml", "json")
    );
}

#[test]
fn a_form_is_named_as_it_is_written() {
    for format in [Format::Yaml, Format::Json] {
        assert_eq!(Format::named(format.as_str()), Some(format));
    }
    assert_eq!(Format::named("YAML"), None);
}

fn weighed(document: &str) -> (Value, usize, usize) {
    let left = Left {
        built: Cell::new(usize::MAX),
        text: Cell::new(usize::MAX),
    };
    let read = Weighed(&left)
        .deserialize(serde_yaml::Deserializer::from_str(document))
        .expect("it reads");
    (
        read,
        usize::MAX - left.built.get(),
        usize::MAX - left.text.get(),
    )
}

const PAST_TEXT: &str =
    "reads as more than 2 bytes of text for each byte of the size bound (131072)";

#[test]
fn a_yaml_document_reads_as_the_values_json_writes() {
    let read = read_yaml(
        b"a: [1, -1, 1.5, true, ~, text, \"7\"]\n1: {true: c}\ne: &anchor [x, y]\nf: *anchor\n",
    );
    let expected = serde_json::json!({
        "a": [1, -1, 1.5, true, null, "text", "7"],
        "1": {"true": "c"},
        "e": ["x", "y"],
        "f": ["x", "y"],
    });
    assert_eq!(read, Ok(expected));
    assert_eq!(read_yaml(b""), Ok(Value::Null));

    let (read, built, text) = weighed("{a,b}");
    assert_eq!(read, serde_json::json!({"a": null, "b": null}));
    assert_eq!(
        (built, text),
        (3 * NODE + 2 * (KEY + 1), 2),
        "a map and two nulls, under two keys of a byte"
    );
    let (read, built, text) = weighed("[a,[b]]");
    assert_eq!(read, serde_json::json!(["a", ["b"]]));
    assert_eq!(
        (built, text),
        (4 * NODE + 2, 2),
        "two lists and two texts of a byte"
    );
    let Value::Array(items) = read else {
        panic!("a list reads as a list")
    };
    assert_eq!(items.capacity(), 2, "a list keeps no room it does not fill");

    let long = read_yaml(b"a: 340282366920938463463374607431768211455\nb: -18446744073709551616\n");
    let fractions = serde_json::json!({"a": u128::MAX as f64, "b": -(2f64.powi(64))});
    assert_eq!(long, Ok(fractions));

    let global = read_yaml(b"a: !!str 1\nb: !!int \"5\"\n");
    assert_eq!(global, Ok(serde_json::json!({"a": "1", "b": 5})));

    for (document, named) in [
        (
            "a: !tagged 1\n",
            "the tag `!tagged` is none JSON writes: take the tag out",
        ),
        (
            "a: !!null x\n",
            "invalid value: string \"x\", expected null",
        ),
        ("a: .inf\n", "is none JSON writes"),
        ("a: 1\na: 2\n", "the key `a` is written twice"),
    ] {
        match read_yaml(document.as_bytes()) {
            Err(message) => assert!(message.contains(named), "{document}: {message}"),
            Ok(read) => panic!("{document} read as {read}"),
        }
    }
}

#[test]
fn a_local_tag_is_refused_by_its_name_on_a_key_as_on_a_value() {
    for (document, tag) in [
        ("!mine a: 1\n", "!mine"),
        ("a:\n  !mine b: 1\n", "!mine"),
        ("{!mine a: 1}\n", "!mine"),
        ("a: [{!mine b: 1}]\n", "!mine"),
        ("? !mine [a]\n: 1\n", "!mine"),
        ("? !mine {a: 1}\n: 2\n", "!mine"),
        ("!mine &k a: 1\n", "!mine"),
        ("&k !mine a: 1\n", "!mine"),
        ("!mine \"a\": 1\n", "!mine"),
        ("!mine a:\n", "!mine"),
        ("!mine ~: 1\n", "!mine"),
        ("!MiNe a: 1\n", "!MiNe"),
        ("! a: 1\n", "!"),
        ("%TAG !e! !my-\n---\n!e!x a: 1\n", "!my-x"),
        ("a: !mine 1\n", "!mine"),
        ("a: !mine [1]\n", "!mine"),
        ("a: [!mine 1]\n", "!mine"),
        ("a: !mine {b: 1}\n", "!mine"),
        ("!mine {a: 1}\n", "!mine"),
        ("a: !MiNe 1\n", "!MiNe"),
        ("a: ! 1\n", "!"),
        ("%TAG !e! !my-\n---\na: !e!x 1\n", "!my-x"),
    ] {
        let named = format!("the tag `{tag}` is none JSON writes: take the tag out");
        match read_yaml(document.as_bytes()) {
            Err(refused) => assert!(refused.contains(&named), "{document}: {refused}"),
            Ok(read) => panic!("{document} read as {read}"),
        }
    }
}

#[test]
fn a_global_tag_is_read_as_yaml_reads_it() {
    for (document, read) in [
        ("a: !!int \"5\"\n", serde_json::json!({"a": 5})),
        ("a: !!float 5\n", serde_json::json!({"a": 5.0})),
        ("a: !!bool \"true\"\n", serde_json::json!({"a": true})),
        ("a: !!null ~\n", serde_json::json!({"a": null})),
        ("a: !!str 1\n", serde_json::json!({"a": "1"})),
        ("a: !!binary YQ==\n", serde_json::json!({"a": "YQ=="})),
        (
            "a: !<tag:example.com,2000:x> 1\n",
            serde_json::json!({"a": "1"}),
        ),
        (
            "%TAG ! tag:example.com,2000:\n---\na: !mine 1\n",
            serde_json::json!({"a": "1"}),
        ),
        (
            "%TAG !e! tag:example.com,2000:\n---\na: !e!x 1\n",
            serde_json::json!({"a": "1"}),
        ),
        ("a: !!int [1]\n", serde_json::json!({"a": [1]})),
        ("a: !!bool {b: 1}\n", serde_json::json!({"a": {"b": 1}})),
        ("!!str a: 1\n", serde_json::json!({"a": 1})),
        ("!!int 1: x\n", serde_json::json!({"1": "x"})),
        (
            "!<tag:example.com,2000:x> a: 1\n",
            serde_json::json!({"a": 1}),
        ),
        (
            "%TAG ! tag:example.com,2000:\n---\n!mine a: 1\n",
            serde_json::json!({"a": 1}),
        ),
        (
            "%TAG !e! tag:example.com,2000:\n---\n!e!x a: 1\n",
            serde_json::json!({"a": 1}),
        ),
    ] {
        assert_eq!(read_yaml(document.as_bytes()), Ok(read), "{document}");
    }
    for (document, named) in [
        (
            "a: !!int five\n",
            "invalid value: string \"five\", expected an integer",
        ),
        (
            "a: !!null \"\"\n",
            "invalid value: string \"\", expected null",
        ),
    ] {
        match read_yaml(document.as_bytes()) {
            Err(refused) => assert!(refused.contains(named), "{document}: {refused}"),
            Ok(read) => panic!("{document} read as {read}"),
        }
    }
}

#[test]
fn a_key_with_no_local_tag_reads_as_its_text() {
    let texts = read_yaml(
        b"1: a\n007: b\n0x10: c\ntrue: d\n~: e\n\"1.5\": f\n'false': g\nnull: h\n-0: i\n\"\": j\n",
    );
    let expected = serde_json::json!({
        "1": "a", "007": "b", "0x10": "c", "true": "d", "~": "e",
        "1.5": "f", "false": "g", "null": "h", "-0": "i", "": "j",
    });
    assert_eq!(texts, Ok(expected));
    assert_eq!(read_yaml(b"? \n: a\n"), Ok(serde_json::json!({"": "a"})));
    assert_eq!(
        read_yaml(b"&k a: 1\nb: {*k : 2}\nc: &v x\nd: {*v : 3}\n"),
        Ok(serde_json::json!({"a": 1, "b": {"a": 2}, "c": "x", "d": {"x": 3}}))
    );

    for document in ["{a: ~}", "{!!str a: ~}", "{&k a: ~}"] {
        let (read, built, text) = weighed(document);
        assert_eq!(read, serde_json::json!({"a": null}), "{document}");
        assert_eq!((built, text), (2 * NODE + KEY + 1, 1), "{document}");
    }

    let json = read_json(br#"{"1": 1, "true": 2, "": 3, "!mine a": 4}"#);
    assert_eq!(
        json.map_err(|refused| refused.to_string()),
        Ok(serde_json::json!({"1": 1, "true": 2, "": 3, "!mine a": 4}))
    );

    for (document, refused) in [
        (
            "? [a, b]\n: 1\n",
            "invalid type: sequence, expected a key of text at line 1 column 3",
        ),
        (
            "? {a: 1}\n: 2\n",
            "invalid type: map, expected a key of text at line 1 column 3",
        ),
        (
            "{[a]: 1}\n",
            "invalid type: sequence, expected a key of text at line 1 column 2",
        ),
        (
            "a: &k [x]\nb: {*k : 2}\n",
            "b: invalid type: sequence, expected a key of text at line 1 column 4",
        ),
    ] {
        assert_eq!(
            read_yaml(document.as_bytes()),
            Err(refused.to_owned()),
            "{document}"
        );
    }
    // The rewording is by the parser's phrase: a key that spells the phrase is reworded too,
    // where a refusal quotes the key.
    let phrase = "invalid type: map, expected a YAML tag starting with '!'";
    assert_eq!(
        read_yaml(format!("{{\"{phrase}\": 1, \"{phrase}\": 2}}").as_bytes()),
        Err("the key `invalid type: map, expected a key of text` is written twice".to_owned())
    );
}

#[test]
fn the_parser_reads_a_list_128_deep_and_a_map_127_deep() {
    let lists = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
    let maps = |depth: usize| format!("{}1{}", "{a: ".repeat(depth), "}".repeat(depth));
    assert!(read_yaml(lists(128).as_bytes()).is_ok());
    assert_eq!(
        read_yaml(lists(129).as_bytes()),
        Err("recursion limit exceeded at line 1 column 129".to_owned())
    );
    assert!(read_yaml(maps(127).as_bytes()).is_ok());
    assert_eq!(
        read_yaml(maps(128).as_bytes()),
        Err("recursion limit exceeded at line 1 column 510".to_owned())
    );
    let json = |depth: usize| format!("{}1{}", "{\"a\":".repeat(depth), "}".repeat(depth));
    assert!(read_json(json(127).as_bytes()).is_ok());
    assert!(read_json(json(128).as_bytes()).is_err());
    // 128 maps read where the innermost is empty (it holds no key); the JSON form counts the map
    // itself and refuses them.
    let hollow = |depth: usize, open: &str| {
        format!("{}{{}}{}", open.repeat(depth - 1), "}".repeat(depth - 1))
    };
    assert!(read_yaml(hollow(128, "{a: ").as_bytes()).is_ok());
    assert!(read_json(hollow(127, "{\"a\":").as_bytes()).is_ok());
    assert!(read_json(hollow(128, "{\"a\":").as_bytes()).is_err());
}

#[test]
fn a_yaml_document_reads_as_no_more_text_than_the_size_bound_may() {
    let refused = |document: String| match read_yaml(document.as_bytes()) {
        Err(message) => assert!(message.contains(PAST_TEXT), "{message}"),
        Ok(_) => panic!("{} bytes read", document.len()),
    };
    let text = "x".repeat(5_000);
    let aliases = |name: &str, count: usize| vec![name; count].join(",");
    refused(format!("[&t {text},{}]", aliases("*t", 60)));
    let mut keys = String::new();
    for key in 0..1000 {
        let _ = write!(keys, "{key:0>100}: 1,");
    }
    refused(format!("[&m {{{keys}}},{}]", aliases("*m", 2)));

    let escapes = "\\L".repeat(1000);
    let read = read_yaml(format!("\"{escapes}\"").as_bytes()).expect("it reads");
    assert_eq!(read.as_str().map(str::len), Some(3000));
}

fn refusal(format: Format, document: &[u8]) -> String {
    format
        .read(document)
        .expect_err("the document is refused")
        .to_string()
}

#[test]
fn a_read_is_the_bound_and_then_the_forms_reader() {
    let document = "apiVersion: smg.policy/v1\nprofiles:\n  default: {pick: random}\n";
    let read = Format::Yaml.read(document.as_bytes()).expect("it reads");
    assert_eq!(Format::Yaml.parse(document.as_bytes()).ok(), Some(read));
    let bound = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits");
    let over = vec![b'{'; bound + 1];
    for format in [Format::Yaml, Format::Json] {
        assert_eq!(
            refusal(format, &over),
            format!("the document is {} bytes; at most {bound}", bound + 1)
        );
    }
    let at = &over[..bound];
    assert!(refusal(Format::Yaml, at).starts_with("not a policy spec in yaml: "));
    assert!(refusal(Format::Json, at).starts_with("not a policy spec in json: "));
}

#[test]
fn a_refusal_names_its_place_and_what_a_writer_does() {
    const QUOTES: &str = "text that reads as a number, a boolean or a null is written in quotes";
    const EMPTY_SEQ: &str = "a key with nothing under it is a null: take the key out, or write []";
    const EMPTY_MAP: &str = "a key with nothing under it is a null: take the key out, or write {}";
    const NO_TEXT: &str =
        "a key with nothing under it is a null: take the key out, or write its text in quotes";
    const EMPTY_MAP_ITEM: &str =
        "a list item with nothing in it is a null: take the item out, or write {}";
    const NO_TEXT_ITEM: &str =
        "a list item with nothing in it is a null: take the item out, or write its text in quotes";
    let document = |profile: &str, more: &str| {
        format!("apiVersion: smg.policy/v1\nprofiles:\n  default: {profile}\n{more}")
    };
    let binding = |model: &str| {
        document(
            "{pick: random}",
            &format!("bindings:\n- match: {{model: {model}}}\n  profile: default\n"),
        )
    };
    for (document, refused) in [
        (
            binding("123"),
            format!("bindings[0].match.model: invalid type: integer `123`, expected a string: {QUOTES}"),
        ),
        (
            binding("true"),
            format!("bindings[0].match.model: invalid type: boolean `true`, expected a string: {QUOTES}"),
        ),
        (
            binding("~"),
            format!("bindings[0].match.model: invalid type: null, expected a string: {NO_TEXT}"),
        ),
        (
            document("{pick: random, score: }", ""),
            format!("profiles.default.score: invalid type: null, expected a sequence: {EMPTY_SEQ}"),
        ),
        (
            document("{pick: random}", "signals:\n"),
            format!("signals: invalid type: null, expected a map: {EMPTY_MAP}"),
        ),
        (
            document("{pick: random}", "view:\n"),
            format!("view: invalid type: null, expected struct ViewSpec: {EMPTY_MAP}"),
        ),
        (
            document("{pick: random}", "view:\n  headers: [~]\n"),
            format!("view.headers[0]: invalid type: null, expected a string: {NO_TEXT_ITEM}"),
        ),
        (
            document("{pick: random}", "view:\n  headers:\n  - x-tenant\n  -\n"),
            format!("view.headers[1]: invalid type: null, expected a string: {NO_TEXT_ITEM}"),
        ),
        (
            document("{pick: random}", "bindings:\n-\n"),
            format!("bindings[0]: invalid type: null, expected struct BindingSpec: {EMPTY_MAP_ITEM}"),
        ),
        (
            document("{pick: random}", "bindings:\n- labels:\n"),
            format!("bindings[0].labels: invalid type: null, expected a sequence: {EMPTY_SEQ}"),
        ),
        (
            document("{pick: random}", "view:\n  boundaries: [~]\n"),
            "view.boundaries[0]: invalid type: null, expected u32".to_owned(),
        ),
        (
            binding("!mine batch"),
            "bindings[0].match.model: the tag `!mine` is none JSON writes: take the tag out at line 5 column 18".to_owned(),
        ),
        (
            document("{!mine pick: random}", ""),
            "profiles.default: the tag `!mine` is none JSON writes: take the tag out at line 3 column 12".to_owned(),
        ),
        (
            document("{pick: random}", "!mine generation: 1\n"),
            "the tag `!mine` is none JSON writes: take the tag out".to_owned(),
        ),
    ] {
        assert_eq!(
            refusal(Format::Yaml, document.as_bytes()),
            format!("not a policy spec in yaml: {refused}"),
            "{document}"
        );
    }
    let unknown = refusal(
        Format::Yaml,
        document("{pick: random}", "more: 1\n").as_bytes(),
    );
    assert!(unknown.starts_with("not a policy spec in yaml: more: unknown field `more`"));
    assert!(
        !unknown.contains(QUOTES) && !unknown.contains(EMPTY_SEQ) && !unknown.contains(EMPTY_MAP)
    );
    let json = br#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"random"}},"bindings":[{"match":{"model":123},"profile":"default"}]}"#;
    assert_eq!(
        refusal(Format::Json, json),
        "not a policy spec in json: bindings[0].match.model: invalid type: integer `123`, expected a string"
    );
}

fn an_admissions_key_is_unknown(key: &str) {
    let refusal_of = |key: &str| {
        let document = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\nadmissions:\
             \n  batch:\n    load_limits:\n      single:\n      - limit: 4\
             \n        metrics: [{{name: sent.requests}}]\n    scheduler:\
             \n      retry_after_s: {{min: 10, max: 30}}\n      queues:\
             \n      - priority: -1\n        size: 500\n        timeout_ms: 60000\
             \n    {key}: 1\n"
        );
        refusal(Format::Yaml, document.as_bytes())
    };
    let refused = refusal_of(key);
    let named = format!("not a policy spec in yaml: admissions.batch.{key}: unknown field `{key}`");
    assert!(refused.starts_with(&named), "{refused}");
    assert_eq!(refused, refusal_of("another").replace("another", key));
}

#[test]
fn an_admission_that_writes_max_held_is_refused_as_an_unknown_key() {
    an_admissions_key_is_unknown("max_held");
}

#[test]
fn an_admission_that_writes_max_wait_ms_is_refused_as_an_unknown_key() {
    an_admissions_key_is_unknown("max_wait_ms");
}

#[test]
fn a_view_that_writes_engines_reads_as_one_that_writes_runtimes() {
    let yaml = |key: &str| {
        format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\nview:\n  {key}: [alpha, beta]\n"
        )
    };
    let json = |key: &str| {
        format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"default":{{"pick":"random"}}}},"view":{{"{key}":["alpha","beta"]}}}}"#
        )
    };
    let named = Format::Yaml.read(yaml("runtimes").as_bytes());
    let named = named.expect("it reads");
    assert_eq!(named.view.engines, ["alpha", "beta"]);
    for key in ["runtimes", "engines"] {
        let read = Format::Yaml.read(yaml(key).as_bytes()).ok();
        assert_eq!(read.as_ref(), Some(&named), "{key}");
        let read = Format::Json.read(json(key).as_bytes()).ok();
        assert_eq!(read.as_ref(), Some(&named), "{key}");
    }
}

#[test]
fn a_view_that_writes_engines_beside_runtimes_is_refused_by_both_names() {
    const TOLD: &str = "view.engines: the first name of `view.runtimes`, which the document \
                        writes too: take this key out";
    for keys in [
        "  runtimes: [alpha]\n  engines: [alpha]\n",
        "  engines: [alpha]\n  runtimes: [beta]\n",
    ] {
        let document = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\nview:\n{keys}"
        );
        assert_eq!(
            refusal(Format::Yaml, document.as_bytes()),
            format!("not a policy spec in yaml: {TOLD}"),
            "{keys}"
        );
    }
    let json = br#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"random"}},"view":{"engines":[],"runtimes":["alpha"]}}"#;
    assert_eq!(
        refusal(Format::Json, json),
        format!("not a policy spec in json: {TOLD}")
    );
}

#[test]
fn an_admission_that_writes_a_list_under_its_old_key_is_told_the_new_one() {
    for (old, new) in [("lines", "load_limits"), ("limits", "rate_limits")] {
        let yaml = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\nadmissions:\n  batch:\n    {old}: []\n"
        );
        assert_eq!(
            refusal(Format::Yaml, yaml.as_bytes()),
            format!("not a policy spec in yaml: admissions.batch.{old}: the key `{old}` is written `{new}`")
        );
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"default":{{"pick":"random"}}}},"admissions":{{"batch":{{"{old}":[]}}}}}}"#
        );
        assert_eq!(
            refusal(Format::Json, json.as_bytes()),
            format!("not a policy spec in json: admissions.batch.{old}: the key `{old}` is written `{new}`")
        );
    }
    let elsewhere = "apiVersion: smg.policy/v1\nprofiles:\n  default: {pick: random}\nlines: []\n";
    let refused = refusal(Format::Yaml, elsewhere.as_bytes());
    assert!(
        refused.starts_with("not a policy spec in yaml: lines: unknown field `lines`"),
        "{refused}"
    );
}

#[test]
fn a_sessions_rule_that_writes_sticky_header_or_headers_is_told_view_routing_key() {
    for (old, yaml_val, json_val) in [
        ("sticky_header", "x-session-id", r#""x-session-id""#),
        ("headers", "[x-session-id]", r#"["x-session-id"]"#),
    ] {
        let yaml = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\nsessions:\n  sticky:\n    {old}: {yaml_val}\n"
        );
        assert_eq!(
            refusal(Format::Yaml, yaml.as_bytes()),
            format!(
                "not a policy spec in yaml: sessions.sticky.{old}: the key `{old}` moved to `view.routing_key.sources`"
            )
        );
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"default":{{"pick":"random"}}}},"sessions":{{"sticky":{{"{old}":{json_val}}}}}}}"#
        );
        assert_eq!(
            refusal(Format::Json, json.as_bytes()),
            format!(
                "not a policy spec in json: sessions.sticky.{old}: the key `{old}` moved to `view.routing_key.sources`"
            )
        );
    }
    let elsewhere =
        "apiVersion: smg.policy/v1\nprofiles:\n  default: {pick: random}\nsticky_header: x-session-id\n";
    let refused = refusal(Format::Yaml, elsewhere.as_bytes());
    assert!(
        refused
            .starts_with("not a policy spec in yaml: sticky_header: unknown field `sticky_header`"),
        "{refused}"
    );
}

#[test]
fn a_shadow_in_its_old_form_is_told_compare() {
    const TOLD: &str = "`shadow` lists the sets of workers that get a copy of each request, as \
        `shadow: [{ labels: [lane=trial] }]`: where it names a second profile, or one for each \
        side, write this value under `compare`";
    let single = r#""profile":"live","#;
    let pair = r#""plan":"pd-pair","profile":{"prefill":"live","decode":"live"},"#;
    let both = r#""profile":"live","compare":"next","#;
    for (live, value) in [
        (single, r#""next""#),
        (pair, r#"{"prefill":"next","decode":"next"}"#),
        (pair, r#"{"decode":"next"}"#),
        (both, r#""next""#),
        (single, r#""lane=trial""#),
        (single, r#"{"labels":["lane=trial"]}"#),
    ] {
        let document = |key: &str| {
            format!(
                r#"{{"apiVersion":"smg.policy/v1","profiles":{{"live":{{"pick":"random"}},"next":{{"pick":"round-robin"}}}},"bindings":[{{"match":{{"model":"other"}},"profile":"live"}},{{{live}"{key}":{value}}}]}}"#
            )
        };
        // JSON is YAML too, so one text is read under both names.
        for format in [Format::Yaml, Format::Json] {
            let refused = refusal(format, document("shadow").as_bytes());
            let at = format!("bindings[1].shadow: {TOLD}");
            assert_eq!(
                refused,
                format!("not a policy spec in {}: {at}", format.as_str())
            );
            if live == both || value.contains('=') {
                continue;
            }
            let read = format.read(document("compare").as_bytes());
            let read = read.unwrap_or_else(|refused| panic!("{value}: {refused}"));
            assert!(read.bindings[1].compare.is_some(), "{value}");
            assert_eq!(read.validate().err(), None, "{value}");
        }
    }
}

#[test]
fn an_admission_that_writes_the_old_word_of_its_mode_is_told_the_modes_words() {
    let old = ["log", "only"].join("-");
    let yaml = format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\nadmissions:\n  batch:\n    rate_limits:\n      - requests_per_minute: 60\n        mode: {old}\n"
    );
    let refused = refusal(Format::Yaml, yaml.as_bytes());
    let begins = format!(
        "not a policy spec in yaml: admissions.batch.rate_limits[0].mode: unknown variant `{old}`"
    );
    assert!(
        refused.starts_with(&begins) && refused.contains("`count-only`"),
        "{refused}"
    );
    for mode in ["count-only", "enforce"] {
        let yaml = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\nadmissions:\n  batch:\n    scheduler:\n      mode: {mode}\n"
        );
        let refused = refusal(Format::Yaml, yaml.as_bytes());
        assert_eq!(
            refused,
            "not a policy spec in yaml: admissions.batch.scheduler.mode: the key `mode` was removed: a written `scheduler` always enforces"
        );
    }
}

#[test]
fn a_block_with_nothing_under_it_reads_as_the_key_left_out() {
    const BLOCKS: [&str; 5] = ["overload", "sessions", "compare", "canary", "admission"];
    let yaml = |more: &str| {
        format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\n\
                 bindings:\n- match: {{model: m}}\n  profile: default\n{more}"
        )
    };
    let json = |binding: &str, view: &str| {
        format!(
            "{{\"apiVersion\":\"smg.policy/v1\",\"profiles\":{{\"default\":{{\"pick\":\"random\"}}}},\
                 \"bindings\":[{{\"match\":{{\"model\":\"m\"}},\"profile\":\"default\"{binding}}}]{view}}}"
        )
    };
    let checked = |format: Format, document: String| {
        let read = format
            .read(document.as_bytes())
            .unwrap_or_else(|refused| panic!("{document}: {refused}"));
        assert!(read.validate().is_ok(), "{document}");
        read
    };
    let left_out = checked(Format::Yaml, yaml(""));
    assert_eq!(checked(Format::Json, json("", "")), left_out);
    for block in BLOCKS {
        for bare in [format!("  {block}:\n"), format!("  {block}: ~\n")] {
            assert_eq!(checked(Format::Yaml, yaml(&bare)), left_out, "{block}");
        }
        let null = format!(",\"{block}\":null");
        assert_eq!(checked(Format::Json, json(&null, "")), left_out, "{block}");
    }
    for bare in ["view:\n  routing_key:\n", "view:\n  routing_key: ~\n"] {
        assert_eq!(checked(Format::Yaml, yaml(bare)), left_out);
    }
    let null = json("", r#","view":{"routing_key":null}"#);
    assert_eq!(checked(Format::Json, null), left_out);
}

#[test]
fn a_whole_number_past_64_bits_reads_as_a_fraction_as_the_json_form_does() {
    let yaml = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    \
                    score: [{least-load: {weight: 18446744073709551616}}]\n    pick: best\n";
    let json = br#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"score":[{"least-load":{"weight":18446744073709551616}}],"pick":"best"}}}"#;
    let read = Format::Yaml
        .read(yaml.as_bytes())
        .expect("the YAML form reads");
    assert_eq!(Format::Json.read(json).ok(), Some(read));

    let refused = "generation: invalid type: floating point `1.8446744073709552e+19`, expected u64";
    let yaml = "apiVersion: smg.policy/v1\ngeneration: 18446744073709551616\n\
                    profiles:\n  default: {pick: random}\n";
    let json = br#"{"apiVersion":"smg.policy/v1","generation":18446744073709551616,"profiles":{"default":{"pick":"random"}}}"#;
    assert_eq!(
        refusal(Format::Yaml, yaml.as_bytes()),
        format!("not a policy spec in yaml: {refused}")
    );
    assert_eq!(
        refusal(Format::Json, json),
        format!("not a policy spec in json: {refused}")
    );
}

#[test]
fn a_fraction_of_a_limits_seconds_of_burst_is_refused_at_the_words_path() {
    let refused = "admissions.held.rate_limits[0].burst_s: invalid type: floating point `1.5`, \
                   expected u32";
    let yaml = "apiVersion: smg.policy/v1\nprofiles:\n  default: {pick: random}\n\
                admissions:\n  held:\n    rate_limits:\n      \
                - {requests_per_minute: 600, burst_s: 1.5}\n";
    let json = br#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"random"}},"admissions":{"held":{"rate_limits":[{"requests_per_minute":600,"burst_s":1.5}]}}}"#;
    assert_eq!(
        refusal(Format::Yaml, yaml.as_bytes()),
        format!("not a policy spec in yaml: {refused}")
    );
    assert_eq!(
        refusal(Format::Json, json),
        format!("not a policy spec in json: {refused}")
    );
}

#[test]
fn a_share_that_is_no_part_and_no_auto_is_refused_at_the_keys_path() {
    let takes = "expected a number above 0, at most 1, or the word `auto`";
    for (share, read) in [("\"half\"", "string \"half\""), ("0", "integer `0`")] {
        let refused = format!("admissions.held.share: invalid value: {read}, {takes}");
        let yaml = format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\n\
             admissions:\n  held:\n    share: {share}\n    rate_limits:\n      \
             - {{requests_per_minute: 600}}\n"
        );
        let json = format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"default":{{"pick":"random"}}}},"admissions":{{"held":{{"share":{share},"rate_limits":[{{"requests_per_minute":600}}]}}}}}}"#
        );
        assert_eq!(
            refusal(Format::Yaml, yaml.as_bytes()),
            format!("not a policy spec in yaml: {refused}")
        );
        assert_eq!(
            refusal(Format::Json, json.as_bytes()),
            format!("not a policy spec in json: {refused}")
        );
    }
}

fn weighted(number: &str) -> PolicySpec {
    let yaml = format!(
        "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    \
             score: [{{least-load: {{weight: {number}}}}}]\n    pick: best\n"
    );
    let json = format!(
        r#"{{"apiVersion":"smg.policy/v1","profiles":{{"default":{{"score":[{{"least-load":{{"weight":{number}}}}}],"pick":"best"}}}}}}"#
    );
    let read = Format::Yaml
        .read(yaml.as_bytes())
        .expect("the YAML form reads");
    match Format::Json.read(json.as_bytes()) {
        Ok(json) => assert_eq!(json, read, "the weight {number}"),
        Err(refused) => panic!("the JSON form refuses the weight {number}: {refused}"),
    }
    read
}

#[test]
fn a_number_past_single_precision_reads_alike_in_both_forms() {
    for past in [
        "340282366920938463463374607431768211455",
        "3.5e38",
        "1e39",
        // 2^128 - 2^103 - 1.
        "340282356779733661637539395458142568447",
    ] {
        let refused = weighted(past)
            .validate()
            .err()
            .map(|refused| refused.to_string());
        assert_eq!(
            refused.as_deref(),
            Some(
                "profiles.default.score[0].least-load.weight = inf is not a finite number \
                     above zero"
            ),
            "{past}"
        );
    }
    let weight = |number: &str| match &weighted(number).profiles["default"].score[0] {
        ScoreSpec::Params(stage) => stage.weight().to_bits(),
        other => panic!("{other:?}"),
    };
    assert_eq!(weight("3.4028235e38"), f32::MAX.to_bits());
    // Just over the middle of the single 1 + 2^-22 and the next above: the nearest double is that
    // middle, and its tie goes to the even single, the lower one.
    assert_eq!(
        weight("1.0000002980232238769531250000000000001"),
        (1.0 + 2.0 * f32::EPSILON).to_bits()
    );
}

fn singles(schema: &Value) -> usize {
    match schema {
        Value::Object(fields) => {
            usize::from(fields.get("format").and_then(Value::as_str) == Some("float"))
                + fields.values().map(singles).sum::<usize>()
        }
        Value::Array(items) => items.iter().map(singles).sum(),
        _ => 0,
    }
}

#[test]
fn every_field_of_single_precision_refuses_a_number_past_it_in_both_forms() {
    const ABOVE: &str = "a finite number above zero";
    const FROM: &str = "a finite number at or above zero";
    const UNIT: &str = "between 0 and 1";
    const ONE: &str = "a finite number at least 1";
    const STATED: &str = "left out: a worker's registration states this threshold, or its \
                              program's default does";
    let spec = |profile: &str, more: &str| {
        format!(r#"{{"apiVersion":"smg.policy/v1","profiles":{{"default":{profile}}}{more}}}"#)
    };
    let scorer = |name: &str, written: &str| {
        spec(
            &format!(r#"{{"score":[{{"{name}":{written}}}],"pick":"best"}}"#),
            "",
        )
    };
    let mut rows = Vec::new();
    for (name, key, range) in [
        ("least-requests", "weight", ABOVE),
        ("fewest-sessions", "weight", ABOVE),
        ("session-affinity", "weight", ABOVE),
        ("least-load", "weight", ABOVE),
        ("least-load", "kv_pressure_weight", FROM),
        ("least-load", "default_throughput", ABOVE),
        ("prefix-affinity", "weight", ABOVE),
        ("prefix-affinity", "threshold", UNIT),
        ("prefix-affinity", "decay", FROM),
        ("prefix-affinity", "temperature", FROM),
        ("prefix-affinity", "spill.rel", ONE),
        ("kv-pressure", "weight", ABOVE),
        ("kv-pressure", "spread", ABOVE),
        ("kv-pressure", "ceiling", ABOVE),
        ("warmup-slice", "weight", ABOVE),
        ("warmup-slice", "share", UNIT),
        ("warmup-slice", "thin_ratio", UNIT),
        ("warmup-slice", "miss_share", UNIT),
        ("bucket", "weight", ABOVE),
        ("bucket", "rel_threshold", ONE),
        ("consistent-hash", "weight", ABOVE),
    ] {
        let written = key.rsplit('.').fold("1e39".to_owned(), |inner, key| {
            format!(r#"{{"{key}":{inner}}}"#)
        });
        rows.push((
            scorer(name, &written),
            format!("profiles.default.score[0].{name}.{key} = inf is not {range}"),
        ));
    }
    for (name, written) in [
        ("resident-work", r#"{"weight":1e39,"request_tokens":0}"#),
        ("least-cost", r#"{"weight":1e39,"terms":{"load.queued":1}}"#),
    ] {
        rows.push((
            scorer(name, written),
            format!("profiles.default.score[0].{name}.weight = inf is not {ABOVE}"),
        ));
    }
    rows.push((
        spec(
            r#"{"pick":{"best-with-temperature":{"temperature":1e39}}}"#,
            "",
        ),
        format!("profiles.default.pick.best-with-temperature.temperature = inf is not {FROM}"),
    ));
    rows.push((
        spec(
            r#"{"pick":"random"}"#,
            r#","bindings":[{"profile":"default","overload":{"token_usage":1e39}}]"#,
        ),
        format!("bindings[0].overload.token_usage = inf is not {STATED}"),
    ));
    for (document, refused) in &rows {
        let yaml = Format::Yaml
            .read(document.as_bytes())
            .expect("the YAML form reads");
        match Format::Json.read(document.as_bytes()) {
            Ok(json) => assert_eq!(json, yaml, "{document}"),
            Err(refusal) => panic!("the JSON form refuses {document}: {refusal}"),
        }
        let check = yaml.validate().err().map(|refusal| refusal.to_string());
        assert_eq!(check.as_ref(), Some(refused), "{document}");
    }
    let schema = PolicySpec::schema_json().expect("the schema");
    let schema: Value = serde_json::from_str(&schema).expect("the schema is JSON");
    // Two rows more than fields: the three scorers of a bare weight.
    assert_eq!(
        rows.len() - 2,
        singles(&schema) + 1,
        "a field of single precision has no row here"
    );
}

#[test]
fn a_long_number_reads_as_the_nearest_double_in_both_forms() {
    for (number, nearest) in [
        ("18446744073709553665", 2f64.powi(64) + 4096.0),
        ("-18446744073709553665", -(2f64.powi(64) + 4096.0)),
        ("18446744073710621455", 1.844_674_407_371_062e19),
        ("1.7017420689181831", 1.701_742_068_918_183),
        ("1.9940575818108110", 1.994_057_581_810_811),
    ] {
        let nearest = serde_json::json!({ "a": nearest });
        assert_eq!(
            read_yaml(format!("a: {number}\n").as_bytes()),
            Ok(nearest.clone()),
            "{number}"
        );
        let json = read_json(format!(r#"{{"a":{number}}}"#).as_bytes());
        assert_eq!(
            json.map_err(|refused| refused.to_string()),
            Ok(nearest),
            "{number}"
        );
    }
}

#[test]
fn a_json_document_is_read_into_values_first() {
    const SPEC: &str = r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"random"}}}"#;
    assert!(Format::Json.read(SPEC.as_bytes()).is_ok());
    for (document, refused) in [
        (
            SPEC.replace(
                r#""profiles""#,
                r#""generation":1,"generation":2,"profiles""#,
            ),
            "the key `generation` is written twice at line 1 column 101",
        ),
        (
            SPEC.replace("}}}", r#"},"default":{"pick":"random"}}}"#),
            "the key `default` is written twice at line 1 column 98",
        ),
        (
            SPEC.replace(
                r#"{"pick":"random"}"#,
                r#"{"score":[{"least-load":{"weight":1,"weight":2}}],"pick":"best"}"#,
            ),
            "the key `weight` is written twice at line 1 column 99",
        ),
        (
            format!("{SPEC} {{}}"),
            "trailing characters at line 1 column 73",
        ),
    ] {
        assert_eq!(
            refusal(Format::Json, document.as_bytes()),
            format!("not a policy spec in json: {refused}"),
            "{document}"
        );
    }
    let nest = |depth: usize| format!("{}{}", "[".repeat(depth), "]".repeat(depth));
    assert!(read_json(nest(127).as_bytes()).is_ok());
    assert_eq!(
        read_json(nest(128).as_bytes()).map_err(|refused| refused.to_string()),
        Err("recursion limit exceeded at line 1 column 128".to_owned())
    );
}

#[test]
fn a_json_document_of_the_size_bound_is_under_both_bounds_of_the_read() {
    let bound = usize::try_from(MAX_DOCUMENT_BYTES).expect("the bound fits");
    let numbers = format!("[{}0]", "0,".repeat((bound - 3) / 2));
    assert_eq!(numbers.len(), bound - 1, "a byte under the bound");
    let read = read_json(numbers.as_bytes()).expect("the numbers read");
    assert_eq!(read.as_array().map(Vec::len), Some(bound / 2 - 1));

    let text = format!("\"{}\"", "x".repeat(bound - 2));
    let read = read_json(text.as_bytes()).expect("the text reads");
    assert_eq!(read.as_str().map(str::len), Some(bound - 2));

    let mut keys = String::from("{\"0\":0");
    let mut key = 1;
    while keys.len() + 12 < bound {
        let _ = write!(keys, ",\"{key:x}\":0");
        key += 1;
    }
    keys.push('}');
    let read = read_json(keys.as_bytes()).expect("the keys read");
    assert_eq!(read.as_object().map(Map::len), Some(key));

    let twice = format!("{{{}\"\":0}}", "\"\":0,".repeat((bound - 7) / 5));
    assert!(twice.len() > bound - 5 && twice.len() <= bound);
    assert_eq!(
        read_json(twice.as_bytes()).map_err(|refused| refused.to_string()),
        Err(format!(
            "the key `` is written twice at line 1 column {}",
            twice.len()
        ))
    );

    let past = format!("\"{}\"", "x".repeat(2 * bound + 1));
    match read_json(past.as_bytes()) {
        Err(refused) => assert!(refused.to_string().contains(PAST_TEXT), "{refused}"),
        Ok(_) => panic!("{} bytes of text read", past.len() - 2),
    }
}

#[test]
fn the_two_forms_read_three_texts_apart() {
    let read = |format: Format, generation: &str| {
        let document = match format {
            Format::Yaml => format!(
                "apiVersion: smg.policy/v1\ngeneration: {generation}\n\
                     profiles:\n  default: {{pick: random}}\n"
            ),
            Format::Json => format!(
                r#"{{"apiVersion":"smg.policy/v1","generation":{generation},"profiles":{{"default":{{"pick":"random"}}}}}}"#
            ),
        };
        format
            .read(document.as_bytes())
            .map_err(|refused| refused.to_string())
    };
    assert_eq!(read_yaml(b"a: -0\n"), Ok(serde_json::json!({"a": 0})));
    let fraction = read_json(br#"{"a":-0}"#).expect("it reads");
    assert!(fraction["a"].is_f64());
    assert!(fraction["a"].as_f64().is_some_and(f64::is_sign_negative));
    let zero = read(Format::Yaml, "0");
    assert!(zero.is_ok(), "{zero:?}");
    assert_eq!(read(Format::Yaml, "-0"), zero);
    assert_eq!(
        read(Format::Json, "-0"),
        Err(
            "not a policy spec in json: generation: invalid type: floating point `-0.0`, \
                 expected u64"
                .to_owned()
        )
    );
    assert_eq!(
        read(Format::Yaml, "1e400"),
        Err(
            "not a policy spec in yaml: generation: invalid type: string \"1e400\", \
                 expected u64"
                .to_owned()
        )
    );
    assert_eq!(
        read(Format::Json, "1e400"),
        Err("not a policy spec in json: number out of range at line 1 column 48".to_owned())
    );
    for sixteen in ["0x10", "0o20", "0b10000"] {
        assert_eq!(
            read(Format::Yaml, sixteen),
            read(Format::Yaml, "16"),
            "{sixteen}"
        );
        assert_eq!(
            read(Format::Json, sixteen),
            Err("not a policy spec in json: expected `,` or `}` at line 1 column 45".to_owned()),
            "{sixteen}"
        );
    }
    assert!(read(Format::Yaml, "16").is_ok() && read(Format::Json, "16").is_ok());
}

/// The manifest asks for `float_roundtrip` in the library's own entry; test builds have the feature
/// on through another crate, so only reading the manifest can hold that line.
#[test]
fn the_crates_manifest_asks_the_json_library_for_its_exact_reading() {
    let manifest = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"));
    let dependencies = manifest
        .split_once("\n[dependencies]\n")
        .map(|(_, rest)| rest.split("\n[").next().unwrap_or(rest))
        .expect("the manifest's dependencies");
    let entries: Vec<&str> = dependencies
        .lines()
        .filter(|line| line.starts_with("serde_json = "))
        .collect();
    let [entry] = entries.as_slice() else {
        panic!("one entry of the JSON library: {entries:?}")
    };
    let written = entry.split('#').next().unwrap_or_default();
    let features = written
        .split_once("features = [")
        .and_then(|(_, rest)| rest.split_once(']'))
        .map_or("", |(features, _)| features);
    assert!(
        features
            .split(',')
            .any(|feature| feature.trim() == "\"float_roundtrip\""),
        "{entry}"
    );
}

#[test]
fn a_list_in_a_structs_place_is_refused_in_both_forms() {
    let base_yaml = |more: &str| {
        format!("apiVersion: smg.policy/v1\nprofiles:\n  default: {{pick: random}}\n{more}")
    };
    let base_json = |more: &str| {
        format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"default":{{"pick":"random"}}}}{more}}}"#
        )
    };
    let cases = [
        (
            base_yaml("tenants:\n  \"ip:127.0.0.1\": [9]\n"),
            base_json(r#","tenants":{"ip:127.0.0.1":[9]}"#),
            "tenants.ip:127.0.0.1",
            "invalid type: sequence, expected struct TenantSpec",
        ),
        (
            base_yaml("tenants:\n  \"ip:127.0.0.1\": [1, 9]\n"),
            base_json(r#","tenants":{"ip:127.0.0.1":[1,9]}"#),
            "tenants.ip:127.0.0.1",
            "invalid type: sequence, expected struct TenantSpec",
        ),
        (
            base_yaml("tenants:\n  \"ip:127.0.0.1\": []\n"),
            base_json(r#","tenants":{"ip:127.0.0.1":[]}"#),
            "tenants.ip:127.0.0.1",
            "invalid type: sequence, expected struct TenantSpec",
        ),
        (
            base_yaml("plans:\n  pd-pair: [strict, after-prefill]\n"),
            base_json(r#","plans":{"pd-pair":["strict","after-prefill"]}"#),
            "plans.pd-pair",
            "invalid type: sequence, expected struct PdPairPlanSpec",
        ),
        (
            base_yaml("view: []\n"),
            base_json(r#","view":[]"#),
            "view",
            "invalid type: sequence, expected struct ViewSpec",
        ),
        (
            base_yaml("bindings: [[]]\n"),
            base_json(r#","bindings":[[]]"#),
            "bindings[0]",
            "invalid type: sequence, expected struct BindingSpec",
        ),
        (
            base_yaml("bindings:\n- match: []\n  profile: default\n"),
            base_json(r#","bindings":[{"match":[],"profile":"default"}]"#),
            "bindings[0].match",
            "invalid type: sequence, expected struct Match",
        ),
        (
            base_yaml("bindings:\n- match: {model: \"*\"}\n  profile: default\n  overload: []\n"),
            base_json(r#","bindings":[{"match":{"model":"*"},"profile":"default","overload":[]}]"#),
            "bindings[0].overload",
            "invalid type: sequence, expected struct OverloadSpec",
        ),
        (
            base_yaml("admissions:\n  held:\n    rate_limits: [[true]]\n"),
            base_json(r#","admissions":{"held":{"rate_limits":[[true]]}}"#),
            "admissions.held.rate_limits[0]",
            "invalid type: sequence, expected struct Fields",
        ),
        (
            "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    filter: [{has-room: [{load.running: 1}, 10, 0.25]}]\n    pick: random\n".to_owned(),
            r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"filter":[{"has-room":[{"load.running":1},10,0.25]}],"pick":"random"}}}"#.to_owned(),
            "profiles.default.filter[0].has-room",
            "invalid type: sequence, expected a rule with `used` and `capacity_per_worker`, or the bare name `has-room`",
        ),
        (
            "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    score: [{least-cost: {terms: {load.queued: 1}, unreported: {over-least: [1.5]}}}]\n    pick: best\n".to_owned(),
            r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"score":[{"least-cost":{"terms":{"load.queued":1},"unreported":{"over-least":[1.5]}}}],"pick":"best"}}}"#.to_owned(),
            "profiles.default.score[0].least-cost.unreported.over-least",
            "invalid type: sequence, expected struct RequestCost",
        ),
        (
            "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    score: [{least-cost: {terms: {load.queued: 1}, unreported: [[1.5]]}}]\n    pick: best\n".to_owned(),
            r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"score":[{"least-cost":{"terms":{"load.queued":1},"unreported":[[1.5]]}}],"pick":"best"}}}"#.to_owned(),
            "profiles.default.score[0].least-cost.unreported",
            "invalid type: sequence, expected `missing-as-zero` or `{ over-least: { request_cost } }`",
        ),
        (
            "[]\n".to_owned(),
            "[]".to_owned(),
            "",
            "invalid type: sequence, expected struct PolicySpec",
        ),
    ];
    for (yaml, json, path, message) in cases {
        for (format, bytes) in [
            (Format::Yaml, yaml.as_bytes()),
            (Format::Json, json.as_bytes()),
        ] {
            let err = format
                .read(bytes)
                .expect_err("a list where a struct map is required must be refused");
            assert_eq!(err.field_path(), path, "{format:?} {yaml}");
            let expected = if path.is_empty() {
                format!("not a policy spec in {}: {message}", format.as_str())
            } else {
                format!(
                    "not a policy spec in {}: {path}: {message}",
                    format.as_str()
                )
            };
            assert_eq!(err.to_string(), expected, "{format:?} {yaml}");
        }
    }
}

#[test]
fn sequence_fields_still_read_lists_in_both_forms() {
    let yaml = "\
apiVersion: smg.policy/v1
view:
  boundaries: [128, 512]
  headers: [x-tenant]
  zones: [us-east]
  runtimes: [sglang]
  routing_key:
    sources:
    - header: x-tenant
profiles:
  default:
    filter:
    - healthy
    - has-room:
        used: {load.running: 1}
        capacity_per_worker: 10
    score:
    - least-cost:
        terms: {load.queued: 1}
        unreported:
          over-least: {request_cost: 1.5}
    pick: best
admissions:
  held:
    rate_limits:
    - shared: true
      requests_per_minute: 600
    load_limits:
      single:
      - limit: 4
        metrics: [{name: load.running}]
bindings:
- match: {model: \"*\"}
  profile: default
";
    let json = r#"{
        "apiVersion": "smg.policy/v1",
        "view": {
            "boundaries": [128, 512],
            "headers": ["x-tenant"],
            "zones": ["us-east"],
            "runtimes": ["sglang"],
            "routing_key": { "sources": [{ "header": "x-tenant" }] }
        },
        "profiles": {
            "default": {
                "filter": ["healthy", { "has-room": { "used": { "load.running": 1 }, "capacity_per_worker": 10 } }],
                "score": [{ "least-cost": { "terms": { "load.queued": 1 }, "unreported": { "over-least": { "request_cost": 1.5 } } } }],
                "pick": "best"
            }
        },
        "admissions": {
            "held": {
                "rate_limits": [{ "shared": true, "requests_per_minute": 600 }],
                "load_limits": { "single": [{ "limit": 4, "metrics": [{ "name": "load.running" }] }] }
            }
        },
        "bindings": [{ "match": { "model": "*" }, "profile": "default" }]
    }"#;
    let from_yaml = Format::Yaml.read(yaml.as_bytes()).expect("yaml reads");
    let from_json = Format::Json.read(json.as_bytes()).expect("json reads");
    assert_eq!(from_yaml, from_json);
    assert_eq!(from_yaml.view.boundaries, [128, 512]);
    assert_eq!(from_yaml.admissions["held"].rate_limits.len(), 1);
    from_yaml.validate().expect("validates");
}

#[test]
fn unreported_refuses_bad_words_colon_slip_and_bad_map_keys() {
    let yaml_doc = |unreported: &str| {
        format!(
            "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    score:\n    - least-cost:\n        terms: {{load.queued: 1}}\n        unreported: {unreported}\n    pick: best\n"
        )
    };
    let json_doc = |unreported: &str| {
        format!(
            r#"{{"apiVersion":"smg.policy/v1","profiles":{{"default":{{"score":[{{"least-cost":{{"terms":{{"load.queued":1}},"unreported":{unreported}}}}}],"pick":"best"}}}}}}"#
        )
    };
    let base = "profiles.default.score[0].least-cost.unreported";
    let cases = [
        (
            "over-least",
            r#""over-least""#,
            base.to_owned(),
            r#"invalid value: string "over-least", expected `missing-as-zero` or `{ over-least: { request_cost } }`"#,
        ),
        (
            "nonsense",
            r#""nonsense""#,
            base.to_owned(),
            r#"invalid value: string "nonsense", expected `missing-as-zero` or `{ over-least: { request_cost } }`"#,
        ),
        (
            "\n          missing-as-zero:",
            r#"{"missing-as-zero":null}"#,
            format!("{base}.missing-as-zero"),
            "write `missing-as-zero` as a bare string with no colon, or `{ over-least: { request_cost } }`",
        ),
        (
            "{}",
            "{}",
            format!("{base}.over-least"),
            "missing field `over-least`",
        ),
        (
            "{over-least: {request_cost: 1.5}, typo: 1}",
            r#"{"over-least":{"request_cost":1.5},"typo":1}"#,
            format!("{base}.typo"),
            "unknown field `typo`, expected `over-least`",
        ),
    ];
    for (yaml_val, json_val, path, message) in cases {
        for (format, bytes) in [
            (Format::Yaml, yaml_doc(yaml_val).into_bytes()),
            (Format::Json, json_doc(json_val).into_bytes()),
        ] {
            let err = format
                .read(&bytes)
                .expect_err("malformed unreported must be refused");
            assert_eq!(err.field_path(), path, "{format:?} {yaml_val}");
            assert_eq!(
                err.to_string(),
                format!(
                    "not a policy spec in {}: {path}: {message}",
                    format.as_str()
                ),
                "{format:?} {yaml_val}"
            );
        }
    }
}

#[test]
fn a_fraction_of_a_queues_limit_percent_is_refused_at_the_words_path() {
    let refused = "admissions.held.scheduler.queues[0].limit_percent: invalid type: floating \
                   point `5.1`, expected u8";
    let yaml = "apiVersion: smg.policy/v1\nprofiles:\n  default: {pick: random}\n\
                admissions:\n  held:\n    scheduler:\n      queues:\n        \
                - {size: 8, timeout_ms: 1000, limit_percent: 5.1}\n";
    let json = br#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"random"}},"admissions":{"held":{"scheduler":{"queues":[{"size":8,"timeout_ms":1000,"limit_percent":5.1}]}}}}"#;
    assert_eq!(
        refusal(Format::Yaml, yaml.as_bytes()),
        format!("not a policy spec in yaml: {refused}")
    );
    assert_eq!(
        refusal(Format::Json, json),
        format!("not a policy spec in json: {refused}")
    );
}
