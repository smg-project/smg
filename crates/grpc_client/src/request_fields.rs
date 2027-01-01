use std::collections::HashMap;

use openai_protocol::{
    chat::ChatCompletionRequest,
    common::{ResponseFormat, StringOrArray},
    completion::CompletionRequest,
    sampling_params::SamplingParams as GenerateSamplingParams,
};

const JSON_OBJECT_SCHEMA: &str = r#"{"type":"object"}"#;

/// A structural tag is the object as it arrived, `type` included, which is what the engines' own
/// servers hand their grammar compiler.
pub fn response_format_constraint(
    request: &ChatCompletionRequest,
) -> Result<Option<(ConstraintKind, String)>, String> {
    let (kind, text) = match &request.response_format {
        Some(ResponseFormat::JsonObject) => {
            return Ok(Some((
                ConstraintKind::JsonSchema,
                JSON_OBJECT_SCHEMA.to_owned(),
            )));
        }
        Some(ResponseFormat::JsonSchema { json_schema }) => (
            ConstraintKind::JsonSchema,
            serde_json::to_string(&json_schema.schema),
        ),
        Some(format @ ResponseFormat::StructuralTag { .. }) => {
            (ConstraintKind::StructuralTag, serde_json::to_string(format))
        }
        Some(ResponseFormat::Text) | None => return Ok(None),
    };
    text.map(|text| Some((kind, text)))
        .map_err(|e| format!("Failed to serialize the response_format constraint: {e}"))
}

/// A field set aside reads as absent, which is what each engine's precedence between the body's
/// format and a tool constraint sees.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FormatSetAside {
    pub response_format: bool,
    pub grammar: bool,
}

/// The tool constraint on the output (its kind and its text), if any, and which of the chat body's
/// own format fields it sets aside.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutputConstraint {
    pub tool: Option<(String, String)>,
    pub set_aside: FormatSetAside,
}

impl OutputConstraint {
    /// A tool constraint that answers none of the body's own format fields.
    pub fn tool(tool: Option<(String, String)>) -> Self {
        Self {
            tool,
            set_aside: FormatSetAside::default(),
        }
    }
}

/// A chat body's own format constraints: its `response_format` constraint, its `ebnf` and its
/// `regex`, each `None` when set aside.
pub struct BodyFormat<'a> {
    pub format: Option<(ConstraintKind, String)>,
    pub ebnf: Option<&'a str>,
    pub regex: Option<&'a str>,
}

/// The body's own format constraints less what `set_aside` names.
pub fn body_format(
    request: &ChatCompletionRequest,
    set_aside: FormatSetAside,
) -> Result<BodyFormat<'_>, String> {
    Ok(BodyFormat {
        format: if set_aside.response_format {
            None
        } else {
            response_format_constraint(request)?
        },
        ebnf: request.ebnf.as_deref().filter(|_| !set_aside.grammar),
        regex: request.regex.as_deref().filter(|_| !set_aside.grammar),
    })
}

/// The stop sequences as the engines take them: one string or several, none when the request has no
/// `stop`.
pub fn stop_strings(stop: Option<&StringOrArray>) -> Vec<String> {
    stop.map_or_else(Vec::new, StringOrArray::to_vec)
}

/// Request validation proved the keys non-negative integers.
pub fn logit_bias_by_token_id(bias: Option<&HashMap<String, f32>>) -> HashMap<i32, f32> {
    let Some(map) = bias else {
        return HashMap::new();
    };
    let mut out = HashMap::with_capacity(map.len());
    for (key, &value) in map {
        if let Ok(id) = key.parse() {
            out.insert(id, value);
        }
    }
    out
}

/// A request's `logit_bias` for a proto keyed by the token id's text: the map as sent, empty when
/// the request has none.
pub fn logit_bias_by_token_text(bias: Option<&HashMap<String, f32>>) -> HashMap<String, f32> {
    bias.map_or_else(HashMap::new, HashMap::clone)
}

/// The kind of structured constraint a request names: a JSON schema, a regex, an EBNF grammar or a
/// structural tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConstraintKind {
    JsonSchema,
    Regex,
    Ebnf,
    StructuralTag,
}

/// The one structured constraint among `json_schema`, `regex` and `ebnf`, with its text: `None`
/// when none is named, an error when more than one is.
pub fn single_constraint(
    json_schema: Option<&str>,
    regex: Option<&str>,
    ebnf: Option<&str>,
) -> Result<Option<(ConstraintKind, String)>, String> {
    let mut named = [
        (ConstraintKind::JsonSchema, json_schema),
        (ConstraintKind::Regex, regex),
        (ConstraintKind::Ebnf, ebnf),
    ]
    .into_iter()
    .filter_map(|(kind, value)| value.map(|value| (kind, value)));
    match (named.next(), named.next()) {
        (None, _) => Ok(None),
        (Some((kind, value)), None) => Ok(Some((kind, value.to_owned()))),
        (Some(_), Some(_)) => Err("Multiple structured constraints are not allowed".to_string()),
    }
}

/// A completion request's structured constraint, by [`single_constraint`].
pub fn completion_constraint(
    request: &CompletionRequest,
) -> Result<Option<(ConstraintKind, String)>, String> {
    single_constraint(
        request.json_schema.as_deref(),
        request.regex.as_deref(),
        request.ebnf.as_deref(),
    )
}

/// A plain generate request's structured constraint, by [`single_constraint`].
pub fn plain_constraint(
    params: &GenerateSamplingParams,
) -> Result<Option<(ConstraintKind, String)>, String> {
    single_constraint(
        params.json_schema.as_deref(),
        params.regex.as_deref(),
        params.ebnf.as_deref(),
    )
}

/// Fields an engine's proto keeps optional stay optional so an absent value is absent on the wire;
/// `top_k` stays as given because each engine spells "disabled" its own way.
#[derive(Debug, Clone, PartialEq)]
pub struct PlainSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<i32>,
    pub repetition_penalty: f32,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub min_p: Option<f32>,
    pub ignore_eos: bool,
    pub skip_special_tokens: bool,
    pub no_stop_trim: bool,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub max_new_tokens: Option<u32>,
    pub min_new_tokens: Option<u32>,
    pub n: u32,
    pub sampling_seed: Option<u64>,
}

impl PlainSampling {
    /// Reads a plain generate request's sampling parameters; a value not named defaults to neutral
    /// sampling, one sequence and special tokens skipped.
    pub fn read(params: Option<&GenerateSamplingParams>) -> Self {
        let Some(p) = params else {
            return Self::default();
        };
        Self {
            temperature: p.temperature.unwrap_or(1.0),
            top_p: p.top_p.unwrap_or(1.0),
            top_k: p.top_k,
            repetition_penalty: p.repetition_penalty.unwrap_or(1.0),
            frequency_penalty: p.frequency_penalty,
            presence_penalty: p.presence_penalty,
            min_p: p.min_p,
            ignore_eos: p.ignore_eos.unwrap_or(false),
            skip_special_tokens: p.skip_special_tokens.unwrap_or(true),
            no_stop_trim: p.no_stop_trim.unwrap_or(false),
            stop: stop_strings(p.stop.as_ref()),
            stop_token_ids: p.stop_token_ids.clone().unwrap_or_default(),
            max_new_tokens: p.max_new_tokens,
            min_new_tokens: p.min_new_tokens,
            n: p.n.unwrap_or(1),
            sampling_seed: p.sampling_seed,
        }
    }
}

impl Default for PlainSampling {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            repetition_penalty: 1.0,
            frequency_penalty: None,
            presence_penalty: None,
            min_p: None,
            ignore_eos: false,
            skip_special_tokens: true,
            no_stop_trim: false,
            stop: Vec::new(),
            stop_token_ids: Vec::new(),
            max_new_tokens: None,
            min_new_tokens: None,
            n: 1,
            sampling_seed: None,
        }
    }
}

/// An OpenAI-compatible `seed` (any int64) as an unsigned 64-bit word of the seed's own bits, so
/// distinct seeds stay distinct; a negative seed lands in the upper half.
pub fn seed_bits(seed: i64) -> u64 {
    seed as u64
}

/// The two halves of the bits are folded into one: a saturating cast would send every seed past
/// 2^31 to one value.
pub fn seed_folded_i32(seed: u64) -> i32 {
    ((seed ^ (seed >> 32)) as u32) as i32
}

/// An OpenAI-compatible `seed` (any int64) as a signed 32-bit word: the seed itself when it fits,
/// else its bits folded by [`seed_folded_i32`].
pub fn legacy_seed_i32(seed: i64) -> i32 {
    i32::try_from(seed).unwrap_or_else(|_| seed_folded_i32(seed_bits(seed)))
}

/// For an engine that seeds an unsigned word and refuses a negative one: the sign bit is cleared.
pub fn non_negative_seed_i32(seed: i64) -> i32 {
    legacy_seed_i32(seed) & i32::MAX
}

/// A 64-bit seed as a non-negative 32-bit word: its fold by [`seed_folded_i32`], sign bit cleared.
pub fn non_negative_folded_i32(seed: u64) -> i32 {
    seed_folded_i32(seed) & i32::MAX
}

/// A seed for an engine that reads `-1` as "no seed": [`legacy_seed_i32`] with `-1` moved to
/// `i32::MIN`, so a seeded request never runs unseeded.
pub fn seeded_i32(seed: i64) -> i32 {
    seeded_word(legacy_seed_i32(seed))
}

/// A 64-bit seed for an engine that reads `-1` as "no seed": its fold by [`seed_folded_i32`], with
/// `-1` moved to `i32::MIN`.
pub fn seeded_folded_i32(seed: u64) -> i32 {
    seeded_word(seed_folded_i32(seed))
}

/// The engine reads `-1` as "no seed", so `-1` alone becomes the word's minimum, which the fold
/// also reaches.
fn seeded_word(seed: i32) -> i32 {
    if seed == -1 {
        i32::MIN
    } else {
        seed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(extra: serde_json::Value) -> ChatCompletionRequest {
        let mut body =
            serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        body.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        serde_json::from_value(body).unwrap()
    }

    #[test]
    fn response_format_constraint_per_kind() {
        assert_eq!(
            response_format_constraint(&chat(serde_json::json!({}))),
            Ok(None)
        );
        assert_eq!(
            response_format_constraint(&chat(
                serde_json::json!({"response_format": {"type": "text"}})
            )),
            Ok(None)
        );
        assert_eq!(
            response_format_constraint(&chat(
                serde_json::json!({"response_format": {"type": "json_object"}})
            )),
            Ok(Some((
                ConstraintKind::JsonSchema,
                r#"{"type":"object"}"#.to_string()
            )))
        );
        let schema =
            serde_json::json!({"type": "object", "properties": {"a": {"type": "integer"}}});
        assert_eq!(
            response_format_constraint(&chat(serde_json::json!({
                "response_format": {"type": "json_schema", "json_schema": {"name": "s", "schema": schema}}
            }))),
            Ok(Some((
                ConstraintKind::JsonSchema,
                serde_json::to_string(&schema).unwrap()
            )))
        );
        let tag = serde_json::json!({
            "type": "structural_tag",
            "structures": [{"begin": "<w>", "schema": schema, "end": "</w>"}],
            "triggers": ["<w>"]
        });
        assert_eq!(
            response_format_constraint(&chat(serde_json::json!({"response_format": tag}))),
            Ok(Some((
                ConstraintKind::StructuralTag,
                serde_json::to_string(&tag).unwrap()
            )))
        );
    }

    #[test]
    fn plain_sampling_defaults_and_values() {
        assert_eq!(PlainSampling::read(None), PlainSampling::default());
        let empty: GenerateSamplingParams = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(PlainSampling::read(Some(&empty)), PlainSampling::default());

        let full: GenerateSamplingParams = serde_json::from_value(serde_json::json!({
            "temperature": 0.7, "top_p": 0.9, "top_k": -1, "repetition_penalty": 1.2,
            "frequency_penalty": 0.5, "presence_penalty": -0.5, "min_p": 0.05,
            "ignore_eos": true, "skip_special_tokens": false, "no_stop_trim": true,
            "stop": ["a", "b"], "stop_token_ids": [1, 2], "max_new_tokens": 32,
            "min_new_tokens": 2, "n": 2, "sampling_seed": 7
        }))
        .unwrap();
        assert_eq!(
            PlainSampling::read(Some(&full)),
            PlainSampling {
                temperature: 0.7,
                top_p: 0.9,
                top_k: Some(-1),
                repetition_penalty: 1.2,
                frequency_penalty: Some(0.5),
                presence_penalty: Some(-0.5),
                min_p: Some(0.05),
                ignore_eos: true,
                skip_special_tokens: false,
                no_stop_trim: true,
                stop: vec!["a".to_string(), "b".to_string()],
                stop_token_ids: vec![1, 2],
                max_new_tokens: Some(32),
                min_new_tokens: Some(2),
                n: 2,
                sampling_seed: Some(7),
            }
        );
        let one: GenerateSamplingParams =
            serde_json::from_value(serde_json::json!({"stop": "END"})).unwrap();
        assert_eq!(
            PlainSampling::read(Some(&one)).stop,
            vec!["END".to_string()]
        );
    }

    #[test]
    fn a_format_field_set_aside_reads_as_absent() {
        let request = chat(serde_json::json!({
            "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object"}}},
            "regex": "[a-z]+",
            "ebnf": "root ::= \"x\""
        }));

        let all = body_format(&request, FormatSetAside::default()).expect("read");
        assert_eq!(
            all.format,
            Some((
                ConstraintKind::JsonSchema,
                r#"{"type":"object"}"#.to_string()
            ))
        );
        assert_eq!(
            (all.ebnf, all.regex),
            (Some("root ::= \"x\""), Some("[a-z]+"))
        );

        let answered = body_format(
            &request,
            FormatSetAside {
                response_format: true,
                grammar: false,
            },
        )
        .expect("read");
        assert_eq!(
            answered.format, None,
            "the schema the tag answers is not read"
        );
        assert_eq!(
            (answered.ebnf, answered.regex),
            (Some("root ::= \"x\""), Some("[a-z]+"))
        );

        let whole_turn = body_format(
            &request,
            FormatSetAside {
                response_format: true,
                grammar: true,
            },
        )
        .expect("read");
        assert!(
            whole_turn.format.is_none() && whole_turn.ebnf.is_none() && whole_turn.regex.is_none()
        );
    }

    #[test]
    fn the_structured_constraint_is_one_of_three() {
        assert_eq!(single_constraint(None, None, None), Ok(None));
        assert_eq!(
            single_constraint(Some("{}"), None, None),
            Ok(Some((ConstraintKind::JsonSchema, "{}".to_string())))
        );
        assert_eq!(
            single_constraint(None, Some("[a-z]+"), None),
            Ok(Some((ConstraintKind::Regex, "[a-z]+".to_string())))
        );
        assert_eq!(
            single_constraint(None, None, Some("root ::= \"a\"")),
            Ok(Some((ConstraintKind::Ebnf, "root ::= \"a\"".to_string())))
        );
        let refused: Result<Option<(ConstraintKind, String)>, String> =
            Err("Multiple structured constraints are not allowed".to_string());
        assert_eq!(single_constraint(Some("{}"), Some("a"), None), refused);
        assert_eq!(single_constraint(Some("{}"), None, Some("g")), refused);
        assert_eq!(single_constraint(None, Some("a"), Some("g")), refused);
        assert_eq!(single_constraint(Some("{}"), Some("a"), Some("g")), refused);
    }

    #[test]
    fn the_completion_and_plain_readers_read_each_of_the_three_fields() {
        for (field, kind) in [
            ("json_schema", ConstraintKind::JsonSchema),
            ("regex", ConstraintKind::Regex),
            ("ebnf", ConstraintKind::Ebnf),
        ] {
            let completion: CompletionRequest = serde_json::from_value(
                serde_json::json!({"model": "m", "prompt": "hi", field: "v"}),
            )
            .unwrap();
            let plain: GenerateSamplingParams =
                serde_json::from_value(serde_json::json!({field: "v"})).unwrap();
            let read = Ok(Some((kind, "v".to_string())));
            assert_eq!(completion_constraint(&completion), read, "{field}");
            assert_eq!(plain_constraint(&plain), read, "{field}");
        }
    }

    #[test]
    fn json_object_constraint_matches_serde_json_without_overallocating() {
        let request = chat(serde_json::json!({"response_format": {"type": "json_object"}}));
        let (kind, schema) = response_format_constraint(&request)
            .expect("json_object response_format must succeed")
            .expect("json_object must yield a constraint");
        let expected = serde_json::to_string(&serde_json::json!({"type": "object"})).unwrap();
        assert_eq!(kind, ConstraintKind::JsonSchema);
        assert_eq!(schema, expected);
        assert_eq!(
            schema.capacity(),
            schema.len(),
            "JsonObject schema must allocate the exact constant string without serde_json buffer slack"
        );
    }

    #[test]
    fn logit_bias_by_token_id_parses_valid_keys_skips_invalid_and_presizes() {
        let none = logit_bias_by_token_id(None);
        assert!(none.is_empty());
        assert_eq!(none.capacity(), 0);

        let empty = HashMap::new();
        let from_empty = logit_bias_by_token_id(Some(&empty));
        assert!(from_empty.is_empty());
        assert_eq!(from_empty.capacity(), 0);

        let mixed = HashMap::from([
            ("0".to_string(), 0.25),
            ("42".to_string(), -1.5),
            ("-7".to_string(), 2.0),
            (i32::MAX.to_string(), 0.5),
            (i32::MIN.to_string(), -0.5),
            ("not_a_token".to_string(), 9.0),
            (String::new(), 8.0),
            ("99999999999999999999".to_string(), 7.0),
            ("1.5".to_string(), 6.0),
        ]);
        let parsed = logit_bias_by_token_id(Some(&mixed));
        assert!(parsed.capacity() >= mixed.len());
        assert_eq!(
            parsed,
            HashMap::from([
                (0, 0.25),
                (42, -1.5),
                (-7, 2.0),
                (i32::MAX, 0.5),
                (i32::MIN, -0.5),
            ])
        );

        let large: HashMap<String, f32> =
            (0..64).map(|i| (i.to_string(), i as f32 * 0.5)).collect();
        let parsed_large = logit_bias_by_token_id(Some(&large));
        assert_eq!(parsed_large.len(), 64);
        assert!(parsed_large.capacity() >= 64);
        for i in 0..64 {
            assert_eq!(parsed_large.get(&i).copied(), Some(i as f32 * 0.5));
        }
    }

    #[test]
    fn single_constraint_handles_empty_and_large_payloads() {
        assert_eq!(
            single_constraint(Some(""), None, None),
            Ok(Some((ConstraintKind::JsonSchema, String::new())))
        );
        let long_schema = "s".repeat(256);
        let long_regex = "r".repeat(256);
        assert_eq!(
            single_constraint(Some(&long_schema), None, None),
            Ok(Some((ConstraintKind::JsonSchema, long_schema.clone())))
        );
        assert_eq!(
            single_constraint(Some(&long_schema), Some(&long_regex), None),
            Err("Multiple structured constraints are not allowed".to_string())
        );
    }
}

#[cfg(test)]
mod seed_tests {
    use super::*;

    #[test]
    fn a_seed_keeps_its_bits_on_an_unsigned_wire() {
        assert_eq!(seed_bits(7), 7);
        assert_eq!(seed_bits(-1), u64::MAX);
        assert_eq!(seed_bits(i64::MIN), 1 << 63);
    }

    #[test]
    fn a_seed_folds_onto_a_signed_32_bit_wire_only_past_its_range() {
        assert_eq!(legacy_seed_i32(7), 7);
        assert_eq!(legacy_seed_i32(-1), -1);
        assert_eq!(legacy_seed_i32(i64::from(i32::MIN)), i32::MIN);
        assert_eq!(legacy_seed_i32(1 << 32), 1);
        assert_eq!(legacy_seed_i32(i64::MIN), i32::MIN);
        assert_ne!(legacy_seed_i32(i64::MAX), legacy_seed_i32(i64::MAX - 1));
        assert_eq!(seed_folded_i32(7), 7);
        assert_eq!(seed_folded_i32(1 << 32), 1);
        assert_eq!(seed_folded_i32(u64::MAX), 0);
    }

    #[test]
    fn a_seed_for_an_unsigned_word_behind_a_signed_field_is_never_negative() {
        assert_eq!(non_negative_seed_i32(7), 7);
        assert_eq!(non_negative_seed_i32(i64::from(i32::MAX)), i32::MAX);
        assert_eq!(non_negative_seed_i32(-1), i32::MAX);
        assert_eq!(non_negative_seed_i32(i64::from(i32::MIN)), 0);
        assert_eq!(non_negative_seed_i32(1 << 31), 0);
        assert_eq!(non_negative_seed_i32(i64::MAX), 0);
        assert_eq!(non_negative_folded_i32(7), 7);
        assert_eq!(non_negative_folded_i32(1 << 31), 0);
        assert_eq!(non_negative_folded_i32(u64::MAX), 0);
        for seed in [-1, i64::MIN, i64::MAX, 1 << 31, 1 << 32] {
            assert!(non_negative_seed_i32(seed) >= 0, "{seed}");
        }
    }

    #[test]
    fn a_seed_for_an_engine_that_reads_minus_one_as_unseeded_is_never_minus_one() {
        assert_eq!(seeded_i32(7), 7);
        assert_eq!(seeded_i32(-2), -2);
        assert_eq!(seeded_i32(-1), i32::MIN);
        assert_eq!(seeded_i32(i64::from(u32::MAX)), i32::MIN);
        assert_eq!(seeded_i32(i64::MAX), i32::MIN);
        assert_eq!(seeded_folded_i32(7), 7);
        assert_eq!(seeded_folded_i32(u64::from(u32::MAX)), i32::MIN);
        assert_eq!(seeded_folded_i32(u64::MAX), 0);
        for seed in [-1, i64::from(u32::MAX), i64::MIN, i64::MAX] {
            assert_ne!(seeded_i32(seed), -1, "{seed}");
        }
        assert_eq!(seeded_word((-2i32).wrapping_add(1)), i32::MIN);
        assert_eq!(seeded_word(-2), -2);
        assert_eq!(seeded_word(i32::MAX.wrapping_add(1)), i32::MIN);
        assert_eq!(seeded_word(0), 0);
    }
}
