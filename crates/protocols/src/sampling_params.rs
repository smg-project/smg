use std::{borrow::Cow, fmt};

use serde::{
    de::{self, Visitor},
    Deserialize, Deserializer, Serialize,
};
use serde_json::{Map, Value};
use validator::{Validate, ValidateArgs, ValidationErrors};

use super::common::{invalid, invalid_at, validate_stop_sequence_len, StringOrArray};

/// Sampling parameters for text generation
#[serde_with::skip_serializing_none]
#[derive(Debug, Clone, Serialize, Default, schemars::JsonSchema)]
pub struct SamplingParams {
    /// Temperature for sampling (must be >= 0.0, no upper limit)
    #[schemars(range(min = 0.0))]
    pub temperature: Option<f32>,
    /// Maximum number of new tokens to generate (must be >= 0)
    #[schemars(range(min = 0))]
    pub max_new_tokens: Option<u32>,
    /// Top-p nucleus sampling (0.0 < top_p <= 1.0)
    pub top_p: Option<f32>,
    /// Top-k sampling (-1 to disable, or >= 1)
    pub top_k: Option<i32>,
    #[schemars(range(min = -2.0, max = 2.0))]
    pub frequency_penalty: Option<f32>,
    #[schemars(range(min = -2.0, max = 2.0))]
    pub presence_penalty: Option<f32>,
    #[schemars(range(min = 0.0, max = 2.0))]
    pub repetition_penalty: Option<f32>,
    pub stop: Option<StringOrArray>,
    pub ignore_eos: Option<bool>,
    pub skip_special_tokens: Option<bool>,
    pub json_schema: Option<String>,
    pub regex: Option<String>,
    pub ebnf: Option<String>,
    #[schemars(range(min = 0.0, max = 1.0))]
    pub min_p: Option<f32>,
    /// Minimum number of new tokens (validated in schema function for cross-field check with max_new_tokens)
    pub min_new_tokens: Option<u32>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub no_stop_trim: Option<bool>,
    /// The number of choices to sample, 1 to 128: the bounds the chat route
    /// puts on its `n`.
    #[schemars(range(min = 1, max = 128))]
    pub n: Option<u32>,
    pub sampling_seed: Option<u64>,
    /// Custom parameters for engine-specific sampling behavior.
    pub custom_params: Option<Map<String, Value>>,
}

#[inline(always)]
fn write_fresh_field<T>(slot: &mut T, value: T) {
    std::mem::forget(std::mem::replace(slot, value));
}

macro_rules! sampling_params_fields {
    ( $( $variant:ident => $field:ident ),* $(,)? ) => {
        #[derive(Clone, Copy)]
        #[repr(u8)]
        enum SamplingParamsField { $( $variant, )* }

        impl SamplingParamsField {
            const FIELDS: &'static [&'static str] = &[$( stringify!($field), )*];

            #[inline(always)]
            const fn bit(self) -> u32 { 1u32 << (self as u8) }

            #[cold]
            const fn name(self) -> &'static str {
                match self { $( Self::$variant => stringify!($field), )* }
            }

            #[inline(never)]
            fn from_str_other(key: &str) -> Option<Self> {
                match key {
                    $( stringify!($field) => Some(Self::$variant), )*
                    _ => None,
                }
            }
        }

        // Compile-time exhaustiveness guard for SamplingParams fields.
        const _: fn(&SamplingParams) = |p| {
            let SamplingParams { $( $field: _, )* } = p;
        };

        #[cold]
        #[inline(never)]
        fn finish_sampling_params_with_other_fields<'de, A: de::MapAccess<'de>>(
            mut field: SamplingParamsField,
            mut map: A,
            mut seen: u32,
            temperature: Option<f32>,
            max_new_tokens: Option<u32>,
        ) -> Result<SamplingParams, A::Error> {
            let mut params = SamplingParams {
                temperature,
                max_new_tokens,
                ..SamplingParams::default()
            };
            seen |= field.bit();
            loop {
                match field {
                    $(
                        SamplingParamsField::$variant => {
                            write_fresh_field(&mut params.$field, map.next_value()?);
                        }
                    )*
                }
                loop {
                    let Some(next) = map.next_key_seed(SamplingParamsKeySeed::<false>)? else {
                        return Ok(params);
                    };
                    match next {
                        Some(known) => {
                            let bit = known.bit();
                            if seen & bit != 0 {
                                return Err(de::Error::duplicate_field(known.name()));
                            }
                            seen |= bit;
                            field = known;
                            break;
                        }
                        None => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }
            }
        }

        #[cold]
        #[inline(never)]
        fn read_sampling_params_seq<'de, A: de::SeqAccess<'de>>(
            mut seq: A,
        ) -> Result<SamplingParams, A::Error> {
            const EXPECTING: &str = "struct SamplingParams with 20 elements";
            let mut params = SamplingParams::default();
            let mut idx: usize = 0;
            $(
                let val = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(idx, &EXPECTING))?;
                write_fresh_field(&mut params.$field, val);
                idx += 1;
            )*
            let _ = idx;
            Ok(params)
        }
    };
}

sampling_params_fields! {
    Temperature => temperature,
    MaxNewTokens => max_new_tokens,
    TopP => top_p,
    TopK => top_k,
    FrequencyPenalty => frequency_penalty,
    PresencePenalty => presence_penalty,
    RepetitionPenalty => repetition_penalty,
    Stop => stop,
    IgnoreEos => ignore_eos,
    SkipSpecialTokens => skip_special_tokens,
    JsonSchema => json_schema,
    Regex => regex,
    Ebnf => ebnf,
    MinP => min_p,
    MinNewTokens => min_new_tokens,
    StopTokenIds => stop_token_ids,
    NoStopTrim => no_stop_trim,
    N => n,
    SamplingSeed => sampling_seed,
    CustomParams => custom_params,
}

struct SamplingParamsKeySeed<const FAST: bool>;

impl<'de, const FAST: bool> de::DeserializeSeed<'de> for SamplingParamsKeySeed<FAST> {
    type Value = Option<SamplingParamsField>;

    #[inline(always)]
    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_identifier(self)
    }
}

impl<'de, const FAST: bool> Visitor<'de> for SamplingParamsKeySeed<FAST> {
    type Value = Option<SamplingParamsField>;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("field identifier")
    }

    #[inline(always)]
    fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
        if FAST {
            match value {
                "temperature" => Ok(Some(SamplingParamsField::Temperature)),
                "max_new_tokens" => Ok(Some(SamplingParamsField::MaxNewTokens)),
                other => Ok(SamplingParamsField::from_str_other(other)),
            }
        } else {
            Ok(SamplingParamsField::from_str_other(value))
        }
    }

    #[inline(always)]
    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Self::Value, E> {
        self.visit_str(value)
    }

    #[cold]
    fn visit_bytes<E: de::Error>(self, value: &[u8]) -> Result<Self::Value, E> {
        Ok(std::str::from_utf8(value)
            .ok()
            .and_then(SamplingParamsField::from_str_other))
    }
}

impl<'de> Deserialize<'de> for SamplingParams {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SamplingParamsVisitor;

        impl<'de> Visitor<'de> for SamplingParamsVisitor {
            type Value = SamplingParams;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("struct SamplingParams")
            }

            #[cold]
            #[inline(never)]
            fn visit_seq<A: de::SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                read_sampling_params_seq(seq)
            }

            #[inline]
            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut seen: u32 = 0;
                let mut temperature: Option<f32> = None;
                let mut max_new_tokens: Option<u32> = None;

                while let Some(field) = map.next_key_seed(SamplingParamsKeySeed::<true>)? {
                    match field {
                        Some(SamplingParamsField::Temperature) => {
                            if seen & SamplingParamsField::Temperature.bit() != 0 {
                                return Err(de::Error::duplicate_field("temperature"));
                            }
                            temperature = map.next_value()?;
                            seen |= SamplingParamsField::Temperature.bit();
                        }
                        Some(SamplingParamsField::MaxNewTokens) => {
                            if seen & SamplingParamsField::MaxNewTokens.bit() != 0 {
                                return Err(de::Error::duplicate_field("max_new_tokens"));
                            }
                            max_new_tokens = map.next_value()?;
                            seen |= SamplingParamsField::MaxNewTokens.bit();
                        }
                        Some(other) => {
                            return finish_sampling_params_with_other_fields(
                                other,
                                map,
                                seen,
                                temperature,
                                max_new_tokens,
                            );
                        }
                        None => {
                            let _: de::IgnoredAny = map.next_value()?;
                        }
                    }
                }

                Ok(SamplingParams {
                    temperature,
                    max_new_tokens,
                    ..SamplingParams::default()
                })
            }
        }

        deserializer.deserialize_struct(
            "SamplingParams",
            SamplingParamsField::FIELDS,
            SamplingParamsVisitor,
        )
    }
}

#[cold]
#[inline(never)]
fn push_f32_range_error(
    errors: &mut ValidationErrors,
    field: &'static str,
    value: f32,
    min: f64,
    max: Option<f64>,
) {
    let mut err = validator::ValidationError::new("range");
    err.add_param(Cow::from("value"), &value);
    err.add_param(Cow::from("min"), &min);
    if let Some(hi) = max {
        err.add_param(Cow::from("max"), &hi);
    }
    errors.add(field, err);
}

#[inline(always)]
fn check_f32_range(
    errors: &mut ValidationErrors,
    field: &'static str,
    val: Option<f32>,
    min: f64,
    max: Option<f64>,
) {
    if let Some(v) = val {
        if (v as f64) < min || max.is_some_and(|hi| (v as f64) > hi) {
            push_f32_range_error(errors, field, v, min, max);
        }
    }
}

#[cold]
fn add_custom_error<V: Serialize>(
    errors: &mut ValidationErrors,
    field: &'static str,
    value: &V,
    mut err: validator::ValidationError,
) {
    err.add_param(Cow::from("value"), value);
    errors.add(field, err);
}

impl SamplingParams {
    #[inline]
    fn is_valid_fast(&self) -> bool {
        !self.temperature.is_some_and(|v| v < 0.0)
            && !self.top_p.is_some_and(|v| !(v > 0.0 && v <= 1.0))
            && !self.top_k.is_some_and(|v| v != -1 && v < 1)
            && !self.frequency_penalty.is_some_and(|v| v < -2.0 || v > 2.0)
            && !self.presence_penalty.is_some_and(|v| v < -2.0 || v > 2.0)
            && !self.repetition_penalty.is_some_and(|v| v < 0.0 || v > 2.0)
            && !self.min_p.is_some_and(|v| v < 0.0 || v > 1.0)
            && !self.n.is_some_and(|v| !(1..=128).contains(&v))
            && !self
                .stop
                .as_ref()
                .is_some_and(|s| validate_stop_lengths(s).is_err())
            && !matches!(
                (self.min_new_tokens, self.max_new_tokens),
                (Some(min), Some(max)) if min > max
            )
            && u8::from(self.regex.is_some())
                + u8::from(self.ebnf.is_some())
                + u8::from(self.json_schema.is_some())
                <= 1
    }

    #[cold]
    #[inline(never)]
    fn collect_validation_errors(&self) -> ValidationErrors {
        let mut errors = ValidationErrors::new();
        check_f32_range(&mut errors, "temperature", self.temperature, 0.0, None);
        if let Some(v) = self.top_p {
            if let Err(e) = validate_top_p_value(v) {
                add_custom_error(&mut errors, "top_p", &v, e);
            }
        }
        if let Some(v) = self.top_k {
            if let Err(e) = validate_top_k_value(v) {
                add_custom_error(&mut errors, "top_k", &v, e);
            }
        }
        for (f, val, lo, hi) in [
            ("frequency_penalty", self.frequency_penalty, -2.0, 2.0),
            ("presence_penalty", self.presence_penalty, -2.0, 2.0),
            ("repetition_penalty", self.repetition_penalty, 0.0, 2.0),
            ("min_p", self.min_p, 0.0, 1.0),
        ] {
            check_f32_range(&mut errors, f, val, lo, Some(hi));
        }
        if let Some(ref stop) = self.stop {
            if let Err(e) = validate_stop_lengths(stop) {
                add_custom_error(&mut errors, "stop", stop, e);
            }
        }
        if let Some(v) = self.n {
            if !(1..=128).contains(&v) {
                let mut err = validator::ValidationError::new("range");
                err.add_param(Cow::from("value"), &v);
                err.add_param(Cow::from("min"), &1_u64);
                err.add_param(Cow::from("max"), &128_u64);
                errors.add("n", err);
            }
        }
        if errors.is_empty() {
            if let Err(err) = validate_sampling_params(self) {
                errors.add("__all__", err);
            }
        }
        errors
    }
}

impl Validate for SamplingParams {
    #[inline]
    fn validate(&self) -> Result<(), ValidationErrors> {
        if self.is_valid_fast() {
            return Ok(());
        }
        Err(self.collect_validation_errors())
    }
}

impl<'v_a> ValidateArgs<'v_a> for SamplingParams {
    type Args = ();

    #[inline]
    fn validate_with_args(&self, (): Self::Args) -> Result<(), ValidationErrors> {
        self.validate()
    }
}

// ============================================================================
// Shared Validation Functions
// ============================================================================

/// Validates top_p: 0.0 < top_p <= 1.0 (can't use range validator for open
/// interval). The error names the bound crossed as the public API does
/// (`decimal_above_max_value`, `decimal_below_min_value`).
pub fn validate_top_p_value(top_p: f32) -> Result<(), validator::ValidationError> {
    if top_p > 1.0 {
        return Err(invalid(
            "decimal_above_max_value",
            format!(
                "Invalid 'top_p': decimal above maximum value. Expected a value <= 1.0, but got {top_p} instead."
            ),
        ));
    }
    if top_p <= 0.0 || top_p.is_nan() {
        return Err(invalid(
            "decimal_below_min_value",
            format!(
                "Invalid 'top_p': decimal below minimum value. Expected a value > 0.0, but got {top_p} instead."
            ),
        ));
    }
    Ok(())
}

/// Validates top_k: -1 (disabled) or >= 1 (special -1 case - can't use range validator)
pub fn validate_top_k_value(top_k: i32) -> Result<(), validator::ValidationError> {
    if top_k != -1 && top_k < 1 {
        return Err(validator::ValidationError::new(
            "top_k must be -1 (disabled) or at least 1",
        ));
    }
    Ok(())
}

/// Validates `stop`: this form bounds no count of stop sequences, and each
/// one is held to the length bound of every form.
fn validate_stop_lengths(stop: &StringOrArray) -> Result<(), validator::ValidationError> {
    stop.iter()
        .try_for_each(|s| validate_stop_sequence_len("stop", s))
}

// ============================================================================
// SamplingParams-Specific Validation
// ============================================================================

/// Validation function for SamplingParams - cross-field validation only
fn validate_sampling_params(params: &SamplingParams) -> Result<(), validator::ValidationError> {
    // 1. Cross-field validation: min_new_tokens <= max_new_tokens
    if let (Some(min), Some(max)) = (params.min_new_tokens, params.max_new_tokens) {
        if min > max {
            return Err(invalid_at(
                "min_new_tokens",
                "invalid_value",
                "min_new_tokens cannot exceed max_new_tokens",
            ));
        }
    }

    // 2. Validate mutually exclusive structured output constraints; the
    //    refusal names the second one set.
    let second = match (
        params.regex.is_some(),
        params.ebnf.is_some(),
        params.json_schema.is_some(),
    ) {
        (true, true, _) => Some("ebnf"),
        (true, false, true) | (false, true, true) => Some("json_schema"),
        _ => None,
    };

    if let Some(field) = second {
        return Err(invalid_at(
            field,
            "invalid_value",
            "only one of regex, ebnf, or json_schema can be set",
        ));
    }

    Ok(())
}
