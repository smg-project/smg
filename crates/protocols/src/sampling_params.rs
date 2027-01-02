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
        if !v.is_finite() || (v as f64) < min || max.is_some_and(|hi| (v as f64) > hi) {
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
        !self.temperature.is_some_and(|v| !v.is_finite() || v < 0.0)
            && !self.top_p.is_some_and(|v| !(v > 0.0 && v <= 1.0))
            && !self.top_k.is_some_and(|v| v != -1 && v < 1)
            && !self
                .frequency_penalty
                .is_some_and(|v| !(-2.0..=2.0).contains(&v))
            && !self
                .presence_penalty
                .is_some_and(|v| !(-2.0..=2.0).contains(&v))
            && !self
                .repetition_penalty
                .is_some_and(|v| !(0.0..=2.0).contains(&v))
            && !self.min_p.is_some_and(|v| !(0.0..=1.0).contains(&v))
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

#[cold]
#[inline(never)]
fn invalid_top_k_error() -> validator::ValidationError {
    validator::ValidationError::new("top_k must be -1 (disabled) or at least 1")
}

/// Validates top_k: -1 (disabled) or >= 1 (special -1 case - can't use range validator)
#[inline]
pub fn validate_top_k_value(top_k: i32) -> Result<(), validator::ValidationError> {
    if top_k != -1 && top_k < 1 {
        return Err(invalid_top_k_error());
    }
    Ok(())
}

/// Validates `stop`: this form bounds no count of stop sequences, and each
/// one is held to the length bound of every form.
fn validate_stop_lengths(stop: &StringOrArray) -> Result<(), validator::ValidationError> {
    stop.iter()
        .try_for_each(|s| validate_stop_sequence_len("stop", s))
}

/// Validation function for SamplingParams - cross-field validation only
fn validate_sampling_params(params: &SamplingParams) -> Result<(), validator::ValidationError> {
    if let (Some(min), Some(max)) = (params.min_new_tokens, params.max_new_tokens) {
        if min > max {
            return Err(invalid_at(
                "min_new_tokens",
                "invalid_value",
                "min_new_tokens cannot exceed max_new_tokens",
            ));
        }
    }

    // The refusal names the second constraint set.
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

#[cfg(test)]
mod tests {
    use validator::{Validate, ValidateArgs};

    use super::SamplingParams;

    #[test]
    fn validate_rejects_nonfinite_floats_and_preserves_exact_finite_bounds() {
        type Setter = fn(&mut SamplingParams, f32);
        let fields: &[(&str, Setter, f32, f32)] = &[
            ("temperature", |p, v| p.temperature = Some(v), 0.0, f32::MAX),
            (
                "frequency_penalty",
                |p, v| p.frequency_penalty = Some(v),
                -2.0,
                2.0,
            ),
            (
                "presence_penalty",
                |p, v| p.presence_penalty = Some(v),
                -2.0,
                2.0,
            ),
            (
                "repetition_penalty",
                |p, v| p.repetition_penalty = Some(v),
                0.0,
                2.0,
            ),
            ("min_p", |p, v| p.min_p = Some(v), 0.0, 1.0),
        ];

        for &(name, set, lo, hi) in fields {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut params = SamplingParams::default();
                set(&mut params, bad);
                let errs = params
                    .validate()
                    .expect_err(&format!("{name}={bad} must be rejected"));
                let field_errs = errs.field_errors();
                let list = field_errs
                    .get(name)
                    .unwrap_or_else(|| panic!("{name}={bad} missing field error: {errs:?}"));
                assert_eq!(list[0].code, "range", "{name}={bad}");
                assert!(params.validate_with_args(()).is_err(), "{name}={bad}");
            }

            for good in [lo, hi] {
                let mut params = SamplingParams::default();
                set(&mut params, good);
                assert!(params.validate().is_ok(), "{name}={good} must be accepted");
                // Also force collect_validation_errors() so check_f32_range accepts exact lo/hi.
                params.n = Some(0);
                let errs = params.validate().expect_err("n=0 must trigger slow path");
                assert!(
                    !errs.field_errors().contains_key(name),
                    "{name}={good} must not report range error on slow path: {errs:?}"
                );
            }

            let mut below = SamplingParams::default();
            set(&mut below, lo - 0.01);
            let below_errs = below.validate().expect_err("below min must fail");
            assert_eq!(below_errs.field_errors()[name][0].code, "range");

            if hi < f32::MAX {
                let mut above = SamplingParams::default();
                set(&mut above, hi + 0.01);
                let above_errs = above.validate().expect_err("above max must fail");
                assert_eq!(above_errs.field_errors()[name][0].code, "range");
            }
        }

        // Without serde_json/float_roundtrip, 1e39 overflows f32 to +Inf and must fail validate();
        // with float_roundtrip enabled, serde_json rejects it at parse time.
        if let Ok(json_inf) = serde_json::from_str::<SamplingParams>(r#"{"temperature":1e39}"#) {
            assert_eq!(json_inf.temperature, Some(f32::INFINITY));
            let errs = json_inf
                .validate()
                .expect_err("JSON 1e39 temperature (+Inf) must fail validate");
            assert_eq!(errs.field_errors()["temperature"][0].code, "range");
        }

        // All non-finite values on top_p remain rejected.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let params = SamplingParams {
                top_p: Some(bad),
                ..SamplingParams::default()
            };
            let errs = params.validate().expect_err("non-finite top_p must fail");
            assert!(errs.field_errors().contains_key("top_p"));
        }

        for (top_k, ok) in [(-2, false), (-1, true), (0, false), (1, true)] {
            let params = SamplingParams {
                top_k: Some(top_k),
                ..SamplingParams::default()
            };
            assert_eq!(params.validate().is_ok(), ok, "top_k={top_k}");
        }
    }
}
