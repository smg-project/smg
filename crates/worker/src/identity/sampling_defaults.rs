use serde::{de::Error, Deserialize, Deserializer, Serialize};

/// Worker label carrying backend-reported model sampling defaults as JSON.
pub const DEFAULT_SAMPLING_PARAMS_LABEL: &str = "default_sampling_params_json";

fn finite_f32<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<f32>, D::Error> {
    let value = Option::<f32>::deserialize(deserializer)?;
    if value.is_some_and(|v| !v.is_finite()) {
        return Err(D::Error::custom("sampling default must be a finite number"));
    }
    Ok(value)
}

/// Covers only true sampling defaults; length limits such as `max_new_tokens` are ignored even when
/// present in `generation_config.json`.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Serialize)]
pub struct SamplingDefaults {
    #[serde(
        default,
        deserialize_with = "finite_f32",
        skip_serializing_if = "Option::is_none"
    )]
    pub temperature: Option<f32>,
    #[serde(
        default,
        deserialize_with = "finite_f32",
        skip_serializing_if = "Option::is_none"
    )]
    pub top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(
        default,
        deserialize_with = "finite_f32",
        skip_serializing_if = "Option::is_none"
    )]
    pub min_p: Option<f32>,
    #[serde(
        default,
        deserialize_with = "finite_f32",
        skip_serializing_if = "Option::is_none"
    )]
    pub repetition_penalty: Option<f32>,
}

impl SamplingDefaults {
    fn is_empty(&self) -> bool {
        self.temperature.is_none()
            && self.top_p.is_none()
            && self.top_k.is_none()
            && self.min_p.is_none()
            && self.repetition_penalty.is_none()
    }

    /// The sampling defaults a JSON object sets, or `None` when it sets none of them.
    pub fn from_json_str(json: &str) -> Result<Option<Self>, serde_json::Error> {
        let defaults: Self = serde_json::from_str(json)?;
        Ok((!defaults.is_empty()).then_some(defaults))
    }

    /// The JSON object rewritten with only the defaults it sets, in fixed order, or `None` when it
    /// sets none.
    pub fn canonical_json_from_str(json: &str) -> Result<Option<String>, String> {
        let Some(defaults) = Self::from_json_str(json)
            .map_err(|e| format!("failed to parse sampling defaults JSON: {e}"))?
        else {
            return Ok(None);
        };

        serde_json::to_string(&defaults)
            .map(Some)
            .map_err(|e| format!("failed to serialize sampling defaults JSON: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::SamplingDefaults;

    #[test]
    fn canonical_json_filters_unknown_and_null_fields() {
        let canonical = SamplingDefaults::canonical_json_from_str(
            r#"{"temperature":0.6,"top_k":0,"min_p":null,"max_new_tokens":32}"#,
        )
        .unwrap()
        .unwrap();

        assert_eq!(canonical, r#"{"temperature":0.6,"top_k":0}"#);
    }

    #[test]
    fn canonical_json_removes_empty_defaults() {
        let canonical =
            SamplingDefaults::canonical_json_from_str(r#"{"min_p":null,"max_new_tokens":32}"#)
                .unwrap();

        assert_eq!(canonical, None);
    }

    #[test]
    fn canonical_json_rejects_invalid_default_types() {
        let err = SamplingDefaults::canonical_json_from_str(r#"{"top_k":1.5}"#).unwrap_err();

        assert!(err.contains("failed to parse sampling defaults JSON"));
    }

    #[test]
    fn canonical_json_and_from_json_reject_nonfinite_float_fields() {
        for field in ["temperature", "top_p", "min_p", "repetition_penalty"] {
            for raw in ["1e39", "-1e39", "3.4028236e38", "-3.4028236e38"] {
                let json = format!(r#"{{"{field}":{raw}}}"#);
                let err = SamplingDefaults::canonical_json_from_str(&json)
                    .expect_err(&format!("expected Err for {json}"));
                assert!(
                    err.contains("failed to parse sampling defaults JSON")
                        && (err.contains("finite") || err.contains("number out of range")),
                    "unexpected error for {json}: {err}"
                );
                assert!(
                    SamplingDefaults::from_json_str(&json).is_err(),
                    "from_json_str must reject {json}"
                );
            }
        }
        assert!(
            SamplingDefaults::canonical_json_from_str(r#"{"temperature":0.6,"top_p":1e39}"#)
                .is_err()
        );
    }

    #[test]
    fn deserialize_rejects_nan_and_inf_for_every_float_field() {
        use serde::{
            de::{
                value::{Error as ValueError, MapDeserializer},
                IntoDeserializer, Visitor,
            },
            forward_to_deserialize_any, Deserialize, Deserializer,
        };

        struct SomeF32(f32);
        impl<'de> Deserializer<'de> for SomeF32 {
            type Error = ValueError;
            fn deserialize_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value, ValueError> {
                v.visit_f32(self.0)
            }
            fn deserialize_option<V: Visitor<'de>>(self, v: V) -> Result<V::Value, ValueError> {
                v.visit_some(self)
            }
            forward_to_deserialize_any! {
                bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf
                unit unit_struct newtype_struct seq tuple tuple_struct map struct enum
                identifier ignored_any
            }
        }
        impl<'de> IntoDeserializer<'de, ValueError> for SomeF32 {
            type Deserializer = Self;
            fn into_deserializer(self) -> Self {
                self
            }
        }

        for field in ["temperature", "top_p", "min_p", "repetition_penalty"] {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let de = MapDeserializer::<_, ValueError>::new([(field, SomeF32(bad))].into_iter());
                let err = SamplingDefaults::deserialize(de)
                    .expect_err(&format!("expected Err for {field}={bad}"));
                assert!(
                    err.to_string().contains("finite"),
                    "unexpected error for {field}={bad}: {err}"
                );
            }
        }
    }

    #[test]
    fn finite_boundary_and_omitted_fields_still_parse() {
        let parsed = SamplingDefaults::from_json_str(
            r#"{"temperature":3.4028235e38,"top_p":0.9,"min_p":null}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.temperature, Some(f32::MAX));
        assert_eq!(parsed.top_p, Some(0.9));
        assert_eq!(parsed.top_k, None);
        assert_eq!(parsed.min_p, None);
        assert_eq!(parsed.repetition_penalty, None);

        let full = SamplingDefaults::canonical_json_from_str(
            r#"{"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"repetition_penalty":1.1}"#,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            full,
            r#"{"temperature":0.7,"top_p":0.9,"top_k":40,"min_p":0.05,"repetition_penalty":1.1}"#
        );
    }
}
