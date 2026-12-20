//! TokenSpeed `SamplingParams`, an untagged positional msgpack array nested in the request; field
//! order is the wire contract: append only, never reorder.

use std::collections::HashMap;

use serde_tuple::{Deserialize_tuple, Serialize_tuple};

use crate::codec::OpaqueValue;

/// TokenSpeed's "top_k is disabled" sentinel; the engine rewrites the API's `top_k = -1` to it.
pub const TOP_K_DISABLED: i32 = 1 << 30;

/// A non-negative temperature below this collapses to greedy (`temperature = 1.0`, `top_k = 1`);
/// a negative one is not greedy: the engine's range check refuses it.
const SAMPLING_EPS: f64 = 1e-6;

/// The engine re-derives fields only when `is_normalized` is false, so a sender of the normalized
/// form must pre-resolve them, notably the `top_k` sentinel.
#[derive(Debug, Clone, PartialEq, Serialize_tuple, Deserialize_tuple)]
pub struct SamplingParams {
    pub max_new_tokens: Option<u32>,
    pub stop: Option<String>,
    pub stop_token_ids: Option<Vec<u32>>,
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: i32,
    pub min_p: f64,
    pub frequency_penalty: f64,
    pub presence_penalty: f64,
    pub repetition_penalty: f64,
    pub min_new_tokens: u32,
    pub json_schema: Option<String>,
    pub regex: Option<String>,
    pub ebnf: Option<String>,
    pub structural_tag: Option<String>,
    pub ignore_eos: bool,
    pub skip_special_tokens: bool,
    pub spaces_between_special_tokens: bool,
    pub no_stop_trim: bool,
    pub thinking_budget: Option<u64>,
    pub custom_params: Option<OpaqueValue>,
    pub stream_interval: Option<u32>,
    pub logit_bias: Option<HashMap<String, f64>>,
    /// Random seed. `None` lets the engine derive one from the rid so all TP/DP ranks agree.
    pub seed: Option<u64>,
    pub logprobs: Option<i32>,
    /// OpenAI-compat fanout count, stored but never acted on by the engine (the transport
    /// validates `n == 1`; SMG fans out n > 1 itself).
    pub n: u32,
    pub stop_strs: Vec<String>,
    pub stop_str_max_len: u32,
    /// True once the derived fields are resolved; the engine's decode-time `__post_init__` then
    /// skips re-derivation.
    pub is_normalized: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: None,
            stop: None,
            stop_token_ids: None,
            temperature: 1.0,
            top_p: 1.0,
            top_k: -1,
            min_p: 0.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            min_new_tokens: 0,
            json_schema: None,
            regex: None,
            ebnf: None,
            structural_tag: None,
            ignore_eos: false,
            skip_special_tokens: true,
            spaces_between_special_tokens: true,
            no_stop_trim: false,
            thinking_budget: None,
            custom_params: None,
            stream_interval: None,
            logit_bias: None,
            seed: None,
            logprobs: None,
            n: 1,
            stop_strs: Vec::new(),
            stop_str_max_len: 0,
            is_normalized: false,
        }
    }
}

impl SamplingParams {
    /// Resolve the derived fields the engine's `__post_init__` / `normalize()` would compute, and
    /// set `is_normalized`.
    pub fn normalize(&mut self) {
        if self.is_normalized {
            return;
        }
        if self.stop_token_ids.as_ref().is_some_and(Vec::is_empty) {
            self.stop_token_ids = None;
        }
        if (0.0..SAMPLING_EPS).contains(&self.temperature) {
            self.temperature = 1.0;
            self.top_k = 1;
        }
        if self.top_k == 1 {
            // Greedy (from the temperature or asked for directly) pins the seed: the sampler
            // breaks exact ties with the request's random stream, so a seed derived from the
            // request id would make identical greedy requests disagree on tied tokens. A sender
            // that skips the engine's derivation must pin it too.
            self.seed = Some(0);
        }
        if self.top_k == -1 {
            self.top_k = TOP_K_DISABLED;
        }
        self.stop_strs = Vec::new();
        self.stop_str_max_len = 0;
        self.is_normalized = true;
    }
}

#[cfg(test)]
mod tests {
    use rmpv::Value;

    use super::*;
    use crate::codec::{decode_msgpack, decode_value, encode_msgpack};

    #[test]
    fn sampling_params_roundtrip() {
        let mut params = SamplingParams {
            max_new_tokens: Some(128),
            stop_token_ids: Some(vec![2, 3]),
            temperature: 0.7,
            top_p: 0.9,
            top_k: 40,
            min_p: 0.05,
            frequency_penalty: 0.1,
            presence_penalty: 0.2,
            repetition_penalty: 1.1,
            min_new_tokens: 1,
            ignore_eos: true,
            seed: Some(42),
            ..SamplingParams::default()
        };
        params.normalize();
        let encoded = encode_msgpack(&params).unwrap();
        assert_eq!(decode_msgpack::<SamplingParams>(&encoded).unwrap(), params);
    }

    #[test]
    fn sampling_params_serializes_as_29_element_array() {
        let mut params = SamplingParams {
            max_new_tokens: Some(16),
            stop_token_ids: Some(vec![7]),
            temperature: 0.5,
            ..SamplingParams::default()
        };
        params.normalize();
        let encoded = encode_msgpack(&params).unwrap();
        let value = decode_value(&encoded).unwrap();
        let array = match value {
            Value::Array(array) => array,
            other => panic!("expected array (msgspec array_like), got {other:?}"),
        };

        assert_eq!(array.len(), 29);
        assert_eq!(array[0], Value::from(16)); // max_new_tokens
        assert_eq!(array[2], Value::Array(vec![Value::from(7)])); // stop_token_ids
        assert_eq!(array[3], Value::F64(0.5)); // temperature
        assert_eq!(array[5], Value::from(TOP_K_DISABLED)); // top_k, normalized
        assert_eq!(array[23], Value::Nil); // seed
        assert_eq!(array[26], Value::Array(vec![])); // stop_strs
        assert_eq!(array[28], Value::from(true)); // is_normalized
    }

    #[test]
    fn normalize_resolves_derived_fields() {
        let mut params = SamplingParams::default();
        params.normalize();
        assert_eq!(params.top_k, TOP_K_DISABLED);
        assert!(params.is_normalized);

        let mut params = SamplingParams {
            temperature: 0.0,
            seed: Some(7),
            ..SamplingParams::default()
        };
        params.normalize();
        assert_eq!(params.temperature, 1.0);
        assert_eq!(params.top_k, 1);
        assert_eq!(params.seed, Some(0));

        let mut params = SamplingParams {
            top_k: 1,
            ..SamplingParams::default()
        };
        params.normalize();
        assert_eq!(params.seed, Some(0));

        let mut params = SamplingParams {
            temperature: 0.7,
            seed: Some(7),
            ..SamplingParams::default()
        };
        params.normalize();
        assert_eq!(params.seed, Some(7));
        let mut params = SamplingParams::default();
        params.normalize();
        assert_eq!(params.seed, None);

        let mut params = SamplingParams {
            stop_token_ids: Some(Vec::new()),
            ..SamplingParams::default()
        };
        params.normalize();
        assert_eq!(params.stop_token_ids, None);

        let mut params = SamplingParams {
            top_k: 40,
            ..SamplingParams::default()
        };
        params.normalize();
        params.normalize();
        assert_eq!(params.top_k, 40);
    }

    #[test]
    fn a_negative_temperature_is_left_for_the_engine_to_refuse() {
        let mut params = SamplingParams {
            temperature: -0.5,
            seed: Some(7),
            ..SamplingParams::default()
        };
        params.normalize();
        assert_eq!(
            (params.temperature, params.top_k, params.seed),
            (-0.5, TOP_K_DISABLED, Some(7))
        );
        assert!(params.is_normalized);

        let mut params = SamplingParams {
            temperature: 0.0,
            ..SamplingParams::default()
        };
        params.normalize();
        assert_eq!((params.temperature, params.top_k), (1.0, 1));
    }
}
