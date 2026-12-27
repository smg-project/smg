use std::collections::HashMap;

use bytes::Bytes;
use serde::{Deserialize, Serialize};
use serde_repr::{Deserialize_repr, Serialize_repr};
use serde_tuple::{Deserialize_tuple, Serialize_tuple};

use crate::{
    codec::{
        dtype::decode_error,
        tensor::{
            decode_tensor_f32, lies_within, resolve_array_bytes, DecodedFloatTensor, WireArrayData,
            WireTensor,
        },
    },
    error::Result,
};

/// Pooling accepts only `FinalOnly` (`PoolingParams.__post_init__`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize_repr, Deserialize_repr)]
#[repr(u8)]
pub enum RequestOutputKind {
    Cumulative = 0,
    Delta = 1,
    #[default]
    FinalOnly = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoolingTask {
    #[serde(rename = "embed")]
    Embed,
    #[serde(rename = "classify")]
    Classify,
    #[serde(rename = "token_embed")]
    TokenEmbed,
    #[serde(rename = "token_classify")]
    TokenClassify,
    #[serde(rename = "plugin")]
    Plugin,
    #[serde(rename = "embed&token_classify")]
    EmbedAndTokenClassify,
}

/// An engine's `get_supported_tasks` answer is filtered by this to find the pooling tasks.
pub const POOLING_TASKS: [&str; 6] = [
    "embed",
    "classify",
    "token_embed",
    "token_classify",
    "plugin",
    "embed&token_classify",
];

/// Worker-side late-interaction scoring metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize_tuple, Deserialize_tuple)]
pub struct LateInteractionParams {
    pub mode: String,
    pub query_key: String,
    #[serde(default)]
    pub query_uses: Option<u32>,
}

/// Positional array in this field order (the wire contract, do not reorder); vLLM encodes all ten
/// positions, defaults included.
#[derive(Debug, Clone, PartialEq, Default, Serialize_tuple, Deserialize_tuple)]
pub struct PoolingParams {
    /// Apply the pooler's activation (L2 normalization for `embed`). The engine's heads treat
    /// `None` as off; vLLM's frontend resolves it to the pooler config's value, else `true`.
    #[serde(default)]
    pub use_activation: Option<bool>,
    #[serde(default)]
    pub dimensions: Option<u32>,
    #[serde(default)]
    pub step_tag_id: Option<u32>,
    #[serde(default)]
    pub returned_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub task: Option<PoolingTask>,
    #[serde(default)]
    pub requires_token_ids: bool,
    #[serde(default)]
    pub skip_reading_prefix_cache: Option<bool>,
    #[serde(default)]
    pub late_interaction_params: Option<LateInteractionParams>,
    #[serde(default)]
    pub extra_kwargs: Option<HashMap<String, serde_json::Value>>,
    #[serde(default)]
    pub output_kind: RequestOutputKind,
}

/// The pooler config's `use_activation` and Matryoshka `dimensions`, which vLLM's frontend fills
/// into a pooling request's unset parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolerDefaults {
    pub use_activation: Option<bool>,
    pub dimensions: Option<u32>,
}

impl PoolingParams {
    /// The embed parameters vLLM's frontend sends for a model with `pooler`: its `dimensions` and
    /// its `use_activation`, on when unset, with prefix-cache reads enabled.
    pub fn embed_for(pooler: PoolerDefaults) -> Self {
        Self {
            use_activation: pooler.use_activation.or(Some(true)),
            dimensions: pooler.dimensions,
            task: Some(PoolingTask::Embed),
            skip_reading_prefix_cache: Some(false),
            ..Self::default()
        }
    }

    /// A pooler config overriding `use_activation` or `dimensions` is the caller's to apply on top.
    pub fn embed() -> Self {
        Self::embed_for(PoolerDefaults::default())
    }
}

/// The pooled tensor a finished pooling request carries in `pooling_output`, as it came off the
/// wire: dtype and shape as the engine wrote them.
#[derive(Debug, Clone, PartialEq)]
pub struct PoolingOutput {
    tensor: WireTensor,
}

impl PoolingOutput {
    /// Wrap an already-built wire tensor (the mock engine's send side).
    pub fn new(tensor: WireTensor) -> Self {
        Self { tensor }
    }

    /// An inline payload sliced from the primary frame is copied out: that frame holds every output
    /// of the step, and a pooled tensor outlives its decode.
    pub(crate) fn resolve(tensor: WireTensor, frames: &[Bytes]) -> Result<Self> {
        let WireTensor { dtype, shape, data } = tensor;
        let bytes = match data {
            WireArrayData::RawView(view)
                if frames
                    .first()
                    .is_some_and(|frame| lies_within(frame, &view)) =>
            {
                Bytes::copy_from_slice(&view)
            }
            data => resolve_array_bytes(data, "pooling_output", frames)?,
        };
        Ok(Self {
            tensor: WireTensor::from_raw_bytes(dtype, shape, bytes),
        })
    }

    /// The tensor's dtype, as the engine named it (`float32`, `bfloat16`, ...).
    pub fn dtype(&self) -> &str {
        &self.tensor.dtype
    }

    pub fn shape(&self) -> &[usize] {
        &self.tensor.shape
    }

    /// The tensor in its wire form (the send side's encoding input).
    pub fn as_wire(&self) -> &WireTensor {
        &self.tensor
    }

    /// The values as `f32`, in row-major order with the shape.
    pub fn decode_f32(&self) -> Result<DecodedFloatTensor> {
        decode_tensor_f32(self.tensor.clone(), "pooling_output", &[])
    }

    /// The embedding vector as `f32`; an error when the tensor is not rank 1 or does not decode.
    pub fn to_vector(&self) -> Result<Vec<f32>> {
        let decoded = self.decode_f32()?;
        if decoded.shape.len() != 1 {
            return Err(decode_error(
                "pooling_output",
                &format!("expected a rank-1 embedding, got shape {:?}", decoded.shape),
            ));
        }
        Ok(decoded.data)
    }
}

#[cfg(test)]
mod tests {
    use rmpv::Value;

    use super::*;
    use crate::codec::{decode_msgpack, decode_value, encode_msgpack, hex};

    const VLLM_EMBED_PARAMS: &str = "9ac3c0c0c0a5656d626564c2c2c0c002";
    const VLLM_RAW_EMBED_PARAMS: &str = "9ac0c0c0c0a5656d626564c2c0c0c002";

    #[test]
    fn embed_params_encode_byte_for_byte_like_vllm() {
        assert_eq!(
            encode_msgpack(&PoolingParams::embed()).unwrap(),
            hex(VLLM_EMBED_PARAMS)
        );
        let raw = PoolingParams {
            task: Some(PoolingTask::Embed),
            ..PoolingParams::default()
        };
        assert_eq!(encode_msgpack(&raw).unwrap(), hex(VLLM_RAW_EMBED_PARAMS));
        let Value::Array(array) = decode_value(&hex(VLLM_EMBED_PARAMS)).unwrap() else {
            panic!("expected array");
        };
        assert_eq!(array.len(), 10);
        assert_eq!(array[0], Value::from(true)); // use_activation
        assert_eq!(array[4], Value::from("embed")); // task
        assert_eq!(array[5], Value::from(false)); // requires_token_ids
        assert_eq!(array[6], Value::from(false)); // skip_reading_prefix_cache
        assert_eq!(array[9], Value::from(2)); // output_kind FINAL_ONLY
    }

    #[test]
    fn embed_params_take_the_pooler_defaults() {
        assert_eq!(
            PoolingParams::embed_for(PoolerDefaults::default()),
            PoolingParams::embed()
        );
        let params = PoolingParams::embed_for(PoolerDefaults {
            use_activation: Some(false),
            dimensions: Some(256),
        });
        assert_eq!(params.use_activation, Some(false));
        assert_eq!(params.dimensions, Some(256));
        assert_eq!(params.task, Some(PoolingTask::Embed));
        assert_eq!(params.skip_reading_prefix_cache, Some(false));
        let params = PoolingParams::embed_for(PoolerDefaults {
            use_activation: None,
            dimensions: Some(64),
        });
        assert_eq!(params.use_activation, Some(true));
        assert_eq!(params.dimensions, Some(64));
    }

    #[test]
    fn pooling_params_decode_full_and_truncated_arrays() {
        assert_eq!(
            decode_msgpack::<PoolingParams>(&hex(VLLM_EMBED_PARAMS)).unwrap(),
            PoolingParams::embed()
        );
        let short = Value::Array(vec![Value::Nil, Value::from(64), Value::Nil, Value::Nil]);
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &short).unwrap();
        let decoded: PoolingParams = decode_msgpack(&bytes).unwrap();
        assert_eq!(decoded.dimensions, Some(64));
        assert_eq!(decoded.task, None);
        assert_eq!(decoded.output_kind, RequestOutputKind::FinalOnly);
    }

    #[test]
    fn pooling_output_decodes_to_a_vector_and_rejects_other_ranks() {
        let vector =
            PoolingOutput::new(WireTensor::from_f32(vec![3], vec![0.25, -1.5, 3.0]).unwrap());
        assert_eq!(vector.dtype(), "float32");
        assert_eq!(vector.shape(), &[3]);
        assert_eq!(vector.to_vector().unwrap(), vec![0.25, -1.5, 3.0]);

        let matrix =
            PoolingOutput::new(WireTensor::from_f32(vec![1, 3], vec![0.25, -1.5, 3.0]).unwrap());
        assert_eq!(matrix.decode_f32().unwrap().shape, vec![1, 3]);
        let error = matrix.to_vector().unwrap_err();
        assert!(error.to_string().contains("rank-1"), "{error}");

        let ints = PoolingOutput::new(WireTensor::from_i64(vec![2], vec![1, 2]).unwrap());
        assert!(ints.to_vector().is_err());
    }
}
