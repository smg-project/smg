use std::{collections::HashMap, time::Instant};

use llm_multimodal::{
    EncoderDtype, EncoderInput, EncoderInputView, FirstDimSpan, ModelSpecificValue, WireBytes,
};
use tracing::{info, warn};

use super::log_mm_timing_enabled;
use crate::routers::grpc::proto_wrapper::{
    write_tokenspeed_shm_with, TensorBytes, TokenSpeedTensor,
};

/// Returns the dtype the bytes were actually written in, which is what the receiver must be told to
/// read them at.
pub(super) fn serialize_encoder_input_owned(
    encoder_input: EncoderInput,
    dtype: &str,
) -> anyhow::Result<(WireBytes, Vec<u32>, String)> {
    let dtype = wire_dtype(dtype, true);
    let shape = shape_u32(&encoder_input.view());
    let bytes = encoder_input
        .into_wire_bytes_as(dtype)
        .map_err(|message| anyhow::Error::new(WireMismatch(message)))?;
    Ok((bytes, shape, dtype.to_string()))
}

/// Only a change of the worker pool between dtype resolution and assembly produces this; it is the
/// gateway's transient error, and request builders answer it with a retryable status.
#[derive(Debug)]
pub(crate) struct WireMismatch(pub(super) String);

impl std::fmt::Display for WireMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "the images were prepared for another encoder dtype than the selected worker reads: {}",
            self.0
        )
    }
}

impl std::error::Error for WireMismatch {}

impl WireMismatch {
    pub(crate) fn is(error: &anyhow::Error) -> bool {
        error.chain().any(|cause| cause.is::<WireMismatch>())
    }
}

pub(super) fn serialize_tokenspeed_encoder_input(
    input: &EncoderInputView<'_>,
    dtype: &str,
    shm_enabled: bool,
    shm_min_bytes: usize,
) -> anyhow::Result<TokenSpeedTensor> {
    let (dtype, shape) = tokenspeed_wire_shape(input, dtype)?;
    if let Some(tensor) = tokenspeed_shm_tensor(input, dtype, &shape, shm_enabled, shm_min_bytes) {
        return Ok(tensor);
    }
    let bytes = input
        .try_write_as(dtype)
        .map_err(|message| anyhow::Error::new(WireMismatch(message)))?;
    Ok(TokenSpeedTensor::inline(bytes, shape, dtype.to_string()))
}

pub(super) fn serialize_tokenspeed_encoder_input_owned(
    input: EncoderInput,
    dtype: &str,
    shm_enabled: bool,
    shm_min_bytes: usize,
) -> anyhow::Result<TokenSpeedTensor> {
    let view = input.view();
    let (dtype, shape) = match tokenspeed_wire_shape(&view, dtype) {
        Ok(wire) => wire,
        Err(error) => {
            recycle_encoder_input(input);
            return Err(error);
        }
    };
    if let Some(tensor) = tokenspeed_shm_tensor(&view, dtype, &shape, shm_enabled, shm_min_bytes) {
        recycle_encoder_input(input);
        return Ok(tensor);
    }
    let bytes = input
        .into_wire_bytes_as(dtype)
        .map_err(|message| anyhow::Error::new(WireMismatch(message)))?;
    Ok(TokenSpeedTensor::inline(bytes, shape, dtype.to_string()))
}

/// Returns the wire bytes or patches to the buffer pool, where a drop would free them.
pub(super) fn recycle_encoder_input(input: EncoderInput) {
    match input {
        EncoderInput::Wire { bytes, .. } => llm_multimodal::buffer_pool::recycle(bytes),
        EncoderInput::U8 { patches, .. } => {
            llm_multimodal::buffer_pool::recycle(patches.into_raw_vec_and_offset().0);
        }
        EncoderInput::F32(_) | EncoderInput::SharedWire { .. } => {}
    }
}

fn tokenspeed_wire_shape(
    input: &EncoderInputView<'_>,
    dtype: &str,
) -> anyhow::Result<(EncoderDtype, Vec<u32>)> {
    // TokenSpeed reads float widths only.
    let dtype = wire_dtype(dtype, false);
    input
        .writable_as(dtype)
        .map_err(|message| anyhow::Error::new(WireMismatch(message)))?;
    Ok((dtype, shape_u32(input)))
}

fn tokenspeed_shm_tensor(
    input: &EncoderInputView<'_>,
    dtype: EncoderDtype,
    shape: &[u32],
    shm_enabled: bool,
    shm_min_bytes: usize,
) -> Option<TokenSpeedTensor> {
    let nbytes = input.len() * dtype.element_size();
    if !shm_enabled || nbytes < shm_min_bytes {
        return None;
    }
    let started = Instant::now();
    match write_tokenspeed_shm_with(nbytes, |output| {
        input
            .write_into(dtype, output)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidInput, error))
    }) {
        Ok(handle) => {
            if log_mm_timing_enabled() {
                info!(
                    nbytes,
                    elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                    "smg_mm_timing tokenspeed_shm_write_direct"
                );
            }
            Some(TokenSpeedTensor::shm(
                handle,
                shape.to_vec(),
                dtype.to_string(),
            ))
        }
        Err(error) => {
            use crate::observability::metrics::Metrics;
            warn!(
                ?error,
                nbytes,
                %dtype,
                "Failed to write TokenSpeed encoder input directly to SHM; falling back to bytes path"
            );
            Metrics::record_mm_shm_write_failure("tokenspeed");
            None
        }
    }
}

pub(super) fn wire_dtype(asked: &str, uint8_allowed: bool) -> EncoderDtype {
    match asked.parse::<EncoderDtype>() {
        Ok(EncoderDtype::Uint8) if !uint8_allowed => {
            warn!(
                dtype = asked,
                "TokenSpeed encoder inputs are floats; writing float32 instead of uint8"
            );
            EncoderDtype::Float32
        }
        Ok(dtype) => dtype,
        Err(_) => {
            warn!(
                dtype = asked,
                "Unsupported encoder input dtype; falling back to float32"
            );
            EncoderDtype::Float32
        }
    }
}

fn shape_u32(input: &EncoderInputView<'_>) -> Vec<u32> {
    input.shape().iter().map(|&d| d as u32).collect()
}

pub(super) fn serialize_model_specific(
    model_specific: HashMap<String, ModelSpecificValue>,
) -> HashMap<String, TensorBytes> {
    model_specific
        .into_iter()
        .filter_map(|(key, value)| match model_specific_to_tensor_bytes(&value) {
            Some(tensor) => Some((key, tensor)),
            None => {
                warn!(tensor_key = %key, "Dropping unsupported model_specific value during multimodal serialization");
                None
            }
        })
        .collect()
}

pub(super) fn model_specific_to_tensor_bytes(value: &ModelSpecificValue) -> Option<TensorBytes> {
    model_specific_rows_to_tensor_bytes(value, None)
}

/// `span` of `None` converts the whole value.
pub(super) fn model_specific_rows_to_tensor_bytes(
    value: &ModelSpecificValue,
    span: Option<&FirstDimSpan>,
) -> Option<TensorBytes> {
    fn rows<'a, T>(
        data: &'a [T],
        shape: &'a [usize],
        span: Option<&'a FirstDimSpan>,
    ) -> (&'a [T], &'a [usize]) {
        match span {
            Some(span) => (&data[span.elements.clone()], &span.shape),
            None => (data, shape),
        }
    }
    match value {
        ModelSpecificValue::Tensor { data, shape } => {
            let (data, shape) = rows(data, shape, span);
            Some(TensorBytes {
                data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                shape: shape.iter().map(|&d| d as u32).collect(),
                dtype: "float32".to_string(),
            })
        }
        ModelSpecificValue::IntTensor { data, shape } => {
            let (data, shape) = rows(data, shape, span);
            Some(TensorBytes {
                data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                shape: shape.iter().map(|&d| d as u32).collect(),
                dtype: "int64".to_string(),
            })
        }
        ModelSpecificValue::UintTensor { data, shape } => {
            let (data, shape) = rows(data, shape, span);
            Some(TensorBytes {
                data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                shape: shape.iter().map(|&d| d as u32).collect(),
                dtype: "uint32".to_string(),
            })
        }
        ModelSpecificValue::UintVec(v) => {
            let (v, _) = rows(v, &[], span);
            Some(TensorBytes {
                data: v.iter().flat_map(|val| val.to_le_bytes()).collect(),
                shape: vec![v.len() as u32],
                dtype: "uint32".to_string(),
            })
        }
        ModelSpecificValue::IntVec(v) => {
            let (v, _) = rows(v, &[], span);
            Some(TensorBytes {
                data: v.iter().flat_map(|val| val.to_le_bytes()).collect(),
                shape: vec![v.len() as u32],
                dtype: "int64".to_string(),
            })
        }
        ModelSpecificValue::FloatVec(v) => {
            let (v, _) = rows(v, &[], span);
            Some(TensorBytes {
                data: v.iter().flat_map(|val| val.to_le_bytes()).collect(),
                shape: vec![v.len() as u32],
                dtype: "float32".to_string(),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/serialize/tests.rs"]
mod tests;
