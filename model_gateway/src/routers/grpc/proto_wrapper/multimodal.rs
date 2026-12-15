//! Multimodal request tensors can travel inline, in shared memory or over RDMA.
//! For vLLM and TokenSpeed, resolve SHM settings per request before conversion so `into_proto`
//! need not reread configuration or the environment. Eligibility depends on mode and, in `auto`,
//! worker locality. The `shm` module handles unlinking.

use std::{collections::HashMap, time::Instant};

use bytes::Bytes;
use llm_multimodal::WireBytes;
use rand::RngExt;
use smg_grpc_client::{
    common_proto as common, sglang_proto as sglang, tokenspeed_proto as tokenspeed,
    trtllm_proto as trtllm, vllm_proto as vllm,
};
use smg_mm_rdma::RdmaExporter;

use super::{
    log_mm_timing_enabled, mm_rdma_exporter, shm::write_tokenspeed_shm, VLLM_MROPE_GRID_KEYS,
};

/// Response shape determines whether to add or replace token IDs, sampled logprobs and counts.
/// TokenSpeed sends vLLM-shaped deltas over ZMQ and cumulative totals over gRPC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkSemantics {
    /// Accumulate each chunk's new values. The terminal `Complete` repeats the totals.
    Delta,
    /// Replace totals with each chunk's running totals. The terminal `Complete` is authoritative.
    Cumulative,
}

impl ChunkSemantics {
    pub fn is_delta(self) -> bool {
        matches!(self, Self::Delta)
    }
}

/// Encode-to-prefill bootstrap data for one item on wires that support it.
#[derive(Clone, Debug)]
pub(crate) struct EncodeItemBootstrapInfo {
    pub item_index: u32,
    pub bootstrap_host: String,
    pub bootstrap_port: i32,
    pub bootstrap_room: i64,
}

/// The assembly stage prepares tensors for each backend except TRT-LLM, which processes raw images.
#[derive(Debug)]
pub enum MultimodalData {
    Sglang(SglangMultimodalData),
    Vllm(VllmMultimodalData),
    Trtllm(TrtllmMultimodalData),
    TokenSpeed(TokenSpeedMultimodalData),
}

impl MultimodalData {
    /// Bytes of media the request body itself carries.
    pub fn inline_bytes(&self) -> usize {
        match self {
            Self::Sglang(data) => data.inline_bytes(),
            Self::Vllm(data) => data.inline_bytes(),
            Self::Trtllm(data) => data.image_data.iter().map(Bytes::len).sum(),
            Self::TokenSpeed(data) => data
                .items
                .iter()
                .map(|item| {
                    let encoder = match &item.encoder_input.storage {
                        TokenSpeedTensorStorage::Inline(bytes) => bytes.len(),
                        TokenSpeedTensorStorage::Shm(_) | TokenSpeedTensorStorage::Remote(_) => 0,
                    };
                    encoder + tensor_bytes(&item.model_specific_tensors)
                })
                .sum(),
        }
    }
}

fn tensor_bytes(tensors: &HashMap<String, TensorBytes>) -> usize {
    tensors.values().map(|tensor| tensor.data.len()).sum()
}

impl VllmMultimodalData {
    /// Bytes of this batch and of every batch travelling with it.
    pub fn inline_bytes(&self) -> usize {
        self.pixel_values.len()
            + tensor_bytes(&self.model_specific_tensors)
            + self
                .extra_batches
                .iter()
                .map(Self::inline_bytes)
                .sum::<usize>()
    }
}

#[derive(Debug)]
pub struct SglangMultimodalData {
    pub extra_batches: Vec<SglangMultimodalData>,
    pub modality: String,
    pub image_data: Vec<Vec<u8>>,
    pub pixel_values: WireBytes,
    pub pixel_values_shape: Vec<u32>,
    /// The width `pixel_values` was written in, which the receiver reads it at.
    pub pixel_values_dtype: String,
    pub model_specific_tensors: HashMap<String, TensorBytes>,
    pub im_token_id: Option<u32>,
    /// Patch-only placeholder offsets aligned 1:1 with vision encoder output.
    pub mm_placeholders: Vec<(u32, u32)>,
}

#[derive(Debug)]
pub struct VllmMultimodalData {
    pub pixel_values: WireBytes,
    pub pixel_values_shape: Vec<u32>,
    /// The width `pixel_values` was written in, which the receiver reads it at.
    pub pixel_values_dtype: String,
    pub model_specific_tensors: HashMap<String, TensorBytes>,
    pub im_token_id: Option<u32>,
    /// Full structural placeholder offsets (vLLM filters via is_embed mask).
    pub mm_placeholders: Vec<(u32, u32)>,
    pub mm_hashes: Vec<String>,
    pub batched_keys: Vec<String>,
    pub flat_keys: HashMap<String, String>,
    /// Tensor keys that should remain on CPU (`keep_on_cpu=True` in vLLM).
    pub keep_on_cpu_keys: Vec<String>,
    /// Override the model's primary input key. `None` keeps the default `pixel_values`.
    pub encoder_input_key: Option<String>,
    /// Image or video. Video selects `pixel_values_videos` and `video_grid_thw` on the servicer.
    pub modality: common::Modality,
    /// Apply the request's `shm_min_bytes` threshold to each eligible tensor.
    pub shm_enabled: bool,
    pub shm_min_bytes: usize,
    /// Only `pixel_values` may use RDMA, and only if the worker can pull remote tensors.
    pub rdma_enabled: bool,
    /// Other modalities in a mixed request travel in `extra_mm_inputs`.
    pub extra_batches: Vec<VllmMultimodalData>,
}

/// Share each raw image file with its frame without copying.
#[derive(Debug)]
pub struct TrtllmMultimodalData {
    pub image_data: Vec<Bytes>,
}

/// TokenSpeed multimodal data: preprocessed encoder input with patch-only placeholders.
#[derive(Debug)]
pub struct TokenSpeedMultimodalData {
    pub items: Vec<TokenSpeedMultimodalItem>,
    pub shm_enabled: bool,
    /// SHM threshold in bytes. Worker overrides take precedence over router configuration,
    /// then the environment, then the default. Smaller inline tensors skip SHM.
    pub shm_min_bytes: usize,
}

#[derive(Debug)]
pub struct TokenSpeedMultimodalItem {
    pub modality: TokenSpeedModality,
    pub encoder_input: TokenSpeedTensor,
    pub model_specific_tensors: HashMap<String, TensorBytes>,
    pub placeholder_token_id: Option<u32>,
    pub mm_placeholders: Vec<(u32, u32)>,
    pub content_hash: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenSpeedModality {
    Image,
    Audio,
    Video,
}

#[derive(Debug, Clone)]
pub struct TensorBytes {
    pub data: Vec<u8>,
    pub shape: Vec<u32>,
    pub dtype: String,
}

/// Stages choose storage here without editing the generated `TensorData` oneof.
#[derive(Debug, Clone)]
pub struct TokenSpeedTensor {
    pub storage: TokenSpeedTensorStorage,
    pub shape: Vec<u32>,
    pub dtype: String,
}

#[derive(Debug, Clone)]
pub enum TokenSpeedTensorStorage {
    Inline(WireBytes),
    Shm(common::ShmHandle),
    Remote(common::RemoteTensorHandle),
}

impl TokenSpeedTensor {
    pub fn inline(data: impl Into<WireBytes>, shape: Vec<u32>, dtype: String) -> Self {
        Self {
            storage: TokenSpeedTensorStorage::Inline(data.into()),
            shape,
            dtype,
        }
    }

    pub fn shm(handle: common::ShmHandle, shape: Vec<u32>, dtype: String) -> Self {
        Self {
            storage: TokenSpeedTensorStorage::Shm(handle),
            shape,
            dtype,
        }
    }

    pub fn remote(handle: common::RemoteTensorHandle, shape: Vec<u32>, dtype: String) -> Self {
        Self {
            storage: TokenSpeedTensorStorage::Remote(handle),
            shape,
            dtype,
        }
    }

    pub fn nbytes(&self) -> usize {
        match &self.storage {
            TokenSpeedTensorStorage::Inline(data) => data.len(),
            TokenSpeedTensorStorage::Shm(handle) => handle.nbytes as usize,
            TokenSpeedTensorStorage::Remote(handle) => handle.nbytes as usize,
        }
    }
}

impl SglangMultimodalData {
    fn inline_bytes(&self) -> usize {
        self.image_data.iter().map(Vec::len).sum::<usize>()
            + self.pixel_values.len()
            + tensor_bytes(&self.model_specific_tensors)
            + self
                .extra_batches
                .iter()
                .map(Self::inline_bytes)
                .sum::<usize>()
    }

    /// Convert to the request's mm_inputs and extra_mm_inputs, as for vLLM.
    pub fn into_protos(mut self) -> (sglang::MultimodalInputs, Vec<sglang::MultimodalInputs>) {
        let extras = std::mem::take(&mut self.extra_batches)
            .into_iter()
            .map(Self::into_proto)
            .collect();
        (self.into_proto(), extras)
    }

    pub(super) fn into_proto(self) -> sglang::MultimodalInputs {
        let model_specific_tensors = self
            .model_specific_tensors
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    sglang::TensorData {
                        data: v.data.into(),
                        shape: v.shape,
                        dtype: v.dtype,
                    },
                )
            })
            .collect();

        let mm_placeholders = self
            .mm_placeholders
            .into_iter()
            .map(|(offset, length)| sglang::PlaceholderRange { offset, length })
            .collect();

        sglang::MultimodalInputs {
            feature_hash: None,
            image_urls: vec![],
            video_urls: vec![],
            audio_urls: vec![],
            image_data: self.image_data,
            video_data: vec![],
            audio_data: vec![],
            modalities: vec![self.modality],
            pixel_values: Some(sglang::TensorData {
                data: self.pixel_values.into_payload(),
                shape: self.pixel_values_shape,
                dtype: self.pixel_values_dtype,
            }),
            model_specific_tensors,
            im_token_id: self.im_token_id,
            mm_placeholders,
        }
    }
}

impl VllmMultimodalData {
    /// Convert to the request's `mm_inputs` and `extra_mm_inputs`.
    pub fn into_protos(mut self) -> (vllm::MultimodalInputs, Vec<vllm::MultimodalInputs>) {
        let extras = std::mem::take(&mut self.extra_batches)
            .into_iter()
            .map(Self::into_proto)
            .collect();
        (self.into_proto(), extras)
    }

    pub(super) fn into_proto(self) -> vllm::MultimodalInputs {
        let shm_enabled = self.shm_enabled;
        let shm_min_bytes = self.shm_min_bytes;
        let pixel_rdma = if self.rdma_enabled {
            mm_rdma_exporter().map(|exporter| MmRdmaExport {
                exporter,
                slot_key: rand::rng().random_range(0..i64::MAX),
            })
        } else {
            None
        };
        let model_specific_tensors = self
            .model_specific_tensors
            .into_iter()
            .map(|(k, v)| {
                // Keep all M-RoPE grids inline. The PD decode clone drops SHM grid tensors.
                let via_shm = shm_enabled && !VLLM_MROPE_GRID_KEYS.contains(&k.as_str());
                let payload = vllm_tensor_payload(v.data.into(), via_shm, shm_min_bytes, None);
                (
                    k,
                    vllm::TensorData {
                        shape: v.shape,
                        dtype: v.dtype,
                        payload: Some(payload),
                    },
                )
            })
            .collect();

        let mm_placeholders = self
            .mm_placeholders
            .into_iter()
            .map(|(offset, length)| vllm::PlaceholderRange { offset, length })
            .collect();

        vllm::MultimodalInputs {
            pixel_values: Some(vllm::TensorData {
                shape: self.pixel_values_shape,
                dtype: self.pixel_values_dtype,
                payload: Some(vllm_tensor_payload(
                    self.pixel_values,
                    shm_enabled,
                    shm_min_bytes,
                    pixel_rdma,
                )),
            }),
            model_specific_tensors,
            im_token_id: self.im_token_id,
            mm_placeholders,
            mm_hashes: self.mm_hashes,
            batched_keys: self.batched_keys,
            flat_keys: self.flat_keys,
            keep_on_cpu_keys: self.keep_on_cpu_keys,
            modality: self.modality as i32,
            encoder_input_key: self.encoder_input_key,
        }
    }
}

impl TrtllmMultimodalData {
    pub fn into_proto(self) -> trtllm::MultimodalInput {
        trtllm::MultimodalInput {
            image_data: self.image_data,
        }
    }
}

impl TokenSpeedMultimodalData {
    /// With `rdma_enabled`, try RDMA for each inline `encoder_input` with a random slot key.
    /// EPD passes `false` because it stages with `bootstrap_room` first.
    pub fn into_proto(self, rdma_enabled: bool) -> tokenspeed::MultimodalInputs {
        let shm_enabled = self.shm_enabled;
        let shm_min_bytes = self.shm_min_bytes;
        let rdma_exporter = if rdma_enabled {
            mm_rdma_exporter()
        } else {
            None
        };
        let items = self
            .items
            .into_iter()
            .map(|item| item.into_proto(shm_enabled, shm_min_bytes, rdma_exporter))
            .collect();
        tokenspeed::MultimodalInputs { items }
    }
}

impl TokenSpeedMultimodalItem {
    fn into_proto(
        self,
        shm_enabled: bool,
        shm_min_bytes: usize,
        rdma_exporter: Option<&RdmaExporter>,
    ) -> tokenspeed::MultimodalItem {
        let placeholders = self
            .mm_placeholders
            .into_iter()
            .map(|(offset, length)| tokenspeed::PlaceholderRange { offset, length })
            .collect::<Vec<_>>();

        // Exclude model-specific tensors from RDMA to reserve the fixed slots for encoder inputs.
        let model_specific_tensors = self
            .model_specific_tensors
            .into_iter()
            .map(|(k, v)| (k, tensor_bytes_to_tokenspeed(v, shm_enabled, shm_min_bytes)))
            .collect::<HashMap<_, _>>();

        let encoder_rdma = rdma_exporter.map(|exporter| MmRdmaExport {
            exporter,
            slot_key: rand::rng().random_range(0..i64::MAX),
        });
        let encoder_input = Some(tokenspeed_tensor_to_proto(
            self.encoder_input,
            shm_enabled,
            shm_min_bytes,
            encoder_rdma,
        ));

        tokenspeed::MultimodalItem {
            modality: match self.modality {
                TokenSpeedModality::Image => common::Modality::Image as i32,
                TokenSpeedModality::Audio => common::Modality::Audio as i32,
                TokenSpeedModality::Video => common::Modality::Video as i32,
            },
            content_hash: self.content_hash,
            encoder_input,
            model_specific_tensors,
            placeholders,
            placeholder_token_id: self.placeholder_token_id,
        }
    }
}

fn tokenspeed_tensor_to_proto(
    value: TokenSpeedTensor,
    shm_enabled: bool,
    shm_min_bytes: usize,
    rdma: Option<MmRdmaExport<'_>>,
) -> tokenspeed::TensorData {
    use crate::observability::metrics::Metrics;
    let TokenSpeedTensor {
        storage,
        shape,
        dtype,
    } = value;
    let payload = match storage {
        TokenSpeedTensorStorage::Inline(data) => {
            tokenspeed_tensor_payload(data, shm_enabled, shm_min_bytes, rdma)
        }
        // Encoder input already written directly to SHM upstream — meter it here.
        TokenSpeedTensorStorage::Shm(handle) => {
            Metrics::record_mm_tensor("tokenspeed", "shm", handle.nbytes as usize);
            tokenspeed::tensor_data::Payload::Shm(handle)
        }
        TokenSpeedTensorStorage::Remote(handle) => {
            Metrics::record_mm_tensor("tokenspeed", "remote", handle.nbytes as usize);
            tokenspeed::tensor_data::Payload::Remote(handle)
        }
    };

    tokenspeed::TensorData {
        shape,
        dtype,
        payload: Some(payload),
    }
}

pub(super) fn tensor_bytes_to_tokenspeed(
    value: TensorBytes,
    shm_enabled: bool,
    shm_min_bytes: usize,
) -> tokenspeed::TensorData {
    let TensorBytes { data, shape, dtype } = value;

    tokenspeed::TensorData {
        shape,
        dtype,
        payload: Some(tokenspeed_tensor_payload(
            data.into(),
            shm_enabled,
            shm_min_bytes,
            None,
        )),
    }
}

enum MmTensorPayload {
    Inline(WireBytes),
    Shm(common::ShmHandle),
    Remote(common::RemoteTensorHandle),
}

/// The RDMA descriptor carries `slot_key` to identify the staged tensor.
#[derive(Clone, Copy)]
struct MmRdmaExport<'a> {
    exporter: &'a RdmaExporter,
    slot_key: i64,
}

/// Stage an immutable tensor into the RDMA arena. Empty tensors stay inline.
fn export_rdma_tensor(
    exporter: &RdmaExporter,
    slot_key: i64,
    data: &[u8],
) -> Option<common::RemoteTensorHandle> {
    if data.is_empty() {
        return None;
    }
    let nbytes = data.len() as u64;
    exporter
        .export_slice(slot_key, data)
        .map(|descriptor| common::RemoteTensorHandle {
            transport: "nixl".to_string(),
            descriptor,
            nbytes,
        })
}

/// Try RDMA with the supplied slot key. Non-inline tensors pass through unchanged.
pub(crate) fn stage_tokenspeed_tensor_rdma(
    exporter: &RdmaExporter,
    slot_key: i64,
    tensor: TokenSpeedTensor,
) -> TokenSpeedTensor {
    let TokenSpeedTensor {
        storage,
        shape,
        dtype,
    } = tensor;
    let TokenSpeedTensorStorage::Inline(data) = storage else {
        return TokenSpeedTensor {
            storage,
            shape,
            dtype,
        };
    };
    match export_rdma_tensor(exporter, slot_key, &data) {
        Some(handle) => {
            data.recycle();
            TokenSpeedTensor::remote(handle, shape, dtype)
        }
        None => TokenSpeedTensor::inline(data, shape, dtype),
    }
}

fn resolve_mm_tensor_payload(
    data: WireBytes,
    shm_enabled: bool,
    min_bytes: usize,
    engine: &'static str,
    rdma: Option<MmRdmaExport<'_>>,
) -> MmTensorPayload {
    use crate::observability::metrics::Metrics;
    let log_timing = log_mm_timing_enabled();

    let nbytes = data.len();
    if let Some(handle) =
        rdma.and_then(|rdma| export_rdma_tensor(rdma.exporter, rdma.slot_key, &data))
    {
        Metrics::record_mm_tensor(engine, "remote", nbytes);
        data.recycle();
        return MmTensorPayload::Remote(handle);
    }
    if !shm_enabled || nbytes < min_bytes {
        if log_timing {
            tracing::info!(
                engine,
                nbytes,
                min_bytes,
                "smg_mm_timing mm_tensor_payload_inline"
            );
        }
        Metrics::record_mm_tensor(engine, "inline", nbytes);
        return MmTensorPayload::Inline(data);
    }

    let started = Instant::now();
    match write_tokenspeed_shm(&data) {
        Ok(handle) => {
            if log_timing {
                tracing::info!(
                    engine,
                    nbytes,
                    elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
                    "smg_mm_timing mm_shm_write"
                );
            }
            Metrics::record_mm_tensor(engine, "shm", nbytes);
            // The segment holds the copy; the buffer goes back to the pool.
            data.recycle();
            MmTensorPayload::Shm(handle)
        }
        Err(error) => {
            tracing::warn!(
                ?error,
                engine,
                nbytes,
                "Failed to write multimodal SHM tensor; falling back to inline"
            );
            Metrics::record_mm_shm_write_failure(engine);
            Metrics::record_mm_tensor(engine, "inline", nbytes);
            MmTensorPayload::Inline(data)
        }
    }
}

fn tokenspeed_tensor_payload(
    data: WireBytes,
    shm_enabled: bool,
    min_bytes: usize,
    rdma: Option<MmRdmaExport<'_>>,
) -> tokenspeed::tensor_data::Payload {
    match resolve_mm_tensor_payload(data, shm_enabled, min_bytes, "tokenspeed", rdma) {
        MmTensorPayload::Inline(data) => {
            tokenspeed::tensor_data::Payload::Inline(data.into_payload())
        }
        MmTensorPayload::Shm(handle) => tokenspeed::tensor_data::Payload::Shm(handle),
        MmTensorPayload::Remote(handle) => tokenspeed::tensor_data::Payload::Remote(handle),
    }
}

fn vllm_tensor_payload(
    data: WireBytes,
    shm_enabled: bool,
    min_bytes: usize,
    rdma: Option<MmRdmaExport<'_>>,
) -> vllm::tensor_data::Payload {
    match resolve_mm_tensor_payload(data, shm_enabled, min_bytes, "vllm", rdma) {
        MmTensorPayload::Inline(data) => vllm::tensor_data::Payload::Inline(data.into_payload()),
        MmTensorPayload::Shm(handle) => vllm::tensor_data::Payload::Shm(handle),
        MmTensorPayload::Remote(handle) => vllm::tensor_data::Payload::Remote(handle),
    }
}
