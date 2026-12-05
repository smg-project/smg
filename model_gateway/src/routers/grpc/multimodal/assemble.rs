//! Assembly: convert a [`MultimodalIntermediate`] into backend-specific
//! `MultimodalData` once the target backend is known (after worker selection).
//!
//! For TokenSpeed this also splits the batched preprocessing output into
//! per-item encoder inputs and per-item content hashes used for encode routing.

use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    time::Instant,
};

use anyhow::{Context, Result};
use llm_multimodal::{
    EncoderDtype, EncoderFieldLayouts, EncoderInput, EncoderInputView, FieldLayout, Modality,
    ModelSpecificValue, PlaceholderRange, PreprocessedEncoderInputs,
};
use smg_grpc_client::common_proto as common;
use smg_worker::identity::basic::RuntimeType;
use tracing::{info, warn};

use super::{
    capability::ensure_backend_supports_modalities,
    log_mm_timing_enabled,
    process::on_pool_unrecorded,
    serialize::{
        model_specific_to_tensor_bytes, recycle_encoder_input, serialize_encoder_input_owned,
        serialize_model_specific, serialize_tokenspeed_encoder_input,
        serialize_tokenspeed_encoder_input_owned, wire_dtype,
    },
    transport::{
        mm_encoder_input_dtype, mm_sglang_encoder_input_dtype, mm_vllm_device_normalizes,
        mm_vllm_encoder_input_dtype, resolve_mm_shm_enabled, resolve_mm_shm_min_bytes,
    },
    MediaBatch, MultimodalIntermediate, PrecomputedMultimodalIntermediate, PromptBinding,
};
use crate::routers::grpc::{
    backend_client::BackendClient,
    client::GrpcClient,
    context::WorkerSelection,
    proto_wrapper::{
        cleanup_tokenspeed_items_encoder_shm, mm_shm_dev_writable, write_epd_shm_with, EpdShmGuard,
        SglangMultimodalData, TensorBytes, TokenSpeedModality, TokenSpeedMultimodalData,
        TokenSpeedMultimodalItem, TokenSpeedTensor, TrtllmMultimodalData, VllmMultimodalData,
    },
    MultimodalData,
};

/// Assemble backend-specific multimodal data from the intermediate.
///
/// Called in request_building after worker selection, when the backend is known.
pub(crate) async fn assemble_multimodal_data(
    intermediate: MultimodalIntermediate,
    client: &BackendClient,
    workers: Option<&WorkerSelection>,
) -> Result<MultimodalData> {
    assemble_multimodal_data_impl(intermediate, client, workers, false).await
}

/// Assemble multimodal data for a prefill request whose item embeddings will
/// arrive out-of-band from encode workers.
pub(crate) async fn assemble_multimodal_data_after_encode(
    intermediate: MultimodalIntermediate,
    client: &BackendClient,
    workers: Option<&WorkerSelection>,
) -> Result<MultimodalData> {
    assemble_multimodal_data_impl(intermediate, client, workers, true).await
}

/// Dispatch assembly using the selected backend and worker metadata.
async fn assemble_multimodal_data_impl(
    intermediate: MultimodalIntermediate,
    client: &BackendClient,
    workers: Option<&WorkerSelection>,
    omit_prefill_pixels: bool,
) -> Result<MultimodalData> {
    validate_intermediate(&intermediate)?;
    // Defense in depth: worker selection already rejected unsupported (backend,
    // modality) combinations. Re-assert here against the same capability matrix
    // so assembly can never silently mishandle a modality the backend lacks.
    ensure_backend_supports_modalities(client.runtime_type(), &intermediate)?;
    match client {
        BackendClient::Grpc(GrpcClient::Sglang(_)) => assemble_sglang_data(intermediate, workers),
        BackendClient::Grpc(GrpcClient::Vllm(_)) => Ok(MultimodalData::Vllm(
            assemble_vllm_batches(intermediate, workers)?,
        )),
        BackendClient::Grpc(GrpcClient::Trtllm(_)) => {
            let batch = into_single_batch(intermediate, "TRT-LLM")?;
            Ok(MultimodalData::Trtllm(assemble_trtllm(batch)?))
        }
        BackendClient::Grpc(GrpcClient::TokenSpeed(_)) => {
            let options = intermediate
                .batches()
                .iter()
                .map(|batch| {
                    tokenspeed_assembly_options(
                        batch.media.modality(),
                        workers,
                        omit_prefill_pixels,
                    )
                })
                .collect::<Vec<_>>();
            Ok(MultimodalData::TokenSpeed(
                spawn_tokenspeed_assembly(intermediate, options).await?,
            ))
        }
        BackendClient::Grpc(GrpcClient::Mlx(_)) => {
            anyhow::bail!("MLX does not support multimodal inputs")
        }
        BackendClient::Zmq(client) => match client.runtime() {
            // connect() resolves Unspecified to vLLM before the handshake, so
            // no Unspecified arm here; a runtime without an arm is a hard
            // error below.
            RuntimeType::Vllm => {
                let mut data = assemble_vllm_batches(intermediate, workers)?;
                // The ZMQ translate reads tensor bytes inline; this wire has no
                // /dev/shm or RDMA pull on the engine side.
                data.shm_enabled = false;
                data.rdma_enabled = false;
                for batch in &mut data.extra_batches {
                    batch.shm_enabled = false;
                    batch.rdma_enabled = false;
                }
                Ok(MultimodalData::Vllm(data))
            }
            RuntimeType::TokenSpeed => {
                let options = intermediate
                    .batches()
                    .iter()
                    .map(|batch| TokenSpeedAssemblyOptions {
                        // The ZMQ translate sends tensor bytes inline
                        // (ext-encoded msgpack): assemble without /dev/shm so no
                        // handle ever needs re-inlining at conversion. The wire
                        // does support ShmTensorHandle; wiring that up is a
                        // follow-up optimization.
                        shm_enabled: false,
                        ..tokenspeed_assembly_options(
                            batch.media.modality(),
                            workers,
                            omit_prefill_pixels,
                        )
                    })
                    .collect::<Vec<_>>();
                Ok(MultimodalData::TokenSpeed(
                    spawn_tokenspeed_assembly(intermediate, options).await?,
                ))
            }
            // The same modality batches the gRPC arm sends the servicer: the
            // adapter frames it as the scheduler's processor output.
            RuntimeType::Sglang => assemble_sglang_data(intermediate, workers),
            runtime => anyhow::bail!(
                "multimodal inputs are not supported over the {runtime} ZMQ backend yet"
            ),
        },
    }
}

/// Both transports share the same per-modality assembly.
/// Write every SGLang batch in the selected worker's declared floating dtype.
fn assemble_sglang_data(
    intermediate: MultimodalIntermediate,
    workers: Option<&WorkerSelection>,
) -> Result<MultimodalData> {
    Ok(MultimodalData::Sglang(assemble_sglang_batches(
        intermediate,
        mm_sglang_encoder_input_dtype(workers).as_str(),
    )?))
}

/// Minimum pixel payload size (in bytes) to transport via `/dev/shm` on the managed encoder path.
const EPD_SHM_MIN_BYTES: usize = 64 * 1024;
const EPD_PIXEL_ALIGN: usize = 64;

/// Per-item preprocessing options folded into the Rust encoder item hash.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CompactItemOptions {
    pub modality: Option<Modality>,
    pub detail: Option<llm_multimodal::ImageDetail>,
}

/// Compact batch metadata for the managed SGLang encoder bridge (no protobuf pixel wrapping).
#[derive(Debug, Clone)]
pub struct SglangCompactBatch {
    pub modality: String,
    pub pixel_dtype: String,
    pub pixel_shape: Vec<u32>,
    pub pixel_offset: usize,
    pub pixel_nbytes: usize,
    pub grid_thw: Vec<[i64; 3]>,
    pub placeholder_lengths: Vec<u32>,
    pub second_per_grid_ts: Option<(Vec<f32>, Vec<u32>)>,
    pub item_hashes: Vec<String>,
}

/// Compact output produced for Managed E: lightweight metadata plus zero-copy SHM or inline pixels.
#[derive(Debug)]
pub struct SglangCompactOutput {
    pub batches: Vec<SglangCompactBatch>,
    pub embedding_tokens: u64,
    pub shm_guard: Option<EpdShmGuard>,
    pub inline_pixels: Option<bytes::Bytes>,
}

/// Round `offset` up to the next multiple of `align`.
fn align_up(offset: usize, align: usize) -> Result<usize> {
    let rem = offset % align;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(align - rem)
            .context("compact pixel offset overflow")
    }
}

/// Derive a deterministic BLAKE3 item key folding modality, raw media hash, dtype, spec, and detail.
fn compute_encoder_item_hash(
    modality: &str,
    media_hash: &str,
    opt: Option<&CompactItemOptions>,
    pixel_dtype: &str,
    spec_name: &str,
) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"smg-epd-item-v2\0");
    hasher.update(&(modality.len() as u32).to_le_bytes());
    hasher.update(modality.as_bytes());
    hasher.update(&(media_hash.len() as u32).to_le_bytes());
    hasher.update(media_hash.as_bytes());
    hasher.update(&(pixel_dtype.len() as u32).to_le_bytes());
    hasher.update(pixel_dtype.as_bytes());
    hasher.update(&(spec_name.len() as u32).to_le_bytes());
    hasher.update(spec_name.as_bytes());
    let detail_tag = match opt.and_then(|o| o.detail) {
        None => 0u8,
        Some(llm_multimodal::ImageDetail::Auto) => 1u8,
        Some(llm_multimodal::ImageDetail::Low) => 2u8,
        Some(llm_multimodal::ImageDetail::High) => 3u8,
    };
    hasher.update(&[detail_tag]);
    hasher.finalize().to_hex().to_string()
}

/// Extract an `[N, 3]` `i64` grid tensor from `model_specific` under `key`.
fn extract_grid_thw(
    model_specific: &HashMap<String, ModelSpecificValue>,
    key: &str,
) -> Result<Vec<[i64; 3]>> {
    let Some(ModelSpecificValue::IntTensor { data, shape }) = model_specific.get(key) else {
        anyhow::bail!("missing or invalid {key} tensor in managed encoder batch");
    };
    anyhow::ensure!(
        shape.len() == 2 && shape[1] == 3 && data.len() == shape[0] * 3,
        "invalid {key} shape {shape:?} for {} elements",
        data.len()
    );
    Ok(data.as_chunks::<3>().0.to_vec())
}

/// Extract optional `video_second_per_grid` timing metadata as `(values, shape)`.
fn extract_second_per_grid(
    model_specific: &HashMap<String, ModelSpecificValue>,
) -> Option<(Vec<f32>, Vec<u32>)> {
    match model_specific.get("video_second_per_grid") {
        Some(ModelSpecificValue::Tensor { data, shape }) => {
            Some((data.clone(), shape.iter().map(|&d| d as u32).collect()))
        }
        Some(ModelSpecificValue::FloatVec(values)) => {
            Some((values.clone(), vec![values.len() as u32]))
        }
        _ => None,
    }
}

/// Assemble SGLang managed-encoder batches directly into compact metadata + `/dev/shm` (or inline)
/// raw pixels, avoiding protobuf `GenerateRequest` serialization and copying.
pub(super) fn assemble_sglang_compact_batches(
    intermediate: MultimodalIntermediate,
    dtype: &str,
    spec_name: &str,
    item_options: &[CompactItemOptions],
    max_artifact_bytes: usize,
    admit_artifact: impl FnOnce(usize) -> Result<()>,
) -> Result<SglangCompactOutput> {
    anyhow::ensure!(
        matches!(dtype, "float32" | "bfloat16" | "float16"),
        "SGLang media dtype must be float32, bfloat16 or float16"
    );
    let target_dtype = wire_dtype(dtype, true);
    let raw_batches = intermediate.into_batches();
    anyhow::ensure!(
        !raw_batches.is_empty(),
        "SGLang multimodal input has no batches"
    );

    let mut prepared = Vec::with_capacity(raw_batches.len());
    let mut running_offset = 0usize;
    let mut embedding_tokens = 0u64;

    for batch in raw_batches {
        let (modality, modality_enum, media_hashes): (&str, Modality, Vec<&str>) =
            match &batch.media {
                MediaBatch::Images(images) => (
                    "image",
                    Modality::Image,
                    images.iter().map(|f| f.hash.as_str()).collect(),
                ),
                MediaBatch::Videos(videos) => (
                    "video",
                    Modality::Video,
                    videos.iter().map(|v| v.hash.as_str()).collect(),
                ),
                MediaBatch::Audios(_) => anyhow::bail!("SGLang assembly requires images or videos"),
            };
        let is_video = modality_enum == Modality::Video;
        let grid_key = if is_video {
            "video_grid_thw"
        } else {
            "image_grid_thw"
        };
        let grid_thw = extract_grid_thw(&batch.preprocessed.model_specific, grid_key)?;
        let second_per_grid_ts = if is_video {
            extract_second_per_grid(&batch.preprocessed.model_specific)
        } else {
            None
        };
        let placeholder_lengths: Vec<u32> = placeholders_for_bindings(&batch.bindings, true)?
            .into_iter()
            .map(|(_, length)| length)
            .collect();
        for &length in &placeholder_lengths {
            embedding_tokens = embedding_tokens.saturating_add(u64::from(length));
        }

        let matching_opts: Vec<&CompactItemOptions> = item_options
            .iter()
            .filter(|opt| opt.modality.is_none() || opt.modality == Some(modality_enum))
            .collect();
        let dtype_str = target_dtype.to_string();
        let item_hashes: Vec<String> = media_hashes
            .iter()
            .enumerate()
            .map(|(idx, hash)| {
                compute_encoder_item_hash(
                    modality,
                    hash,
                    matching_opts.get(idx).copied(),
                    &dtype_str,
                    spec_name,
                )
            })
            .collect();

        let view = batch.preprocessed.encoder_input.view();
        view.writable_as(target_dtype)
            .map_err(|message| anyhow::Error::new(super::serialize::WireMismatch(message)))?;
        let pixel_shape: Vec<u32> = view.shape().iter().map(|&d| d as u32).collect();
        let pixel_nbytes = view
            .len()
            .checked_mul(target_dtype.element_size())
            .context("compact pixel byte length overflow")?;
        let pixel_offset = if prepared.is_empty() {
            0
        } else {
            align_up(running_offset, EPD_PIXEL_ALIGN)?
        };
        running_offset = pixel_offset
            .checked_add(pixel_nbytes)
            .context("compact pixel buffer size overflow")?;

        prepared.push((
            batch.preprocessed.encoder_input,
            SglangCompactBatch {
                modality: modality.to_string(),
                pixel_dtype: dtype_str,
                pixel_shape,
                pixel_offset,
                pixel_nbytes,
                grid_thw,
                placeholder_lengths,
                second_per_grid_ts,
                item_hashes,
            },
        ));
    }

    let total_nbytes = running_offset;
    anyhow::ensure!(
        total_nbytes <= max_artifact_bytes,
        "managed CPU artifact exceeds byte budget ({total_nbytes} > {max_artifact_bytes} bytes)"
    );

    admit_artifact(total_nbytes)?;
    if total_nbytes >= EPD_SHM_MIN_BYTES && mm_shm_dev_writable() {
        match write_epd_shm_with(total_nbytes, |buf| {
            for (input, meta) in &prepared {
                let slice = &mut buf[meta.pixel_offset..meta.pixel_offset + meta.pixel_nbytes];
                input
                    .view()
                    .write_into(target_dtype, slice)
                    .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidInput, err))?;
            }
            Ok(())
        }) {
            Ok(guard) => {
                let mut batches = Vec::with_capacity(prepared.len());
                for (input, meta) in prepared {
                    recycle_encoder_input(input);
                    batches.push(meta);
                }
                return Ok(SglangCompactOutput {
                    batches,
                    embedding_tokens,
                    shm_guard: Some(guard),
                    inline_pixels: None,
                });
            }
            Err(error) => {
                warn!(
                    ?error,
                    total_nbytes,
                    "Failed to write managed encoder pixels to /dev/shm; falling back to inline IPC"
                );
            }
        }
    }

    // Inline fallback (small payloads or non-writable /dev/shm): zero-copy move for single batch.
    if prepared.len() == 1 {
        let (input, meta) = prepared.pop().context("missing single compact batch")?;
        let wire = input
            .into_wire_bytes_as(target_dtype)
            .map_err(|message| anyhow::Error::new(super::serialize::WireMismatch(message)))?;
        let inline_pixels: bytes::Bytes = wire.into_payload();
        return Ok(SglangCompactOutput {
            batches: vec![meta],
            embedding_tokens,
            shm_guard: None,
            inline_pixels: Some(inline_pixels),
        });
    }

    let mut buffer = vec![0u8; total_nbytes];
    let mut batches = Vec::with_capacity(prepared.len());
    for (input, meta) in prepared {
        let slice = &mut buffer[meta.pixel_offset..meta.pixel_offset + meta.pixel_nbytes];
        input
            .view()
            .write_into(target_dtype, slice)
            .map_err(|message| anyhow::Error::new(super::serialize::WireMismatch(message)))?;
        recycle_encoder_input(input);
        batches.push(meta);
    }
    Ok(SglangCompactOutput {
        batches,
        embedding_tokens,
        shm_guard: None,
        inline_pixels: Some(bytes::Bytes::from(buffer)),
    })
}

/// Assemble each modality independently, retaining its tensors and prompt bindings.
pub(super) fn assemble_sglang_batches(
    intermediate: MultimodalIntermediate,
    dtype: &str,
) -> Result<SglangMultimodalData> {
    let mut batches = intermediate.into_batches().into_iter();
    let first = batches
        .next()
        .context("SGLang multimodal input has no batches")?;
    let mut data = assemble_sglang_with_dtype(first, dtype)?;
    data.extra_batches = batches
        .map(|batch| assemble_sglang_with_dtype(batch, dtype))
        .collect::<Result<Vec<_>>>()?;
    Ok(data)
}

/// Run TokenSpeed batch assembly on a blocking thread, guarding SHM output.
///
/// Both the gRPC and ZMQ TokenSpeed arms share this sequence; the
/// [`PendingTokenSpeedAssembly`] guard is what unlinks `/dev/shm` segments if
/// the request future is cancelled mid-assembly, so the dance must stay
/// identical for every caller.
async fn spawn_tokenspeed_assembly(
    intermediate: MultimodalIntermediate,
    options: Vec<TokenSpeedAssemblyOptions>,
) -> Result<TokenSpeedMultimodalData> {
    let batches = intermediate.into_batches();
    let pending = on_pool_unrecorded(move || {
        assemble_tokenspeed_batches_owned(batches, options).map(PendingTokenSpeedAssembly::new)
    })
    .await
    .context("TokenSpeed multimodal assembly task failed")??;
    pending.into_inner()
}

/// Owns SHM-backed assembly output until the awaiting task accepts it.
///
/// Assembly a pool thread already took runs to its end when the request
/// future is cancelled, and Tokio drops the completed task output instead;
/// this guard unlinks any SHM files before that output is discarded.
struct PendingTokenSpeedAssembly {
    data: Option<TokenSpeedMultimodalData>,
}

impl PendingTokenSpeedAssembly {
    fn new(data: TokenSpeedMultimodalData) -> Self {
        Self { data: Some(data) }
    }

    fn into_inner(mut self) -> Result<TokenSpeedMultimodalData> {
        self.data
            .take()
            .context("pending TokenSpeed assembly is missing data")
    }
}

impl Drop for PendingTokenSpeedAssembly {
    fn drop(&mut self) {
        if let Some(data) = &self.data {
            cleanup_tokenspeed_items_encoder_shm(&data.items, None);
        }
    }
}

/// vLLM takes every modality batch of the request: the first travels as
/// `mm_inputs`, the rest as `extra_mm_inputs`, each assembled the same way.
fn assemble_vllm_batches(
    intermediate: MultimodalIntermediate,
    workers: Option<&WorkerSelection>,
) -> Result<VllmMultimodalData> {
    assemble_vllm_batches_with(intermediate, &VllmAssembly::for_selection(workers))
}

/// The wire choices of a vLLM assembly: the Router resolves them from the
/// worker selection and its transport settings; a worker processing its own
/// media names them directly (inline, in the engine's dtype).
#[derive(Debug, Clone)]
pub(super) struct VllmAssembly {
    /// The float dtype the primary tensor is written in (`float32`,
    /// `bfloat16`, `float16`): the process's own name borrowed, or the one
    /// copy of the worker's label.
    pub encoder_dtype: Cow<'static, str>,
    /// The engine rescales and normalizes pixels on device: it takes the
    /// pixels' own `uint8` bytes and would normalize floats twice.
    pub device_normalizes: bool,
    pub shm_enabled: bool,
    pub shm_min_bytes: usize,
}

impl VllmAssembly {
    fn for_selection(workers: Option<&WorkerSelection>) -> Self {
        Self {
            encoder_dtype: mm_vllm_encoder_input_dtype(workers),
            device_normalizes: mm_vllm_device_normalizes(workers),
            shm_enabled: resolve_mm_shm_enabled(workers, false),
            shm_min_bytes: resolve_mm_shm_min_bytes(workers),
        }
    }

    /// The dtype this assembly writes an image encoder input in, known
    /// before the images are preprocessed; `None` when the engine takes the
    /// pixels' own bytes.
    pub(super) fn image_wire_dtype(&self) -> Option<EncoderDtype> {
        if self.device_normalizes {
            return None;
        }
        let dtype = wire_dtype(&self.encoder_dtype, true);
        (dtype != EncoderDtype::Uint8).then_some(dtype)
    }
}

/// [`assemble_vllm_batches`] with the wire choices given.
pub(super) fn assemble_vllm_batches_with(
    intermediate: MultimodalIntermediate,
    assembly: &VllmAssembly,
) -> Result<VllmMultimodalData> {
    let mut batches = intermediate.into_batches().into_iter();
    let first = batches
        .next()
        .context("multimodal intermediate is missing its first batch")?;
    let mut data = assemble_vllm(first, assembly)?;
    data.extra_batches = batches
        .map(|batch| assemble_vllm(batch, assembly))
        .collect::<Result<Vec<_>>>()?;
    Ok(data)
}

/// TRT-LLM takes a single preprocessed batch (one modality). The
/// per-modality capability is enforced by
/// [`ensure_backend_supports_modalities`]; this only enforces the structural
/// single-batch constraint.
pub(super) fn into_single_batch(
    intermediate: MultimodalIntermediate,
    backend: &str,
) -> Result<PrecomputedMultimodalIntermediate> {
    anyhow::ensure!(
        intermediate.batches().len() == 1,
        "{backend} multimodal path requires exactly one batch; got {} batches",
        intermediate.batches().len()
    );
    intermediate
        .into_batches()
        .pop()
        .context("multimodal intermediate is missing its sole batch")
}

/// Serialize worker pixels in the configured vision dtype, preserving integer metadata.
pub(super) fn assemble_sglang_with_dtype(
    intermediate: PrecomputedMultimodalIntermediate,
    dtype: &str,
) -> Result<SglangMultimodalData> {
    anyhow::ensure!(
        matches!(dtype, "float32" | "bfloat16" | "float16"),
        "SGLang media dtype must be float32, bfloat16 or float16"
    );
    // Normalize in float32 first, then round once, as the engine does before
    // its vision encoder. Integer grids and other metadata keep their dtype.
    let (pixel_values, pixel_values_shape, pixel_values_dtype) =
        serialize_encoder_input_owned(intermediate.preprocessed.encoder_input, dtype)?;
    let model_specific_tensors = serialize_model_specific(intermediate.preprocessed.model_specific);
    let modality = match &intermediate.media {
        MediaBatch::Images(_) => "image",
        MediaBatch::Videos(_) => "video",
        MediaBatch::Audios(_) => anyhow::bail!("SGLang assembly requires images or videos"),
    };
    // A tensor request is already preprocessed; raw media are only sent on
    // the separate reference path, never duplicated alongside its pixels.
    let mm_placeholders = placeholders_for_bindings(&intermediate.bindings, true)?;

    Ok(SglangMultimodalData {
        extra_batches: Vec::new(),
        modality: modality.to_string(),
        image_data: Vec::new(),
        pixel_values,
        pixel_values_shape,
        pixel_values_dtype,
        model_specific_tensors,
        im_token_id: intermediate.placeholder_token_id,
        mm_placeholders,
    })
}

/// The dtype the primary tensor is written in: the engine's own float dtype,
/// or the pixels' own bytes for an engine that normalizes on device.
/// Normalized floats have no bytes to give such an engine, which would
/// normalize them again: the request is refused
/// ([`FloatsForDeviceNormalization`]) rather than answered wrong.
fn vllm_pixel_dtype<'a>(
    preprocessed: &PreprocessedEncoderInputs,
    assembly: &'a VllmAssembly,
) -> Result<&'a str> {
    if !assembly.device_normalizes {
        return Ok(&assembly.encoder_dtype);
    }
    if preprocessed.encoder_input.pixel_norm().is_some() {
        return Ok("uint8");
    }
    Err(anyhow::Error::new(FloatsForDeviceNormalization))
}

/// Normalized floats met a worker that normalizes pixels on device
/// (`mm_device_do_normalize`): it takes the pixels' own bytes and would
/// normalize these a second time, so the request is refused instead of
/// answered wrong. A processor that produces floats meets it on every
/// request to such a worker (a pairing the in-process pipeline refuses at
/// startup); a processor that produces bytes meets it on the one batch it
/// can only pad after normalizing (a Pixtral-tower batch of images of
/// different sizes), which both pipelines answer as the request's own error
/// (`assembly_error_response` on the router side, `WorkerMediaError::Invalid`
/// on the worker side). The remedy is in the message: a worker that does not
/// normalize on device, or images the processor gives as bytes.
#[derive(Debug)]
pub(crate) struct FloatsForDeviceNormalization;

impl std::fmt::Display for FloatsForDeviceNormalization {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "the selected worker normalizes pixels on device (mm_device_do_normalize) and takes \
             raw pixel bytes, but these images were prepared as normalized floats, which it \
             would normalize again; serve the model on a worker that does not normalize on \
             device (--mm-device-do-normalize=false), or send images the processor gives as \
             bytes (one image, or images of one size, per request)",
        )
    }
}

impl std::error::Error for FloatsForDeviceNormalization {}

fn assemble_vllm(
    intermediate: PrecomputedMultimodalIntermediate,
    assembly: &VllmAssembly,
) -> Result<VllmMultimodalData> {
    // Audio follows vLLM's floating-point model dtype, independently of
    // the worker's image-only device-normalization setting.
    let dtype = if intermediate.media.modality() == Modality::Audio {
        assembly.encoder_dtype.as_ref()
    } else {
        vllm_pixel_dtype(&intermediate.preprocessed, assembly)?
    };
    let (pixel_values, pixel_values_shape, pixel_values_dtype) =
        serialize_encoder_input_owned(intermediate.preprocessed.encoder_input, dtype)?;
    let model_specific_tensors = serialize_model_specific(intermediate.preprocessed.model_specific);
    let (modality, mm_hashes) = match &intermediate.media {
        MediaBatch::Images(images) => (
            common::Modality::Image,
            images.iter().map(|frame| frame.hash.clone()).collect(),
        ),
        MediaBatch::Videos(videos) => (
            common::Modality::Video,
            videos.iter().map(|video| video.hash.clone()).collect(),
        ),
        MediaBatch::Audios(audios) => (
            common::Modality::Audio,
            audios.iter().map(|audio| audio.hash.clone()).collect(),
        ),
    };
    let mm_placeholders = placeholders_for_bindings(&intermediate.bindings, false)?;
    // The primary tensor travels in the proto's `pixel_values` field but is
    // named by the model's forward kwarg in the layout keys and on the wire.
    let primary_key = intermediate
        .encoder_input_key
        .clone()
        .unwrap_or_else(|| "pixel_values".to_string());
    let (batched_keys, flat_keys) =
        vllm_field_layout_keys(&intermediate.field_layouts, &primary_key);

    Ok(VllmMultimodalData {
        pixel_values,
        pixel_values_shape,
        pixel_values_dtype,
        model_specific_tensors,
        im_token_id: intermediate.placeholder_token_id,
        mm_placeholders,
        mm_hashes,
        batched_keys,
        flat_keys,
        keep_on_cpu_keys: intermediate.keep_on_cpu_keys,
        encoder_input_key: intermediate.encoder_input_key,
        modality,
        shm_enabled: assembly.shm_enabled,
        shm_min_bytes: assembly.shm_min_bytes,
        // vLLM workers cannot pull RDMA payloads yet.
        rdma_enabled: false,
        extra_batches: Vec::new(),
    })
}

/// Translate the neutral layout contract to vLLM's HF field names, naming the
/// primary tensor `primary_key` (`pixel_values` unless the spec renames it).
fn vllm_field_layout_keys(
    layouts: &EncoderFieldLayouts,
    primary_key: &str,
) -> (Vec<String>, HashMap<String, String>) {
    let mut batched_keys = PreprocessedEncoderInputs::batched_keys(&layouts.model_specific);
    let mut flat_keys = PreprocessedEncoderInputs::flat_keys(&layouts.model_specific);
    match &layouts.encoder_input {
        FieldLayout::Batched => batched_keys.push(primary_key.to_string()),
        FieldLayout::Flat { sizes_key } => {
            flat_keys.insert(primary_key.to_string(), sizes_key.clone());
        }
    }
    (batched_keys, flat_keys)
}

fn assemble_trtllm(
    intermediate: PrecomputedMultimodalIntermediate,
) -> Result<TrtllmMultimodalData> {
    let MediaBatch::Images(images) = &intermediate.media else {
        anyhow::bail!("TRT-LLM assembly requires an image batch");
    };
    // The request shares each frame's file; nothing is copied per image.
    let image_data = images.iter().map(|f| f.raw_bytes.clone()).collect();
    Ok(TrtllmMultimodalData { image_data })
}

#[cfg(test)]
fn assemble_tokenspeed(
    intermediate: &PrecomputedMultimodalIntermediate,
    workers: Option<&WorkerSelection>,
    skip_pixel_values: bool,
) -> Result<TokenSpeedMultimodalData> {
    validate_precomputed_batch(intermediate)?;
    let options =
        tokenspeed_assembly_options(intermediate.media.modality(), workers, skip_pixel_values);
    assemble_tokenspeed_with_options(intermediate, options, Vec::new())
}

/// Assemble the items an EPD request's encode workers run the tower on, with
/// their pixels; `inline` assembles without /dev/shm, for an encode server on
/// the ZMQ lane, which carries the tensors inline.
pub(crate) fn assemble_tokenspeed_for_encode(
    intermediate: &MultimodalIntermediate,
    workers: Option<&WorkerSelection>,
    inline: bool,
) -> Result<TokenSpeedMultimodalData> {
    validate_intermediate(intermediate)?;
    let options = intermediate
        .batches()
        .iter()
        .map(|batch| {
            let options = tokenspeed_assembly_options(batch.media.modality(), workers, false);
            TokenSpeedAssemblyOptions {
                shm_enabled: options.shm_enabled && !inline,
                ..options
            }
        })
        .collect();
    assemble_tokenspeed_batches(intermediate.batches(), options)
}

struct TokenSpeedAssemblyOptions {
    shm_enabled: bool,
    shm_min_bytes: usize,
    encoder_input_dtype: Cow<'static, str>,
    skip_pixel_values: bool,
}

fn tokenspeed_assembly_options(
    modality: Modality,
    workers: Option<&WorkerSelection>,
    skip_pixel_values: bool,
) -> TokenSpeedAssemblyOptions {
    TokenSpeedAssemblyOptions {
        shm_enabled: resolve_mm_shm_enabled(workers, skip_pixel_values),
        shm_min_bytes: resolve_mm_shm_min_bytes(workers),
        encoder_input_dtype: mm_encoder_input_dtype(modality, workers),
        skip_pixel_values,
    }
}

/// `owned_items` holds, by item index, what the caller handed over (see
/// [`take_item_inputs`]); an item found there moves those bytes into its
/// payload instead of writing a copy of its view.
fn assemble_tokenspeed_with_options(
    intermediate: &PrecomputedMultimodalIntermediate,
    options: TokenSpeedAssemblyOptions,
    mut owned_items: Vec<Option<EncoderInput>>,
) -> Result<TokenSpeedMultimodalData> {
    let log_timing = log_mm_timing_enabled();
    let total_started = Instant::now();
    let TokenSpeedAssemblyOptions {
        shm_enabled,
        shm_min_bytes,
        encoder_input_dtype,
        skip_pixel_values,
    } = options;
    let modality = match intermediate.media.modality() {
        Modality::Image => TokenSpeedModality::Image,
        Modality::Video => TokenSpeedModality::Video,
        Modality::Audio => TokenSpeedModality::Audio,
        Modality::ImageEmbeds => TokenSpeedModality::Image,
    };

    let item_count = intermediate.media.len();
    // Build items imperatively so that if any step fails partway we can unlink
    // the /dev/shm segments already created for prior items' encoder inputs
    // (and this item's, once created). A plain `?` or `collect` would drop those
    // `TokenSpeedTensor::Shm` handles without ever reaching the send-path
    // cleanup, leaking files until the next sweep.
    let mut ordered_bindings = intermediate.bindings.iter().collect::<Vec<_>>();
    ordered_bindings.sort_by_key(|binding| binding.prompt_ordinal);
    // Checked before the item loop, while a plain `?` still costs nothing: no
    // /dev/shm segment has been created yet.
    for binding in &ordered_bindings {
        ensure_structural_fallback_covers_features(intermediate, binding)?;
    }
    let mut items: Vec<TokenSpeedMultimodalItem> = Vec::with_capacity(item_count);
    // The size list of a flat layout is read once for the whole batch.
    let mut flat_spans = FlatItemSpans::default();
    for binding in ordered_bindings {
        let item_index = binding.item_index;
        let mm_placeholders = placeholders_for_binding(binding, true)
            .inspect_err(|_| cleanup_tokenspeed_items_encoder_shm(&items, None))?;
        let content_hash = content_hash_for_item(intermediate, item_index)
            .inspect_err(|_| cleanup_tokenspeed_items_encoder_shm(&items, None))?;
        let encoder_input_started = Instant::now();
        // EPD prefill: the embedding arrives over Mooncake and this item's
        // encoder_input is stripped downstream (clear_mm_pixel_values), so skip
        // the per-item slice + serialize entirely when skip_pixel_values is set.
        let encoder_input = if skip_pixel_values {
            TokenSpeedTensor::inline(Vec::new(), Vec::new(), encoder_input_dtype.to_string())
        } else if let Some(input) = owned_items.get_mut(item_index).and_then(Option::take) {
            serialize_tokenspeed_encoder_input_owned(
                input,
                &encoder_input_dtype,
                shm_enabled,
                shm_min_bytes,
            )
            .inspect_err(|_| cleanup_tokenspeed_items_encoder_shm(&items, None))?
        } else {
            let item_encoder_input = encoder_input_for_item(
                &intermediate.preprocessed,
                &intermediate.field_layouts.encoder_input,
                item_index,
                &mut flat_spans,
            )
            .inspect_err(|_| cleanup_tokenspeed_items_encoder_shm(&items, None))?;
            serialize_tokenspeed_encoder_input(
                &item_encoder_input,
                &encoder_input_dtype,
                shm_enabled,
                shm_min_bytes,
            )
            .inspect_err(|_| cleanup_tokenspeed_items_encoder_shm(&items, None))?
        };
        let encoder_input_serialize_ms = encoder_input_started.elapsed().as_secs_f64() * 1000.0;
        let model_specific_started = Instant::now();
        // On an error here `encoder_input` (possibly SHM) was created for this item
        // but the item isn't built; clean it plus all prior items.
        let model_specific_tensors = serialize_model_specific_for_item(
            &intermediate.preprocessed.model_specific,
            &intermediate.field_layouts.model_specific,
            item_index,
            &mut flat_spans,
        )
        .inspect_err(|_| cleanup_tokenspeed_items_encoder_shm(&items, Some(&encoder_input)))?;
        let model_specific_serialize_ms = model_specific_started.elapsed().as_secs_f64() * 1000.0;
        if log_timing {
            info!(
                modality = ?modality,
                item_index,
                encoder_input_dtype = %encoder_input.dtype,
                encoder_input_bytes = encoder_input.nbytes(),
                encoder_input_shape = ?encoder_input.shape,
                model_specific_tensor_count = model_specific_tensors.len(),
                encoder_input_serialize_ms,
                model_specific_serialize_ms,
                "smg_mm_timing assemble_tokenspeed_item"
            );
        }

        items.push(TokenSpeedMultimodalItem {
            modality,
            encoder_input,
            model_specific_tensors,
            placeholder_token_id: intermediate.placeholder_token_id,
            mm_placeholders,
            content_hash,
        });
    }

    if log_timing {
        info!(
            modality = ?modality,
            item_count = items.len(),
            total_ms = total_started.elapsed().as_secs_f64() * 1000.0,
            "smg_mm_timing assemble_tokenspeed"
        );
    }

    Ok(TokenSpeedMultimodalData {
        items,
        shm_enabled,
        shm_min_bytes,
    })
}

/// Batches the caller keeps: every item's encoder input is written from its
/// view.
fn assemble_tokenspeed_batches(
    batches: &[PrecomputedMultimodalIntermediate],
    options: Vec<TokenSpeedAssemblyOptions>,
) -> Result<TokenSpeedMultimodalData> {
    let none = batches.iter().map(|_| Vec::new()).collect();
    assemble_tokenspeed_batches_with(batches, options, none)
}

/// Batches the caller hands over: a batch whose one item is the whole encoder
/// input moves that input into the item's payload, and a batch of several
/// items that [`take_item_inputs`] shares lends each item its rows, instead of
/// writing a copy.
fn assemble_tokenspeed_batches_owned(
    mut batches: Vec<PrecomputedMultimodalIntermediate>,
    options: Vec<TokenSpeedAssemblyOptions>,
) -> Result<TokenSpeedMultimodalData> {
    let owned = batches
        .iter_mut()
        .zip(&options)
        .map(|(batch, options)| take_item_inputs(batch, options))
        .collect();
    let data = assemble_tokenspeed_batches_with(&batches, options, owned);
    // Items written from views, or left out, leave their batch's buffer behind.
    for batch in batches {
        recycle_encoder_input(batch.preprocessed.encoder_input);
    }
    data
}

/// What each item of a batch takes instead of a written copy, by item
/// index. A batch of one item hands its whole input over. A batch of
/// several items is shared when it is wire bytes in the dtype the worker
/// reads and shared memory is off; one that is shared already (cached
/// images), only when its allocation is exactly the size of its items.
/// Each item then takes its own rows of the one allocation, which returns
/// to the buffer pool with the last payload. Empty for every other batch,
/// whose items are written from views, and for one whose pixels are left
/// out.
fn take_item_inputs(
    batch: &mut PrecomputedMultimodalIntermediate,
    options: &TokenSpeedAssemblyOptions,
) -> Vec<Option<EncoderInput>> {
    if options.skip_pixel_values {
        return Vec::new();
    }
    if let Some(whole) = take_whole_encoder_input(batch) {
        return vec![Some(whole)];
    }
    // A range keeps its whole batch alive: with shared memory on, an item
    // may leave for a segment while an inline sibling holds all of it.
    if options.shm_enabled {
        return Vec::new();
    }
    let wire = wire_dtype(&options.encoder_input_dtype, false);
    // A range keeps its whole allocation alive: an input that is shared
    // already lends its rows only when the capacity of that allocation is
    // exactly their byte length.
    let limit = match &batch.preprocessed.encoder_input {
        EncoderInput::Wire { dtype, .. } if *dtype == wire => usize::MAX,
        EncoderInput::SharedWire { bytes, dtype, .. } if *dtype == wire => bytes.len(),
        // Any other form or dtype is written out item by item anyway.
        _ => return Vec::new(),
    };
    let lengths = match &batch.field_layouts.encoder_input {
        FieldLayout::Batched => vec![1; batch.media.len()],
        FieldLayout::Flat { sizes_key } => {
            match tensor_sizes_from_model_specific(&batch.preprocessed.model_specific, sizes_key) {
                Ok(sizes) => sizes,
                Err(_) => return Vec::new(),
            }
        }
    };
    if !batch.preprocessed.encoder_input.share_wire(limit) {
        return Vec::new();
    }
    batch
        .preprocessed
        .encoder_input
        .split_axis0(&lengths)
        .map(|parts| parts.into_iter().map(Some).collect())
        .unwrap_or_default()
}

/// The encoder input of a batch whose single item spans all of it, taken out
/// of the batch; an empty tensor stays in its place, which no per-item step
/// reads. `None` for every other batch, whose items are written from views.
fn take_whole_encoder_input(batch: &mut PrecomputedMultimodalIntermediate) -> Option<EncoderInput> {
    let [binding] = batch.bindings.as_slice() else {
        return None;
    };
    let item_index = binding.item_index;
    if batch.media.len() != 1 {
        return None;
    }
    let whole = batch.preprocessed.encoder_input.view();
    let item = encoder_input_for_item(
        &batch.preprocessed,
        &batch.field_layouts.encoder_input,
        item_index,
        &mut FlatItemSpans::default(),
    )
    .ok()?;
    if whole.is_empty() || item.len() != whole.len() {
        return None;
    }
    Some(std::mem::replace(
        &mut batch.preprocessed.encoder_input,
        EncoderInput::F32(ndarray::ArrayD::zeros(ndarray::IxDyn(&[0]))),
    ))
}

fn assemble_tokenspeed_batches_with(
    batches: &[PrecomputedMultimodalIntermediate],
    options: Vec<TokenSpeedAssemblyOptions>,
    owned_inputs: Vec<Vec<Option<EncoderInput>>>,
) -> Result<TokenSpeedMultimodalData> {
    anyhow::ensure!(
        batches.len() == options.len() && batches.len() == owned_inputs.len(),
        "multimodal batch/assembly option count mismatch"
    );

    let shm_enabled = options
        .first()
        .map(|opts| opts.shm_enabled)
        .unwrap_or(false);
    let shm_min_bytes = options.first().map(|opts| opts.shm_min_bytes).unwrap_or(0);
    let mut ordered_items: Vec<(usize, TokenSpeedMultimodalItem)> = Vec::new();

    for ((batch, options), owned_input) in batches.iter().zip(options).zip(owned_inputs) {
        match assemble_tokenspeed_with_options(batch, options, owned_input) {
            Ok(data) => {
                let mut ordinals = batch
                    .bindings
                    .iter()
                    .map(|binding| binding.prompt_ordinal)
                    .collect::<Vec<_>>();
                ordinals.sort_unstable();
                if ordinals.len() != data.items.len() {
                    cleanup_tokenspeed_items_encoder_shm(&data.items, None);
                    cleanup_ordered_tokenspeed_items(&ordered_items);
                    return Err(anyhow::anyhow!(
                        "TokenSpeed binding/item count mismatch for {}",
                        batch.media.modality()
                    ));
                }
                ordered_items.extend(ordinals.into_iter().zip(data.items));
            }
            Err(error) => {
                cleanup_ordered_tokenspeed_items(&ordered_items);
                return Err(error);
            }
        }
    }
    let items = into_prompt_order(ordered_items);

    Ok(TokenSpeedMultimodalData {
        items,
        shm_enabled,
        shm_min_bytes,
    })
}

fn cleanup_ordered_tokenspeed_items(items: &[(usize, TokenSpeedMultimodalItem)]) {
    for (_, item) in items {
        cleanup_tokenspeed_items_encoder_shm(std::slice::from_ref(item), None);
    }
}

fn into_prompt_order<T>(mut entries: Vec<(usize, T)>) -> Vec<T> {
    entries.sort_unstable_by_key(|(prompt_ordinal, _)| *prompt_ordinal);
    entries.into_iter().map(|(_, value)| value).collect()
}

fn validate_intermediate(intermediate: &MultimodalIntermediate) -> Result<()> {
    anyhow::ensure!(
        !intermediate.batches().is_empty(),
        "multimodal intermediate requires at least one batch"
    );
    let total_bindings = intermediate
        .batches()
        .iter()
        .map(|batch| batch.bindings.len())
        .sum::<usize>();
    let mut prompt_ordinals = HashSet::with_capacity(total_bindings);
    for batch in intermediate.batches() {
        validate_precomputed_batch(batch)?;
        for binding in &batch.bindings {
            anyhow::ensure!(
                binding.prompt_ordinal < total_bindings,
                "multimodal prompt ordinal {} is outside 0..{total_bindings}",
                binding.prompt_ordinal
            );
            anyhow::ensure!(
                prompt_ordinals.insert(binding.prompt_ordinal),
                "duplicate multimodal prompt ordinal {}",
                binding.prompt_ordinal
            );
        }
    }
    Ok(())
}

fn validate_precomputed_batch(intermediate: &PrecomputedMultimodalIntermediate) -> Result<()> {
    let modality = intermediate.media.modality();
    let media_count = intermediate.media.len();
    let token_count = intermediate.preprocessed.feature_token_counts.len();
    let binding_count = intermediate.bindings.len();
    anyhow::ensure!(
        media_count > 0,
        "precomputed {modality} batch requires at least one media item"
    );
    anyhow::ensure!(
        token_count == media_count,
        "precomputed multimodal token count mismatch: modality={modality}, token_count={token_count}, media_count={media_count}"
    );
    anyhow::ensure!(
        binding_count == media_count,
        "precomputed multimodal binding count mismatch: modality={modality}, binding_count={binding_count}, media_count={media_count}"
    );

    let encoder_rows = intermediate
        .preprocessed
        .encoder_input
        .shape()
        .first()
        .copied()
        .unwrap_or_default();
    match &intermediate.field_layouts.encoder_input {
        FieldLayout::Batched => anyhow::ensure!(
            encoder_rows == media_count,
            "precomputed {modality} batch carries {encoder_rows} encoder rows for {media_count} media items"
        ),
        FieldLayout::Flat { sizes_key } => {
            let sizes = tensor_sizes_from_model_specific(
                &intermediate.preprocessed.model_specific,
                sizes_key,
            )?;
            anyhow::ensure!(
                sizes.len() == media_count,
                "precomputed {modality} batch declares {} item sizes for {media_count} media items",
                sizes.len()
            );
            let covered = sizes
                .iter()
                .try_fold(0usize, |acc, &size| acc.checked_add(size))
                .context("flat encoder size total overflow")?;
            anyhow::ensure!(
                covered == encoder_rows,
                "precomputed {modality} item sizes cover {covered} of {encoder_rows} encoder rows"
            );
        }
    }

    let mut item_indices = HashSet::with_capacity(binding_count);
    for binding in &intermediate.bindings {
        anyhow::ensure!(
            binding.item_index < media_count,
            "precomputed {modality} binding item index {} is outside 0..{media_count}",
            binding.item_index
        );
        anyhow::ensure!(
            item_indices.insert(binding.item_index),
            "duplicate precomputed {modality} binding for item {}",
            binding.item_index
        );
        anyhow::ensure!(
            binding.structural.length > 0,
            "precomputed {modality} binding for item {} has an empty structural range",
            binding.item_index
        );
        let structural_end = binding
            .structural
            .offset
            .checked_add(binding.structural.length)
            .context("structural prompt range overflow")?;
        let mut reserved = 0usize;
        for patch in &binding.patches {
            let patch_end = patch
                .offset
                .checked_add(patch.length)
                .context("patch prompt range overflow")?;
            anyhow::ensure!(
                patch.length > 0
                    && patch.offset >= binding.structural.offset
                    && patch_end <= structural_end,
                "precomputed {modality} patch range ({}, {}) lies outside structural range ({}, {})",
                patch.offset,
                patch.length,
                binding.structural.offset,
                binding.structural.length
            );
            reserved = reserved
                .checked_add(patch.length)
                .context("patch prompt length overflow")?;
        }
        if !binding.patches.is_empty() {
            let features = *intermediate
                .preprocessed
                .feature_token_counts
                .get(binding.item_index)
                .with_context(|| {
                    format!(
                        "missing {modality} feature count for item {}",
                        binding.item_index
                    )
                })?;
            anyhow::ensure!(
                features_fit_reservation(reserved, features),
                "precomputed {modality} item {} reserves {reserved} prompt positions for {features} encoder features",
                binding.item_index
            );
        }
    }
    Ok(())
}

pub(crate) fn encode_routing_hashes(intermediate: &MultimodalIntermediate) -> Result<Vec<Vec<u8>>> {
    validate_intermediate(intermediate)?;
    let mut hashes = Vec::new();
    for batch in intermediate.batches() {
        for binding in &batch.bindings {
            hashes.push((
                binding.prompt_ordinal,
                content_hash_for_item(batch, binding.item_index)?,
            ));
        }
    }
    Ok(into_prompt_order(hashes))
}

fn encoder_input_for_item<'a, 'k>(
    preprocessed: &'a PreprocessedEncoderInputs,
    layout: &'k FieldLayout,
    item_index: usize,
    flat_spans: &mut FlatItemSpans<'k>,
) -> Result<EncoderInputView<'a>> {
    let input = preprocessed.encoder_input.view();
    match layout {
        FieldLayout::Batched => input.slice_axis0(item_index, 1),
        FieldLayout::Flat { sizes_key } => {
            let (start, len) =
                flat_spans.span(&preprocessed.model_specific, sizes_key, item_index)?;
            input.slice_axis0(start, len)
        }
    }
}

fn serialize_model_specific_for_item<'k>(
    model_specific: &HashMap<String, ModelSpecificValue>,
    field_layouts: &'k HashMap<String, FieldLayout>,
    item_index: usize,
    flat_spans: &mut FlatItemSpans<'k>,
) -> Result<HashMap<String, TensorBytes>> {
    let mut serialized = HashMap::with_capacity(model_specific.len());
    for (key, value) in model_specific {
        // A value with no layout is shared by every item: it is encoded in place.
        let item_value = match field_layouts.get(key) {
            Some(FieldLayout::Batched) => Cow::Owned(
                value
                    .slice_first_dim(item_index, 1)
                    .with_context(|| format!("failed to slice model_specific tensor {key}"))?,
            ),
            Some(FieldLayout::Flat { sizes_key }) => {
                let (start, len) = flat_spans.span(model_specific, sizes_key, item_index)?;
                let sliced = value
                    .slice_first_dim(start, len)
                    .with_context(|| format!("failed to slice flat model_specific tensor {key}"))?;
                Cow::Owned(sliced)
            }
            None => Cow::Borrowed(value),
        };
        if let Some(tensor) = model_specific_to_tensor_bytes(&item_value) {
            serialized.insert(key.clone(), tensor);
        } else {
            warn!(tensor_key = %key, "Dropping unsupported model_specific value during multimodal serialization");
        }
    }
    Ok(serialized)
}

fn placeholders_for_bindings(
    bindings: &[PromptBinding],
    prefer_patches: bool,
) -> Result<Vec<(u32, u32)>> {
    let mut ordered = bindings.iter().collect::<Vec<_>>();
    ordered.sort_by_key(|binding| binding.prompt_ordinal);
    ordered
        .into_iter()
        .flat_map(|binding| {
            let ranges = if prefer_patches && !binding.patches.is_empty() {
                binding.patches.as_slice()
            } else {
                std::slice::from_ref(&binding.structural)
            };
            ranges.iter()
        })
        .map(placeholder_range_to_u32)
        .collect()
}

/// Check the ranges an item falls back to when it declares no patches.
///
/// An item without patches is sent as its whole structural range, so that
/// range has to hold exactly as many prompt positions as the item has encoder
/// features. Items that do declare patches are already covered by
/// [`validate_precomputed_batch`], and the vLLM path is exempt: it sends the
/// structural range on purpose and lets the backend pick the feature positions
/// out of it.
fn ensure_structural_fallback_covers_features(
    intermediate: &PrecomputedMultimodalIntermediate,
    binding: &PromptBinding,
) -> Result<()> {
    if !binding.patches.is_empty() {
        return Ok(());
    }
    let modality = intermediate.media.modality();
    let features = *intermediate
        .preprocessed
        .feature_token_counts
        .get(binding.item_index)
        .with_context(|| {
            format!(
                "missing {modality} feature count for item {}",
                binding.item_index
            )
        })?;
    anyhow::ensure!(
        features_fit_reservation(binding.structural.length, features),
        "precomputed {modality} item {} covers {} prompt positions for {features} encoder features",
        binding.item_index,
        binding.structural.length
    );
    Ok(())
}

/// Whether `features` encoder outputs can land in `reserved` prompt positions.
///
/// Usually one feature takes one position. Some models pack a fixed number of
/// encoder outputs into each embedding before placing it, so they reserve fewer
/// positions than they carry features, by a whole factor. Anything that is not
/// a whole factor is a genuine mismatch, which the engine answers by ending the
/// process rather than the request.
fn features_fit_reservation(reserved: usize, features: usize) -> bool {
    reserved > 0 && features >= reserved && features.is_multiple_of(reserved)
}

fn placeholders_for_binding(
    binding: &PromptBinding,
    prefer_patches: bool,
) -> Result<Vec<(u32, u32)>> {
    let ranges = if prefer_patches && !binding.patches.is_empty() {
        binding.patches.as_slice()
    } else {
        std::slice::from_ref(&binding.structural)
    };
    ranges.iter().map(placeholder_range_to_u32).collect()
}

fn placeholder_range_to_u32(range: &PlaceholderRange) -> Result<(u32, u32)> {
    Ok((
        u32::try_from(range.offset).context("multimodal placeholder offset exceeds u32")?,
        u32::try_from(range.length).context("multimodal placeholder length exceeds u32")?,
    ))
}

fn content_hash_for_item(
    intermediate: &PrecomputedMultimodalIntermediate,
    item_index: usize,
) -> Result<Vec<u8>> {
    let hash = match &intermediate.media {
        MediaBatch::Images(items) => items.get(item_index).map(|item| item.hash.as_str()),
        MediaBatch::Videos(items) => items.get(item_index).map(|item| item.hash.as_str()),
        MediaBatch::Audios(items) => items.get(item_index).map(|item| item.hash.as_str()),
    }
    .ok_or_else(|| {
        anyhow::anyhow!(
            "missing {} media item {item_index} for content hash",
            intermediate.media.modality()
        )
    })?;
    Ok(hash_hex_strings(std::iter::once(hash)))
}

fn tensor_sizes_from_model_specific(
    model_specific: &HashMap<String, ModelSpecificValue>,
    key: &str,
) -> Result<Vec<usize>> {
    let value = model_specific
        .get(key)
        .ok_or_else(|| anyhow::anyhow!("missing flat sizes tensor {key}"))?;
    value
        .as_flat_sizes()
        .with_context(|| format!("invalid flat sizes tensor {key}"))
}

/// The item spans of the flat layouts of one batch.
///
/// A flat layout packs the rows of every item along the first axis, and the
/// value under its sizes key lists how many rows each item holds. Each list is
/// read when the first item asks for it and kept for the rest of the batch, so
/// what one item pays to find its span does not grow with the item count. One
/// of these serves one batch: every call names the same map.
#[derive(Default)]
struct FlatItemSpans<'k> {
    /// The first two sizes keys the batch asked for, each with the row totals
    /// of its list. No registered layout names more than two, so a batch
    /// allocates nothing beside its lists.
    kept: [Option<(&'k str, FlatRowTotals)>; 2],
    /// Every further sizes key the batch asked for, with the row totals of
    /// its list.
    more: Vec<(&'k str, FlatRowTotals)>,
}

impl<'k> FlatItemSpans<'k> {
    /// The first row and the row count of item `item_index` under `sizes_key`.
    /// A list that cannot be read is not kept: the next ask reads it again.
    fn span(
        &mut self,
        model_specific: &HashMap<String, ModelSpecificValue>,
        sizes_key: &'k str,
        item_index: usize,
    ) -> Result<(usize, usize)> {
        let kept = self
            .kept
            .iter()
            .flatten()
            .chain(&self.more)
            .find(|(key, _)| *key == sizes_key);
        if let Some((_, totals)) = kept {
            return totals.span(item_index);
        }
        let totals =
            FlatRowTotals::new(tensor_sizes_from_model_specific(model_specific, sizes_key)?);
        let span = totals.span(item_index);
        match self.kept.iter_mut().find(|slot| slot.is_none()) {
            Some(slot) => *slot = Some((sizes_key, totals)),
            None => self.more.push((sizes_key, totals)),
        }
        span
    }
}

/// A flat size list turned into running totals in place: entry `i` holds the
/// rows of items `0..=i` for every `i < summed`. From `summed` on the entries
/// keep the sizes as read, because the total up to there overflows `usize`.
struct FlatRowTotals {
    totals: Vec<usize>,
    summed: usize,
}

impl FlatRowTotals {
    fn new(mut sizes: Vec<usize>) -> Self {
        let mut total = 0usize;
        let mut summed = 0;
        for size in &mut sizes {
            let Some(next) = total.checked_add(*size) else {
                break;
            };
            total = next;
            *size = total;
            summed += 1;
        }
        Self {
            totals: sizes,
            summed,
        }
    }

    /// The first row and the row count of item `item_index`. An item is
    /// refused only where the rows ahead of it overflow, so the item at
    /// `summed` still gets its span.
    fn span(&self, item_index: usize) -> Result<(usize, usize)> {
        let entry = *self
            .totals
            .get(item_index)
            .ok_or_else(|| anyhow::anyhow!("missing flat size for item {item_index}"))?;
        let Some(previous) = item_index.checked_sub(1) else {
            return Ok((0, entry));
        };
        let start = match self.totals.get(previous) {
            Some(&total) if previous < self.summed => total,
            _ => anyhow::bail!("flat size offset overflow"),
        };
        let len = if item_index < self.summed {
            entry - start
        } else {
            entry
        };
        Ok((start, len))
    }
}

fn hash_hex_strings<'a>(hashes: impl Iterator<Item = &'a str>) -> Vec<u8> {
    let mut hasher = blake3::Hasher::new();
    for hash in hashes {
        hasher.update(hash.as_bytes());
    }
    hasher.finalize().as_bytes().to_vec()
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/multimodal/assemble/tests.rs"]
pub(crate) mod tests;
