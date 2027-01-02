use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    sync::Arc,
    time::Instant,
};

use anyhow::{Context, Result};
use llm_multimodal::{
    EncoderDtype, EncoderFieldLayouts, EncoderInput, EncoderInputView, FieldLayout, Modality,
    ModelSpecificValue, PlaceholderRange, PreprocessedEncoderInputs,
};
use smg_grpc_client::common_proto as common;
use smg_worker::identity::basic::{RuntimeType, Worker};
use tracing::{info, warn};

use super::{
    capability::{backend_supports_modalities, ensure_backend_supports_modalities},
    log_mm_timing_enabled,
    process::on_pool_unrecorded,
    serialize::{
        model_specific_rows_to_tensor_bytes, recycle_encoder_input, serialize_encoder_input_owned,
        serialize_model_specific, serialize_tokenspeed_encoder_input,
        serialize_tokenspeed_encoder_input_owned, wire_dtype,
    },
    transport::{
        device_normalizes, mm_encoder_input_dtype, mm_sglang_encoder_input_dtype,
        mm_vllm_device_normalizes, mm_vllm_encoder_input_dtype, resolve_mm_shm_enabled,
        resolve_mm_shm_min_bytes, with_vllm_encoder_dtype,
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

pub(crate) async fn assemble_multimodal_data(
    intermediate: MultimodalIntermediate,
    client: &BackendClient,
    workers: Option<&WorkerSelection>,
) -> Result<MultimodalData> {
    assemble_multimodal_data_impl(intermediate, client, workers, false).await
}

pub(crate) async fn assemble_multimodal_data_after_encode(
    intermediate: MultimodalIntermediate,
    client: &BackendClient,
    workers: Option<&WorkerSelection>,
) -> Result<MultimodalData> {
    assemble_multimodal_data_impl(intermediate, client, workers, true).await
}

async fn assemble_multimodal_data_impl(
    intermediate: MultimodalIntermediate,
    client: &BackendClient,
    workers: Option<&WorkerSelection>,
    omit_prefill_pixels: bool,
) -> Result<MultimodalData> {
    validate_intermediate(&intermediate)?;
    ensure_backend_supports_modalities(client.runtime_type(), &intermediate)?;
    match client {
        BackendClient::Grpc(GrpcClient::Sglang(_)) => assemble_sglang_data(intermediate, workers),
        BackendClient::Grpc(GrpcClient::Vllm(_)) => Ok(MultimodalData::Vllm(
            assemble_vllm_batches(intermediate, workers)?,
        )),
        BackendClient::Grpc(GrpcClient::Trtllm(_)) => {
            let batch = into_single_batch(intermediate, "TRT-LLM")?;
            let needs_reencode = matches!(
                &batch.media,
                MediaBatch::Images(images) if images.iter().any(|frame| frame.is_resized())
            );
            let data = if needs_reencode {
                on_pool_unrecorded(move || assemble_trtllm(batch))
                    .await
                    .context("TRT-LLM multimodal assembly task failed")??
            } else {
                assemble_trtllm(batch)?
            };
            Ok(MultimodalData::Trtllm(data))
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
            // `connect()` resolves `Unspecified` to vLLM before the handshake.
            RuntimeType::Vllm => {
                let mut data = assemble_vllm_batches(intermediate, workers)?;
                // vLLM's ZMQ translator reads bytes inline. This wire has no SHM or RDMA pull.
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
                        // The wire supports ShmTensorHandle, but the translator sends
                        // inline msgpack extensions. Avoid converting handles back to bytes.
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
            RuntimeType::Sglang => assemble_sglang_data(intermediate, workers),
            runtime => anyhow::bail!(
                "multimodal inputs are not supported over the {runtime} ZMQ backend yet"
            ),
        },
    }
}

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

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct CompactItemOptions {
    pub modality: Option<Modality>,
    pub detail: Option<llm_multimodal::ImageDetail>,
}

/// One modality batch's metadata for an SGLang encode worker, its pixels located by offset and
/// size in the output's pixel buffer instead of wrapped in protobuf.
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
    /// Per-video temporal-group timestamps in seconds (`None` for a clip whose prefill lays it
    /// out without stamps); mutually exclusive with `second_per_grid_ts`.
    pub video_timestamps: Option<Vec<Option<Vec<f64>>>>,
    pub item_hashes: Vec<String>,
}

/// Media for an SGLang encode worker: per-batch metadata plus the pixels, in `/dev/shm` or inline.
#[derive(Debug)]
pub struct SglangCompactOutput {
    pub batches: Vec<SglangCompactBatch>,
    pub embedding_tokens: u64,
    pub shm_guard: Option<EpdShmGuard>,
    pub inline_pixels: Option<bytes::Bytes>,
}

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

/// Extract DeepSeek-V4.1's `[N, 2]` `vit_grid` as `[1, n_vit_h, n_vit_w]` rows and verify
/// consistency with `patches_per_image` and the 4D `[total_patches, 3, p, p]` patch tensor.
fn extract_deepseek_v41_grid_thw(
    model_specific: &HashMap<String, ModelSpecificValue>,
    pixel_shape: &[usize],
) -> Result<Vec<[i64; 3]>> {
    let Some(ModelSpecificValue::IntTensor { data, shape }) = model_specific.get("vit_grid") else {
        anyhow::bail!("missing or invalid vit_grid tensor in managed DeepSeek-V4.1 encoder batch");
    };
    anyhow::ensure!(
        shape.len() == 2 && shape[0] > 0 && shape[1] == 2 && data.len() == shape[0] * 2,
        "invalid vit_grid shape {shape:?} for {} elements",
        data.len()
    );
    anyhow::ensure!(
        pixel_shape.len() == 4
            && pixel_shape[1] == 3
            && pixel_shape[2] > 0
            && pixel_shape[2] == pixel_shape[3],
        "invalid DeepSeek-V4.1 patch tensor shape {pixel_shape:?}"
    );
    let image_count = shape[0];
    let mut grid_thw = Vec::with_capacity(image_count);
    let mut expected_patches = Vec::with_capacity(image_count);
    let mut total_patches = 0usize;
    for chunk in data.as_chunks::<2>().0 {
        let [n_vit_h, n_vit_w] = *chunk;
        anyhow::ensure!(
            n_vit_h > 0 && n_vit_w > 0,
            "invalid DeepSeek-V4.1 vit_grid dimensions [{n_vit_h}, {n_vit_w}]"
        );
        let patches = usize::try_from(n_vit_h)
            .ok()
            .zip(usize::try_from(n_vit_w).ok())
            .and_then(|(h, w)| h.checked_mul(w))
            .context("DeepSeek-V4.1 patch count overflow")?;
        total_patches = total_patches
            .checked_add(patches)
            .context("DeepSeek-V4.1 batch patch count overflow")?;
        expected_patches.push(patches);
        grid_thw.push([1, n_vit_h, n_vit_w]);
    }
    if let Some(value) = model_specific.get("patches_per_image") {
        let reported: Vec<usize> = match value {
            ModelSpecificValue::IntTensor { data, shape }
                if shape.len() == 1 && data.len() == shape[0] =>
            {
                data.iter()
                    .map(|&count| {
                        usize::try_from(count).context("negative DeepSeek-V4.1 patches_per_image")
                    })
                    .collect::<Result<_>>()?
            }
            ModelSpecificValue::UintTensor { data, shape }
                if shape.len() == 1 && data.len() == shape[0] =>
            {
                data.iter()
                    .map(|&count| {
                        usize::try_from(count).context("DeepSeek-V4.1 patches_per_image overflow")
                    })
                    .collect::<Result<_>>()?
            }
            _ => anyhow::bail!("invalid patches_per_image tensor in DeepSeek-V4.1 encoder batch"),
        };
        anyhow::ensure!(
            reported == expected_patches,
            "DeepSeek-V4.1 patches_per_image {reported:?} disagrees with vit_grid {expected_patches:?}"
        );
    }
    anyhow::ensure!(
        pixel_shape[0] == total_patches,
        "DeepSeek-V4.1 patch rows {} disagree with vit_grid total {total_patches}",
        pixel_shape[0]
    );
    Ok(grid_thw)
}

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

/// Validates that `video_timestamps` matches `grid_thw` clip count, positive `grid_t`, and finite
/// floating-point values before handing the compact artifact to the encoder bridge.
fn validate_video_timestamps(
    video_timestamps: &[Option<Vec<f64>>],
    grid_thw: &[[i64; 3]],
) -> Result<()> {
    anyhow::ensure!(
        video_timestamps.len() == grid_thw.len(),
        "managed encoder video_timestamps count {} does not match video_grid_thw count {}",
        video_timestamps.len(),
        grid_thw.len()
    );
    for (item_idx, (clip_timestamps, row)) in video_timestamps.iter().zip(grid_thw).enumerate() {
        let grid_t = usize::try_from(row[0]).ok().filter(|&t| t > 0);
        let Some(grid_t) = grid_t else {
            anyhow::bail!(
                "invalid video_grid_thw temporal size {} for video item {item_idx}",
                row[0]
            );
        };
        if let Some(clip_timestamps) = clip_timestamps {
            anyhow::ensure!(
                clip_timestamps.len() == grid_t,
                "managed encoder video_timestamps[{item_idx}] length {} does not match grid_t {grid_t}",
                clip_timestamps.len()
            );
            anyhow::ensure!(
                clip_timestamps.iter().all(|ts| ts.is_finite()),
                "managed encoder video_timestamps[{item_idx}] contains a non-finite value"
            );
        }
    }
    Ok(())
}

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
        let view = batch.preprocessed.encoder_input.view();
        let grid_thw = if spec_name == "deepseek_v41" {
            anyhow::ensure!(
                !is_video,
                "DeepSeek-V4.1 managed encoder supports image modality only"
            );
            extract_deepseek_v41_grid_thw(&batch.preprocessed.model_specific, view.shape())?
        } else {
            let grid_key = if is_video {
                "video_grid_thw"
            } else {
                "image_grid_thw"
            };
            extract_grid_thw(&batch.preprocessed.model_specific, grid_key)?
        };
        // SGLang's timestamped families split `video_grid_thw` per frame for M-RoPE, so a
        // per-video `second_per_grid_ts` beside `video_timestamps` indexes out of bounds.
        let (video_timestamps, second_per_grid_ts) = if is_video {
            if let Some(timestamps) = batch.video_timestamps {
                validate_video_timestamps(&timestamps, &grid_thw)?;
                (Some(timestamps), None)
            } else {
                (
                    None,
                    extract_second_per_grid(&batch.preprocessed.model_specific),
                )
            }
        } else {
            anyhow::ensure!(
                batch.video_timestamps.is_none(),
                "managed encoder non-video batch cannot carry video_timestamps"
            );
            (None, None)
        };
        let placeholder_lengths: Vec<u32> = placeholders_for_bindings(&batch.bindings, true)?
            .into_iter()
            .map(|(_, length)| length)
            .collect();
        if spec_name == "deepseek_v41" {
            anyhow::ensure!(
                placeholder_lengths.len() == grid_thw.len(),
                "DeepSeek-V4.1 placeholder count {} disagrees with vit_grid count {}",
                placeholder_lengths.len(),
                grid_thw.len()
            );
            anyhow::ensure!(
                media_hashes.len() == grid_thw.len(),
                "DeepSeek-V4.1 media count {} disagrees with vit_grid count {}",
                media_hashes.len(),
                grid_thw.len()
            );
        }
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
                video_timestamps,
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

/// Both gRPC and ZMQ must wrap the result in [`PendingTokenSpeedAssembly`] on the pool thread.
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

/// Cancellation cannot stop assembly once a pool thread takes it. If Tokio drops the result
/// before the waiting task takes ownership, this guard unlinks its /dev/shm files.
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

/// vLLM receives the first modality batch as `mm_inputs` and the rest as `extra_mm_inputs`.
fn assemble_vllm_batches(
    intermediate: MultimodalIntermediate,
    workers: Option<&WorkerSelection>,
) -> Result<VllmMultimodalData> {
    assemble_vllm_batches_with(intermediate, &VllmAssembly::for_selection(workers))
}

#[derive(Debug, Clone)]
pub(super) struct VllmAssembly {
    pub encoder_dtype: Cow<'static, str>,
    /// The engine takes the pixels' own `uint8` bytes and would normalize floats twice.
    pub device_normalizes: bool,
    pub shm_enabled: bool,
    pub shm_min_bytes: usize,
    pub mm_hash_salt: Option<Cow<'static, str>>,
}

impl VllmAssembly {
    fn for_selection(workers: Option<&WorkerSelection>) -> Self {
        Self {
            encoder_dtype: mm_vllm_encoder_input_dtype(workers),
            device_normalizes: mm_vllm_device_normalizes(workers),
            shm_enabled: resolve_mm_shm_enabled(workers, false),
            shm_min_bytes: resolve_mm_shm_min_bytes(workers),
            mm_hash_salt: None,
        }
    }

    /// Known before image preprocessing. `None` means the engine takes raw pixel bytes.
    pub(super) fn image_wire_dtype(&self) -> Option<EncoderDtype> {
        if self.device_normalizes {
            return None;
        }
        let dtype = wire_dtype(&self.encoder_dtype, true);
        (dtype != EncoderDtype::Uint8).then_some(dtype)
    }
}

pub(super) fn assemble_vllm_batches_with(
    mut intermediate: MultimodalIntermediate,
    assembly: &VllmAssembly,
) -> Result<VllmMultimodalData> {
    let batch_salt = intermediate.take_mm_hash_salt();
    let salt = assembly.mm_hash_salt.as_deref().or(batch_salt.as_deref());
    let mut batches = intermediate.into_batches().into_iter();
    let first = batches
        .next()
        .context("multimodal intermediate is missing its first batch")?;
    let mut data = assemble_vllm_with_salt(first, assembly, salt)?;
    data.extra_batches = batches
        .map(|batch| assemble_vllm_with_salt(batch, assembly, salt))
        .collect::<Result<Vec<_>>>()?;
    Ok(data)
}

/// TRT-LLM requires one batch. [`ensure_backend_supports_modalities`] checks the modality.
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

pub(super) fn assemble_sglang_with_dtype(
    intermediate: PrecomputedMultimodalIntermediate,
    dtype: &str,
) -> Result<SglangMultimodalData> {
    anyhow::ensure!(
        matches!(dtype, "float32" | "bfloat16" | "float16"),
        "SGLang media dtype must be float32, bfloat16 or float16"
    );
    // Match the engine's float32 normalization and single rounding. Preserve metadata dtypes.
    let (pixel_values, pixel_values_shape, pixel_values_dtype) =
        serialize_encoder_input_owned(intermediate.preprocessed.encoder_input, dtype)?;
    let model_specific_tensors = serialize_model_specific(intermediate.preprocessed.model_specific);
    let modality = match &intermediate.media {
        MediaBatch::Images(_) => "image",
        MediaBatch::Videos(_) => "video",
        MediaBatch::Audios(_) => anyhow::bail!("SGLang assembly requires images or videos"),
    };
    // SGLang sends raw media only on the reference path. Never duplicate them alongside pixels.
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

fn vllm_batch_dtype<'a>(
    batch: &PrecomputedMultimodalIntermediate,
    device_normalizes: bool,
    encoder_dtype: &'a str,
) -> Result<&'a str> {
    if batch.media.modality() == Modality::Audio || !device_normalizes {
        return Ok(encoder_dtype);
    }
    if batch.preprocessed.encoder_input.pixel_norm().is_some() {
        return Ok("uint8");
    }
    Err(anyhow::Error::new(FloatsForDeviceNormalization))
}

pub(crate) fn worker_accepts_intermediate(w: &dyn Worker, mm: &MultimodalIntermediate) -> bool {
    let rt = w.metadata().spec.runtime_type;
    backend_supports_modalities(rt, mm)
        && (rt != RuntimeType::Vllm
            || with_vllm_encoder_dtype(w, |enc| {
                let norm = device_normalizes(w);
                mm.batches().iter().all(|b| {
                    let view = b.preprocessed.encoder_input.view();
                    vllm_batch_dtype(b, norm, enc)
                        .is_ok_and(|d| view.writable_as(wire_dtype(d, true)).is_ok())
                })
            }))
}

/// Refuses normalized floats for a worker with `mm_device_do_normalize`, which takes raw pixel
/// bytes and would normalize them again.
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

fn partition_vllm_mm_hash(base: &str, salt: &str) -> String {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"smg.vllm.mm_hash.v1\0");
    hasher.update(&(salt.len() as u64).to_le_bytes());
    hasher.update(salt.as_bytes());
    hasher.update(&(base.len() as u64).to_le_bytes());
    hasher.update(base.as_bytes());
    hasher.finalize().to_hex().to_string()
}

#[cfg(test)]
fn assemble_vllm(
    intermediate: PrecomputedMultimodalIntermediate,
    assembly: &VllmAssembly,
) -> Result<VllmMultimodalData> {
    assemble_vllm_with_salt(intermediate, assembly, assembly.mm_hash_salt.as_deref())
}

fn assemble_vllm_with_salt(
    intermediate: PrecomputedMultimodalIntermediate,
    assembly: &VllmAssembly,
    mm_hash_salt: Option<&str>,
) -> Result<VllmMultimodalData> {
    let (norm, enc) = (assembly.device_normalizes, &assembly.encoder_dtype);
    let dtype = vllm_batch_dtype(&intermediate, norm, enc)?;
    let (pixel_values, pixel_values_shape, pixel_values_dtype) =
        serialize_encoder_input_owned(intermediate.preprocessed.encoder_input, dtype)?;
    let model_specific_tensors = serialize_model_specific(intermediate.preprocessed.model_specific);
    let partition = |hash: &str| match mm_hash_salt {
        Some(salt) => partition_vllm_mm_hash(hash, salt),
        None => hash.to_string(),
    };
    let (modality, mm_hashes) = match &intermediate.media {
        MediaBatch::Images(images) => (
            common::Modality::Image,
            images.iter().map(|frame| partition(&frame.hash)).collect(),
        ),
        MediaBatch::Videos(videos) => (
            common::Modality::Video,
            videos.iter().map(|video| partition(&video.hash)).collect(),
        ),
        MediaBatch::Audios(audios) => (
            common::Modality::Audio,
            audios.iter().map(|audio| partition(&audio.hash)).collect(),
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
    let mut encoded_by_frame: HashMap<*const llm_multimodal::ImageFrame, bytes::Bytes> =
        HashMap::new();
    let mut image_data = Vec::with_capacity(images.len());
    for frame in images {
        let key = Arc::as_ptr(frame);
        let bytes = if let Some(cached) = encoded_by_frame.get(&key) {
            cached.clone()
        } else {
            let encoded = frame
                .resized_wire_bytes()
                .context("Failed to encode resized image for TRT-LLM")?;
            if frame.is_resized() {
                encoded_by_frame.insert(key, encoded.clone());
            }
            encoded
        };
        image_data.push(bytes);
    }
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

/// EPD encode workers need the pixels. Set `inline` for ZMQ to bypass /dev/shm.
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

/// Index `owned_items` by item, even though assembly visits bindings in prompt order.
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
    let mut ordered_bindings = intermediate.bindings.iter().collect::<Vec<_>>();
    ordered_bindings.sort_by_key(|binding| binding.prompt_ordinal);
    // Validate before this batch creates any /dev/shm segments.
    for binding in &ordered_bindings {
        ensure_structural_fallback_covers_features(intermediate, binding)?;
    }
    // On error, unlink prior items' SHM segments and the current input's if already created.
    // A bare `?` or `collect` drops handles before send cleanup, leaking files until the sweep.
    let mut items: Vec<TokenSpeedMultimodalItem> = Vec::with_capacity(item_count);
    let mut flat_spans = FlatItemSpans::default();
    for binding in ordered_bindings {
        let item_index = binding.item_index;
        let mm_placeholders = placeholders_for_binding(binding, true)
            .inspect_err(|_| cleanup_tokenspeed_items_encoder_shm(&items, None))?;
        let content_hash = content_hash_for_item(intermediate, item_index)
            .inspect_err(|_| cleanup_tokenspeed_items_encoder_shm(&items, None))?;
        let encoder_input_started = Instant::now();
        // For EPD prefill with `skip_pixel_values`, Mooncake delivers the embeddings
        // and `clear_mm_pixel_values` strips the input, so serialization would be wasted.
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

fn assemble_tokenspeed_batches(
    batches: &[PrecomputedMultimodalIntermediate],
    options: Vec<TokenSpeedAssemblyOptions>,
) -> Result<TokenSpeedMultimodalData> {
    let none = batches.iter().map(|_| Vec::new()).collect();
    assemble_tokenspeed_batches_with(batches, options, none)
}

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
    for batch in batches {
        recycle_encoder_input(batch.preprocessed.encoder_input);
    }
    data
}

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
    // An inline sibling could retain the whole batch after another item moves to SHM.
    if options.shm_enabled {
        return Vec::new();
    }
    let wire = wire_dtype(&options.encoder_input_dtype, false);
    // A slice retains its allocation. Only reuse shared storage with no excess capacity.
    let limit = match &batch.preprocessed.encoder_input {
        EncoderInput::Wire { dtype, .. } if *dtype == wire => usize::MAX,
        EncoderInput::SharedWire { bytes, dtype, .. } if *dtype == wire => bytes.len(),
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

/// On success the batch holds an empty tensor. No per-item step may read it.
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
        let rows = match field_layouts.get(key) {
            Some(FieldLayout::Batched) => value
                .first_dim_span(item_index, 1)
                .with_context(|| format!("failed to slice model_specific tensor {key}"))?,
            Some(FieldLayout::Flat { sizes_key }) => {
                let (start, len) = flat_spans.span(model_specific, sizes_key, item_index)?;
                value
                    .first_dim_span(start, len)
                    .with_context(|| format!("failed to slice flat model_specific tensor {key}"))?
            }
            None => None,
        };
        if let Some(tensor) = model_specific_rows_to_tensor_bytes(value, rows.as_ref()) {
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

/// Without patches, TokenSpeed reserves the whole structural range for encoder features; vLLM is
/// exempt because it selects feature positions within the range.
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

/// Reject features that are not a whole multiple of the reserved positions here because the
/// engine would terminate the whole process.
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

/// Use one instance per batch; every lookup must use the same model-specific map.
#[derive(Default)]
struct FlatItemSpans<'k> {
    kept: [Option<(&'k str, FlatRowTotals)>; 2],
    more: Vec<(&'k str, FlatRowTotals)>,
}

impl<'k> FlatItemSpans<'k> {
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

/// Entry `i < summed` holds the total rows through item `i`. From the first `usize` overflow
/// at `summed` onward, entries retain their original sizes.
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

    /// An overflow affects only later offsets. The item at `summed`, if present, still
    /// has a valid start and row count.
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
