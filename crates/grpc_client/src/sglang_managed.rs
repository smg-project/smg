//! Strict, versioned managed EPD control contract; independent of MediaIdentity v1.

use std::{ops::Range, time::Duration};

use prost::Message;
use smg_worker::pd::prepared_input::{self, PreparedInputCapability};
use tonic::Status;

use crate::{
    sglang_encoder_proto::{EncodeRequest, ImageOption},
    sglang_proto::{DisaggregatedParams, GenerateRequest},
};

pub mod proto {
    #![allow(
        clippy::all,
        clippy::absolute_paths,
        clippy::trivially_copy_pass_by_ref,
        unused_qualifications
    )]
    tonic::include_proto!("smg.sglang.managed.v1");
}

/// Wire protocol version for managed SGLang EPD control envelopes.
pub const VERSION: u32 = prepared_input::VERSION;
/// Layout contract identifier that managed encode, prefill and decode workers exchange.
pub const LAYOUT: &str = prepared_input::LAYOUT;
/// Compact layout contract identifier negotiated between prefill and decode workers.
pub const LAYOUT_COMPACT: &str = prepared_input::LAYOUT_COMPACT;

/// Whether `layout` names a supported managed SGLang EPD layout contract.
pub fn is_supported_layout(layout: &str) -> bool {
    prepared_input::is_supported_layout(layout)
}

/// Limits apply before allocation/submission and never enable new modalities.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub manifest_bytes: usize,
    pub tokens: usize,
    pub images: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            manifest_bytes: 32 * 1024 * 1024,
            tokens: 1_048_576,
            images: 1024,
        }
    }
}

/// Whether `tp_size` and `topology_contract` name a supported single-host tensor-parallel topology.
pub fn is_valid_topology(tp_size: u32, topology_contract: &str) -> bool {
    prepared_input::is_valid_topology(tp_size, topology_contract)
}

/// Stamp the shared wire version, layout contract, and readiness onto capabilities.
pub fn normalized_capabilities(mut cap: proto::Capabilities, ready: bool) -> proto::Capabilities {
    cap.version = VERSION;
    cap.layout_contract = LAYOUT.into();
    cap.ready = ready;
    cap
}

/// Refuses worker-advertised managed capabilities that are incomplete or name an unsupported
/// embedding dtype or backend.
pub fn validate_capabilities(cap: &proto::Capabilities) -> Result<(), Status> {
    if cap.model_revision.is_empty()
        || cap.processor_contract.is_empty()
        || cap.topology_contract.is_empty()
        || cap.tp_size == 0
        || !matches!(
            cap.embedding_dtype.as_str(),
            "bfloat16" | "float16" | "float32"
        )
        || !matches!(
            cap.embedding_backend.as_str(),
            "mooncake" | "zmq_to_scheduler"
        )
        || cap.kv_backend.is_empty()
        || (cap.role == "prefill"
            && (cap.bootstrap_host.is_empty()
                || cap.bootstrap_port == 0
                || cap.bootstrap_port > u32::from(u16::MAX)))
    {
        return Err(Status::invalid_argument(
            "incomplete managed capability contract",
        ));
    }
    Ok(())
}

impl From<proto::Capabilities> for PreparedInputCapability {
    fn from(cap: proto::Capabilities) -> Self {
        let proto::Capabilities {
            version,
            role,
            model_revision,
            processor_contract,
            layout_contract,
            embedding_dtype,
            kv_backend,
            embedding_backend,
            topology_contract,
            bootstrap_host,
            bootstrap_port,
            receive_endpoint,
            tp_size,
            ready,
            supported_layouts,
        } = cap;
        let mut typed = Self::default();
        typed.version = version;
        typed.role = role;
        typed.model_revision = model_revision;
        typed.processor_contract = processor_contract;
        typed.layout_contract = layout_contract;
        typed.embedding_dtype = embedding_dtype;
        typed.kv_backend = kv_backend;
        typed.embedding_backend = embedding_backend;
        typed.topology_contract = topology_contract;
        typed.bootstrap_host = bootstrap_host;
        typed.bootstrap_port = bootstrap_port;
        typed.receive_endpoint = receive_endpoint;
        typed.tp_size = tp_size;
        typed.ready = ready;
        typed.supported_layouts = supported_layouts;
        typed
    }
}

impl From<&proto::Capabilities> for PreparedInputCapability {
    fn from(cap: &proto::Capabilities) -> Self {
        Self::from(cap.clone())
    }
}

/// Check contract compatibility between an encoder and a prefill/decode worker.
pub fn capabilities_compatible(
    encoder: &proto::Capabilities,
    worker: &proto::Capabilities,
    expected_worker_role: &str,
) -> bool {
    PreparedInputCapability::from(encoder)
        .serves(&PreparedInputCapability::from(worker), expected_worker_role)
}

/// Stable PD pairing key so managed and unmanaged workers never mix even when pairing is off.
pub fn prepared_pairing_key(cap: &proto::Capabilities) -> String {
    PreparedInputCapability::from(cap).pairing_key()
}

/// Detail hint an image or video item of a prepared request named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreparedDetail {
    Low,
    High,
    Auto,
}

impl PreparedDetail {
    fn word(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Auto => "auto",
        }
    }
}

/// Emits options only when at least one item in the chunk specifies `low` or `high`.
fn build_item_options(details: &[Option<PreparedDetail>]) -> Vec<ImageOption> {
    let has_options = details
        .iter()
        .any(|detail| matches!(detail, Some(PreparedDetail::Low | PreparedDetail::High)));
    if has_options {
        details
            .iter()
            .map(|detail| ImageOption {
                detail: detail.map(PreparedDetail::word).unwrap_or_default().into(),
            })
            .collect()
    } else {
        Vec::new()
    }
}

/// One media item of a prepared request.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreparedMedia {
    Image {
        url: String,
        detail: Option<PreparedDetail>,
    },
    Video {
        url: String,
        detail: Option<PreparedDetail>,
    },
}

/// It is not non-exhaustive: its caller builds it by a literal.
#[derive(Debug, Clone)]
pub struct PreparedAttempt<'a> {
    pub prefill_rid: &'a str,
    pub decode_rid: &'a str,
    /// Time left of the handoff, written in whole milliseconds.
    pub timeout: Duration,
    pub rendezvous: DisaggregatedParams,
    pub model_revision: String,
    pub processor_contract: String,
    pub prefill_host: &'a str,
    pub encoder_receive_endpoints: Vec<String>,
}

/// One encode request of a prepared request and the selected encoder it goes to.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PreparedPart {
    /// Index into [`PreparedAttempt::encoder_receive_endpoints`], not among encoders with a part.
    pub encoder: usize,
    pub request: EncodeRequest,
}

struct ActiveEncoder<'a> {
    index: usize,
    endpoint: &'a str,
    images: usize,
    videos: usize,
}

fn partition_counts(num_items: usize, num_chunks: usize) -> Vec<usize> {
    if num_items == 0 || num_chunks == 0 {
        return Vec::new();
    }
    let chunks = num_chunks.min(num_items);
    let base = num_items / chunks;
    let rem = num_items % chunks;
    (0..chunks).map(|c| base + usize::from(c < rem)).collect()
}

impl PreparedAttempt<'_> {
    /// Image parts in encoder order, then video parts, each named
    /// `<prefill_rid>_local_part_<index>` with the part count: the order the receiver puts the
    /// items back in. Uses the default v1 [`LAYOUT`] contract.
    pub fn lay_on(
        self,
        generation: &mut GenerateRequest,
        media: impl IntoIterator<Item = PreparedMedia>,
    ) -> Vec<PreparedPart> {
        self.lay_on_with_layout(generation, media, LAYOUT)
    }

    /// Like [`Self::lay_on`], stamping `layout_contract` onto the generated [`proto::InputBinding`]
    /// so prefill and decode negotiate compact layouts only when both sides advertise support.
    pub fn lay_on_with_layout(
        self,
        generation: &mut GenerateRequest,
        media: impl IntoIterator<Item = PreparedMedia>,
        layout_contract: &str,
    ) -> Vec<PreparedPart> {
        let (mut image_urls, mut image_details, mut video_urls, mut video_details) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for item in media {
            match item {
                PreparedMedia::Image { url, detail } => {
                    image_urls.push(url);
                    image_details.push(detail);
                }
                PreparedMedia::Video { url, detail } => {
                    video_urls.push(url);
                    video_details.push(detail);
                }
            }
        }
        let total_images = image_urls.len();
        let total_videos = video_urls.len();

        let num_encoders = self.encoder_receive_endpoints.len();
        if num_encoders == 0 || total_images + total_videos == 0 {
            return Vec::new();
        }
        let mut image_counts = partition_counts(total_images, num_encoders);
        image_counts.resize(num_encoders, 0);
        let image_chunks = total_images.min(num_encoders);
        let mut video_counts = if total_videos == 1 && image_chunks < num_encoders {
            // A single video beside fewer image chunks than encoders goes to an encoder with no
            // image, so both modalities encode at the same time.
            let mut counts = vec![0; num_encoders];
            if let Some(count) = counts.get_mut(image_chunks) {
                *count = 1;
            }
            counts
        } else {
            partition_counts(total_videos, num_encoders)
        };
        video_counts.resize(num_encoders, 0);

        let active: Vec<ActiveEncoder<'_>> = self
            .encoder_receive_endpoints
            .iter()
            .zip(image_counts.into_iter().zip(video_counts))
            .enumerate()
            .filter(|(_, (_, (images, videos)))| *images > 0 || *videos > 0)
            .map(|(index, (endpoint, (images, videos)))| ActiveEncoder {
                index,
                endpoint,
                images,
                videos,
            })
            .collect();
        let num_parts = (active.iter().filter(|encoder| encoder.images > 0).count()
            + active.iter().filter(|encoder| encoder.videos > 0).count())
            as u32;
        let mut parts = Vec::with_capacity(num_parts as usize);
        let push_part = |parts: &mut Vec<PreparedPart>,
                         encoder: usize,
                         modality: &str,
                         mm_items: Vec<String>,
                         item_options: Vec<ImageOption>| {
            let part_idx = parts.len() as u32;
            parts.push(PreparedPart {
                encoder,
                request: EncodeRequest {
                    req_id: format!("{}_local_part_{part_idx}", self.prefill_rid),
                    mm_items,
                    num_parts,
                    part_idx,
                    prefill_host: self.prefill_host.to_owned(),
                    embedding_port: vec![],
                    item_options,
                    modality: modality.into(),
                },
            });
        };

        // Image parts go first, then video parts, each in encoder order: the receiver matches every
        // part index and joins the items in prompt order.
        let mut image_urls = image_urls.into_iter();
        let mut image_offset = 0;
        for encoder in active.iter().filter(|encoder| encoder.images > 0) {
            let mm_items = image_urls.by_ref().take(encoder.images).collect();
            let details = image_details
                .get(image_offset..image_offset + encoder.images)
                .unwrap_or_default();
            image_offset += encoder.images;
            let item_options = build_item_options(details);
            push_part(&mut parts, encoder.index, "image", mm_items, item_options);
        }
        let mut video_urls = video_urls.into_iter();
        let mut video_offset = 0;
        for encoder in active.iter().filter(|encoder| encoder.videos > 0) {
            let mm_items = video_urls.by_ref().take(encoder.videos).collect();
            let details = video_details
                .get(video_offset..video_offset + encoder.videos)
                .unwrap_or_default();
            video_offset += encoder.videos;
            let item_options = build_item_options(details);
            push_part(&mut parts, encoder.index, "video", mm_items, item_options);
        }

        let (encoder_receive_endpoints, encoder_image_counts, encoder_video_counts) =
            if active.len() > 1 {
                (
                    active
                        .iter()
                        .map(|encoder| encoder.endpoint.to_owned())
                        .collect(),
                    if total_images == 0 {
                        Vec::new()
                    } else {
                        active.iter().map(|encoder| encoder.images as u32).collect()
                    },
                    if total_videos == 0 {
                        Vec::new()
                    } else {
                        active.iter().map(|encoder| encoder.videos as u32).collect()
                    },
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new())
            };
        let encoder_receive_endpoint = active
            .first()
            .map(|encoder| encoder.endpoint)
            .or_else(|| self.encoder_receive_endpoints.first().map(String::as_str))
            .unwrap_or_default()
            .to_owned();
        generation.prepared_control = proto::PrefillStart {
            version: VERSION,
            timeout_ms: self.timeout.as_millis() as u64,
            binding: Some(proto::InputBinding {
                prefill_rid: self.prefill_rid.to_owned(),
                decode_rid: self.decode_rid.to_owned(),
                bootstrap: Some(proto::Bootstrap {
                    host: self.rendezvous.bootstrap_host,
                    port: self.rendezvous.bootstrap_port as u32,
                    room: i64::from(self.rendezvous.bootstrap_room),
                }),
                model_revision: self.model_revision,
                processor_contract: self.processor_contract,
                layout_contract: layout_contract.to_owned(),
            }),
            encoder_receive_endpoint,
            image_count: total_images as u32,
            video_count: total_videos as u32,
            encoder_receive_endpoints,
            encoder_image_counts,
            encoder_video_counts,
        }
        .encode_to_vec();
        generation.mm_inputs = None;
        generation.extra_mm_inputs.clear();
        parts
    }
}

/// Refuses an input binding that misses a request id, the bootstrap address, the model or processor
/// contract, or names a foreign layout.
pub fn validate_binding(binding: &proto::InputBinding) -> Result<(), Status> {
    let bootstrap = binding
        .bootstrap
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("missing bootstrap"))?;
    if binding.prefill_rid.is_empty()
        || binding.prefill_rid.len() > 256
        || binding.decode_rid.is_empty()
        || binding.decode_rid.len() > 256
        || !is_supported_layout(&binding.layout_contract)
        || binding.processor_contract.is_empty()
        || binding.model_revision.is_empty()
        || bootstrap.host.is_empty()
        || bootstrap.port == 0
        || bootstrap.port > u32::from(u16::MAX)
        || bootstrap.room < 0
    {
        return Err(Status::invalid_argument("incomplete managed input binding"));
    }
    Ok(())
}

/// Refuses a request the prepared path cannot carry: no sampling parameters, more than one
/// sequence, raw or extra media, input embeddings, a media identity, a LoRA or hidden states.
pub fn validate_prepared_request(request: &GenerateRequest) -> Result<(), Status> {
    if request.mm_inputs.is_some()
        || !request.extra_mm_inputs.is_empty()
        || !request.input_embeds.is_empty()
        || request.media_identity.is_some()
        || request.sampling_params.as_ref().is_none_or(|p| p.n > 1)
        || !request.lora_id.is_empty()
        || request.return_hidden_states
    {
        return Err(Status::invalid_argument(
            "prepared inputs require n=1 without raw media, LoRA or hidden states",
        ));
    }
    Ok(())
}

/// A bound on the item count is the caller's.
pub fn validate_encode_plan(control: &proto::PrefillStart) -> Result<(), Status> {
    let refused = || Status::invalid_argument("invalid prepared encode plan");
    let total_items = control.image_count.saturating_add(control.video_count);
    if control.encoder_receive_endpoints.is_empty() {
        if !control.encoder_image_counts.is_empty()
            || !control.encoder_video_counts.is_empty()
            || (total_items > 0 && control.encoder_receive_endpoint.is_empty())
        {
            return Err(refused());
        }
        return Ok(());
    }
    let num_encoders = control.encoder_receive_endpoints.len();
    if total_items == 0
        || num_encoders > total_items as usize
        || control
            .encoder_receive_endpoints
            .iter()
            .any(String::is_empty)
    {
        return Err(refused());
    }
    let valid_counts = |expected: u32, counts: &[u32]| -> bool {
        if expected == 0 {
            counts.is_empty()
        } else {
            counts.len() == num_encoders
                && counts.iter().try_fold(0u32, |acc, &n| acc.checked_add(n)) == Some(expected)
        }
    };
    if !valid_counts(control.image_count, &control.encoder_image_counts)
        || !valid_counts(control.video_count, &control.encoder_video_counts)
    {
        return Err(refused());
    }
    for idx in 0..num_encoders {
        let img = control.encoder_image_counts.get(idx).copied().unwrap_or(0);
        let vid = control.encoder_video_counts.get(idx).copied().unwrap_or(0);
        if img == 0 && vid == 0 {
            return Err(refused());
        }
    }
    Ok(())
}

/// Byte width of one compact M-RoPE affine run (`[len, t0, h0, w0, dt, dh, dw]` as LE `i64`).
pub const MROPE_RUN_BYTES: usize = 7 * size_of::<i64>();

/// Copy unpadded token IDs out of a validated [`proto::PreparedDecodeInput`] into `dst`.
///
/// Expects `manifest` to have passed [`validate_manifest`] (mutual exclusion between
/// `unpadded_ids` and `unpadded_ids_le`, and 4-byte alignment of `unpadded_ids_le`).
pub fn copy_unpadded_ids_into(manifest: &proto::PreparedDecodeInput, dst: &mut Vec<u32>) {
    if manifest.unpadded_ids_le.is_empty() {
        dst.clone_from(&manifest.unpadded_ids);
    } else {
        let (chunks, _) = manifest.unpadded_ids_le.as_chunks::<4>();
        dst.clear();
        dst.reserve(chunks.len());
        dst.extend(chunks.iter().copied().map(u32::from_le_bytes));
    }
}

#[inline]
fn slices_match<T: Copy>(padded: &[i64], unpadded: &[T], to_u32: impl Fn(T) -> u32) -> bool {
    let (p_chunks, p_tail) = padded.as_chunks::<8>();
    let (u_chunks, u_tail) = unpadded.as_chunks::<8>();
    for (p, u) in p_chunks.iter().zip(u_chunks) {
        let mut diff = 0_i64;
        for i in 0..8 {
            diff |= p[i] ^ i64::from(to_u32(u[i]));
        }
        if diff != 0 {
            return false;
        }
    }
    p_tail
        .iter()
        .zip(u_tail)
        .all(|(&pad, &raw)| pad == i64::from(to_u32(raw)))
}

#[inline]
fn padded_matches_unpadded(manifest: &proto::PreparedDecodeInput, range: Range<usize>) -> bool {
    let Some(padded) = manifest.padded_ids.get(range.clone()) else {
        return false;
    };
    if manifest.unpadded_ids_le.is_empty() {
        let Some(unpadded) = manifest.unpadded_ids.get(range) else {
            return false;
        };
        slices_match(padded, unpadded, |id| id)
    } else {
        let (chunks, remainder) = manifest.unpadded_ids_le.as_chunks::<4>();
        if !remainder.is_empty() {
            return false;
        }
        let Some(unpadded) = chunks.get(range) else {
            return false;
        };
        slices_match(padded, unpadded, u32::from_le_bytes)
    }
}

/// Validate compact affine M-RoPE runs (`[len, t0, h0, w0, dt, dh, dw]` LE `i64` tuples).
fn validate_mrope_runs(raw: &[u8], expected_tokens: usize) -> Result<(), Status> {
    let (runs, remainder) = raw.as_chunks::<MROPE_RUN_BYTES>();
    if runs.is_empty() || !remainder.is_empty() {
        return Err(Status::invalid_argument("invalid native M-RoPE run bytes"));
    }
    if runs.len() > expected_tokens {
        return Err(Status::invalid_argument(
            "native M-RoPE run count exceeds token bound",
        ));
    }
    let mut total_tokens = 0usize;
    for chunk in runs {
        let (words, _) = chunk.as_chunks::<8>();
        let read_i64 = |slot: usize| -> i64 { i64::from_le_bytes(words[slot]) };
        let len_i64 = read_i64(0);
        if len_i64 <= 0 {
            return Err(Status::invalid_argument("non-positive native M-RoPE run"));
        }
        let Ok(run_len) = usize::try_from(len_i64) else {
            return Err(Status::invalid_argument("invalid native M-RoPE run length"));
        };
        total_tokens = total_tokens
            .checked_add(run_len)
            .ok_or_else(|| Status::invalid_argument("native M-RoPE run length overflow"))?;
        if total_tokens > expected_tokens {
            return Err(Status::invalid_argument("invalid native position shape"));
        }
        let last_step = len_i64 - 1;
        for axis in 0..3 {
            let start = read_i64(1 + axis);
            let step = read_i64(4 + axis);
            if step
                .checked_mul(last_step)
                .and_then(|delta| start.checked_add(delta))
                .is_none()
            {
                return Err(Status::invalid_argument(
                    "native M-RoPE run position overflow",
                ));
            }
        }
    }
    if total_tokens != expected_tokens {
        return Err(Status::invalid_argument("invalid native position shape"));
    }
    Ok(())
}

/// Refuses a decode manifest that is over `limits`, malformed, or bound to other than `expected`.
pub fn validate_manifest(
    manifest: &proto::PreparedDecodeInput,
    expected: &proto::InputBinding,
    limits: Limits,
) -> Result<(), Status> {
    validate_binding(expected)?;
    if manifest.encoded_len() > limits.manifest_bytes {
        return Err(Status::resource_exhausted(
            "managed manifest exceeds byte limit",
        ));
    }
    if manifest.version != VERSION || manifest.binding.as_ref() != Some(expected) {
        return Err(Status::invalid_argument(
            "managed manifest binding mismatch",
        ));
    }
    let allow_compact = expected.layout_contract == LAYOUT_COMPACT;
    if !allow_compact
        && (!manifest.unpadded_ids_le.is_empty()
            || manifest.derive_padded_ids
            || !manifest.mrope_runs_le.is_empty())
    {
        return Err(Status::invalid_argument(
            "compact managed manifest fields require layout contract v2",
        ));
    }
    if !manifest.unpadded_ids.is_empty() && !manifest.unpadded_ids_le.is_empty() {
        return Err(Status::invalid_argument(
            "ambiguous managed unpadded_ids encoding",
        ));
    }
    let count = if manifest.unpadded_ids_le.is_empty() {
        manifest.unpadded_ids.len()
    } else {
        if !manifest.unpadded_ids_le.len().is_multiple_of(4) {
            return Err(Status::invalid_argument(
                "invalid managed unpadded_ids_le byte length",
            ));
        }
        manifest.unpadded_ids_le.len() / 4
    };
    if manifest.derive_padded_ids && !manifest.padded_ids.is_empty() {
        return Err(Status::invalid_argument(
            "ambiguous managed padded_ids encoding",
        ));
    }
    if count == 0
        || count > limits.tokens
        || (!manifest.derive_padded_ids && manifest.padded_ids.len() != count)
        || manifest.images.is_empty()
        || manifest.images.len() > limits.images
        || (manifest.image_token_id == 0 && manifest.video_token_id == 0)
    {
        return Err(Status::invalid_argument("incomplete managed media layout"));
    }
    let mut last_end = None;
    let mut cursor = 0usize;
    let mut has_image = false;
    let mut has_video = false;
    for (occurrence, item) in manifest.images.iter().enumerate() {
        if item.occurrence as usize != occurrence
            || item.full_identity.len() != 32
            || item
                .processor_fingerprint
                .as_ref()
                .is_some_and(|value| value.is_empty() || value.len() > 1024)
            || item.pad_values.is_empty()
            // Native EPD may consume the grid into final M-RoPE and retain no grid.
            || !matches!(item.grid_thw.len(), 0 | 3)
            || item.grid_thw.contains(&0)
            || item.offsets.is_empty()
            || !(1..=3).contains(&item.native_format)
            || item.modality > 2
            || item.second_per_grid_ts.len() > 1024
            || item
                .second_per_grid_ts
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.0)
            || item
                .routing_label
                .as_ref()
                .is_some_and(|label| label.len() > 256)
        {
            return Err(Status::invalid_argument(
                "incomplete managed per-item identity/layout",
            ));
        }
        if item.modality == 2 {
            has_video = true;
        } else {
            has_image = true;
        }
        for offset in &item.offsets {
            let start = offset.start as usize;
            let end = offset.end as usize;
            if start > end || end >= count || last_end.is_some_and(|prev| start <= prev) {
                return Err(Status::invalid_argument("invalid managed media offset"));
            }
            if !manifest.derive_padded_ids && !padded_matches_unpadded(manifest, cursor..start) {
                return Err(Status::invalid_argument(
                    "managed padded_ids diverged from unpadded_ids outside media spans",
                ));
            }
            cursor = end + 1;
            last_end = Some(end);
        }
    }
    if !manifest.derive_padded_ids && !padded_matches_unpadded(manifest, cursor..count) {
        return Err(Status::invalid_argument(
            "managed padded_ids diverged from unpadded_ids outside media spans",
        ));
    }
    if (has_image && manifest.image_token_id == 0)
        || (has_video && manifest.video_token_id == 0 && manifest.image_token_id == 0)
    {
        return Err(Status::invalid_argument(
            "missing placeholder token id for managed media modality",
        ));
    }
    if manifest.mrope_positions.is_some() && !manifest.mrope_runs_le.is_empty() {
        return Err(Status::invalid_argument(
            "ambiguous native M-RoPE positions",
        ));
    }
    match (
        &manifest.mrope_positions,
        manifest.mrope_runs_le.is_empty(),
        &manifest.mrope_delta,
    ) {
        (Some(positions), true, Some(delta)) => {
            validate_integer_array(positions, limits.tokens.saturating_mul(3))?;
            if positions.shape != [3, count as u32] {
                return Err(Status::invalid_argument("invalid native position shape"));
            }
            validate_integer_array(delta, 1)?;
            if delta.values.len() != 1 {
                return Err(Status::invalid_argument("invalid native position delta"));
            }
        }
        (None, false, Some(delta)) => {
            validate_mrope_runs(&manifest.mrope_runs_le, count)?;
            validate_integer_array(delta, 1)?;
            if delta.values.len() != 1 {
                return Err(Status::invalid_argument("invalid native position delta"));
            }
        }
        (None, true, None) => {}
        _ => {
            return Err(Status::invalid_argument(
                "incomplete native M-RoPE positions",
            ))
        }
    }
    if let Some(types) = &manifest.token_types {
        validate_integer_array(types, limits.tokens)?;
        if types.values.len() != count {
            return Err(Status::invalid_argument("invalid native token types"));
        }
    }
    Ok(())
}

fn validate_integer_array(array: &proto::IntegerArray, max_elements: usize) -> Result<(), Status> {
    let elements = array
        .shape
        .iter()
        .try_fold(1usize, |n, &dim| n.checked_mul(dim as usize));
    if array.shape.len() > 3
        || elements != Some(array.values.len())
        || array.values.len() > max_elements
    {
        return Err(Status::invalid_argument(
            "invalid integer metadata shape/size",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod validate_span_tests;

#[cfg(test)]
mod tests {
    use super::{proto::*, *};
    use crate::sglang_proto::{MultimodalInputs, SamplingParams};

    fn sample_binding() -> InputBinding {
        InputBinding {
            prefill_rid: "req-p".into(),
            decode_rid: "req-d".into(),
            bootstrap: Some(Bootstrap {
                host: "10.0.0.1".into(),
                port: 8998,
                room: 42,
            }),
            layout_contract: LAYOUT.into(),
            processor_contract: "smg-image-grid-v1".into(),
            model_revision: "rev1".into(),
        }
    }

    fn sample_manifest(binding: &InputBinding) -> PreparedDecodeInput {
        PreparedDecodeInput {
            version: VERSION,
            binding: Some(binding.clone()),
            unpadded_ids: vec![1, 151_655, 151_655, 2],
            padded_ids: vec![1, 1_000_001, 1_000_001, 2],
            images: vec![ImageMetadata {
                occurrence: 0,
                full_identity: vec![7; 32],
                pad_values: vec![1_000_001],
                processor_fingerprint: None,
                offsets: vec![Offset { start: 1, end: 2 }],
                native_format: 1,
                grid_thw: vec![1, 2, 2],
                routing_label: None,
                native_hash: 0x0707_0707_0707_0707,
                modality: 1,
                second_per_grid_ts: Vec::new(),
            }],
            mrope_positions: Some(IntegerArray {
                shape: vec![3, 4],
                values: vec![0; 12],
            }),
            mrope_delta: Some(IntegerArray {
                shape: vec![1],
                values: vec![-1],
            }),
            token_types: None,
            image_token_id: 151_655,
            image_start_id: 0,
            image_end_id: 0,
            video_token_id: 0,
            ..Default::default()
        }
    }

    /// The pattern names every field of the message, so a field added to it stops the build here
    /// until the typed form follows.
    fn reads_alike(cap: &Capabilities, typed: &PreparedInputCapability) -> bool {
        let Capabilities {
            version,
            role,
            model_revision,
            processor_contract,
            layout_contract,
            embedding_dtype,
            kv_backend,
            embedding_backend,
            topology_contract,
            bootstrap_host,
            bootstrap_port,
            receive_endpoint,
            tp_size,
            ready,
            supported_layouts,
        } = cap;
        *version == typed.version
            && *role == typed.role
            && *model_revision == typed.model_revision
            && *processor_contract == typed.processor_contract
            && *layout_contract == typed.layout_contract
            && *embedding_dtype == typed.embedding_dtype
            && *kv_backend == typed.kv_backend
            && *embedding_backend == typed.embedding_backend
            && *topology_contract == typed.topology_contract
            && *bootstrap_host == typed.bootstrap_host
            && *bootstrap_port == typed.bootstrap_port
            && *receive_endpoint == typed.receive_endpoint
            && *tp_size == typed.tp_size
            && *ready == typed.ready
            && *supported_layouts == typed.supported_layouts
    }

    fn pair_rule(encoder: &Capabilities, worker: &Capabilities, role: &str) -> bool {
        let typed = |cap: &Capabilities| {
            PreparedInputCapability::parse(&serde_json::to_string(cap).unwrap()).unwrap()
        };
        let by_message = capabilities_compatible(encoder, worker, role);
        assert_eq!(
            by_message,
            typed(encoder).serves(&typed(worker), role),
            "the message and the typed form differ on the pair rule of a {role}"
        );
        by_message
    }

    fn capability(role: &str) -> Capabilities {
        normalized_capabilities(
            Capabilities {
                role: role.into(),
                model_revision: "revision-a".into(),
                processor_contract: "processor-a".into(),
                embedding_dtype: "float16".into(),
                kv_backend: "mooncake".into(),
                embedding_backend: "mooncake".into(),
                topology_contract: "single-host-tp1".into(),
                bootstrap_host: "10.0.0.8".into(),
                bootstrap_port: 8998,
                receive_endpoint: "10.0.0.9:5000".into(),
                tp_size: 1,
                ..Default::default()
            },
            true,
        )
    }

    #[test]
    fn a_capability_label_reads_alike_as_the_message_and_as_the_typed_form() {
        let mut texts: Vec<String> = ["encoder", "prefill", "decode"]
            .into_iter()
            .map(|role| serde_json::to_string(&capability(role)).unwrap())
            .collect();
        let mut compact_decode = capability("decode");
        compact_decode.supported_layouts = vec![LAYOUT.into(), LAYOUT_COMPACT.into()];
        texts.push(serde_json::to_string(&compact_decode).unwrap());
        texts.push(serde_json::to_string(&Capabilities::default()).unwrap());
        texts.extend(
            [
                "{}",
                r#" {"role":"prefill"} "#,
                r#"{"version":1,"role":"decode","tp_size":2,"topology_contract":"single-host-tp2"}"#,
                r#"{"role":"encoder","later":{"a":[1,2]},"ready":true}"#,
                r#"{"ready":true,"bootstrap_port":65535,"receive_endpoint":"h:1"}"#,
                r#"{"role":"prefill"}"#,
                r#"{"Role":"prefill","modelRevision":"r"}"#,
                "[]",
                r#"[1,"encoder"]"#,
                r#"[1,"encoder","r","p","l","d","k","e","t","h",1,"x",1,true]"#,
                r#"[1,"encoder","r","p","l","d","k","e","t","h",1,"x",1,true,0]"#,
                r#"["encoder",1]"#,
                r#"{"version":"1"}"#,
                r#"{"version":-1}"#,
                r#"{"version":1.5}"#,
                r#"{"version":4294967296}"#,
                r#"{"role":7}"#,
                r#"{"role":null}"#,
                r#"{"ready":"true"}"#,
                r#"{"tp_size":null}"#,
                r#"{"bootstrap_port":[1]}"#,
                r#"{"role":"prefill","role":"decode"}"#,
                r#"{"role":"prefill"} x"#,
                r#"{"role":"prefill""#,
                "",
                "null",
                "7",
                "true",
                r#""text""#,
            ]
            .map(String::from),
        );
        let mut held = 0;
        for text in &texts {
            let message: Option<Capabilities> = serde_json::from_str(text).ok();
            let typed = PreparedInputCapability::parse(text);
            assert_eq!(message.is_some(), typed.is_some(), "{text}");
            if let (Some(message), Some(typed)) = (&message, &typed) {
                assert!(reads_alike(message, typed), "{text}");
                assert_eq!(PreparedInputCapability::from(message), *typed, "{text}");
                assert_eq!(
                    PreparedInputCapability::from(message.clone()),
                    *typed,
                    "{text}"
                );
                assert_eq!(prepared_pairing_key(message), typed.pairing_key(), "{text}");
            }
            held += usize::from(typed.is_some());
        }
        assert!(
            held >= 10 && texts.len() - held >= 10,
            "{held} of {}",
            texts.len()
        );
    }

    #[test]
    fn the_pair_rule_refuses_each_fact_that_differs_between_an_encoder_and_a_worker() {
        type Change = fn(&mut Capabilities);
        let encoder = capability("encoder");
        assert!(pair_rule(&encoder, &capability("prefill"), "prefill"));
        assert!(pair_rule(&encoder, &capability("decode"), "decode"));
        assert!(!pair_rule(&encoder, &capability("prefill"), "decode"));
        assert!(!pair_rule(
            &capability("prefill"),
            &capability("prefill"),
            "prefill"
        ));

        let changes: [(&str, Change); 8] = [
            ("version", |c| {
                c.version = VERSION + 1;
            }),
            ("topology word", |c| {
                c.topology_contract = "single-host-tp2".into();
            }),
            ("rank count", |c| {
                c.tp_size = 3;
            }),
            ("model revision", |c| {
                c.model_revision = "revision-b".into();
            }),
            ("processor contract", |c| {
                c.processor_contract = "processor-b".into();
            }),
            ("layout", |c| {
                c.layout_contract = "another-layout".into();
            }),
            ("embedding type", |c| {
                c.embedding_dtype = "float32".into();
            }),
            ("embedding backend", |c| {
                c.embedding_backend = "zmq_to_scheduler".into();
            }),
        ];
        for (fact, change) in changes {
            for role in ["prefill", "decode"] {
                // A decode reads no embeddings: its embedding backend is free.
                let free = fact == "embedding backend" && role == "decode";
                let mut worker = capability(role);
                change(&mut worker);
                assert_eq!(
                    pair_rule(&encoder, &worker, role),
                    free,
                    "{fact} of a {role}"
                );
                let mut changed = capability("encoder");
                change(&mut changed);
                assert_eq!(
                    pair_rule(&changed, &capability(role), role),
                    free,
                    "{fact} of the encoder for a {role}"
                );
            }
        }

        let mut own = capability("prefill");
        own.kv_backend = "nixl".into();
        own.bootstrap_host = "10.0.0.9".into();
        own.bootstrap_port = 1;
        own.receive_endpoint = "10.0.0.9:2".into();
        own.ready = false;
        assert!(pair_rule(&encoder, &own, "prefill"));
    }

    #[test]
    fn prepared_pairing_key_matches_typed_capability_across_backends_and_layouts() {
        let mut mooncake_tp1 = capability("prefill");
        let mut mooncake_tp4 = capability("decode");
        mooncake_tp4.tp_size = 4;
        mooncake_tp4.topology_contract = "single-host-tp4".into();
        mooncake_tp4.supported_layouts = vec![LAYOUT.into(), LAYOUT_COMPACT.into()];
        assert_eq!(
            prepared_pairing_key(&mooncake_tp1),
            prepared_pairing_key(&mooncake_tp4)
        );
        assert_eq!(
            prepared_pairing_key(&mooncake_tp1),
            PreparedInputCapability::from(&mooncake_tp1).pairing_key()
        );

        mooncake_tp1.kv_backend = "nixl".into();
        mooncake_tp4.kv_backend = "nixl".into();
        assert_ne!(
            prepared_pairing_key(&mooncake_tp1),
            prepared_pairing_key(&mooncake_tp4)
        );
        assert_eq!(
            prepared_pairing_key(&mooncake_tp4),
            PreparedInputCapability::from(&mooncake_tp4).pairing_key()
        );
    }

    #[test]
    fn manifest_validates_with_and_without_mrope_and_rejects_bad_bounds() {
        let binding = sample_binding();
        let mut manifest = sample_manifest(&binding);
        validate_manifest(&manifest, &binding, Limits::default()).unwrap();

        manifest.mrope_positions = None;
        manifest.mrope_delta = None;
        manifest.images[0].grid_thw.clear();
        validate_manifest(&manifest, &binding, Limits::default()).unwrap();

        manifest.mrope_positions = Some(IntegerArray {
            shape: vec![3, 4],
            values: vec![0; 12],
        });
        assert!(validate_manifest(&manifest, &binding, Limits::default()).is_err());

        let mut bad = sample_manifest(&binding);
        bad.images[0].offsets = vec![Offset { start: 2, end: 1 }];
        assert!(validate_manifest(&bad, &binding, Limits::default()).is_err());
    }

    #[test]
    fn manifest_validates_videos_over_32_items_and_rejects_invalid_video_fields() {
        let binding = sample_binding();
        let mut video = sample_manifest(&binding);
        video.image_token_id = 0;
        video.video_token_id = 151_656;
        video.images[0].modality = 2;
        video.images[0].second_per_grid_ts = vec![1.0, 1.0];
        validate_manifest(&video, &binding, Limits::default()).unwrap();

        let mut bad_mod = video.clone();
        bad_mod.images[0].modality = 3;
        assert!(validate_manifest(&bad_mod, &binding, Limits::default()).is_err());

        for bad_ts in [vec![0.0], vec![-1.0], vec![f32::NAN], vec![f32::INFINITY]] {
            let mut bad_video = video.clone();
            bad_video.images[0].second_per_grid_ts = bad_ts;
            assert!(validate_manifest(&bad_video, &binding, Limits::default()).is_err());
        }

        let mut many = sample_manifest(&binding);
        many.unpadded_ids = vec![151_655; 64];
        many.padded_ids = vec![1_000_001; 64];
        many.images = (0..64u32)
            .map(|idx| ImageMetadata {
                occurrence: idx,
                offsets: vec![Offset {
                    start: idx,
                    end: idx,
                }],
                ..many.images[0].clone()
            })
            .collect();
        many.mrope_positions = None;
        many.mrope_delta = None;
        validate_manifest(&many, &binding, Limits::default()).unwrap();

        let mut mutated_prefix = sample_manifest(&binding);
        mutated_prefix.padded_ids[0] = 999_999;
        assert!(validate_manifest(&mutated_prefix, &binding, Limits::default()).is_err());

        let mut mutated_suffix = sample_manifest(&binding);
        let last_idx = mutated_suffix.padded_ids.len() - 1;
        mutated_suffix.padded_ids[last_idx] = 999_999;
        assert!(validate_manifest(&mutated_suffix, &binding, Limits::default()).is_err());
    }

    fn assert_laid_bytes(media: &[PreparedMedia], control: &[u8], parts: &[&[u8]]) {
        let (_, named) = assert_laid_bytes_on(&["10.0.0.9:5000"], media, control, parts);
        assert!(named.iter().all(|encoder| *encoder == 0));
    }

    fn assert_laid_bytes_on(
        encoders: &[&str],
        media: &[PreparedMedia],
        control: &[u8],
        parts: &[&[u8]],
    ) -> (PrefillStart, Vec<usize>) {
        let attempt = PreparedAttempt {
            prefill_rid: "attempt-p",
            decode_rid: "attempt-d",
            timeout: Duration::from_millis(1_500),
            rendezvous: DisaggregatedParams {
                bootstrap_host: "prefill.service".into(),
                bootstrap_port: 8998,
                bootstrap_room: 17,
            },
            model_revision: "weights".into(),
            processor_contract: "qwen3-vl".into(),
            prefill_host: "10.0.0.8",
            encoder_receive_endpoints: encoders
                .iter()
                .map(|endpoint| (*endpoint).to_owned())
                .collect(),
        };
        let mut generation = GenerateRequest {
            request_id: "client".into(),
            mm_inputs: Some(Default::default()),
            extra_mm_inputs: vec![Default::default()],
            ..Default::default()
        };
        let sent = attempt.lay_on(&mut generation, media.iter().cloned());
        assert_eq!(generation.request_id, "client");
        assert!(generation.mm_inputs.is_none() && generation.extra_mm_inputs.is_empty());
        assert_eq!(generation.prepared_control, control);
        let laid = PrefillStart::decode(control).unwrap();
        validate_binding(laid.binding.as_ref().unwrap()).unwrap();
        let named = sent.iter().map(|part| part.encoder).collect();
        let sent: Vec<Vec<u8>> = sent
            .iter()
            .map(|part| part.request.encode_to_vec())
            .collect();
        assert_eq!(sent, parts);
        (laid, named)
    }

    type PartRow = (usize, String, Vec<String>, u32, u32, Vec<String>);

    #[test]
    fn an_attempt_with_no_encoder_endpoint_or_no_media_lays_nothing_on_its_generation() {
        let image = PreparedMedia::Image {
            url: "a".into(),
            detail: None,
        };
        for (encoder_receive_endpoints, media) in [
            (Vec::new(), vec![image]),
            (vec!["e0:5000".to_owned()], Vec::new()),
        ] {
            let attempt = PreparedAttempt {
                prefill_rid: "attempt-p",
                decode_rid: "attempt-d",
                timeout: Duration::from_millis(1_500),
                rendezvous: DisaggregatedParams {
                    bootstrap_host: "prefill.service".into(),
                    bootstrap_port: 8998,
                    bootstrap_room: 17,
                },
                model_revision: "weights".into(),
                processor_contract: "processor".into(),
                prefill_host: "10.0.0.8",
                encoder_receive_endpoints,
            };
            let mut generation = GenerateRequest {
                request_id: "client".into(),
                mm_inputs: Some(Default::default()),
                extra_mm_inputs: vec![Default::default()],
                ..Default::default()
            };
            let before = generation.clone();
            let parts = attempt.lay_on(&mut generation, media);
            assert!(parts.is_empty());
            assert_eq!(generation, before);
        }
    }

    fn laid_parts(encoders: usize, media: Vec<PreparedMedia>) -> (PrefillStart, Vec<PartRow>) {
        let attempt = PreparedAttempt {
            prefill_rid: "attempt-p",
            decode_rid: "attempt-d",
            timeout: Duration::from_millis(1_500),
            rendezvous: DisaggregatedParams {
                bootstrap_host: "prefill.service".into(),
                bootstrap_port: 8998,
                bootstrap_room: 17,
            },
            model_revision: "weights".into(),
            processor_contract: "qwen3-vl".into(),
            prefill_host: "10.0.0.8",
            encoder_receive_endpoints: (0..encoders)
                .map(|index| format!("e{index}:5000"))
                .collect(),
        };
        let mut generation = GenerateRequest::default();
        let parts = attempt
            .lay_on(&mut generation, media)
            .into_iter()
            .map(|part| {
                (
                    part.encoder,
                    part.request.modality,
                    part.request.mm_items,
                    part.request.part_idx,
                    part.request.num_parts,
                    part.request
                        .item_options
                        .into_iter()
                        .map(|option| option.detail)
                        .collect(),
                )
            })
            .collect();
        let control = PrefillStart::decode(generation.prepared_control.as_slice()).unwrap();
        (control, parts)
    }

    #[test]
    fn an_attempt_over_several_encoders_splits_each_modality_in_their_order() {
        let image = |url: &str, detail| PreparedMedia::Image {
            url: url.to_owned(),
            detail,
        };
        let video = |url: &str, detail| PreparedMedia::Video {
            url: url.to_owned(),
            detail,
        };
        let words = |items: &[&str]| {
            items
                .iter()
                .map(|item| (*item).to_owned())
                .collect::<Vec<_>>()
        };

        let (control, parts) = laid_parts(
            3,
            vec![
                image("a", Some(PreparedDetail::Low)),
                image("b", None),
                video("v", None),
                image("c", None),
                image("d", None),
            ],
        );
        assert_eq!(
            parts,
            [
                (
                    0,
                    "image".to_owned(),
                    words(&["a", "b"]),
                    0,
                    4,
                    words(&["low", ""])
                ),
                (1, "image".to_owned(), words(&["c"]), 1, 4, vec![]),
                (2, "image".to_owned(), words(&["d"]), 2, 4, vec![]),
                (0, "video".to_owned(), words(&["v"]), 3, 4, vec![]),
            ]
        );
        assert_eq!(control.encoder_receive_endpoint, "e0:5000");
        assert_eq!((control.image_count, control.video_count), (4, 1));
        assert_eq!(
            control.encoder_receive_endpoints,
            ["e0:5000", "e1:5000", "e2:5000"]
        );
        assert_eq!(control.encoder_image_counts, [2, 1, 1]);
        assert_eq!(control.encoder_video_counts, [1, 0, 0]);

        let (control, parts) = laid_parts(3, vec![video("v", None), image("a", None)]);
        assert_eq!(
            parts,
            [
                (0, "image".to_owned(), words(&["a"]), 0, 2, vec![]),
                (1, "video".to_owned(), words(&["v"]), 1, 2, vec![]),
            ]
        );
        assert_eq!(control.encoder_receive_endpoints, ["e0:5000", "e1:5000"]);
        assert_eq!(control.encoder_image_counts, [1, 0]);
        assert_eq!(control.encoder_video_counts, [0, 1]);

        let (control, parts) = laid_parts(
            2,
            vec![
                video("v", Some(PreparedDetail::High)),
                video("w", Some(PreparedDetail::Auto)),
            ],
        );
        assert_eq!(
            parts,
            [
                (0, "video".to_owned(), words(&["v"]), 0, 2, words(&["high"])),
                (1, "video".to_owned(), words(&["w"]), 1, 2, vec![]),
            ]
        );
        assert_eq!(control.encoder_receive_endpoints, ["e0:5000", "e1:5000"]);
        assert!(control.encoder_image_counts.is_empty());
        assert_eq!(control.encoder_video_counts, [1, 1]);

        let (control, parts) = laid_parts(
            1,
            vec![video("v", Some(PreparedDetail::Low)), video("w", None)],
        );
        assert_eq!(
            parts,
            [(
                0,
                "video".to_owned(),
                words(&["v", "w"]),
                0,
                1,
                words(&["low", ""])
            )]
        );
        assert_eq!((control.image_count, control.video_count), (0, 2));

        let (control, parts) = laid_parts(3, vec![image("a", Some(PreparedDetail::High))]);
        assert_eq!(
            parts,
            [(0, "image".to_owned(), words(&["a"]), 0, 1, words(&["high"]))]
        );
        assert_eq!(control.encoder_receive_endpoint, "e0:5000");
        assert!(control.encoder_receive_endpoints.is_empty());
        assert!(control.encoder_image_counts.is_empty() && control.encoder_video_counts.is_empty());
    }

    #[test]
    fn an_attempt_lays_its_control_and_its_encode_requests_to_the_byte() {
        const A: &str = "https://example.test/a.png";
        const C: &str = "https://example.test/c.png";
        const D: &str = "data:image/png;base64,AAAA";
        const V: &str = "https://example.test/v.mp4";
        let image = |url: &str, detail| PreparedMedia::Image {
            url: url.to_owned(),
            detail,
        };
        let video = |url: &str| PreparedMedia::Video {
            url: url.to_owned(),
            detail: None,
        };
        assert_laid_bytes(
            &[
                image(A, Some(PreparedDetail::Low)),
                video(V),
                image(D, Some(PreparedDetail::Auto)),
                image(C, None),
            ],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:5000(\x030\x01",
            &[
                b"\x0a\x1ahttps://example.test/a.png\x0a\x1adata:image/png;base64,AAAA\x0a\x1ahttps://example.test/c.png\x12\x16attempt-p_local_part_0\x18\x02*\x0810.0.0.8:\x05\x0a\x03low:\x06\x0a\x04auto:\x00B\x05image",
                b"\x0a\x1ahttps://example.test/v.mp4\x12\x16attempt-p_local_part_1\x18\x02 \x01*\x0810.0.0.8B\x05video",
            ],
        );
        assert_laid_bytes(
            &[image(D, Some(PreparedDetail::Auto)), image(C, None)],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:5000(\x02",
            &[
                b"\x0a\x1adata:image/png;base64,AAAA\x0a\x1ahttps://example.test/c.png\x12\x16attempt-p_local_part_0\x18\x01*\x0810.0.0.8B\x05image",
            ],
        );
        assert_laid_bytes(
            &[video(V)],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:50000\x01",
            &[
                b"\x0a\x1ahttps://example.test/v.mp4\x12\x16attempt-p_local_part_0\x18\x01*\x0810.0.0.8B\x05video",
            ],
        );
        assert_laid_bytes(
            &[image(A, Some(PreparedDetail::High))],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:5000(\x01",
            &[
                b"\x0a\x1ahttps://example.test/a.png\x12\x16attempt-p_local_part_0\x18\x01*\x0810.0.0.8:\x06\x0a\x04highB\x05image",
            ],
        );
    }

    #[test]
    fn an_attempt_over_several_encoders_lays_its_control_and_its_encode_requests_to_the_byte() {
        let image = |url: &str, detail| PreparedMedia::Image {
            url: url.to_owned(),
            detail,
        };
        let (control, named) = assert_laid_bytes_on(
            &["10.0.0.9:5000", "10.0.0.10:5000", "10.0.0.11:5000"],
            &[
                image("https://example.test/a.png", Some(PreparedDetail::Low)),
                PreparedMedia::Video {
                    url: "https://example.test/v.mp4".to_owned(),
                    detail: None,
                },
                image("data:image/png;base64,AAAA", Some(PreparedDetail::Auto)),
                image("https://example.test/c.png", None),
                image("https://example.test/b.png", None),
            ],
            b"\x08\x01\x10\xdc\x0b\x1a\x5c\x0a\x09attempt-p\x12\x09attempt-d\x1a\x16\x0a\x0fprefill.service\x10\xa6F\x18\x11\x22\x19sglang_native_manifest_v1*\x08qwen3-vl2\x07weights\x22\x0d10.0.0.9:5000(\x040\x01:\x0d10.0.0.9:5000:\x0e10.0.0.10:5000:\x0e10.0.0.11:5000B\x03\x02\x01\x01J\x03\x01\x00\x00",
            &[
                b"\x0a\x1ahttps://example.test/a.png\x0a\x1adata:image/png;base64,AAAA\x12\x16attempt-p_local_part_0\x18\x04*\x0810.0.0.8:\x05\x0a\x03low:\x06\x0a\x04autoB\x05image",
                b"\x0a\x1ahttps://example.test/c.png\x12\x16attempt-p_local_part_1\x18\x04 \x01*\x0810.0.0.8B\x05image",
                b"\x0a\x1ahttps://example.test/b.png\x12\x16attempt-p_local_part_2\x18\x04 \x02*\x0810.0.0.8B\x05image",
                b"\x0a\x1ahttps://example.test/v.mp4\x12\x16attempt-p_local_part_3\x18\x04 \x03*\x0810.0.0.8B\x05video",
            ],
        );
        assert_eq!(named, [0, 1, 2, 0]);
        assert_eq!(control.encoder_receive_endpoint, "10.0.0.9:5000");
        assert_eq!((control.image_count, control.video_count), (4, 1));
        assert_eq!(
            control.encoder_receive_endpoints,
            ["10.0.0.9:5000", "10.0.0.10:5000", "10.0.0.11:5000"]
        );
        assert_eq!(control.encoder_image_counts, [2, 1, 1]);
        assert_eq!(control.encoder_video_counts, [1, 0, 0]);
    }

    #[test]
    fn an_encode_plan_passes_only_where_it_is_whole() {
        let single = |endpoint: &str, images: u32, videos: u32| PrefillStart {
            encoder_receive_endpoint: endpoint.into(),
            image_count: images,
            video_count: videos,
            ..Default::default()
        };
        let split =
            |images: u32, image_counts: &[u32], videos: u32, video_counts: &[u32]| PrefillStart {
                encoder_receive_endpoints: vec!["a:5000".into(), "b:5000".into()],
                image_count: images,
                video_count: videos,
                encoder_image_counts: image_counts.to_vec(),
                encoder_video_counts: video_counts.to_vec(),
                ..Default::default()
            };
        for (what, whole) in [
            ("no media and no endpoint", single("", 0, 0)),
            ("one endpoint and its media", single("a:5000", 2, 1)),
            ("images split over two encoders", split(3, &[2, 1], 0, &[])),
            ("one modality an encoder", split(1, &[1, 0], 1, &[0, 1])),
        ] {
            assert!(validate_encode_plan(&whole).is_ok(), "{what}: {whole:?}");
        }
        let mut lone_list = single("a:5000", 1, 0);
        lone_list.encoder_image_counts = vec![1];
        let mut empty_endpoint = split(2, &[1, 1], 0, &[]);
        empty_endpoint.encoder_receive_endpoints[1].clear();
        for (what, refused) in [
            ("media and no endpoint", single("", 1, 0)),
            ("a count list and no endpoint list", lone_list),
            ("an endpoint list and no media", split(0, &[], 0, &[])),
            ("more encoders than items", split(1, &[1, 0], 0, &[])),
            ("an empty endpoint in the list", empty_endpoint),
            (
                "a list for a modality with no item",
                split(2, &[1, 1], 0, &[0, 0]),
            ),
            ("a list of another length", split(2, &[2], 0, &[])),
            ("a list of another sum", split(3, &[1, 1], 0, &[])),
            ("a sum past the integer", split(2, &[u32::MAX, 3], 0, &[])),
            ("an encoder with no item", split(2, &[2, 0], 0, &[])),
        ] {
            let status = validate_encode_plan(&refused).expect_err(what);
            assert_eq!(
                (status.code(), status.message()),
                (tonic::Code::InvalidArgument, "invalid prepared encode plan"),
                "{what}: {refused:?}"
            );
        }
    }

    #[test]
    fn a_prepared_request_passes_only_where_the_road_carries_it() {
        let whole = || GenerateRequest {
            sampling_params: Some(SamplingParams::default()),
            ..Default::default()
        };
        let sequences = |n: u32| GenerateRequest {
            sampling_params: Some(SamplingParams {
                n,
                ..Default::default()
            }),
            ..Default::default()
        };
        for (what, passed) in [
            ("no count of sequences", whole()),
            ("one sequence", sequences(1)),
        ] {
            assert!(validate_prepared_request(&passed).is_ok(), "{what}");
        }
        for (what, refused) in [
            (
                "raw media",
                GenerateRequest {
                    mm_inputs: Some(Box::default()),
                    ..whole()
                },
            ),
            (
                "extra media",
                GenerateRequest {
                    extra_mm_inputs: vec![MultimodalInputs::default()],
                    ..whole()
                },
            ),
            (
                "input embeddings",
                GenerateRequest {
                    input_embeds: vec![0.5],
                    ..whole()
                },
            ),
            (
                "a media identity",
                GenerateRequest {
                    media_identity: Some(Box::default()),
                    ..whole()
                },
            ),
            ("no sampling parameters", GenerateRequest::default()),
            ("two sequences", sequences(2)),
            (
                "a LoRA name",
                GenerateRequest {
                    lora_id: "adapter".into(),
                    ..whole()
                },
            ),
            (
                "hidden states asked",
                GenerateRequest {
                    return_hidden_states: true,
                    ..whole()
                },
            ),
        ] {
            let status = validate_prepared_request(&refused).expect_err(what);
            assert_eq!(
                (status.code(), status.message()),
                (
                    tonic::Code::InvalidArgument,
                    "prepared inputs require n=1 without raw media, LoRA or hidden states"
                ),
                "{what}"
            );
        }
    }

    #[test]
    fn every_plan_an_attempt_lays_is_whole() {
        let image = || PreparedMedia::Image {
            url: "image".into(),
            detail: None,
        };
        let video = || PreparedMedia::Video {
            url: "video".into(),
            detail: None,
        };
        for encoders in 1..=3 {
            for media in [
                vec![image()],
                vec![video(), video()],
                vec![image(), video(), image(), image()],
            ] {
                let (control, _) = laid_parts(encoders, media);
                assert!(
                    validate_encode_plan(&control).is_ok(),
                    "{encoders} encoders: {control:?}"
                );
            }
        }
    }

    #[test]
    fn validate_manifest_accepts_deepseek_v41_without_grid_or_mrope() {
        let binding = sample_binding();
        let manifest = PreparedDecodeInput {
            version: VERSION,
            binding: Some(binding.clone()),
            unpadded_ids: vec![1, 129_264, 129_264, 129_264, 129_264, 2],
            padded_ids: vec![1, 1_000_001, 1_000_001, 1_000_001, 1_000_001, 2],
            images: vec![ImageMetadata {
                occurrence: 0,
                full_identity: vec![7; 32],
                pad_values: vec![1_000_001],
                processor_fingerprint: None,
                offsets: vec![Offset { start: 1, end: 4 }],
                native_format: 1,
                grid_thw: Vec::new(),
                routing_label: None,
                native_hash: 42,
                modality: 1,
                second_per_grid_ts: Vec::new(),
            }],
            mrope_positions: None,
            mrope_delta: None,
            token_types: None,
            image_token_id: 129_264,
            image_start_id: 0,
            image_end_id: 0,
            video_token_id: 0,
            ..Default::default()
        };
        assert!(validate_manifest(&manifest, &binding, Limits::default()).is_ok());
    }

    #[test]
    fn compact_manifest_encoding_validates_and_rejects_malformed_variants() {
        let mut binding = sample_binding();
        binding.layout_contract = LAYOUT_COMPACT.into();
        let limits = Limits::default();
        let pack_u32_le =
            |vals: &[u32]| -> Vec<u8> { vals.iter().flat_map(|v| v.to_le_bytes()).collect() };
        let pack_runs_le = |runs: &[[i64; 7]]| -> Vec<u8> {
            runs.iter()
                .flat_map(|r| r.iter().flat_map(|v| v.to_le_bytes()))
                .collect()
        };

        let mut compact = sample_manifest(&binding);
        let expected_unpadded = compact.unpadded_ids.clone();
        compact.unpadded_ids.clear();
        compact.unpadded_ids_le = pack_u32_le(&expected_unpadded);
        compact.padded_ids.clear();
        compact.derive_padded_ids = true;
        compact.mrope_positions = None;
        compact.mrope_runs_le = pack_runs_le(&[[2, 0, 0, 0, 1, 1, 1], [2, 2, 2, 2, 0, 0, 1]]);
        assert!(validate_manifest(&compact, &binding, limits).is_ok());

        // Legacy v1 binding refuses any compact field, preventing silent downgrade bugs.
        let legacy_binding = sample_binding();
        let mut compact_on_v1 = compact.clone();
        compact_on_v1.binding = Some(legacy_binding.clone());
        assert_eq!(
            validate_manifest(&compact_on_v1, &legacy_binding, limits)
                .unwrap_err()
                .message(),
            "compact managed manifest fields require layout contract v2"
        );
        // Legacy v1 manifest stays valid under both v1 and v2 bindings.
        assert!(
            validate_manifest(&sample_manifest(&legacy_binding), &legacy_binding, limits).is_ok()
        );
        assert!(validate_manifest(&sample_manifest(&binding), &binding, limits).is_ok());

        let mut copied = vec![999];
        copy_unpadded_ids_into(&compact, &mut copied);
        assert_eq!(copied, expected_unpadded);

        // Hybrid compact unpadded_ids_le with explicit padded_ids still checks outside-media tokens.
        let mut hybrid = compact.clone();
        hybrid.derive_padded_ids = false;
        hybrid.padded_ids = vec![1, 1_000_001, 1_000_001, 2];
        assert!(validate_manifest(&hybrid, &binding, limits).is_ok());
        hybrid.padded_ids[3] = 999;
        assert_eq!(
            validate_manifest(&hybrid, &binding, limits)
                .unwrap_err()
                .message(),
            "managed padded_ids diverged from unpadded_ids outside media spans"
        );

        let mut both_ids = compact.clone();
        both_ids.unpadded_ids = expected_unpadded;
        assert_eq!(
            validate_manifest(&both_ids, &binding, limits)
                .unwrap_err()
                .message(),
            "ambiguous managed unpadded_ids encoding"
        );

        let mut bad_le_len = compact.clone();
        bad_le_len.unpadded_ids_le.push(1);
        assert_eq!(
            validate_manifest(&bad_le_len, &binding, limits)
                .unwrap_err()
                .message(),
            "invalid managed unpadded_ids_le byte length"
        );

        let mut both_padded = compact.clone();
        both_padded.padded_ids = vec![1, 1_000_001, 1_000_001, 2];
        assert_eq!(
            validate_manifest(&both_padded, &binding, limits)
                .unwrap_err()
                .message(),
            "ambiguous managed padded_ids encoding"
        );

        let mut both_mrope = compact.clone();
        both_mrope.mrope_positions = Some(IntegerArray {
            shape: vec![3, 4],
            values: vec![0; 12],
        });
        assert_eq!(
            validate_manifest(&both_mrope, &binding, limits)
                .unwrap_err()
                .message(),
            "ambiguous native M-RoPE positions"
        );

        let mut bad_run_bytes = compact.clone();
        bad_run_bytes.mrope_runs_le.push(0);
        assert_eq!(
            validate_manifest(&bad_run_bytes, &binding, limits)
                .unwrap_err()
                .message(),
            "invalid native M-RoPE run bytes"
        );

        let mut too_many_runs = compact.clone();
        too_many_runs.mrope_runs_le = pack_runs_le(&[[1, 0, 0, 0, 0, 0, 0]; 5]);
        assert_eq!(
            validate_manifest(&too_many_runs, &binding, limits)
                .unwrap_err()
                .message(),
            "native M-RoPE run count exceeds token bound"
        );

        let mut non_positive_run = compact.clone();
        non_positive_run.mrope_runs_le = pack_runs_le(&[[0, 0, 0, 0, 0, 0, 0]]);
        assert_eq!(
            validate_manifest(&non_positive_run, &binding, limits)
                .unwrap_err()
                .message(),
            "non-positive native M-RoPE run"
        );

        let mut wrong_run_sum = compact.clone();
        wrong_run_sum.mrope_runs_le = pack_runs_le(&[[3, 0, 0, 0, 1, 1, 1]]);
        assert_eq!(
            validate_manifest(&wrong_run_sum, &binding, limits)
                .unwrap_err()
                .message(),
            "invalid native position shape"
        );

        let mut len_overflow_run = compact.clone();
        len_overflow_run.mrope_runs_le =
            pack_runs_le(&[[i64::MAX, 0, 0, 0, 0, 0, 0], [i64::MAX, 0, 0, 0, 0, 0, 0]]);
        assert_eq!(
            validate_manifest(&len_overflow_run, &binding, limits)
                .unwrap_err()
                .message(),
            "invalid native position shape"
        );

        let mut overflow_run = compact.clone();
        overflow_run.mrope_runs_le = pack_runs_le(&[[4, i64::MAX - 1, 0, 0, 2, 1, 1]]);
        assert_eq!(
            validate_manifest(&overflow_run, &binding, limits)
                .unwrap_err()
                .message(),
            "native M-RoPE run position overflow"
        );

        let mut missing_delta = compact;
        missing_delta.mrope_delta = None;
        assert_eq!(
            validate_manifest(&missing_delta, &binding, limits)
                .unwrap_err()
                .message(),
            "incomplete native M-RoPE positions"
        );
    }
}
