//! Strict, versioned managed EPD control contract; independent of MediaIdentity v1.

use std::time::Duration;

use prost::Message;
use smg_worker::pd::prepared_input;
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
/// Layout contract identifier exchanged between managed E, P, and D workers.
pub const LAYOUT: &str = prepared_input::LAYOUT;

/// Limits apply before allocation/submission and never enable new modalities.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    pub manifest_bytes: usize,
    pub local_control_bytes: usize,
    pub tokens: usize,
    pub images: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            manifest_bytes: 32 * 1024 * 1024,
            // Match the normal encoder control allowance (256 MiB) when
            // local-encode fallback carries `data:` media payloads in `PrefillStart`.
            local_control_bytes: 256 * 1024 * 1024,
            tokens: 1_048_576,
            images: 1024,
        }
    }
}

/// Zero-allocation check for supported single-host TP topologies.
pub fn is_valid_topology(tp_size: u32, topology_contract: &str) -> bool {
    prepared_input::is_valid_topology(tp_size, topology_contract)
}

/// Stamp the shared wire version, layout contract, and readiness onto capabilities.
pub fn normalized_capabilities(mut cap: proto::Capabilities, ready: bool) -> proto::Capabilities {
    cap.version = VERSION;
    cap.layout_contract = LAYOUT.into();
    cap.ready = ready;
    cap.local_encode_fallback &= cap.role == "prefill";
    cap
}

/// Validate worker-advertised managed capability fields before startup.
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

/// Common contract equality checked across E→P, E→D, and P→D local encode.
fn capabilities_contracts_align(a: &proto::Capabilities, b: &proto::Capabilities) -> bool {
    a.version == VERSION
        && b.version == VERSION
        && is_valid_topology(a.tp_size, &a.topology_contract)
        && is_valid_topology(b.tp_size, &b.topology_contract)
        && a.model_revision == b.model_revision
        && a.processor_contract == b.processor_contract
        && a.layout_contract == LAYOUT
        && b.layout_contract == LAYOUT
        && a.embedding_dtype == b.embedding_dtype
}

/// Check contract compatibility between an encoder and a prefill/decode worker.
pub fn capabilities_compatible(
    encoder: &proto::Capabilities,
    worker: &proto::Capabilities,
    expected_worker_role: &str,
) -> bool {
    encoder.role == "encoder"
        && worker.role == expected_worker_role
        && capabilities_contracts_align(encoder, worker)
        && (worker.role == "decode" || encoder.embedding_backend == worker.embedding_backend)
}

/// Check contract compatibility for prefill-local vision encoding fallback to a decode worker.
pub fn capabilities_local_encode_compatible(
    prefill: &proto::Capabilities,
    decode: &proto::Capabilities,
) -> bool {
    prefill.role == "prefill"
        && prefill.local_encode_fallback
        && decode.role == "decode"
        && capabilities_contracts_align(prefill, decode)
        && prefill.kv_backend == decode.kv_backend
}

/// Stable PD pairing key so managed and unmanaged workers never mix even when pairing is off.
pub fn prepared_pairing_key(cap: &proto::Capabilities) -> String {
    let topology = if cap.kv_backend == "mooncake" {
        "single-host"
    } else {
        cap.topology_contract.as_str()
    };
    serde_json::to_string(&(
        &cap.model_revision,
        &cap.processor_contract,
        &cap.layout_contract,
        &cap.embedding_dtype,
        &cap.kv_backend,
        topology,
    ))
    .unwrap_or_default()
}

/// Detail hint an image or video item of a prepared request named.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PreparedDetail {
    /// Written `low`.
    Low,
    /// Written `high`.
    High,
    /// Written `auto`.
    Auto,
}

impl PreparedDetail {
    /// The word an item option carries for this hint.
    fn word(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Auto => "auto",
        }
    }
}

/// Build positional `ImageOption` entries for a chunk of items, emitting options
/// only when at least one item in the chunk specifies `low` or `high`.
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
    /// An image and the detail hint its request named, if any.
    Image {
        /// Address of the image.
        url: String,
        /// Detail hint the request named for it.
        detail: Option<PreparedDetail>,
    },
    /// A video and the detail hint its request named, if any.
    Video {
        /// Address of the video.
        url: String,
        /// Detail hint the request named for it.
        detail: Option<PreparedDetail>,
    },
}

/// One attempt of a prepared request before its wire messages are built: what
/// the gateway chose (the ids of the two requests, the time left, the
/// rendezvous of the selected prefill and decode pair) and what the selected
/// workers declared (the model revision, the processor contract and the
/// bootstrap host of the prefill worker, the receive endpoint of each selected
/// encoder).
/// It is not non-exhaustive: its caller builds it by a literal.
#[derive(Debug, Clone)]
pub struct PreparedAttempt<'a> {
    /// Id of the attempt's prefill request.
    pub prefill_rid: &'a str,
    /// Id of the attempt's decode request.
    pub decode_rid: &'a str,
    /// Time left of the handoff, written in whole milliseconds.
    pub timeout: Duration,
    /// Rendezvous the prefill and the decode request share.
    pub rendezvous: DisaggregatedParams,
    /// Model revision the prefill worker declared.
    pub model_revision: String,
    /// Processor contract the prefill worker declared.
    pub processor_contract: String,
    /// Bootstrap host the prefill worker declared: where the encoder ships.
    pub prefill_host: &'a str,
    /// Receive endpoint each selected encoder declared, in the order the
    /// encoders were selected, each encoder once.
    pub encoder_receive_endpoints: Vec<String>,
}

/// One encode request of a prepared request and the selected encoder it goes
/// to.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct PreparedPart {
    /// Index of the encoder in
    /// [`PreparedAttempt::encoder_receive_endpoints`].
    pub encoder: usize,
    /// Encode request of the part.
    pub request: EncodeRequest,
}

/// A selected encoder that takes at least one item of a prepared request.
struct ActiveEncoder<'a> {
    index: usize,
    endpoint: &'a str,
    images: usize,
    videos: usize,
}

/// Balanced contiguous chunk lengths summing to `num_items` across `num_chunks` parts.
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
    /// Construct the shared SGLang Managed EPD `InputBinding` for this attempt.
    fn build_binding(&self) -> proto::InputBinding {
        proto::InputBinding {
            prefill_rid: self.prefill_rid.to_owned(),
            decode_rid: self.decode_rid.to_owned(),
            bootstrap: Some(proto::Bootstrap {
                host: self.rendezvous.bootstrap_host.clone(),
                port: self.rendezvous.bootstrap_port as u32,
                room: i64::from(self.rendezvous.bootstrap_room),
            }),
            model_revision: self.model_revision.clone(),
            processor_contract: self.processor_contract.clone(),
            layout_contract: LAYOUT.into(),
        }
    }

    /// Lay a prefill-local encode fallback attempt onto `generation`.
    ///
    /// Preserves all prompt-order media items and `detail` hints inside
    /// `PrefillStart` so the Managed Prefill worker runs multimodal preprocessing
    /// and local ViT encoding while still exporting `PreparedDecodeInput` to Decode.
    pub fn lay_on_local(
        self,
        generation: &mut GenerateRequest,
        media: impl IntoIterator<Item = PreparedMedia>,
    ) {
        let mut local_media_items = Vec::new();
        let mut image_count = 0u32;
        let mut video_count = 0u32;
        for item in media {
            match item {
                PreparedMedia::Image { url, detail } => {
                    image_count = image_count.saturating_add(1);
                    local_media_items.push(proto::LocalMediaItem {
                        url,
                        modality: "image".into(),
                        detail: detail.map(|d| d.word().to_owned()),
                    });
                }
                PreparedMedia::Video { url, detail } => {
                    video_count = video_count.saturating_add(1);
                    local_media_items.push(proto::LocalMediaItem {
                        url,
                        modality: "video".into(),
                        detail: detail.map(|d| d.word().to_owned()),
                    });
                }
            }
        }
        generation.prepared_control = proto::PrefillStart {
            version: VERSION,
            timeout_ms: self.timeout.as_millis() as u64,
            binding: Some(self.build_binding()),
            encoder_receive_endpoint: String::new(),
            image_count,
            video_count,
            encoder_receive_endpoints: Vec::new(),
            encoder_image_counts: Vec::new(),
            encoder_video_counts: Vec::new(),
            local_encode: true,
            local_media_items,
        }
        .encode_to_vec();
        generation.mm_inputs = None;
        generation.extra_mm_inputs.clear();
    }

    /// Lay the attempt on its generate request and return its encode parts.
    ///
    /// `generation` gets the control of the attempt (this [`VERSION`], the
    /// time left, the binding [`validate_binding`] reads, the endpoint of the
    /// first encoder that takes a part, the image and video counts) and loses
    /// its own media inputs: the encoders ship them. Where more than one
    /// encoder takes a part, the control also lists the endpoint of each such
    /// encoder and, for a modality present, how many items each takes.
    ///
    /// `media` holds the media of the request in prompt order. Each modality
    /// is split into contiguous chunks of balanced length across the selected
    /// encoders in their order, the longer chunks first; a single video
    /// beside fewer image chunks than encoders goes to the first encoder with
    /// no image chunk. An encoder that takes no item gets no part. The answer
    /// holds the image parts in encoder order, then the video parts; each is
    /// named `<prefill_rid>_local_part_<index>` and says how many parts there
    /// are, which is the order the receiver puts the items back in. An image or
    /// video part carries item options only where one of its items named `low`
    /// or `high`: then one option per item, the empty word for an item that
    /// named none.
    ///
    /// With no encoder endpoint or no media nothing is laid: the answer is
    /// empty and `generation` stays as it came, its own media inputs
    /// included.
    pub fn lay_on(
        self,
        generation: &mut GenerateRequest,
        media: impl IntoIterator<Item = PreparedMedia>,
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
            // A single video beside fewer image chunks than encoders goes to
            // an encoder with no image, so that both modalities encode at the
            // same time.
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

        // The image parts first, then the video parts, each in encoder order:
        // the receiver matches every part index and joins the items in prompt
        // order.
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
        let encoding_binding = self.build_binding();
        generation.prepared_control = proto::PrefillStart {
            version: VERSION,
            timeout_ms: self.timeout.as_millis() as u64,
            binding: Some(encoding_binding),
            encoder_receive_endpoint,
            image_count: total_images as u32,
            video_count: total_videos as u32,
            encoder_receive_endpoints,
            encoder_image_counts,
            encoder_video_counts,
            local_encode: false,
            local_media_items: Vec::new(),
        }
        .encode_to_vec();
        generation.mm_inputs = None;
        generation.extra_mm_inputs.clear();
        parts
    }
}

/// Require complete PD rendezvous and model contracts.
pub fn validate_binding(binding: &proto::InputBinding) -> Result<(), Status> {
    let bootstrap = binding
        .bootstrap
        .as_ref()
        .ok_or_else(|| Status::invalid_argument("missing bootstrap"))?;
    if binding.prefill_rid.is_empty()
        || binding.prefill_rid.len() > 256
        || binding.decode_rid.is_empty()
        || binding.decode_rid.len() > 256
        || binding.layout_contract != LAYOUT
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

/// Require a request the prepared road carries: its sampling parameters
/// with at most one sequence asked, and none of raw media, extra media,
/// input embeddings, a media identity, a LoRA name or hidden states asked.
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

/// Require a whole encode plan in a prefill control. With no endpoint list
/// the plan is the single one: no per-encoder counts, and an endpoint where
/// media is counted. With a list the media is split: at least one item, no
/// more encoders than items, no empty endpoint, for each modality a count
/// list that names every encoder and sums to the modality's count (no list
/// where the modality counts nothing), and no encoder without an item. A
/// bound on the item count is the caller's.
pub fn validate_encode_plan(control: &proto::PrefillStart) -> Result<(), Status> {
    let refused = || Status::invalid_argument("invalid prepared encode plan");
    let total_items = control.image_count.saturating_add(control.video_count);
    if control.local_encode {
        if !control.encoder_receive_endpoint.is_empty()
            || !control.encoder_receive_endpoints.is_empty()
            || !control.encoder_image_counts.is_empty()
            || !control.encoder_video_counts.is_empty()
            || total_items == 0
            || control.local_media_items.len() != total_items as usize
        {
            return Err(refused());
        }
        let mut images = 0u32;
        let mut videos = 0u32;
        for item in &control.local_media_items {
            if item.url.is_empty() {
                return Err(refused());
            }
            match item.modality.as_str() {
                "image" => images = images.saturating_add(1),
                "video" => videos = videos.saturating_add(1),
                _ => return Err(refused()),
            }
            if let Some(detail) = item.detail.as_deref() {
                if !detail.is_empty() && !matches!(detail, "low" | "high" | "auto") {
                    return Err(refused());
                }
            }
        }
        if images != control.image_count || videos != control.video_count {
            return Err(refused());
        }
        return Ok(());
    }
    if !control.local_media_items.is_empty() {
        return Err(refused());
    }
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

/// Refuse malformed/foreign layouts before D constructs any native request.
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
    let count = manifest.unpadded_ids.len();
    if count == 0
        || count > limits.tokens
        || manifest.padded_ids.len() != count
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
            if manifest.padded_ids[cursor..start]
                .iter()
                .zip(&manifest.unpadded_ids[cursor..start])
                .any(|(&padded, &unpadded)| padded != i64::from(unpadded))
            {
                return Err(Status::invalid_argument(
                    "managed padded_ids diverged from unpadded_ids outside media spans",
                ));
            }
            cursor = end + 1;
            last_end = Some(end);
        }
    }
    if manifest.padded_ids[cursor..count]
        .iter()
        .zip(&manifest.unpadded_ids[cursor..count])
        .any(|(&padded, &unpadded)| padded != i64::from(unpadded))
    {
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
    match (&manifest.mrope_positions, &manifest.mrope_delta) {
        (Some(positions), Some(delta)) => {
            validate_integer_array(positions, limits.tokens.saturating_mul(3))?;
            if positions.shape != [3, count as u32] {
                return Err(Status::invalid_argument("invalid native position shape"));
            }
            validate_integer_array(delta, 1)?;
            if delta.values.len() != 1 {
                return Err(Status::invalid_argument("invalid native position delta"));
            }
        }
        (None, None) => {}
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

/// Bound integer metadata and check tensor shape without allowing tensor handles.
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
mod tests {
    use smg_worker::pd::prepared_input::PreparedInputCapability;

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
        }
    }

    /// Whether the typed form of the worker crate holds a capability message
    /// field for field. The pattern names every field of the message, so a
    /// field added to it stops the build here until the typed form follows.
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
            local_encode_fallback,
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
            && *local_encode_fallback == typed.local_encode_fallback
    }

    /// The pair rule over two capability messages, asked both ways: of this
    /// module's function over the messages, and by the road a worker's label
    /// takes (the text a servicer writes, parsed into the typed form). The two
    /// answer alike, or the test that asks fails here.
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

    /// A worker holds its capability in the worker crate's typed form, read from the
    /// label the message is written into: both readers answer one text alike, for what
    /// a servicer serializes and for texts no servicer writes.
    #[test]
    fn a_capability_label_reads_alike_as_the_message_and_as_the_typed_form() {
        let mut texts: Vec<String> = ["encoder", "prefill", "decode"]
            .into_iter()
            .map(|role| serde_json::to_string(&capability(role)).unwrap())
            .collect();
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
            }
            held += usize::from(typed.is_some());
        }
        // Both kinds stand in the corpus: texts that hold a capability and refused ones.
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

        // The facts of one worker alone are no part of the rule.
        let mut own = capability("prefill");
        own.kv_backend = "nixl".into();
        own.bootstrap_host = "10.0.0.9".into();
        own.bootstrap_port = 1;
        own.receive_endpoint = "10.0.0.9:2".into();
        own.ready = false;
        assert!(pair_rule(&encoder, &own, "prefill"));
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

        // Reject unsupported modality and non-finite/non-positive video timings.
        let mut bad_mod = video.clone();
        bad_mod.images[0].modality = 3;
        assert!(validate_manifest(&bad_mod, &binding, Limits::default()).is_err());

        for bad_ts in [vec![0.0], vec![-1.0], vec![f32::NAN], vec![f32::INFINITY]] {
            let mut bad_video = video.clone();
            bad_video.images[0].second_per_grid_ts = bad_ts;
            assert!(validate_manifest(&bad_video, &binding, Limits::default()).is_err());
        }

        // Default limits permit >32 items (e.g. 64 items) to match high-item-count VLM PD specs.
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

        // Reject padded_ids mutating text tokens outside image/video offset spans.
        let mut mutated_prefix = sample_manifest(&binding);
        mutated_prefix.padded_ids[0] = 999_999;
        assert!(validate_manifest(&mutated_prefix, &binding, Limits::default()).is_err());

        let mut mutated_suffix = sample_manifest(&binding);
        let last_idx = mutated_suffix.padded_ids.len() - 1;
        mutated_suffix.padded_ids[last_idx] = 999_999;
        assert!(validate_manifest(&mutated_suffix, &binding, Limits::default()).is_err());
    }

    /// Lay one fixed attempt over `media` (each reference with its detail
    /// hint) on one selected encoder, which every part names, and compare the
    /// bytes of the control and of each encode request with `control` and
    /// `parts`.
    fn assert_laid_bytes(media: &[PreparedMedia], control: &[u8], parts: &[&[u8]]) {
        let (_, named) = assert_laid_bytes_on(&["10.0.0.9:5000"], media, control, parts);
        assert!(named.iter().all(|encoder| *encoder == 0));
    }

    /// Lay one fixed attempt over `media` on the selected `encoders` and
    /// compare the bytes of the control and of each encode request with
    /// `control` and `parts`. It answers the control read back from its bytes
    /// and the encoder each part names.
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

    /// One laid part: the encoder index, the modality, the items, the part
    /// index, the part count and the item options.
    type PartRow = (usize, String, Vec<String>, u32, u32, Vec<String>);

    /// With no encoder endpoint or no media nothing is laid: no part goes
    /// out and the generation keeps its own media inputs and gets no control.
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

    /// Lay one fixed attempt over `media` on `encoders` selected encoders and
    /// answer its control and, a part, the encoder index, the modality, the
    /// items, the part index, the part count and the item options.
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

    /// Over several selected encoders each modality is split into contiguous
    /// balanced chunks in encoder order, the image parts first; a single
    /// video beside fewer image chunks than encoders takes the first encoder
    /// with no image; an encoder with no item gets no part and no place in
    /// the control; the control lists the encoders only where more than one
    /// takes a part, and the counts of a modality only where it is present;
    /// the item options are told a part.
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

    /// The control and the encode requests of one attempt, to the byte:
    /// images and a video with a low detail among them, images that name no
    /// low or high detail, a video alone, and an image with a high detail.
    /// The binding each control carries passes the validator of this module.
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

    /// The control and the encode requests of one attempt over three selected
    /// encoders, to the byte. Beside what a single encoder gets, the control
    /// lists the endpoint of each encoder and how many images and videos each
    /// takes; the three lists read back from its bytes, and each part names
    /// the encoder it goes to.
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

    /// The encode plan of a control, by cases: the single plan and the split
    /// plan the rule lets through, and each shape it refuses, all with the
    /// one code and the one text.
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

    /// A request of the prepared road, by cases: the two the rule lets
    /// through, and each thing it refuses, all with the one code and the one
    /// text.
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

    /// Every control `lay_on` lays holds a whole encode plan: over one
    /// encoder or several, with one modality or both.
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
    fn local_encode_capability_and_control_round_trip() {
        let prefill_cap = normalized_capabilities(
            Capabilities {
                role: "prefill".into(),
                model_revision: "rev-1".into(),
                processor_contract: "proc-1".into(),
                embedding_dtype: "bfloat16".into(),
                kv_backend: "mooncake".into(),
                embedding_backend: "mooncake".into(),
                topology_contract: "single-host-tp1".into(),
                tp_size: 1,
                local_encode_fallback: true,
                ..Default::default()
            },
            true,
        );
        assert!(prefill_cap.local_encode_fallback);
        let decode_cap = normalized_capabilities(
            Capabilities {
                role: "decode".into(),
                local_encode_fallback: true,
                ..prefill_cap.clone()
            },
            true,
        );
        assert!(!decode_cap.local_encode_fallback);
        assert!(capabilities_local_encode_compatible(
            &prefill_cap,
            &decode_cap
        ));

        let mut req = GenerateRequest::default();
        PreparedAttempt {
            prefill_rid: "p-rid",
            decode_rid: "d-rid",
            timeout: Duration::from_secs(5),
            rendezvous: DisaggregatedParams {
                bootstrap_host: "10.0.0.1".into(),
                bootstrap_port: 8998,
                bootstrap_room: 7,
            },
            model_revision: "rev-1".into(),
            processor_contract: "proc-1".into(),
            prefill_host: "10.0.0.1",
            encoder_receive_endpoints: vec![],
        }
        .lay_on_local(
            &mut req,
            [
                PreparedMedia::Image {
                    url: "https://example.com/a.png".into(),
                    detail: Some(PreparedDetail::High),
                },
                PreparedMedia::Video {
                    url: "https://example.com/b.mp4".into(),
                    detail: Some(PreparedDetail::Low),
                },
            ],
        );
        let control = PrefillStart::decode(req.prepared_control.as_slice()).unwrap();
        assert!(control.local_encode);
        assert_eq!(control.image_count, 1);
        assert_eq!(control.video_count, 1);
        assert_eq!(control.local_media_items.len(), 2);
        assert_eq!(control.local_media_items[0].detail.as_deref(), Some("high"));
        assert_eq!(control.local_media_items[1].detail.as_deref(), Some("low"));
        assert!(validate_encode_plan(&control).is_ok());
    }
}
