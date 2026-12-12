use std::{
    borrow::Cow,
    collections::{HashMap, HashSet},
    fmt,
    path::PathBuf,
    sync::{Arc, OnceLock},
};

use image::{DynamicImage, RgbImage};
use once_cell::sync::OnceCell;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{
    audio::DecodedAudio,
    buffer_pool,
    error::MediaConnectorError,
    media::{apply_transparency, decode_frame_bytes},
    minimax_resize::resize_image,
    vision::{execution, transforms::resize_bicubic_pil},
};

/// Supported multimodal modalities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Image,
    ImageEmbeds,
    Audio,
    Video,
}

impl fmt::Display for Modality {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Modality::Image => write!(f, "image"),
            Modality::ImageEmbeds => write!(f, "image_embeds"),
            Modality::Audio => write!(f, "audio"),
            Modality::Video => write!(f, "video"),
        }
    }
}

/// Detail level passed by OpenAI style APIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    #[default]
    Auto,
    Low,
    High,
}

impl ImageDetail {
    /// Parse an OpenAI or MiniMax detail string (`auto`, `default`, `low`, or `high`)
    /// case-insensitively, mapping `"default"` to [`ImageDetail::Auto`].
    pub fn parse(raw: &str) -> Option<Self> {
        if raw.eq_ignore_ascii_case("auto") || raw.eq_ignore_ascii_case("default") {
            Some(Self::Auto)
        } else if raw.eq_ignore_ascii_case("low") {
            Some(Self::Low)
        } else if raw.eq_ignore_ascii_case("high") {
            Some(Self::High)
        } else {
            None
        }
    }
}

/// A normalized content part understood by the tracker.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MediaContentPart {
    Text {
        text: String,
    },
    ImageUrl {
        /// The URL or `data:` URL, shared with the request that carries it.
        url: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<ImageDetail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
        /// MiniMax-M3 extension: cap the image's long side before preprocessing.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_long_side_pixel: Option<u32>,
    },
    /// An image carried as base64 text with its media type (a base64 source
    /// of the Messages API): the decoder reads the text in place, as it reads
    /// a data URL's payload; nothing re-encodes it into one.
    ImageBase64 {
        media_type: String,
        data: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<ImageDetail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_long_side_pixel: Option<u32>,
    },
    ImageData {
        data: Vec<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        detail: Option<ImageDetail>,
    },
    ImageEmbeds {
        payload: Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    AudioUrl {
        /// The URL or `data:` URL, shared with the request that carries it.
        url: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    /// Audio carried as base64 text with its media type (a chat `input_audio`
    /// part): read in place, as a data URL's payload.
    AudioBase64 {
        media_type: String,
        data: Arc<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    AudioData {
        data: Vec<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
    VideoUrl {
        /// The URL or `data:` URL, shared with the request that carries it.
        url: Arc<String>,
        /// Optional per-clip detail hint (`auto`/`default`, `low`, or `high`).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<ImageDetail>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
        /// MiniMax-M3 extension: frames per second to sample at.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        fps: Option<f64>,
        /// MiniMax-M3 extension: cap each sampled frame's long side.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_long_side_pixel: Option<u32>,
    },
    VideoData {
        data: Vec<u8>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mime_type: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        uuid: Option<String>,
    },
}

/// Image source metadata (useful for hashing & tracing).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ImageSource {
    Url { url: String },
    DataUrl,
    InlineBytes,
    File { path: PathBuf },
}

/// Audio source metadata (useful for hashing & tracing).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AudioSource {
    Url { url: String },
    DataUrl,
    InlineBytes,
    File { path: PathBuf },
}

/// Video source metadata (useful for hashing & tracing).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum VideoSource {
    Url { url: String },
    DataUrl,
    InlineBytes,
    File { path: PathBuf },
}

/// How an image that carries an alpha channel becomes RGB when a frame is
/// decoded. The serving engines' own image loaders differ: one composites
/// such an image over opaque white before its processor runs, another drops
/// the channel and keeps the stored colour, and a processor whose reference
/// is handed the image as stored handles alpha itself. The gateway resolves
/// the policy from the destination engine; a frame without one keeps the
/// image as decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransparencyPolicy {
    /// The image as decoded, alpha channel included; the processor composites
    /// or drops it itself.
    #[default]
    KeepAlpha,
    /// Composite over opaque white with the integer paste-through-mask blend
    /// `(src * a + 255 * (255 - a) + 127) / 255`; a PNG with a `tRNS` colour
    /// key is composited too, as that loader does: at 16 bits a sample the
    /// key's low bytes are matched against the narrowed or clipped samples.
    CompositeOverWhite,
    /// Drop the alpha channel and keep every pixel's stored colour (Pillow's
    /// `convert("RGB")`): a fully transparent pixel reads as its stored
    /// colour, usually black.
    DropAlpha,
}

impl TransparencyPolicy {
    /// The policy's name as the configuration and the cache keys spell it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KeepAlpha => "keep_alpha",
            Self::CompositeOverWhite => "composite_over_white",
            Self::DropAlpha => "drop_alpha",
        }
    }
}

/// Concrete image payload captured by the media connector: the encoded bytes
/// with their identity and size, decoded on first use, so a request whose
/// pixels are already cached never pays for the decode.
#[derive(Debug, Clone)]
pub struct ImageFrame {
    decoded: OnceCell<DynamicImage>,
    /// Width and height the decode produces, from the header and the cap.
    size: ImageSize,
    /// The long-side cap the decode applies; `size` already reflects it.
    max_long_side_pixel: Option<u32>,
    pub raw_bytes: bytes::Bytes,
    pub detail: ImageDetail,
    pub source: ImageSource,
    /// Blake3 hex-digest of `raw_bytes` and the resolution cap.
    pub hash: String,
    /// The policy the decode applies to an alpha channel: `KeepAlpha` unless
    /// the frame was built [`with_transparency`](Self::with_transparency).
    transparency: TransparencyPolicy,
    /// Whether the frame was built from pixels ([`new`](Self::new)) rather
    /// than from bytes it decodes: a later policy applies to those pixels,
    /// as there is nothing to decode again.
    from_pixels: bool,
    /// Decode directly to the M3 source-policy dimensions in `size`.
    minimax_resize: bool,
    minimax_sglang_resize: bool,
    /// The orientation tag the header read found, for the decode to apply
    /// without a second parse of the header.
    pub(crate) header_orientation: Option<image::metadata::Orientation>,
}

/// Decoded audio payload captured by the media connector.
#[derive(Debug, Clone)]
pub struct AudioClip {
    pub raw_bytes: bytes::Bytes,
    pub decoded: DecodedAudio,
    pub source: AudioSource,
    /// Blake3 hex-digest of raw_bytes, computed at decode time.
    pub hash: String,
}

/// How the decoded frames of a clip were sampled from the source stream.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoSamplingInfo {
    /// Source stream frame rate, as decoded.
    pub source_fps: f64,
    /// Source frame index behind each decoded frame, in order; one entry per decoded frame.
    pub frame_indices: Vec<usize>,
}

/// Decoded video payload captured by the media connector.
#[derive(Debug, Clone)]
pub struct VideoClip {
    pub frames: Vec<DynamicImage>,
    pub rgb_video: Option<DecodedRgbVideo>,
    /// Effective frame rate after connector-side sampling and frame-count clamps.
    pub sample_fps: f64,
    /// Source fps and sampled frame indices; `None` when the decoder could not recover them.
    pub sampling: Option<VideoSamplingInfo>,
    pub raw_bytes: bytes::Bytes,
    pub source: VideoSource,
    /// Blake3 hex-digest of raw_bytes, computed at decode time.
    pub hash: String,
    /// The long-side cap the caller asked for (MiniMax `max_long_side_pixel`);
    /// decoding applies it except for native SGLang MiniMax, which defers to Pillow.
    pub max_long_side_pixel: Option<u32>,
}

/// Borrowed RGB frame data for video preprocessors.
#[derive(Debug, Clone, Copy)]
pub struct RgbFrameRef<'a> {
    pub width: u32,
    pub height: u32,
    pub data: &'a [u8],
}

/// One decoded RGB frame inside a shared decoded-video byte buffer.
#[derive(Debug, Clone)]
pub struct DecodedRgbFrame {
    pub width: u32,
    pub height: u32,
    pub offset: usize,
    pub len: usize,
}

/// Decoded RGB video frames backed by one shared byte buffer.
#[derive(Debug, Clone)]
pub struct DecodedRgbVideo {
    pub data: bytes::Bytes,
    pub frames: Vec<DecodedRgbFrame>,
}

impl DecodedRgbVideo {
    pub fn new(data: bytes::Bytes, frames: Vec<DecodedRgbFrame>) -> Self {
        Self { data, frames }
    }

    pub fn frame_refs(&self) -> Result<Vec<RgbFrameRef<'_>>, String> {
        self.frames
            .iter()
            .map(|frame| {
                let end = frame
                    .offset
                    .checked_add(frame.len)
                    .ok_or_else(|| "decoded RGB frame offset overflow".to_string())?;
                let data = self
                    .data
                    .get(frame.offset..end)
                    .ok_or_else(|| "decoded RGB frame range is out of bounds".to_string())?;
                Ok(RgbFrameRef {
                    width: frame.width,
                    height: frame.height,
                    data,
                })
            })
            .collect()
    }

    pub(crate) fn to_dynamic_images(&self) -> Result<Vec<DynamicImage>, String> {
        let mut images = Vec::with_capacity(self.frames.len());
        for frame in &self.frames {
            let end = frame
                .offset
                .checked_add(frame.len)
                .ok_or_else(|| "decoded RGB frame offset overflow".to_string())?;
            let data = self
                .data
                .get(frame.offset..end)
                .ok_or_else(|| "decoded RGB frame range is out of bounds".to_string())?;
            let image =
                RgbImage::from_raw(frame.width, frame.height, data.to_vec()).ok_or_else(|| {
                    format!(
                        "failed to build RGB frame from {} bytes for {}x{} video",
                        frame.len, frame.width, frame.height
                    )
                })?;
            images.push(DynamicImage::ImageRgb8(image));
        }
        Ok(images)
    }
}

impl VideoClip {
    pub fn new(
        frames: Vec<DynamicImage>,
        raw_bytes: bytes::Bytes,
        source: VideoSource,
        hash: String,
    ) -> Self {
        Self::new_with_sample_fps(frames, raw_bytes, source, hash, 2.0)
    }

    pub fn new_with_sample_fps(
        frames: Vec<DynamicImage>,
        raw_bytes: bytes::Bytes,
        source: VideoSource,
        hash: String,
        sample_fps: f64,
    ) -> Self {
        Self {
            frames,
            rgb_video: None,
            sample_fps,
            sampling: None,
            raw_bytes,
            source,
            hash,
            max_long_side_pixel: None,
        }
    }

    pub fn new_rgb(
        rgb_video: DecodedRgbVideo,
        raw_bytes: bytes::Bytes,
        source: VideoSource,
        hash: String,
    ) -> Self {
        Self::new_rgb_with_sample_fps(rgb_video, raw_bytes, source, hash, 2.0)
    }

    pub(crate) fn new_rgb_with_sample_fps(
        rgb_video: DecodedRgbVideo,
        raw_bytes: bytes::Bytes,
        source: VideoSource,
        hash: String,
        sample_fps: f64,
    ) -> Self {
        Self {
            frames: Vec::new(),
            rgb_video: Some(rgb_video),
            sample_fps,
            sampling: None,
            raw_bytes,
            source,
            hash,
            max_long_side_pixel: None,
        }
    }

    pub fn with_sampling(mut self, sampling: Option<VideoSamplingInfo>) -> Self {
        self.sampling = sampling;
        self
    }

    /// Record the long-side cap the frames were decoded under.
    pub fn with_max_long_side_pixel(mut self, max_long_side_pixel: Option<u32>) -> Self {
        self.max_long_side_pixel = max_long_side_pixel;
        self
    }

    pub fn frames(&self) -> &[DynamicImage] {
        &self.frames
    }

    pub fn max_long_side_pixel(&self) -> Option<u32> {
        self.max_long_side_pixel
    }

    pub fn rgb_video(&self) -> Option<&DecodedRgbVideo> {
        self.rgb_video.as_ref()
    }

    pub fn sample_fps(&self) -> f64 {
        self.sample_fps
    }

    pub fn sampling(&self) -> Option<&VideoSamplingInfo> {
        self.sampling.as_ref()
    }

    /// The clip's frames: lent when the decode produced them, materialised
    /// from the RGB video otherwise.
    pub fn materialized_frames(&self) -> Result<Cow<'_, [DynamicImage]>, String> {
        if !self.frames.is_empty() {
            return Ok(Cow::Borrowed(&self.frames));
        }
        self.rgb_video
            .as_ref()
            .ok_or_else(|| "video clip has no decoded frames".to_string())?
            .to_dynamic_images()
            .map(Cow::Owned)
    }
}

impl AudioClip {
    pub fn new(
        raw_bytes: bytes::Bytes,
        decoded: DecodedAudio,
        source: AudioSource,
        hash: String,
    ) -> Self {
        Self {
            raw_bytes,
            decoded,
            source,
            hash,
        }
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.raw_bytes
    }

    pub fn decoded(&self) -> &DecodedAudio {
        &self.decoded
    }

    pub fn source(&self) -> &AudioSource {
        &self.source
    }
}

impl Drop for ImageFrame {
    /// The decoded pixels' buffer goes back to the pool for the next
    /// request's decode.
    fn drop(&mut self) {
        if let Some(image) = self.decoded.take() {
            buffer_pool::recycle_image(image);
        }
    }
}

impl ImageFrame {
    /// A frame from pixels already decoded.
    pub fn new(
        image: DynamicImage,
        raw_bytes: bytes::Bytes,
        detail: ImageDetail,
        source: ImageSource,
        hash: String,
    ) -> Self {
        let size = ImageSize::new(image.width(), image.height());
        Self {
            decoded: OnceCell::with_value(image),
            size,
            max_long_side_pixel: None,
            raw_bytes,
            detail,
            source,
            hash,
            transparency: TransparencyPolicy::KeepAlpha,
            from_pixels: true,
            minimax_resize: false,
            minimax_sglang_resize: false,
            header_orientation: None,
        }
    }

    /// A frame from encoded bytes whose header gave `size` (after the cap);
    /// the pixels are decoded, and capped, when first asked for.
    pub fn encoded(
        raw_bytes: bytes::Bytes,
        detail: ImageDetail,
        source: ImageSource,
        hash: String,
        size: ImageSize,
        max_long_side_pixel: Option<u32>,
    ) -> Self {
        Self {
            decoded: OnceCell::new(),
            size,
            max_long_side_pixel,
            raw_bytes,
            detail,
            source,
            hash,
            transparency: TransparencyPolicy::KeepAlpha,
            from_pixels: false,
            minimax_resize: false,
            minimax_sglang_resize: false,
            header_orientation: None,
        }
    }

    /// Hand the decode the orientation tag the header read found.
    pub(crate) fn with_header_orientation(
        mut self,
        orientation: Option<image::metadata::Orientation>,
    ) -> Self {
        self.header_orientation = orientation;
        self
    }

    /// Mark an encoded frame for one direct resize to its planned dimensions.
    pub(crate) fn with_minimax_resize(mut self) -> Self {
        self.minimax_resize = true;
        self
    }

    /// Select Pillow's byte-exact image resize for SGLang's source geometry.
    pub(crate) fn with_minimax_sglang_resize(mut self, enabled: bool) -> Self {
        self.minimax_sglang_resize = enabled;
        self
    }

    /// The decoded pixels, decoding on the first call. A body its header did
    /// not vouch for fails here, as the caller's input.
    pub fn image(&self) -> Result<&DynamicImage, MediaConnectorError> {
        self.decoded.get_or_try_init(|| {
            let image = decode_frame_bytes(
                &self.raw_bytes,
                self.max_long_side_pixel,
                self.transparency(),
                self.header_orientation,
            )?;
            Ok(if self.minimax_sglang_resize {
                let resized = resize_bicubic_pil(&image, self.size.width, self.size.height);
                // The cell holds the resized image, so the frame's drop would
                // not return the decoder's buffer.
                buffer_pool::recycle_image(image);
                resized
            } else if self.minimax_resize {
                resize_image(image, self.size.width, self.size.height)
            } else {
                image
            })
        })
    }

    /// The transparency policy the decode applies (see [`TransparencyPolicy`]).
    pub fn transparency(&self) -> TransparencyPolicy {
        self.transparency
    }

    /// The frame decoded under `policy`. The media connector builds frames
    /// this way with a `hash` computed for the same policy
    /// ([`hash_image_with_transparency`](crate::hasher::hash_image_with_transparency)),
    /// so the caches that key on the hash never serve one policy's pixels for
    /// another's; a caller building frames itself does the same.
    ///
    /// The pixels always agree with [`transparency`](Self::transparency): a
    /// frame already decoded from its bytes drops that decode and decodes
    /// them again under `policy` when next asked (the policy applies before
    /// the long-side cap, as in any decode); a frame built from pixels has
    /// `policy` applied to the pixels it holds (an alpha channel is
    /// composited over white or dropped; `KeepAlpha` leaves them as given).
    /// The same policy again changes nothing.
    pub fn with_transparency(mut self, policy: TransparencyPolicy) -> Self {
        if policy == self.transparency {
            return self;
        }
        self.transparency = policy;
        if let Some(pixels) = self.decoded.take() {
            if self.from_pixels {
                // The cell is empty after `take`, so this first `set` holds.
                let _ = self.decoded.set(apply_transparency(pixels, &[], policy));
            } else {
                // The decode under `policy` takes this buffer back.
                buffer_pool::recycle_image(pixels);
            }
        }
        self
    }
    /// Decode the pixels of every frame that is still encoded: in parallel on
    /// the preprocessing pool, and one photo after another on the calling
    /// thread where the pool's queue is long enough that the caller is done
    /// sooner (and under `Parallelism::Inline`), so a call does not queue
    /// its photos behind many other calls' while its own thread waits.
    /// [`image`](Self::image) is a lookup for each of them afterwards.
    pub fn decode_all(frames: &[Arc<Self>]) -> Result<(), MediaConnectorError> {
        let pending = Self::undecoded(frames);
        // A photo is one whole task: its decoded size is not known before
        // it runs, so the photos count and no size does.
        let counted = (pending.len() >= 2)
            .then(|| execution::pool_takes(pending.len()))
            .flatten();
        // Counted as asked of the pool until this call ends, fails or unwinds.
        let Some(_counted) = counted else {
            // Every photo is tried, as on the pool, and the first failure in
            // their order is the answer.
            let mut first = None;
            for frame in pending {
                if let Err(error) = frame.image() {
                    first.get_or_insert(error);
                }
            }
            return first.map_or(Ok(()), Err);
        };
        let failures: Vec<OnceLock<MediaConnectorError>> =
            pending.iter().map(|_| OnceLock::new()).collect();
        execution::scope(|spawner| {
            for (frame, failure) in pending.iter().copied().zip(&failures) {
                spawner.spawn(move |_| {
                    if let Err(error) = frame.image() {
                        // One slot, one attempt: the cell is empty here.
                        let _ = failure.set(error);
                    }
                });
            }
        });
        failures
            .into_iter()
            .find_map(OnceLock::into_inner)
            .map_or(Ok(()), Err)
    }

    /// The distinct frames of `frames` that still have to be decoded. A
    /// repeated part is the same `Arc` several times over; it decodes once,
    /// and the repeats must not become tasks that park on its cell.
    fn undecoded(frames: &[Arc<Self>]) -> Vec<&Self> {
        let mut seen = HashSet::with_capacity(frames.len());
        frames
            .iter()
            .map(Arc::as_ref)
            .filter(|frame| {
                frame.decoded.get().is_none() && seen.insert(std::ptr::from_ref(*frame))
            })
            .collect()
    }

    pub fn raw_bytes(&self) -> &[u8] {
        &self.raw_bytes
    }

    pub fn source(&self) -> &ImageSource {
        &self.source
    }

    pub fn size(&self) -> ImageSize {
        ImageSize::new(self.size.width, self.size.height)
    }
}

/// Container for all supported multimodal media objects.
#[derive(Debug, Clone)]
pub enum TrackedMedia {
    Image(Arc<ImageFrame>),
    Audio(Arc<AudioClip>),
    Video(Arc<VideoClip>),
    /// Placeholder variants for future modalities.
    Embeddings,
}

pub type MultiModalData = HashMap<Modality, Vec<TrackedMedia>>;
pub type MultiModalUUIDs = HashMap<Modality, Vec<Option<String>>>;

pub type TokenId = i32;

/// Declares how a multimodal tensor's first dimension maps to media items.
///
/// Used by [`crate::registry::ModelProcessorSpec::encoder_field_layouts_for`] to tell the backend
/// how to split tensors for per-item scheduling (vLLM `MultiModalFieldConfig`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FieldLayout {
    /// First dimension equals number of media items (one slice per item).
    Batched,
    /// Variable-length slices per item. The sizes are stored in the tensor
    /// named by `sizes_key` (e.g. `"patches_per_image"` or `"patches_per_video"`).
    Flat { sizes_key: String },
}

impl FieldLayout {
    /// Convenience constructor for `Flat`.
    pub fn flat(sizes_key: impl Into<String>) -> Self {
        Self::Flat {
            sizes_key: sizes_key.into(),
        }
    }
}

/// Layout contract for one modality's encoder inputs.
///
/// The primary encoder input is transported independently from named,
/// model-specific side tensors. Keeping its layout typed avoids leaking a
/// vision-specific field name into audio and other modality processors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderFieldLayouts {
    pub encoder_input: FieldLayout,
    pub model_specific: HashMap<String, FieldLayout>,
}

impl EncoderFieldLayouts {
    pub fn new(encoder_input: FieldLayout, model_specific: HashMap<String, FieldLayout>) -> Self {
        Self {
            encoder_input,
            model_specific,
        }
    }

    /// Convert the legacy HF/vLLM-shaped field map into the neutral contract.
    ///
    /// Existing vision specs use `pixel_values` for the primary encoder input.
    /// New specs should construct [`Self`] directly instead.
    pub(crate) fn from_legacy_fields(mut fields: HashMap<String, FieldLayout>) -> Self {
        let encoder_input = fields
            .remove("pixel_values")
            .unwrap_or(FieldLayout::Batched);
        Self::new(encoder_input, fields)
    }
}

impl Default for EncoderFieldLayouts {
    fn default() -> Self {
        Self::new(FieldLayout::Batched, HashMap::new())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageSize {
    pub width: u32,
    pub height: u32,
}

impl ImageSize {
    pub fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct PlaceholderRange {
    pub offset: usize,
    pub length: usize,
}

#[derive(Debug, Clone)]
pub struct PromptReplacement {
    pub modality: Modality,
    pub placeholder_token: String,
    pub tokens: Vec<TokenId>,
    /// Feature-token ranges relative to the start of `tokens`.
    ///
    /// Most model specs leave this unset and let the gateway discover feature
    /// ranges by scanning for the configured placeholder token id. Specs whose
    /// transport fill token is also a structural token can set explicit ranges
    /// so the structural header is not mistaken for an encoder position.
    pub feature_ranges: Option<Vec<PlaceholderRange>>,
    /// Number of structural tokens the chat template emits *immediately before*
    /// this placeholder (e.g. Qwen's leading `<|vision_start|>`) that belong to
    /// the placeholder's range. `expand_tokens` folds them into the reported
    /// [`PlaceholderRange`] without re-emitting them, so backends that scan the
    /// range for structural markers see the leading marker. vLLM's video mrope
    /// walks each frame from `<|vision_start|>` starting at the range offset, so
    /// the offset must sit on (or before) the first marker. 0 for the common
    /// case where the range is exactly the replacement.
    pub structural_prefix: usize,
    /// The template's `(start, end)` markers that the model's reference
    /// processor replaces together with the placeholder token: where the
    /// prompt holds `start`, the placeholder and `end` in a row, all three
    /// give way to `tokens`, and a placeholder without both markers around it
    /// is replaced alone. For example, Transformers 5.25 and later replace the
    /// Qwen3-VL video wrapper `<|vision_start|><|video_pad|><|vision_end|>`,
    /// whose replacement carries its own per-frame markers, and vLLM does the
    /// same on those versions. `None` replaces only the placeholder token.
    ///
    /// The layout is the destination's: an expander honors it for an engine
    /// that replaces the wrapper. The gateway's expansion does not, since
    /// SGLang keeps the template's pair around a Qwen3-VL video.
    pub wrapper: Option<(TokenId, TokenId)>,
}

impl PromptReplacement {
    pub(crate) fn repeated(
        modality: Modality,
        placeholder_token: &str,
        token_id: TokenId,
        count: usize,
    ) -> Self {
        Self {
            modality,
            placeholder_token: placeholder_token.to_string(),
            tokens: vec![token_id; count],
            feature_ranges: None,
            structural_prefix: 0,
            wrapper: None,
        }
    }

    /// One repeated replacement per media item, in batch order, each as long as the item's
    /// feature-token count: the shape of a spec whose placeholder is one token repeated, which
    /// most vision specs are.
    pub fn repeated_per_item(
        modality: Modality,
        placeholder_token: &str,
        token_id: TokenId,
        counts: &[usize],
    ) -> Vec<Self> {
        counts
            .iter()
            .map(|&count| Self::repeated(modality, placeholder_token, token_id, count))
            .collect()
    }

    pub fn sequence(modality: Modality, placeholder_token: &str, sequence: Vec<TokenId>) -> Self {
        Self {
            modality,
            placeholder_token: placeholder_token.to_string(),
            tokens: sequence,
            feature_ranges: None,
            structural_prefix: 0,
            wrapper: None,
        }
    }

    /// Declare the encoder-feature ranges inside the replacement sequence.
    /// Offsets are relative to the first replacement token.
    #[must_use]
    pub fn with_feature_ranges(mut self, ranges: Vec<PlaceholderRange>) -> Self {
        self.feature_ranges = Some(ranges);
        self
    }

    /// Declare one contiguous encoder-feature span inside the replacement.
    #[must_use]
    pub fn with_feature_span(self, offset: usize, length: usize) -> Self {
        self.with_feature_ranges(vec![PlaceholderRange { offset, length }])
    }

    /// Declare that `n` template-emitted structural tokens precede this
    /// placeholder and should be included in its reported range. See
    /// [`Self::structural_prefix`].
    #[must_use]
    pub(crate) fn with_structural_prefix(mut self, n: usize) -> Self {
        self.structural_prefix = n;
        self
    }

    /// Declare the `(start, end)` markers this replacement consumes around
    /// the placeholder. See [`Self::wrapper`].
    #[must_use]
    pub(crate) fn with_wrapper(mut self, start: TokenId, end: TokenId) -> Self {
        self.wrapper = Some((start, end));
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placeholder_range_serializes() {
        let range = PlaceholderRange {
            offset: 10,
            length: 4,
        };
        let json = serde_json::to_string(&range).unwrap();
        assert!(json.contains("offset"));
    }

    #[test]
    fn prompt_replacement_builders() {
        let rep = PromptReplacement::repeated(Modality::Image, "<image>", 100, 3);
        assert_eq!(rep.tokens, vec![100, 100, 100]);
        assert!(rep.feature_ranges.is_none());

        let rep = rep.with_feature_span(1, 2);
        assert_eq!(
            rep.feature_ranges,
            Some(vec![PlaceholderRange {
                offset: 1,
                length: 2
            }])
        );
    }

    #[test]
    fn repeated_per_item_gives_one_replacement_per_count_in_order() {
        let replacements =
            PromptReplacement::repeated_per_item(Modality::Image, "<image>", 100, &[3, 0, 2]);
        assert_eq!(
            replacements
                .iter()
                .map(|replacement| replacement.tokens.len())
                .collect::<Vec<_>>(),
            vec![3, 0, 2],
            "one replacement per item, as long as its count, a zero count kept"
        );
        for replacement in &replacements {
            assert_eq!(replacement.modality, Modality::Image);
            assert_eq!(replacement.placeholder_token, "<image>");
            assert!(replacement.tokens.iter().all(|&token| token == 100));
            assert!(replacement.feature_ranges.is_none());
            assert_eq!(replacement.structural_prefix, 0);
        }
        assert!(
            PromptReplacement::repeated_per_item(Modality::Image, "<image>", 100, &[]).is_empty()
        );
    }

    #[test]
    fn video_clip_sampling_defaults_to_none_and_follows_the_builder() {
        let clip = VideoClip::new(
            Vec::new(),
            bytes::Bytes::new(),
            VideoSource::InlineBytes,
            "hash".to_string(),
        );
        assert!(clip.sampling().is_none());

        let rgb = VideoClip::new_rgb(
            DecodedRgbVideo::new(bytes::Bytes::new(), Vec::new()),
            bytes::Bytes::new(),
            VideoSource::InlineBytes,
            "hash".to_string(),
        );
        assert!(rgb.sampling().is_none());

        let sampling = VideoSamplingInfo {
            source_fps: 30.0,
            frame_indices: vec![0, 15, 30],
        };
        let clip = clip.with_sampling(Some(sampling.clone()));
        assert_eq!(clip.sampling(), Some(&sampling));
        assert!(clip.with_sampling(None).sampling().is_none());
    }

    #[test]
    fn legacy_encoder_fields_are_split_into_typed_layouts() {
        let layouts = EncoderFieldLayouts::from_legacy_fields(HashMap::from([
            (
                "pixel_values".to_string(),
                FieldLayout::flat("patches_per_image"),
            ),
            ("image_grid_thw".to_string(), FieldLayout::Batched),
        ]));

        assert_eq!(
            layouts.encoder_input,
            FieldLayout::flat("patches_per_image")
        );
        assert_eq!(
            layouts.model_specific,
            HashMap::from([("image_grid_thw".to_string(), FieldLayout::Batched)])
        );
    }

    fn encoded_fixture() -> ImageFrame {
        let bytes = std::fs::read(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/images/tiny.jpg"
        ))
        .expect("fixture");
        let (width, height) = image::ImageReader::new(std::io::Cursor::new(&bytes))
            .with_guessed_format()
            .expect("format")
            .into_dimensions()
            .expect("header");
        ImageFrame::encoded(
            bytes::Bytes::from(bytes),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(width, height),
            None,
        )
    }

    #[test]
    fn capped_decode_does_not_wait_for_its_own_pool() {
        use std::{
            process::Command,
            sync::mpsc,
            time::{Duration, Instant},
        };

        const CHILD: &str = "SMG_CAPPED_DECODE_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // Isolate the process-wide pool and bound a deadlock regression.
            // The bound reads the child's own clock: a blocked child accrues
            // no CPU time, while a child starved of the core by the other
            // test threads accrues it slowly as it progresses, and a wall
            // clock cannot tell the two apart. No CPU across a whole quiet
            // window is the deadlock; the wall ceiling is the last resort,
            // and the wall bound alone where there is no process table.
            let directory = tempfile::tempdir().expect("completion directory");
            let completed = directory.path().join("completed");
            let name = format!(
                "{}::capped_decode_does_not_wait_for_its_own_pool",
                module_path!().split_once("::").expect("crate path").1,
            );
            let mut child = Command::new(std::env::current_exe().expect("test binary"))
                .args(["--exact", name.as_str(), "--nocapture"])
                .env(CHILD, &completed)
                .spawn()
                .expect("start child");
            const QUIET: Duration = Duration::from_secs(3);
            const CEILING: Duration = Duration::from_secs(120);
            const WALL_ONLY: Duration = Duration::from_secs(10);
            let started = Instant::now();
            let mut progressed = (started, Duration::ZERO);
            loop {
                if let Some(status) = child.try_wait().expect("child status") {
                    assert!(status.success(), "shared capped decode failed: {status}");
                    assert!(
                        completed.is_file(),
                        "child did not complete the regression test"
                    );
                    return;
                }
                // The quiet window runs from just after the read that last
                // saw progress to just before the current read, so the span
                // it judges is never longer than the span between the two:
                // a parent held off the core, inside a read or after it,
                // must not turn an unobserved stretch into a deadlock.
                let observed = Instant::now();
                let blocked = match process_cpu_time(child.id()) {
                    Some(cpu) => {
                        if cpu > progressed.1 {
                            // Stamped after the read: the child may have
                            // accrued its last tick just before it.
                            progressed = (Instant::now(), cpu);
                        }
                        if observed.saturating_duration_since(progressed.0) >= QUIET {
                            Some(format!(
                                "no CPU accrued for {QUIET:?} (child CPU time {cpu:?})"
                            ))
                        } else if observed.duration_since(started) >= CEILING {
                            Some(format!(
                                "wall ceiling {CEILING:?} passed, child still on CPU ({cpu:?})"
                            ))
                        } else {
                            None
                        }
                    }
                    None => (observed.duration_since(started) >= WALL_ONLY)
                        .then(|| format!("{WALL_ONLY:?} of wall clock, no process table to read")),
                };
                if let Some(reason) = blocked {
                    child.kill().expect("kill blocked child");
                    child.wait().expect("reap child");
                    panic!("shared capped decode blocked the vision pool: {reason}");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        execution::configure_parallelism(execution::Parallelism::Pool(
            std::num::NonZeroUsize::new(2).expect("two threads"),
        ))
        .expect("configure isolated pool");
        let mut encoded = std::io::Cursor::new(Vec::new());
        DynamicImage::new_rgb8(2048, 1024)
            .write_to(&mut encoded, image::ImageFormat::Png)
            .expect("encode RGB fixture");
        let frame = ImageFrame::encoded(
            encoded.into_inner().into(),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(1008, 504),
            Some(1008),
        );
        let (initializing_tx, initializing_rx) = mpsc::channel();
        let (waiting_tx, waiting_rx) = mpsc::channel();
        std::thread::scope(|threads| {
            let frame = &frame;
            let initializer = threads.spawn(move || {
                frame
                    .decoded
                    .get_or_try_init(|| {
                        initializing_tx.send(()).expect("initializer ready");
                        for _ in 0..2 {
                            waiting_rx.recv().expect("pool waiter ready");
                        }
                        decode_frame_bytes(
                            &frame.raw_bytes,
                            frame.max_long_side_pixel,
                            frame.transparency(),
                            frame.header_orientation,
                        )
                    })
                    .expect("decode and cap")
            });
            initializing_rx.recv().expect("initializer owns the cell");
            // Independent callers can wait on the same frame even though
            // decode_all deduplicates frames within each individual batch.
            execution::scope(|spawner| {
                for _ in 0..2 {
                    let waiting_tx = &waiting_tx;
                    spawner.spawn(move |_| {
                        waiting_tx.send(()).expect("pool waiter ready");
                        assert_eq!(frame.image().expect("shared decode").width(), 1008);
                    });
                }
            });
            assert_eq!(initializer.join().expect("initializer").height(), 504);
        });
        std::fs::write(
            std::env::var_os(CHILD).expect("completion path"),
            b"completed",
        )
        .expect("record completed regression test");
    }

    /// The CPU time a process has used so far, user plus system, read from the
    /// host's process table; `None` where there is no table to read.
    fn process_cpu_time(pid: u32) -> Option<std::time::Duration> {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // The command name sits in parentheses and may hold spaces; the
        // fixed fields follow it, utime and stime the 14th and 15th of the line.
        let after_name = stat.rsplit_once(')')?.1;
        let mut fields = after_name.split_whitespace().skip(11);
        let user: u64 = fields.next()?.parse().ok()?;
        let system: u64 = fields.next()?.parse().ok()?;
        // The table counts in USER_HZ ticks, a hundred a second.
        Some(std::time::Duration::from_millis((user + system) * 10))
    }

    /// A 2x1 RGBA PNG: a fully transparent black pixel, then an opaque colour.
    fn transparent_png() -> bytes::Bytes {
        let mut encoded = std::io::Cursor::new(Vec::new());
        transparent_pixels()
            .write_to(&mut encoded, image::ImageFormat::Png)
            .expect("encode RGBA fixture");
        encoded.into_inner().into()
    }

    fn transparent_pixels() -> DynamicImage {
        DynamicImage::ImageRgba8(
            image::RgbaImage::from_raw(2, 1, vec![0, 0, 0, 0, 10, 20, 30, 255]).expect("2x1"),
        )
    }

    fn encoded_frame(bytes: bytes::Bytes) -> ImageFrame {
        ImageFrame::encoded(
            bytes,
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(2, 1),
            None,
        )
    }

    #[test]
    fn with_transparency_decodes_an_already_decoded_frame_again_under_the_new_policy() {
        let frame = encoded_frame(transparent_png());
        assert!(frame.image().expect("decode").color().has_alpha());
        let frame = frame.with_transparency(TransparencyPolicy::CompositeOverWhite);
        assert_eq!(frame.transparency(), TransparencyPolicy::CompositeOverWhite);
        assert!(
            frame.decoded.get().is_none(),
            "the previous decode is dropped"
        );
        assert_eq!(
            frame.image().expect("decode").to_rgb8().as_raw(),
            &[255, 255, 255, 10, 20, 30]
        );
        let frame = frame.with_transparency(TransparencyPolicy::DropAlpha);
        assert_eq!(
            frame.image().expect("decode").to_rgb8().as_raw(),
            &[0, 0, 0, 10, 20, 30]
        );
        let frame = frame.with_transparency(TransparencyPolicy::KeepAlpha);
        assert!(frame.image().expect("decode").color().has_alpha());
    }

    #[test]
    fn with_transparency_keeps_the_decode_when_the_policy_is_the_same() {
        let frame = encoded_frame(transparent_png());
        frame.image().expect("decode");
        let frame = frame.with_transparency(TransparencyPolicy::KeepAlpha);
        assert!(frame.decoded.get().is_some());
        let frame = frame.with_transparency(TransparencyPolicy::DropAlpha);
        frame.image().expect("decode");
        let frame = frame.with_transparency(TransparencyPolicy::DropAlpha);
        assert!(frame.decoded.get().is_some());
        assert!(!frame.image().expect("decode").color().has_alpha());
    }

    #[test]
    fn with_transparency_applies_the_policy_to_a_frame_built_from_pixels() {
        let built = |policy| {
            ImageFrame::new(
                transparent_pixels(),
                bytes::Bytes::new(),
                ImageDetail::Auto,
                ImageSource::InlineBytes,
                String::new(),
            )
            .with_transparency(policy)
        };
        let white = built(TransparencyPolicy::CompositeOverWhite);
        assert_eq!(white.transparency(), TransparencyPolicy::CompositeOverWhite);
        assert!(!white.image().expect("pixels").color().has_alpha());
        assert_eq!(
            white.image().expect("pixels").to_rgb8().as_raw(),
            &[255, 255, 255, 10, 20, 30]
        );
        let dropped = built(TransparencyPolicy::DropAlpha);
        assert!(!dropped.image().expect("pixels").color().has_alpha());
        assert_eq!(
            dropped.image().expect("pixels").to_rgb8().as_raw(),
            &[0, 0, 0, 10, 20, 30]
        );
        let kept = built(TransparencyPolicy::KeepAlpha);
        assert!(kept.image().expect("pixels").color().has_alpha());
        assert_eq!(
            kept.image().expect("pixels").as_bytes(),
            transparent_pixels().as_bytes()
        );
    }

    #[test]
    fn decode_all_decodes_a_repeated_frame_once() {
        let first = Arc::new(encoded_fixture());
        let second = Arc::new(encoded_fixture());
        let mut frames: Vec<Arc<ImageFrame>> = (0..70).map(|_| Arc::clone(&first)).collect();
        frames.push(Arc::clone(&second));

        // 70 repeats of one frame plus one other: two decodes, not 71 tasks.
        let pending = ImageFrame::undecoded(&frames);
        assert_eq!(pending.len(), 2);
        assert!(std::ptr::eq(pending[0], &*first));
        assert!(std::ptr::eq(pending[1], &*second));

        ImageFrame::decode_all(&frames).expect("decode");
        let image = first.image().expect("decoded");
        for frame in &frames[..70] {
            assert!(std::ptr::eq(frame.image().expect("decoded"), image));
        }
        assert!(ImageFrame::undecoded(&frames).is_empty());
    }

    #[test]
    fn decode_all_reports_a_bad_repeated_frame_once_and_decodes_the_rest() {
        let bad = Arc::new(ImageFrame::encoded(
            bytes::Bytes::from_static(b"not an image"),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(1, 1),
            None,
        ));
        let good = Arc::new(encoded_fixture());
        let frames = vec![Arc::clone(&bad), Arc::clone(&good), Arc::clone(&bad)];
        assert_eq!(ImageFrame::undecoded(&frames).len(), 2);
        assert!(ImageFrame::decode_all(&frames).is_err());
        assert!(good.image().is_ok());
    }

    /// An encoded frame whose bytes decode to no image.
    fn undecodable(bytes: &'static [u8]) -> Arc<ImageFrame> {
        Arc::new(ImageFrame::encoded(
            bytes::Bytes::from_static(bytes),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(1, 1),
            None,
        ))
    }

    /// Two undecoded photos, one of them not an image, and what a call of
    /// `decode_all` over them did: how many scopes its thread entered, its
    /// answer, and whether it decoded the good photo.
    fn decode_two_counted() -> (usize, bool, bool) {
        let bad = undecodable(b"not an image");
        let good = Arc::new(encoded_fixture());
        let before = execution::scopes_entered();
        let failed = ImageFrame::decode_all(&[bad, Arc::clone(&good)]).is_err();
        let entered = execution::scopes_entered() - before;
        (entered, failed, good.decoded.get().is_some())
    }

    /// Run `call` while `holds` tasks that wait for a word are counted busy
    /// on a pool of `threads`: `call` starts once every hold a thread can
    /// take has begun, and the holds are released before this returns, so a
    /// failed assertion behind it leaves none. A hold that does not begin,
    /// or that gives up before `call` has returned, fails the case: `call`
    /// then did not run on the pool it was promised.
    fn while_the_pool_holds<R>(threads: usize, holds: usize, call: impl FnOnce() -> R) -> R {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc, Mutex,
        };
        let (release, held) = mpsc::channel::<()>();
        let held = Mutex::new(held);
        let (started, running) = mpsc::channel::<()>();
        let gave_up = AtomicBool::new(false);
        std::thread::scope(|holder| {
            holder.spawn(|| {
                execution::scope(|spawner| {
                    for _ in 0..holds {
                        spawner.spawn(|_| {
                            let _ = started.send(());
                            // Bounded: a pool that could not be built runs
                            // its tasks here, where no release reaches them.
                            let word = held.lock().expect("receiver").recv_timeout(HOLD);
                            if matches!(word, Err(mpsc::RecvTimeoutError::Timeout)) {
                                gave_up.store(true, Ordering::Relaxed);
                            }
                        });
                    }
                });
            });
            // The pool's own thread runs a hold only once all are spawned,
            // so these words say that every hold is counted as well.
            for _ in 0..holds.min(threads) {
                let begun = running.recv_timeout(GIVE_UP);
                assert!(begun.is_ok(), "a hold did not begin on the pool");
            }
            let result = call();
            let held_throughout = !gave_up.load(Ordering::Relaxed);
            for _ in 0..holds {
                let _ = release.send(());
            }
            drop(release);
            assert!(
                held_throughout,
                "a hold gave up while the call ran: the pool was not held throughout"
            );
            result
        })
    }

    /// How long a case of `decode_all` retries or waits before it gives up:
    /// a bound that only ends a hang, wide enough for a loaded machine, and
    /// never what a case asserts.
    const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(60);

    /// How long a hold of `while_the_pool_holds` waits for its word before
    /// it gives up: well beyond the `GIVE_UP` a case retries for, so that a
    /// hold ends by its word. One that gives up while its call still runs
    /// fails the case.
    const HOLD: std::time::Duration = GIVE_UP.saturating_mul(4);

    #[test]
    fn decode_all_keeps_its_photos_on_its_caller_behind_a_long_queue() {
        use std::time::Instant;
        let _serial = execution::POOL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let execution::Parallelism::Pool(threads) = execution::parallelism() else {
            return;
        };
        let threads = threads.get();
        // All but one of the pool's threads are held and nothing waits: the
        // pool takes the two photos. Other tests of the binary spawn on the
        // pool for an instant, so the call is repeated until one finds the
        // queue that short.
        let on_the_pool = while_the_pool_holds(threads, threads - 1, || {
            let deadline = Instant::now() + GIVE_UP;
            std::iter::from_fn(|| (Instant::now() < deadline).then(decode_two_counted))
                .find(|(entered, ..)| *entered == 1)
        });
        assert_eq!(
            on_the_pool,
            Some((1, true, true)),
            "a pool with one thread free and no queue decodes the photos of a call"
        );

        // One whole task short of two for each of the pool's threads is
        // asked ahead: the pool still takes the two photos of a call.
        let short = execution::whole_tasks_ahead(2 * threads - 1);
        let deadline = Instant::now() + GIVE_UP;
        let behind_a_short_queue =
            std::iter::from_fn(|| (Instant::now() < deadline).then(decode_two_counted))
                .find(|(entered, ..)| *entered == 1);
        drop(short);
        assert_eq!(
            behind_a_short_queue,
            Some((1, true, true)),
            "a queue one whole task short of the caller's own time leaves the photos to the pool"
        );

        // Two whole tasks for each of the pool's threads are asked ahead:
        // that queue is as long as the two decodes of a call on its caller.
        let long = execution::whole_tasks_ahead(2 * threads);
        let on_the_caller = decode_two_counted();
        drop(long);
        assert_eq!(
            on_the_caller,
            (0, true, true),
            "a call behind a long queue enters no scope: its photos decode on its caller, \
             each of them tried and the first failure reported"
        );
    }

    #[test]
    fn decode_all_reports_the_first_of_two_different_failures() {
        use std::time::{Duration, Instant};
        let _serial = execution::POOL_TESTS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let before = execution::whole_tasks_counted();
        // Two photos that fail in different ways: the answer of a call over
        // them, and the failure of the first alone.
        let answered = || {
            let first = undecodable(b"not an image");
            let second = undecodable(b"\x89PNG\r\n\x1a\nnot a picture");
            let first_alone = first.image().expect_err("no image").to_string();
            let second_alone = second.image().expect_err("no image").to_string();
            assert_ne!(first_alone, second_alone, "the photos fail the same way");
            let answer = ImageFrame::decode_all(&[first, second])
                .expect_err("neither photo decodes")
                .to_string();
            (answer, first_alone)
        };
        let (answer, first_alone) = answered();
        assert_eq!(answer, first_alone, "a call reports its first failure");
        if let execution::Parallelism::Pool(threads) = execution::parallelism() {
            let long = execution::whole_tasks_ahead(2 * threads.get());
            let (answer, first_alone) = answered();
            drop(long);
            assert_eq!(
                answer, first_alone,
                "a call behind a long queue reports its first failure"
            );
        }
        // A call that failed left nothing counted. Other tests' calls stand
        // in the count for an instant, so it is read until it is back.
        let deadline = Instant::now() + GIVE_UP;
        while execution::whole_tasks_counted() > before && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        assert!(
            execution::whole_tasks_counted() <= before,
            "a failed call left its photos counted as asked of the pool"
        );
    }
}

#[cfg(test)]
mod buffer_pool_tests {
    use super::*;
    use crate::buffer_pool::{self, BufferPool};

    /// A frame returns its decoded pixels to the buffer pool when it drops.
    #[test]
    fn a_dropped_frame_returns_its_decoded_pixels() {
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            let pixels = buffer_pool::take(1024 * 768 * 3);
            let address = pixels.as_ptr();
            let image =
                DynamicImage::ImageRgb8(RgbImage::from_raw(1024, 768, pixels).expect("sized"));
            let frame = ImageFrame::new(
                image,
                bytes::Bytes::new(),
                ImageDetail::Auto,
                ImageSource::InlineBytes,
                String::new(),
            );
            assert_eq!(MINE.held(), 0);
            drop(frame);
            assert_eq!(MINE.held(), 4 << 20);
            let again = buffer_pool::take(1024 * 768 * 3);
            assert_eq!(again.as_ptr(), address);
        });
    }

    /// An encoded frame of a 320x320 PNG, whose decode is the pool's 512 KiB
    /// class with or without an alpha channel, planned at `side` pixels.
    fn square_png_frame(alpha: bool, side: u32) -> ImageFrame {
        let square = if alpha {
            DynamicImage::ImageRgba8(image::RgbaImage::from_fn(320, 320, |x, y| {
                image::Rgba([x as u8, y as u8, (x ^ y) as u8, (x + y) as u8])
            }))
        } else {
            DynamicImage::ImageRgb8(RgbImage::from_fn(320, 320, |x, y| {
                image::Rgb([x as u8, y as u8, (x ^ y) as u8])
            }))
        };
        let mut png = Vec::new();
        square
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .expect("encode");
        ImageFrame::encoded(
            png.into(),
            ImageDetail::Auto,
            ImageSource::InlineBytes,
            String::new(),
            ImageSize::new(side, side),
            None,
        )
    }

    /// A frame resized at its decode holds the resized image, so the
    /// decoder's buffer is back in the pool once the pixels are asked for,
    /// under either resize.
    #[test]
    fn a_frame_resized_at_its_decode_returns_the_decoders_buffer() {
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            let direct = square_png_frame(false, 160).with_minimax_resize();
            assert_eq!(direct.image().expect("decoded").width(), 160);
            assert_eq!(MINE.held(), 512 << 10);
            let exact = square_png_frame(false, 160).with_minimax_sglang_resize(true);
            assert_eq!(exact.image().expect("decoded").width(), 160);
            assert_eq!(MINE.held(), 512 << 10);
        });
    }

    /// A decoded frame given another policy drops its pixels for the next
    /// decode: their buffer goes back to the pool, and that decode takes it.
    #[test]
    fn a_decode_dropped_for_another_policy_returns_the_decoders_buffer() {
        static MINE: BufferPool = BufferPool::new();
        buffer_pool::with_pool(&MINE, || {
            let frame = square_png_frame(true, 320);
            let address = frame.image().expect("decoded").as_bytes().as_ptr();
            assert_eq!(MINE.held(), 0);
            let frame = frame.with_transparency(TransparencyPolicy::KeepAlpha);
            assert_eq!(MINE.held(), 0, "the same policy keeps the decode");
            let frame = frame.with_transparency(TransparencyPolicy::DropAlpha);
            assert_eq!(MINE.held(), 512 << 10);
            let again = buffer_pool::take(320 * 320 * 4);
            assert_eq!(again.as_ptr(), address);
            buffer_pool::recycle(again);
            assert!(!frame.image().expect("decoded").color().has_alpha());
            assert_eq!(MINE.held(), 512 << 10);
        });
    }
}
