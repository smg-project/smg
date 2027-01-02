use std::{
    collections::HashSet,
    io::Write,
    path::{Path, PathBuf},
    process::{Output, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
use base64::engine::{general_purpose::PAD, simd::Simd};
#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
)))]
use base64::engine::{general_purpose::STANDARD, GeneralPurpose};
use base64::Engine;
use bytes::Bytes;
use image::{
    codecs::{jpeg::JpegDecoder, png::PngDecoder},
    ImageDecoder as _,
};
#[cfg(feature = "opencv-video")]
use opencv::{
    core::{Mat, Vector},
    prelude::*,
    videoio,
};
use rand::RngExt;
use reqwest::{header::LOCATION, redirect, Client, StatusCode};
use tokio::{fs, io::AsyncReadExt, process::Command, task, time};
use tracing::{debug, info, warn};
use url::Url;

#[cfg(feature = "opencv-video")]
use crate::opencv_buffer::{open_capture, BufferedCapture, RgbOutputBuffer};
use crate::{
    audio::decode_audio_mono_f32,
    buffer_pool,
    data_url::{base64_payload, data_url_payload},
    fetch_policy::{MediaHostPolicy, MediaHostResolver},
    hasher::{hash_audio, hash_image_with_transparency, hash_video_with_config},
    jpeg_turbo::{decode_jpeg_rgb_beside, end_is_served, header_part, is_jpeg},
    types::{ImageSize, TransparencyPolicy},
    video_seek::{FrameTable, SeekPlan, SeekSegment},
    vision::{orientation::oriented, transforms::resize_catmull_rom_rgb},
    webp_native::decode_webp,
};

const DEFAULT_VIDEO_PROCESS_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_REDIRECTS: usize = 10;
const DEFAULT_IMAGE_MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_VIDEO_MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;
const DEFAULT_VIDEO_MAX_DECODED_BYTES: usize = 1024 * 1024 * 1024;
/// Pixels one video decode may run through (decoded source frames times width times height); a
/// decode past this is refused before any decoder starts.
const DEFAULT_VIDEO_MAX_DECODE_PIXELS: u64 = 1_000_000_000_000;
const SEEK_PLAN_MIN_FRAMES: usize = 1024;
const SEEK_PLAN_MIN_FRAMES_PER_PICK: usize = 128;
pub(crate) const VIDEO_COMMAND_TEXT_BYTES: usize = 1024 * 1024;
const DEFAULT_AUDIO_MAX_INPUT_BYTES: usize = 256 * 1024 * 1024;
const _: () = assert!(DEFAULT_VIDEO_MAX_INPUT_BYTES < DEFAULT_VIDEO_MAX_DECODED_BYTES);
static VIDEO_DECODE_BACKEND: OnceLock<Option<String>> = OnceLock::new();
static LOG_VIDEO_DECODE_TIMING: OnceLock<bool> = OnceLock::new();
static VIDEO_PROCESS_TIMEOUT: OnceLock<Duration> = OnceLock::new();
static IMAGE_MAX_INPUT_BYTES: OnceLock<usize> = OnceLock::new();
static VIDEO_MAX_INPUT_BYTES: OnceLock<usize> = OnceLock::new();
static VIDEO_MAX_DECODED_BYTES: OnceLock<usize> = OnceLock::new();
static VIDEO_MAX_DECODE_PIXELS: OnceLock<u64> = OnceLock::new();
static AUDIO_MAX_INPUT_BYTES: OnceLock<usize> = OnceLock::new();
static FFMPEG_PASSTHROUGH_FLAG: OnceLock<[&'static str; 2]> = OnceLock::new();
static VIDEO_DECODER_GAP: OnceLock<Option<String>> = OnceLock::new();
static ACTIVE_VIDEO_DECODES: AtomicUsize = AtomicUsize::new(0);
static AVAILABLE_DECODE_CPUS: OnceLock<usize> = OnceLock::new();
const MAX_DECODER_THREADS: usize = 8;
const DECODE_BURST_COALESCE: Duration = Duration::from_millis(5);
const LOW_CONCURRENCY_LIMIT: usize = 8;
const LOW_CONCURRENCY_CPU_MULTIPLIER: usize = 2;
const HIGH_CONCURRENCY_CPU_BUDGET_NUMERATOR: usize = 6;
const HIGH_CONCURRENCY_CPU_BUDGET_DENOMINATOR: usize = 7;
// Decoded-pixel work tiers capping single-decode H.264 FFmpeg frame threads.
const SMALL_WORK_DECODED_PIXELS: u64 = 30_000_000;
const MEDIUM_WORK_DECODED_PIXELS: u64 = 150_000_000;
const _: () = assert!(SMALL_WORK_DECODED_PIXELS < MEDIUM_WORK_DECODED_PIXELS);

use super::{
    error::MediaConnectorError,
    types::{
        AudioClip, AudioSource, DecodedRgbFrame, DecodedRgbVideo, ImageDetail, ImageFrame,
        ImageSource, VideoClip, VideoSamplingInfo, VideoSource,
    },
};

/// Default timeout of one image or audio fetch by URL.
pub const DEFAULT_FETCH_TIMEOUT: Duration = Duration::from_secs(10);
/// The serving engine's loader gives a video 30 s against 5 s for an image: under an image-sized
/// budget a clip the engine's own server answers times out here.
pub const DEFAULT_VIDEO_FETCH_TIMEOUT: Duration = Duration::from_secs(30);
/// Default number of retries of a transient HTTP media fetch failure; `0` retries none.
pub const DEFAULT_FETCH_MAX_RETRIES: u32 = 0;
/// Default initial backoff delay before the first retry, in milliseconds.
pub const DEFAULT_FETCH_INITIAL_BACKOFF_MS: u64 = 50;
/// Default upper bound on the exponential backoff delay, in milliseconds.
pub const DEFAULT_FETCH_MAX_BACKOFF_MS: u64 = 5_000;
/// Default exponential backoff multiplier applied per retry attempt.
pub const DEFAULT_FETCH_BACKOFF_MULTIPLIER: f32 = 1.5;
/// Default symmetric jitter factor (`D' = D * (1 + U[-j, +j])`).
pub const DEFAULT_FETCH_JITTER_FACTOR: f32 = 0.2;

/// Retry policy for transient HTTP media URL fetch failures.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MediaFetchRetryConfig {
    pub max_retries: u32,
    pub initial_backoff_ms: u64,
    pub max_backoff_ms: u64,
    pub backoff_multiplier: f32,
    pub jitter_factor: f32,
}

impl Default for MediaFetchRetryConfig {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_FETCH_MAX_RETRIES,
            initial_backoff_ms: DEFAULT_FETCH_INITIAL_BACKOFF_MS,
            max_backoff_ms: DEFAULT_FETCH_MAX_BACKOFF_MS,
            backoff_multiplier: DEFAULT_FETCH_BACKOFF_MULTIPLIER,
            jitter_factor: DEFAULT_FETCH_JITTER_FACTOR,
        }
    }
}

impl MediaFetchRetryConfig {
    /// Compute the backoff wait before retry `retry_index` (0-based).
    pub fn backoff_delay(&self, retry_index: u32) -> Duration {
        let max_ms = self.max_backoff_ms;
        if self.initial_backoff_ms == 0 || max_ms == 0 {
            return Duration::ZERO;
        }
        let multiplier = if self.backoff_multiplier.is_finite() && self.backoff_multiplier >= 1.0 {
            f64::from(self.backoff_multiplier)
        } else {
            1.0
        };
        let exp = multiplier.powi(retry_index.min(i32::MAX as u32) as i32);
        let raw_ms = (self.initial_backoff_ms as f64) * exp;
        let base_ms = if raw_ms.is_finite() && raw_ms >= 0.0 {
            (raw_ms.round() as u64).min(max_ms)
        } else {
            max_ms
        };

        let jitter = if self.jitter_factor.is_finite() {
            f64::from(self.jitter_factor).clamp(0.0, 1.0)
        } else {
            0.0
        };
        if jitter > 0.0 {
            let mut rng = rand::rng();
            let scale: f64 = rng.random_range(-jitter..=jitter);
            let delta = (base_ms as f64 * scale).round();
            let adjusted = (base_ms as f64 + delta).clamp(0.0, max_ms as f64) as u64;
            return Duration::from_millis(adjusted);
        }

        Duration::from_millis(base_ms)
    }
}

#[derive(Clone)]
pub struct MediaConnectorConfig {
    /// Host names media may be fetched from, every redirect hop included;
    /// `None` is any host the address policy passes.
    pub allowed_domains: Option<Vec<String>>,
    /// Off, a host that names or resolves to a non-public address is refused before connecting, so
    /// a client cannot make the gateway reach what only it can reach.
    pub allow_private_hosts: bool,
    pub allowed_local_media_path: Option<PathBuf>,
    /// Zero leaves only the HTTP client's own timeout.
    pub fetch_timeout: Duration,
    /// Zero leaves only the HTTP client's own timeout.
    pub video_fetch_timeout: Duration,
    pub fetch_retry: MediaFetchRetryConfig,
}

impl Default for MediaConnectorConfig {
    fn default() -> Self {
        Self {
            allowed_domains: None,
            allow_private_hosts: false,
            allowed_local_media_path: None,
            fetch_timeout: DEFAULT_FETCH_TIMEOUT,
            video_fetch_timeout: DEFAULT_VIDEO_FETCH_TIMEOUT,
            fetch_retry: MediaFetchRetryConfig::default(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageFetchConfig {
    pub detail: ImageDetail,
    pub max_long_side_pixel: Option<u32>,
    pub transparency: TransparencyPolicy,
}

impl Default for ImageFetchConfig {
    fn default() -> Self {
        Self {
            detail: ImageDetail::Auto,
            max_long_side_pixel: None,
            transparency: TransparencyPolicy::KeepAlpha,
        }
    }
}

/// Where the sampled frames sit within a clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FrameSampling {
    #[default]
    Even,
    /// The family's loader has no frame floor or cap, so `min_frames` and `max_frames` do not
    /// apply; a clip whose rate is unknown falls back to `Even`.
    Interval,
    /// `trunc(duration x rate)` frames, at least `min_frames`, at most `max_frames` and never more
    /// than the clip has, each the nearest frame of `linspace(0, n - 1, count)` (ties to even, as
    /// numpy rounds).
    EvenRounded,
    /// Every frame of a clip with at most `max_frames`; a longer clip gives `max_frames` spread
    /// evenly from the first frame to the last.
    UpTo { max_frames: usize },
    UpToThenRate {
        max_frames: usize,
        rate_max_frames: usize,
    },
    RateWalk {
        max_frames: usize,
        temporal_patch_size: usize,
    },
    TemporalGroups {
        frame_factor: usize,
        max_frames: usize,
    },
    SteppedGroups {
        temporal_patch_size: usize,
        max_frames: usize,
    },
}

impl FrameSampling {
    /// Only the `UpTo` samplings take the budget; `0` there is every frame, as vLLM reads a
    /// non-positive count.
    pub fn with_frame_budget(self, budget: Option<usize>) -> Self {
        match (self, budget) {
            (Self::UpTo { .. }, Some(0)) => Self::UpTo {
                max_frames: usize::MAX,
            },
            (Self::UpTo { .. }, Some(max_frames)) => Self::UpTo { max_frames },
            (
                Self::UpToThenRate {
                    rate_max_frames, ..
                },
                Some(0),
            ) => Self::UpToThenRate {
                max_frames: usize::MAX,
                rate_max_frames,
            },
            (
                Self::UpToThenRate {
                    rate_max_frames, ..
                },
                Some(max_frames),
            ) => Self::UpToThenRate {
                max_frames,
                rate_max_frames,
            },
            (sampling, _) => sampling,
        }
    }

    pub(crate) fn follows_the_loader(self) -> bool {
        matches!(
            self,
            Self::UpTo { .. }
                | Self::UpToThenRate { .. }
                | Self::RateWalk { .. }
                | Self::SteppedGroups { .. }
                | Self::EvenRounded
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VideoFetchConfig {
    pub min_frames: usize,
    pub max_frames: usize,
    /// The double the model's reference processor computes with: a rate binary32 cannot hold would
    /// move the picks.
    pub sample_fps: f64,
    pub max_long_side_pixel: Option<u32>,
    pub sampling: FrameSampling,
    /// Read by [`FrameSampling::UpTo`] alone, where it lowers the frame budget and never raises it;
    /// a rate of zero or below is not read.
    pub loader_fps: Option<f64>,
}

impl Default for VideoFetchConfig {
    fn default() -> Self {
        Self {
            min_frames: 4,
            max_frames: 768,
            sample_fps: 2.0,
            max_long_side_pixel: None,
            sampling: FrameSampling::Even,
            loader_fps: None,
        }
    }
}

/// Fetched media bytes, still encoded, with the source they came from.
#[derive(Debug, Clone)]
pub struct RawMedia<S> {
    pub bytes: Bytes,
    pub source: S,
}

#[derive(Debug)]
enum RawFetchSource {
    Url(String),
    DataUrl,
    InlineBytes,
    File(PathBuf),
}

#[derive(Debug, Clone)]
pub enum MediaSource {
    Url(Arc<String>),
    DataUrl(Arc<String>),
    Base64 {
        media_type: String,
        data: Arc<String>,
    },
    InlineBytes(Vec<u8>),
    File(PathBuf),
}

/// A `MediaSource` as a fetch task holds it. The tracker keeps one `Arc` of
/// it per fetch so later parts of the same request can be compared against
/// it for deduplication, while the task reads it in place; inline bytes
/// become `Bytes` so the frame keeps them without a copy.
#[derive(Debug, Clone, Eq)]
pub(crate) enum FetchSource {
    Url(Arc<String>),
    DataUrl(Arc<String>),
    Base64 {
        media_type: String,
        data: Arc<String>,
    },
    InlineBytes(Bytes),
    File(PathBuf),
}

impl PartialEq for FetchSource {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Url(a), Self::Url(b)) | (Self::DataUrl(a), Self::DataUrl(b)) => a == b,
            (Self::InlineBytes(a), Self::InlineBytes(b)) => a == b,
            (Self::File(a), Self::File(b)) => a == b,
            (
                Self::Base64 {
                    media_type: a_type,
                    data: a_data,
                },
                Self::Base64 {
                    media_type: b_type,
                    data: b_data,
                },
            ) => a_type == b_type && a_data == b_data,
            (Self::DataUrl(url), Self::Base64 { media_type, data })
            | (Self::Base64 { media_type, data }, Self::DataUrl(url)) => {
                base64_is_data_url(media_type, data, url)
            }
            _ => false,
        }
    }
}

const DATA_URL_HEAD: &str = "data:";
const DATA_URL_BASE64: &str = ";base64,";

fn base64_is_data_url(media_type: &str, data: &str, url: &str) -> bool {
    // A `,` in the media type would move the delimiter a data URL parser
    // splits on: such a source is no twin of any data URL.
    !media_type.contains(',')
        && url
            .strip_prefix(DATA_URL_HEAD)
            .and_then(|rest| rest.strip_prefix(media_type))
            .and_then(|rest| rest.strip_prefix(DATA_URL_BASE64))
            .is_some_and(|payload| payload == data)
}

impl From<MediaSource> for FetchSource {
    fn from(source: MediaSource) -> Self {
        match source {
            MediaSource::Url(url) => Self::Url(url),
            MediaSource::DataUrl(url) => Self::DataUrl(url),
            MediaSource::Base64 { media_type, data } => Self::Base64 { media_type, data },
            MediaSource::InlineBytes(bytes) => Self::InlineBytes(Bytes::from(bytes)),
            MediaSource::File(path) => Self::File(path),
        }
    }
}

impl FetchSource {
    pub(crate) fn kind(&self) -> u8 {
        match self {
            Self::Url(_) => 0,
            Self::Base64 { media_type, .. } if media_type.contains(',') => 4,
            Self::DataUrl(_) | Self::Base64 { .. } => 1,
            Self::InlineBytes(_) => 2,
            Self::File(_) => 3,
        }
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Url(url) | Self::DataUrl(url) => url.len(),
            Self::Base64 { media_type, data } => {
                DATA_URL_HEAD.len() + media_type.len() + DATA_URL_BASE64.len() + data.len()
            }
            Self::InlineBytes(bytes) => bytes.len(),
            Self::File(path) => path.as_os_str().len(),
        }
    }

    pub(crate) fn digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        match self {
            Self::Url(url) | Self::DataUrl(url) => {
                hasher.update(url.as_bytes());
            }
            Self::Base64 { media_type, data } => {
                hasher.update(DATA_URL_HEAD.as_bytes());
                hasher.update(media_type.as_bytes());
                hasher.update(DATA_URL_BASE64.as_bytes());
                hasher.update(data.as_bytes());
            }
            Self::InlineBytes(bytes) => {
                hasher.update(bytes);
            }
            Self::File(path) => {
                hasher.update(path.as_os_str().as_encoded_bytes());
            }
        }
        hasher.finalize().into()
    }
}

type ByteReservation<'a> = dyn Fn(usize) -> Result<(), String> + Send + Sync + 'a;

#[derive(Clone)]
pub struct MediaConnector {
    client: Client,
    policy: Arc<MediaHostPolicy>,
    resolver: Arc<MediaHostResolver>,
    allowed_local_media_path: Option<PathBuf>,
    fetch_timeout: Duration,
    video_fetch_timeout: Duration,
    fetch_retry: MediaFetchRetryConfig,
    reserve_bytes: Option<Arc<ByteReservation<'static>>>,
}

impl MediaConnector {
    /// The client is set to follow no redirect (the connector follows them hop by hop under the
    /// host policy) and to resolve through the connector's resolver.
    pub fn new(
        client: reqwest::ClientBuilder,
        config: MediaConnectorConfig,
    ) -> Result<Self, MediaConnectorError> {
        let policy = Arc::new(MediaHostPolicy::new(
            config.allowed_domains,
            config.allow_private_hosts,
        ));
        let resolver = Arc::new(MediaHostResolver::default());
        let client = client
            .redirect(redirect::Policy::none())
            .dns_resolver(Arc::clone(&resolver))
            .build()?;

        let allowed_local_media_path = if let Some(path) = config.allowed_local_media_path {
            Some(std::fs::canonicalize(path).map_err(MediaConnectorError::Io)?)
        } else {
            None
        };

        Ok(Self {
            client,
            policy,
            resolver,
            allowed_local_media_path,
            fetch_timeout: config.fetch_timeout,
            video_fetch_timeout: config.video_fetch_timeout,
            fetch_retry: config.fetch_retry,
            reserve_bytes: None,
        })
    }

    /// A copy of this connector that calls `reserve` for request memory before buffering image and
    /// video bytes and before decoding their pixels.
    pub fn with_byte_reservation(
        &self,
        reserve: impl Fn(usize) -> Result<(), String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            reserve_bytes: Some(Arc::new(reserve)),
            ..self.clone()
        }
    }

    fn byte_reservation(&self, media: &str) -> Option<&ByteReservation<'_>> {
        self.reserve_bytes.as_deref().filter(|_| media != "audio")
    }

    /// Fetch a remote image or video within the caller's remaining byte budget.
    /// Enforce the smaller limit while streaming, before buffering the response.
    pub async fn fetch_url_bytes(
        &self,
        source: &str,
        modality: crate::Modality,
        remaining: usize,
    ) -> Result<Bytes, MediaConnectorError> {
        let url =
            Url::parse(source).map_err(|err| MediaConnectorError::InvalidUrl(err.to_string()))?;
        if has_url_credentials(&url) {
            return Err(MediaConnectorError::InvalidUrl(
                "unexpected URL credentials".into(),
            ));
        }
        let (timeout, limit, media) = match modality {
            crate::Modality::Image => (self.fetch_timeout, image_max_input_bytes(), "image"),
            crate::Modality::Video => (self.video_fetch_timeout, video_max_input_bytes(), "video"),
            _ => {
                return Err(MediaConnectorError::InvalidUrl(
                    "expected image or video".into(),
                ))
            }
        };
        self.fetch_http_bytes_inner(&url, timeout, limit.min(remaining), media, true)
            .await
    }

    /// Fetch encoded image bytes without parsing the image header or pixels.
    pub async fn fetch_image_bytes(
        &self,
        source: MediaSource,
    ) -> Result<RawMedia<ImageSource>, MediaConnectorError> {
        let (bytes, source) = self
            .fetch_raw_bytes(source, self.fetch_timeout, image_max_input_bytes(), "image")
            .await?;
        let source = match source {
            RawFetchSource::Url(url) => ImageSource::Url { url },
            RawFetchSource::DataUrl => ImageSource::DataUrl,
            RawFetchSource::InlineBytes => ImageSource::InlineBytes,
            RawFetchSource::File(path) => ImageSource::File { path },
        };
        Ok(RawMedia { bytes, source })
    }

    /// Fetch encoded video bytes without decoding or sampling its frames.
    pub async fn fetch_video_bytes(
        &self,
        source: MediaSource,
    ) -> Result<RawMedia<VideoSource>, MediaConnectorError> {
        let (bytes, source) = self
            .fetch_raw_bytes(
                source,
                self.video_fetch_timeout,
                video_max_input_bytes(),
                "video",
            )
            .await?;
        let source = match source {
            RawFetchSource::Url(url) => VideoSource::Url { url },
            RawFetchSource::DataUrl => VideoSource::DataUrl,
            RawFetchSource::InlineBytes => VideoSource::InlineBytes,
            RawFetchSource::File(path) => VideoSource::File { path },
        };
        Ok(RawMedia { bytes, source })
    }

    /// Fetch encoded audio bytes without decoding its samples.
    pub async fn fetch_audio_bytes(
        &self,
        source: MediaSource,
    ) -> Result<RawMedia<AudioSource>, MediaConnectorError> {
        let (bytes, source) = self
            .fetch_raw_bytes(source, self.fetch_timeout, audio_max_input_bytes(), "audio")
            .await?;
        let source = match source {
            RawFetchSource::Url(url) => AudioSource::Url { url },
            RawFetchSource::DataUrl => AudioSource::DataUrl,
            RawFetchSource::InlineBytes => AudioSource::InlineBytes,
            RawFetchSource::File(path) => AudioSource::File { path },
        };
        Ok(RawMedia { bytes, source })
    }

    async fn allowed_local_path(&self, path: &Path) -> Result<PathBuf, MediaConnectorError> {
        let allowed_root = self
            .allowed_local_media_path
            .as_ref()
            .ok_or_else(|| MediaConnectorError::DisallowedLocalPath(path.display().to_string()))?;
        let canonical = fs::canonicalize(path)
            .await
            .map_err(MediaConnectorError::Io)?;
        if !canonical.starts_with(allowed_root) {
            return Err(MediaConnectorError::DisallowedLocalPath(
                path.display().to_string(),
            ));
        }
        Ok(canonical)
    }

    async fn fetch_raw_bytes(
        &self,
        source: MediaSource,
        budget: Duration,
        limit: usize,
        media: &'static str,
    ) -> Result<(Bytes, RawFetchSource), MediaConnectorError> {
        match source {
            MediaSource::Url(url) => {
                let parsed = Url::parse(url.as_str())
                    .map_err(|_| MediaConnectorError::InvalidUrl(url.to_string()))?;
                let bytes = self.fetch_http_bytes(&parsed, budget, limit, media).await?;
                Ok((bytes, RawFetchSource::Url(parsed.to_string())))
            }
            MediaSource::DataUrl(data_url) => {
                let bytes = decode_base64_with_limit(
                    data_url_payload(&data_url)?.trim(),
                    limit,
                    media,
                    self.byte_reservation(media),
                )?;
                Ok((bytes.into(), RawFetchSource::DataUrl))
            }
            MediaSource::Base64 { data, .. } => {
                let bytes = decode_base64_with_limit(
                    data.trim(),
                    limit,
                    media,
                    self.byte_reservation(media),
                )?;
                Ok((bytes.into(), RawFetchSource::DataUrl))
            }
            MediaSource::InlineBytes(bytes) => {
                ensure_input_byte_limit(bytes.len(), limit, media)?;
                Ok((bytes.into(), RawFetchSource::InlineBytes))
            }
            MediaSource::File(path) => {
                let canonical = self.allowed_local_path(&path).await?;
                let bytes = read_file_with_limit(&canonical, limit, media).await?;
                Ok((bytes, RawFetchSource::File(canonical)))
            }
        }
    }

    pub async fn fetch_image(
        &self,
        source: MediaSource,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        self.fetch_image_from(&source.into(), cfg).await
    }

    pub(crate) async fn fetch_image_from(
        &self,
        source: &FetchSource,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        match source {
            FetchSource::Url(url) => self.fetch_http_image(url, cfg).await,
            FetchSource::DataUrl(data_url) => self.fetch_data_url(data_url, cfg),
            FetchSource::Base64 { data, .. } => self.fetch_base64(data, cfg),
            FetchSource::InlineBytes(bytes) => Self::image_frame(
                bytes.clone(),
                cfg,
                ImageSource::InlineBytes,
                self.byte_reservation("image"),
            ),
            FetchSource::File(path) => self.fetch_file(path, cfg).await,
        }
    }

    pub async fn fetch_video(
        &self,
        source: MediaSource,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        self.fetch_video_from(&source.into(), cfg).await
    }

    pub(crate) async fn fetch_video_from(
        &self,
        source: &FetchSource,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        match source {
            FetchSource::Url(url) => self.fetch_http_video(url, cfg).await,
            FetchSource::DataUrl(data_url) => self.fetch_video_data_url(data_url, cfg).await,
            FetchSource::Base64 { data, .. } => self.fetch_video_base64(data, cfg).await,
            FetchSource::InlineBytes(bytes) => {
                self.decode_video(bytes.clone(), cfg, VideoSource::InlineBytes)
                    .await
            }
            FetchSource::File(path) => self.fetch_video_file(path, cfg).await,
        }
    }

    pub async fn fetch_audio(
        &self,
        source: MediaSource,
    ) -> Result<Arc<AudioClip>, MediaConnectorError> {
        self.fetch_audio_from(&source.into()).await
    }

    pub(crate) async fn fetch_audio_from(
        &self,
        source: &FetchSource,
    ) -> Result<Arc<AudioClip>, MediaConnectorError> {
        match source {
            FetchSource::Url(url) => self.fetch_http_audio(url).await,
            FetchSource::DataUrl(data_url) => self.fetch_audio_data_url(data_url).await,
            FetchSource::Base64 { data, .. } => self.fetch_audio_base64(data).await,
            FetchSource::InlineBytes(bytes) => {
                self.decode_audio(bytes.clone(), AudioSource::InlineBytes)
                    .await
            }
            FetchSource::File(path) => self.fetch_audio_file(path).await,
        }
    }

    async fn fetch_http_image(
        &self,
        url: &str,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        let parsed =
            Url::parse(url).map_err(|_| MediaConnectorError::InvalidUrl(url.to_string()))?;

        let bytes = self
            .fetch_http_bytes(
                &parsed,
                self.fetch_timeout,
                image_max_input_bytes(),
                "image",
            )
            .await?;
        Self::image_frame(
            bytes,
            cfg,
            ImageSource::Url {
                url: parsed.to_string(),
            },
            self.byte_reservation("image"),
        )
    }

    fn fetch_data_url(
        &self,
        data_url: &str,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        self.fetch_base64(data_url_payload(data_url)?, cfg)
    }

    fn fetch_base64(
        &self,
        data: &str,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        let reserve = self.byte_reservation("image");
        let decoded = decode_base64_with_limit(
            base64_payload(data)?,
            image_max_input_bytes(),
            "image",
            reserve,
        )?;
        Self::image_frame(decoded.into(), cfg, ImageSource::DataUrl, reserve)
    }

    async fn fetch_video_data_url(
        &self,
        data_url: &str,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        self.fetch_video_base64(data_url_payload(data_url)?, cfg)
            .await
    }

    async fn fetch_video_base64(
        &self,
        data: &str,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        let decoded = decode_base64_with_limit(
            base64_payload(data)?,
            video_max_input_bytes(),
            "video",
            self.byte_reservation("video"),
        )?;
        self.decode_video(decoded.into(), cfg, VideoSource::DataUrl)
            .await
    }

    async fn fetch_audio_data_url(
        &self,
        data_url: &str,
    ) -> Result<Arc<AudioClip>, MediaConnectorError> {
        self.fetch_audio_base64(data_url_payload(data_url)?).await
    }

    async fn fetch_audio_base64(&self, data: &str) -> Result<Arc<AudioClip>, MediaConnectorError> {
        let decoded = decode_base64_with_limit(
            base64_payload(data)?,
            audio_max_input_bytes(),
            "audio",
            None,
        )?;
        self.decode_audio(decoded.into(), AudioSource::DataUrl)
            .await
    }

    async fn fetch_file(
        &self,
        path: &Path,
        cfg: ImageFetchConfig,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        let canonical = self.allowed_local_path(path).await?;
        let bytes = read_file_with_limit(&canonical, image_max_input_bytes(), "image").await?;
        Self::image_frame(
            bytes,
            cfg,
            ImageSource::File { path: canonical },
            self.byte_reservation("image"),
        )
    }

    async fn fetch_http_video(
        &self,
        url: &str,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        let parsed =
            Url::parse(url).map_err(|_| MediaConnectorError::InvalidUrl(url.to_string()))?;

        let bytes = self
            .fetch_http_bytes(
                &parsed,
                self.video_fetch_timeout,
                video_max_input_bytes(),
                "video",
            )
            .await?;
        self.decode_video(
            bytes,
            cfg,
            VideoSource::Url {
                url: parsed.to_string(),
            },
        )
        .await
    }

    async fn fetch_http_audio(&self, url: &str) -> Result<Arc<AudioClip>, MediaConnectorError> {
        let parsed =
            Url::parse(url).map_err(|_| MediaConnectorError::InvalidUrl(url.to_string()))?;

        let bytes = self
            .fetch_http_bytes(
                &parsed,
                self.fetch_timeout,
                audio_max_input_bytes(),
                "audio",
            )
            .await?;
        self.decode_audio(
            bytes,
            AudioSource::Url {
                url: parsed.to_string(),
            },
        )
        .await
    }

    /// Byte reservations carry their peak across retries so a broken mid-body transfer does not
    /// double-charge the caller's request budget.
    async fn fetch_http_bytes(
        &self,
        url: &Url,
        budget: Duration,
        limit: usize,
        media: &'static str,
    ) -> Result<Bytes, MediaConnectorError> {
        self.fetch_http_bytes_inner(url, budget, limit, media, false)
            .await
    }

    async fn fetch_http_bytes_inner(
        &self,
        url: &Url,
        budget: Duration,
        limit: usize,
        media: &'static str,
        reject_credentials: bool,
    ) -> Result<Bytes, MediaConnectorError> {
        if !fetched_scheme(url.scheme()) {
            return Err(MediaConnectorError::UnsupportedScheme(
                url.scheme().to_string(),
            ));
        }

        let max_retries = self.fetch_retry.max_retries;
        let mut reserved_peak = 0usize;
        let mut attempt = 0u32;
        loop {
            match self
                .fetch_http_bytes_once(
                    url,
                    budget,
                    limit,
                    media,
                    reject_credentials,
                    &mut reserved_peak,
                )
                .await
            {
                Ok(bytes) => return Ok(bytes),
                Err(err) if attempt < max_retries && is_retryable_fetch_error(&err) => {
                    let delay = self.fetch_retry.backoff_delay(attempt);
                    attempt += 1;
                    warn!(
                        url = %redact_url_for_log(url),
                        media,
                        attempt,
                        max_retries,
                        delay_ms = delay.as_millis() as u64,
                        reason = %retry_error_summary(&err),
                        "transient media fetch failure; retrying"
                    );
                    if !delay.is_zero() {
                        time::sleep(delay).await;
                    }
                }
                Err(err) => return Err(err),
            }
        }
    }

    async fn fetch_http_bytes_once(
        &self,
        url: &Url,
        budget: Duration,
        limit: usize,
        media: &'static str,
        reject_credentials: bool,
        reserved_peak: &mut usize,
    ) -> Result<Bytes, MediaConnectorError> {
        let started = Instant::now();
        let timed_out = || MediaConnectorError::Timeout {
            url: redact_url_credentials(url),
            budget,
        };
        let remaining = || -> Result<Option<Duration>, MediaConnectorError> {
            if budget.is_zero() {
                return Ok(None);
            }
            budget
                .checked_sub(started.elapsed())
                .filter(|remaining| !remaining.is_zero())
                .map(Some)
                .ok_or_else(timed_out)
        };
        let mut current = url.clone();
        let mut redirects = 0;
        loop {
            if reject_credentials && has_url_credentials(&current) {
                let reason = MediaConnectorError::InvalidUrl("unexpected URL credentials".into());
                return Err(if redirects == 0 {
                    reason
                } else {
                    MediaConnectorError::DisallowedRedirect {
                        url: redact_url_credentials(url),
                        target: redact_url_credentials(&current),
                        reason: reason.to_string(),
                    }
                });
            }
            let _hop = within_budget(remaining()?, self.resolver.admit(&self.policy, &current))
                .await
                .ok_or_else(timed_out)?
                .map_err(|reason| {
                    if redirects == 0 {
                        reason
                    } else {
                        MediaConnectorError::DisallowedRedirect {
                            url: redact_url_credentials(url),
                            target: redact_url_credentials(&current),
                            reason: reason.to_string(),
                        }
                    }
                })?;
            let mut req = self.client.get(current.as_str());
            if let Some(remaining) = remaining()? {
                req = req.timeout(remaining);
            }

            let resp = req.send().await.map_err(|err| {
                if err.is_timeout() {
                    timed_out()
                } else {
                    MediaConnectorError::Http(err)
                }
            })?;

            if let Some(target) = redirect_target(&resp) {
                redirects += 1;
                if redirects > MAX_REDIRECTS {
                    return Err(MediaConnectorError::TooManyRedirects {
                        url: redact_url_credentials(url),
                        limit: MAX_REDIRECTS,
                    });
                }
                current = target.map_err(|reason| MediaConnectorError::DisallowedRedirect {
                    url: redact_url_credentials(url),
                    target: reason.target,
                    reason: reason.reason,
                })?;
                continue;
            }

            let resp = resp.error_for_status()?;
            return collect_http_body_with_limit_and_peak(
                resp,
                limit,
                media,
                self.byte_reservation(media),
                reserved_peak,
            )
            .await
            .map_err(|err| match err {
                MediaConnectorError::Http(http) if http.is_timeout() => timed_out(),
                other => other,
            });
        }
    }

    async fn fetch_video_file(
        &self,
        path: &Path,
        cfg: VideoFetchConfig,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        let canonical = self.allowed_local_path(path).await?;
        let bytes = read_file_with_limit(&canonical, video_max_input_bytes(), "video").await?;
        self.decode_video(bytes, cfg, VideoSource::File { path: canonical })
            .await
    }

    async fn fetch_audio_file(&self, path: &Path) -> Result<Arc<AudioClip>, MediaConnectorError> {
        let canonical = self.allowed_local_path(path).await?;
        let bytes = read_file_with_limit(&canonical, audio_max_input_bytes(), "audio").await?;
        self.decode_audio(bytes, AudioSource::File { path: canonical })
            .await
    }

    pub fn decode_image(
        bytes: Bytes,
        detail: ImageDetail,
        max_long_side_pixel: Option<u32>,
        transparency: TransparencyPolicy,
        source: ImageSource,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        Self::image_frame(
            bytes,
            ImageFetchConfig {
                detail,
                max_long_side_pixel,
                transparency,
            },
            source,
            None,
        )
    }

    /// Plan an image's decode and check its reservation before any pixels are materialized.
    fn image_frame(
        bytes: Bytes,
        cfg: ImageFetchConfig,
        source: ImageSource,
        reserve: Option<&ByteReservation<'_>>,
    ) -> Result<Arc<ImageFrame>, MediaConnectorError> {
        let ImageFetchConfig {
            detail,
            max_long_side_pixel,
            transparency,
        } = cfg;
        validate_max_long_side_pixel(max_long_side_pixel)?;
        ensure_input_byte_limit(bytes.len(), image_max_input_bytes(), "image")?;
        // The cap and the transparency policy change the decoded pixels, so both are part of the
        // identity the pixel cache and the backend's mm cache key off.
        let hash = hash_image_with_transparency(&bytes, max_long_side_pixel, transparency);
        // The header is enough to plan the request by; the pixels are decoded
        // when preprocessing first asks for them, which a pixel-cache hit
        // never does.
        let (size, orientation) =
            read_image_header(&bytes, max_long_side_pixel, transparency, reserve)?;

        Ok(Arc::new(
            ImageFrame::encoded(bytes, detail, source, hash, size, max_long_side_pixel)
                .with_transparency(transparency)
                .with_header_orientation(Some(orientation)),
        ))
    }

    pub async fn decode_audio(
        &self,
        bytes: Bytes,
        source: AudioSource,
    ) -> Result<Arc<AudioClip>, MediaConnectorError> {
        ensure_input_byte_limit(bytes.len(), audio_max_input_bytes(), "audio")?;
        let hash = hash_audio(&bytes);
        let decoded = decode_audio_mono_f32(bytes.clone()).await?;
        Ok(Arc::new(AudioClip::new(bytes, decoded, source, hash)))
    }

    pub async fn decode_video(
        &self,
        bytes: Bytes,
        cfg: VideoFetchConfig,
        source: VideoSource,
    ) -> Result<Arc<VideoClip>, MediaConnectorError> {
        validate_max_long_side_pixel(cfg.max_long_side_pixel)?;
        ensure_input_byte_limit(bytes.len(), video_max_input_bytes(), "video")?;
        if cfg.max_frames == 0 {
            return Err(MediaConnectorError::VideoDecode(
                "max_frames must be greater than 0".to_string(),
            ));
        }
        if cfg.min_frames == 0 {
            return Err(MediaConnectorError::VideoDecode(
                "min_frames must be greater than 0".to_string(),
            ));
        }
        if cfg.min_frames > cfg.max_frames {
            return Err(MediaConnectorError::VideoDecode(
                "min_frames must be less than or equal to max_frames".to_string(),
            ));
        }
        if !cfg.sample_fps.is_finite() || cfg.sample_fps <= 0.0 {
            return Err(MediaConnectorError::VideoDecode(
                "sample_fps must be finite and greater than 0".to_string(),
            ));
        }

        // The sampling rate, the per-frame cap and a loader rate change the decoded frames, so they
        // belong in the identity the caches key off.
        let hash = hash_video_with_config(&bytes, &cfg);
        let budget = self.reserve_bytes.as_ref().map(|reserve| {
            Arc::new(VideoByteBudget {
                reserve: Arc::clone(reserve),
                usage: Mutex::default(),
            })
        });
        let decoded = decode_video_frames(bytes.clone(), cfg, budget.as_ref()).await?;
        if let Some(budget) = budget {
            let resize_bytes = cfg
                .max_long_side_pixel
                .map_or(0, |cap| video_resize_bytes(&decoded, cap));
            budget.admit_resize(decoded.retained_bytes(), resize_bytes)?;
        }
        // Cap here, not in the ffmpeg filter chain: rawvideo is framed by ffprobe's pre-scale size
        // with no per-frame header, and the OpenCV backend never sees the filter chain.
        let decoded = cap_decoded_frames(decoded, cfg.max_long_side_pixel);

        let clip = match decoded {
            DecodedVideoFrames::Images {
                frames,
                sample_fps,
                sampling,
            } => VideoClip::new_with_sample_fps(frames, bytes, source, hash, sample_fps)
                .with_sampling(sampling),
            DecodedVideoFrames::Rgb {
                video,
                sample_fps,
                sampling,
            } => VideoClip::new_rgb_with_sample_fps(video, bytes, source, hash, sample_fps)
                .with_sampling(sampling),
        }
        .with_max_long_side_pixel(cfg.max_long_side_pixel);
        Ok(Arc::new(clip))
    }
}

struct RefusedRedirect {
    target: String,
    reason: String,
}

fn redirect_target(response: &reqwest::Response) -> Option<Result<Url, RefusedRedirect>> {
    if !matches!(
        response.status(),
        StatusCode::MOVED_PERMANENTLY
            | StatusCode::FOUND
            | StatusCode::SEE_OTHER
            | StatusCode::TEMPORARY_REDIRECT
            | StatusCode::PERMANENT_REDIRECT
    ) {
        return None;
    }
    let location = response.headers().get(LOCATION)?;
    let Ok(location) = location.to_str() else {
        return Some(Err(RefusedRedirect {
            target: "<invalid redirect location>".to_string(),
            reason: "the redirect location is not text".to_string(),
        }));
    };
    let Ok(target) = response.url().join(location) else {
        return Some(Err(RefusedRedirect {
            target: "<invalid redirect location>".to_string(),
            reason: "the redirect location is not a URL".to_string(),
        }));
    };
    if !fetched_scheme(target.scheme()) {
        return Some(Err(RefusedRedirect {
            reason: MediaConnectorError::UnsupportedScheme(target.scheme().to_string()).to_string(),
            target: redact_url_credentials(&target),
        }));
    }
    Some(Ok(target))
}

async fn within_budget<T>(
    remaining: Option<Duration>,
    future: impl std::future::Future<Output = T>,
) -> Option<T> {
    match remaining {
        Some(remaining) => time::timeout(remaining, future).await.ok(),
        None => Some(future.await),
    }
}

async fn read_file_with_limit(
    path: &Path,
    limit: usize,
    media: &'static str,
) -> Result<Bytes, MediaConnectorError> {
    let file = fs::File::open(path)
        .await
        .map_err(MediaConnectorError::Io)?;
    let limit_u64 = u64::try_from(limit).unwrap_or(u64::MAX);
    let len = file
        .metadata()
        .await
        .map_err(MediaConnectorError::Io)?
        .len();
    if len > limit_u64 {
        return Err(MediaConnectorError::PayloadTooLarge { media, limit });
    }

    // Read at most one byte beyond the limit. The post-read exact check also
    // covers a file growing after the metadata check.
    let mut reader = file.take(limit_u64.saturating_add(1));
    let mut bytes = Vec::new();
    reader
        .read_to_end(&mut bytes)
        .await
        .map_err(MediaConnectorError::Io)?;
    ensure_input_byte_limit(bytes.len(), limit, media)?;
    Ok(Bytes::from(bytes))
}

fn ensure_input_byte_limit(
    input_bytes: usize,
    limit: usize,
    media: &'static str,
) -> Result<(), MediaConnectorError> {
    checked_payload_length(0, input_bytes, limit, media).map(|_| ())
}

fn reserve_input_bytes(
    reserve: Option<&ByteReservation<'_>>,
    bytes: usize,
) -> Result<(), MediaConnectorError> {
    if let Some(reserve) = reserve.filter(|_| bytes > 0) {
        reserve(bytes).map_err(MediaConnectorError::InputBudgetExhausted)?;
    }
    Ok(())
}

#[cfg(test)]
async fn collect_http_body_with_limit(
    response: reqwest::Response,
    limit: usize,
    media: &'static str,
    reserve: Option<&ByteReservation<'_>>,
) -> Result<Bytes, MediaConnectorError> {
    let mut reserved_peak = 0usize;
    collect_http_body_with_limit_and_peak(response, limit, media, reserve, &mut reserved_peak).await
}

/// Collect an HTTP response body up to `limit` bytes, charging only increases
/// over `reserved_peak` so retries after broken transfers do not double-charge.
async fn collect_http_body_with_limit_and_peak(
    mut response: reqwest::Response,
    limit: usize,
    media: &'static str,
    reserve: Option<&ByteReservation<'_>>,
    reserved_peak: &mut usize,
) -> Result<Bytes, MediaConnectorError> {
    let declared = response.content_length().unwrap_or_default();
    if declared > limit as u64 {
        return Err(MediaConnectorError::PayloadTooLarge { media, limit });
    }
    let declared = declared as usize;
    if declared > *reserved_peak {
        reserve_input_bytes(reserve, declared - *reserved_peak)?;
        *reserved_peak = declared;
    }
    let mut body = Vec::with_capacity(declared);
    while let Some(chunk) = response.chunk().await? {
        let total = checked_payload_length(body.len(), chunk.len(), limit, media)?;
        if reserve.is_some() && total > body.capacity() {
            let old_capacity = body.capacity();
            let capacity = total.max(old_capacity.saturating_mul(2)).min(limit);
            // A moving reallocation can hold both buffers. Charge only the
            // increase over this body's previously admitted peak.
            let peak = old_capacity.saturating_add(capacity);
            reserve_input_bytes(reserve, peak.saturating_sub(*reserved_peak))?;
            *reserved_peak = (*reserved_peak).max(peak);
            body.reserve_exact(capacity - body.len());
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body.into())
}

fn is_retryable_fetch_status(status: StatusCode) -> bool {
    matches!(
        status,
        StatusCode::REQUEST_TIMEOUT
            | StatusCode::TOO_MANY_REQUESTS
            | StatusCode::INTERNAL_SERVER_ERROR
            | StatusCode::BAD_GATEWAY
            | StatusCode::SERVICE_UNAVAILABLE
            | StatusCode::GATEWAY_TIMEOUT
    )
}

fn has_url_credentials(url: &Url) -> bool {
    !url.username().is_empty() || url.password().is_some()
}

fn redact_url_credentials(url: &Url) -> String {
    let mut sanitized = url.clone();
    let _ = sanitized.set_username("");
    let _ = sanitized.set_password(None);
    sanitized.into()
}

fn redact_url_for_log(url: &Url) -> String {
    let mut sanitized = url.clone();
    let _ = sanitized.set_username("");
    let _ = sanitized.set_password(None);
    sanitized.set_query(None);
    sanitized.set_fragment(None);
    sanitized.into()
}

fn retry_error_summary(error: &MediaConnectorError) -> String {
    match error {
        MediaConnectorError::Timeout { budget, .. } => format!("timed out after {budget:?}"),
        MediaConnectorError::Http(err) => {
            if let Some(status) = err.status() {
                format!("HTTP {}", status.as_u16())
            } else if err.is_timeout() {
                "HTTP client timeout".to_string()
            } else if err.is_body() {
                "HTTP body transfer error".to_string()
            } else if err.is_decode() {
                "HTTP response decode error".to_string()
            } else {
                "HTTP transport error".to_string()
            }
        }
        _ => "transient fetch error".to_string(),
    }
}

fn is_retryable_fetch_error(error: &MediaConnectorError) -> bool {
    match error {
        MediaConnectorError::Timeout { .. } => true,
        MediaConnectorError::Http(err) => {
            if let Some(status) = err.status() {
                return is_retryable_fetch_status(status);
            }
            if err.is_builder() || err.is_redirect() || err.is_connect() {
                return false;
            }
            err.is_timeout() || err.is_body() || err.is_decode() || err.is_request()
        }
        _ => false,
    }
}

fn fetched_scheme(scheme: &str) -> bool {
    matches!(scheme, "http" | "https")
}

fn checked_payload_length(
    current: usize,
    additional: usize,
    limit: usize,
    media: &'static str,
) -> Result<usize, MediaConnectorError> {
    current
        .checked_add(additional)
        .filter(|length| *length <= limit)
        .ok_or(MediaConnectorError::PayloadTooLarge { media, limit })
}

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
static BASE64_DECODER: std::sync::LazyLock<Simd> = std::sync::LazyLock::new(|| Simd::standard(PAD));

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
)))]
static BASE64_DECODER: GeneralPurpose = STANDARD;

fn decode_base64_with_limit(
    encoded: &str,
    limit: usize,
    media: &'static str,
    reserve: Option<&ByteReservation<'_>>,
) -> Result<Vec<u8>, MediaConnectorError> {
    // A padded base64 encoding of at most `limit` bytes needs no more than ceil(limit / 3) * 4
    // input bytes; longer strings are rejected before the decoder allocates.
    let max_encoded_len = (limit as u128).div_ceil(3) * 4;
    if encoded.len() as u128 > max_encoded_len {
        return Err(MediaConnectorError::PayloadTooLarge { media, limit });
    }

    reserve_input_bytes(reserve, encoded.len().div_ceil(4).saturating_mul(3))?;
    let decoded = BASE64_DECODER.decode(encoded)?;
    checked_payload_length(0, decoded.len(), limit, media)?;
    Ok(decoded)
}

fn env_byte_limit(cache: &'static OnceLock<usize>, env_var: &str, default: usize) -> usize {
    *cache.get_or_init(|| {
        std::env::var(env_var)
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|bytes| *bytes > 0)
            .unwrap_or(default)
    })
}

/// Most encoded bytes one image input may have (`SMG_IMAGE_MAX_INPUT_BYTES`).
pub fn image_max_input_bytes() -> usize {
    env_byte_limit(
        &IMAGE_MAX_INPUT_BYTES,
        "SMG_IMAGE_MAX_INPUT_BYTES",
        DEFAULT_IMAGE_MAX_INPUT_BYTES,
    )
}

/// Most encoded bytes one video input may have (`SMG_VIDEO_MAX_INPUT_BYTES`).
pub fn video_max_input_bytes() -> usize {
    env_byte_limit(
        &VIDEO_MAX_INPUT_BYTES,
        "SMG_VIDEO_MAX_INPUT_BYTES",
        DEFAULT_VIDEO_MAX_INPUT_BYTES,
    )
}

/// Most encoded bytes one audio input may have (`SMG_AUDIO_MAX_INPUT_BYTES`).
pub fn audio_max_input_bytes() -> usize {
    env_byte_limit(
        &AUDIO_MAX_INPUT_BYTES,
        "SMG_AUDIO_MAX_INPUT_BYTES",
        DEFAULT_AUDIO_MAX_INPUT_BYTES,
    )
}

struct VideoByteBudget {
    reserve: Arc<ByteReservation<'static>>,
    usage: Mutex<VideoByteUsage>,
}

#[derive(Default)]
struct VideoByteUsage {
    peak: usize,
    retained: usize,
    planned: usize,
    output_growth: usize,
    pick_records: usize,
}

type VideoOutputReservation<'a> = (&'a VideoByteBudget, Option<usize>);

impl VideoByteBudget {
    fn admit_pick_records(&self, picks: usize) -> Result<(), MediaConnectorError> {
        let mut usage = self.usage.lock().unwrap_or_else(|error| error.into_inner());
        let bytes = picks.saturating_mul(PICK_RECORD_BYTES);
        reserve_input_bytes(
            Some(self.reserve.as_ref()),
            bytes.saturating_sub(usage.pick_records),
        )?;
        usage.pick_records = usage.pick_records.max(bytes);
        Ok(())
    }

    fn admit(&self, retained: usize, scratch: usize) -> Result<(), MediaConnectorError> {
        let mut usage = self.usage.lock().unwrap_or_else(|error| error.into_inner());
        let planned = retained.saturating_add(scratch);
        self.reserve_peak(&mut usage, planned)?;
        usage.retained = retained;
        usage.planned = planned;
        usage.output_growth = 0;
        Ok(())
    }

    fn admit_resize(&self, observed: usize, scratch: usize) -> Result<(), MediaConnectorError> {
        let mut usage = self.usage.lock().unwrap_or_else(|error| error.into_inner());
        let retained = usage
            .retained
            .saturating_add(usage.output_growth)
            .max(observed);
        self.reserve_peak(&mut usage, retained.saturating_add(scratch))
    }

    fn grow_output(
        &self,
        output: &mut Vec<u8>,
        target: usize,
        allowance: Option<usize>,
    ) -> Result<(), MediaConnectorError> {
        let old = output.capacity();
        let mut usage = self.usage.lock().unwrap_or_else(|error| error.into_inner());
        let covered = allowance.unwrap_or(usage.planned).max(old);
        // Growth can allocate the new buffer while the old one and other seek
        // runs' outputs are still live. Keep the accounting and allocation together.
        let extra = old.saturating_add(target).saturating_sub(covered);
        let peak = usage
            .planned
            .saturating_add(usage.output_growth)
            .saturating_add(extra);
        self.reserve_peak(&mut usage, peak)?;
        output
            .try_reserve_exact(target - output.len())
            .map_err(|error| {
                out_of_memory(format!(
                    "failed to reserve {target} output bytes for ffmpeg: {error}"
                ))
            })?;
        usage.output_growth = usage
            .output_growth
            .saturating_add(target.saturating_sub(covered));
        Ok(())
    }

    fn reserve_peak(
        &self,
        usage: &mut VideoByteUsage,
        peak: usize,
    ) -> Result<(), MediaConnectorError> {
        reserve_input_bytes(Some(self.reserve.as_ref()), peak.saturating_sub(usage.peak))?;
        usage.peak = usage.peak.max(peak);
        Ok(())
    }
}

enum DecodedVideoFrames {
    Images {
        frames: Vec<image::DynamicImage>,
        sample_fps: f64,
        sampling: Option<VideoSamplingInfo>,
    },
    Rgb {
        video: DecodedRgbVideo,
        sample_fps: f64,
        sampling: Option<VideoSamplingInfo>,
    },
}

impl DecodedVideoFrames {
    fn retained_bytes(&self) -> usize {
        match self {
            Self::Images { frames, .. } => frames
                .iter()
                .map(|frame| frame.as_bytes().len())
                .fold(0, usize::saturating_add),
            Self::Rgb { video, .. } => video.data.len(),
        }
    }
}

async fn decode_video_frames(
    bytes: Bytes,
    cfg: VideoFetchConfig,
    budget: Option<&Arc<VideoByteBudget>>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    match video_decode_backend_override() {
        Some("ffmpeg") => decode_video_bytes_with_ffmpeg(bytes, cfg, budget.map(Arc::as_ref)).await,
        backend @ (Some("opencv") | None) => {
            #[cfg(feature = "opencv-video")]
            {
                if !opencv_takes_client_file(&bytes) {
                    return decode_video_bytes_with_ffmpeg(bytes, cfg, budget.map(Arc::as_ref))
                        .await;
                }
                let input_bytes = bytes.len();
                let opencv_bytes = bytes.clone();
                let decode_budget = budget.cloned();
                let result = task::spawn_blocking(move || {
                    decode_video_with_opencv_bytes_logged(
                        opencv_bytes,
                        input_bytes,
                        cfg,
                        decode_budget.as_deref(),
                    )
                })
                .await
                .map_err(MediaConnectorError::Blocking)?;
                let (event, fallback) = if backend.is_some() {
                    (
                        "smg_mm_timing video_decode_opencv_buffer_fallback",
                        "tempfile OpenCV fallback",
                    )
                } else {
                    (
                        "smg_mm_timing video_decode_auto_opencv_fallback",
                        "tempfile fallback",
                    )
                };
                opencv_frames_or_fallback(
                    result,
                    event,
                    "buffered OpenCV decode",
                    fallback,
                    async move {
                        Box::pin(decode_video_bytes_with_tempfile(bytes, cfg, budget)).await
                    },
                )
                .await
            }
            #[cfg(not(feature = "opencv-video"))]
            if backend.is_some() {
                Err(decoder_unavailable(
                    "SMG_VIDEO_DECODE_BACKEND=opencv requires the opencv-video feature".to_string(),
                ))
            } else {
                decode_video_bytes_with_ffmpeg(bytes, cfg, budget.map(Arc::as_ref)).await
            }
        }
        Some(backend) => Err(decoder_unavailable(format!(
            "unsupported SMG_VIDEO_DECODE_BACKEND={backend}; expected auto, opencv, or ffmpeg"
        ))),
    }
}

#[cfg(feature = "opencv-video")]
async fn decode_video_bytes_with_tempfile(
    bytes: Bytes,
    cfg: VideoFetchConfig,
    budget: Option<&Arc<VideoByteBudget>>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let input_bytes = bytes.len();
    let input_file = {
        let bytes = bytes.clone();
        task::spawn_blocking(move || write_temp_video_file(&std::env::temp_dir(), &bytes))
            .await
            .map_err(MediaConnectorError::Blocking)??
    };
    decode_video_frames_from_path(input_file.path(), input_bytes, cfg, budget).await
}

/// A reservation the loader was refused starts no fallback: a second decode would ask a process
/// just refused memory for the clip again.
#[cfg(any(feature = "opencv-video", test))]
async fn opencv_frames_or_fallback(
    loaded: Result<DecodedVideoFrames, MediaConnectorError>,
    event: &'static str,
    first: &'static str,
    second: &'static str,
    fallback: impl std::future::Future<Output = Result<DecodedVideoFrames, MediaConnectorError>>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let error = match loaded {
        Ok(frames) => return Ok(frames),
        Err(error) if is_out_of_memory(&error) => return Err(error),
        Err(error) => error,
    };
    if log_video_decode_timing_enabled() {
        info!(error = %error, "{event}");
    }
    fallback.await.map_err(|fallback_error| {
        let message = format!("{first} failed: {error}; {second} failed: {fallback_error}");
        fallback_failed(error, fallback_error, message)
    })
}

fn fallback_failed(
    first: MediaConnectorError,
    fallback: MediaConnectorError,
    message: String,
) -> MediaConnectorError {
    if matches!(fallback, MediaConnectorError::InputBudgetExhausted(_)) {
        return fallback;
    }
    MediaConnectorError::fallback_failed(first, fallback, message, MediaConnectorError::VideoDecode)
}

fn decoder_unavailable(message: String) -> MediaConnectorError {
    MediaConnectorError::decoder_unavailable(message)
}

async fn decode_video_bytes_with_ffmpeg(
    bytes: Bytes,
    cfg: VideoFetchConfig,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let input_bytes = bytes.len();
    let input_file = {
        let bytes = bytes.clone();
        task::spawn_blocking(move || write_temp_video_file(&std::env::temp_dir(), &bytes))
            .await
            .map_err(MediaConnectorError::Blocking)??
    };
    let input_path = input_file.path().to_path_buf();
    decode_video_with_ffmpeg(&input_path, input_bytes, cfg, budget).await
}

#[cfg(feature = "opencv-video")]
async fn decode_video_frames_from_path(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    budget: Option<&Arc<VideoByteBudget>>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    match video_decode_backend_override() {
        Some("ffmpeg") => {
            decode_video_with_ffmpeg(input_path, input_bytes, cfg, budget.map(Arc::as_ref)).await
        }
        backend @ (Some("opencv") | None) => {
            let opencv_input_path = input_path.to_path_buf();
            let decode_budget = budget.cloned();
            let result = task::spawn_blocking(move || {
                decode_video_with_opencv_logged(
                    &opencv_input_path,
                    input_bytes,
                    cfg,
                    decode_budget.as_deref(),
                )
            })
            .await
            .map_err(MediaConnectorError::Blocking)?;
            if backend.is_some() {
                return result;
            }
            opencv_frames_or_fallback(
                result,
                "smg_mm_timing video_decode_auto_opencv_fallback",
                "OpenCV decode",
                "ffmpeg fallback",
                decode_video_with_ffmpeg(input_path, input_bytes, cfg, budget.map(Arc::as_ref)),
            )
            .await
        }
        Some(backend) => Err(decoder_unavailable(format!(
            "unsupported SMG_VIDEO_DECODE_BACKEND={backend}; expected auto, opencv, or ffmpeg"
        ))),
    }
}

#[cfg(feature = "opencv-video")]
fn decode_video_with_opencv_logged(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let started = Instant::now();
    let result = decode_video_with_opencv_file(input_path, cfg, budget);
    match &result {
        Ok(_) => log_video_decode_backend_timing("opencv", started, input_bytes, cfg, None),
        Err(error) => {
            log_video_decode_backend_timing("opencv", started, input_bytes, cfg, Some(error));
        }
    }
    result
}

#[cfg(feature = "opencv-video")]
fn decode_video_with_opencv_bytes_logged(
    bytes: Bytes,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let started = Instant::now();
    let result = decode_video_with_opencv_bytes(bytes, cfg, budget);
    match &result {
        Ok(_) => log_video_decode_backend_timing("opencv_buffer", started, input_bytes, cfg, None),
        Err(error) => {
            log_video_decode_backend_timing(
                "opencv_buffer",
                started,
                input_bytes,
                cfg,
                Some(error),
            );
        }
    }
    result
}

/// Probed once; `None` when video decodes here.
pub fn missing_video_decoder() -> Option<&'static str> {
    VIDEO_DECODER_GAP
        .get_or_init(|| probe_video_decoder_gap(executable_starts))
        .as_deref()
}

fn probe_video_decoder_gap(starts: impl Fn(&str) -> std::io::Result<()>) -> Option<String> {
    match video_decode_backend_override() {
        Some("opencv") => {
            if cfg!(feature = "opencv-video") {
                return None;
            }
            return Some(
                "SMG_VIDEO_DECODE_BACKEND=opencv requires the opencv-video feature".to_string(),
            );
        }
        Some("ffmpeg") => {}
        Some(backend) => {
            return Some(format!(
                "unsupported SMG_VIDEO_DECODE_BACKEND={backend}; expected auto, opencv, or ffmpeg"
            ));
        }
        None => {
            if cfg!(feature = "opencv-video") {
                return None;
            }
        }
    }
    match starts("ffmpeg") {
        Ok(()) => None,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(
            "ffmpeg executable not found; install ffmpeg to decode video_url inputs".to_string(),
        ),
        Err(e) => Some(format!("ffmpeg could not be started: {e}")),
    }
}

fn executable_starts(program: &str) -> std::io::Result<()> {
    let status = std::process::Command::new(program)
        .arg("-version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    if status.success() {
        Ok(())
    } else {
        Err(std::io::Error::other(format!("exited with {status}")))
    }
}

fn video_decode_backend_override() -> Option<&'static str> {
    VIDEO_DECODE_BACKEND
        .get_or_init(|| {
            let backend = std::env::var("SMG_VIDEO_DECODE_BACKEND")
                .ok()?
                .trim()
                .to_ascii_lowercase();
            match backend.as_str() {
                "" | "auto" => None,
                _ => Some(backend),
            }
        })
        .as_deref()
}

/// A later call, or one after `SMG_LOG_MM_TIMING` was already read, is a no-op.
pub fn init_log_video_decode_timing(enabled: bool) {
    let _ = LOG_VIDEO_DECODE_TIMING.set(enabled);
}

fn log_video_decode_timing_enabled() -> bool {
    *LOG_VIDEO_DECODE_TIMING.get_or_init(|| {
        std::env::var("SMG_LOG_MM_TIMING")
            .map(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
            .unwrap_or(false)
    })
}

fn log_video_decode_backend_timing(
    backend: &str,
    started: Instant,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    error: Option<&MediaConnectorError>,
) {
    if !log_video_decode_timing_enabled() {
        return;
    }
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    match error {
        Some(error) => info!(
            backend,
            ok = false,
            input_bytes,
            min_frames = cfg.min_frames,
            max_frames = cfg.max_frames,
            sample_fps = cfg.sample_fps,
            elapsed_ms,
            error = %error,
            "smg_mm_timing video_decode_backend"
        ),
        None => info!(
            backend,
            ok = true,
            input_bytes,
            min_frames = cfg.min_frames,
            max_frames = cfg.max_frames,
            sample_fps = cfg.sample_fps,
            elapsed_ms,
            "smg_mm_timing video_decode_backend"
        ),
    }
}

#[cfg(feature = "opencv-video")]
fn decode_video_with_opencv_file(
    input_path: &Path,
    cfg: VideoFetchConfig,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let input = input_path.to_str().ok_or_else(|| {
        MediaConnectorError::VideoDecode(format!(
            "OpenCV video path is not valid UTF-8: {}",
            input_path.display()
        ))
    })?;

    let active_decode = ActiveVideoDecode::enter();
    let decoder_threads = decoder_threads(active_decode.count(), None);
    let capture = open_opencv_video_capture(input, decoder_threads)?;
    decode_video_from_opencv_capture(capture, cfg, budget)
}

#[cfg(feature = "opencv-video")]
fn decode_video_with_opencv_bytes(
    bytes: Bytes,
    cfg: VideoFetchConfig,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let active_decode = ActiveVideoDecode::enter();
    let decoder_threads = decoder_threads(active_decode.count(), None);
    let capture = open_opencv_video_capture_from_buffer(bytes, decoder_threads)?;
    decode_video_from_opencv_capture(capture, cfg, budget)
}

#[cfg(feature = "opencv-video")]
trait OpenCvCaptureOwner {
    fn capture_mut(&mut self) -> &mut videoio::VideoCapture;
}

#[cfg(feature = "opencv-video")]
impl OpenCvCaptureOwner for videoio::VideoCapture {
    fn capture_mut(&mut self) -> &mut videoio::VideoCapture {
        self
    }
}

#[cfg(feature = "opencv-video")]
impl OpenCvCaptureOwner for BufferedCapture {
    fn capture_mut(&mut self) -> &mut videoio::VideoCapture {
        self.capture_mut()
    }
}

#[cfg(feature = "opencv-video")]
fn decode_video_from_opencv_capture<C>(
    mut capture: C,
    cfg: VideoFetchConfig,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError>
where
    C: OpenCvCaptureOwner,
{
    let capture = capture.capture_mut();
    let total_frames = capture
        .get(videoio::CAP_PROP_FRAME_COUNT)
        .map_err(opencv_decode_error)?
        .round()
        .max(0.0) as usize;
    if total_frames == 0 {
        return Err(MediaConnectorError::VideoDecode(
            "OpenCV reported zero video frames".to_string(),
        ));
    }

    let fps = capture
        .get(videoio::CAP_PROP_FPS)
        .map_err(opencv_decode_error)?;
    let width = capture
        .get(videoio::CAP_PROP_FRAME_WIDTH)
        .map_err(opencv_decode_error)?;
    let height = capture
        .get(videoio::CAP_PROP_FRAME_HEIGHT)
        .map_err(opencv_decode_error)?;
    let frame_size = if width > 0.0 && height > 0.0 {
        rawvideo_frame_size(width as u32, height as u32)?
    } else {
        0
    };
    ensure_video_picks_fit(
        total_frames,
        fps,
        frame_size,
        cfg,
        video_max_decoded_bytes(),
        budget,
    )?;
    let frame_indices = sampled_frame_indices(total_frames, fps, cfg);
    if frame_indices.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "OpenCV video sampling produced no frame indices".to_string(),
        ));
    }

    let sampled_frame_counts = counted_frame_indices(&frame_indices);
    let unique_frame_count = sampled_frame_counts.len();
    if let Some(budget) = budget {
        let planned = if frame_size == 0 {
            video_max_decoded_bytes()
        } else {
            frame_size
                .saturating_mul(unique_frame_count)
                .min(video_max_decoded_bytes())
        };
        budget.admit(planned, frame_size)?;
    }
    let mut admitted_capacity = 0;
    let mut admitted_bgr = frame_size;
    let mut rgb_output = None;
    let mut frames = Vec::new();
    frames.try_reserve(frame_indices.len()).map_err(|e| {
        out_of_memory(format!(
            "failed to reserve {} decoded video frame records: {e}",
            frame_indices.len()
        ))
    })?;
    let mut bgr_frame = Mat::default();

    let timeout = video_process_timeout();
    let started = Instant::now();
    // Reach each sampled frame by sequential `grab`, not `set(CAP_PROP_POS_FRAMES)`, which flushes
    // and re-seeks the decoder on every call; this matches vLLM's OpenCV backend.
    let mut decoded_pos: i64 = -1;
    for (idx, repeat_count) in sampled_frame_counts {
        if started.elapsed() >= timeout {
            return Err(MediaConnectorError::VideoDecode(format!(
                "OpenCV timed out after {:.3} seconds",
                timeout.as_secs_f64()
            )));
        }

        while decoded_pos + 1 < idx as i64 {
            if started.elapsed() >= timeout {
                return Err(MediaConnectorError::VideoDecode(format!(
                    "OpenCV timed out after {:.3} seconds",
                    timeout.as_secs_f64()
                )));
            }
            if !capture.grab().map_err(opencv_decode_error)? {
                return Err(MediaConnectorError::VideoDecode(format!(
                    "OpenCV could not grab intervening frame to reach sampled frame {idx}"
                )));
            }
            decoded_pos += 1;
        }

        let read_successful = capture.read(&mut bgr_frame).map_err(opencv_decode_error)?;
        decoded_pos = idx as i64;
        if !read_successful || bgr_frame.empty() {
            continue;
        }

        let decoded_width = u32::try_from(bgr_frame.cols()).map_err(|_| {
            MediaConnectorError::VideoDecode(format!(
                "OpenCV produced invalid RGB frame width: {}",
                bgr_frame.cols()
            ))
        })?;
        let decoded_height = u32::try_from(bgr_frame.rows()).map_err(|_| {
            MediaConnectorError::VideoDecode(format!(
                "OpenCV produced invalid RGB frame height: {}",
                bgr_frame.rows()
            ))
        })?;
        let frame_size = rawvideo_frame_size(decoded_width, decoded_height)?;
        let mut bgr_grew = false;
        if budget.is_some() {
            let bgr_bytes = bgr_frame
                .step1(0)
                .map_err(opencv_decode_error)?
                .saturating_mul(bgr_frame.elem_size1())
                .saturating_mul(decoded_height as usize);
            bgr_grew = bgr_bytes > admitted_bgr;
            admitted_bgr = admitted_bgr.max(bgr_bytes);
        }
        if rgb_output.is_none() {
            let decoded_bytes = frame_size.checked_mul(unique_frame_count).ok_or_else(|| {
                MediaConnectorError::VideoDecode(
                    "decoded video byte size overflow while reserving RGB frames".to_string(),
                )
            })?;
            ensure_decoded_byte_limit(decoded_bytes)?;
            if let Some(budget) = budget {
                budget.admit(decoded_bytes, admitted_bgr)?;
                admitted_capacity = decoded_bytes;
            }
            rgb_output = Some(RgbOutputBuffer::with_capacity(decoded_bytes)?);
        }
        let output = rgb_output.as_mut().ok_or_else(|| {
            MediaConnectorError::VideoDecode("missing OpenCV RGB output buffer".to_string())
        })?;
        let new_len = output.len().checked_add(frame_size).ok_or_else(|| {
            MediaConnectorError::VideoDecode(
                "decoded video byte size overflow while appending RGB frame".to_string(),
            )
        })?;
        ensure_decoded_byte_limit(new_len)?;
        if let Some(budget) = budget {
            if new_len > admitted_capacity {
                let capacity = new_len.max(admitted_capacity.saturating_mul(2));
                budget.admit(capacity, admitted_capacity.saturating_add(admitted_bgr))?;
                admitted_capacity = capacity;
            } else if bgr_grew {
                budget.admit(admitted_capacity, admitted_bgr)?;
            }
        }
        let (offset, len) = output.push_bgr(&bgr_frame, decoded_width, decoded_height)?;
        let frame = DecodedRgbFrame {
            width: decoded_width,
            height: decoded_height,
            offset,
            len,
        };
        for _ in 0..repeat_count {
            frames.push(frame.clone());
        }
    }

    if frames.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "OpenCV produced no readable sampled frames".to_string(),
        ));
    }
    if frames.len() != frame_indices.len() {
        return Err(MediaConnectorError::VideoDecode(format!(
            "OpenCV produced {} sampled frames, expected {}",
            frames.len(),
            frame_indices.len()
        )));
    }

    let data = rgb_output
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode("OpenCV produced no RGB output".to_string())
        })?
        .into_bytes();
    let source_fps = (fps.is_finite() && fps > 0.0).then_some(fps);
    let sample_fps = match (cfg.sampling, source_fps) {
        (FrameSampling::SteppedGroups { .. } | FrameSampling::Interval, Some(source_fps)) => {
            loader_sampled_fps(frame_indices.len(), total_frames, source_fps)
        }
        _ => effective_sample_fps(source_fps.map(|fps| total_frames as f64 / fps), cfg),
    };
    let sampling = source_fps.map(|source_fps| VideoSamplingInfo {
        source_fps,
        frame_indices,
    });
    Ok(DecodedVideoFrames::Rgb {
        video: DecodedRgbVideo::new(data, frames),
        sample_fps,
        sampling,
    })
}

#[cfg(feature = "opencv-video")]
fn open_opencv_video_capture_from_buffer(
    bytes: Bytes,
    decoder_threads: i32,
) -> Result<BufferedCapture, MediaConnectorError> {
    open_capture(bytes, decoder_threads).map_err(|error| {
        MediaConnectorError::VideoDecode(format!("OpenCV could not open video buffer: {error}"))
    })
}

#[cfg(feature = "opencv-video")]
fn open_opencv_video_capture(
    input: &str,
    decoder_threads: i32,
) -> Result<videoio::VideoCapture, MediaConnectorError> {
    // CAP_PROP_N_THREADS is referenced by its numeric ID to stay compatible with pre-4.8 headers;
    // unsupported backends reject it and use the parameter-free fallback.
    const CAP_PROP_N_THREADS: i32 = 70;
    let params = Vector::from_slice(&[CAP_PROP_N_THREADS, decoder_threads]);
    if let Ok(capture) =
        videoio::VideoCapture::from_file_with_params(input, videoio::CAP_FFMPEG, &params)
    {
        if capture.is_opened().map_err(opencv_decode_error)? {
            return Ok(capture);
        }
    }

    for backend in [videoio::CAP_FFMPEG, videoio::CAP_ANY] {
        let Ok(capture) = videoio::VideoCapture::from_file(input, backend) else {
            continue;
        };
        if capture.is_opened().map_err(opencv_decode_error)? {
            return Ok(capture);
        }
    }

    Err(MediaConnectorError::VideoDecode(format!(
        "OpenCV could not open video: {input}"
    )))
}

struct ActiveVideoDecode {
    count: usize,
}

impl ActiveVideoDecode {
    #[cfg(feature = "opencv-video")]
    fn enter() -> Self {
        ACTIVE_VIDEO_DECODES.fetch_add(1, Ordering::AcqRel);
        // Let a burst of decode tasks become visible before dividing the CPU budget; the fixed
        // window also covers blocking-pool ramp-up.
        std::thread::sleep(DECODE_BURST_COALESCE);
        Self {
            count: ACTIVE_VIDEO_DECODES.load(Ordering::Acquire),
        }
    }

    async fn enter_async() -> Self {
        ACTIVE_VIDEO_DECODES.fetch_add(1, Ordering::AcqRel);
        // The guard owns the count from here on, so a task stopped during the
        // wait gives its count back.
        let mut decode = Self { count: 0 };
        time::sleep(DECODE_BURST_COALESCE).await;
        decode.count = ACTIVE_VIDEO_DECODES.load(Ordering::Acquire);
        decode
    }

    fn count(&self) -> usize {
        self.count
    }
}

impl Drop for ActiveVideoDecode {
    fn drop(&mut self) {
        ACTIVE_VIDEO_DECODES.fetch_sub(1, Ordering::AcqRel);
    }
}

fn estimated_h264_decoded_pixels(
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
) -> Option<u64> {
    let metadata = metadata.filter(|meta| meta.single_h264_track)?;
    let frames = selection
        .map(FrameSelection::sequential_frames)
        .filter(|&frames| frames > 0)
        .or_else(|| metadata.total_frames.filter(|&frames| frames > 0))
        .or_else(|| {
            let frames = (metadata.duration_seconds? * metadata.source_fps?).round();
            (frames.is_finite() && frames >= 1.0).then_some(frames as usize)
        })?;
    u64::from(metadata.width)
        .checked_mul(u64::from(metadata.height))?
        .checked_mul(frames as u64)
}

fn decoder_threads(active_decodes: usize, h264_decoded_pixels: Option<u64>) -> i32 {
    let available = *AVAILABLE_DECODE_CPUS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|parallelism| parallelism.get())
            .unwrap_or(1)
    });
    adaptive_decoder_threads(available, active_decodes, h264_decoded_pixels)
}

fn adaptive_decoder_threads(
    available_cpus: usize,
    active_decodes: usize,
    h264_decoded_pixels: Option<u64>,
) -> i32 {
    let available_cpus = available_cpus.max(1);
    let active_decodes = active_decodes.max(1);

    if active_decodes >= LOW_CONCURRENCY_LIMIT && active_decodes >= available_cpus {
        return 1;
    }

    let (decoder_budget, max_threads) = if active_decodes <= LOW_CONCURRENCY_LIMIT {
        let max_threads = if active_decodes <= 2 { 16 } else { 8 };
        (
            available_cpus.saturating_mul(LOW_CONCURRENCY_CPU_MULTIPLIER),
            max_threads,
        )
    } else {
        (
            available_cpus
                .saturating_mul(HIGH_CONCURRENCY_CPU_BUDGET_NUMERATOR)
                .div_ceil(HIGH_CONCURRENCY_CPU_BUDGET_DENOMINATOR),
            MAX_DECODER_THREADS,
        )
    };

    let base_threads = (decoder_budget.max(1) / active_decodes).clamp(1, max_threads);
    let threads = match h264_decoded_pixels {
        // A lone H.264 decode only: capping bursts regressed, and other codecs are unmeasured.
        Some(pixels) if active_decodes == 1 && pixels > 0 => {
            if available_cpus == 1 {
                1
            } else if pixels <= SMALL_WORK_DECODED_PIXELS {
                base_threads.min(2)
            } else if pixels <= MEDIUM_WORK_DECODED_PIXELS {
                base_threads.min(4)
            } else {
                base_threads
            }
        }
        _ => base_threads,
    };
    threads as i32
}

/// The source index of each output frame of a clip of `total_frames` at `fps` under `cfg`, in
/// order, with repeats kept.
pub fn sampled_frame_indices(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> Vec<usize> {
    match cfg.sampling {
        FrameSampling::UpTo { max_frames } => up_to_frame_indices(
            total_frames,
            rate_bounded_budget(max_frames, total_frames, fps, cfg.loader_fps),
        ),
        FrameSampling::UpToThenRate { max_frames, .. } => resampled_after_loader(
            up_to_frame_indices(total_frames, max_frames),
            total_frames,
            fps,
            cfg,
        ),
        FrameSampling::RateWalk {
            max_frames,
            temporal_patch_size,
        } => rate_walk_frame_indices(
            total_frames,
            fps,
            cfg.sample_fps,
            max_frames,
            temporal_patch_size,
        ),
        FrameSampling::SteppedGroups {
            temporal_patch_size,
            max_frames,
        } => stepped_group_frame_indices(
            total_frames,
            fps,
            cfg.sample_fps,
            cfg.min_frames,
            temporal_patch_size,
            max_frames,
        ),
        _ if total_frames == 0 => Vec::new(),
        FrameSampling::Even => even_frame_indices(total_frames, fps, cfg),
        FrameSampling::EvenRounded => even_rounded_frame_indices(total_frames, fps, cfg),
        FrameSampling::Interval => interval_frame_indices(total_frames, fps, cfg),
        FrameSampling::TemporalGroups {
            frame_factor,
            max_frames,
        } => temporal_group_frame_indices(
            total_frames,
            fps,
            cfg.sample_fps,
            frame_factor,
            max_frames,
        ),
    }
}

const ASSUMED_FPS: f64 = 24.0;

fn temporal_group_frame_indices(
    total_frames: usize,
    fps: f64,
    sample_fps: f64,
    frame_factor: usize,
    max_frames: usize,
) -> Vec<usize> {
    let factor = frame_factor.max(1);
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        ASSUMED_FPS
    };
    let by_rate = (total_frames as f64 * sample_fps / fps) as usize;
    let count = by_rate.min(max_frames).min(total_frames);
    let count = (count / factor * factor).max(factor).min(total_frames);
    torch_linspace_indices(total_frames, count)
}

fn stepped_group_frame_indices(
    total_frames: usize,
    fps: f64,
    sample_fps: f64,
    min_frames: usize,
    temporal_patch_size: usize,
    max_frames: usize,
) -> Vec<usize> {
    const LOADER_MAX_FRAMES: usize = 768;
    const LOADER_MAX_FPS: f64 = 30.0;
    if !(fps.is_finite() && fps > 0.0) || total_frames == 0 {
        return Vec::new();
    }
    let factor = temporal_patch_size.max(1);
    let max_frames = max_frames.min(LOADER_MAX_FRAMES).min(total_frames) / factor * factor;
    let by_rate = total_frames as f64 / fps * sample_fps.min(LOADER_MAX_FPS);
    let count = by_rate
        .max(min_frames as f64)
        .min(max_frames as f64)
        .min(total_frames as f64);
    let count = (count / factor as f64).floor() as usize * factor;
    if count == 0 {
        return Vec::new();
    }
    let step = total_frames as f64 / count as f64;
    let steps = (total_frames as f64 / step).ceil() as usize;
    let last = total_frames - 1;
    (0..steps)
        .map(|index| (((index as f64 * step) as f32) as usize).min(last))
        .collect()
}

fn torch_linspace_indices(total_frames: usize, count: usize) -> Vec<usize> {
    if total_frames == 0 || count == 0 {
        return Vec::new();
    }
    if count == 1 {
        return vec![0];
    }
    let start = 0.0_f32;
    let end = (total_frames - 1) as f32;
    let step = (end - start) / (count - 1) as f32;
    let halfway = count / 2;
    (0..count)
        .map(|index| {
            let position = if index < halfway {
                step.mul_add(index as f32, start)
            } else {
                (-step).mul_add((count - 1 - index) as f32, end)
            };
            position as usize
        })
        .collect()
}

/// numpy's two roundings can land a pick one frame below the exact quotient (31 frames, 23 picks:
/// position 11 is frame 14).
fn up_to_frame_indices(total_frames: usize, max_frames: usize) -> Vec<usize> {
    let count = up_to_frame_count(total_frames, max_frames);
    if count < total_frames {
        numpy_linspace_indices(0.0, (total_frames - 1) as f64, count)
    } else {
        spread_evenly(total_frames, count)
    }
}

fn up_to_frame_count(total_frames: usize, max_frames: usize) -> usize {
    total_frames.min(max_frames).max(1)
}

fn rate_bounded_budget(
    max_frames: usize,
    total_frames: usize,
    fps: f64,
    loader_fps: Option<f64>,
) -> usize {
    let Some(rate) = loader_fps.filter(|rate| rate.is_finite() && *rate > 0.0) else {
        return max_frames;
    };
    let duration = if fps.is_finite() && fps > 0.0 {
        total_frames as f64 / fps
    } else {
        0.0
    };
    let by_rate = (duration * rate).floor();
    if by_rate < max_frames as f64 {
        by_rate as usize
    } else {
        max_frames
    }
}

/// A claim at least two frames too long gives way to the visible count (vLLM's end-of-stream
/// check); any other claim stands.
fn loader_frame_total(claimed: usize, visible: usize) -> usize {
    if visible > 0 && visible < claimed.saturating_sub(1) {
        visible
    } else {
        claimed
    }
}

fn loader_frame_indices(claimed: usize, visible: usize, max_frames: usize) -> Vec<usize> {
    read_before_the_end(
        up_to_frame_indices(loader_frame_total(claimed, visible), max_frames),
        claimed,
        visible,
    )
}

fn read_before_the_end(picks: Vec<usize>, claimed: usize, visible: usize) -> Vec<usize> {
    if visible >= claimed {
        return picks;
    }
    picks.into_iter().filter(|index| *index < visible).collect()
}

fn loader_frames(
    claimed: usize,
    visible: usize,
    fps: f64,
    cfg: VideoFetchConfig,
) -> (usize, Vec<usize>) {
    let total_frames = loader_frame_total(claimed, visible);
    let picks = match cfg.sampling {
        FrameSampling::RateWalk {
            max_frames,
            temporal_patch_size,
        } => read_before_the_end(
            rate_walk_frame_indices(
                total_frames,
                fps,
                cfg.sample_fps,
                max_frames,
                temporal_patch_size,
            ),
            claimed,
            visible,
        ),
        FrameSampling::SteppedGroups {
            temporal_patch_size,
            max_frames,
        } => read_before_the_end(
            stepped_group_frame_indices(
                total_frames,
                fps,
                cfg.sample_fps,
                cfg.min_frames,
                temporal_patch_size,
                max_frames,
            ),
            claimed,
            visible,
        ),
        FrameSampling::UpTo { max_frames } => loader_frame_indices(
            claimed,
            visible,
            rate_bounded_budget(max_frames, total_frames, fps, cfg.loader_fps),
        ),
        FrameSampling::UpToThenRate { max_frames, .. } => resampled_after_loader(
            loader_frame_indices(claimed, visible, max_frames),
            total_frames,
            fps,
            cfg,
        ),
        FrameSampling::EvenRounded if visible == 0 => Vec::new(),
        FrameSampling::EvenRounded => read_before_the_end(
            sampled_frame_indices(total_frames, fps, cfg),
            claimed,
            visible,
        ),
        FrameSampling::Even | FrameSampling::Interval | FrameSampling::TemporalGroups { .. } => {
            sampled_frame_indices(total_frames, fps, cfg)
        }
    };
    (total_frames, picks)
}

fn resampled_after_loader(
    picks: Vec<usize>,
    total_frames: usize,
    fps: f64,
    cfg: VideoFetchConfig,
) -> Vec<usize> {
    let FrameSampling::UpToThenRate {
        rate_max_frames, ..
    } = cfg.sampling
    else {
        return picks;
    };
    if picks.len() != total_frames {
        return picks;
    }
    glm5_next_frame_indices(total_frames, fps, cfg.sample_fps, rate_max_frames).unwrap_or(picks)
}

fn glm5_next_frame_count(
    total_frames: usize,
    fps: f64,
    target_fps: f64,
    max_frames: usize,
) -> usize {
    if fps.is_finite() && fps > 0.0 {
        ((total_frames as f64 / fps * target_fps) as usize).min(max_frames)
    } else {
        0
    }
}

fn glm5_next_frame_indices(
    total_frames: usize,
    fps: f64,
    target_fps: f64,
    max_frames: usize,
) -> Option<Vec<usize>> {
    let extract = glm5_next_frame_count(total_frames, fps, target_fps, max_frames);
    if extract == 0 {
        return None;
    }
    let duration = total_frames as f64 / fps;
    let max_seconds = duration.trunc();
    let last = (total_frames - 1) as f64;
    let mut picks = if total_frames < extract {
        numpy_linspace_indices(0.0, last, extract)
    } else {
        let duration_per_frame = 1.0 / fps;
        let interval = 1.0 / target_fps;
        let mut current_second = 0.0;
        let mut picks = Vec::new();
        for index in 0..total_frames {
            if index as f64 * duration_per_frame >= current_second {
                current_second += interval;
                picks.push(index);
                // One excess pick selects the full-clip spread below.
                if current_second >= max_seconds || picks.len() > extract {
                    break;
                }
            }
        }
        picks
    };
    if picks.len() < extract {
        let (start, end) = match (picks.first(), picks.last()) {
            (Some(&start), Some(&end)) => (start as f64, end as f64),
            _ => (0.0, last),
        };
        picks = numpy_linspace_indices(start, end, extract);
    } else if picks.len() > extract {
        picks = numpy_linspace_indices(0.0, last, extract);
    }
    let mut seen = HashSet::new();
    picks.retain(|index| seen.insert(*index));
    let last_pick = *picks.last()?;
    if picks.len() % 2 == 1 {
        picks.push(last_pick);
    }
    Some(picks)
}

fn rate_walk_frame_indices(
    total_frames: usize,
    fps: f64,
    rate: f64,
    max_frames: usize,
    temporal_patch_size: usize,
) -> Vec<usize> {
    if !(fps.is_finite() && fps > 0.0)
        || !(rate.is_finite() && rate > 0.0)
        || temporal_patch_size == 0
    {
        return Vec::new();
    }
    let last = total_frames.saturating_sub(1) as f64;
    let mut duration = total_frames as f64 / fps;
    if duration == 0.0 {
        duration = ((total_frames as f64 - 1.0) / fps).round_ties_even() + 1.0;
    }
    let count = ((duration * rate) as usize).min(max_frames);
    let duration_per_frame = 1.0 / fps;
    let max_second = duration.trunc();
    let mut picks: Vec<usize> = if total_frames < count {
        (0..count)
            .map(|index| index * total_frames / count)
            .collect()
    } else {
        let interval = 1.0 / (temporal_patch_size as f64 * rate);
        let mut current_second = 0.0;
        let mut picks = Vec::new();
        // The pick is found from the index the division names rather than by scanning, so the walk
        // costs its picks, not the frames a forged header may claim.
        let mut index = 0;
        while index < total_frames {
            let mut pick = ((current_second / duration_per_frame) as usize).max(index);
            while pick > index && (pick - 1) as f64 * duration_per_frame >= current_second {
                pick -= 1;
            }
            while pick < total_frames && (pick as f64) * duration_per_frame < current_second {
                pick += 1;
            }
            if pick >= total_frames {
                break;
            }
            current_second += interval;
            picks.push(pick);
            if current_second >= max_second || picks.len() > count {
                break;
            }
            index = pick + 1;
        }
        picks
    };
    if picks.len() < count {
        let (start, end) = match (picks.first(), picks.last()) {
            (Some(&start), Some(&end)) => (start as f64, end as f64),
            _ => (0.0, last),
        };
        picks = numpy_linspace_indices(start, end, count);
    } else if picks.len() > count {
        picks = numpy_linspace_indices(0.0, last, count);
    }
    picks.sort_unstable();
    picks.dedup();
    picks
}

fn numpy_linspace_indices(start: f64, end: f64, count: usize) -> Vec<usize> {
    match count {
        0 => Vec::new(),
        1 => vec![start as usize],
        _ => {
            let step = (end - start) / (count - 1) as f64;
            (0..count)
                .map(|index| {
                    if index + 1 == count {
                        end as usize
                    } else {
                        (index as f64 * step + start) as usize
                    }
                })
                .collect()
        }
    }
}

fn even_frame_indices(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> Vec<usize> {
    spread_evenly(total_frames, even_frame_count(total_frames, fps, cfg))
}

fn even_frame_count(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> usize {
    let target_frames = if fps.is_finite() && fps > 0.0 {
        let duration = total_frames as f64 / fps;
        (duration * cfg.sample_fps).round() as usize
    } else {
        cfg.max_frames
    };
    target_frames.clamp(cfg.min_frames, cfg.max_frames).max(1)
}

fn spread_evenly(total_frames: usize, count: usize) -> Vec<usize> {
    if count <= 1 {
        return vec![0];
    }
    let last = (total_frames - 1) as f64;
    let denom = (count - 1) as f64;
    (0..count)
        .map(|idx| ((idx as f64 * last) / denom).floor() as usize)
        .collect()
}

fn even_rounded_frame_indices(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> Vec<usize> {
    spread_evenly_rounded(
        total_frames,
        even_rounded_frame_count(total_frames, fps, cfg),
    )
}

fn even_rounded_frame_count(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> usize {
    let fps = if fps.is_finite() && fps > 0.0 {
        fps
    } else {
        ASSUMED_FPS
    };
    let target_frames = (total_frames as f64 / fps * cfg.sample_fps).trunc() as usize;
    target_frames
        .max(cfg.min_frames)
        .min(cfg.max_frames)
        .min(total_frames)
        .max(1)
}

fn spread_evenly_rounded(total_frames: usize, count: usize) -> Vec<usize> {
    if count <= 1 {
        return vec![0];
    }
    let step = (total_frames - 1) as f64 / (count - 1) as f64;
    (0..count)
        .map(|idx| {
            if idx + 1 == count {
                total_frames - 1
            } else {
                (idx as f64 * step).round_ties_even() as usize
            }
        })
        .collect()
}

fn interval_frame_indices(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> Vec<usize> {
    let Some(rate) = interval_walk_rate(fps, cfg) else {
        return even_frame_indices(total_frames, fps, cfg);
    };
    let mut indices: Vec<usize> = interval_walk(total_frames, fps, rate).collect();
    if indices.is_empty() {
        indices.push(0);
    }
    indices
}

fn interval_walk_rate(fps: f64, cfg: VideoFetchConfig) -> Option<f64> {
    (matches!(cfg.sampling, FrameSampling::Interval)
        && fps.is_finite()
        && fps > 0.0
        && cfg.sample_fps > 0.0)
        .then_some(cfg.sample_fps)
}

/// The engine loader's own allowance, in seconds, for a frame's timestamp landing a hair late.
const INTERVAL_WALK_EPS: f64 = 1e-4;

fn interval_walk(total_frames: usize, fps: f64, rate: f64) -> impl Iterator<Item = usize> {
    const EPS: f64 = INTERVAL_WALK_EPS;
    let interval = 1.0 / rate;
    let mut previous_seconds = f64::NEG_INFINITY;
    let mut previous: Option<usize> = None;
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        let next = match previous {
            None => 0,
            Some(previous) => {
                let target = ((previous_seconds + interval - EPS) * fps).ceil();
                let target = if target.is_finite() && target > 0.0 {
                    target as usize
                } else {
                    0
                };
                target.max(previous + 1)
            }
        };
        if next < total_frames {
            previous_seconds = next as f64 / fps;
            previous = Some(next);
            return Some(next);
        }
        done = true;
        let last_index = total_frames.checked_sub(1)?;
        (previous.is_some_and(|previous| previous != last_index)
            && last_index as f64 / fps - previous_seconds > EPS)
            .then_some(last_index)
    })
}

const PICK_RECORD_BYTES: usize = 128;

fn up_to_then_rate_pick_records(
    total_frames: usize,
    fps: f64,
    target_fps: f64,
    max_frames: usize,
    rate_max_frames: usize,
) -> usize {
    let loader_picks = up_to_frame_count(total_frames, max_frames);
    if loader_picks != total_frames {
        return loader_picks;
    }
    let rate_picks = glm5_next_frame_count(total_frames, fps, target_fps, rate_max_frames);
    loader_picks
        .saturating_add(rate_picks)
        .saturating_add(usize::from(rate_picks > 0))
}

fn managed_loader_pick_records(total_frames: usize, fps: f64, cfg: VideoFetchConfig) -> usize {
    match cfg.sampling {
        FrameSampling::UpTo { max_frames } => up_to_frame_count(
            total_frames,
            rate_bounded_budget(max_frames, total_frames, fps, cfg.loader_fps),
        ),
        FrameSampling::UpToThenRate {
            max_frames,
            rate_max_frames,
        } => up_to_then_rate_pick_records(
            total_frames,
            fps,
            cfg.sample_fps,
            max_frames,
            rate_max_frames,
        ),
        FrameSampling::EvenRounded if total_frames > 0 => {
            even_rounded_frame_count(total_frames, fps, cfg)
        }
        _ => 0,
    }
}

fn ensure_video_picks_fit(
    total_frames: usize,
    fps: f64,
    frame_size: usize,
    cfg: VideoFetchConfig,
    limit: usize,
    budget: Option<&VideoByteBudget>,
) -> Result<(), MediaConnectorError> {
    let picks = if let Some(rate) = interval_walk_rate(fps, cfg) {
        let pick_bytes = frame_size.saturating_add(PICK_RECORD_BYTES);
        let picks = interval_walk(total_frames, fps, rate)
            .take((limit / pick_bytes).saturating_add(1))
            .count();
        ensure_decoded_bytes_within(picks.saturating_mul(pick_bytes), limit)?;
        picks
    } else if budget.is_some() {
        match cfg.sampling {
            FrameSampling::Even | FrameSampling::Interval if total_frames > 0 => {
                even_frame_count(total_frames, fps, cfg)
            }
            _ => managed_loader_pick_records(total_frames, fps, cfg),
        }
    } else {
        return Ok(());
    };
    if let Some(budget) = budget.filter(|_| picks > 0) {
        budget.admit_pick_records(picks)?;
    }
    Ok(())
}

fn ensure_probed_video_picks_fit(
    probed: VideoMetadata,
    cfg: VideoFetchConfig,
    budget: Option<&VideoByteBudget>,
) -> Result<(), MediaConnectorError> {
    let fps = match probed.source_fps {
        Some(fps) => fps,
        None if budget.is_some() && matches!(cfg.sampling, FrameSampling::UpTo { .. }) => 0.0,
        None if budget.is_some()
            && matches!(cfg.sampling, FrameSampling::EvenRounded)
            && probed.container_frames.is_some() =>
        {
            ASSUMED_FPS
        }
        None => return Ok(()),
    };
    let total_frames = if budget.is_some()
        && matches!(
            cfg.sampling,
            FrameSampling::UpTo { .. }
                | FrameSampling::UpToThenRate { .. }
                | FrameSampling::EvenRounded
        ) {
        let claimed = probed.container_frames.unwrap_or(0);
        let visible = probed.total_frames.unwrap_or(claimed);
        if visible == 0 && matches!(cfg.sampling, FrameSampling::EvenRounded) {
            return Ok(());
        }
        loader_frame_total(claimed, visible)
    } else {
        let Some(total_frames) = probed.total_frames else {
            return Ok(());
        };
        total_frames
    };
    let frame_size = if probed.is_unsized() {
        0
    } else {
        rawvideo_frame_size(probed.width, probed.height)?
    };
    ensure_video_picks_fit(
        total_frames,
        fps,
        frame_size,
        cfg,
        video_max_decoded_bytes(),
        budget,
    )
}

fn counted_frame_indices(frame_indices: &[usize]) -> Vec<(usize, usize)> {
    let mut counts = Vec::new();
    for &idx in frame_indices {
        if let Some((last_idx, count)) = counts.last_mut() {
            if *last_idx == idx {
                *count += 1;
                continue;
            }
        }
        counts.push((idx, 1));
    }
    counts
}

#[cfg(feature = "opencv-video")]
fn opencv_decode_error(err: opencv::Error) -> MediaConnectorError {
    MediaConnectorError::VideoDecode(format!("OpenCV video decode failed: {err}"))
}

fn refused_by_the_familys_rule(metadata: VideoMetadata, cfg: VideoFetchConfig) -> Option<String> {
    let needs_a_rate = match cfg.sampling {
        FrameSampling::RateWalk { .. } | FrameSampling::EvenRounded => false,
        FrameSampling::SteppedGroups { .. } => true,
        _ => return None,
    };
    let Some(source_fps) = metadata.source_fps else {
        return needs_a_rate.then(|| the_familys_rule_needs_a_rate(metadata));
    };
    let claimed = metadata.container_frames.unwrap_or(0);
    let visible = metadata.total_frames.unwrap_or(claimed);
    let total_frames = loader_frame_total(claimed, visible);
    let picks_nothing = if matches!(cfg.sampling, FrameSampling::EvenRounded) {
        // The rounded spread starts at frame zero, which must survive the loader's
        // visible-frame cutoff. Check this before allocating any pick records.
        total_frames == 0 || visible == 0
    } else {
        loader_frames(claimed, visible, source_fps, cfg)
            .1
            .is_empty()
    };
    picks_nothing.then(|| the_familys_rule_picks_nothing(total_frames, source_fps, cfg))
}

fn the_familys_rule_picks_nothing(
    total_frames: usize,
    source_fps: f64,
    cfg: VideoFetchConfig,
) -> String {
    if total_frames == 0
        && matches!(
            cfg.sampling,
            FrameSampling::SteppedGroups { .. } | FrameSampling::EvenRounded
        )
    {
        return format!(
            "the model's video sampling needs the clip's frame count, which the container \
             does not state ({source_fps} fps)"
        );
    }
    if let FrameSampling::SteppedGroups {
        temporal_patch_size,
        ..
    } = cfg.sampling
    {
        return format!(
            "the model's video sampling picks no frame of a clip of {total_frames} frames at \
             {source_fps} fps: shorter than one temporal group of {temporal_patch_size} frames"
        );
    }
    let rate = cfg.sample_fps;
    format!(
        "the model's video sampling picks no frame of a clip of {total_frames} frames at \
         {source_fps} fps: shorter than one sampling interval at {rate} frames a second ({:.3} s)",
        1.0 / rate
    )
}

fn the_familys_rule_needs_a_rate(metadata: VideoMetadata) -> String {
    format!(
        "the model's video sampling needs the clip's frame rate, which the container does not \
         state ({} frames claimed)",
        metadata.container_frames.unwrap_or(0)
    )
}

async fn decode_video_with_ffmpeg(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let metadata = probe_video_metadata(input_path).await.ok();
    if let Some(reason) = metadata.and_then(|probed| refused_by_the_familys_rule(probed, cfg)) {
        return Err(MediaConnectorError::VideoDecode(reason));
    }
    let metadata = match metadata {
        Some(probed) => {
            Some(video_picks_fit_on_the_decoders_size(probed, cfg, input_path, budget).await?)
        }
        None => None,
    };
    let Some((probed, selection)) = metadata.and_then(|probed| {
        FrameSelection::from_metadata(probed, cfg).map(|selection| (probed, selection))
    }) else {
        return Box::pin(decode_video_with_ffmpeg_runners(
            input_path,
            input_bytes,
            cfg,
            metadata,
            None,
            budget,
        ))
        .await;
    };
    Box::pin(decode_selected_video(
        input_path,
        input_bytes,
        cfg,
        probed,
        selection,
        budget,
    ))
    .await
}

async fn refused_by_a_budget(
    refusal: MediaConnectorError,
    selection: &FrameSelection,
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    probed: VideoMetadata,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    if !selection.rate_assumed || !is_video_budget_error(&refusal) || is_out_of_memory(&refusal) {
        return Err(refusal);
    }
    info!(
        error = %refusal,
        "a budget refused the selection at the assumed frame rate; the clip is decoded without one"
    );
    decode_video_with_ffmpeg_runners(input_path, input_bytes, cfg, Some(probed), None, budget).await
}

async fn decode_selected_video(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    mut probed: VideoMetadata,
    selection: FrameSelection,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    if probed.is_unsized() {
    } else if let Some(plan) = seek_plan_for(input_path, &selection).await {
        // Bound first: a future in the place a match reads lives to the end
        // of that match, across the decode an arm starts.
        let sized = decode_work_limit_on_the_decoders_size(
            plan.decoded_frames(),
            &selection,
            probed,
            input_path,
        )
        .await;
        probed = match sized {
            Ok(sized) => sized,
            Err(refusal) => {
                return refused_by_a_budget(
                    refusal,
                    &selection,
                    input_path,
                    input_bytes,
                    cfg,
                    probed,
                    budget,
                )
                .await;
            }
        };
        let started = Instant::now();
        let seek =
            match reserve_ffmpeg_frames(budget, probed, Some(&selection), cfg, plan.segments.len())
            {
                Ok(()) => Some(
                    decode_video_with_ffmpeg_seek(input_path, probed, &selection, &plan, budget)
                        .await,
                ),
                // The sequential runner needs less memory for the same picks.
                Err(MediaConnectorError::InputBudgetExhausted(_)) => None,
                Err(error) => return Err(error),
            };
        match seek {
            Some(Ok(video)) => {
                log_video_decode_backend_timing(
                    "ffmpeg_seek_file",
                    started,
                    input_bytes,
                    cfg,
                    None,
                );
                return Ok(DecodedVideoFrames::Rgb {
                    video,
                    sample_fps: clip_sample_fps(Some(&selection), probed.duration_seconds, cfg),
                    sampling: Some(selection.sampling_info()),
                });
            }
            Some(Err(error)) => {
                log_video_decode_backend_timing(
                    "ffmpeg_seek_file",
                    started,
                    input_bytes,
                    cfg,
                    Some(&error),
                );
                if is_video_command_timeout(&error) {
                    let refusal =
                        decode_budget_exceeded(error, &selection, probed, plan.decoded_frames());
                    return refused_by_a_budget(
                        refusal,
                        &selection,
                        input_path,
                        input_bytes,
                        cfg,
                        probed,
                        budget,
                    )
                    .await;
                }
                if is_out_of_memory(&error) {
                    return Err(error);
                }
            }
            None => {}
        }
    }
    let sized = decode_work_limit_on_the_decoders_size(
        selection.sequential_frames(),
        &selection,
        probed,
        input_path,
    )
    .await;
    probed = match sized {
        Ok(sized) => sized,
        Err(refusal) => {
            return refused_by_a_budget(
                refusal,
                &selection,
                input_path,
                input_bytes,
                cfg,
                probed,
                budget,
            )
            .await;
        }
    };
    let selected_error = match decode_video_with_ffmpeg_runners(
        input_path,
        input_bytes,
        cfg,
        Some(probed),
        Some(&selection),
        budget,
    )
    .await
    {
        Ok(decoded) => return Ok(decoded),
        Err(error) => error,
    };
    if is_video_command_timeout(&selected_error) {
        let refusal = decode_budget_exceeded(
            selected_error,
            &selection,
            probed,
            selection.sequential_frames(),
        );
        return refused_by_a_budget(
            refusal,
            &selection,
            input_path,
            input_bytes,
            cfg,
            probed,
            budget,
        )
        .await;
    }
    if is_video_budget_error(&selected_error) {
        return refused_by_a_budget(
            selected_error,
            &selection,
            input_path,
            input_bytes,
            cfg,
            probed,
            budget,
        )
        .await;
    }
    if cfg.sampling.follows_the_loader() {
        let resized = match probe_decoded_frame_count(input_path).await {
            Ok(visible) => {
                if let Some(budget) = budget {
                    let total_frames = loader_frame_total(selection.claimed_frames, visible);
                    let picks =
                        managed_loader_pick_records(total_frames, selection.source_fps, cfg);
                    if picks > 0 {
                        // The original selection stays live while its replacement is built.
                        budget.admit_pick_records(
                            selection.frame_indices.len().saturating_add(picks),
                        )?;
                    }
                }
                selection.sized_to_visible(visible, cfg)
            }
            Err(_) => Resized::Unchanged,
        };
        match resized {
            Resized::Empty { total_frames } => {
                return Err(MediaConnectorError::VideoDecode(
                    the_familys_rule_picks_nothing(total_frames, selection.source_fps, cfg),
                ));
            }
            Resized::Selection(resized) => {
                match decode_video_with_ffmpeg_runners(
                    input_path,
                    input_bytes,
                    cfg,
                    Some(probed),
                    Some(&resized),
                    budget,
                )
                .await
                {
                    Ok(decoded) => return Ok(decoded),
                    Err(error) => {
                        if is_out_of_memory(&error) {
                            return Err(error);
                        }
                        if log_video_decode_timing_enabled() {
                            info!(
                                error = %error,
                                "smg_mm_timing video_decode_ffmpeg_resize_fallback"
                            );
                        }
                    }
                }
            }
            Resized::Unchanged => {}
        }
    }
    if is_short_selection(&selected_error) {
        info!(
            error = %selected_error,
            "ffmpeg frame selection came back short; the clip is resampled by rate instead"
        );
    } else {
        warn!(
            error = %selected_error,
            "ffmpeg frame selection failed; the clip is resampled by rate instead"
        );
    }
    if log_video_decode_timing_enabled() {
        info!(
            error = %selected_error,
            "smg_mm_timing video_decode_ffmpeg_select_fallback"
        );
    }
    decode_video_with_ffmpeg_runners(input_path, input_bytes, cfg, Some(probed), None, budget)
        .await
        .map_err(|fallback_error| {
            let message = format!(
                "ffmpeg frame selection failed: {selected_error}; fps resampling fallback failed: {fallback_error}"
            );
            fallback_failed(selected_error, fallback_error, message)
        })
}

fn reserve_ffmpeg_frames(
    budget: Option<&VideoByteBudget>,
    metadata: VideoMetadata,
    selection: Option<&FrameSelection>,
    cfg: VideoFetchConfig,
    seek_runs: usize,
) -> Result<(), MediaConnectorError> {
    let Some(budget) = budget else {
        return Ok(());
    };
    let count = selection
        .map(FrameSelection::unique_count)
        .or_else(|| expected_sampled_frame_count(metadata, cfg));
    let Some(count) = count else {
        return budget.admit(0, 0);
    };
    let frame_size = rawvideo_frame_size(metadata.width, metadata.height)?;
    let pixels = checked_decoded_rgb_bytes(count, frame_size)?;
    let headed = pixels.saturating_add(count.saturating_mul(64));
    let trailing_frame = frame_size.saturating_add(65);
    if seek_runs > 0 {
        budget.admit(
            headed,
            headed.saturating_add(seek_runs.saturating_mul(trailing_frame)),
        )
    } else if selection.is_none() && count < cfg.max_frames {
        budget.admit(headed.saturating_add(trailing_frame), 0)
    } else {
        budget.admit(headed, 0)
    }
}

#[cfg(test)]
mod unselected_switch {
    use std::cell::Cell;

    use super::MediaConnectorError;

    thread_local! {
        pub(super) static PASSES: Cell<usize> = const { Cell::new(0) };
        pub(super) static REFUSAL: Cell<Option<fn() -> MediaConnectorError>> =
            const { Cell::new(None) };
    }
}

#[cfg(test)]
mod png_sizing_hint {
    use std::cell::Cell;

    thread_local! {
        pub(super) static LAST: Cell<Option<Option<u64>>> = const { Cell::new(None) };
    }
}

async fn decode_video_with_ffmpeg_runners(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    #[cfg(test)]
    {
        if selection.is_none() {
            unselected_switch::PASSES.with(|passes| passes.set(passes.get() + 1));
            if let Some(refusal) = unselected_switch::REFUSAL.with(|refusal| refusal.get()) {
                return Err(refusal());
            }
        }
    }
    let sampling = selection.map(FrameSelection::sampling_info);
    if let Some(mut metadata) = metadata {
        if metadata.is_unsized() {
            return decode_video_png_frames(
                input_path,
                input_bytes,
                cfg,
                Some(metadata),
                selection,
                sampling,
                budget,
            )
            .await;
        }
        reserve_ffmpeg_frames(budget, metadata, selection, cfg, 0)?;
        let sample_fps = clip_sample_fps(selection, metadata.duration_seconds, cfg);
        let mut started = Instant::now();
        let mut headed =
            decode_video_with_ffmpeg_ppm(input_path, cfg, metadata, selection, budget).await;
        if metadata.from_container && headed.as_ref().is_err_and(is_frame_size_mismatch) {
            log_video_decode_backend_timing(
                "ffmpeg_ppm_file",
                started,
                input_bytes,
                cfg,
                headed.as_ref().err(),
            );
            match probe_video_info(input_path)
                .await
                .and_then(|info| video_metadata_from(info, false))
            {
                Ok(probed) if !probed.is_unsized() => {
                    if let Some(selection) = selection {
                        ensure_decode_work_limit(selection.sequential_frames(), selection, probed)?;
                    }
                    metadata = probed;
                    reserve_ffmpeg_frames(budget, metadata, selection, cfg, 0)?;
                    started = Instant::now();
                    headed =
                        decode_video_with_ffmpeg_ppm(input_path, cfg, metadata, selection, budget)
                            .await;
                }
                probed => {
                    if let Err(error) = probed {
                        info!(
                            error = %error,
                            "video probe after a frame size mismatch failed; the container's metadata stands"
                        );
                    }
                    return decode_video_png_frames(
                        input_path,
                        input_bytes,
                        cfg,
                        Some(metadata.without_sizing_hint()),
                        selection,
                        sampling,
                        budget,
                    )
                    .await;
                }
            }
        }
        match headed {
            Ok(video) => {
                log_video_decode_backend_timing("ffmpeg_ppm_file", started, input_bytes, cfg, None);
                return Ok(DecodedVideoFrames::Rgb {
                    video,
                    sample_fps,
                    sampling,
                });
            }
            Err(error) if is_frame_size_mismatch(&error) => {
                log_video_decode_backend_timing(
                    "ffmpeg_ppm_file",
                    started,
                    input_bytes,
                    cfg,
                    Some(&error),
                );
                return decode_video_png_frames(
                    input_path,
                    input_bytes,
                    cfg,
                    Some(metadata.without_sizing_hint()),
                    selection,
                    sampling,
                    budget,
                )
                .await;
            }
            Err(error) => {
                log_video_decode_backend_timing(
                    "ffmpeg_ppm_file",
                    started,
                    input_bytes,
                    cfg,
                    Some(&error),
                );
                if is_video_budget_error(&error) {
                    return Err(error);
                }
            }
        }

        let started = Instant::now();
        reserve_ffmpeg_frames(budget, metadata, selection, cfg, 0)?;
        match decode_video_with_ffmpeg_raw(input_path, cfg, metadata, selection, budget).await {
            Ok(video) => {
                log_video_decode_backend_timing("ffmpeg_raw_file", started, input_bytes, cfg, None);
                return Ok(DecodedVideoFrames::Rgb {
                    video,
                    sample_fps,
                    sampling,
                });
            }
            Err(error) => {
                log_video_decode_backend_timing(
                    "ffmpeg_raw_file",
                    started,
                    input_bytes,
                    cfg,
                    Some(&error),
                );
                if is_video_budget_error(&error) {
                    return Err(error);
                }
            }
        }
    }

    decode_video_png_frames(
        input_path,
        input_bytes,
        cfg,
        metadata,
        selection,
        sampling,
        budget,
    )
    .await
}

async fn decode_video_png_frames(
    input_path: &Path,
    input_bytes: usize,
    cfg: VideoFetchConfig,
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
    sampling: Option<VideoSamplingInfo>,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedVideoFrames, MediaConnectorError> {
    let started = Instant::now();
    match decode_video_with_ffmpeg_png(input_path, cfg, metadata, selection, budget).await {
        Ok((frames, sample_fps)) => {
            log_video_decode_backend_timing("ffmpeg_png_file", started, input_bytes, cfg, None);
            Ok(DecodedVideoFrames::Images {
                frames,
                sample_fps,
                sampling,
            })
        }
        Err(error) => {
            log_video_decode_backend_timing(
                "ffmpeg_png_file",
                started,
                input_bytes,
                cfg,
                Some(&error),
            );
            Err(error)
        }
    }
}

fn write_temp_video_file(
    dir: &Path,
    bytes: &[u8],
) -> Result<tempfile::NamedTempFile, MediaConnectorError> {
    let started = Instant::now();
    let mut input_file = tempfile::Builder::new()
        .prefix("smg-video-")
        .suffix(video_temp_suffix(bytes))
        .tempfile_in(dir)
        .map_err(MediaConnectorError::DecodeIo)?;
    input_file
        .write_all(bytes)
        .map_err(MediaConnectorError::DecodeIo)?;
    input_file.flush().map_err(MediaConnectorError::DecodeIo)?;
    if log_video_decode_timing_enabled() {
        info!(
            nbytes = bytes.len(),
            elapsed_ms = started.elapsed().as_secs_f64() * 1000.0,
            suffix = video_temp_suffix(bytes),
            "smg_mm_timing video_tempfile_write"
        );
    }
    Ok(input_file)
}

#[cfg(any(feature = "opencv-video", test))]
fn opencv_takes_client_file(bytes: &[u8]) -> bool {
    video_container_suffix(bytes).is_some()
}

fn video_temp_suffix(bytes: &[u8]) -> &'static str {
    video_container_suffix(bytes).unwrap_or(".video")
}

fn video_container_suffix(bytes: &[u8]) -> Option<&'static str> {
    if bytes.len() >= 12 && bytes.get(4..8) == Some(b"ftyp") {
        return Some(".mp4");
    }
    if bytes.len() >= 12
        && matches!(
            bytes.get(4..8),
            Some(
                b"moov"
                    | b"mdat"
                    | b"wide"
                    | b"free"
                    | b"skip"
                    | b"pnot"
                    | b"udta"
                    | b"junk"
                    | b"pict"
                    | b"uuid"
            )
        )
    {
        return Some(".mov");
    }
    if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return Some(".webm");
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"AVI ") {
        return Some(".avi");
    }
    if bytes.starts_with(b"OggS") {
        return Some(".ogv");
    }
    if bytes.starts_with(&[0x00, 0x00, 0x01, 0xba]) {
        return Some(".mpg");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some(".gif");
    }
    let synced = |first: usize, spacing: usize| {
        (0..3).all(|packet| bytes.get(first + packet * spacing) == Some(&0x47))
    };
    if synced(0, 188) || synced(4, 192) {
        return Some(".ts");
    }
    if bytes.starts_with(b"FLV\x01") {
        return Some(".flv");
    }
    if bytes.starts_with(&[
        0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62, 0xce,
        0x6c,
    ]) {
        return Some(".asf");
    }
    None
}

fn video_process_timeout() -> Duration {
    *VIDEO_PROCESS_TIMEOUT.get_or_init(|| {
        std::env::var("SMG_VIDEO_PROCESS_TIMEOUT_SECS")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .map(Duration::from_secs_f64)
            .unwrap_or(DEFAULT_VIDEO_PROCESS_TIMEOUT)
    })
}

pub(crate) fn video_max_decoded_bytes() -> usize {
    env_byte_limit(
        &VIDEO_MAX_DECODED_BYTES,
        "SMG_VIDEO_MAX_DECODED_BYTES",
        DEFAULT_VIDEO_MAX_DECODED_BYTES,
    )
}

fn video_max_decode_pixels() -> u64 {
    *VIDEO_MAX_DECODE_PIXELS.get_or_init(|| {
        std::env::var("SMG_VIDEO_MAX_DECODE_PIXELS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .filter(|pixels| *pixels > 0)
            .unwrap_or(DEFAULT_VIDEO_MAX_DECODE_PIXELS)
    })
}

fn clip_length(metadata: VideoMetadata) -> String {
    metadata
        .duration_seconds
        .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
        .map_or_else(
            || "a clip of unknown length".to_string(),
            |seconds| format!("a clip of {seconds:.0} s"),
        )
}

fn ensure_decode_work_limit(
    frames: usize,
    selection: &FrameSelection,
    metadata: VideoMetadata,
) -> Result<(), MediaConnectorError> {
    let limit = video_max_decode_pixels();
    let pixels = (frames as u64)
        .saturating_mul(u64::from(metadata.width))
        .saturating_mul(u64::from(metadata.height));
    if pixels <= limit {
        return Ok(());
    }
    Err(MediaConnectorError::VideoDecode(format!(
        "sampling {} frames of {} means decoding {frames} of its {} source frames of {}x{}, {pixels} pixels, over {VIDEO_MAX_DECODE_PIXELS_KNOB}={limit}; a shorter or smaller clip or a smaller frame budget fits it",
        selection.frame_indices.len(),
        clip_length(metadata),
        selection.total_frames,
        metadata.width,
        metadata.height
    )))
}

async fn judged_on_the_decoders_size(
    metadata: VideoMetadata,
    input_path: &Path,
    judge: impl Fn(VideoMetadata) -> Result<(), MediaConnectorError>,
) -> Result<VideoMetadata, MediaConnectorError> {
    let refusal = match judge(metadata) {
        Ok(()) => return Ok(metadata),
        Err(refusal @ MediaConnectorError::InputBudgetExhausted(_)) => return Err(refusal),
        Err(refusal) if metadata.from_container => refusal,
        Err(refusal) => return Err(refusal),
    };
    match probe_video_info(input_path)
        .await
        .and_then(|info| video_metadata_from(info, false))
    {
        Ok(probed) if !probed.is_unsized() => {
            judge(probed)?;
            Ok(probed)
        }
        probed => {
            if let Err(error) = probed {
                info!(
                    error = %error,
                    "video probe after a refusal on the container's size failed; the container's size stands"
                );
            }
            Err(refusal)
        }
    }
}

async fn decode_work_limit_on_the_decoders_size(
    frames: usize,
    selection: &FrameSelection,
    metadata: VideoMetadata,
    input_path: &Path,
) -> Result<VideoMetadata, MediaConnectorError> {
    judged_on_the_decoders_size(metadata, input_path, |metadata| {
        ensure_decode_work_limit(frames, selection, metadata)
    })
    .await
}

async fn video_picks_fit_on_the_decoders_size(
    probed: VideoMetadata,
    cfg: VideoFetchConfig,
    input_path: &Path,
    budget: Option<&VideoByteBudget>,
) -> Result<VideoMetadata, MediaConnectorError> {
    judged_on_the_decoders_size(probed, input_path, |probed| {
        ensure_probed_video_picks_fit(probed, cfg, budget)
    })
    .await
}

fn decode_budget_exceeded(
    error: MediaConnectorError,
    selection: &FrameSelection,
    metadata: VideoMetadata,
    decoded_frames: usize,
) -> MediaConnectorError {
    let MediaConnectorError::VideoDecode(message) = error else {
        return error;
    };
    MediaConnectorError::VideoDecode(format!(
        "{message} while decoding {decoded_frames} source frames of {} to sample {} (SMG_VIDEO_PROCESS_TIMEOUT_SECS sets the budget; a shorter clip or a smaller frame budget fits it)",
        clip_length(metadata),
        selection.frame_indices.len()
    ))
}

fn ensure_decoded_byte_limit(bytes: usize) -> Result<(), MediaConnectorError> {
    ensure_decoded_bytes_within(bytes, video_max_decoded_bytes())
}

fn ensure_decoded_bytes_within(bytes: usize, limit: usize) -> Result<(), MediaConnectorError> {
    if bytes > limit {
        return Err(MediaConnectorError::DecodedTooLarge {
            media: "video RGB",
            bytes,
            limit,
            knob: VIDEO_DECODED_BYTES_KNOB,
        });
    }
    Ok(())
}

fn checked_decoded_rgb_bytes(
    frame_count: usize,
    frame_size: usize,
) -> Result<usize, MediaConnectorError> {
    let bytes = frame_count.checked_mul(frame_size).ok_or_else(|| {
        MediaConnectorError::VideoDecode(format!(
            "decoded video byte size overflow for {frame_count} frames of {frame_size} bytes"
        ))
    })?;
    ensure_decoded_byte_limit(bytes)?;
    Ok(bytes)
}

/// What `run_video_command_output` writes into the error of a command that ran past the timeout.
const VIDEO_COMMAND_TIMED_OUT: &str = "timed out after";

fn is_video_command_timeout(error: &MediaConnectorError) -> bool {
    matches!(error, MediaConnectorError::VideoDecode(message) if message.contains(VIDEO_COMMAND_TIMED_OUT))
}

const VIDEO_DECODED_BYTES_KNOB: &str = "SMG_VIDEO_MAX_DECODED_BYTES";

const VIDEO_MAX_DECODE_PIXELS_KNOB: &str = "SMG_VIDEO_MAX_DECODE_PIXELS";

fn is_video_budget_error(error: &MediaConnectorError) -> bool {
    is_video_command_timeout(error)
        || matches!(
            error,
            MediaConnectorError::DecodedTooLarge { .. }
                | MediaConnectorError::FrameListTooLong { .. }
        )
        || matches!(error, MediaConnectorError::VideoDecode(message) if message.contains(VIDEO_MAX_DECODE_PIXELS_KNOB))
        || is_out_of_memory(error)
}

fn is_out_of_memory(error: &MediaConnectorError) -> bool {
    matches!(error, MediaConnectorError::InputBudgetExhausted(_))
        || matches!(error, MediaConnectorError::DecodeIo(io) if io.kind() == std::io::ErrorKind::OutOfMemory)
}

pub(crate) fn out_of_memory(message: String) -> MediaConnectorError {
    MediaConnectorError::DecodeIo(std::io::Error::new(
        std::io::ErrorKind::OutOfMemory,
        message,
    ))
}

async fn read_managed_video_stdout(
    pipe: &mut (impl AsyncReadExt + Unpin),
    stdout: &mut Vec<u8>,
    limit: usize,
    (budget, allowance): VideoOutputReservation<'_>,
) -> Result<(), MediaConnectorError> {
    while stdout.len() < limit {
        if stdout.len() == stdout.capacity() {
            let mut next = [0u8; 1];
            if pipe
                .read(&mut next)
                .await
                .map_err(MediaConnectorError::DecodeIo)?
                == 0
            {
                break;
            }
            let capacity = stdout
                .capacity()
                .saturating_mul(2)
                .max(32 * 1024)
                .min(limit);
            budget.grow_output(stdout, capacity, allowance)?;
            stdout.push(next[0]);
        }
        let spare = stdout.capacity().min(limit) - stdout.len();
        if spare == 0
            || (&mut *pipe)
                .take(spare as u64)
                .read_buf(stdout)
                .await
                .map_err(MediaConnectorError::DecodeIo)?
                == 0
        {
            break;
        }
    }
    Ok(())
}

async fn run_video_command_output(
    command: Command,
    program: &'static str,
    stdout_bytes: usize,
    stdout_limit: usize,
) -> Result<Output, MediaConnectorError> {
    run_video_command_output_with_reservation(command, program, stdout_bytes, stdout_limit, None)
        .await
}

async fn run_video_command_output_with_reservation(
    mut command: Command,
    program: &'static str,
    stdout_bytes: usize,
    stdout_limit: usize,
    reservation: Option<VideoOutputReservation<'_>>,
) -> Result<Output, MediaConnectorError> {
    let mut stdout = Vec::new();
    stdout.try_reserve_exact(stdout_bytes).map_err(|e| {
        out_of_memory(format!(
            "failed to reserve {stdout_bytes} bytes for the {program} output: {e}"
        ))
    })?;
    command
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(|e| {
        let message = if e.kind() == std::io::ErrorKind::NotFound {
            format!("{program} executable not found; install {program} to decode video_url inputs")
        } else {
            format!("{program} could not be started: {e}")
        };
        MediaConnectorError::DecoderUnavailable(std::io::Error::new(e.kind(), message))
    })?;

    let (mut stdout_pipe, mut stderr_pipe) = (child.stdout.take(), child.stderr.take());
    let mut stderr = Vec::new();
    let run = futures::future::try_join3(
        async { child.wait().await.map_err(MediaConnectorError::DecodeIo) },
        async {
            // One byte past the limit tells a longer output, and ends the run.
            let limit = stdout_limit.saturating_add(1);
            if let (Some(pipe), Some(reservation)) = (stdout_pipe.as_mut(), reservation) {
                read_managed_video_stdout(pipe, &mut stdout, limit, reservation).await?;
            } else {
                read_pipe(&mut stdout_pipe, &mut stdout, limit).await?;
            }
            if stdout.len() > stdout_limit {
                ensure_decoded_byte_limit(stdout.len())?;
                return Err(MediaConnectorError::VideoDecode(format!(
                    "{program} wrote more than the {stdout_limit} bytes its caller reads"
                )));
            }
            Ok(())
        },
        read_decoder_text(&mut stderr_pipe, &mut stderr),
    );
    let timeout = video_process_timeout();
    let ended = time::timeout(timeout, run).await;
    match ended {
        Ok(Ok((status, (), ()))) => Ok(Output {
            status,
            stdout,
            stderr,
        }),
        Ok(Err(error)) => Err(error),
        Err(_) => Err(MediaConnectorError::VideoDecode(format!(
            "{program} {VIDEO_COMMAND_TIMED_OUT} {:.3} seconds",
            timeout.as_secs_f64()
        ))),
    }
}

pub(crate) async fn read_pipe(
    pipe: &mut Option<impl AsyncReadExt + Unpin>,
    bytes: &mut Vec<u8>,
    limit: usize,
) -> Result<(), MediaConnectorError> {
    if let Some(pipe) = pipe {
        pipe.take(u64::try_from(limit).unwrap_or(u64::MAX))
            .read_to_end(bytes)
            .await
            .map_err(MediaConnectorError::DecodeIo)?;
    }
    Ok(())
}

/// Past what is kept the rest is read and dropped, as a full pipe nobody reads holds the command
/// until the timeout.
pub(crate) async fn read_decoder_text(
    pipe: &mut Option<impl AsyncReadExt + Unpin>,
    text: &mut Vec<u8>,
) -> Result<(), MediaConnectorError> {
    read_pipe(pipe, text, VIDEO_COMMAND_TEXT_BYTES).await?;
    match pipe {
        Some(rest) if text.len() >= VIDEO_COMMAND_TEXT_BYTES => {
            tokio::io::copy(rest, &mut tokio::io::sink())
                .await
                .map(|_| ())
                .map_err(MediaConnectorError::DecodeIo)
        }
        _ => Ok(()),
    }
}

pub(crate) fn external_decode_failed(program: &str) -> String {
    format!("{program} could not decode the input")
}

async fn run_video_command_checked(
    command: Command,
    program: &'static str,
    stdout_bytes: usize,
    stdout_limit: usize,
    reservation: Option<VideoOutputReservation<'_>>,
) -> Result<Output, MediaConnectorError> {
    let output = run_video_command_output_with_reservation(
        command,
        program,
        stdout_bytes,
        stdout_limit,
        reservation,
    )
    .await?;
    if !output.status.success() {
        debug!(
            program,
            stderr = %String::from_utf8_lossy(&output.stderr),
            "external video decode failed"
        );
        return Err(MediaConnectorError::VideoDecode(external_decode_failed(
            program,
        )));
    }
    Ok(output)
}

fn ffmpeg_sized_decode_command(
    active_decodes: usize,
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
    autorotate: bool,
) -> Command {
    let threads = decoder_threads(
        active_decodes,
        estimated_h264_decoded_pixels(metadata, selection),
    );
    ffmpeg_decode_command(threads, autorotate)
}

fn ffmpeg_ppm_decode_command(
    input_path: &Path,
    frame_args: &FfmpegFrameArgs,
    output_limit: usize,
    active_decodes: usize,
    metadata: VideoMetadata,
    selection: Option<&FrameSelection>,
) -> Command {
    let mut command = ffmpeg_sized_decode_command(active_decodes, Some(metadata), selection, true);
    command.arg(input_path);
    frame_args.apply(&mut command);
    command.args([
        "-fs",
        &output_limit.to_string(),
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    command
}

fn ffmpeg_raw_decode_command(
    input_path: &Path,
    frame_args: &FfmpegFrameArgs,
    output_limit: &str,
    active_decodes: usize,
    metadata: VideoMetadata,
    selection: Option<&FrameSelection>,
) -> Command {
    let mut command = ffmpeg_sized_decode_command(active_decodes, Some(metadata), selection, false);
    command.arg(input_path);
    frame_args.apply(&mut command);
    command.args([
        "-fs",
        output_limit,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    command
}

fn ffmpeg_png_decode_command(
    input_path: &Path,
    frame_args: &FfmpegFrameArgs,
    output_limit: &str,
    active_decodes: usize,
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
) -> Command {
    #[cfg(test)]
    png_sizing_hint::LAST
        .with(|last| last.set(Some(estimated_h264_decoded_pixels(metadata, selection))));
    let mut command = ffmpeg_sized_decode_command(active_decodes, metadata, selection, true);
    command.arg(input_path);
    frame_args.apply(&mut command);
    command.args([
        "-fs",
        output_limit,
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ]);
    command
}

async fn decode_video_with_ffmpeg_ppm(
    input_path: &Path,
    cfg: VideoFetchConfig,
    metadata: VideoMetadata,
    selection: Option<&FrameSelection>,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedRgbVideo, MediaConnectorError> {
    let frame_args = FfmpegFrameArgs::for_metadata(selection, metadata, cfg).await?;
    let frame_size = rawvideo_frame_size(metadata.width, metadata.height)?;
    let counted = selection
        .map(FrameSelection::unique_count)
        .or_else(|| expected_sampled_frame_count(metadata, cfg));
    let target_frames = counted.unwrap_or(cfg.max_frames);
    let decoded_bytes = checked_decoded_rgb_bytes(target_frames, frame_size)?;
    let output_limit = decoded_bytes
        .checked_add(target_frames.saturating_mul(64))
        .unwrap_or_else(video_max_decoded_bytes)
        .min(video_max_decoded_bytes());
    let active_decode = ActiveVideoDecode::enter_async().await;
    let command = ffmpeg_ppm_decode_command(
        input_path,
        &frame_args,
        output_limit,
        active_decode.count(),
        metadata,
        selection,
    );
    let past_limit = if selection.is_none() && target_frames < cfg.max_frames {
        frame_size.saturating_add(64)
    } else {
        0
    };
    let stdout_bytes = counted.map_or(0, |_| {
        output_limit
            .saturating_add(past_limit)
            .min(video_max_decoded_bytes())
    });
    let headers = target_frames
        .max(cfg.max_frames)
        .min(video_max_decoded_bytes() / 3)
        .saturating_mul(64);
    let stdout_limit = video_max_decoded_bytes().saturating_add(headers);
    let output = run_video_command_checked(
        command,
        "ffmpeg",
        stdout_bytes,
        stdout_limit,
        budget.map(|budget| (budget, None)),
    )
    .await?;

    let mut video = parse_ppm_rgb_video(Bytes::from(output.stdout))?;
    if let Some(frame) = video.frames.first() {
        // The frames carry their own size; this decode autorotates, so a clip with a 90 or 270
        // degree display rotation comes out transposed.
        let size = (frame.width, frame.height);
        if size != (metadata.width, metadata.height) && size != (metadata.height, metadata.width) {
            return Err(MediaConnectorError::VideoDecode(format!(
                "{FRAME_SIZE_MISMATCH} {}x{} differs from the stated {}x{} and its transpose",
                frame.width, frame.height, metadata.width, metadata.height
            )));
        }
    }
    if let Some(selection) = selection {
        video.frames = selection.expand(video.frames)?;
    }
    Ok(video)
}

async fn decode_video_with_ffmpeg_raw(
    input_path: &Path,
    cfg: VideoFetchConfig,
    metadata: VideoMetadata,
    selection: Option<&FrameSelection>,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedRgbVideo, MediaConnectorError> {
    let frame_args = FfmpegFrameArgs::for_metadata(selection, metadata, cfg).await?;
    let frame_size = rawvideo_frame_size(metadata.width, metadata.height)?;
    let counted = selection
        .map(FrameSelection::unique_count)
        .or_else(|| expected_sampled_frame_count(metadata, cfg));
    let target_frames = counted.unwrap_or(cfg.max_frames);
    let decoded_bytes = checked_decoded_rgb_bytes(target_frames, frame_size)?;
    let output_limit = decoded_bytes.to_string();
    // Rawvideo has no per-frame header, so stdout is framed by the metadata's size; autorotation is
    // disabled because a display-matrix rotation can swap width and height.
    let active_decode = ActiveVideoDecode::enter_async().await;
    let command = ffmpeg_raw_decode_command(
        input_path,
        &frame_args,
        &output_limit,
        active_decode.count(),
        metadata,
        selection,
    );
    let stdout_bytes = counted.map_or(0, |_| decoded_bytes);
    let stdout_limit = video_max_decoded_bytes().saturating_add(frame_size);
    let output = run_video_command_checked(
        command,
        "ffmpeg",
        stdout_bytes,
        stdout_limit,
        budget.map(|budget| (budget, None)),
    )
    .await?;

    let frame_count = output.stdout.len() / frame_size;
    checked_decoded_rgb_bytes(frame_count, frame_size)?;
    let mut frames = Vec::new();
    frames.try_reserve(frame_count).map_err(|e| {
        out_of_memory(format!(
            "failed to reserve {frame_count} decoded video frame records: {e}"
        ))
    })?;
    for idx in 0..frame_count {
        frames.push(DecodedRgbFrame {
            width: metadata.width,
            height: metadata.height,
            offset: idx * frame_size,
            len: frame_size,
        });
    }
    let remainder = output.stdout.len() % frame_size;
    if remainder != 0 {
        return Err(MediaConnectorError::VideoDecode(format!(
            "ffmpeg rawvideo output has trailing partial frame: {remainder} bytes"
        )));
    }
    if frames.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "ffmpeg produced no frames".to_string(),
        ));
    }
    if let Some(selection) = selection {
        frames = selection.expand(frames)?;
    }
    Ok(DecodedRgbVideo::new(Bytes::from(output.stdout), frames))
}

fn ffmpeg_png_stdout_limit() -> usize {
    video_max_decoded_bytes()
        .saturating_mul(4)
        .saturating_add(VIDEO_COMMAND_TEXT_BYTES)
}

async fn decode_video_with_ffmpeg_png(
    input_path: &Path,
    cfg: VideoFetchConfig,
    metadata: Option<VideoMetadata>,
    selection: Option<&FrameSelection>,
    budget: Option<&VideoByteBudget>,
) -> Result<(Vec<image::DynamicImage>, f64), MediaConnectorError> {
    let (frame_args, sample_fps) = match selection.zip(metadata) {
        Some((selection, metadata)) => (
            FfmpegFrameArgs::selected(selection).await?,
            clip_sample_fps(Some(selection), metadata.duration_seconds, cfg),
        ),
        None => {
            let (fps_filter, sample_fps) = sampling_filter_for_video(input_path, cfg).await;
            (FfmpegFrameArgs::resampled(fps_filter, cfg), sample_fps)
        }
    };
    let output_limit = video_max_decoded_bytes().to_string();
    let active_decode = ActiveVideoDecode::enter_async().await;
    let command = ffmpeg_png_decode_command(
        input_path,
        &frame_args,
        &output_limit,
        active_decode.count(),
        metadata,
        selection,
    );
    let stdout_limit = ffmpeg_png_stdout_limit();
    if let Some(budget) = budget {
        budget.admit(0, 0)?;
    }
    let output = run_video_command_checked(
        command,
        "ffmpeg",
        0,
        stdout_limit,
        budget.map(|budget| (budget, None)),
    )
    .await?;

    let pngs = split_png_stream(&output.stdout)?;
    let mut frames = Vec::with_capacity(pngs.len());
    let mut decoded_bytes = 0usize;
    let mut pixel_storage = 0usize;
    let mut max_frame_size = 0usize;
    for png in pngs {
        let image = if let Some(budget) = budget {
            let mut limits = image::Limits::default();
            let mut decoder = PngDecoder::with_limits(PngInput::new(png), limits.clone())?;
            let bytes = decoder.total_bytes();
            limits.reserve(bytes)?;
            decoder.set_limits(limits)?;
            let (width, height) = decoder.dimensions();
            ensure_decoded_byte_limit(
                decoded_bytes.saturating_add(rawvideo_frame_size(width, height)?),
            )?;
            pixel_storage =
                pixel_storage.saturating_add(usize::try_from(bytes).unwrap_or(usize::MAX));
            budget.admit(pixel_storage, output.stdout.capacity())?;
            image::DynamicImage::from_decoder(decoder)?
        } else {
            image::ImageReader::new(PngInput::new(png))
                .with_guessed_format()
                .map_err(image::ImageError::IoError)?
                .decode()?
        };
        let frame_size = rawvideo_frame_size(image.width(), image.height())?;
        decoded_bytes = decoded_bytes.checked_add(frame_size).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PNG decoded byte size overflow".to_string())
        })?;
        ensure_decoded_byte_limit(decoded_bytes)?;
        max_frame_size = max_frame_size.max(frame_size);
        frames.push(image);
    }
    if frames.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "ffmpeg produced no frames".to_string(),
        ));
    }
    if let Some(selection) = selection {
        checked_decoded_rgb_bytes(selection.frame_indices.len(), max_frame_size)?;
        if let Some(budget) = budget {
            let expanded = frames
                .iter()
                .zip(&selection.unique_frames)
                .map(|(frame, &(_, repeat))| frame.as_bytes().len().saturating_mul(repeat))
                .fold(0usize, usize::saturating_add);
            budget.admit(expanded, output.stdout.capacity())?;
        }
        frames = selection.expand(frames)?;
    }
    Ok((frames, sample_fps))
}

#[derive(Debug, Clone, Copy)]
struct VideoMetadata {
    width: u32,
    height: u32,
    duration_seconds: Option<f64>,
    source_fps: Option<f64>,
    total_frames: Option<usize>,
    container_frames: Option<usize>,
    from_container: bool,
    single_h264_track: bool,
}

impl VideoMetadata {
    fn is_unsized(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    fn without_sizing_hint(self) -> Self {
        Self {
            single_h264_track: false,
            ..self
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct ProbedVideoInfo {
    width: Option<u32>,
    height: Option<u32>,
    duration_seconds: Option<f64>,
    source_fps: Option<f64>,
    total_frames: Option<usize>,
    container_frames: Option<usize>,
}

async fn probe_video_metadata(input_path: &Path) -> Result<VideoMetadata, MediaConnectorError> {
    let path = input_path.to_path_buf();
    let from_container = task::spawn_blocking(move || crate::mp4_metadata::read(&path))
        .await
        .map_err(MediaConnectorError::Blocking)?;
    let (info, from_container, single_h264_track) = match from_container {
        Ok(Some(container)) => (
            probed_from_container(&container),
            true,
            container.single_h264_track,
        ),
        _ => (probe_video_info(input_path).await?, false, false),
    };
    let mut metadata = video_metadata_from(info, from_container)?;
    metadata.single_h264_track = single_h264_track;
    Ok(metadata)
}

fn video_metadata_from(
    info: ProbedVideoInfo,
    from_container: bool,
) -> Result<VideoMetadata, MediaConnectorError> {
    let width = info.width.ok_or_else(|| {
        MediaConnectorError::VideoDecode("ffprobe did not return video width".to_string())
    })?;
    let height = info.height.ok_or_else(|| {
        MediaConnectorError::VideoDecode("ffprobe did not return video height".to_string())
    })?;
    Ok(VideoMetadata {
        width,
        height,
        duration_seconds: info.duration_seconds,
        source_fps: info.source_fps,
        total_frames: info.total_frames,
        container_frames: info.container_frames,
        from_container,
        single_h264_track: false,
    })
}

/// The start of the error a headed decode returns when its frames are not the metadata's size: the
/// raw runner must not run on such metadata.
const FRAME_SIZE_MISMATCH: &str = "decoded frame size";

fn is_frame_size_mismatch(error: &MediaConnectorError) -> bool {
    matches!(error, MediaConnectorError::VideoDecode(message) if message.starts_with(FRAME_SIZE_MISMATCH))
}

fn probed_from_container(container: &crate::mp4_metadata::ContainerVideoInfo) -> ProbedVideoInfo {
    let frames = Some(container.frame_count as usize).filter(|frames| *frames > 0);
    ProbedVideoInfo {
        width: Some(container.width),
        height: Some(container.height),
        duration_seconds: container
            .stream_duration_seconds()
            .or_else(|| container.movie_duration_seconds()),
        source_fps: container.frames_per_second(),
        total_frames: frames,
        container_frames: frames,
    }
}

#[cfg(test)]
mod probe_switch {
    use std::cell::Cell;

    use super::ProbedVideoInfo;

    thread_local! {
        pub(super) static UNAVAILABLE: Cell<bool> = const { Cell::new(false) };
        pub(super) static ANSWER: Cell<Option<ProbedVideoInfo>> = const { Cell::new(None) };
    }
}

async fn probe_video_info(input_path: &Path) -> Result<ProbedVideoInfo, MediaConnectorError> {
    #[cfg(test)]
    {
        if probe_switch::UNAVAILABLE.with(|off| off.get()) {
            return Err(MediaConnectorError::VideoDecode(
                "the probe tool is switched off for this test".to_string(),
            ));
        }
        if let Some(answer) = probe_switch::ANSWER.with(|answer| answer.get()) {
            return Ok(answer);
        }
    }
    let command = ffprobe_command(
        &[
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration,duration_ts,time_base,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
        ],
        input_path,
    );
    let output =
        run_video_command_checked(command, "ffprobe", 0, VIDEO_COMMAND_TEXT_BYTES, None).await?;

    parse_ffprobe_video_info(&output.stdout)
}

async fn probe_decoded_frame_count(input_path: &Path) -> Result<usize, MediaConnectorError> {
    let command = ffprobe_command(
        &[
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "json",
        ],
        input_path,
    );
    let output =
        run_video_command_checked(command, "ffprobe", 0, VIDEO_COMMAND_TEXT_BYTES, None).await?;

    let probe: serde_json::Value = serde_json::from_slice(&output.stdout).map_err(|error| {
        MediaConnectorError::VideoDecode(format!("failed to parse ffprobe output: {error}"))
    })?;
    probe
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .and_then(|streams| streams.first())
        .and_then(|stream| stream.get("nb_read_frames"))
        .and_then(json_uint::<usize>)
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode("ffprobe did not count the video frames".to_string())
        })
}

async fn probe_frame_table(
    input_path: &Path,
    frames: usize,
) -> Result<Option<FrameTable>, MediaConnectorError> {
    let command = ffprobe_command(
        &[
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,flags:stream=time_base:format=start_time",
            "-of",
            "csv",
        ],
        input_path,
    );
    let listing_limit = frames
        .saturating_mul(32)
        .min(video_max_input_bytes() / 4)
        .saturating_add(VIDEO_COMMAND_TEXT_BYTES);
    let output = run_video_command_checked(command, "ffprobe", 0, listing_limit, None).await?;

    Ok(FrameTable::parse(&output.stdout))
}

async fn seek_plan_for(input_path: &Path, selection: &FrameSelection) -> Option<SeekPlan> {
    let picks = selection.unique_count();
    if selection.total_frames < SEEK_PLAN_MIN_FRAMES
        || selection.total_frames < picks.saturating_mul(SEEK_PLAN_MIN_FRAMES_PER_PICK)
    {
        return None;
    }
    let table = match probe_frame_table(input_path, selection.total_frames).await {
        Ok(table) => table?,
        Err(error) => {
            if log_video_decode_timing_enabled() {
                info!(error = %error, "smg_mm_timing video_frame_table_probe_failed");
            }
            return None;
        }
    };
    SeekPlan::build(&table, selection.total_frames, &selection.unique_indices())
        .filter(SeekPlan::pays_off)
}

async fn decode_video_with_ffmpeg_seek(
    input_path: &Path,
    metadata: VideoMetadata,
    selection: &FrameSelection,
    plan: &SeekPlan,
    budget: Option<&VideoByteBudget>,
) -> Result<DecodedRgbVideo, MediaConnectorError> {
    let frame_size = rawvideo_frame_size(metadata.width, metadata.height)?;
    let expected_bytes = checked_decoded_rgb_bytes(selection.unique_count(), frame_size)?;
    let active_decode = ActiveVideoDecode::enter_async().await;
    // Pass None: this bounds concurrent -threads 1 seek processes, not frame-decoder threads.
    let parallel = usize::try_from(decoder_threads(active_decode.count(), None))
        .unwrap_or(1)
        .max(1);
    let semaphore = Arc::new(tokio::sync::Semaphore::new(parallel));
    let passthrough = ffmpeg_passthrough_flag().await;
    let runs = plan.segments.iter().map(|segment| {
        let semaphore = Arc::clone(&semaphore);
        async move {
            let _permit = semaphore.acquire().await.map_err(|_| {
                MediaConnectorError::VideoDecode("the seek decode's run limit closed".to_string())
            })?;
            let picks = segment.pts.len();
            let output_limit = checked_decoded_rgb_bytes(picks, frame_size)?
                .saturating_add(picks.saturating_mul(64))
                .min(video_max_decoded_bytes());
            let command = ffmpeg_seek_run_command(input_path, segment, output_limit, passthrough);
            // The decoder ends at its limit only after the frame that reaches it.
            let stdout_limit = output_limit.saturating_add(frame_size).saturating_add(64);
            let output =
                run_video_command_checked(command, "ffmpeg", output_limit, stdout_limit, budget.map(|budget| (budget, Some(stdout_limit.saturating_add(1))))).await?;
            let frames = if output.stdout.is_empty() {
                Vec::new()
            } else {
                parse_ppm_frame_layout(&output.stdout)?
            };
            if frames.len() != picks {
                return Err(MediaConnectorError::VideoDecode(format!(
                    "the seek run from {} s produced {} of its {picks} picks: the seek did not land where the plan says",
                    segment.seek_seconds,
                    frames.len()
                )));
            }
            if let Some(frame) = frames.first() {
                let size = (frame.width, frame.height);
                if size != (metadata.width, metadata.height)
                    && size != (metadata.height, metadata.width)
                {
                    return Err(MediaConnectorError::VideoDecode(format!(
                        "{FRAME_SIZE_MISMATCH} {}x{} differs from the stated {}x{} and its transpose",
                        frame.width, frame.height, metadata.width, metadata.height
                    )));
                }
            }
            Ok::<_, MediaConnectorError>((output.stdout, frames))
        }
    });
    let timeout = video_process_timeout();
    let outputs = match time::timeout(timeout, futures::future::try_join_all(runs)).await {
        Ok(outputs) => outputs?,
        Err(_) => {
            return Err(MediaConnectorError::VideoDecode(format!(
                "ffmpeg {VIDEO_COMMAND_TIMED_OUT} {:.3} seconds",
                timeout.as_secs_f64()
            )));
        }
    };
    drop(active_decode);

    let joined_bytes = expected_bytes.saturating_add(selection.unique_count().saturating_mul(64));
    let mut data = Vec::new();
    data.try_reserve(joined_bytes).map_err(|e| {
        out_of_memory(format!(
            "failed to reserve {joined_bytes} bytes for the decoded video frames: {e}"
        ))
    })?;
    let mut frames = Vec::with_capacity(selection.unique_count());
    for (stdout, run_frames) in outputs {
        let base = data.len();
        for mut frame in run_frames {
            frame.offset = frame.offset.checked_add(base).ok_or_else(|| {
                MediaConnectorError::VideoDecode("PPM frame offset overflow".to_string())
            })?;
            frames.push(frame);
        }
        if let Some(budget) = budget {
            let needed = data.len().saturating_add(stdout.len());
            if needed > data.capacity() {
                budget.grow_output(&mut data, needed, Some(joined_bytes))?;
            }
        }
        data.extend_from_slice(&stdout);
    }
    let decoded_bytes = frames.iter().try_fold(0usize, |total, frame| {
        total.checked_add(frame.len).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PPM decoded byte size overflow".to_string())
        })
    })?;
    ensure_decoded_byte_limit(decoded_bytes)?;
    let frames = selection.expand(frames)?;
    Ok(DecodedRgbVideo::new(Bytes::from(data), frames))
}

fn parse_ffprobe_video_info(stdout: &[u8]) -> Result<ProbedVideoInfo, MediaConnectorError> {
    let probe: serde_json::Value = serde_json::from_slice(stdout).map_err(|error| {
        MediaConnectorError::VideoDecode(format!("failed to parse ffprobe output: {error}"))
    })?;
    let video_stream = probe
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .and_then(|streams| streams.first());

    let width = video_stream
        .and_then(|stream| stream.get("width"))
        .and_then(json_uint::<u32>);
    let height = video_stream
        .and_then(|stream| stream.get("height"))
        .and_then(json_uint::<u32>);
    let stream_duration = video_stream
        .and_then(|stream| stream.get("duration"))
        .and_then(json_positive_f64);
    let stream_time_base_duration = video_stream.and_then(|stream| {
        let duration_ts = stream.get("duration_ts").and_then(json_positive_f64)?;
        let time_base = stream
            .get("time_base")
            .and_then(serde_json::Value::as_str)
            .and_then(parse_rational)?;
        let duration = duration_ts * time_base;
        (duration.is_finite() && duration > 0.0).then_some(duration)
    });
    let format_duration = probe
        .get("format")
        .and_then(|format| format.get("duration"))
        .and_then(json_positive_f64);
    let duration_seconds = stream_duration
        .or(stream_time_base_duration)
        .or(format_duration);

    let frame_rate = |key: &str| {
        video_stream
            .and_then(|stream| stream.get(key))
            .and_then(serde_json::Value::as_str)
            .and_then(parse_rational)
    };
    let source_fps = frame_rate("avg_frame_rate").or_else(|| frame_rate("r_frame_rate"));
    let nb_frames = video_stream
        .and_then(|stream| stream.get("nb_frames"))
        .and_then(json_uint::<usize>)
        .filter(|frames| *frames > 0);
    let frames_in = |duration: Option<f64>| {
        let frames = (duration? * source_fps?).round();
        (frames.is_finite() && frames >= 1.0).then_some(frames as usize)
    };
    let total_frames = nb_frames.or_else(|| frames_in(duration_seconds));
    // The engine's loader takes the container's duration before the stream's own.
    let container_frames = nb_frames.or_else(|| {
        frames_in(
            format_duration
                .or(stream_duration)
                .or(stream_time_base_duration),
        )
    });

    Ok(ProbedVideoInfo {
        width,
        height,
        duration_seconds,
        source_fps,
        total_frames,
        container_frames,
    })
}

fn json_uint<T: TryFrom<u64> + std::str::FromStr>(value: &serde_json::Value) -> Option<T> {
    value
        .as_u64()
        .and_then(|value| T::try_from(value).ok())
        .or_else(|| value.as_str()?.parse::<T>().ok())
}

fn json_positive_f64(value: &serde_json::Value) -> Option<f64> {
    value
        .as_f64()
        .or_else(|| value.as_str()?.parse::<f64>().ok())
        .filter(|value| value.is_finite() && *value > 0.0)
}

fn parse_rational(value: &str) -> Option<f64> {
    let (numerator, denominator) = value.split_once('/')?;
    let numerator = numerator.parse::<f64>().ok()?;
    let denominator = denominator.parse::<f64>().ok()?;
    let ratio = numerator / denominator;
    (ratio.is_finite() && ratio > 0.0).then_some(ratio)
}

fn fps_filter_for_metadata(metadata: VideoMetadata, cfg: VideoFetchConfig) -> String {
    metadata
        .duration_seconds
        .and_then(|duration| fps_filter_for_duration(duration, cfg))
        .unwrap_or_else(|| format!("fps={}", cfg.sample_fps))
}

fn expected_sampled_frame_count(metadata: VideoMetadata, cfg: VideoFetchConfig) -> Option<usize> {
    let duration = metadata
        .duration_seconds
        .filter(|duration| duration.is_finite() && *duration > 0.0)?;
    Some(
        (duration * cfg.sample_fps)
            .round()
            .clamp(cfg.min_frames as f64, cfg.max_frames as f64) as usize,
    )
}

fn effective_sample_fps(duration_seconds: Option<f64>, cfg: VideoFetchConfig) -> f64 {
    duration_seconds
        .filter(|duration| duration.is_finite() && *duration > 0.0)
        .map(|duration| {
            let target_frames = (duration * cfg.sample_fps)
                .round()
                .clamp(cfg.min_frames as f64, cfg.max_frames as f64);
            target_frames / duration
        })
        .filter(|fps| fps.is_finite() && *fps > 0.0)
        .unwrap_or(cfg.sample_fps)
}

fn clip_sample_fps(
    selection: Option<&FrameSelection>,
    duration_seconds: Option<f64>,
    cfg: VideoFetchConfig,
) -> f64 {
    match (cfg.sampling, selection) {
        (FrameSampling::SteppedGroups { .. } | FrameSampling::Interval, Some(selection)) => {
            loader_sampled_fps(
                selection.frame_indices.len(),
                selection.total_frames,
                selection.source_fps,
            )
        }
        _ => effective_sample_fps(duration_seconds, cfg),
    }
}

fn loader_sampled_fps(picks: usize, total_frames: usize, source_fps: f64) -> f64 {
    if total_frames == 0 {
        return source_fps;
    }
    picks as f64 / total_frames as f64 * source_fps
}

/// ffmpeg refuses a select list of hundreds of terms (451 fails on 5.1.9, 201 on 8.1.3), so past
/// this a fixed-size spread expression is used where one reproduces it.
const FFMPEG_MAX_SELECT_TERMS: usize = 100;
const FFMPEG_SPREAD_EXTRA_TERMS: usize = 8;
/// ffmpeg gets the filter as one argument, which Linux bounds at 128 KiB (`MAX_ARG_STRLEN`); 1 KiB
/// under it leaves room for the appended pixel-format conversion.
const FFMPEG_MAX_LISTED_FILTER_BYTES: usize = 128 * 1024 - 1024;

#[derive(Debug, PartialEq)]
enum Resized {
    Unchanged,
    Empty { total_frames: usize },
    Selection(FrameSelection),
}

const SHORT_SELECTION: &str = "ffmpeg produced";

fn short_selection(produced: usize, expected: usize) -> MediaConnectorError {
    MediaConnectorError::VideoDecode(format!(
        "{SHORT_SELECTION} {produced} selected frames, expected {expected}"
    ))
}

fn is_short_selection(error: &MediaConnectorError) -> bool {
    matches!(error, MediaConnectorError::VideoDecode(text) if text.starts_with(SHORT_SELECTION))
}

#[derive(Debug, Clone, PartialEq)]
struct FrameSelection {
    source_fps: f64,
    claimed_frames: usize,
    total_frames: usize,
    frame_indices: Vec<usize>,
    unique_frames: Vec<(usize, usize)>,
    interval_rate: Option<f64>,
    rate_assumed: bool,
}

impl FrameSelection {
    fn from_metadata(metadata: VideoMetadata, cfg: VideoFetchConfig) -> Option<Self> {
        let unknown_rate = match cfg.sampling {
            FrameSampling::UpTo { .. } => Some(0.0),
            FrameSampling::EvenRounded if metadata.container_frames.is_some() => Some(ASSUMED_FPS),
            _ => None,
        };
        let source_fps = metadata.source_fps.or(unknown_rate)?;
        let claimed = metadata.container_frames.unwrap_or(0);
        let (total_frames, frame_indices) = if cfg.sampling.follows_the_loader() {
            let visible = metadata.total_frames.unwrap_or(claimed);
            loader_frames(claimed, visible, source_fps, cfg)
        } else {
            let total_frames = metadata.total_frames.filter(|total| *total > 0)?;
            (
                total_frames,
                sampled_frame_indices(total_frames, source_fps, cfg),
            )
        };
        if frame_indices.is_empty() {
            return None;
        }
        let mut selection = Self::new(source_fps, claimed, total_frames, frame_indices);
        selection.interval_rate = interval_walk_rate(source_fps, cfg);
        selection.rate_assumed =
            metadata.source_fps.is_none() && matches!(cfg.sampling, FrameSampling::EvenRounded);
        Some(selection)
    }

    fn new(
        source_fps: f64,
        claimed_frames: usize,
        total_frames: usize,
        frame_indices: Vec<usize>,
    ) -> Self {
        let unique_frames = counted_frame_indices(&frame_indices);
        Self {
            source_fps,
            claimed_frames,
            total_frames,
            frame_indices,
            unique_frames,
            interval_rate: None,
            rate_assumed: false,
        }
    }

    fn sized_to_visible(&self, visible: usize, cfg: VideoFetchConfig) -> Resized {
        if !cfg.sampling.follows_the_loader() {
            return Resized::Unchanged;
        }
        let (total_frames, frame_indices) =
            loader_frames(self.claimed_frames, visible, self.source_fps, cfg);
        if frame_indices.is_empty() {
            // A probe that decoded no frame at all says nothing about the clip's length; only a
            // visible clip the rate walk or the stepped groups pick nothing of is empty.
            return if visible > 0
                && matches!(
                    cfg.sampling,
                    FrameSampling::RateWalk { .. } | FrameSampling::SteppedGroups { .. }
                ) {
                Resized::Empty { total_frames }
            } else {
                Resized::Unchanged
            };
        }
        if frame_indices == self.frame_indices {
            return Resized::Unchanged;
        }
        Resized::Selection(Self::new(
            self.source_fps,
            self.claimed_frames,
            total_frames,
            frame_indices,
        ))
    }

    fn unique_count(&self) -> usize {
        self.unique_frames.len()
    }

    fn sequential_frames(&self) -> usize {
        self.unique_frames
            .last()
            .map_or(0, |(index, _)| index.saturating_add(1))
    }

    fn unique_indices(&self) -> Vec<usize> {
        self.unique_frames.iter().map(|(index, _)| *index).collect()
    }

    /// `\,` keeps the filtergraph parser from splitting.
    fn select_filter(&self) -> Result<String, MediaConnectorError> {
        if self.unique_frames.len() > FFMPEG_MAX_SELECT_TERMS {
            if let Some(filter) = self.spread_select_filter() {
                return Ok(filter);
            }
            if let Some(filter) = self.interval_walk_filter() {
                return Ok(filter);
            }
        }
        let bytes = self.listed_filter_len();
        if bytes > FFMPEG_MAX_LISTED_FILTER_BYTES {
            return Err(MediaConnectorError::FrameListTooLong {
                picks: self.unique_frames.len(),
                bytes,
                limit: FFMPEG_MAX_LISTED_FILTER_BYTES,
            });
        }
        let terms: Vec<String> = self
            .unique_frames
            .iter()
            .map(|(idx, _)| format!("eq(n\\,{idx})"))
            .collect();
        Ok(format!("select='{}'", terms.join("+")))
    }

    /// The first frame is named outright: `prev_selected_n` starts at zero on ffmpeg 6.1 but NaN on
    /// 8.1, so a step from it would skip the first frame.
    fn interval_walk_filter(&self) -> Option<String> {
        let rate = self.interval_rate?;
        let last = self.total_frames.checked_sub(1)?;
        let fps = self.source_fps;
        let eps = INTERVAL_WALK_EPS;
        let mut filter = format!(
            "select='eq(n\\,0)+eq(n\\,max(ceil(((prev_selected_n/{fps:?})+(1/{rate:?})-{eps:?})*{fps:?})\\,prev_selected_n+1))"
        );
        if self
            .unique_frames
            .last()
            .is_some_and(|(index, _)| *index == last)
        {
            filter.push_str(&format!("+eq(n\\,{last})"));
        }
        filter.push('\'');
        Some(filter)
    }

    fn listed_filter_len(&self) -> usize {
        let terms: usize = self
            .unique_frames
            .iter()
            .map(|(index, _)| 8 + index.checked_ilog10().map_or(1, |log| log as usize + 1))
            .sum();
        9 + terms - usize::from(!self.unique_frames.is_empty())
    }

    /// ffmpeg's `round` is half away from zero, so ties-to-even is spelled out; the step is found
    /// by `ceil`, not `round`, since truncation can move a pick more than half a step.
    fn spread_select_filter(&self) -> Option<String> {
        let unique: Vec<usize> = self.unique_frames.iter().map(|(index, _)| *index).collect();
        let last = self.total_frames.checked_sub(1).filter(|last| *last > 0)?;
        let steps = self
            .frame_indices
            .len()
            .checked_sub(1)
            .filter(|steps| *steps > 0)?;
        let spread = |denom: usize, selected: &[usize], bound: &str| {
            let floored = |step: f64| (step * last as f64 / denom as f64).floor() as usize;
            let stride = last as f64 / denom as f64;
            let nearest_to_even = |step: f64| (step * stride).round_ties_even() as usize;
            let floored_expr =
                format!("eq(n\\,floor(round(n*{denom}/{last})*{last}/{denom})){bound}");
            // As `stride` is parenthesised: `(step * last) / denom` can land across a tie.
            let x = format!("round(n*{denom}/{last})*({last}/{denom})");
            let nearest_expr = format!(
                "eq(n\\,floor({x})+gt({x}-floor({x})\\,0.5)+eq({x}-floor({x})\\,0.5)*mod(floor({x})\\,2)){bound}"
            );
            let truncated = |step: f64| {
                if step as usize == denom {
                    last
                } else {
                    (step * stride).floor() as usize
                }
            };
            let step = format!("ceil(n*{denom}/{last})");
            let truncated_expr = format!(
                "eq(n\\,max(floor({step}*({last}/{denom}))\\,eq({step}\\,{denom})*{last})){bound}"
            );
            let floored_extra = spread_misses(selected, last, denom, floored, f64::round);
            let nearest_extra = spread_misses(selected, last, denom, nearest_to_even, f64::round);
            let truncated_extra = spread_misses(selected, last, denom, truncated, f64::ceil);
            match (floored_extra, nearest_extra, truncated_extra) {
                (Some(extra), _, _) if extra.is_empty() => Some((floored_expr, extra)),
                (_, Some(extra), _) if extra.is_empty() => Some((nearest_expr, extra)),
                (_, _, Some(extra)) if extra.is_empty() => Some((truncated_expr, extra)),
                (Some(extra), _, _) => Some((floored_expr, extra)),
                (_, Some(extra), _) => Some((nearest_expr, extra)),
                (_, _, Some(extra)) => Some((truncated_expr, extra)),
                (None, None, None) => None,
            }
        };
        let described = spread(steps, &unique, "");
        let described = described.or_else(|| {
            if unique.last() == Some(&last) {
                return None;
            }
            let planned: Vec<usize> = unique.iter().copied().chain([last]).collect();
            let (expr, mut extra) = spread(steps + 1, &planned, &format!("*lt(n\\,{last})"))?;
            extra.retain(|index| *index != last);
            Some((expr, extra))
        });
        let described = described.or_else(|| {
            (1..=FFMPEG_SPREAD_EXTRA_TERMS).find_map(|drop| {
                let kept = unique.len().checked_sub(drop).filter(|kept| *kept > 2)?;
                let (own_last, own_denom) = (unique[kept - 1], kept - 1);
                let own_floored =
                    |step: f64| (step * own_last as f64 / own_denom as f64).floor() as usize;
                let extra =
                    spread_misses(&unique[..kept], own_last, own_denom, own_floored, f64::round)?;
                extra.is_empty().then(|| {
                    (
                        format!(
                            "eq(n\\,floor(round(n*{own_denom}/{own_last})*{own_last}/{own_denom}))*lte(n\\,{own_last})"
                        ),
                        unique[kept..].to_vec(),
                    )
                })
            })
        });
        let (expr, extra) = described?;
        let mut filter = format!("select='{expr}");
        for index in extra {
            filter.push_str(&format!("+eq(n\\,{index})"));
        }
        filter.push('\'');
        Some(filter)
    }

    fn expand<T: Clone>(&self, frames: Vec<T>) -> Result<Vec<T>, MediaConnectorError> {
        if frames.len() != self.unique_frames.len() {
            return Err(short_selection(frames.len(), self.unique_frames.len()));
        }
        let mut expanded = Vec::with_capacity(self.frame_indices.len());
        for (frame, &(_, repeat)) in frames.into_iter().zip(&self.unique_frames) {
            expanded.extend(std::iter::repeat_n(frame, repeat));
        }
        Ok(expanded)
    }

    fn sampling_info(&self) -> VideoSamplingInfo {
        VideoSamplingInfo {
            source_fps: self.source_fps,
            frame_indices: self.frame_indices.clone(),
        }
    }
}

fn spread_misses(
    selected: &[usize],
    last: usize,
    denom: usize,
    frame_at: impl Fn(f64) -> usize,
    step_at: fn(f64) -> f64,
) -> Option<Vec<usize>> {
    let step_of = |index: usize| step_at(index as f64 * denom as f64 / last as f64);
    let mut described: Vec<usize> = Vec::with_capacity(selected.len());
    for step in 0..=denom {
        let index = frame_at(step as f64);
        if described.last() != Some(&index) && frame_at(step_of(index)) == index {
            described.push(index);
        }
    }
    let mut extra = Vec::new();
    let mut described = described.iter().peekable();
    for index in selected {
        match described.peek() {
            Some(next) if *next == index => {
                described.next();
            }
            Some(next) if *next < index => return None,
            _ => extra.push(*index),
        }
    }
    if described.next().is_some() || extra.len() > FFMPEG_SPREAD_EXTRA_TERMS {
        return None;
    }
    Some(extra)
}

/// libswscale's rgb24 converter rounds differently from its SIMD RGBA kernels that the engine's
/// OpenCV loader gets, so convert to RGBA and drop the padding byte, which is exact.
const RGB_CONVERSION: &str = "format=rgba,format=rgb24";

struct FfmpegFrameArgs {
    filter: String,
    frames: String,
    sync: Option<[&'static str; 2]>,
}

impl FfmpegFrameArgs {
    async fn selected(selection: &FrameSelection) -> Result<Self, MediaConnectorError> {
        Ok(Self {
            filter: selection.select_filter()?,
            frames: selection.unique_count().to_string(),
            sync: Some(ffmpeg_passthrough_flag().await),
        })
    }

    fn resampled(fps_filter: String, cfg: VideoFetchConfig) -> Self {
        Self {
            filter: fps_filter,
            frames: cfg.max_frames.to_string(),
            sync: None,
        }
    }

    async fn for_metadata(
        selection: Option<&FrameSelection>,
        metadata: VideoMetadata,
        cfg: VideoFetchConfig,
    ) -> Result<Self, MediaConnectorError> {
        match selection {
            Some(selection) => Self::selected(selection).await,
            None => Ok(Self::resampled(fps_filter_for_metadata(metadata, cfg), cfg)),
        }
    }

    fn apply(&self, command: &mut Command) {
        let filter = format!("{},{RGB_CONVERSION}", self.filter);
        command.args(["-vf", &filter, "-frames:v", &self.frames]);
        if let Some(sync) = self.sync {
            command.args(sync);
        }
    }
}

const CLIENT_FILE_FORMATS: &str =
    "mov,matroska,avi,ogg,mpeg,mpegts,wav,flac,mp3,aiff,caf,aac,flv,asf,amr,dsf,gif";

const CLIENT_FILE_INPUT: [&str; 4] = [
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    CLIENT_FILE_FORMATS,
];

pub(crate) fn ffprobe_command(args: &[&str], input_path: &Path) -> Command {
    let mut command = Command::new("ffprobe");
    command.args(args).args(CLIENT_FILE_INPUT).arg(input_path);
    command
}

pub(crate) fn ffmpeg_input_command(args: &[&str], input_path: &Path) -> Command {
    let mut command = Command::new("ffmpeg");
    command
        .args(args)
        .args(CLIENT_FILE_INPUT)
        .arg("-i")
        .arg(input_path);
    command
}

fn ffmpeg_decode_command(threads: i32, autorotate: bool) -> Command {
    ffmpeg_decode_command_from(threads, autorotate, None)
}

fn ffmpeg_seek_decode_command(threads: i32, seek: &str) -> Command {
    ffmpeg_decode_command_from(threads, true, Some(seek))
}

fn ffmpeg_seek_run_command(
    input_path: &Path,
    segment: &SeekSegment,
    output_limit: usize,
    passthrough: [&'static str; 2],
) -> Command {
    let mut command = ffmpeg_seek_decode_command(1, &segment.seek_seconds);
    command.arg(input_path);
    let filter = format!("{},{RGB_CONVERSION}", segment.frame_filter());
    command.args(["-vf", &filter, "-frames:v", &segment.pts.len().to_string()]);
    command.args(passthrough);
    command.args([
        "-fs",
        &output_limit.to_string(),
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]);
    command
}

fn ffmpeg_decode_command_from(threads: i32, autorotate: bool, seek: Option<&str>) -> Command {
    let threads = threads.to_string();
    let mut command = Command::new("ffmpeg");
    command.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-threads",
        &threads,
    ]);
    if !autorotate {
        command.arg("-noautorotate");
    }
    if let Some(seek) = seek {
        command.args(["-ss", seek, "-copyts"]);
    }
    command.args(CLIENT_FILE_INPUT).arg("-i");
    command
}

const FPS_MODE_PASSTHROUGH: [&str; 2] = ["-fps_mode", "passthrough"];
const VSYNC_PASSTHROUGH: [&str; 2] = ["-vsync", "0"];

async fn ffmpeg_passthrough_flag() -> [&'static str; 2] {
    if let Some(flag) = FFMPEG_PASSTHROUGH_FLAG.get() {
        return *flag;
    }
    let mut command = Command::new("ffmpeg");
    command.arg("-version");
    let run = run_video_command_output(command, "ffmpeg", 0, VIDEO_COMMAND_TEXT_BYTES);
    let output = match run.await {
        Ok(output) => output,
        // A probe that did not run says nothing about the build: the current
        // flag for this decode, and the next decode probes again.
        Err(_) => return FPS_MODE_PASSTHROUGH,
    };
    if !output.status.success() {
        return FPS_MODE_PASSTHROUGH;
    }
    let flag = passthrough_flag_for_version(&String::from_utf8_lossy(&output.stdout));
    *FFMPEG_PASSTHROUGH_FLAG.get_or_init(|| flag)
}

/// ffmpeg 5.1 replaced `-vsync 0` with `-fps_mode passthrough`; a git snapshot states no release,
/// and libavcodec 59.37 is the one 5.1 shipped.
fn passthrough_flag_for_version(version_output: &str) -> [&'static str; 2] {
    const LIBAVCODEC_OF_5_1: (u32, u32) = (59, 37);
    match ffmpeg_version(version_output) {
        Some(version) if version < (5, 1) => VSYNC_PASSTHROUGH,
        Some(_) => FPS_MODE_PASSTHROUGH,
        None => match libavcodec_version(version_output) {
            Some(version) if version < LIBAVCODEC_OF_5_1 => VSYNC_PASSTHROUGH,
            _ => FPS_MODE_PASSTHROUGH,
        },
    }
}

fn libavcodec_version(version_output: &str) -> Option<(u32, u32)> {
    let line = version_output
        .lines()
        .find_map(|line| line.strip_prefix("libavcodec"))?;
    let mut parts = line.split('.').map(str::trim);
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

fn ffmpeg_version(version_output: &str) -> Option<(u32, u32)> {
    let (_, version) = version_output.lines().next()?.split_once("version ")?;
    let (major, rest) = version.trim_start_matches('n').split_once('.')?;
    let minor = rest.split(|c: char| !c.is_ascii_digit()).next()?;
    Some((major.parse().ok()?, minor.parse().ok()?))
}

fn fps_filter_for_duration(duration: f64, cfg: VideoFetchConfig) -> Option<String> {
    if !duration.is_finite() || duration <= 0.0 {
        return None;
    }
    let target_frames = (duration * cfg.sample_fps)
        .round()
        .clamp(cfg.min_frames as f64, cfg.max_frames as f64);
    let fps = (target_frames / duration).max(f64::EPSILON);
    Some(format!("fps={fps:.6}"))
}

async fn sampling_filter_for_video(input_path: &Path, cfg: VideoFetchConfig) -> (String, f64) {
    if let Ok(duration) = probe_video_duration_seconds(input_path).await {
        if let Some(filter) = fps_filter_for_duration(duration, cfg) {
            return (filter, effective_sample_fps(Some(duration), cfg));
        }
    }

    (format!("fps={}", cfg.sample_fps), cfg.sample_fps)
}

async fn probe_video_duration_seconds(input_path: &Path) -> Result<f64, MediaConnectorError> {
    match probe_video_info(input_path).await {
        Ok(ProbedVideoInfo {
            duration_seconds: Some(duration),
            ..
        }) => Ok(duration),
        Ok(_) | Err(_) => probe_video_duration_seconds_with_ffmpeg(input_path).await,
    }
}

async fn probe_video_duration_seconds_with_ffmpeg(
    input_path: &Path,
) -> Result<f64, MediaConnectorError> {
    let command = ffmpeg_input_command(&["-hide_banner", "-nostdin"], input_path);
    let output = run_video_command_output(command, "ffmpeg", 0, VIDEO_COMMAND_TEXT_BYTES).await?;

    let stderr = String::from_utf8_lossy(&output.stderr);
    parse_ffmpeg_duration_seconds(&stderr).ok_or_else(|| {
        MediaConnectorError::VideoDecode("failed to parse ffmpeg duration".to_string())
    })
}

fn parse_ffmpeg_duration_seconds(stderr: &str) -> Option<f64> {
    let marker = "Duration:";
    let start = stderr.find(marker)? + marker.len();
    let duration = stderr[start..].trim_start().split(',').next()?.trim();
    let mut parts = duration.split(':');
    let hours = parts.next()?.parse::<f64>().ok()?;
    let minutes = parts.next()?.parse::<f64>().ok()?;
    let seconds = parts.next()?.parse::<f64>().ok()?;
    Some(hours * 3600.0 + minutes * 60.0 + seconds)
}

fn split_png_stream(bytes: &[u8]) -> Result<Vec<&[u8]>, MediaConnectorError> {
    const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    const IEND: &[u8; 4] = b"IEND";

    let mut frames = Vec::new();
    let mut pos = 0;
    while pos < bytes.len() {
        let Some(rel_start) = bytes[pos..]
            .windows(PNG_SIG.len())
            .position(|w| w == PNG_SIG)
        else {
            break;
        };
        let start = pos + rel_start;
        let mut cursor = start + PNG_SIG.len();

        loop {
            let remaining = bytes.len() - cursor;
            if remaining < 12 {
                return Err(MediaConnectorError::VideoDecode(
                    "truncated PNG frame in ffmpeg output".to_string(),
                ));
            }
            let mut len_bytes = [0_u8; 4];
            len_bytes.copy_from_slice(&bytes[cursor..cursor + 4]);
            let len = u32::from_be_bytes(len_bytes) as usize;
            let chunk_type = &bytes[cursor + 4..cursor + 8];
            if remaining - 12 < len {
                return Err(MediaConnectorError::VideoDecode(
                    "truncated PNG chunk in ffmpeg output".to_string(),
                ));
            }
            cursor += 12 + len;
            if chunk_type == IEND {
                frames.push(&bytes[start..cursor]);
                pos = cursor;
                break;
            }
        }
    }

    Ok(frames)
}

#[cfg(test)]
fn parse_ppm_stream(bytes: &[u8]) -> Result<Vec<image::DynamicImage>, MediaConnectorError> {
    let layouts = parse_ppm_frame_layout(bytes)?;
    let mut frames = Vec::with_capacity(layouts.len());
    for layout in layouts {
        let end = layout.offset.checked_add(layout.len).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PPM frame size overflow".to_string())
        })?;
        let image = image::RgbImage::from_raw(
            layout.width,
            layout.height,
            bytes[layout.offset..end].to_vec(),
        )
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode(format!(
                "failed to build RGB frame from {} bytes for {}x{} video",
                layout.len, layout.width, layout.height
            ))
        })?;
        frames.push(image::DynamicImage::ImageRgb8(image));
    }
    Ok(frames)
}

fn parse_ppm_rgb_video(bytes: Bytes) -> Result<DecodedRgbVideo, MediaConnectorError> {
    let layouts = parse_ppm_frame_layout(&bytes)?;
    let decoded_bytes = layouts.iter().try_fold(0usize, |total, frame| {
        total.checked_add(frame.len).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PPM decoded byte size overflow".to_string())
        })
    })?;
    ensure_decoded_byte_limit(decoded_bytes)?;
    Ok(DecodedRgbVideo::new(bytes, layouts))
}

fn parse_ppm_frame_layout(bytes: &[u8]) -> Result<Vec<DecodedRgbFrame>, MediaConnectorError> {
    let mut frames = Vec::new();
    let mut pos = 0;

    while pos < bytes.len() {
        skip_ppm_whitespace_and_comments(bytes, &mut pos);
        if pos >= bytes.len() {
            break;
        }

        let magic = read_ppm_token(bytes, &mut pos)?.ok_or_else(|| {
            MediaConnectorError::VideoDecode("truncated PPM frame header".to_string())
        })?;
        if magic != b"P6" {
            return Err(MediaConnectorError::VideoDecode(format!(
                "unsupported PPM magic: {}",
                String::from_utf8_lossy(magic)
            )));
        }
        let width = parse_ppm_u32(bytes, &mut pos, "width")?;
        let height = parse_ppm_u32(bytes, &mut pos, "height")?;
        let max_value = parse_ppm_u32(bytes, &mut pos, "max value")?;
        if width == 0 || height == 0 {
            return Err(MediaConnectorError::VideoDecode(
                "PPM frame dimensions must be non-zero".to_string(),
            ));
        }
        if max_value != 255 {
            return Err(MediaConnectorError::VideoDecode(format!(
                "unsupported PPM max value: {max_value}"
            )));
        }
        if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
            return Err(MediaConnectorError::VideoDecode(
                "PPM header is not followed by pixel data".to_string(),
            ));
        }
        pos += 1;

        let frame_size = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| {
                MediaConnectorError::VideoDecode(format!(
                    "PPM frame dimensions are too large: {width}x{height}"
                ))
            })?;
        let end = pos.checked_add(frame_size).ok_or_else(|| {
            MediaConnectorError::VideoDecode("PPM frame size overflow".to_string())
        })?;
        if end > bytes.len() {
            return Err(MediaConnectorError::VideoDecode(
                "truncated PPM frame pixel data".to_string(),
            ));
        }
        frames.push(DecodedRgbFrame {
            width,
            height,
            offset: pos,
            len: frame_size,
        });
        pos = end;
    }

    if frames.is_empty() {
        return Err(MediaConnectorError::VideoDecode(
            "ffmpeg produced no frames".to_string(),
        ));
    }

    Ok(frames)
}

fn rawvideo_frame_size(width: u32, height: u32) -> Result<usize, MediaConnectorError> {
    let frame_size = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode(format!(
                "video frame dimensions are too large: {width}x{height}"
            ))
        })?;
    if frame_size == 0 {
        return Err(MediaConnectorError::VideoDecode(
            "video frame dimensions must be non-zero".to_string(),
        ));
    }
    Ok(frame_size)
}

fn parse_ppm_u32(bytes: &[u8], pos: &mut usize, field: &str) -> Result<u32, MediaConnectorError> {
    let token = read_ppm_token(bytes, pos)?
        .ok_or_else(|| MediaConnectorError::VideoDecode(format!("truncated PPM {field} header")))?;
    std::str::from_utf8(token)
        .ok()
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or_else(|| {
            MediaConnectorError::VideoDecode(format!(
                "invalid PPM {field}: {}",
                String::from_utf8_lossy(token)
            ))
        })
}

fn read_ppm_token<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
) -> Result<Option<&'a [u8]>, MediaConnectorError> {
    skip_ppm_whitespace_and_comments(bytes, pos);
    if *pos >= bytes.len() {
        return Ok(None);
    }

    let start = *pos;
    while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() {
        if bytes[*pos] == b'#' {
            return Err(MediaConnectorError::VideoDecode(
                "unexpected PPM comment inside token".to_string(),
            ));
        }
        *pos += 1;
    }
    Ok(Some(&bytes[start..*pos]))
}

fn skip_ppm_whitespace_and_comments(bytes: &[u8], pos: &mut usize) {
    loop {
        while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
            *pos += 1;
        }
        if *pos < bytes.len() && bytes[*pos] == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
            continue;
        }
        break;
    }
}

#[cfg(test)]
mod tests;

/// The vision patch factor MiniMax-M3's `max_long_side_pixel` must align to
/// (patch_size 14 * spatial merge 2).
pub(crate) const MAX_LONG_SIDE_PIXEL_FACTOR: u32 = 28;

/// Reject a `max_long_side_pixel` that is zero or not a multiple of the patch
/// factor, so the value cannot silently round to a different resolution tier.
fn validate_max_long_side_pixel(value: Option<u32>) -> Result<(), MediaConnectorError> {
    let Some(value) = value else {
        return Ok(());
    };
    if value == 0 || value % MAX_LONG_SIDE_PIXEL_FACTOR != 0 {
        return Err(MediaConnectorError::InvalidMaxLongSidePixel {
            value,
            factor: MAX_LONG_SIDE_PIXEL_FACTOR,
        });
    }
    Ok(())
}

/// Downscale so the longer side is at most `max_long_side_pixel`.
///
/// Images already within the bound are returned untouched, so the cap only
/// ever removes resolution. The aspect ratio is preserved; the vision
/// processor's own `smart_resize` then aligns the result to the patch grid.
/// Decode an image to pixels: JPEGs through libjpeg-turbo when it is present
/// (PIL's defaults, accurate IDCT and fancy upsampling, so the pixels match an
/// engine that decodes with PIL bit for bit; the pure-Rust decoder differs by
/// a few levels, which the vision encoder amplifies), everything else and any
/// turbojpeg failure through the `image` crate; then the long-side cap. A
/// frame the library decoded cleanly is served as it is. A JPEG the library
/// decoded with a warning, or that the fallback path would read, is refused
/// when its data ends in a form the end-marker walk refuses (its
/// entropy-coded data runs out, a progressive file misses its end marker,
/// or a second scan header or a table follows a single-scan frame's scan):
/// the warned frame is not kept, and the `image` crate's decoder never sees
/// the file (`jpeg_turbo::end_is_served`).
///
/// CMYK and YCCK JPEGs follow the same rule: with libjpeg-turbo they are
/// decompressed as CMYK and converted with PIL's arithmetic
/// (`jpeg_turbo::pil_cmyk_to_rgb`); without it the `image` crate's decoder
/// also treats the ink values as Adobe-inverted and multiplies them the same
/// way for plain CMYK, but its DCT and upsampling are its own and YCCK goes
/// through its own YCbCr step, so those pixels are close to PIL's, not equal.
/// A still WebP decodes through libwebp when it is present
/// (`webp_native::decode_webp`, the library the reference loaders use, in
/// the JPEG class of cost); without it, or for an animation, the `image`
/// crate's decoder takes it, with the same pixels on the files checked.
/// An icon file is read as the PNG its chosen entry holds, when it holds one
/// (`ico_png_entry`). AVIF is not decoded: no decoder for it is among the
/// crate's dependencies, and such a file is refused with a typed error that
/// names the format. OpenEXR, Radiance HDR and farbfeld are refused the same
/// way: their decoders are left out of the build.
///
/// `header_orientation` is the tag [`read_image_header`] read from these
/// bytes, when the caller holds it.
pub(crate) fn decode_frame_bytes(
    bytes: &[u8],
    max_long_side_pixel: Option<u32>,
    transparency: TransparencyPolicy,
    header_orientation: Option<image::metadata::Orientation>,
) -> Result<image::DynamicImage, MediaConnectorError> {
    // An icon file whose chosen entry is a PNG is that PNG from here on
    // (`ico_png_entry`): the entry's own colour type and chunks then drive
    // the rules below, as they do for a PNG on its own.
    let bytes = ico_png_entry(bytes).unwrap_or(bytes);
    // Either decoder holds a JPEG's coefficients beside its pixels where it
    // decodes the frame whole, and holds both to its limit.
    let held = decode_coefficients(bytes);
    let mut image = match decode_jpeg_rgb_beside(bytes, held) {
        Some(image) => {
            // libjpeg-turbo yields pixels only; the tag comes from the header.
            oriented(
                image,
                header_orientation.unwrap_or_else(|| jpeg_orientation(bytes)),
            )
        }
        None => {
            // A JPEG whose end the reference loader refuses is refused here: the decoder below
            // would serve one with the rest filled in.
            if is_jpeg(bytes) && !end_is_served(bytes) {
                return Err(MediaConnectorError::Image(image::ImageError::Decoding(
                    image::error::DecodingError::new(
                        image::error::ImageFormatHint::Exact(image::ImageFormat::Jpeg),
                        "the data behind the scan header ends in a form this decoder refuses",
                    ),
                )));
            }
            match decode_webp(bytes) {
                Some(image) => {
                    // libwebp yields pixels only; the tag comes from the file's
                    // metadata chunks.
                    oriented(
                        image,
                        header_orientation.unwrap_or_else(|| webp_orientation(bytes)),
                    )
                }
                None if bytes.starts_with(&PNG_SIGNATURE) => {
                    // A PNG goes to its decoder directly, as it reads it
                    // (`PngInput`), reserved and decoded as by the arm below.
                    let mut decoder =
                        PngDecoder::with_limits(PngInput::new(bytes), image::Limits::default())?;
                    let mut limits = image::Limits::default();
                    limits.reserve(decoder.total_bytes())?;
                    decoder.set_limits(limits)?;
                    let orientation = header_orientation.unwrap_or_else(|| png_orientation(bytes));
                    oriented(eight_bit_into_pool(decoder, false)?, orientation)
                }
                None if bytes.starts_with(&ICO_SIGNATURE) => {
                    // An icon goes to the crate's decoder as it reads it
                    // (`PngInput::icon`), or as a cursor where nothing of it
                    // is left out.
                    let input = PngInput::icon(bytes);
                    if input.entry.is_some() {
                        decoded_icon(input)?
                    } else {
                        decoded_icon(std::io::Cursor::new(bytes))?
                    }
                }
                None => 'general: {
                    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
                        .with_guessed_format()
                        .map_err(MediaConnectorError::Io)?;
                    // A GIF is read by its palette indices, or by the
                    // decoder below where `gif_by_palette_indices` hands it
                    // back.
                    if reader.format() == Some(image::ImageFormat::Gif) {
                        if let Some(image) = gif_by_palette_indices(bytes, transparency)? {
                            break 'general image;
                        }
                    }
                    let format = reader.format();
                    let mut decoder = reader.into_decoder()?;
                    // `ImageReader::decode` reserves the decoded buffer against the
                    // crate's allocation limit (512 MiB by default) before it
                    // decodes; `into_decoder` does not, so the reservation is made
                    // here. A file whose header declares more than the limit (a
                    // decompression bomb, or a JPEG the turbojpeg path handed over
                    // for its size) is refused without the allocation. The
                    // coefficients a JPEG decode holds beside the buffer are
                    // reserved with it.
                    let mut limits = image::Limits::default();
                    let total_bytes = decoder.total_bytes();
                    limits.reserve(total_bytes.saturating_add(held as u64))?;
                    // The cap `TiffDecoder::set_limits` puts on one strip's stored bytes
                    // (`tiff`'s `intermediate_buffer_size`); the TIFF fast path keeps to it.
                    let tiff_intermediate_limit = limits
                        .max_alloc
                        .unwrap_or(u64::MAX)
                        .saturating_sub(total_bytes);
                    decoder.set_limits(limits)?;
                    let orientation = header_orientation.unwrap_or_else(|| match format {
                        Some(image::ImageFormat::Jpeg) => jpeg_orientation(bytes),
                        Some(image::ImageFormat::WebP) => webp_orientation(bytes),
                        _ => decoder
                            .orientation()
                            .unwrap_or(image::metadata::Orientation::NoTransforms),
                    });
                    // Plain BMP and uncompressed baseline RGB TIFF are read here,
                    // behind the decoder's header parse and allocation limit; any
                    // other file stays with the crate's decoder.
                    let direct = match format {
                        Some(image::ImageFormat::Bmp) => {
                            plain_bmp_into_pool(bytes, decoder.dimensions())
                        }
                        Some(image::ImageFormat::Tiff)
                            if decoder.color_type() == image::ColorType::Rgb8 =>
                        {
                            plain_tiff_into_pool(
                                bytes,
                                decoder.dimensions(),
                                tiff_intermediate_limit,
                            )
                        }
                        _ => None,
                    };
                    let image = if let Some(image) = direct {
                        image
                    } else {
                        // No decoder here is held to write every byte of the image it reports (a
                        // GIF pixel beyond its colour table is never written), so its buffer
                        // arrives zeroed.
                        eight_bit_into_pool(decoder, true)?
                    };
                    oriented(image, orientation)
                }
            }
        }
    };
    image = clip_sixteen_bit_grey(image, bytes);
    image = narrow_sixteen_bit_colour(image);
    // Transparency applies before the cap: the compositing loader flattens first, and resampling
    // straight alpha would mix transparent pixels' stored colour into neighbours.
    image = apply_transparency(image, bytes, transparency);
    image = apply_max_long_side_pixel(image, max_long_side_pixel);
    Ok(image)
}

fn gif_by_palette_indices(
    bytes: &[u8],
    policy: TransparencyPolicy,
) -> Result<Option<image::DynamicImage>, MediaConnectorError> {
    let mut options = gif::DecodeOptions::new();
    options.set_color_output(gif::ColorOutput::Indexed);
    let mut decoder = options
        .read_info(std::io::Cursor::new(bytes))
        .map_err(gif_error)?;
    let (width, height) = (decoder.width(), decoder.height());
    let mut limits = image::Limits::default();
    limits.reserve(u64::from(width) * u64::from(height) * 4)?;
    let Some(frame) = decoder.next_frame_info().map_err(gif_error)? else {
        return Err(
            image::ImageError::Parameter(image::error::ParameterError::from_kind(
                image::error::ParameterErrorKind::NoMoreData,
            ))
            .into(),
        );
    };
    let place = FramePlace {
        left: usize::from(frame.left),
        top: usize::from(frame.top),
        width: usize::from(frame.width),
        rows: usize::from(frame.height),
    };
    let transparent = frame.transparent;
    // The `image` crate reads a frame of no pixels into an empty buffer, which its `gif` decoder
    // refuses, except an interlaced frame of no rows: no row is read and the screen stays blank.
    if (place.width == 0 || place.rows == 0) && !(frame.interlaced && place.rows == 0) {
        return match gif_empty_read() {
            Some(refusal) => Err(refusal.into()),
            None => Ok(None),
        };
    }
    let in_place = place.left == 0
        && place.width == usize::from(width)
        && place.top + place.rows <= usize::from(height);
    if !in_place {
        let frame_bytes = place
            .width
            .checked_mul(place.rows)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(image::ImageError::Limits(
                image::error::LimitError::from_kind(
                    image::error::LimitErrorKind::InsufficientMemory,
                ),
            ))?;
        limits.reserve_usize(frame_bytes)?;
    }
    let palette = decoder.palette().map_err(gif_error)?;
    let mut entries = image::RgbaImage::new(257, 1);
    for ((index, &[red, green, blue]), entry) in (0..=u8::MAX)
        .zip(palette.as_chunks::<3>().0)
        .zip(entries.pixels_mut())
    {
        let alpha = if transparent == Some(index) { 0 } else { 255 };
        entry.0 = [red, green, blue, alpha];
    }
    let colors = apply_transparency(image::DynamicImage::ImageRgba8(entries), bytes, policy);
    let (width, height) = (u32::from(width), u32::from(height));
    let channels = usize::from(colors.color().bytes_per_pixel());
    let mut pixels = buffer_pool::take(width as usize * height as usize * channels);
    let table = colors.as_bytes();
    if in_place {
        let row = width as usize * channels;
        let (above, rest) = pixels.split_at_mut(row * place.top);
        let (frame_rows, below) = rest.split_at_mut(row * place.rows);
        let pixel_count = place.width * place.rows;
        let tail = frame_rows.len() - pixel_count;
        if let Err(error) = decoder.read_into_buffer(&mut frame_rows[tail..]) {
            buffer_pool::recycle(pixels);
            return Err(gif_error(error).into());
        }
        if channels == 4 {
            spread_indices_in_place::<4>(table, frame_rows, [above, below]);
        } else {
            spread_indices_in_place_rgb(table, frame_rows, [above, below]);
        }
    } else {
        let mut indices = buffer_pool::take(place.width * place.rows);
        if let Err(error) = decoder.read_into_buffer(&mut indices) {
            buffer_pool::recycle(indices);
            buffer_pool::recycle(pixels);
            return Err(gif_error(error).into());
        }
        if channels == 4 {
            compose_indices::<4>(table, &indices, &mut pixels, width as usize, place);
        } else {
            compose_indices_rgb(table, &indices, &mut pixels, width as usize, place);
        }
        buffer_pool::recycle(indices);
    }
    let image = if channels == 4 {
        image::RgbaImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageRgba8)
    } else {
        image::RgbImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageRgb8)
    };
    #[expect(
        clippy::expect_used,
        reason = "pixels holds exactly width * height * channels bytes by construction"
    )]
    Ok(Some(image.expect("buffer matches image dimensions")))
}

const GIF_OF_AN_EMPTY_FRAME: &[u8] = &[
    b'G', b'I', b'F', b'8', b'9', b'a', 1, 0, 1, 0, 0x80, 0, 0, // screen, two colours
    0, 0, 0, 255, 255, 255, // the colours
    0x2C, 0, 0, 0, 0, 0, 0, 1, 0, 0, // a frame 0 wide, 1 high
    2, 0, // its LZW data: none
    0x3B,
];

fn gif_empty_read() -> Option<image::ImageError> {
    static REFUSAL: OnceLock<Option<Arc<gif::DecodingError>>> = OnceLock::new();
    let refusal = REFUSAL.get_or_init(|| {
        let mut options = gif::DecodeOptions::new();
        options.set_color_output(gif::ColorOutput::RGBA);
        let mut decoder = options.read_info(GIF_OF_AN_EMPTY_FRAME).ok()?;
        decoder.next_frame_info().ok()??;
        decoder.read_into_buffer(&mut []).err().map(Arc::new)
    });
    debug_assert!(
        matches!(
            refusal.as_deref(),
            None | Some(gif::DecodingError::Format(_))
        ),
        "an empty read refused otherwise would need gif_error's mapping"
    );
    let refusal = SharedGifError(Arc::clone(refusal.as_ref()?));
    Some(image::ImageError::Decoding(
        image::error::DecodingError::new(image::ImageFormat::Gif.into(), refusal),
    ))
}

struct SharedGifError(Arc<gif::DecodingError>);

impl std::fmt::Debug for SharedGifError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.0, f)
    }
}

impl std::fmt::Display for SharedGifError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(&*self.0, f)
    }
}

impl std::error::Error for SharedGifError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.0.source()
    }
}

/// Fewest frame pixels that take `PackedRgbPalette`: a smaller frame does not repay
/// filling its 1 KiB table, so it expands through the scalar `::<3>` walkers.
const RGB_PACK_MIN_PIXELS: usize = 512;

#[cfg(test)]
thread_local! {
    static RGB_4PX_CHUNKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static RGB_PACK_TABLES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn palette_colors<const N: usize>(table: &[u8]) -> &[[u8; N]; 257] {
    #[expect(
        clippy::expect_used,
        reason = "the table holds a colour for each of the 256 indices and one behind them"
    )]
    table.as_chunks::<N>().0.first_chunk().expect("257 colours")
}

struct PackedRgbPalette {
    packed: [u32; 256],
}

impl PackedRgbPalette {
    fn new(colors: &[[u8; 3]; 257]) -> Self {
        #[cfg(test)]
        RGB_PACK_TABLES.with(|c| c.set(c.get() + 1));
        let packed = std::array::from_fn(|i| {
            let [r, g, b] = colors[i];
            u32::from_le_bytes([r, g, b, 0])
        });
        Self { packed }
    }

    /// Expand `indices` into `dst`. Panics unless `dst.len() == 3 * indices.len()`.
    fn write_run(&self, dst: &mut [u8], indices: &[u8]) {
        assert_eq!(
            indices.len().checked_mul(3),
            Some(dst.len()),
            "RGB output buffer length {} must equal 3 * {} indices",
            dst.len(),
            indices.len()
        );
        let (dst12, dst_tail) = dst.as_chunks_mut::<12>();
        let (idx4, idx_tail) = indices.as_chunks::<4>();
        #[cfg(test)]
        RGB_4PX_CHUNKS.with(|c| c.set(c.get() + idx4.len()));
        for (out, &[i0, i1, i2, i3]) in dst12.iter_mut().zip(idx4) {
            let p0 = self.packed[usize::from(i0)];
            let p1 = self.packed[usize::from(i1)];
            let p2 = self.packed[usize::from(i2)];
            let p3 = self.packed[usize::from(i3)];
            let w0 = p0 | (p1 << 24);
            let w1 = (p1 >> 8) | (p2 << 16);
            let w2 = (p2 >> 16) | (p3 << 8);
            *out = bytemuck::cast([w0.to_le(), w1.to_le(), w2.to_le()]);
        }
        for (pixel, &index) in dst_tail.as_chunks_mut::<3>().0.iter_mut().zip(idx_tail) {
            let [r, g, b, _] = self.packed[usize::from(index)].to_le_bytes();
            *pixel = [r, g, b];
        }
    }
}

#[inline(always)]
fn spread_indices_in_place_with<const N: usize>(
    colors: &[[u8; N]; 257],
    frame_rows: &mut [u8],
    outside: [&mut [u8]; 2],
    mut write_run: impl FnMut(&mut [u8], &[u8]),
) {
    const LAST: usize = 128;
    let count = frame_rows.len() / N;
    let tail = frame_rows.len() - count;
    debug_assert_eq!(frame_rows.len(), N * count, "whole pixels of N bytes");
    let mut next = 0;
    while count - next > LAST {
        let run = (tail + next - N * next) / N;
        if run < LAST {
            break;
        }
        let (written, unread) = frame_rows.split_at_mut(tail + next);
        write_run(&mut written[N * next..N * (next + run)], &unread[..run]);
        next += run;
    }
    let mut last = [0_u8; 2 * LAST];
    let left = count - next;
    last[..left].copy_from_slice(&frame_rows[tail + next..]);
    write_run(&mut frame_rows[N * next..], &last[..left]);
    for part in outside {
        part.as_chunks_mut::<N>().0.fill(colors[256]);
    }
}

fn spread_indices_in_place_rgb(table: &[u8], frame_rows: &mut [u8], outside: [&mut [u8]; 2]) {
    if frame_rows.len() / 3 < RGB_PACK_MIN_PIXELS {
        spread_indices_in_place::<3>(table, frame_rows, outside);
        return;
    }
    let colors = palette_colors::<3>(table);
    let palette = PackedRgbPalette::new(colors);
    spread_indices_in_place_with::<3>(colors, frame_rows, outside, |dst, idxs| {
        palette.write_run(dst, idxs);
    });
}

fn spread_indices_in_place<const N: usize>(
    table: &[u8],
    frame_rows: &mut [u8],
    outside: [&mut [u8]; 2],
) {
    let colors = palette_colors::<N>(table);
    spread_indices_in_place_with::<N>(colors, frame_rows, outside, |dst, idxs| {
        for (pixel, &index) in dst.as_chunks_mut::<N>().0.iter_mut().zip(idxs) {
            *pixel = colors[usize::from(index)];
        }
    });
}

#[derive(Clone, Copy)]
struct FramePlace {
    left: usize,
    top: usize,
    width: usize,
    rows: usize,
}

#[inline(always)]
fn compose_indices_with<const N: usize>(
    colors: &[[u8; N]; 257],
    indices: &[u8],
    pixels: &mut [u8],
    screen_width: usize,
    place: FramePlace,
    mut write_run: impl FnMut(&mut [[u8; N]], &[u8]),
) {
    let blank = colors[256];
    debug_assert_eq!(
        indices.len(),
        place.width * place.rows,
        "one index for each pixel of the frame: fewer shift every row behind \
         the first short one"
    );
    if screen_width == 0 {
        return;
    }
    let start = place.left.min(screen_width);
    let end = (place.left + place.width).min(screen_width);
    let mut frame_rows = indices.chunks_exact(place.width.max(1));
    for (y, row) in pixels
        .as_chunks_mut::<N>()
        .0
        .chunks_mut(screen_width)
        .enumerate()
    {
        let frame_row = if y >= place.top {
            frame_rows.next()
        } else {
            None
        };
        let Some(frame_row) = frame_row else {
            row.fill(blank);
            continue;
        };
        let (before, rest) = row.split_at_mut(start);
        let (inside, after) = rest.split_at_mut(end - start);
        before.fill(blank);
        write_run(inside, &frame_row[..end - start]);
        after.fill(blank);
    }
}

fn compose_indices_rgb(
    table: &[u8],
    indices: &[u8],
    pixels: &mut [u8],
    screen_width: usize,
    place: FramePlace,
) {
    if place.width.saturating_mul(place.rows) < RGB_PACK_MIN_PIXELS
        || place.width.min(screen_width.saturating_sub(place.left)) < 4
    {
        compose_indices::<3>(table, indices, pixels, screen_width, place);
        return;
    }
    let colors = palette_colors::<3>(table);
    let palette = PackedRgbPalette::new(colors);
    compose_indices_with::<3>(
        colors,
        indices,
        pixels,
        screen_width,
        place,
        |inside, idxs| {
            palette.write_run(inside.as_flattened_mut(), idxs);
        },
    );
}

fn compose_indices<const N: usize>(
    table: &[u8],
    indices: &[u8],
    pixels: &mut [u8],
    screen_width: usize,
    place: FramePlace,
) {
    let colors = palette_colors::<N>(table);
    compose_indices_with::<N>(
        colors,
        indices,
        pixels,
        screen_width,
        place,
        |inside, idxs| {
            for (pixel, &index) in inside.iter_mut().zip(idxs) {
                *pixel = colors[usize::from(index)];
            }
        },
    );
}

fn gif_error(error: gif::DecodingError) -> image::ImageError {
    match error {
        gif::DecodingError::Io(error) => image::ImageError::IoError(error),
        other => image::ImageError::Decoding(image::error::DecodingError::new(
            image::ImageFormat::Gif.into(),
            other,
        )),
    }
}

fn decoded_icon<R: std::io::BufRead + std::io::Seek>(
    input: R,
) -> Result<image::DynamicImage, MediaConnectorError> {
    let mut decoder =
        image::ImageReader::with_format(input, image::ImageFormat::Ico).into_decoder()?;
    let mut limits = image::Limits::default();
    limits.reserve(decoder.total_bytes())?;
    decoder.set_limits(limits)?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    Ok(oriented(eight_bit_into_pool(decoder, true)?, orientation))
}

fn eight_bit_into_pool(
    decoder: impl image::ImageDecoder,
    zeroed: bool,
) -> image::ImageResult<image::DynamicImage> {
    type Layout = fn(u32, u32, Vec<u8>) -> Option<image::DynamicImage>;
    let layout: Layout = match decoder.color_type() {
        image::ColorType::Rgb8 => |width, height, pixels| {
            image::RgbImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageRgb8)
        },
        image::ColorType::Rgba8 => |width, height, pixels| {
            image::RgbaImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageRgba8)
        },
        image::ColorType::L8 => |width, height, pixels| {
            image::GrayImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageLuma8)
        },
        image::ColorType::La8 => |width, height, pixels| {
            image::GrayAlphaImage::from_raw(width, height, pixels)
                .map(image::DynamicImage::ImageLumaA8)
        },
        _ => return image::DynamicImage::from_decoder(decoder),
    };
    let Ok(len) = usize::try_from(decoder.total_bytes()) else {
        return image::DynamicImage::from_decoder(decoder);
    };
    let (width, height) = decoder.dimensions();
    let mut pixels = if zeroed {
        buffer_pool::take_zeroed(len)
    } else {
        buffer_pool::take_kept(len)
    };
    if let Err(error) = decoder.read_image(&mut pixels) {
        buffer_pool::recycle(pixels);
        return Err(error);
    }
    layout(width, height, pixels).ok_or_else(|| {
        image::ImageError::Parameter(image::error::ParameterError::from_kind(
            image::error::ParameterErrorKind::DimensionMismatch,
        ))
    })
}

fn plain_bmp_into_pool(bytes: &[u8], dimensions: (u32, u32)) -> Option<image::DynamicImage> {
    let header = bytes.get(..54)?;
    let word = |at: usize| -> Option<[u8; 4]> { header.get(at..at + 4)?.try_into().ok() };
    let plain = header.starts_with(b"BM")
        && matches!(u32::from_le_bytes(word(14)?), 40 | 52 | 56 | 108 | 124)
        && word(26)? == [1, 0, 24, 0]
        && word(30)? == [0; 4];
    if !plain {
        return None;
    }
    let (width, height) = dimensions;
    let stored_height = i32::from_le_bytes(word(22)?);
    let as_declared = u32::try_from(i32::from_le_bytes(word(18)?)) == Ok(width)
        && stored_height.unsigned_abs() == height;
    if !as_declared || width == 0 || height == 0 {
        return None;
    }
    let row_len = usize::try_from(width).ok()?.checked_mul(3)?;
    let rows = usize::try_from(height).ok()?;
    let stride = row_len.checked_add(3)? & !3;
    let offset = usize::try_from(u32::from_le_bytes(word(10)?)).ok()?;
    let stored = bytes.get(offset..)?.get(..stride.checked_mul(rows)?)?;
    let mut pixels = buffer_pool::take(row_len.checked_mul(rows)?);
    bgr_rows_into_rgb(stored, stride, stored_height < 0, row_len, &mut pixels);
    image::RgbImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageRgb8)
}

#[derive(Clone, Copy)]
enum TiffEndian {
    Little,
    Big,
}

impl TiffEndian {
    fn u16(self, b: [u8; 2]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes(b),
            Self::Big => u16::from_be_bytes(b),
        }
    }

    fn u32(self, b: [u8; 4]) -> u32 {
        match self {
            Self::Little => u32::from_le_bytes(b),
            Self::Big => u32::from_be_bytes(b),
        }
    }

    fn read_u16(self, bytes: &[u8], off: usize) -> Option<u16> {
        Some(self.u16(bytes.get(off..off.checked_add(2)?)?.try_into().ok()?))
    }

    fn read_u32(self, bytes: &[u8], off: usize) -> Option<u32> {
        Some(self.u32(bytes.get(off..off.checked_add(4)?)?.try_into().ok()?))
    }
}

#[derive(Clone, Copy)]
struct TiffEntry {
    ty: u16,
    count: usize,
    raw: [u8; 4],
}

fn tiff_read_uint(bytes: &[u8], endian: TiffEndian, entry: TiffEntry, idx: usize) -> Option<u32> {
    let elem = match entry.ty {
        1 => 1_usize,
        3 => 2,
        4 => 4,
        _ => return None,
    };
    if idx >= entry.count {
        return None;
    }
    let total = entry.count.checked_mul(elem)?;
    let slice = if total <= 4 {
        &entry.raw[..total]
    } else {
        let off = usize::try_from(endian.u32(entry.raw)).ok()?;
        bytes.get(off..)?.get(..total)?
    };
    let at = idx * elem;
    match entry.ty {
        1 => Some(u32::from(slice[at])),
        3 => Some(u32::from(endian.u16([slice[at], slice[at + 1]]))),
        4 => Some(endian.u32([slice[at], slice[at + 1], slice[at + 2], slice[at + 3]])),
        _ => None,
    }
}

/// Decodes classic 32-bit (`II`/`MM`, magic 42, `next_ifd == 0`) uncompressed RGB8 TIFFs into
/// the byte pool without `TiffDecoder`'s zeroed buffer. Accepts tags 256/257 (dimensions),
/// 258 (8), 259 (1), 262 (2 RGB), 266 (1), 273/279 (monotonic non-overlapping strips matching
/// `intermediate_limit`), 277 (3), 278 (>0), 284 (1), 317 (1), 339 (1), and ignores other tags;
/// tiles, palettes, extra samples, unknown field types and repeated checked tags fall back.
fn plain_tiff_into_pool(
    bytes: &[u8],
    dimensions: (u32, u32),
    intermediate_limit: u64,
) -> Option<image::DynamicImage> {
    let endian = match bytes.get(..2)? {
        b"II" => TiffEndian::Little,
        b"MM" => TiffEndian::Big,
        _ => return None,
    };
    if endian.read_u16(bytes, 2)? != 42 {
        return None;
    }
    let ifd_off = usize::try_from(endian.read_u32(bytes, 4)?).ok()?;
    if ifd_off < 8 {
        return None;
    }
    let num_entries = usize::from(endian.read_u16(bytes, ifd_off)?);
    let entries_start = ifd_off.checked_add(2)?;
    let next_ifd_off = entries_start.checked_add(num_entries.checked_mul(12)?)?;
    if endian.read_u32(bytes, next_ifd_off)? != 0 {
        return None;
    }

    let (width, height) = dimensions;
    if width == 0 || height == 0 {
        return None;
    }
    let mut seen = 0_u32;
    let mut mark = |bit: u32| -> Option<()> {
        if seen & bit != 0 {
            return None;
        }
        seen |= bit;
        Some(())
    };
    let mut rows_per_strip = height;
    let mut strip_offsets: Option<TiffEntry> = None;
    let mut strip_byte_counts: Option<TiffEntry> = None;

    for i in 0..num_entries {
        let off = entries_start + i * 12;
        let tag = endian.read_u16(bytes, off)?;
        let ty = endian.read_u16(bytes, off + 2)?;
        if ty == 0 || ty > 13 {
            return None;
        }
        let count = usize::try_from(endian.read_u32(bytes, off + 4)?).ok()?;
        let raw: [u8; 4] = bytes.get(off + 8..off + 12)?.try_into().ok()?;
        let entry = TiffEntry { ty, count, raw };
        let scalar = || -> Option<u32> {
            (entry.count == 1)
                .then(|| tiff_read_uint(bytes, endian, entry, 0))
                .flatten()
        };
        match tag {
            256 => {
                mark(1 << 0)?;
                if scalar()? != width {
                    return None;
                }
            }
            257 => {
                mark(1 << 1)?;
                if scalar()? != height {
                    return None;
                }
            }
            258 => {
                mark(1 << 2)?;
                if entry.count != 1 && entry.count != 3 {
                    return None;
                }
                for j in 0..entry.count {
                    if tiff_read_uint(bytes, endian, entry, j)? != 8 {
                        return None;
                    }
                }
            }
            259 => {
                mark(1 << 3)?;
                if scalar()? != 1 {
                    return None;
                }
            }
            262 => {
                mark(1 << 4)?;
                if scalar()? != 2 {
                    return None;
                }
            }
            266 => {
                mark(1 << 5)?;
                if scalar()? != 1 {
                    return None;
                }
            }
            273 => {
                mark(1 << 6)?;
                if entry.count == 0 {
                    return None;
                }
                strip_offsets = Some(entry);
            }
            277 => {
                mark(1 << 7)?;
                if scalar()? != 3 {
                    return None;
                }
            }
            278 => {
                mark(1 << 8)?;
                let rps = scalar()?;
                if rps == 0 {
                    return None;
                }
                rows_per_strip = rps;
            }
            279 => {
                mark(1 << 9)?;
                if entry.count == 0 {
                    return None;
                }
                strip_byte_counts = Some(entry);
            }
            284 => {
                mark(1 << 10)?;
                if scalar()? != 1 {
                    return None;
                }
            }
            317 => {
                mark(1 << 11)?;
                if scalar()? != 1 {
                    return None;
                }
            }
            339 => {
                mark(1 << 12)?;
                if entry.count != 1 && entry.count != 3 {
                    return None;
                }
                for j in 0..entry.count {
                    if tiff_read_uint(bytes, endian, entry, j)? != 1 {
                        return None;
                    }
                }
            }
            // Reject tiles, palettes, transfer functions, extra samples, JPEG tables, YCbCr.
            301 | 320 | 322..=325 | 338 | 347 | 530 => return None,
            _ => {}
        }
    }

    const REQUIRED: u32 =
        (1 << 0) | (1 << 1) | (1 << 2) | (1 << 4) | (1 << 6) | (1 << 7) | (1 << 9);
    if seen & REQUIRED != REQUIRED {
        return None;
    }
    let (offsets, counts) = (strip_offsets?, strip_byte_counts?);
    let row_bytes = usize::try_from(width).ok()?.checked_mul(3)?;
    let total_bytes = row_bytes.checked_mul(usize::try_from(height).ok()?)?;
    let strip_count = usize::try_from((height - 1) / rows_per_strip + 1).ok()?;
    if offsets.count != strip_count || counts.count != strip_count {
        return None;
    }

    // Validate every strip range and limit before taking a pooled buffer.
    let mut prev_end = 8_usize;
    let mut rem_rows = height;
    for idx in 0..strip_count {
        let strip_rows = usize::try_from(rows_per_strip.min(rem_rows)).ok()?;
        let expected = strip_rows.checked_mul(row_bytes)?;
        let offset = usize::try_from(tiff_read_uint(bytes, endian, offsets, idx)?).ok()?;
        let count = usize::try_from(tiff_read_uint(bytes, endian, counts, idx)?).ok()?;
        if count != expected || u64::try_from(count).ok()? > intermediate_limit || offset < prev_end
        {
            return None;
        }
        let end = offset.checked_add(expected)?;
        if end > bytes.len() {
            return None;
        }
        prev_end = end;
        rem_rows -= strip_rows as u32;
    }
    if rem_rows != 0 {
        return None;
    }

    let mut pixels = buffer_pool::take(total_bytes);
    let mut written = 0_usize;
    let mut rem_rows = height;
    for idx in 0..strip_count {
        let strip_rows = usize::try_from(rows_per_strip.min(rem_rows)).ok()?;
        let expected = strip_rows * row_bytes;
        let offset = usize::try_from(tiff_read_uint(bytes, endian, offsets, idx)?).ok()?;
        pixels[written..written + expected].copy_from_slice(&bytes[offset..offset + expected]);
        written += expected;
        rem_rows -= strip_rows as u32;
    }
    debug_assert_eq!(
        written, total_bytes,
        "plain TIFF must write every pooled byte"
    );
    image::RgbImage::from_raw(width, height, pixels).map(image::DynamicImage::ImageRgb8)
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn bgr_rows_into_rgb(
    stored: &[u8],
    stride: usize,
    top_down: bool,
    row_len: usize,
    pixels: &mut [u8],
) {
    let rows = pixels.len() / row_len;
    for (y, row) in pixels.chunks_exact_mut(row_len).enumerate() {
        let from_top = if top_down { y } else { rows - 1 - y };
        let Some(stored) = stored.chunks_exact(stride).nth(from_top) else {
            return;
        };
        for (pixel, &[blue, green, red]) in row
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(stored.as_chunks::<3>().0)
        {
            *pixel = [red, green, blue];
        }
    }
}

const ICO_SIGNATURE: [u8; 4] = [0, 0, 1, 0];

fn ico_png_entry(bytes: &[u8]) -> Option<&[u8]> {
    const DIRECTORY_HEADER: usize = 6;
    const ENTRY: usize = 16;
    if !bytes.starts_with(&ICO_SIGNATURE) {
        return None;
    }
    let count = usize::from(u16::from_le_bytes(bytes.get(4..6)?.try_into().ok()?));
    let directory = bytes.get(DIRECTORY_HEADER..DIRECTORY_HEADER.checked_add(count * ENTRY)?)?;
    let rank = |entry: &[u8; ENTRY]| {
        let side = |byte: u8| if byte == 0 { 256 } else { u32::from(byte) };
        let depth = match u16::from_le_bytes([entry[6], entry[7]]) {
            0 => match u32::from(entry[2]).saturating_sub(1).checked_ilog2() {
                Some(log) => log + 1,
                None => 256,
            },
            bits => u32::from(bits),
        };
        (side(entry[0]) * side(entry[1]), std::cmp::Reverse(depth))
    };
    let mut entries = directory.as_chunks::<ENTRY>().0.iter();
    let mut best = entries.next()?;
    let mut best_rank = rank(best);
    for entry in entries {
        let entry_rank = rank(entry);
        if entry_rank > best_rank {
            best = entry;
            best_rank = entry_rank;
        }
    }
    let offset =
        usize::try_from(u32::from_le_bytes([best[12], best[13], best[14], best[15]])).ok()?;
    let image = bytes.get(offset..)?;
    image.starts_with(&PNG_SIGNATURE).then_some(image)
}

/// Keep the high byte of each 16-bit sample as the engine's loader does; rounding lands one level
/// higher wherever the low byte is 128 or more.
fn narrow_sixteen_bit_colour(image: image::DynamicImage) -> image::DynamicImage {
    use image::DynamicImage::{
        ImageLumaA16, ImageLumaA8, ImageRgb16, ImageRgb8, ImageRgba16, ImageRgba8,
    };
    match image {
        ImageRgb16(wide) => ImageRgb8(high_bytes(wide)),
        ImageRgba16(wide) => ImageRgba8(high_bytes(wide)),
        ImageLumaA16(wide) => ImageLumaA8(high_bytes(wide)),
        other => other,
    }
}

fn high_bytes<Wide, Narrow>(
    image: image::ImageBuffer<Wide, Vec<u16>>,
) -> image::ImageBuffer<Narrow, Vec<u8>>
where
    Wide: image::Pixel<Subpixel = u16>,
    Narrow: image::Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();
    let bytes: Vec<u8> = image
        .into_raw()
        .into_iter()
        .map(|sample| (sample >> 8) as u8)
        .collect();
    #[expect(
        clippy::expect_used,
        reason = "the same pixel and channel count as the 16-bit buffer"
    )]
    image::ImageBuffer::from_raw(width, height, bytes).expect("buffer matches image dimensions")
}

/// Each 16-bit grey sample is clipped to 255, not scaled, as the engine's loader converts it,
/// keeping the gateway bit-identical to the engine.
fn clip_sixteen_bit_grey(image: image::DynamicImage, bytes: &[u8]) -> image::DynamicImage {
    let clipped = |width: u32, height: u32, samples: Vec<u8>| {
        #[expect(
            clippy::expect_used,
            reason = "one byte per 16-bit sample, the same pixel count"
        )]
        image::DynamicImage::ImageLuma8(
            image::GrayImage::from_raw(width, height, samples)
                .expect("buffer matches image dimensions"),
        )
    };
    match image {
        image::DynamicImage::ImageLuma16(wide) => {
            let (width, height) = wide.dimensions();
            let samples = wide
                .into_raw()
                .into_iter()
                .map(|sample| sample.min(255) as u8)
                .collect();
            clipped(width, height, samples)
        }
        image::DynamicImage::ImageLumaA16(wide)
            if png_colour_type(bytes) == Some(PNG_COLOUR_TYPE_GREYSCALE) =>
        {
            let (width, height) = wide.dimensions();
            let samples = wide
                .into_raw()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[sample, _alpha]| sample.min(&255).to_owned() as u8)
                .collect();
            clipped(width, height, samples)
        }
        other => other,
    }
}

pub(crate) fn apply_transparency(
    image: image::DynamicImage,
    bytes: &[u8],
    policy: TransparencyPolicy,
) -> image::DynamicImage {
    let image = if policy == TransparencyPolicy::CompositeOverWhite {
        lay_sixteen_bit_key_over_white(image, bytes)
    } else {
        image
    };
    if !image.color().has_alpha() {
        return image;
    }
    let flattened = match policy {
        TransparencyPolicy::KeepAlpha => return image,
        TransparencyPolicy::DropAlpha => match &image {
            image::DynamicImage::ImageLumaA8(la) => drop_luma_a_alpha(la),
            _ => image.to_rgb8(),
        },
        TransparencyPolicy::CompositeOverWhite => match &image {
            image::DynamicImage::ImageRgba8(rgba) => composite_over_white(rgba),
            image::DynamicImage::ImageLumaA8(la) => composite_luma_a_over_white(la),
            other => composite_over_white(&other.to_rgba8()),
        },
    };
    buffer_pool::recycle_image(image);
    image::DynamicImage::ImageRgb8(flattened)
}

fn lay_sixteen_bit_key_over_white(image: image::DynamicImage, bytes: &[u8]) -> image::DynamicImage {
    if !png_is_sixteen_bit(bytes) {
        return image;
    }
    match (png_colour_type(bytes), png_transparency_chunk(bytes), image) {
        (
            Some(PNG_COLOUR_TYPE_GREYSCALE),
            Some(&[_, key]),
            image::DynamicImage::ImageLuma8(mut grey),
        ) => {
            for sample in grey.iter_mut() {
                if *sample == key {
                    *sample = 255;
                }
            }
            image::DynamicImage::ImageLuma8(grey)
        }
        (Some(PNG_COLOUR_TYPE_TRUECOLOUR), Some(&[_, red, _, green, _, blue]), image) => {
            let mut rgb = image.to_rgb8();
            for pixel in rgb.pixels_mut() {
                if pixel.0 == [red, green, blue] {
                    pixel.0 = [255; 3];
                }
            }
            buffer_pool::recycle_image(image);
            image::DynamicImage::ImageRgb8(rgb)
        }
        (_, _, image) => image,
    }
}

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
const PNG_COLOUR_TYPE_GREYSCALE: u8 = 0;
const PNG_COLOUR_TYPE_TRUECOLOUR: u8 = 2;

fn png_is_sixteen_bit(bytes: &[u8]) -> bool {
    png_colour_type(bytes).is_some() && bytes.get(24) == Some(&16)
}

fn png_transparency_chunk(bytes: &[u8]) -> Option<&[u8]> {
    png_colour_type(bytes)?;
    let chunk = next_chunk(bytes, 0, PNG_SIGNATURE.len(), *b"tRNS")?;
    bytes.get(chunk.start + 8..chunk.end - 4)
}

fn png_colour_type(bytes: &[u8]) -> Option<u8> {
    let is_png = bytes.starts_with(&PNG_SIGNATURE) && bytes.get(12..16) == Some(&b"IHDR"[..]);
    if is_png {
        bytes.get(25).copied()
    } else {
        None
    }
}

fn png_chunk_at(bytes: &[u8], at: usize) -> Option<([u8; 4], usize)> {
    let (length, rest) = bytes.get(at..)?.split_first_chunk::<4>()?;
    let kind = *rest.first_chunk::<4>()?;
    let len = usize::try_from(u32::from_be_bytes(*length)).ok()?;
    let end = at.checked_add(12)?.checked_add(len)?;
    (end <= bytes.len()).then_some((kind, end))
}

fn next_chunk(
    bytes: &[u8],
    start: usize,
    mut at: usize,
    kind: [u8; 4],
) -> Option<std::ops::Range<usize>> {
    let header = start.checked_add(PNG_SIGNATURE.len())?;
    if !bytes
        .get(start..)
        .is_some_and(|png| png.starts_with(&PNG_SIGNATURE))
    {
        return None;
    }
    while let Some((found, end)) = png_chunk_at(bytes, at) {
        if (at == header && &found != b"IHDR") || &found == b"IDAT" || &found == b"IEND" {
            return None;
        }
        if found == kind {
            return Some(at..end);
        }
        at = end;
    }
    None
}

fn ico_decoder_entry(bytes: &[u8]) -> Option<usize> {
    const DIRECTORY_HEADER: usize = 6;
    const ENTRY: usize = 16;
    if !bytes.starts_with(&ICO_SIGNATURE) {
        return None;
    }
    let count = usize::from(u16::from_le_bytes(bytes.get(4..6)?.try_into().ok()?));
    let directory = bytes.get(DIRECTORY_HEADER..DIRECTORY_HEADER.checked_add(count * ENTRY)?)?;
    let score = |entry: &[u8; ENTRY]| {
        let planes = u16::from_le_bytes([entry[4], entry[5]]);
        let depth = u16::from_le_bytes([entry[6], entry[7]]);
        let side = |byte: u8| if byte == 0 { 256 } else { u32::from(byte) };
        (planes <= 256 && depth <= 256).then(|| (depth, side(entry[0]) * side(entry[1])))
    };
    let (last, rest) = directory.as_chunks::<ENTRY>().0.split_last()?;
    let mut best = last;
    let mut best_score = score(last)?;
    for entry in rest {
        let entry_score = score(entry)?;
        if entry_score > best_score {
            best = entry;
            best_score = entry_score;
        }
    }
    usize::try_from(u32::from_le_bytes([best[12], best[13], best[14], best[15]])).ok()
}

struct PngInput<'a> {
    bytes: &'a [u8],
    png: Option<usize>,
    next: Option<std::ops::Range<usize>>,
    at: usize,
    position: u64,
    entry: Option<usize>,
}

impl<'a> PngInput<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            png: Some(0),
            next: next_chunk(bytes, 0, PNG_SIGNATURE.len(), *b"iCCP"),
            at: 0,
            position: 0,
            entry: None,
        }
    }

    fn icon(bytes: &'a [u8]) -> Self {
        let entry = ico_decoder_entry(bytes).filter(|&start| {
            next_chunk(
                bytes,
                start,
                start.saturating_add(PNG_SIGNATURE.len()),
                *b"iCCP",
            )
            .is_some()
        });
        Self {
            bytes,
            png: None,
            next: None,
            at: 0,
            position: 0,
            entry,
        }
    }

    fn left_out_from(&self, at: Option<usize>) -> Option<std::ops::Range<usize>> {
        let png = self.png?;
        next_chunk(
            self.bytes,
            png,
            at.unwrap_or_else(|| png.saturating_add(PNG_SIGNATURE.len())),
            *b"iCCP",
        )
    }

    fn pass_left_out(&mut self) {
        while let Some(chunk) = self.next.clone().filter(|chunk| chunk.start <= self.at) {
            self.at = self.at.saturating_add(chunk.len());
            self.next = self.left_out_from(Some(chunk.end));
        }
    }

    fn readable(&self) -> &'a [u8] {
        let end = self
            .next
            .as_ref()
            .map_or(self.bytes.len(), |chunk| chunk.start);
        self.bytes.get(self.at..end).unwrap_or_default()
    }
}

impl std::io::Read for PngInput<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let readable = self.readable();
        let n = readable.len().min(buf.len());
        buf[..n].copy_from_slice(&readable[..n]);
        std::io::BufRead::consume(self, n);
        Ok(n)
    }
}

impl std::io::BufRead for PngInput<'_> {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        Ok(self.readable())
    }

    fn consume(&mut self, amount: usize) {
        let amount = amount.min(self.readable().len());
        self.at += amount;
        self.position += amount as u64;
        self.pass_left_out();
    }
}

impl std::io::Seek for PngInput<'_> {
    fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
        let position = match to {
            std::io::SeekFrom::Start(position) => Some(position),
            std::io::SeekFrom::End(offset) => {
                let mut left_out = 0;
                let mut next = self.left_out_from(None);
                while let Some(chunk) = next {
                    left_out += chunk.len();
                    next = self.left_out_from(Some(chunk.end));
                }
                ((self.bytes.len() - left_out) as u64).checked_add_signed(offset)
            }
            std::io::SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
        }
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "invalid seek to a negative or overflowing position",
            )
        })?;
        if self.entry.is_some_and(|start| start as u64 == position) {
            self.png = self.entry.take();
        }
        self.at = usize::try_from(position).unwrap_or(usize::MAX);
        self.next = self.left_out_from(None);
        self.pass_left_out();
        self.position = position;
        Ok(position)
    }

    fn stream_position(&mut self) -> std::io::Result<u64> {
        Ok(self.position)
    }
}

static OVER_WHITE: [[u8; 256]; 256] = {
    let mut table = [[0u8; 256]; 256];
    let mut alpha = 0;
    while alpha < 256 {
        let white = 255 * (255 - alpha) + 127;
        let mut value = 0;
        while value < 256 {
            table[alpha][value] = ((value * alpha + white) / 255) as u8;
            value += 1;
        }
        alpha += 1;
    }
    table
};

#[cfg_attr(
    all(target_arch = "x86_64", target_feature = "avx2", not(test)),
    expect(
        dead_code,
        reason = "with AVX2 on for all of the build only the tests call this loop"
    )
)]
fn blend_over_white_by_table(pixels: &[[u8; 4]], out: &mut [u8]) {
    for (rgb, px) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
        let over_white = &OVER_WHITE[usize::from(px[3])];
        *rgb = [px[0], px[1], px[2]].map(|value| over_white[usize::from(value)]);
    }
}

/// The sum is at most 65,152, so it fits sixteen bits, and for such a sum `(sum + 1 + (sum >> 8))
/// >> 8` is its quotient by 255.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn blend_over_white_by_arithmetic(pixels: &[[u8; 4]], out: &mut [u8]) {
    for (rgb, px) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
        let alpha = u16::from(px[3]);
        let white = 255 * (255 - alpha) + 127;
        *rgb = [px[0], px[1], px[2]].map(|value| {
            let sum = u16::from(value) * alpha + white;
            ((sum + 1 + (sum >> 8)) >> 8) as u8
        });
    }
}

#[cfg(target_arch = "x86_64")]
#[multiversion::multiversion(targets("x86_64+avx2"))]
fn blend_over_white(pixels: &[[u8; 4]], out: &mut [u8]) {
    multiversion::target::match_target! {
        "x86_64+avx2" => {
            if pixels.len() < 8 {
                blend_over_white_by_arithmetic(pixels, out);
                return;
            }
            let done = crate::vision::rgb_runs::avx2::kernel_or_plain!(
                blend_avx2::blend_eights(pixels, out),
                0
            );
            let (_, rest) = pixels.split_at(done);
            let (_, rest_out) = out.split_at_mut(3 * done);
            blend_over_white_by_arithmetic(rest, rest_out);
        },
        _ => blend_over_white_by_table(pixels, out),
    }
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(
    target_feature = "avx2",
    expect(
        dead_code,
        reason = "a build with AVX2 on for all of its code calls no kernel"
    )
)]
mod blend_avx2 {
    use core::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_mulhi_epu16, _mm256_mullo_epi16, _mm256_packus_epi16,
        _mm256_set1_epi16, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_srli_epi16,
        _mm256_sub_epi16, _mm256_unpackhi_epi8, _mm256_unpacklo_epi8, _mm256_xor_si256,
    };

    #[cfg(test)]
    #[multiversion::multiversion(targets("x86_64+avx2"))]
    pub(super) fn in_eights(pixels: &[[u8; 4]], out: &mut [u8]) -> usize {
        crate::vision::rgb_runs::avx2::kernel_or_plain!(blend_eights(pixels, out), {
            let _ = (pixels, out);
            0
        })
    }

    const ALPHA_LANES: [u8; 32] = {
        let mut mask = [0u8; 32];
        let mut byte = 0;
        while byte < 32 {
            let in_half = byte % 16;
            mask[byte] = (in_half / 8 * 8 + 6 + in_half % 2) as u8;
            byte += 1;
        }
        mask
    };

    const COLORS_FIRST: [u8; 32] = {
        let mut mask = [0x80u8; 32];
        let mut half = 0;
        while half < 2 {
            let mut i = 0;
            while i < 12 {
                mask[16 * half + i] = (i / 3 * 4 + i % 3) as u8;
                i += 1;
            }
            half += 1;
        }
        mask
    };

    #[inline]
    #[target_feature(enable = "avx2")]
    fn over_white(colors: __m256i, alpha: __m256i) -> __m256i {
        let below_white =
            _mm256_mullo_epi16(_mm256_xor_si256(colors, _mm256_set1_epi16(255)), alpha);
        let sum = _mm256_sub_epi16(
            _mm256_set1_epi16((255 * 255 + 127_u16).cast_signed()),
            below_white,
        );
        _mm256_srli_epi16::<7>(_mm256_mulhi_epu16(
            sum,
            _mm256_set1_epi16(0x8081_u16.cast_signed()),
        ))
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn blend_eights(pixels: &[[u8; 4]], out: &mut [u8]) -> usize {
        debug_assert_eq!(
            out.len(),
            3 * pixels.len(),
            "the blend writes three bytes a pixel: a shorter `out` drops the \
             groups behind its end without a word, a longer one keeps bytes \
             nobody wrote"
        );
        let (groups, _) = pixels.as_chunks::<8>();
        let (outs, _) = out.as_chunks_mut::<24>();
        let alpha_lanes: __m256i = bytemuck::must_cast(ALPHA_LANES);
        let colors_first: __m256i = bytemuck::must_cast(COLORS_FIRST);
        let zero = _mm256_setzero_si256();
        let mut done = 0;
        for (group, rgb) in groups.iter().zip(outs) {
            let word: __m256i = bytemuck::must_cast(*group);
            let low = _mm256_unpacklo_epi8(word, zero);
            let high = _mm256_unpackhi_epi8(word, zero);
            let low = over_white(low, _mm256_shuffle_epi8(low, alpha_lanes));
            let high = over_white(high, _mm256_shuffle_epi8(high, alpha_lanes));
            let packed = _mm256_shuffle_epi8(_mm256_packus_epi16(low, high), colors_first);
            let [first, second]: [[u8; 16]; 2] = bytemuck::must_cast(packed);
            rgb[..12].copy_from_slice(&first[..12]);
            rgb[12..].copy_from_slice(&second[..12]);
            done += 8;
        }
        done
    }

    #[cfg(test)]
    #[multiversion::multiversion(targets("x86_64+avx2"))]
    pub(super) fn luma_a_in_sixteens(pixels: &[[u8; 2]], out: &mut [u8]) -> usize {
        crate::vision::rgb_runs::avx2::kernel_or_plain!(blend_luma_a_sixteens(pixels, out), {
            let _ = (pixels, out);
            0
        })
    }

    const SPREAD_LO: [u8; 32] = [
        0, 0, 0, 2, 2, 2, 4, 4, 4, 6, 6, 6, 8, 8, 8, 10, 0, 0, 0, 2, 2, 2, 4, 4, 4, 6, 6, 6, 8, 8,
        8, 10,
    ];

    const SPREAD_HI: [u8; 32] = [
        10, 10, 12, 12, 12, 14, 14, 14, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 10, 10, 12,
        12, 12, 14, 14, 14, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
    ];

    #[target_feature(enable = "avx2")]
    pub(super) fn blend_luma_a_sixteens(pixels: &[[u8; 2]], out: &mut [u8]) -> usize {
        debug_assert_eq!(out.len(), 3 * pixels.len());
        let (groups, _) = pixels.as_chunks::<16>();
        let (outs, _) = out.as_chunks_mut::<48>();
        let lo_byte = _mm256_set1_epi16(0x00ff);
        let spread_lo: __m256i = bytemuck::must_cast(SPREAD_LO);
        let spread_hi: __m256i = bytemuck::must_cast(SPREAD_HI);
        let mut done = 0;
        for (group, rgb) in groups.iter().zip(outs) {
            let word: __m256i = bytemuck::must_cast(*group);
            let luma = _mm256_and_si256(word, lo_byte);
            let alpha = _mm256_srli_epi16::<8>(word);
            let blended = over_white(luma, alpha);
            let [lo0, lo1]: [[u8; 16]; 2] =
                bytemuck::must_cast(_mm256_shuffle_epi8(blended, spread_lo));
            let [hi0, hi1]: [[u8; 16]; 2] =
                bytemuck::must_cast(_mm256_shuffle_epi8(blended, spread_hi));
            rgb[..16].copy_from_slice(&lo0);
            rgb[16..24].copy_from_slice(&hi0[..8]);
            rgb[24..40].copy_from_slice(&lo1);
            rgb[40..48].copy_from_slice(&hi1[..8]);
            done += 16;
        }
        done
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn blend_over_white(pixels: &[[u8; 4]], out: &mut [u8]) {
    blend_over_white_by_table(pixels, out);
}

/// Composite an image carrying an alpha channel over opaque white using
/// Pillow's integer paste blend, matching `mistral_common._convert_to_rgb`.
pub(crate) fn composite_over_white_rgb(image: &image::DynamicImage) -> image::RgbImage {
    match image {
        image::DynamicImage::ImageRgba8(rgba) => composite_over_white(rgba),
        image::DynamicImage::ImageLumaA8(la) => composite_luma_a_over_white(la),
        other => composite_over_white(&other.to_rgba8()),
    }
}

/// Composite straight-alpha RGBA over opaque white with the reference's
/// integer blend ([`blend_over_white`]). A full alpha blends to the value it
/// is given, so the leading blocks in which every pixel is opaque keep their
/// stored colour without that blend, and the blend takes the image from the
/// first block that holds a transparent pixel; an image opaque throughout
/// calls no blend. The output is a buffer of the pool, and every pixel of the
/// image writes its three bytes.
fn composite_over_white(rgba: &image::RgbaImage) -> image::RgbImage {
    let (width, height) = rgba.dimensions();
    let (pixels, _) = rgba.as_raw()[..4 * width as usize * height as usize].as_chunks::<4>();
    let mut out = buffer_pool::take(3 * pixels.len());
    let lead = opaque_lead(pixels, &mut out);
    let (_, blended) = pixels.split_at(lead);
    let (_, rest) = out.split_at_mut(3 * lead);
    if !blended.is_empty() {
        blend_over_white(blended, rest);
    }
    #[expect(
        clippy::expect_used,
        reason = "out holds exactly width * height * 3 bytes by construction"
    )]
    image::RgbImage::from_raw(width, height, out).expect("buffer matches image dimensions")
}

const OPAQUE_BLOCK: usize = 1024;

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn opaque_lead(pixels: &[[u8; 4]], out: &mut [u8]) -> usize {
    let mut lead = 0;
    for (block, stored) in pixels
        .chunks(OPAQUE_BLOCK)
        .zip(out.chunks_mut(3 * OPAQUE_BLOCK))
    {
        let [.., alpha] = block
            .iter()
            .fold(u32::MAX, |all, px| all & u32::from_ne_bytes(*px))
            .to_ne_bytes();
        if alpha != u8::MAX {
            break;
        }
        for (rgb, px) in stored.as_chunks_mut::<3>().0.iter_mut().zip(block) {
            *rgb = [px[0], px[1], px[2]];
        }
        lead += block.len();
    }
    lead
}

#[cfg_attr(
    all(target_arch = "x86_64", target_feature = "avx2", not(test)),
    expect(
        dead_code,
        reason = "with AVX2 on for all of the build only the tests call this loop"
    )
)]
fn blend_luma_a_by_table(pixels: &[[u8; 2]], out: &mut [u8]) {
    for (rgb, &[luma, alpha]) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
        let v = OVER_WHITE[usize::from(alpha)][usize::from(luma)];
        *rgb = [v, v, v];
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn blend_luma_a_by_arithmetic(pixels: &[[u8; 2]], out: &mut [u8]) {
    for (rgb, &[luma, alpha]) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
        let a = u16::from(alpha);
        let sum = u16::from(luma) * a + 255 * (255 - a) + 127;
        let v = ((sum + 1 + (sum >> 8)) >> 8) as u8;
        *rgb = [v, v, v];
    }
}

#[cfg(target_arch = "x86_64")]
#[multiversion::multiversion(targets("x86_64+avx2"))]
fn blend_luma_a_over_white(pixels: &[[u8; 2]], out: &mut [u8]) {
    multiversion::target::match_target! {
        "x86_64+avx2" => {
            if pixels.len() < 16 {
                blend_luma_a_by_arithmetic(pixels, out);
                return;
            }
            let done = crate::vision::rgb_runs::avx2::kernel_or_plain!(
                blend_avx2::blend_luma_a_sixteens(pixels, out),
                0
            );
            let (_, rest) = pixels.split_at(done);
            let (_, rest_out) = out.split_at_mut(3 * done);
            blend_luma_a_by_arithmetic(rest, rest_out);
        },
        _ => blend_luma_a_by_table(pixels, out),
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn blend_luma_a_over_white(pixels: &[[u8; 2]], out: &mut [u8]) {
    blend_luma_a_by_table(pixels, out);
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn opaque_lead_luma_a(pixels: &[[u8; 2]], out: &mut [u8]) -> usize {
    let mut lead = 0;
    for (block, stored) in pixels
        .chunks(OPAQUE_BLOCK)
        .zip(out.chunks_mut(3 * OPAQUE_BLOCK))
    {
        let [_, alpha] = block
            .iter()
            .fold(u16::MAX, |all, px| all & u16::from_ne_bytes(*px))
            .to_ne_bytes();
        if alpha != u8::MAX {
            break;
        }
        for (rgb, &[luma, _]) in stored.as_chunks_mut::<3>().0.iter_mut().zip(block) {
            *rgb = [luma, luma, luma];
        }
        lead += block.len();
    }
    lead
}

fn composite_luma_a_over_white(la: &image::GrayAlphaImage) -> image::RgbImage {
    let (width, height) = la.dimensions();
    let (pixels, _) = la.as_raw()[..2 * width as usize * height as usize].as_chunks::<2>();
    let mut out = buffer_pool::take(3 * pixels.len());
    let lead = opaque_lead_luma_a(pixels, &mut out);
    let (_, blended) = pixels.split_at(lead);
    let (_, rest) = out.split_at_mut(3 * lead);
    if !blended.is_empty() {
        blend_luma_a_over_white(blended, rest);
    }
    #[expect(
        clippy::expect_used,
        reason = "out holds exactly width * height * 3 bytes by construction"
    )]
    image::RgbImage::from_raw(width, height, out).expect("buffer matches image dimensions")
}

fn drop_luma_a_alpha(la: &image::GrayAlphaImage) -> image::RgbImage {
    let (width, height) = la.dimensions();
    let (pixels, _) = la.as_raw()[..2 * width as usize * height as usize].as_chunks::<2>();
    let mut out = buffer_pool::take(3 * pixels.len());
    for (rgb, &[luma, _]) in out.as_chunks_mut::<3>().0.iter_mut().zip(pixels) {
        *rgb = [luma, luma, luma];
    }
    #[expect(
        clippy::expect_used,
        reason = "out holds exactly width * height * 3 bytes by construction"
    )]
    image::RgbImage::from_raw(width, height, out).expect("buffer matches image dimensions")
}

#[cfg(test)]
pub(crate) fn decode_image_bytes(
    bytes: &[u8],
    max_long_side_pixel: Option<u32>,
    transparency: TransparencyPolicy,
) -> Result<image::DynamicImage, MediaConnectorError> {
    decode_frame_bytes(bytes, max_long_side_pixel, transparency, None)
}

/// Read the header once to plan the oriented size, cap and working pixels.
fn read_image_header(
    bytes: &[u8],
    max_long_side_pixel: Option<u32>,
    transparency: TransparencyPolicy,
    reserve: Option<&ByteReservation<'_>>,
) -> Result<(ImageSize, image::metadata::Orientation), MediaConnectorError> {
    // The same entry the decode reads, so the two agree on an icon.
    let bytes = ico_png_entry(bytes).unwrap_or(bytes);
    // The JPEG decoder copies all it is handed before it reads the header,
    // so it is handed the part before the first scan, which holds the size
    // and the orientation tag. Where that part does not read, the whole file
    // is read and its answer stands, a refusal too.
    let header = header_part(bytes).and_then(|part| header_of(part).ok());
    let ImageHeader {
        size: (stored_width, stored_height),
        orientation,
        color,
        coefficient_bytes,
        decode_frame,
        four_components,
    } = match header {
        Some(header) => header,
        None => header_of(bytes)?,
    };
    let (width, height) = if orientation_swaps_axes(orientation) {
        (stored_height, stored_width)
    } else {
        (stored_width, stored_height)
    };
    let resized = max_long_side_pixel.and_then(|cap| capped_dimensions(width, height, cap));
    if reserve.is_some() {
        let pixel_bytes = |w: u32, h: u32, bytes_per_pixel: usize| {
            (w as usize)
                .saturating_mul(h as usize)
                .saturating_mul(bytes_per_pixel)
        };
        let larger = |term: &dyn Fn((u32, u32)) -> usize| {
            decode_frame
                .map_or(0, term)
                .max(term((stored_width, stored_height)))
        };
        // Native JPEG can emit RGB from a grayscale header.
        let bytes_per_pixel = usize::from(color.bytes_per_pixel()).max(3);
        let pixels = |bytes_per_pixel: usize| larger(&|(w, h)| pixel_bytes(w, h, bytes_per_pixel));
        // The pixels of the frame the decode reads, which libjpeg-turbo writes
        // four bytes a pixel for a frame of four components before it narrows
        // them.
        let source_bytes = pixels(if four_components {
            bytes_per_pixel.max(4)
        } else {
            bytes_per_pixel
        });
        let flatten = color.has_alpha() && transparency != TransparencyPolicy::KeepAlpha;
        let resize_bytes = larger(&|(frame_width, frame_height)| {
            let (width, height) = if orientation_swaps_axes(orientation) {
                (frame_height, frame_width)
            } else {
                (frame_width, frame_height)
            };
            max_long_side_pixel
                .and_then(|cap| capped_dimensions(width, height, cap))
                .map_or(0, |(w, h)| {
                    let rgb = flatten
                        || matches!(color, image::ColorType::Rgb8 | image::ColorType::Rgb16);
                    let scratch = if rgb {
                        pixel_bytes(width, 1, 12)
                    } else {
                        pixel_bytes(width, h, 16)
                    };
                    pixel_bytes(w, h, if flatten { 3 } else { bytes_per_pixel })
                        .saturating_add(scratch)
                })
        });
        let orientation_bytes = if orientation == image::metadata::Orientation::NoTransforms {
            0
        } else {
            pixels(bytes_per_pixel)
        };
        let alpha_bytes = if !flatten {
            0
        } else if transparency == TransparencyPolicy::CompositeOverWhite
            && !matches!(color, image::ColorType::Rgba8 | image::ColorType::Rgba16)
        {
            // Other alpha layouts are charged as if expanded to RGBA8; `La8`/`La16` are not, but
            // the slack stands in for what `scratch` misses for them.
            pixel_bytes(width, height, 7)
        } else {
            pixel_bytes(width, height, 3)
        };
        let narrow_bytes = if color.bytes_per_pixel() > color.channel_count() {
            pixel_bytes(width, height, usize::from(color.channel_count()))
        } else {
            0
        };
        let transform_bytes = orientation_bytes.max(alpha_bytes).max(narrow_bytes);
        let coefficient_bytes = coefficients_held(
            coefficient_bytes,
            (stored_width, stored_height),
            decode_frame,
        );
        reserve_input_bytes(
            reserve,
            source_bytes.saturating_add(resize_bytes.max(transform_bytes).max(coefficient_bytes)),
        )?;
    }
    let (width, height) = resized.unwrap_or((width, height));
    Ok((ImageSize::new(width, height), orientation))
}

#[cfg(test)]
pub(crate) fn encoded_image_size(
    bytes: &[u8],
    max_long_side_pixel: Option<u32>,
) -> Result<(ImageSize, image::metadata::Orientation), MediaConnectorError> {
    read_image_header(
        bytes,
        max_long_side_pixel,
        TransparencyPolicy::KeepAlpha,
        None,
    )
}

/// What the image decoder reads of an encoded image's header, and what its
/// decode holds beside the pixels.
struct ImageHeader {
    /// The stored width and height.
    size: (u32, u32),
    orientation: image::metadata::Orientation,
    color: image::ColorType,
    coefficient_bytes: Option<usize>,
    decode_frame: Option<(u32, u32)>,
    /// Whether the frame the JPEG decode reads holds four components, which
    /// libjpeg-turbo writes four bytes a pixel before it narrows them.
    four_components: bool,
}

/// The coefficients a JPEG decode holds for its whole frame beside the pixels
/// until it ends, from what [`header_of`] read: the walk's count. Where the
/// walk read no frame of a JPEG, the most that any frame of its stored `size`
/// holds stands for them: the frame is decoded before it is turned. The walk
/// does not count a frame the JPEG decode reads in its place: the most that
/// frame holds stands where it is larger.
fn coefficients_held(
    walked: Option<usize>,
    size: (u32, u32),
    decode_frame: Option<(u32, u32)>,
) -> usize {
    let most = |(width, height): (u32, u32)| JpegFrame::most_coefficient_bytes(width, height);
    walked
        .unwrap_or_else(|| most(size))
        .max(decode_frame.map_or(0, most))
}

fn decode_coefficients(bytes: &[u8]) -> usize {
    if !is_jpeg(bytes) {
        return 0;
    }
    header_part(bytes)
        .and_then(|part| header_of(part).ok())
        .or_else(|| header_of(bytes).ok())
        .map_or(0, |header| {
            coefficients_held(header.coefficient_bytes, header.size, header.decode_frame)
        })
}

/// The [`ImageHeader`] of an encoded image.
fn header_of(bytes: &[u8]) -> Result<ImageHeader, MediaConnectorError> {
    // A PNG goes to its decoder directly, as it reads it (`PngInput`), with
    // the limits the image reader gives it.
    if bytes.starts_with(&PNG_SIGNATURE) {
        let decoder = PngDecoder::with_limits(PngInput::new(bytes), image::Limits::default())?;
        return Ok(ImageHeader {
            size: decoder.dimensions(),
            orientation: png_orientation(bytes),
            color: decoder.color_type(),
            coefficient_bytes: Some(0),
            decode_frame: None,
            four_components: false,
        });
    }
    // An icon goes to the crate's decoder as it reads it (`PngInput::icon`),
    // or as a cursor where nothing of it is left out.
    if bytes.starts_with(&ICO_SIGNATURE) {
        let input = PngInput::icon(bytes);
        return if input.entry.is_some() {
            icon_header(input)
        } else {
            icon_header(std::io::Cursor::new(bytes))
        };
    }
    let reader = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .map_err(MediaConnectorError::Io)?;
    // A JPEG's header is walked first. Where every segment of it keeps the
    // rules its decoder parses by, the walk states what that decoder would
    // and the decoder is not built: it copies what it is handed and builds a
    // lookup table for each Huffman definition, which no decode here reads.
    let format = reader.format();
    let jpeg = format == Some(image::ImageFormat::Jpeg);
    let walked = if jpeg {
        walked_jpeg_header(bytes)
    } else {
        None
    };
    let read = jpeg
        .then(|| crate::jpeg_turbo::frame_header_end(bytes))
        .flatten();
    let coefficient_bytes = if jpeg {
        walked
            .filter(|header| read.is_none_or(|(_, end)| header.frame_end == Some(end)))
            .and_then(|header| header.coefficient_bytes)
    } else {
        Some(0)
    };
    let decode_frame = |size: (u32, u32)| {
        read.and_then(|(frame, _)| {
            Some((
                u32::try_from(frame.width).ok()?,
                u32::try_from(frame.height).ok()?,
            ))
        })
        .filter(|&frame| frame != size)
    };
    let four_components = read.is_some_and(|(frame, _)| frame.components == 4);
    if let Some(WalkedJpegHeader {
        size: Some(size),
        orientation,
        color,
        four_components: walked_four_components,
        ..
    }) = walked
    {
        return Ok(ImageHeader {
            size,
            orientation,
            color,
            coefficient_bytes,
            decode_frame: decode_frame(size),
            four_components: walked_four_components || four_components,
        });
    }
    let mut decoder = reader.into_decoder()?;
    // The decoder has parsed a JPEG's header by now; its own orientation call
    // would parse every table of it a second time.
    let orientation = if format == Some(image::ImageFormat::WebP) {
        webp_orientation(bytes)
    } else {
        walked
            .map(|header| header.orientation)
            .or_else(|| decoder.orientation().ok())
            .unwrap_or(image::metadata::Orientation::NoTransforms)
    };
    let size = decoder.dimensions();
    Ok(ImageHeader {
        size,
        orientation,
        color: decoder.color_type(),
        coefficient_bytes,
        decode_frame: decode_frame(size),
        four_components,
    })
}

fn icon_header<R: std::io::BufRead + std::io::Seek>(
    input: R,
) -> Result<ImageHeader, MediaConnectorError> {
    let mut decoder =
        image::ImageReader::with_format(input, image::ImageFormat::Ico).into_decoder()?;
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    Ok(ImageHeader {
        size: decoder.dimensions(),
        orientation,
        color: decoder.color_type(),
        coefficient_bytes: Some(0),
        decode_frame: None,
        four_components: false,
    })
}

fn jpeg_orientation(bytes: &[u8]) -> image::metadata::Orientation {
    let walked = walked_jpeg_header(bytes);
    if let Some(WalkedJpegHeader {
        size: Some(_),
        orientation,
        ..
    }) = walked
    {
        return orientation;
    }
    JpegDecoder::new(std::io::Cursor::new(bytes))
        .ok()
        .and_then(|mut decoder| {
            walked
                .map(|header| header.orientation)
                .or_else(|| decoder.orientation().ok())
        })
        .unwrap_or(image::metadata::Orientation::NoTransforms)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WalkedJpegHeader {
    orientation: image::metadata::Orientation,
    size: Option<(u32, u32)>,
    color: image::ColorType,
    coefficient_bytes: Option<usize>,
    frame_end: Option<usize>,
    four_components: bool,
}

fn walked_jpeg_header(bytes: &[u8]) -> Option<WalkedJpegHeader> {
    let mut exif = None;
    let mut xmp = None;
    let mut parses = bytes.starts_with(&[0xFF, 0xD8]);
    let mut frame: Option<JpegFrame> = None;
    let mut frame_end = None;
    let mut color = image::ColorType::Rgb8;
    let mut last = 0;
    let mut at = 2;
    loop {
        let mut byte = *bytes.get(at)?;
        at += 1;
        if last == 0xFF {
            while byte == 0xFF || byte == 0x00 {
                last = byte;
                byte = *bytes.get(at)?;
                at += 1;
            }
        }
        if last == 0xFF {
            if byte == 0xDA {
                let scan = bytes.get(at..).unwrap_or_default();
                return Some(WalkedJpegHeader {
                    orientation: exif
                        .and_then(tiff_orientation)
                        .or_else(|| xmp.and_then(xmp_orientation))
                        .unwrap_or(image::metadata::Orientation::NoTransforms),
                    size: frame
                        .filter(|frame| parses && frame.takes_scan(scan))
                        .map(|frame| frame.size),
                    color,
                    coefficient_bytes: frame.map(|frame| frame.coefficient_bytes(scan)),
                    frame_end,
                    four_components: frame.is_some_and(|frame| frame.count == 4),
                });
            }
            let length = usize::from(u16::from_be_bytes([*bytes.get(at)?, *bytes.get(at + 1)?]));
            // The `image` crate's header parse reads five bytes of an `APP0` body once the length
            // passes five, so at a length of 6 it reads one byte past the segment.
            if byte == 0xE0 && length == 6 {
                return None;
            }
            let body = bytes.get(at + 2..at + length)?;
            if byte == 0xE1 {
                if let Some(payload) = body.strip_prefix(b"Exif\0\0") {
                    if !payload.is_empty() {
                        exif = Some(payload);
                    }
                } else if let Some(payload) = body.strip_prefix(b"http://ns.adobe.com/xap/1.0/\0") {
                    if !payload.is_empty() {
                        xmp = Some(payload);
                    }
                }
            }
            let had_frame = frame.is_some();
            let segment_parses = jpeg_segment_parses(byte, body, &mut frame);
            if !had_frame && frame.is_some() {
                frame_end = Some(at + length);
            }
            parses = parses && segment_parses;
            if byte == 0xEE && body.starts_with(b"Adobe") {
                color = image::ColorType::Rgb8;
            } else if matches!(byte, 0xC0..=0xC2) && frame.is_some_and(|frame| frame.count == 1) {
                color = image::ColorType::L8;
            }
            at += length;
        }
        last = byte;
    }
}

#[derive(Clone, Copy)]
struct JpegFrame {
    size: (u32, u32),
    components: [u8; 4],
    count: usize,
    sampling: [u8; 4],
    progressive: bool,
}

impl JpegFrame {
    fn read(body: &[u8], progressive: bool) -> Option<Self> {
        let (&[precision, h0, h1, w0, w1, count], components) = body.split_first_chunk::<6>()?;
        let (width, height) = (u16::from_be_bytes([w0, w1]), u16::from_be_bytes([h0, h1]));
        let count = usize::from(count);
        if precision != 8
            || width == 0
            || height == 0
            || !(1..=4).contains(&count)
            || components.len() != 3 * count
        {
            return None;
        }
        let mut identifiers = [0; 4];
        let mut factors = [0; 4];
        let components = components.as_chunks::<3>().0;
        for ((identifier, factor), &[id, sampling, table]) in
            identifiers.iter_mut().zip(&mut factors).zip(components)
        {
            let (horizontal, vertical) = (sampling >> 4, sampling & 0x0F);
            if !matches!(horizontal, 1 | 2 | 4) || !(1..=4).contains(&vertical) || table > 3 {
                return None;
            }
            *identifier = id;
            *factor = sampling;
        }
        Some(Self {
            size: (u32::from(width), u32::from(height)),
            components: identifiers,
            count,
            sampling: factors,
            progressive,
        })
    }

    fn coefficient_bytes(&self, scan: &[u8]) -> usize {
        let every_component_first = scan
            .get(2)
            .is_some_and(|&count| usize::from(count) == self.count);
        if !self.progressive && every_component_first {
            return 0;
        }
        let factors = &self.sampling[..self.count];
        let largest = |factor: fn(u8) -> u8| {
            usize::from(
                factors
                    .iter()
                    .map(|&packed| factor(packed))
                    .max()
                    .unwrap_or(1),
            )
        };
        let (most_across, most_down) = (
            largest(|packed| packed >> 4),
            largest(|packed| packed & 0x0F),
        );
        let (width, height) = (self.size.0 as usize, self.size.1 as usize);
        factors
            .iter()
            .map(|&packed| {
                let (across, down) = (usize::from(packed >> 4), usize::from(packed & 0x0F));
                let columns = (width * across)
                    .div_ceil(8 * most_across)
                    .next_multiple_of(across);
                let rows = (height * down)
                    .div_ceil(8 * most_down)
                    .next_multiple_of(down);
                columns * rows * 128
            })
            .sum()
    }

    fn most_coefficient_bytes(width: u32, height: u32) -> usize {
        let across = (width as usize).div_ceil(8).next_multiple_of(4);
        let down = (height as usize).div_ceil(8);
        let down = down.next_multiple_of(3).max(down.next_multiple_of(4));
        across.saturating_mul(down).saturating_mul(4 * 128)
    }

    fn takes_scan(&self, scan: &[u8]) -> bool {
        let Some((&[l0, l1, count], rest)) = scan.split_first_chunk::<3>() else {
            return false;
        };
        let count = usize::from(count);
        if usize::from(u16::from_be_bytes([l0, l1])) != 6 + 2 * count || !(1..=4).contains(&count) {
            return false;
        }
        let Some((components, rest)) = rest.split_at_checked(2 * count) else {
            return false;
        };
        let Some(&[start, end, approximation]) = rest.first_chunk::<3>() else {
            return false;
        };
        let named = || components.as_chunks::<2>().0.iter().map(|&[id, _]| id);
        let own = |id: u8| {
            self.components
                .iter()
                .take(self.count)
                .any(|&component| component == id)
        };
        named()
            .enumerate()
            .all(|(index, id)| own(id) && named().take(index).all(|earlier| earlier != id))
            && start <= 63
            && end <= 63
            && approximation >> 4 <= 13
            && approximation & 0x0F <= 13
    }
}

/// The rules were read from `zune-jpeg` 0.5.15, the decoder the `image` crate builds for a JPEG:
/// read them again when that version moves.
fn jpeg_segment_parses(marker: u8, body: &[u8], frame: &mut Option<JpegFrame>) -> bool {
    match marker {
        0xC0..=0xC2 => {
            if frame.is_some() {
                return false;
            }
            *frame = JpegFrame::read(body, marker == 0xC2);
            frame.is_some()
        }
        0xC4 => huffman_definitions_parse(body),
        0xDB => quantization_tables_parse(body),
        0xDD => body.len() == 2,
        0xD9 | 0xCC | 0xDC => false,
        0xE1 => !body.starts_with(b"http://ns.adobe.com/xmp/extension/\0"),
        0xEE => body.first_chunk::<5>().is_some_and(|tag| {
            tag != b"Adobe" || body.get(11).is_some_and(|&transform| transform <= 2)
        }),
        _ => true,
    }
}

fn huffman_definitions_parse(mut body: &[u8]) -> bool {
    while body.len() > 16 {
        let Some((&info, rest)) = body.split_first() else {
            return false;
        };
        let Some((counts, rest)) = rest.split_first_chunk::<16>() else {
            return false;
        };
        let total: usize = counts.iter().map(|&count| usize::from(count)).sum();
        let Some((symbols, rest)) = rest.split_at_checked(total) else {
            return false;
        };
        if info & 0x0F > 3 || info >> 4 > 1 || total > 256 {
            return false;
        }
        let mut code = 0_u32;
        for (length, &count) in (1_u32..).zip(counts) {
            code += u32::from(count);
            if code >= 1 << length {
                return false;
            }
            code <<= 1;
        }
        if info >> 4 == 0 && symbols.iter().any(|&symbol| symbol > 15) {
            return false;
        }
        body = rest;
    }
    body.is_empty()
}

fn quantization_tables_parse(mut body: &[u8]) -> bool {
    while let Some((&info, rest)) = body.split_first() {
        let values = match info >> 4 {
            0 => 64,
            1 => 128,
            _ => return false,
        };
        let Some(rest) = rest.get(values..) else {
            return false;
        };
        if info & 0x0F > 3 {
            return false;
        }
        body = rest;
    }
    true
}

const MAX_PNG_TEXT_BYTES: usize = 1024 * 1024;

enum PngText<'a> {
    Plain(&'a [u8]),
    Zlib(&'a [u8]),
}

impl<'a> PngText<'a> {
    fn decode(self) -> Option<std::borrow::Cow<'a, [u8]>> {
        use std::io::Read as _;
        match self {
            Self::Plain(bytes) => Some(std::borrow::Cow::Borrowed(bytes)),
            Self::Zlib(compressed) => {
                let mut out = Vec::new();
                flate2::read::ZlibDecoder::new(compressed)
                    .take(MAX_PNG_TEXT_BYTES as u64 + 1)
                    .read_to_end(&mut out)
                    .ok()?;
                (out.len() <= MAX_PNG_TEXT_BYTES).then_some(std::borrow::Cow::Owned(out))
            }
        }
    }
}

fn tiff_orientation(tiff: &[u8]) -> Option<image::metadata::Orientation> {
    use image::metadata::Orientation;
    if let Some(orientation) = Orientation::from_exif_chunk(tiff) {
        return Some(orientation);
    }
    let endian = match tiff.get(..4)? {
        b"II*\0" => TiffEndian::Little,
        b"MM\0*" => TiffEndian::Big,
        _ => return None,
    };
    let offset = usize::try_from(endian.read_u32(tiff, 4)?).ok()?;
    let (count, entries) = tiff.get(offset..)?.split_first_chunk::<2>()?;
    entries
        .as_chunks::<12>()
        .0
        .iter()
        .take(usize::from(endian.u16(*count)))
        .any(|entry| endian.read_u16(entry, 0) == Some(0x0112))
        .then_some(Orientation::NoTransforms)
}

fn exif_orientation(bytes: &[u8]) -> Option<image::metadata::Orientation> {
    tiff_orientation(bytes.strip_prefix(b"Exif\0\0").unwrap_or(bytes))
}

fn png_chunk_crc_ok(kind: [u8; 4], data: &[u8], stored: &[u8]) -> bool {
    let mut crc = flate2::Crc::new();
    crc.update(&kind);
    crc.update(data);
    stored == crc.sum().to_be_bytes()
}

fn raw_profile_exif(text: &[u8]) -> Option<Vec<u8>> {
    let hex = text.splitn(4, |&b| b == b'\n').nth(3)?;
    let mut out = Vec::with_capacity((hex.len() / 2).min(MAX_PNG_TEXT_BYTES));
    let mut high = None;
    for &byte in hex {
        if byte.is_ascii_whitespace() {
            continue;
        }
        let nibble = char::from(byte).to_digit(16)? as u8;
        if let Some(hi) = high.take() {
            if out.len() >= MAX_PNG_TEXT_BYTES {
                return None;
            }
            out.push((hi << 4) | nibble);
        } else {
            high = Some(nibble);
        }
    }
    (high.is_none() && !out.is_empty()).then_some(out)
}

fn xmp_orientation(bytes: &[u8]) -> Option<image::metadata::Orientation> {
    const TAG: &[u8] = b"tiff:Orientation";
    let mut offset = 0;
    while let Some(pos) = bytes
        .get(offset..)?
        .windows(TAG.len())
        .position(|w| w == TAG)
    {
        let start = offset + pos;
        offset = start + TAG.len();
        let prev = start.checked_sub(1).and_then(|i| bytes.get(i).copied());
        let rest = bytes.get(offset..)?;
        let digit = if prev.is_some_and(|b| b.is_ascii_whitespace()) {
            match rest {
                [b'=', q @ (b'"' | b'\''), d, c, ..] if c == q && d.is_ascii_digit() => Some(*d),
                _ => None,
            }
        } else if prev == Some(b'<') {
            rest.strip_prefix(b">").and_then(|s| {
                let end = s.iter().position(|&b| b == b'<')?;
                match s.get(..end)?.trim_ascii() {
                    [d] if d.is_ascii_digit() => Some(*d),
                    _ => None,
                }
            })
        } else {
            None
        };
        if let Some(d) = digit {
            return image::metadata::Orientation::from_exif(d - b'0');
        }
    }
    None
}

fn png_text_chunk<'a>(kind: [u8; 4], data: &'a [u8]) -> Option<(&'a [u8], PngText<'a>)> {
    let nul = data.iter().position(|&b| b == 0)?;
    let (keyword, rest) = (data.get(..nul)?, data.get(nul + 1..)?);
    let payload = match &kind {
        b"tEXt" => PngText::Plain(rest),
        b"zTXt" => PngText::Zlib(rest.strip_prefix(&[0])?),
        b"iTXt" => {
            let (&[flag, method], rest) = rest.split_first_chunk::<2>()?;
            let text = rest.splitn(3, |&b| b == 0).nth(2)?;
            match (flag, method) {
                (0, _) => PngText::Plain(text),
                (1, 0) => PngText::Zlib(text),
                _ => return None,
            }
        }
        _ => return None,
    };
    Some((keyword, payload))
}

fn png_orientation(bytes: &[u8]) -> image::metadata::Orientation {
    use image::metadata::Orientation;
    if png_colour_type(bytes).is_none() {
        return Orientation::NoTransforms;
    }
    let (mut exif, mut raw_exif, mut xmp) = (None, None, None);
    let mut at = PNG_SIGNATURE.len();
    while let Some((kind, end)) = png_chunk_at(bytes, at) {
        let data = &bytes[at + 8..end - 4];
        let crc = &bytes[end - 4..end];
        at = end;
        match &kind {
            b"IEND" => break,
            b"eXIf" if png_chunk_crc_ok(kind, data, crc) => exif = Some(data),
            b"tEXt" | b"zTXt" | b"iTXt" if png_chunk_crc_ok(kind, data, crc) => {
                match png_text_chunk(kind, data) {
                    Some((b"Raw profile type exif", p)) => raw_exif = Some(p),
                    Some((b"XML:com.adobe.xmp", p)) => xmp = Some(p),
                    _ => {}
                }
            }
            _ => {}
        }
    }
    let orientation = match exif {
        Some(data) => exif_orientation(data),
        None => raw_exif
            .and_then(PngText::decode)
            .as_deref()
            .and_then(raw_profile_exif)
            .as_deref()
            .and_then(exif_orientation),
    };
    orientation
        .or_else(|| xmp?.decode().as_deref().and_then(xmp_orientation))
        .unwrap_or(Orientation::NoTransforms)
}

fn webp_orientation(bytes: &[u8]) -> image::metadata::Orientation {
    use image::metadata::Orientation;
    if !crate::webp_native::is_webp(bytes) {
        return Orientation::NoTransforms;
    }
    let size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let len = (size as usize).saturating_sub(4).min(bytes.len() - 12);
    let mut chunks = &bytes[12..12 + len];
    let (mut exif, mut xmp) = (None, None);
    while let Some((kind, rest)) = chunks.split_first_chunk::<4>() {
        let Some((length, rest)) = rest.split_first_chunk::<4>() else {
            break;
        };
        let len = u32::from_le_bytes(*length) as usize;
        let Some((data, rest)) = rest.split_at_checked(len) else {
            break;
        };
        match kind {
            b"EXIF" if exif.is_none() => exif = Some(data),
            b"XMP " if xmp.is_none() => xmp = Some(data),
            _ => {}
        }
        chunks = rest.get(len & 1..).unwrap_or_default();
    }
    exif.and_then(exif_orientation)
        .or_else(|| xmp.and_then(xmp_orientation))
        .unwrap_or(Orientation::NoTransforms)
}

fn orientation_swaps_axes(orientation: image::metadata::Orientation) -> bool {
    use image::metadata::Orientation::{Rotate270, Rotate270FlipH, Rotate90, Rotate90FlipH};
    matches!(
        orientation,
        Rotate90 | Rotate270 | Rotate90FlipH | Rotate270FlipH
    )
}

fn apply_max_long_side_pixel(
    image: image::DynamicImage,
    max_long_side_pixel: Option<u32>,
) -> image::DynamicImage {
    match max_long_side_pixel.and_then(|cap| capped_dimensions(image.width(), image.height(), cap))
    {
        Some((width, height)) => {
            let resized = match &image {
                image::DynamicImage::ImageRgb8(rgb) => {
                    image::DynamicImage::ImageRgb8(resize_catmull_rom_rgb(rgb, width, height))
                }
                other => other.resize_exact(width, height, image::imageops::FilterType::CatmullRom),
            };
            buffer_pool::recycle_image(image);
            resized
        }
        None => image,
    }
}

fn capped_dimensions(width: u32, height: u32, cap: u32) -> Option<(u32, u32)> {
    let longest = width.max(height);
    if longest <= cap || longest == 0 {
        return None;
    }
    let scale = f64::from(cap) / f64::from(longest);
    Some((
        ((f64::from(width) * scale).round() as u32).max(1),
        ((f64::from(height) * scale).round() as u32).max(1),
    ))
}

fn video_resize_bytes(decoded: &DecodedVideoFrames, cap: u32) -> usize {
    let packed = matches!(decoded, DecodedVideoFrames::Rgb { .. });
    let mut copies = 0usize;
    let mut scratch = 0usize;
    let mut shrinks = false;
    let mut size_frame = |width, height, bytes, depth| {
        let Some((w, h)) = capped_dimensions(width, height, cap) else {
            if packed {
                copies = copies.saturating_add(bytes);
                scratch = scratch.max(bytes);
            }
            return;
        };
        shrinks = true;
        let output = (w as usize)
            .saturating_mul(h as usize)
            .saturating_mul(depth);
        let working = if packed {
            bytes
                .saturating_add(
                    (width as usize)
                        .saturating_mul(h as usize)
                        .saturating_mul(16),
                )
                .saturating_add(output.saturating_mul(2))
        } else if depth == 3 {
            (width as usize).saturating_mul(12)
        } else {
            (width as usize)
                .saturating_mul(h as usize)
                .saturating_mul(16)
        };
        copies = copies.saturating_add(output);
        scratch = scratch.max(working);
    };
    match decoded {
        DecodedVideoFrames::Images { frames, .. } => {
            for frame in frames {
                size_frame(
                    frame.width(),
                    frame.height(),
                    frame.as_bytes().len(),
                    usize::from(frame.color().bytes_per_pixel()),
                );
            }
        }
        DecodedVideoFrames::Rgb { video, .. } => {
            for frame in &video.frames {
                size_frame(frame.width, frame.height, frame.len, 3);
            }
        }
    }
    if shrinks {
        if let DecodedVideoFrames::Rgb { video, .. } = decoded {
            if copies > video.data.len() {
                // On growth, the old capacity is below the required size.
                // The new capacity can be twice that size while the old one is still live.
                copies = copies.saturating_mul(3);
            }
        }
        copies.saturating_add(scratch)
    } else {
        0
    }
}

fn cap_decoded_frames(
    decoded: DecodedVideoFrames,
    max_long_side_pixel: Option<u32>,
) -> DecodedVideoFrames {
    let Some(cap) = max_long_side_pixel else {
        return decoded;
    };

    match decoded {
        DecodedVideoFrames::Images {
            frames,
            sample_fps,
            sampling,
        } => {
            let frames = frames
                .into_iter()
                .map(|frame| apply_max_long_side_pixel(frame, Some(cap)))
                .collect();
            DecodedVideoFrames::Images {
                frames,
                sample_fps,
                sampling,
            }
        }
        DecodedVideoFrames::Rgb {
            video,
            sample_fps,
            sampling,
        } => {
            if video
                .frames
                .iter()
                .all(|f| capped_dimensions(f.width, f.height, cap).is_none())
            {
                return DecodedVideoFrames::Rgb {
                    video,
                    sample_fps,
                    sampling,
                };
            }

            let capacity: usize = video
                .frames
                .iter()
                .map(|f| match capped_dimensions(f.width, f.height, cap) {
                    Some((w, h)) => (w as usize) * (h as usize) * 3,
                    None => f.len,
                })
                .fold(0usize, usize::saturating_add)
                .min(video.data.len());
            let mut data: Vec<u8> = Vec::with_capacity(capacity);
            let mut frames = Vec::with_capacity(video.frames.len());

            for frame in &video.frames {
                let Some(src) = frame
                    .offset
                    .checked_add(frame.len)
                    .and_then(|end| video.data.get(frame.offset..end))
                else {
                    return DecodedVideoFrames::Rgb {
                        video,
                        sample_fps,
                        sampling,
                    };
                };
                let (width, height, bytes) = match capped_dimensions(frame.width, frame.height, cap)
                {
                    None => (frame.width, frame.height, src.to_vec()),
                    Some((w, h)) => {
                        let Some(buf) =
                            image::RgbImage::from_raw(frame.width, frame.height, src.to_vec())
                        else {
                            return DecodedVideoFrames::Rgb {
                                video,
                                sample_fps,
                                sampling,
                            };
                        };
                        let resized = image::DynamicImage::ImageRgb8(buf).resize_exact(
                            w,
                            h,
                            image::imageops::FilterType::CatmullRom,
                        );
                        (w, h, resized.to_rgb8().into_raw())
                    }
                };

                frames.push(DecodedRgbFrame {
                    width,
                    height,
                    offset: data.len(),
                    len: bytes.len(),
                });
                data.extend_from_slice(&bytes);
            }

            DecodedVideoFrames::Rgb {
                video: DecodedRgbVideo::new(Bytes::from(data), frames),
                sample_fps,
                sampling,
            }
        }
    }
}
