use std::{
    collections::{hash_map::Entry, HashMap},
    future::Future,
    hash::Hash,
    num::NonZeroU32,
    panic::AssertUnwindSafe,
    sync::Arc,
};

use futures::FutureExt;
use tokio::task::JoinHandle;

use super::{
    error::{MediaConnectorError, MultiModalError, MultiModalResult},
    media::{
        FetchSource, FrameSampling, ImageFetchConfig, MediaConnector, MediaSource, VideoFetchConfig,
    },
    types::{
        ImageDetail, MediaContentPart, Modality, MultiModalData, MultiModalUUIDs, TrackedMedia,
    },
};
use crate::{
    error::{MediaErrorCode, MediaFault},
    minimax_resize,
    types::TransparencyPolicy,
};

/// Dropping it aborts the fetch; a decode a blocking thread already took still runs to its end.
struct PendingTask(JoinHandle<MultiModalResult<TrackedMedia>>);

impl Drop for PendingTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

enum Slot {
    Fetch(PendingTask),
    SameAs(usize),
}

#[derive(Debug)]
pub struct TrackerOutput {
    pub data: MultiModalData,
    pub uuids: MultiModalUUIDs,
}

/// Hashing the payload itself would cost a pass over every data URL of the request; comparing it
/// costs a pass only over actual duplicates.
#[derive(Debug, PartialEq, Eq, Hash)]
struct FetchKey {
    modality: Modality,
    settings: FetchSettings,
    kind: u8,
    len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum FetchSettings {
    Image {
        config: ImageFetchConfig,
        model_cap: Option<NonZeroU32>,
        minimax_cap: Option<u32>,
        sglang: bool,
    },
    Video {
        min_frames: usize,
        max_frames: usize,
        /// The sampling rate's bits: two rates are the same setting exactly when they are the
        /// same number (the rate is finite and positive by the time it is a setting).
        sample_fps_bits: u64,
        max_long_side_pixel: Option<u32>,
        sampling: FrameSampling,
        loader_fps_bits: Option<u64>,
        sglang: bool,
    },
    Audio,
}

impl FetchSettings {
    fn video(cfg: &VideoFetchConfig, sglang: bool) -> Self {
        // Exhaustive: a field added to the video config must find its place
        // in the key, or this stops compiling.
        let VideoFetchConfig {
            min_frames,
            max_frames,
            sample_fps,
            max_long_side_pixel,
            sampling,
            loader_fps,
        } = *cfg;
        Self::Video {
            min_frames,
            max_frames,
            sample_fps_bits: sample_fps.to_bits(),
            max_long_side_pixel,
            sampling,
            loader_fps_bits: loader_fps.map(f64::to_bits),
            sglang,
        }
    }
}

/// How many distinct payloads of one `FetchKey` a new part is compared with byte for byte; past
/// that, the bucket matches by digest, so each payload costs one pass, not one per candidate.
const COMPARE_CANDIDATES: usize = 4;

#[derive(Default)]
struct Bucket {
    compared: Vec<Compared>,
    /// Kept as digest only, so the table does not hold later payloads past their fetch.
    hashed: FirstSlots<[u8; 32]>,
}

struct Compared {
    source: Arc<FetchSource>,
    slot: usize,
}

struct FirstSlots<K> {
    slots: HashMap<K, usize>,
}

impl<K> Default for FirstSlots<K> {
    fn default() -> Self {
        Self {
            slots: HashMap::new(),
        }
    }
}

impl<K: Eq + Hash> FirstSlots<K> {
    /// The slot an earlier call kept for `key`; otherwise `next` is kept for
    /// it and the answer is `None`.
    fn first_or_keep(&mut self, key: K, next: usize) -> Option<usize> {
        match self.slots.entry(key) {
            Entry::Occupied(first) => Some(*first.get()),
            Entry::Vacant(free) => {
                free.insert(next);
                None
            }
        }
    }
}

/// Where a fetched item's bytes come from, for a [`FetchReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchSourceKind {
    Url,
    DataUrl,
    InlineBytes,
    File,
}

impl FetchSourceKind {
    fn of(source: &FetchSource) -> Self {
        match source {
            FetchSource::Url(_) => Self::Url,
            FetchSource::DataUrl(_) | FetchSource::Base64 { .. } => Self::DataUrl,
            FetchSource::InlineBytes(_) => Self::InlineBytes,
            FetchSource::File(_) => Self::File,
        }
    }

    /// The kind a URL part is fetched as: `DataUrl` for any `data:` scheme, else `Url`.
    #[must_use]
    pub fn of_url(url: &str) -> Self {
        if is_data_url(url, "data:") {
            Self::DataUrl
        } else {
            Self::Url
        }
    }

    /// The label value: `url`, `data_url`, `inline` or `file`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Url => "url",
            Self::DataUrl => "data_url",
            Self::InlineBytes => "inline",
            Self::File => "file",
        }
    }
}

/// How a fetch ended, for a [`FetchReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FetchOutcome {
    Ok,
    TooLarge,
    ClientFault,
    HostFault,
}

impl FetchOutcome {
    fn of(result: &MultiModalResult<TrackedMedia>) -> Self {
        match result {
            Ok(_) => Self::Ok,
            Err(MultiModalError::Media(error)) => {
                if error.code() == MediaErrorCode::TooLarge {
                    Self::TooLarge
                } else if error.fault() == MediaFault::Client {
                    Self::ClientFault
                } else {
                    Self::HostFault
                }
            }
            Err(_) => Self::ClientFault,
        }
    }

    /// The label value: `ok`, `too_large`, `client_fault` or `host_fault`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::TooLarge => "too_large",
            Self::ClientFault => "client_fault",
            Self::HostFault => "host_fault",
        }
    }
}

/// One fetch as the tracker reports it when the fetch ends; `bytes` is zero when the fetch failed.
#[derive(Clone, Copy, Debug)]
pub struct FetchReport {
    pub modality: Modality,
    pub source: FetchSourceKind,
    pub outcome: FetchOutcome,
    pub duration: std::time::Duration,
    pub bytes: usize,
}

/// Called once per fetch as it ends, on the fetch's own task.
pub type FetchObserver = fn(label: &str, report: &FetchReport);

fn fetched_bytes(media: &TrackedMedia) -> usize {
    match media {
        TrackedMedia::Image(frame) => frame.raw_bytes.len(),
        TrackedMedia::Video(clip) => clip.raw_bytes.len(),
        TrackedMedia::Audio(clip) => clip.raw_bytes.len(),
        TrackedMedia::Embeddings => 0,
    }
}

pub struct AsyncMultiModalTracker {
    media_connector: Arc<MediaConnector>,
    fetch_observer: Option<(Arc<str>, FetchObserver)>,
    pending: HashMap<Modality, Vec<Slot>>,
    uuids: MultiModalUUIDs,
    first_slot: HashMap<FetchKey, Bucket>,
    default_video_sample_fps: Option<f64>,
    video_frame_sampling: FrameSampling,
    image_transparency: TransparencyPolicy,
    minimax_image_resize: bool,
    minimax_sglang_resize: bool,
    low_detail_image_long_side: Option<NonZeroU32>,
    drain_on_error: bool,
}

impl AsyncMultiModalTracker {
    pub fn new(media_connector: Arc<MediaConnector>) -> Self {
        Self {
            media_connector,
            fetch_observer: None,
            pending: HashMap::new(),
            uuids: HashMap::new(),
            first_slot: HashMap::new(),
            default_video_sample_fps: None,
            video_frame_sampling: FrameSampling::default(),
            image_transparency: TransparencyPolicy::KeepAlpha,
            minimax_image_resize: false,
            minimax_sglang_resize: false,
            low_detail_image_long_side: None,
            drain_on_error: false,
        }
    }

    /// Keep worker admission until sibling fetches finish, including blocking decode.
    /// Disabled by default to preserve the router's fail-fast error response.
    pub fn with_drain_on_error(mut self, enabled: bool) -> Self {
        self.drain_on_error = enabled;
        self
    }

    /// The policy becomes part of each frame's hash.
    pub fn with_image_transparency(mut self, policy: TransparencyPolicy) -> Self {
        self.image_transparency = policy;
        self
    }

    /// Plan MiniMax-M3 image geometry from source headers and resize once at lazy decode, and carry
    /// the aligned size of a clip's frames in its identity.
    pub fn with_minimax_image_resize(mut self, enabled: bool) -> Self {
        self.minimax_image_resize = enabled;
        self
    }

    /// Select SGLang's MiniMax image geometry and Pillow resize kernel.
    pub fn with_minimax_sglang_resize(mut self, enabled: bool) -> Self {
        self.minimax_sglang_resize = enabled;
        self
    }

    /// Cap the long side of `detail="low"` images before decoding and preprocessing.
    pub fn with_low_detail_image_long_side(mut self, cap: Option<NonZeroU32>) -> Self {
        self.low_detail_image_long_side = cap;
        self
    }

    /// Report every fetch to `observer` under `label` (see [`FetchReport`]).
    #[must_use]
    pub fn with_fetch_observer(mut self, label: Arc<str>, observer: FetchObserver) -> Self {
        self.fetch_observer = Some((label, observer));
        self
    }

    /// Under [`FrameSampling::UpTo`] it is also the engine loader's rate, held to no range: a
    /// finite rate above zero outside a part's `fps` range is the loader's alone.
    pub fn with_default_video_sample_fps(mut self, fps: Option<f64>) -> Self {
        self.default_video_sample_fps = fps;
        self
    }

    /// Place sampled video frames the way the model's reference does.
    pub fn with_video_frame_sampling(mut self, sampling: FrameSampling) -> Self {
        self.video_frame_sampling = sampling;
        self
    }

    /// Enqueue one normalized content part for concurrent fetching, validating any per-part video
    /// parameters and applying model-specific detail/cap sizing.
    pub fn push_part(&mut self, part: MediaContentPart) -> MultiModalResult<()> {
        match part {
            MediaContentPart::Text { .. } => {}
            MediaContentPart::ImageUrl {
                url,
                detail,
                uuid,
                max_long_side_pixel,
            } => {
                let source = media_url_source(url, "data:image/");
                self.enqueue_image(
                    source,
                    detail.unwrap_or_default(),
                    uuid,
                    max_long_side_pixel,
                );
            }
            MediaContentPart::ImageBase64 {
                media_type,
                data,
                detail,
                uuid,
                max_long_side_pixel,
            } => {
                self.enqueue_image(
                    MediaSource::Base64 { media_type, data },
                    detail.unwrap_or_default(),
                    uuid,
                    max_long_side_pixel,
                );
            }
            MediaContentPart::ImageData {
                data,
                mime_type: _,
                uuid,
                detail,
            } => {
                self.enqueue_image(
                    MediaSource::InlineBytes(data),
                    detail.unwrap_or_default(),
                    uuid,
                    None,
                );
            }
            MediaContentPart::ImageEmbeds { .. } => {
                return Err(MultiModalError::UnsupportedContent("image_embeds"));
            }
            MediaContentPart::AudioUrl { url, uuid } => {
                let source = media_url_source(url, "data:audio/");
                self.enqueue_audio(source, uuid);
            }
            MediaContentPart::AudioBase64 {
                media_type,
                data,
                uuid,
            } => {
                self.enqueue_audio(MediaSource::Base64 { media_type, data }, uuid);
            }
            MediaContentPart::AudioData {
                data,
                mime_type: _,
                uuid,
            } => {
                self.enqueue_audio(MediaSource::InlineBytes(data), uuid);
            }
            MediaContentPart::VideoUrl {
                url,
                detail,
                uuid,
                fps,
                max_long_side_pixel,
            } => {
                let source = media_url_source(url, "data:video/");
                self.enqueue_video(
                    source,
                    detail.unwrap_or_default(),
                    uuid,
                    fps,
                    max_long_side_pixel,
                )?;
            }
            MediaContentPart::VideoData {
                data,
                mime_type: _,
                uuid,
            } => {
                self.enqueue_video(
                    MediaSource::InlineBytes(data),
                    ImageDetail::Auto,
                    uuid,
                    None,
                    None,
                )?;
            }
        }
        Ok(())
    }

    /// Collect fetched media, optionally draining siblings before returning an error.
    pub async fn finalize(mut self) -> MultiModalResult<TrackerOutput> {
        let mut data = MultiModalData::new();
        let mut first_error = None;
        for (modality, slots) in self.pending.drain() {
            let mut items: Vec<TrackedMedia> = Vec::with_capacity(slots.len());
            for slot in slots {
                let media = match slot {
                    Slot::Fetch(mut task) => (&mut task.0)
                        .await
                        .map_err(MultiModalError::from)
                        .and_then(|media| media),
                    Slot::SameAs(first) => items.get(first).cloned().ok_or_else(|| {
                        MultiModalError::Validation(format!(
                            "{modality} slot refers to a slot that was never fetched"
                        ))
                    }),
                };
                match media {
                    Ok(media) => items.push(media),
                    Err(error) => {
                        if !self.drain_on_error {
                            return Err(error);
                        }
                        first_error.get_or_insert(error);
                    }
                }
            }
            data.insert(modality, items);
        }

        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(TrackerOutput {
            data,
            uuids: self.uuids,
        })
    }

    /// The slot that already fetches this media with these settings, if an
    /// earlier part named it; otherwise the next slot is claimed for it.
    fn same_media_as(
        &mut self,
        modality: Modality,
        settings: FetchSettings,
        source: &Arc<FetchSource>,
    ) -> Option<usize> {
        let next = self.pending.entry(modality).or_default().len();
        let key = FetchKey {
            modality,
            settings,
            kind: source.kind(),
            len: source.len(),
        };
        let bucket = self.first_slot.entry(key).or_default();
        // A part that differs from all compared candidates cannot match them later, so they need no
        // digest.
        if let Some(first) = bucket
            .compared
            .iter()
            .find(|candidate| *candidate.source == **source)
        {
            return Some(first.slot);
        }
        if bucket.compared.len() < COMPARE_CANDIDATES {
            bucket.compared.push(Compared {
                source: Arc::clone(source),
                slot: next,
            });
            return None;
        }
        bucket.hashed.first_or_keep(source.digest(), next)
    }

    fn enqueue_image(
        &mut self,
        source: MediaSource,
        detail: ImageDetail,
        uuid: Option<String>,
        max_long_side_pixel: Option<u32>,
    ) {
        let sglang = self.minimax_sglang_resize;
        let minimax_cap = (self.minimax_image_resize || sglang).then_some(
            max_long_side_pixel.unwrap_or_else(|| minimax_resize::image_detail_long_side(detail)),
        );
        let model_cap = (minimax_cap.is_none() && detail == ImageDetail::Low)
            .then_some(self.low_detail_image_long_side)
            .flatten();
        let config = ImageFetchConfig {
            detail,
            max_long_side_pixel: if minimax_cap.is_some() {
                None
            } else {
                max_long_side_pixel
            },
            transparency: self.image_transparency,
        };
        self.enqueue(
            Modality::Image,
            uuid,
            FetchSettings::Image {
                config,
                model_cap,
                minimax_cap,
                sglang,
            },
            source,
            move |connector, source| async move {
                let frame = connector
                    .fetch_image_from(&source, config, model_cap)
                    .await?;
                let frame = if let Some(cap) = minimax_cap {
                    if sglang {
                        minimax_resize::image_for_runtime(frame, cap, true)?
                    } else {
                        minimax_resize::image(frame, cap)?
                    }
                } else {
                    frame
                };
                Ok(TrackedMedia::Image(frame))
            },
        );
    }

    /// MiniMax `detail` tiers: `low` = 504, `auto`/`default` = 672, `high` = 1288.
    fn enqueue_video(
        &mut self,
        source: MediaSource,
        detail: ImageDetail,
        uuid: Option<String>,
        fps: Option<f64>,
        max_long_side_pixel: Option<u32>,
    ) -> MultiModalResult<()> {
        let sglang = self.minimax_sglang_resize;
        let aligned = self.minimax_image_resize;
        let effective_cap = max_long_side_pixel.or_else(|| {
            (aligned || sglang)
                .then(|| minimax_resize::video_detail_long_side_override(detail))
                .flatten()
        });
        let mut cfg = video_fetch_config(
            fps,
            effective_cap,
            self.default_video_sample_fps,
            self.video_frame_sampling,
        )?;
        let key = FetchSettings::video(&cfg, sglang);
        if sglang {
            // Native MiniMax applies Pillow once, after source-resolution decode.
            cfg.max_long_side_pixel = None;
        }
        self.enqueue(
            Modality::Video,
            uuid,
            key,
            source,
            move |connector, source| async move {
                let mut clip = connector.fetch_video_from(&source, cfg).await?;
                if sglang {
                    let clip = Arc::make_mut(&mut clip);
                    clip.max_long_side_pixel = effective_cap;
                    // Domain-separates Pillow pixels and includes the deferred cap.
                    let mut hash = blake3::Hasher::new();
                    hash.update(b"minimax-sglang-video-pillow-day0");
                    hash.update(clip.hash.as_bytes());
                    hash.update(&effective_cap.unwrap_or(0).to_le_bytes());
                    clip.hash = hash.finalize().to_hex().to_string();
                } else if aligned {
                    // Pixel-budget admission runs in the processor, where config overrides
                    // (`max_pixels` / `min_pixels`) are known.
                    minimax_resize::clip(Arc::make_mut(&mut clip), effective_cap);
                }
                Ok(TrackedMedia::Video(clip))
            },
        );
        Ok(())
    }

    fn enqueue_audio(&mut self, source: MediaSource, uuid: Option<String>) {
        self.enqueue(
            Modality::Audio,
            uuid,
            FetchSettings::Audio,
            source,
            |connector, source| async move {
                let clip = connector.fetch_audio_from(&source).await?;
                Ok(TrackedMedia::Audio(clip))
            },
        );
    }

    fn enqueue<F, Fut>(
        &mut self,
        modality: Modality,
        uuid: Option<String>,
        settings: FetchSettings,
        source: MediaSource,
        fetch: F,
    ) where
        F: FnOnce(Arc<MediaConnector>, Arc<FetchSource>) -> Fut,
        Fut: Future<Output = MultiModalResult<TrackedMedia>> + Send + 'static,
    {
        self.uuids.entry(modality).or_default().push(uuid);

        let source = Arc::new(FetchSource::from(source));
        let slot = match self.same_media_as(modality, settings, &source) {
            Some(first) => Slot::SameAs(first),
            None => {
                let connector = Arc::clone(&self.media_connector);
                #[expect(
                    clippy::disallowed_methods,
                    reason = "the handle is kept in self.pending as a PendingTask, awaited in finalize() and aborted on drop: no fetch outlives its tracker"
                )]
                let handle = match &self.fetch_observer {
                    None => tokio::spawn(fetch(connector, source)),
                    Some((label, observer)) => {
                        let (label, observer) = (Arc::clone(label), *observer);
                        let kind = FetchSourceKind::of(&source);
                        let fetching = fetch(connector, source);
                        tokio::spawn(async move {
                            let started = std::time::Instant::now();
                            // A fetch that panics is reported too (the host's fault), then its
                            // panic goes on to the join in `finalize`; the future is not touched
                            // again, hence the assertion.
                            let result = AssertUnwindSafe(fetching).catch_unwind().await;
                            let (outcome, bytes) = match &result {
                                Ok(fetched) => (
                                    FetchOutcome::of(fetched),
                                    fetched.as_ref().map_or(0, fetched_bytes),
                                ),
                                Err(_) => (FetchOutcome::HostFault, 0),
                            };
                            observer(
                                &label,
                                &FetchReport {
                                    modality,
                                    source: kind,
                                    outcome,
                                    duration: started.elapsed(),
                                    bytes,
                                },
                            );
                            result.unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                        })
                    }
                };
                Slot::Fetch(PendingTask(handle))
            }
        };
        self.pending.entry(modality).or_default().push(slot);
    }
}

// Only canonical opaque data URLs of the part's own media type skip URL parsing, to avoid scanning
// the whole payload; connector validation still receives the original input.
fn media_url_source(url: Arc<String>, canonical_data_prefix: &str) -> MediaSource {
    if is_data_url(&url, canonical_data_prefix) {
        MediaSource::DataUrl(url)
    } else {
        MediaSource::Url(url)
    }
}

fn is_data_url(url: &str, canonical_data_prefix: &str) -> bool {
    url.starts_with(canonical_data_prefix)
        || url::Url::parse(url).is_ok_and(|parsed| parsed.scheme() == "data")
}

fn video_fetch_config(
    fps: Option<f64>,
    max_long_side_pixel: Option<u32>,
    default_sample_fps: Option<f64>,
    sampling: FrameSampling,
) -> MultiModalResult<VideoFetchConfig> {
    let mut cfg = VideoFetchConfig {
        sampling,
        ..VideoFetchConfig::default()
    };
    let loader_fps = match sampling {
        FrameSampling::UpTo { .. } => {
            default_sample_fps.filter(|rate| rate.is_finite() && *rate > 0.0)
        }
        _ => None,
    };
    match (fps, default_sample_fps) {
        (Some(fps), _) => cfg.sample_fps = validate_sample_fps(fps)?,
        (None, Some(default)) if loader_fps.is_none() || sample_fps_in_range(default) => {
            cfg.sample_fps = validate_sample_fps(default)?;
        }
        (None, _) => {}
    }
    cfg.loader_fps = loader_fps;
    if let Some(cap) = max_long_side_pixel {
        validate_video_long_side_cap(cap)?;
        cfg.max_long_side_pixel = Some(cap);
    }
    Ok(cfg)
}

/// Lowest sampling rate MiniMax-M3 accepts for a video clip.
pub(crate) const MIN_SAMPLE_FPS: f64 = 0.2;
/// Highest sampling rate MiniMax-M3 accepts for a video clip.
pub(crate) const MAX_SAMPLE_FPS: f64 = 5.0;
/// Smallest per-frame long-side cap MiniMax-M3 accepts.
pub(crate) const MIN_VIDEO_LONG_SIDE: u32 = 150;
/// Largest per-frame long-side cap MiniMax-M3 accepts.
pub(crate) const MAX_VIDEO_LONG_SIDE: u32 = 3584;
/// Vision patch factor the per-frame cap must align to.
pub(crate) const VIDEO_LONG_SIDE_FACTOR: u32 = 28;

/// Whether `value` is a rate a video clip can be sampled at: a finite number
/// inside the accepted range, bounds included.
pub fn sample_fps_in_range(value: f64) -> bool {
    value.is_finite() && (MIN_SAMPLE_FPS..=MAX_SAMPLE_FPS).contains(&value)
}

fn validate_sample_fps(value: f64) -> MultiModalResult<f64> {
    if !sample_fps_in_range(value) {
        return Err(MediaConnectorError::InvalidSampleFps {
            value,
            min: MIN_SAMPLE_FPS,
            max: MAX_SAMPLE_FPS,
        }
        .into());
    }
    Ok(value)
}

fn validate_video_long_side_cap(value: u32) -> MultiModalResult<()> {
    if !(MIN_VIDEO_LONG_SIDE..=MAX_VIDEO_LONG_SIDE).contains(&value)
        || !value.is_multiple_of(VIDEO_LONG_SIDE_FACTOR)
    {
        return Err(MediaConnectorError::InvalidVideoLongSideCap {
            value,
            factor: VIDEO_LONG_SIDE_FACTOR,
            min: MIN_VIDEO_LONG_SIDE,
            max: MAX_VIDEO_LONG_SIDE,
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod video_param_tests {
    use super::*;
    use crate::media::sampled_frame_indices;

    #[test]
    fn a_request_fps_wins_then_the_model_default_then_the_connector_default() {
        let requested =
            video_fetch_config(Some(0.5), None, Some(1.0), FrameSampling::Even).unwrap();
        assert_eq!(requested.sample_fps, 0.5);

        let model_default =
            video_fetch_config(None, Some(1008), Some(1.0), FrameSampling::Interval).unwrap();
        assert_eq!(model_default.sample_fps, 1.0);
        assert_eq!(model_default.max_long_side_pixel, Some(1008));
        assert_eq!(model_default.sampling, FrameSampling::Interval);

        let connector_default = video_fetch_config(None, None, None, FrameSampling::Even).unwrap();
        assert_eq!(
            connector_default.sample_fps,
            VideoFetchConfig::default().sample_fps
        );

        assert!(video_fetch_config(Some(100.0), None, Some(1.0), FrameSampling::Even).is_err());
        for bad_default in [100.0, 5.1, 0.19, 0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                video_fetch_config(None, None, Some(bad_default), FrameSampling::Even).is_err(),
                "{bad_default}"
            );
        }
    }

    #[test]
    fn the_callers_default_rate_is_the_loaders_under_the_budget_sampler() {
        let budget = FrameSampling::UpTo { max_frames: 32 };
        let stated = video_fetch_config(None, None, Some(1.0), budget).unwrap();
        assert_eq!(stated.loader_fps, Some(1.0));

        let beside_a_part_rate = video_fetch_config(Some(0.5), None, Some(1.0), budget).unwrap();
        assert_eq!(beside_a_part_rate.sample_fps, 0.5);
        assert_eq!(beside_a_part_rate.loader_fps, Some(1.0));

        let part_rate_alone = video_fetch_config(Some(0.5), None, None, budget).unwrap();
        assert_eq!(part_rate_alone.loader_fps, None);

        let connector_default = VideoFetchConfig::default().sample_fps;
        for wide in [100.0, 5.1, 0.19] {
            let beside = video_fetch_config(Some(0.5), None, Some(wide), budget).unwrap();
            assert_eq!((beside.sample_fps, beside.loader_fps), (0.5, Some(wide)));
            let alone = video_fetch_config(None, None, Some(wide), budget).unwrap();
            assert_eq!(
                (alone.sample_fps, alone.loader_fps),
                (connector_default, Some(wide))
            );
        }
        for no_rate in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(
                video_fetch_config(None, None, Some(no_rate), budget).is_err(),
                "{no_rate}"
            );
        }

        let other_placement =
            video_fetch_config(None, None, Some(1.0), FrameSampling::Even).unwrap();
        assert_eq!(other_placement.loader_fps, None);
    }

    /// A requested or default rate reaches the picks as the double it is: 0.3 fps over 20 frames at
    /// 3 fps picks the reference's `[0, 11]`, not the `[0, 10]` of binary32.
    #[test]
    fn the_rate_reaches_the_picks_as_the_double_it_is() {
        let sampling = FrameSampling::UpToThenRate {
            max_frames: 32,
            rate_max_frames: 2048,
        };
        let requested = video_fetch_config(Some(0.3), None, Some(2.0), sampling).unwrap();
        assert_eq!(sampled_frame_indices(20, 3.0, requested), [0, 11]);
        let model_default = video_fetch_config(None, None, Some(0.3), sampling).unwrap();
        assert_eq!(sampled_frame_indices(20, 3.0, model_default), [0, 11]);
    }

    #[test]
    fn accepts_the_documented_fps_range() {
        for fps in [0.2, 0.5, 1.0, 2.0, 5.0] {
            assert!(validate_sample_fps(fps).is_ok(), "{fps}");
        }
    }

    #[test]
    fn rejects_fps_outside_the_range() {
        // 100 is the value the contract suite sends as clearly out of range.
        for fps in [100.0, 5.1, 0.19, 0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(validate_sample_fps(fps).is_err(), "{fps}");
        }
    }

    #[test]
    fn accepts_the_documented_long_side_tiers() {
        // 504 / 1008 / 2016 are the suite's low/default/high tiers.
        for cap in [168, 504, 1008, 2016, 3584] {
            assert!(validate_video_long_side_cap(cap).is_ok(), "{cap}");
        }
    }

    #[test]
    fn rejects_long_side_out_of_range_or_off_grid() {
        for cap in [0, 140, 3612, 1009] {
            assert!(validate_video_long_side_cap(cap).is_err(), "{cap}");
        }
    }
}

#[cfg(test)]
mod repeat_tests {

    use std::{cell::Cell, hash::Hasher};

    use super::*;
    use crate::{
        hasher::{hash_image, hash_image_with_transparency, hash_video_with_sampling},
        media::MediaConnectorConfig,
        test_support::{http_client_builder, video_tools_available},
    };

    const TINY_PNG_URL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNgYAAAAAMAASsJTYQAAAAASUVORK5CYII=";

    #[test]
    fn fast_data_scheme_classification_matches_url_parser() {
        for (prefix, mime) in [
            ("data:image/", "image/png"),
            ("data:audio/", "audio/wav"),
            ("data:video/", "video/mp4"),
        ] {
            let mut cases = vec![
                TINY_PNG_URL.to_owned(),
                format!("data:{mime};base64,abc"),
                "data:".to_owned(),
                format!("DATA:{mime};base64,abc"),
                " data:text/plain,hello".to_owned(),
                "https://example.com/image".to_owned(),
                "not-a-url".to_owned(),
                "data://[invalid];base64,abc".to_owned(),
                "data:\n//[invalid];base64,abc".to_owned(),
                "data://user:password@[invalid]/image;base64,abc".to_owned(),
                "data:;base64,abc".to_owned(),
            ];
            for byte in 0..=127u8 {
                cases.push(format!("data:{};base64,abc", char::from(byte)));
                cases.push(format!("data:text/plain,abc{}def", char::from(byte)));
                cases.push(format!("data:{mime};base64,abc{}def", char::from(byte)));
            }
            for input in cases {
                let expected = url::Url::parse(&input).is_ok_and(|url| url.scheme() == "data");
                match media_url_source(Arc::new(input.clone()), prefix) {
                    MediaSource::DataUrl(actual) => {
                        assert!(expected, "{input:?}");
                        assert_eq!(*actual, input);
                    }
                    MediaSource::Url(actual) => {
                        assert!(!expected, "{input:?}");
                        assert_eq!(*actual, input);
                    }
                    _ => panic!("unexpected media source"),
                }
            }
        }
    }

    fn image_settings() -> FetchSettings {
        FetchSettings::Image {
            config: ImageFetchConfig::default(),
            model_cap: None,
            minimax_cap: None,
            sglang: false,
        }
    }

    fn tracker() -> AsyncMultiModalTracker {
        let connector = MediaConnector::new(http_client_builder(), MediaConnectorConfig::default())
            .expect("default connector");
        AsyncMultiModalTracker::new(Arc::new(connector))
    }

    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "the test waits for both fetch tasks via finalize and a completion channel"
    )]
    async fn failed_fetch_obeys_drain_policy() {
        use tokio::sync::oneshot;
        for drain in [false, true] {
            for panic in [false, true] {
                let mut tracker = tracker().with_drain_on_error(drain);
                let (release, wait) = oneshot::channel();
                let (finished, done) = oneshot::channel();
                tracker.pending.insert(
                    Modality::Video,
                    vec![
                        Slot::Fetch(PendingTask(tokio::spawn(async move {
                            assert!(!panic, "fetch panic");
                            Err(MultiModalError::Validation("first fetch failed".into()))
                        }))),
                        Slot::Fetch(PendingTask(tokio::spawn(async move {
                            wait.await.unwrap();
                            finished.send(()).unwrap();
                            Err(MultiModalError::Validation("sibling finished".into()))
                        }))),
                    ],
                );
                let finalize = tracker.finalize();
                tokio::pin!(finalize);
                let error = if drain {
                    assert!(tokio::time::timeout(
                        std::time::Duration::from_millis(20),
                        &mut finalize
                    )
                    .await
                    .is_err());
                    release.send(()).unwrap();
                    let error = finalize.await.unwrap_err();
                    done.await.unwrap();
                    error
                } else {
                    let error =
                        tokio::time::timeout(std::time::Duration::from_secs(1), &mut finalize)
                            .await
                            .unwrap()
                            .unwrap_err();
                    assert!(
                        tokio::time::timeout(std::time::Duration::from_secs(1), done)
                            .await
                            .expect("the sibling ran on after the answer")
                            .is_err(),
                        "the sibling finished after the answer"
                    );
                    drop(release);
                    error
                };
                let error = error.to_string();
                assert!(
                    error.contains(if panic {
                        "fetch panic"
                    } else {
                        "first fetch failed"
                    }),
                    "{error}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_dropped_tracker_stops_its_pending_fetches() {
        use std::sync::atomic::{AtomicBool, Ordering};
        struct Dropped(Arc<AtomicBool>);
        impl Drop for Dropped {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(AtomicBool::new(false));
        let guard = Dropped(Arc::clone(&dropped));
        let mut tracker = tracker();
        tracker.enqueue(
            Modality::Image,
            None,
            image_settings(),
            MediaSource::Url(Arc::new("https://example.test/a.png".to_string())),
            move |_, _| async move {
                let _guard = guard;
                std::future::pending::<MultiModalResult<TrackedMedia>>().await
            },
        );
        drop(tracker);
        for _ in 0..100 {
            if dropped.load(Ordering::SeqCst) {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(
            dropped.load(Ordering::SeqCst),
            "the pending fetch ran on after its tracker was dropped"
        );
    }

    #[test]
    fn of_url_reads_the_scheme_as_the_fetch_does() {
        assert_eq!(
            FetchSourceKind::of_url("data:image/png;base64,AAAA"),
            FetchSourceKind::DataUrl
        );
        assert_eq!(
            FetchSourceKind::of_url("DATA:image/png;base64,AAAA"),
            FetchSourceKind::DataUrl
        );
        assert_eq!(
            FetchSourceKind::of_url("https://example.test/a.png"),
            FetchSourceKind::Url
        );
        assert_eq!(FetchSourceKind::of_url("not a url"), FetchSourceKind::Url);
    }

    #[tokio::test]
    async fn the_fetch_observer_sees_each_fetch_once() {
        static REPORTS: std::sync::Mutex<Vec<(String, FetchReport)>> =
            std::sync::Mutex::new(Vec::new());
        fn observe(label: &str, report: &FetchReport) {
            REPORTS
                .lock()
                .expect("reports")
                .push((label.to_string(), *report));
        }
        let mut tracker = tracker().with_fetch_observer(Arc::from("m"), observe);
        tracker.push_part(image_part(None)).expect("a part");
        tracker
            .push_part(image_part(None))
            .expect("the same part again: no fetch of its own");
        tracker
            .push_part(MediaContentPart::ImageUrl {
                url: "data:image/png;base64,AAAA".to_string().into(),
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            })
            .expect("a part whose bytes do not decode");
        tracker
            .finalize()
            .await
            .expect_err("the undecodable part fails the request");
        let reports = REPORTS.lock().expect("reports").clone();
        assert_eq!(reports.len(), 2, "{reports:?}");
        assert!(reports.iter().all(|(label, _)| label == "m"));
        let fetched = reports
            .iter()
            .find(|(_, report)| report.outcome == FetchOutcome::Ok)
            .expect("the decoded fetch");
        assert_eq!(fetched.1.modality, Modality::Image);
        assert_eq!(fetched.1.source, FetchSourceKind::DataUrl);
        assert!(fetched.1.bytes > 0, "{:?}", fetched.1);
        let failed = reports
            .iter()
            .find(|(_, report)| report.outcome == FetchOutcome::ClientFault)
            .expect("the failed fetch");
        assert_eq!(failed.1.bytes, 0, "{:?}", failed.1);
    }

    #[tokio::test]
    async fn minimax_video_cap_is_deferred_only_for_sglang() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        if !video_tools_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=320x240:rate=8",
                "-t",
                "1",
                "-filter_threads",
                "1",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let bytes = std::fs::read(path).unwrap();
        let mut identities = std::collections::HashSet::new();
        for (sglang, aligned) in [(false, false), (true, false), (false, true)] {
            for cap in [None, Some(168), Some(224)] {
                let mut tracker = tracker()
                    .with_minimax_sglang_resize(sglang)
                    .with_minimax_image_resize(aligned);
                tracker
                    .push_part(MediaContentPart::VideoUrl {
                        url: format!("data:video/mp4;base64,{}", STANDARD.encode(&bytes)).into(),
                        detail: None,
                        uuid: None,
                        fps: Some(1.0),
                        max_long_side_pixel: cap,
                    })
                    .unwrap();
                let output = tracker.finalize().await.unwrap();
                let TrackedMedia::Video(clip) = &output.data[&Modality::Video][0] else {
                    panic!("video expected");
                };
                assert_eq!(clip.max_long_side_pixel(), cap);
                assert!(
                    identities.insert(clip.hash.clone()),
                    "runtime and cap identify different pixels"
                );
                if !sglang && !aligned {
                    assert_eq!(
                        clip.hash,
                        hash_video_with_sampling(&bytes, 1.0, cap, FrameSampling::default())
                    );
                }
                let frame = &clip.rgb_video().unwrap().frames[0];
                let expected = if sglang {
                    (320, 240)
                } else {
                    cap.map_or((320, 240), |cap| (cap, cap * 3 / 4))
                };
                assert_eq!((frame.width, frame.height), expected);
            }
        }
    }

    #[tokio::test]
    async fn minimax_video_detail_tiers_and_cap_precedence() {
        use base64::{engine::general_purpose::STANDARD, Engine};
        if !video_tools_available() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("source.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=1600x900:rate=2",
                "-t",
                "1",
                "-filter_threads",
                "1",
                "-threads",
                "1",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&path)
            .status()
            .unwrap();
        assert!(status.success());
        let bytes = std::fs::read(path).unwrap();
        let url: Arc<String> = format!("data:video/mp4;base64,{}", STANDARD.encode(&bytes)).into();

        for (sglang, aligned) in [(true, false), (false, true)] {
            let mut hashes = Vec::new();
            for (detail, cap, expected_cap) in [
                (Some(ImageDetail::Low), None, Some(504)),
                (Some(ImageDetail::Auto), None, None),
                (Some(ImageDetail::High), None, Some(1288)),
                (Some(ImageDetail::Low), Some(1008), Some(1008)),
            ] {
                let mut tracker = tracker()
                    .with_minimax_sglang_resize(sglang)
                    .with_minimax_image_resize(aligned);
                tracker
                    .push_part(MediaContentPart::VideoUrl {
                        url: Arc::clone(&url),
                        detail,
                        uuid: None,
                        fps: Some(1.0),
                        max_long_side_pixel: cap,
                    })
                    .unwrap();
                let output = tracker.finalize().await.unwrap();
                let TrackedMedia::Video(clip) = &output.data[&Modality::Video][0] else {
                    panic!("video expected");
                };
                assert_eq!(
                    clip.max_long_side_pixel(),
                    expected_cap,
                    "sglang={sglang} detail={detail:?} cap={cap:?}"
                );
                hashes.push(clip.hash.clone());
            }
            let unique: std::collections::HashSet<_> = hashes.iter().collect();
            assert_eq!(
                unique.len(),
                hashes.len(),
                "sglang={sglang} distinct hashes"
            );
        }
    }

    fn image_part(max_long_side_pixel: Option<u32>) -> MediaContentPart {
        MediaContentPart::ImageUrl {
            url: TINY_PNG_URL.to_string().into(),
            detail: None,
            uuid: None,
            max_long_side_pixel,
        }
    }

    async fn images(tracker: AsyncMultiModalTracker) -> Vec<TrackedMedia> {
        tracker
            .finalize()
            .await
            .expect("every part resolves")
            .data
            .remove(&Modality::Image)
            .expect("the request carries images")
    }

    fn deepseek_v41_tracker() -> AsyncMultiModalTracker {
        use crate::registry::{test_helpers::TestTokenizer, ModelMetadata, ModelRegistry};

        let registry = ModelRegistry::new();
        let spec = registry
            .lookup(&ModelMetadata {
                model_id: "DeepSeek-V4.1-Flash-1214",
                tokenizer: &TestTokenizer::new(&[]),
                config: &serde_json::json!({"model_type": "deepseek_v41"}),
            })
            .expect("DeepSeek V4.1 spec");
        tracker().with_low_detail_image_long_side(spec.low_detail_image_long_side())
    }

    fn image_bytes(width: u32, height: u32, format: image::ImageFormat) -> Vec<u8> {
        let mut bytes = std::io::Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(width, height)
            .write_to(&mut bytes, format)
            .expect("encode");
        bytes.into_inner()
    }

    #[tokio::test]
    async fn deepseek_v41_low_detail_caps_pixels_and_keeps_original_unscaled() {
        let bytes = image_bytes(1024, 768, image::ImageFormat::Png);
        let original_detail = ImageDetail::parse("original").expect("parse original");
        assert_eq!(original_detail, ImageDetail::Auto);
        let mut deepseek = deepseek_v41_tracker();
        for detail in [
            ImageDetail::Low,
            ImageDetail::High,
            ImageDetail::Auto,
            original_detail,
        ] {
            deepseek.enqueue_image(MediaSource::InlineBytes(bytes.clone()), detail, None, None);
        }
        let items = images(deepseek).await;
        let [TrackedMedia::Image(low), TrackedMedia::Image(high), TrackedMedia::Image(auto), TrackedMedia::Image(original)] =
            items.as_slice()
        else {
            panic!("four image slots");
        };
        assert_ne!(low.hash, high.hash);
        assert_eq!(auto.hash, high.hash);
        assert!(Arc::ptr_eq(auto, original));
        assert_eq!(high.size(), crate::types::ImageSize::new(1024, 768));
        assert_eq!(low.size(), crate::types::ImageSize::new(512, 384));
        let decoded = low.image().expect("low pixels");
        assert_eq!((decoded.width(), decoded.height()), (512, 384));
        let wire_low = low.resized_wire_bytes().expect("low wire png");
        assert_ne!(wire_low.as_ptr(), low.raw_bytes.as_ptr());
        let decoded_wire = image::load_from_memory(&wire_low).expect("decode wire png");
        assert_eq!((decoded_wire.width(), decoded_wire.height()), (512, 384));
        let wire_high = high.resized_wire_bytes().expect("high wire bytes");
        assert_eq!(wire_high.as_ptr(), high.raw_bytes.as_ptr());

        let small = image_bytes(320, 240, image::ImageFormat::Png);
        let mut capped = deepseek_v41_tracker();
        capped.enqueue_image(
            MediaSource::InlineBytes(small),
            ImageDetail::Low,
            None,
            None,
        );
        capped.enqueue_image(
            MediaSource::InlineBytes(bytes.clone()),
            ImageDetail::Low,
            None,
            Some(252),
        );
        capped.enqueue_image(
            MediaSource::InlineBytes(bytes.clone()),
            ImageDetail::Low,
            None,
            Some(1008),
        );
        capped.enqueue_image(
            MediaSource::InlineBytes(image_bytes(32, 32, image::ImageFormat::Bmp)),
            original_detail,
            None,
            None,
        );
        let capped_items = images(capped).await;
        let [TrackedMedia::Image(kept), TrackedMedia::Image(stricter), TrackedMedia::Image(looser), TrackedMedia::Image(bmp)] =
            capped_items.as_slice()
        else {
            panic!("four image slots");
        };
        assert_eq!(kept.size(), crate::types::ImageSize::new(320, 240));
        assert_eq!(
            kept.resized_wire_bytes().expect("kept wire").as_ptr(),
            kept.raw_bytes.as_ptr()
        );
        assert_eq!(stricter.size(), crate::types::ImageSize::new(252, 189));
        assert_eq!(looser.size(), crate::types::ImageSize::new(512, 384));
        assert_eq!(bmp.size(), crate::types::ImageSize::new(32, 32));

        let mut bad_client_cap = deepseek_v41_tracker();
        bad_client_cap.enqueue_image(
            MediaSource::InlineBytes(bytes.clone()),
            ImageDetail::Low,
            None,
            Some(100),
        );
        assert!(matches!(
            bad_client_cap.finalize().await,
            Err(MultiModalError::Media(
                MediaConnectorError::InvalidMaxLongSidePixel {
                    value: 100,
                    factor: 28,
                }
            ))
        ));

        let mut plain = tracker();
        plain.enqueue_image(
            MediaSource::InlineBytes(bytes),
            ImageDetail::Low,
            None,
            None,
        );
        let items = images(plain).await;
        assert!(
            matches!(items.as_slice(), [TrackedMedia::Image(frame)] if frame.size() == high.size())
        );
    }

    #[tokio::test]
    async fn the_tracker_s_transparency_policy_reaches_the_frame_and_its_hash() {
        use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine as _};
        let png = BASE64_STANDARD
            .decode(TINY_PNG_URL.split_once(',').expect("data url").1)
            .expect("base64");
        for policy in [
            TransparencyPolicy::KeepAlpha,
            TransparencyPolicy::CompositeOverWhite,
            TransparencyPolicy::DropAlpha,
        ] {
            let mut tracker = tracker().with_image_transparency(policy);
            tracker.push_part(image_part(None)).expect("part");
            let items = images(tracker).await;
            let Some(TrackedMedia::Image(frame)) = items.first() else {
                panic!("the slot must hold an image");
            };
            assert_eq!(frame.transparency(), policy);
            assert_eq!(
                frame.hash,
                hash_image_with_transparency(&png, None, policy),
                "{policy:?}"
            );
        }
        let mut tracker = tracker();
        tracker.push_part(image_part(None)).expect("part");
        let items = images(tracker).await;
        let Some(TrackedMedia::Image(frame)) = items.first() else {
            panic!("the slot must hold an image");
        };
        assert_eq!(frame.transparency(), TransparencyPolicy::KeepAlpha);
        assert_eq!(frame.hash, hash_image(&png));
    }

    #[tokio::test]
    async fn an_image_named_twice_is_fetched_once() {
        let mut tracker = tracker();
        tracker.push_part(image_part(None)).expect("first part");
        tracker.push_part(image_part(None)).expect("second part");

        let items = images(tracker).await;
        assert_eq!(items.len(), 2);
        let mut iter = items.iter();
        let (Some(TrackedMedia::Image(first)), Some(TrackedMedia::Image(second))) =
            (iter.next(), iter.next())
        else {
            panic!("both slots must hold an image");
        };
        assert!(Arc::ptr_eq(first, second));
    }

    #[tokio::test]
    async fn an_image_asked_for_at_two_sizes_is_fetched_twice() {
        let mut tracker = tracker();
        tracker.push_part(image_part(None)).expect("first part");
        tracker
            .push_part(image_part(Some(504)))
            .expect("second part");

        let items = images(tracker).await;
        assert_eq!(items.len(), 2);
        let mut iter = items.iter();
        let (Some(TrackedMedia::Image(first)), Some(TrackedMedia::Image(second))) =
            (iter.next(), iter.next())
        else {
            panic!("both slots must hold an image");
        };
        assert!(!Arc::ptr_eq(first, second));
    }

    #[test]
    fn a_fetch_is_shared_only_with_the_same_media_and_settings() {
        let mut tracker = tracker();
        let clip = Arc::new(FetchSource::Url(Arc::new(
            "https://example.test/clip.mp4".to_string(),
        )));
        let other = Arc::new(FetchSource::Url(Arc::new(
            "https://example.test/clop.mp4".to_string(),
        )));
        let one = FetchSettings::video(&VideoFetchConfig::default(), false);
        let two = FetchSettings::video(
            &VideoFetchConfig {
                sample_fps: 1.0,
                ..VideoFetchConfig::default()
            },
            false,
        );

        assert_eq!(tracker.same_media_as(Modality::Video, one, &clip), None);
        assert_eq!(tracker.same_media_as(Modality::Video, one, &clip), Some(0));
        assert_eq!(tracker.same_media_as(Modality::Video, two, &clip), None);
        assert_eq!(tracker.same_media_as(Modality::Image, one, &clip), None);
        assert_eq!(tracker.same_media_as(Modality::Video, one, &other), None);
        assert_eq!(tracker.same_media_as(Modality::Video, one, &other), Some(0));
        assert_eq!(tracker.same_media_as(Modality::Video, one, &clip), Some(0));
    }

    #[test]
    fn fetch_settings_differ_exactly_where_the_settings_do() {
        let base = VideoFetchConfig::default();
        assert_eq!(
            FetchSettings::video(&base, false),
            FetchSettings::video(&VideoFetchConfig::default(), false)
        );
        assert_ne!(
            FetchSettings::video(&base, false),
            FetchSettings::video(&base, true)
        );
        assert_ne!(
            FetchSettings::video(&base, false),
            FetchSettings::video(
                &VideoFetchConfig {
                    sample_fps: base.sample_fps + 0.5,
                    ..base
                },
                false
            )
        );
        let image = ImageFetchConfig::default();
        assert_eq!(
            FetchSettings::Image {
                config: image,
                model_cap: None,
                minimax_cap: None,
                sglang: false
            },
            FetchSettings::Image {
                config: ImageFetchConfig::default(),
                model_cap: None,
                minimax_cap: None,
                sglang: false
            }
        );
        assert_ne!(
            FetchSettings::Image {
                config: image,
                model_cap: None,
                minimax_cap: None,
                sglang: false
            },
            FetchSettings::Image {
                config: ImageFetchConfig {
                    detail: ImageDetail::High,
                    ..image
                },
                model_cap: None,
                minimax_cap: None,
                sglang: false
            }
        );
    }

    fn same_length_variants(count: usize) -> Vec<String> {
        let mut base = TINY_PNG_URL.to_string();
        base.pop().expect("non-empty data url");
        (0..count)
            .map(|i| {
                format!(
                    "{base}{}",
                    char::from(b'A' + u8::try_from(i).expect("few variants"))
                )
            })
            .collect()
    }

    fn tiny_png_base64() -> (String, Arc<String>) {
        let (media_type, data) = TINY_PNG_URL
            .strip_prefix("data:")
            .and_then(|rest| rest.split_once(";base64,"))
            .expect("a base64 data url");
        (media_type.to_string(), Arc::new(data.to_string()))
    }

    #[test]
    fn a_base64_source_is_the_data_url_it_stands_for() {
        let as_data_url = FetchSource::DataUrl(Arc::new(TINY_PNG_URL.to_string()));
        let (media_type, data) = tiny_png_base64();
        let as_base64 = FetchSource::Base64 {
            media_type: media_type.clone(),
            data: Arc::clone(&data),
        };
        assert_eq!(as_base64, as_data_url);
        assert_eq!(as_data_url, as_base64);
        assert_eq!(as_base64.len(), as_data_url.len());
        assert_eq!(as_base64.kind(), as_data_url.kind());
        assert_eq!(as_base64.digest(), as_data_url.digest());
        let other_type = FetchSource::Base64 {
            media_type: "image/jpeg".to_string(),
            data,
        };
        assert_ne!(
            other_type, as_data_url,
            "the media type is part of the payload"
        );
        assert_ne!(other_type.digest(), as_data_url.digest());

        let mut tracker = tracker();
        let first = Arc::new(as_data_url);
        assert_eq!(
            tracker.same_media_as(Modality::Image, image_settings(), &first),
            None
        );
        tracker
            .pending
            .entry(Modality::Image)
            .or_default()
            .push(Slot::SameAs(usize::MAX));
        assert_eq!(
            tracker.same_media_as(Modality::Image, image_settings(), &Arc::new(as_base64)),
            Some(0),
            "the base64 form joins the data url's fetch"
        );
    }

    #[test]
    fn a_crowded_bucket_matches_by_digest_past_the_first_few_candidates() {
        let mut tracker = tracker();
        let sources: Vec<Arc<FetchSource>> = same_length_variants(10)
            .into_iter()
            .map(|url| Arc::new(FetchSource::DataUrl(Arc::new(url))))
            .collect();
        for source in &sources {
            assert_eq!(
                tracker.same_media_as(Modality::Image, image_settings(), source),
                None,
                "every distinct payload fetches"
            );
            // Stand-in for the fetch slot the caller pushes; slots are indices into this list.
            tracker
                .pending
                .entry(Modality::Image)
                .or_default()
                .push(Slot::SameAs(usize::MAX));
        }
        for (slot, source) in sources.iter().enumerate().rev() {
            assert_eq!(
                tracker.same_media_as(Modality::Image, image_settings(), source),
                Some(slot)
            );
        }
        let bucket = tracker
            .first_slot
            .values()
            .find(|bucket| !bucket.hashed.slots.is_empty())
            .expect("one bucket: same modality, settings, kind and length");
        assert_eq!(bucket.compared.len(), COMPARE_CANDIDATES);
        assert_eq!(
            bucket.hashed.slots.len(),
            sources.len() - COMPARE_CANDIDATES
        );
        for (i, source) in sources.iter().enumerate() {
            let expected = if i < COMPARE_CANDIDATES { 2 } else { 1 };
            assert_eq!(
                Arc::strong_count(source),
                expected,
                "candidate {i}: only the compared ones are held by the table"
            );
        }
        let lone = Arc::new(FetchSource::DataUrl(Arc::new(format!("{TINY_PNG_URL}="))));
        assert_eq!(
            tracker.same_media_as(Modality::Image, image_settings(), &lone),
            None
        );
        let lone_bucket = tracker
            .first_slot
            .values()
            .find(|bucket| bucket.compared.len() == 1)
            .expect("its own bucket");
        assert!(lone_bucket.hashed.slots.is_empty());
        assert_eq!(Arc::strong_count(&lone), 2);
    }

    #[derive(Clone, Copy)]
    struct CountedKey<'a> {
        id: usize,
        compares: &'a Cell<u64>,
    }

    impl PartialEq for CountedKey<'_> {
        fn eq(&self, other: &Self) -> bool {
            self.compares.set(self.compares.get() + 1);
            self.id == other.id
        }
    }

    impl Eq for CountedKey<'_> {}

    impl Hash for CountedKey<'_> {
        fn hash<H: Hasher>(&self, state: &mut H) {
            self.id.hash(state);
        }
    }

    #[test]
    fn a_key_keeps_the_slot_it_was_first_given() {
        let mut slots = FirstSlots::default();
        assert_eq!(slots.first_or_keep("a", 0), None);
        assert_eq!(slots.first_or_keep("b", 1), None);
        assert_eq!(
            slots.first_or_keep("a", 2),
            Some(0),
            "a repeat reads its first slot"
        );
        assert_eq!(slots.first_or_keep("b", 3), Some(1));
        assert_eq!(
            slots.first_or_keep("c", 2),
            None,
            "a slot offered to a repeat was not kept"
        );
        assert_eq!(slots.first_or_keep("c", 5), Some(2));
    }

    #[test]
    fn the_slots_of_many_keys_are_told_in_a_linear_count_of_compares() {
        const KEYS: usize = 8192;
        let compares = Cell::new(0_u64);
        let key = |id| CountedKey {
            id,
            compares: &compares,
        };
        let mut slots = FirstSlots::default();
        for id in 0..KEYS {
            assert_eq!(slots.first_or_keep(key(id), id), None);
        }
        for id in 0..KEYS {
            assert_eq!(slots.first_or_keep(key(id), usize::MAX), Some(id));
        }
        // A scan of the kept keys reads KEYS * KEYS compares over the two loops
        // (67,108,864); a hashed lookup reads about one a call.
        let calls = u64::try_from(2 * KEYS).expect("a small count");
        assert!(
            compares.get() <= 4 * calls,
            "{} compares for {calls} lookups",
            compares.get()
        );
    }

    #[tokio::test]
    async fn a_base64_part_joins_the_fetch_of_its_data_url_twin() {
        let mut tracker = tracker();
        tracker
            .push_part(image_part(None))
            .expect("the data url part");
        let (media_type, data) = tiny_png_base64();
        assert_eq!(
            FetchSourceKind::of(&FetchSource::Base64 {
                media_type: media_type.clone(),
                data: Arc::clone(&data),
            }),
            FetchSourceKind::DataUrl
        );
        tracker
            .push_part(MediaContentPart::ImageBase64 {
                media_type,
                data,
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            })
            .expect("the base64 part");
        let slots = tracker.pending.get(&Modality::Image).expect("image slots");
        assert_eq!(slots.len(), 2);
        assert!(matches!(slots[0], Slot::Fetch(_)), "the first part fetches");
        assert!(
            matches!(slots[1], Slot::SameAs(0)),
            "the base64 form of the same bytes joins the first fetch"
        );
    }

    #[tokio::test]
    async fn many_same_length_data_urls_are_fetched_once_each() {
        let mut tracker = tracker();
        let variants = same_length_variants(8);
        for _ in 0..2 {
            for url in &variants {
                tracker
                    .push_part(MediaContentPart::ImageUrl {
                        url: url.clone().into(),
                        detail: None,
                        uuid: None,
                        max_long_side_pixel: None,
                    })
                    .expect("part");
            }
        }
        let slots = tracker.pending.get(&Modality::Image).expect("image slots");
        let fetches = slots
            .iter()
            .filter(|slot| matches!(slot, Slot::Fetch(_)))
            .count();
        let repeats: Vec<usize> = slots
            .iter()
            .filter_map(|slot| match slot {
                Slot::SameAs(first) => Some(*first),
                Slot::Fetch(_) => None,
            })
            .collect();
        assert_eq!(fetches, variants.len());
        assert_eq!(repeats, (0..variants.len()).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn data_urls_differing_in_one_byte_are_fetched_separately() {
        let mut tracker = tracker();
        let mut other = TINY_PNG_URL.to_string();
        let last = other.pop().expect("non-empty data url");
        other.push(if last == 'A' { 'B' } else { 'A' });
        tracker.push_part(image_part(None)).expect("first part");
        tracker
            .push_part(MediaContentPart::ImageUrl {
                url: other.into(),
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            })
            .expect("second part");

        let slots = tracker
            .pending
            .get(&Modality::Image)
            .expect("image slots")
            .iter()
            .filter(|slot| matches!(slot, Slot::Fetch(_)))
            .count();
        assert_eq!(slots, 2);
    }

    #[tokio::test]
    async fn a_fetch_that_panics_is_reported_as_the_host_fault() {
        static REPORTS: std::sync::Mutex<Vec<FetchReport>> = std::sync::Mutex::new(Vec::new());
        fn observe(_: &str, report: &FetchReport) {
            REPORTS.lock().expect("reports").push(*report);
        }
        let mut tracker = tracker().with_fetch_observer(Arc::from("m"), observe);
        tracker.enqueue(
            Modality::Audio,
            None,
            FetchSettings::Audio,
            MediaSource::Url("https://example.test/a.wav".to_string().into()),
            |_, _| {
                std::future::poll_fn(|_| -> std::task::Poll<MultiModalResult<TrackedMedia>> {
                    panic!("a fetch that dies")
                })
            },
        );
        let error = tracker
            .finalize()
            .await
            .expect_err("the dead fetch fails the request");
        assert!(
            matches!(&error, MultiModalError::Join(join) if join.is_panic()),
            "{error:?}"
        );
        let reports = REPORTS.lock().expect("reports").clone();
        assert_eq!(reports.len(), 1, "{reports:?}");
        assert_eq!(reports[0].outcome, FetchOutcome::HostFault);
        assert_eq!(reports[0].bytes, 0);
        assert_eq!(reports[0].modality, Modality::Audio);
    }

    #[test]
    fn a_base64_source_with_a_comma_in_its_type_is_no_data_url_twin() {
        let (_, data) = tiny_png_base64();
        let comma = FetchSource::Base64 {
            media_type: "image/png,x".to_string(),
            data: Arc::clone(&data),
        };
        let same_text = FetchSource::DataUrl(Arc::new(format!("data:image/png,x;base64,{data}")));
        assert_ne!(comma, same_text);
        assert_ne!(same_text, comma);
    }

    #[test]
    fn a_comma_typed_base64_source_never_joins_its_text_twin() {
        let mut tracker = tracker();
        let data = "A".repeat(16);
        let text = |payload: &str| {
            Arc::new(FetchSource::DataUrl(Arc::new(format!(
                "data:image/png,x;base64,{payload}"
            ))))
        };
        for payload in ["B", "C", "D", "E"] {
            let filler = text(&payload.repeat(16));
            assert_eq!(
                tracker.same_media_as(Modality::Image, image_settings(), &filler),
                None
            );
        }
        let twin = text(&data);
        assert_eq!(
            tracker.same_media_as(Modality::Image, image_settings(), &twin),
            None
        );
        let comma = Arc::new(FetchSource::Base64 {
            media_type: "image/png,x".to_string(),
            data: Arc::new(data),
        });
        assert_ne!(comma.kind(), twin.kind());
        assert_eq!(
            tracker.same_media_as(Modality::Image, image_settings(), &comma),
            None,
            "the comma-typed source took the twin's slot"
        );
        assert_eq!(
            tracker.same_media_as(Modality::Image, image_settings(), &comma),
            Some(0)
        );
    }
}
