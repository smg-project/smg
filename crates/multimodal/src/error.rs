use std::{net::IpAddr, time::Duration};

use thiserror::Error;

pub type MultiModalResult<T> = Result<T, MultiModalError>;

/// Errors that can occur while transforming media into encoder inputs.
#[derive(Debug, Error)]
pub enum TransformError {
    #[error("Invalid tensor shape: expected {expected}, got {actual:?}")]
    InvalidShape {
        expected: String,
        actual: Vec<usize>,
    },

    #[error("Empty batch: cannot stack zero tensors")]
    EmptyBatch,

    #[error("Inconsistent tensor shapes in batch")]
    InconsistentShapes,

    #[error("Shape error: {0}")]
    ShapeError(String),

    #[error("Shape error: {0}")]
    ReserveRefused(String),

    #[error("{0}")]
    CpuBudgetExhausted(String),

    /// The bytes the audio would decode to, or a resample of it would hold,
    /// are over the cap `knob` sets: a size refusal. `stage` names what was
    /// measured: `"decoded"`, which the decoder reports as
    /// [`MediaConnectorError::DecodedTooLarge`], or `"resampled"`, which
    /// stays a transform error of preprocessing with the same code.
    #[error("{stage} audio payload is {bytes} bytes, exceeding {knob}={limit}")]
    DecodedTooLarge {
        stage: &'static str,
        bytes: usize,
        limit: usize,
        knob: &'static str,
    },
}

impl TransformError {
    pub(crate) fn if_empty<T>(batch: &[T]) -> Result<(), Self> {
        if batch.is_empty() {
            return Err(Self::EmptyBatch);
        }
        Ok(())
    }
}

#[derive(Debug, Error)]
pub enum MediaConnectorError {
    #[error("{modality} has {pixels} pixels after resizing, exceeding max_total_pixels={limit}")]
    PixelBudgetExceeded {
        modality: &'static str,
        pixels: u64,
        limit: u64,
    },
    #[error("image max_long_side_pixel must be positive, got {value}")]
    InvalidImageLongSideCap { value: u32 },
    #[error("SGLang MiniMax max_long_side_pixel must be a multiple of 28 within 112..=3584, got {value}")]
    InvalidSglangLongSideCap { value: u32 },
    #[error("max_long_side_pixel must be a positive multiple of {factor}, got {value}")]
    InvalidMaxLongSidePixel { value: u32, factor: u32 },
    #[error("fps must be between {min} and {max}, got {value}")]
    InvalidSampleFps { value: f64, min: f64, max: f64 },
    #[error(
        "video max_long_side_pixel must be a multiple of {factor} within {min}..={max}, got {value}"
    )]
    InvalidVideoLongSideCap {
        value: u32,
        factor: u32,
        min: u32,
        max: u32,
    },
    #[error("unsupported media scheme: {0}")]
    UnsupportedScheme(String),
    #[error("invalid media URL: {0}")]
    InvalidUrl(String),
    #[error("media domain '{0}' is not in the allow list")]
    DisallowedDomain(String),
    #[error(
        "media host '{host}' resolves to {address}, a {class} address, which media is not \
         fetched from unless private media hosts are allowed"
    )]
    DisallowedAddress {
        host: String,
        address: IpAddr,
        class: &'static str,
    },
    #[error("media host '{host}' could not be resolved: {source}")]
    UnresolvableHost {
        host: String,
        #[source]
        source: std::io::Error,
    },
    #[error("the fetch of {url} was redirected to {target}, which is refused: {reason}")]
    DisallowedRedirect {
        url: String,
        target: String,
        reason: String,
    },
    #[error("the fetch of {url} was redirected more than {limit} times")]
    TooManyRedirects { url: String, limit: usize },
    #[error("local media path is not allowed: {0}")]
    DisallowedLocalPath(String),
    #[error("HTTP error while fetching media: {0}")]
    Http(#[from] reqwest::Error),
    #[error("I/O error while reading media: {0}")]
    Io(#[source] std::io::Error),
    #[error("base64 decode error: {0}")]
    Base64Decode(#[from] base64::DecodeError),
    #[error("data URL parse error: {0}")]
    DataUrl(String),
    #[error("{media} input payload exceeds the maximum size of {limit} bytes")]
    PayloadTooLarge { media: &'static str, limit: usize },
    #[error("{0}")]
    InputBudgetExhausted(String),
    #[error("decoded {media} payload would be {bytes} bytes, exceeding {knob}={limit}")]
    DecodedTooLarge {
        media: &'static str,
        bytes: usize,
        limit: usize,
        knob: &'static str,
    },
    #[error(
        "the request's images would be {bytes} bytes of pixel tensors on the wire, over the {limit}-byte message cap; send fewer or smaller images"
    )]
    PixelsOverWireCap { bytes: usize, limit: usize },
    #[error(
        "the clip's {picks} picks at this sampling rate need a frame list of {bytes} bytes, over the decoder's bound of {limit}; use another rate or a shorter clip"
    )]
    FrameListTooLong {
        picks: usize,
        bytes: usize,
        limit: usize,
    },
    #[error("media decode task failed: {0}")]
    Blocking(#[from] tokio::task::JoinError),
    /// This process's own I/O after the bytes arrived (scratch file, decoder pipe, decoded sample
    /// storage); never the request's or the media host's.
    #[error("I/O error while decoding media: {0}")]
    DecodeIo(#[source] std::io::Error),
    /// As the fallback of a decoder that did run, it leaves that decoder's verdict standing (see
    /// [`Self::fallback_failed`]).
    #[error("media decoder unavailable: {0}")]
    DecoderUnavailable(#[source] std::io::Error),
    #[error("image decode error: {0}")]
    Image(#[from] image::ImageError),
    #[error("audio decode error: {0}")]
    AudioDecode(String),
    #[error("video decode error: {0}")]
    VideoDecode(String),
    #[error("media fetch of {url} timed out after {budget:?}")]
    Timeout { url: String, budget: Duration },
}

#[derive(Debug, Error)]
pub enum MultiModalError {
    #[error(transparent)]
    Media(#[from] MediaConnectorError),
    #[error("unsupported content part: {0}")]
    UnsupportedContent(&'static str),
    #[error("tracker task join error: {0}")]
    Join(#[from] tokio::task::JoinError),
    #[error("tracker validation error: {0}")]
    Validation(String),
}

/// Whose fault a [`MediaConnectorError`] is (the client's, a passing one, or this process's), which
/// decides how the request is answered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaFault {
    /// A broken resolver, proxy or trust store here makes every fetch look like the request's
    /// fault; charging it to the worker would let any client's URL open the worker's breaker.
    Client,
    Transient,
    Internal,
}

/// A failure of this process's own ([`MediaFault::Internal`]) is answered as a server error and
/// names no media code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaErrorCode {
    InvalidRequest,
    FetchFailed,
    /// A bound on decode work (`SMG_VIDEO_MAX_DECODE_PIXELS`) is not a size cap: a clip over it is
    /// `invalid_multimodal_request`.
    TooLarge,
}

impl MediaErrorCode {
    /// The code as the envelope spells it.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidRequest => "invalid_multimodal_request",
            Self::FetchFailed => "media_fetch_failed",
            Self::TooLarge => "media_too_large",
        }
    }

    /// The code spelled `code`, if it is one.
    pub fn parse(code: &str) -> Option<Self> {
        [Self::InvalidRequest, Self::FetchFailed, Self::TooLarge]
            .into_iter()
            .find(|candidate| candidate.as_str() == code)
    }
}

impl MediaConnectorError {
    /// How the public API names this error; see [`MediaErrorCode`].
    pub fn code(&self) -> MediaErrorCode {
        match self {
            Self::PixelBudgetExceeded { .. }
            | Self::PayloadTooLarge { .. }
            | Self::DecodedTooLarge { .. }
            | Self::PixelsOverWireCap { .. }
            | Self::FrameListTooLong { .. }
            | Self::Image(image::ImageError::Limits(_)) => MediaErrorCode::TooLarge,
            Self::InvalidImageLongSideCap { .. }
            | Self::InvalidSglangLongSideCap { .. }
            | Self::InvalidMaxLongSidePixel { .. }
            | Self::InvalidSampleFps { .. }
            | Self::InvalidVideoLongSideCap { .. }
            | Self::UnsupportedScheme(_)
            | Self::InvalidUrl(_)
            | Self::DisallowedDomain(_)
            | Self::DisallowedAddress { .. }
            | Self::DisallowedLocalPath(_)
            | Self::Base64Decode(_)
            | Self::DataUrl(_)
            | Self::Image(_)
            | Self::AudioDecode(_)
            | Self::VideoDecode(_) => MediaErrorCode::InvalidRequest,
            Self::UnresolvableHost { .. }
            | Self::DisallowedRedirect { .. }
            | Self::TooManyRedirects { .. }
            | Self::Http(_)
            | Self::Io(_)
            | Self::Blocking(_)
            | Self::InputBudgetExhausted(_)
            | Self::DecodeIo(_)
            | Self::DecoderUnavailable(_)
            | Self::Timeout { .. } => MediaErrorCode::FetchFailed,
        }
    }

    /// An I/O error is judged by where it happened, never by its kind.
    pub fn fault(&self) -> MediaFault {
        match self {
            Self::Http(http) => http_fault(http),
            Self::Timeout { .. } => MediaFault::Transient,
            Self::Blocking(_)
            | Self::DecodeIo(_)
            | Self::DecoderUnavailable(_)
            | Self::InputBudgetExhausted(_) => MediaFault::Internal,
            Self::InvalidImageLongSideCap { .. }
            | Self::InvalidSglangLongSideCap { .. }
            | Self::InvalidMaxLongSidePixel { .. }
            | Self::InvalidSampleFps { .. }
            | Self::InvalidVideoLongSideCap { .. }
            | Self::UnsupportedScheme(_)
            | Self::InvalidUrl(_)
            | Self::DisallowedDomain(_)
            | Self::DisallowedAddress { .. }
            | Self::UnresolvableHost { .. }
            | Self::DisallowedRedirect { .. }
            | Self::TooManyRedirects { .. }
            | Self::DisallowedLocalPath(_)
            | Self::Io(_)
            | Self::Base64Decode(_)
            | Self::DataUrl(_)
            | Self::PixelBudgetExceeded { .. }
            | Self::PayloadTooLarge { .. }
            | Self::DecodedTooLarge { .. }
            | Self::PixelsOverWireCap { .. }
            | Self::FrameListTooLong { .. }
            | Self::Image(_)
            | Self::AudioDecode(_)
            | Self::VideoDecode(_) => MediaFault::Client,
        }
    }

    /// Builds [`Self::DecoderUnavailable`] for a decoder this process cannot run, with `message`
    /// saying why.
    pub fn decoder_unavailable(message: String) -> Self {
        Self::DecoderUnavailable(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            message,
        ))
    }

    /// The decoder that judged the clip last decides the fault: the fallback's, unless it could not
    /// start, then the first's; a size refusal stands as it is.
    pub fn fallback_failed(
        first: Self,
        fallback: Self,
        message: String,
        media: fn(String) -> Self,
    ) -> Self {
        let verdict = match fallback {
            Self::DecoderUnavailable(_) => first,
            fallback => fallback,
        };
        match verdict {
            Self::DecoderUnavailable(io) => {
                Self::DecoderUnavailable(std::io::Error::new(io.kind(), message))
            }
            Self::DecodeIo(io) => Self::DecodeIo(std::io::Error::new(io.kind(), message)),
            verdict @ (Self::DecodedTooLarge { .. } | Self::FrameListTooLong { .. }) => verdict,
            verdict if verdict.fault() == MediaFault::Internal => {
                Self::DecodeIo(std::io::Error::other(message))
            }
            _ => media(message),
        }
    }
}

fn http_fault(error: &reqwest::Error) -> MediaFault {
    if let Some(status) = error.status() {
        return if status.is_server_error() {
            MediaFault::Transient
        } else {
            MediaFault::Client
        };
    }
    if error.is_timeout() {
        MediaFault::Transient
    } else if error.is_connect() || error.is_redirect() || error.is_builder() {
        MediaFault::Client
    } else if error.is_body() || error.is_decode() {
        MediaFault::Transient
    } else {
        MediaFault::Client
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fault_of_the_request_is_the_clients() {
        for error in [
            MediaConnectorError::UnsupportedScheme("ftp".to_string()),
            MediaConnectorError::InvalidUrl("not a url".to_string()),
            MediaConnectorError::DisallowedDomain("media.example".to_string()),
            MediaConnectorError::DisallowedAddress {
                host: "media.example".to_string(),
                address: IpAddr::from([10, 0, 0, 5]),
                class: "private",
            },
            MediaConnectorError::UnresolvableHost {
                host: "media.invalid".to_string(),
                source: std::io::Error::from(std::io::ErrorKind::NotFound),
            },
            MediaConnectorError::DisallowedRedirect {
                url: "http://media.example/a.png".to_string(),
                target: "http://10.0.0.5/a.png".to_string(),
                reason: "private".to_string(),
            },
            MediaConnectorError::TooManyRedirects {
                url: "http://media.example/a.png".to_string(),
                limit: 10,
            },
            MediaConnectorError::DataUrl("missing comma in data url".to_string()),
            MediaConnectorError::PayloadTooLarge {
                media: "image",
                limit: 1,
            },
            MediaConnectorError::DecodedTooLarge {
                media: "video RGB",
                bytes: 2_208_384_000,
                limit: 1_073_741_824,
                knob: "SMG_VIDEO_MAX_DECODED_BYTES",
            },
            MediaConnectorError::FrameListTooLong {
                picks: 40_001,
                bytes: 552_613,
                limit: 130_048,
            },
            MediaConnectorError::Image(image::ImageError::Decoding(
                image::error::DecodingError::new(
                    image::error::ImageFormatHint::Unknown,
                    "not an image",
                ),
            )),
            MediaConnectorError::VideoDecode("not a video".to_string()),
            MediaConnectorError::Io(std::io::Error::from(std::io::ErrorKind::NotFound)),
        ] {
            assert_eq!(error.fault(), MediaFault::Client, "{error}");
        }
    }

    #[test]
    fn a_size_refusal_has_its_own_code() {
        for error in [
            MediaConnectorError::PayloadTooLarge {
                media: "video",
                limit: 1,
            },
            MediaConnectorError::DecodedTooLarge {
                media: "video RGB",
                bytes: 2_208_384_000,
                limit: 1_073_741_824,
                knob: "SMG_VIDEO_MAX_DECODED_BYTES",
            },
            MediaConnectorError::DecodedTooLarge {
                media: "audio",
                bytes: 12,
                limit: 8,
                knob: "SMG_AUDIO_MAX_DECODED_BYTES",
            },
            MediaConnectorError::FrameListTooLong {
                picks: 40_001,
                bytes: 552_613,
                limit: 130_048,
            },
            MediaConnectorError::Image(image::ImageError::Limits(
                image::error::LimitError::from_kind(
                    image::error::LimitErrorKind::InsufficientMemory,
                ),
            )),
        ] {
            assert_eq!(error.code(), MediaErrorCode::TooLarge, "{error}");
            assert_eq!(error.fault(), MediaFault::Client, "{error}");
        }
        for error in [
            MediaConnectorError::Timeout {
                url: "https://media.example/clip.mp4".to_string(),
                budget: Duration::from_secs(30),
            },
            MediaConnectorError::UnresolvableHost {
                host: "media.invalid".to_string(),
                source: std::io::Error::from(std::io::ErrorKind::NotFound),
            },
            MediaConnectorError::DecodeIo(std::io::Error::other("no space left on device")),
        ] {
            assert_eq!(error.code(), MediaErrorCode::FetchFailed, "{error}");
        }
        for code in [
            MediaErrorCode::InvalidRequest,
            MediaErrorCode::FetchFailed,
            MediaErrorCode::TooLarge,
        ] {
            assert_eq!(MediaErrorCode::parse(code.as_str()), Some(code));
        }
        assert_eq!(MediaErrorCode::FetchFailed.as_str(), "media_fetch_failed");
        assert_eq!(MediaErrorCode::TooLarge.as_str(), "media_too_large");
        assert_eq!(MediaErrorCode::parse("media_ref_too_large"), None);
    }

    #[test]
    fn media_refused_as_sent_has_the_media_stages_code() {
        for error in [
            MediaConnectorError::InvalidMaxLongSidePixel {
                value: 0,
                factor: 28,
            },
            MediaConnectorError::InvalidSampleFps {
                value: -1.0,
                min: 0.2,
                max: 5.0,
            },
            MediaConnectorError::InvalidImageLongSideCap { value: 0 },
            MediaConnectorError::InvalidVideoLongSideCap {
                value: 100,
                factor: 28,
                min: 150,
                max: 3584,
            },
            MediaConnectorError::InvalidUrl("not a url".to_string()),
            MediaConnectorError::DisallowedDomain("other.example".to_string()),
            MediaConnectorError::DisallowedAddress {
                host: "127.0.0.1".to_string(),
                address: IpAddr::from([127, 0, 0, 1]),
                class: "loopback",
            },
            MediaConnectorError::DisallowedLocalPath("/etc/hostname".to_string()),
            MediaConnectorError::Base64Decode(base64::DecodeError::InvalidByte(0, b'!')),
            MediaConnectorError::DataUrl("missing comma in data url".to_string()),
            MediaConnectorError::Image(image::ImageError::Decoding(
                image::error::DecodingError::new(
                    image::error::ImageFormatHint::Unknown,
                    "the image format could not be determined",
                ),
            )),
            MediaConnectorError::AudioDecode("not audio".to_string()),
            MediaConnectorError::VideoDecode("not a video".to_string()),
            // The decode-work bound and the decoder's time budget ride the
            // same catch-all variants: refused as sent, on purpose.
            MediaConnectorError::VideoDecode(
                "video decode work 1200000000 pixels exceeds SMG_VIDEO_MAX_DECODE_PIXELS 400000000; \
                 a shorter clip or a smaller frame budget fits it"
                    .to_string(),
            ),
            MediaConnectorError::AudioDecode("ffmpeg timed out after 30 seconds".to_string()),
        ] {
            assert_eq!(error.code(), MediaErrorCode::InvalidRequest, "{error}");
            assert_eq!(error.fault(), MediaFault::Client, "{error}");
        }
        for error in [
            MediaConnectorError::UnresolvableHost {
                host: "media.invalid".to_string(),
                source: std::io::Error::from(std::io::ErrorKind::NotFound),
            },
            MediaConnectorError::DisallowedRedirect {
                url: "http://media.example/a.png".to_string(),
                target: "http://10.0.0.5/a.png".to_string(),
                reason: "private".to_string(),
            },
            MediaConnectorError::TooManyRedirects {
                url: "http://media.example/a.png".to_string(),
                limit: 10,
            },
            MediaConnectorError::Io(std::io::Error::from(std::io::ErrorKind::PermissionDenied)),
            MediaConnectorError::Timeout {
                url: "https://media.example/clip.mp4".to_string(),
                budget: Duration::from_secs(30),
            },
        ] {
            assert_eq!(error.code(), MediaErrorCode::FetchFailed, "{error}");
        }
        assert_eq!(
            MediaErrorCode::InvalidRequest.as_str(),
            "invalid_multimodal_request"
        );
    }

    #[tokio::test]
    #[expect(
        clippy::disallowed_methods,
        reason = "a test task, aborted at once for its join error"
    )]
    async fn a_decode_task_that_dies_is_ours() {
        let task = tokio::spawn(std::future::pending::<()>());
        task.abort();
        let join = task.await.expect_err("aborted");
        assert_eq!(
            MediaConnectorError::Blocking(join).fault(),
            MediaFault::Internal
        );
    }

    #[test]
    fn io_is_classified_by_where_it_failed_not_by_its_kind() {
        for kind in [
            std::io::ErrorKind::NotFound,
            std::io::ErrorKind::PermissionDenied,
            std::io::ErrorKind::BrokenPipe,
            std::io::ErrorKind::Other,
        ] {
            assert_eq!(
                MediaConnectorError::DecodeIo(std::io::Error::from(kind)).fault(),
                MediaFault::Internal,
                "{kind:?}"
            );
            assert_eq!(
                MediaConnectorError::DecoderUnavailable(std::io::Error::from(kind)).fault(),
                MediaFault::Internal,
                "{kind:?}"
            );
            assert_eq!(
                MediaConnectorError::Io(std::io::Error::from(kind)).fault(),
                MediaFault::Client,
                "{kind:?}"
            );
        }
    }

    #[test]
    fn a_fallback_that_could_not_start_leaves_the_first_decoders_verdict() {
        use std::io::{Error, ErrorKind};
        let message = || "first: bad frame; fallback: ffmpeg executable not found".to_string();
        let unavailable =
            || MediaConnectorError::decoder_unavailable("ffmpeg executable not found".to_string());
        let bad_clip = || MediaConnectorError::VideoDecode("bad frame".to_string());
        let scratch = || MediaConnectorError::DecodeIo(Error::other("no space left on device"));
        let compose = |first, fallback, media| {
            MediaConnectorError::fallback_failed(first, fallback, message(), media)
        };

        for media in [
            MediaConnectorError::VideoDecode as fn(String) -> MediaConnectorError,
            MediaConnectorError::AudioDecode,
        ] {
            let theirs = compose(scratch(), bad_clip(), media);
            assert_eq!(theirs.fault(), MediaFault::Client, "{theirs}");
            assert!(theirs.to_string().contains(&message()), "{theirs}");
            let ours = compose(bad_clip(), scratch(), media);
            assert!(
                matches!(&ours, MediaConnectorError::DecodeIo(io) if io.kind() == ErrorKind::Other),
                "{ours}"
            );
            assert_eq!(ours.fault(), MediaFault::Internal);
            let judged_by_first = compose(bad_clip(), unavailable(), media);
            assert_eq!(
                judged_by_first.fault(),
                MediaFault::Client,
                "{judged_by_first}"
            );
            assert!(
                judged_by_first.to_string().contains(&message()),
                "{judged_by_first}"
            );
            let first_was_ours = compose(scratch(), unavailable(), media);
            assert!(
                matches!(first_was_ours, MediaConnectorError::DecodeIo(_)),
                "{first_was_ours}"
            );
            assert_eq!(first_was_ours.fault(), MediaFault::Internal);
            let neither = compose(unavailable(), unavailable(), media);
            assert!(
                matches!(&neither, MediaConnectorError::DecoderUnavailable(io) if io.kind() == ErrorKind::Unsupported),
                "{neither}"
            );
            assert_eq!(neither.fault(), MediaFault::Internal);
            let outer = compose(bad_clip(), neither, media);
            assert_eq!(outer.fault(), MediaFault::Client, "{outer}");
            let too_large = || MediaConnectorError::DecodedTooLarge {
                media: "video RGB",
                bytes: 2_208_384_000,
                limit: 1_073_741_824,
                knob: "SMG_VIDEO_MAX_DECODED_BYTES",
            };
            let refused = compose(bad_clip(), too_large(), media);
            assert!(
                matches!(refused, MediaConnectorError::DecodedTooLarge { .. }),
                "{refused}"
            );
            assert_eq!(refused.code(), MediaErrorCode::TooLarge);
            let list_too_long = || MediaConnectorError::FrameListTooLong {
                picks: 40_001,
                bytes: 552_613,
                limit: 130_048,
            };
            let refused = compose(bad_clip(), list_too_long(), media);
            assert!(
                matches!(refused, MediaConnectorError::FrameListTooLong { .. }),
                "{refused}"
            );
            assert_eq!(refused.code(), MediaErrorCode::TooLarge);
            assert_eq!(refused.fault(), MediaFault::Client);
        }
    }
}
