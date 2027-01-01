//! Audio decode helpers: an in-process decoder first, then an external FFmpeg binary for difficult
//! containers or codecs.

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
use core::arch::x86_64::{__m256, __m256i};
use std::{
    io::{Cursor, Write},
    mem::size_of,
    path::Path,
    process::{Output, Stdio},
    sync::OnceLock,
    time::{Duration, Instant},
};

use bytes::Bytes;
use symphonia::{
    core::{
        audio::{sample::Sample, Audio, AudioBuffer, GenericAudioBufferRef},
        codecs::audio::{well_known::CODEC_ID_VORBIS, AudioCodecParameters, AudioDecoderOptions},
        errors::Error as SymphoniaError,
        formats::{probe::Hint, FormatOptions, TrackType},
        io::MediaSourceStream,
        meta::MetadataOptions,
    },
    default::{get_codecs, get_probe},
};
use tokio::{process::Command, task, time};
use tracing::debug;

use crate::{
    audio::reserve_refused,
    error::{MediaConnectorError, TransformError},
    media::{
        external_decode_failed, ffmpeg_input_command, ffprobe_command, out_of_memory,
        read_decoder_text, read_pipe, VIDEO_COMMAND_TEXT_BYTES,
    },
};

const DEFAULT_AUDIO_PROCESS_TIMEOUT: Duration = Duration::from_secs(30);
const DEFAULT_AUDIO_MAX_DECODED_BYTES: usize = 256 * 1024 * 1024;

static AUDIO_PROCESS_TIMEOUT: OnceLock<Duration> = OnceLock::new();
static AUDIO_MAX_DECODED_BYTES: OnceLock<usize> = OnceLock::new();

/// One second of mono `f32` at this rate fills the default decoded-size cap; a header rate above
/// it is a corrupt field, refused before a decoder is built.
const MAX_AUDIO_SAMPLE_RATE_HZ: usize = DEFAULT_AUDIO_MAX_DECODED_BYTES / size_of::<f32>();

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: usize,
}

/// Decodes the clip to mono `f32` samples in process, falling back to ffmpeg on failure, unless
/// `SMG_AUDIO_DECODE_BACKEND` names one decoder.
pub async fn decode_audio_mono_f32(bytes: Bytes) -> Result<DecodedAudio, MediaConnectorError> {
    decode_audio_mono_f32_for_backend(bytes, audio_decode_backend_override()).await
}

async fn decode_audio_mono_f32_for_backend(
    bytes: Bytes,
    backend: Option<&str>,
) -> Result<DecodedAudio, MediaConnectorError> {
    match backend {
        Some("symphonia") => {
            decode_audio_in_process_blocking(bytes, decode_audio_mono_f32_symphonia).await
        }
        Some("ffmpeg") => decode_audio_with_ffmpeg(bytes).await,
        Some(backend) => Err(MediaConnectorError::decoder_unavailable(format!(
            "unsupported SMG_AUDIO_DECODE_BACKEND={backend}; expected auto, symphonia, or ffmpeg"
        ))),
        None => {
            match decode_audio_in_process_blocking(bytes.clone(), decode_audio_mono_f32_in_process)
                .await
            {
                Ok(decoded) => Ok(decoded),
                Err(symphonia_error) => {
                    debug!(
                        error = %symphonia_error,
                        "smg_mm_timing audio_decode_auto_symphonia_fallback"
                    );
                    decode_audio_with_ffmpeg(bytes)
                        .await
                        .map_err(|ffmpeg_error| {
                            let message = format!(
                                "Symphonia audio decode failed: {symphonia_error}; \
                                 ffmpeg fallback failed: {ffmpeg_error}"
                            );
                            MediaConnectorError::fallback_failed(
                                symphonia_error,
                                ffmpeg_error,
                                message,
                                MediaConnectorError::AudioDecode,
                            )
                        })
                }
            }
        }
    }
}

async fn decode_audio_in_process_blocking<F>(
    bytes: Bytes,
    decode: F,
) -> Result<DecodedAudio, MediaConnectorError>
where
    F: FnOnce(Bytes) -> Result<DecodedAudio, TransformError> + Send + 'static,
{
    task::spawn_blocking(move || decode(bytes))
        .await
        .map_err(MediaConnectorError::Blocking)?
        .map_err(audio_decode)
}

fn audio_decode(error: TransformError) -> MediaConnectorError {
    match error {
        TransformError::DecodedTooLarge {
            bytes, limit, knob, ..
        } => MediaConnectorError::DecodedTooLarge {
            media: "audio",
            bytes,
            limit,
            knob,
        },
        TransformError::ReserveRefused(message) => out_of_memory(message),
        other => MediaConnectorError::AudioDecode(other.to_string()),
    }
}

fn decode_audio_mono_f32_in_process(bytes: Bytes) -> Result<DecodedAudio, TransformError> {
    decode_audio_mono_f32_in_process_with_limits(
        bytes,
        audio_max_decoded_bytes(),
        audio_process_timeout(),
    )
}

fn decode_audio_mono_f32_in_process_with_limits(
    bytes: Bytes,
    max_decoded_bytes: usize,
    timeout: Duration,
) -> Result<DecodedAudio, TransformError> {
    let started = Instant::now();
    if let Some(result) = try_decode_wav_pcm_mono_f32(&bytes, max_decoded_bytes, started, timeout) {
        return result;
    }
    decode_audio_mono_f32_symphonia_only(bytes, max_decoded_bytes, started, timeout)
}

pub(crate) fn decode_audio_mono_f32_symphonia(
    bytes: Bytes,
) -> Result<DecodedAudio, TransformError> {
    decode_audio_mono_f32_symphonia_with_limits(
        bytes,
        audio_max_decoded_bytes(),
        audio_process_timeout(),
    )
}

fn decode_audio_mono_f32_symphonia_with_limits(
    bytes: Bytes,
    max_decoded_bytes: usize,
    timeout: Duration,
) -> Result<DecodedAudio, TransformError> {
    decode_audio_mono_f32_symphonia_only(bytes, max_decoded_bytes, Instant::now(), timeout)
}

fn decode_audio_mono_f32_symphonia_only(
    bytes: Bytes,
    max_decoded_bytes: usize,
    started: Instant,
    timeout: Duration,
) -> Result<DecodedAudio, TransformError> {
    let mut hint = Hint::new();
    if let Some(ext) = audio_extension_hint(&bytes) {
        hint.with_extension(ext);
    }

    let clip_bytes = bytes.len();
    let cursor = Cursor::new(bytes);
    let media_source = MediaSourceStream::new(Box::new(cursor), Default::default());
    let mut format = get_probe()
        .probe(
            &hint,
            media_source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| TransformError::ShapeError(format!("Symphonia probe failed: {e}")))?;

    let track = format.default_track(TrackType::Audio).ok_or_else(|| {
        TransformError::ShapeError("Symphonia found no supported audio track".to_string())
    })?;
    let track_id = track.id;
    let audio_params = track
        .codec_params
        .as_ref()
        .and_then(|params| params.audio())
        .ok_or_else(|| {
            TransformError::ShapeError(
                "Symphonia audio track is missing codec parameters".to_string(),
            )
        })?;
    ensure_vorbis_tables_within(audio_params, max_decoded_bytes)?;
    let mut sample_rate = audio_params.sample_rate.map(|rate| rate as usize);
    if let Some(rate) = sample_rate {
        ensure_sample_rate_within_bounds(rate)?;
    }
    // A decoder builds its buffer from the largest stated packet before reading the first packet,
    // so that buffer is held to the decoded-size cap before the decoder is built.
    if let Some(frames) = audio_params.max_frames_per_packet {
        let channels = audio_params
            .channels
            .as_ref()
            .map_or(1, |channels| channels.count());
        let packet_bytes = usize::try_from(frames)
            .unwrap_or(usize::MAX)
            .saturating_mul(channels)
            .saturating_mul(size_of::<f32>());
        ensure_decoded_byte_limit(packet_bytes, max_decoded_bytes)?;
    }
    let reserved_samples = stated_samples_bound(
        track.num_frames,
        audio_params,
        clip_bytes,
        max_decoded_bytes,
    );
    let mut decoder = get_codecs()
        .make_audio_decoder(audio_params, &AudioDecoderOptions::default())
        .map_err(|e| TransformError::ShapeError(format!("Symphonia decoder failed: {e}")))?;

    let mut mono = Vec::new();
    mono.try_reserve_exact(reserved_samples).map_err(|error| {
        reserve_refused(
            format_args!("failed to reserve {reserved_samples} decoded audio samples"),
            error,
        )
    })?;
    let mut interleaved = Vec::new();
    loop {
        ensure_symphonia_deadline(started, timeout)?;
        let Some(packet) = format.next_packet().map_err(|error| {
            TransformError::ShapeError(format!("Symphonia packet read failed: {error}"))
        })?
        else {
            break;
        };
        if packet.track_id != track_id {
            continue;
        }

        let audio_buf = match decoder.decode(&packet) {
            Ok(decoded) => decoded,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(error) => {
                return Err(TransformError::ShapeError(format!(
                    "Symphonia packet decode failed: {error}"
                )));
            }
        };
        ensure_symphonia_deadline(started, timeout)?;

        let spec = audio_buf.spec();
        let rate = spec.rate() as usize;
        if sample_rate != Some(rate) {
            ensure_sample_rate_within_bounds(rate)?;
            sample_rate = Some(rate);
        }
        let channels = spec.channels().count();
        if channels == 0 {
            return Err(TransformError::ShapeError(
                "decoded audio has zero channels".to_string(),
            ));
        }

        let interleaved_samples = audio_buf.samples_interleaved();
        ensure_decoded_sample_limit(0, interleaved_samples, max_decoded_bytes)?;
        let additional_samples = interleaved_samples / channels;
        ensure_decoded_sample_limit(mono.len(), additional_samples, max_decoded_bytes)?;
        mono.try_reserve(additional_samples).map_err(|error| {
            reserve_refused(
                format_args!("failed to reserve {additional_samples} decoded audio samples"),
                error,
            )
        })?;
        append_symphonia_mono(
            &audio_buf,
            channels,
            additional_samples,
            interleaved_samples,
            &mut mono,
            &mut interleaved,
        );
    }

    let sample_rate = sample_rate.ok_or_else(|| {
        TransformError::ShapeError("decoded audio is missing sample rate".to_string())
    })?;
    finish_decoded_audio(mono, sample_rate)
}

const PLANAR_MIX_MAX_CHANNELS: usize = 8;
// Exact powers of two: matches Symphonia's `FromSample` (`s as f32 / 32_768.0` and
// `(s as f64 / 2_147_483_648.0) as f32`) bit-for-bit across all 65,536 i16 and 2^32 i32 values.
const S16_TO_F32_SCALE: f32 = 1.0 / 32_768.0;
const S32_TO_F32_SCALE: f32 = 1.0 / 2_147_483_648.0;

#[inline(always)]
fn plane_of_len<S: Sample>(buf: &AudioBuffer<S>, ch: usize, frames: usize) -> Option<&[S]> {
    buf.plane(ch).filter(|p| p.len() == frames)
}

#[inline(always)]
fn append_planar_with<S: Sample>(
    buf: &AudioBuffer<S>,
    channels: usize,
    frames: usize,
    mono: &mut Vec<f32>,
    to_f32: impl Fn(S) -> f32 + Copy,
) -> bool {
    if channels == 0 || buf.num_planes() != channels || channels > PLANAR_MIX_MAX_CHANNELS {
        return false;
    }
    match channels {
        1 => {
            let Some(c0) = plane_of_len(buf, 0, frames) else {
                return false;
            };
            mono.extend(c0.iter().map(|&s| to_f32(s)));
            true
        }
        2 => {
            let (Some(c0), Some(c1)) = (plane_of_len(buf, 0, frames), plane_of_len(buf, 1, frames))
            else {
                return false;
            };
            mono.extend(
                c0.iter()
                    .zip(c1)
                    .map(|(&l, &r)| (to_f32(l) + to_f32(r)) * 0.5),
            );
            true
        }
        3..=PLANAR_MIX_MAX_CHANNELS => {
            let mut planes: [&[S]; PLANAR_MIX_MAX_CHANNELS] = [&[]; PLANAR_MIX_MAX_CHANNELS];
            for (ch, slot) in planes[..channels].iter_mut().enumerate() {
                let Some(plane) = plane_of_len(buf, ch, frames) else {
                    return false;
                };
                *slot = plane;
            }
            let active = &planes[..channels];
            let count = channels as f32;
            mono.extend(
                (0..frames)
                    .map(|i| active.iter().map(|plane| to_f32(plane[i])).sum::<f32>() / count),
            );
            true
        }
        _ => false,
    }
}

/// Caller must ensure `channels >= 1`, `interleaved_samples == audio_buf.samples_interleaved()`,
/// `additional_samples == interleaved_samples / channels`, and `mono` has `additional_samples`
/// reserved via `try_reserve`. Only `F32`, `S32`, and `S16`, the variants the common decoders
/// emit, take the direct road; rarer variants keep Symphonia's own conversion.
fn append_symphonia_mono(
    audio_buf: &GenericAudioBufferRef<'_>,
    channels: usize,
    additional_samples: usize,
    interleaved_samples: usize,
    mono: &mut Vec<f32>,
    interleaved: &mut Vec<f32>,
) {
    let direct = match audio_buf {
        GenericAudioBufferRef::F32(buf) => {
            if channels == 1 {
                if buf.num_planes() == 1 {
                    if let Some(c0) = plane_of_len(buf, 0, additional_samples) {
                        mono.extend_from_slice(c0);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            } else {
                append_planar_with(buf, channels, additional_samples, mono, |s| s)
            }
        }
        GenericAudioBufferRef::S32(buf) => {
            append_planar_with(buf, channels, additional_samples, mono, |s| {
                (s as f32) * S32_TO_F32_SCALE
            })
        }
        GenericAudioBufferRef::S16(buf) => {
            append_planar_with(buf, channels, additional_samples, mono, |s| {
                f32::from(s) * S16_TO_F32_SCALE
            })
        }
        _ => false,
    };
    if direct {
        #[cfg(test)]
        tests::symphonia_planar_test::record_direct();
        return;
    }
    #[cfg(test)]
    tests::symphonia_planar_test::record_fallback();
    if channels == 1 {
        let start = mono.len();
        mono.resize(start + additional_samples, 0.0);
        audio_buf.copy_to_slice_interleaved(&mut mono[start..]);
    } else {
        interleaved.resize(interleaved_samples, 0.0);
        audio_buf.copy_to_slice_interleaved(&mut interleaved[..]);
        mix_to_mono(mono, interleaved, channels);
    }
}

/// RIFF/WAVE packet size used by Symphonia (`symphonia-format-riff/src/common.rs`).
const SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET: usize = 1_152;

#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(test)]
static DIRECT_WAV_WATCH_RATE: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
static DIRECT_WAV_WATCH_HITS: AtomicUsize = AtomicUsize::new(0);

#[cfg(test)]
thread_local! {
    static DIRECT_WAV_DEADLINE_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DIRECT_WAV_EXPIRE_ON_CHECK: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static DIRECT_WAV_RESERVATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PCM16_STEREO_AVX2_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn check_direct_wav_deadline(started: Instant, timeout: Duration) -> Result<(), TransformError> {
    #[cfg(test)]
    {
        let count = DIRECT_WAV_DEADLINE_CHECKS.with(|c| {
            let next = c.get() + 1;
            c.set(next);
            next
        });
        if DIRECT_WAV_EXPIRE_ON_CHECK.with(std::cell::Cell::get) == count {
            return ensure_symphonia_deadline(started, Duration::ZERO);
        }
    }
    ensure_symphonia_deadline(started, timeout)
}

#[derive(Copy, Clone)]
enum DirectWavLayout {
    Pcm16Mono,
    Pcm16Stereo,
    Float32Mono,
    Float32Stereo,
}

/// Returns `None` for any WAV outside the closed list (PCM16 or float32, mono/stereo, optional
/// `fact`, one exact `data` chunk ending at `riff_size + 8`), so Symphonia decodes it.
fn try_decode_wav_pcm_mono_f32(
    bytes: &[u8],
    max_decoded_bytes: usize,
    started: Instant,
    timeout: Duration,
) -> Option<Result<DecodedAudio, TransformError>> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let riff_size = u32::from_le_bytes(bytes[4..8].try_into().ok()?) as usize;
    let riff_end = riff_size.checked_add(8)?;
    if riff_size < 36 || riff_end != bytes.len() {
        return None;
    }

    let mut fmt: Option<(DirectWavLayout, usize, usize, usize)> = None;
    let mut fact_frames: Option<usize> = None;
    let mut data_span: Option<(usize, usize)> = None;
    let mut pos = 12_usize;
    while pos + 8 <= riff_end {
        if data_span.is_some() {
            return None;
        }
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body = pos + 8;
        let body_end = body.checked_add(size)?;
        if body_end > riff_end {
            return None;
        }
        match id {
            b"fmt " => {
                if fmt.is_some() || size < 16 {
                    return None;
                }
                let audio_format = u16::from_le_bytes(bytes[body..body + 2].try_into().ok()?);
                let channels =
                    u16::from_le_bytes(bytes[body + 2..body + 4].try_into().ok()?) as usize;
                let sample_rate =
                    u32::from_le_bytes(bytes[body + 4..body + 8].try_into().ok()?) as usize;
                let byte_rate =
                    u32::from_le_bytes(bytes[body + 8..body + 12].try_into().ok()?) as usize;
                let block_align =
                    u16::from_le_bytes(bytes[body + 12..body + 14].try_into().ok()?) as usize;
                let bits = u16::from_le_bytes(bytes[body + 14..body + 16].try_into().ok()?);
                let (layout, bytes_per_sample) = match (audio_format, bits, size, channels) {
                    (1, 16, 16, 1) => (DirectWavLayout::Pcm16Mono, 2_usize),
                    (1, 16, 16, 2) => (DirectWavLayout::Pcm16Stereo, 2_usize),
                    (3, 32, 16, 1) => (DirectWavLayout::Float32Mono, 4_usize),
                    (3, 32, 16, 2) => (DirectWavLayout::Float32Stereo, 4_usize),
                    (3, 32, 18, 1) if bytes[body + 16] == 0 && bytes[body + 17] == 0 => {
                        (DirectWavLayout::Float32Mono, 4_usize)
                    }
                    (3, 32, 18, 2) if bytes[body + 16] == 0 && bytes[body + 17] == 0 => {
                        (DirectWavLayout::Float32Stereo, 4_usize)
                    }
                    _ => return None,
                };
                if sample_rate == 0 || block_align != channels * bytes_per_sample {
                    return None;
                }
                let expected_byte_rate = sample_rate.checked_mul(block_align)?;
                if expected_byte_rate > u32::MAX as usize || byte_rate != expected_byte_rate {
                    return None;
                }
                fmt = Some((layout, channels, sample_rate, block_align));
            }
            b"fact" => {
                if fmt.is_none() || fact_frames.is_some() || size != 4 {
                    return None;
                }
                fact_frames =
                    Some(u32::from_le_bytes(bytes[body..body + 4].try_into().ok()?) as usize);
            }
            b"data" => {
                if fmt.is_none() || size == 0 || size == u32::MAX as usize {
                    return None;
                }
                data_span = Some((body, size));
            }
            _ => return None,
        }
        // RIFF chunks pad odd sizes by one byte; reject if the pad exceeds riff_end.
        pos = body_end.checked_add(size & 1)?;
    }
    if pos != riff_end {
        return None;
    }

    let (layout, channels, sample_rate, block_align) = fmt?;
    let (data_start, data_len) = data_span?;
    if !data_len.is_multiple_of(block_align) {
        return None;
    }
    let data = bytes.get(data_start..data_start + data_len)?;
    let num_frames = data.len() / block_align;
    if let Some(stated) = fact_frames {
        if stated != num_frames {
            return None;
        }
    }
    if let Err(err) = ensure_sample_rate_within_bounds(sample_rate) {
        return Some(Err(err));
    }
    #[cfg(test)]
    if DIRECT_WAV_WATCH_RATE.load(Ordering::Relaxed) == sample_rate {
        DIRECT_WAV_WATCH_HITS.fetch_add(1, Ordering::Relaxed);
    }
    // Match Symphonia's refusal order before reserving `mono`: rate bound,
    // upfront packet buffer cap, pre-loop deadline, then running byte cap.
    let packet_bytes = SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET
        .saturating_mul(channels)
        .saturating_mul(size_of::<f32>());
    if let Err(err) = ensure_decoded_byte_limit(packet_bytes, max_decoded_bytes) {
        return Some(Err(err));
    }
    if let Err(err) = check_direct_wav_deadline(started, timeout) {
        return Some(Err(err));
    }
    let max_frames = max_decoded_bytes / size_of::<f32>();
    if num_frames > max_frames {
        let fail_frames = (max_frames / SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET)
            .saturating_add(1)
            .saturating_mul(SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET)
            .min(num_frames);
        if let Err(err) = ensure_decoded_sample_limit(0, fail_frames, max_decoded_bytes) {
            return Some(Err(err));
        }
    }

    let mut mono = Vec::new();
    #[cfg(test)]
    DIRECT_WAV_RESERVATIONS.with(|c| c.set(c.get() + 1));
    if let Err(error) = mono.try_reserve_exact(num_frames) {
        return Some(Err(reserve_refused(
            format_args!("failed to reserve {num_frames} decoded audio samples"),
            error,
        )));
    }
    let chunk_bytes = SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET * block_align;
    for chunk in data.chunks(chunk_bytes) {
        if let Err(err) = check_direct_wav_deadline(started, timeout) {
            return Some(Err(err));
        }
        match layout {
            DirectWavLayout::Pcm16Mono => decode_pcm16_mono_chunk(chunk, &mut mono),
            DirectWavLayout::Pcm16Stereo => decode_pcm16_stereo_chunk(chunk, &mut mono),
            DirectWavLayout::Float32Mono => decode_f32_mono_chunk(chunk, &mut mono),
            DirectWavLayout::Float32Stereo => decode_f32_stereo_chunk(chunk, &mut mono),
        }
    }
    if let Err(err) = check_direct_wav_deadline(started, timeout) {
        return Some(Err(err));
    }
    Some(finish_decoded_audio(mono, sample_rate))
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn decode_pcm16_mono_chunk(data: &[u8], out: &mut Vec<f32>) {
    const SCALE: f32 = 1.0 / 32768.0;
    out.extend(
        data.as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from(i16::from_le_bytes(*pair)) * SCALE),
    );
}

// Exact power-of-two scale: `(i16 * 2^-15 + i16 * 2^-15) * 0.5 == (i32(l) + i32(r)) * 2^-16`.
const PCM16_STEREO_SCALE: f32 = 1.0 / 65536.0;

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
const PCM16_STEREO_STAGE_VECS: usize = 4;
#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
const _: () = assert!(PCM16_STEREO_STAGE_VECS > 0);

#[inline(always)]
fn decode_pcm16_stereo_frame(quad: &[u8; 4]) -> f32 {
    let l = i16::from_le_bytes([quad[0], quad[1]]);
    let r = i16::from_le_bytes([quad[2], quad[3]]);
    (i32::from(l) + i32::from(r)) as f32 * PCM16_STEREO_SCALE
}

#[inline(always)]
fn decode_pcm16_stereo_chunk_scalar(data: &[u8], out: &mut Vec<f32>) {
    out.extend(
        data.as_chunks::<4>()
            .0
            .iter()
            .map(decode_pcm16_stereo_frame),
    );
}

#[cfg_attr(
    target_arch = "x86_64",
    multiversion::multiversion(targets("x86_64+avx2"))
)]
fn decode_pcm16_stereo_chunk(data: &[u8], out: &mut Vec<f32>) {
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        multiversion::target::match_target! {
            "x86_64+avx2" => decode_pcm16_stereo_chunk_avx2(data, out),
            _ => decode_pcm16_stereo_chunk_scalar(data, out),
        }
    }
    #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
    {
        // Static +avx2 builds route to scalar; calling #[target_feature] here fails rustc E0133.
        decode_pcm16_stereo_chunk_scalar(data, out);
    }
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
#[inline]
fn decode_pcm16_stereo_vec_avx2(chunk: &[u8; 32], ones: __m256i, scale: __m256) -> [f32; 8] {
    use core::arch::x86_64::{_mm256_cvtepi32_ps, _mm256_madd_epi16, _mm256_mul_ps};
    let v: __m256i = bytemuck::must_cast(*chunk);
    let sums = _mm256_madd_epi16(v, ones);
    bytemuck::must_cast(_mm256_mul_ps(_mm256_cvtepi32_ps(sums), scale))
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
#[target_feature(enable = "avx2")]
fn decode_pcm16_stereo_chunk_avx2(data: &[u8], out: &mut Vec<f32>) {
    use core::arch::x86_64::{_mm256_set1_epi16, _mm256_set1_ps};

    #[cfg(test)]
    PCM16_STEREO_AVX2_CALLS.with(|c| c.set(c.get() + 1));

    out.reserve(data.len() / 4);
    let ones = _mm256_set1_epi16(1);
    let scale = _mm256_set1_ps(PCM16_STEREO_SCALE);

    // Stage 32-frame blocks (`4 x 8` f32) on the stack so `extend_from_slice` stores directly
    // into `out` without zero-filling output memory.
    let (vecs, tail) = data.as_chunks::<32>();
    let (full, rem) = vecs.as_chunks::<PCM16_STEREO_STAGE_VECS>();
    for quad in full {
        let mut stage = [[0.0_f32; 8]; PCM16_STEREO_STAGE_VECS];
        for (slot, chunk) in stage.iter_mut().zip(quad) {
            *slot = decode_pcm16_stereo_vec_avx2(chunk, ones, scale);
        }
        out.extend_from_slice(stage.as_flattened());
    }
    if !rem.is_empty() {
        let mut stage = [[0.0_f32; 8]; PCM16_STEREO_STAGE_VECS];
        for (slot, chunk) in stage.iter_mut().zip(rem) {
            *slot = decode_pcm16_stereo_vec_avx2(chunk, ones, scale);
        }
        out.extend_from_slice(stage[..rem.len()].as_flattened());
    }

    let (tail_frames, _) = tail.as_chunks::<4>();
    if !tail_frames.is_empty() {
        let mut stage = [0.0_f32; 8];
        let tail_buf = &mut stage[..tail_frames.len()];
        for (slot, quad) in tail_buf.iter_mut().zip(tail_frames) {
            *slot = decode_pcm16_stereo_frame(quad);
        }
        out.extend_from_slice(tail_buf);
    }
}

fn decode_f32_mono_chunk(data: &[u8], out: &mut Vec<f32>) {
    out.extend(
        data.as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b)),
    );
}

fn decode_f32_stereo_chunk(data: &[u8], out: &mut Vec<f32>) {
    // Route through `mix_to_mono` so two-NaN stereo frames keep Symphonia's exact NaN operand bits.
    let mut buf = [0.0_f32; 256];
    for block in data.chunks(buf.len() * size_of::<f32>()) {
        let pairs = block.as_chunks::<4>().0;
        for (slot, bytes) in buf[..pairs.len()].iter_mut().zip(pairs) {
            *slot = f32::from_le_bytes(*bytes);
        }
        mix_to_mono(out, &buf[..pairs.len()], 2);
    }
}

#[inline(never)]
fn mix_to_mono(mono: &mut Vec<f32>, interleaved: &[f32], channels: usize) {
    if channels == 2 {
        let (frames, _) = interleaved.as_chunks::<2>();
        mono.extend(frames.iter().map(|&[left, right]| (left + right) * 0.5));
    } else {
        let count = channels as f32;
        mono.extend(
            interleaved
                .chunks_exact(channels)
                .map(|frame| frame.iter().copied().sum::<f32>() / count),
        );
    }
}

async fn decode_audio_with_ffmpeg(bytes: Bytes) -> Result<DecodedAudio, MediaConnectorError> {
    let input_file = write_temp_audio_file_async(bytes).await?;
    let sample_rate = probe_audio_sample_rate(input_file.path()).await?;
    // Ask FFmpeg for one sample beyond our limit so a longer stream is
    // distinguishable from a valid stream whose size is exactly the limit.
    let output_limit = audio_max_decoded_bytes()
        .saturating_add(size_of::<f32>())
        .to_string();

    let mut command = ffmpeg_input_command(
        &["-hide_banner", "-loglevel", "error", "-nostdin"],
        input_file.path(),
    );
    command.args([
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-fs",
        &output_limit,
        "-f",
        "f32le",
        "-sample_fmt",
        "flt",
        "pipe:1",
    ]);
    let pcm_limit = audio_max_decoded_bytes().saturating_add(size_of::<f32>());
    let output = run_audio_command_checked(command, "ffmpeg", pcm_limit).await?;
    ensure_decoded_byte_limit(output.stdout.len(), audio_max_decoded_bytes())
        .map_err(audio_decode)?;
    if output.stdout.len() % 4 != 0 {
        return Err(MediaConnectorError::AudioDecode(format!(
            "ffmpeg f32le output has trailing partial sample: {} bytes",
            output.stdout.len() % 4
        )));
    }

    let samples = output
        .stdout
        .as_chunks::<4>()
        .0
        .iter()
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect();
    finish_decoded_audio(samples, sample_rate).map_err(audio_decode)
}

fn stated_samples_bound(
    stated_frames: Option<u64>,
    params: &AudioCodecParameters,
    clip_bytes: usize,
    max_decoded_bytes: usize,
) -> usize {
    let (Some(frames), Some(bits), Some(channels)) = (
        stated_frames,
        params.bits_per_coded_sample,
        params.channels.as_ref(),
    ) else {
        return 0;
    };
    let bits_per_frame = u64::from(bits).saturating_mul(channels.count() as u64);
    if bits_per_frame == 0 {
        return 0;
    }
    let carried = (clip_bytes as u64).saturating_mul(8) / bits_per_frame;
    let bounded = frames
        .min(carried)
        .min((max_decoded_bytes / size_of::<f32>()) as u64);
    usize::try_from(bounded).unwrap_or(0)
}

fn ensure_symphonia_deadline(started: Instant, timeout: Duration) -> Result<(), TransformError> {
    if started.elapsed() >= timeout {
        return Err(TransformError::ShapeError(format!(
            "Symphonia timed out after {:.3} seconds",
            timeout.as_secs_f64()
        )));
    }
    Ok(())
}

fn ensure_decoded_sample_limit(
    existing_samples: usize,
    additional_samples: usize,
    max_decoded_bytes: usize,
) -> Result<(), TransformError> {
    let total_samples = existing_samples
        .checked_add(additional_samples)
        .ok_or_else(|| {
            TransformError::ShapeError("decoded audio sample count overflow".to_string())
        })?;
    let decoded_bytes = total_samples.checked_mul(size_of::<f32>()).ok_or_else(|| {
        TransformError::ShapeError("decoded audio byte size overflow".to_string())
    })?;
    ensure_decoded_byte_limit(decoded_bytes, max_decoded_bytes)
}

pub(super) fn ensure_decoded_byte_limit(
    decoded_bytes: usize,
    max_decoded_bytes: usize,
) -> Result<(), TransformError> {
    ensure_audio_byte_limit("decoded", decoded_bytes, max_decoded_bytes)
}

pub(super) fn ensure_audio_byte_limit(
    stage: &'static str,
    bytes: usize,
    max_bytes: usize,
) -> Result<(), TransformError> {
    if bytes > max_bytes {
        return Err(TransformError::DecodedTooLarge {
            stage,
            bytes,
            limit: max_bytes,
            knob: "SMG_AUDIO_MAX_DECODED_BYTES",
        });
    }
    Ok(())
}

/// Holds the Vorbis tables the decoder builds from the setup header, before the first packet, to
/// `max_decoded_bytes`; a header that does not reach its codebooks is left to the decoder.
fn ensure_vorbis_tables_within(
    params: &AudioCodecParameters,
    max_decoded_bytes: usize,
) -> Result<(), TransformError> {
    if params.codec != CODEC_ID_VORBIS {
        return Ok(());
    }
    match params.extra_data.as_deref().and_then(vorbis_table_bytes) {
        Some(Ok(bytes)) => ensure_decoded_byte_limit(bytes, max_decoded_bytes),
        Some(Err(length)) => Err(TransformError::ShapeError(format!(
            "Vorbis codebook has codewords of {length} bits; the decoder takes 1 to 32"
        ))),
        None => Ok(()),
    }
}

/// The decoder keeps every table it builds until a codebook does not read, so the sum stops at the
/// first codebook whose fields do not read.
fn vorbis_table_bytes(extra_data: &[u8]) -> Option<Result<usize, u8>> {
    let setup = if extra_data.first() == Some(&2) {
        let (ident, rest) = xiph_lace(extra_data.get(1..)?)?;
        let (comment, rest) = xiph_lace(rest)?;
        rest.get(ident.checked_add(comment)?..)?
    } else {
        extra_data.get(30..)?
    };
    let mut bits = LsbBits::new(setup.strip_prefix(b"\x05vorbis")?);
    let mut bytes = 0_usize;
    for _ in 0..=bits.read(8)? {
        match codebook_table_bytes(&mut bits) {
            Some(Ok(table)) => bytes = bytes.saturating_add(table),
            Some(Err(length)) => return Some(Err(length)),
            None => break,
        }
    }
    Some(Ok(bytes))
}

/// `Err` with the length where a run of entries stands at a length the decoder does not take
/// (outside 1 to 32); `None` where a field the walk reads does not read.
fn codebook_table_bytes(bits: &mut LsbBits<'_>) -> Option<Result<usize, u8>> {
    if bits.read(24)? != 0x56_4342 {
        return None;
    }
    let dimensions = bits.read(16)?;
    let entries = bits.read(24)?;
    // These bounds, and the lookup type 1 count below, are the ones the
    // decoder applies itself; a new symphonia release is read against them.
    if dimensions == 0 || dimensions > 32 || entries > 128 * 1024 {
        return None;
    }
    let mut lengths = [0_u32; 256];
    if bits.read(1)? == 1 {
        let mut length = bits.read(5)? + 1;
        let mut entry = 0;
        while entry < entries {
            let run = bits.read(32 - (entries - entry).leading_zeros())?;
            let byte = length as u8;
            if run > 0 && !(1..=32).contains(&byte) {
                return Some(Err(byte));
            }
            lengths[usize::from(byte)] += run;
            entry += run;
            length += 1;
        }
        if entry > entries {
            return None;
        }
    } else {
        let sparse = bits.read(1)? == 1;
        for _ in 0..entries {
            if !sparse || bits.read(1)? == 1 {
                lengths[bits.read(5)? as usize + 1] += 1;
            }
        }
    }
    let bytes = codeword_table_bytes(&lengths);
    let values = match bits.read(4)? {
        0 => return Some(Ok(bytes)),
        1 => (entries as f32).powf(1.0 / dimensions as f32).floor() as u32,
        2 => entries * dimensions,
        _ => return None,
    };
    bits.read(32)?;
    bits.read(32)?;
    let value_bits = bits.read(4)? + 1;
    bits.read(1)?;
    bits.skip(u64::from(values) * u64::from(value_bits))?;
    Some(Ok(bytes.saturating_add(
        entries as usize * dimensions as usize * size_of::<f32>(),
    )))
}

/// The decoder grows the table on one vector and a growth at most doubles it, so a table past its
/// root block counts twice its entries.
fn codeword_table_bytes(lengths: &[u32; 256]) -> usize {
    let Some(longest) = (1..=32).rev().find(|&n| lengths[n] > 0) else {
        return 0;
    };
    let block_bits = longest.clamp(4, 8);
    let mut blocks = 1_u64;
    for depth in (block_bits..longest).step_by(block_bits) {
        let below: u64 = (depth + 1..=longest)
            .map(|n| u64::from(lengths[n]) << (32 - n))
            .sum();
        blocks += (below >> (32 - depth)).min(1 << depth);
    }
    let kept = if blocks > 1 { blocks * 2 } else { blocks };
    usize::try_from(kept << block_bits)
        .unwrap_or(usize::MAX)
        .saturating_mul(8)
}

fn xiph_lace(bytes: &[u8]) -> Option<(usize, &[u8])> {
    let mut size = 0_usize;
    for (at, &byte) in bytes.iter().enumerate() {
        size += usize::from(byte);
        if byte < 255 {
            return Some((size, bytes.get(at + 1..)?));
        }
    }
    None
}

struct LsbBits<'a> {
    bytes: &'a [u8],
    at: u64,
}

impl<'a> LsbBits<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, at: 0 }
    }

    /// The next `count` bits (at most 32), the first read the lowest.
    fn read(&mut self, count: u32) -> Option<u32> {
        let mut value = 0_u32;
        for shift in 0..count {
            let byte = *self.bytes.get(usize::try_from(self.at / 8).ok()?)?;
            value |= u32::from((byte >> (self.at % 8)) & 1) << shift;
            self.at += 1;
        }
        Some(value)
    }

    fn skip(&mut self, count: u64) -> Option<()> {
        self.at = self.at.checked_add(count)?;
        (self.at <= self.bytes.len() as u64 * 8).then_some(())
    }
}

fn finish_decoded_audio(
    samples: Vec<f32>,
    sample_rate: usize,
) -> Result<DecodedAudio, TransformError> {
    if samples.is_empty() {
        return Err(TransformError::ShapeError(
            "decoded audio produced no samples".to_string(),
        ));
    }
    Ok(DecodedAudio {
        samples,
        sample_rate,
    })
}

fn ensure_sample_rate_within_bounds(sample_rate: usize) -> Result<(), TransformError> {
    if sample_rate == 0 {
        return Err(TransformError::ShapeError(
            "audio sample rate must be positive; the header states 0 Hz".to_string(),
        ));
    }
    if sample_rate > MAX_AUDIO_SAMPLE_RATE_HZ {
        return Err(TransformError::ShapeError(format!(
            "audio sample rate {sample_rate} Hz is above the {MAX_AUDIO_SAMPLE_RATE_HZ} Hz bound \
             (one second at that rate fills the decoded-size cap); the header is corrupt"
        )));
    }
    Ok(())
}

async fn probe_audio_sample_rate(input_path: &Path) -> Result<usize, MediaConnectorError> {
    let command = ffprobe_command(
        &[
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
        ],
        input_path,
    );
    let output = run_audio_command_checked(command, "ffprobe", VIDEO_COMMAND_TEXT_BYTES).await?;
    parse_probed_sample_rate(&String::from_utf8_lossy(&output.stdout)).map_err(audio_decode)
}

fn parse_probed_sample_rate(stdout: &str) -> Result<usize, TransformError> {
    let sample_rate = stdout
        .lines()
        .find_map(|line| line.trim().parse::<usize>().ok())
        .ok_or_else(|| {
            TransformError::ShapeError(format!("failed to parse ffprobe sample rate: {stdout:?}"))
        })?;
    ensure_sample_rate_within_bounds(sample_rate)?;
    Ok(sample_rate)
}

async fn write_temp_audio_file_async(
    bytes: Bytes,
) -> Result<tempfile::NamedTempFile, MediaConnectorError> {
    task::spawn_blocking(move || write_temp_audio_file(&std::env::temp_dir(), &bytes))
        .await
        .map_err(MediaConnectorError::Blocking)?
}

fn write_temp_audio_file(
    dir: &Path,
    bytes: &[u8],
) -> Result<tempfile::NamedTempFile, MediaConnectorError> {
    let mut input_file = tempfile::Builder::new()
        .prefix("smg-audio-")
        .suffix(audio_temp_suffix(bytes))
        .tempfile_in(dir)
        .map_err(MediaConnectorError::DecodeIo)?;
    input_file
        .write_all(bytes)
        .map_err(MediaConnectorError::DecodeIo)?;
    input_file.flush().map_err(MediaConnectorError::DecodeIo)?;
    Ok(input_file)
}

/// Standard output is read to `stdout_limit`; one byte more ends the run, refused as over the
/// decoded limit where it passes it and as over the caller's bound otherwise.
async fn run_audio_command_output(
    mut command: Command,
    program: &'static str,
    stdout_limit: usize,
) -> Result<Output, MediaConnectorError> {
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    let mut child = command.spawn().map_err(|e| {
        let message = if e.kind() == std::io::ErrorKind::NotFound {
            format!("{program} executable not found; install {program} to decode audio inputs")
        } else {
            format!("{program} could not be started: {e}")
        };
        MediaConnectorError::DecoderUnavailable(std::io::Error::new(e.kind(), message))
    })?;

    let (mut stdout_pipe, mut stderr_pipe) = (child.stdout.take(), child.stderr.take());
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    let run = futures::future::try_join3(
        async { child.wait().await.map_err(MediaConnectorError::DecodeIo) },
        async {
            read_pipe(
                &mut stdout_pipe,
                &mut stdout,
                stdout_limit.saturating_add(1),
            )
            .await?;
            if stdout.len() > stdout_limit {
                ensure_decoded_byte_limit(stdout.len(), audio_max_decoded_bytes())
                    .map_err(audio_decode)?;
                return Err(MediaConnectorError::AudioDecode(format!(
                    "{program} wrote more than the {stdout_limit} bytes its caller reads"
                )));
            }
            Ok(())
        },
        read_decoder_text(&mut stderr_pipe, &mut stderr),
    );
    let timeout = audio_process_timeout();
    let ended = time::timeout(timeout, run).await;
    match ended {
        Ok(Ok((status, (), ()))) => Ok(Output {
            status,
            stdout,
            stderr,
        }),
        Ok(Err(error)) => Err(error),
        Err(_) => Err(MediaConnectorError::AudioDecode(format!(
            "{program} timed out after {:.3} seconds",
            timeout.as_secs_f64()
        ))),
    }
}

async fn run_audio_command_checked(
    command: Command,
    program: &'static str,
    stdout_limit: usize,
) -> Result<Output, MediaConnectorError> {
    let output = run_audio_command_output(command, program, stdout_limit).await?;
    if !output.status.success() {
        debug!(
            program,
            stderr = %String::from_utf8_lossy(&output.stderr),
            "external audio decode failed"
        );
        return Err(MediaConnectorError::AudioDecode(external_decode_failed(
            program,
        )));
    }
    Ok(output)
}

fn parse_audio_decode_backend(value: &str) -> Option<String> {
    let trimmed = value.trim().to_ascii_lowercase();
    (!trimmed.is_empty() && trimmed != "auto").then_some(trimmed)
}

fn audio_decode_backend_override() -> Option<&'static str> {
    static BACKEND: OnceLock<Option<String>> = OnceLock::new();
    BACKEND
        .get_or_init(|| {
            std::env::var("SMG_AUDIO_DECODE_BACKEND")
                .ok()
                .and_then(|value| parse_audio_decode_backend(&value))
        })
        .as_deref()
}

fn parse_audio_process_timeout(value: &str) -> Duration {
    value
        .parse::<f64>()
        .ok()
        .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
        .filter(|duration| !duration.is_zero())
        .unwrap_or(DEFAULT_AUDIO_PROCESS_TIMEOUT)
}

fn audio_process_timeout() -> Duration {
    *AUDIO_PROCESS_TIMEOUT.get_or_init(|| {
        std::env::var("SMG_AUDIO_PROCESS_TIMEOUT_SECS")
            .ok()
            .as_deref()
            .map_or(DEFAULT_AUDIO_PROCESS_TIMEOUT, parse_audio_process_timeout)
    })
}

pub(super) fn audio_max_decoded_bytes() -> usize {
    *AUDIO_MAX_DECODED_BYTES.get_or_init(|| {
        std::env::var("SMG_AUDIO_MAX_DECODED_BYTES")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .filter(|bytes| *bytes > 0)
            .unwrap_or(DEFAULT_AUDIO_MAX_DECODED_BYTES)
    })
}

fn audio_temp_suffix(bytes: &[u8]) -> &'static str {
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WAVE") {
        return ".wav";
    }
    if bytes.starts_with(b"fLaC") {
        return ".flac";
    }
    if bytes.starts_with(b"ID3") || is_mp3_frame_sync(bytes) {
        return ".mp3";
    }
    if bytes.starts_with(b"OggS") {
        return ".ogg";
    }
    if bytes.len() >= 12 && bytes.get(4..8) == Some(b"ftyp") {
        return ".m4a";
    }
    if bytes.starts_with(&[0x1a, 0x45, 0xdf, 0xa3]) {
        return ".webm";
    }
    if bytes.len() >= 12
        && bytes.starts_with(b"FORM")
        && matches!(bytes.get(8..12), Some(b"AIFF" | b"AIFC"))
    {
        return ".aiff";
    }
    if bytes.len() >= 4 && bytes.starts_with(b"caff") {
        return ".caf";
    }
    ".audio"
}

fn audio_extension_hint(bytes: &[u8]) -> Option<&'static str> {
    match audio_temp_suffix(bytes) {
        ".wav" => Some("wav"),
        ".flac" => Some("flac"),
        ".mp3" => Some("mp3"),
        ".ogg" => Some("ogg"),
        ".m4a" => Some("m4a"),
        ".webm" => Some("webm"),
        ".aiff" => Some("aiff"),
        ".caf" => Some("caf"),
        _ => None,
    }
}

fn is_mp3_frame_sync(bytes: &[u8]) -> bool {
    bytes.len() >= 2 && bytes[0] == 0xff && (bytes[1] & 0xe0) == 0xe0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::{MediaErrorCode, MediaFault};

    /// A 16-bit PCM WAV whose `fmt ` chunk says what the caller asks: the
    /// sample rate and channel count as given, the byte rate and block align
    /// derived from them as a writer would (wrapping, as the 32-bit field
    /// does), so a header a fuzzer would scramble can be written on purpose.
    fn wav_i16(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let block_align = channels.wrapping_mul(2);
        let data_bytes = samples.len() as u32 * 2;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(
            &sample_rate
                .wrapping_mul(u32::from(block_align))
                .to_le_bytes(),
        );
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    fn wav_i16_mono(sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        wav_i16(sample_rate, 1, samples)
    }

    #[test]
    fn symphonia_decodes_wav_to_mono_f32() {
        let wav = wav_i16_mono(16_000, &[0, 16_384, -16_384]);
        let decoded = decode_audio_mono_f32_symphonia(Bytes::from(wav)).unwrap();
        assert_eq!(decoded.sample_rate, 16_000);
        assert_eq!(decoded.samples.len(), 3);
        assert!(decoded.samples[0].abs() < 1e-6);
        assert!((decoded.samples[1] - 0.5).abs() < 1e-4);
        assert!((decoded.samples[2] + 0.5).abs() < 1e-4);
    }

    fn wav_f32(sample_rate: u32, channels: u16, samples: &[f32]) -> Vec<u8> {
        let block_align = channels * 4;
        let data_bytes = samples.len() as u32 * 4;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(38 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&18_u32.to_le_bytes());
        bytes.extend_from_slice(&3_u16.to_le_bytes());
        bytes.extend_from_slice(&channels.to_le_bytes());
        bytes.extend_from_slice(&sample_rate.to_le_bytes());
        bytes.extend_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
        bytes.extend_from_slice(&block_align.to_le_bytes());
        bytes.extend_from_slice(&32_u16.to_le_bytes());
        bytes.extend_from_slice(&0_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn each_frame_decodes_to_the_mean_of_its_channels_bit_for_bit() {
        let values = [
            0.0_f32,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            0.1,
            -0.3,
            1.0 / 3.0,
            1.0,
            -1.0,
            f32::MAX,
            -f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for channels in 1..=3_u16 {
            let mut frames = vec![Vec::new()];
            for _ in 0..channels {
                frames = frames
                    .iter()
                    .flat_map(|frame| {
                        values.iter().map(move |&value| {
                            let mut next = frame.clone();
                            next.push(value);
                            next
                        })
                    })
                    .collect();
            }
            let samples: Vec<f32> = frames.concat();
            let decoded =
                decode_audio_mono_f32_symphonia(Bytes::from(wav_f32(16_000, channels, &samples)))
                    .unwrap();
            assert_eq!(decoded.samples.len(), frames.len(), "{channels} channels");
            for (frame, sample) in frames.iter().zip(&decoded.samples) {
                let mean =
                    frame.iter().fold(-0.0_f32, |sum, &value| sum + value) / f32::from(channels);
                if mean.is_nan() {
                    assert!(sample.is_nan(), "{channels} channels, {frame:?}: {sample}");
                } else {
                    assert_eq!(
                        sample.to_bits(),
                        mean.to_bits(),
                        "{channels} channels, {frame:?}: {sample} against {mean}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_stated_frame_count_is_reserved_once() {
        let wav = wav_i16_mono(16_000, &[1_000; 3_000]);
        let decoded = decode_audio_mono_f32_symphonia(Bytes::from(wav)).unwrap();
        assert_eq!(decoded.samples.len(), 3_000);
        assert_eq!(decoded.samples.capacity(), 3_000);
    }

    pub(super) mod symphonia_planar_test {
        use std::cell::Cell;

        thread_local! {
            static DIRECT: Cell<usize> = const { Cell::new(0) };
            static FALLBACK: Cell<usize> = const { Cell::new(0) };
        }

        pub(in super::super) fn record_direct() {
            DIRECT.set(DIRECT.get() + 1);
        }

        pub(in super::super) fn record_fallback() {
            FALLBACK.set(FALLBACK.get() + 1);
        }

        /// Tracks synchronous in-thread calls only (not async `spawn_blocking` hops).
        pub(super) fn take() -> (usize, usize) {
            (DIRECT.replace(0), FALLBACK.replace(0))
        }
    }

    fn reference_symphonia_mono(
        buf: &GenericAudioBufferRef<'_>,
        channels: usize,
        frames: usize,
    ) -> Vec<f32> {
        let total = frames * channels;
        let mut out = Vec::new();
        if channels == 1 {
            out.resize(frames, 0.0);
            buf.copy_to_slice_interleaved(&mut out[..]);
        } else {
            let mut inter = vec![0.0_f32; total];
            buf.copy_to_slice_interleaved(&mut inter[..]);
            mix_to_mono(&mut out, &inter, channels);
        }
        out
    }

    fn assert_planar_matches_reference(
        label: &str,
        buf: &GenericAudioBufferRef<'_>,
        channels: usize,
        frames: usize,
        expect_direct: bool,
    ) {
        let _ = symphonia_planar_test::take();
        let want = reference_symphonia_mono(buf, channels, frames);
        let mut got = Vec::new();
        let mut interleaved = Vec::new();
        append_symphonia_mono(
            buf,
            channels,
            frames,
            frames * channels,
            &mut got,
            &mut interleaved,
        );
        let counts = symphonia_planar_test::take();
        let expected_counts = if expect_direct { (1, 0) } else { (0, 1) };
        assert_eq!(
            counts, expected_counts,
            "{label} ch={channels} n={frames} road"
        );
        if expect_direct {
            assert_eq!(
                interleaved.capacity(),
                0,
                "{label} ch={channels} n={frames} allocated interleaved scratch"
            );
        }
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label} ch={channels} n={frames} bits"
        );
    }

    fn make_planar_buf<S: Sample>(planes: &[Vec<S>]) -> AudioBuffer<S> {
        use symphonia::core::audio::{AudioMut, AudioSpec, Channels};
        let ch = planes.len();
        let frames = planes[0].len();
        let mut buf = AudioBuffer::new(
            AudioSpec::new(16_000, Channels::Discrete(ch as u16)),
            frames + 64,
        );
        if frames > 0 {
            buf.render_silence(Some(frames));
            for (c, data) in planes.iter().enumerate() {
                buf.plane_mut(c).unwrap().copy_from_slice(data);
            }
        }
        buf
    }

    #[test]
    fn symphonia_planar_s16_matches_interleaved_reference_on_edges_and_channels() {
        let edges = [
            i16::MIN,
            i16::MAX,
            -32_767,
            32_766,
            -16_384,
            16_384,
            -1,
            0,
            1,
            12_345,
            -23_456,
        ];
        for ch in [1_usize, 2, 3, 6] {
            let empty = make_planar_buf::<i16>(&vec![Vec::new(); ch]);
            assert_planar_matches_reference(
                "s16-empty",
                &GenericAudioBufferRef::S16(&empty),
                ch,
                0,
                true,
            );
            let mut planes: Vec<Vec<i16>> = (0..ch)
                .map(|c| {
                    edges
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| {
                            if c == 0 {
                                v
                            } else {
                                v.wrapping_add(((c * 1_021 + i * 37) as i16).wrapping_mul(3))
                            }
                        })
                        .collect()
                })
                .collect();
            for (c, plane) in planes.iter_mut().enumerate() {
                plane.push(if c == 0 { 1 } else { 0 });
            }
            let buf = make_planar_buf(&planes);
            assert_planar_matches_reference(
                "s16",
                &GenericAudioBufferRef::S16(&buf),
                ch,
                edges.len() + 1,
                true,
            );
        }
    }

    #[test]
    fn symphonia_planar_s32_matches_interleaved_reference_on_edges_and_channels() {
        let edges = [
            i32::MIN,
            i32::MAX,
            -1,
            0,
            1,
            0x7fff_ff00,
            0x7fff_ff80,
            0x7fff_ff81,
            -0x7fff_ff81,
            0x4000_0001,
            -0x3fff_ffff,
        ];
        for ch in [1_usize, 2, 6] {
            let empty = make_planar_buf::<i32>(&vec![Vec::new(); ch]);
            assert_planar_matches_reference(
                "s32-empty",
                &GenericAudioBufferRef::S32(&empty),
                ch,
                0,
                true,
            );
            let planes: Vec<Vec<i32>> = (0..ch)
                .map(|c| {
                    edges
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| {
                            if c == 0 {
                                v
                            } else {
                                v.wrapping_add(((c as i32) * 19_997) ^ ((i as i32) * 4_093))
                            }
                        })
                        .collect()
                })
                .collect();
            let buf = make_planar_buf(&planes);
            assert_planar_matches_reference(
                "s32",
                &GenericAudioBufferRef::S32(&buf),
                ch,
                edges.len(),
                true,
            );
        }
    }

    #[test]
    fn symphonia_planar_f32_and_fallback_variants_match_interleaved_reference() {
        use symphonia::core::audio::sample::{i24, u24};
        let edges = [
            -1.0_f32,
            1.0,
            -0.0,
            0.0,
            f32::MIN_POSITIVE * 0.5,
            -0.25,
            0.75,
            0.123_456_7,
            -0.987_654_3,
        ];
        for ch in [1_usize, 2, 6, 8] {
            let empty = make_planar_buf::<f32>(&vec![Vec::new(); ch]);
            assert_planar_matches_reference(
                "f32-empty",
                &GenericAudioBufferRef::F32(&empty),
                ch,
                0,
                true,
            );
            let mut planes: Vec<Vec<f32>> = (0..ch)
                .map(|c| {
                    edges
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| {
                            if i == 2 {
                                -0.0_f32
                            } else {
                                v + (c as f32) * 0.03125
                            }
                        })
                        .collect()
                })
                .collect();
            if ch == 2 {
                for (l, r) in [
                    (f32::from_bits(1), f32::from_bits(1)),
                    (f32::MAX, f32::MAX),
                    (f32::from_bits(0x7fc0_0001), f32::from_bits(0x7fc0_0001)),
                    (f32::from_bits(0x7fc0_0001), 0.25_f32),
                    (0.25_f32, f32::from_bits(0x7fc0_0002)),
                ] {
                    planes[0].push(l);
                    planes[1].push(r);
                }
            } else if ch >= 6 {
                for (c, plane) in planes.iter_mut().enumerate() {
                    plane.push(match c {
                        0 => 1.0,
                        1 => -1.0,
                        2 => 1e-7,
                        _ => 0.0,
                    });
                }
            }
            let n = planes[0].len();
            let buf = make_planar_buf(&planes);
            assert_planar_matches_reference("f32", &GenericAudioBufferRef::F32(&buf), ch, n, true);
        }

        let empty9 = make_planar_buf::<f32>(&vec![Vec::new(); 9]);
        assert_planar_matches_reference(
            "f32-9ch-empty",
            &GenericAudioBufferRef::F32(&empty9),
            9,
            0,
            false,
        );

        let ch9: Vec<Vec<f32>> = (0..9)
            .map(|c| vec![(c as f32) * 0.1 - 0.4, -0.0_f32, 0.5 - (c as f32) * 0.05])
            .collect();
        let b9 = make_planar_buf(&ch9);
        assert_planar_matches_reference("f32-9ch", &GenericAudioBufferRef::F32(&b9), 9, 3, false);

        let bu8 = make_planar_buf(&[vec![0_u8, 128, 255, 1, 254], vec![255, 128, 0, 64, 192]]);
        assert_planar_matches_reference("u8", &GenericAudioBufferRef::U8(&bu8), 2, 5, false);

        let bu16 = make_planar_buf(&[vec![0_u16, 32_768, u16::MAX], vec![u16::MAX, 1, 16_384]]);
        assert_planar_matches_reference("u16", &GenericAudioBufferRef::U16(&bu16), 2, 3, false);

        let bu24 = make_planar_buf(&[
            vec![u24::MIN, u24::MID, u24::MAX],
            vec![u24::MAX, u24(1), u24::MID],
        ]);
        assert_planar_matches_reference("u24", &GenericAudioBufferRef::U24(&bu24), 2, 3, false);

        let bu32 = make_planar_buf(&[vec![0_u32, 1 << 31, u32::MAX], vec![u32::MAX, 1, 1 << 30]]);
        assert_planar_matches_reference("u32", &GenericAudioBufferRef::U32(&bu32), 2, 3, false);

        let bs8 = make_planar_buf(&[vec![i8::MIN, 0, i8::MAX], vec![i8::MAX, -1, 64]]);
        assert_planar_matches_reference("s8", &GenericAudioBufferRef::S8(&bs8), 2, 3, false);

        let bs24 = make_planar_buf(&[
            vec![i24::MIN, i24::MAX, i24(-1), i24(0), i24(1)],
            vec![i24(123_456), i24(-654_321), i24(1), i24(0), i24::MAX],
        ]);
        assert_planar_matches_reference("s24", &GenericAudioBufferRef::S24(&bs24), 2, 5, false);

        let bf64 = make_planar_buf(&[
            vec![-1.0_f64, 0.0, 1.0, 1.0 / 3.0],
            vec![0.5_f64, -0.0, -0.25, -2.0 / 7.0],
        ]);
        assert_planar_matches_reference("f64", &GenericAudioBufferRef::F64(&bf64), 2, 4, false);
    }

    #[test]
    fn symphonia_planar_declines_mismatched_shapes_to_fallback() {
        let s16_1 = make_planar_buf(&[vec![1_i16, 2, 3, 4, 5]]);
        let s32_2 = make_planar_buf(&[vec![1_i32, 2, 3, 4, 5], vec![5, 4, 3, 2, 1]]);
        let f32_2 = make_planar_buf(&[
            vec![0.1_f32, 0.2, 0.3, 0.4, 0.5],
            vec![0.5, 0.4, 0.3, 0.2, 0.1],
        ]);

        // Mismatched frame or channel counts must decline the direct road and match fallback output.
        for bad_frames in [0_usize, 3] {
            let mut mono = Vec::new();
            assert!(!append_planar_with(
                &s16_1,
                1,
                bad_frames,
                &mut mono,
                |s| f32::from(s) * S16_TO_F32_SCALE
            ));
            assert!(!append_planar_with(
                &s32_2,
                2,
                bad_frames,
                &mut mono,
                |s| (s as f32) * S32_TO_F32_SCALE
            ));
            assert!(!append_planar_with(&f32_2, 2, bad_frames, &mut mono, |s| s));
            assert!(
                mono.is_empty(),
                "bad_frames={bad_frames} appended partial samples"
            );
        }
        let s32_3 = make_planar_buf(&[
            vec![1_i32, 2, 3, 4, 5],
            vec![5, 4, 3, 2, 1],
            vec![2, 3, 4, 5, 6],
        ]);
        let mut scratch_mono = Vec::new();
        assert!(!append_planar_with(&s16_1, 2, 5, &mut scratch_mono, |s| {
            f32::from(s) * S16_TO_F32_SCALE
        }));
        assert!(!append_planar_with(&s32_2, 1, 5, &mut scratch_mono, |s| {
            (s as f32) * S32_TO_F32_SCALE
        }));
        assert!(!append_planar_with(&f32_2, 1, 5, &mut scratch_mono, |s| s));
        assert!(!append_planar_with(&s32_3, 2, 5, &mut scratch_mono, |s| {
            (s as f32) * S32_TO_F32_SCALE
        }));
        assert!(!append_planar_with(&s32_2, 3, 5, &mut scratch_mono, |s| {
            (s as f32) * S32_TO_F32_SCALE
        }));
        let zero_plane = AudioBuffer::<f32>::default();
        assert!(!append_planar_with(
            &zero_plane,
            0,
            4,
            &mut scratch_mono,
            |s| s
        ));
        assert!(scratch_mono.is_empty());

        for (lbl, buf, ch) in [
            ("s16 2ch on 1p", GenericAudioBufferRef::S16(&s16_1), 2_usize),
            ("s32 1ch on 2p", GenericAudioBufferRef::S32(&s32_2), 1),
            ("f32 1ch on 2p", GenericAudioBufferRef::F32(&f32_2), 1),
            ("s32 2ch on 3p", GenericAudioBufferRef::S32(&s32_3), 2),
            ("s32 3ch on 2p", GenericAudioBufferRef::S32(&s32_2), 3),
        ] {
            let total = buf.samples_interleaved();
            let additional = total / ch;
            let mut want = Vec::new();
            if ch == 1 {
                want.resize(additional, 0.0);
                buf.copy_to_slice_interleaved(&mut want[..]);
            } else {
                let mut ref_inter = vec![0.0_f32; total];
                buf.copy_to_slice_interleaved(&mut ref_inter[..]);
                mix_to_mono(&mut want, &ref_inter, ch);
            }
            let _ = symphonia_planar_test::take();
            let mut got = Vec::new();
            let mut inter = Vec::new();
            append_symphonia_mono(&buf, ch, additional, total, &mut got, &mut inter);
            assert_eq!(
                symphonia_planar_test::take(),
                (0, 1),
                "{lbl}: mismatched num_planes != channels must decline to fallback"
            );
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{lbl}: fallback output mismatch"
            );
        }
    }

    fn flac_verbatim_i16_mono(frames_a: &[i16], frames_b: &[i16]) -> Vec<u8> {
        fn crc8(data: &[u8]) -> u8 {
            data.iter().fold(0_u8, |mut c, &b| {
                c ^= b;
                for _ in 0..8 {
                    c = if c & 0x80 != 0 {
                        (c << 1) ^ 0x07
                    } else {
                        c << 1
                    };
                }
                c
            })
        }
        fn crc16(data: &[u8]) -> u16 {
            data.iter().fold(0_u16, |mut c, &b| {
                c ^= u16::from(b) << 8;
                for _ in 0..8 {
                    c = if c & 0x8000 != 0 {
                        (c << 1) ^ 0x8005
                    } else {
                        c << 1
                    };
                }
                c
            })
        }
        let total = (frames_a.len() + frames_b.len()) as u64;
        let mut out = b"fLaC".to_vec();
        out.extend_from_slice(&[0x80, 0x00, 0x00, 0x22]);
        let mut si = [0_u8; 34];
        si[0..2].copy_from_slice(&16_u16.to_be_bytes());
        si[2..4].copy_from_slice(&64_u16.to_be_bytes());
        let packed: u64 = (16_000_u64 << 44) | (15_u64 << 36) | total;
        si[10..18].copy_from_slice(&packed.to_be_bytes());
        out.extend_from_slice(&si);
        let mut sample_pos = 0_u8;
        for chunk in [frames_a, frames_b] {
            let mut frame = vec![0xFF, 0xF9, 0x65, 0x08, sample_pos, (chunk.len() - 1) as u8];
            frame.push(crc8(&frame));
            frame.push(0x02);
            for &s in chunk {
                frame.extend_from_slice(&s.to_be_bytes());
            }
            let c16 = crc16(&frame);
            frame.extend_from_slice(&c16.to_be_bytes());
            out.extend_from_slice(&frame);
            sample_pos += chunk.len() as u8;
        }
        out
    }

    #[test]
    fn symphonia_real_decode_uses_direct_and_fallback_roads_with_short_tail_packet() {
        // Multi-packet WAVs (3,000 frames -> 1,152 + 1,152 + 696 short tail packet):
        let _ = symphonia_planar_test::take();
        let wav_s16 = wav_i16(16_000, 2, &vec![12_345_i16; 6_000]);
        let d = decode_audio_mono_f32_symphonia(Bytes::from(wav_s16)).unwrap();
        assert_eq!(d.samples.len(), 3_000);
        assert_eq!(symphonia_planar_test::take(), (3, 0), "S16 stereo WAV road");

        let wav_f32_bytes = wav_f32(16_000, 2, &vec![0.25_f32; 6_000]);
        let d = decode_audio_mono_f32_symphonia(Bytes::from(wav_f32_bytes)).unwrap();
        assert_eq!(d.samples.len(), 3_000);
        assert_eq!(symphonia_planar_test::take(), (3, 0), "F32 stereo WAV road");

        let s32_raw: Vec<u8> = (0..6_000_i32)
            .flat_map(|i| (i * 100_000).to_le_bytes())
            .collect();
        let wav_s32 = make_wav((1, 2, 16_000, 32), &[], &[], &s32_raw, &[]);
        let d = decode_audio_mono_f32_symphonia(Bytes::from(wav_s32)).unwrap();
        assert_eq!(d.samples.len(), 3_000);
        assert_eq!(symphonia_planar_test::take(), (3, 0), "S32 stereo WAV road");

        // CAF S16 mono:
        let d = decode_audio_mono_f32_symphonia(Bytes::from(caf_i16_mono(16, 16_384))).unwrap();
        assert_eq!(d.samples.len(), 1);
        assert_eq!(symphonia_planar_test::take(), (1, 0), "CAF S16 road");

        // Real 2-frame verbatim FLAC (S32, capacity=64, 16-frame packet + 7-frame short tail):
        let flac_a: Vec<i16> = (0..16).map(|i| i * 1_000 - 8_000).collect();
        let flac_b: Vec<i16> = (0..7).map(|i| i * 2_000 - 6_000).collect();
        let d =
            decode_audio_mono_f32_symphonia(Bytes::from(flac_verbatim_i16_mono(&flac_a, &flac_b)))
                .unwrap();
        assert_eq!(d.samples.len(), 23);
        assert_eq!(
            symphonia_planar_test::take(),
            (2, 0),
            "FLAC S32 short-tail road"
        );
        for (got, &src) in d.samples.iter().zip(flac_a.iter().chain(&flac_b)) {
            assert_eq!(got.to_bits(), (f32::from(src) * S16_TO_F32_SCALE).to_bits());
        }

        // Fallback WAV formats (U8, S24, F64) must take the fallback road and decode non-zero values:
        use symphonia::core::audio::{conv::FromSample, sample::i24};
        let u8_vals: [u8; 16] = [
            0, 1, 17, 42, 64, 99, 127, 128, 129, 150, 192, 200, 220, 240, 254, 255,
        ];
        let wav_u8 = make_wav((1, 1, 16_000, 8), &[], &[], &u8_vals, &[]);
        let got_u8 = decode_audio_mono_f32_symphonia(Bytes::from(wav_u8))
            .unwrap()
            .samples;
        assert_eq!(symphonia_planar_test::take(), (0, 1), "U8 WAV fallback");
        let want_u8: Vec<u32> = u8_vals
            .iter()
            .map(|&b| f32::from_sample(b).to_bits())
            .collect();
        assert_eq!(
            got_u8.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_u8,
            "U8 WAV values"
        );

        let s24_vals: [i32; 16] = [
            -8_388_608, -4_194_304, -654_321, -123_456, -1_024, -1, 0, 1, 1_024, 123_456, 654_321,
            2_097_152, 4_194_304, 6_291_456, 8_388_606, 8_388_607,
        ];
        let s24_raw: Vec<u8> = s24_vals
            .iter()
            .flat_map(|&v| v.to_le_bytes()[..3].to_vec())
            .collect();
        let wav_s24 = make_wav((1, 1, 16_000, 24), &[], &[], &s24_raw, &[]);
        let got_s24 = decode_audio_mono_f32_symphonia(Bytes::from(wav_s24))
            .unwrap()
            .samples;
        assert_eq!(symphonia_planar_test::take(), (0, 1), "S24 WAV fallback");
        let want_s24: Vec<u32> = s24_vals
            .iter()
            .map(|&v| f32::from_sample(i24(v)).to_bits())
            .collect();
        assert_eq!(
            got_s24.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_s24,
            "S24 WAV values"
        );

        let f64_raw: Vec<u8> = [0.25_f64; 16]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let wav_f64 = make_wav((3, 1, 16_000, 64), &[], &[], &f64_raw, &[]);
        let got_f64 = decode_audio_mono_f32_symphonia(Bytes::from(wav_f64))
            .unwrap()
            .samples;
        assert_eq!(symphonia_planar_test::take(), (0, 1), "F64 WAV fallback");
        assert_eq!(
            got_f64.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![f32::from_sample(0.25_f64).to_bits(); 16],
            "F64 WAV values"
        );
    }

    #[test]
    fn a_stated_frame_count_is_held_to_the_clip_bytes_and_the_decoded_bound() {
        use symphonia::core::audio::Channels;

        let mut pcm = AudioCodecParameters::new();
        pcm.with_bits_per_coded_sample(16)
            .with_channels(Channels::Discrete(2));
        assert_eq!(
            stated_samples_bound(Some(1_000_000), &pcm, 4_000, usize::MAX),
            1_000
        );
        assert_eq!(
            stated_samples_bound(Some(600), &pcm, 4_000, usize::MAX),
            600
        );
        assert_eq!(
            stated_samples_bound(Some(1_000), &pcm, 4_000, 400 * size_of::<f32>()),
            400
        );
        assert_eq!(stated_samples_bound(None, &pcm, 4_000, usize::MAX), 0);

        let mut compressed = AudioCodecParameters::new();
        compressed.with_channels(Channels::Discrete(2));
        assert_eq!(
            stated_samples_bound(Some(1_000), &compressed, 4_000, usize::MAX),
            0
        );
    }

    #[test]
    fn symphonia_enforces_decoded_byte_limit() {
        // The cap holds the largest packet the WAV reader states (1,152
        // frames), so the clip one sample longer is refused in its decode.
        let wav = wav_i16_mono(16_000, &[0; 1_153]);
        let error = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(wav),
            1_152 * size_of::<f32>(),
            Duration::from_secs(1),
        )
        .unwrap_err();

        assert!(error
            .to_string()
            .contains("SMG_AUDIO_MAX_DECODED_BYTES=4608"));
        assert!(
            matches!(
                error,
                TransformError::DecodedTooLarge {
                    bytes: 4_612,
                    limit: 4_608,
                    ..
                }
            ),
            "{error}"
        );
        let refused = audio_decode(error);
        assert_eq!(refused.code(), MediaErrorCode::TooLarge);
        assert_eq!(
            refused.to_string(),
            "decoded audio payload would be 4612 bytes, exceeding SMG_AUDIO_MAX_DECODED_BYTES=4608"
        );
    }

    fn caf_i16_mono(frames_per_packet: u32, sample: i16) -> Vec<u8> {
        let mut caf = b"caff".to_vec();
        caf.extend_from_slice(&1_u16.to_be_bytes());
        caf.extend_from_slice(&0_u16.to_be_bytes());
        caf.extend_from_slice(b"desc");
        caf.extend_from_slice(&32_i64.to_be_bytes());
        caf.extend_from_slice(&16_000.0_f64.to_be_bytes());
        caf.extend_from_slice(b"lpcm");
        caf.extend_from_slice(&0_u32.to_be_bytes());
        caf.extend_from_slice(&2_u32.to_be_bytes());
        caf.extend_from_slice(&frames_per_packet.to_be_bytes());
        caf.extend_from_slice(&1_u32.to_be_bytes());
        caf.extend_from_slice(&16_u32.to_be_bytes());
        caf.extend_from_slice(b"data");
        caf.extend_from_slice(&6_i64.to_be_bytes());
        caf.extend_from_slice(&0_u32.to_be_bytes());
        caf.extend_from_slice(&sample.to_be_bytes());
        caf
    }

    #[test]
    fn a_stated_packet_past_the_decoded_cap_is_refused_before_the_decoder_is_built() {
        let cap = 256 * size_of::<f32>();
        let error = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(caf_i16_mono(4_096, 1)),
            cap,
            Duration::from_secs(1),
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                TransformError::DecodedTooLarge {
                    bytes: 16_384,
                    limit: 1_024,
                    ..
                }
            ),
            "{error}"
        );

        let decoded = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(caf_i16_mono(256, 1)),
            cap,
            Duration::from_secs(1),
        )
        .unwrap_or_else(|error| panic!("a packet the cap holds: {error}"));
        assert_eq!(decoded.sample_rate, 16_000);
        assert_eq!(decoded.samples.len(), 1);
    }

    #[test]
    fn a_refused_sample_reservation_is_no_fault_of_the_clip() {
        let error = Vec::<f32>::new().try_reserve_exact(usize::MAX).unwrap_err();
        let refused = audio_decode(reserve_refused(
            "failed to reserve 1 decoded audio samples",
            error,
        ));

        assert_eq!(refused.fault(), MediaFault::Internal, "{refused}");
        assert!(
            matches!(&refused, MediaConnectorError::DecodeIo(io)
                if io.kind() == std::io::ErrorKind::OutOfMemory),
            "{refused}"
        );
    }

    #[test]
    fn symphonia_enforces_decode_deadline() {
        let wav = wav_i16_mono(16_000, &[0]);
        let error = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(wav),
            usize::MAX,
            Duration::ZERO,
        )
        .unwrap_err();

        assert!(error.to_string().contains("Symphonia timed out"));
    }

    #[test]
    fn a_header_rate_above_the_bound_is_refused_before_the_clip_is_decoded() {
        assert_eq!(MAX_AUDIO_SAMPLE_RATE_HZ, 67_108_864);
        for rate in [2_147_491_648_u32, 67_108_865] {
            let error = decode_audio_mono_f32_symphonia(Bytes::from(wav_i16(rate, 1, &[0; 480])))
                .expect_err("a rate above the bound");
            assert!(
                matches!(&error, TransformError::ShapeError(message)
                    if message.contains(&format!("{rate} Hz")) && message.contains("67108864 Hz")),
                "{rate} Hz: {error}"
            );
            let refused = audio_decode(error);
            assert!(
                matches!(refused, MediaConnectorError::AudioDecode(_)),
                "{refused}"
            );
            assert_eq!(refused.fault(), MediaFault::Client);
            assert_eq!(refused.code(), MediaErrorCode::InvalidRequest);
        }
        for rate in [705_600_u32, 768_000, 2_822_400, 67_108_864] {
            let decoded = decode_audio_mono_f32_symphonia(Bytes::from(wav_i16(rate, 1, &[0; 480])))
                .unwrap_or_else(|error| panic!("{rate} Hz: {error}"));
            assert_eq!(decoded.sample_rate, rate as usize);
            assert_eq!(decoded.samples.len(), 480);
        }
    }

    #[test]
    fn a_header_rate_of_zero_is_refused_before_the_clip_is_decoded() {
        let error = decode_audio_mono_f32_symphonia(Bytes::from(wav_i16(0, 1, &[0; 480])))
            .expect_err("a 0 Hz header");
        assert!(
            matches!(&error, TransformError::ShapeError(message) if message.contains("0 Hz")),
            "{error}"
        );
    }

    #[test]
    fn a_channel_count_the_format_cannot_carry_is_refused_at_the_probe() {
        for channels in [0_u16, 1_000] {
            let error =
                decode_audio_mono_f32_symphonia(Bytes::from(wav_i16(16_000, channels, &[0; 480])))
                    .expect_err("an impossible channel count");
            assert!(
                matches!(&error, TransformError::ShapeError(message)
                    if message.contains("probe failed") && message.contains("channel")),
                "{channels} channels: {error}"
            );
        }
    }

    #[test]
    fn a_probed_rate_is_held_to_the_same_bound() {
        assert_eq!(parse_probed_sample_rate("16000\n").unwrap(), 16_000);
        assert_eq!(parse_probed_sample_rate("\n768000\n").unwrap(), 768_000);
        assert_eq!(parse_probed_sample_rate("67108864\n").unwrap(), 67_108_864);
        for stdout in ["0\n", "2147491648\n", "67108865\n", "0.5\n", "N/A\n", ""] {
            let error = parse_probed_sample_rate(stdout).expect_err(stdout);
            assert!(
                matches!(error, TransformError::ShapeError(_)),
                "{stdout:?}: {error}"
            );
        }
        assert!(parse_probed_sample_rate("2147491648\n")
            .unwrap_err()
            .to_string()
            .contains("67108864 Hz"));
    }

    #[test]
    fn empty_decoded_audio_is_rejected() {
        let error = finish_decoded_audio(Vec::new(), 16_000).unwrap_err();
        assert!(error.to_string().contains("produced no samples"));
    }

    #[test]
    fn audio_suffixes_cover_common_containers() {
        assert_eq!(audio_temp_suffix(b"fLaC..."), ".flac");
        assert_eq!(audio_temp_suffix(b"ID3..."), ".mp3");
        assert_eq!(audio_temp_suffix(b"OggS..."), ".ogg");
        assert_eq!(audio_temp_suffix(b"\x1a\x45\xdf\xa3..."), ".webm");
        assert_eq!(audio_temp_suffix(b"\0\0\0\x18ftypM4A "), ".m4a");
    }

    #[tokio::test]
    async fn a_decoder_that_cannot_start_is_our_fault() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let missing = dir.path().join("ffprobe");
        let error =
            run_audio_command_output(Command::new(&missing), "ffprobe", VIDEO_COMMAND_TEXT_BYTES)
                .await
                .expect_err("a decoder that is not there");
        assert!(
            matches!(&error, MediaConnectorError::DecoderUnavailable(io) if io.kind() == std::io::ErrorKind::NotFound),
            "{error}"
        );
        assert_eq!(error.fault(), MediaFault::Internal);
        assert!(
            error
                .to_string()
                .contains("ffprobe executable not found; install ffprobe"),
            "{error}"
        );

        let not_executable = dir.path().join("ffmpeg");
        std::fs::write(&not_executable, b"not a program").expect("a plain file");
        let error = run_audio_command_output(
            Command::new(&not_executable),
            "ffmpeg",
            VIDEO_COMMAND_TEXT_BYTES,
        )
        .await
        .expect_err("a decoder that cannot be run");
        assert!(
            matches!(&error, MediaConnectorError::DecoderUnavailable(io) if io.kind() == std::io::ErrorKind::PermissionDenied),
            "{error}"
        );
        assert_eq!(error.fault(), MediaFault::Internal);
        assert!(
            error.to_string().contains("ffmpeg could not be started"),
            "{error}"
        );
    }

    #[cfg(unix)]
    fn failing_decoder(stderr_bytes: usize) -> Command {
        let script = format!("head -c {stderr_bytes} /dev/zero >&2; exit 1");
        let mut command = Command::new("sh");
        command.args(["-c", script.as_str()]);
        command
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_failed_decoder_text_is_bounded_and_not_answered() {
        let written = 2 * VIDEO_COMMAND_TEXT_BYTES;
        let output =
            run_audio_command_output(failing_decoder(written), "ffmpeg", VIDEO_COMMAND_TEXT_BYTES)
                .await
                .expect("the stand-in runs");
        assert!(!output.status.success());
        assert_eq!(output.stderr.len(), VIDEO_COMMAND_TEXT_BYTES);

        let error = run_audio_command_checked(
            failing_decoder(written),
            "ffprobe",
            VIDEO_COMMAND_TEXT_BYTES,
        )
        .await
        .expect_err("a failed decode");
        assert!(
            matches!(&error, MediaConnectorError::AudioDecode(text) if *text == external_decode_failed("ffprobe")),
            "{error}"
        );
        assert_eq!(error.fault(), MediaFault::Client);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_probe_past_the_text_bound_is_refused_as_a_probe() {
        let script = format!("head -c {} /dev/zero", 2 * VIDEO_COMMAND_TEXT_BYTES);
        let mut probe = Command::new("sh");
        probe.args(["-c", script.as_str()]);
        let error = run_audio_command_output(probe, "ffprobe", VIDEO_COMMAND_TEXT_BYTES)
            .await
            .expect_err("a probe past its bound");
        let expected = format!(
            "ffprobe wrote more than the {VIDEO_COMMAND_TEXT_BYTES} bytes its caller reads"
        );
        assert!(
            matches!(&error, MediaConnectorError::AudioDecode(text) if *text == expected),
            "{error}"
        );
    }

    #[test]
    fn a_scratch_file_that_cannot_be_written_is_our_fault() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let bytes = b"not audio, never decoded";
        let written = write_temp_audio_file(dir.path(), bytes).expect("a writable dir");
        assert_eq!(
            std::fs::read(written.path()).expect("the scratch file"),
            bytes
        );
        let missing = dir.path().join("missing");
        let error = write_temp_audio_file(&missing, bytes).expect_err("a dir that is not there");
        assert!(matches!(error, MediaConnectorError::DecodeIo(_)), "{error}");
        assert_eq!(error.fault(), MediaFault::Internal);
    }

    #[tokio::test]
    async fn a_clip_no_decoder_can_read_is_the_requests() {
        let error = decode_audio_mono_f32(Bytes::from_static(b"not audio at all"))
            .await
            .expect_err("not audio");
        assert!(
            matches!(error, MediaConnectorError::AudioDecode(_)),
            "{error}"
        );
        assert_eq!(error.fault(), MediaFault::Client);
        if audio_decode_backend_override().is_none() {
            let words = error.to_string();
            assert!(
                words.contains("Symphonia") && words.contains("ffmpeg"),
                "{words}"
            );
        }
    }

    #[derive(Default)]
    struct LsbWriter {
        bytes: Vec<u8>,
        bits: usize,
    }

    impl LsbWriter {
        fn put(&mut self, value: u32, count: u32) {
            for shift in 0..count {
                if self.bits / 8 == self.bytes.len() {
                    self.bytes.push(0);
                }
                let last = self.bytes.len() - 1;
                self.bytes[last] |= (((value >> shift) & 1) as u8) << (self.bits % 8);
                self.bits += 1;
            }
        }
    }

    fn vorbis_extra_data(lookups: &[u32]) -> Vec<u8> {
        vorbis_setup(lookups.len() as u32, |bits| {
            for &lookup in lookups {
                bits.put(0x56_4342, 24);
                bits.put(16, 16);
                bits.put(512, 24);
                bits.put(1, 1);
                bits.put(0, 5);
                bits.put(512, 10);
                bits.put(lookup, 4);
                if lookup == 1 {
                    bits.put(0, 32);
                    bits.put(0, 32);
                    bits.put(0, 4);
                    bits.put(0, 1);
                    bits.put(0, 1);
                }
            }
        })
    }

    /// The walk does not check the code, so it counts a root block of 2^4 entries though the
    /// decoder builds no codeword table for these lengths.
    const PER_CODEBOOK: usize = 16 * 8;

    fn vorbis_setup(count: u32, codebooks: impl FnOnce(&mut LsbWriter)) -> Vec<u8> {
        let mut data = b"\x01vorbis".to_vec();
        data.extend_from_slice(&0_u32.to_le_bytes());
        data.push(1);
        data.extend_from_slice(&16_000_u32.to_le_bytes());
        data.extend_from_slice(&[0; 12]);
        data.extend_from_slice(&[0xb8, 1]);
        data.extend_from_slice(b"\x05vorbis");
        let mut bits = LsbWriter::default();
        bits.put(count - 1, 8);
        codebooks(&mut bits);
        data.extend_from_slice(&bits.bytes);
        data
    }

    #[test]
    fn the_lookup_tables_of_a_vorbis_setup_are_held_to_the_decoded_cap() {
        let one_table = 512 * 16 * size_of::<f32>();
        let unlaced = vorbis_extra_data(&[1, 0, 1]);
        let mut laced = vec![2, 30, 16];
        laced.extend_from_slice(&unlaced[..30]);
        laced.extend_from_slice(b"\x03vorbis");
        laced.extend_from_slice(&[0; 8]);
        laced.push(1);
        laced.extend_from_slice(&unlaced[30..]);
        for extra_data in [unlaced.clone(), laced] {
            let mut params = AudioCodecParameters::default();
            params
                .for_codec(CODEC_ID_VORBIS)
                .with_extra_data(extra_data.into_boxed_slice());
            let error = ensure_vorbis_tables_within(&params, one_table).unwrap_err();
            assert!(
                matches!(
                    error,
                    TransformError::DecodedTooLarge { bytes, limit, .. }
                        if bytes == 2 * one_table + 3 * PER_CODEBOOK && limit == one_table
                ),
                "{error}"
            );
            ensure_vorbis_tables_within(&params, 2 * one_table + 3 * PER_CODEBOOK)
                .unwrap_or_else(|error| panic!("two tables under a cap of two: {error}"));
        }
    }

    #[test]
    fn the_tables_ahead_of_a_vorbis_codebook_that_does_not_read_are_held() {
        let one_table = 512 * 16 * size_of::<f32>();
        let mut params = AudioCodecParameters::default();
        params
            .for_codec(CODEC_ID_VORBIS)
            .with_extra_data(vorbis_extra_data(&[1, 1, 3]).into_boxed_slice());
        let error = ensure_vorbis_tables_within(&params, one_table).unwrap_err();
        assert!(
            matches!(
                error,
                TransformError::DecodedTooLarge { bytes, limit, .. }
                    if bytes == 2 * (one_table + PER_CODEBOOK) && limit == one_table
            ),
            "{error}"
        );
        let cut = vorbis_extra_data(&[1, 0, 1]);
        assert_eq!(vorbis_table_bytes(&cut[..40]), Some(Ok(0)));
        assert_eq!(vorbis_table_bytes(&cut[..37]), None);
    }

    #[test]
    fn the_codeword_table_of_a_vorbis_codebook_is_held_to_the_decoded_cap() {
        let setup = vorbis_setup(1, |bits| {
            bits.put(0x56_4342, 24);
            bits.put(1, 16);
            bits.put(512, 24);
            bits.put(1, 1);
            bits.put(8, 5);
            bits.put(512, 10);
            bits.put(0, 4);
        });
        let root_block = 256 * 8;
        let table_entries = (1 + 256) * root_block;
        let codeword_table = 2 * table_entries;
        assert_eq!(vorbis_table_bytes(&setup), Some(Ok(codeword_table)));
        let mut params = AudioCodecParameters::default();
        params
            .for_codec(CODEC_ID_VORBIS)
            .with_extra_data(setup.into_boxed_slice());
        let error = ensure_vorbis_tables_within(&params, table_entries).unwrap_err();
        assert!(
            matches!(
                error,
                TransformError::DecodedTooLarge { bytes, limit, .. }
                    if bytes == codeword_table && limit == table_entries
            ),
            "{error}"
        );
    }

    #[test]
    fn a_vorbis_codebook_of_codewords_past_32_bits_is_refused() {
        let check = |last: u32| {
            let setup = vorbis_setup(1, |bits| {
                bits.put(0x56_4342, 24);
                bits.put(1, 16);
                bits.put(2, 24);
                bits.put(1, 1);
                bits.put(31, 5);
                for _ in 32..last {
                    bits.put(0, 2);
                }
                bits.put(2, 2);
                bits.put(0, 4);
            });
            let mut params = AudioCodecParameters::default();
            params
                .for_codec(CODEC_ID_VORBIS)
                .with_extra_data(setup.into_boxed_slice());
            ensure_vorbis_tables_within(&params, usize::MAX)
        };
        for (last, words) in [(33, "of 33 bits"), (256, "of 0 bits")] {
            let error = check(last).unwrap_err();
            assert!(
                matches!(&error, TransformError::ShapeError(message) if message.contains(words)),
                "{error}"
            );
        }
        check(257).unwrap_or_else(|error| panic!("a length that wraps to 1 bit: {error}"));
    }

    fn ogg_page(flags: u8, sequence: u32, packets: &[&[u8]]) -> Vec<u8> {
        use symphonia::core::{checksum::Crc32, io::Monitor};

        let mut lacing = Vec::new();
        for packet in packets {
            lacing.resize(lacing.len() + packet.len() / 255, 255);
            lacing.push((packet.len() % 255) as u8);
        }
        let mut page = b"OggS\0".to_vec();
        page.push(flags);
        page.extend_from_slice(&0_u64.to_le_bytes());
        page.extend_from_slice(&1_u32.to_le_bytes());
        page.extend_from_slice(&sequence.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(lacing.len() as u8);
        page.extend_from_slice(&lacing);
        page.extend(packets.concat());
        let mut crc = Crc32::new(0);
        crc.process_buf_bytes(&page);
        page[22..26].copy_from_slice(&crc.crc().to_le_bytes());
        page
    }

    #[test]
    fn an_ogg_vorbis_clip_is_held_to_the_decoded_cap_before_its_decoder_is_built() {
        let one_table = 512 * 16 * size_of::<f32>();
        let extra_data = vorbis_extra_data(&[1, 0, 1]);
        let (identification, setup) = extra_data.split_at(30);
        let comment: &[u8] = b"\x03vorbis\0\0\0\0\0\0\0\0\x01";
        let audio: &[u8] = &[0];
        let mut clip = ogg_page(2, 0, &[identification]);
        clip.extend(ogg_page(0, 1, &[comment, setup]));
        clip.extend(ogg_page(4, 2, &[audio]));
        let decode = |limit| {
            decode_audio_mono_f32_symphonia_with_limits(
                Bytes::from(clip.clone()),
                limit,
                Duration::from_secs(1),
            )
        };

        let error = decode(one_table).unwrap_err();
        assert!(
            matches!(
                error,
                TransformError::DecodedTooLarge { bytes, limit, .. }
                    if bytes == 2 * one_table + 3 * PER_CODEBOOK && limit == one_table
            ),
            "{error}"
        );
        if let Err(error) = decode(2 * one_table + 3 * PER_CODEBOOK) {
            assert!(
                !matches!(error, TransformError::DecodedTooLarge { .. }),
                "two tables under a cap of two: {error}"
            );
        }
    }

    fn make_wav(
        fmt: (u16, u16, u32, u16),
        extra: &[u8],
        pre: &[(&[u8; 4], &[u8])],
        data: &[u8],
        tail: &[u8],
    ) -> Vec<u8> {
        let (tag, ch, sr, bps) = fmt;
        let ba = ch * (bps / 8);
        let br = sr.saturating_mul(u32::from(ba));
        let mut body = b"WAVEfmt ".to_vec();
        body.extend_from_slice(&((16 + extra.len()) as u32).to_le_bytes());
        for w in [tag, ch] {
            body.extend_from_slice(&w.to_le_bytes());
        }
        for d in [sr, br] {
            body.extend_from_slice(&d.to_le_bytes());
        }
        for w in [ba, bps] {
            body.extend_from_slice(&w.to_le_bytes());
        }
        body.extend_from_slice(extra);
        body.resize(body.len() + (extra.len() & 1), 0);
        for (id, payload) in pre {
            body.extend_from_slice(*id);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
            body.resize(body.len() + (payload.len() & 1), 0);
        }
        body.extend_from_slice(b"data");
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
        body.resize(body.len() + (data.len() & 1), 0);
        body.extend_from_slice(tail);
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn assert_bits_eq(a: &DecodedAudio, b: &DecodedAudio, tag: &str) {
        assert_eq!(a.sample_rate, b.sample_rate, "{tag}: sample_rate");
        let ab: Vec<u32> = a.samples.iter().map(|v| v.to_bits()).collect();
        let bb: Vec<u32> = b.samples.iter().map(|v| v.to_bits()).collect();
        assert_eq!(ab, bb, "{tag}: sample bits");
    }

    #[test]
    fn direct_wav_closed_list_matches_symphonia_bit_for_bit() {
        let (cap, to) = (DEFAULT_AUDIO_MAX_DECODED_BYTES, Duration::from_secs(5));
        let pcm: [i16; 10] = [
            i16::MIN,
            i16::MAX,
            -1,
            0,
            1,
            2,
            16384,
            -16384,
            32767,
            -32768,
        ];
        for (ch, n) in [
            (1, 1),
            (1, 7),
            (1, 8),
            (1, 9),
            (1, 4097),
            (2, 1),
            (2, 9),
            (2, 4097),
        ] {
            let raw: Vec<u8> = (0..n * usize::from(ch))
                .flat_map(|i| pcm[i % pcm.len()].to_le_bytes())
                .collect();
            let w = make_wav((1, ch, 16_000, 16), &[], &[], &raw, &[]);
            let got = try_decode_wav_pcm_mono_f32(&w, cap, Instant::now(), to)
                .unwrap()
                .unwrap();
            let sym = decode_audio_mono_f32_symphonia_only(Bytes::from(w), cap, Instant::now(), to)
                .unwrap();
            assert_bits_eq(&got, &sym, &format!("pcm16 ch={ch} n={n}"));
        }
        let f32s: [f32; 16] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.5,
            -3.5,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::from_bits(0x7fc0_1234),
            f32::from_bits(0x7fc0_5678),
            0.25,
            f32::from_bits(0x7f80_0005),
        ];
        let raw_f: Vec<u8> = f32s.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (f16, f8) = (16_u32.to_le_bytes(), 8_u32.to_le_bytes());
        for (ch, ex, pre) in [
            (1, &[][..], &[][..]),
            (2, &[][..], &[][..]),
            (1, &[0, 0][..], &[(b"fact", &f16[..])][..]),
            (2, &[0, 0][..], &[(b"fact", &f8[..])][..]),
        ] {
            let w = make_wav((3, ch, 44_100, 32), ex, pre, &raw_f, &[]);
            let got = try_decode_wav_pcm_mono_f32(&w, cap, Instant::now(), to)
                .unwrap()
                .unwrap();
            let sym = decode_audio_mono_f32_symphonia_only(Bytes::from(w), cap, Instant::now(), to)
                .unwrap();
            assert_bits_eq(&got, &sym, &format!("f32 ch={ch}"));
        }
    }

    #[test]
    fn direct_wav_declines_outside_closed_list_and_falls_back() {
        let (cap, to, d8) = (
            DEFAULT_AUDIO_MAX_DECODED_BYTES,
            Duration::from_secs(5),
            [0, 16, 0, 32, 0, 48, 0, 64],
        );
        let base = make_wav((1, 1, 16_000, 16), &[], &[], &d8, &[]);
        let patch = |off: usize, s: &[u8]| {
            let mut v = base.clone();
            v[off..off + s.len()].copy_from_slice(s);
            v
        };
        let mut sr0 = patch(24, &0_u32.to_le_bytes());
        sr0[28..32].copy_from_slice(&0_u32.to_le_bytes());
        let mut bad_ba_consistent_br = patch(32, &4_u16.to_le_bytes());
        bad_ba_consistent_br[28..32].copy_from_slice(&(16_000_u32 * 4).to_le_bytes());
        let mut trail = base.clone();
        trail.push(0);
        let bad99 = 99_u32.to_le_bytes();
        let cases: Vec<(&str, Vec<u8>)> = vec![
            ("cut_hdr", base[..20].to_vec()),
            ("rf64", patch(0, b"RF64")),
            ("rifx", patch(0, b"RIFX")),
            ("bw64", patch(0, b"BW64")),
            (
                "ext",
                make_wav((0xFFFE, 1, 16_000, 16), &[0; 24], &[], &d8, &[]),
            ),
            ("alaw", make_wav((6, 1, 8_000, 8), &[0, 0], &[], &d8, &[])),
            (
                "pcm24",
                make_wav((1, 1, 16_000, 24), &[], &[], &[0; 6], &[]),
            ),
            ("pcm32", make_wav((1, 1, 16_000, 32), &[], &[], &d8, &[])),
            ("ch3", make_wav((1, 3, 16_000, 16), &[], &[], &[0; 12], &[])),
            (
                "pcm16_18",
                make_wav((1, 1, 16_000, 16), &[0, 0], &[], &d8, &[]),
            ),
            (
                "f32_cb1",
                make_wav((3, 1, 16_000, 32), &[1, 0], &[], &d8, &[]),
            ),
            ("odd_fmt", make_wav((1, 1, 16_000, 16), &[0], &[], &d8, &[])),
            ("bad_ba", patch(32, &4_u16.to_le_bytes())),
            ("bad_ba_br", bad_ba_consistent_br),
            ("bad_br", patch(28, &99_u32.to_le_bytes())),
            ("sr0", sr0),
            (
                "list",
                make_wav((1, 1, 16_000, 16), &[], &[(b"LIST", b"INFO")], &d8, &[]),
            ),
            (
                "junk",
                make_wav((1, 1, 16_000, 16), &[], &[(b"JUNK", &[0; 4])], &d8, &[]),
            ),
            (
                "fact_bad",
                make_wav((3, 1, 16_000, 32), &[], &[(b"fact", &bad99)], &d8, &[]),
            ),
            ("data0", make_wav((1, 1, 16_000, 16), &[], &[], &[], &[])),
            (
                "partial",
                make_wav((1, 1, 16_000, 16), &[], &[], &[0; 5], &[]),
            ),
            (
                "stereo_half",
                make_wav((1, 2, 16_000, 16), &[], &[], &[0; 6], &[]),
            ),
            ("trail", trail),
            ("data_ff", patch(40, &u32::MAX.to_le_bytes())),
            ("data_big", patch(40, &100_u32.to_le_bytes())),
            (
                "data2",
                make_wav((1, 1, 16_000, 16), &[], &[], &d8, b"data\x02\0\0\0\0\0"),
            ),
        ];
        for (name, w) in cases {
            assert!(
                try_decode_wav_pcm_mono_f32(&w, cap, Instant::now(), to).is_none(),
                "{name}"
            );
            let a = decode_audio_mono_f32_in_process_with_limits(Bytes::from(w.clone()), cap, to);
            let b = decode_audio_mono_f32_symphonia_only(Bytes::from(w), cap, Instant::now(), to);
            match (a, b) {
                (Ok(x), Ok(y)) => assert_bits_eq(&x, &y, name),
                (Err(x), Err(y)) => assert_eq!(x.to_string(), y.to_string(), "{name}"),
                (x, y) => panic!("{name}: {x:?} vs {y:?}"),
            }
        }
    }

    #[test]
    fn direct_wav_enforces_limits_and_deadline_before_allocating() {
        let (cap, to) = (DEFAULT_AUDIO_MAX_DECODED_BYTES, Duration::from_secs(5));
        let mut fake4g = make_wav((1, 1, 16_000, 16), &[], &[], &[0; 8], &[]);
        fake4g[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        fake4g[40..44].copy_from_slice(&(u32::MAX - 36).to_le_bytes());
        assert!(try_decode_wav_pcm_mono_f32(&fake4g, cap, Instant::now(), to).is_none());

        let hi = make_wav(
            (1, 1, (MAX_AUDIO_SAMPLE_RATE_HZ + 1) as u32, 16),
            &[],
            &[],
            &[0; 8],
            &[],
        );
        DIRECT_WAV_RESERVATIONS.with(|c| c.set(0));
        let e1 = try_decode_wav_pcm_mono_f32(&hi, cap, Instant::now(), to)
            .unwrap()
            .unwrap_err();
        assert_eq!(DIRECT_WAV_RESERVATIONS.with(std::cell::Cell::get), 0);
        let e2 = decode_audio_mono_f32_symphonia_only(Bytes::from(hi), cap, Instant::now(), to)
            .unwrap_err();
        assert_eq!(e1.to_string(), e2.to_string());

        // Every pre-reserve refusal makes zero reservation attempts, including the running cap
        // (1,153 mono frames under 4,608 B passes the upfront packet guard before refusing).
        let clip_1153 = make_wav((1, 1, 16_000, 16), &[], &[], &[0; 1_153 * 2], &[]);
        DIRECT_WAV_RESERVATIONS.with(|c| c.set(0));
        let running = try_decode_wav_pcm_mono_f32(&clip_1153, 4_608, Instant::now(), to)
            .unwrap()
            .unwrap_err();
        assert_eq!(DIRECT_WAV_RESERVATIONS.with(std::cell::Cell::get), 0);
        assert!(matches!(
            running,
            TransformError::DecodedTooLarge {
                bytes: 4_612,
                limit: 4_608,
                ..
            }
        ));

        let upfront = try_decode_wav_pcm_mono_f32(&clip_1153, 64, Instant::now(), to)
            .unwrap()
            .unwrap_err();
        assert_eq!(DIRECT_WAV_RESERVATIONS.with(std::cell::Cell::get), 0);
        assert!(matches!(
            upfront,
            TransformError::DecodedTooLarge {
                bytes: 4_608,
                limit: 64,
                ..
            }
        ));

        let ok = make_wav((1, 1, 16_000, 16), &[], &[], &[0; 16], &[]);
        let de = try_decode_wav_pcm_mono_f32(&ok, cap, Instant::now(), Duration::ZERO)
            .unwrap()
            .unwrap_err();
        assert_eq!(DIRECT_WAV_RESERVATIONS.with(std::cell::Cell::get), 0);
        assert!(de.to_string().contains("timed out"), "{de}");

        let clip_3000 = make_wav((1, 1, 16_000, 16), &[], &[], &[0; 3_000 * 2], &[]);
        DIRECT_WAV_RESERVATIONS.with(|c| c.set(0));
        let decoded = try_decode_wav_pcm_mono_f32(&clip_3000, cap, Instant::now(), to)
            .unwrap()
            .unwrap();
        assert_eq!(DIRECT_WAV_RESERVATIONS.with(std::cell::Cell::get), 1);
        assert_eq!(decoded.samples.len(), 3_000);
        assert_eq!(decoded.samples.capacity(), 3_000);
    }

    #[test]
    fn direct_wav_tight_caps_match_symphonia_exactly() {
        let to = Duration::from_secs(5);
        let cases: &[(&str, u16, u16, u16, usize, usize)] = &[
            ("mono_pcm16_1f_cap0", 1, 1, 16, 1, 0),
            ("mono_pcm16_1f_cap64", 1, 1, 16, 1, 64),
            ("mono_pcm16_1f_cap4604", 1, 1, 16, 1, 4_604),
            ("mono_pcm16_1f_cap4608", 1, 1, 16, 1, 4_608),
            ("stereo_pcm16_1f_cap64", 1, 2, 16, 1, 64),
            ("stereo_pcm16_1f_cap9212", 1, 2, 16, 1, 9_212),
            ("stereo_pcm16_1f_cap9216", 1, 2, 16, 1, 9_216),
            ("stereo_pcm16_2000f_cap9216", 1, 2, 16, 2_000, 9_216),
            ("stereo_pcm16_3000f_cap12000", 1, 2, 16, 3_000, 12_000),
            ("stereo_pcm16_3001f_cap12000", 1, 2, 16, 3_001, 12_000),
            ("stereo_pcm16_4096f_cap16384", 1, 2, 16, 4_096, 16_384),
            ("stereo_f32_3000f_cap12000", 3, 2, 32, 3_000, 12_000),
            ("stereo_f32_4096f_cap16384", 3, 2, 32, 4_096, 16_384),
            ("mono_pcm16_5000f_cap12000", 1, 1, 16, 5_000, 12_000),
            ("mono_f32_3456f_cap13820", 3, 1, 32, 3_456, 13_820),
            ("mono_f32_3456f_cap13824", 3, 1, 32, 3_456, 13_824),
        ];
        for &(name, tag, ch, bps, frames, cap) in cases {
            let raw = vec![0_u8; frames * usize::from(ch) * usize::from(bps / 8)];
            let w = make_wav((tag, ch, 16_000, bps), &[], &[], &raw, &[]);
            let got = try_decode_wav_pcm_mono_f32(&w, cap, Instant::now(), to).unwrap();
            let sym = decode_audio_mono_f32_symphonia_only(Bytes::from(w), cap, Instant::now(), to);
            match (got, sym) {
                (Ok(a), Ok(b)) => assert_bits_eq(&a, &b, name),
                (Err(a), Err(b)) => assert_eq!(format!("{a:?}"), format!("{b:?}"), "{name}"),
                (a, b) => panic!("{name}: direct={a:?} vs sym={b:?}"),
            }
        }
        for (sr, ch, frames, cap, to_lim) in [
            (
                MAX_AUDIO_SAMPLE_RATE_HZ as u32 + 1,
                1,
                5_000,
                64,
                Duration::ZERO,
            ),
            (16_000, 1, 5_000, 64, Duration::ZERO),
            (16_000, 2, 3_001, 9_212, Duration::ZERO),
            (16_000, 1, 5_000, 12_000, Duration::ZERO),
            (16_000, 2, 3_001, 12_000, Duration::ZERO),
        ] {
            let raw = vec![0_u8; frames * usize::from(ch) * 2];
            let w = make_wav((1, ch, sr, 16), &[], &[], &raw, &[]);
            let got = try_decode_wav_pcm_mono_f32(&w, cap, Instant::now(), to_lim).unwrap();
            let sym =
                decode_audio_mono_f32_symphonia_only(Bytes::from(w), cap, Instant::now(), to_lim);
            assert_eq!(
                format!("{got:?}"),
                format!("{sym:?}"),
                "order sr={sr} ch={ch} cap={cap}"
            );
        }
        // Deadline cadence: 1 pre-loop + ceil(frames / 1,152) per-packet + 1 post-final-packet.
        for frames in [1_usize, 1_152, 1_153, 4_096, 4_097, 10_000] {
            let raw = vec![0_u8; frames * 2];
            let w = make_wav((1, 1, 16_000, 16), &[], &[], &raw, &[]);
            DIRECT_WAV_DEADLINE_CHECKS.with(|c| c.set(0));
            let _ = try_decode_wav_pcm_mono_f32(
                &w,
                DEFAULT_AUDIO_MAX_DECODED_BYTES,
                Instant::now(),
                to,
            )
            .unwrap()
            .unwrap();
            let checks = DIRECT_WAV_DEADLINE_CHECKS.with(std::cell::Cell::get);
            assert_eq!(
                checks,
                2 + frames.div_ceil(SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET),
                "deadline check count for {frames} frames"
            );
        }
    }

    #[test]
    fn direct_wav_deadline_fires_at_every_stage_including_final_packet() {
        struct ResetExpire;
        impl Drop for ResetExpire {
            fn drop(&mut self) {
                DIRECT_WAV_EXPIRE_ON_CHECK.with(|c| c.set(0));
            }
        }
        let _guard = ResetExpire;
        let (cap, to) = (DEFAULT_AUDIO_MAX_DECODED_BYTES, Duration::from_secs(5));
        let sym_ref = decode_audio_mono_f32_symphonia_only(
            Bytes::from(make_wav((1, 1, 16_000, 16), &[], &[], &[0; 4], &[])),
            cap,
            Instant::now(),
            Duration::ZERO,
        )
        .unwrap_err();
        assert!(matches!(sym_ref, TransformError::ShapeError(ref m) if m.contains("timed out")));

        for (frames, total_checks) in [(100_usize, 3_usize), (3_000_usize, 5_usize)] {
            let wav = make_wav((1, 1, 16_000, 16), &[], &[], &vec![0_u8; frames * 2], &[]);
            for expire_at in 1..=total_checks {
                DIRECT_WAV_DEADLINE_CHECKS.with(|c| c.set(0));
                DIRECT_WAV_EXPIRE_ON_CHECK.with(|c| c.set(expire_at));
                let err = try_decode_wav_pcm_mono_f32(&wav, cap, Instant::now(), to)
                    .unwrap()
                    .unwrap_err();
                let is_timeout = matches!(
                    err,
                    TransformError::ShapeError(ref m) if m.contains("Symphonia timed out")
                );
                assert!(is_timeout, "frames={frames} expire_at={expire_at}: {err:?}");
                assert_eq!(
                    DIRECT_WAV_DEADLINE_CHECKS.with(std::cell::Cell::get),
                    expire_at,
                    "frames={frames} expire_at={expire_at}"
                );
            }
        }
    }

    #[tokio::test]
    async fn direct_wav_runs_only_in_auto_backend() {
        assert_eq!(parse_audio_decode_backend(""), None);
        assert_eq!(parse_audio_decode_backend("   "), None);
        assert_eq!(parse_audio_decode_backend("auto"), None);
        assert_eq!(parse_audio_decode_backend(" AUTO "), None);
        assert_eq!(
            parse_audio_decode_backend(" SYMPHONIA ").as_deref(),
            Some("symphonia")
        );
        assert_eq!(
            parse_audio_decode_backend("FFmpeg").as_deref(),
            Some("ffmpeg")
        );
        assert_eq!(
            parse_audio_decode_backend("bogus").as_deref(),
            Some("bogus")
        );

        const WATCH_SR: u32 = 19_993;
        let wav = Bytes::from(make_wav(
            (1, 1, WATCH_SR, 16),
            &[],
            &[],
            &[0, 16, 0, 32],
            &[],
        ));
        let expected = decode_audio_mono_f32_symphonia_only(
            wav.clone(),
            DEFAULT_AUDIO_MAX_DECODED_BYTES,
            Instant::now(),
            Duration::from_secs(5),
        )
        .unwrap();

        DIRECT_WAV_WATCH_RATE.store(WATCH_SR as usize, Ordering::SeqCst);
        DIRECT_WAV_WATCH_HITS.store(0, Ordering::SeqCst);

        let auto_out = decode_audio_mono_f32_for_backend(wav.clone(), None)
            .await
            .unwrap();
        assert_bits_eq(&auto_out, &expected, "auto");
        assert_eq!(DIRECT_WAV_WATCH_HITS.load(Ordering::SeqCst), 1);

        let sym_out = decode_audio_mono_f32_for_backend(wav.clone(), Some("symphonia"))
            .await
            .unwrap();
        assert_bits_eq(&sym_out, &expected, "symphonia");
        assert_eq!(DIRECT_WAV_WATCH_HITS.load(Ordering::SeqCst), 1);

        let bad_err = decode_audio_mono_f32_for_backend(wav.clone(), Some("bogus"))
            .await
            .unwrap_err();
        assert!(bad_err.to_string().contains("bogus"), "{bad_err}");
        assert_eq!(DIRECT_WAV_WATCH_HITS.load(Ordering::SeqCst), 1);

        use crate::test_support::video_tools_available;

        let ff_res = decode_audio_mono_f32_for_backend(wav, Some("ffmpeg")).await;
        if video_tools_available() {
            let decoded = ff_res.expect("ffmpeg backend decodes valid WAV");
            assert_eq!(decoded.sample_rate, WATCH_SR as usize);
            assert_eq!(decoded.samples.len(), expected.samples.len());
        } else {
            let err = ff_res.unwrap_err();
            let msg = err.to_string();
            assert!(
                !msg.contains("unsupported SMG_AUDIO_DECODE_BACKEND"),
                "missing ffmpeg must not report unknown backend: {msg}"
            );
            assert!(
                msg.contains("ffmpeg") || msg.contains("ffprobe"),
                "expected missing ffmpeg/ffprobe error: {msg}"
            );
        }
        assert_eq!(DIRECT_WAV_WATCH_HITS.load(Ordering::SeqCst), 1);

        DIRECT_WAV_WATCH_RATE.store(0, Ordering::SeqCst);
    }

    /// 2,000 generated PCM16 WAV clips (mono/stereo, 0..=600 frames + multi-chunk edges, extremes)
    /// match Symphonia bit-for-bit with exact capacity.
    #[test]
    fn direct_wav_pcm16_extend_matches_symphonia_across_2000_clips_and_edges() {
        let max_bytes = 64 * 1024 * 1024;
        let timeout = Duration::from_secs(30);
        let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next_i16 = || -> i16 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 16) as i16
        };

        let edge_lens: &[usize] = &[
            0,
            1,
            7,
            8,
            9,
            15,
            16,
            17,
            31,
            32,
            33,
            63,
            64,
            65,
            255,
            256,
            257,
            511,
            512,
            513,
            SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET - 1,
            SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET,
            SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET + 1,
            SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET * 2 - 1,
            SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET * 2,
            SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET * 2 + 1,
            4097,
        ];

        let assert_slice_bits = |a: &[f32], b: &[f32], tag: &str| {
            let ab: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
            let bb: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
            assert_eq!(ab, bb, "{tag}: sample bits");
        };

        let mut clips_checked = 0_usize;
        let mut multi_chunk_hits = 0_usize;
        for channels in [1_u16, 2] {
            let mut lens: Vec<usize> = (0..=600).collect();
            lens.extend_from_slice(edge_lens);
            while lens.len() < 1000 {
                let n = (next_i16().unsigned_abs() as usize) % 2500 + 1;
                lens.push(n);
            }
            for (idx, &frames) in lens.iter().take(1000).enumerate() {
                let tag = format!("ch={channels} idx={idx} frames={frames}");
                let count = frames * usize::from(channels);
                let mut pcm = Vec::with_capacity(count);
                for k in 0..count {
                    let s = match idx % 5 {
                        0 => 0_i16,
                        1 => i16::MAX,
                        2 => i16::MIN,
                        3 => {
                            if k % 2 == 0 {
                                i16::MIN
                            } else {
                                i16::MAX
                            }
                        }
                        _ => next_i16(),
                    };
                    pcm.push(s);
                }
                let wav = wav_i16(16_000, channels, &pcm);
                let got = try_decode_wav_pcm_mono_f32(&wav, max_bytes, Instant::now(), timeout);
                if frames == 0 {
                    assert!(got.is_none(), "{tag}: empty WAV declines direct path");
                    assert!(
                        decode_audio_mono_f32_symphonia_only(
                            Bytes::from(wav),
                            max_bytes,
                            Instant::now(),
                            timeout,
                        )
                        .is_err(),
                        "{tag}: empty WAV must refuse"
                    );
                    clips_checked += 1;
                    continue;
                }
                let decoded = got
                    .unwrap_or_else(|| panic!("{tag}: direct WAV path must take plain PCM16"))
                    .unwrap_or_else(|e| panic!("{tag}: non-empty PCM16 WAV decodes: {e}"));
                assert_eq!(decoded.sample_rate, 16_000, "{tag}");
                assert_eq!(decoded.samples.len(), frames, "{tag}");
                assert_eq!(
                    decoded.samples.capacity(),
                    frames,
                    "{tag}: direct decode must preserve exact try_reserve_exact capacity"
                );
                if frames > SYMPHONIA_WAV_MAX_FRAMES_PER_PACKET {
                    multi_chunk_hits += 1;
                }
                let sym = decode_audio_mono_f32_symphonia_only(
                    Bytes::from(wav),
                    max_bytes,
                    Instant::now(),
                    timeout,
                )
                .unwrap_or_else(|e| panic!("{tag}: symphonia parity: {e}"));
                assert_bits_eq(&decoded, &sym, &tag);
                clips_checked += 1;
            }
        }
        assert_eq!(clips_checked, 2000);
        assert!(
            multi_chunk_hits >= 10,
            "test must cover multi-chunk clips + tails, got {multi_chunk_hits}"
        );

        // Piecewise frame-aligned chunks and trailing incomplete bytes match one-shot helper output.
        let mono_raw: Vec<u8> = (0..1200_i16)
            .flat_map(|i| (i.wrapping_mul(29)).to_le_bytes())
            .collect();
        let mut mono_all = Vec::with_capacity(1200);
        decode_pcm16_mono_chunk(&mono_raw, &mut mono_all);
        let mut mono_pieces = Vec::with_capacity(1200);
        for piece in mono_raw.chunks(34) {
            decode_pcm16_mono_chunk(piece, &mut mono_pieces);
        }
        assert_slice_bits(&mono_pieces, &mono_all, "mono pieces");
        let mut mono_odd = mono_raw.clone();
        mono_odd.push(0x7f);
        let mut mono_odd_out = Vec::with_capacity(1200);
        decode_pcm16_mono_chunk(&mono_odd, &mut mono_odd_out);
        assert_slice_bits(&mono_odd_out, &mono_all, "mono odd trailing byte");

        let stereo_raw: Vec<u8> = (0..2400_i16)
            .flat_map(|i| (i.wrapping_mul(37)).to_le_bytes())
            .collect();
        let mut stereo_all = Vec::with_capacity(1200);
        decode_pcm16_stereo_chunk(&stereo_raw, &mut stereo_all);
        let mut stereo_pieces = Vec::with_capacity(1200);
        for piece in stereo_raw.chunks(68) {
            decode_pcm16_stereo_chunk(piece, &mut stereo_pieces);
        }
        assert_slice_bits(&stereo_pieces, &stereo_all, "stereo pieces");
        let mut stereo_half = stereo_raw.clone();
        stereo_half.extend_from_slice(&[0x12, 0x34]);
        let mut stereo_half_out = Vec::with_capacity(1200);
        decode_pcm16_stereo_chunk(&stereo_half, &mut stereo_half_out);
        assert_slice_bits(&stereo_half_out, &stereo_all, "stereo half frame");
    }

    fn assert_f32_bits_eq(got: &[f32], want: &[f32], label: &str) {
        assert_eq!(got.len(), want.len(), "{label}: sample count mismatch");
        for (idx, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{label}: sample {idx} got {g:?} vs want {w:?}"
            );
        }
    }

    fn pcm16_stereo_scalar_ref(data: &[u8]) -> Vec<f32> {
        const STEREO_SCALE: f32 = 1.0 / 65536.0;
        data.as_chunks::<4>()
            .0
            .iter()
            .map(|quad| {
                let l = i16::from_le_bytes([quad[0], quad[1]]);
                let r = i16::from_le_bytes([quad[2], quad[3]]);
                (i32::from(l) + i32::from(r)) as f32 * STEREO_SCALE
            })
            .collect()
    }

    #[test]
    fn pcm16_stereo_chunk_matches_scalar_across_boundaries_extremes_and_truncation() {
        let mut state = 0x51a9_c3e7_u32;
        let mut next_i16 = || -> i16 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state as i16
        };
        let pack_pairs = |pairs: &[(i16, i16)]| -> Vec<u8> {
            let mut raw = Vec::with_capacity(pairs.len() * 4);
            for &(l, r) in pairs {
                raw.extend_from_slice(&l.to_le_bytes());
                raw.extend_from_slice(&r.to_le_bytes());
            }
            raw
        };

        let extremes = [
            (i16::MIN, i16::MIN),
            (i16::MAX, i16::MAX),
            (i16::MIN, i16::MAX),
            (i16::MAX, i16::MIN),
            (0, 0),
            (-1, 0),
            (1, 0),
            (-1, 1),
            (i16::MIN, 0),
            (0, i16::MAX),
            (12_345, -23_456),
        ];
        let ext_raw = pack_pairs(&extremes);
        let mut ext_out = Vec::with_capacity(extremes.len());
        decode_pcm16_stereo_chunk(&ext_raw, &mut ext_out);
        assert_f32_bits_eq(&ext_out, &pcm16_stereo_scalar_ref(&ext_raw), "extremes");

        let mut lengths = Vec::new();
        for full_blocks in 0_usize..=2 {
            for rem_vecs in 0_usize..=3 {
                for tail in [0_usize, 1, 7] {
                    lengths.push(full_blocks * 32 + rem_vecs * 8 + tail);
                }
            }
        }
        lengths.extend_from_slice(&[255, 256, 257, 264, 511, 512, 513]);
        for frames in lengths {
            let pairs: Vec<(i16, i16)> = (0..frames)
                .map(|i| {
                    if i < extremes.len() {
                        extremes[(i + frames) % extremes.len()]
                    } else {
                        (next_i16(), next_i16())
                    }
                })
                .collect();
            let base_raw = pack_pairs(&pairs);
            let expected = pcm16_stereo_scalar_ref(&base_raw);
            for extra_bytes in 0..=3_usize {
                let mut raw = base_raw.clone();
                raw.extend_from_slice(&[0xab, 0xcd, 0xef][..extra_bytes]);
                let mut out = Vec::with_capacity(frames);
                decode_pcm16_stereo_chunk(&raw, &mut out);
                assert_f32_bits_eq(
                    &out,
                    &expected,
                    &format!("frames={frames} extra={extra_bytes}"),
                );
            }
        }
    }

    fn capacity_after_reserve(mut v: Vec<f32>, n: usize) -> usize {
        v.reserve(n);
        v.capacity()
    }

    #[test]
    fn pcm16_stereo_chunk_reuses_output_vec_and_dispatches_expected_road() {
        let make_raw = |frames: usize, seed: i16| -> Vec<u8> {
            let mut raw = Vec::with_capacity(frames * 4);
            for i in 0..frames {
                let l = seed.wrapping_add((i as i16).wrapping_mul(113));
                let r = (!seed).wrapping_sub((i as i16).wrapping_mul(71));
                raw.extend_from_slice(&l.to_le_bytes());
                raw.extend_from_slice(&r.to_le_bytes());
            }
            raw
        };

        let expect_avx2 = {
            #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
            {
                std::arch::is_x86_feature_detected!("avx2")
            }
            #[cfg(not(all(target_arch = "x86_64", not(target_feature = "avx2"))))]
            {
                false
            }
        };

        let long_raw = make_raw(513, 1_234);
        let mut reused_out = Vec::with_capacity(513);
        let ptr_before = reused_out.as_ptr();
        let cap_before = reused_out.capacity();

        let c0 = PCM16_STEREO_AVX2_CALLS.with(std::cell::Cell::get);
        decode_pcm16_stereo_chunk(&long_raw, &mut reused_out);
        assert_f32_bits_eq(
            &reused_out,
            &pcm16_stereo_scalar_ref(&long_raw),
            "reused long 513",
        );

        let mut calls = 1_usize;
        for (frames, seed) in [(259_usize, -4_321_i16), (264, 9_876), (7, -11), (1, 30_000)] {
            reused_out.clear();
            let raw = make_raw(frames, seed);
            decode_pcm16_stereo_chunk(&raw, &mut reused_out);
            calls += 1;
            assert_eq!(reused_out.len(), frames, "reused len frames={frames}");
            assert_eq!(
                reused_out.as_ptr(),
                ptr_before,
                "reused Vec must not reallocate for frames={frames}"
            );
            assert_eq!(
                reused_out.capacity(),
                cap_before,
                "reused cap frames={frames}"
            );
            assert_f32_bits_eq(
                &reused_out,
                &pcm16_stereo_scalar_ref(&raw),
                &format!("reused short {frames}"),
            );
        }

        // Appending to a non-empty output preserves earlier samples with and without spare capacity.
        let append_raw = make_raw(53, -7_777);
        let append_expected = pcm16_stereo_scalar_ref(&append_raw);
        let prefix = [-0.75_f32, 0.25, 0.5];
        for (cap, label) in [
            (prefix.len(), "append_grow_no_spare"),
            (prefix.len() + 32, "append_grow_short_spare"),
            (prefix.len() + 64, "append_spare"),
        ] {
            let mut out = Vec::with_capacity(cap);
            out.extend_from_slice(&prefix);
            let p0 = out.as_ptr();
            decode_pcm16_stereo_chunk(&append_raw, &mut out);
            calls += 1;
            if cap >= prefix.len() + 53 {
                assert_eq!(out.as_ptr(), p0, "{label}: spare capacity must not realloc");
            }
            assert_f32_bits_eq(&out[..prefix.len()], &prefix, &format!("{label} prefix"));
            assert_f32_bits_eq(&out[prefix.len()..], &append_expected, label);
        }

        let unres_raw = make_raw(1_000, 77);
        let mut unres_out = Vec::new();
        decode_pcm16_stereo_chunk(&unres_raw, &mut unres_out);
        calls += 1;
        assert_eq!(
            unres_out.capacity(),
            capacity_after_reserve(Vec::new(), 1_000),
            "upfront reserve capacity"
        );
        assert_f32_bits_eq(
            &unres_out,
            &pcm16_stereo_scalar_ref(&unres_raw),
            "unreserved 1000",
        );

        let c1 = PCM16_STEREO_AVX2_CALLS.with(std::cell::Cell::get);
        assert_eq!(
            c1 - c0,
            if expect_avx2 { calls } else { 0 },
            "AVX2 road dispatch count mismatch"
        );
    }

    #[test]
    fn parse_audio_process_timeout_falls_back_on_overflow_and_non_positive_values() {
        for raw in [
            "1e30",
            "1e308",
            "18446744073709551616",
            "NaN",
            "inf",
            "+inf",
            "-inf",
            "-1.0",
            "0",
            "0.0",
            "-0.0",
            "1e-12",
            "",
            "abc",
        ] {
            assert_eq!(
                parse_audio_process_timeout(raw),
                DEFAULT_AUDIO_PROCESS_TIMEOUT,
                "{raw:?}"
            );
        }

        for (raw, expected) in [
            ("1e-9", Duration::from_nanos(1)),
            ("1.5", Duration::from_millis(1_500)),
            ("30", Duration::from_secs(30)),
            ("45.25", Duration::from_millis(45_250)),
        ] {
            assert_eq!(parse_audio_process_timeout(raw), expected, "{raw:?}");
        }
    }
}
