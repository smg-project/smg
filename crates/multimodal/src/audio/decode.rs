//! Audio decode helpers shared by model-specific audio preprocessors.
//!
//! The default path mirrors SMG video decode: use an in-process decoder first,
//! then fall back to an external FFmpeg binary for difficult containers/codecs.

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

/// The highest sample rate a header is believed: the rate at which one second
/// of mono `f32` fills the decoded-size cap (`DEFAULT_AUDIO_MAX_DECODED_BYTES`
/// over the sample size, 67 108 864 Hz), so a longer clip at a higher rate is
/// over the cap anyway. Nothing real is stored within two decades of it: PCM
/// tops out at 768 kHz, and the external decoder renders DSD at 352.8 kHz
/// (DSD64) to 5.6 MHz (DSD1024); one flipped bit in a WAV's rate field (8 kHz
/// read as 2 147 491 648 Hz) is 32 times past it. A header above the bound is
/// a corrupt field, refused before a decoder is built; the cost of a rate
/// below it is bounded by the cap on the decode and by the resampler's own
/// kernel bound (`transforms::MAX_RESAMPLE_KERNEL_LEN`) on the resample. Both
/// decoders read the bound here, the in-process one from the container's
/// codec parameters and from its decoded buffers, the external one from its
/// probe, so it lives in one place.
const MAX_AUDIO_SAMPLE_RATE_HZ: usize = DEFAULT_AUDIO_MAX_DECODED_BYTES / size_of::<f32>();

#[derive(Debug, Clone, PartialEq)]
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub sample_rate: usize,
}

/// Caps on what one clip may decode to, both checked while it decodes, so a
/// clip over either is refused before its samples are held; `None` is no
/// cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioDecodeLimits {
    /// Bytes of the decoded mono `f32` samples; the in-process decoder also
    /// holds one packet's interleaved samples, before the downmix, to it.
    pub max_decoded_bytes: Option<usize>,
    /// Length of the decoded clip: its samples over its sample rate.
    pub max_duration: Option<Duration>,
}

impl Default for AudioDecodeLimits {
    /// `SMG_AUDIO_MAX_DECODED_BYTES` (256 MiB without it) and no cap on the
    /// length.
    fn default() -> Self {
        Self {
            max_decoded_bytes: Some(audio_max_decoded_bytes()),
            max_duration: None,
        }
    }
}

impl AudioDecodeLimits {
    /// The most bytes a decoder may build from what a header states (its
    /// packet buffer, its codebook tables) before a packet is read. The
    /// decoder takes those bytes infallibly and the clip's size does not bound
    /// them, so with no decoded-size cap the default one holds them.
    fn max_stated_bytes(self) -> usize {
        self.max_decoded_bytes
            .unwrap_or(DEFAULT_AUDIO_MAX_DECODED_BYTES)
    }

    /// The most bytes of mono `f32` samples a clip at `sample_rate` may decode
    /// to: the tighter of the two caps.
    fn max_output_bytes(self, sample_rate: usize) -> Option<usize> {
        let by_length = self
            .max_duration
            .map(|limit| samples_within(limit, sample_rate).saturating_mul(size_of::<f32>()));
        self.max_decoded_bytes.into_iter().chain(by_length).min()
    }

    /// Refuses `samples` decoded at `sample_rate` when they run past the
    /// length cap.
    fn ensure_duration(self, samples: usize, sample_rate: usize) -> Result<(), TransformError> {
        match self.max_duration {
            Some(limit) if samples > samples_within(limit, sample_rate) => {
                Err(TransformError::DecodedTooLong {
                    samples,
                    sample_rate,
                    limit,
                })
            }
            _ => Ok(()),
        }
    }
}

/// The samples `limit` holds at `sample_rate`: the rate times the length,
/// rounded down.
fn samples_within(limit: Duration, sample_rate: usize) -> usize {
    let samples = limit.as_nanos() * sample_rate as u128 / 1_000_000_000;
    usize::try_from(samples).unwrap_or(usize::MAX)
}

/// The clip as mono `f32` samples under the default caps
/// ([`AudioDecodeLimits::default`]); see [`decode_audio_mono_f32_with_limits`].
pub async fn decode_audio_mono_f32(bytes: Bytes) -> Result<DecodedAudio, MediaConnectorError> {
    decode_audio_mono_f32_with_limits(bytes, AudioDecodeLimits::default()).await
}

/// The clip as mono `f32` samples, by the in-process decoder first and the
/// external one when it fails, held to `limits`. The clip's buffer is handed over, never
/// copied: the in-process decoder's cursor reads it as it is, and the
/// external decoder's scratch file is written from it. What a decoder says about the clip is the
/// media's fault ([`MediaConnectorError::AudioDecode`]); this process's own
/// scratch file, pipe or task, and a decoder it cannot start, are its own
/// (see [`MediaConnectorError::fault`]).
pub async fn decode_audio_mono_f32_with_limits(
    bytes: Bytes,
    limits: AudioDecodeLimits,
) -> Result<DecodedAudio, MediaConnectorError> {
    match audio_decode_backend_override() {
        Some("symphonia") => decode_audio_with_symphonia_blocking(bytes, limits).await,
        Some("ffmpeg") => decode_audio_with_ffmpeg(bytes, limits).await,
        Some(backend) => Err(MediaConnectorError::decoder_unavailable(format!(
            "unsupported SMG_AUDIO_DECODE_BACKEND={backend}; expected auto, symphonia, or ffmpeg"
        ))),
        None => match decode_audio_with_symphonia_blocking(bytes.clone(), limits).await {
            Ok(decoded) => Ok(decoded),
            // A clip past the length cap is refused for what it is: the
            // external decoder would reach the same length or, taking the
            // container's first audio stream, decode another track.
            Err(refused @ MediaConnectorError::DecodedTooLong { .. }) => Err(refused),
            Err(symphonia_error) => {
                debug!(
                    error = %symphonia_error,
                    "smg_mm_timing audio_decode_auto_symphonia_fallback"
                );
                decode_audio_with_ffmpeg(bytes, limits).await.map_err(|ffmpeg_error| {
                    let message = format!(
                        "Symphonia audio decode failed: {symphonia_error}; ffmpeg fallback failed: {ffmpeg_error}"
                    );
                    MediaConnectorError::fallback_failed(
                        symphonia_error,
                        ffmpeg_error,
                        message,
                        MediaConnectorError::AudioDecode,
                    )
                })
            }
        },
    }
}

async fn decode_audio_with_symphonia_blocking(
    bytes: Bytes,
    limits: AudioDecodeLimits,
) -> Result<DecodedAudio, MediaConnectorError> {
    task::spawn_blocking(move || {
        decode_audio_mono_f32_symphonia_with_limits(bytes, limits, audio_process_timeout())
    })
    .await
    .map_err(MediaConnectorError::Blocking)?
    .map_err(audio_decode)
}

/// What a decoder said about the clip: the media's fault; a clip over the decoded-size or
/// length cap is the size refusal, told apart from a decode failure by its code. Storage the
/// allocator refuses to the decoded samples is this process's own, as its scratch file is.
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
        TransformError::DecodedTooLong {
            samples,
            sample_rate,
            limit,
        } => MediaConnectorError::DecodedTooLong {
            media: "audio",
            samples,
            sample_rate,
            limit,
        },
        TransformError::ReserveRefused(message) => out_of_memory(message),
        other => MediaConnectorError::AudioDecode(other.to_string()),
    }
}

#[cfg(test)]
fn decode_audio_mono_f32_symphonia(bytes: Bytes) -> Result<DecodedAudio, TransformError> {
    decode_audio_mono_f32_symphonia_with_limits(
        bytes,
        AudioDecodeLimits::default(),
        audio_process_timeout(),
    )
}

fn decode_audio_mono_f32_symphonia_with_limits(
    bytes: Bytes,
    limits: AudioDecodeLimits,
    timeout: Duration,
) -> Result<DecodedAudio, TransformError> {
    let started = Instant::now();
    let mut hint = Hint::new();
    if let Some(ext) = audio_extension_hint(&bytes) {
        hint.with_extension(ext);
    }

    // The clip's own buffer is the media source; nothing is copied before the first packet.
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
    ensure_vorbis_tables_within(audio_params, limits.max_stated_bytes())?;
    // The header's rate is held to the bound before a decoder is built; a
    // container that states none is judged by its first decoded buffer.
    let mut sample_rate = audio_params.sample_rate.map(|rate| rate as usize);
    if let Some(rate) = sample_rate {
        ensure_sample_rate_within_bounds(rate)?;
    }
    // A decoder sizes its buffer by the largest packet the track states and
    // builds it before the first packet is read: that buffer is held to the
    // decoded-size cap before the decoder is built.
    if let Some(frames) = audio_params.max_frames_per_packet {
        let channels = audio_params
            .channels
            .as_ref()
            .map_or(1, |channels| channels.count());
        let packet_bytes = usize::try_from(frames)
            .unwrap_or(usize::MAX)
            .saturating_mul(channels)
            .saturating_mul(size_of::<f32>());
        ensure_decoded_byte_limit(packet_bytes, Some(limits.max_stated_bytes()))?;
    }
    let reserved_samples = stated_samples_bound(
        track.num_frames,
        audio_params,
        clip_bytes,
        sample_rate
            .map_or(limits.max_decoded_bytes, |rate| {
                limits.max_output_bytes(rate)
            })
            .unwrap_or(usize::MAX),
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
        let additional_samples = interleaved_samples / channels;
        // The length cap answers first: its refusal is final, where the
        // external decoder has a try at a clip past the decoded-size cap.
        limits.ensure_duration(mono.len().saturating_add(additional_samples), rate)?;
        ensure_decoded_sample_limit(0, interleaved_samples, limits.max_decoded_bytes)?;
        ensure_decoded_sample_limit(mono.len(), additional_samples, limits.max_decoded_bytes)?;
        mono.try_reserve(additional_samples).map_err(|error| {
            reserve_refused(
                format_args!("failed to reserve {additional_samples} decoded audio samples"),
                error,
            )
        })?;
        if channels == 1 {
            // One channel is the mono clip itself: copied straight into place.
            let start = mono.len();
            mono.resize(start + additional_samples, 0.0);
            audio_buf.copy_to_slice_interleaved(&mut mono[start..]);
        } else {
            interleaved.resize(interleaved_samples, 0.0);
            audio_buf.copy_to_slice_interleaved(&mut interleaved);
            mix_to_mono(&mut mono, &interleaved, channels);
        }
    }

    let sample_rate = sample_rate.ok_or_else(|| {
        TransformError::ShapeError("decoded audio is missing sample rate".to_string())
    })?;
    finish_decoded_audio(mono, sample_rate)
}

/// Appends the mean of each frame of `interleaved` to `mono`, in one pass. Two
/// channels take their halved sum, the value the sum over the count gives
/// (one half is exact, so both forms round the same quotient); a frame of
/// more channels divides its sum by the count.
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

async fn decode_audio_with_ffmpeg(
    bytes: Bytes,
    limits: AudioDecodeLimits,
) -> Result<DecodedAudio, MediaConnectorError> {
    let input_file = write_temp_audio_file_async(bytes).await?;
    let sample_rate = probe_audio_sample_rate(input_file.path()).await?;
    let output_cap = limits.max_output_bytes(sample_rate);

    let mut command = ffmpeg_input_command(
        &["-hide_banner", "-loglevel", "error", "-nostdin"],
        input_file.path(),
    );
    command.args(["-map", "0:a:0", "-vn", "-ac", "1"]);
    if let Some(output_cap) = output_cap {
        // Ask FFmpeg for one sample beyond our limit so a longer stream is
        // distinguishable from a valid stream whose size is exactly the limit.
        let output_limit = output_cap.saturating_add(size_of::<f32>()).to_string();
        command.args(["-fs", &output_limit]);
    }
    command.args(["-f", "f32le", "-sample_fmt", "flt", "pipe:1"]);
    let ensure_decoded_within = |bytes: usize| {
        limits
            .ensure_duration(bytes / size_of::<f32>(), sample_rate)
            .and_then(|()| ensure_decoded_byte_limit(bytes, limits.max_decoded_bytes))
            .map_err(audio_decode)
    };
    let pcm_limit = output_cap.map_or(usize::MAX, |cap| cap.saturating_add(size_of::<f32>()));
    let output =
        run_audio_command_checked(command, "ffmpeg", pcm_limit, ensure_decoded_within).await?;
    ensure_decoded_within(output.stdout.len())?;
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

/// The mono samples reserved before the first packet: the frame count the track
/// states, held to what `clip_bytes` carry at the coded width and to
/// `max_decoded_bytes`. A track that states no coded width or no channel count
/// (a compressed codec) reserves none and grows as it decodes.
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
    max_decoded_bytes: Option<usize>,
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
    max_decoded_bytes: Option<usize>,
) -> Result<(), TransformError> {
    ensure_audio_byte_limit("decoded", decoded_bytes, max_decoded_bytes)
}

/// Refuses `bytes` of audio over `max_bytes` (`None` is no cap), naming the
/// `stage` it measured (`"decoded"` or `"resampled"`).
pub(super) fn ensure_audio_byte_limit(
    stage: &'static str,
    bytes: usize,
    max_bytes: Option<usize>,
) -> Result<(), TransformError> {
    if let Some(max_bytes) = max_bytes.filter(|&max_bytes| bytes > max_bytes) {
        return Err(TransformError::DecodedTooLarge {
            stage,
            bytes,
            limit: max_bytes,
            knob: "SMG_AUDIO_MAX_DECODED_BYTES",
        });
    }
    Ok(())
}

/// Holds to `max_decoded_bytes` the tables a Vorbis decoder builds from the
/// codebooks of its setup header when it is made, before the first packet is
/// read, and refuses a codebook of codewords of a length the decoder does not
/// take.
/// A header that does not reach its codebooks is left to the decoder.
fn ensure_vorbis_tables_within(
    params: &AudioCodecParameters,
    max_decoded_bytes: usize,
) -> Result<(), TransformError> {
    if params.codec != CODEC_ID_VORBIS {
        return Ok(());
    }
    match params.extra_data.as_deref().and_then(vorbis_table_bytes) {
        Some(Ok(bytes)) => ensure_decoded_byte_limit(bytes, Some(max_decoded_bytes)),
        Some(Err(length)) => Err(TransformError::ShapeError(format!(
            "Vorbis codebook has codewords of {length} bits; the decoder takes 1 to 32"
        ))),
        None => Ok(()),
    }
}

/// The bytes of the tables the Vorbis setup header in `extra_data` makes the
/// decoder build, codebook by codebook, or the length of the first codeword
/// the decoder does not take (see [`codebook_table_bytes`]). The decoder keeps
/// every table it builds until a codebook does not read; the sum stops at the
/// first codebook whose fields do not read. The extra data is the
/// identification header followed by the setup header, or the three headers
/// in Xiph lacing.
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

/// The bytes the decoder builds for the codebook at the front of `bits`: the
/// codeword table of its used entries and its lookup table, where it carries
/// one; `Err` with the length where a run of entries stands at a length the
/// decoder does not take (a byte, as it stores a length, outside 1 to 32, the
/// lengths its own table holds); or `None` where a field the walk reads (the
/// sync, the bounds, the lengths, the lookup type) does not read. Past that
/// bound, the walk does not check that the lengths form a code the decoder
/// takes.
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
    // The codewords of each length, as the decoder stores a length (a byte).
    let mut lengths = [0_u32; 256];
    if bits.read(1)? == 1 {
        // Lengths in order: a length, then runs of entries, one a length.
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
    // The least value and the step, the bits a value and the sequence flag.
    bits.read(32)?;
    bits.read(32)?;
    let value_bits = bits.read(4)? + 1;
    bits.read(1)?;
    bits.skip(u64::from(values) * u64::from(value_bits))?;
    Some(Ok(bytes.saturating_add(
        entries as usize * dimensions as usize * size_of::<f32>(),
    )))
}

/// The bytes of the codeword table the decoder builds for a codebook with
/// `lengths[n]` used entries of `n` bits: blocks of `b` bits (the longest
/// codeword, held to 4 to 8) of 2^b entries of 8 bytes, one at the root and
/// one for every distinct prefix of a multiple of `b` bits that a longer
/// codeword passes through. In the complete code the decoder takes, the
/// prefixes of `d` bits number the sum of 2^(d - n) over codewords longer
/// than `d`; a length past 32 is no codeword the decoder takes. The decoder
/// grows the table block after block on one vector and keeps it as grown, and
/// a growth at most doubles what the vector holds, so a table past its root
/// block counts twice its entries; the root block alone is one exact
/// allocation and counts as it is.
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

/// One Xiph lacing size from the front of `bytes`, and what follows it.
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

/// Bits read from the least significant end of each byte first, as a Vorbis
/// header packs them.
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

/// The sample rate a header or a probe states, held to the bound: none (0 Hz)
/// is a clip with no duration, above `MAX_AUDIO_SAMPLE_RATE_HZ` a corrupt
/// field; either is refused before any sample is decoded or resampled.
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
    let output =
        run_audio_command_checked(command, "ffprobe", VIDEO_COMMAND_TEXT_BYTES, |_| Ok(())).await?;
    parse_probed_sample_rate(&String::from_utf8_lossy(&output.stdout)).map_err(audio_decode)
}

/// The sample rate the external probe printed (the stream's, one number on a
/// line of its own), held to the same bound as a header the in-process
/// decoder reads: the external decoder never runs for a rate that is refused.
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

/// The scratch file the external decoder reads `bytes` from, in `dir`. Its
/// I/O is this process's own ([`MediaConnectorError::DecodeIo`]): the bytes
/// have arrived by now, and a directory that is full or not writable is not
/// the media's fault.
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

/// Runs a decoder command to completion under the audio process timeout. A
/// decoder this process cannot start (not installed, not executable) is this
/// process's ([`MediaConnectorError::DecoderUnavailable`]), reported in the
/// operator's terms, and so is the command's own I/O (a pipe that breaks:
/// [`MediaConnectorError::DecodeIo`]); only what the decoder says about the
/// clip, and a decode that runs out of its time, is the media's. Standard
/// output is read to `stdout_limit`, the bound of the caller (a decode its
/// decoded caps and a sample past them, a probe the text bound of the
/// video probes); one byte more ends the run, refused as over the decoded
/// caps where `ensure_decoded_within` refuses it and as over the bound of the
/// caller otherwise. Of the diagnostics, what [`read_decoder_text`] keeps is
/// kept.
async fn run_audio_command_output(
    mut command: Command,
    program: &'static str,
    stdout_limit: usize,
    ensure_decoded_within: impl FnOnce(usize) -> Result<(), MediaConnectorError>,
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
                ensure_decoded_within(stdout.len())?;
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

/// [`run_audio_command_output`] for a command whose exit status is the
/// decoder's verdict on the clip: a failure is the media's
/// ([`MediaConnectorError::AudioDecode`]) and reads
/// [`external_decode_failed`]; the decoder's stderr goes to a debug line.
async fn run_audio_command_checked(
    command: Command,
    program: &'static str,
    stdout_limit: usize,
    ensure_decoded_within: impl FnOnce(usize) -> Result<(), MediaConnectorError>,
) -> Result<Output, MediaConnectorError> {
    let output =
        run_audio_command_output(command, program, stdout_limit, ensure_decoded_within).await?;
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

fn audio_decode_backend_override() -> Option<&'static str> {
    static BACKEND: OnceLock<Option<String>> = OnceLock::new();
    BACKEND
        .get_or_init(|| {
            std::env::var("SMG_AUDIO_DECODE_BACKEND")
                .ok()
                .map(|value| value.trim().to_ascii_lowercase())
                .filter(|value| !value.is_empty() && value != "auto")
        })
        .as_deref()
}

fn audio_process_timeout() -> Duration {
    *AUDIO_PROCESS_TIMEOUT.get_or_init(|| {
        std::env::var("SMG_AUDIO_PROCESS_TIMEOUT_SECS")
            .ok()
            .and_then(|value| value.parse::<f64>().ok())
            .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
            .map(Duration::from_secs_f64)
            .unwrap_or(DEFAULT_AUDIO_PROCESS_TIMEOUT)
    })
}

fn audio_max_decoded_bytes() -> usize {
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
    use crate::{
        error::{MediaErrorCode, MediaFault},
        test_support::video_tools_available,
    };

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

    /// A 32-bit float WAV (format 3) of interleaved `samples`.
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

    #[test]
    fn a_stated_frame_count_is_held_to_the_clip_bytes_and_the_decoded_bound() {
        use symphonia::core::audio::Channels;

        let mut pcm = AudioCodecParameters::new();
        pcm.with_bits_per_coded_sample(16)
            .with_channels(Channels::Discrete(2));
        // 4,000 bytes of 16-bit stereo carry 1,000 frames.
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
        let limits = AudioDecodeLimits {
            max_decoded_bytes: Some(1_152 * size_of::<f32>()),
            max_duration: None,
        };
        let error = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(wav),
            limits,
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
        // The size refusal keeps its code through the decoder's mapping, on the symphonia path
        // here and on the ffmpeg path, which maps its own check the same way.
        let refused = audio_decode(error);
        assert_eq!(refused.code(), MediaErrorCode::TooLarge);
        assert_eq!(
            refused.to_string(),
            "decoded audio payload would be 4612 bytes, exceeding SMG_AUDIO_MAX_DECODED_BYTES=4608"
        );
    }

    /// A CAF clip of one channel of 16-bit PCM holding one sample, whose
    /// description states `frames_per_packet` frames a packet.
    fn caf_i16_mono(frames_per_packet: u32, sample: i16) -> Vec<u8> {
        let mut caf = b"caff".to_vec();
        caf.extend_from_slice(&1_u16.to_be_bytes());
        caf.extend_from_slice(&0_u16.to_be_bytes());
        caf.extend_from_slice(b"desc");
        caf.extend_from_slice(&32_i64.to_be_bytes());
        caf.extend_from_slice(&16_000.0_f64.to_be_bytes());
        caf.extend_from_slice(b"lpcm");
        // Integer samples, big endian; two bytes a packet.
        caf.extend_from_slice(&0_u32.to_be_bytes());
        caf.extend_from_slice(&2_u32.to_be_bytes());
        caf.extend_from_slice(&frames_per_packet.to_be_bytes());
        // One channel of 16 bits.
        caf.extend_from_slice(&1_u32.to_be_bytes());
        caf.extend_from_slice(&16_u32.to_be_bytes());
        caf.extend_from_slice(b"data");
        caf.extend_from_slice(&6_i64.to_be_bytes());
        // No edits, then the sample.
        caf.extend_from_slice(&0_u32.to_be_bytes());
        caf.extend_from_slice(&sample.to_be_bytes());
        caf
    }

    /// A track that states its largest packet has the decoder build a buffer
    /// of that many frames before the first packet is read. A packet past the
    /// decoded-size cap is the size refusal before the decoder is built; the
    /// same clip stating a packet the cap holds decodes its one sample. With
    /// no cap the default one holds what the header states.
    #[test]
    fn a_stated_packet_past_the_decoded_cap_is_refused_before_the_decoder_is_built() {
        let cap = AudioDecodeLimits {
            max_decoded_bytes: Some(256 * size_of::<f32>()),
            max_duration: None,
        };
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

        let error = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(caf_i16_mono(u32::MAX, 1)),
            AudioDecodeLimits {
                max_decoded_bytes: None,
                max_duration: None,
            },
            Duration::from_secs(1),
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                TransformError::DecodedTooLarge {
                    limit: DEFAULT_AUDIO_MAX_DECODED_BYTES,
                    ..
                }
            ),
            "{error}"
        );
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

    /// The length cap holds a clip to the rate times the cap: one that fits
    /// it exactly decodes, one a sample past it is refused while it decodes,
    /// with no cap on the bytes, as the size refusal the decoded-size cap's
    /// is.
    #[test]
    fn symphonia_enforces_the_length_cap() {
        // At 16 kHz a millisecond holds 16 samples.
        let limits = AudioDecodeLimits {
            max_decoded_bytes: None,
            max_duration: Some(Duration::from_millis(1)),
        };
        let fits = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(wav_i16_mono(16_000, &[0; 16])),
            limits,
            Duration::from_secs(1),
        )
        .expect("a clip as long as the cap");
        assert_eq!(fits.samples.len(), 16);

        let error = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(wav_i16_mono(16_000, &[0; 17])),
            limits,
            Duration::from_secs(1),
        )
        .unwrap_err();
        assert!(
            matches!(
                error,
                TransformError::DecodedTooLong {
                    samples: 17,
                    sample_rate: 16_000,
                    ..
                }
            ),
            "{error}"
        );
        let refused = audio_decode(error);
        assert_eq!(refused.code(), MediaErrorCode::TooLarge);
        assert_eq!(refused.fault(), MediaFault::Client);
        assert_eq!(
            refused.to_string(),
            "decoded audio would run 17 samples at 16000 Hz, longer than the 0.001-second cap"
        );
    }

    /// The external decoder holds a clip to the same caps, the length cap at
    /// its probed rate, and stops writing soon past the tighter one; with
    /// neither cap it decodes the clip whole.
    #[tokio::test]
    async fn ffmpeg_enforces_the_length_and_byte_caps() {
        if !video_tools_available() {
            return;
        }
        // Four seconds at 16 kHz, so FFmpeg writes the samples in many
        // packets and stops soon after the bound it is given.
        let total = 64_000;
        let clip = Bytes::from(wav_i16_mono(16_000, &vec![0; total]));
        let length_capped = AudioDecodeLimits {
            max_decoded_bytes: None,
            max_duration: Some(Duration::from_millis(1)),
        };
        let error = decode_audio_with_ffmpeg(clip.clone(), length_capped)
            .await
            .expect_err("a clip past the length cap");
        assert!(
            matches!(
                error,
                MediaConnectorError::DecodedTooLong {
                    samples,
                    sample_rate: 16_000,
                    ..
                } if samples < total
            ),
            "{error}"
        );

        let byte_capped = AudioDecodeLimits {
            max_decoded_bytes: Some(16 * size_of::<f32>()),
            max_duration: None,
        };
        let error = decode_audio_with_ffmpeg(clip.clone(), byte_capped)
            .await
            .expect_err("a clip past the byte cap");
        assert!(
            matches!(
                error,
                MediaConnectorError::DecodedTooLarge { bytes, limit: 64, .. }
                    if bytes < total * size_of::<f32>()
            ),
            "{error}"
        );

        let uncapped = AudioDecodeLimits {
            max_decoded_bytes: None,
            max_duration: None,
        };
        let decoded = decode_audio_with_ffmpeg(clip, uncapped)
            .await
            .expect("a clip with no cap");
        assert_eq!(decoded.samples.len(), total);
    }

    /// A clip the in-process decoder refuses for its length is not handed to
    /// the external one, which takes the container's first audio stream and
    /// so may decode another track. Here the in-process decoder takes the
    /// second track (two seconds, past a one-second cap), having no decoder
    /// for the first one's codec in this container, and the external one
    /// would take the first (a tenth of a second).
    #[tokio::test]
    async fn a_clip_past_the_length_cap_is_not_decoded_again() {
        if !video_tools_available() {
            return;
        }
        let dir = tempfile::tempdir().expect("a temp dir");
        let path = dir.path().join("two_tracks.mka");
        let tone = |seconds| format!("sine=frequency=440:sample_rate=16000:duration={seconds}");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-f",
                "lavfi",
                "-i",
            ])
            .arg(tone(0.1))
            .args(["-f", "lavfi", "-i"])
            .arg(tone(2.0))
            .args([
                "-map",
                "0:a",
                "-map",
                "1:a",
                "-c:a:0",
                "pcm_u8",
                "-c:a:1",
                "pcm_s16le",
            ])
            .args(["-disposition:a:0", "0", "-disposition:a:1", "default"])
            .arg(&path)
            .status()
            .expect("ffmpeg runs");
        assert!(status.success(), "ffmpeg wrote the clip");
        let clip = Bytes::from(std::fs::read(&path).expect("the clip"));
        // With and without a decoded-size cap the same second fills.
        for max_decoded_bytes in [None, Some(16_000 * size_of::<f32>())] {
            let limits = AudioDecodeLimits {
                max_decoded_bytes,
                max_duration: Some(Duration::from_secs(1)),
            };
            let error = decode_audio_mono_f32_with_limits(clip.clone(), limits)
                .await
                .expect_err("the default track is past the cap");
            assert!(
                matches!(error, MediaConnectorError::DecodedTooLong { .. }),
                "{error}"
            );
        }
    }

    #[test]
    fn symphonia_enforces_decode_deadline() {
        let wav = wav_i16_mono(16_000, &[0]);
        let error = decode_audio_mono_f32_symphonia_with_limits(
            Bytes::from(wav),
            AudioDecodeLimits {
                max_decoded_bytes: None,
                max_duration: None,
            },
            Duration::ZERO,
        )
        .unwrap_err();

        assert!(error.to_string().contains("Symphonia timed out"));
    }

    /// A header whose rate field is corrupt (8 kHz with one bit flipped reads
    /// 2 147 491 648 Hz) is refused from the probed parameters, before a
    /// decoder is built: the rate would otherwise size a resampling kernel of
    /// 35 M coefficients per phase downstream, minutes of work for a clip that
    /// yields two samples. The same for a rate just past the bound; the rates
    /// real files carry (PCM to 768 kHz, DSD as the external decoder renders
    /// it) and the bound itself are decoded as they are. The refusal is the
    /// decoder's verdict on the clip: the request's fault, answered as an
    /// undecodable clip is.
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

    /// A header that claims 0 Hz is refused the same way, before the clip is
    /// decoded; it used to decode whole and fail in the frontend.
    #[test]
    fn a_header_rate_of_zero_is_refused_before_the_clip_is_decoded() {
        let error = decode_audio_mono_f32_symphonia(Bytes::from(wav_i16(0, 1, &[0; 480])))
            .expect_err("a 0 Hz header");
        assert!(
            matches!(&error, TransformError::ShapeError(message) if message.contains("0 Hz")),
            "{error}"
        );
    }

    /// A channel count the format cannot carry (none, or more than the
    /// container has positions for) is refused at the probe, before any
    /// sample is decoded.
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

    /// The external probe's rate is held to the same bound, so the external
    /// decoder never runs for a header the in-process one refuses: a rate of
    /// 0, one above the bound, or no whole number at all.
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

    /// A decoder this process cannot start is this process's fault, not the
    /// media's, whatever clip the request sent: the executable is not there,
    /// or is there but cannot be run. The operator's words stay on the error.
    #[tokio::test]
    async fn a_decoder_that_cannot_start_is_our_fault() {
        let dir = tempfile::tempdir().expect("a temp dir");
        let missing = dir.path().join("ffprobe");
        let error = run_audio_command_output(
            Command::new(&missing),
            "ffprobe",
            VIDEO_COMMAND_TEXT_BYTES,
            |_| Ok(()),
        )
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
            |_| Ok(()),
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

    /// A stand-in for a decoder that fails, built here: it writes
    /// `stderr_bytes` bytes of diagnostics and exits 1. No media and no
    /// decoder take part.
    #[cfg(unix)]
    fn failing_decoder(stderr_bytes: usize) -> Command {
        let script = format!("head -c {stderr_bytes} /dev/zero >&2; exit 1");
        let mut command = Command::new("sh");
        command.args(["-c", script.as_str()]);
        command
    }

    /// What a failed decoder writes is kept to the bound the video commands
    /// hold, and the client reads one sentence, none of that text.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_failed_decoder_text_is_bounded_and_not_answered() {
        let written = 2 * VIDEO_COMMAND_TEXT_BYTES;
        let output = run_audio_command_output(
            failing_decoder(written),
            "ffmpeg",
            VIDEO_COMMAND_TEXT_BYTES,
            |_| Ok(()),
        )
        .await
        .expect("the stand-in runs");
        assert!(!output.status.success());
        assert_eq!(output.stderr.len(), VIDEO_COMMAND_TEXT_BYTES);

        let error = run_audio_command_checked(
            failing_decoder(written),
            "ffprobe",
            VIDEO_COMMAND_TEXT_BYTES,
            |_| Ok(()),
        )
        .await
        .expect_err("a failed decode");
        assert!(
            matches!(&error, MediaConnectorError::AudioDecode(text) if *text == external_decode_failed("ffprobe")),
            "{error}"
        );
        assert_eq!(error.fault(), MediaFault::Client);
    }

    /// A probe answers a short text: one that writes past the text bound of
    /// the video probes is refused as over that bound, not by the size error
    /// of a decode, and its read ends there.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_probe_past_the_text_bound_is_refused_as_a_probe() {
        let script = format!("head -c {} /dev/zero", 2 * VIDEO_COMMAND_TEXT_BYTES);
        let mut probe = Command::new("sh");
        probe.args(["-c", script.as_str()]);
        let error =
            run_audio_command_output(probe, "ffprobe", VIDEO_COMMAND_TEXT_BYTES, |_| Ok(()))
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

    /// The scratch file the external decoder reads from is this process's
    /// own: in a directory that is not there (or not writable) the error is
    /// this process's fault, whatever bytes the request sent; the same bytes
    /// in a writable directory are written as they are.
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

    /// Bytes no decoder can read are the request's fault, whether the
    /// external decoder ran and said so or could not start at all: the
    /// in-process decoder's verdict stands when the fallback judged nothing.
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

    /// Bits packed from the least significant end of each byte, as a Vorbis
    /// header packs them.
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

    /// Vorbis extra data: the identification header, then a setup header of
    /// `codebooks` of 512 entries of 16 dimensions, each with the lookup type
    /// given, its lengths in order (one run) and one-bit values (512 entries
    /// of 16 dimensions take one value). The setup ends with the codebooks.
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

    /// The bytes the walk counts beside its lookup table for a codebook of
    /// [`vorbis_extra_data`]: a codeword table of one block of 2^4 entries.
    /// Its lengths (512 of one bit) form no code the decoder takes: the
    /// decoder refuses that codebook and builds no codeword table for it; the
    /// walk does not check the code.
    const PER_CODEBOOK: usize = 16 * 8;

    /// Vorbis extra data: the identification header, then a setup header of
    /// `count` codebooks that `codebooks` writes. The setup ends with them.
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

    /// The lookup tables a Vorbis setup header unpacks when its decoder is
    /// made are held to the decoded-size cap before that, in both forms of the
    /// extra data: two tables pass a cap that holds one and fit a cap that
    /// holds both; a codebook with no table adds nothing.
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

    /// The walk keeps the sum of the tables ahead of a codebook it does not
    /// read: two tables ahead of a codebook of a lookup type the decoder
    /// refuses pass a cap that holds one. A setup cut inside its first
    /// codebook holds no table; a header cut ahead of its codebooks is left to
    /// the decoder. The case pins the walk: the lengths of this fixture form
    /// no code the decoder takes, so the decoder itself stops at the first
    /// codebook, holding its lookup table alone.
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

    /// The codeword table the decoder builds for a codebook counts as the
    /// decoder keeps it: one codebook without a lookup table whose 512
    /// codewords take 9 bits builds a root block and a block for each 8-bit
    /// prefix, 2^8 entries each, grown on one vector that may hold twice
    /// those entries, and passes a cap that holds the table's entries alone.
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

    /// A codebook whose lengths in order leave 1 to 32 bits, as the decoder
    /// stores a length (a byte), is refused before the decoder is built,
    /// whatever the cap. After a first length of 32, runs of no entries up to
    /// a run of two leave two codewords of 33 bits, or of 0 bits where the
    /// length wraps to 256; where it wraps to 257, two codewords of 1 bit are a
    /// code the decoder takes, and the codebook passes.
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

    /// One Ogg page: the header type `flags` (2 opens a stream, 4 ends it),
    /// stream 1, granule 0, `packets` laced in order, and its CRC.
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

    /// The tables of a Vorbis setup are held to the decoded-size cap on the
    /// decode path: an Ogg clip of the three headers and one audio packet is
    /// refused for its two tables under a cap that holds one, before its
    /// decoder is built, and passes that check under a cap of two.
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
                AudioDecodeLimits {
                    max_decoded_bytes: Some(limit),
                    max_duration: None,
                },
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
}
