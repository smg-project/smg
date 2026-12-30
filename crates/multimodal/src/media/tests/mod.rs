mod base64_decoder;
mod client_file_input;
mod cut_jpeg;
mod decode_limit;
mod exif_orientation;
mod gif_indices;
mod hop_budget;
mod ico_png_entry;
mod jpeg_coefficients;
mod max_long_side_pixel;
mod named_containers;
mod opaque_composite;
mod plain_bmp;
mod plain_tiff;
mod png_profile;
mod pooled_general;
mod pooled_png;
mod seek_decode;
mod sixteen_bit_colour;
mod sixteen_bit_grey;
mod transparency;
mod video_decode_count;
mod video_decoder_gap;
mod video_frame_cap;
mod video_sampling;

use std::{
    collections::HashMap,
    io::Write as _,
    path::{Path, PathBuf},
    process::Command,
};

use super::ImageFetchConfig;
use crate::test_support::{http_client_builder, skip_for, video_tools_available};

/// `ffmpeg -h encoder=<name>` exits 0 for an unknown name too, so the check is that the help opens
/// with `Encoder <name> `.
fn have_encoder(encoder: &str) -> bool {
    let built = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-h"])
        .arg(format!("encoder={encoder}"))
        .output()
        .is_ok_and(|out| {
            out.status.success()
                && out
                    .stdout
                    .starts_with(format!("Encoder {encoder} ").as_bytes())
        });
    if !built {
        skip_for(&format!("this ffmpeg has no {encoder} encoder"));
    }
    built
}

fn write_clip(dir: &Path, codec: &[&str], rate: &str, seconds: u32, container: &str) -> PathBuf {
    let path = dir.join(format!(
        "clip_{}_{}_{seconds}.{container}",
        codec.concat(),
        rate.replace('/', "_")
    ));
    let encoded = Command::new("ffmpeg")
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
        ])
        .arg(format!("testsrc=size=64x48:rate={rate}:duration={seconds}"))
        .args(["-pix_fmt", "yuv420p", "-c:v"])
        .args(codec)
        .arg(&path)
        .output()
        .expect("ffmpeg runs");
    assert!(
        encoded.status.success(),
        "ffmpeg wrote {path:?}: {}",
        String::from_utf8_lossy(&encoded.stderr)
    );
    path
}

fn probe_report(path: &Path) -> ProbedVideoInfo {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration,duration_ts,time_base,r_frame_rate,avg_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .expect("ffprobe runs");
    assert!(output.status.success());
    parse_ffprobe_video_info(&output.stdout).expect("probe parses")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EditStart {
    FirstSample,
    CodecDelay,
}

fn edit_start(path: &Path) -> EditStart {
    let bytes = std::fs::read(path).expect("clip bytes");
    let (elst, _) = video_sampling::mp4_payload(&bytes, &[*b"moov", *b"trak", *b"edts", *b"elst"]);
    // After the version, flags and entry count: the first entry's duration,
    // then its start, both 32-bit in version 0 and 64-bit in version 1.
    let start = if bytes[elst] == 0 {
        i64::from(i32::from_be_bytes(
            bytes[elst + 12..elst + 16].try_into().unwrap(),
        ))
    } else {
        i64::from_be_bytes(bytes[elst + 16..elst + 24].try_into().unwrap())
    };
    let (stts, _) = video_sampling::mp4_payload(
        &bytes,
        &[*b"moov", *b"trak", *b"mdia", *b"minf", *b"stbl", *b"stts"],
    );
    let frame = i64::from(u32::from_be_bytes(
        bytes[stts + 12..stts + 16].try_into().unwrap(),
    ));
    match start {
        0 => EditStart::FirstSample,
        start if start > 0 && start % frame == 0 => EditStart::CodecDelay,
        start => panic!("{path:?} starts its edit list {start} ticks in, frames of {frame}"),
    }
}

#[test]
fn container_tables_agree_with_the_probe_tool() {
    use EditStart::{CodecDelay, FirstSample};
    if !video_tools_available() {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let cases: [(&[&str], &str, u32, &str, EditStart); 10] = [
        (&["mpeg4"], "24", 1, "mp4", FirstSample),
        (&["mpeg4"], "30000/1001", 2, "mp4", FirstSample),
        (&["mpeg4"], "25", 3, "mov", FirstSample),
        (&["mpeg4"], "60", 1, "mp4", FirstSample),
        (&["mpeg4"], "24000/1001", 2, "mp4", FirstSample),
        (&["mpeg4", "-bf", "2"], "24", 2, "mp4", CodecDelay),
        (&["mpeg4", "-bf", "2"], "30000/1001", 2, "mov", CodecDelay),
        (&["libx264"], "24", 2, "mp4", CodecDelay),
        (&["libx264"], "30000/1001", 2, "mov", CodecDelay),
        (&["libx265"], "25", 3, "mp4", CodecDelay),
    ];
    let mut built = HashMap::new();
    for (codec, rate, seconds, container, start) in cases {
        if !*built
            .entry(codec[0])
            .or_insert_with(|| have_encoder(codec[0]))
        {
            continue;
        }
        let case = format!("{}, {rate} fps, {seconds} s, {container}", codec.join(" "));
        let path = write_clip(dir.path(), codec, rate, seconds, container);
        assert_eq!(edit_start(&path), start, "{case}");
        let container_info = crate::mp4_metadata::read(&path)
            .expect("readable")
            .unwrap_or_else(|| panic!("{case}: not accepted by the container reader"));
        assert_eq!(
            super::probed_from_container(&container_info),
            probe_report(&path),
            "{case}"
        );
        assert_eq!(
            container_info.single_h264_track,
            codec[0] == "libx264",
            "{case}"
        );
    }
}

#[tokio::test]
async fn probe_video_metadata_carries_h264_sizing_hint_to_the_decode_command() {
    if !video_tools_available() || !have_encoder("libx264") {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let path = write_clip(dir.path(), &["libx264"], "24", 2, "mp4");
    let metadata = super::probe_video_metadata(&path)
        .await
        .expect("probe metadata");
    assert!(metadata.from_container);
    assert!(metadata.single_h264_track);
    let expected_pixels = u64::from(metadata.width)
        * u64::from(metadata.height)
        * metadata.total_frames.expect("frame count") as u64;
    assert_eq!(
        super::estimated_h264_decoded_pixels(Some(metadata), None),
        Some(expected_pixels)
    );
    let available = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let want_threads = if available == 1 { "1" } else { "2" };
    let frame_args =
        super::FfmpegFrameArgs::resampled("fps=1".to_string(), VideoFetchConfig::default());
    let cmd = super::ffmpeg_ppm_decode_command(&path, &frame_args, 1024, 1, metadata, None);
    let args: Vec<String> = cmd
        .as_std()
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let pos = args
        .iter()
        .position(|a| a == "-threads")
        .expect("-threads flag");
    assert_eq!(
        args[pos + 1],
        want_threads,
        "single-track H.264 clip must carry the sizing hint from probe_video_metadata into -threads"
    );
}

#[test]
fn the_codec_delay_changes_nothing_the_probe_reports() {
    if !video_tools_available() {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let pairs: [(&[&str], &[&str]); 2] = [
        (&["mpeg4", "-bf", "2"], &["mpeg4"]),
        (&["libx264"], &["libx264", "-bf", "0"]),
    ];
    for (delayed, control) in pairs {
        if !have_encoder(delayed[0]) {
            continue;
        }
        let delayed_clip = write_clip(dir.path(), delayed, "24", 2, "mp4");
        let control_clip = write_clip(dir.path(), control, "24", 2, "mp4");
        assert_eq!(
            edit_start(&delayed_clip),
            EditStart::CodecDelay,
            "{}",
            delayed.join(" ")
        );
        assert_eq!(
            edit_start(&control_clip),
            EditStart::FirstSample,
            "{}",
            control.join(" ")
        );
        assert_eq!(
            probe_report(&delayed_clip),
            probe_report(&control_clip),
            "{}",
            delayed.join(" ")
        );
    }
}

#[test]
fn a_shortened_edit_keeps_the_probe_process() {
    if !video_tools_available() || !have_encoder("mpeg4") {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let path = write_clip(dir.path(), &["mpeg4", "-bf", "2"], "24", 2, "mp4");
    assert_eq!(edit_start(&path), EditStart::CodecDelay);
    assert!(
        crate::mp4_metadata::read(&path)
            .expect("readable")
            .is_some(),
        "the whole clip is read from its tables"
    );
    let mut bytes = std::fs::read(&path).expect("clip bytes");
    let (elst, _) = video_sampling::mp4_payload(&bytes, &[*b"moov", *b"trak", *b"edts", *b"elst"]);
    // A version 0 list: the first entry's duration is in the movie's time scale, milliseconds as
    // ffmpeg writes it.
    assert_eq!(bytes[elst], 0);
    assert_eq!(&bytes[elst + 8..elst + 12], &2000u32.to_be_bytes());
    bytes[elst + 8..elst + 12].copy_from_slice(&1750u32.to_be_bytes());
    std::fs::write(&path, bytes).expect("clip rewritten");
    assert_eq!(probe_report(&path).duration_seconds, Some(1.75));
    assert_eq!(
        crate::mp4_metadata::read(&path).expect("readable"),
        None,
        "a shortened edit must keep the probe process"
    );
}

#[test]
fn frame_budget_applies_to_the_loader_style_sampler_only() {
    let loader = FrameSampling::UpTo { max_frames: 32 };
    assert_eq!(
        loader.with_frame_budget(Some(16)),
        FrameSampling::UpTo { max_frames: 16 }
    );
    assert_eq!(
        loader.with_frame_budget(Some(0)),
        FrameSampling::UpTo {
            max_frames: usize::MAX
        }
    );
    assert_eq!(loader.with_frame_budget(None), loader);
    assert_eq!(
        FrameSampling::Even.with_frame_budget(Some(16)),
        FrameSampling::Even
    );
    assert_eq!(
        FrameSampling::Interval.with_frame_budget(Some(16)),
        FrameSampling::Interval
    );
    let cfg = VideoFetchConfig {
        sampling: loader.with_frame_budget(Some(16)),
        ..VideoFetchConfig::default()
    };
    assert_eq!(super::sampled_frame_indices(50, 10.0, cfg).len(), 16);
    let cfg = VideoFetchConfig {
        sampling: loader.with_frame_budget(Some(0)),
        ..VideoFetchConfig::default()
    };
    assert_eq!(super::sampled_frame_indices(50, 10.0, cfg).len(), 50);
}

use bytes::Bytes;
use futures::stream;

use super::{
    checked_payload_length, collect_http_body_with_limit, decode_base64_with_limit,
    decoder_unavailable, effective_sample_fps, ensure_input_byte_limit,
    expected_sampled_frame_count, external_decode_failed, fallback_failed, fps_filter_for_metadata,
    is_video_budget_error, parse_ffmpeg_duration_seconds, parse_ffprobe_video_info,
    parse_ppm_stream, read_file_with_limit, run_video_command_checked, run_video_command_output,
    split_png_stream, video_metadata_from, video_temp_suffix, write_temp_video_file, FrameSampling,
    MediaConnector, MediaConnectorConfig, MediaConnectorError, MediaSource, ProbedVideoInfo,
    VideoFetchConfig, VideoMetadata, VIDEO_COMMAND_TEXT_BYTES,
};
use crate::error::MediaFault;

const TINY_PNG: &[u8] = &[
    137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 1, 0, 0, 0, 1, 8, 4, 0,
    0, 0, 181, 28, 12, 2, 0, 0, 0, 11, 73, 68, 65, 84, 120, 218, 99, 96, 96, 0, 0, 0, 3, 0, 1, 43,
    9, 141, 84, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
];

#[test]
fn a_base64_source_decodes_as_its_data_url() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let connector = connector_with_local_root(None);
    let data = STANDARD.encode(TINY_PNG);
    let data_url = format!("data:image/png;base64,{data}");
    let from_data_url = connector
        .fetch_data_url(&data_url, ImageFetchConfig::default())
        .expect("the data url decodes");
    let from_base64 = connector
        .fetch_base64(&data, ImageFetchConfig::default())
        .expect("the base64 text decodes");
    assert_eq!(from_base64.raw_bytes, from_data_url.raw_bytes);
    assert_eq!(from_base64.hash, from_data_url.hash);
    assert_eq!(from_base64.size(), from_data_url.size());
    assert!(matches!(from_base64.source, super::ImageSource::DataUrl));
}

#[test]
fn a_data_url_with_parameters_before_the_marker_decodes_the_same() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let connector = connector_with_local_root(None);
    let data = STANDARD.encode(TINY_PNG);
    let plain = connector
        .fetch_data_url(
            &format!("data:image/png;base64,{data}"),
            ImageFetchConfig::default(),
        )
        .expect("the plain header decodes");
    for header in [
        "data:image/png;charset=x;base64,",
        "data:image/png;charset=x;name=a.png;base64,",
    ] {
        let frame = connector
            .fetch_data_url(&format!("{header}{data}"), ImageFetchConfig::default())
            .expect(header);
        assert_eq!(frame.raw_bytes, plain.raw_bytes, "{header}");
        assert_eq!(frame.hash, plain.hash, "{header}");
    }
    let Err(error) = connector.fetch_data_url(
        &format!("data:image/png;base64;charset=x,{data}"),
        ImageFetchConfig::default(),
    ) else {
        panic!("the marker before a parameter is refused");
    };
    assert_eq!(
        error.to_string(),
        "data URL parse error: only base64 encoded data URLs are supported"
    );
}

#[tokio::test]
async fn image_reserves_base64_capacity_and_full_source_pixels() {
    use std::sync::{Arc, Mutex};

    use base64::{engine::general_purpose::STANDARD, Engine as _};

    let mut png = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(200, 100)
        .write_to(&mut png, image::ImageFormat::Png)
        .unwrap();
    let encoded = STANDARD.encode(png.get_ref());
    let charges = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&charges);
    let connector = connector_with_local_root(None).with_byte_reservation(move |bytes| {
        recorded.lock().unwrap().push(bytes);
        Ok(())
    });
    let frame = connector
        .fetch_image(
            MediaSource::DataUrl(format!("data:image/png;base64,{encoded}").into()),
            ImageFetchConfig {
                max_long_side_pixel: Some(56),
                ..ImageFetchConfig::default()
            },
        )
        .await
        .unwrap();

    assert_eq!(frame.size(), crate::ImageSize::new(56, 28));
    assert_eq!(
        *charges.lock().unwrap(),
        [
            encoded.len().div_ceil(4) * 3,
            3 * (200 * 100 + 56 * 28) + 200 * 12
        ]
    );
}

#[test]
fn splits_concatenated_png_stream() {
    let mut stream = Vec::new();
    stream.extend_from_slice(TINY_PNG);
    stream.extend_from_slice(TINY_PNG);

    let frames = match split_png_stream(&stream) {
        Ok(frames) => frames,
        Err(err) => panic!("split png stream failed: {err}"),
    };
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0], TINY_PNG);
    assert_eq!(frames[1], TINY_PNG);
}

#[test]
fn parses_ffmpeg_duration() {
    let stderr = "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'video.mp4':\n  Duration: 00:01:23.45, start: 0.000000, bitrate: 123 kb/s";
    assert_eq!(parse_ffmpeg_duration_seconds(stderr), Some(83.45));
}

#[test]
fn ffprobe_metadata_keeps_a_zero_size_as_unsized() {
    let probed = |width, height| ProbedVideoInfo {
        width: Some(width),
        height: Some(height),
        duration_seconds: Some(1.0),
        source_fps: Some(30.0),
        total_frames: Some(30),
        container_frames: Some(30),
    };
    for (width, height) in [(0, 48), (64, 0), (0, 0)] {
        let metadata =
            video_metadata_from(probed(width, height), false).expect("a zero size is kept");
        assert!(metadata.is_unsized(), "{width}x{height}");
        assert_eq!((metadata.width, metadata.height), (width, height));
        assert_eq!(metadata.total_frames, Some(30));
        assert_eq!(metadata.duration_seconds, Some(1.0));
    }
    let sized = video_metadata_from(probed(64, 48), false).expect("a sized probe");
    assert!(!sized.is_unsized());
}

#[test]
fn ffprobe_metadata_prefers_short_video_stream_over_long_container() {
    let output = br#"{
        "streams": [{
            "width": 320,
            "height": 240,
            "duration": "1.000000",
            "duration_ts": 30,
            "time_base": "1/30"
        }],
        "format": {"duration": "120.000000"}
    }"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    assert_eq!(info.duration_seconds, Some(1.0));

    let cfg = VideoFetchConfig {
        min_frames: 4,
        max_frames: 8,
        sample_fps: 2.0,
        max_long_side_pixel: None,
        sampling: FrameSampling::Even,
        loader_fps: None,
    };
    let metadata = VideoMetadata {
        width: info.width.expect("video width"),
        height: info.height.expect("video height"),
        duration_seconds: info.duration_seconds,
        source_fps: info.source_fps,
        total_frames: info.total_frames,
        container_frames: info.container_frames,
        from_container: false,
        single_h264_track: false,
    };
    assert_eq!(expected_sampled_frame_count(metadata, cfg), Some(4));
    assert_eq!(fps_filter_for_metadata(metadata, cfg), "fps=4.000000");
    let unknown = VideoMetadata {
        duration_seconds: None,
        ..metadata
    };
    assert_eq!(expected_sampled_frame_count(unknown, cfg), None);
}

#[test]
fn ffprobe_metadata_uses_stream_time_base_before_container_duration() {
    let output = br#"{
        "streams": [{
            "width": "640",
            "height": "360",
            "duration": "N/A",
            "duration_ts": 45,
            "time_base": "1/30"
        }],
        "format": {"duration": "90.000000"}
    }"#;
    let info = parse_ffprobe_video_info(output).expect("valid ffprobe output");
    assert_eq!(info.width, Some(640));
    assert_eq!(info.height, Some(360));
    assert_eq!(info.duration_seconds, Some(1.5));
}

#[test]
fn detects_video_temp_suffix_from_container_header() {
    let mut mp4 = vec![0; 12];
    mp4[4..8].copy_from_slice(b"ftyp");
    assert_eq!(video_temp_suffix(&mp4), ".mp4");
    assert_eq!(video_temp_suffix(&[0x1a, 0x45, 0xdf, 0xa3]), ".webm");
    assert_eq!(video_temp_suffix(b"RIFF....AVI "), ".avi");
    assert_eq!(video_temp_suffix(b"OggS"), ".ogv");
    assert_eq!(video_temp_suffix(&[0x00, 0x00, 0x01, 0xba]), ".mpg");
    assert_eq!(video_temp_suffix(b"unknown"), ".video");
}

#[test]
fn a_scratch_file_that_cannot_be_written_is_our_fault() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let bytes = b"not a video, never decoded";
    let written = write_temp_video_file(dir.path(), bytes).expect("a writable dir");
    assert_eq!(
        std::fs::read(written.path()).expect("the scratch file"),
        bytes
    );
    let missing = dir.path().join("missing");
    let error = write_temp_video_file(&missing, bytes).expect_err("a dir that is not there");
    assert!(matches!(error, MediaConnectorError::DecodeIo(_)), "{error}");
    assert_eq!(error.fault(), MediaFault::Internal);
}

#[test]
fn a_failed_fallback_keeps_an_internal_origin() {
    let message = "first decoder failed: bad frame; fallback failed: no space left on device";
    let bad_frame = || MediaConnectorError::VideoDecode("bad frame".to_string());
    let ours = fallback_failed(
        bad_frame(),
        MediaConnectorError::DecodeIo(std::io::Error::other("no space left on device")),
        message.to_string(),
    );
    assert_eq!(ours.fault(), MediaFault::Internal);
    assert!(ours.to_string().contains(message), "{ours}");
    let theirs = fallback_failed(
        MediaConnectorError::DecodeIo(std::io::Error::other("broken pipe")),
        MediaConnectorError::VideoDecode("no video stream".to_string()),
        message.to_string(),
    );
    assert_eq!(theirs.fault(), MediaFault::Client);
    assert!(
        matches!(theirs, MediaConnectorError::VideoDecode(_)),
        "{theirs}"
    );
    let judged_by_first = fallback_failed(
        bad_frame(),
        decoder_unavailable("ffmpeg executable not found".to_string()),
        message.to_string(),
    );
    assert_eq!(judged_by_first.fault(), MediaFault::Client);
    assert!(
        matches!(judged_by_first, MediaConnectorError::VideoDecode(_)),
        "{judged_by_first}"
    );
}

#[tokio::test]
async fn a_loader_refused_its_memory_starts_no_fallback() {
    let refused = super::out_of_memory("failed to reserve 4 frame records".to_string());
    let fallback = async { panic!("the fallback was polled") };
    let error =
        super::opencv_frames_or_fallback(Err(refused), "event", "loader", "fallback", fallback)
            .await
            .err()
            .expect("the loader's error");
    assert!(super::is_out_of_memory(&error), "{error}");

    let no_frames = MediaConnectorError::VideoDecode("no frames".to_string());
    let fallback = async { Err(MediaConnectorError::VideoDecode("bad frame".to_string())) };
    let error =
        super::opencv_frames_or_fallback(Err(no_frames), "event", "loader", "fallback", fallback)
            .await
            .err()
            .expect("both decoders failed");
    assert_eq!(
        error.to_string(),
        "video decode error: loader failed: video decode error: no frames; \
         fallback failed: video decode error: bad frame"
    );
}

#[tokio::test]
async fn a_sized_command_output_is_read_into_one_reservation() {
    let list = || {
        let mut command =
            tokio::process::Command::new(std::env::current_exe().expect("test binary"));
        command.arg("--list");
        command
    };
    let unsized_run = run_video_command_output(list(), "test binary", 0, usize::MAX)
        .await
        .expect("the listing");
    let bytes = unsized_run.stdout.len();
    let output = run_video_command_output(list(), "test binary", bytes, bytes)
        .await
        .expect("the listing");
    assert_eq!(output.stdout.len(), bytes);
    // A buffer that grew while it was read holds the capacity of its last doubling.
    assert_eq!(output.stdout.capacity(), bytes);
}

fn limited_video_budget(bytes: usize) -> super::VideoByteBudget {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };

    let remaining = AtomicUsize::new(bytes);
    super::VideoByteBudget {
        reserve: Arc::new(move |bytes| {
            remaining
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |left| {
                    left.checked_sub(bytes)
                })
                .map(|_| ())
                .map_err(|_| "request budget exhausted".to_string())
        }),
        usage: Mutex::default(),
    }
}

#[tokio::test]
async fn managed_stdout_admits_both_buffers_before_growing() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };

    const PLANNED: usize = 64;
    const TARGET: usize = 128;
    let payload = [42; PLANNED + 1];
    for limit in [TARGET, PLANNED + TARGET] {
        let charged = AtomicUsize::new(0);
        let budget = super::VideoByteBudget {
            reserve: Arc::new(move |bytes| {
                charged
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                        let total = used + bytes;
                        (total <= limit).then_some(total)
                    })
                    .map(|_| ())
                    .map_err(|_| "request budget exhausted".to_string())
            }),
            usage: Mutex::default(),
        };
        budget.admit(PLANNED, 0).unwrap();
        let mut stdout = Vec::with_capacity(PLANNED);
        let result = super::read_managed_video_stdout(
            &mut &payload[..],
            &mut stdout,
            TARGET,
            (&budget, None),
        )
        .await;
        if limit == TARGET {
            assert!(matches!(
                result,
                Err(MediaConnectorError::InputBudgetExhausted(_))
            ));
            assert_eq!(stdout.capacity(), PLANNED);
            assert_eq!(stdout, payload[..PLANNED]);
        } else {
            result.unwrap();
            assert_eq!(stdout.capacity(), TARGET);
            assert_eq!(stdout, payload);
            assert_eq!(budget.usage.lock().unwrap().peak, PLANNED + TARGET);
        }
    }
}

#[tokio::test]
async fn a_refused_output_reservation_ends_the_decode() {
    // A decoder that is not there: a spawn tried first would answer for it.
    let dir = tempfile::tempdir().expect("a temp dir");
    let command = tokio::process::Command::new(dir.path().join("ffmpeg"));
    let error = run_video_command_output(command, "ffmpeg", usize::MAX, usize::MAX)
        .await
        .expect_err("a reservation of usize::MAX bytes is refused");
    assert_eq!(error.fault(), MediaFault::Internal);
    assert!(is_video_budget_error(&error), "{error}");
}

#[cfg(unix)]
#[tokio::test]
async fn a_command_is_read_up_to_what_its_caller_can_use() {
    let shell = |script: &str| {
        let mut command = tokio::process::Command::new("sh");
        command.args(["-c", script]);
        command
    };
    let past_limit = run_video_command_output(shell("echo; exec sleep 60"), "sh", 0, 0);
    let error = tokio::time::timeout(std::time::Duration::from_secs(10), past_limit)
        .await
        .expect("the run ends at its limit")
        .expect_err("an output past its limit");
    assert!(
        error.to_string().contains("more than the 0 bytes"),
        "{error}"
    );

    let noisy = shell("head -c 2000000 /dev/zero >&2");
    let output = run_video_command_output(noisy, "sh", 0, 1024)
        .await
        .expect("the run");
    assert!(output.status.success());
    assert_eq!(output.stderr.len(), VIDEO_COMMAND_TEXT_BYTES);
}

#[cfg(unix)]
#[tokio::test]
async fn a_failed_external_decode_answers_one_sentence() {
    let mut failing = tokio::process::Command::new("sh");
    failing.args(["-c", "echo diagnostic >&2; exit 1"]);
    let error = run_video_command_checked(failing, "ffprobe", 0, VIDEO_COMMAND_TEXT_BYTES, None)
        .await
        .expect_err("a failed decode");
    assert!(
        matches!(&error, MediaConnectorError::VideoDecode(text) if *text == external_decode_failed("ffprobe")),
        "{error}"
    );
}

#[tokio::test]
async fn a_decoder_that_cannot_start_is_our_fault() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let missing = dir.path().join("ffprobe");
    let error = run_video_command_output(tokio::process::Command::new(&missing), "ffprobe", 0, 0)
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
    let error = run_video_command_output(
        tokio::process::Command::new(&not_executable),
        "ffmpeg",
        0,
        0,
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

    let backend = decoder_unavailable(
        "unsupported SMG_VIDEO_DECODE_BACKEND=gstreamer; expected auto, opencv, or ffmpeg"
            .to_string(),
    );
    assert_eq!(backend.fault(), MediaFault::Internal);
    assert!(
        matches!(&backend, MediaConnectorError::DecoderUnavailable(_)),
        "{backend}"
    );
    assert!(backend.to_string().contains("gstreamer"), "{backend}");
}

#[test]
fn parses_concatenated_ppm_stream() {
    let stream =
        b"P6\n2 1\n255\n\x01\x02\x03\x04\x05\x06P6\n# comment\n1 2\n255\n\x07\x08\x09\x0a\x0b\x0c";

    let frames = match parse_ppm_stream(stream) {
        Ok(frames) => frames,
        Err(err) => panic!("parse ppm stream failed: {err}"),
    };
    assert_eq!(frames.len(), 2);
    assert_eq!(frames[0].width(), 2);
    assert_eq!(frames[0].height(), 1);
    assert_eq!(frames[1].width(), 1);
    assert_eq!(frames[1].height(), 2);
}

#[test]
fn effective_sample_fps_tracks_min_and_max_frame_clamps() {
    let cfg = VideoFetchConfig {
        min_frames: 4,
        max_frames: 8,
        sample_fps: 2.0,
        max_long_side_pixel: None,
        sampling: FrameSampling::Even,
        loader_fps: None,
    };

    assert_eq!(effective_sample_fps(Some(1.0), cfg), 4.0);
    assert!((effective_sample_fps(Some(10.0), cfg) - 0.8).abs() < 1e-6);
    assert_eq!(effective_sample_fps(Some(3.0), cfg), 2.0);
    assert_eq!(effective_sample_fps(None, cfg), 2.0);
}

#[test]
fn rejects_truncated_ppm_stream() {
    assert!(parse_ppm_stream(b"P6\n2 1\n255\n\x01\x02").is_err());
}

#[test]
fn rejects_invalid_ppm_header() {
    assert!(parse_ppm_stream(b"P3\n1 1\n255\n\x01\x02\x03").is_err());
    assert!(parse_ppm_stream(b"P6\n1 1\n65535\n\x01\x02\x03").is_err());
}

#[test]
fn rejects_zero_dimension_ppm_stream() {
    assert!(parse_ppm_stream(b"P6\n0 1\n255\n").is_err());
    assert!(parse_ppm_stream(b"P6\n1 0\n255\n").is_err());
}

#[test]
fn rejects_overflowing_ppm_frame_size() {
    assert!(parse_ppm_stream(b"P6\n4294967295 4294967295\n255\n").is_err());
}

#[test]
fn enforces_media_payload_limit_for_each_label() {
    for media in ["image", "video", "audio"] {
        assert!(ensure_input_byte_limit(4, 4, media).is_ok());
        assert!(matches!(
            ensure_input_byte_limit(5, 4, media),
            Err(MediaConnectorError::PayloadTooLarge { media: actual, limit: 4 })
                if actual == media
        ));
    }

    assert!(checked_payload_length(usize::MAX, 1, usize::MAX, "audio").is_err());
}

#[tokio::test]
async fn raw_inline_fetch_enforces_limit_for_each_media_type() {
    let connector = MediaConnector::new(http_client_builder(), MediaConnectorConfig::default())
        .expect("default connector");

    for media in ["image", "video", "audio"] {
        let raw = connector
            .fetch_raw_bytes(
                MediaSource::InlineBytes(b"1234".to_vec()),
                std::time::Duration::ZERO,
                4,
                media,
            )
            .await
            .expect("inline payload at limit");
        assert_eq!(raw.0, Bytes::from_static(b"1234"));

        assert!(matches!(
            connector
                .fetch_raw_bytes(
                    MediaSource::InlineBytes(b"12345".to_vec()),
                    std::time::Duration::ZERO,
                    4,
                    media,
                )
                .await,
            Err(MediaConnectorError::PayloadTooLarge { media: actual, limit: 4 })
                if actual == media
        ));
    }
}

#[test]
fn enforces_base64_payload_limit_before_and_after_decode() {
    for media in ["image", "video", "audio"] {
        assert_eq!(
            decode_base64_with_limit("AAAA", 3, media, None)
                .unwrap()
                .len(),
            3
        );
        assert!(matches!(
            decode_base64_with_limit("AAAA", 2, media, None),
            Err(MediaConnectorError::PayloadTooLarge { media: actual, limit: 2 })
                if actual == media
        ));
    }

    assert!(matches!(
        decode_base64_with_limit("AAAAAAAAAAAAAAAA", 8, "audio", None),
        Err(MediaConnectorError::PayloadTooLarge {
            media: "audio",
            limit: 8
        })
    ));
    assert!(matches!(
        decode_base64_with_limit("AAAAAAAAAAAA", 8, "audio", None),
        Err(MediaConnectorError::PayloadTooLarge {
            media: "audio",
            limit: 8
        })
    ));
}

#[tokio::test]
async fn reads_files_at_limit_and_rejects_limit_plus_one() -> Result<(), Box<dyn std::error::Error>>
{
    let mut file = tempfile::NamedTempFile::new()?;
    file.write_all(b"12345")?;
    file.flush()?;

    for media in ["image", "video", "audio"] {
        let bytes = read_file_with_limit(file.path(), 5, media).await?;
        assert_eq!(bytes, Bytes::from_static(b"12345"));

        assert!(matches!(
            read_file_with_limit(file.path(), 4, media).await,
            Err(MediaConnectorError::PayloadTooLarge { media: actual, limit: 4 })
                if actual == media
        ));
    }
    Ok(())
}

#[tokio::test]
async fn collects_http_body_with_content_and_streaming_limits() -> Result<(), MediaConnectorError> {
    let known_oversized = reqwest::Response::from(http::Response::new(reqwest::Body::from(
        Bytes::from_static(b"12345"),
    )));
    assert!(matches!(
        collect_http_body_with_limit(known_oversized, 4, "image", None).await,
        Err(MediaConnectorError::PayloadTooLarge {
            media: "image",
            limit: 4
        })
    ));

    let oversized_stream = stream::iter([
        Ok::<_, std::io::Error>(Bytes::from_static(b"123")),
        Ok(Bytes::from_static(b"45")),
    ]);
    let unknown_oversized = reqwest::Response::from(http::Response::new(
        reqwest::Body::wrap_stream(oversized_stream),
    ));
    assert!(matches!(
        collect_http_body_with_limit(unknown_oversized, 4, "video", None).await,
        Err(MediaConnectorError::PayloadTooLarge {
            media: "video",
            limit: 4
        })
    ));

    let within_limit_stream = stream::iter([
        Ok::<_, std::io::Error>(Bytes::from_static(b"12")),
        Ok(Bytes::from_static(b"34")),
    ]);
    let within_limit = reqwest::Response::from(http::Response::new(reqwest::Body::wrap_stream(
        within_limit_stream,
    )));
    let body = collect_http_body_with_limit(within_limit, 4, "audio", None).await?;
    assert_eq!(body, Bytes::from_static(b"1234"));
    Ok(())
}

#[tokio::test]
async fn http_body_reserves_each_growth_peak() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    // The 16-byte body fits the length cap. The final growth may hold the
    // old 8-byte allocation alongside the new 16-byte one.
    for budget in [23, 24] {
        let charged = AtomicUsize::new(0);
        let reserve = |additional| {
            charged
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    let total = used + additional;
                    (total <= budget).then_some(total)
                })
                .map(|_| ())
                .map_err(|_| "request budget exhausted".to_string())
        };
        let chunks = stream::iter([
            Ok::<_, std::io::Error>(Bytes::from_static(b"12")),
            Ok(Bytes::from_static(b"34")),
            Ok(Bytes::from_static(b"5678")),
            Ok(Bytes::from_static(b"abcdefgh")),
        ]);
        let response =
            reqwest::Response::from(http::Response::new(reqwest::Body::wrap_stream(chunks)));
        let fetched = collect_http_body_with_limit(response, 16, "image", Some(&reserve)).await;
        if budget == 23 {
            assert!(matches!(
                fetched,
                Err(MediaConnectorError::InputBudgetExhausted(message))
                    if message == "request budget exhausted"
            ));
            assert_eq!(charged.load(Ordering::Relaxed), 12);
        } else {
            assert_eq!(
                fetched.expect("the growth peak fits"),
                Bytes::from_static(b"12345678abcdefgh"),
            );
            assert_eq!(charged.load(Ordering::Relaxed), 24);
        }
    }
}

#[tokio::test]
async fn short_video_reserves_from_its_plan() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };

    if !video_tools_available() {
        return;
    }
    let bytes = Bytes::from_static(include_bytes!(
        "../../../tests/fixtures/videos/testsrc_128x96_8fps_1s.mp4"
    ));
    let source = super::VideoSource::InlineBytes;
    let config = VideoFetchConfig {
        min_frames: 2,
        max_frames: 2,
        ..VideoFetchConfig::default()
    };
    let connector = connector_with_local_root(None);
    let mut charges = Vec::new();
    for (cap, dimensions) in [
        (None, (128, 96)),
        (Some(140), (128, 96)),
        (Some(56), (56, 42)),
    ] {
        let charged = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&charged);
        let connector = connector.with_byte_reservation(move |additional| {
            counter
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    let total = used + additional;
                    (total <= 256 * 1024).then_some(total)
                })
                .map(|_| ())
                .map_err(|_| "request budget exhausted".to_string())
        });
        let clip = connector
            .decode_video(
                bytes.clone(),
                VideoFetchConfig {
                    max_long_side_pixel: cap,
                    ..config
                },
                source.clone(),
            )
            .await
            .expect("the short clip fits within 256 KiB");
        let video = clip.rgb_video().expect("packed RGB from the decoder");
        assert_eq!(video.frames.len(), 2);
        assert_eq!((video.frames[0].width, video.frames[0].height), dimensions);
        charges.push(charged.load(Ordering::Relaxed));
    }
    assert!(charges[0] >= 2 * 128 * 96 * 3, "{charges:?}");
    assert_eq!(charges[0], charges[1], "{charges:?}");
    assert!(charges[2] > charges[0], "{charges:?}");

    let refused = connector.with_byte_reservation(|_| Err("request budget exhausted".into()));
    assert!(matches!(
        refused.decode_video(bytes, config, source).await,
        Err(MediaConnectorError::InputBudgetExhausted(message))
            if message == "request budget exhausted"
    ));
}

#[test]
fn sampled_frame_indices_preserve_min_frames_for_short_clips() {
    let cfg = VideoFetchConfig {
        min_frames: 4,
        max_frames: 8,
        sample_fps: 2.0,
        max_long_side_pixel: None,
        sampling: FrameSampling::Even,
        loader_fps: None,
    };
    let indices = super::sampled_frame_indices(1, 30.0, cfg);
    assert_eq!(indices, vec![0, 0, 0, 0]);
    assert_eq!(super::counted_frame_indices(&indices), vec![(0, 4)]);
}

#[test]
fn temporal_group_sampling_picks_the_reference_processors_frames() {
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::TemporalGroups {
            frame_factor: 2,
            max_frames: 600,
        },
        ..VideoFetchConfig::default()
    };
    assert_eq!(
        super::sampled_frame_indices(17, 8.0, cfg),
        vec![0, 5, 10, 16]
    );
    assert_eq!(super::sampled_frame_indices(1, 30.0, cfg), vec![0]);
    assert_eq!(super::sampled_frame_indices(3, 30.0, cfg), vec![0, 2]);
    assert_eq!(super::sampled_frame_indices(45, 30.0, cfg), vec![0, 44]);
    assert_eq!(super::sampled_frame_indices(11, 8.0, cfg), vec![0, 10]);
    assert_eq!(super::sampled_frame_indices(8, 8.0, cfg), vec![0, 7]);
    let long = super::sampled_frame_indices(300, 8.0, cfg);
    assert_eq!(long.len(), 74);
    assert_eq!(&long[..6], &[0, 4, 8, 12, 16, 20]);
    assert_eq!(&long[35..39], &[143, 147, 151, 155]);
    assert_eq!(&long[70..], &[286, 290, 294, 299]);
    let ten_minutes = super::sampled_frame_indices(18000, 30.0, cfg);
    assert_eq!(ten_minutes.len(), 600);
    assert_eq!(&ten_minutes[..6], &[0, 30, 60, 90, 120, 150]);
    assert_eq!(&ten_minutes[298..302], &[8954, 8984, 9014, 9044]);
    assert_eq!(&ten_minutes[596..], &[17908, 17938, 17968, 17999]);
    let ntsc = super::sampled_frame_indices(301, 29.970_029_970_029_97, cfg);
    assert_eq!(ntsc.len(), 20);
    assert_eq!(&ntsc[..6], &[0, 15, 31, 47, 63, 78]);
    assert_eq!(&ntsc[8..12], &[126, 142, 157, 173]);
    assert_eq!(&ntsc[16..], &[252, 268, 284, 300]);
    let class_default = VideoFetchConfig {
        sampling: FrameSampling::TemporalGroups {
            frame_factor: 2,
            max_frames: 96,
        },
        ..VideoFetchConfig::default()
    };
    let capped = super::sampled_frame_indices(18000, 30.0, class_default);
    assert_eq!(capped.len(), 96);
    assert_eq!(&capped[..4], &[0, 189, 378, 568]);
    assert_eq!(&capped[93..], &[17620, 17809, 17999]);
    // An unknown rate is taken as 24 fps, as the reference assumes.
    assert_eq!(super::sampled_frame_indices(48, 0.0, cfg).len(), 4);
}

#[test]
fn even_rounded_sampling_picks_the_reference_processors_frames() {
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    assert_eq!(
        super::sampled_frame_indices(24, 24.0, cfg),
        vec![0, 8, 15, 23]
    );
    assert_eq!(
        super::sampled_frame_indices(120, 24.0, cfg),
        vec![0, 13, 26, 40, 53, 66, 79, 93, 106, 119]
    );
    let thirty_seconds = super::sampled_frame_indices(720, 24.0, cfg);
    assert_eq!(thirty_seconds.len(), 60);
    assert_eq!(&thirty_seconds[..6], &[0, 12, 24, 37, 49, 61]);
    let ten_minutes = super::sampled_frame_indices(14400, 24.0, cfg);
    assert_eq!(ten_minutes.len(), 768);
    assert_eq!(&ten_minutes[..8], &[0, 19, 38, 56, 75, 94, 113, 131]);
    assert_eq!(ten_minutes[767], 14399);
    assert_eq!(super::sampled_frame_indices(1, 30.0, cfg), vec![0]);
    assert_eq!(super::sampled_frame_indices(3, 10.0, cfg), vec![0, 1, 2]);
}

#[test]
fn even_rounded_sampling_reads_an_unknown_rate_as_24_frames_a_second() {
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    let at_24 = super::sampled_frame_indices(240, 24.0, cfg);
    assert_eq!(at_24.len(), 20);
    for unknown in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            super::sampled_frame_indices(240, unknown, cfg),
            at_24,
            "{unknown}"
        );
    }
    assert_eq!(super::sampled_frame_indices(5, 0.0, cfg), vec![0, 1, 3, 4]);
}

#[test]
fn stepped_group_sampling_picks_the_engine_loaders_frames() {
    let cfg = VideoFetchConfig {
        sampling: FrameSampling::SteppedGroups {
            temporal_patch_size: 2,
            max_frames: 768,
        },
        ..VideoFetchConfig::default()
    };
    let picks = |total: usize, fps: f64| super::sampled_frame_indices(total, fps, cfg);
    assert_eq!(picks(30, 30.0), vec![0, 7, 15, 22], "30 frames at 30 fps");
    assert_eq!(picks(15, 30.0), vec![0, 3, 7, 11], "15 frames at 30 fps");
    assert_eq!(picks(5, 1.0), vec![0, 1, 2, 3], "5 frames at 1 fps");
    assert_eq!(
        picks(150, 30.0),
        vec![0, 15, 30, 45, 60, 75, 90, 105, 120, 135],
        "150 frames at 30 fps"
    );
    let long = picks(451, 30.0);
    assert_eq!(long.len(), 30, "451 frames at 30 fps");
    assert_eq!(&long[..8], &[0, 15, 30, 45, 60, 75, 90, 105]);
    assert_eq!(long[29], 435);
    assert_eq!(picks(24, 24.0), vec![0, 6, 12, 18], "24 frames at 24 fps");
    assert_eq!(
        picks(120, 24.0),
        vec![0, 12, 24, 36, 48, 60, 72, 84, 96, 108],
        "120 frames at 24 fps"
    );
    let long = picks(720, 24.0);
    assert_eq!(long.len(), 60, "720 frames at 24 fps");
    assert_eq!(&long[..8], &[0, 12, 24, 36, 48, 60, 72, 84]);
    assert_eq!(long[59], 708);
    let long = picks(14400, 24.0);
    assert_eq!(long.len(), 768, "14400 frames at 24 fps");
    assert_eq!(&long[..8], &[0, 18, 37, 56, 75, 93, 112, 131]);
    assert_eq!(long[767], 14381);
    assert_eq!(picks(3, 10.0), vec![0, 1], "3 frames at 10 fps");
    assert_eq!(picks(1, 30.0), Vec::<usize>::new(), "1 frame at 30 fps");
    assert_eq!(picks(2, 30.0), vec![0, 1], "2 frames at 30 fps");
    assert_eq!(picks(7, 2.5), vec![0, 1, 3, 5], "7 frames at 2.5 fps");
    assert_eq!(picks(60, 30.0), vec![0, 15, 30, 45], "60 frames at 30 fps");
    let long = picks(300, 30.0);
    assert_eq!(long.len(), 20, "300 frames at 30 fps");
    assert_eq!(&long[..8], &[0, 15, 30, 45, 60, 75, 90, 105]);
    assert_eq!(long[19], 285);
    let long = picks(9000, 30.0);
    assert_eq!(long.len(), 600, "9000 frames at 30 fps");
    assert_eq!(&long[..8], &[0, 15, 30, 45, 60, 75, 90, 105]);
    assert_eq!(long[599], 8985);
    let long = picks(18000, 30.0);
    assert_eq!(long.len(), 768, "18000 frames at 30 fps");
    assert_eq!(&long[..8], &[0, 23, 46, 70, 93, 117, 140, 164]);
    assert_eq!(long[767], 17976);
    let long = picks(36000, 60.0);
    assert_eq!(long.len(), 768, "36000 frames at 60 fps");
    assert_eq!(&long[..8], &[0, 46, 93, 140, 187, 234, 281, 328]);
    assert_eq!(long[767], 35953);
    assert_eq!(
        picks(10, 1.0),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "10 frames at 1 fps"
    );
    assert_eq!(picks(4, 4.0), vec![0, 1, 2, 3], "4 frames at 4 fps");
    assert_eq!(picks(6, 1.0), vec![0, 1, 2, 3, 4, 5], "6 frames at 1 fps");
    assert_eq!(
        picks(11, 1.0),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "11 frames at 1 fps"
    );
    assert_eq!(
        picks(23, 23.976),
        vec![0, 5, 11, 17],
        "23 frames at 23.976 fps"
    );
    let long = picks(1001, 29.97);
    assert_eq!(long.len(), 66, "1001 frames at 29.97 fps");
    assert_eq!(&long[..8], &[0, 15, 30, 45, 60, 75, 91, 106]);
    assert_eq!(long[65], 985);
    assert_eq!(picks(150, 0.0), Vec::<usize>::new());
    assert!(cfg.sampling.follows_the_loader());
}

#[test]
fn stepped_group_clips_report_the_loaders_sampled_rate() {
    let stepped = VideoFetchConfig {
        sampling: FrameSampling::SteppedGroups {
            temporal_patch_size: 2,
            max_frames: 768,
        },
        ..VideoFetchConfig::default()
    };
    assert_eq!(super::loader_sampled_fps(4, 5, 1.0), 0.8);
    assert_eq!(super::loader_sampled_fps(10, 150, 30.0), 2.0);
    assert_eq!(super::loader_sampled_fps(768, 14400, 24.0), 1.28);
    assert_eq!(super::loader_sampled_fps(0, 0, 30.0), 30.0);
    let short = super::FrameSelection::new(1.0, 5, 5, vec![0, 1, 2, 3]);
    assert_eq!(
        super::clip_sample_fps(Some(&short), Some(5.0), stepped),
        0.8
    );
    assert_eq!(effective_sample_fps(Some(5.0), stepped), 2.0);
    assert_eq!(super::clip_sample_fps(None, Some(5.0), stepped), 2.0);
    let even = VideoFetchConfig {
        sampling: FrameSampling::EvenRounded,
        ..VideoFetchConfig::default()
    };
    assert_eq!(super::clip_sample_fps(Some(&short), Some(5.0), even), 2.0);
}

#[test]
fn interval_clips_report_the_loaders_sampled_rate() {
    let interval = VideoFetchConfig {
        sampling: FrameSampling::Interval,
        ..VideoFetchConfig::default()
    };
    let one_second = super::FrameSelection::new(30.0, 30, 30, vec![0, 29]);
    assert_eq!(
        super::clip_sample_fps(Some(&one_second), Some(1.0), interval),
        2.0
    );
    assert_eq!(effective_sample_fps(Some(1.0), interval), 4.0);
    let long = super::FrameSelection::new(1.0, 800, 800, (0..800).collect());
    assert_eq!(
        super::clip_sample_fps(Some(&long), Some(800.0), interval),
        1.0
    );
    assert_eq!(effective_sample_fps(Some(800.0), interval), 0.96);
    assert_eq!(super::clip_sample_fps(None, Some(1.0), interval), 4.0);
}

#[test]
fn an_interval_claim_past_the_decoded_bytes_budget_is_refused_before_its_picks() {
    let interval = VideoFetchConfig {
        sampling: FrameSampling::Interval,
        ..VideoFetchConfig::default()
    };
    let full_hd = 1920 * 1080 * 3;
    let budget = super::video_max_decoded_bytes();
    for (total_frames, fps) in [(1usize << 31, 30.0), (1_000, 1.0)] {
        let refused =
            super::ensure_video_picks_fit(total_frames, fps, full_hd, interval, budget, None);
        assert!(
            matches!(
                refused,
                Err(MediaConnectorError::DecodedTooLarge {
                    media: "video RGB",
                    knob: "SMG_VIDEO_MAX_DECODED_BYTES",
                    ..
                })
            ),
            "{total_frames} frames at {fps} fps: {refused:?}"
        );
    }
    for frame_size in [3, 0] {
        let refused =
            super::ensure_video_picks_fit(1 << 31, 30.0, frame_size, interval, budget, None);
        assert!(
            matches!(refused, Err(MediaConnectorError::DecodedTooLarge { .. })),
            "frame size {frame_size}: {refused:?}"
        );
        assert!(
            super::ensure_video_picks_fit(1_000, 1.0, frame_size, interval, budget, None).is_ok()
        );
    }
    assert!(super::ensure_video_picks_fit(150, 30.0, full_hd, interval, budget, None).is_ok());
    let even = VideoFetchConfig::default();
    assert!(super::ensure_video_picks_fit(1 << 31, 30.0, full_hd, even, budget, None).is_ok());
    assert!(
        super::ensure_video_picks_fit(1 << 31, f64::NAN, full_hd, interval, budget, None).is_ok()
    );
    // At 1 fps every frame is a pick; the records alone price an unsized pick at 128 bytes, a
    // one-pixel pick at 131.
    let small = 1usize << 20;
    let record_bytes = 5 * super::PICK_RECORD_BYTES;
    let request_budget = limited_video_budget(record_bytes);
    super::ensure_video_picks_fit(5, 1.0, 3, interval, small, Some(&request_budget)).unwrap();
    assert!(matches!(
        super::ensure_video_picks_fit(6, 1.0, 3, interval, small, Some(&request_budget)),
        Err(MediaConnectorError::InputBudgetExhausted(_))
    ));
    assert_eq!(
        request_budget.usage.lock().unwrap().pick_records,
        record_bytes
    );
    for (frame_size, fits, refused) in [(0, 8_192, 8_193), (3, 8_004, 8_005)] {
        assert!(
            super::ensure_video_picks_fit(fits, 1.0, frame_size, interval, small, None).is_ok()
        );
        let error = super::ensure_video_picks_fit(refused, 1.0, frame_size, interval, small, None);
        assert!(
            matches!(error, Err(MediaConnectorError::DecodedTooLarge { limit, .. }) if limit == small),
            "frame size {frame_size}: {error:?}"
        );
    }
}

#[test]
fn budgeted_video_admits_bounded_pick_records_before_sampling() {
    let even = VideoFetchConfig {
        min_frames: 4,
        max_frames: 4,
        ..VideoFetchConfig::default()
    };
    let up_to = VideoFetchConfig {
        sampling: FrameSampling::UpTo {
            max_frames: usize::MAX,
        },
        loader_fps: Some(2.0),
        ..VideoFetchConfig::default()
    };
    // The loader's rate bounds the otherwise unlimited UpTo sampler to four picks for a 2 s clip.
    let bytes = 4 * super::PICK_RECORD_BYTES;
    for (total_frames, cfg) in [(1, even), (60, up_to)] {
        let limited = limited_video_budget(bytes - 1);
        assert!(matches!(
            super::ensure_video_picks_fit(total_frames, 30.0, 3, cfg, 4096, Some(&limited)),
            Err(MediaConnectorError::InputBudgetExhausted(_))
        ));
        let budget = limited_video_budget(bytes);
        super::ensure_video_picks_fit(total_frames, 30.0, 3, cfg, 4096, Some(&budget)).unwrap();
        assert_eq!(budget.usage.lock().unwrap().pick_records, bytes);
        assert_eq!(
            super::sampled_frame_indices(total_frames, 30.0, cfg).len(),
            4
        );
    }
}

#[test]
fn ffmpeg_decodes_carry_the_thread_budget_ahead_of_the_input() {
    let args_of = |command: tokio::process::Command| {
        command
            .as_std()
            .get_args()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
    };
    let main_args = |threads: &str, autorotate: bool, tail: &[&str]| -> Vec<String> {
        let mut out = vec![
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-threads",
            threads,
        ];
        if !autorotate {
            out.push("-noautorotate");
        }
        out.extend([
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            super::CLIENT_FILE_FORMATS,
            "-i",
        ]);
        out.extend(tail);
        out.into_iter().map(str::to_string).collect()
    };
    let args = |autorotate: bool| args_of(super::ffmpeg_decode_command(3, autorotate));
    assert_eq!(args(true), main_args("3", true, &[]));
    assert_eq!(args(false).last().map(String::as_str), Some("-i"));
    assert!(args(false).contains(&"-noautorotate".to_string()));

    let available = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let h264_small = VideoMetadata {
        width: 640,
        height: 360,
        duration_seconds: Some(20.0),
        source_fps: Some(30.0),
        total_frames: Some(600),
        container_frames: Some(600),
        from_container: true,
        single_h264_track: true,
    };
    let non_h264 = VideoMetadata {
        single_h264_track: false,
        ..h264_small
    };
    let selection = super::FrameSelection::new(30.0, 600, 600, vec![0, 59]);
    let cfg = VideoFetchConfig::default();
    let frame_args = super::FfmpegFrameArgs::resampled("fps=1".to_string(), cfg);
    let max_frames = cfg.max_frames.to_string();
    let path = Path::new("clip.mp4");

    let want_small_single = if available == 1 { 1 } else { 2 }.to_string();
    let want_base_single = super::adaptive_decoder_threads(available, 1, None).to_string();
    let want_base_burst = super::adaptive_decoder_threads(available, 2, None).to_string();

    let ppm_tail = [
        "clip.mp4",
        "-vf",
        "fps=1,format=rgba,format=rgb24",
        "-frames:v",
        max_frames.as_str(),
        "-fs",
        "1024",
        "-f",
        "image2pipe",
        "-vcodec",
        "ppm",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ];
    let raw_tail = [
        "clip.mp4",
        "-vf",
        "fps=1,format=rgba,format=rgb24",
        "-frames:v",
        max_frames.as_str(),
        "-fs",
        "1024",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ];
    let png_tail = [
        "clip.mp4",
        "-vf",
        "fps=1,format=rgba,format=rgb24",
        "-frames:v",
        max_frames.as_str(),
        "-fs",
        "1024",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "pipe:1",
    ];

    for (road, autorotate, tail, h264_cmd, non_h264_cmd, burst_cmd) in [
        (
            "ppm",
            true,
            &ppm_tail[..],
            super::ffmpeg_ppm_decode_command(
                path,
                &frame_args,
                1024,
                1,
                h264_small,
                Some(&selection),
            ),
            super::ffmpeg_ppm_decode_command(
                path,
                &frame_args,
                1024,
                1,
                non_h264,
                Some(&selection),
            ),
            super::ffmpeg_ppm_decode_command(
                path,
                &frame_args,
                1024,
                2,
                h264_small,
                Some(&selection),
            ),
        ),
        (
            "raw",
            false,
            &raw_tail[..],
            super::ffmpeg_raw_decode_command(
                path,
                &frame_args,
                "1024",
                1,
                h264_small,
                Some(&selection),
            ),
            super::ffmpeg_raw_decode_command(
                path,
                &frame_args,
                "1024",
                1,
                non_h264,
                Some(&selection),
            ),
            super::ffmpeg_raw_decode_command(
                path,
                &frame_args,
                "1024",
                2,
                h264_small,
                Some(&selection),
            ),
        ),
        (
            "png",
            true,
            &png_tail[..],
            super::ffmpeg_png_decode_command(
                path,
                &frame_args,
                "1024",
                1,
                Some(h264_small),
                Some(&selection),
            ),
            super::ffmpeg_png_decode_command(
                path,
                &frame_args,
                "1024",
                1,
                Some(non_h264),
                Some(&selection),
            ),
            super::ffmpeg_png_decode_command(
                path,
                &frame_args,
                "1024",
                2,
                Some(h264_small),
                Some(&selection),
            ),
        ),
    ] {
        assert_eq!(
            args_of(h264_cmd),
            main_args(&want_small_single, autorotate, tail),
            "road={road} single H.264 clip with 60-frame selection on 600-frame metadata"
        );
        assert_eq!(
            args_of(non_h264_cmd),
            main_args(&want_base_single, autorotate, tail),
            "road={road} single non-H.264 clip keeps base args verbatim"
        );
        assert_eq!(
            args_of(burst_cmd),
            main_args(&want_base_burst, autorotate, tail),
            "road={road} burst keeps base args verbatim"
        );
    }

    let png_unknown = super::ffmpeg_png_decode_command(path, &frame_args, "1024", 1, None, None);
    assert_eq!(
        args_of(png_unknown),
        main_args(&want_base_single, true, &png_tail),
        "road=png unknown metadata keeps base args verbatim"
    );
    let png_retry = super::ffmpeg_png_decode_command(
        path,
        &frame_args,
        "1024",
        1,
        Some(h264_small.without_sizing_hint()),
        Some(&selection),
    );
    assert_eq!(
        args_of(png_retry),
        main_args(&want_base_single, true, &png_tail),
        "road=png retry without sizing hint keeps base args verbatim"
    );
}

#[test]
fn decoder_threads_share_cpu_budget_across_active_decodes() {
    let base_cases = [
        (224, 1, 16),
        (64, 1, 16),
        (32, 1, 16),
        (2, 1, 4),
        (4, 2, 4),
        (4, 4, 2),
        (2, 2, 2),
        (8, 4, 4),
        (8, 8, 1),
        (8, 9, 1),
        (16, 8, 4),
        (16, 12, 1),
        (16, 16, 1),
        (224, 8, 8),
        (224, 32, 6),
        (8, 32, 1),
        (1, 0, 2),
        (1, 1, 2),
        (1, 2, 1),
    ];
    for unknown in [None, Some(0)] {
        for (cpus, active, want) in base_cases {
            let got = super::adaptive_decoder_threads(cpus, active, unknown);
            assert_eq!(
                got, want,
                "unknown={unknown:?} cpus={cpus} active={active}: got {got}, want {want}"
            );
        }
    }

    let cases = [
        (0, 0, Some(30_000_000), 1),
        (1, 1, Some(1), 1),
        (1, 1, Some(30_000_000), 1),
        (1, 1, Some(150_000_000), 1),
        (1, 1, Some(3_732_480_000), 1),
        (1, 1, Some(1_000_000_000_000), 1),
        (2, 1, Some(640 * 360 * 60), 2),
        (4, 1, Some(640 * 360 * 60), 2),
        (8, 1, Some(640 * 360 * 60), 2),
        (16, 1, Some(640 * 360 * 130), 2),
        (16, 1, Some(30_000_000), 2),
        (32, 1, Some(30_000_000), 2),
        (64, 1, Some(30_000_000), 2),
        (16, 1, Some(30_000_001), 4),
        (16, 1, Some(640 * 360 * 131), 4),
        (2, 1, Some(640 * 360 * 300), 4),
        (4, 1, Some(640 * 360 * 300), 4),
        (8, 1, Some(1920 * 1080 * 60), 4),
        (16, 1, Some(1920 * 1080 * 72), 4),
        (16, 1, Some(150_000_000), 4),
        (32, 1, Some(150_000_000), 4),
        (64, 1, Some(150_000_000), 4),
        (16, 1, Some(150_000_001), 16),
        (16, 1, Some(1920 * 1080 * 73), 16),
        (4, 1, Some(1280 * 720 * 240), 8),
        (8, 1, Some(1280 * 720 * 240), 16),
        (16, 1, Some(1280 * 720 * 240), 16),
        (16, 1, Some(3840 * 2160 * 30), 16),
        (16, 1, Some(1920 * 1080 * 300), 16),
        (16, 1, Some(1920 * 1080 * 1800), 16),
        (32, 1, Some(1920 * 1080 * 1800), 16),
        (16, 1, Some(1_000_000_000_000), 16),
        // Concurrency >= 2 always keeps base budget, including where budget < the work tier's cap.
        (2, 2, Some(30_000_000), 2),
        (4, 4, Some(30_000_000), 2),
        (16, 2, Some(30_000_000), 16),
        (16, 4, Some(150_000_000), 8),
        (16, 8, Some(30_000_000), 4),
        (16, 12, Some(30_000_000), 1),
        (16, 12, Some(150_000_000), 1),
        (224, 32, Some(30_000_000), 6),
    ];
    for (cpus, active, work, want) in cases {
        let got = super::adaptive_decoder_threads(cpus, active, work);
        assert_eq!(
            got, want,
            "cpus={cpus} active={active} work={work:?}: got {got}, want {want}"
        );
    }
}

#[test]
fn h264_decoded_pixels_prefer_the_selection_then_the_count_then_the_duration() {
    let meta = VideoMetadata {
        width: 1920,
        height: 1080,
        duration_seconds: Some(10.0),
        source_fps: Some(30.0),
        total_frames: Some(240),
        container_frames: Some(240),
        from_container: true,
        single_h264_track: true,
    };
    assert_eq!(
        super::estimated_h264_decoded_pixels(Some(meta), None),
        Some(1920_u64 * 1080 * 240)
    );
    let sel = super::FrameSelection::new(30.0, 240, 240, vec![0, 59]);
    assert_eq!(
        super::estimated_h264_decoded_pixels(Some(meta), Some(&sel)),
        Some(1920_u64 * 1080 * 60)
    );
    assert_eq!(
        super::estimated_h264_decoded_pixels(Some(meta.without_sizing_hint()), None),
        None
    );
    let no_frames = VideoMetadata {
        total_frames: None,
        container_frames: None,
        ..meta
    };
    assert_eq!(
        super::estimated_h264_decoded_pixels(Some(no_frames), None),
        Some(1920_u64 * 1080 * 300)
    );
    let zero_frames = VideoMetadata {
        total_frames: Some(0),
        duration_seconds: None,
        source_fps: None,
        ..no_frames
    };
    assert_eq!(
        super::estimated_h264_decoded_pixels(Some(zero_frames), None),
        None
    );
    assert_eq!(
        super::estimated_h264_decoded_pixels(Some(VideoMetadata { width: 0, ..meta }), None),
        Some(0)
    );
    assert_eq!(
        super::estimated_h264_decoded_pixels(
            Some(VideoMetadata {
                duration_seconds: Some(f64::NAN),
                ..no_frames
            }),
            None
        ),
        None
    );
    assert_eq!(
        super::estimated_h264_decoded_pixels(
            Some(VideoMetadata {
                duration_seconds: Some(f64::MAX),
                source_fps: Some(2.0),
                ..no_frames
            }),
            None
        ),
        None
    );
    assert_eq!(
        super::estimated_h264_decoded_pixels(
            Some(VideoMetadata {
                width: u32::MAX,
                height: u32::MAX,
                total_frames: Some(usize::MAX),
                ..meta
            }),
            None
        ),
        None
    );
    assert_eq!(super::estimated_h264_decoded_pixels(None, None), None);
}

#[test]
fn ffprobe_frame_count_matches_mains_saturating_conversion() {
    let main_frames_in = |duration: Option<f64>, source_fps: Option<f64>| {
        let frames = (duration? * source_fps?).round();
        (frames.is_finite() && frames >= 1.0).then_some(frames as usize)
    };
    let umax_f = usize::MAX as f64;
    let below_umax = f64::from_bits(umax_f.to_bits() - 1);
    let above_umax = f64::from_bits(umax_f.to_bits() + 1);
    let subnormal = f64::MIN_POSITIVE / 2.0;

    let cases = [
        ("nan_dur", "NaN", None, "30/1", Some(30.0)),
        ("pos_inf_dur", "inf", None, "30/1", Some(30.0)),
        ("neg_inf_dur", "-inf", None, "30/1", Some(30.0)),
        ("zero_dur", "0", None, "30/1", Some(30.0)),
        ("neg_dur", "-5.0", None, "30/1", Some(30.0)),
        (
            "subnormal_dur",
            "1e-320",
            Some(subnormal),
            "30/1",
            Some(30.0),
        ),
        (
            "below_umax",
            "18446744073709549568",
            Some(below_umax),
            "1/1",
            Some(1.0),
        ),
        (
            "at_umax",
            "18446744073709551616",
            Some(umax_f),
            "1/1",
            Some(1.0),
        ),
        (
            "above_umax",
            "18446744073709555712",
            Some(above_umax),
            "1/1",
            Some(1.0),
        ),
        (
            "f64_max_x2",
            "1.7976931348623157e308",
            Some(f64::MAX),
            "2/1",
            Some(2.0),
        ),
        ("zero_fps", "10.0", Some(10.0), "0/1", None),
        ("neg_fps", "10.0", Some(10.0), "-30/1", None),
        ("nan_fps", "10.0", Some(10.0), "NaN/1", None),
    ];
    for (label, dur_str, parsed_dur, fps_str, parsed_fps) in cases {
        let json = format!(
            r#"{{"streams":[{{"width":64,"height":64,"duration":"{dur_str}","avg_frame_rate":"{fps_str}"}}]}}"#
        );
        let info = parse_ffprobe_video_info(json.as_bytes()).expect("valid json");
        let want = main_frames_in(parsed_dur, parsed_fps);
        assert_eq!(info.total_frames, want, "case={label} total_frames");
        assert_eq!(info.container_frames, want, "case={label} container_frames");
    }
}

#[test]
fn ffprobe_finite_overflow_frame_count_still_hits_decode_work_limit() {
    let json =
        br#"{"streams":[{"width":64,"height":64,"duration":"1e19","avg_frame_rate":"30/1"}]}"#;
    let info = parse_ffprobe_video_info(json).expect("ffprobe parses");
    assert_eq!(info.total_frames, Some(usize::MAX));
    let metadata = video_metadata_from(info, false).expect("metadata");
    let cfg = VideoFetchConfig::default();
    let selection = super::FrameSelection::from_metadata(metadata, cfg)
        .expect("Even sampling must produce a selection for saturated frame count");
    let err = super::ensure_decode_work_limit(selection.sequential_frames(), &selection, metadata)
        .expect_err("saturated frame count must hit SMG_VIDEO_MAX_DECODE_PIXELS");
    assert!(
        is_video_budget_error(&err),
        "expected video budget error, got {err:?}"
    );
    assert!(
        err.to_string().contains("SMG_VIDEO_MAX_DECODE_PIXELS"),
        "unexpected error message: {err}"
    );
}

#[tokio::test]
async fn decode_video_rejects_an_invalid_long_side_cap() {
    let connector = MediaConnector::new(http_client_builder(), MediaConnectorConfig::default())
        .expect("default connector");
    for value in [0, 505] {
        let cfg = VideoFetchConfig {
            max_long_side_pixel: Some(value),
            ..VideoFetchConfig::default()
        };
        let err = connector
            .fetch_video(MediaSource::InlineBytes(vec![0u8; 16]), cfg)
            .await
            .expect_err("an invalid cap must be rejected");
        assert!(
            matches!(
                err,
                MediaConnectorError::InvalidMaxLongSidePixel { value: got, factor: 28 }
                    if got == value
            ),
            "cap {value}: unexpected error {err:?}"
        );
    }
}

#[tokio::test]
async fn a_url_scheme_the_connector_does_not_fetch_is_refused_before_the_client() {
    let connector = MediaConnector::new(http_client_builder(), MediaConnectorConfig::default())
        .expect("default connector");
    for (url, scheme) in [
        ("ftp://media.example/a.jpg", "ftp"),
        ("file:///etc/hostname", "file"),
    ] {
        let error = connector
            .fetch_image(
                MediaSource::Url(std::sync::Arc::new(url.to_string())),
                ImageFetchConfig::default(),
            )
            .await
            .expect_err("a scheme the connector does not fetch");
        assert!(
            matches!(&error, MediaConnectorError::UnsupportedScheme(got) if got == scheme),
            "{url}: {error:?}"
        );
        assert_eq!(
            error.to_string(),
            format!("unsupported media scheme: {scheme}")
        );
    }
}

fn connector_with_local_root(root: Option<&Path>) -> MediaConnector {
    let config = MediaConnectorConfig {
        allowed_local_media_path: root.map(Path::to_path_buf),
        ..MediaConnectorConfig::default()
    };
    MediaConnector::new(http_client_builder(), config).expect("connector")
}

#[tokio::test]
async fn a_local_path_is_refused_without_a_configured_root() {
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("missing.bin");
    let error = connector_with_local_root(None)
        .allowed_local_path(&path)
        .await
        .expect_err("no root configured");
    assert!(
        matches!(&error, MediaConnectorError::DisallowedLocalPath(got) if *got == path.display().to_string()),
        "{error:?}"
    );
}

#[tokio::test]
async fn a_local_path_under_the_root_comes_back_canonical() {
    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path().canonicalize().expect("canonical root");
    std::fs::create_dir(root.join("sub")).expect("sub directory");
    std::fs::write(root.join("a.bin"), b"x").expect("file");
    let canonical = connector_with_local_root(Some(&root))
        .allowed_local_path(&root.join("sub").join("..").join("a.bin"))
        .await
        .expect("a file under the root");
    assert_eq!(canonical, root.join("a.bin"));
}

#[tokio::test]
async fn a_local_path_that_climbs_out_of_the_root_is_refused() {
    let dir = tempfile::tempdir().expect("temp dir");
    let base = dir.path().canonicalize().expect("canonical base");
    let root = base.join("root");
    std::fs::create_dir(&root).expect("root directory");
    std::fs::write(base.join("outside.bin"), b"x").expect("file");
    let path = root.join("..").join("outside.bin");
    let error = connector_with_local_root(Some(&root))
        .allowed_local_path(&path)
        .await
        .expect_err("a path outside the root");
    assert!(
        matches!(&error, MediaConnectorError::DisallowedLocalPath(got) if *got == path.display().to_string()),
        "{error:?}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a_link_under_the_root_that_points_outside_is_refused() {
    use std::os::unix::fs::symlink;

    let dir = tempfile::tempdir().expect("temp dir");
    let base = dir.path().canonicalize().expect("canonical base");
    let root = base.join("root");
    std::fs::create_dir(&root).expect("root directory");
    std::fs::write(base.join("outside.bin"), b"x").expect("file");
    let link = root.join("link.bin");
    symlink(base.join("outside.bin"), &link).expect("link");
    let error = connector_with_local_root(Some(&root))
        .allowed_local_path(&link)
        .await
        .expect_err("a link that leaves the root");
    assert!(
        matches!(&error, MediaConnectorError::DisallowedLocalPath(got) if *got == link.display().to_string()),
        "{error:?}"
    );
}

#[test]
fn retry_logs_redact_url_credentials_and_query_string() {
    use std::time::Duration;

    use url::Url;

    use super::{redact_url_for_log, retry_error_summary};

    let url = Url::parse(
        "https://user:secret@bucket.example:8443/path/image.png?X-Amz-Signature=deadbeef&token=abc#frag",
    )
    .expect("valid URL");
    let redacted = redact_url_for_log(&url);
    assert_eq!(redacted, "https://bucket.example:8443/path/image.png");
    assert!(!redacted.contains("secret"));
    assert!(!redacted.contains("deadbeef"));
    assert!(!redacted.contains("token"));
    assert!(!redacted.contains("frag"));

    let timeout_summary = retry_error_summary(&MediaConnectorError::Timeout {
        url: url.to_string(),
        budget: Duration::from_secs(5),
    });
    assert_eq!(timeout_summary, "timed out after 5s");
    assert!(!timeout_summary.contains("deadbeef"));
    assert!(!timeout_summary.contains("secret"));
}
