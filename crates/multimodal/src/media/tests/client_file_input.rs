//! Every ffmpeg and ffprobe run on a client file names the file protocol
//! alone and the demuxers it may open, ahead of its input, and the OpenCV
//! decoder is handed only a file whose leading bytes read as a container of
//! that list. The commands are built and read; no decoder runs.

use super::super::*;

fn args_of(command: &Command) -> Vec<String> {
    command
        .as_std()
        .get_args()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
}

/// Both lists of [`CLIENT_FILE_INPUT`] stand in `args` ahead of `input`.
fn assert_lists_ahead_of(args: &[String], input: usize) {
    for list in CLIENT_FILE_INPUT.chunks(2) {
        let at = args.windows(2).position(|pair| pair == list);
        assert!(
            at.is_some_and(|at| at < input),
            "{list:?} ahead of the input in {args:?}"
        );
    }
}

#[test]
fn every_run_on_a_client_file_names_its_lists_ahead_of_the_input() {
    let file = Path::new("clip.mp4");

    let probe = args_of(&ffprobe_command(&["-v", "error"], file));
    assert_eq!(probe.last().map(String::as_str), Some("clip.mp4"));
    assert_lists_ahead_of(&probe, probe.len() - 1);

    let input = args_of(&ffmpeg_input_command(&["-nostdin"], file));
    assert_eq!(&input[input.len() - 2..], ["-i", "clip.mp4"]);
    assert_lists_ahead_of(&input, input.len() - 2);

    for command in [
        ffmpeg_decode_command(1, true, file),
        ffmpeg_decode_command(1, false, file),
        ffmpeg_seek_decode_command(1, "2.5", file),
    ] {
        let args = args_of(&command);
        assert!(args.ends_with(&["-i", "clip.mp4", "-map", "0:v:0"].map(String::from)));
        assert_lists_ahead_of(&args, args.len() - 4);
    }
}

#[test]
fn opencv_takes_a_client_file_only_in_a_listed_container() {
    // A transport stream: the sync byte at the start of three packets.
    let packets = |first: usize, spacing: usize| {
        let mut bytes = vec![0; first + 2 * spacing + 1];
        for packet in 0..3 {
            bytes[first + packet * spacing] = 0x47;
        }
        bytes
    };
    let (ts, m2ts) = (packets(0, 188), packets(4, 192));
    let asf = [
        0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62, 0xce,
        0x6c,
    ];
    let listed: [(&[u8], &str); 13] = [
        (b"\0\0\0\x18ftypisom", "mov"),
        (b"\0\0\0\x6cmoov\0\0\0\x6c", "mov"),
        (b"\0\0\0\x08wide\0\0\0\x08", "mov"),
        (b"\0\0\0\x0cpnot\0\0\0\x0c", "mov"),
        (&[0x1a, 0x45, 0xdf, 0xa3], "matroska"),
        (b"RIFF\0\0\0\0AVI ", "avi"),
        (b"OggS", "ogg"),
        (&[0x00, 0x00, 0x01, 0xba], "mpeg"),
        (b"GIF89a", "gif"),
        (&ts, "mpegts"),
        (&m2ts, "mpegts"),
        (b"FLV\x01\x05", "flv"),
        (&asf, "asf"),
    ];
    for (bytes, demuxer) in listed {
        assert!(opencv_takes_client_file(bytes), "{bytes:?}");
        assert!(CLIENT_FILE_FORMATS.split(',').any(|name| name == demuxer));
    }

    // A sync byte that misses the second packet reads as no stream.
    let mut unsynced = ts.clone();
    unsynced[188] = 0;
    let others: [&[u8]; 5] = [
        b"",
        b"unknown",
        b"RIFF\0\0\0\0WAVE",
        b"\0\0\0\x18ftyp",
        &unsynced,
    ];
    for bytes in others {
        assert!(!opencv_takes_client_file(bytes), "{bytes:?}");
    }
}

/// A DSD stream file keeps its decode by the external decoder, which the
/// audio decoder's rate bound names as the reader of DSD rates.
#[test]
fn a_dsd_stream_file_is_opened_by_its_demuxer() {
    assert!(CLIENT_FILE_FORMATS.split(',').any(|name| name == "dsf"));
}
