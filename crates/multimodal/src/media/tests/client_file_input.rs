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
        ffmpeg_decode_command(1, true),
        ffmpeg_decode_command(1, false),
        ffmpeg_seek_decode_command(1, "2.5"),
    ] {
        let args = args_of(&command);
        assert_eq!(args.last().map(String::as_str), Some("-i"));
        assert_lists_ahead_of(&args, args.len() - 1);
    }
}

#[test]
fn opencv_takes_a_client_file_only_in_a_listed_container() {
    let listed: [(&[u8], &str); 5] = [
        (b"\0\0\0\x18ftypisom", "mov"),
        (&[0x1a, 0x45, 0xdf, 0xa3], "matroska"),
        (b"RIFF\0\0\0\0AVI ", "avi"),
        (b"OggS", "ogg"),
        (&[0x00, 0x00, 0x01, 0xba], "mpeg"),
    ];
    for (bytes, demuxer) in listed {
        assert!(opencv_takes_client_file(bytes), "{bytes:?}");
        assert!(CLIENT_FILE_FORMATS.split(',').any(|name| name == demuxer));
    }

    let others: [&[u8]; 4] = [b"", b"unknown", b"RIFF\0\0\0\0WAVE", b"\0\0\0\x18ftyp"];
    for bytes in others {
        assert!(!opencv_takes_client_file(bytes), "{bytes:?}");
    }
}
