use super::find_frame_end;

fn find_frame_end_scalar(buf: &[u8], from: usize) -> Option<(usize, usize)> {
    (from..buf.len()).find_map(|i| {
        if buf[i..].starts_with(b"\r\n\r\n") {
            Some((i, 4))
        } else if buf[i..].starts_with(b"\n\n") || buf[i..].starts_with(b"\r\r") {
            Some((i, 2))
        } else {
            None
        }
    })
}

fn next_u64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[test]
fn find_frame_end_matches_scalar_exhaustively_for_short_delimiter_alphabet() {
    const ALPHABET: [u8; 3] = *b"\r\na";
    let mut buf = Vec::with_capacity(8);
    let mut buffers_checked = 0usize;
    for len in 0..=8usize {
        let total = 3usize.pow(len as u32);
        for mut code in 0..total {
            buf.clear();
            for _ in 0..len {
                buf.push(ALPHABET[code % 3]);
                code /= 3;
            }
            for from in 0..=len + 2 {
                assert_eq!(
                    find_frame_end(&buf, from),
                    find_frame_end_scalar(&buf, from),
                    "buf={buf:?} from={from}"
                );
            }
            assert_eq!(find_frame_end(&buf, usize::MAX), None);
            buffers_checked += 1;
        }
    }
    assert_eq!(buffers_checked, 9_841);
}

#[test]
fn find_frame_end_matches_scalar_across_2000_random_buffers() {
    let mut state = 0x5eed_cafe_1234_5678u64;
    let mut buf = Vec::with_capacity(256);
    for case in 0..2_000usize {
        let len = (next_u64(&mut state) as usize) % 257;
        buf.clear();
        let mode = case % 4;
        for _ in 0..len {
            let r = next_u64(&mut state);
            let byte = match mode {
                // Dense delimiters and overlaps.
                0 => match r % 5 {
                    0 => b'\r',
                    1 => b'\n',
                    _ => b'a' + (r % 26) as u8,
                },
                // Realistic SSE stream with long non-delimiter spans (exercises SIMD stride).
                1 => match r % 64 {
                    0 => b'\n',
                    1 => b'\r',
                    _ => b'a' + (r % 26) as u8,
                },
                // Single-delimiter lines and trailing edge bytes.
                2 => match r % 16 {
                    0 => b'\n',
                    1 => b'\r',
                    _ => b' ',
                },
                // Pure non-delimiter payload with optional late delimiter.
                _ => b'x',
            };
            buf.push(byte);
        }
        if mode == 3 && len >= 4 {
            let tail = match case % 12 {
                3 => &b"\r\n\r\n"[..],
                7 => &b"\n\n"[..],
                _ => &b"\r\r"[..],
            };
            let start = len - tail.len();
            buf[start..].copy_from_slice(tail);
        }
        for from in 0..=len + 1 {
            assert_eq!(
                find_frame_end(&buf, from),
                find_frame_end_scalar(&buf, from),
                "case={case} mode={mode} len={len} from={from}"
            );
        }
        assert_eq!(find_frame_end(&buf, usize::MAX), None);
    }
}

#[test]
fn find_frame_end_handles_explicit_edge_cases() {
    assert_eq!(find_frame_end(b"", 0), None);
    assert_eq!(find_frame_end(b"\r", 0), None);
    assert_eq!(find_frame_end(b"\n", 0), None);
    assert_eq!(find_frame_end(b"\r\n", 0), None);
    assert_eq!(find_frame_end(b"\r\n\r", 0), None);
    assert_eq!(find_frame_end(b"\r\n\n", 0), Some((1, 2)));
    assert_eq!(find_frame_end(b"\r\r\n", 0), Some((0, 2)));
    assert_eq!(find_frame_end(b"\r\n\r\n", 0), Some((0, 4)));
    assert_eq!(find_frame_end(b"\r\n\r\r", 0), Some((2, 2)));
    assert_eq!(
        find_frame_end(b"event: message\ndata: ok\n\n", 0),
        Some((23, 2))
    );
    assert_eq!(
        find_frame_end(b"event: message\r\ndata: ok\r\n\r\n", 0),
        Some((24, 4))
    );
    assert_eq!(find_frame_end(b"a\n\nb\r\n\r\n", 2), Some((4, 4)));
    assert_eq!(find_frame_end(b"a\n\nb\r\n\r\n", 8), None);
    assert_eq!(find_frame_end(b"a\n\nb\r\n\r\n", 99), None);
}
