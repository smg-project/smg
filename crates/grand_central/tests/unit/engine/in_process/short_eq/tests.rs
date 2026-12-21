use super::*;

fn padded(len: usize, shift: usize, salt: u8) -> Vec<u8> {
    let mut buf = vec![salt; shift];
    buf.extend((0..len).map(|i| b'a' + (i % 26) as u8));
    buf.push(!salt);
    buf
}

#[test]
fn every_length_up_to_80_matches_slice_equality() {
    for len in 0..=80_usize {
        for shift in 0..8_usize {
            let first = padded(len, shift, 0x11);
            let mut second = padded(len, shift, 0xee);
            let range = shift..shift + len;
            let a = &first[range.clone()];
            assert!(bytes_eq(a, &second[range.clone()]), "eq {len}@{shift}");
            assert!(
                outlined_bytes(a, &second[range.clone()]),
                "outline eq {len}@{shift}"
            );
            let a_str = std::str::from_utf8(a).expect("ascii");
            let b_str = std::str::from_utf8(&second[range.clone()]).expect("ascii");
            assert!(eq(a_str, b_str));
            assert!(outlined(a_str, b_str));

            for at in 0..len {
                for flipped in [a[at] ^ 0x01, a[at] ^ 0x80, 0x00, 0xff] {
                    if flipped == a[at] {
                        continue;
                    }
                    second[shift + at] = flipped;
                    let b = &second[range.clone()];
                    assert!(!bytes_eq(a, b), "ne {len}@{shift} idx {at}");
                    assert!(!bytes_eq(b, a), "ne rev {len}@{shift} idx {at}");
                    assert!(!outlined_bytes(a, b), "outline ne {len}@{shift} idx {at}");
                    assert!(
                        !outlined_bytes(b, a),
                        "outline ne rev {len}@{shift} idx {at}"
                    );
                }
                second[shift + at] = a[at];
            }
        }
        let a: Vec<u8> = (0..len).map(|i| b'a' + (i % 26) as u8).collect();
        for other_len in [0, len.saturating_sub(1), len + 1, 32, 64, 80] {
            if other_len == len {
                continue;
            }
            let b: Vec<u8> = (0..other_len).map(|i| b'a' + (i % 26) as u8).collect();
            assert!(!bytes_eq(&a, &b), "len {len} vs {other_len}");
            assert!(!outlined_bytes(&a, &b), "outline {len} vs {other_len}");
        }
    }
}

#[test]
fn utf8_and_case_sensitivity() {
    let cases = [
        ("a", "A"),
        ("ab", "aB"),
        ("abcd", "Abcd"),
        ("bench-model", "Bench-model"),
        ("bench-model", "bench-Model"),
        ("x-smg-routing-key", "X-smg-routing-key"),
        ("x-smg-routing-key", "x-smg-routing-keY"),
        (
            "meta-llama/Llama-3.1-8B-Instruct-long",
            "meta-llama/Llama-3.1-8B-instruct-long",
        ),
        ("é", "è"),
        ("αβγδεζηθ", "αβγδεζηι"),
        ("🚀model-name", "🚀model-namf"),
        ("model-🚀-padding-17bytes", "model-🛸-padding-17bytes"),
        (
            "utf8-longer-than-thirty-two-bytes-αβγδεζηθ",
            "utf8-longer-than-thirty-two-bytes-αβγδεζηι",
        ),
        (
            "utf8-longer-than-sixty-four-bytes-model-name-padding-for-fallback-αβγδεζηθ",
            "utf8-longer-than-sixty-four-bytes-model-name-padding-for-fallback-αβγδεζηι",
        ),
    ];
    for (a, b) in cases {
        assert!(eq(a, a), "self eq {a}");
        assert!(outlined(a, a), "outline self eq {a}");
        assert!(!eq(a, b), "ne {a} vs {b}");
        assert!(!eq(b, a), "ne rev {b} vs {a}");
        assert!(!outlined(a, b), "outline ne {a} vs {b}");
        assert!(!outlined(b, a), "outline ne rev {b} vs {a}");
    }
}

#[test]
fn matching_bit_flips_across_chunks_do_not_cancel() {
    let a32 = [b'a'; 32];
    let mut b32 = a32;
    b32[0] ^= 0x01;
    b32[16] ^= 0x01;
    assert!(!bytes_eq(&a32, &b32));
    assert!(!bytes_eq(&b32, &a32));
    assert!(!outlined_bytes(&a32, &b32));
    assert!(!outlined_bytes(&b32, &a32));

    let a64 = [b'a'; 64];
    let mut b64 = a64;
    b64[0] ^= 0x01;
    b64[32] ^= 0x01;
    assert!(!bytes_eq(&a64, &b64));
    assert!(!bytes_eq(&b64, &a64));
    assert!(!outlined_bytes(&a64, &b64));
    assert!(!outlined_bytes(&b64, &a64));
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "both slices are at least a chunk long")]
fn ends_eq_rejects_short_slices() {
    let _ = ends_eq::<8>(b"a", b"b");
}
