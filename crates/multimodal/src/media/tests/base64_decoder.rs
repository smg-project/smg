//! The engine a data URL's payload is decoded with, against the `STANDARD`
//! engine: the same bytes, the same error (its variant and its offset) and the
//! same capacity on every input, on whichever side of its detection the core
//! falls.

use base64::{alphabet, engine::general_purpose::STANDARD, DecodeError};

use super::super::*;

/// A deterministic byte stream: `len` bytes from `seed`.
fn bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 24) as u8
        })
        .collect()
}

/// `BASE64_DECODER`'s decode of `input` is `STANDARD`'s: the same bytes and
/// the same capacity, or the same error (variant and offset), to the character
/// in `{}`, `{:#}` and `{:?}`.
fn same_as_engine(input: &[u8], label: &str) {
    let ours = BASE64_DECODER.decode(input);
    let engine = STANDARD.decode(input);
    match (&ours, &engine) {
        (Ok(ours), Ok(engine)) => {
            assert_eq!(ours, engine, "{label}");
            assert_eq!(ours.capacity(), engine.capacity(), "{label}: capacity");
        }
        (Err(ours), Err(engine)) => {
            assert_eq!(ours, engine, "{label}");
            assert_eq!(
                format!("{ours} {ours:?}"),
                format!("{engine} {engine:?}"),
                "{label}"
            );
        }
        _ => panic!("{label}: {ours:?} against the engine's {engine:?}"),
    }
}

/// Every length from 0 to 300 of a valid text, with each padding the engine
/// writes, and with its padding dropped (which the engine refuses).
#[test]
fn every_length_decodes_as_the_engine_does() {
    for raw in 0..=225 {
        let text = STANDARD.encode(bytes(raw, raw as u64));
        same_as_engine(text.as_bytes(), &format!("{raw} bytes"));
        let unpadded = text.trim_end_matches('=');
        same_as_engine(unpadded.as_bytes(), &format!("{raw} bytes unpadded"));
    }
    for len in 0..=300 {
        let text: Vec<u8> = bytes(len, 7)
            .iter()
            .map(|byte| alphabet::STANDARD.as_str().as_bytes()[usize::from(byte % 64)])
            .collect();
        same_as_engine(&text, &format!("{len} alphabet characters"));
    }
}

/// Each of the 256 byte values at each position of a 64-character text, and
/// at the first, middle and last positions, around the last group and on both
/// sides of every 32-character border of a 1,536-character text: the same
/// bytes or the same error, with the engine's offset.
#[test]
fn every_byte_at_every_position_decodes_as_the_engine_does() {
    let short = STANDARD.encode(bytes(48, 1));
    let long = STANDARD.encode(bytes(1150, 2));
    assert_eq!((short.len(), long.len()), (64, 1536));
    for position in 0..short.len() {
        for value in 0..=255u8 {
            let mut text = short.clone().into_bytes();
            text[position] = value;
            same_as_engine(&text, &format!("64 characters, byte {value} at {position}"));
        }
    }
    let n = long.len();
    let borders = (32..n)
        .step_by(32)
        .flat_map(|border| [border - 1, border, border + 1]);
    let ends = [0, 1, n / 2, n - 9, n - 8, n - 5, n - 4, n - 3, n - 2, n - 1];
    for position in ends.into_iter().chain(borders) {
        for value in 0..=255u8 {
            let mut text = long.clone().into_bytes();
            text[position] = value;
            same_as_engine(
                &text,
                &format!("1536 characters, byte {value} at {position}"),
            );
        }
    }
}

/// The last group and the groups before it: texts whose last group is each
/// kind (four characters, two and three with their padding), a corruption in
/// the group before the last and in the first character of the last group
/// (with its offset), `=` at every position, set trailing bits and a length of
/// one more than a multiple of four.
#[test]
fn the_last_group_and_the_groups_before_it_decode_as_the_engine_does() {
    for raw in [30, 31, 32, 33, 300, 301, 302] {
        let text = STANDARD.encode(bytes(raw, raw as u64)).into_bytes();
        let n = text.len();
        let last = (n - 1) / 4 * 4;
        same_as_engine(&text, &format!("{raw} bytes"));
        for (position, label) in [(last - 1, "last bulk group"), (last, "last group's first")] {
            let mut corrupt = text.clone();
            corrupt[position] = b'*';
            same_as_engine(&corrupt, &format!("{raw} bytes, {label} corrupt"));
            let error = BASE64_DECODER.decode(&corrupt).unwrap_err();
            assert_eq!(
                error,
                DecodeError::InvalidByte(position, b'*'),
                "{raw} bytes, {label}"
            );
        }
        for position in 0..n {
            let mut padded = text.clone();
            padded[position] = b'=';
            same_as_engine(&padded, &format!("{raw} bytes, = at {position}"));
        }
        let mut trailing = text.clone();
        let symbol = text.iter().rposition(|&byte| byte != b'=').unwrap_or(0);
        trailing[symbol] = b'/';
        same_as_engine(&trailing, &format!("{raw} bytes, trailing bits"));
        let mut long = text.clone();
        long.push(b'A');
        same_as_engine(&long, &format!("{raw} bytes, one character more"));
    }
}

/// Whitespace, line breaks and the URL-safe alphabet's two characters: refused
/// as the engine refuses them.
#[test]
fn bytes_outside_the_alphabet_are_refused_as_the_engine_refuses_them() {
    let text = STANDARD.encode(bytes(600, 3));
    for (position, inserted) in [(0, " "), (76, "\n"), (400, "\r\n"), (799, "\t")] {
        let mut broken = text.clone();
        broken.insert_str(position, inserted);
        same_as_engine(broken.as_bytes(), &format!("{inserted:?} at {position}"));
    }
    for symbol in ['-', '_'] {
        same_as_engine(
            text.replace('+', &symbol.to_string()).as_bytes(),
            &format!("{symbol}"),
        );
        same_as_engine(
            text.replace('/', &symbol.to_string()).as_bytes(),
            &format!("{symbol}"),
        );
    }
}

/// Random texts, valid and corrupted, of lengths 0 to 4,096.
#[test]
fn random_texts_decode_as_the_engine_does() {
    for seed in 0..20_000u64 {
        let raw = bytes(8, seed)[0] as usize * 12 + seed as usize % 12;
        let mut text = STANDARD.encode(bytes(raw.min(3072), seed)).into_bytes();
        let noise = bytes(4, seed ^ 0xFFFF);
        if seed % 2 == 1 && !text.is_empty() {
            let position = usize::from(noise[0]) * 256 + usize::from(noise[1]);
            let position = position % text.len();
            text[position] = noise[2];
        }
        if seed % 5 == 0 {
            text.truncate(usize::from(noise[3]) % (text.len() + 1));
        }
        same_as_engine(&text, &format!("seed {seed}"));
    }
}

/// The limit refuses a text one character past what `limit` bytes need, before
/// any decode, and decodes a text at it.
#[test]
fn the_limit_refuses_before_the_decode_at_its_border() {
    let limit = 3000;
    let text = STANDARD.encode(bytes(limit, 4));
    assert_eq!(
        decode_base64_with_limit(&text, limit, "image", None)
            .unwrap()
            .len(),
        limit
    );
    let over = format!("{text}AAAA");
    let error = decode_base64_with_limit(&over, limit, "image", None).unwrap_err();
    assert!(
        matches!(
            error,
            MediaConnectorError::PayloadTooLarge { limit: 3000, .. }
        ),
        "{error:?}"
    );
    let mut corrupt_over = over.into_bytes();
    corrupt_over[0] = b'*';
    let error = decode_base64_with_limit(
        std::str::from_utf8(&corrupt_over).unwrap(),
        limit,
        "image",
        None,
    )
    .unwrap_err();
    assert!(
        matches!(error, MediaConnectorError::PayloadTooLarge { .. }),
        "{error:?}"
    );
    let short = STANDARD.encode(bytes(limit - 1, 5));
    assert_eq!(
        decode_base64_with_limit(&short, limit, "image", None)
            .unwrap()
            .len(),
        limit - 1
    );
}

/// The decoder takes the crate's AVX2 decode where the core has AVX2 and its
/// scalar decode, `STANDARD`'s own, where it has not: the tests above run the
/// side this core detects.
#[cfg(target_arch = "x86_64")]
#[test]
fn the_decoder_runs_the_side_the_core_detects() {
    let backend = if std::arch::is_x86_feature_detected!("avx2") {
        "Avx2"
    } else {
        "Scalar"
    };
    let decoder = format!("{:?}", *BASE64_DECODER);
    assert!(
        decoder.contains(&format!("backend: {backend}")),
        "{decoder}"
    );
}
