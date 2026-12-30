//! Recorded hashes: two processes of different releases that differ in one find no block of each
//! other's, and nothing reports it. No process uses the rule of the media rows yet.

use super::*;
use crate::request_prefix_hashes;

const TOKENS: [u32; 12] = [11, 22, 33, 44, 55, 66, 77, 88, 99, 110, 121, 132];
const BLOCK: usize = 4;
/// The gateway's seed for `cache_salt=salty`, as its own test records it.
const PARTITION_SEED: u64 = 0xf751_7235_951d_7a8a;

fn token_block(lora_name: Option<&str>, cache_salt: Option<&str>) -> u64 {
    content_hash_with_seed(&TOKENS[..BLOCK], namespace_seed(lora_name, cache_salt)).0
}

fn text_window(seed: u64) -> u64 {
    request_text_hashes_with_seed(b"abcd", BLOCK, seed)[0].0
}

fn media_block(index: usize, cache_salt: Option<&str>, spans: &[(&str, usize, usize)]) -> u64 {
    let media: Vec<MediaSpan<'_>> = spans
        .iter()
        .map(|&(identifier, offset, length)| MediaSpan {
            identifier,
            offset,
            length,
        })
        .collect();
    let seed = namespace_seed(None, cache_salt);
    request_content_hashes_with_media(&TOKENS, BLOCK, seed, &media)[index].0
}

fn chained(position: usize) -> u64 {
    let contents: Vec<ContentHash> = TOKENS
        .chunks(BLOCK)
        .map(|block| content_hash_with_seed(block, namespace_seed(None, None)))
        .collect();
    request_prefix_hashes(&contents)[position].0
}

/// The values come from the C reference implementation of XXH3, not from this crate.
#[test]
fn each_input_of_the_recipe_hashes_to_its_recorded_value() {
    let salt = Some("salty");
    let inputs = [
        (
            "no namespace",
            token_block(None, None),
            0x3923_808a_6fc8_987a,
        ),
        (
            "empty LoRA name and salt",
            token_block(Some(""), Some("")),
            0x3923_808a_6fc8_987a,
        ),
        (
            "LoRA name",
            token_block(Some("adapter"), None),
            0x1960_e427_d069_8349,
        ),
        ("cache salt", token_block(None, salt), 0xcb86_b5cc_4a05_48cc),
        (
            "LoRA name and cache salt",
            token_block(Some("adapter"), salt),
            0x51c3_c060_80f7_02da,
        ),
        ("text", text_window(XXH3_SEED), 0x2362_a320_a73b_5d8d),
        (
            "text under a cache partition",
            text_window(PARTITION_SEED),
            0x5ce4_0b24_3ac7_0bf4,
        ),
        (
            "media from the block's start",
            media_block(0, None, &[("img-a", 0, 8)]),
            0x7a60_295e_aef3_341d,
        ),
        (
            "media from an earlier block",
            media_block(1, None, &[("img-a", 0, 8)]),
            0xc320_6012_e09e_d9d0,
        ),
        (
            "two media items",
            media_block(0, None, &[("img-a", 1, 2), ("img-b", 3, 1)]),
            0x02bc_1602_aa22_8109,
        ),
        (
            "media under a cache salt",
            media_block(0, salt, &[("img-a", 0, 4)]),
            0xf1f5_cce8_e588_4937,
        ),
        ("first block of a chain", chained(0), 0x3923_808a_6fc8_987a),
        ("second block of a chain", chained(1), 0x528b_2dec_d4f2_f57f),
        ("third block of a chain", chained(2), 0xa9a0_477f_01b0_a3ad),
    ];
    let moved: Vec<String> = inputs
        .iter()
        .filter(|(_, hash, recorded)| hash != recorded)
        .map(|(input, hash, recorded)| format!("{input}: {hash:#018x}, recorded {recorded:#018x}"))
        .collect();
    assert!(moved.is_empty(), "hashes moved:\n{}", moved.join("\n"));
}
