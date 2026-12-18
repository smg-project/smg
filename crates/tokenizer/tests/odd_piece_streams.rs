//! Odd-piece vocabulary stream-decoder parity suite.
//!
//! Builds synthetic vocabularies through the crate's public API for every
//! stream-decoder kind (`ByteLevel`, `ByteFallback` with `Replace` and
//! `Strip`, `Metaspace`, `WordPiece`, and `Tiktoken`) with odd pieces absent
//! from real model files: empty pieces, lone spaces, single/doubled strip or
//! prefix markers, `<0x20>` and special `<0x42>` byte tokens, duplicate piece
//! text under two ids, isolated continuation/lead/overlong/surrogate/`0xF5..=0xFF`
//! bytes, wide pieces crossing window bounds, `> 16 MiB` overflow pieces, and
//! special/added non-special tokens.
//!
//! The oracle is whole [`Tokenizer::decode`] with `skip_special_tokens` both
//! ways across unseeded and seeded (`0`, `1`, `8` ids) streams, mid-stream
//! unknown ids, `finish`, and `clear` (`reset`) reuse. Known odd-input
//! disagreements between streaming and whole `decode` are documented and pinned.

#![expect(clippy::expect_used, reason = "test setup and fixture assertions")]
#![expect(
    clippy::print_stdout,
    reason = "summary test prints the suite RESULT line"
)]

use std::sync::Arc;

use base64::{engine::general_purpose::STANDARD, Engine as _};
use llm_tokenizer::{
    sequence::Sequence, traits::Tokenizer as TokenizerTrait, HuggingFaceTokenizer,
    TiktokenTokenizer,
};
use serde_json::json;
use tempfile::TempDir;
use tokenizers::{
    decoders::{
        byte_fallback::ByteFallback, byte_level::ByteLevel as ByteLevelDecoder, fuse::Fuse,
        metaspace::Metaspace, sequence::Sequence as DecoderSequence, strip::Strip,
        wordpiece::WordPiece as WordPieceDecoder, DecoderWrapper,
    },
    models::{
        bpe::{Merges, Vocab, BPE},
        unigram::Unigram,
    },
    normalizers::replace::Replace,
    pre_tokenizers::metaspace::PrependScheme,
    AddedToken, Tokenizer as HfTokenizer,
};

const WALK_SEED: u64 = 0x5EED_0DD0_C0DE_2026;
/// `MAX_ENTRY_LEN + 1` (24-bit inline limit `0xFF_FFFF` + 1 = 16 MiB).
const OVERFLOW_PIECE_LEN: usize = 0x0100_0000;
/// Widest piece built for HuggingFace fixtures: `16 MiB` overflow by default,
/// or `u16::MAX` under `tokenizers-v1` (`tk-encode` rejects longer tokens, so
/// HF tables stay packed there while Tiktoken still exercises `16 MiB` overflow).
#[cfg(feature = "tokenizers-v1")]
const HF_OVERFLOW_PIECE_LEN: usize = u16::MAX as usize;
#[cfg(not(feature = "tokenizers-v1"))]
const HF_OVERFLOW_PIECE_LEN: usize = OVERFLOW_PIECE_LEN;

/// Deterministic SplitMix64 PRNG so walks never depend on time or thread count.
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn index(&mut self, len: usize) -> usize {
        (self.next_u64() as usize) % len
    }
}

/// Deterministic 128-bit digest over `(ids, output, prefix_mismatches)` used to
/// pin exact parity with `main` (`66a5ed7bd`) without hand-modeling window quirks.
struct MainDigest(u64, u64);

impl MainDigest {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325, 0x8422_2325_cbf2_9ce4)
    }

    fn mix(&mut self, mut x: u64) {
        self.0 ^= x;
        self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        self.1 = (self.1.rotate_left(13) ^ (x ^ (x >> 31))).wrapping_mul(0x1000_0000_01b3);
    }

    fn record_bytes(&mut self, bytes: &[u8]) {
        self.mix(bytes.len() as u64);
        for chunk in bytes.chunks(8) {
            let mut buf = [0u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            self.mix(u64::from_le_bytes(buf));
        }
    }

    fn record_unseeded(&mut self, ids: &[u32], out: &str, mm: u32) {
        self.mix(ids.len() as u64);
        for &id in ids {
            self.mix(u64::from(id));
        }
        self.record_bytes(out.as_bytes());
        self.mix(u64::from(mm));
    }

    fn record_seeded(&mut self, seed: &[u32], tail: &[u32], out: &str, mm: u32) {
        self.mix(seed.len() as u64);
        for &id in seed {
            self.mix(u64::from(id));
        }
        self.mix(tail.len() as u64);
        for &id in tail {
            self.mix(u64::from(id));
        }
        self.record_bytes(out.as_bytes());
        self.mix(u64::from(mm));
    }

    fn finish(self) -> (u64, u64) {
        (self.0, self.1)
    }
}

fn lookup_digest(table: &[(&str, bool, u64, u64)], name: &str, skip: bool) -> (u64, u64) {
    table
        .iter()
        .find(|&&(n, s, _, _)| n == name && s == skip)
        .map(|&(_, _, h0, h1)| (h0, h1))
        .expect("missing recorded main digest")
}

/// Exact `(stream, prefix_mismatches)` 128-bit digests recorded on `main`
/// (`66a5ed7bd`) across all 57,682 unseeded lists (identical under `tokenizers-v1`).
const MAIN_PARITY_UNSEEDED_DIGESTS: &[(&str, bool, u64, u64)] = &[
    (
        "byte_level",
        false,
        0xc87e_5f93_ef9d_2f66,
        0xc8d4_b979_5630_10dd,
    ),
    (
        "byte_level",
        true,
        0x2814_0bd4_0cae_1807,
        0x238e_ea2c_4042_507c,
    ),
    (
        "byte_fallback_replace_direct",
        false,
        0x6b65_c934_28a8_35a0,
        0xb804_b6db_a290_13ea,
    ),
    (
        "byte_fallback_replace_direct",
        true,
        0x5aa8_f84c_cca2_abf2,
        0xc8c7_5b46_d07e_919b,
    ),
    (
        "byte_fallback_strip_direct",
        false,
        0xbacc_96cc_f61d_286f,
        0x7790_a497_97dc_91fd,
    ),
    (
        "byte_fallback_strip_direct",
        true,
        0x11c7_2a99_ca27_8cba,
        0x699d_0982_e538_4848,
    ),
    (
        "byte_fallback_replace_dup_byte",
        false,
        0x0f0f_bd13_299e_e190,
        0xd398_2ceb_2761_e63b,
    ),
    (
        "byte_fallback_replace_dup_byte",
        true,
        0x6677_9265_5b86_bdb8,
        0x97df_6b41_a259_3044,
    ),
    (
        "byte_fallback_strip_dup_byte",
        false,
        0xc183_f05d_083d_6396,
        0xf29a_3db5_c626_9610,
    ),
    (
        "byte_fallback_strip_dup_byte",
        true,
        0x4e33_c003_860e_d518,
        0x5a94_04da_9570_1217,
    ),
    (
        "byte_fallback_replace",
        false,
        0x8f4e_b681_e501_90c4,
        0xfd74_6df4_119a_c26c,
    ),
    (
        "byte_fallback_replace",
        true,
        0xb79a_592a_db30_f306,
        0x124a_bbda_4e95_a1e5,
    ),
    (
        "byte_fallback_strip",
        false,
        0xdc61_6d88_da13_6c35,
        0xf283_a03e_7447_3024,
    ),
    (
        "byte_fallback_strip",
        true,
        0x1ab5_9dce_d99e_eb44,
        0xfc34_f9a7_cb75_22b5,
    ),
    (
        "byte_fallback_strip_empty_only",
        false,
        0x666c_3231_15df_9681,
        0x77f9_2a5b_c272_c606,
    ),
    (
        "byte_fallback_strip_empty_only",
        true,
        0x788a_2ad5_1a17_10fa,
        0xd170_20e3_a8b6_3ee0,
    ),
    (
        "byte_fallback_strip_special_byte_only",
        false,
        0xb3ac_d482_e4f8_3205,
        0x058d_ff1e_f57a_646f,
    ),
    (
        "byte_fallback_strip_special_byte_only",
        true,
        0x9c40_58f8_f061_7dd7,
        0x3688_92a2_9f28_8ae0,
    ),
    (
        "metaspace_always",
        false,
        0x54cb_27bf_00df_2851,
        0x2aae_142d_766d_3f47,
    ),
    (
        "metaspace_always",
        true,
        0xea5b_1b73_1688_797d,
        0x3d09_feb5_51c6_77b8,
    ),
    (
        "metaspace_first",
        false,
        0xa4bc_cfe1_1785_5ab3,
        0x1f7a_eb54_d9af_5e79,
    ),
    (
        "metaspace_first",
        true,
        0x6dd1_1e8f_1465_b971,
        0xb1e5_3bcb_bd92_5002,
    ),
    (
        "metaspace_never",
        false,
        0x9409_3af6_1dda_4cc0,
        0xeaaa_b7b3_a226_adaa,
    ),
    (
        "metaspace_never",
        true,
        0x6ffb_39e9_cb88_4765,
        0x843e_447e_cf9b_6ea7,
    ),
    (
        "wordpiece_cleanup",
        false,
        0xb8e7_672a_d7e3_d225,
        0x2f29_29d0_592b_14b6,
    ),
    (
        "wordpiece_cleanup",
        true,
        0x534f_dda1_9290_68c9,
        0x1b86_2934_f2ba_4984,
    ),
    (
        "wordpiece_raw",
        false,
        0xfc60_9591_f4e7_3d1d,
        0x5857_c8ef_1e07_12d7,
    ),
    (
        "wordpiece_raw",
        true,
        0xc0d7_e8a2_9a58_ebac,
        0xe862_d9f4_03e6_9475,
    ),
    (
        "tiktoken",
        false,
        0xdb9c_ca30_054d_ab64,
        0x234c_1c50_fc4d_6da2,
    ),
    (
        "tiktoken",
        true,
        0x3f03_9779_5229_9a9a,
        0xd359_54f6_3ec8_819a,
    ),
];

/// Exact `(out, prefix_mismatches)` 128-bit digests recorded on `main`
/// (`66a5ed7bd`) across all 6,664 seeded call sequences (identical under `tokenizers-v1`).
const MAIN_PARITY_SEEDED_DIGESTS: &[(&str, bool, u64, u64)] = &[
    (
        "byte_level",
        false,
        0xb8d6_9d41_8762_5ecc,
        0xa4e9_20c9_1a2d_77a1,
    ),
    (
        "byte_level",
        true,
        0x1e9c_31a4_621b_ceba,
        0x7c8e_0ce4_782e_185d,
    ),
    (
        "byte_fallback_replace_direct",
        false,
        0x9e80_7aaa_9364_922e,
        0x5e4f_378e_7581_3669,
    ),
    (
        "byte_fallback_replace_direct",
        true,
        0x2398_e903_5aa9_a12f,
        0xbad7_83e5_31ba_764f,
    ),
    (
        "byte_fallback_strip_direct",
        false,
        0xa165_2b6f_b01f_8072,
        0x06e7_2f5a_7915_5747,
    ),
    (
        "byte_fallback_strip_direct",
        true,
        0x6c2e_4725_2c36_dde7,
        0x671d_4892_a99b_2dcb,
    ),
    (
        "byte_fallback_replace_dup_byte",
        false,
        0xad96_adf6_d132_4fb8,
        0xdb1b_7c03_bd87_d9ed,
    ),
    (
        "byte_fallback_replace_dup_byte",
        true,
        0xad96_adf6_d132_4fb8,
        0xdb1b_7c03_bd87_d9ed,
    ),
    (
        "byte_fallback_strip_dup_byte",
        false,
        0x1990_37af_bc9d_7df4,
        0x7969_14bc_5977_4a60,
    ),
    (
        "byte_fallback_strip_dup_byte",
        true,
        0x09cf_53f5_8315_6ab4,
        0x987d_5525_69c6_e01e,
    ),
    (
        "byte_fallback_replace",
        false,
        0x747a_1c6c_d8d3_0b19,
        0xf1c9_32cc_e3d7_7e34,
    ),
    (
        "byte_fallback_replace",
        true,
        0xb0f3_4cc7_ea5b_3db2,
        0xee4f_f4ca_a124_d6e7,
    ),
    (
        "byte_fallback_strip",
        false,
        0x996f_c0c8_f2c7_65cb,
        0xc6cd_d5d7_0d28_3e68,
    ),
    (
        "byte_fallback_strip",
        true,
        0x210c_2e10_90e0_c584,
        0x9dbf_dce7_6295_1b91,
    ),
    (
        "byte_fallback_strip_empty_only",
        false,
        0x8fed_5ec1_2e8c_fadc,
        0x601d_fcd3_08bc_7232,
    ),
    (
        "byte_fallback_strip_empty_only",
        true,
        0xa639_0424_743d_cb7e,
        0x60d7_0dd2_70e0_b709,
    ),
    (
        "byte_fallback_strip_special_byte_only",
        false,
        0xfd78_28d4_c2a1_b5aa,
        0xe7d5_87e0_06d4_878a,
    ),
    (
        "byte_fallback_strip_special_byte_only",
        true,
        0x6f1e_dd5f_bd13_aed8,
        0xa653_4b2e_f038_1d0c,
    ),
    (
        "metaspace_always",
        false,
        0x2923_266e_3f8e_bd36,
        0xc46b_3f83_4ccc_f9c2,
    ),
    (
        "metaspace_always",
        true,
        0x2db0_f21a_7c0a_60c8,
        0x5eae_69b6_aa48_1a41,
    ),
    (
        "metaspace_first",
        false,
        0x2923_266e_3f8e_bd36,
        0xc46b_3f83_4ccc_f9c2,
    ),
    (
        "metaspace_first",
        true,
        0x2db0_f21a_7c0a_60c8,
        0x5eae_69b6_aa48_1a41,
    ),
    (
        "metaspace_never",
        false,
        0xabfa_6539_3783_453c,
        0x7ac1_6508_d9b2_ebb2,
    ),
    (
        "metaspace_never",
        true,
        0x1662_39c4_1b55_15a6,
        0x0803_2cc3_2fbb_2388,
    ),
    (
        "wordpiece_cleanup",
        false,
        0xd561_ee3e_7fc8_08ce,
        0xb0ee_c0d2_d77b_f5d8,
    ),
    (
        "wordpiece_cleanup",
        true,
        0x74c9_dc0f_97a1_2c40,
        0xa278_6cf0_fd8b_c90f,
    ),
    (
        "wordpiece_raw",
        false,
        0x8f2e_365e_7d14_2231,
        0xcba7_78b9_9fe7_bb90,
    ),
    (
        "wordpiece_raw",
        true,
        0x045c_c232_90ac_50f3,
        0xa2c0_7abf_b80a_3d48,
    ),
    (
        "tiktoken",
        false,
        0x605c_82f7_654b_9ab2,
        0xc505_1981_4722_d3a0,
    ),
    (
        "tiktoken",
        true,
        0x0684_9b56_4ab8_c091,
        0x9b39_e9bc_704f_54de,
    ),
];

/// Exact 128-bit digests recorded on `main` (`66a5ed7bd`) over the 99,640-stream
/// exhaustive ByteFallback quirk space (`{1, 7, 11, 15, 36, sp_bos}` len `1..=5`
/// plus `[11] + {7, 11, 15, 36, sp_bos}^5`, identical under `tokenizers-v1`).
const MAIN_QUIRK_SPACE_DIGESTS: &[(&str, bool, u64, u64)] = &[
    (
        "byte_fallback_replace_direct",
        false,
        0x8e51_c2a8_f096_a40a,
        0x84ae_78e4_ba88_c555,
    ),
    (
        "byte_fallback_replace_direct",
        true,
        0xa1ab_3146_616d_8fb4,
        0xec24_e7f9_86b4_a8a8,
    ),
    (
        "byte_fallback_strip_direct",
        false,
        0xa197_251c_18d5_94b6,
        0x48c5_cfaf_2e81_1df6,
    ),
    (
        "byte_fallback_strip_direct",
        true,
        0x74dc_bd27_dfaf_98fe,
        0xc1c7_7bef_d892_c3fa,
    ),
    (
        "byte_fallback_replace_dup_byte",
        false,
        0x296b_690e_fa77_0dd2,
        0xa457_c6cd_9667_106e,
    ),
    (
        "byte_fallback_replace_dup_byte",
        true,
        0x29ab_3f57_75c0_2803,
        0xfdb0_fa14_a524_b268,
    ),
    (
        "byte_fallback_strip_dup_byte",
        false,
        0xa1d4_ff11_8b4c_e9e3,
        0xb4a1_3736_09db_31ac,
    ),
    (
        "byte_fallback_strip_dup_byte",
        true,
        0x2013_543d_afb3_b992,
        0xb6ae_a662_dddc_3867,
    ),
];

/// Exhaustive ByteFallback quirk sequences: length `1..=5` over
/// `{1, 7, 11, 15, 36, sp_bos}` (`9,330`) plus `[11] + {7, 11, 15, 36, sp_bos}^5` (`3,125`).
fn quirk_space_lists(sp_bos: u32) -> Vec<Vec<u32>> {
    fn dfs(alpha: &[u32], target: usize, cur: &mut Vec<u32>, out: &mut Vec<Vec<u32>>) {
        if cur.len() == target {
            out.push(cur.clone());
            return;
        }
        for &id in alpha {
            cur.push(id);
            dfs(alpha, target, cur, out);
            cur.pop();
        }
    }
    let alpha6 = [1u32, 7, 11, 15, 36, sp_bos];
    let alpha5 = [7u32, 11, 15, 36, sp_bos];
    let mut lists = Vec::with_capacity(12_455);
    let mut cur = Vec::with_capacity(6);
    for len in 1..=5 {
        dfs(&alpha6, len, &mut cur, &mut lists);
    }
    cur.push(11);
    dfs(&alpha5, 6, &mut cur, &mut lists);
    cur.pop();
    lists
}

fn stream_fast_into(tok: &Arc<dyn TokenizerTrait>, ids: &[u32], skip: bool) -> (String, u32) {
    let mut seq = Sequence::new_with_options(Arc::clone(tok), skip);
    let mut out = String::new();
    for &id in ids {
        let _ = seq.append_token_into(id, &mut out).expect("step");
    }
    out.push_str(&seq.finish().expect("finish"));
    (out, seq.prefix_mismatches())
}

/// GPT-2 `bytes_to_unicode` mapping so a `ByteLevel` vocabulary can hold any
/// arbitrary raw byte sequence.
fn byte_level_piece(bytes: &[u8]) -> String {
    let mut map = ['\0'; 256];
    let mut next_escape = 0x100u32;
    for byte in 0..=u8::MAX {
        let printable = (b'!'..=b'~').contains(&byte)
            || (0xA1..=0xAC).contains(&byte)
            || (0xAE..=0xFF).contains(&byte);
        let code = if printable {
            u32::from(byte)
        } else {
            let c = next_escape;
            next_escape += 1;
            c
        };
        map[usize::from(byte)] = char::from_u32(code).expect("valid byte-level unicode char");
    }
    bytes.iter().map(|&b| map[usize::from(b)]).collect()
}

/// Index into `bytes` where a trailing incomplete (potentially valid) UTF-8
/// sequence begins, matching `Sequence::finish`'s EOF cut rule.
fn trailing_incomplete_utf8_start(bytes: &[u8]) -> usize {
    let max_back = bytes.len().min(3);
    for back in 1..=max_back {
        let start = bytes.len() - back;
        let lead = bytes[start];
        let needed = match lead {
            0xC2..=0xDF => 2,
            0xE0..=0xEF => 3,
            0xF0..=0xF4 => 4,
            _ => continue,
        };
        if back >= needed {
            continue;
        }
        if std::str::from_utf8(&bytes[start..]).is_err_and(|e| e.error_len().is_none()) {
            return start;
        }
    }
    bytes.len()
}

/// Stream `ids` through both `Sequence::append_token` and
/// `Sequence::append_token_into`, asserting identical per-step output and
/// `prefix_mismatches`.
fn run_unseeded(
    tok: &Arc<dyn TokenizerTrait>,
    ids: &[u32],
    skip: bool,
    rejects_unknown: bool,
) -> (String, u32) {
    let mut seq = Sequence::new_with_options(Arc::clone(tok), skip);
    let mut seq_into = Sequence::new_with_options(Arc::clone(tok), skip);
    let mut out = String::new();
    let mut into_total = String::new();
    for &id in ids {
        let mut step_buf = String::new();
        match (
            seq.append_token(id),
            seq_into.append_token_into(id, &mut step_buf),
        ) {
            (Ok(step), Ok(appended)) => {
                assert_eq!(appended, !step.is_empty(), "append_token_into bool drift");
                assert_eq!(step, step_buf, "append_token vs append_token_into drift");
                out.push_str(&step);
                into_total.push_str(&step_buf);
            }
            (Err(_), Err(_)) if rejects_unknown => {}
            (a, b) => {
                assert!(
                    a.is_ok() && b.is_ok(),
                    "unexpected step result on id={id}: own={a:?} into={b:?}"
                );
            }
        }
    }
    let fin = seq.finish().expect("finish");
    let fin_into = seq_into.finish().expect("finish_into");
    assert_eq!(fin, fin_into, "finish drift between own and into");
    out.push_str(&fin);
    into_total.push_str(&fin_into);
    assert_eq!(out, into_total);
    assert_eq!(seq.prefix_mismatches(), seq_into.prefix_mismatches());
    (out, seq.prefix_mismatches())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    ByteLevel,
    ByteFallbackReplace,
    ByteFallbackStrip,
    Metaspace,
    WordPiece,
    Tiktoken,
}

struct VocabFixture {
    name: &'static str,
    kind: Kind,
    tok: Arc<dyn TokenizerTrait>,
    /// Optional twin with an unused `""` piece forcing `Sequence`'s generic
    /// window road on identical tested ids `0..max_id`.
    window_twin: Option<Arc<dyn TokenizerTrait>>,
    _dir: Option<TempDir>,
    ordinary: u32,
    /// Representative odd pieces for exhaustive pairs (`|pair_odd|^2`).
    pair_odd: Vec<u32>,
    /// Compact subset covering every odd-piece shape for exhaustive triples
    /// (`|triple_odd|^3`).
    triple_odd: Vec<u32>,
    /// Full vocabulary id pool for the seeded pseudo-random walk.
    all_ids: Vec<u32>,
    /// Absent id(s) to exercise mid-stream unknown/rejected steps.
    unknown_ids: Vec<u32>,
    rejects_unknown: bool,
    /// Optional raw-byte decode for byte-stream fixtures (`ByteLevel`/`Tiktoken`)
    /// so we can compute exact EOF cut expectations independently of `Sequence`.
    raw_bytes: Vec<Option<(Vec<u8>, bool)>>,
    /// `ByteFallback` byte-token id -> byte value (and whether special).
    bf_bytes: Vec<Option<(u8, bool)>>,
    /// Seed lists of length 1 and 8 ending on incomplete characters and odd pieces.
    seeds_1: Vec<Vec<u32>>,
    seeds_8: Vec<Vec<u32>>,
    /// Optional split-character sequence `[lead, mid..., end]` that settles to
    /// `split_expected` across an injected unknown/rejected id.
    split_char: Option<(Vec<u32>, &'static str)>,
}

impl VocabFixture {
    /// Expected whole-decode output after applying `Sequence::finish`'s EOF cut
    /// rule for byte-level/Tiktoken streams (`main` baseline Class 1).
    fn expected_byte_stream_whole(&self, ids: &[u32], skip: bool) -> String {
        let mut raw = Vec::new();
        for &id in ids {
            if let Some(Some((bytes, special))) = self.raw_bytes.get(id as usize) {
                if !skip || !*special {
                    raw.extend_from_slice(bytes);
                }
            }
        }
        let cut = trailing_incomplete_utf8_start(&raw);
        String::from_utf8_lossy(&raw[..cut]).into_owned()
    }

    /// Whether `id` is registered for its `<0xHH>` spelling in `byte_fallback_values`.
    fn bf_id_registered(&self, id: u32) -> bool {
        self.tok
            .id_to_token(id)
            .is_some_and(|p| self.tok.token_to_id(&p) == Some(id))
    }

    /// Number of trailing registered `ByteFallback` byte tokens cut at EOF by
    /// `Sequence::finish` (`huggingface.rs` `cut_tail`, baseline Class 1).
    fn bf_trailing_incomplete_cut_len(&self, ids: &[u32], skip: bool) -> usize {
        let mut run = Vec::new();
        for &id in ids.iter().rev() {
            match self.bf_bytes.get(id as usize).copied().flatten() {
                Some((_, true)) if skip => {}
                Some((byte, _)) if self.bf_id_registered(id) => run.push(byte),
                None if skip
                    && self.tok.decode(&[id], true).is_ok_and(|s| s.is_empty())
                    && self.tok.decode(&[id], false).is_ok_and(|s| !s.is_empty()) => {}
                _ => break,
            }
        }
        if run.is_empty() {
            return 0;
        }
        run.reverse();
        run.len() - trailing_incomplete_utf8_start(&run)
    }

    /// Compares step-by-step text, `prefix_mismatches()`, and `finish()`
    /// against `window_twin` whenever present.
    fn assert_window_twin(&self, ids: &[u32], skip: bool) {
        if let Some(ref twin) = self.window_twin {
            let mut s_main = Sequence::new_with_options(Arc::clone(&self.tok), skip);
            let mut s_twin = Sequence::new_with_options(Arc::clone(twin), skip);
            for &id in ids {
                assert_eq!(
                    s_main.append_token(id).expect("step"),
                    s_twin.append_token(id).expect("twin step"),
                    "[{} skip={skip}] step drift vs window twin: ids={ids:?} id={id}",
                    self.name
                );
                assert_eq!(
                    s_main.prefix_mismatches(),
                    s_twin.prefix_mismatches(),
                    "[{} skip={skip}] mismatch count drift vs window twin: ids={ids:?} id={id}",
                    self.name
                );
            }
            assert_eq!(
                s_main.finish().expect("finish"),
                s_twin.finish().expect("twin finish"),
                "[{} skip={skip}] finish drift vs window twin: ids={ids:?}",
                self.name
            );
            assert_eq!(
                s_main.prefix_mismatches(),
                s_twin.prefix_mismatches(),
                "[{} skip={skip}] final mismatch count drift vs window twin: ids={ids:?}",
                self.name
            );
        }
    }

    /// Asserts unseeded stream parity against whole `decode` (plus exact Class 1
    /// EOF cut and `window_twin`), folding every `(ids, stream, mm)` into `digest`
    /// so ByteFallback window-road quirks pin exact `main` (`66a5ed7bd`) output.
    fn assert_unseeded(&self, ids: &[u32], skip: bool, digest: Option<&mut MainDigest>) {
        self.assert_window_twin(ids, skip);

        let whole = self.tok.decode(ids, skip).expect("whole decode");
        let (stream, mm) = run_unseeded(&self.tok, ids, skip, self.rejects_unknown);
        let has_digest = digest.is_some();
        if let Some(d) = digest {
            d.record_unseeded(ids, &stream, mm);
        }
        if stream == whole {
            return;
        }
        match self.kind {
            Kind::Metaspace | Kind::WordPiece => {
                assert_eq!(
                    stream, whole,
                    "[{} skip={skip}] unexpected unseeded mismatch: ids={ids:?} mm={mm}",
                    self.name
                );
            }
            Kind::ByteLevel | Kind::Tiktoken => {
                // Baseline Class 1: `Sequence::finish` drops a trailing
                // incomplete UTF-8 character while whole `decode` renders U+FFFD.
                let expected = self.expected_byte_stream_whole(ids, skip);
                assert_eq!(
                    stream, expected,
                    "[{} skip={skip}] byte stream mismatch beyond EOF cut: ids={ids:?} stream={stream:?} whole={whole:?} expected={expected:?}",
                    self.name
                );
                assert_eq!(
                    mm, 0,
                    "[{} skip={skip}] unexpected prefix_mismatches",
                    self.name
                );
            }
            Kind::ByteFallbackReplace | Kind::ByteFallbackStrip => {
                // Class 1: exact registered trailing incomplete UTF-8 cut at finish().
                let cut_bytes = self.bf_trailing_incomplete_cut_len(ids, skip);
                let cut_suffix = "\u{FFFD}".repeat(cut_bytes);
                if cut_bytes > 0 {
                    if let Some(expected_cut) = whole.strip_suffix(cut_suffix.as_str()) {
                        if stream == expected_cut {
                            assert_eq!(
                                mm, 0,
                                "[{} skip={skip}] unexpected Class 1 prefix_mismatches: ids={ids:?}",
                                self.name
                            );
                            return;
                        }
                    }
                }
                // Quirk classes (collapsed runs, Strip space loss, lost runs) are
                // pinned verbatim to `main` (`66a5ed7bd`) via `MAIN_PARITY_UNSEEDED_DIGESTS`.
                assert!(
                    has_digest,
                    "[{} skip={skip}] unexpected ByteFallback mismatch outside digest pin: ids={ids:?} stream={stream:?} whole={whole:?} mm={mm}",
                    self.name
                );
            }
        }
    }
}

fn build_byte_level() -> VocabFixture {
    let overlong_2 = vec![0xC0u8, 0xAF];
    let overlong_3 = vec![0xE0u8, 0x80, 0xAF];
    let surrogate = vec![0xEDu8, 0xA0, 0x80];
    let f5_to_ff: Vec<u8> = (0xF5..=0xFF).collect();
    let mut wide_incomplete = vec![b'a'; 33];
    wide_incomplete.push(0xE6);
    let over_window = vec![b'w'; 1100];

    let raw_spec: Vec<Vec<u8>> = vec![
        b"<unk>".to_vec(),                      // 0
        b"x".to_vec(),                          // 1 ordinary
        b"hello".to_vec(),                      // 2
        b" world".to_vec(),                     // 3
        Vec::new(),                             // 4 empty piece (non-special)
        b" ".to_vec(),                          // 5 lone space
        b"  ".to_vec(),                         // 6 doubled space
        "\u{2581}".as_bytes().to_vec(),         // 7 marker alone
        "\u{2581}\u{2581}".as_bytes().to_vec(), // 8 marker doubled
        b"<0x20>".to_vec(),                     // 9 <0x20> literal
        b"x".to_vec(),                          // 10 duplicate of id 1
        b" ".to_vec(),                          // 11 duplicate of id 5
        vec![0x80],                             // 12 lone continuation byte
        vec![0xC2],                             // 13 2-byte lead
        vec![0xE6],                             // 14 3-byte lead
        vec![0x97],                             // 15 3-byte mid
        vec![0xA5],                             // 16 3-byte end (E6 97 A5 = 日)
        vec![0xF0],                             // 17 4-byte lead
        vec![0x9F, 0x98, 0x80],                 // 18 4-byte tail (😀)
        overlong_2,                             // 19 overlong C0 AF
        overlong_3,                             // 20 overlong E0 80 AF
        surrogate,                              // 21 surrogate ED A0 80
        vec![0xF5],                             // 22 0xF5
        vec![0xFE],                             // 23 0xFE
        vec![0xFF],                             // 24 0xFF
        f5_to_ff,                               // 25 0xF5..=0xFF
        "\u{FFFD}".as_bytes().to_vec(),         // 26 literal U+FFFD
        wide_incomplete,                        // 27 33B + 0xE6 (> REREAD_PREFIX)
        over_window,                            // 28 1100B (> window)
    ];

    let base_pieces: Vec<String> = raw_spec.iter().map(|b| byte_level_piece(b)).collect();
    let model = Unigram::from(
        base_pieces
            .into_iter()
            .enumerate()
            .map(|(i, p)| (p, -(i as f64) - 1.0))
            .collect(),
        Some(0),
        false,
    )
    .expect("unigram model");
    let mut hf = HfTokenizer::new(model);
    hf.with_decoder(Some(ByteLevelDecoder::default()));
    let sp_lead_s = byte_level_piece(&[0xE7]);
    hf.add_special_tokens([
        AddedToken::from("<s>", true),
        AddedToken::from("</s>", true),
        AddedToken::from("<0x42>", true),
        AddedToken::from("<bad\u{FFFD}>", true),
        AddedToken::from(sp_lead_s.as_str(), true),
    ])
    .expect("specials");
    let added_sp_s = byte_level_piece(b" added");
    let _ = hf.add_tokens([
        AddedToken::from("added_ns", false),
        AddedToken::from(added_sp_s.as_str(), false),
    ]);
    let hf_tok = HuggingFaceTokenizer::from_tokenizer(hf);
    let max_id = hf_tok.vocab_size_with_added_tokens() as u32;
    let tok: Arc<dyn TokenizerTrait> = Arc::new(hf_tok);
    assert_eq!(tok.id_to_token(1), tok.id_to_token(10), "dup piece x");
    assert_eq!(tok.id_to_token(5), tok.id_to_token(11), "dup piece space");
    assert_eq!(tok.id_to_token(4), Some(String::new()), "non-special empty");
    let sp_bos = tok.token_to_id("<s>").expect("bos");
    let sp_eos = tok.token_to_id("</s>").expect("eos");
    let sp_byte = tok.token_to_id("<0x42>").expect("sp byte");
    let sp_fffd = tok.token_to_id("<bad\u{FFFD}>").expect("sp fffd");
    let sp_lead = tok.token_to_id(&sp_lead_s).expect("sp lead");
    let added = tok.token_to_id("added_ns").expect("added");
    let added_sp = tok.token_to_id(&added_sp_s).expect("added sp");

    let mut raw_bytes: Vec<Option<(Vec<u8>, bool)>> = vec![None; max_id as usize];
    for (id, bytes) in raw_spec.into_iter().enumerate() {
        raw_bytes[id] = Some((bytes, false));
    }
    raw_bytes[sp_bos as usize] = Some((b"<s>".to_vec(), true));
    raw_bytes[sp_eos as usize] = Some((b"</s>".to_vec(), true));
    raw_bytes[sp_byte as usize] = Some((b"<0x42>".to_vec(), true));
    raw_bytes[sp_fffd as usize] = Some(("<bad\u{FFFD}>".as_bytes().to_vec(), true));
    raw_bytes[sp_lead as usize] = Some((vec![0xE7], true));
    raw_bytes[added as usize] = Some((b"added_ns".to_vec(), false));
    raw_bytes[added_sp as usize] = Some((b" added".to_vec(), false));

    let pair_odd = vec![
        4, 5, 6, 9, 10, 12, 14, 15, 16, 19, 21, 24, 26, 27, sp_bos, sp_byte, sp_lead, added,
    ];
    let triple_odd = vec![4, 5, 10, 12, 14, 16, 24, sp_bos];
    let all_ids: Vec<u32> = (1..max_id).collect();
    let seeds_1 = vec![
        vec![14],      // incomplete 3-byte lead 0xE6
        vec![17],      // incomplete 4-byte lead 0xF0
        vec![4],       // empty piece
        vec![5],       // lone space
        vec![24],      // 0xFF
        vec![26],      // literal U+FFFD
        vec![27],      // 33B + 0xE6
        vec![sp_bos],  // special
        vec![sp_fffd], // special ending in U+FFFD
    ];
    let seeds_8 = vec![
        vec![1, 5, 4, 10, 2, 3, 14, 15],  // ends mid-char (E6 97)
        vec![1, 4, 5, 6, 24, 12, 19, 21], // ends on surrogate
        vec![1, 2, 3, 4, 5, 6, 28, 4],    // ends on empty after >window
        vec![sp_bos, 1, 26, 4, sp_byte, 5, added, 14], // ends on 0xE6
    ];
    VocabFixture {
        name: "byte_level",
        kind: Kind::ByteLevel,
        tok,
        window_twin: None,
        _dir: None,
        ordinary: 1,
        pair_odd,
        triple_odd,
        all_ids,
        unknown_ids: vec![max_id + 17],
        rejects_unknown: false,
        raw_bytes,
        bf_bytes: Vec::new(),
        seeds_1,
        seeds_8,
        split_char: Some((vec![14, 15, 16], "\u{65E5}")), // 日
    }
}

fn build_byte_fallback(
    name: &'static str,
    strip: bool,
    include_empty: bool,
    include_special_byte: bool,
) -> VocabFixture {
    build_byte_fallback_with_options(name, strip, include_empty, include_special_byte, false)
}

fn build_byte_fallback_with_options(
    name: &'static str,
    strip: bool,
    include_empty: bool,
    include_special_byte: bool,
    include_dup_byte: bool,
) -> VocabFixture {
    let over_window = format!("\u{2581}{}", "b".repeat(1100));
    let mut base_pieces: Vec<String> = vec![
        "<unk>".into(),             // 0
        "x".into(),                 // 1 ordinary
        "\u{2581}hello".into(),     // 2
        "\u{2581}world".into(),     // 3
        " ".into(),                 // 4 lone space
        "  ".into(),                // 5 doubled space
        "\u{2581}".into(),          // 6 marker alone
        "\u{2581}\u{2581}".into(),  // 7 marker doubled
        "\u{2581} ".into(),         // 8 marker + space
        "x".into(),                 // 9 dup of id 1
        "\u{2581}".into(),          // 10 dup of id 6
        "<0x20>".into(),            // 11 space byte token
        "<0x41>".into(),            // 12 'A' byte token
        "<0x80>".into(),            // 13 lone continuation byte
        "<0xC2>".into(),            // 14 2-byte lead
        "<0xE6>".into(),            // 15 3-byte lead
        "<0x97>".into(),            // 16 3-byte mid
        "<0xA5>".into(),            // 17 3-byte end (日)
        "<0xF0>".into(),            // 18 4-byte lead
        "<0x9F>".into(),            // 19 4-byte b2
        "<0x98>".into(),            // 20 4-byte b3
        "<0xC0>".into(),            // 21 overlong lead
        "<0xAF>".into(),            // 22 overlong trail
        "<0xE0>".into(),            // 23 3-byte overlong lead
        "<0xED>".into(),            // 24 surrogate lead
        "<0xA0>".into(),            // 25 surrogate mid
        "<0xF5>".into(),            // 26 0xF5
        "<0xF6>".into(),            // 27 0xF6
        "<0xF7>".into(),            // 28 0xF7
        "<0xF8>".into(),            // 29 0xF8
        "<0xF9>".into(),            // 30 0xF9
        "<0xFA>".into(),            // 31 0xFA
        "<0xFB>".into(),            // 32 0xFB
        "<0xFC>".into(),            // 33 0xFC
        "<0xFD>".into(),            // 34 0xFD
        "<0xFE>".into(),            // 35 0xFE
        "<0xFF>".into(),            // 36 0xFF
        "<0xff>".into(),            // 37 lowercase literal
        "\u{FFFD}".into(),          // 38 literal U+FFFD
        "\u{2581}x\u{FFFD}".into(), // 39 ends in U+FFFD
        over_window,                // 40 > window
    ];
    let empty_id = if include_empty {
        let id = base_pieces.len() as u32;
        base_pieces.push(String::new());
        Some(id)
    } else {
        None
    };
    let dup_byte_ids = if include_dup_byte {
        let dup_c2 = base_pieces.len() as u32;
        base_pieces.push("<0xC2>".into());
        let dup_e6 = base_pieces.len() as u32;
        base_pieces.push("<0xE6>".into());
        Some((dup_c2, dup_e6))
    } else {
        None
    };

    let twin_slot_id = if include_empty {
        None
    } else {
        let id = base_pieces.len() as u32;
        base_pieces.push("<twin_slot>".into());
        Some(id)
    };

    let build_hf = |append_twin_empty: bool| -> HuggingFaceTokenizer {
        let mut pieces = base_pieces.clone();
        if append_twin_empty {
            if let Some(slot) = twin_slot_id {
                pieces[slot as usize] = String::new();
            }
        }
        let model = Unigram::from(
            pieces
                .into_iter()
                .enumerate()
                .map(|(i, p)| (p, -(i as f64) - 1.0))
                .collect(),
            Some(0),
            false,
        )
        .expect("unigram model");
        let mut hf = HfTokenizer::new(model);
        let mut chain: Vec<DecoderWrapper> = vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
        ];
        if strip {
            chain.push(Strip::new(' ', 1, 0).into());
        }
        hf.with_decoder(Some(DecoderSequence::new(chain)));
        let mut specials = vec![
            AddedToken::from("<s>", true),
            AddedToken::from("</s>", true),
            AddedToken::from("<bad\u{FFFD}>", true),
        ];
        if include_special_byte {
            specials.push(AddedToken::from("<0x42>", true));
        }
        hf.add_special_tokens(specials).expect("specials");
        let _ = hf.add_tokens([
            AddedToken::from("added_ns", false),
            AddedToken::from("\u{2581}added", false),
        ]);
        HuggingFaceTokenizer::from_tokenizer(hf)
    };

    let hf_tok = build_hf(false);
    let max_id = hf_tok.vocab_size_with_added_tokens() as u32;
    let tok: Arc<dyn TokenizerTrait> = Arc::new(hf_tok);
    let expect_direct = !include_empty && !include_special_byte && !include_dup_byte;
    let window_twin: Option<Arc<dyn TokenizerTrait>> = if include_empty {
        None
    } else {
        Some(Arc::new(build_hf(true)))
    };

    // Pin whether the direct `ByteFallbackStream` or generic window road is
    // taken on an unseeded byte step (ids remain unchanged on the twin).
    let mut probe = Sequence::new_with_options(Arc::clone(&tok), false);
    assert_eq!(probe.append_token(12).expect("byte probe"), "A");
    if expect_direct {
        assert!(
            probe.token_ids().is_empty(),
            "[{name}] expected direct ByteFallbackStream on byte step"
        );
    } else {
        assert!(
            !probe.token_ids().is_empty(),
            "[{name}] expected generic window road on byte step"
        );
    }
    if let Some(ref twin) = window_twin {
        let mut twin_probe = Sequence::new_with_options(Arc::clone(twin), false);
        assert_eq!(twin_probe.append_token(12).expect("twin byte probe"), "A");
        assert!(
            !twin_probe.token_ids().is_empty(),
            "[{name}] window twin must take generic window road"
        );
    }

    assert_eq!(tok.id_to_token(1), tok.id_to_token(9), "dup piece x");
    assert_eq!(tok.id_to_token(6), tok.id_to_token(10), "dup piece marker");
    if let Some((dup_c2, dup_e6)) = dup_byte_ids {
        assert_eq!(tok.token_to_id("<0xC2>"), Some(dup_c2));
        assert_eq!(tok.token_to_id("<0xE6>"), Some(dup_e6));
    }
    let sp_bos = tok.token_to_id("<s>").expect("bos");
    let sp_fffd = tok.token_to_id("<bad\u{FFFD}>").expect("sp fffd");
    let sp_byte = tok.token_to_id("<0x42>");
    let added = tok.token_to_id("added_ns").expect("added");

    let mut bf_bytes: Vec<Option<(u8, bool)>> = vec![None; max_id as usize];
    for &(id, byte) in &[
        (11usize, 0x20u8),
        (12, 0x41),
        (13, 0x80),
        (14, 0xC2),
        (15, 0xE6),
        (16, 0x97),
        (17, 0xA5),
        (18, 0xF0),
        (19, 0x9F),
        (20, 0x98),
        (21, 0xC0),
        (22, 0xAF),
        (23, 0xE0),
        (24, 0xED),
        (25, 0xA0),
        (26, 0xF5),
        (27, 0xF6),
        (28, 0xF7),
        (29, 0xF8),
        (30, 0xF9),
        (31, 0xFA),
        (32, 0xFB),
        (33, 0xFC),
        (34, 0xFD),
        (35, 0xFE),
        (36, 0xFF),
        (37, 0xFF), // lowercase `<0xff>` is also parsed by ByteFallback
    ] {
        bf_bytes[id] = Some((byte, false));
    }
    if let Some((dup_c2, dup_e6)) = dup_byte_ids {
        // Unigram `token_to_id` returns the duplicate ids (`dup_c2`, `dup_e6`);
        // the earlier ids (`14`, `15`) are omitted from `byte_fallback_values`.
        bf_bytes[dup_c2 as usize] = Some((0xC2, false));
        bf_bytes[dup_e6 as usize] = Some((0xE6, false));
    }
    if let Some(sbid) = sp_byte {
        bf_bytes[sbid as usize] = Some((0x42, true));
    }

    let mut pair_odd = vec![
        4, 6, 7, 9, 11, 13, 15, 16, 17, 21, 24, 36, 38, 40, sp_bos, added,
    ];
    if let Some(eid) = empty_id {
        pair_odd.push(eid);
    }
    if let Some(sbid) = sp_byte {
        pair_odd.push(sbid);
    }
    if let Some((dup_c2, dup_e6)) = dup_byte_ids {
        pair_odd.push(14);
        pair_odd.push(dup_c2);
        pair_odd.push(dup_e6);
    }
    let mut triple_odd = vec![4, 6, 7, 11, 15, 36];
    if let Some(eid) = empty_id {
        triple_odd.push(eid);
    } else if let Some((dup_c2, _)) = dup_byte_ids {
        triple_odd.push(dup_c2);
    } else {
        triple_odd.push(17);
    }
    if let Some(sbid) = sp_byte {
        triple_odd.push(sbid);
    } else if let Some((_, dup_e6)) = dup_byte_ids {
        triple_odd.push(dup_e6);
    } else {
        triple_odd.push(sp_bos);
    }

    let all_ids: Vec<u32> = (1..max_id).filter(|&id| Some(id) != twin_slot_id).collect();
    if let Some(ref twin) = window_twin {
        for &id in &all_ids {
            assert_eq!(
                tok.id_to_token(id),
                twin.id_to_token(id),
                "[{name}] twin id {id} drifted"
            );
        }
    }
    let mut seeds_1 = vec![
        vec![15],      // <0xE6> lead
        vec![4],       // lone space
        vec![6],       // lone marker
        vec![11],      // <0x20>
        vec![36],      // <0xFF>
        vec![38],      // literal U+FFFD
        vec![sp_bos],  // special
        vec![sp_fffd], // special ending in U+FFFD
    ];
    if let Some(eid) = empty_id {
        seeds_1.push(vec![eid]);
    }
    if let Some((dup_c2, dup_e6)) = dup_byte_ids {
        seeds_1.push(vec![dup_c2]);
        seeds_1.push(vec![dup_e6]);
    }
    let seeds_8 = vec![
        vec![1, 6, 2, 11, 9, 3, 15, 16],  // ends mid-char (<0xE6><0x97>)
        vec![1, 4, 6, 7, 36, 13, 21, 22], // ends on overlong bytes
        vec![1, 2, 3, 4, 5, 6, 40, empty_id.unwrap_or(6)],
        vec![sp_bos, 1, 38, 6, sp_byte.unwrap_or(sp_bos), 11, added, 15],
    ];
    VocabFixture {
        name,
        kind: if strip {
            Kind::ByteFallbackStrip
        } else {
            Kind::ByteFallbackReplace
        },
        tok,
        window_twin,
        _dir: None,
        ordinary: 1,
        pair_odd,
        triple_odd,
        all_ids,
        unknown_ids: vec![max_id + 17],
        rejects_unknown: false,
        raw_bytes: Vec::new(),
        bf_bytes,
        seeds_1,
        seeds_8,
        split_char: Some((vec![15, 16, 17], "\u{65E5}")), // 日
    }
}

fn build_metaspace(name: &'static str, scheme: PrependScheme) -> VocabFixture {
    let over_window = format!("\u{2581}{}", "m".repeat(1100));
    let base_pieces: Vec<String> = vec![
        "<unk>".into(),             // 0
        "x".into(),                 // 1 ordinary
        "\u{2581}hello".into(),     // 2
        "\u{2581}world".into(),     // 3
        String::new(),              // 4 empty piece
        " ".into(),                 // 5 lone space
        "  ".into(),                // 6 doubled space
        "\u{2581}".into(),          // 7 marker alone
        "\u{2581}\u{2581}".into(),  // 8 marker doubled
        "\u{2581} ".into(),         // 9 marker + space
        "<0x20>".into(),            // 10 <0x20> literal
        "\u{2581}hello".into(),     // 11 dup of id 2
        "\u{2581}".into(),          // 12 dup of id 7
        "\u{FFFD}".into(),          // 13 literal U+FFFD
        "\u{2581}x\u{FFFD}".into(), // 14 ends in U+FFFD
        over_window,                // 15 > window
    ];
    let model = Unigram::from(
        base_pieces
            .into_iter()
            .enumerate()
            .map(|(i, p)| (p, -(i as f64) - 1.0))
            .collect(),
        Some(0),
        false,
    )
    .expect("unigram model");
    let mut hf = HfTokenizer::new(model);
    hf.with_pre_tokenizer(Some(Metaspace::new('\u{2581}', scheme, true)));
    hf.with_decoder(Some(Metaspace::new('\u{2581}', scheme, true)));
    hf.add_special_tokens([
        AddedToken::from("<s>", true),
        AddedToken::from("</s>", true),
        AddedToken::from("\u{2581}<sp>", true),
        AddedToken::from("<bad\u{FFFD}>", true),
        AddedToken::from("<0x42>", true),
    ])
    .expect("specials");
    let _ = hf.add_tokens([
        AddedToken::from("added_ns", false),
        AddedToken::from("\u{2581}added", false),
    ]);
    let hf_tok = HuggingFaceTokenizer::from_tokenizer(hf);
    let max_id = hf_tok.vocab_size_with_added_tokens() as u32;
    let tok: Arc<dyn TokenizerTrait> = Arc::new(hf_tok);
    assert_eq!(tok.id_to_token(2), tok.id_to_token(11), "dup piece hello");
    assert_eq!(tok.id_to_token(7), tok.id_to_token(12), "dup piece marker");
    let sp_bos = tok.token_to_id("<s>").expect("bos");
    let sp_fffd = tok.token_to_id("<bad\u{FFFD}>").expect("sp fffd");
    let sp_byte = tok.token_to_id("<0x42>").expect("sp byte");
    let added = tok.token_to_id("added_ns").expect("added");

    let pair_odd = vec![
        4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, sp_bos, sp_byte, sp_fffd, added,
    ];
    let triple_odd = vec![4, 5, 7, 8, 12, 13, sp_bos, added];
    let all_ids: Vec<u32> = (1..max_id).collect();
    let seeds_1 = vec![
        vec![4],       // empty
        vec![5],       // lone space
        vec![7],       // lone marker
        vec![8],       // doubled marker
        vec![13],      // U+FFFD
        vec![sp_bos],  // special
        vec![sp_fffd], // special U+FFFD
    ];
    let seeds_8 = vec![
        vec![1, 4, 5, 7, 8, 2, 3, 13],
        vec![sp_bos, 4, 7, 12, 15, 10, added, 14],
        vec![7, 7, 4, 4, 5, 6, sp_byte, 4],
    ];
    VocabFixture {
        name,
        kind: Kind::Metaspace,
        tok,
        window_twin: None,
        _dir: None,
        ordinary: 1,
        pair_odd,
        triple_odd,
        all_ids,
        unknown_ids: vec![max_id + 17],
        rejects_unknown: false,
        raw_bytes: Vec::new(),
        bf_bytes: Vec::new(),
        seeds_1,
        seeds_8,
        split_char: None,
    }
}

fn build_wordpiece(name: &'static str, cleanup: bool) -> VocabFixture {
    let over_window = format!("##{}", "w".repeat(1100));
    let over_window_plain = "w".repeat(1100);
    // Unigram's list vocabulary lets us place duplicate piece strings under two
    // distinct ids behind the real WordPiece decoder.
    let base_pieces: Vec<String> = vec![
        "[UNK]".into(),      // 0
        "x".into(),          // 1 ordinary
        "hello".into(),      // 2
        "##ing".into(),      // 3
        ".".into(),          // 4
        "'s".into(),         // 5
        "n't".into(),        // 6
        String::new(),       // 7 empty piece
        " ".into(),          // 8 lone space
        "  ".into(),         // 9 doubled space
        "##".into(),         // 10 prefix alone
        "####".into(),       // 11 prefix doubled
        "## ".into(),        // 12 prefix + space
        "##.".into(),        // 13 prefix + punctuation
        "<0x20>".into(),     // 14 <0x20> literal
        "hello".into(),      // 15 dup of id 2
        "##".into(),         // 16 dup of id 10
        "\u{FFFD}".into(),   // 17 literal U+FFFD
        "##\u{FFFD}".into(), // 18 prefix + U+FFFD
        over_window,         // 19 > window with prefix
        over_window_plain,   // 20 > window plain
    ];
    let model = Unigram::from(
        base_pieces
            .into_iter()
            .enumerate()
            .map(|(i, p)| (p, -(i as f64) - 1.0))
            .collect(),
        Some(0),
        false,
    )
    .expect("unigram model");
    let mut hf = HfTokenizer::new(model);
    hf.with_decoder(Some(WordPieceDecoder::new("##".to_string(), cleanup)));
    hf.add_special_tokens([
        AddedToken::from("[CLS]", true),
        AddedToken::from("[SEP]", true),
        AddedToken::from("<0x42>", true),
        AddedToken::from("<bad\u{FFFD}>", true),
        AddedToken::from("##<sp>", true),
    ])
    .expect("specials");
    let _ = hf.add_tokens([
        AddedToken::from("added_ns", false),
        AddedToken::from("##added", false),
    ]);
    let hf_tok = HuggingFaceTokenizer::from_tokenizer(hf);
    let max_id = hf_tok.vocab_size_with_added_tokens() as u32;
    let tok: Arc<dyn TokenizerTrait> = Arc::new(hf_tok);
    assert_eq!(tok.id_to_token(2), tok.id_to_token(15), "dup piece hello");
    assert_eq!(tok.id_to_token(10), tok.id_to_token(16), "dup piece ##");
    let sp_cls = tok.token_to_id("[CLS]").expect("cls");
    let sp_byte = tok.token_to_id("<0x42>").expect("sp byte");
    let sp_fffd = tok.token_to_id("<bad\u{FFFD}>").expect("sp fffd");
    let added = tok.token_to_id("added_ns").expect("added");

    let pair_odd = vec![
        3, 4, 5, 7, 8, 10, 11, 13, 14, 15, 16, 17, 18, 19, sp_cls, sp_byte, sp_fffd, added,
    ];
    let triple_odd = vec![3, 4, 7, 8, 10, 11, 17, sp_cls];
    let all_ids: Vec<u32> = (1..max_id).collect();
    let seeds_1 = vec![
        vec![7],       // empty
        vec![8],       // lone space
        vec![10],      // lone ##
        vec![11],      // doubled ####
        vec![17],      // U+FFFD
        vec![18],      // ##U+FFFD
        vec![sp_cls],  // [CLS] special
        vec![sp_fffd], // special U+FFFD
    ];
    let seeds_8 = vec![
        vec![1, 7, 8, 10, 11, 2, 3, 17],
        vec![sp_cls, 7, 10, 16, 19, 14, added, 18],
        vec![10, 10, 7, 7, 8, 9, sp_byte, 7],
    ];
    VocabFixture {
        name,
        kind: Kind::WordPiece,
        tok,
        window_twin: None,
        _dir: None,
        ordinary: 1,
        pair_odd,
        triple_odd,
        all_ids,
        unknown_ids: vec![max_id + 17],
        rejects_unknown: false,
        raw_bytes: Vec::new(),
        bf_bytes: Vec::new(),
        seeds_1,
        seeds_8,
        split_char: None,
    }
}

fn build_tiktoken() -> VocabFixture {
    let dir = tempfile::tempdir().expect("tempdir");
    let mut wide_incomplete = vec![b'a'; 33];
    wide_incomplete.push(0xE6);
    let over_window = vec![b't'; 1100];
    let f5_to_ff: Vec<u8> = (0xF5..=0xFF).collect();

    // Rank 25 is deliberately omitted so we test an in-range unknown-id gap as
    // well as an out-of-range unknown id.
    let ranks: Vec<(u32, Vec<u8>)> = vec![
        (0, b"x".to_vec()),
        (1, b"hello".to_vec()),
        (2, b" world".to_vec()),
        (3, b" ".to_vec()),
        (4, b"  ".to_vec()),
        (5, "\u{2581}".as_bytes().to_vec()),
        (6, "\u{2581}\u{2581}".as_bytes().to_vec()),
        (7, b"<0x20>".to_vec()),
        (8, vec![0x80]),
        (9, vec![0xC2]),
        (10, vec![0xE6]),
        (11, vec![0x97]),
        (12, vec![0xA5]),
        (13, vec![0xF0]),
        (14, vec![0x9F, 0x98, 0x80]),
        (15, vec![0xC0, 0xAF]),
        (16, vec![0xE0, 0x80, 0xAF]),
        (17, vec![0xED, 0xA0, 0x80]),
        (18, vec![0xF5]),
        (19, vec![0xFE]),
        (20, vec![0xFF]),
        (21, f5_to_ff),
        (22, "\u{FFFD}".as_bytes().to_vec()),
        (23, wide_incomplete),
        (24, over_window),
    ];
    let mut model_text = String::new();
    let mut raw_bytes: Vec<Option<(Vec<u8>, bool)>> = vec![None; 32];
    for (rank, bytes) in &ranks {
        model_text.push_str(&format!("{} {rank}\n", STANDARD.encode(bytes)));
        raw_bytes[*rank as usize] = Some((bytes.clone(), false));
    }
    std::fs::write(dir.path().join("tiktoken.model"), model_text).expect("write tiktoken.model");
    let config = json!({
        "added_tokens_decoder": {
            "26": {"content": "<s>", "special": true},
            "27": {"content": "</s>", "special": true},
            "28": {"content": "<0x42>", "special": true},
            "29": {"content": "<bad\u{FFFD}>", "special": true},
            "30": {"content": "added_ns", "special": false},
            "31": {"content": "hello", "special": false}
        }
    });
    raw_bytes[26] = Some((b"<s>".to_vec(), true));
    raw_bytes[27] = Some((b"</s>".to_vec(), true));
    raw_bytes[28] = Some((b"<0x42>".to_vec(), true));
    raw_bytes[29] = Some(("<bad\u{FFFD}>".as_bytes().to_vec(), true));
    raw_bytes[30] = Some((b"added_ns".to_vec(), false));
    raw_bytes[31] = Some((b"hello".to_vec(), false));
    std::fs::write(dir.path().join("tokenizer_config.json"), config.to_string())
        .expect("write tokenizer_config.json");

    let tok: Arc<dyn TokenizerTrait> =
        Arc::new(TiktokenTokenizer::from_dir(dir.path()).expect("load tiktoken"));
    assert_eq!(tok.id_to_token(1), tok.id_to_token(31), "dup piece hello");
    assert_eq!(tok.id_to_token(25), None, "in-range absent id 25");

    let pair_odd = vec![
        3, 4, 5, 7, 8, 10, 11, 12, 15, 17, 20, 22, 23, 26, 28, 30, 31,
    ];
    let triple_odd = vec![3, 4, 8, 10, 12, 20, 22, 26];
    let mut all_ids: Vec<u32> = (0..=24).collect();
    all_ids.extend(26..=31);
    let seeds_1 = vec![
        vec![10], // 0xE6 lead
        vec![13], // 0xF0 lead
        vec![3],  // lone space
        vec![20], // 0xFF
        vec![22], // U+FFFD
        vec![23], // 33B + 0xE6
        vec![26], // <s> special
        vec![29], // special U+FFFD
    ];
    let seeds_8 = vec![
        vec![0, 3, 1, 31, 2, 5, 10, 11],    // ends mid-char (E6 97)
        vec![0, 3, 4, 20, 8, 15, 17, 18],   // ends on 0xF5
        vec![0, 1, 2, 3, 4, 24, 22, 10],    // ends on 0xE6 after >window
        vec![26, 0, 22, 28, 30, 3, 31, 10], // specials + added + lead
    ];
    VocabFixture {
        name: "tiktoken",
        kind: Kind::Tiktoken,
        tok,
        window_twin: None,
        _dir: Some(dir),
        ordinary: 0,
        pair_odd,
        triple_odd,
        all_ids,
        unknown_ids: vec![25, 999],
        rejects_unknown: true,
        raw_bytes,
        bf_bytes: Vec::new(),
        seeds_1,
        seeds_8,
        split_char: Some((vec![10, 11, 12], "\u{65E5}")), // 日
    }
}

fn all_fixtures() -> Vec<VocabFixture> {
    vec![
        build_byte_level(),
        build_byte_fallback("byte_fallback_replace_direct", false, false, false),
        build_byte_fallback("byte_fallback_strip_direct", true, false, false),
        build_byte_fallback_with_options(
            "byte_fallback_replace_dup_byte",
            false,
            false,
            false,
            true,
        ),
        build_byte_fallback_with_options("byte_fallback_strip_dup_byte", true, false, false, true),
        build_byte_fallback("byte_fallback_replace", false, true, true),
        build_byte_fallback("byte_fallback_strip", true, true, true),
        build_byte_fallback("byte_fallback_strip_empty_only", true, true, false),
        build_byte_fallback("byte_fallback_strip_special_byte_only", true, false, true),
        build_metaspace("metaspace_always", PrependScheme::Always),
        build_metaspace("metaspace_first", PrependScheme::First),
        build_metaspace("metaspace_never", PrependScheme::Never),
        build_wordpiece("wordpiece_cleanup", true),
        build_wordpiece("wordpiece_raw", false),
        build_tiktoken(),
    ]
}

/// Builds the deterministic unseeded id list sequence for one fixture and `skip` mode.
fn unseeded_lists_for_fixture(f: &VocabFixture, full_triples: bool, skip: bool) -> Vec<Vec<u32>> {
    let triple_slice = if full_triples {
        &f.triple_odd[..]
    } else {
        &f.triple_odd[..f.triple_odd.len().min(5)]
    };
    let mut lists = Vec::new();
    for &a in &f.all_ids {
        lists.push(vec![a]);
        lists.push(vec![f.ordinary, a, f.ordinary]);
    }
    for &a in &f.pair_odd {
        for &b in &f.pair_odd {
            lists.push(vec![a, b]);
            lists.push(vec![f.ordinary, a, b, f.ordinary]);
            lists.push(vec![a, f.ordinary, b]);
        }
    }
    for &a in triple_slice {
        for &b in triple_slice {
            for &c in triple_slice {
                lists.push(vec![a, b, c]);
                if full_triples {
                    lists.push(vec![f.ordinary, a, b, c, f.ordinary]);
                    lists.push(vec![a, f.ordinary, b, f.ordinary, c]);
                }
            }
        }
    }
    let walk_len = if full_triples { 400 } else { 200 };
    let mut rng = Rng::new(WALK_SEED ^ (f.name.len() as u64) ^ u64::from(skip));
    for _ in 0..walk_len {
        let len = 1 + rng.index(20);
        lists.push(
            (0..len)
                .map(|_| f.all_ids[rng.index(f.all_ids.len())])
                .collect(),
        );
    }
    lists
}

/// Runs exhaustive singles, pairs, triples, and a fixed-seed walk on one fixture,
/// verifying whole-decode / Class-1 parity and exact `main` (`66a5ed7bd`) digest.
fn exercise_unseeded_fixture(f: &VocabFixture, full_triples: bool) -> usize {
    let mut total = 0usize;
    for skip in [false, true] {
        let mut digest = MainDigest::new();
        let lists = unseeded_lists_for_fixture(f, full_triples, skip);
        for ids in &lists {
            f.assert_unseeded(ids, skip, Some(&mut digest));
        }
        assert_eq!(
            digest.finish(),
            lookup_digest(MAIN_PARITY_UNSEEDED_DIGESTS, f.name, skip),
            "[{} skip={skip}] unseeded stream digest drifted from main (66a5ed7bd); run `--ignored diagnose_main_baseline_digests`",
            f.name
        );
        total += lists.len();
    }
    total
}

/// Runs stateful call sequences on one `Sequence` instance: seeds of `0`, `1`,
/// and `8` ids, immediate `finish` after a seed, steps, rejected/unknown ids
/// mid-stream followed by more steps, `finish`, `clear` (`reset`), and reuse.
fn exercise_call_sequences(f: &VocabFixture) -> usize {
    let mut seq_checks = 0usize;
    for skip in [false, true] {
        // 1. Seeded sequences (0, 1, 8 ids): immediate finish releases nothing
        //    on non-empty seeds; stepping then finishing matches the whole
        //    oracle (or pins the documented baseline seeded classes).
        let mut all_seeds: Vec<Vec<u32>> = vec![Vec::new()];
        all_seeds.extend(f.seeds_1.iter().cloned());
        all_seeds.extend(f.seeds_8.iter().cloned());
        let mut seeded_digest = MainDigest::new();

        for seed in &all_seeds {
            // Immediate finish on a non-empty seed must emit nothing.
            if !seed.is_empty() {
                let mut idle =
                    Sequence::with_tokens_and_options(Arc::clone(&f.tok), seed.clone(), skip);
                assert_eq!(
                    idle.finish().expect("idle seed finish"),
                    "",
                    "[{} skip={skip}] immediate finish after seed={seed:?} must be empty",
                    f.name
                );
                seq_checks += 1;
            }

            for &t1 in &f.triple_odd {
                let tail = [t1, f.ordinary];
                let mut seq = if seed.is_empty() {
                    Sequence::new_with_options(Arc::clone(&f.tok), skip)
                } else {
                    Sequence::with_tokens_and_options(Arc::clone(&f.tok), seed.clone(), skip)
                };
                let mut twin_seq = f.window_twin.as_ref().map(|twin| {
                    if seed.is_empty() {
                        Sequence::new_with_options(Arc::clone(twin), skip)
                    } else {
                        Sequence::with_tokens_and_options(Arc::clone(twin), seed.clone(), skip)
                    }
                });
                let mut out = String::new();
                for &id in &tail {
                    let s = seq.append_token(id).expect("seeded step");
                    if let Some(ref mut ts) = twin_seq {
                        assert_eq!(
                            s,
                            ts.append_token(id).expect("twin seeded step"),
                            "[{} skip={skip}] seeded step drift vs window twin: seed={seed:?} tail={tail:?} id={id}",
                            f.name
                        );
                        assert_eq!(seq.prefix_mismatches(), ts.prefix_mismatches());
                    }
                    out.push_str(&s);
                }
                let fin = seq.finish().expect("seeded finish");
                if let Some(ref mut ts) = twin_seq {
                    assert_eq!(
                        fin,
                        ts.finish().expect("twin seeded finish"),
                        "[{} skip={skip}] seeded finish drift vs window twin: seed={seed:?} tail={tail:?}",
                        f.name
                    );
                    assert_eq!(seq.prefix_mismatches(), ts.prefix_mismatches());
                }
                out.push_str(&fin);
                seq_checks += 1;
                seeded_digest.record_seeded(seed, &tail, &out, seq.prefix_mismatches());

                // Reuse the exact same `Sequence` after `finish()` + `clear()`
                // (`reset()`): output must equal a fresh unseeded stream and
                // whole decode with zero state leaked from `seed` or `tail`.
                seq.clear();
                let post_reset = [f.ordinary, t1, f.ordinary];
                let mut reset_out = String::new();
                for &id in &post_reset {
                    reset_out.push_str(&seq.append_token(id).expect("post-reset step"));
                }
                reset_out.push_str(&seq.finish().expect("post-reset finish"));
                let (fresh_out, _) = run_unseeded(&f.tok, &post_reset, skip, f.rejects_unknown);
                assert_eq!(
                    reset_out, fresh_out,
                    "[{} skip={skip}] state leaked across finish+clear: seed={seed:?} tail={tail:?}",
                    f.name
                );
                seq_checks += 1;
            }
        }
        assert_eq!(
            seeded_digest.finish(),
            lookup_digest(MAIN_PARITY_SEEDED_DIGESTS, f.name, skip),
            "[{} skip={skip}] seeded call-sequence digest drifted from main (66a5ed7bd); run `--ignored diagnose_main_baseline_digests`",
            f.name
        );

        // 2. Rejected / unknown id mid-stream (both plain and while a multi-byte
        //    character is withheld), followed by valid steps, finish, clear, and
        //    another full sequence.
        for &unk in &f.unknown_ids {
            let mut seq = Sequence::new_with_options(Arc::clone(&f.tok), skip);
            let mut out = String::new();
            out.push_str(&seq.append_token(f.ordinary).expect("pre-unk step"));
            if let Some((ref split, expected_char)) = f.split_char {
                out.push_str(&seq.append_token(split[0]).expect("split lead"));
                let unk_res = seq.append_token(unk);
                if f.rejects_unknown {
                    assert!(
                        unk_res.is_err(),
                        "[{} skip={skip}] expected Err on unknown id {unk}",
                        f.name
                    );
                } else {
                    assert_eq!(unk_res.expect("drop unk"), "");
                }
                for &cont in &split[1..] {
                    out.push_str(&seq.append_token(cont).expect("split cont after unk"));
                }
                out.push_str(&seq.append_token(f.ordinary).expect("post-split ord"));
                out.push_str(&seq.finish().expect("finish after unk"));
                let ord_s = f.tok.decode(&[f.ordinary], skip).expect("ord decode");
                assert_eq!(
                    out,
                    format!("{ord_s}{expected_char}{ord_s}"),
                    "[{} skip={skip}] unknown id {unk} disturbed withheld UTF-8 char",
                    f.name
                );
            } else {
                let unk_res = seq.append_token(unk);
                if f.rejects_unknown {
                    assert!(unk_res.is_err());
                } else {
                    assert_eq!(unk_res.expect("drop unk"), "");
                }
                out.push_str(&seq.append_token(f.ordinary).expect("post-unk ord"));
                out.push_str(&seq.finish().expect("finish after unk"));
                let expected = f
                    .tok
                    .decode(&[f.ordinary, f.ordinary], skip)
                    .expect("decode");
                assert_eq!(out, expected);
            }
            // Clear and reuse after unknown/rejected step.
            seq.clear();
            let mut again = seq.append_token(f.ordinary).expect("after clear");
            again.push_str(&seq.finish().expect("finish after clear"));
            assert_eq!(again, f.tok.decode(&[f.ordinary], skip).expect("ord"));
            seq_checks += 2;
        }
    }
    seq_checks
}

/// Adversarial `ByteFallback` sequences including the empty-piece-between-
/// space-and-byte-tokens review case (must emit 5 U+FFFD, matching whole
/// `decode`, and must catch a regression that prints 4) on both combined and
/// isolated guard vocabularies, plus full overlong/surrogate/0xF5..=0xFF runs.
#[test]
fn byte_fallback_odd_piece_adversarial_cases() {
    let strip_full = build_byte_fallback("byte_fallback_strip", true, true, true);
    let strip_empty_only = build_byte_fallback("byte_fallback_strip_empty_only", true, true, false);
    let strip_spbyte_only =
        build_byte_fallback("byte_fallback_strip_special_byte_only", true, false, true);
    let replace_full = build_byte_fallback("byte_fallback_replace", false, true, true);

    // 1. Empty piece between lone marker (`▁`) and four `<0xFF>` + `<0xE6>`:
    //    - under `Strip`, unseeded stream MUST emit 5 U+FFFD (matching whole
    //      `decode`); a direct stream that drops `""` emits only 4 U+FFFD!
    //    - under `Replace` (no `Strip`), baseline drops the
    //      trailing incomplete `<0xE6>` at `finish()` (Class 1 -> 4 U+FFFD),
    //      while ending with five `<0xFF>`s matches whole `decode` (5 U+FFFD).
    for f in [&strip_full, &strip_empty_only, &replace_full] {
        let empty = f.tok.token_to_id("").expect("empty piece");
        for skip in [false, true] {
            // ["x", "▁", "", <0xFF>, <0xFF>, <0xFF>, <0xFF>, <0xE6>]
            let ids = [1u32, 6, empty, 36, 36, 36, 36, 15];
            let whole = f.tok.decode(&ids, skip).expect("whole");
            assert_eq!(whole, format!("x {}", "\u{FFFD}".repeat(5)));
            let (stream, mm) = run_unseeded(&f.tok, &ids, skip, false);
            if f.kind == Kind::ByteFallbackStrip {
                assert_eq!(
                    stream, whole,
                    "[{} skip={skip}] empty piece before byte run dropped replacement char",
                    f.name
                );
            } else {
                // Pinned main (baseline) behavior on Replace without Strip:
                // trailing incomplete `<0xE6>` is dropped at finish() (Class 1).
                assert_eq!(
                    stream,
                    format!("x {}", "\u{FFFD}".repeat(4)),
                    "[{} skip={skip}] Replace empty piece before 4 <0xFF> + <0xE6>",
                    f.name
                );
            }
            assert_eq!(mm, 0);

            // Five `<0xFF>`s behind empty piece match whole decode (5 U+FFFD)
            // on both Strip and Replace.
            let ids_5ff = [1u32, 6, empty, 36, 36, 36, 36, 36];
            let whole_5ff = f.tok.decode(&ids_5ff, skip).expect("whole 5ff");
            assert_eq!(whole_5ff, format!("x {}", "\u{FFFD}".repeat(5)));
            let (stream_5ff, mm_5ff) = run_unseeded(&f.tok, &ids_5ff, skip, false);
            assert_eq!(stream_5ff, whole_5ff);
            assert_eq!(mm_5ff, 0);

            // Same prefix seeded with `[<0xFF>, "▁"]`:
            // - ending with 5 `<0xFF>`s matches whole decode (5 U+FFFD),
            // - ending with 4 `<0xFF>`s + `<0xE6>` drops the trailing incomplete
            //   `<0xE6>` at finish() (Class 1 on baseline -> 4 U+FFFD vs whole's 5).
            let seed = vec![36u32, 6];
            let tail_invalid = [empty, 36, 36, 36, 36, 36];
            let mut seq_inv =
                Sequence::with_tokens_and_options(Arc::clone(&f.tok), seed.clone(), skip);
            let mut out_inv = String::new();
            for &id in &tail_invalid {
                out_inv.push_str(&seq_inv.append_token(id).expect("seeded step"));
            }
            out_inv.push_str(&seq_inv.finish().expect("seeded finish"));
            let mut comb_inv = seed.clone();
            comb_inv.extend_from_slice(&tail_invalid);
            let comb_inv_w = f.tok.decode(&comb_inv, skip).expect("comb");
            let seed_w = f.tok.decode(&seed, skip).expect("seed");
            assert_eq!(
                out_inv,
                comb_inv_w.strip_prefix(&seed_w).expect("prefix"),
                "[{} skip={skip}] seeded empty piece before 5 <0xFF>",
                f.name
            );

            let tail_lead = [empty, 36, 36, 36, 36, 15];
            let mut seq_lead =
                Sequence::with_tokens_and_options(Arc::clone(&f.tok), seed.clone(), skip);
            let mut out_lead = String::new();
            for &id in &tail_lead {
                out_lead.push_str(&seq_lead.append_token(id).expect("seeded step"));
            }
            out_lead.push_str(&seq_lead.finish().expect("seeded finish"));
            // Pinned main (baseline) behavior: trailing incomplete `<0xE6>` is
            // cut at finish() on the seeded road, leaving 4 U+FFFD (while the
            // unseeded Strip road above keeps all 5 U+FFFD).
            assert_eq!(
                out_lead,
                "\u{FFFD}".repeat(4),
                "[{} skip={skip}] seeded empty piece before 4 <0xFF> + <0xE6>",
                f.name
            );

            // 20 `<0xFF>` + `<0xE6>` behind empty piece -> 21 U+FFFD under Strip,
            // 20 U+FFFD under Replace (trailing `<0xE6>` dropped, Class 1).
            let mut long_ids = vec![1u32, 6, empty];
            long_ids.extend(std::iter::repeat_n(36u32, 20));
            long_ids.push(15);
            let long_whole = f.tok.decode(&long_ids, skip).expect("long whole");
            let (long_stream, _) = run_unseeded(&f.tok, &long_ids, skip, false);
            if f.kind == Kind::ByteFallbackStrip {
                assert_eq!(long_stream, long_whole);
                assert_eq!(long_stream, format!("x {}", "\u{FFFD}".repeat(21)));
            } else {
                assert_eq!(long_stream, format!("x {}", "\u{FFFD}".repeat(20)));
            }

            // Overlong (<0xC0><0xAF>, <0xE0><0x80><0xAF>), surrogate (<0xED><0xA0><0x80>),
            // and all 0xF5..=0xFF framed by ordinary "x".
            let invalid_runs: &[&[u32]] = &[
                &[1, 21, 22, 1],
                &[1, 23, 13, 22, 1],
                &[1, 24, 25, 13, 1],
                &[1, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 1],
                &[1, 18, 19, 20, 13, 1], // valid 4-byte emoji 😀 (F0 9F 98 80)
                &[1, 15, 16, 17, 1],     // valid 3-byte 日 (E6 97 A5)
            ];
            for &run in invalid_runs {
                let w = f.tok.decode(run, skip).expect("decode");
                let (s, _) = run_unseeded(&f.tok, run, skip, false);
                assert_eq!(s, w, "[{} skip={skip}] run={run:?}", f.name);
            }
        }
    }

    // 2. Isolated special `<0x42>` byte piece beside byte runs (with no empty
    //    piece in the vocabulary so the special-byte guard is tested alone).
    for f in [&strip_full, &strip_spbyte_only, &replace_full] {
        let sp42 = f.tok.token_to_id("<0x42>").expect("special <0x42>");
        for skip in [false, true] {
            // ["x", "▁", <0x42> (special), <0xFF>, <0xFF>, <0xFF>, <0xFF>, <0xE6>]
            let ids = [1u32, 6, sp42, 36, 36, 36, 36, 15];
            let whole = f.tok.decode(&ids, skip).expect("whole");
            let (stream, _) = run_unseeded(&f.tok, &ids, skip, false);
            if skip {
                assert_eq!(whole, format!("x {}", "\u{FFFD}".repeat(5)));
                assert_eq!(
                    stream, whole,
                    "[{} skip=true] skipped special <0x42> before byte run",
                    f.name
                );
            } else {
                // Kept special `<0x42>` joins the contiguous byte run in whole
                // decode (6 U+FFFD), while stream already emitted "B" (Class 2).
                assert_eq!(whole, format!("x {}", "\u{FFFD}".repeat(6)));
                assert_eq!(stream, format!("x B{}", "\u{FFFD}".repeat(5)));
            }
        }
    }

    // 3. Direct ByteFallbackStream fixtures (Replace and Strip, no empty piece
    //    or special byte token): verify direct path via empty `token_ids()`,
    //    step-by-step parity with the appended-empty window twin, and exact
    //    collapsed-run output on `[1, 11, 36, 1]` (`"x \u{FFFD}x"`; `mm` is 1
    //    under Replace and 0 under Strip).
    for (name, strip) in [
        ("byte_fallback_replace_direct", false),
        ("byte_fallback_strip_direct", true),
    ] {
        let f = build_byte_fallback(name, strip, false, false);
        let twin = f.window_twin.as_ref().expect("window twin");
        for skip in [false, true] {
            let mut s_dir = Sequence::new_with_options(Arc::clone(&f.tok), skip);
            let mut s_win = Sequence::new_with_options(Arc::clone(twin), skip);
            assert_eq!(s_dir.append_token(15).unwrap(), "");
            assert!(
                s_dir.token_ids().is_empty(),
                "[{name}] must take direct stream"
            );
            assert_eq!(s_win.append_token(15).unwrap(), "");
            assert!(
                !s_win.token_ids().is_empty(),
                "[{name}] twin must take window road"
            );
            for &id in &[16u32, 17, 11, 36, 1] {
                assert_eq!(
                    s_dir.append_token(id).unwrap(),
                    s_win.append_token(id).unwrap()
                );
                assert_eq!(s_dir.prefix_mismatches(), s_win.prefix_mismatches());
            }
            assert_eq!(s_dir.finish().unwrap(), s_win.finish().unwrap());
            assert_eq!(s_dir.prefix_mismatches(), s_win.prefix_mismatches());

            // Readable pinned rows verified against `main` (`66a5ed7bd`):
            // `[1, 11, 36, 1]` keeps trailing `"x"`, `[15, 16, 17, 15]` cuts
            // trailing `<0xE6>` (`0` U+FFFD), `[12, 36*4]` emits 4 lost-run U+FFFD,
            // and `[11, sp_bos, 36*4]` under Strip keeps `mm = 0` when BOS sits
            // before the pending bytes (`huggingface.rs:3797`).
            let sp_bos = f.tok.token_to_id("<s>").expect("bos");
            for (ids, expect_out, expect_mm) in [
                (&[1u32, 11, 36, 1][..], "x \u{FFFD}x", u32::from(!strip)),
                (&[15u32, 16, 17, 15][..], "\u{65E5}", 0),
                (
                    &[12u32, 36, 36, 36, 36][..],
                    "A\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}",
                    1,
                ),
            ] {
                let (out, mm) = run_unseeded(&f.tok, ids, skip, false);
                assert_eq!(out, expect_out, "[{name} skip={skip}] ids={ids:?}");
                assert_eq!(mm, expect_mm, "[{name} skip={skip}] ids={ids:?}");
                f.assert_window_twin(ids, skip);
            }

            if strip {
                let bos_run = [11u32, sp_bos, 36, 36, 36, 36];
                let expect_bos = if skip {
                    "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"
                } else {
                    "<s>\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"
                };
                let (out_bos, mm_bos) = run_unseeded(&f.tok, &bos_run, skip, false);
                assert_eq!(out_bos, expect_bos, "[{name} skip={skip}] [11, bos, 36*4]");
                assert_eq!(mm_bos, 0, "[{name} skip={skip}] [11, bos, 36*4]");
                f.assert_window_twin(&bos_run, skip);

                // Leading `<0x20>` stays in the window so `[11, 7, 15]` keeps both spaces.
                let (s_tri, mm_tri) = run_unseeded(&f.tok, &[11, 7, 15], skip, false);
                assert_eq!(s_tri, "  ", "[{name} skip={skip}] [11, 7, 15]");
                assert_eq!(mm_tri, 0, "[{name} skip={skip}] [11, 7, 15]");
                f.assert_window_twin(&[11, 7, 15], skip);
                let (s_mid, mm_mid) = run_unseeded(&f.tok, &[1, 11, 7, 15], skip, false);
                assert_eq!(s_mid, "x  ", "[{name} skip={skip}] [1, 11, 7, 15]");
                assert_eq!(mm_mid, 0, "[{name} skip={skip}] [1, 11, 7, 15]");
                f.assert_window_twin(&[1, 11, 7, 15], skip);
            }

            // Byte-ended seed `[1, 6, 2, 11, 9, 3, 15, 16]` + tail `[17, 1]` must
            // stream only `"日x"` (`mm = 0`), never replaying settled prompt text.
            let seed = vec![1u32, 6, 2, 11, 9, 3, 15, 16];
            let mut s_seed = Sequence::with_tokens_and_options(Arc::clone(&f.tok), seed, skip);
            let mut seed_out = s_seed.append_token(17).expect("seed step 17");
            seed_out.push_str(&s_seed.append_token(1).expect("seed step 1"));
            seed_out.push_str(&s_seed.finish().expect("seed finish"));
            assert_eq!(
                seed_out, "\u{65E5}x",
                "[{name} skip={skip}] byte-ended seed"
            );
            assert_eq!(
                s_seed.prefix_mismatches(),
                0,
                "[{name} skip={skip}] byte-ended seed mm"
            );
        }
    }

    // 4. Duplicate `<0xHH>` spellings in Unigram vocabularies must fail closed
    //    to the window road and match both the empty-piece twin and whole decode.
    let build_dup =
        |pieces: &[&str], strip: bool, with_twin_empty: bool| -> Arc<dyn TokenizerTrait> {
            let mut list: Vec<(String, f64)> = pieces
                .iter()
                .enumerate()
                .map(|(i, p)| ((*p).to_string(), -(i as f64) - 1.0))
                .collect();
            let slot_piece = if with_twin_empty { "" } else { "<twin_slot>" };
            list.push((slot_piece.to_string(), -(list.len() as f64) - 1.0));
            let model = Unigram::from(list, Some(0), false).expect("unigram");
            let mut hf = HfTokenizer::new(model);
            let mut chain: Vec<DecoderWrapper> = vec![
                Replace::new("\u{2581}", " ").expect("replace").into(),
                ByteFallback::new().into(),
                Fuse::new().into(),
            ];
            if strip {
                chain.push(Strip::new(' ', 1, 0).into());
            }
            hf.with_decoder(Some(DecoderSequence::new(chain)));
            hf.add_special_tokens([AddedToken::from("<s>", true)])
                .expect("special");
            Arc::new(HuggingFaceTokenizer::from_tokenizer(hf))
        };

    let dup_c2_pieces = ["<unk>", "<0xC2>", "<0xC2>", "<0xFF>", "x"];
    let dup_c2 = build_dup(&dup_c2_pieces, false, false);
    let dup_c2_twin = build_dup(&dup_c2_pieces, false, true);
    assert_eq!(dup_c2.token_to_id("<0xC2>"), Some(2));
    {
        let mut probe = Sequence::new_with_options(Arc::clone(&dup_c2), false);
        let _ = probe.append_token(2).unwrap();
        assert!(
            !probe.token_ids().is_empty(),
            "duplicate spelling must take window road"
        );
    }
    let mut long_inv = vec![2u32];
    long_inv.extend(std::iter::repeat_n(3u32, 64));
    for (ids, expect) in [
        (&[2u32, 3, 3, 3, 2][..], "\u{FFFD}".repeat(5)),
        (&long_inv[..], "\u{FFFD}".repeat(65)),
    ] {
        let mut sa = Sequence::new_with_options(Arc::clone(&dup_c2), false);
        let mut sb = Sequence::new_with_options(Arc::clone(&dup_c2_twin), false);
        let mut stepped = String::new();
        for &id in ids {
            let a = sa.append_token(id).unwrap();
            let b = sb.append_token(id).unwrap();
            assert_eq!(a, b);
            assert_eq!(sa.prefix_mismatches(), sb.prefix_mismatches());
            stepped.push_str(&a);
        }
        assert!(!stepped.is_empty(), "invalid run must trim during steps");
        let fa = sa.finish().unwrap();
        let fb = sb.finish().unwrap();
        assert_eq!(fa, fb);
        assert_eq!(format!("{stepped}{fa}"), expect);
    }

    let mut dup_e4_buf: Vec<String> = (0..52).map(|i| format!("p{i}")).collect();
    dup_e4_buf[0] = "<unk>".into();
    dup_e4_buf[1] = "\u{2581}hello".into();
    dup_e4_buf[2] = "x".into();
    dup_e4_buf[20] = "<0xE4>".into();
    dup_e4_buf[50] = "<0xE4>".into();
    let dup_e4_refs: Vec<&str> = dup_e4_buf.iter().map(String::as_str).collect();
    let dup_e4 = build_dup(&dup_e4_refs, true, false);
    let dup_e4_twin = build_dup(&dup_e4_refs, true, true);
    let bos = dup_e4.token_to_id("<s>").expect("bos");
    assert_eq!(dup_e4.token_to_id("<0xE4>"), Some(50));
    for (ids, skip, expect_fin, expect_total) in [
        (&[1u32, 50, bos][..], true, "", "hello"),
        (&[2u32, 20][..], false, "\u{FFFD}", "x\u{FFFD}"),
        (&[20u32][..], false, "\u{FFFD}", "\u{FFFD}"),
    ] {
        let mut sa = Sequence::new_with_options(Arc::clone(&dup_e4), skip);
        let mut sb = Sequence::new_with_options(Arc::clone(&dup_e4_twin), skip);
        let mut total = String::new();
        for &id in ids {
            let a = sa.append_token(id).unwrap();
            let b = sb.append_token(id).unwrap();
            assert_eq!(a, b);
            total.push_str(&a);
        }
        let fa = sa.finish().unwrap();
        let fb = sb.finish().unwrap();
        assert_eq!(fa, fb);
        assert_eq!(fa, expect_fin);
        total.push_str(&fa);
        assert_eq!(total, expect_total);
    }

    // Pin EOF cut eligibility on the matrix duplicate-byte fixtures: ids 14/15
    // are unregistered (`token_to_id` returns 41/42), so `[15, 16]` retains both
    // replacements while registered `[42, 16]` cuts both at EOF.
    for (name, strip) in [
        ("byte_fallback_replace_dup_byte", false),
        ("byte_fallback_strip_dup_byte", true),
    ] {
        let f = build_byte_fallback_with_options(name, strip, false, false, true);
        assert_eq!(f.tok.token_to_id("<0xC2>"), Some(41));
        assert_eq!(f.tok.token_to_id("<0xE6>"), Some(42));
        for skip in [false, true] {
            for (ids, expect) in [
                (&[15u32, 16][..], "\u{FFFD}\u{FFFD}"),
                (&[42u32, 16][..], ""),
                (&[1u32, 15][..], "x\u{FFFD}"),
                (&[1u32, 42][..], "x"),
                (&[1u32, 14][..], "x\u{FFFD}"),
                (&[1u32, 41][..], "x"),
            ] {
                let (out, mm) = run_unseeded(&f.tok, ids, skip, false);
                assert_eq!(out, expect, "[{name} skip={skip}] ids={ids:?}");
                assert_eq!(mm, 0, "[{name} skip={skip}] ids={ids:?}");
                f.assert_unseeded(ids, skip, None);
            }
            if strip {
                // Leading `<0x20>` + `"▁▁"` + unregistered `<0xE6>` keeps both spaces
                // (`"  \u{FFFD}"`), `[1, 11, 7, 15]` deletes one space, and
                // `[11, 36*4, 15]` flushes 4 replacements before id 15 arrives (5, `mm = 1`).
                for (ids, expect, expect_mm) in [
                    (&[11u32, 7, 15][..], "  \u{FFFD}", 0u32),
                    (&[1u32, 11, 7, 15][..], "x  \u{FFFD}", 0),
                    (
                        &[11u32, 36, 36, 36, 36, 15][..],
                        "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}",
                        1,
                    ),
                ] {
                    let (out, mm) = run_unseeded(&f.tok, ids, skip, false);
                    assert_eq!(out, expect, "[{name} skip={skip}] ids={ids:?}");
                    assert_eq!(mm, expect_mm, "[{name} skip={skip}] ids={ids:?}");
                    f.assert_window_twin(ids, skip);
                }
            }
        }
    }
}

/// Pins the exact classes where baseline stream output and whole
/// `decode` already disagree on odd-piece inputs so none of them are silently
/// hidden or dropped.
#[test]
fn pin_main_baseline_stream_vs_whole_decode_classes() {
    // Class 1 (baseline): trailing incomplete UTF-8 character dropped by
    // `Sequence::finish` while whole `decode` renders U+FFFD.
    let bl = build_byte_level();
    assert_eq!(bl.tok.decode(&[1, 14], false).expect("decode"), "x\u{FFFD}");
    assert_eq!(run_unseeded(&bl.tok, &[1, 14], false, false).0, "x");

    let tk = build_tiktoken();
    assert_eq!(tk.tok.decode(&[0, 10], false).expect("decode"), "x\u{FFFD}");
    assert_eq!(run_unseeded(&tk.tok, &[0, 10], false, true).0, "x");

    let bf_rep = build_byte_fallback("byte_fallback_replace_direct", false, false, false);
    assert_eq!(
        bf_rep.tok.decode(&[1, 15], false).expect("decode"),
        "x\u{FFFD}"
    );
    assert_eq!(run_unseeded(&bf_rep.tok, &[1, 15], false, false).0, "x");

    // Class 2 (baseline): contiguous ByteFallback `<0xHH>` run whose
    // valid UTF-8 prefix already emitted before an invalid byte collapses the
    // whole run in `decode`.
    assert_eq!(
        bf_rep.tok.decode(&[1, 11, 13, 1], false).expect("decode"),
        "x\u{FFFD}\u{FFFD}x"
    );
    let (s_col, mm_col) = run_unseeded(&bf_rep.tok, &[1, 11, 13, 1], false, false);
    assert_eq!(s_col, "x \u{FFFD}x");
    assert_eq!(mm_col, 1);

    // Class 3 (pre-existing window-road bug): `ByteFallback + Strip(' ', 1, 0)`
    // drops a valid space when `<0x20>` precedes a space-starting piece; these
    // assertions pin parity with the generic window road, not that the lost
    // space is correct output.
    let bf_strip = build_byte_fallback("byte_fallback_strip_direct", true, false, false);
    let bf_strip_twin = bf_strip.window_twin.as_ref().expect("window twin");
    assert_eq!(
        bf_strip.tok.decode(&[1, 11, 4, 1], false).expect("decode"),
        "x  x"
    );
    let unseeded_strip = run_unseeded(&bf_strip.tok, &[1, 11, 4, 1], false, false);
    assert_eq!(
        unseeded_strip,
        run_unseeded(bf_strip_twin, &[1, 11, 4, 1], false, false),
        "direct stream must match the generic window road on pre-existing Strip space loss"
    );
    assert!(
        matches!(unseeded_strip.0.as_str(), "x x" | "x  x"),
        "unseeded Strip stream lost non-space text: {:?}",
        unseeded_strip.0
    );
    let mut seq_strip_seed =
        Sequence::with_tokens_and_options(Arc::clone(&bf_strip.tok), vec![11], false);
    let mut strip_seed_out = seq_strip_seed.append_token(4).expect("step");
    strip_seed_out.push_str(&seq_strip_seed.append_token(1).expect("step"));
    strip_seed_out.push_str(&seq_strip_seed.finish().expect("finish"));
    let mut twin_strip_seed =
        Sequence::with_tokens_and_options(Arc::clone(bf_strip_twin), vec![11], false);
    let mut twin_seed_out = twin_strip_seed.append_token(4).expect("step");
    twin_seed_out.push_str(&twin_strip_seed.append_token(1).expect("step"));
    twin_seed_out.push_str(&twin_strip_seed.finish().expect("finish"));
    assert_eq!(bf_strip.tok.decode(&[11], false).expect("seed"), "");
    assert_eq!(bf_strip.tok.decode(&[11, 4, 1], false).expect("comb"), " x");
    assert_eq!(
        strip_seed_out, twin_seed_out,
        "seeded stream must match the generic window road on pre-existing Strip space loss"
    );
    assert!(
        matches!(strip_seed_out.as_str(), "x" | " x"),
        "seeded Strip stream lost non-space text: {strip_seed_out:?}"
    );
    // Plain-seeded Strip stream enters `ByteFallbackStream` directly; verify
    // the direct road (`token_ids` stays at the seed `[1]` on byte steps) and
    // whole-decode suffix parity.
    let mut dir_strip_seed =
        Sequence::with_tokens_and_options(Arc::clone(&bf_strip.tok), vec![1], false);
    let mut dir_seed_out = dir_strip_seed.append_token(15).expect("direct seeded byte");
    assert_eq!(
        dir_strip_seed.token_ids(),
        &[1],
        "plain-seeded Strip stream must take direct ByteFallbackStream"
    );
    for &id in &[16u32, 17, 4, 1] {
        dir_seed_out.push_str(&dir_strip_seed.append_token(id).expect("direct seeded step"));
    }
    dir_seed_out.push_str(&dir_strip_seed.finish().expect("direct seeded finish"));
    assert_eq!(
        bf_strip
            .tok
            .decode(&[1, 15, 16, 17, 4, 1], false)
            .expect("direct seeded whole"),
        "x\u{65E5} x"
    );
    assert_eq!(dir_seed_out, "\u{65E5} x");

    // Pre-existing window-road bug (`main` `66a5ed7bd`): under Strip, a leading
    // `<0x20>` followed by 4+ invalid bytes drops `<0x20>`'s U+FFFD when
    // `lost_pending_run` flushes only pending bytes (4 vs whole's 5, `mm = 1`).
    assert_eq!(
        bf_strip
            .tok
            .decode(&[11, 36, 36, 36], false)
            .expect("decode"),
        "\u{FFFD}".repeat(4)
    );
    assert_eq!(
        run_unseeded(&bf_strip.tok, &[11, 36, 36, 36], false, false),
        ("\u{FFFD}".repeat(4), 0)
    );
    assert_eq!(
        bf_strip
            .tok
            .decode(&[11, 36, 36, 36, 36], false)
            .expect("decode"),
        "\u{FFFD}".repeat(5)
    );
    let lost_strip = run_unseeded(&bf_strip.tok, &[11, 36, 36, 36, 36], false, false);
    assert_eq!(
        lost_strip,
        run_unseeded(bf_strip_twin, &[11, 36, 36, 36, 36], false, false),
        "direct stream must match window road on pre-existing Strip lost-run count"
    );
    assert_eq!(lost_strip, ("\u{FFFD}".repeat(4), 1));

    // Class 4 (main baseline): a seed ending in U+FFFD or an incomplete UTF-8
    // prefix withholds that trailing text and releases it once a generated step
    // settles (rather than treating the seed's U+FFFD as already emitted).
    let ms = build_metaspace("metaspace_always", PrependScheme::Always);
    let mut ms_seq = Sequence::with_tokens_and_options(Arc::clone(&ms.tok), vec![13], false);
    let mut ms_out = ms_seq.append_token(1).expect("step");
    ms_out.push_str(&ms_seq.finish().expect("finish"));
    assert_eq!(ms.tok.decode(&[13], false).expect("seed"), "\u{FFFD}");
    assert_eq!(ms.tok.decode(&[13, 1], false).expect("comb"), "\u{FFFD}x");
    assert_eq!(ms_out, "\u{FFFD}x");

    // Class 5 (main baseline): a seeded ByteFallback sequence ending in a
    // completed byte token (`<0x20>`) isolates subsequent generated invalid
    // bytes so they cannot rewrite prompt text.
    let mut bf_seed = Sequence::with_tokens_and_options(Arc::clone(&bf_rep.tok), vec![11], false);
    let mut bf_seed_out = bf_seed.append_token(13).expect("step");
    bf_seed_out.push_str(&bf_seed.append_token(1).expect("step"));
    bf_seed_out.push_str(&bf_seed.finish().expect("finish"));
    assert_eq!(bf_rep.tok.decode(&[11], false).expect("seed"), " ");
    assert_eq!(
        bf_rep.tok.decode(&[11, 13, 1], false).expect("comb"),
        "\u{FFFD}\u{FFFD}x"
    );
    assert_eq!(bf_seed_out, "\u{FFFD}x");
}

/// Exercises `16 MiB` overflow pieces across all decoders in default builds;
/// under `tokenizers-v1`, HF fixtures cap at `u16::MAX` (packed) and Tiktoken holds `16 MiB`.
#[test]
fn overflow_pieces_hold_stream_parity_across_all_decoders() {
    let hf_huge = "a".repeat(HF_OVERFLOW_PIECE_LEN);
    let tk_huge = "a".repeat(OVERFLOW_PIECE_LEN);

    let make_bpe = |pieces: Vec<String>| -> HfTokenizer {
        let mut vocab = Vocab::default();
        for (id, p) in pieces.into_iter().enumerate() {
            vocab.insert(p, id as u32);
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .unk_token("<unk>".into())
            .build()
            .expect("bpe model");
        HfTokenizer::new(model)
    };

    // 1. ByteLevel
    let bl = {
        let mut hf = make_bpe(vec!["<unk>".into(), "x".into(), hf_huge.clone()]);
        hf.with_decoder(Some(ByteLevelDecoder::default()));
        Arc::new(HuggingFaceTokenizer::from_tokenizer(hf)) as Arc<dyn TokenizerTrait>
    };
    // 2. ByteFallback (Replace + Strip)
    let bf_strip = {
        let mut hf = make_bpe(vec!["<unk>".into(), "x".into(), hf_huge.clone()]);
        hf.with_decoder(Some(DecoderSequence::new(vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
            Strip::new(' ', 1, 0).into(),
        ])));
        Arc::new(HuggingFaceTokenizer::from_tokenizer(hf)) as Arc<dyn TokenizerTrait>
    };
    // 3. Metaspace
    let ms = {
        let mut hf = make_bpe(vec!["<unk>".into(), "x".into(), hf_huge.clone()]);
        hf.with_decoder(Some(Metaspace::new(
            '\u{2581}',
            PrependScheme::Always,
            true,
        )));
        Arc::new(HuggingFaceTokenizer::from_tokenizer(hf)) as Arc<dyn TokenizerTrait>
    };
    // 4. WordPiece (no spaces in `hf_huge` keeps cleanup O(n) single memchr)
    let wp = {
        let mut hf = make_bpe(vec!["<unk>".into(), "x".into(), hf_huge]);
        hf.with_decoder(Some(WordPieceDecoder::new("##".to_string(), true)));
        Arc::new(HuggingFaceTokenizer::from_tokenizer(hf)) as Arc<dyn TokenizerTrait>
    };
    // 5. Tiktoken (always exercises true 16 MiB > MAX_ENTRY_LEN overflow)
    let tk_dir = tempfile::tempdir().expect("tempdir");
    let tk_model = format!(
        "{} 0\n{} 1\n{} 2\n",
        STANDARD.encode(b"<unk>"),
        STANDARD.encode(b"x"),
        STANDARD.encode(tk_huge.as_bytes()),
    );
    std::fs::write(tk_dir.path().join("tiktoken.model"), tk_model).expect("write model");
    let tk = Arc::new(TiktokenTokenizer::from_dir(tk_dir.path()).expect("tiktoken"))
        as Arc<dyn TokenizerTrait>;

    for (name, tok, rejects) in [
        ("byte_level", bl, false),
        ("byte_fallback_strip", bf_strip, false),
        ("metaspace", ms, false),
        ("wordpiece", wp, false),
        ("tiktoken", tk, true),
    ] {
        for skip in [false, true] {
            let ids = [1u32, 2, 1];
            let whole = tok.decode(&ids, skip).expect("whole overflow decode");
            let (stream, mm) = run_unseeded(&tok, &ids, skip, rejects);
            assert_eq!(stream.len(), whole.len(), "{name} skip={skip} len");
            assert_eq!(stream, whole, "{name} skip={skip} overflow parity");
            assert_eq!(mm, 0);

            // Seed with the overflow piece, step ordinary, finish, clear, step again.
            let mut seq = Sequence::with_tokens_and_options(Arc::clone(&tok), vec![2], skip);
            let mut out = seq.append_token(1).expect("step after overflow seed");
            out.push_str(&seq.finish().expect("finish"));
            let comb = tok.decode(&[2, 1], skip).expect("comb");
            let seed_w = tok.decode(&[2], skip).expect("seed");
            assert_eq!(
                out,
                comb.strip_prefix(&seed_w).expect("prefix"),
                "{name} skip={skip} seeded overflow"
            );
            seq.clear();
            let mut post = seq.append_token(1).expect("post-clear");
            post.push_str(&seq.finish().expect("post-clear finish"));
            assert_eq!(post, tok.decode(&[1], skip).expect("ord"));
        }
    }
}

#[test]
fn odd_piece_stream_parity_suite() {
    let fixtures = all_fixtures();
    let mut total_lists = 0usize;
    let mut total_sequences = 0usize;
    for f in &fixtures {
        let full_triples = matches!(
            f.name,
            "byte_level"
                | "byte_fallback_replace"
                | "byte_fallback_strip"
                | "metaspace_always"
                | "wordpiece_cleanup"
                | "tiktoken"
        );
        total_lists += exercise_unseeded_fixture(f, full_triples);
        total_sequences += exercise_call_sequences(f);
    }
    println!(
        "RESULT odd_piece_streams fixtures={} unseeded_lists={} call_sequences={} pinned_main_classes=5 status=ok",
        fixtures.len(),
        total_lists,
        total_sequences
    );
}

/// Pins exact `(stream, prefix_mismatches)` parity against `main` (`66a5ed7bd`)
/// across all 99,640 exhaustive ByteFallback quirk-space streams.
#[test]
fn byte_fallback_quirk_space_matches_main_baseline() {
    let fixtures = [
        build_byte_fallback("byte_fallback_replace_direct", false, false, false),
        build_byte_fallback("byte_fallback_strip_direct", true, false, false),
        build_byte_fallback_with_options(
            "byte_fallback_replace_dup_byte",
            false,
            false,
            false,
            true,
        ),
        build_byte_fallback_with_options("byte_fallback_strip_dup_byte", true, false, false, true),
    ];
    let mut total = 0usize;
    for f in &fixtures {
        let sp_bos = f.tok.token_to_id("<s>").expect("bos");
        let lists = quirk_space_lists(sp_bos);
        for skip in [false, true] {
            let mut digest = MainDigest::new();
            for ids in &lists {
                let (out, mm) = stream_fast_into(&f.tok, ids, skip);
                digest.record_unseeded(ids, &out, mm);
                total += 1;
            }
            assert_eq!(
                digest.finish(),
                lookup_digest(MAIN_QUIRK_SPACE_DIGESTS, f.name, skip),
                "[{} skip={skip}] quirk-space digest drifted from main (66a5ed7bd); run `--ignored diagnose_main_baseline_digests`",
                f.name
            );
        }
    }
    assert_eq!(total, 99_640);
}

/// Prints updated `main` digest tables and the first differing input for any
/// moved `(fixture, skip)` digest (run manually with `--ignored --nocapture`).
#[test]
#[ignore]
fn diagnose_main_baseline_digests() {
    for f in &all_fixtures() {
        let full_triples = matches!(
            f.name,
            "byte_level"
                | "byte_fallback_replace"
                | "byte_fallback_strip"
                | "metaspace_always"
                | "wordpiece_cleanup"
                | "tiktoken"
        );
        for skip in [false, true] {
            let mut d = MainDigest::new();
            let lists = unseeded_lists_for_fixture(f, full_triples, skip);
            for ids in &lists {
                let (out, mm) = stream_fast_into(&f.tok, ids, skip);
                d.record_unseeded(ids, &out, mm);
            }
            let got = d.finish();
            let want = lookup_digest(MAIN_PARITY_UNSEEDED_DIGESTS, f.name, skip);
            println!(
                "UNSEEDED ({:?}, {skip}, 0x{:016x}, 0x{:016x}) match={}",
                f.name,
                got.0,
                got.1,
                got == want
            );
            if got != want {
                if let Some(ref twin) = f.window_twin {
                    for ids in &lists {
                        let a = stream_fast_into(&f.tok, ids, skip);
                        let b = stream_fast_into(twin, ids, skip);
                        if a != b {
                            println!(
                                "  FIRST_TWIN_DIFF [{} skip={skip}] ids={ids:?} head={a:?} twin={b:?}",
                                f.name
                            );
                            break;
                        }
                    }
                }
            }
            let mut all_seeds: Vec<Vec<u32>> = vec![Vec::new()];
            all_seeds.extend(f.seeds_1.iter().cloned());
            all_seeds.extend(f.seeds_8.iter().cloned());
            let mut sd = MainDigest::new();
            for seed in &all_seeds {
                for &t1 in &f.triple_odd {
                    let tail = [t1, f.ordinary];
                    let mut seq = if seed.is_empty() {
                        Sequence::new_with_options(Arc::clone(&f.tok), skip)
                    } else {
                        Sequence::with_tokens_and_options(Arc::clone(&f.tok), seed.clone(), skip)
                    };
                    let mut out = String::new();
                    for &id in &tail {
                        out.push_str(&seq.append_token(id).expect("step"));
                    }
                    out.push_str(&seq.finish().expect("finish"));
                    sd.record_seeded(seed, &tail, &out, seq.prefix_mismatches());
                }
            }
            let sgot = sd.finish();
            let swant = lookup_digest(MAIN_PARITY_SEEDED_DIGESTS, f.name, skip);
            println!(
                "SEEDED ({:?}, {skip}, 0x{:016x}, 0x{:016x}) match={}",
                f.name,
                sgot.0,
                sgot.1,
                sgot == swant
            );
        }
    }
    for f in [
        build_byte_fallback("byte_fallback_replace_direct", false, false, false),
        build_byte_fallback("byte_fallback_strip_direct", true, false, false),
        build_byte_fallback_with_options(
            "byte_fallback_replace_dup_byte",
            false,
            false,
            false,
            true,
        ),
        build_byte_fallback_with_options("byte_fallback_strip_dup_byte", true, false, false, true),
    ] {
        let sp_bos = f.tok.token_to_id("<s>").expect("bos");
        let lists = quirk_space_lists(sp_bos);
        for skip in [false, true] {
            let mut d = MainDigest::new();
            for ids in &lists {
                let (out, mm) = stream_fast_into(&f.tok, ids, skip);
                d.record_unseeded(ids, &out, mm);
            }
            let got = d.finish();
            let want = lookup_digest(MAIN_QUIRK_SPACE_DIGESTS, f.name, skip);
            println!(
                "QUIRK ({:?}, {skip}, 0x{:016x}, 0x{:016x}) match={}",
                f.name,
                got.0,
                got.1,
                got == want
            );
            if got != want {
                if let Some(ref twin) = f.window_twin {
                    for ids in &lists {
                        let a = stream_fast_into(&f.tok, ids, skip);
                        let b = stream_fast_into(twin, ids, skip);
                        if a != b {
                            println!(
                                "  FIRST_QUIRK_TWIN_DIFF [{} skip={skip}] ids={ids:?} head={a:?} twin={b:?}",
                                f.name
                            );
                            break;
                        }
                    }
                }
            }
        }
    }
}
