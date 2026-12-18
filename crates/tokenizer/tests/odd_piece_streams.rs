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

const CHECKPOINT_BLOCK: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
enum BaselineKind {
    Unseeded,
    Seeded,
    Quirk,
}

impl BaselineKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Unseeded => "unseeded",
            Self::Seeded => "seeded",
            Self::Quirk => "quirk",
        }
    }

    const fn table_name(self) -> &'static str {
        match self {
            Self::Unseeded => "MAIN_PARITY_UNSEEDED_DIGESTS",
            Self::Seeded => "MAIN_PARITY_SEEDED_DIGESTS",
            Self::Quirk => "MAIN_QUIRK_SPACE_DIGESTS",
        }
    }

    fn table(self) -> &'static [RecordedBaseline] {
        match self {
            Self::Unseeded => MAIN_PARITY_UNSEEDED_DIGESTS,
            Self::Seeded => MAIN_PARITY_SEEDED_DIGESTS,
            Self::Quirk => MAIN_QUIRK_SPACE_DIGESTS,
        }
    }
}

/// Recorded `main` (`66a5ed7bd`) baseline digest plus per-512-row block
/// checkpoints for one `(fixture, skip)` stream set.
struct RecordedBaseline {
    fixture: &'static str,
    skip: bool,
    rows: usize,
    digest: (u64, u64),
    blocks: &'static [u64],
}

/// Deterministic 128-bit digest folding every caller-observable output of a
/// stream run (seed, ids, per-step text/bool/mismatches, finish, final
/// mismatches, and whole `decode`) for exact parity with `main` (`66a5ed7bd`).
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

    fn record_ids(&mut self, ids: &[u32]) {
        self.mix(ids.len() as u64);
        for &id in ids {
            self.mix(u64::from(id));
        }
    }

    fn finish(self) -> (u64, u64) {
        (self.0, self.1)
    }
}

/// Folds rows into an overall 128-bit digest plus one 64-bit checkpoint per
/// [`CHECKPOINT_BLOCK`] rows so any drift narrows straight to a small block.
struct BlockDigestTracker {
    total: MainDigest,
    block: MainDigest,
    in_block: usize,
    rows: usize,
    blocks: Vec<u64>,
}

impl BlockDigestTracker {
    fn new() -> Self {
        Self {
            total: MainDigest::new(),
            block: MainDigest::new(),
            in_block: 0,
            rows: 0,
            blocks: Vec::new(),
        }
    }

    fn begin_row(&mut self, seed: &[u32], ids: &[u32]) {
        self.total.record_ids(seed);
        self.total.record_ids(ids);
        self.block.record_ids(seed);
        self.block.record_ids(ids);
    }

    fn record_step(&mut self, text: &str, appended: bool, mm: u32) {
        self.total.record_bytes(text.as_bytes());
        self.total.mix(u64::from(appended));
        self.total.mix(u64::from(mm));
        self.block.record_bytes(text.as_bytes());
        self.block.mix(u64::from(appended));
        self.block.mix(u64::from(mm));
    }

    fn end_row(&mut self, finish: &str, final_mm: u32, whole: &str) {
        self.total.record_bytes(finish.as_bytes());
        self.total.mix(u64::from(final_mm));
        self.total.record_bytes(whole.as_bytes());
        self.block.record_bytes(finish.as_bytes());
        self.block.mix(u64::from(final_mm));
        self.block.record_bytes(whole.as_bytes());
        self.rows += 1;
        self.in_block += 1;
        if self.in_block == CHECKPOINT_BLOCK {
            let b = std::mem::replace(&mut self.block, MainDigest::new());
            self.blocks.push(b.finish().0);
            self.in_block = 0;
        }
    }

    fn finish(mut self) -> (usize, (u64, u64), Vec<u64>) {
        if self.in_block > 0 {
            self.blocks.push(self.block.finish().0);
        }
        (self.rows, self.total.finish(), self.blocks)
    }
}

fn lookup_baseline(
    kind: BaselineKind,
    name: &str,
    skip: bool,
) -> Option<&'static RecordedBaseline> {
    kind.table()
        .iter()
        .find(|r| r.fixture == name && r.skip == skip)
}

fn baseline_mismatch_report(
    kind: BaselineKind,
    f: &VocabFixture,
    skip: bool,
    rows: &[(Vec<u32>, Vec<u32>)],
    got: (usize, (u64, u64), &[u64]),
    rec: &RecordedBaseline,
) -> Option<String> {
    let (got_rows, got_digest, got_blocks) = got;
    if got_rows == rec.rows && got_digest == rec.digest && got_blocks == rec.blocks {
        return None;
    }
    let regen_cmd = "cargo test -p llm-tokenizer --test odd_piece_streams -- --ignored --nocapture diagnose_main_baseline_digests";
    if let Some(bad_block) = got_blocks
        .iter()
        .zip(rec.blocks.iter())
        .position(|(a, b)| a != b)
    {
        let start = bad_block * CHECKPOINT_BLOCK;
        let end = ((bad_block + 1) * CHECKPOINT_BLOCK).min(rows.len());
        let twin_hint = f
            .window_twin
            .as_ref()
            .filter(|_| start < end)
            .and_then(|twin| {
                rows[start..end].iter().enumerate().find_map(|(off, (seed, ids))| {
                    let mut a = BlockDigestTracker::new();
                    let mut b = BlockDigestTracker::new();
                    let (_, sa, ma, wa) = observe_stream(&f.tok, seed, ids, skip, false, Some(&mut a));
                    let (_, sb, mb, wb) = observe_stream(twin, seed, ids, skip, false, Some(&mut b));
                    (a.finish().1 != b.finish().1).then(|| {
                        format!(
                            " first twin diff at row {} seed={seed:?} ids={ids:?} head=({sa:?},mm={ma},w={wa:?}) twin=({sb:?},mm={mb},w={wb:?});",
                            start + off
                        )
                    })
                })
            })
            .unwrap_or_default();
        return Some(format!(
            "[{} {} skip={skip}] baseline digest drifted from main (66a5ed7bd) at block {bad_block} (rows {start}..{end});{twin_hint} run `ODD_PIECE_DUMP_BLOCK=\"{}:{}:{skip}:{bad_block}\" {regen_cmd}`",
            kind.label(),
            f.name,
            kind.label(),
            f.name,
        ));
    }
    if got_rows != rec.rows || got_blocks.len() != rec.blocks.len() {
        return Some(format!(
            "[{} {} skip={skip}] baseline row/block count moved (rows {got_rows} vs {}, blocks {} vs {}); regenerate with `{regen_cmd}`",
            kind.label(),
            f.name,
            rec.rows,
            got_blocks.len(),
            rec.blocks.len(),
        ));
    }
    Some(format!(
        "[{} {} skip={skip}] aggregate digest moved ({got_digest:?} != {:?}), no block moved: recorded tables are inconsistent; regenerate with `{regen_cmd}`",
        kind.label(),
        f.name,
        rec.digest,
    ))
}

fn verify_baseline(
    kind: BaselineKind,
    f: &VocabFixture,
    skip: bool,
    rows: &[(Vec<u32>, Vec<u32>)],
    tracker: BlockDigestTracker,
) {
    let (got_rows, got_digest, got_blocks) = tracker.finish();
    let rec = lookup_baseline(kind, f.name, skip).expect("missing recorded main baseline");
    let report = baseline_mismatch_report(
        kind,
        f,
        skip,
        rows,
        (got_rows, got_digest, got_blocks.as_slice()),
        rec,
    );
    assert!(report.is_none(), "{}", report.unwrap_or_default());
}

// BEGIN RECORDED MAIN (66a5ed7bd) TABLES — regenerated by `diagnose_main_baseline_digests`.

/// Recorded `main` (`66a5ed7bd`) baselines across all 57,682 unseeded parity
/// runs (15 fixtures x 2 skip modes; identical under `tokenizers-v1`).
#[rustfmt::skip]
const MAIN_PARITY_UNSEEDED_DIGESTS: &[RecordedBaseline] = &[
    RecordedBaseline { fixture: "byte_level", skip: false, rows: 2978,
        digest: (0x7095bcb18f0f3f4b, 0xe5a53698510a1524), blocks: &[
            0xf496d389821eb6d1, 0xe3f782ab5e199be3, 0xc460212255b7fdf1, 0x195eea39759cbd44,
            0x2d1f9ccc095146c4, 0x9bbc7375f691a6fb,
        ] },
    RecordedBaseline { fixture: "byte_level", skip: true, rows: 2978,
        digest: (0x6dd78402e0029b73, 0x77cec9867c7acfa3), blocks: &[
            0x3c079810b88feef1, 0x23f1cefae865e076, 0x6472bcba3bb36997, 0xf784e845885d1520,
            0x8260dfbcf47fa229, 0xb2abfcd20ccbc0bd,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_direct", skip: false, rows: 1183,
        digest: (0xdde6ce59e8b3e7d8, 0xde251230d39ae29b), blocks: &[
            0x7b72957743f22c92, 0x218e43e72492ca1c, 0xef149f4914ad49a4,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_direct", skip: true, rows: 1183,
        digest: (0x5f186addb3b3e228, 0x593ab29aa9b1e37c), blocks: &[
            0xd427956d790827ac, 0x9fd9e9f8ffd709e9, 0xb4398cca397932a3,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_direct", skip: false, rows: 1183,
        digest: (0xc77caf1cb23e884f, 0x305bf542c118e9f4), blocks: &[
            0xa21db7089510e135, 0xb1dc981f178a8429, 0xf58b106b1d37b643,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_direct", skip: true, rows: 1183,
        digest: (0x7f458cc7873e15b2, 0x7fc7532896d635e0), blocks: &[
            0x2f4535ce59a4c11d, 0x6b3d9e20186f259c, 0x9710cfa540efae69,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_dup_byte", skip: false, rows: 1502,
        digest: (0x528e5f4d0cf62838, 0xf2c7a3479dbe8194), blocks: &[
            0xc935ab528473cd72, 0x8bc3a35da56d2215, 0x1a13c8bd62d18f23,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_dup_byte", skip: true, rows: 1502,
        digest: (0xa1054cb2a8ff1c00, 0x578c31b37954e7c4), blocks: &[
            0x6ed0c5b49c1f5105, 0xbb89e20d8fc75262, 0x4415bd4e23eeac37,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_dup_byte", skip: false, rows: 1502,
        digest: (0x0f1b3e39d8ef360a, 0x4ccd60e4c992b974), blocks: &[
            0x79180f91cc0658a2, 0x25db4e704e4edd5a, 0xf940cb8221a44fa6,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_dup_byte", skip: true, rows: 1502,
        digest: (0x11313e0cd8c77daa, 0xc5eb0e20feb59319), blocks: &[
            0x82de08da2e46fd47, 0xa4e9165158855b0e, 0x3caf7d948e17e3f3,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace", skip: false, rows: 3002,
        digest: (0x9c0a7d16e92c5f31, 0x1b3d73ba9a3b8d63), blocks: &[
            0x2640a14c072b66ef, 0x1516fadd13e39350, 0xc569de9163b734c0, 0x9e9f612d8cac1f94,
            0x88c709a031ebc8aa, 0x603120adca5a57c5,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace", skip: true, rows: 3002,
        digest: (0x1d14a89ce3894aba, 0x9ff9f615d4f3c0c3), blocks: &[
            0x5a181b2ff9f4ec25, 0x951a05bdde37f62e, 0x9c8d0a6233999209, 0x9ba0bbcf2376ee24,
            0x7e20241d3f2d27cc, 0x760bf19ed623aba3,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip", skip: false, rows: 3002,
        digest: (0x207912e07a384bfa, 0x1153e336f4f76e94), blocks: &[
            0xafa68d93bbf2b24a, 0xc0a2612ef8277169, 0x841be83bc65f2d42, 0xa9bf13b26d79d6c4,
            0xed483953deaee445, 0x373be97c062ef49f,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip", skip: true, rows: 3002,
        digest: (0xcd50cd333853c454, 0x48ac34239f12711f), blocks: &[
            0x82fb1de9fc3402f2, 0xd4f521c3be0658dc, 0xc8b309f3445b1470, 0x69a8bb1e8baa39ad,
            0x357530c9ffc53d80, 0x9bf32e0a88b7deda,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_empty_only", skip: false, rows: 1284,
        digest: (0x7fa549555a13c61c, 0x47777dda3beb2d85), blocks: &[
            0x425a8ca9f4ff31e4, 0x8f38a15dde02d481, 0x69d2ba98b60e486d,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_empty_only", skip: true, rows: 1284,
        digest: (0xc48dd483966f1942, 0x7047e3038ba8273b), blocks: &[
            0xab8fb5bcc0920108, 0x3b9bd4fe524248e2, 0x126f942f45534adc,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_special_byte_only", skip: false, rows: 1284,
        digest: (0xe9a9b0a6c6f0b9a9, 0x0aca805bddeef17b), blocks: &[
            0x2742c157bb924138, 0x255700e373c6f57a, 0xd0668a9a936a260f,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_special_byte_only", skip: true, rows: 1284,
        digest: (0x9934fc4f5e6fc135, 0x765a42bb3a6803cc), blocks: &[
            0x080cccd3cc21ff04, 0x3c6dddca378836c6, 0x3acb17d89c70c0cd,
        ] },
    RecordedBaseline { fixture: "metaspace_always", skip: false, rows: 2655,
        digest: (0xa3db242ef37d87f9, 0xe25c06cef58ee1b6), blocks: &[
            0x575fa41294852200, 0x188d8b8810ace2de, 0xe72618d4c289bd46, 0x8a0ef7e5b51f6c80,
            0x5e350a309ebc16e6, 0x298df6bd86fe04ba,
        ] },
    RecordedBaseline { fixture: "metaspace_always", skip: true, rows: 2655,
        digest: (0xadea444e96e40b8a, 0x76aa6cbfb8b27321), blocks: &[
            0x092d8f957c22fd79, 0xc7956ec29e5b67ae, 0x0490bf43bf88c657, 0x86b88bd9a383f696,
            0x0414972e0c2fa81f, 0x3a210afa2bef998a,
        ] },
    RecordedBaseline { fixture: "metaspace_first", skip: false, rows: 1044,
        digest: (0x0b4d4615ee7cb413, 0x6e60874b9d0973fc), blocks: &[
            0x575fa41294852200, 0xb2c6694fab98e047, 0x26ddae76e3385690,
        ] },
    RecordedBaseline { fixture: "metaspace_first", skip: true, rows: 1044,
        digest: (0xac8b77407f600dff, 0xc6721e240a10b4ad), blocks: &[
            0x092d8f957c22fd79, 0xfba3d245fa127f8e, 0xc6f841efc7800a18,
        ] },
    RecordedBaseline { fixture: "metaspace_never", skip: false, rows: 1044,
        digest: (0xfb4bf6c911f6d1a6, 0x005107c25cbf90f8), blocks: &[
            0x6082c21f0d288a48, 0x3e6a9db4c46428f7, 0xa041d7ed83ad72c3,
        ] },
    RecordedBaseline { fixture: "metaspace_never", skip: true, rows: 1044,
        digest: (0x21ecabd07c38d64b, 0x4c19e7efc5b21de6), blocks: &[
            0x1f3dd035a5810f0d, 0x3149f6ec23a3d1a3, 0x6b569107bd8d93bd,
        ] },
    RecordedBaseline { fixture: "wordpiece_cleanup", skip: false, rows: 2962,
        digest: (0x00fc836f720d9849, 0xc2025d8aec0b26bf), blocks: &[
            0x3dfb85fd9df4e452, 0x21225194a9779cd9, 0x98770c289cb266cd, 0xe05cd873d4f859be,
            0xb8400b0eb07016ac, 0x62a5d0662ca14f64,
        ] },
    RecordedBaseline { fixture: "wordpiece_cleanup", skip: true, rows: 2962,
        digest: (0x68421be02df1f546, 0xc761c35a785fef9f), blocks: &[
            0xbdb1a6867064554c, 0xac8b0d7bd6d77e9b, 0x8a055286d3d93bbc, 0xc11712f4c35e17d2,
            0x626afa38b94fc9e6, 0x5143295f4046a534,
        ] },
    RecordedBaseline { fixture: "wordpiece_raw", skip: false, rows: 1351,
        digest: (0xe867c4a4c295b5cc, 0x8ca9049788c91b71), blocks: &[
            0xa8b7a61d49f9a9f9, 0x9ced7a9254ecf421, 0xcafad033c3029464,
        ] },
    RecordedBaseline { fixture: "wordpiece_raw", skip: true, rows: 1351,
        digest: (0xe523c6a6631ad4a3, 0x515738c41bb05535), blocks: &[
            0x3846f4e5dee484f1, 0xc8cd544006f10df8, 0xc592c85ced1bb020,
        ] },
    RecordedBaseline { fixture: "tiktoken", skip: false, rows: 2865,
        digest: (0xfeb8b9682e6211b9, 0xa5dc4cd0b6314a7e), blocks: &[
            0x6106c41b7ff321d5, 0x102f6d4fc9aaf69c, 0x98b54db00bec685f, 0x2499ba0e967a286d,
            0x90b695c99b206301, 0xa55eea8f3b0fba1c,
        ] },
    RecordedBaseline { fixture: "tiktoken", skip: true, rows: 2865,
        digest: (0x5d921ffd456d0c55, 0xdbfd6d2e4c573967), blocks: &[
            0x29aed6090859f1dc, 0x74f34fdda03caebf, 0x9e8dd73e282c1f7c, 0x35c25498ef419c8a,
            0x3d2714825617dd59, 0x5683bc53501f54a0,
        ] },
];

/// Recorded `main` (`66a5ed7bd`) baselines across all 3,120 seeded
/// `seed + [t1, ordinary]` runs (15 fixtures x 2 skip modes; identical under `tokenizers-v1`).
#[rustfmt::skip]
const MAIN_PARITY_SEEDED_DIGESTS: &[RecordedBaseline] = &[
    RecordedBaseline { fixture: "byte_level", skip: false, rows: 112,
        digest: (0xb6a57524e2bea0ec, 0x006b71c660b8715f), blocks: &[
            0xb6a57524e2bea0ec,
        ] },
    RecordedBaseline { fixture: "byte_level", skip: true, rows: 112,
        digest: (0x87351bbf4e3850aa, 0x3824b4fa76b467e4), blocks: &[
            0x87351bbf4e3850aa,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_direct", skip: false, rows: 104,
        digest: (0xcf3efe4101baf1ae, 0x490dd3a1e49f038b), blocks: &[
            0xcf3efe4101baf1ae,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_direct", skip: true, rows: 104,
        digest: (0x4a0b1acc77d7b138, 0x05c19ab4528cf096), blocks: &[
            0x4a0b1acc77d7b138,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_direct", skip: false, rows: 104,
        digest: (0xc41fd6d01903d551, 0xdf301716881dd50e), blocks: &[
            0xc41fd6d01903d551,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_direct", skip: true, rows: 104,
        digest: (0x755b681435c5082f, 0x74d6ad763e19caa9), blocks: &[
            0x755b681435c5082f,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_dup_byte", skip: false, rows: 120,
        digest: (0x5132d266857ac492, 0xf1fae85ff267d82d), blocks: &[
            0x5132d266857ac492,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_dup_byte", skip: true, rows: 120,
        digest: (0x877fedfc769646db, 0x9610eeb2f0f13888), blocks: &[
            0x877fedfc769646db,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_dup_byte", skip: false, rows: 120,
        digest: (0x8f746b0bd5a17520, 0x46846e47c2a7a3a6), blocks: &[
            0x8f746b0bd5a17520,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_dup_byte", skip: true, rows: 120,
        digest: (0x11f5e51e50350cdf, 0x394d0ae8735180bf), blocks: &[
            0x11f5e51e50350cdf,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace", skip: false, rows: 112,
        digest: (0xf0e319e90bb48867, 0x1d5304c176898181), blocks: &[
            0xf0e319e90bb48867,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace", skip: true, rows: 112,
        digest: (0xbc3a58fcd0e9c0ea, 0xd6a64811003b5367), blocks: &[
            0xbc3a58fcd0e9c0ea,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip", skip: false, rows: 112,
        digest: (0xb651623d55255276, 0x400b1e47d30447fb), blocks: &[
            0xb651623d55255276,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip", skip: true, rows: 112,
        digest: (0x7ae9b5d49dcd629b, 0xc6eb84e7c9e8cd0d), blocks: &[
            0x7ae9b5d49dcd629b,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_empty_only", skip: false, rows: 112,
        digest: (0x579920f9645cd042, 0x172e576b98234e39), blocks: &[
            0x579920f9645cd042,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_empty_only", skip: true, rows: 112,
        digest: (0x876f68efc104c2e4, 0xe4ba69301da0548a), blocks: &[
            0x876f68efc104c2e4,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_special_byte_only", skip: false, rows: 104,
        digest: (0x22cbefc635e82fe6, 0x5b32fa4403f25ff0), blocks: &[
            0x22cbefc635e82fe6,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_special_byte_only", skip: true, rows: 104,
        digest: (0x932b5ca7c4baff65, 0x03a5e7350123e205), blocks: &[
            0x932b5ca7c4baff65,
        ] },
    RecordedBaseline { fixture: "metaspace_always", skip: false, rows: 88,
        digest: (0xa4aefb43a7f069ca, 0x425964771c3d64a7), blocks: &[
            0xa4aefb43a7f069ca,
        ] },
    RecordedBaseline { fixture: "metaspace_always", skip: true, rows: 88,
        digest: (0x7f51b5700eeb456a, 0x2ac26add47e3f0b6), blocks: &[
            0x7f51b5700eeb456a,
        ] },
    RecordedBaseline { fixture: "metaspace_first", skip: false, rows: 88,
        digest: (0xa4aefb43a7f069ca, 0x425964771c3d64a7), blocks: &[
            0xa4aefb43a7f069ca,
        ] },
    RecordedBaseline { fixture: "metaspace_first", skip: true, rows: 88,
        digest: (0x7f51b5700eeb456a, 0x2ac26add47e3f0b6), blocks: &[
            0x7f51b5700eeb456a,
        ] },
    RecordedBaseline { fixture: "metaspace_never", skip: false, rows: 88,
        digest: (0x5d02f410b119bf4b, 0xbc9a0f14f000a316), blocks: &[
            0x5d02f410b119bf4b,
        ] },
    RecordedBaseline { fixture: "metaspace_never", skip: true, rows: 88,
        digest: (0x9c3886cddcf66c19, 0xb4713469912d5a1b), blocks: &[
            0x9c3886cddcf66c19,
        ] },
    RecordedBaseline { fixture: "wordpiece_cleanup", skip: false, rows: 96,
        digest: (0x21685e41f926dc93, 0x0301c5445093e73d), blocks: &[
            0x21685e41f926dc93,
        ] },
    RecordedBaseline { fixture: "wordpiece_cleanup", skip: true, rows: 96,
        digest: (0x1abe7f8e152cd1dd, 0x8b5c7c73b9fce35f), blocks: &[
            0x1abe7f8e152cd1dd,
        ] },
    RecordedBaseline { fixture: "wordpiece_raw", skip: false, rows: 96,
        digest: (0x2a63824eb11efffb, 0x46e2d32be402e8a0), blocks: &[
            0x2a63824eb11efffb,
        ] },
    RecordedBaseline { fixture: "wordpiece_raw", skip: true, rows: 96,
        digest: (0x5b47c489fb786e07, 0x480a293cb202dcd2), blocks: &[
            0x5b47c489fb786e07,
        ] },
    RecordedBaseline { fixture: "tiktoken", skip: false, rows: 104,
        digest: (0xa13ea70c852de66b, 0x8a191371be79f459), blocks: &[
            0xa13ea70c852de66b,
        ] },
    RecordedBaseline { fixture: "tiktoken", skip: true, rows: 104,
        digest: (0x6843e046ebe78b0e, 0xd13b0a924ba68997), blocks: &[
            0x6843e046ebe78b0e,
        ] },
];

/// Recorded `main` (`66a5ed7bd`) baselines across all 99,640 exhaustive
/// ByteFallback quirk-space runs (4 fixtures x 2 skip modes; identical under `tokenizers-v1`).
#[rustfmt::skip]
const MAIN_QUIRK_SPACE_DIGESTS: &[RecordedBaseline] = &[
    RecordedBaseline { fixture: "byte_fallback_replace_direct", skip: false, rows: 12455,
        digest: (0x0b8e15679aba443a, 0xa47ebbd2fed9decc), blocks: &[
            0xbbecd518887a80be, 0xc0f9067596b83fc0, 0x462912873b41d259, 0x2359198e8afa9dca,
            0x71fba530ed2687b2, 0x8cdc7bddd07a0983, 0xe7c6ed3569028d56, 0x38f6065c699ffce2,
            0x85f7d16139b3ad0a, 0xbe9c38f5caa691f3, 0x086a094ea4d5392b, 0x1c2ce71914b38532,
            0x8e8a15f91bedc19e, 0xaf6627da0da781a8, 0xb508d92a940146ef, 0xc61579975f7c5724,
            0xc48ca9b6506cd030, 0x5669e05348009ef0, 0x446bb8c63f19b9f5, 0x54714e6114ef742f,
            0xac22686f1155807f, 0x3e8b4a1b07437da2, 0x015ed7d6e3bdc51b, 0xd83336d71c52d4e8,
            0xd19ef2d2fab06561,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_direct", skip: true, rows: 12455,
        digest: (0x0746ca03a87ca3ac, 0x43a32a3d23bb6885), blocks: &[
            0x95631f2459197a84, 0xc957b0531faa2e00, 0x6bd827559e299705, 0x79c0837b2d794ea3,
            0x860d07fc6971511b, 0x7a7d730739c9d986, 0x9b2b52129b59e29f, 0x33391cf45db7f1a6,
            0x9a4ed4c6a9eeaa66, 0x2526e12194ac2254, 0xd5ad5ba08afab32c, 0xcfdf3cfdbd56fbcb,
            0x19da0a9255c8874c, 0xf3ba81bcb6f2f1ad, 0xfbab88c7c7efb8f2, 0x8ad0a1be53202439,
            0xdd5c8e36b0d89e5e, 0xbe86be9d9860821b, 0xaeacbe916917ce6a, 0x87cfe93717f97e28,
            0x4879ee05d2b95ff5, 0xcf7e5e0cc56a835b, 0x421457abb34cf0dc, 0x9ce6b706b4a65e1c,
            0x15ed191bb0437c5c,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_direct", skip: false, rows: 12455,
        digest: (0x719c64b6b6d61b2f, 0xb8f35c7d982130f9), blocks: &[
            0xd036a80b49dde2a9, 0x8131e8a73d2657f4, 0xe8df236773c1a167, 0x52662b10b5ba4acc,
            0x7bc9a5cdbae94d44, 0x5c73bf2a46c672d8, 0xebf13566590124ef, 0x02278c8b7503b61b,
            0x72a70b84055f7828, 0x75cdf09853e66578, 0x320cf48eab565dc8, 0xdf24856f59b739b4,
            0x8d105d67305c161e, 0x31c890cd8a46ad1a, 0xd13756333a08726f, 0xc1307829a93840b4,
            0x4d009f6c54c17312, 0x41571ef3d9fe9326, 0xb51df4c2d67cea08, 0x2e36a210e83638a9,
            0x2d04150e0d986812, 0xa56fcc360b031e82, 0xc5e3370125cb96b8, 0xf099d69b51478cc5,
            0x42ae26c3bd4a70c4,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_direct", skip: true, rows: 12455,
        digest: (0x9d2ce2c9c56f13ad, 0xd3a5c62ee2e61a47), blocks: &[
            0xf17929f84e0694f0, 0x34dcc62c955a73b8, 0x9f4585aa08bf8d0f, 0x00ca406bfcfaf99c,
            0x32d0f7344c75c23b, 0x7924e8ef094dfaba, 0x7e4ee8cb9a0a3568, 0x0b371750c8705781,
            0xb5afad35b259f9f0, 0xc0350a8b2b3bba18, 0x7221252409a918fe, 0xed07f9022d05f29c,
            0x9989b2cf95280908, 0xe3f3a41f77c86155, 0x3d0ed0edcaf8e2fa, 0xdf1bd5abf5777b00,
            0x45cdf8801374ec34, 0xaa281770ccdd1313, 0x9a76832188a4da11, 0x253dd58af730ee96,
            0x54fd372c3f640c34, 0x69879f219afc13a1, 0xa73d2d2178b46b13, 0x1dbab68b1ca26a49,
            0x908e661db53b6bc0,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_dup_byte", skip: false, rows: 12455,
        digest: (0xf92bbb572d95b030, 0xcdb65eed9ecdf20e), blocks: &[
            0xc9e019d27a16a59a, 0xdc4642b5a6754758, 0x3302664b8d3fc674, 0x9d880c2a5f029191,
            0x9df80f9be87a344b, 0x0fa902d27c62b4f3, 0x273c808abbd481d2, 0x8b6cbd96f1e746df,
            0x03f9258658e53e80, 0xb5d8fb0be7218fed, 0x4fe6d13042855c37, 0x78d653b1f1aac19e,
            0x2590036cdf798559, 0x21b812604e1a6495, 0x0f81d3463eb890f7, 0xa86cf758559593cc,
            0x1d567b67fca74c4f, 0x19b9a6725822fb09, 0xbf282c45ee128e36, 0xea1e533c6828735f,
            0x5b3013e2b7e942d0, 0x8dbe812b68da4182, 0x5e30ae73d99f2d5d, 0x4201b75491117cea,
            0xe058684cf29e9ca3,
        ] },
    RecordedBaseline { fixture: "byte_fallback_replace_dup_byte", skip: true, rows: 12455,
        digest: (0x233cc6cd8c85c55d, 0xca1ec7ed7c90a148), blocks: &[
            0x3b3bbc441420d65e, 0x76820d9b2e0af2cd, 0x643574fade64efe8, 0xc231aad2b2c61e0e,
            0x3385aa391490b5dd, 0xf5079826a9a8efdc, 0x7668b0c4ba0bb6e2, 0xd343a72d6c071755,
            0x4073d35bbe72411e, 0x344aeb000108752a, 0x4a83f53dcf7f12e1, 0x8ca9648458843930,
            0x8647f3362f72ba3c, 0x1f4ba8d4b5eda798, 0x7dbff8a0acbb88b1, 0x0a7308f6974e3d92,
            0xa43ba5f92cd31406, 0x4e8e6cfe7c65111b, 0x91f89fa5db797ddf, 0xa6f09242258282cb,
            0x277fc5da4a9f5795, 0x1ba01517fc7cc355, 0xeef499bf52981eac, 0xb46140215067088b,
            0x94890e87c84d3f38,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_dup_byte", skip: false, rows: 12455,
        digest: (0x639c6cef4b7341d5, 0x44ee8fe6362a64bc), blocks: &[
            0xff5e66512aad18ed, 0x11360f35730d1f07, 0xf86627c51b0a615d, 0x254a60e8c5dccf03,
            0x22e20b599d672baa, 0x2b11adb6f6d5fcff, 0x7c01b8f2cc4fcfee, 0x98f7219349dd6dd0,
            0x42dd397598d08076, 0xc085d4388ae4b676, 0xe2ad54e5ab4f22d0, 0xef3bdc2230ff71ff,
            0x022e960f87528659, 0x0d7b04fce7decfb6, 0x87bd140a83bb9f77, 0x3e0048033684544e,
            0xd6e29bebb477de4a, 0xbd4d8959eed0d538, 0x934ea566891e3410, 0x40a01de1b4cfc4ec,
            0x1b7ecfd7e61a3c64, 0xb00317baf433f104, 0xa586e848dfb8d24c, 0x163c3ff5c5874236,
            0xa3c3fe94b5a9bfbd,
        ] },
    RecordedBaseline { fixture: "byte_fallback_strip_dup_byte", skip: true, rows: 12455,
        digest: (0x7216dc918abe6844, 0x1076afb6d1fb06f9), blocks: &[
            0x6291ea32e8314e27, 0x80e00cf90371bea8, 0x4ef653258e86189f, 0x09e6b7d3df7edb07,
            0xf9ef0060cde3835f, 0xeca21e612d26a568, 0x28b06c93da0c6a66, 0x26829d77733b34d6,
            0x118723ee7729c746, 0xddb679a3163fb393, 0xbca7969df3158958, 0x4e2d5e4985a297cf,
            0xe483d5aa03aa5156, 0x970d8e0211c1488c, 0xfda1c7cfd67d58f5, 0xccb0a621afeaeed5,
            0xa2b74b88908d12b4, 0x96dee4788f1888c5, 0x75c2784c3a15fe1b, 0xf0e2715961815c57,
            0x821a83b9ecd63747, 0xb218fed8ee1895b9, 0x4175d5ad28e7110d, 0x162edef87a1e5885,
            0x81a5425e936dc0f9,
        ] },
];

// END RECORDED MAIN (66a5ed7bd) TABLES.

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

/// Runs one `(seed, ids)` stream, asserting `append_token_into`'s returned
/// bool matches buffer growth on every step (and `append_token` parity when
/// `check_own_vs_into`), computing whole `decode`, and folding every observable
/// output into `tracker`.
fn observe_stream(
    tok: &Arc<dyn TokenizerTrait>,
    seed: &[u32],
    ids: &[u32],
    skip: bool,
    check_own_vs_into: bool,
    mut tracker: Option<&mut BlockDigestTracker>,
) -> (Sequence, String, u32, String) {
    let mut seq_into = if seed.is_empty() {
        Sequence::new_with_options(Arc::clone(tok), skip)
    } else {
        Sequence::with_tokens_and_options(Arc::clone(tok), seed.to_vec(), skip)
    };
    let mut seq_own = check_own_vs_into.then(|| {
        if seed.is_empty() {
            Sequence::new_with_options(Arc::clone(tok), skip)
        } else {
            Sequence::with_tokens_and_options(Arc::clone(tok), seed.to_vec(), skip)
        }
    });
    if let Some(t) = tracker.as_deref_mut() {
        t.begin_row(seed, ids);
    }
    let mut out = String::new();
    let mut prev_bytes = Vec::new();
    for &id in ids {
        let before_len = out.len();
        prev_bytes.clear();
        prev_bytes.extend_from_slice(out.as_bytes());
        let appended = seq_into
            .append_token_into(id, &mut out)
            .expect("append_token_into");
        assert!(
            out.len() >= before_len && &out.as_bytes()[..before_len] == prev_bytes.as_slice(),
            "append_token_into overwrote prior output on seed={seed:?} ids={ids:?} id={id}"
        );
        let added = &out[before_len..];
        assert_eq!(
            appended,
            !added.is_empty(),
            "append_token_into bool drift on seed={seed:?} ids={ids:?} id={id} buf={added:?}"
        );
        let mm = seq_into.prefix_mismatches();
        if let Some(ref mut own) = seq_own {
            let own_step = own.append_token(id).expect("append_token");
            assert_eq!(own_step, added, "append_token vs append_token_into drift");
            assert_eq!(own.prefix_mismatches(), mm);
        }
        if let Some(t) = tracker.as_deref_mut() {
            t.record_step(added, appended, mm);
        }
    }
    let fin = seq_into.finish().expect("finish");
    let final_mm = seq_into.prefix_mismatches();
    if let Some(ref mut own) = seq_own {
        assert_eq!(own.finish().expect("own finish"), fin);
        assert_eq!(own.prefix_mismatches(), final_mm);
    }
    out.push_str(&fin);
    let whole = if seed.is_empty() {
        tok.decode(ids, skip).expect("whole decode")
    } else {
        let mut combined = Vec::with_capacity(seed.len() + ids.len());
        combined.extend_from_slice(seed);
        combined.extend_from_slice(ids);
        tok.decode(&combined, skip).expect("whole decode")
    };
    if let Some(t) = tracker {
        t.end_row(&fin, final_mm, &whole);
    }
    (seq_into, out, final_mm, whole)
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
/// `Sequence::append_token_into`, returning `(stream_text, prefix_mismatches)`.
fn run_unseeded(tok: &Arc<dyn TokenizerTrait>, ids: &[u32], skip: bool) -> (String, u32) {
    let (_, out, mm, _) = observe_stream(tok, &[], ids, skip, true, None);
    (out, mm)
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
    /// For ByteFallback fixtures, whether the head takes `ByteFallbackStream`
    /// directly (`Some(true)`) or falls back to `Sequence`'s window (`Some(false)`).
    expect_direct_bf: Option<bool>,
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

    /// Verifies that the head selects the expected direct vs window road on a
    /// byte step (called by head tests, never during fixture construction so
    /// `diagnose_main_baseline_digests` runs unchanged on `main` `66a5ed7bd`).
    fn assert_expected_road(&self) {
        let Some(expect_direct) = self.expect_direct_bf else {
            return;
        };
        let mut probe = Sequence::new_with_options(Arc::clone(&self.tok), false);
        assert_eq!(probe.append_token(12).expect("byte probe"), "A");
        assert_eq!(
            probe.token_ids().is_empty(),
            expect_direct,
            "[{}] unexpected ByteFallback road on byte step",
            self.name
        );
        if let Some(ref twin) = self.window_twin {
            let mut twin_probe = Sequence::new_with_options(Arc::clone(twin), false);
            assert_eq!(twin_probe.append_token(12).expect("twin byte probe"), "A");
            assert!(
                !twin_probe.token_ids().is_empty(),
                "[{}] window twin must take generic window road",
                self.name
            );
        }
    }

    /// Compares full step-by-step trace against `window_twin` whenever present.
    fn assert_window_twin(&self, ids: &[u32], skip: bool) {
        if let Some(ref twin) = self.window_twin {
            let mut a = BlockDigestTracker::new();
            let mut b = BlockDigestTracker::new();
            let (_, sa, ma, wa) = observe_stream(&self.tok, &[], ids, skip, false, Some(&mut a));
            let (_, sb, mb, wb) = observe_stream(twin, &[], ids, skip, false, Some(&mut b));
            assert_eq!(
                (a.finish().1, sa, ma, wa),
                (b.finish().1, sb, mb, wb),
                "[{} skip={skip}] trace drift vs window twin: ids={ids:?}",
                self.name
            );
        }
    }

    /// Asserts unseeded stream parity against whole `decode` (plus exact Class 1
    /// EOF cut and `window_twin`), folding every caller-observable output
    /// (per-step text/bool/mismatches, finish, final mismatches, and whole
    /// decode) into `tracker`.
    fn assert_unseeded(&self, ids: &[u32], skip: bool, tracker: Option<&mut BlockDigestTracker>) {
        self.assert_window_twin(ids, skip);

        let has_tracker = tracker.is_some();
        let (_, stream, mm, whole) = observe_stream(&self.tok, &[], ids, skip, true, tracker);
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
                assert!(
                    has_tracker,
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
        expect_direct_bf: None,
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
        expect_direct_bf: Some(expect_direct),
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
        expect_direct_bf: None,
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
        expect_direct_bf: None,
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
        expect_direct_bf: None,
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

fn quirk_fixtures() -> Vec<VocabFixture> {
    vec![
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
    ]
}

fn fixture_uses_full_triples(name: &str) -> bool {
    matches!(
        name,
        "byte_level"
            | "byte_fallback_replace"
            | "byte_fallback_strip"
            | "metaspace_always"
            | "wordpiece_cleanup"
            | "tiktoken"
    )
}

/// Single shared enumeration of `(seed, ids)` rows used by BOTH the live parity
/// tests and `diagnose_main_baseline_digests` so the two can never drift.
fn baseline_rows(f: &VocabFixture, kind: BaselineKind, skip: bool) -> Vec<(Vec<u32>, Vec<u32>)> {
    match kind {
        BaselineKind::Unseeded => {
            let full_triples = fixture_uses_full_triples(f.name);
            let triple_slice = if full_triples {
                &f.triple_odd[..]
            } else {
                &f.triple_odd[..f.triple_odd.len().min(5)]
            };
            let mut rows = Vec::new();
            for &a in &f.all_ids {
                rows.push((Vec::new(), vec![a]));
                rows.push((Vec::new(), vec![f.ordinary, a, f.ordinary]));
            }
            for &a in &f.pair_odd {
                for &b in &f.pair_odd {
                    rows.push((Vec::new(), vec![a, b]));
                    rows.push((Vec::new(), vec![f.ordinary, a, b, f.ordinary]));
                    rows.push((Vec::new(), vec![a, f.ordinary, b]));
                }
            }
            for &a in triple_slice {
                for &b in triple_slice {
                    for &c in triple_slice {
                        rows.push((Vec::new(), vec![a, b, c]));
                        if full_triples {
                            rows.push((Vec::new(), vec![f.ordinary, a, b, c, f.ordinary]));
                            rows.push((Vec::new(), vec![a, f.ordinary, b, f.ordinary, c]));
                        }
                    }
                }
            }
            let walk_len = if full_triples { 400 } else { 200 };
            let mut rng = Rng::new(WALK_SEED ^ (f.name.len() as u64) ^ u64::from(skip));
            for _ in 0..walk_len {
                let len = 1 + rng.index(20);
                rows.push((
                    Vec::new(),
                    (0..len)
                        .map(|_| f.all_ids[rng.index(f.all_ids.len())])
                        .collect(),
                ));
            }
            rows
        }
        BaselineKind::Seeded => {
            let mut all_seeds: Vec<Vec<u32>> = vec![Vec::new()];
            all_seeds.extend(f.seeds_1.iter().cloned());
            all_seeds.extend(f.seeds_8.iter().cloned());
            let mut rows = Vec::with_capacity(all_seeds.len() * f.triple_odd.len());
            for seed in all_seeds {
                for &t1 in &f.triple_odd {
                    rows.push((seed.clone(), vec![t1, f.ordinary]));
                }
            }
            rows
        }
        BaselineKind::Quirk => {
            let sp_bos = f.tok.token_to_id("<s>").expect("bos");
            quirk_space_lists(sp_bos)
                .into_iter()
                .map(|ids| (Vec::new(), ids))
                .collect()
        }
    }
}

/// Runs exhaustive singles, pairs, triples, and a fixed-seed walk on one fixture,
/// verifying whole-decode / Class-1 parity and exact `main` (`66a5ed7bd`) digest.
fn exercise_unseeded_fixture(f: &VocabFixture) -> usize {
    let mut total = 0usize;
    for skip in [false, true] {
        let mut tracker = BlockDigestTracker::new();
        let rows = baseline_rows(f, BaselineKind::Unseeded, skip);
        for (_, ids) in &rows {
            f.assert_unseeded(ids, skip, Some(&mut tracker));
        }
        verify_baseline(BaselineKind::Unseeded, f, skip, &rows, tracker);
        total += rows.len();
    }
    total
}

/// Runs stateful call sequences on one `Sequence` instance: seeds of `0`, `1`,
/// and `8` ids, immediate `finish` after a seed, steps, rejected/unknown ids
/// mid-stream followed by more steps, `finish`, `clear` (`reset`), and reuse.
/// Returns `(total_seq_checks, folded_seeded_runs)`.
fn exercise_call_sequences(f: &VocabFixture) -> (usize, usize) {
    let mut seq_checks = 0usize;
    let mut folded_runs = 0usize;
    for skip in [false, true] {
        // Immediate finish on every non-empty seed must emit nothing.
        for seed in f.seeds_1.iter().chain(f.seeds_8.iter()) {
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

        let rows = baseline_rows(f, BaselineKind::Seeded, skip);
        let mut tracker = BlockDigestTracker::new();
        for (seed, tail) in &rows {
            let (mut seq, _, _, _) =
                observe_stream(&f.tok, seed, tail, skip, true, Some(&mut tracker));
            if let Some(ref twin) = f.window_twin {
                let mut a = BlockDigestTracker::new();
                let mut b = BlockDigestTracker::new();
                let (_, sa, ma, _) = observe_stream(&f.tok, seed, tail, skip, false, Some(&mut a));
                let (_, sb, mb, _) = observe_stream(twin, seed, tail, skip, false, Some(&mut b));
                assert_eq!(
                    (a.finish().1, sa, ma),
                    (b.finish().1, sb, mb),
                    "[{} skip={skip}] seeded drift vs window twin: seed={seed:?} tail={tail:?}",
                    f.name
                );
            }
            seq_checks += 1;
            folded_runs += 1;

            // Reuse the exact same `Sequence` after `finish()` + `clear()`
            // (`reset()`): output must equal a fresh unseeded stream with zero leaked state.
            seq.clear();
            let post_reset = [f.ordinary, tail[0], f.ordinary];
            let mut reset_out = String::new();
            for &id in &post_reset {
                reset_out.push_str(&seq.append_token(id).expect("post-reset step"));
            }
            reset_out.push_str(&seq.finish().expect("post-reset finish"));
            let (fresh_out, _) = run_unseeded(&f.tok, &post_reset, skip);
            assert_eq!(
                reset_out, fresh_out,
                "[{} skip={skip}] state leaked across finish+clear: seed={seed:?} tail={tail:?}",
                f.name
            );
            seq_checks += 1;
        }
        verify_baseline(BaselineKind::Seeded, f, skip, &rows, tracker);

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
    (seq_checks, folded_runs)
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
            let (stream, mm) = run_unseeded(&f.tok, &ids, skip);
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
            let (stream_5ff, mm_5ff) = run_unseeded(&f.tok, &ids_5ff, skip);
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
            let (long_stream, _) = run_unseeded(&f.tok, &long_ids, skip);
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
                let (s, _) = run_unseeded(&f.tok, run, skip);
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
            let (stream, _) = run_unseeded(&f.tok, &ids, skip);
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
        f.assert_expected_road();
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
                let (out, mm) = run_unseeded(&f.tok, ids, skip);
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
                let (out_bos, mm_bos) = run_unseeded(&f.tok, &bos_run, skip);
                assert_eq!(out_bos, expect_bos, "[{name} skip={skip}] [11, bos, 36*4]");
                assert_eq!(mm_bos, 0, "[{name} skip={skip}] [11, bos, 36*4]");
                f.assert_window_twin(&bos_run, skip);

                // Leading `<0x20>` stays in the window so `[11, 7, 15]` keeps both spaces.
                let (s_tri, mm_tri) = run_unseeded(&f.tok, &[11, 7, 15], skip);
                assert_eq!(s_tri, "  ", "[{name} skip={skip}] [11, 7, 15]");
                assert_eq!(mm_tri, 0, "[{name} skip={skip}] [11, 7, 15]");
                f.assert_window_twin(&[11, 7, 15], skip);
                let (s_mid, mm_mid) = run_unseeded(&f.tok, &[1, 11, 7, 15], skip);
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
        f.assert_expected_road();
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
                let (out, mm) = run_unseeded(&f.tok, ids, skip);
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
                    let (out, mm) = run_unseeded(&f.tok, ids, skip);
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
    assert_eq!(run_unseeded(&bl.tok, &[1, 14], false).0, "x");

    let tk = build_tiktoken();
    assert_eq!(tk.tok.decode(&[0, 10], false).expect("decode"), "x\u{FFFD}");
    assert_eq!(run_unseeded(&tk.tok, &[0, 10], false).0, "x");

    let bf_rep = build_byte_fallback("byte_fallback_replace_direct", false, false, false);
    bf_rep.assert_expected_road();
    assert_eq!(
        bf_rep.tok.decode(&[1, 15], false).expect("decode"),
        "x\u{FFFD}"
    );
    assert_eq!(run_unseeded(&bf_rep.tok, &[1, 15], false).0, "x");

    // Class 2 (baseline): contiguous ByteFallback `<0xHH>` run whose
    // valid UTF-8 prefix already emitted before an invalid byte collapses the
    // whole run in `decode`.
    assert_eq!(
        bf_rep.tok.decode(&[1, 11, 13, 1], false).expect("decode"),
        "x\u{FFFD}\u{FFFD}x"
    );
    let (s_col, mm_col) = run_unseeded(&bf_rep.tok, &[1, 11, 13, 1], false);
    assert_eq!(s_col, "x \u{FFFD}x");
    assert_eq!(mm_col, 1);

    // Class 3 (pre-existing window-road bug): `ByteFallback + Strip(' ', 1, 0)`
    // drops a valid space when `<0x20>` precedes a space-starting piece; these
    // assertions pin parity with the generic window road, not that the lost
    // space is correct output.
    let bf_strip = build_byte_fallback("byte_fallback_strip_direct", true, false, false);
    bf_strip.assert_expected_road();
    let bf_strip_twin = bf_strip.window_twin.as_ref().expect("window twin");
    assert_eq!(
        bf_strip.tok.decode(&[1, 11, 4, 1], false).expect("decode"),
        "x  x"
    );
    let unseeded_strip = run_unseeded(&bf_strip.tok, &[1, 11, 4, 1], false);
    assert_eq!(
        unseeded_strip,
        run_unseeded(bf_strip_twin, &[1, 11, 4, 1], false),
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
        run_unseeded(&bf_strip.tok, &[11, 36, 36, 36], false),
        ("\u{FFFD}".repeat(4), 0)
    );
    assert_eq!(
        bf_strip
            .tok
            .decode(&[11, 36, 36, 36, 36], false)
            .expect("decode"),
        "\u{FFFD}".repeat(5)
    );
    let lost_strip = run_unseeded(&bf_strip.tok, &[11, 36, 36, 36, 36], false);
    assert_eq!(
        lost_strip,
        run_unseeded(bf_strip_twin, &[11, 36, 36, 36, 36], false),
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

    for (name, tok) in [
        ("byte_level", bl),
        ("byte_fallback_strip", bf_strip),
        ("metaspace", ms),
        ("wordpiece", wp),
        ("tiktoken", tk),
    ] {
        for skip in [false, true] {
            let ids = [1u32, 2, 1];
            let whole = tok.decode(&ids, skip).expect("whole overflow decode");
            let (stream, mm) = run_unseeded(&tok, &ids, skip);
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
    let mut total_folded_seeded = 0usize;
    for f in &fixtures {
        f.assert_expected_road();
        total_lists += exercise_unseeded_fixture(f);
        let (seq_checks, folded) = exercise_call_sequences(f);
        total_sequences += seq_checks;
        total_folded_seeded += folded;
    }
    assert_eq!(total_lists, 57_682);
    assert_eq!(total_folded_seeded, 3_120);
    println!(
        "RESULT odd_piece_streams fixtures={} unseeded_lists={} seeded_runs={} call_sequences={} pinned_main_classes=5 status=ok",
        fixtures.len(),
        total_lists,
        total_folded_seeded,
        total_sequences
    );
}

/// Pins exact full-trace parity against `main` (`66a5ed7bd`) across all 99,640
/// exhaustive ByteFallback quirk-space streams.
#[test]
fn byte_fallback_quirk_space_matches_main_baseline() {
    let fixtures = quirk_fixtures();
    let mut total = 0usize;
    for f in &fixtures {
        f.assert_expected_road();
        for skip in [false, true] {
            let rows = baseline_rows(f, BaselineKind::Quirk, skip);
            let mut tracker = BlockDigestTracker::new();
            for (seed, ids) in &rows {
                let _ = observe_stream(&f.tok, seed, ids, skip, false, Some(&mut tracker));
            }
            verify_baseline(BaselineKind::Quirk, f, skip, &rows, tracker);
            total += rows.len();
        }
    }
    assert_eq!(total, 99_640);
}

/// Verifies `baseline_mismatch_report` reports an inconsistent aggregate digest
/// without slicing past checkpoints or panicking.
#[test]
fn baseline_mismatch_report_handles_aggregate_only_drift() {
    let f = build_byte_fallback("byte_fallback_replace_direct", false, false, false);
    let rows = baseline_rows(&f, BaselineKind::Seeded, false);
    let rec = lookup_baseline(BaselineKind::Seeded, f.name, false).expect("recorded baseline");
    assert_eq!(rows.len(), rec.rows);
    assert_eq!(rec.blocks.len(), 1);
    let doctored = RecordedBaseline {
        fixture: rec.fixture,
        skip: rec.skip,
        rows: rec.rows,
        digest: (rec.digest.0, rec.digest.1 ^ 1),
        blocks: rec.blocks,
    };
    let msg = baseline_mismatch_report(
        BaselineKind::Seeded,
        &f,
        false,
        &rows,
        (rec.rows, rec.digest, rec.blocks),
        &doctored,
    )
    .expect("aggregate mismatch must be reported");
    assert!(msg.contains("aggregate digest moved"), "msg={msg}");
    assert!(msg.contains("no block moved"), "msg={msg}");
    assert!(msg.contains("diagnose_main_baseline_digests"), "msg={msg}");
}

/// Regenerates all three `main` (`66a5ed7bd`) digest tables unchanged on the
/// baseline, or dumps one block's full rows when `ODD_PIECE_DUMP_BLOCK` is set.
#[test]
#[ignore]
fn diagnose_main_baseline_digests() {
    let dump_spec = std::env::var("ODD_PIECE_DUMP_BLOCK").ok();
    let dump_row = |idx: usize,
                    tok: &Arc<dyn TokenizerTrait>,
                    seed: &[u32],
                    ids: &[u32],
                    skip: bool| {
        let mut seq = if seed.is_empty() {
            Sequence::new_with_options(Arc::clone(tok), skip)
        } else {
            Sequence::with_tokens_and_options(Arc::clone(tok), seed.to_vec(), skip)
        };
        let mut steps = Vec::with_capacity(ids.len());
        for &id in ids {
            let mut buf = String::new();
            let appended = seq.append_token_into(id, &mut buf).expect("step");
            steps.push((buf, appended, seq.prefix_mismatches()));
        }
        let fin = seq.finish().expect("finish");
        let mm = seq.prefix_mismatches();
        let whole = if seed.is_empty() {
            tok.decode(ids, skip).expect("whole")
        } else {
            let mut c = seed.to_vec();
            c.extend_from_slice(ids);
            tok.decode(&c, skip).expect("whole")
        };
        println!(
            "ROW {idx} seed={seed:?} ids={ids:?} steps={steps:?} fin={fin:?} mm={mm} whole={whole:?}"
        );
    };

    if let Some(ref spec) = dump_spec {
        let parts: Vec<&str> = spec.split(':').collect();
        assert_eq!(parts.len(), 4, "expected <kind>:<fixture>:<skip>:<block>");
        let kind = match parts[0] {
            "unseeded" => Some(BaselineKind::Unseeded),
            "seeded" => Some(BaselineKind::Seeded),
            "quirk" => Some(BaselineKind::Quirk),
            _ => None,
        }
        .expect("unknown kind (expected unseeded|seeded|quirk)");
        let skip: bool = parts[2].parse().expect("bool skip");
        let block: usize = parts[3].parse().expect("usize block");
        let pool = if kind == BaselineKind::Quirk {
            quirk_fixtures()
        } else {
            all_fixtures()
        };
        let f = pool
            .iter()
            .find(|f| f.name == parts[1])
            .expect("fixture not found");
        let rows = baseline_rows(f, kind, skip);
        let start = block * CHECKPOINT_BLOCK;
        assert!(
            start < rows.len(),
            "block {block} out of range for {} rows",
            rows.len()
        );
        let end = ((block + 1) * CHECKPOINT_BLOCK).min(rows.len());
        for (idx, (seed, ids)) in rows[start..end].iter().enumerate() {
            dump_row(start + idx, &f.tok, seed, ids, skip);
        }
        return;
    }

    let parity_fixtures = all_fixtures();
    let q_fixtures = quirk_fixtures();
    let mut moved_notes = Vec::new();
    println!("// BEGIN RECORDED MAIN (66a5ed7bd) TABLES — regenerated by `diagnose_main_baseline_digests`.");
    println!();
    for (kind, doc_a, doc_b, fixtures) in [
        (
            BaselineKind::Unseeded,
            "/// Recorded `main` (`66a5ed7bd`) baselines across all 57,682 unseeded parity",
            "/// runs (15 fixtures x 2 skip modes; identical under `tokenizers-v1`).",
            &parity_fixtures[..],
        ),
        (
            BaselineKind::Seeded,
            "/// Recorded `main` (`66a5ed7bd`) baselines across all 3,120 seeded",
            "/// `seed + [t1, ordinary]` runs (15 fixtures x 2 skip modes; identical under `tokenizers-v1`).",
            &parity_fixtures[..],
        ),
        (
            BaselineKind::Quirk,
            "/// Recorded `main` (`66a5ed7bd`) baselines across all 99,640 exhaustive",
            "/// ByteFallback quirk-space runs (4 fixtures x 2 skip modes; identical under `tokenizers-v1`).",
            &q_fixtures[..],
        ),
    ] {
        println!("{doc_a}");
        println!("{doc_b}");
        println!("#[rustfmt::skip]");
        println!("const {}: &[RecordedBaseline] = &[", kind.table_name());
        for f in fixtures {
            for skip in [false, true] {
                let rows = baseline_rows(f, kind, skip);
                let mut tracker = BlockDigestTracker::new();
                for (seed, ids) in &rows {
                    let _ = observe_stream(&f.tok, seed, ids, skip, false, Some(&mut tracker));
                }
                let (n, (h0, h1), blocks) = tracker.finish();
                println!(
                    "    RecordedBaseline {{ fixture: {:?}, skip: {skip}, rows: {n},",
                    f.name
                );
                println!("        digest: (0x{h0:016x}, 0x{h1:016x}), blocks: &[");
                for chunk in blocks.chunks(4) {
                    print!("           ");
                    for b in chunk {
                        print!(" 0x{b:016x},");
                    }
                    println!();
                }
                println!("        ] }},");
                if let Some(rec) = lookup_baseline(kind, f.name, skip) {
                    if rec.rows != n || rec.digest != (h0, h1) || rec.blocks != blocks.as_slice() {
                        let bad = blocks
                            .iter()
                            .zip(rec.blocks.iter())
                            .position(|(a, b)| a != b)
                            .unwrap_or_else(|| blocks.len().min(rec.blocks.len()));
                        moved_notes.push(format!(
                            "MOVED [{} {} skip={skip}] first differing block {bad} (rows {}..{})",
                            kind.label(),
                            f.name,
                            bad * CHECKPOINT_BLOCK,
                            ((bad + 1) * CHECKPOINT_BLOCK).min(n)
                        ));
                    }
                }
            }
        }
        println!("];");
        println!();
    }
    println!("// END RECORDED MAIN (66a5ed7bd) TABLES.");
    for note in moved_notes {
        println!("{note}");
    }
}
