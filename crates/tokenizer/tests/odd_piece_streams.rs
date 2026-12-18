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

    /// Whether `ids` contains a contiguous `ByteFallback` `<0xHH>` run with a
    /// valid UTF-8 prefix followed by an invalid or incomplete byte (Class 2).
    fn bf_has_collapsed_byte_run(&self, ids: &[u32], skip: bool) -> bool {
        let mut run: Vec<u8> = Vec::new();
        let check_run = |r: &[u8]| -> bool {
            if r.len() < 2 || std::str::from_utf8(r).is_ok() {
                return false;
            }
            (1..r.len()).any(|split| std::str::from_utf8(&r[..split]).is_ok())
        };
        for &id in ids {
            match self.bf_bytes.get(id as usize).copied().flatten() {
                Some((_, true)) if skip => {}
                Some((byte, _)) => run.push(byte),
                None => {
                    if skip
                        && self.tok.decode(&[id], true).is_ok_and(|s| s.is_empty())
                        && self.tok.decode(&[id], false).is_ok_and(|s| !s.is_empty())
                    {
                        continue;
                    }
                    if check_run(&run) {
                        return true;
                    }
                    run.clear();
                }
            }
        }
        check_run(&run)
    }

    /// Whether `ids` triggers Class 3 on `ByteFallback + Strip`: a `<0x20>` byte
    /// token followed (after optional skipped specials)
    /// by a piece starting with space, where `Strip` eats one extra space.
    fn bf_strip_has_0x20_before_space(&self, ids: &[u32], skip: bool) -> bool {
        if self.kind != Kind::ByteFallbackStrip {
            return false;
        }
        let mut saw_0x20 = false;
        for &id in ids {
            if let Some((0x20, false)) = self.bf_bytes.get(id as usize).copied().flatten() {
                if saw_0x20 {
                    return true;
                }
                saw_0x20 = true;
                continue;
            }
            if saw_0x20 {
                let piece = self.tok.id_to_token(id).unwrap_or_default();
                let is_skipped = skip
                    && self.tok.decode(&[id], true).is_ok_and(|s| s.is_empty())
                    && self.tok.decode(&[id], false).is_ok_and(|s| !s.is_empty());
                if piece.is_empty() || is_skipped {
                    continue;
                }
                if piece.starts_with(' ') || piece.starts_with('\u{2581}') {
                    return true;
                }
                saw_0x20 = false;
            }
        }
        false
    }

    /// Maximum contiguous `<0xHH>` byte-token run length in `ids` (ignoring
    /// skipped specials).
    fn bf_max_byte_run_len(&self, ids: &[u32], skip: bool) -> usize {
        let mut best = 0usize;
        let mut cur = 0usize;
        for &id in ids {
            match self.bf_bytes.get(id as usize).copied().flatten() {
                Some((_, true)) if skip => {}
                Some(_) => {
                    cur += 1;
                    best = best.max(cur);
                }
                None => {
                    if skip
                        && self.tok.decode(&[id], true).is_ok_and(|s| s.is_empty())
                        && self.tok.decode(&[id], false).is_ok_and(|s| !s.is_empty())
                    {
                        continue;
                    }
                    cur = 0;
                }
            }
        }
        best
    }

    /// Computes the exact expected streamed output and `prefix_mismatches()`
    /// for a `ByteFallback` sequence whose contiguous byte run collapses after
    /// emitting a valid UTF-8 prefix (Class 2).
    fn expected_bf_collapsed_stream(&self, ids: &[u32], skip: bool) -> (String, u32) {
        let strip = self.kind == Kind::ByteFallbackStrip;
        let is_skipped = |id: u32| -> bool {
            skip && self.tok.decode(&[id], true).is_ok_and(|s| s.is_empty())
                && self.tok.decode(&[id], false).is_ok_and(|s| !s.is_empty())
        };
        let active: Vec<u32> = ids
            .iter()
            .copied()
            .filter(|&id| {
                if let Some((_, true)) = self.bf_bytes.get(id as usize).copied().flatten() {
                    !skip
                } else {
                    !is_skipped(id) && self.tok.id_to_token(id).is_some()
                }
            })
            .collect();

        let mut out = String::new();
        let mut expected_mm = 0u32;
        let mut at_start = true;
        let mut strip_next_space = false;
        let mut prev_held_fffd = false;
        let mut i = 0;
        while i < active.len() {
            if self
                .bf_bytes
                .get(active[i] as usize)
                .copied()
                .flatten()
                .is_some()
            {
                let mut run = Vec::new();
                let mut run_ids = Vec::new();
                while i < active.len() {
                    if let Some((b, _)) = self.bf_bytes.get(active[i] as usize).copied().flatten() {
                        run.push(b);
                        run_ids.push(active[i]);
                        i += 1;
                    } else {
                        break;
                    }
                }
                let at_end = i == active.len();
                let mut pos = 0;
                let mut emitted_in_run = false;
                let mut held_stripped_space = false;
                let mut last_emitted_strip_space = false;
                while pos < run.len() {
                    let b0 = run[pos];
                    let need = if b0 < 0x80 {
                        1
                    } else if (0xC2..=0xDF).contains(&b0) {
                        2
                    } else if (0xE0..=0xEF).contains(&b0) {
                        3
                    } else if (0xF0..=0xF4).contains(&b0) {
                        4
                    } else {
                        0
                    };
                    if need > 0 && pos + need <= run.len() {
                        if let Ok(s) = std::str::from_utf8(&run[pos..pos + need]) {
                            let ch = s.chars().next().expect("valid scalar");
                            if ch != '\u{FFFD}' {
                                if strip && (at_start || strip_next_space) && ch == ' ' {
                                    held_stripped_space = true;
                                    strip_next_space = false;
                                    at_start = false;
                                    last_emitted_strip_space = true;
                                } else {
                                    out.push(ch);
                                    at_start = false;
                                    emitted_in_run = true;
                                    held_stripped_space = false;
                                    last_emitted_strip_space =
                                        strip && ch == ' ' && !prev_held_fffd;
                                    strip_next_space = strip && ch == ' ' && !prev_held_fffd;
                                }
                                prev_held_fffd = false;
                                pos += need;
                                continue;
                            }
                        }
                    }
                    // Remaining tail of this byte run fails UTF-8 or is incomplete.
                    let mut tail = &run[pos..];
                    if at_end {
                        let tail_ids = &run_ids[pos..];
                        let cut = trailing_incomplete_utf8_start(tail);
                        let cut_all_in_table =
                            tail_ids[cut..].iter().all(|&id| self.bf_id_registered(id));
                        if cut_all_in_table {
                            tail = &tail[..cut];
                        }
                    }
                    if !tail.is_empty() {
                        if emitted_in_run && !last_emitted_strip_space {
                            expected_mm += 1;
                        }
                        if held_stripped_space {
                            out.push('\u{FFFD}');
                        }
                        for _ in tail {
                            out.push('\u{FFFD}');
                        }
                        at_start = false;
                        strip_next_space = false;
                        prev_held_fffd = true;
                    }
                    break;
                }
            } else {
                let piece = self.tok.id_to_token(active[i]).unwrap_or_default();
                let replaced = piece.replace('\u{2581}', " ");
                let slice = if strip && (at_start || strip_next_space) {
                    replaced.strip_prefix(' ').unwrap_or(replaced.as_str())
                } else {
                    replaced.as_str()
                };
                if !replaced.is_empty() {
                    at_start = false;
                    strip_next_space = false;
                    prev_held_fffd = replaced.ends_with('\u{FFFD}');
                }
                out.push_str(slice);
                i += 1;
            }
        }
        (out, expected_mm)
    }

    /// Asserts unseeded stream parity against whole `decode` for `ids`,
    /// accounting strictly for the documented baseline unseeded classes and
    /// comparing step by step against `window_twin` whenever present.
    fn assert_unseeded(&self, ids: &[u32], skip: bool) {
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

        let whole = self.tok.decode(ids, skip).expect("whole decode");
        let (stream, mm) = run_unseeded(&self.tok, ids, skip, self.rejects_unknown);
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
                // Class 1: trailing incomplete UTF-8 prefix dropped at finish().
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
                // Class 2: valid byte-token prefix already emitted before an
                // invalid/incomplete byte collapses the contiguous run in whole decode.
                if self.bf_has_collapsed_byte_run(ids, skip) {
                    let (expected, expected_mm) = self.expected_bf_collapsed_stream(ids, skip);
                    if self.bf_max_byte_run_len(ids, skip) < 4 {
                        assert_eq!(
                            stream, expected,
                            "[{} skip={skip}] collapsed byte-run output mismatch: ids={ids:?} whole={whole:?} mm={mm}",
                            self.name
                        );
                        assert_eq!(
                            mm, expected_mm,
                            "[{} skip={skip}] collapsed byte-run mismatch count drift: ids={ids:?} stream={stream:?}",
                            self.name
                        );
                    } else {
                        // Long (>= 4-byte) runs trigger `lost_pending_run`; direct
                        // fixtures already matched `window_twin` step-by-step above,
                        // non-replacement text must match verbatim, and replacement
                        // count stays in `[expect - 1, expect + 3]` (at most 1
                        // stripped `<0x20>` or 3-byte lost-run EOF release).
                        let stream_non_fffd: String =
                            stream.chars().filter(|&c| c != '\u{FFFD}').collect();
                        let expect_non_fffd: String =
                            expected.chars().filter(|&c| c != '\u{FFFD}').collect();
                        assert_eq!(
                            stream_non_fffd, expect_non_fffd,
                            "[{} skip={skip}] long collapsed run lost non-replacement text: ids={ids:?} stream={stream:?} expected={expected:?}",
                            self.name
                        );
                        let stream_fffd = stream.chars().filter(|&c| c == '\u{FFFD}').count();
                        let expect_fffd = expected.chars().filter(|&c| c == '\u{FFFD}').count();
                        assert!(
                            stream_fffd > 0
                                && stream_fffd + 1 >= expect_fffd
                                && stream_fffd <= expect_fffd + 3,
                            "[{} skip={skip}] long collapsed run U+FFFD drift: ids={ids:?} stream_fffd={stream_fffd} expect_fffd={expect_fffd}",
                            self.name
                        );
                    }
                    return;
                }
                // Class 3 (pre-existing window-road bug): ByteFallback+Strip
                // deletes exactly one space at each affected mid-stream `<0x20>`
                // boundary; never allow dropping additional spaces.
                if self.bf_strip_has_0x20_before_space(ids, skip) {
                    let (expected, expected_mm) = self.expected_bf_collapsed_stream(ids, skip);
                    assert_eq!(
                        stream, expected,
                        "[{} skip={skip}] Strip Class 3 output mismatch: ids={ids:?} whole={whole:?} mm={mm}",
                        self.name
                    );
                    assert_eq!(
                        mm, expected_mm,
                        "[{} skip={skip}] Strip Class 3 mismatch count drift: ids={ids:?} stream={stream:?}",
                        self.name
                    );
                    return;
                }
                assert_eq!(
                    stream, whole,
                    "[{} skip={skip}] unexpected ByteFallback mismatch: ids={ids:?} mm={mm}",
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

/// Runs exhaustive singles, pairs, triples (with and without an ordinary piece
/// between and around them), and a fixed-seed pseudo-random walk on one
/// fixture, returning total id lists checked.
fn exercise_unseeded_fixture(f: &VocabFixture, full_triples: bool) -> usize {
    let mut lists = 0usize;
    let triple_slice = if full_triples {
        &f.triple_odd[..]
    } else {
        &f.triple_odd[..f.triple_odd.len().min(5)]
    };
    for skip in [false, true] {
        // Singles and framed singles.
        for &a in &f.all_ids {
            f.assert_unseeded(&[a], skip);
            f.assert_unseeded(&[f.ordinary, a, f.ordinary], skip);
            lists += 2;
        }
        // Exhaustive pairs over `pair_odd` in three framings.
        for &a in &f.pair_odd {
            for &b in &f.pair_odd {
                f.assert_unseeded(&[a, b], skip);
                f.assert_unseeded(&[f.ordinary, a, b, f.ordinary], skip);
                f.assert_unseeded(&[a, f.ordinary, b], skip);
                lists += 3;
            }
        }
        // Exhaustive triples: bare `[a, b, c]` plus framed `[ord, a, b, c, ord]`
        // and `[a, ord, b, ord, c]`.
        for &a in triple_slice {
            for &b in triple_slice {
                for &c in triple_slice {
                    f.assert_unseeded(&[a, b, c], skip);
                    if full_triples {
                        f.assert_unseeded(&[f.ordinary, a, b, c, f.ordinary], skip);
                        f.assert_unseeded(&[a, f.ordinary, b, f.ordinary, c], skip);
                        lists += 3;
                    } else {
                        lists += 1;
                    }
                }
            }
        }
        // Deterministic PRNG walk across the full vocabulary (lengths 1..=20).
        let walk_len = if full_triples { 400 } else { 200 };
        let mut rng = Rng::new(WALK_SEED ^ (f.name.len() as u64) ^ u64::from(skip));
        for _ in 0..walk_len {
            let len = 1 + rng.index(20);
            let ids: Vec<u32> = (0..len)
                .map(|_| f.all_ids[rng.index(f.all_ids.len())])
                .collect();
            f.assert_unseeded(&ids, skip);
            lists += 1;
        }
    }
    lists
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

            let seed_whole = f.tok.decode(seed, skip).expect("seed decode");
            for &t1 in &f.triple_odd {
                let tail = [t1, f.ordinary];
                let mut combined = seed.clone();
                combined.extend_from_slice(&tail);
                let comb_whole = f.tok.decode(&combined, skip).expect("comb decode");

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

                if let Some(expected_suffix) = comb_whole.strip_prefix(seed_whole.as_str()) {
                    if out != expected_suffix {
                        // main (baseline) Class 4: seed ending in U+FFFD or
                        // incomplete UTF-8 withholds the trailing replacement
                        // and releases it when the tail settles.
                        let seed_held_fffd = seed_whole.ends_with('\u{FFFD}')
                            && out.ends_with(expected_suffix)
                            && comb_whole.ends_with(out.as_str());
                        // main (baseline) Class 3 (seeded): ByteFallback+Strip
                        // seeded with `<0x20>` strips one space from a space-led tail.
                        let bf_strip_0x20_seed = f.kind == Kind::ByteFallbackStrip
                            && seed.as_slice() == [11]
                            && expected_suffix.strip_prefix(' ') == Some(out.as_str());
                        // main (baseline) Class 2 (seeded): unseeded/seeded
                        // ByteFallback collapse when tail has valid+invalid bytes.
                        let bf_collapse =
                            matches!(f.kind, Kind::ByteFallbackReplace | Kind::ByteFallbackStrip)
                                && f.bf_has_collapsed_byte_run(&combined, skip)
                                && if seed.as_slice() == [11] {
                                    out == run_unseeded(&f.tok, &tail, skip, f.rejects_unknown).0
                                } else {
                                    f.expected_bf_collapsed_stream(&combined, skip)
                                        .0
                                        .strip_prefix(seed_whole.as_str())
                                        == Some(out.as_str())
                                };
                        assert!(
                            seed_held_fffd || bf_strip_0x20_seed || bf_collapse,
                            "[{} skip={skip}] unexpected seeded mismatch: seed={seed:?} tail={tail:?} out={out:?} expected={expected_suffix:?}",
                            f.name
                        );
                    }
                } else {
                    // `comb_whole` did not start with `seed_whole`: either the
                    // seed ended inside an incomplete UTF-8 character (Class 4)
                    // or a completed ByteFallback byte seed was isolated from
                    // subsequent invalid bytes (Class 5).
                    let incomplete_seed = seed_whole.ends_with('\u{FFFD}')
                        && !out.is_empty()
                        && match f.kind {
                            Kind::ByteLevel | Kind::Tiktoken => f
                                .expected_byte_stream_whole(&combined, skip)
                                .ends_with(out.as_str()),
                            Kind::ByteFallbackReplace | Kind::ByteFallbackStrip => {
                                comb_whole.ends_with(out.as_str())
                                    || f.expected_bf_collapsed_stream(&combined, skip)
                                        .0
                                        .ends_with(out.as_str())
                            }
                            _ => comb_whole.ends_with(out.as_str()),
                        };
                    let bf_seed_isolated =
                        matches!(f.kind, Kind::ByteFallbackReplace | Kind::ByteFallbackStrip)
                            && seed.as_slice() == [11]
                            && out == run_unseeded(&f.tok, &tail, skip, f.rejects_unknown).0;
                    assert!(
                        incomplete_seed || bf_seed_isolated,
                        "[{} skip={skip}] unexpected non-prefix combined decode: seed={seed:?} tail={tail:?} seed_w={seed_whole:?} comb_w={comb_whole:?} out={out:?}",
                        f.name
                    );
                }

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

            // Exact collapsed-run check: `[1, 11, 36, 1]` keeps trailing `"x"`.
            let (out, mm) = run_unseeded(&f.tok, &[1, 11, 36, 1], skip, false);
            assert_eq!(out, "x \u{FFFD}x", "[{name} skip={skip}]");
            assert_eq!(mm, u32::from(!strip), "[{name} skip={skip}]");
            f.assert_unseeded(&[1, 11, 36, 1], skip);

            // Pin `[11, 7, 15]` on direct Strip (`<0x20>`, `"▁▁"`, registered `<0xE6>`):
            // leading `<0x20>` stays in the window so both spaces remain (`"  "`).
            if strip {
                let (s_tri, mm_tri) = run_unseeded(&f.tok, &[11, 7, 15], skip, false);
                assert_eq!(s_tri, "  ", "[{name} skip={skip}] [11, 7, 15]");
                assert_eq!(mm_tri, 0, "[{name} skip={skip}] [11, 7, 15]");
                f.assert_unseeded(&[11, 7, 15], skip);
                let (s_mid, mm_mid) = run_unseeded(&f.tok, &[1, 11, 7, 15], skip, false);
                assert_eq!(s_mid, "x  ", "[{name} skip={skip}] [1, 11, 7, 15]");
                assert_eq!(mm_mid, 0, "[{name} skip={skip}] [1, 11, 7, 15]");
                f.assert_unseeded(&[1, 11, 7, 15], skip);
            }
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
                f.assert_unseeded(ids, skip);
            }
            if strip {
                // Leading `<0x20>` + `"▁▁"` + unregistered `<0xE6>` keeps both spaces
                // (`"  \u{FFFD}"`), while mid-stream `[1, 11, 7, 15]` deletes one space.
                for (ids, expect) in [
                    (&[11u32, 7, 15][..], "  \u{FFFD}"),
                    (&[1u32, 11, 7, 15][..], "x  \u{FFFD}"),
                ] {
                    let (out, mm) = run_unseeded(&f.tok, ids, skip, false);
                    assert_eq!(out, expect, "[{name} skip={skip}] ids={ids:?}");
                    assert_eq!(mm, 0, "[{name} skip={skip}] ids={ids:?}");
                    f.assert_unseeded(ids, skip);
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
