//! The piece table of a sentencepiece-style vocabulary with byte fallback, which renders a stream's
//! window by table walk instead of the `tokenizers` decode.

use std::sync::Arc;

use anyhow::Result;
use tokenizers::Tokenizer as HfTokenizer;

use crate::{
    byte_level::max_token_id,
    traits::{TokenIdType, Tokenizer as TokenizerTrait},
    word_cache::{decode_entries, Listing},
};

/// Text and byte flags sit below `SPECIAL_PLAIN` and `ABSENT` is largest, so `skips` is one
/// compare; only the three `SPECIAL_*` flags lie in `SPECIAL_PLAIN..ABSENT`.
const TEXT_OVERFLOW: u8 = 0;
const TEXT_ODD: u8 = 1;
const BYTE: u8 = 2;
const TEXT_PLAIN: u8 = 3;
const SPECIAL_PLAIN: u8 = 4;
const SPECIAL_ODD: u8 = 5;
const SPECIAL_OVERFLOW: u8 = 6;
/// Id absent from the vocabulary; must remain the largest flag value.
const ABSENT: u8 = 7;

const _: () = assert!(
    TEXT_OVERFLOW < SPECIAL_PLAIN
        && TEXT_ODD < SPECIAL_PLAIN
        && BYTE < SPECIAL_PLAIN
        && TEXT_PLAIN < SPECIAL_PLAIN
        && SPECIAL_ODD == SPECIAL_PLAIN + 1
        && SPECIAL_OVERFLOW == SPECIAL_PLAIN + 2
        && ABSENT == SPECIAL_PLAIN + 3
        && ABSENT == 7
        && size_of::<Entry>() == 8
);

const MAX_ENTRY_LEN: usize = 0xFF_FFFF;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Entry {
    flag_len: u32,
    start: u32,
}

/// Valid UTF-8 byte-run lead length (`1..=4`), or `0` for non-leads, invalid
/// bytes, and `<0x20>` when the chain strips one leading space.
#[inline(always)]
const fn byte_lead_need(value: u8, strips_leading_space: bool) -> u8 {
    if value < 0x80 {
        if strips_leading_space && value == b' ' {
            0
        } else {
            1
        }
    } else if value < 0xC2 {
        0
    } else if value <= 0xDF {
        2
    } else if value <= 0xEF {
        3
    } else if value <= 0xF4 {
        4
    } else {
        0
    }
}

impl Entry {
    const ABSENT: Self = Self {
        flag_len: ABSENT as u32,
        start: 0,
    };

    #[inline(always)]
    const fn byte(value: u8, strips_leading_space: bool) -> Self {
        let need = byte_lead_need(value, strips_leading_space) as u32;
        Self {
            flag_len: (BYTE as u32) | ((value as u32) << 8) | (need << 16),
            start: 0,
        }
    }

    fn try_text(flag: u8, start: usize, end: usize) -> Option<Self> {
        let len = end.checked_sub(start)?;
        if end > u32::MAX as usize || len > MAX_ENTRY_LEN {
            return None;
        }
        Some(Self {
            flag_len: (flag as u32) | ((len as u32) << 8),
            start: start as u32,
        })
    }

    fn overflow(special: bool, side_index: usize) -> Option<Self> {
        let idx = u32::try_from(side_index).ok()?;
        let flag = if special {
            SPECIAL_OVERFLOW
        } else {
            TEXT_OVERFLOW
        };
        Some(Self {
            flag_len: flag as u32,
            start: idx,
        })
    }

    #[inline(always)]
    const fn flag(self) -> u8 {
        self.flag_len as u8
    }

    #[inline(always)]
    const fn byte_value(self) -> u8 {
        (self.flag_len >> 8) as u8
    }

    #[inline(always)]
    const fn byte_lead_need(self) -> u8 {
        (self.flag_len >> 16) as u8
    }

    #[inline(always)]
    const fn skips(self, skip_special_tokens: bool) -> bool {
        let floor = if skip_special_tokens {
            SPECIAL_PLAIN
        } else {
            ABSENT
        };
        self.flag() >= floor
    }

    #[inline(always)]
    const fn start(self) -> usize {
        self.start as usize
    }

    #[inline(always)]
    const fn len(self) -> usize {
        (self.flag_len >> 8) as usize
    }

    #[inline(always)]
    fn span(self) -> std::ops::Range<usize> {
        debug_assert!(matches!(
            self.flag(),
            TEXT_ODD | TEXT_PLAIN | SPECIAL_PLAIN | SPECIAL_ODD
        ));
        let start = self.start();
        start..start + self.len()
    }

    #[inline(always)]
    const fn is_special(self) -> bool {
        self.flag().wrapping_sub(SPECIAL_PLAIN) < 3
    }

    #[inline(always)]
    const fn is_overflow(self) -> bool {
        self.flag() == TEXT_OVERFLOW || self.flag() == SPECIAL_OVERFLOW
    }
}

pub(crate) struct PieceTable {
    entries: Vec<Entry>,
    text: String,
    /// Invariant: `overflow.is_empty()` iff no entry carries `TEXT_OVERFLOW` or `SPECIAL_OVERFLOW`.
    overflow: Box<[(usize, usize)]>,
    strips_leading_space: bool,
    has_special_byte: bool,
    /// Whether any non-special piece renders to the empty string `""`, where
    /// an empty vs non-empty window prefix changes whether
    /// `step_decode_lenient_into` advances past the empty piece.
    has_empty_piece: bool,
    /// Whether `byte_fallback_values` disagrees with `entries` in either
    /// direction; initialized `true` until [`Self::with_bytes`] clears it.
    has_byte_alias: bool,
    /// Anchor id (`id - byte`) for `O(1)` byte-to-id lookup on contiguous byte tables.
    first_byte_id: TokenIdType,
}

const _: () = assert!(size_of::<PieceTable>() == 72);

const WORD_MARKER: char = '\u{2581}';

impl PieceTable {
    pub(crate) fn build(tokenizer: &HfTokenizer) -> Option<Arc<Self>> {
        Self::build_with_max_id(tokenizer, None, None)
    }

    pub(crate) fn build_with_max_id(
        tokenizer: &HfTokenizer,
        model_max_id: Option<u32>,
        listing: Option<&Listing>,
    ) -> Option<Arc<Self>> {
        Self::build_inner(
            tokenizer,
            model_max_id,
            listing,
            u32::MAX as usize,
            MAX_ENTRY_LEN,
        )
    }

    #[cfg(test)]
    pub(crate) fn build_with_limits(
        tokenizer: &HfTokenizer,
        max_end: usize,
        max_len: usize,
    ) -> Option<Arc<Self>> {
        Self::build_inner(tokenizer, None, None, max_end, max_len)
    }

    fn build_inner(
        tokenizer: &HfTokenizer,
        model_max_id: Option<u32>,
        listing: Option<&Listing>,
        max_end: usize,
        max_len: usize,
    ) -> Option<Arc<Self>> {
        let chain = serde_json::to_value(tokenizer.get_decoder()?).ok()?;
        let decoders = chain.get("decoders")?.as_array()?;
        let replace = serde_json::json!(
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "}
        );
        let byte_fallback = serde_json::json!({"type": "ByteFallback"});
        let fuse = serde_json::json!({"type": "Fuse"});
        let strip = serde_json::json!({"type": "Strip", "content": " ", "start": 1, "stop": 0});
        let rest = match decoders.as_slice() {
            [a, rest @ ..] if *a == replace => rest,
            rest => rest,
        };
        let replaces_marker = rest.len() != decoders.len();
        let strips_leading_space = match rest {
            [b, c] if *b == byte_fallback && *c == fuse => false,
            [b, c, d] if *b == byte_fallback && *c == fuse && *d == strip => true,
            _ => return None,
        };
        let max_id = max_token_id(tokenizer, model_max_id)?;
        let ids = usize::try_from(max_id).ok()? + 1;
        let mut entries = Vec::with_capacity(ids);
        let mut text = String::with_capacity(ids * 4);
        let mut overflow = Vec::new();
        let mut has_special_byte = false;
        let mut has_empty_piece = false;
        let mut byte_base: Option<TokenIdType> = None;
        let mut contiguous = true;
        for (id, entry) in decode_entries(tokenizer, listing, max_id).enumerate() {
            let packed = match entry {
                None => Entry::ABSENT,
                // A special byte token keeps its text so skipped vs kept
                // follows `skip_special_tokens`.
                Some((token, special)) => match byte_token(&token).filter(|_| !special) {
                    Some(byte) => {
                        match (id as TokenIdType).checked_sub(u32::from(byte)) {
                            Some(base) if byte_base.is_none_or(|b| b == base) => {
                                byte_base = Some(base);
                            }
                            _ => contiguous = false,
                        }
                        Entry::byte(byte, strips_leading_space)
                    }
                    None => {
                        let start = text.len();
                        if !replaces_marker {
                            text.push_str(&token);
                        } else if let Some(rest) = token.strip_prefix(WORD_MARKER) {
                            text.push(' ');
                            if rest.as_bytes().contains(&0xE2) {
                                for ch in rest.chars() {
                                    text.push(if ch == WORD_MARKER { ' ' } else { ch });
                                }
                            } else {
                                text.push_str(rest);
                            }
                        } else if token.as_bytes().contains(&0xE2) {
                            for ch in token.chars() {
                                text.push(if ch == WORD_MARKER { ' ' } else { ch });
                            }
                        } else {
                            text.push_str(&token);
                        }
                        let end = text.len();
                        let len = end - start;
                        let bytes = &text.as_bytes()[start..end];
                        let is_special_byte =
                            special && len == 6 && byte_token(&text[start..end]).is_some();
                        has_special_byte |= is_special_byte;
                        has_empty_piece |= !special && len == 0;
                        if end <= max_end && len <= max_len {
                            let plain = !is_special_byte
                                && len > 0
                                && !bytes.ends_with(&[0xEF, 0xBF, 0xBD]);
                            let flag = match (special, plain) {
                                (false, true) => TEXT_PLAIN,
                                (false, false) => TEXT_ODD,
                                (true, true) => SPECIAL_PLAIN,
                                (true, false) => SPECIAL_ODD,
                            };
                            Entry::try_text(flag, start, end)?
                        } else {
                            let side_index = overflow.len();
                            overflow.push((start, end));
                            Entry::overflow(special, side_index)?
                        }
                    }
                },
            };
            entries.push(packed);
        }
        text.shrink_to_fit();
        let first_byte_id = if contiguous {
            byte_base.unwrap_or(TokenIdType::MAX)
        } else {
            for e in &mut entries {
                if e.flag() == BYTE {
                    e.flag_len &= 0xFFFF;
                }
            }
            TokenIdType::MAX
        };
        debug_assert_eq!(
            overflow.is_empty(),
            !entries.iter().any(|entry| entry.is_overflow()),
            "overflow table emptiness must match presence of *_OVERFLOW entries"
        );
        Some(Arc::new(Self {
            entries,
            text,
            overflow: overflow.into_boxed_slice(),
            strips_leading_space,
            has_special_byte,
            has_empty_piece,
            has_byte_alias: true,
            first_byte_id,
        }))
    }

    /// Clears `has_byte_alias` only when `entries` and `byte_fallback_values`
    /// agree in both directions on every non-special byte id.
    pub(crate) fn with_bytes(mut self: Arc<Self>, vs: &[Option<u8>]) -> Arc<Self> {
        if let Some(t) = Arc::get_mut(&mut self) {
            let vs_disagrees = vs.iter().enumerate().any(|(i, &b)| {
                let Some(b) = b else { return false };
                !matches!(
                    t.entries.get(i),
                    Some(&e) if (e.flag() == BYTE && e.byte_value() == b) || e.is_special()
                )
            });
            let entries_disagree = t.entries.iter().enumerate().any(|(i, &e)| {
                e.flag() == BYTE && vs.get(i).copied().flatten() != Some(e.byte_value())
            });
            t.has_byte_alias = vs_disagrees || entries_disagree;
        }
        self
    }

    /// O(1) `<0xHH>` id lookup for `STREAM_RUN` spills; `build_inner` clears lead bits
    /// on non-contiguous tables so only contiguous tables can enter `STREAM_RUN`.
    #[inline(always)]
    fn byte_id(&self, byte: u8) -> TokenIdType {
        let id = self.first_byte_id.wrapping_add(u32::from(byte));
        debug_assert!(
            self.entries
                .get(id as usize)
                .is_some_and(|e| e.flag() == BYTE && e.byte_value() == byte),
            "STREAM_RUN byte {byte:#04x} missing at contiguous id {id}"
        );
        id
    }

    #[inline(always)]
    fn entry(&self, id: TokenIdType) -> Entry {
        self.entries
            .get(id as usize)
            .copied()
            .unwrap_or(Entry::ABSENT)
    }

    #[cold]
    #[inline(never)]
    fn overflow_text(&self, index: usize) -> &str {
        let Some(&(start, end)) = self.overflow.get(index) else {
            return "";
        };
        self.text.get(start..end).unwrap_or_default()
    }

    /// Reads an inline text [`Entry`] (`TEXT_ODD`, `TEXT_PLAIN`,
    /// `SPECIAL_PLAIN`, `SPECIAL_ODD`) directly without checking overflow.
    #[inline(always)]
    fn packed_text_of(&self, entry: Entry) -> &str {
        &self.text[entry.span()]
    }

    #[inline(always)]
    fn text_of(&self, entry: Entry) -> &str {
        if entry.is_overflow() {
            return self.overflow_text(entry.start());
        }
        self.packed_text_of(entry)
    }

    pub(crate) fn render(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> String {
        let mut out = String::with_capacity(ids.len() * 4);
        self.render_into(ids, skip_special_tokens, &mut out, &mut Vec::new());
        out
    }

    /// `run` is left empty and holds the bytes of a byte run until it closes.
    pub(crate) fn render_into(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
        out: &mut String,
        run: &mut Vec<u8>,
    ) {
        let start = out.len();
        if !self.overflow.is_empty() {
            self.render_into_overflow(ids, skip_special_tokens, out, run);
        } else if skip_special_tokens {
            self.render_into_inner::<true, false>(ids, out, run);
        } else {
            self.render_into_inner::<false, false>(ids, out, run);
        }
        close_run(out, run);
        if self.strips_leading_space && out[start..].starts_with(' ') {
            out.remove(start);
        }
    }

    #[cold]
    #[inline(never)]
    fn render_into_overflow(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
        out: &mut String,
        run: &mut Vec<u8>,
    ) {
        if skip_special_tokens {
            self.render_into_inner::<true, true>(ids, out, run);
        } else {
            self.render_into_inner::<false, true>(ids, out, run);
        }
    }

    #[inline(always)]
    fn render_into_inner<const SKIP: bool, const OVERFLOW: bool>(
        &self,
        ids: &[TokenIdType],
        out: &mut String,
        run: &mut Vec<u8>,
    ) {
        let entries = self.entries.as_slice();
        for &id in ids {
            let entry = entries.get(id as usize).copied().unwrap_or(Entry::ABSENT);
            let flag = entry.flag();
            if flag == BYTE {
                run.push(entry.byte_value());
            } else if (SKIP && flag >= SPECIAL_PLAIN) || (!SKIP && flag == ABSENT) {
                continue;
            } else if !SKIP && flag >= SPECIAL_PLAIN {
                self.push_kept_special(entry, out, run);
            } else {
                if !run.is_empty() {
                    close_run(out, run);
                }
                let text = if OVERFLOW {
                    self.text_of(entry)
                } else {
                    self.packed_text_of(entry)
                };
                out.push_str(text);
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn push_kept_special(&self, entry: Entry, out: &mut String, run: &mut Vec<u8>) {
        let text = self.text_of(entry);
        if let Some(byte) = byte_token(text) {
            run.push(byte);
        } else {
            if !run.is_empty() {
                close_run(out, run);
            }
            out.push_str(text);
        }
    }

    pub(crate) fn at_window_start<'t>(&self, text: &'t str) -> &'t str {
        if self.strips_leading_space {
            text.strip_prefix(' ').unwrap_or(text)
        } else {
            text
        }
    }

    pub(crate) fn plain_text(&self, id: TokenIdType, skip_special_tokens: bool) -> Option<&str> {
        let entry = self.entry(id);
        let flag = entry.flag();
        if flag == TEXT_PLAIN || (flag == SPECIAL_PLAIN && !skip_special_tokens) {
            return Some(self.packed_text_of(entry));
        }
        if flag == BYTE || flag == ABSENT || (skip_special_tokens && flag >= SPECIAL_PLAIN) {
            return None;
        }
        self.plain_text_slow(entry)
    }

    #[cold]
    #[inline(never)]
    fn plain_text_slow(&self, entry: Entry) -> Option<&str> {
        let text = self.text_of(entry);
        if entry.is_special() && self.has_special_byte && byte_token(text).is_some() {
            return None;
        }
        (!text.is_empty() && !text.ends_with('\u{FFFD}')).then_some(text)
    }

    /// Maximum trailing skipped tokens [`Self::seeded_plain_tail`] walks past
    /// to locate a plain anchor; deeper skipped tails stay on `Sequence`'s
    /// window in O(1).
    const MAX_SEED_SKIP: usize = 16;

    /// Whether this vocabulary is eligible for [`ByteFallbackStream`].
    /// Vocabularies with a non-special empty piece (`""`), a special `<0xHH>`
    /// byte token, or a non-special id whose finalized byte-table entry
    /// (`byte_fallback_values`) does not match a `BYTE` entry of the same byte
    /// here (`has_byte_alias`, also set when built without the byte table) stay
    /// on `Sequence`'s generic window road whole (identical to `main` by
    /// construction); none of the 16 real model vocabularies has one.
    #[inline]
    pub(crate) const fn supports_direct_stream(&self) -> bool {
        !self.has_empty_piece && !self.has_special_byte && !self.has_byte_alias
    }

    pub(crate) fn seeded_plain_tail(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
    ) -> Option<TokenIdType> {
        let limit = active_plain_limit(skip_special_tokens);
        for &id in ids.iter().rev().take(Self::MAX_SEED_SKIP + 1) {
            if !self.skips(id, skip_special_tokens) {
                return (self.entry(id).flag().wrapping_sub(TEXT_PLAIN) < limit).then_some(id);
            }
        }
        None
    }

    pub(crate) fn skips(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        let floor = if skip_special_tokens {
            SPECIAL_PLAIN
        } else {
            ABSENT
        };
        self.entry(id).flag() >= floor
    }

    pub(crate) fn is_special(&self, id: TokenIdType) -> bool {
        self.entry(id).is_special()
    }

    /// A byte token answers no: what its run renders depends on the run.
    pub(crate) fn ends_in_replacement(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        if !self.overflow.is_empty() {
            return self.ends_in_replacement_overflow(id, skip_special_tokens);
        }
        let entry = self.entry(id);
        let flag = entry.flag();
        (flag == TEXT_ODD || (flag == SPECIAL_ODD && !skip_special_tokens))
            && self.packed_text_of(entry).ends_with('\u{FFFD}')
    }

    #[cold]
    #[inline(never)]
    fn ends_in_replacement_overflow(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        let entry = self.entry(id);
        match entry.flag() {
            TEXT_ODD | TEXT_OVERFLOW => self.text_of(entry).ends_with('\u{FFFD}'),
            SPECIAL_ODD | SPECIAL_OVERFLOW if !skip_special_tokens => {
                self.text_of(entry).ends_with('\u{FFFD}')
            }
            _ => false,
        }
    }
}

/// The byte a `<0xHH>` token stands for, exactly as the `ByteFallback` decoder reads it.
pub(crate) fn byte_token(token: &str) -> Option<u8> {
    (token.len() == 6 && token.starts_with("<0x") && token.ends_with('>'))
        .then(|| u8::from_str_radix(&token[3..5], 16).ok())
        .flatten()
}

/// A byte run ends: valid UTF-8 is its text, anything else one replacement
/// character per byte (the `ByteFallback` decoder's rule).
fn close_run(out: &mut String, run: &mut Vec<u8>) {
    if run.is_empty() {
        return;
    }
    match std::str::from_utf8(run) {
        Ok(text) => out.push_str(text),
        Err(_) => out.extend(std::iter::repeat_n('\u{FFFD}', run.len())),
    }
    run.clear();
}

const STREAM_EMPTY: u8 = 0;
const STREAM_FAST: u8 = 1;
const STREAM_WINDOW: u8 = 2;
const STREAM_RUN: u8 = 3;

const META_SEEDED: u8 = 1 << 0;
const META_ANCHOR: u8 = 1 << 1;
const META_EMITTED: u8 = 1 << 2;
const META_PLEN_SHIFT: u8 = 3;
const META_PLEN_MASK: u8 = 0x03 << META_PLEN_SHIFT;
const META_NEED_SHIFT: u8 = 5;
const META_NEED_MASK: u8 = 0x03 << META_NEED_SHIFT;

/// Upper bound for `flag.wrapping_sub(TEXT_PLAIN) < limit` on settled plain
/// entries: `1` matches `TEXT_PLAIN` alone (`skip = true`), `2` matches
/// `TEXT_PLAIN` and `SPECIAL_PLAIN` (`skip = false`).
#[inline(always)]
const fn active_plain_limit(skip_special_tokens: bool) -> u8 {
    2 - (skip_special_tokens as u8)
}

const _: () = assert!(SPECIAL_PLAIN == TEXT_PLAIN + 1);

#[derive(Default)]
struct BfWindow {
    token_ids: Vec<TokenIdType>,
    cached_prefix: String,
    prefix_index: usize,
}

impl BfWindow {
    fn clear(&mut self) {
        self.token_ids.clear();
        self.cached_prefix.clear();
        self.prefix_index = 0;
    }
}

/// Per-stream direct decoder for [`PieceTable`]-backed byte-fallback vocabularies.
///
/// Settled plain tokens stream straight from [`PieceTable::entries`]. Valid 1..=4-byte
/// UTF-8 `<0xHH>` runs decode inline in `STREAM_RUN`; invalid, overlong, surrogate,
/// U+FFFD, stripped `<0x20>`, or interrupted runs spill to `BfWindow`.
pub(crate) struct ByteFallbackStream {
    table: Arc<PieceTable>,
    tokenizer: Arc<dyn TokenizerTrait>,
    window: Option<Box<BfWindow>>,
    /// Plain anchor id, or little-endian UTF-8 bytes of the last emitted valid scalar.
    last_id: TokenIdType,
    mismatches: u32,
    /// Byte 0 holds run flags/lengths; bytes 1..4 hold up to three pending UTF-8 bytes.
    run_buf: u32,
    state: u8,
    fast_limit: u8,
    skip_special_tokens: bool,
    eager_stop_matching: bool,
}

const _: () = assert!(size_of::<ByteFallbackStream>() == 48);

impl ByteFallbackStream {
    pub(crate) fn new(
        table: Arc<PieceTable>,
        tokenizer: Arc<dyn TokenizerTrait>,
        skip: bool,
        eager: bool,
        seeded_tail: Option<TokenIdType>,
    ) -> Self {
        let (state, fast_limit, last_id, run_buf) = match seeded_tail {
            Some(id) => (
                STREAM_FAST,
                active_plain_limit(skip),
                id,
                u32::from(META_SEEDED),
            ),
            None => (STREAM_EMPTY, 0, 0, 0),
        };
        Self {
            table,
            tokenizer,
            window: None,
            last_id,
            mismatches: 0,
            run_buf,
            state,
            fast_limit,
            skip_special_tokens: skip,
            eager_stop_matching: eager,
        }
    }

    #[inline]
    pub(crate) fn prefix_mismatches(&self) -> u32 {
        self.mismatches
    }

    #[inline]
    pub(crate) fn window_len(&self) -> usize {
        self.window.as_ref().map_or(0, |w| w.token_ids.len())
    }

    #[inline(always)]
    const fn meta(&self) -> u8 {
        self.run_buf as u8
    }

    #[inline(always)]
    const fn pending_len(&self) -> usize {
        ((self.meta() & META_PLEN_MASK) >> META_PLEN_SHIFT) as usize
    }

    #[inline(always)]
    const fn pending_byte(&self, idx: usize) -> u8 {
        (self.run_buf >> (8 * (idx + 1))) as u8
    }

    #[inline(always)]
    fn set_pending_byte(&mut self, idx: usize, b: u8) {
        let sh = 8 * (idx + 1);
        self.run_buf = (self.run_buf & !(0xFFu32 << sh)) | (u32::from(b) << sh);
    }

    #[inline(always)]
    fn push_plain_anchor(table: &PieceTable, last_id: TokenIdType, w: &mut BfWindow) {
        let last_text = table.packed_text_of(table.entry(last_id));
        let first = table.at_window_start(last_text);
        w.token_ids.push(last_id);
        if first.is_empty() {
            // Safe because `supports_direct_stream()` excludes empty non-special pieces and
            // special byte tokens: the `" "` prefix matches `[last_id]`'s text and lost-run
            // recovery without re-rendering it on every held byte step.
            w.token_ids.push(last_id);
            w.cached_prefix.push_str(last_text);
            w.prefix_index = 2;
        } else {
            w.cached_prefix.push_str(first);
            w.prefix_index = 1;
        }
    }

    #[cold]
    #[inline(never)]
    fn materialize_run_to_window(&mut self) {
        let meta = self.meta();
        let plen = self.pending_len();
        let run_buf = self.run_buf;
        let w = self.window.get_or_insert_with(Box::default);
        w.clear();
        if (meta & META_EMITTED) != 0 {
            let bytes = self.last_id.to_le_bytes();
            let n = usize::from(byte_lead_need(bytes[0], false));
            for &b in &bytes[..n] {
                w.token_ids.push(self.table.byte_id(b));
            }
            if let Ok(s) = std::str::from_utf8(&bytes[..n]) {
                w.cached_prefix.push_str(s);
            }
            w.prefix_index = n;
        } else if (meta & META_ANCHOR) != 0 {
            Self::push_plain_anchor(&self.table, self.last_id, w);
        }
        for i in 0..plen {
            let b = (run_buf >> (8 * (i + 1))) as u8;
            w.token_ids.push(self.table.byte_id(b));
        }
        self.run_buf = u32::from(meta & META_SEEDED);
        (self.state, self.fast_limit) = (STREAM_WINDOW, 0);
    }

    #[inline(never)]
    fn start_byte_run_into(&mut self, entry: Entry, anchor: bool, out: &mut String) -> bool {
        let seeded = self.meta() & META_SEEDED;
        let b = entry.byte_value();
        let need = entry.byte_lead_need();
        (self.state, self.fast_limit) = (STREAM_RUN, 0);
        if need == 1 {
            out.push(b as char);
            self.last_id = u32::from(b);
            self.run_buf = u32::from(seeded | META_EMITTED);
            return true;
        }
        let meta = seeded
            | (u8::from(anchor) << 1)
            | (1 << META_PLEN_SHIFT)
            | ((need - 1) << META_NEED_SHIFT);
        self.run_buf = u32::from(meta) | (u32::from(b) << 8);
        false
    }

    #[inline(always)]
    fn step_byte_inline(&mut self, entry: Entry, out: &mut String) -> Option<bool> {
        let b = entry.byte_value();
        let plen = self.pending_len();
        if plen == 0 {
            let need = entry.byte_lead_need();
            if need == 0 {
                return None;
            }
            if need == 1 {
                out.push(b as char);
                self.last_id = u32::from(b);
                self.run_buf = u32::from((self.meta() & META_SEEDED) | META_EMITTED);
                return Some(true);
            }
            let meta = (self.meta() & !(META_PLEN_MASK | META_NEED_MASK))
                | (1 << META_PLEN_SHIFT)
                | ((need - 1) << META_NEED_SHIFT);
            self.run_buf = u32::from(meta) | (u32::from(b) << 8);
            return Some(false);
        }
        if (b & 0xC0) != 0x80 {
            return None;
        }
        let b0 = self.pending_byte(0);
        if plen == 1
            && ((b0 == 0xE0 && b < 0xA0)
                || (b0 == 0xED && b >= 0xA0)
                || (b0 == 0xF0 && b < 0x90)
                || (b0 == 0xF4 && b >= 0x90))
        {
            return None;
        }
        let need = (((self.meta() & META_NEED_MASK) >> META_NEED_SHIFT) + 1) as usize;
        let next_len = plen + 1;
        if next_len < need {
            self.set_pending_byte(plen, b);
            let meta = (self.meta() & !META_PLEN_MASK) | ((next_len as u8) << META_PLEN_SHIFT);
            self.run_buf = (self.run_buf & !0xFF) | u32::from(meta);
            return Some(false);
        }
        let buf = match need {
            2 => [b0, b, 0, 0],
            3 => {
                let b1 = self.pending_byte(1);
                if b0 == 0xEF && b1 == 0xBF && b == 0xBD {
                    return None;
                }
                [b0, b1, b, 0]
            }
            _ => [b0, self.pending_byte(1), self.pending_byte(2), b],
        };
        let s = std::str::from_utf8(&buf[..need]).ok()?;
        out.push_str(s);
        self.last_id = u32::from_le_bytes(buf);
        self.run_buf = u32::from((self.meta() & META_SEEDED) | META_EMITTED);
        Some(true)
    }

    #[inline(never)]
    fn step_run_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        let skip = self.skip_special_tokens;
        let entry = self.table.entry(token_id);
        let flag = entry.flag();
        if flag == BYTE {
            if let Some(appended) = self.step_byte_inline(entry, out) {
                return Ok(appended);
            }
        } else if self.pending_len() == 0 {
            if entry.skips(skip) {
                return Ok(false);
            }
            let limit = active_plain_limit(skip);
            if flag.wrapping_sub(TEXT_PLAIN) < limit {
                debug_assert!((self.meta() & META_EMITTED) != 0);
                out.push_str(self.table.packed_text_of(entry));
                (self.last_id, self.state, self.fast_limit) = (token_id, STREAM_FAST, limit);
                self.run_buf = u32::from(self.meta() & META_SEEDED);
                return Ok(true);
            }
        }
        self.materialize_run_to_window();
        self.step_slow_into(token_id, out)
    }

    #[cold]
    #[inline(never)]
    fn step_slow_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        let skip = self.skip_special_tokens;
        match self.state {
            STREAM_RUN => return self.step_run_into(token_id, out),
            STREAM_EMPTY => {
                let limit = active_plain_limit(skip);
                let entry = self.table.entry(token_id);
                let flag = entry.flag();
                if flag.wrapping_sub(TEXT_PLAIN) < limit {
                    let text = self.table.at_window_start(self.table.packed_text_of(entry));
                    if !text.is_empty() {
                        out.push_str(text);
                        (self.last_id, self.state, self.fast_limit) =
                            (token_id, STREAM_FAST, limit);
                        return Ok(true);
                    }
                    let w = self.window.get_or_insert_with(Box::default);
                    w.clear();
                    w.token_ids.push(token_id);
                    (self.state, self.fast_limit) = (STREAM_WINDOW, 0);
                    return Ok(false);
                }
                if entry.skips(skip) {
                    return Ok(false);
                }
                if flag == BYTE && entry.byte_lead_need() != 0 {
                    return Ok(self.start_byte_run_into(entry, false, out));
                }
                self.window.get_or_insert_with(Box::default).clear();
                (self.state, self.fast_limit) = (STREAM_WINDOW, 0);
            }
            STREAM_FAST => {
                let entry = self.table.entry(token_id);
                if entry.skips(skip) {
                    return Ok(false);
                }
                if entry.flag() == BYTE && entry.byte_lead_need() != 0 {
                    return Ok(self.start_byte_run_into(entry, true, out));
                }
                let w = self.window.get_or_insert_with(Box::default);
                w.clear();
                Self::push_plain_anchor(&self.table, self.last_id, w);
                (self.state, self.fast_limit) = (STREAM_WINDOW, 0);
            }
            _ => {}
        }

        let w = self.window.get_or_insert_with(Box::default);
        let (ids, pfx, idx) = (&mut w.token_ids, &mut w.cached_prefix, &mut w.prefix_index);
        let eager = self.eager_stop_matching;
        let step = self
            .tokenizer
            .decode_step_into(token_id, ids, pfx, idx, skip, eager, out)?;
        self.mismatches += u32::from(step.prefix_mismatch);
        if w.prefix_index == w.token_ids.len()
            && !w.cached_prefix.is_empty()
            && !w.cached_prefix.ends_with('\u{FFFD}')
        {
            let limit = active_plain_limit(skip);
            let last = w.token_ids.last().copied();
            if let Some(id) =
                last.filter(|&i| self.table.entry(i).flag().wrapping_sub(TEXT_PLAIN) < limit)
            {
                (self.last_id, self.state, self.fast_limit) = (id, STREAM_FAST, limit);
                w.clear();
            }
        }
        Ok(step.appended)
    }

    #[inline(never)]
    pub(crate) fn step(&mut self, token_id: TokenIdType) -> Result<String> {
        let mut out = String::new();
        self.step_into(token_id, &mut out)?;
        Ok(out)
    }

    #[inline(never)]
    pub(crate) fn step_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        let entry = self.table.entry(token_id);
        if entry.flag().wrapping_sub(TEXT_PLAIN) < self.fast_limit {
            self.last_id = token_id;
            out.push_str(self.table.packed_text_of(entry));
            return Ok(true);
        }
        self.step_slow_into(token_id, out)
    }

    #[inline]
    pub(crate) fn finish(&mut self) -> Result<String> {
        let was_window = self.state == STREAM_WINDOW;
        let seeded = (self.meta() & META_SEEDED) != 0;
        (self.state, self.fast_limit, self.run_buf) = (STREAM_EMPTY, 0, 0);
        if !was_window {
            return Ok(String::new());
        }
        let Some(w) = self.window.as_mut() else {
            return Ok(String::new());
        };
        let (ids, pfx, idx) = (&mut w.token_ids, &mut w.cached_prefix, &mut w.prefix_index);
        let skip = self.skip_special_tokens;
        let step = if seeded {
            self.tokenizer.finish_decode(ids, pfx, idx, skip)?
        } else {
            self.tokenizer.finish_unseeded_decode(ids, pfx, idx, skip)?
        };
        if step.prefix_mismatch {
            self.mismatches += 1;
        }
        Ok(step.into_text())
    }

    pub(crate) fn reset(&mut self) {
        (self.state, self.fast_limit, self.run_buf, self.mismatches) = (STREAM_EMPTY, 0, 0, 0);
        if let Some(w) = self.window.as_mut() {
            w.clear();
        }
    }

    #[cfg(test)]
    pub(crate) fn seed(&mut self, ids: &[TokenIdType]) -> Result<()> {
        self.reset();
        if !ids.is_empty() {
            let Some(tail_id) = self.table.seeded_plain_tail(ids, self.skip_special_tokens) else {
                anyhow::bail!("byte-fallback seed tail requires window decode");
            };
            self.last_id = tail_id;
            self.state = STREAM_FAST;
            self.fast_limit = active_plain_limit(self.skip_special_tokens);
            self.run_buf = u32::from(META_SEEDED);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use tokenizers::{
        decoders::{
            byte_fallback::ByteFallback, byte_level::ByteLevel, fuse::Fuse, sequence::Sequence,
            strip::Strip,
        },
        models::bpe::{Merges, Vocab, BPE},
        normalizers::Replace,
        AddedToken, DecoderWrapper, Tokenizer as HfTokenizer,
    };

    use super::*;

    pub(crate) fn synthetic(strip: bool) -> HfTokenizer {
        let pieces = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}",
            "\u{2581}hello",
            "\u{2581}world",
            "he",
            "llo",
            "<0xE6>",
            "<0x97>",
            "<0xA5>",
            "<0xEF>",
            "<0xBF>",
            "<0xBD>",
            "<0xFF>",
            "<0x41>",
            "\u{2581}x\u{FFFD}",
            "\u{2581}a",
            "b",
        ];
        let mut vocab = Vocab::default();
        for (id, piece) in pieces.iter().enumerate() {
            vocab.insert((*piece).to_string(), id as u32);
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .byte_fallback(true)
            .unk_token("<unk>".into())
            .build()
            .expect("model");
        let mut tokenizer = HfTokenizer::new(model);
        let mut chain: Vec<DecoderWrapper> = vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
        ];
        if strip {
            chain.push(Strip::new(' ', 1, 0).into());
        }
        tokenizer.with_decoder(Some(Sequence::new(chain)));
        tokenizer
            .add_special_tokens([
                AddedToken::from("<s>", true),
                AddedToken::from("</s>", true),
            ])
            .expect("specials");
        tokenizer
    }

    pub(crate) fn random_ids(state: &mut u64, len: usize) -> Vec<u32> {
        (0..len)
            .map(|_| {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let roll = (*state >> 33) % 100;
                match roll {
                    0..=44 => 8 + (roll % 8) as u32,  // byte tokens 8..=15
                    45..=49 => 1 + (roll % 2) as u32, // <s>, </s>
                    50..=52 => 3,                     // the lone marker
                    53..=54 => 16,                    // the piece ending in U+FFFD
                    55 => 999,                        // not in the vocabulary
                    _ => 4 + (roll % 4) as u32,       // word pieces 4..=7
                }
            })
            .collect()
    }

    pub(crate) fn random_ids_without_lost_runs(state: &mut u64, len: usize) -> Vec<u32> {
        let mut ids = Vec::with_capacity(len * 3);
        while ids.len() < len {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let roll = (*state >> 33) % 100;
            match roll {
                0..=29 => ids.extend([8, 9, 10]),
                30..=39 => ids.extend([11, 12, 13]),
                40..=44 => ids.push(1 + (roll % 2) as u32),
                45..=49 => ids.push(3),
                50..=54 => ids.push(16),
                _ => ids.push(4 + (roll % 4) as u32),
            }
        }
        ids
    }

    #[test]
    fn the_table_renders_what_the_decoder_chain_renders() {
        for strip in [false, true] {
            let tokenizer = synthetic(strip);
            let table = PieceTable::build(&tokenizer).expect("the shape is the supported one");
            assert_eq!(table.strips_leading_space, strip);
            let mut state = 0x2545_F491_4F6C_DD1Du64;
            for round in 0..2_000 {
                let ids = random_ids(&mut state, round % 9);
                for skip in [false, true] {
                    let want = tokenizer.decode(&ids, skip).expect("decode");
                    assert_eq!(table.render(&ids, skip), want, "ids {ids:?} skip {skip}");
                }
            }
        }
    }

    #[test]
    fn a_chain_without_the_replace_keeps_the_marker() {
        let mut tokenizer = synthetic(false);
        let chain: Vec<DecoderWrapper> = vec![ByteFallback::new().into(), Fuse::new().into()];
        tokenizer.with_decoder(Some(Sequence::new(chain)));
        let table = PieceTable::build(&tokenizer).expect("ByteFallback + Fuse alone is supported");
        let mut state = 0x1234_5678_9ABC_DEF1u64;
        for round in 0..500 {
            let ids = random_ids(&mut state, round % 7);
            assert_eq!(
                table.render(&ids, false),
                tokenizer.decode(&ids, false).expect("decode")
            );
        }
        assert_eq!(table.plain_text(4, false), Some("\u{2581}hello"));
    }

    #[test]
    fn plain_text_is_the_text_of_a_plain_piece_only() {
        let table = PieceTable::build(&synthetic(true)).expect("table");
        assert_eq!(table.plain_text(4, false), Some(" hello"));
        assert_eq!(table.plain_text(3, false), Some(" "));
        assert_eq!(table.plain_text(1, false), Some("<s>"));
        assert_eq!(
            table.plain_text(1, true),
            None,
            "a skipped special adds nothing"
        );
        assert_eq!(table.plain_text(8, false), None, "a byte token opens a run");
        assert_eq!(
            table.plain_text(16, false),
            None,
            "text ending in U+FFFD is held"
        );
        assert_eq!(table.plain_text(999, false), None);
    }

    #[test]
    fn other_decoder_chains_keep_the_tokenizers_decode() {
        let mut tokenizer = synthetic(true);
        let chain: Vec<DecoderWrapper> = vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
        ];
        tokenizer.with_decoder(Some(Sequence::new(chain)));
        assert!(PieceTable::build(&tokenizer).is_none(), "no Fuse");
        let mut tokenizer = synthetic(true);
        let chain: Vec<DecoderWrapper> = vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
            Strip::new(' ', 1, 1).into(),
        ];
        tokenizer.with_decoder(Some(Sequence::new(chain)));
        assert!(PieceTable::build(&tokenizer).is_none(), "a trailing strip");
        let mut tokenizer = synthetic(true);
        tokenizer.with_decoder(Some(ByteLevel::default()));
        assert!(
            PieceTable::build(&tokenizer).is_none(),
            "a byte-level decoder"
        );
    }

    #[test]
    fn piece_entry_bounds_pack_exact_limits_and_reject_one_byte_past() {
        for flag in [TEXT_PLAIN, TEXT_ODD, SPECIAL_PLAIN, SPECIAL_ODD] {
            let empty = Entry::try_text(flag, 0, 0).expect("empty fits");
            assert_eq!(empty.flag(), flag);
            assert_eq!(empty.span(), 0..0);

            let at_len = Entry::try_text(flag, 0, MAX_ENTRY_LEN).expect("MAX_ENTRY_LEN fits");
            assert_eq!(at_len.flag(), flag);
            assert_eq!(at_len.len(), MAX_ENTRY_LEN);
            assert_eq!(at_len.span(), 0..MAX_ENTRY_LEN);
            assert!(Entry::try_text(flag, 0, MAX_ENTRY_LEN + 1).is_none());

            let max_end = u32::MAX as usize;
            let at_end = Entry::try_text(flag, max_end - 16, max_end).expect("u32::MAX end fits");
            assert_eq!(at_end.span(), (max_end - 16)..max_end);
            if let Some(past_end) = max_end.checked_add(1) {
                assert!(Entry::try_text(flag, max_end - 15, past_end).is_none());
            }
        }
        for byte in 0u8..=u8::MAX {
            let entry = Entry::byte(byte, false);
            assert_eq!(entry.flag(), BYTE);
            assert_eq!(entry.byte_value(), byte);
            assert!(!entry.is_special());
            assert!(!entry.is_overflow());
        }
        let ov_text = Entry::overflow(false, 7).expect("text overflow");
        assert_eq!(ov_text.flag(), TEXT_OVERFLOW);
        assert!(ov_text.is_overflow());
        assert!(!ov_text.is_special());
        assert_eq!(ov_text.start(), 7);

        let ov_spec = Entry::overflow(true, 9).expect("special overflow");
        assert_eq!(ov_spec.flag(), SPECIAL_OVERFLOW);
        assert!(ov_spec.is_overflow());
        assert!(ov_spec.is_special());
        assert_eq!(ov_spec.start(), 9);
        assert_eq!(Entry::ABSENT.flag(), ABSENT);
    }

    #[test]
    fn overflow_spans_render_plain_text_skips_and_fffd_match_unbounded_table() {
        let mut tok = synthetic(true);
        tok.add_special_tokens([
            AddedToken::from("<0x42>", true),
            AddedToken::from("<|fffd\u{FFFD}|>", true),
            AddedToken::from("<|end\u{FFFD}", true),
        ])
        .expect("specials");
        let full = PieceTable::build(&tok).expect("unbounded table");
        assert!(full.overflow.is_empty());

        let special_byte_id = tok.token_to_id("<0x42>").expect("special byte");
        let special_fffd_mid = tok
            .token_to_id("<|fffd\u{FFFD}|>")
            .expect("special fffd mid");
        let special_fffd_end = tok.token_to_id("<|end\u{FFFD}").expect("special fffd end");
        assert_eq!(full.entry(special_fffd_end).flag(), SPECIAL_ODD);
        for skip in [false, true] {
            assert_eq!(full.ends_in_replacement(special_fffd_end, skip), !skip);
            assert_eq!(full.plain_text(special_fffd_end, skip), None);
        }

        let exact_fit = PieceTable::build_with_limits(&tok, u32::MAX as usize, 6).expect("fit6");
        assert_eq!(exact_fit.entry(4).flag(), TEXT_PLAIN);
        assert_eq!(exact_fit.plain_text(4, false), Some(" hello"));
        assert_eq!(exact_fit.render(&[4], true), "hello");

        let one_short = PieceTable::build_with_limits(&tok, u32::MAX as usize, 5).expect("fit5");
        assert_eq!(one_short.entry(4).flag(), TEXT_OVERFLOW);
        assert!(!one_short.overflow.is_empty());

        let fit10 = PieceTable::build_with_limits(&tok, u32::MAX as usize, 10).expect("fit10");
        assert_eq!(fit10.entry(special_fffd_end).flag(), SPECIAL_ODD);
        assert!(!fit10.overflow.is_empty());

        for (label, table) in [
            ("fit6", exact_fit),
            ("fit5", one_short),
            ("fit10", fit10),
            (
                "len_4",
                PieceTable::build_with_limits(&tok, u32::MAX as usize, 4).expect("len_4"),
            ),
            (
                "end_12",
                PieceTable::build_with_limits(&tok, 12, MAX_ENTRY_LEN).expect("end_12"),
            ),
            (
                "both_small",
                PieceTable::build_with_limits(&tok, 8, 3).expect("both_small"),
            ),
        ] {
            assert!(
                !table.overflow.is_empty(),
                "{label} should populate overflow"
            );
            for skip in [false, true] {
                assert_eq!(
                    table.ends_in_replacement(special_fffd_end, skip),
                    !skip,
                    "{label} special_fffd_end skip {skip}"
                );
                assert_eq!(
                    table.plain_text(special_fffd_end, skip),
                    None,
                    "{label} special_fffd_end plain_text skip {skip}"
                );
            }
            let max_id = tok.get_vocab_size(true) as u32 + 2;
            for id in 0..max_id {
                assert_eq!(table.is_special(id), full.is_special(id), "{label} id {id}");
                for skip in [false, true] {
                    assert_eq!(
                        table.skips(id, skip),
                        full.skips(id, skip),
                        "{label} skips id {id} skip {skip}"
                    );
                    assert_eq!(
                        table.plain_text(id, skip),
                        full.plain_text(id, skip),
                        "{label} plain_text id {id} skip {skip}"
                    );
                    assert_eq!(
                        table.ends_in_replacement(id, skip),
                        full.ends_in_replacement(id, skip),
                        "{label} fffd id {id} skip {skip}"
                    );
                    assert_eq!(
                        table.render(&[id], skip),
                        full.render(&[id], skip),
                        "{label} single render id {id} skip {skip}"
                    );
                }
            }
            let seq = [
                4,
                1,
                special_byte_id,
                8,
                1,
                9,
                10,
                16,
                special_fffd_mid,
                special_fffd_end,
                5,
                999,
            ];
            for skip in [false, true] {
                assert_eq!(
                    table.render(&seq, skip),
                    tok.decode(&seq, skip).expect("hf decode"),
                    "{label} combined skip {skip}"
                );
            }
        }
    }

    #[test]
    fn a_16_mib_oversized_token_keeps_piece_table_and_decodes_cleanly() {
        let big_len = MAX_ENTRY_LEN + 1;
        let big_tok = format!("\u{2581}{}", "x".repeat(big_len - 1));
        let definition = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{
                "id": 3,
                "content": "<s>",
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            }],
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0,
                    "\u{2581}hello": 1,
                    "<0x41>": 2,
                    "<s>": 3,
                    big_tok: 4
                }
            },
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            }
        });
        let hf = HfTokenizer::from_bytes(serde_json::to_vec(&definition).expect("json"))
            .expect("wordlevel byte-fallback");
        let table = PieceTable::build(&hf).expect("16 MiB entry must keep PieceTable");
        assert_eq!(table.overflow.len(), 1);
        assert_eq!(table.entry(4).flag(), TEXT_OVERFLOW);
        assert_eq!(table.entry(1).flag(), TEXT_PLAIN);
        assert_eq!(table.plain_text(4, true).expect("big plain").len(), big_len);
        assert_eq!(table.render(&[1, 3, 2], true), "helloA");
        assert_eq!(table.render(&[1, 3, 2], false), "hello<s>A");

        let rendered_big = table.render(&[4], true);
        assert_eq!(rendered_big.len(), big_len - 1);
        assert!(rendered_big.bytes().all(|b| b == b'x'));
        assert!(!table.ends_in_replacement(4, true));
        assert!(!table.skips(4, true));

        let smg = Arc::new(crate::huggingface::HuggingFaceTokenizer::from_tokenizer(hf));
        let mut seq = crate::sequence::Sequence::new_with_options(smg, true);
        let mut out = String::new();
        assert!(seq.append_token_into(1, &mut out).expect("step 1"));
        assert!(!seq.append_token_into(3, &mut out).expect("skip special"));
        assert!(seq.append_token_into(2, &mut out).expect("step byte"));
        assert_eq!(out, "helloA");
        assert!(seq.append_token_into(4, &mut out).expect("step big"));
        assert_eq!(out.len(), "helloA".len() + big_len);
    }

    #[test]
    fn packed_table_pins_specials_skip_render_lengths_and_invalid_byte_runs() {
        let mut tok = synthetic(true);
        tok.add_special_tokens([AddedToken::from("<0x42>", true)])
            .expect("special byte");
        let special_byte = tok.token_to_id("<0x42>").expect("special byte id");
        let table = PieceTable::build(&tok).expect("table");

        assert_eq!(table.plain_text(4, false), Some(" hello"));
        assert_eq!(table.plain_text(4, true), Some(" hello"));
        assert_eq!(table.render(&[4, 1, 5], true), "hello world");
        assert_eq!(table.render(&[4, 1, 5], false), "hello<s> world");
        assert_eq!(table.render(&[8, 1, 9, 10], true), "日");
        assert_eq!(
            table.render(&[8, 1, 9, 10], false),
            "\u{FFFD}<s>\u{FFFD}\u{FFFD}"
        );
        assert_eq!(table.render(&[special_byte], true), "");
        assert_eq!(table.render(&[special_byte], false), "B");
        assert_eq!(table.plain_text(special_byte, false), None);

        assert!(!table.skips(4, true));
        assert!(!table.skips(4, false));
        assert!(!table.skips(8, true));
        assert!(!table.skips(8, false));
        assert!(table.skips(1, true));
        assert!(!table.skips(1, false));
        assert!(table.skips(special_byte, true));
        assert!(!table.skips(special_byte, false));
        assert!(table.skips(999, true));
        assert!(table.skips(999, false));

        let smg: Arc<dyn crate::traits::Tokenizer> = Arc::new(
            crate::huggingface::HuggingFaceTokenizer::from_tokenizer(tok.clone()),
        );
        for run_len in [1usize, 2, 3, 4, 15, 16, 17, 40] {
            let mut ids = vec![4u32];
            ids.extend(std::iter::repeat_n(14u32, run_len)); // <0xFF>
            ids.push(5);
            for skip in [false, true] {
                let want = tok.decode(&ids, skip).expect("hf decode");
                assert_eq!(table.render(&ids, skip), want, "render run {run_len}");

                let mut seq = crate::sequence::Sequence::new_with_options(Arc::clone(&smg), skip);
                let mut got = String::new();
                for &id in &ids {
                    seq.append_token_into(id, &mut got).expect("step");
                }
                got.push_str(&seq.finish().expect("finish"));
                assert_eq!(got, want, "unseeded step run {run_len} skip {skip}");

                let seed = vec![4u32];
                let mut seeded = crate::sequence::Sequence::with_tokens_and_options(
                    Arc::clone(&smg),
                    seed.clone(),
                    skip,
                );
                let mut tail = String::new();
                for &id in &ids[1..] {
                    seeded
                        .append_token_into(id, &mut tail)
                        .expect("seeded step");
                }
                tail.push_str(&seeded.finish().expect("seeded finish"));
                let seed_text = tok.decode(&seed, skip).expect("seed decode");
                assert_eq!(
                    format!("{seed_text}{tail}"),
                    want,
                    "seeded step run {run_len} skip {skip}"
                );

                let mut bad_seeded = crate::sequence::Sequence::with_tokens_and_options(
                    Arc::clone(&smg),
                    ids[..ids.len() - 1].to_vec(),
                    skip,
                );
                let mut after = String::new();
                bad_seeded
                    .append_token_into(5, &mut after)
                    .expect("bad-seed step");
                after.push_str(&bad_seeded.finish().expect("bad-seed finish"));
                assert_eq!(
                    after,
                    format!("{} world", "\u{FFFD}".repeat(run_len)),
                    "seed ending in {run_len} invalid bytes skip {skip}"
                );
            }
        }
    }

    #[test]
    fn skips_matches_three_arm_table_for_every_entry_flag_and_mode() {
        let all_flags = [
            TEXT_OVERFLOW,
            TEXT_ODD,
            BYTE,
            TEXT_PLAIN,
            SPECIAL_PLAIN,
            SPECIAL_ODD,
            SPECIAL_OVERFLOW,
            ABSENT,
        ];
        let table = PieceTable {
            entries: all_flags
                .iter()
                .map(|&flag| Entry {
                    flag_len: flag as u32,
                    start: 0,
                })
                .collect(),
            text: String::new(),
            // Keep the `PieceTable::overflow` invariant: overflow is non-empty
            // because `all_flags` includes `TEXT_OVERFLOW` and `SPECIAL_OVERFLOW`.
            overflow: Box::new([(0, 0)]),
            strips_leading_space: false,
            has_special_byte: false,
            has_empty_piece: false,
            has_byte_alias: false,
            first_byte_id: TokenIdType::MAX,
        };
        for (id, &flag) in all_flags.iter().enumerate() {
            let expected_special = matches!(flag, SPECIAL_PLAIN | SPECIAL_ODD | SPECIAL_OVERFLOW);
            assert_eq!(
                table.is_special(id as TokenIdType),
                expected_special,
                "is_special flag {flag}"
            );
            for skip in [false, true] {
                let expected = match flag {
                    ABSENT => true,
                    SPECIAL_PLAIN | SPECIAL_ODD | SPECIAL_OVERFLOW => skip,
                    _ => false,
                };
                assert_eq!(
                    table.skips(id as TokenIdType, skip),
                    expected,
                    "flag {flag} skip {skip}"
                );
            }
        }
        assert!(!table.is_special(all_flags.len() as TokenIdType));
        assert!(table.skips(all_flags.len() as TokenIdType, false));
        assert!(table.skips(all_flags.len() as TokenIdType, true));
    }

    #[test]
    fn word_marker_replacement_matches_char_walk_across_e2_pieces_and_limits() {
        let pieces = [
            "<unk>",
            "\u{2581}\u{2581}",
            "\u{2581}\u{2581}\u{2581}\u{2581}",
            "a\u{2581}b",
            "x\u{2581}",
            "\u{2581}\u{2014}",
            "\u{2019}",
            "\u{2582}",
            "\u{25A0}",
            "",
            " ",
            "\u{2581}",
            "<0x41>",
            "<0xFF>",
        ];
        let mut vocab = serde_json::Map::new();
        for (id, piece) in pieces.iter().enumerate() {
            vocab.insert((*piece).to_string(), serde_json::json!(id as u32));
        }
        let special_id = pieces.len() as u32;
        let special_tok = "<|a\u{2581}b|>";

        for replace in [false, true] {
            for strip in [false, true] {
                let mut decoders = Vec::new();
                if replace {
                    decoders.push(serde_json::json!({
                        "type": "Replace",
                        "pattern": {"String": "\u{2581}"},
                        "content": " "
                    }));
                }
                decoders.push(serde_json::json!({"type": "ByteFallback"}));
                decoders.push(serde_json::json!({"type": "Fuse"}));
                if strip {
                    decoders.push(serde_json::json!({
                        "type": "Strip",
                        "content": " ",
                        "start": 1,
                        "stop": 0
                    }));
                }
                let def = serde_json::json!({
                    "version": "1.0",
                    "added_tokens": [{
                        "id": special_id,
                        "content": special_tok,
                        "single_word": false,
                        "lstrip": false,
                        "rstrip": false,
                        "normalized": false,
                        "special": true
                    }],
                    "model": {
                        "type": "WordLevel",
                        "unk_token": "<unk>",
                        "vocab": vocab,
                    },
                    "decoder": {"type": "Sequence", "decoders": decoders}
                });
                let hf = HfTokenizer::from_bytes(serde_json::to_vec(&def).expect("json"))
                    .expect("wordlevel e2 fixture");

                let expected_text = |id: u32| -> Option<(String, bool)> {
                    if id == special_id {
                        let text = if replace {
                            special_tok.replace(WORD_MARKER, " ")
                        } else {
                            special_tok.to_string()
                        };
                        return Some((text, true));
                    }
                    let raw = *pieces.get(id as usize)?;
                    if byte_token(raw).is_some() {
                        return None;
                    }
                    let text = if replace {
                        raw.replace(WORD_MARKER, " ")
                    } else {
                        raw.to_string()
                    };
                    Some((text, false))
                };

                for (label, max_end, max_len) in [
                    ("unbounded", u32::MAX as usize, MAX_ENTRY_LEN),
                    ("len_3", u32::MAX as usize, 3),
                    ("len_0", u32::MAX as usize, 0),
                    ("end_20", 20, MAX_ENTRY_LEN),
                    ("end_0", 0, MAX_ENTRY_LEN),
                ] {
                    let table = PieceTable::build_with_limits(&hf, max_end, max_len)
                        .expect("e2 table build");
                    for id in 0..=special_id + 1 {
                        for skip in [false, true] {
                            let want_plain = expected_text(id).and_then(|(t, sp)| {
                                if (sp && skip) || t.is_empty() || t.ends_with('\u{FFFD}') {
                                    None
                                } else {
                                    Some(t)
                                }
                            });
                            assert_eq!(
                                table.plain_text(id, skip).map(str::to_string),
                                want_plain,
                                "plain_text replace={replace} strip={strip} {label} id={id} skip={skip}"
                            );
                            let want_render = hf.decode(&[id], skip).expect("hf single");
                            assert_eq!(
                                table.render(&[id], skip),
                                want_render,
                                "single render replace={replace} strip={strip} {label} id={id} skip={skip}"
                            );
                        }
                    }
                    let mut state =
                        0x517C_C1B7_2722_0A95u64 ^ ((replace as u64) << 1) ^ (strip as u64);
                    let id_bound = special_id + 2;
                    for round in 0..200 {
                        let len = 1 + (round % 7);
                        let ids: Vec<u32> = (0..len)
                            .map(|_| {
                                state = state
                                    .wrapping_mul(6_364_136_223_846_793_005)
                                    .wrapping_add(1_442_695_040_888_963_407);
                                ((state >> 33) as u32) % id_bound
                            })
                            .collect();
                        for skip in [false, true] {
                            assert_eq!(
                                table.render(&ids, skip),
                                hf.decode(&ids, skip).expect("hf seq"),
                                "seq replace={replace} strip={strip} {label} ids={ids:?} skip={skip}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn direct_byte_fallback_stream_matches_window_on_unseeded_seeded_and_strip_lone_space() {
        use crate::{
            huggingface::{rendered_ids, HuggingFaceTokenizer},
            sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer,
            traits::Tokenizer as TokenizerTrait,
        };

        for strip in [false, true] {
            let hf = synthetic(strip);
            let direct: Arc<dyn TokenizerTrait> =
                Arc::new(HuggingFaceTokenizer::from_tokenizer(hf.clone()));
            let window = ForwardingTokenizer::window_only(Arc::clone(&direct));

            for skip in [false, true] {
                let before = rendered_ids();
                let mut seq = Seq::new_with_options(Arc::clone(&direct), skip);
                let mut out = String::new();
                for &id in &[4u32, 5, 1, 6, 7, 999, 4, 5] {
                    seq.append_token_into(id, &mut out).expect("plain step");
                }
                out.push_str(&seq.finish().expect("plain finish"));
                assert_eq!(rendered_ids() - before, 0, "strip={strip} skip={skip}");
                assert!(seq.token_ids().is_empty());
                assert_eq!(out, hf.decode(&[4, 5, 1, 6, 7, 999, 4, 5], skip).unwrap());
            }

            let tricky_streams: &[&[u32]] = &[
                &[3, 4, 5],
                &[3, 8, 9, 10, 5],
                &[4, 3, 8, 9, 10, 5],
                &[4, 3, 15, 5],
                &[4, 3, 14, 14, 14, 14, 5],
                &[1, 1, 3, 1, 4, 3, 16, 5],
                &[8, 9, 10, 14, 14, 14, 14, 4, 5],
            ];
            for &ids in tricky_streams {
                for skip in [false, true] {
                    let mut sd = Seq::new_with_options(Arc::clone(&direct), skip);
                    let mut sw = Seq::new_with_options(Arc::clone(&window), skip);
                    assert!(sd.has_direct_stream());
                    assert!(!sw.has_direct_stream());
                    let mut bd = String::new();
                    let mut bw = String::new();
                    for &id in ids {
                        bd.clear();
                        bw.clear();
                        let ad = sd.append_token_into(id, &mut bd).unwrap();
                        let aw = sw.append_token_into(id, &mut bw).unwrap();
                        assert_eq!(
                            (ad, &bd),
                            (aw, &bw),
                            "strip={strip} skip={skip} ids={ids:?}"
                        );
                        assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                    }
                    assert_eq!(sd.finish().unwrap(), sw.finish().unwrap());
                    assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                }
            }

            let seeds: Vec<(Vec<u32>, bool, bool)> = vec![
                (vec![], true, true),
                (vec![4], true, true),
                (vec![4, 5, 6, 7, 4, 5, 6, 7], true, true),
                (vec![4; 1_000], true, true),
                (vec![1; 1_000], true, false), // kept SPECIAL_PLAIN when !skip; all-skipped when skip
                (vec![4, 8], false, false),    // BYTE tail declined by seeded_plain_tail
                (vec![4, 8, 9], false, false), // BYTE tail declined by seeded_plain_tail
                (vec![4, 16], false, false), // TEXT_ODD (U+FFFD) tail declined by seeded_plain_tail
                (vec![4, 14, 14, 14, 14], false, false), // BYTE tail declined by seeded_plain_tail
                (vec![3], true, true),       // lone marker TEXT_PLAIN
            ];
            let tail = [10u32, 4, 5, 1, 8, 9, 10, 4, 3, 14, 14, 14, 14, 5];
            for (seed, direct_keep, direct_skip) in &seeds {
                for skip in [false, true] {
                    let expect_direct = if skip { *direct_skip } else { *direct_keep };
                    let mut sd0 =
                        Seq::with_tokens_and_options(Arc::clone(&direct), seed.clone(), skip);
                    let mut sw0 =
                        Seq::with_tokens_and_options(Arc::clone(&window), seed.clone(), skip);
                    assert_eq!(sd0.has_direct_stream(), expect_direct);
                    assert!(!sw0.has_direct_stream());
                    assert_eq!(sd0.finish().unwrap(), sw0.finish().unwrap());
                    assert_eq!(sd0.finish().unwrap(), "");

                    let mut sd =
                        Seq::with_tokens_and_options(Arc::clone(&direct), seed.clone(), skip);
                    let mut sw =
                        Seq::with_tokens_and_options(Arc::clone(&window), seed.clone(), skip);
                    assert_eq!(sd.has_direct_stream(), expect_direct);
                    assert!(!sw.has_direct_stream());
                    for &id in &tail {
                        assert_eq!(
                            sd.append_token(id).unwrap(),
                            sw.append_token(id).unwrap(),
                            "strip={strip} skip={skip} seed_len={} id={id}",
                            seed.len()
                        );
                        assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                    }
                    assert_eq!(sd.finish().unwrap(), sw.finish().unwrap());
                    assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());

                    let mut sw_reuse = Seq::new_with_options(Arc::clone(&window), skip);
                    for &id in &[4u32, 8, 9, 10, 5] {
                        assert_eq!(
                            sd.append_token(id).unwrap(),
                            sw_reuse.append_token(id).unwrap()
                        );
                    }
                    assert_eq!(sd.finish().unwrap(), sw_reuse.finish().unwrap());

                    sd.clear();
                    sw_reuse.clear();
                    for &id in &[3u32, 4, 1, 5] {
                        assert_eq!(
                            sd.append_token(id).unwrap(),
                            sw_reuse.append_token(id).unwrap()
                        );
                    }
                    assert_eq!(sd.finish().unwrap(), sw_reuse.finish().unwrap());
                }
            }
        }
    }

    #[test]
    fn cached_tokenizer_and_stop_modes_use_direct_byte_fallback_stream() {
        use crate::{
            cache::{CacheConfig, CachedTokenizer},
            huggingface::{rendered_ids, HuggingFaceTokenizer},
            sequence::Sequence as Seq,
            stop::{StopSequenceConfig, StopSequenceDecoder},
            token_text::tests::ForwardingTokenizer,
            traits::Tokenizer as TokenizerTrait,
            SequenceDecoderOutput,
        };

        let hf = synthetic(true);
        let base: Arc<dyn TokenizerTrait> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        let cached1: Arc<dyn TokenizerTrait> = Arc::new(CachedTokenizer::new(
            Arc::clone(&base),
            CacheConfig::default(),
        ));
        let cached2: Arc<dyn TokenizerTrait> = Arc::new(CachedTokenizer::new(
            Arc::clone(&cached1),
            CacheConfig::default(),
        ));
        let window = ForwardingTokenizer::window_only(Arc::clone(&base));

        for tok in [&cached1, &cached2] {
            let before = rendered_ids();
            let mut seq = Seq::new_with_options(Arc::clone(tok), true);
            let mut out = String::new();
            for &id in &[4u32, 1, 5, 2, 6, 7, 999] {
                seq.append_token_into(id, &mut out).unwrap();
            }
            out.push_str(&seq.finish().unwrap());
            assert_eq!(rendered_ids() - before, 0);
            assert_eq!(out, "hello worldhello");
        }

        let mut state = 0xD1B5_4A32_D192_ED03u64;
        for round in 0..200 {
            let ids = random_ids(&mut state, 1 + (round % 18));
            for skip in [false, true] {
                for eager in [false, true] {
                    let cfg = StopSequenceConfig::default().with_stop_sequence("world");
                    let mut dd = if eager {
                        StopSequenceDecoder::for_stop_matching(
                            Arc::clone(&cached1),
                            cfg.clone(),
                            skip,
                        )
                    } else {
                        StopSequenceDecoder::new(Arc::clone(&cached1), cfg.clone(), skip)
                    };
                    let mut dw = if eager {
                        StopSequenceDecoder::for_stop_matching(Arc::clone(&window), cfg, skip)
                    } else {
                        StopSequenceDecoder::new(Arc::clone(&window), cfg, skip)
                    };
                    for &id in &ids {
                        let od = dd.process_token(id).unwrap();
                        let ow = dw.process_token(id).unwrap();
                        assert_eq!(
                            format!("{od:?}"),
                            format!("{ow:?}"),
                            "round={round} skip={skip} eager={eager} ids={ids:?}"
                        );
                        if matches!(
                            od,
                            SequenceDecoderOutput::Stopped
                                | SequenceDecoderOutput::StoppedWithText(_)
                        ) {
                            break;
                        }
                    }
                    let fd = dd.finish().unwrap();
                    let fw = dw.finish().unwrap();
                    assert_eq!(format!("{fd:?}"), format!("{fw:?}"));
                    assert_eq!(dd.prefix_mismatches(), dw.prefix_mismatches());
                }
            }
        }
    }

    #[test]
    fn seeded_stream_bounds_memory_and_routes_byte_tails_to_window() {
        use crate::{
            huggingface::{rendered_ids, HuggingFaceTokenizer},
            sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer,
            traits::Tokenizer as TokenizerTrait,
        };

        assert_eq!(size_of::<ByteFallbackStream>(), 48);
        for strip in [false, true] {
            let hf = HuggingFaceTokenizer::from_tokenizer(synthetic(strip));
            let table = Arc::clone(hf.byte_fallback_pieces().expect("piece table"));
            let direct: Arc<dyn TokenizerTrait> = Arc::new(hf);
            let window = ForwardingTokenizer::window_only(Arc::clone(&direct));

            let mut plain_100k = vec![4u32; 99_996];
            plain_100k.extend([5, 1, 2, 999]);
            let mut raw =
                ByteFallbackStream::new(Arc::clone(&table), Arc::clone(&direct), true, false, None);
            raw.seed(&plain_100k).expect("plain tail seeds direct");
            assert_eq!(raw.state, STREAM_FAST);
            assert!(raw.window.is_none());
            let mut out = String::new();
            for i in 0..33 {
                raw.step_into(if i % 2 == 0 { 4 } else { 5 }, &mut out)
                    .unwrap();
            }
            assert!(raw.window.is_none());

            let before = rendered_ids();
            let mut seq = Seq::with_tokens_and_options(Arc::clone(&direct), plain_100k, true);
            out.clear();
            for i in 0..33 {
                seq.append_token_into(if i % 2 == 0 { 4 } else { 5 }, &mut out)
                    .unwrap();
            }
            assert_eq!(rendered_ids() - before, 0);
            assert!(!out.is_empty());

            let valid_17: Vec<u32> = [8u32, 9, 10]
                .into_iter()
                .cycle()
                .take(15)
                .chain([8, 9])
                .collect();
            let invalid_17 = vec![14u32; 17];
            let deep_skip: Vec<u32> = std::iter::once(4)
                .chain(std::iter::repeat_n(1u32, 17))
                .collect();
            let non_plain_tails: Vec<Vec<u32>> = vec![
                vec![8],
                vec![4, 8, 9],
                [vec![4, 5], valid_17].concat(),
                [vec![4, 5], invalid_17].concat(),
                vec![4, 16],
                vec![1, 2, 1],
                deep_skip,
            ];
            for seed in non_plain_tails {
                let mut s = ByteFallbackStream::new(
                    Arc::clone(&table),
                    Arc::clone(&direct),
                    true,
                    false,
                    None,
                );
                assert!(s.seed(&seed).is_err(), "non-plain tail must fall to window");
                assert!(s.window.is_none());

                let before = rendered_ids();
                let mut sd = Seq::with_tokens_and_options(Arc::clone(&direct), seed.clone(), true);
                let mut sw = Seq::with_tokens_and_options(Arc::clone(&window), seed, true);
                for &id in &[10u32, 4, 5] {
                    assert_eq!(sd.append_token(id).unwrap(), sw.append_token(id).unwrap());
                }
                assert_eq!(sd.finish().unwrap(), sw.finish().unwrap());
                assert!(rendered_ids() > before, "byte-tail seed took window road");
            }
        }
    }

    #[test]
    fn seeded_plain_tail_preserves_leading_space_under_strip_and_empty_seed_strips_it() {
        use crate::{
            huggingface::{rendered_ids, HuggingFaceTokenizer},
            sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer,
            traits::Tokenizer as TokenizerTrait,
        };

        let hf = HuggingFaceTokenizer::from_tokenizer(synthetic(true));
        let table = Arc::clone(hf.byte_fallback_pieces().expect("piece table"));
        let direct: Arc<dyn TokenizerTrait> = Arc::new(hf);
        let window = ForwardingTokenizer::window_only(Arc::clone(&direct));

        for skip in [false, true] {
            let mut raw = ByteFallbackStream::new(
                Arc::clone(&table),
                Arc::clone(&direct),
                skip,
                false,
                Some(4),
            );
            assert_eq!(raw.state, STREAM_FAST);
            assert!(raw.window.is_none());
            let mut raw_out = String::new();
            assert!(raw.step_into(5, &mut raw_out).unwrap());
            assert_eq!(raw_out, " world");
            assert!(raw.window.is_none());

            let before = rendered_ids();
            let mut sd = Seq::with_tokens_and_options(Arc::clone(&direct), vec![4], skip);
            let mut sw = Seq::with_tokens_and_options(Arc::clone(&window), vec![4], skip);
            let mut d_out = String::new();
            let mut w_out = String::new();
            assert!(sd.append_token_into(5, &mut d_out).unwrap());
            assert_eq!(rendered_ids() - before, 0);
            assert!(sw.append_token_into(5, &mut w_out).unwrap());
            assert_eq!(d_out, " world");
            assert_eq!(d_out, w_out);

            let mut empty_raw =
                ByteFallbackStream::new(Arc::clone(&table), Arc::clone(&direct), skip, false, None);
            assert_eq!(empty_raw.state, STREAM_EMPTY);
            let mut empty_raw_out = String::new();
            assert!(empty_raw.step_into(5, &mut empty_raw_out).unwrap());
            assert_eq!(empty_raw_out, "world");
            assert_eq!(empty_raw.state, STREAM_FAST);
            assert!(empty_raw.window.is_none());

            let before_empty = rendered_ids();
            let mut ed = Seq::with_tokens_and_options(Arc::clone(&direct), Vec::new(), skip);
            let mut ew = Seq::with_tokens_and_options(Arc::clone(&window), Vec::new(), skip);
            let mut ed_out = String::new();
            let mut ew_out = String::new();
            assert!(ed.append_token_into(5, &mut ed_out).unwrap());
            assert_eq!(rendered_ids() - before_empty, 0);
            assert!(ew.append_token_into(5, &mut ew_out).unwrap());
            assert_eq!(ed_out, "world");
            assert_eq!(ed_out, ew_out);
        }
    }

    #[test]
    fn seeded_trailing_skip_boundary_takes_fast_at_sixteen_and_window_at_seventeen() {
        use crate::{
            huggingface::{rendered_ids, HuggingFaceTokenizer},
            sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer,
            traits::Tokenizer as TokenizerTrait,
        };

        let hf = HuggingFaceTokenizer::from_tokenizer(synthetic(true));
        let table = Arc::clone(hf.byte_fallback_pieces().expect("piece table"));
        let direct: Arc<dyn TokenizerTrait> = Arc::new(hf);
        let window = ForwardingTokenizer::window_only(Arc::clone(&direct));

        let seed_16: Vec<u32> = std::iter::once(4)
            .chain(std::iter::repeat_n(1, 16))
            .collect();
        assert_eq!(table.seeded_plain_tail(&seed_16, true), Some(4));
        let mut raw_16 =
            ByteFallbackStream::new(Arc::clone(&table), Arc::clone(&direct), true, false, None);
        raw_16
            .seed(&seed_16)
            .expect("16 trailing skipped tokens enter STREAM_FAST");
        assert_eq!(raw_16.state, STREAM_FAST);
        assert!(raw_16.window.is_none());

        let before_16 = rendered_ids();
        let mut sd_16 = Seq::with_tokens_and_options(Arc::clone(&direct), seed_16.clone(), true);
        let mut sw_16 = Seq::with_tokens_and_options(Arc::clone(&window), seed_16, true);
        let mut d16 = String::new();
        let mut w16 = String::new();
        assert!(sd_16.append_token_into(5, &mut d16).unwrap());
        assert_eq!(rendered_ids() - before_16, 0);
        assert!(sw_16.append_token_into(5, &mut w16).unwrap());
        assert_eq!(d16, " world");
        assert_eq!(d16, w16);

        let seed_17: Vec<u32> = std::iter::once(4)
            .chain(std::iter::repeat_n(1, 17))
            .collect();
        assert_eq!(table.seeded_plain_tail(&seed_17, true), None);
        let mut raw_17 =
            ByteFallbackStream::new(Arc::clone(&table), Arc::clone(&direct), true, false, None);
        assert!(raw_17.seed(&seed_17).is_err());
        assert!(raw_17.window.is_none());

        let before_17 = rendered_ids();
        let mut sd_17 = Seq::with_tokens_and_options(Arc::clone(&direct), seed_17.clone(), true);
        let mut sw_17 = Seq::with_tokens_and_options(Arc::clone(&window), seed_17, true);
        let mut d17 = String::new();
        let mut w17 = String::new();
        assert!(sd_17.append_token_into(5, &mut d17).unwrap());
        assert!(rendered_ids() > before_17);
        assert!(sw_17.append_token_into(5, &mut w17).unwrap());
        assert_eq!(d17, " world");
        assert_eq!(d17, w17);
    }

    #[test]
    fn strip_lone_space_empty_piece_and_adversarial_vocab_classes_match_window() {
        use crate::{
            huggingface::HuggingFaceTokenizer,
            sequence::Sequence as Seq,
            stop::{StopSequenceConfig, StopSequenceDecoder},
            token_text::tests::ForwardingTokenizer,
            traits::Tokenizer as TokenizerTrait,
            SequenceDecoderOutput,
        };

        let build_adv = |strip: bool| -> Arc<dyn TokenizerTrait> {
            let pieces = [
                "<unk>",
                "<s>",
                "</s>",
                "x",
                "\u{2581}hello",
                "\u{2581}world",
                " ",
                "\u{2581}",
                "  ",
                "\u{2581}\u{2581}",
                "\u{2581} ",
                "",
                "<empty_sp>",
                "\u{2581}x\u{FFFD}",
                "\u{FFFD}",
                "<bad\u{FFFD}>",
                "<0x20>",
                "<0x41>",
                "<0xE6>",
                "<0x97>",
                "<0xA5>",
                "<0xFF>",
                "<0xff>",
                "<0x42>",
            ];
            let mut vocab = Vocab::default();
            for (id, p) in pieces.iter().enumerate() {
                vocab.insert((*p).to_string(), id as u32);
            }
            let model = BPE::builder()
                .vocab_and_merges(vocab, Merges::new())
                .byte_fallback(true)
                .unk_token("<unk>".into())
                .build()
                .expect("model");
            let mut hf = HfTokenizer::new(model);
            let mut chain: Vec<DecoderWrapper> = vec![
                Replace::new("\u{2581}", " ").expect("replace").into(),
                ByteFallback::new().into(),
                Fuse::new().into(),
            ];
            if strip {
                chain.push(Strip::new(' ', 1, 0).into());
            }
            hf.with_decoder(Some(Sequence::new(chain)));
            hf.add_special_tokens([
                AddedToken::from("<s>", true),
                AddedToken::from("</s>", true),
                AddedToken::from("<bad\u{FFFD}>", true),
                AddedToken::from("<0x42>", true),
                AddedToken::from("", true),
            ])
            .expect("specials");
            let _ = hf.add_tokens([
                AddedToken::from("x", false),
                AddedToken::from("\u{2581}", false),
            ]);
            Arc::new(HuggingFaceTokenizer::from_tokenizer(hf))
        };

        let direct = build_adv(true);
        assert!(
            !direct
                .as_any()
                .downcast_ref::<HuggingFaceTokenizer>()
                .expect("hf")
                .byte_fallback_pieces()
                .expect("pieces")
                .supports_direct_stream(),
            "build_adv trips both eligibility guards and stays on the window road"
        );
        let window = ForwardingTokenizer::window_only(Arc::clone(&direct));
        let empty_after_space = [3u32, 7, 11, 21, 21, 21, 21, 18];
        let mut sd = Seq::new_with_options(Arc::clone(&direct), true);
        let mut sw = Seq::new_with_options(Arc::clone(&window), true);
        let mut d_all = String::new();
        let mut w_all = String::new();
        for &id in &empty_after_space {
            let ds = sd.append_token(id).unwrap();
            let ws = sw.append_token(id).unwrap();
            assert_eq!(ds, ws, "step mismatch on id={id}");
            d_all.push_str(&ds);
            w_all.push_str(&ws);
        }
        d_all.push_str(&sd.finish().unwrap());
        w_all.push_str(&sw.finish().unwrap());
        assert_eq!(d_all, "x \u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}");
        assert_eq!(d_all, w_all);
        assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());

        let mut long_empty_after_space = vec![3u32, 7, 11];
        long_empty_after_space.extend(std::iter::repeat_n(21u32, 20));
        long_empty_after_space.push(18);
        let mut dec =
            StopSequenceDecoder::new(Arc::clone(&direct), StopSequenceConfig::default(), true);
        let mut peak = 0usize;
        let mut dec_out = String::new();
        for &id in &long_empty_after_space {
            if let SequenceDecoderOutput::Text(t) = dec.process_token(id).unwrap() {
                dec_out.push_str(&t);
            }
            peak = peak.max(dec.sequence_window_len());
        }
        if let SequenceDecoderOutput::Text(t) = dec.finish().unwrap() {
            dec_out.push_str(&t);
        }
        assert!(peak > 0 && peak <= 16, "live window peak={peak}");
        assert_eq!(dec_out, format!("x {}", "\u{FFFD}".repeat(21)));

        let guarded_cases: Vec<(Vec<u32>, Vec<u32>)> = vec![
            (vec![], vec![21, 7, 11, 21, 21, 21, 21, 18]),
            (vec![21, 7], vec![11, 21, 21, 21, 21, 18]),
            (vec![], vec![3, 7, 23, 22, 21, 21, 18]),
            (vec![], vec![8, 9, 10, 12, 6, 7, 11, 16, 17]),
            (vec![], vec![18, 19, 20, 22, 21, 11, 15, 999]),
        ];
        for strip in [false, true] {
            let d_tok = build_adv(strip);
            let w_tok = ForwardingTokenizer::window_only(Arc::clone(&d_tok));
            for skip in [false, true] {
                for (seed, tail) in &guarded_cases {
                    let mut sd = if seed.is_empty() {
                        Seq::new_with_options(Arc::clone(&d_tok), skip)
                    } else {
                        Seq::with_tokens_and_options(Arc::clone(&d_tok), seed.clone(), skip)
                    };
                    let mut sw = if seed.is_empty() {
                        Seq::new_with_options(Arc::clone(&w_tok), skip)
                    } else {
                        Seq::with_tokens_and_options(Arc::clone(&w_tok), seed.clone(), skip)
                    };
                    assert!(!sd.has_direct_stream());
                    assert!(!sw.has_direct_stream());
                    for &id in tail {
                        assert_eq!(
                            sd.append_token(id).unwrap(),
                            sw.append_token(id).unwrap(),
                            "guarded strip={strip} skip={skip} seed={seed:?} tail={tail:?} id={id}"
                        );
                        assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                    }
                    assert_eq!(sd.finish().unwrap(), sw.finish().unwrap());
                    assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                }
            }
        }

        let build_direct_odd = |strip: bool| -> HuggingFaceTokenizer {
            use tokenizers::models::unigram::Unigram;

            let pieces = [
                "<unk>",             // 0
                "<s>",               // 1 (special)
                "</s>",              // 2 (special)
                "x",                 // 3
                "\u{2581}hello",     // 4
                "\u{2581}world",     // 5
                " ",                 // 6 lone ASCII space
                "\u{2581}",          // 7 lone marker space
                "  ",                // 8 doubled space
                "\u{2581}\u{2581}",  // 9 doubled marker
                "\u{2581} ",         // 10 marker + space
                "x",                 // 11 duplicate of id 3
                "\u{2581}",          // 12 duplicate of id 7
                "\u{2581}x\u{FFFD}", // 13
                "\u{FFFD}",          // 14
                "<bad\u{FFFD}>",     // 15 (special)
                "<0x20>",            // 16
                "<0x41>",            // 17
                "<0xE6>",            // 18
                "<0x97>",            // 19
                "<0xA5>",            // 20
                "<0xFF>",            // 21
                "<0xff>",            // 22
            ];
            let model = Unigram::from(
                pieces
                    .iter()
                    .enumerate()
                    .map(|(i, p)| ((*p).to_string(), -(i as f64) - 1.0))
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
            hf.with_decoder(Some(Sequence::new(chain)));
            hf.add_special_tokens([
                AddedToken::from("<s>", true),
                AddedToken::from("</s>", true),
                AddedToken::from("<bad\u{FFFD}>", true),
            ])
            .expect("specials");
            HuggingFaceTokenizer::from_tokenizer(hf)
        };

        let direct_cases: Vec<(Vec<u32>, Vec<u32>, bool)> = vec![
            (vec![], vec![3, 16, 21, 21, 21, 21, 18], true),
            (vec![], vec![3, 16, 7, 3], true),
            (vec![3], vec![16, 6, 3], true),
            (vec![], vec![8, 9, 10, 6, 7, 16, 17], true),
            (vec![], vec![3, 8, 18, 19, 20], true),
            (vec![], vec![3, 9, 21, 21, 21, 21, 18], true),
            (vec![], vec![3, 10, 18, 19, 20, 21], true),
            (vec![3, 9], vec![18, 19, 20], true),
            (vec![], vec![3, 11, 7, 12, 18, 19, 20, 11], true),
            (vec![], vec![11, 12, 21, 21, 21, 21, 18], true),
            (vec![], vec![3, 7, 18, 19, 20], true),
            (vec![], vec![3, 6, 21, 21, 21, 21, 18], true),
            (vec![], vec![3, 7, 18, 19, 20, 21], true),
            (vec![], vec![21, 7, 21, 21, 21, 21, 18], true),
            (vec![3, 7], vec![18, 19, 20], true),
            (vec![3, 7], vec![21, 21, 21, 21, 18], true),
            (vec![], vec![18, 19, 20, 22, 21, 15, 999], true),
            (vec![], vec![3, 7, 1, 21, 21, 21, 21, 18], true),
        ];
        for strip in [false, true] {
            let hf_tok = build_direct_odd(strip);
            let table = hf_tok.byte_fallback_pieces().expect("piece table");
            assert!(
                table.supports_direct_stream(),
                "direct odd fixture (strip={strip}) must reach ByteFallbackStream"
            );
            let d_tok: Arc<dyn TokenizerTrait> = Arc::new(hf_tok);
            assert_eq!(d_tok.id_to_token(3), d_tok.id_to_token(11));
            assert_eq!(d_tok.id_to_token(7), d_tok.id_to_token(12));
            let w_tok = ForwardingTokenizer::window_only(Arc::clone(&d_tok));
            for skip in [false, true] {
                for (seed, tail, expect_direct) in &direct_cases {
                    let mut sd = if seed.is_empty() {
                        Seq::new_with_options(Arc::clone(&d_tok), skip)
                    } else {
                        Seq::with_tokens_and_options(Arc::clone(&d_tok), seed.clone(), skip)
                    };
                    let mut sw = if seed.is_empty() {
                        Seq::new_with_options(Arc::clone(&w_tok), skip)
                    } else {
                        Seq::with_tokens_and_options(Arc::clone(&w_tok), seed.clone(), skip)
                    };
                    assert_eq!(
                        sd.has_direct_stream(),
                        *expect_direct,
                        "direct mode strip={strip} skip={skip} seed={seed:?} tail={tail:?}"
                    );
                    assert!(
                        !sw.has_direct_stream(),
                        "window mode strip={strip} skip={skip} seed={seed:?} tail={tail:?}"
                    );
                    for &id in tail {
                        assert_eq!(
                            sd.append_token(id).unwrap(),
                            sw.append_token(id).unwrap(),
                            "direct strip={strip} skip={skip} seed={seed:?} tail={tail:?} id={id}"
                        );
                        assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                    }
                    assert_eq!(sd.finish().unwrap(), sw.finish().unwrap());
                    assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                }
            }
        }
    }

    #[test]
    fn unboxed_byte_fallback_stream_preserves_mismatches_and_window_len_across_moves() {
        use crate::{huggingface::HuggingFaceTokenizer, traits::Tokenizer as TokenizerTrait};

        let hf = HuggingFaceTokenizer::from_tokenizer(synthetic(true));
        let table = Arc::clone(hf.byte_fallback_pieces().expect("piece table"));
        let tok: Arc<dyn TokenizerTrait> = Arc::new(hf);

        let mut stream = ByteFallbackStream::new(table, tok, true, false, None);
        let mut out = String::new();
        for &id in &[4u32, 8, 9, 10, 14] {
            let _ = stream.step_into(id, &mut out).unwrap();
        }
        assert!(stream.window_len() > 0);
        let _ = stream.step_into(18, &mut out).unwrap();
        assert_eq!(stream.prefix_mismatches(), 1);

        let moved = stream;
        assert_eq!(moved.prefix_mismatches(), 1);
        let mut boxed = Box::new(moved);
        assert_eq!(boxed.prefix_mismatches(), 1);
        let _ = boxed.step_into(14, &mut out).unwrap();
        assert!(boxed.window_len() > 0);
        boxed.reset();
        assert_eq!(boxed.prefix_mismatches(), 0);
        assert_eq!(boxed.window_len(), 0);
    }

    #[test]
    fn empty_piece_guard_alone_declines_direct_stream_and_matches_reviewers_case() {
        use crate::{
            huggingface::HuggingFaceTokenizer, sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer, traits::Tokenizer as TokenizerTrait,
        };

        let pieces = ["<unk>", "<s>", "x", "\u{2581}", "", "<0xE6>", "<0xFF>"];
        let mut vocab = Vocab::default();
        for (id, piece) in pieces.iter().enumerate() {
            vocab.insert((*piece).to_string(), id as u32);
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .byte_fallback(true)
            .unk_token("<unk>".into())
            .build()
            .expect("model");
        let mut hf = HfTokenizer::new(model);
        hf.with_decoder(Some(Sequence::new(vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
            Strip::new(' ', 1, 0).into(),
        ])));
        hf.add_special_tokens([AddedToken::from("<s>", true)])
            .expect("specials");
        let tok = HuggingFaceTokenizer::from_tokenizer(hf);
        let table = tok.byte_fallback_pieces().expect("piece table");
        assert!(table.has_empty_piece);
        assert!(!table.has_special_byte);
        assert!(!table.supports_direct_stream());

        let direct: Arc<dyn TokenizerTrait> = Arc::new(tok);
        let window = ForwardingTokenizer::window_only(Arc::clone(&direct));
        let ids = [2u32, 3, 4, 6, 6, 6, 6, 5]; // "x", "\u{2581}", "", <0xFF>x4, <0xE6>
        let mut sd = Seq::new_with_options(Arc::clone(&direct), true);
        let mut sw = Seq::new_with_options(Arc::clone(&window), true);
        let mut d_all = String::new();
        let mut w_all = String::new();
        for &id in &ids {
            let ds = sd.append_token(id).unwrap();
            let ws = sw.append_token(id).unwrap();
            assert_eq!(ds, ws);
            d_all.push_str(&ds);
            w_all.push_str(&ws);
        }
        d_all.push_str(&sd.finish().unwrap());
        w_all.push_str(&sw.finish().unwrap());
        assert_eq!(d_all, "x \u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}");
        assert_eq!(d_all, w_all);
        assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
    }

    #[test]
    fn special_byte_guard_alone_declines_direct_stream_and_matches_window() {
        use crate::{
            huggingface::HuggingFaceTokenizer, sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer, traits::Tokenizer as TokenizerTrait,
        };

        let pieces = ["<unk>", "<s>", "x", "\u{2581}", "<0xE6>", "<0xFF>"];
        let mut vocab = Vocab::default();
        for (id, piece) in pieces.iter().enumerate() {
            vocab.insert((*piece).to_string(), id as u32);
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .byte_fallback(true)
            .unk_token("<unk>".into())
            .build()
            .expect("model");
        let mut hf = HfTokenizer::new(model);
        hf.with_decoder(Some(Sequence::new(vec![
            Replace::new("\u{2581}", " ").expect("replace").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
            Strip::new(' ', 1, 0).into(),
        ])));
        hf.add_special_tokens([
            AddedToken::from("<s>", true),
            AddedToken::from("<0x42>", true),
        ])
        .expect("specials");
        let tok = HuggingFaceTokenizer::from_tokenizer(hf);
        let table = tok.byte_fallback_pieces().expect("piece table");
        assert!(!table.has_empty_piece);
        assert!(table.has_special_byte);
        assert!(!table.has_byte_alias);
        assert!(!table.supports_direct_stream());

        let direct: Arc<dyn TokenizerTrait> = Arc::new(tok);
        let window = ForwardingTokenizer::window_only(Arc::clone(&direct));
        let sp_byte_id = direct.token_to_id("<0x42>").expect("special byte id");
        for skip in [false, true] {
            for ids in [
                vec![2u32, sp_byte_id, 5, 2],
                vec![2u32, 3, sp_byte_id, 5, 4],
            ] {
                let mut sd = Seq::new_with_options(Arc::clone(&direct), skip);
                let mut sw = Seq::new_with_options(Arc::clone(&window), skip);
                for &id in &ids {
                    assert_eq!(sd.append_token(id).unwrap(), sw.append_token(id).unwrap());
                    assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                }
                assert_eq!(sd.finish().unwrap(), sw.finish().unwrap());
                assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
            }
        }
    }

    fn parse_wordlevel_duplicate_byte_id(byte_spelling: &str, want_id1: &str) -> HfTokenizer {
        assert!(
            byte_token(byte_spelling).is_some(),
            "test fixture spelling {byte_spelling:?} must parse as a byte token"
        );
        let raw = format!(
            r#"{{
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": {{
                    "type": "Sequence",
                    "decoders": [
                        {{"type": "Replace", "pattern": {{"String": "\u2581"}}, "content": " "}},
                        {{"type": "ByteFallback"}},
                        {{"type": "Fuse"}},
                        {{"type": "Strip", "content": " ", "start": 1, "stop": 0}}
                    ]
                }},
                "model": {{
                    "type": "WordLevel",
                    "vocab": {{
                        "<unk>": 0,
                        "{byte_spelling}": 1,
                        "x": 1,
                        "\u2581world": 2
                    }},
                    "unk_token": "<unk>"
                }}
            }}"#
        );
        // `WordLevel` deserializes `vocab` into a randomly seeded `AHashMap`, so which colliding
        // string wins `id_to_token(1)` varies across parses.
        const MAX_ATTEMPTS: usize = 256;
        for _ in 0..MAX_ATTEMPTS {
            let hf: HfTokenizer = raw.parse().expect("wordlevel tokenizer");
            if hf.id_to_token(1).as_deref() == Some(want_id1) {
                assert_eq!(hf.token_to_id(byte_spelling), Some(1));
                assert_eq!(hf.token_to_id("x"), Some(1));
                return hf;
            }
        }
        panic!(
            "WordLevel reverse lookup did not select {want_id1:?} for id 1 \
             (byte alias {byte_spelling:?}) within {MAX_ATTEMPTS} parses"
        );
    }

    #[test]
    fn wordlevel_duplicate_byte_id_declines_direct_stream_and_matches_window() {
        use crate::{
            huggingface::HuggingFaceTokenizer, sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer, traits::Tokenizer as TokenizerTrait,
        };

        for (byte_spelling, ascii_strip_world) in [
            ("<0x4A>", true),
            ("<0x4a>", true),
            ("<0x+4>", true),
            ("<0xAB>", false),
            ("<0xab>", false),
        ] {
            let hf = parse_wordlevel_duplicate_byte_id(byte_spelling, "x");
            let tok = HuggingFaceTokenizer::from_tokenizer(hf);
            let table = tok.byte_fallback_pieces().expect("piece table");
            assert!(!table.has_empty_piece, "{byte_spelling}");
            assert!(!table.has_special_byte, "{byte_spelling}");
            assert!(table.has_byte_alias, "{byte_spelling}");
            assert!(!table.supports_direct_stream(), "{byte_spelling}");

            let direct: Arc<dyn TokenizerTrait> = Arc::new(tok);
            let window = ForwardingTokenizer::window_only(Arc::clone(&direct));
            for skip in [false, true] {
                let mut sd = Seq::with_tokens_and_options(Arc::clone(&direct), vec![1], skip);
                let mut sw = Seq::with_tokens_and_options(Arc::clone(&window), vec![1], skip);
                assert!(!sd.has_direct_stream(), "{byte_spelling}");
                let d_next = sd.append_token(2).unwrap();
                let w_next = sw.append_token(2).unwrap();
                assert_eq!(d_next, w_next, "{byte_spelling}");
                if ascii_strip_world {
                    assert_eq!(d_next, "world", "{byte_spelling}");
                }
                assert_eq!(
                    sd.finish().unwrap(),
                    sw.finish().unwrap(),
                    "{byte_spelling}"
                );

                let mut su = Seq::new_with_options(Arc::clone(&direct), skip);
                let mut wu = Seq::new_with_options(Arc::clone(&window), skip);
                assert!(!su.has_direct_stream(), "{byte_spelling}");
                for id in [1u32, 2] {
                    assert_eq!(
                        su.append_token(id).unwrap(),
                        wu.append_token(id).unwrap(),
                        "{byte_spelling}"
                    );
                }
                assert_eq!(
                    su.finish().unwrap(),
                    wu.finish().unwrap(),
                    "{byte_spelling}"
                );
            }
        }
    }

    #[test]
    fn wordlevel_duplicate_byte_id_when_byte_wins_reverse_lookup_uses_direct_stream() {
        use crate::{
            huggingface::HuggingFaceTokenizer, sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer, traits::Tokenizer as TokenizerTrait,
        };

        for byte_spelling in ["<0x4A>", "<0x4a>", "<0x+4>", "<0xAB>", "<0xab>"] {
            let hf = parse_wordlevel_duplicate_byte_id(byte_spelling, byte_spelling);
            let tok = HuggingFaceTokenizer::from_tokenizer(hf);
            let table = tok.byte_fallback_pieces().expect("piece table");
            assert!(!table.has_empty_piece, "{byte_spelling}");
            assert!(!table.has_special_byte, "{byte_spelling}");
            assert!(!table.has_byte_alias, "{byte_spelling}");
            assert!(table.supports_direct_stream(), "{byte_spelling}");

            let direct: Arc<dyn TokenizerTrait> = Arc::new(tok);
            let window = ForwardingTokenizer::window_only(Arc::clone(&direct));
            for skip in [false, true] {
                for ids in [vec![1u32, 2], vec![2, 1, 2]] {
                    let mut su = Seq::new_with_options(Arc::clone(&direct), skip);
                    let mut wu = Seq::new_with_options(Arc::clone(&window), skip);
                    assert!(su.has_direct_stream(), "{byte_spelling}");
                    for &id in &ids {
                        assert_eq!(
                            su.append_token(id).unwrap(),
                            wu.append_token(id).unwrap(),
                            "{byte_spelling}"
                        );
                        assert_eq!(su.prefix_mismatches(), wu.prefix_mismatches());
                    }
                    assert_eq!(
                        su.finish().unwrap(),
                        wu.finish().unwrap(),
                        "{byte_spelling}"
                    );
                    assert_eq!(su.prefix_mismatches(), wu.prefix_mismatches());
                }

                let mut sp = Seq::with_tokens_and_options(Arc::clone(&direct), vec![2], skip);
                let mut wp = Seq::with_tokens_and_options(Arc::clone(&window), vec![2], skip);
                assert!(sp.has_direct_stream(), "{byte_spelling}");
                for id in [1u32, 2] {
                    assert_eq!(
                        sp.append_token(id).unwrap(),
                        wp.append_token(id).unwrap(),
                        "{byte_spelling}"
                    );
                    assert_eq!(sp.prefix_mismatches(), wp.prefix_mismatches());
                }
                assert_eq!(
                    sp.finish().unwrap(),
                    wp.finish().unwrap(),
                    "{byte_spelling}"
                );

                let mut sb = Seq::with_tokens_and_options(Arc::clone(&direct), vec![1], skip);
                let mut wb = Seq::with_tokens_and_options(Arc::clone(&window), vec![1], skip);
                assert!(!sb.has_direct_stream(), "{byte_spelling}");
                assert_eq!(
                    sb.append_token(2).unwrap(),
                    wb.append_token(2).unwrap(),
                    "{byte_spelling}"
                );
                assert_eq!(
                    sb.finish().unwrap(),
                    wb.finish().unwrap(),
                    "{byte_spelling}"
                );
            }
        }
    }

    #[test]
    fn piece_table_without_byte_values_fails_closed_on_direct_stream() {
        use crate::huggingface::HuggingFaceTokenizer;

        let native = synthetic(true);
        for table in [
            PieceTable::build(&native).expect("build"),
            PieceTable::build_with_max_id(&native, None, None).expect("build_with_max_id"),
            PieceTable::build_with_limits(&native, u32::MAX as usize, MAX_ENTRY_LEN)
                .expect("build_with_limits"),
        ] {
            assert!(table.has_byte_alias);
            assert!(!table.supports_direct_stream());
        }

        let shared = PieceTable::build(&native).expect("shared");
        let _keep_shared = Arc::clone(&shared);
        let after = shared.with_bytes(&[]);
        assert!(after.has_byte_alias);
        assert!(!after.supports_direct_stream());

        let tok = HuggingFaceTokenizer::from_tokenizer(native);
        let checked = tok.byte_fallback_pieces().expect("checked");
        assert!(!checked.has_byte_alias);
        assert!(checked.supports_direct_stream());
    }

    #[test]
    fn wordlevel_dual_byte_id_checks_byte_value_equality_against_finalized_table() {
        use crate::{
            huggingface::HuggingFaceTokenizer, sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer, traits::Tokenizer as TokenizerTrait,
        };

        // WordLevel mapping both "<0x41>" and "<0xFF>" to id 1: `byte_fallback_values`
        // scans `0..9, a..f, A..F, +` so `<0xFF>` (`0xFF`) wins `byte_fallback_values[1]`.
        let raw = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": null,
            "post_processor": null,
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"},
                    {"type": "Strip", "content": " ", "start": 1, "stop": 0}
                ]
            },
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "<0x41>": 1,
                    "<0xFF>": 1,
                    "\u2581world": 2
                },
                "unk_token": "<unk>"
            }
        }"#;
        let parse_with_winner = |want: &str| -> HfTokenizer {
            for _ in 0..256 {
                let hf: HfTokenizer = raw.parse().expect("wordlevel tokenizer");
                if hf.id_to_token(1).as_deref() == Some(want) {
                    return hf;
                }
            }
            panic!("WordLevel reverse lookup did not select {want:?} within 256 parses");
        };

        let tok_mismatch = HuggingFaceTokenizer::from_tokenizer(parse_with_winner("<0x41>"));
        let table_mismatch = tok_mismatch.byte_fallback_pieces().expect("piece table");
        assert!(table_mismatch.has_byte_alias);
        assert!(!table_mismatch.supports_direct_stream());

        let tok_match = HuggingFaceTokenizer::from_tokenizer(parse_with_winner("<0xFF>"));
        let table_match = tok_match.byte_fallback_pieces().expect("piece table");
        assert!(!table_match.has_byte_alias);
        assert!(table_match.supports_direct_stream());

        for (tok, expect_direct) in [(tok_mismatch, false), (tok_match, true)] {
            let direct: Arc<dyn TokenizerTrait> = Arc::new(tok);
            let window = ForwardingTokenizer::window_only(Arc::clone(&direct));
            for skip in [false, true] {
                let mut sd = Seq::new_with_options(Arc::clone(&direct), skip);
                let mut sw = Seq::new_with_options(Arc::clone(&window), skip);
                assert_eq!(sd.has_direct_stream(), expect_direct);
                assert!(!sw.has_direct_stream());
                for id in [2u32, 1, 1, 1, 1, 2] {
                    assert_eq!(sd.append_token(id).unwrap(), sw.append_token(id).unwrap());
                    assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                }
                assert_eq!(sd.finish().unwrap(), sw.finish().unwrap());
            }
        }
    }

    #[test]
    fn finish_moves_step_text_clears_state_and_carries_mismatches() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::{
            huggingface::HuggingFaceTokenizer,
            sequence::Sequence as Seq,
            traits::{
                DecodeStep, Decoder, Encoder, Encoding, SpecialTokens, Tokenizer as TokTrait,
            },
        };

        struct ProbeTokenizer {
            inner: Arc<dyn TokTrait>,
            finish_calls: AtomicUsize,
            last_ptr: AtomicUsize,
        }
        impl Encoder for ProbeTokenizer {
            fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding> {
                self.inner.encode(input, add_special_tokens)
            }
            fn encode_batch(
                &self,
                inputs: &[&str],
                add_special_tokens: bool,
            ) -> Result<Vec<Encoding>> {
                self.inner.encode_batch(inputs, add_special_tokens)
            }
        }
        impl Decoder for ProbeTokenizer {
            fn decode(
                &self,
                token_ids: &[TokenIdType],
                skip_special_tokens: bool,
            ) -> Result<String> {
                self.inner.decode(token_ids, skip_special_tokens)
            }
            fn finish_decode(
                &self,
                token_ids: &mut Vec<TokenIdType>,
                cached_prefix: &mut String,
                prefix_index: &mut usize,
                _skip_special_tokens: bool,
            ) -> Result<DecodeStep> {
                self.finish_calls.fetch_add(1, Ordering::SeqCst);
                token_ids.clear();
                cached_prefix.clear();
                *prefix_index = 0;
                Ok(DecodeStep::default())
            }
            fn finish_unseeded_decode(
                &self,
                token_ids: &mut Vec<TokenIdType>,
                cached_prefix: &mut String,
                prefix_index: &mut usize,
                _skip_special_tokens: bool,
            ) -> Result<DecodeStep> {
                self.finish_calls.fetch_add(1, Ordering::SeqCst);
                token_ids.clear();
                cached_prefix.clear();
                *prefix_index = 0;
                let text = String::from("held-tail-buffer");
                self.last_ptr
                    .store(text.as_ptr() as usize, Ordering::SeqCst);
                Ok(DecodeStep {
                    text: Some(text),
                    prefix_mismatch: true,
                })
            }
        }
        impl TokTrait for ProbeTokenizer {
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
                self.inner.token_to_id(token)
            }
            fn id_to_token(&self, id: TokenIdType) -> Option<String> {
                self.inner.id_to_token(id)
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn get_special_tokens(&self) -> &SpecialTokens {
                self.inner.get_special_tokens()
            }
        }

        let hf = HuggingFaceTokenizer::from_tokenizer(synthetic(true));
        let table = Arc::clone(hf.byte_fallback_pieces().expect("piece table"));
        let inner: Arc<dyn TokTrait> = Arc::new(hf);

        let probe = Arc::new(ProbeTokenizer {
            inner: Arc::clone(&inner),
            finish_calls: AtomicUsize::new(0),
            last_ptr: AtomicUsize::new(0),
        });
        let probe_dyn: Arc<dyn TokTrait> = probe.clone();
        let mut unstepped = ByteFallbackStream::new(
            Arc::clone(&table),
            Arc::clone(&probe_dyn),
            true,
            false,
            None,
        );
        assert_eq!(unstepped.finish().unwrap(), "");
        assert_eq!(probe.finish_calls.load(Ordering::SeqCst), 0);
        unstepped.seed(&[4]).unwrap();
        assert_eq!(unstepped.finish().unwrap(), "");
        assert_eq!(probe.finish_calls.load(Ordering::SeqCst), 0);
        assert_eq!(unstepped.step(4).unwrap(), "hello");

        let mut stream = ByteFallbackStream::new(Arc::clone(&table), probe_dyn, true, false, None);
        assert_eq!(stream.step(14).unwrap(), "");
        let flushed = stream.finish().unwrap();
        assert_eq!(flushed, "held-tail-buffer");
        assert_eq!(
            flushed.as_ptr() as usize,
            probe.last_ptr.load(Ordering::SeqCst),
            "finish() must move step.into_text() without copying into a second String"
        );
        assert_eq!(probe.finish_calls.load(Ordering::SeqCst), 1);
        assert_eq!(stream.prefix_mismatches(), 1);
        assert_eq!(stream.finish().unwrap(), "");
        assert_eq!(probe.finish_calls.load(Ordering::SeqCst), 1);
        assert_eq!(stream.prefix_mismatches(), 1);
        assert_eq!(stream.step(4).unwrap(), "hello");
        stream.reset();
        assert_eq!(stream.prefix_mismatches(), 0);

        let mut seeded_seq = Seq::with_tokens_and_options(Arc::clone(&inner), vec![4], true);
        assert!(seeded_seq.has_direct_stream());
        assert_eq!(seeded_seq.finish().unwrap(), "");
        assert_eq!(seeded_seq.append_token(4).unwrap(), "hello");
    }

    #[test]
    fn valid_byte_run_property_matches_window_and_kills_run_mutants() {
        use crate::{
            huggingface::HuggingFaceTokenizer, sequence::Sequence as Seq,
            token_text::tests::ForwardingTokenizer, traits::Tokenizer as TokTrait,
        };

        let make_vocab = |strip: bool,
                          base_id: u32,
                          shuffle: bool,
                          skip_byte: Option<u8>|
         -> (Arc<dyn TokTrait>, [u32; 256]) {
            let mut vocab = Vocab::default();
            vocab.insert("<unk>".into(), 0);
            vocab.insert("<s>".into(), 1);
            vocab.insert("\u{2581}hello".into(), 2);
            vocab.insert("\u{2581}world".into(), 3);
            vocab.insert("\u{2581}".into(), 4);
            vocab.insert("\u{2581}end".into(), 451);
            let mut bids = [0u32; 256];
            for b in 0..=255u8 {
                if skip_byte == Some(b) {
                    continue;
                }
                let id = base_id + u32::from(if shuffle { b.wrapping_mul(17) } else { b });
                vocab.insert(format!("<0x{b:02X}>"), id);
                bids[usize::from(b)] = id;
            }
            let model = BPE::builder()
                .vocab_and_merges(vocab, Merges::new())
                .byte_fallback(true)
                .unk_token("<unk>".into())
                .build()
                .expect("bpe");
            let mut hf = HfTokenizer::new(model);
            let _ = hf.add_special_tokens([AddedToken::from("<s>", true)]);
            let mut decs: Vec<DecoderWrapper> = vec![
                Replace::new("\u{2581}", " ").expect("r").into(),
                ByteFallback::new().into(),
                Fuse::new().into(),
            ];
            if strip {
                decs.push(Strip::new(' ', 1, 0).into());
            }
            hf.with_decoder(Some(Sequence::new(decs)));
            (Arc::new(HuggingFaceTokenizer::from_tokenizer(hf)), bids)
        };

        let check_stream = |dir: &Arc<dyn TokTrait>,
                            win: &Arc<dyn TokTrait>,
                            ids: &[u32],
                            strip: bool,
                            skip: bool,
                            eager: bool,
                            seed: Option<u32>| {
            let (mut sd, mut sw) = match (seed, eager) {
                (Some(s), _) => (
                    Seq::with_tokens_and_options(Arc::clone(dir), vec![s], skip),
                    Seq::with_tokens_and_options(Arc::clone(win), vec![s], skip),
                ),
                (None, true) => (
                    Seq::for_stop_matching(Arc::clone(dir), skip),
                    Seq::for_stop_matching(Arc::clone(win), skip),
                ),
                (None, false) => (
                    Seq::new_with_options(Arc::clone(dir), skip),
                    Seq::new_with_options(Arc::clone(win), skip),
                ),
            };
            let (mut od, mut ow, mut full_d) = (String::new(), String::new(), String::new());
            for &id in ids {
                od.clear();
                ow.clear();
                let ad = if seed.is_some() {
                    let s = sd.append_token(id).unwrap();
                    od.push_str(&s);
                    !s.is_empty()
                } else {
                    sd.append_token_into(id, &mut od).unwrap()
                };
                let aw = if seed.is_some() {
                    let s = sw.append_token(id).unwrap();
                    ow.push_str(&s);
                    !s.is_empty()
                } else {
                    sw.append_token_into(id, &mut ow).unwrap()
                };
                assert_eq!(
                    (ad, &od),
                    (aw, &ow),
                    "id={id} ids={ids:?} skip={skip} eager={eager}"
                );
                assert_eq!(sd.prefix_mismatches(), sw.prefix_mismatches());
                full_d.push_str(&od);
            }
            let (fd, fw) = (sd.finish().unwrap(), sw.finish().unwrap());
            assert_eq!(fd, fw, "finish ids={ids:?} skip={skip}");
            full_d.push_str(&fd);
            if seed.is_none()
                && !strip
                && ids.iter().all(|&i| i < 261)
                && sd.prefix_mismatches() == 0
                && ids.last().is_some_and(|&i| i == 2 || i == 3)
            {
                assert_eq!(full_d, dir.decode(ids, skip).unwrap(), "whole ids={ids:?}");
            }
        };

        for (strip, base_id, shuffle, skip_byte) in [
            (true, 5u32, false, None),
            (false, 5, false, None),
            (true, 5, true, None),
            (true, 42, false, None),
            (true, 42, false, Some(0x42u8)),
        ] {
            let (dir, b) = make_vocab(strip, base_id, shuffle, skip_byte);
            let win = ForwardingTokenizer::window_only(Arc::clone(&dir));
            let enc = |xs: &[u8]| xs.iter().map(|&x| b[usize::from(x)]).collect::<Vec<_>>();
            // Direct mutant killers: 4B emoji, cont, overlong, surrogate, FFFD, cut runs, reset.
            let mut fixed: Vec<Vec<u32>> = vec![
                [vec![2], enc(b"\xF0\x9F\x98\x80"), vec![3]].concat(),
                [vec![2], enc(&[0x80]), vec![3]].concat(),
                enc(&[0x80]),
                enc(&[0xC0, 0xAF, 0x41]),
                enc(&[0xE0, 0x80, 0xAF, 0x41]),
                enc(&[0xF0, 0x80, 0x80, 0xAF]),
                enc(&[0xED, 0xA0, 0x80, 0x41]),
                enc(&[0xF4, 0x90, 0x80, 0x80]),
                [vec![2], enc(&[0xEF, 0xBF, 0xBD]), vec![3]].concat(),
                [
                    vec![2],
                    enc("日".as_bytes()),
                    vec![3],
                    enc(&[0xFF]),
                    vec![2],
                ]
                .concat(),
                [vec![451], enc("日".as_bytes()), enc(&[0xFF]), vec![2]].concat(),
                [enc("é日😀".as_bytes()), enc(&[0xFF]), vec![3]].concat(),
                [enc("日".as_bytes()), enc(&[0xFF, 0xE6])].concat(),
                enc("日".as_bytes()),
                [vec![2], enc(&[0x20, 0x41]), vec![3]].concat(),
            ];
            for seq in [
                &[0xC3u8, 0xA9][..],
                &[0xE6, 0x97, 0xA5],
                &[0xF0, 0x9F, 0x98, 0x80],
            ] {
                for cut in 1..seq.len() {
                    fixed.push([enc(&seq[..cut]), vec![2]].concat());
                    fixed.push([vec![2], enc(&seq[..cut]), vec![1, 3]].concat());
                }
            }
            for ids in &fixed {
                for skip in [false, true] {
                    check_stream(&dir, &win, ids, strip, skip, false, None);
                    check_stream(&dir, &win, ids, strip, skip, true, None);
                    check_stream(&dir, &win, ids, strip, skip, false, Some(2));
                }
            }
            // Pin contiguous tables take STREAM_RUN (0 window tokens) and shuffled stays on window.
            let mut s_in = Seq::new_with_options(Arc::clone(&dir), true);
            let mut out = String::new();
            let probe = if shuffle {
                enc(&[0xE6])
            } else {
                enc(b"\xF0\x9F\x98\x80")
            };
            for id in probe {
                let _ = s_in.append_token_into(id, &mut out).unwrap();
            }
            if shuffle {
                assert!(
                    s_in.window_len() > 0,
                    "non-contiguous table must stay on window"
                );
            } else {
                assert_eq!(out, "😀");
                assert_eq!(s_in.window_len(), 0);
                let edges: &[(&[u8], bool)] = &[
                    (&[0xC1], false),
                    (&[0xC2], true),
                    (&[0xF4], true),
                    (&[0xF5], false),
                    (&[0xE0, 0x9F], false),
                    (&[0xE0, 0xA0], true),
                    (&[0xED, 0x9F], true),
                    (&[0xED, 0xA0], false),
                    (&[0xF0, 0x8F], false),
                    (&[0xF0, 0x90], true),
                    (&[0xF4, 0x8F], true),
                    (&[0xF4, 0x90], false),
                ];
                for &(bytes, expect_inline) in edges {
                    let mut s = Seq::new_with_options(Arc::clone(&dir), true);
                    let mut o = String::new();
                    for id in enc(bytes) {
                        let _ = s.append_token_into(id, &mut o).unwrap();
                    }
                    assert_eq!(s.window_len() == 0, expect_inline, "edge {bytes:02X?}");
                }
                // Special token mid-run stays inline when skipped, spills when kept on pending.
                for skip in [true, false] {
                    let mut sd = Seq::new_with_options(Arc::clone(&dir), skip);
                    let mut sw = Seq::new_with_options(Arc::clone(&win), skip);
                    let (mut od, mut ow) = (String::new(), String::new());
                    for &id in &[b[0xC3], b[0xA9], 1] {
                        od.clear();
                        ow.clear();
                        let ad = sd.append_token_into(id, &mut od).unwrap();
                        let aw = sw.append_token_into(id, &mut ow).unwrap();
                        assert_eq!((ad, &od), (aw, &ow), "mid-run special skip={skip}");
                    }
                    if skip {
                        assert_eq!(sd.window_len(), 0);
                    } else {
                        assert_eq!(od, "<s>");
                        let mut sp = Seq::new_with_options(Arc::clone(&dir), false);
                        od.clear();
                        let _ = sp.append_token_into(b[0xE6], &mut od).unwrap();
                        let _ = sp.append_token_into(1, &mut od).unwrap();
                        assert_eq!(od, "\u{FFFD}<s>");
                    }
                }
            }

            // Seeded property sweep over mixed valid/cut/invalid/special/absent streams.
            let pool: Vec<Vec<u32>> = vec![
                vec![1],
                vec![2],
                vec![3],
                vec![4],
                vec![299],
                enc(&[0x20]),
                enc(&[0x41]),
                enc(&[0x80]),
                enc(&[0xFF]),
                enc(&[0xC3, 0xA9]),
                enc(&[0xE6, 0x97, 0xA5]),
                enc(&[0xF0, 0x9F, 0x98, 0x80]),
                enc(&[0xE0, 0x80, 0xAF]),
                enc(&[0xED, 0xA0, 0x80]),
                enc(&[0xEF, 0xBF, 0xBD]),
            ];
            let mut rng = 0x9E37_79B9_7F4A_7C15u64 ^ u64::from(strip) ^ (u64::from(shuffle) << 1);
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng
            };
            let mut ids = Vec::with_capacity(20);
            for i in 0..400usize {
                ids.clear();
                for _ in 0..1 + (next() as usize % 5) {
                    let p = &pool[next() as usize % pool.len()];
                    let take = if (next() & 3) == 0 {
                        1 + (next() as usize % p.len())
                    } else {
                        p.len()
                    };
                    ids.extend_from_slice(&p[..take]);
                }
                check_stream(
                    &dir,
                    &win,
                    &ids,
                    strip,
                    (i & 1) == 0,
                    (i & 2) != 0 && (i & 4) == 0,
                    ((i & 4) != 0).then_some(2),
                );
            }
        }
    }

    #[test]
    fn seeded_byte_run_preserves_seeded_finish_across_scalar_and_spill() {
        use crate::{
            huggingface::HuggingFaceTokenizer,
            traits::{
                DecodeStep, Decoder, Encoder, Encoding, SpecialTokens, Tokenizer as TokTrait,
            },
        };

        struct SeededProbe(Arc<dyn TokTrait>);
        impl Encoder for SeededProbe {
            fn encode(&self, i: &str, s: bool) -> Result<Encoding> {
                self.0.encode(i, s)
            }
            fn encode_batch(&self, i: &[&str], s: bool) -> Result<Vec<Encoding>> {
                self.0.encode_batch(i, s)
            }
        }
        impl Decoder for SeededProbe {
            fn decode(&self, ids: &[TokenIdType], skip: bool) -> Result<String> {
                self.0.decode(ids, skip)
            }
            fn finish_decode(
                &self,
                ids: &mut Vec<TokenIdType>,
                pfx: &mut String,
                idx: &mut usize,
                _: bool,
            ) -> Result<DecodeStep> {
                ids.clear();
                pfx.clear();
                *idx = 0;
                Ok(DecodeStep::default())
            }
            fn finish_unseeded_decode(
                &self,
                ids: &mut Vec<TokenIdType>,
                pfx: &mut String,
                idx: &mut usize,
                _: bool,
            ) -> Result<DecodeStep> {
                ids.clear();
                pfx.clear();
                *idx = 0;
                Ok(DecodeStep {
                    text: Some("unseeded".into()),
                    prefix_mismatch: true,
                })
            }
        }
        impl TokTrait for SeededProbe {
            fn vocab_size(&self) -> usize {
                self.0.vocab_size()
            }
            fn token_to_id(&self, t: &str) -> Option<TokenIdType> {
                self.0.token_to_id(t)
            }
            fn id_to_token(&self, id: TokenIdType) -> Option<String> {
                self.0.id_to_token(id)
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
            fn get_special_tokens(&self) -> &SpecialTokens {
                self.0.get_special_tokens()
            }
        }

        let mut vocab = Vocab::default();
        vocab.insert("<unk>".into(), 0);
        vocab.insert("\u{2581}hello".into(), 1);
        for b in 0..=255u8 {
            vocab.insert(format!("<0x{b:02X}>"), 2 + u32::from(b));
        }
        let model = BPE::builder()
            .vocab_and_merges(vocab, Merges::new())
            .byte_fallback(true)
            .unk_token("<unk>".into())
            .build()
            .expect("bpe");
        let mut hf = HfTokenizer::new(model);
        hf.with_decoder(Some(Sequence::new(vec![
            Replace::new("\u{2581}", " ").expect("r").into(),
            ByteFallback::new().into(),
            Fuse::new().into(),
            Strip::new(' ', 1, 0).into(),
        ])));
        let hf_tok = HuggingFaceTokenizer::from_tokenizer(hf);
        let table = Arc::clone(hf_tok.byte_fallback_pieces().expect("table"));
        let inner: Arc<dyn TokTrait> = Arc::new(hf_tok);
        let probe: Arc<dyn TokTrait> = Arc::new(SeededProbe(Arc::clone(&inner)));
        let bid = |b: u8| 2 + u32::from(b);

        // Pending spill, multi-byte scalar + spill, and ASCII scalar + spill keep META_SEEDED.
        let cases: &[&[u32]] = &[
            &[bid(0xE6), bid(0xFF), bid(0xE6)],
            &[bid(0xC3), bid(0xA9), bid(0xFF), bid(0xE6)],
            &[bid(0x41), bid(0x42), bid(0xFF), bid(0xE6)],
        ];
        for &ids in cases {
            let mut st = ByteFallbackStream::new(
                Arc::clone(&table),
                Arc::clone(&probe),
                true,
                false,
                Some(1),
            );
            let mut out = String::new();
            for &id in ids {
                let _ = st.step_into(id, &mut out).unwrap();
            }
            assert_eq!(st.finish().unwrap(), "", "seeded lost for ids={ids:?}");
            assert_eq!(st.prefix_mismatches(), 0, "mismatch for ids={ids:?}");
        }
        // Seeded eager stop matching holds F0 80 80 AF until finish (differs from non-eager).
        let mut s_eager =
            ByteFallbackStream::new(Arc::clone(&table), Arc::clone(&inner), true, true, Some(1));
        let mut s_norm =
            ByteFallbackStream::new(Arc::clone(&table), Arc::clone(&inner), true, false, Some(1));
        let mut out_e = String::new();
        let mut out_n = String::new();
        for b in [0xF0u8, 0x80, 0x80, 0xAF] {
            let _ = s_eager.step_into(bid(b), &mut out_e).unwrap();
            let _ = s_norm.step_into(bid(b), &mut out_n).unwrap();
        }
        assert_eq!(out_e, "");
        assert_eq!(out_n, "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}");
        assert_eq!(
            s_eager.finish().unwrap(),
            "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}"
        );
        assert_eq!(s_norm.finish().unwrap(), "");
    }

    #[test]
    fn with_bytes_rejects_both_directions_of_byte_alias_disagreement() {
        let base = PieceTable::build(&synthetic(true)).expect("table");
        let exact: Vec<Option<u8>> = base
            .entries
            .iter()
            .map(|e| (e.flag() == BYTE).then_some(e.byte_value()))
            .collect();
        let byte_idx = exact.iter().position(Option::is_some).expect("byte entry");
        let text_idx = base
            .entries
            .iter()
            .position(|e| e.flag() == TEXT_PLAIN)
            .expect("plain entry");

        let ok = PieceTable::build(&synthetic(true))
            .unwrap()
            .with_bytes(&exact);
        assert!(ok.supports_direct_stream());

        let mut extra_in_vs = exact.clone();
        extra_in_vs[text_idx] = Some(0x41);
        assert!(!PieceTable::build(&synthetic(true))
            .unwrap()
            .with_bytes(&extra_in_vs)
            .supports_direct_stream());

        let mut missing_in_vs = exact.clone();
        missing_in_vs[byte_idx] = None;
        assert!(!PieceTable::build(&synthetic(true))
            .unwrap()
            .with_bytes(&missing_in_vs)
            .supports_direct_stream());

        assert!(!PieceTable::build(&synthetic(true))
            .unwrap()
            .with_bytes(&exact[..byte_idx])
            .supports_direct_stream());
    }
}
