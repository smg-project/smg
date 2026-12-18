//! The text of each id under a decoder that reads tokens one at a time.
//!
//! The `WordPiece` and `Metaspace` decoders render a token from the token alone and its place:
//! first or later. `WordPiece` keeps a first token as it is, strips the continuation prefix off a
//! later one or leads it with a space, and takes the space before punctuation and clitics out
//! again. `Metaspace` drops a first token's word markers under a prepend scheme and turns every
//! later marker into a space. The decode is the texts joined, so the text of any ids is a table
//! walk once every id's two texts are known. The `tokenizers` decode instead clones every token's
//! string and runs the decoder's passes over each (eleven `replace` calls per token for
//! `WordPiece`).
//!
//! The streaming step keeps its algorithm and gets its window decodes here; a step that adds a
//! plain token to a window with nothing pending takes the token's text without a decode.
//!
//! The table is built at load, beside the vocabulary's own parse, so no request waits for it: about
//! 3,000 instructions per id (25 ms for a vocabulary of 30 thousand ids, a few MB and a fraction of
//! a second for one of 250 thousand). A tokenizer that only encodes carries it unused.

use std::{ops::Range, sync::Arc};

use anyhow::Result;
use tokenizers::{
    decoders::{wordpiece, DecoderWrapper},
    pre_tokenizers::metaspace::PrependScheme,
    Tokenizer as HfTokenizer,
};

use crate::{
    byte_level::max_token_id,
    traits::{IncrementalDecoder, TokenIdType},
    word_cache::{decode_entries, Listing},
};

/// What an id contributes to a decode while the table is built.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Token {
    /// A token with text.
    Text,
    /// A special added token: text when kept, nothing when
    /// `skip_special_tokens` strips it.
    Special,
    /// Not in the vocabulary: the decode skips it.
    Absent,
}

/// The per-id flags packed into the first byte of [`Later`], ordered so each decode predicate is
/// one range compare:
/// - kept, with `skip_special_tokens` on: `<= TEXT_PLAIN` (`0..=2`);
/// - kept, with it off: `<= SPECIAL_OVERFLOW` (`0..=5`);
/// - plain packed, for a direct step: `flag.wrapping_sub(TEXT_PLAIN) < limit`, where `limit` is `0`
///   while inactive, `1` when skipping specials and `2` when keeping them;
/// - overflow on a kept token: `flag.wrapping_sub(TEXT_ODD) >= 4` (`0` or `5`).
const TEXT_OVERFLOW: u8 = 0;
const TEXT_ODD: u8 = 1;
const TEXT_PLAIN: u8 = 2;
const SPECIAL_PLAIN: u8 = 3;
const SPECIAL_ODD: u8 = 4;
const SPECIAL_OVERFLOW: u8 = 5;
const ABSENT: u8 = 6;

/// The widest `later` piece length [`Later`] encodes inline (24 bits, 16 MiB - 1).
const MAX_LATER_LEN: usize = 0xFF_FFFF;

/// The upper bound for `flag.wrapping_sub(TEXT_PLAIN) < limit` on a direct
/// step once the stream has seen a kept token and holds nothing back.
#[inline(always)]
const fn active_limit(skip_special_tokens: bool) -> u8 {
    if skip_special_tokens {
        1
    } else {
        2
    }
}

/// The highest [`Later`] flag kept by a decode under `skip_special_tokens`.
#[inline(always)]
const fn kept_limit(skip_special_tokens: bool) -> u8 {
    if skip_special_tokens {
        TEXT_PLAIN
    } else {
        SPECIAL_OVERFLOW
    }
}

/// One id's later-token span and classification packed into one `u64`: bits
/// `0..8` hold the flag, bits `8..32` the length (`<= 16 MiB - 1`), and bits
/// `32..64` the start offset (`start + len <= u32::MAX`). For `*_OVERFLOW`,
/// bits `8..64` index [`TokenTextTable::overflow`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Later(u64);

impl Later {
    const ABSENT: Self = Self(ABSENT as u64);

    #[inline(always)]
    fn is_plain(text: &str) -> bool {
        !text.is_empty() && !(text.as_bytes().last() == Some(&0xBD) && text.ends_with('\u{FFFD}'))
    }

    fn try_new(kind: Token, start: usize, end: usize, text: &str) -> Option<Self> {
        if kind == Token::Absent {
            return Some(Self::ABSENT);
        }
        let len = end.checked_sub(start)?;
        if u32::try_from(end).is_err() || len > MAX_LATER_LEN {
            return None;
        }
        let flag = match (kind, Self::is_plain(text)) {
            (Token::Text, true) => TEXT_PLAIN,
            (Token::Text, false) => TEXT_ODD,
            (Token::Special, true) => SPECIAL_PLAIN,
            (Token::Special, false) => SPECIAL_ODD,
            (Token::Absent, _) => ABSENT,
        };
        Some(Self(
            u64::from(flag) | ((len as u64) << 8) | ((start as u64) << 32),
        ))
    }

    fn overflow(kind: Token, side_index: usize) -> Self {
        const MAX_OVERFLOW_INDEX: u64 = u64::MAX >> 8;
        let idx = side_index as u64;
        assert!(
            idx <= MAX_OVERFLOW_INDEX,
            "token-text overflow list exceeds 56-bit index"
        );
        let flag = match kind {
            Token::Text => TEXT_OVERFLOW,
            Token::Special => SPECIAL_OVERFLOW,
            Token::Absent => ABSENT,
        };
        Self(u64::from(flag) | (idx << 8))
    }

    #[inline(always)]
    const fn flag(self) -> u8 {
        self.0 as u8
    }

    #[inline(always)]
    const fn start(self) -> usize {
        (self.0 >> 32) as usize
    }

    #[inline(always)]
    const fn len(self) -> usize {
        ((self.0 as u32) >> 8) as usize
    }

    #[inline(always)]
    const fn span(self) -> Range<usize> {
        let start = self.start();
        start..start + self.len()
    }

    #[inline(always)]
    const fn overflow_index(self) -> usize {
        (self.0 >> 8) as usize
    }

    #[inline(always)]
    const fn is_kept(self, skip_special_tokens: bool) -> bool {
        self.flag() <= kept_limit(skip_special_tokens)
    }
}

/// Per-id text, as the first token decoded and as a later one, for a
/// vocabulary whose decoder is one this module describes (see
/// [`TokenTextTable::build`]).
pub(crate) struct TokenTextTable {
    /// `later[id]` packs the token's text after another token (`start`, `len`)
    /// and its step flag into one word.
    later: Vec<Later>,
    /// `first[id]` spans `text`: the token's text as the first token decoded (a slice of its later
    /// text when it is one). `first[id].0 == u32::MAX` means `.1` indexes [`Self::overflow`].
    first: Vec<(u32, u32)>,
    text: String,
    /// Full `(start, end)` spans for entries whose length exceeds 24 bits or whose store end passes
    /// `u32::MAX`; empty (no bytes allocated) for ordinary vocabularies.
    overflow: Box<[(usize, usize)]>,
}

/// How a decoder renders one token.
enum Rule {
    WordPiece {
        prefix: String,
        cleanup: bool,
    },
    Metaspace {
        marker: char,
        first_drops_markers: bool,
    },
}

impl Rule {
    fn of(decoder: &DecoderWrapper) -> Option<Self> {
        match decoder {
            DecoderWrapper::WordPiece(decoder) => Some(Self::WordPiece {
                prefix: decoder.prefix.clone(),
                cleanup: decoder.cleanup,
            }),
            DecoderWrapper::Metaspace(decoder) => Some(Self::Metaspace {
                marker: decoder.get_replacement(),
                first_drops_markers: decoder.get_prepend_scheme() != PrependScheme::Never,
            }),
            _ => None,
        }
    }

    /// `token` as the first token decoded and as a later one.
    fn texts(&self, token: &str) -> (String, String) {
        match self {
            Self::WordPiece { prefix, cleanup } => {
                let later = match token.strip_prefix(prefix.as_str()) {
                    Some(rest) => rest.to_string(),
                    None => format!(" {token}"),
                };
                (clean(token, *cleanup), clean(&later, *cleanup))
            }
            Self::Metaspace {
                marker,
                first_drops_markers,
            } => {
                let later: String = token
                    .chars()
                    .map(|c| if c == *marker { ' ' } else { c })
                    .collect();
                let first = if *first_drops_markers {
                    token.chars().filter(|c| c != marker).collect()
                } else {
                    later.clone()
                };
                (first, later)
            }
        }
    }
}

/// `text` as the `WordPiece` decoder's cleanup leaves it: eleven space-led patterns replaced in
/// turn. A text without a space is its own cleanup. A text whose one space leads it matches at most
/// one pattern (each starts with the space, and none remains once replaced), so the space goes when
/// the rest starts with a pattern's tail. Any other text takes the crate's pass.
fn clean(text: &str, cleanup: bool) -> String {
    const TAILS: [&str; 9] = [".", "?", "!", ",", "n't", "'m", "'s", "'ve", "'re"];
    if !cleanup {
        return text.to_string();
    }
    match text.split_once(' ') {
        None => text.to_string(),
        Some(("", rest)) if !rest.contains(' ') => {
            if TAILS.iter().any(|tail| rest.starts_with(tail)) {
                rest.to_string()
            } else {
                text.to_string()
            }
        }
        Some(_) => wordpiece::cleanup(text),
    }
}

impl TokenTextTable {
    /// Whether [`Self::build`] takes the tokenizer's decoder.
    #[cfg(test)]
    pub(crate) fn applies(tokenizer: &HfTokenizer) -> bool {
        tokenizer
            .get_decoder()
            .is_some_and(|decoder| Rule::of(decoder).is_some())
    }

    /// `None` unless the decoder is `WordPiece` or `Metaspace`; any other
    /// decoder keeps the `tokenizers` decode.
    pub(crate) fn build(tokenizer: &HfTokenizer) -> Option<Arc<Self>> {
        Self::build_with_max_id(tokenizer, None, None)
    }

    /// `build` with the model's largest id as the file's read saw it, when
    /// it did (see `max_token_id` in `byte_level`).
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
            MAX_LATER_LEN,
        )
    }

    /// Test constructor taking the inline packing limits, so the 24-bit length and 32-bit
    /// store-offset bounds are reachable without 4 GiB.
    #[cfg(test)]
    fn build_with_limits(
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
        let rule = Rule::of(tokenizer.get_decoder()?)?;
        // Each id as the decode sees it: `id_to_token` (an added token
        // before a model piece that shares its id) and the added
        // vocabulary's own notion of special, as the other tables read it
        // (`decode_entries`).
        let max_id = max_token_id(tokenizer, model_max_id)?;
        let ids = usize::try_from(max_id).ok()? + 1;
        let mut later = Vec::with_capacity(ids);
        let mut first = Vec::with_capacity(ids);
        let mut text = String::with_capacity(ids * 6);
        let mut overflow = Vec::new();
        for entry in decode_entries(tokenizer, listing, max_id) {
            match entry {
                None => {
                    first.push((0, 0));
                    later.push(Later::ABSENT);
                }
                Some((token, special)) => {
                    let (first_s, later_s) = rule.texts(&token);
                    let kind = if special { Token::Special } else { Token::Text };
                    let (first_span, later_span) = append_pair(&mut text, &first_s, &later_s);
                    let packed_first = pack_first(first_span, &mut overflow, max_end);
                    let packed_later = pack_later(
                        kind,
                        later_span,
                        &later_s,
                        packed_first.0 == u32::MAX,
                        &mut overflow,
                        max_end,
                        max_len,
                    );
                    first.push(packed_first);
                    later.push(packed_later);
                }
            }
        }
        text.shrink_to_fit();
        Some(Arc::new(Self {
            later,
            first,
            text,
            overflow: overflow.into_boxed_slice(),
        }))
    }

    /// Reads an oversized entry's slice from [`Self::overflow`] out of line so
    /// packed paths carry no overflow indexing or spills.
    #[cold]
    #[inline(never)]
    fn overflow_text(&self, index: usize) -> &str {
        let (start, end) = self.overflow[index];
        self.text.get(start..end).unwrap_or_default()
    }

    /// Reads a guaranteed-packed `first` slice directly without checking for
    /// overflow (sound whenever `overflow` is empty or `later` is packed plain).
    #[inline(always)]
    fn packed_text_of(&self, (start, end): (u32, u32)) -> &str {
        // `build_inner` constructs every packed span from `append_pair` character
        // boundaries inside `self.text` (`0..0` for empty spans).
        &self.text[start as usize..end as usize]
    }

    #[inline(always)]
    fn text_of(&self, (start, end): (u32, u32)) -> &str {
        if start == u32::MAX {
            return self.overflow_text(end as usize);
        }
        self.packed_text_of((start, end))
    }

    /// Reads a non-overflow [`Later`] entry's slice directly; `build_inner`
    /// establishes every packed span at UTF-8 boundaries inside `self.text`.
    #[inline(always)]
    fn packed_later_text(&self, entry: Later) -> &str {
        debug_assert!(
            entry.flag().wrapping_sub(TEXT_ODD) < 4,
            "packed_later_text expects a packed entry, not *_OVERFLOW or ABSENT"
        );
        &self.text[entry.span()]
    }

    #[inline(always)]
    fn later_text(&self, entry: Later) -> &str {
        if entry.flag().wrapping_sub(TEXT_ODD) >= 4 {
            return self.overflow_text(entry.overflow_index());
        }
        self.packed_later_text(entry)
    }

    /// The index of a token the decode keeps: in the vocabulary, and not a
    /// special token `skip_special_tokens` strips.
    #[inline(always)]
    fn kept(&self, id: TokenIdType, skip_special_tokens: bool) -> Option<usize> {
        let index = usize::try_from(id).ok()?;
        self.later
            .get(index)?
            .is_kept(skip_special_tokens)
            .then_some(index)
    }

    /// Whether [`Self::render`] reads nothing for `id` at any position: a special token stripped
    /// under `skip_special_tokens`, or an id with no token in the vocabulary.
    #[inline]
    pub(crate) fn skips(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        self.kept(id, skip_special_tokens).is_none()
    }

    /// Whether the text [`Self::render`] gives ends in a replacement
    /// character whenever `id` is the last of the ids: a kept token whose
    /// text ends in one as the first token decoded and as a later one.
    pub(crate) fn ends_in_replacement(&self, id: TokenIdType, skip_special_tokens: bool) -> bool {
        self.kept(id, skip_special_tokens).is_some_and(|index| {
            self.later_text(self.later[index]).ends_with('\u{FFFD}')
                && self.text_of(self.first[index]).ends_with('\u{FFFD}')
        })
    }

    /// The text of `ids` as the vocabulary's decoder renders it.
    pub(crate) fn render(&self, ids: &[TokenIdType], skip_special_tokens: bool) -> String {
        let mut out = String::with_capacity(ids.len() * 6);
        self.render_into(ids, skip_special_tokens, &mut out);
        out
    }

    /// [`Self::render`] appended to `out`.
    pub(crate) fn render_into(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
        out: &mut String,
    ) {
        if !self.overflow.is_empty() {
            self.render_into_with_overflow(ids, skip_special_tokens, out);
            return;
        }
        let limit = kept_limit(skip_special_tokens);
        let mut at_start = true;
        for &id in ids {
            let Some(index) = usize::try_from(id).ok() else {
                continue;
            };
            let Some(entry) = self.later.get(index) else {
                continue;
            };
            if entry.flag() > limit {
                continue;
            }
            let piece = if at_start {
                self.packed_text_of(self.first[index])
            } else {
                self.packed_later_text(*entry)
            };
            out.push_str(piece);
            at_start = false;
        }
    }

    #[cold]
    #[inline(never)]
    fn render_into_with_overflow(
        &self,
        ids: &[TokenIdType],
        skip_special_tokens: bool,
        out: &mut String,
    ) {
        let limit = kept_limit(skip_special_tokens);
        let mut at_start = true;
        for &id in ids {
            let Some(index) = usize::try_from(id).ok() else {
                continue;
            };
            let Some(entry) = self.later.get(index) else {
                continue;
            };
            if entry.flag() > limit {
                continue;
            }
            let piece = if at_start {
                self.text_of(self.first[index])
            } else {
                self.later_text(*entry)
            };
            out.push_str(piece);
            at_start = false;
        }
    }

    /// What a step reads for `id` when the window has a kept token and
    /// nothing pending: the text the token adds after it, and the token's
    /// text on its own, the prefix of the window it becomes. `None` for a
    /// token the step algorithm skips or holds: absent, a skipped special,
    /// an empty text, a text ending in the replacement character.
    // Kept out of line so `HuggingFaceTokenizer::decode_step_into` keeps its
    // register frame for byte-fallback decoders (matching `PieceTable::plain_text`).
    #[inline(never)]
    pub(crate) fn step_texts(
        &self,
        id: TokenIdType,
        skip_special_tokens: bool,
    ) -> Option<(&str, &str)> {
        let index = usize::try_from(id).ok()?;
        let entry = *self.later.get(index)?;
        // `pack_later` forces any entry whose `first` spilled into overflow onto
        // an `*_OVERFLOW` flag, so `TEXT_PLAIN` / `SPECIAL_PLAIN` guarantees
        // both spans are packed inline.
        (entry.flag().wrapping_sub(TEXT_PLAIN) < active_limit(skip_special_tokens)).then(|| {
            (
                self.packed_later_text(entry),
                self.packed_text_of(self.first[index]),
            )
        })
    }
}

/// Appends `first` and `later` into `store`, sharing one slice when either is a
/// substring of the other (the common case).
fn append_pair(store: &mut String, first: &str, later: &str) -> ((usize, usize), (usize, usize)) {
    let append = |store: &mut String, s: &str| -> (usize, usize) {
        let start = store.len();
        store.push_str(s);
        (start, store.len())
    };
    if let Some(at) = later.find(first) {
        let later_span = append(store, later);
        let f_start = later_span.0 + at;
        ((f_start, f_start + first.len()), later_span)
    } else if let Some(at) = first.find(later) {
        let first_span = append(store, first);
        let l_start = first_span.0 + at;
        (first_span, (l_start, l_start + later.len()))
    } else {
        (append(store, first), append(store, later))
    }
}

/// Packs a `first` span into `(u32, u32)`, spilling to `overflow` with sentinel
/// `(u32::MAX, overflow_index)` when `end` passes `max_end` or `u32::MAX`.
fn pack_first(
    (start, end): (usize, usize),
    overflow: &mut Vec<(usize, usize)>,
    max_end: usize,
) -> (u32, u32) {
    if start == end {
        return (0, 0);
    }
    if end <= max_end {
        if let (Ok(s), Ok(e)) = (u32::try_from(start), u32::try_from(end)) {
            if s != u32::MAX {
                return (s, e);
            }
        }
    }
    let idx = overflow.len();
    assert!(
        idx <= u32::MAX as usize,
        "token-text overflow list exceeds u32 index"
    );
    overflow.push((start, end));
    (u32::MAX, idx as u32)
}

/// Packs a `later` span into [`Later`], spilling to `overflow` when its length
/// exceeds `max_len` (24 bits), `end` passes `max_end` (`u32::MAX`), or its
/// paired `first` span spilled (preserving the invariant that packed plain
/// entries have both spans inline).
fn pack_later(
    kind: Token,
    (start, end): (usize, usize),
    text: &str,
    first_overflowed: bool,
    overflow: &mut Vec<(usize, usize)>,
    max_end: usize,
    max_len: usize,
) -> Later {
    if !first_overflowed && end <= max_end && end.saturating_sub(start) <= max_len {
        if let Some(entry) = Later::try_new(kind, start, end, text) {
            return entry;
        }
    }
    let idx = overflow.len();
    overflow.push((start, end));
    Later::overflow(kind, idx)
}

/// Per-stream state for a standalone `WordPiece` or `Metaspace` decoder over its
/// [`TokenTextTable`], with no decode window.
///
/// Both decoders render a token from the token and its place alone (`WordPiece`'s `cleanup` runs
/// per token, never across token borders), so any slice of ids renders as the `first` text of its
/// first kept token then the `later` text of each later kept token. A stream therefore depends
/// only on whether a kept token has been seen and on `pending`, text held back while the latest
/// non-empty piece ends in U+FFFD (empty and unallocated on vocabularies with no such piece).
///
/// Returned only from `Decoder::sequence_decoder` (used by [`crate::Sequence`]), not from
/// `incremental_decoder`, so callers that expect a decode window for context replay keep the window
/// path.
pub(crate) struct TokenTextStream {
    table: Arc<TokenTextTable>,
    /// Held text while the latest non-empty piece ended in U+FFFD (or while a
    /// seed ending in U+FFFD awaits a settling generated token).
    pending: String,
    /// `0` while `!seen_kept` or `!pending.is_empty()`; otherwise
    /// `active_limit(skip_special_tokens)`, the bound of the one-compare path for a plain token.
    fast_limit: u8,
    seen_kept: bool,
    skip_special_tokens: bool,
    /// Whether `pending` holds text left solely by `seed` with no token
    /// stepped since, so an immediate `finish_into` releases nothing.
    seed_held: bool,
}

impl TokenTextStream {
    pub(crate) fn new(table: Arc<TokenTextTable>, skip_special_tokens: bool) -> Self {
        Self {
            table,
            pending: String::new(),
            fast_limit: 0,
            seen_kept: false,
            skip_special_tokens,
            seed_held: false,
        }
    }

    #[cold]
    #[inline(never)]
    fn step_slow(&mut self, id: TokenIdType, out: &mut String) -> bool {
        let Some(index) = self.table.kept(id, self.skip_special_tokens) else {
            self.seed_held = false;
            return false;
        };
        let piece = if self.table.overflow.is_empty() {
            if self.seen_kept {
                self.seed_held = false;
                self.table.packed_later_text(self.table.later[index])
            } else {
                self.seen_kept = true;
                self.table.packed_text_of(self.table.first[index])
            }
        } else if self.seen_kept {
            self.seed_held = false;
            self.table.later_text(self.table.later[index])
        } else {
            self.seen_kept = true;
            self.table.text_of(self.table.first[index])
        };
        if piece.is_empty() {
            if self.pending.is_empty() {
                self.fast_limit = active_limit(self.skip_special_tokens);
            }
            return false;
        }
        if piece.ends_with('\u{FFFD}') {
            self.pending.push_str(piece);
            self.fast_limit = 0;
            return false;
        }
        if !self.pending.is_empty() {
            out.push_str(&self.pending);
            self.pending.clear();
        }
        out.push_str(piece);
        self.fast_limit = active_limit(self.skip_special_tokens);
        true
    }

    /// The last kept token in `ids[..end]`, as `(position, table_index)`.
    #[inline]
    fn prev_kept(&self, ids: &[TokenIdType], end: usize) -> Option<(usize, usize)> {
        let mut pos = end;
        while pos > 0 {
            pos -= 1;
            if let Some(index) = self.table.kept(ids[pos], self.skip_special_tokens) {
                return Some((pos, index));
            }
        }
        None
    }
}

impl IncrementalDecoder for TokenTextStream {
    fn step(&mut self, token_id: TokenIdType) -> Result<String> {
        let mut out = String::new();
        self.step_into(token_id, &mut out)?;
        Ok(out)
    }

    fn step_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        if let Some(&entry) = usize::try_from(token_id)
            .ok()
            .and_then(|index| self.table.later.get(index))
        {
            if entry.flag().wrapping_sub(TEXT_PLAIN) < self.fast_limit {
                let text = self.table.packed_later_text(entry);
                // Never taken: `TEXT_PLAIN`/`SPECIAL_PLAIN` admit only non-empty pieces.
                // Kept for codegen: drops register spills around `push_str` on this fast path.
                if text.is_empty() {
                    return Ok(false);
                }
                out.push_str(text);
                return Ok(true);
            }
        }
        Ok(self.step_slow(token_id, out))
    }

    fn finish_into(&mut self, out: &mut String) -> Result<bool> {
        let had = !self.pending.is_empty() && !self.seed_held;
        if had {
            out.push_str(&self.pending);
        }
        self.reset();
        Ok(had)
    }

    fn reset(&mut self) {
        self.pending.clear();
        self.seen_kept = false;
        self.fast_limit = 0;
        self.seed_held = false;
    }

    /// Initializes the stream after `ids` of prompt context, as the window step does: a seed
    /// rendering to text ending in U+FFFD is held in `pending` until a generated token settles it
    /// (or `finish` after at least one generated token); otherwise only `seen_kept` carries
    /// forward. Scans backward, past empty pieces only, for the last kept token and whether one
    /// precedes it; renders the whole seed only when the last non-empty piece ends in U+FFFD.
    #[cold]
    #[inline(never)]
    fn seed(&mut self, ids: &[TokenIdType]) -> Result<()> {
        let mut seen_kept = false;
        let mut ends_fffd = false;
        if let Some((mut pos, mut index)) = self.prev_kept(ids, ids.len()) {
            seen_kept = true;
            loop {
                match self.prev_kept(ids, pos) {
                    Some((prev_pos, prev_index)) => {
                        let entry = self.table.later[index];
                        if entry.flag().wrapping_sub(TEXT_PLAIN)
                            < active_limit(self.skip_special_tokens)
                        {
                            break;
                        }
                        let piece = self.table.later_text(entry);
                        if !piece.is_empty() {
                            ends_fffd = piece.ends_with('\u{FFFD}');
                            break;
                        }
                        pos = prev_pos;
                        index = prev_index;
                    }
                    None => {
                        let piece = self.table.text_of(self.table.first[index]);
                        ends_fffd = piece.ends_with('\u{FFFD}');
                        break;
                    }
                }
            }
        }
        self.seen_kept = seen_kept;
        self.pending.clear();
        self.fast_limit = if !seen_kept {
            0
        } else if ends_fffd {
            self.table
                .render_into(ids, self.skip_special_tokens, &mut self.pending);
            0
        } else {
            active_limit(self.skip_special_tokens)
        };
        self.seed_held = !self.pending.is_empty();
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use tokenizers::{
        decoders::{
            sequence::Sequence as DecoderSequence, strip::Strip,
            wordpiece::WordPiece as WordPieceDecoder,
        },
        models::{bpe::Vocab, unigram::Unigram, wordpiece::WordPiece},
        normalizers::{utils::Lowercase, BertNormalizer},
        pre_tokenizers::{bert::BertPreTokenizer, byte_level::ByteLevel, metaspace::Metaspace},
        processors::bert::BertProcessing,
        AddedToken,
    };

    use super::*;
    use crate::{
        huggingface::HuggingFaceTokenizer,
        sequence::Sequence,
        traits::{AppendedStep, DecodeStep, Decoder, Encoder, Encoding, SpecialTokens, Tokenizer},
    };

    /// A delegating wrapper that forwards every `Encoder`, `Decoder` and `Tokenizer` method but
    /// returns itself from `as_any`, hiding the wrapped tokenizer from downcasts. With
    /// `forward_sequence_decoder` `false`, `sequence_decoder` and `incremental_decoder` return
    /// `None`, which puts `Sequence` and `StopSequenceDecoder` on the window step.
    pub(crate) struct ForwardingTokenizer {
        inner: Arc<dyn Tokenizer>,
        forward_sequence_decoder: bool,
    }

    impl ForwardingTokenizer {
        fn forwarding(inner: Arc<dyn Tokenizer>) -> Arc<dyn Tokenizer> {
            Arc::new(Self {
                inner,
                forward_sequence_decoder: true,
            })
        }

        pub(crate) fn window_only(inner: Arc<dyn Tokenizer>) -> Arc<dyn Tokenizer> {
            Arc::new(Self {
                inner,
                forward_sequence_decoder: false,
            })
        }
    }

    impl Encoder for ForwardingTokenizer {
        fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding> {
            self.inner.encode(input, add_special_tokens)
        }

        fn encode_batch(&self, inputs: &[&str], add_special_tokens: bool) -> Result<Vec<Encoding>> {
            self.inner.encode_batch(inputs, add_special_tokens)
        }
    }

    impl Decoder for ForwardingTokenizer {
        fn decode(&self, token_ids: &[TokenIdType], skip_special_tokens: bool) -> Result<String> {
            self.inner.decode(token_ids, skip_special_tokens)
        }

        fn uses_byte_fallback(&self) -> bool {
            self.inner.uses_byte_fallback()
        }

        fn token_bytes(&self, token_id: TokenIdType) -> Option<Vec<u8>> {
            self.inner.token_bytes(token_id)
        }

        fn finish_decode(
            &self,
            ids: &mut Vec<TokenIdType>,
            prefix: &mut String,
            prefix_index: &mut usize,
            skip_special_tokens: bool,
        ) -> Result<DecodeStep> {
            self.inner
                .finish_decode(ids, prefix, prefix_index, skip_special_tokens)
        }

        fn finish_unseeded_decode(
            &self,
            ids: &mut Vec<TokenIdType>,
            prefix: &mut String,
            prefix_index: &mut usize,
            skip_special_tokens: bool,
        ) -> Result<DecodeStep> {
            self.inner
                .finish_unseeded_decode(ids, prefix, prefix_index, skip_special_tokens)
        }

        fn decode_step(
            &self,
            token_id: TokenIdType,
            ids: &mut Vec<TokenIdType>,
            prefix: &mut String,
            prefix_index: &mut usize,
            skip_special_tokens: bool,
        ) -> Result<Option<String>> {
            self.inner
                .decode_step(token_id, ids, prefix, prefix_index, skip_special_tokens)
        }

        fn decode_step_eager(
            &self,
            token_id: TokenIdType,
            ids: &mut Vec<TokenIdType>,
            prefix: &mut String,
            prefix_index: &mut usize,
            skip_special_tokens: bool,
        ) -> Result<Option<String>> {
            self.inner
                .decode_step_eager(token_id, ids, prefix, prefix_index, skip_special_tokens)
        }

        fn decode_step_reporting(
            &self,
            token_id: TokenIdType,
            ids: &mut Vec<TokenIdType>,
            prefix: &mut String,
            prefix_index: &mut usize,
            skip_special_tokens: bool,
            eager: bool,
        ) -> Result<DecodeStep> {
            self.inner.decode_step_reporting(
                token_id,
                ids,
                prefix,
                prefix_index,
                skip_special_tokens,
                eager,
            )
        }

        fn decode_step_into(
            &self,
            token_id: TokenIdType,
            ids: &mut Vec<TokenIdType>,
            prefix: &mut String,
            prefix_index: &mut usize,
            skip_special_tokens: bool,
            eager: bool,
            out: &mut String,
        ) -> Result<AppendedStep> {
            self.inner.decode_step_into(
                token_id,
                ids,
                prefix,
                prefix_index,
                skip_special_tokens,
                eager,
                out,
            )
        }

        fn incremental_decoder(
            &self,
            skip_special_tokens: bool,
        ) -> Option<Box<dyn IncrementalDecoder>> {
            if self.forward_sequence_decoder {
                self.inner.incremental_decoder(skip_special_tokens)
            } else {
                None
            }
        }

        fn sequence_decoder(
            &self,
            skip_special_tokens: bool,
        ) -> Option<Box<dyn IncrementalDecoder>> {
            if self.forward_sequence_decoder {
                self.inner.sequence_decoder(skip_special_tokens)
            } else {
                None
            }
        }
    }

    impl Tokenizer for ForwardingTokenizer {
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        fn get_special_tokens(&self) -> &SpecialTokens {
            self.inner.get_special_tokens()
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
    }

    /// A small WordPiece vocabulary: words and continuations, the
    /// punctuation and clitics the cleanup reads, tokens with spaces in them
    /// (the crate's pass), a continuation with no text, a piece ending in
    /// U+FFFD, and three special tokens; the `[CLS] ... [SEP]` template.
    pub(crate) fn word_piece(cleanup: bool) -> HfTokenizer {
        let pieces = [
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "hello",
            "##ing",
            "world",
            ".",
            ",",
            "?",
            "!",
            "'",
            "s",
            "'s",
            "'ve",
            "'re",
            "'m",
            "n't",
            "a b",
            " led",
            "##",
            "x\u{FFFD}",
            "##.",
            "do",
            "##'s",
            "' s",
            "do not",
        ];
        let vocab: Vocab = pieces
            .iter()
            .enumerate()
            .map(|(id, piece)| ((*piece).to_string(), id as u32))
            .collect();
        let model = WordPiece::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_string())
            .continuing_subword_prefix("##".to_string())
            .build()
            .expect("model");
        let mut tokenizer = HfTokenizer::new(model);
        tokenizer
            .with_normalizer(Some(BertNormalizer::new(true, true, None, true)))
            .expect("normalizer");
        tokenizer.with_pre_tokenizer(Some(BertPreTokenizer));
        tokenizer.with_post_processor(Some(BertProcessing::new(
            ("[SEP]".to_string(), 2),
            ("[CLS]".to_string(), 1),
        )));
        tokenizer.with_decoder(Some(WordPieceDecoder::new("##".to_string(), cleanup)));
        tokenizer
            .add_special_tokens([
                AddedToken::from("[UNK]", true),
                AddedToken::from("[CLS]", true),
                AddedToken::from("[SEP]", true),
            ])
            .expect("specials");
        tokenizer
    }

    /// A small Unigram vocabulary under a `Metaspace` decoder: marked and
    /// unmarked pieces, a lone marker, a piece with a marker inside, a piece
    /// ending in U+FFFD, and two special tokens.
    pub(crate) fn metaspace(scheme: PrependScheme) -> HfTokenizer {
        let pieces = [
            "<unk>",
            "<s>",
            "</s>",
            "\u{2581}hello",
            "\u{2581}world",
            "he",
            "llo",
            "\u{2581}",
            "he\u{2581}llo",
            "\u{2581}x\u{FFFD}",
            "\u{2581}\u{2581}",
        ];
        let model = Unigram::from(
            pieces
                .iter()
                .enumerate()
                .map(|(i, piece)| ((*piece).to_string(), -(i as f64) - 1.0))
                .collect(),
            Some(0),
            false,
        )
        .expect("model");
        let mut tokenizer = HfTokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Metaspace::new('\u{2581}', scheme, true)));
        tokenizer.with_decoder(Some(Metaspace::new('\u{2581}', scheme, true)));
        tokenizer
            .add_special_tokens([
                AddedToken::from("<s>", true),
                AddedToken::from("</s>", true),
            ])
            .expect("specials");
        tokenizer
    }

    /// Ids over the whole vocabulary plus one outside it, specials included.
    fn random_ids(state: &mut u64, len: usize, vocabulary: u32) -> Vec<u32> {
        (0..len)
            .map(|_| {
                *state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let roll = (*state >> 33) as u32;
                if roll.is_multiple_of(23) {
                    999
                } else {
                    roll % vocabulary
                }
            })
            .collect()
    }

    fn every_tokenizer() -> Vec<(&'static str, HfTokenizer)> {
        vec![
            ("word piece, cleanup", word_piece(true)),
            ("word piece, no cleanup", word_piece(false)),
            ("metaspace always", metaspace(PrependScheme::Always)),
            ("metaspace first", metaspace(PrependScheme::First)),
            ("metaspace never", metaspace(PrependScheme::Never)),
        ]
    }

    #[test]
    fn the_table_renders_what_the_decoder_renders() {
        for (name, tokenizer) in every_tokenizer() {
            assert!(TokenTextTable::applies(&tokenizer), "{name}");
            let table = TokenTextTable::build(&tokenizer).expect("the decoder is read");
            let vocabulary = tokenizer.get_vocab_size(true) as u32;
            let mut state = 0x2545_F491_4F6C_DD1Du64;
            for round in 0..3_000 {
                let ids = random_ids(&mut state, round % 9, vocabulary);
                for skip in [false, true] {
                    let want = tokenizer.decode(&ids, skip).expect("decode");
                    assert_eq!(
                        table.render(&ids, skip),
                        want,
                        "{name}: ids {ids:?} skip {skip}"
                    );
                }
            }
        }
    }

    #[test]
    fn clean_is_the_crate_cleanup() {
        let alphabet: Vec<char> = " .?!,'ntmsvredoa".chars().collect();
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..20_000 {
            let text: String = (0..round % 9)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1_442_695_040_888_963_407);
                    alphabet[(state >> 33) as usize % alphabet.len()]
                })
                .collect();
            assert_eq!(clean(&text, true), wordpiece::cleanup(&text), "{text:?}");
            assert_eq!(clean(&text, false), text);
        }
    }

    #[test]
    fn step_texts_is_the_text_of_a_plain_token_only() {
        let table = TokenTextTable::build(&word_piece(true)).expect("table");
        assert_eq!(table.step_texts(3, false), Some((" hello", "hello")));
        assert_eq!(table.step_texts(4, false), Some(("ing", "##ing")));
        assert_eq!(table.step_texts(6, false), Some((".", ".")));
        assert_eq!(table.step_texts(12, false), Some(("'s", "'s")));
        assert_eq!(table.step_texts(10, false), Some((" '", "'")));
        assert_eq!(table.step_texts(1, false), Some((" [CLS]", "[CLS]")));
        assert_eq!(table.step_texts(1, true), None, "a skipped special");
        assert_eq!(
            table.step_texts(19, false),
            None,
            "a continuation with no text"
        );
        assert_eq!(
            table.step_texts(20, false),
            None,
            "text ending in U+FFFD is held"
        );
        assert_eq!(table.step_texts(999, false), None);
        let table = TokenTextTable::build(&metaspace(PrependScheme::Always)).expect("table");
        assert_eq!(table.step_texts(3, false), Some((" hello", "hello")));
        assert_eq!(table.step_texts(8, false), Some(("he llo", "hello")));
        assert_eq!(table.step_texts(7, false), Some((" ", "")));
    }

    #[test]
    fn a_stream_steps_as_the_crate_steps() {
        for (name, tokenizer) in every_tokenizer() {
            let vocabulary = tokenizer.get_vocab_size(true) as u32;
            let smg: Arc<dyn Tokenizer> =
                Arc::new(HuggingFaceTokenizer::from_tokenizer(tokenizer.clone()));
            let windowed = ForwardingTokenizer::window_only(Arc::clone(&smg));
            let mut state = 0x1234_5678_9ABC_DEF1u64;
            for round in 0..1_500 {
                let ids = random_ids(&mut state, round % 13, vocabulary);
                for skip in [false, true] {
                    let mut window = Vec::new();
                    let mut prefix = String::new();
                    let mut prefix_index = 0;
                    let want: Vec<String> = ids
                        .iter()
                        .map(|&id| {
                            tokenizers::tokenizer::step_decode_stream(
                                &tokenizer,
                                vec![id],
                                skip,
                                &mut window,
                                &mut prefix,
                                &mut prefix_index,
                            )
                            .expect("the crate's step")
                            .unwrap_or_default()
                        })
                        .collect();
                    let want_full = tokenizer.decode(&ids, skip).expect("decode");
                    for (road, tok) in [("direct", &smg), ("window", &windowed)] {
                        let mut sequence = Sequence::new_with_options(Arc::clone(tok), skip);
                        let got: Vec<String> = ids
                            .iter()
                            .map(|&id| sequence.append_token(id).expect("step"))
                            .collect();
                        assert_eq!(got, want, "{name} ({road}): ids {ids:?} skip {skip}");
                        let tail = sequence.finish().expect("finish");
                        assert_eq!(
                            got.concat() + &tail,
                            want_full,
                            "{name} ({road}): ids {ids:?} skip {skip}: the stream and the end add up to the decode"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_ids_are_those_of_the_full_encode() {
        let texts = [
            "Hello world.",
            "I don't know, do you? I've a résumé!",
            "[CLS] hello [SEP] a b ' s",
            "héllo wörld ,,, '''s",
            "",
        ];
        for (name, tokenizer) in every_tokenizer() {
            let smg = HuggingFaceTokenizer::from_tokenizer(tokenizer.clone());
            for text in texts {
                for specials in [false, true] {
                    let want = tokenizer.encode(text, specials).expect("encode");
                    let got = Encoder::encode(&smg, text, specials).expect("encode");
                    assert_eq!(
                        got.token_ids(),
                        want.get_ids(),
                        "{name}: {text:?} {specials}"
                    );
                    let got = Encoder::encode_batch(&smg, &[text, "do"], specials).expect("batch");
                    assert_eq!(got[0].token_ids(), want.get_ids(), "{name}: batch {text:?}");
                }
            }
        }
    }

    #[test]
    fn other_decoders_keep_the_tokenizers_decode() {
        let mut tokenizer = word_piece(true);
        tokenizer.with_decoder(Some(ByteLevel::default()));
        assert!(!TokenTextTable::applies(&tokenizer));
        assert!(TokenTextTable::build(&tokenizer).is_none());
        let mut tokenizer = metaspace(PrependScheme::Always);
        tokenizer.with_decoder(None::<DecoderWrapper>);
        assert!(!TokenTextTable::applies(&tokenizer));
        assert!(TokenTextTable::build(&tokenizer).is_none());
        // A Metaspace decoder inside a Sequence (carrying Strip, etc.) stays out.
        let mut chained = metaspace(PrependScheme::Always);
        chained.with_decoder(Some(DecoderWrapper::Sequence(DecoderSequence::new(vec![
            Metaspace::new('\u{2581}', PrependScheme::Always, true).into(),
            Strip::new(' ', 1, 0).into(),
        ]))));
        assert!(!TokenTextTable::applies(&chained));
        assert!(TokenTextTable::build(&chained).is_none());
    }

    /// A Metaspace vocabulary with every edge case of the step rules: specials, `<unk>`, a
    /// normalized special whose lowercase spelling is kept, lone, double, internal and trailing
    /// markers, an empty piece, U+FFFD in the middle and at the end (`x\u{FFFD}\u{2581}`: `first`
    /// ends in U+FFFD, `later` in a space), a special ending in U+FFFD, combining and joining
    /// characters, strip-rule added tokens, and an id gap.
    fn rich_metaspace(marker: char, scheme: PrependScheme) -> HfTokenizer {
        let m = marker.to_string();
        let pieces: Vec<String> = vec![
            "<pad>".into(),           // 0: special
            "</s>".into(),            // 1: special
            "<unk>".into(),           // 2: special
            m.clone(),                // 3: lone marker
            format!("{m}{m}"),        // 4: double marker
            format!("{m}hello"),      // 5: marked word
            format!("{m}world"),      // 6: marked word
            "he".into(),              // 7: unmarked
            format!("he{m}llo"),      // 8: internal marker
            format!("end{m}"),        // 9: trailing marker
            String::new(),            // 10: empty piece
            format!("{m}a\u{FFFD}b"), // 11: U+FFFD inside
            format!("{m}x\u{FFFD}"),  // 12: ends in U+FFFD
            "\u{FFFD}".into(),        // 13: lone U+FFFD
            format!("x\u{FFFD}{m}"),  // 14: first ends in U+FFFD, later ends in space
            format!("{m}e"),          // 15: base before combining mark
            "\u{0301}".into(),        // 16: combining acute
            "\u{200D}".into(),        // 17: ZWJ
            format!("{m}sp\u{FFFD}"), // 18: special ending in U+FFFD
        ];
        let model = Unigram::from(
            pieces
                .iter()
                .enumerate()
                .map(|(i, p)| (p.clone(), -(i as f64) - 1.0))
                .collect(),
            Some(2),
            false,
        )
        .expect("unigram");
        let mut tokenizer = HfTokenizer::new(model);
        tokenizer
            .with_normalizer(Some(Lowercase))
            .expect("normalizer");
        tokenizer.with_pre_tokenizer(Some(Metaspace::new(marker, scheme, true)));
        tokenizer.with_decoder(Some(Metaspace::new(marker, scheme, true)));
        tokenizer
            .add_special_tokens([
                AddedToken::from("<pad>", true),
                AddedToken::from("</s>", true),
                AddedToken::from("<unk>", true),
                AddedToken::from(format!("{m}sp\u{FFFD}"), true),
                // Normalized special: `Lowercase` turns its spelling to `<up>`,
                // which `is_special_token` does not treat as special, so decode
                // keeps it even when `skip_special_tokens` is on.
                AddedToken::from("<UP>", true).normalized(true), // 19
            ])
            .expect("specials");
        tokenizer
            .add_tokens([AddedToken::from(format!("{m}<strip>"), false)
                .lstrip(true)
                .rstrip(true)
                .single_word(true)]) // 20
            .expect("added");
        tokenizer
    }

    /// Runs `main`'s window step (`Decoder::decode_step_into` + `finish_[unseeded_]decode`)
    /// directly on `tokenizer`, giving `(per-step outputs, finish output)` with no test hook.
    fn window_stream(
        tokenizer: &dyn Tokenizer,
        seed: &[u32],
        ids: &[u32],
        skip: bool,
    ) -> (Vec<(bool, String)>, String) {
        let mut retained = seed.to_vec();
        let mut prefix = String::new();
        let mut prefix_index = seed.len();
        let mut steps = Vec::with_capacity(ids.len());
        for &id in ids {
            let mut out = String::new();
            let step = tokenizer
                .decode_step_into(
                    id,
                    &mut retained,
                    &mut prefix,
                    &mut prefix_index,
                    skip,
                    false,
                    &mut out,
                )
                .expect("window step");
            steps.push((step.appended, out));
        }
        let tail = if seed.is_empty() {
            tokenizer
                .finish_unseeded_decode(&mut retained, &mut prefix, &mut prefix_index, skip)
                .expect("window finish")
        } else {
            tokenizer
                .finish_decode(&mut retained, &mut prefix, &mut prefix_index, skip)
                .expect("window finish")
        };
        (steps, tail.into_text())
    }

    /// Every `Later` flag matches its token's kind and text; standalone decoders (cached or not)
    /// give `sequence_decoder` and no `incremental_decoder`, so logprob replay keeps its window.
    #[test]
    fn the_packed_later_flags_classify_every_token_kind() {
        let hf = rich_metaspace('\u{2581}', PrependScheme::Always);
        let table = TokenTextTable::build(&hf).expect("table");
        assert_eq!(table.later[5].flag(), TEXT_PLAIN, "plain marked word");
        assert_eq!(
            table.later[3].flag(),
            TEXT_PLAIN,
            "lone marker has later = space"
        );
        assert_eq!(table.later[11].flag(), TEXT_PLAIN, "U+FFFD in the middle");
        assert_eq!(
            table.later[14].flag(),
            TEXT_PLAIN,
            "first ends in U+FFFD, later ends in space"
        );
        assert_eq!(table.later[0].flag(), SPECIAL_PLAIN, "plain special");
        assert_eq!(table.later[2].flag(), SPECIAL_PLAIN, "<unk> is special");
        assert_eq!(
            table.later[19].flag(),
            TEXT_PLAIN,
            "normalized special whose decode spelling is kept"
        );
        assert_eq!(table.later[10].flag(), TEXT_ODD, "empty piece");
        assert_eq!(table.later[12].flag(), TEXT_ODD, "piece ending in U+FFFD");
        assert_eq!(table.later[13].flag(), TEXT_ODD, "lone U+FFFD");
        assert_eq!(
            table.later[18].flag(),
            SPECIAL_ODD,
            "special ending in U+FFFD"
        );
        // Oversized length rejected.
        assert!(Later::try_new(Token::Text, 0, MAX_LATER_LEN + 1, "x").is_none());
        // Absent slot from a vocabulary gap (ids 0, 1 and 5 present; ids 2..5 absent).
        let gapped_json = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "<unk>", "vocab": {"<unk>": 0, "\u{2581}a": 1, "\u{2581}far": 5}},
            "decoder": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true}
        });
        let gapped =
            HfTokenizer::from_bytes(serde_json::to_vec(&gapped_json).expect("json")).expect("tok");
        let gap_table = TokenTextTable::build(&gapped).expect("gap table");
        assert_eq!(gap_table.later[1].flag(), TEXT_PLAIN);
        assert_eq!(gap_table.later[2].flag(), ABSENT, "gap id is ABSENT");
        assert_eq!(gap_table.later[5].flag(), TEXT_PLAIN);
        let gap_smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(gapped));
        for ids in [&[2u32, 1][..], &[1, 2, 5][..]] {
            let (want, want_tail) = window_stream(gap_smg.as_ref(), &[], ids, false);
            let mut seq = Sequence::new(Arc::clone(&gap_smg));
            let got: Vec<(bool, String)> = ids
                .iter()
                .map(|&id| {
                    let mut out = String::new();
                    (seq.append_token_into(id, &mut out).expect("gap"), out)
                })
                .collect();
            assert_eq!(got, want, "gap ids {ids:?}");
            assert_eq!(seq.finish().expect("gap finish"), want_tail);
        }
        let wp_table = TokenTextTable::build(&word_piece(true)).expect("wp table");
        assert_eq!(wp_table.later[19].flag(), TEXT_ODD, "WordPiece empty ##");
        assert_eq!(wp_table.later[20].flag(), TEXT_ODD, "WordPiece x+U+FFFD");
        assert_eq!(wp_table.later[1].flag(), SPECIAL_PLAIN, "WordPiece [CLS]");
        let smg = HuggingFaceTokenizer::from_tokenizer(hf);
        assert!(Decoder::incremental_decoder(&smg, false).is_none());
        assert!(Decoder::incremental_decoder(&smg, true).is_none());
        assert!(Decoder::sequence_decoder(&smg, false).is_some());
        assert!(Decoder::sequence_decoder(&smg, true).is_some());
        let cached =
            crate::cache::CachedTokenizer::new(Arc::new(smg), crate::CacheConfig::default());
        assert!(Decoder::incremental_decoder(&cached, false).is_none());
        assert!(Decoder::sequence_decoder(&cached, false).is_some());
        assert!(Decoder::sequence_decoder(&cached, true).is_some());
        for cleanup in [true, false] {
            let wp_smg = HuggingFaceTokenizer::from_tokenizer(word_piece(cleanup));
            assert!(Decoder::incremental_decoder(&wp_smg, false).is_none());
            assert!(Decoder::incremental_decoder(&wp_smg, true).is_none());
            assert!(Decoder::sequence_decoder(&wp_smg, false).is_some());
            assert!(Decoder::sequence_decoder(&wp_smg, true).is_some());
            let wp_cached =
                crate::cache::CachedTokenizer::new(Arc::new(wp_smg), crate::CacheConfig::default());
            assert!(Decoder::incremental_decoder(&wp_cached, false).is_none());
            assert!(Decoder::sequence_decoder(&wp_cached, false).is_some());
            assert!(Decoder::sequence_decoder(&wp_cached, true).is_some());
        }
    }

    /// `Sequence` (direct, cached, inside `StopSequenceDecoder`) emits the window step's bytes at
    /// every step and at `finish`, over the Metaspace edge cases, all prepend schemes, seed shapes
    /// and reuse.
    #[test]
    fn metaspace_stream_matches_the_window_step_on_every_edge_case() {
        use crate::{
            cache::CachedTokenizer,
            stop::{SequenceDecoderStep, StopSequenceConfig, StopSequenceDecoder},
            CacheConfig,
        };

        let seeds: &[&[u32]] = &[
            &[],
            &[0],
            &[0, 1, 2, 999],
            &[3],
            &[3, 3],
            &[5],
            &[12],
            &[5, 12],
            &[5, 12, 10],
            &[5, 12, 3],
            &[14],
            &[5, 14],
            &[18],
            &[5, 18],
            &[19],
        ];
        let sequences: &[&[u32]] = &[
            &[],
            &[0],
            &[2],
            &[3],
            &[3, 3],
            &[3, 5],
            &[3, 0, 5],
            &[3, 12, 6],
            &[4, 5],
            &[5, 3, 6],
            &[5, 3, 0, 6],
            &[5, 3, 12],
            &[5, 12],
            &[5, 12, 0],
            &[5, 12, 10],
            &[5, 12, 13, 6],
            &[14, 6],
            &[5, 14, 6],
            &[10, 5],
            &[11, 6],
            &[15, 16, 17, 6],
            &[18, 6],
            &[0, 18, 0, 6],
            &[0, 19, 5],
            &[5, 19, 6],
            &[20, 5],
            &[999, u32::MAX, 5],
            &[5, 999, 6],
        ];

        for (marker, scheme) in [
            ('\u{2581}', PrependScheme::Always),
            ('\u{2581}', PrependScheme::First),
            ('\u{2581}', PrependScheme::Never),
            ('_', PrependScheme::Always),
        ] {
            let hf = rich_metaspace(marker, scheme);
            let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
            let cached: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
                Arc::clone(&smg),
                CacheConfig::default(),
            ));
            let cached_twice: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
                Arc::clone(&cached),
                CacheConfig::default(),
            ));
            let forwarded = ForwardingTokenizer::forwarding(Arc::clone(&smg));

            for &seed in seeds {
                for &ids in sequences {
                    for skip in [false, true] {
                        let (want_steps, want_tail) = window_stream(smg.as_ref(), seed, ids, skip);
                        for (wrap, tok) in [
                            ("direct", &smg),
                            ("cached", &cached),
                            ("cached_twice", &cached_twice),
                            ("forwarded", &forwarded),
                        ] {
                            // `append_token_into`
                            let mut seq = if seed.is_empty() {
                                Sequence::new_with_options(Arc::clone(tok), skip)
                            } else {
                                Sequence::with_tokens_and_options(
                                    Arc::clone(tok),
                                    seed.to_vec(),
                                    skip,
                                )
                            };
                            let mut got_steps = Vec::with_capacity(ids.len());
                            for &id in ids {
                                let mut out = String::new();
                                let appended = seq.append_token_into(id, &mut out).expect("into");
                                got_steps.push((appended, out));
                            }
                            assert_eq!(
                                seq.token_ids(),
                                seed,
                                "{wrap} must stream without retaining generated ids in the window"
                            );
                            let got_tail = seq.finish().expect("finish");
                            assert_eq!(
                                got_steps, want_steps,
                                "{wrap} {scheme:?} seed={seed:?} ids={ids:?} skip={skip}"
                            );
                            assert_eq!(
                                got_tail, want_tail,
                                "{wrap} finish {scheme:?} seed={seed:?} ids={ids:?} skip={skip}"
                            );

                            // Reuse after `finish` (and `clear`) acts as a fresh unseeded stream.
                            seq.clear();
                            let mut owned_steps = Vec::with_capacity(ids.len());
                            for &id in ids {
                                let text = seq.append_token(id).expect("owned");
                                owned_steps.push((!text.is_empty(), text));
                            }
                            assert!(
                                seq.token_ids().is_empty(),
                                "{wrap} reused stream must retain no window ids"
                            );
                            let owned_tail = seq.finish().expect("owned finish");
                            let (fresh_steps, fresh_tail) =
                                window_stream(smg.as_ref(), &[], ids, skip);
                            assert_eq!(owned_steps, fresh_steps);
                            assert_eq!(owned_tail, fresh_tail);
                        }
                    }
                }
            }

            // Through `StopSequenceDecoder` (`new` and `for_stop_matching`, direct and cached).
            for &ids in sequences {
                for skip in [false, true] {
                    let (want_steps, want_tail) = window_stream(smg.as_ref(), &[], ids, skip);
                    for (wrap, tok) in [("direct", &smg), ("cached", &cached)] {
                        for eager in [false, true] {
                            let cfg = StopSequenceConfig::default();
                            let mut dec = if eager {
                                StopSequenceDecoder::for_stop_matching(Arc::clone(tok), cfg, skip)
                            } else {
                                StopSequenceDecoder::new(Arc::clone(tok), cfg, skip)
                            };
                            let mut got_steps = Vec::with_capacity(ids.len());
                            for &id in ids {
                                let mut out = String::new();
                                let step = dec.process_token_into(id, &mut out).expect("stop step");
                                let appended = matches!(
                                    step,
                                    SequenceDecoderStep::Text
                                        | SequenceDecoderStep::StoppedWithText
                                );
                                got_steps.push((appended, out));
                            }
                            assert_eq!(
                                dec.sequence_window_len(),
                                0,
                                "stop {wrap} eager={eager} must not retain a decode window"
                            );
                            let mut tail = String::new();
                            dec.finish_into(&mut tail).expect("stop finish");
                            assert_eq!(
                                got_steps, want_steps,
                                "stop {wrap} eager={eager} {scheme:?} ids={ids:?} skip={skip}"
                            );
                            assert_eq!(
                                tail, want_tail,
                                "stop finish {wrap} eager={eager} {scheme:?} ids={ids:?} skip={skip}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Reusing a `Sequence` after `finish` without `clear` starts a fresh stream: the next marked
    /// word drops its marker and held U+FFFD text is not re-emitted.
    #[test]
    fn reusing_a_sequence_after_finish_without_clear_starts_fresh() {
        let hf = rich_metaspace('\u{2581}', PrependScheme::Always);
        let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        for skip in [false, true] {
            // Plain stream finished, then reused without `clear`.
            let mut seq = Sequence::new_with_options(Arc::clone(&smg), skip);
            let mut out = String::new();
            assert!(seq.append_token_into(5, &mut out).expect("first"));
            assert_eq!(out, "hello");
            assert_eq!(seq.finish().expect("finish"), "");
            out.clear();
            assert!(seq.append_token_into(6, &mut out).expect("reused"));
            assert_eq!(out, "world", "reused stream must drop the leading marker");
            assert_eq!(seq.finish().expect("second finish"), "");

            // Held U+FFFD stream finished, then reused without `clear`.
            let mut seq = Sequence::new_with_options(Arc::clone(&smg), skip);
            out.clear();
            assert!(seq.append_token_into(5, &mut out).expect("first"));
            assert_eq!(out, "hello");
            out.clear();
            assert!(!seq.append_token_into(12, &mut out).expect("held"));
            assert_eq!(out, "");
            assert_eq!(seq.finish().expect("finish held"), " x\u{FFFD}");
            out.clear();
            assert!(seq.append_token_into(6, &mut out).expect("reused"));
            assert_eq!(
                out, "world",
                "reused stream after held finish must not re-emit pending or prepend space"
            );
            assert_eq!(seq.finish().expect("second finish"), "");
        }
    }

    /// A wrapper forwarding `sequence_decoder` and returning itself from `as_any` seeds
    /// `TokenTextStream` as the direct tokenizer and window step do, also for a seed ending in
    /// U+FFFD.
    #[test]
    fn forwarding_wrapper_seeds_metaspace_without_downcasting() {
        use crate::{cache::CachedTokenizer, CacheConfig};

        let hf = rich_metaspace('\u{2581}', PrependScheme::Always);
        let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        let cached: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
            Arc::clone(&smg),
            CacheConfig::default(),
        ));
        let cached_twice: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
            Arc::clone(&cached),
            CacheConfig::default(),
        ));
        let forwarded = ForwardingTokenizer::forwarding(Arc::clone(&smg));
        assert!(forwarded
            .as_any()
            .downcast_ref::<HuggingFaceTokenizer>()
            .is_none());
        assert!(forwarded
            .as_any()
            .downcast_ref::<CachedTokenizer>()
            .is_none());

        for skip in [false, true] {
            let (want_steps, want_tail) = window_stream(smg.as_ref(), &[5, 12], &[6], skip);
            assert_eq!(
                want_steps,
                vec![(true, "hello x\u{FFFD} world".to_string())]
            );
            for (wrap, tok) in [
                ("direct", &smg),
                ("cached", &cached),
                ("cached_twice", &cached_twice),
                ("forwarded", &forwarded),
            ] {
                let mut seq = Sequence::with_tokens_and_options(Arc::clone(tok), vec![5, 12], skip);
                let mut out = String::new();
                let appended = seq.append_token_into(6, &mut out).expect("step");
                assert_eq!(
                    (appended, out),
                    want_steps[0],
                    "{wrap} seed [5, 12] + 6 skip={skip}"
                );
                assert_eq!(
                    seq.token_ids(),
                    &[5, 12],
                    "{wrap} must retain only seed ids"
                );
                assert_eq!(seq.finish().expect("finish"), want_tail);
            }
        }
    }

    /// An unseeded Metaspace `Sequence` (bare, cached or forwarded) retains no ids after a plain
    /// token and `StopSequenceDecoder` keeps a zero window, catching any fallback to the window.
    #[test]
    fn unseeded_metaspace_stream_retains_no_window_ids() {
        use crate::{
            cache::CachedTokenizer,
            stop::{SequenceDecoderStep, StopSequenceConfig, StopSequenceDecoder},
            CacheConfig,
        };

        let hf = rich_metaspace('\u{2581}', PrependScheme::Always);
        let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        let cached: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
            Arc::clone(&smg),
            CacheConfig::default(),
        ));
        let cached_twice: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
            Arc::clone(&cached),
            CacheConfig::default(),
        ));
        let forwarded = ForwardingTokenizer::forwarding(Arc::clone(&smg));

        for skip in [false, true] {
            for (wrap, tok) in [
                ("direct", &smg),
                ("cached", &cached),
                ("cached_twice", &cached_twice),
                ("forwarded", &forwarded),
            ] {
                let mut seq = Sequence::new_with_options(Arc::clone(tok), skip);
                assert_eq!(seq.append_token(5).expect("plain"), "hello");
                assert_eq!(seq.len(), 1);
                assert!(
                    seq.token_ids().is_empty(),
                    "{wrap} skip={skip} must not populate the decode window"
                );
                assert_eq!(seq.finish().expect("finish"), "");

                for eager in [false, true] {
                    let cfg = StopSequenceConfig::default();
                    let mut dec = if eager {
                        StopSequenceDecoder::for_stop_matching(Arc::clone(tok), cfg, skip)
                    } else {
                        StopSequenceDecoder::new(Arc::clone(tok), cfg, skip)
                    };
                    let mut out = String::new();
                    let step = dec.process_token_into(5, &mut out).expect("stop plain");
                    assert_eq!(step, SequenceDecoderStep::Text);
                    assert_eq!(out, "hello");
                    assert_eq!(
                        dec.sequence_window_len(),
                        0,
                        "stop {wrap} eager={eager} skip={skip} must keep window len 0"
                    );
                    out.clear();
                    dec.finish_into(&mut out).expect("stop finish");
                    assert!(out.is_empty());
                }
            }
        }
    }

    /// Direct `TokenTextStream::seed` holds seed-held U+FFFD text back from an immediate
    /// `finish_into`, rebuilds from `ids` after stepping, clears its guard on a slow step, and
    /// keeps the window's bytes when a settling token follows.
    #[test]
    fn metaspace_stream_direct_seed_suppresses_immediate_finish_and_clears_on_step() {
        let hf = rich_metaspace('\u{2581}', PrependScheme::Always);
        let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        for skip in [false, true] {
            // Immediate finish releases nothing and resets cleanly.
            let mut dec = smg.sequence_decoder(skip).expect("metaspace stream");
            dec.seed(&[5, 12]).expect("seed");
            let mut out = String::new();
            assert!(!dec.finish_into(&mut out).expect("immediate finish"));
            assert_eq!(out, "");
            assert_eq!(dec.step(5).expect("fresh after finish"), "hello");

            // Fresh seed + settling token matches the window step.
            let mut dec = smg.sequence_decoder(skip).expect("metaspace stream");
            dec.seed(&[5, 12]).expect("seed");
            assert_eq!(dec.step(6).expect("settle"), "hello x\u{FFFD} world");

            // Re-seeding a stepped stream rebuilds state from `ids` alone.
            let mut dec = smg.sequence_decoder(skip).expect("metaspace stream");
            assert_eq!(dec.step(5).expect("step 5"), "hello");
            dec.seed(&[0]).expect("re-seed with special");
            let expected = if skip { "world" } else { " world" };
            assert_eq!(dec.step(6).expect("step 6"), expected);

            // Stepping another held token clears the immediate-finish guard so
            // `finish_into` flushes the combined held tail.
            let mut dec = smg.sequence_decoder(skip).expect("metaspace stream");
            dec.seed(&[5, 12]).expect("seed");
            assert_eq!(dec.step(12).expect("held step"), "");
            let mut tail = String::new();
            assert!(dec.finish_into(&mut tail).expect("tail after step"));
            assert_eq!(tail, "hello x\u{FFFD} x\u{FFFD}");
        }
    }

    /// Default `IncrementalDecoder::seed` steps a fresh or reset decoder without output and leaves
    /// held state at `finish_into` as documented unless the caller calls `reset()`.
    #[test]
    fn default_incremental_decoder_seed_steps_and_finishes_as_documented() {
        struct HoldDecoder {
            held: String,
        }
        impl IncrementalDecoder for HoldDecoder {
            fn step(&mut self, token_id: TokenIdType) -> Result<String> {
                match token_id {
                    1 => {
                        self.held.push('h');
                        Ok(String::new())
                    }
                    2 => {
                        let mut out = std::mem::take(&mut self.held);
                        out.push('!');
                        Ok(out)
                    }
                    _ => Ok(String::new()),
                }
            }
            fn finish_into(&mut self, out: &mut String) -> Result<bool> {
                if self.held.is_empty() {
                    return Ok(false);
                }
                out.push_str(&self.held);
                self.held.clear();
                Ok(true)
            }
            fn reset(&mut self) {
                self.held.clear();
            }
        }

        let mut dec = HoldDecoder {
            held: String::new(),
        };
        dec.seed(&[1]).expect("seed fresh");
        assert_eq!(dec.step(2).expect("step 2"), "h!");

        // As documented, a decoder using only the default `seed` may release
        // seed-held state on `finish_into` unless the caller calls `reset()`.
        dec.reset();
        dec.seed(&[1]).expect("seed after reset");
        let mut out = String::new();
        assert!(dec.finish_into(&mut out).expect("default finish"));
        assert_eq!(out, "h");

        dec.reset();
        dec.seed(&[1]).expect("seed then reset");
        dec.reset();
        out.clear();
        assert!(!dec.finish_into(&mut out).expect("finish after reset"));
        assert_eq!(out, "");
    }

    /// The original forward walk over every seed id, kept as the oracle for
    /// the backward tail read in [`TokenTextStream::seed`].
    fn seed_forward_oracle(
        table: &TokenTextTable,
        skip_special_tokens: bool,
        ids: &[TokenIdType],
    ) -> (bool, String, u8, bool) {
        let mut seen_kept = false;
        let mut ends_fffd = false;
        for &id in ids {
            let Some(index) = table.kept(id, skip_special_tokens) else {
                continue;
            };
            let piece = if seen_kept {
                table.later_text(table.later[index])
            } else {
                seen_kept = true;
                table.text_of(table.first[index])
            };
            if !piece.is_empty() {
                ends_fffd = piece.ends_with('\u{FFFD}');
            }
        }
        let mut pending = String::new();
        let fast_limit = if !seen_kept {
            0
        } else if ends_fffd {
            table.render_into(ids, skip_special_tokens, &mut pending);
            0
        } else {
            active_limit(skip_special_tokens)
        };
        let seed_held = !pending.is_empty();
        (seen_kept, pending, fast_limit, seed_held)
    }

    /// The backward tail read in [`TokenTextStream::seed`] leaves the same `(seen_kept, pending,
    /// fast_limit, seed_held)` as the forward walk, and `Sequence` the window step's output, over
    /// three Metaspace vocabularies (`Always`, `First`, `Never`).
    #[test]
    fn metaspace_seed_tail_matches_forward_oracle_and_window_step() {
        let schemes = [
            ("always", PrependScheme::Always),
            ("first", PrependScheme::First),
            ("never", PrependScheme::Never),
        ];
        // All 21 ids of `rich_metaspace` plus three absent ids (just past,
        // sparse gap, and `u32::MAX`).
        let pool: [u32; 24] = [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            99,
            u32::MAX,
        ];
        // `SEED_ORACLE_SEEDS` opts into a longer run (it must be a count).
        let total_random: usize = std::env::var("SEED_ORACLE_SEEDS").map_or(15_000, |seeds| {
            seeds
                .parse()
                .unwrap_or_else(|e| panic!("SEED_ORACLE_SEEDS={seeds}: not a count: {e}"))
        });
        let per_vocab = total_random.div_ceil(schemes.len());

        let mut rng = 0x5EED_7A11_2026_1215u64;
        let next_u64 = |state: &mut u64| -> u64 {
            let mut x = *state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *state = x;
            x
        };

        for (name, scheme) in schemes {
            let hf = rich_metaspace('\u{2581}', scheme);
            let table = TokenTextTable::build(&hf).expect("metaspace table");
            let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));

            let check_seed = |seed: &[u32], skip: bool, check_window: bool| {
                let want = seed_forward_oracle(&table, skip, seed);
                let mut stream = TokenTextStream::new(Arc::clone(&table), skip);
                stream.seed(seed).expect("tail seed");
                let got = (
                    stream.seen_kept,
                    stream.pending.clone(),
                    stream.fast_limit,
                    stream.seed_held,
                );
                assert_eq!(got, want, "{name} skip={skip} seed={seed:?}");

                if check_window {
                    let follow = [5u32, 3, 12, 6];
                    let (want_steps, want_tail) = window_stream(&*smg, seed, &follow, skip);
                    let mut seq =
                        Sequence::with_tokens_and_options(Arc::clone(&smg), seed.to_vec(), skip);
                    let mut got_steps = Vec::with_capacity(follow.len());
                    for &id in &follow {
                        let mut piece = String::new();
                        let appended = seq.append_token_into(id, &mut piece).expect("step");
                        got_steps.push((appended, piece));
                    }
                    let got_tail = seq.finish().expect("finish");
                    assert_eq!(got_steps, want_steps, "{name} skip={skip} seed={seed:?}");
                    assert_eq!(got_tail, want_tail, "{name} skip={skip} seed={seed:?}");
                }
            };

            // Targeted boundary seeds: empty, every single token, `x\u{FFFD}\u{2581}`
            // as first kept vs later kept, lone marker first vs later, and U+FFFD
            // placed at every distance from the end behind empty/skipped tails.
            for skip in [false, true] {
                check_seed(&[], skip, true);
                for &id in &pool {
                    check_seed(&[id], skip, true);
                    check_seed(&[0, id], skip, true);
                    check_seed(&[5, id], skip, true);
                }
                for fffd in [12u32, 13, 14, 18] {
                    for tail_fill in [0u32, 10, 3, 21, 5] {
                        for dist in 0..=6 {
                            let mut seed = vec![0u32, 1, fffd];
                            seed.extend(std::iter::repeat_n(tail_fill, dist));
                            check_seed(&seed, skip, true);
                        }
                    }
                }
            }

            // Random seeds across every piece kind, length 0..=16.
            let mut seed = Vec::with_capacity(16);
            for round in 0..per_vocab {
                let skip = (round & 1) == 1;
                let len = (next_u64(&mut rng) as usize) % 17;
                seed.clear();
                for _ in 0..len {
                    let pick = pool[(next_u64(&mut rng) as usize) % pool.len()];
                    seed.push(pick);
                }
                check_seed(&seed, skip, round < 200);
            }
        }
    }

    /// A Metaspace vocabulary with oversized plain, U+FFFD-ending and special tokens, and tokens
    /// past the store-offset bound, stays on `TokenTextTable` via `overflow` spans and matches
    /// `window_stream` through every reader and decoder, seeded and unseeded.
    #[test]
    fn oversized_entries_keep_token_text_table_and_match_window_decoder() {
        use std::any::Any;

        use crate::{
            stop::{StopSequenceConfig, StopSequenceDecoder},
            traits::SpecialTokens,
        };

        struct OverMsTok {
            inner: Arc<HuggingFaceTokenizer>,
            table: Arc<TokenTextTable>,
        }
        impl Encoder for OverMsTok {
            fn encode(&self, input: &str, add_special: bool) -> Result<Encoding> {
                self.inner.encode(input, add_special)
            }
            fn encode_batch(&self, inputs: &[&str], add_special: bool) -> Result<Vec<Encoding>> {
                self.inner.encode_batch(inputs, add_special)
            }
        }
        impl Decoder for OverMsTok {
            fn decode(&self, ids: &[TokenIdType], skip: bool) -> Result<String> {
                Ok(self.table.render(ids, skip))
            }
            fn sequence_decoder(&self, skip: bool) -> Option<Box<dyn IncrementalDecoder>> {
                Some(Box::new(TokenTextStream::new(
                    Arc::clone(&self.table),
                    skip,
                )))
            }
        }
        impl Tokenizer for OverMsTok {
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn get_special_tokens(&self) -> &SpecialTokens {
                self.inner.get_special_tokens()
            }
            fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
                self.inner.token_to_id(token)
            }
            fn id_to_token(&self, id: TokenIdType) -> Option<String> {
                self.inner.id_to_token(id)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }

        let m = '\u{2581}';
        let pieces: Vec<String> = vec![
            "<pad>".into(),                   // 0: packed special (5 B; store end 5)
            format!("{m}hi"),                 // 1: packed plain text (3 B; store end 8)
            format!("{m}OVER_PLAIN_TOKEN"), // 2: len-overflow plain text (17 B; store end 25, first packed)
            format!("{m}OVER_FFFD_\u{FFFD}"), // 3: len-overflow U+FFFD text (14 B; store end 39, first packed)
            format!("{m}<|OVER_SPEC|>"), // 4: len-overflow special text (14 B; store end 53, first packed)
            format!("{m}tail_store"),    // 5: store-offset-overflow plain text (both spans spill)
            format!("{m}x\u{FFFD}"),     // 6: store-offset-overflow U+FFFD text (both spans spill)
        ];
        let model = Unigram::from(
            pieces
                .iter()
                .enumerate()
                .map(|(i, p)| (p.clone(), -(i as f64) - 1.0))
                .collect(),
            Some(0),
            false,
        )
        .expect("unigram");
        let mut hf = HfTokenizer::new(model);
        hf.with_decoder(Some(Metaspace::new(m, PrependScheme::Always, true)));
        hf.add_special_tokens([
            AddedToken::from("<pad>", true),
            AddedToken::from(format!("{m}<|OVER_SPEC|>"), true),
        ])
        .expect("specials");

        // Limits (max_end=53, max_len=8): ids 2..=4 spill `later` on length
        // alone (their `first` stays packed, matching a real 16 MiB entry);
        // ids 5..=6 spill both spans on the store offset (7 overflow slots).
        let table = TokenTextTable::build_with_limits(&hf, 53, 8).expect("table");
        assert_eq!(table.overflow.len(), 7, "overflow={}", table.overflow.len());
        for id in [2usize, 3, 4] {
            assert_ne!(
                table.first[id].0,
                u32::MAX,
                "id {id} first span must stay packed while later spills on length"
            );
        }
        for id in [5usize, 6] {
            assert_eq!(
                table.first[id].0,
                u32::MAX,
                "id {id} first span must spill on store offset"
            );
        }
        for id in [2usize, 3, 4, 5, 6] {
            assert!(
                table.later[id].flag().wrapping_sub(TEXT_PLAIN) >= 2,
                "overflow id {id} must never pass fast compare"
            );
        }
        assert!(table.skips(4, true));
        assert!(!table.skips(4, false));
        assert!(table.ends_in_replacement(3, true));
        assert!(table.ends_in_replacement(6, true));
        assert!(!table.ends_in_replacement(2, true));
        assert!(table.step_texts(2, false).is_none());
        assert_eq!(table.step_texts(1, false), Some((" hi", "hi")));

        let inner = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        let wrapped: Arc<dyn Tokenizer> = Arc::new(OverMsTok {
            inner: Arc::clone(&inner),
            table: Arc::clone(&table),
        });

        let cases: &[(&[u32], &[u32])] = &[
            (&[], &[1, 2, 4, 5, 1]),
            (&[], &[2, 3, 4, 5]),
            (&[], &[4, 2, 3, 6, 1]),
            (&[1, 2], &[4, 3, 5]),
            (&[1, 3], &[4, 5, 2]),
            (&[4, 6], &[2, 5]),
            (&[2], &[3, 3, 1]),
        ];
        for skip in [false, true] {
            for &(seed, ids) in cases {
                let mut full_ids = seed.to_vec();
                full_ids.extend_from_slice(ids);
                assert_eq!(
                    table.render(&full_ids, skip),
                    inner.decode(&full_ids, skip).expect("ref decode"),
                    "render skip={skip} full={full_ids:?}"
                );

                let (want_steps, want_tail) = window_stream(&*inner, seed, ids, skip);

                // 1. Direct TokenTextStream (`step_into` + owned `step`).
                let mut d_into = TokenTextStream::new(Arc::clone(&table), skip);
                let mut d_own = TokenTextStream::new(Arc::clone(&table), skip);
                if !seed.is_empty() {
                    d_into.seed(seed).expect("seed into");
                    d_own.seed(seed).expect("seed own");
                }
                let mut got_steps = Vec::with_capacity(ids.len());
                for &id in ids {
                    let mut out = String::new();
                    let appended = d_into.step_into(id, &mut out).expect("step_into");
                    let own = d_own.step(id).expect("owned step");
                    assert_eq!(own, out, "owned vs step_into skip={skip}");
                    got_steps.push((appended, out));
                }
                let mut tail_into = String::new();
                d_into.finish_into(&mut tail_into).expect("finish_into");
                assert_eq!(
                    got_steps, want_steps,
                    "direct skip={skip} seed={seed:?} ids={ids:?}"
                );
                assert_eq!(
                    tail_into, want_tail,
                    "direct tail skip={skip} seed={seed:?} ids={ids:?}"
                );

                // 2. Sequence.
                let mut seq = if seed.is_empty() {
                    Sequence::new_with_options(Arc::clone(&wrapped), skip)
                } else {
                    Sequence::with_tokens_and_options(Arc::clone(&wrapped), seed.to_vec(), skip)
                };
                let mut seq_steps = Vec::with_capacity(ids.len());
                for &id in ids {
                    let mut out = String::new();
                    let appended = seq.append_token_into(id, &mut out).expect("seq step");
                    seq_steps.push((appended, out));
                }
                let seq_tail = seq.finish().expect("seq finish");
                assert_eq!(
                    seq_steps, want_steps,
                    "seq skip={skip} seed={seed:?} ids={ids:?}"
                );
                assert_eq!(
                    seq_tail, want_tail,
                    "seq tail skip={skip} seed={seed:?} ids={ids:?}"
                );

                // 3. StopSequenceDecoder (unseeded).
                if seed.is_empty() {
                    let mut stop = StopSequenceDecoder::new(
                        Arc::clone(&wrapped),
                        StopSequenceConfig::default(),
                        skip,
                    );
                    let mut sout = String::new();
                    for &id in ids {
                        stop.process_token_into(id, &mut sout).expect("stop step");
                    }
                    stop.flush_into(&mut sout);
                    assert_eq!(
                        sout,
                        table.render(ids, skip),
                        "stop skip={skip} ids={ids:?}"
                    );
                }
            }
        }
    }

    /// An unused 16 MiB entry keeps a Metaspace WordLevel vocabulary on `TokenTextTable` and
    /// `TokenTextStream`: `a` then repeated U+FFFD-ending tokens retains no window ids, and the 16
    /// MiB token streams intact.
    #[test]
    fn a_16_mib_unused_token_keeps_metaspace_table_and_linear_fffd_holds() {
        let big_len = 16 * 1024 * 1024;
        let big_tok = format!("\u{2581}{}", "x".repeat(big_len));
        let definition = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{
                "id": 3,
                "content": "<|eos|>",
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
                    "\u{2581}a": 1,
                    "\u{2581}\u{FFFD}": 2,
                    "<|eos|>": 3,
                    big_tok: 4
                }
            },
            "decoder": {
                "type": "Metaspace",
                "replacement": "\u{2581}",
                "prepend_scheme": "always",
                "split": true
            }
        });
        let hf = HfTokenizer::from_bytes(serde_json::to_vec(&definition).expect("json"))
            .expect("wordlevel metaspace");
        let table = TokenTextTable::build(&hf).expect("16 MiB entry must keep TokenTextTable");
        assert_eq!(table.overflow.len(), 1);
        assert_ne!(table.first[4].0, u32::MAX, "first span stays packed");
        assert_eq!(table.later[4].flag(), TEXT_OVERFLOW);

        let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        assert!(smg.sequence_decoder(true).is_some());

        // Stream `a` then 200 repeated U+FFFD tokens then `a`: window stays empty (linear).
        let mut seq = Sequence::new_with_options(Arc::clone(&smg), true);
        let mut out = String::new();
        assert!(seq.append_token_into(1, &mut out).expect("first a"));
        assert_eq!(out, "a");
        assert!(seq.token_ids().is_empty());
        for _ in 0..200 {
            assert!(!seq.append_token_into(2, &mut out).expect("hold fffd"));
            assert!(seq.token_ids().is_empty(), "direct stream holds no window");
        }
        assert!(seq.append_token_into(1, &mut out).expect("settle a"));
        let mut want = String::from("a");
        for _ in 0..200 {
            want.push_str(" \u{FFFD}");
        }
        want.push_str(" a");
        assert_eq!(out, want);
        assert_eq!(seq.finish().expect("finish"), "");

        // The 16 MiB token itself streams intact both as first token and as a
        // later token (reading its overflow `later` span) across direct
        // `step_into`, `Sequence`, and `StopSequenceDecoder`.
        let mut seq_big = Sequence::new_with_options(Arc::clone(&smg), true);
        let mut big_out = String::new();
        assert!(seq_big
            .append_token_into(4, &mut big_out)
            .expect("big first"));
        assert_eq!(big_out.len(), big_len);
        assert!(big_out.bytes().all(|b| b == b'x'));

        // Later-token position (`[1, 4]` -> `"a "` + 16 MiB `'x'`).
        let check_later = |got: &str, label: &str| {
            assert_eq!(got.len(), 2 + big_len, "{label} len");
            assert!(got.starts_with("a "), "{label} prefix");
            assert!(got[2..].bytes().all(|b| b == b'x'), "{label} body");
        };
        let mut direct = smg.sequence_decoder(true).expect("direct");
        let mut d_out = String::new();
        assert!(direct.step_into(1, &mut d_out).expect("direct 1"));
        assert!(direct.step_into(4, &mut d_out).expect("direct 4"));
        check_later(&d_out, "step_into");

        let mut seq_later = Sequence::new_with_options(Arc::clone(&smg), true);
        let mut s_out = String::new();
        assert!(seq_later.append_token_into(1, &mut s_out).expect("seq 1"));
        assert!(seq_later.append_token_into(4, &mut s_out).expect("seq 4"));
        assert_eq!(seq_later.finish().expect("seq finish"), "");
        check_later(&s_out, "Sequence");

        let mut stop_later = crate::stop::StopSequenceDecoder::new(
            Arc::clone(&smg),
            crate::stop::StopSequenceConfig::default(),
            true,
        );
        let mut st_out = String::new();
        stop_later
            .process_token_into(1, &mut st_out)
            .expect("stop 1");
        stop_later
            .process_token_into(4, &mut st_out)
            .expect("stop 4");
        stop_later.finish_into(&mut st_out).expect("stop finish");
        check_later(&st_out, "StopSequenceDecoder");
    }

    /// When only `first` spills to `overflow` and `later` still fits inline, `pack_later` forces
    /// `later` onto an `*_OVERFLOW` flag, so `step_texts` never reads the `first` sentinel as an
    /// inline span.
    #[test]
    fn first_only_overflow_keeps_later_off_the_fast_path() {
        let mut vocab = Vocab::default();
        vocab.insert("###".to_owned(), 0);
        vocab.insert("[UNK]".to_owned(), 1);
        vocab.insert("hello".to_owned(), 2);
        let model = WordPiece::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_owned())
            .continuing_subword_prefix("##".to_owned())
            .build()
            .expect("wordpiece");
        let mut hf = HfTokenizer::new(model);
        hf.with_decoder(Some(WordPieceDecoder::new("##".to_owned(), true)));

        // At offset 0, id 0 has `first = "###"` (0..3 > max_end=1) and
        // `later = "#"` (0..1 <= max_end=1, len=1 <= MAX_LATER_LEN).
        let table = TokenTextTable::build_with_limits(&hf, 1, MAX_LATER_LEN).expect("table");
        assert_eq!(table.first[0].0, u32::MAX, "id 0 first span must spill");
        assert_eq!(
            table.later[0].flag(),
            TEXT_OVERFLOW,
            "id 0 later must spill whenever first spilled"
        );
        assert!(
            table.step_texts(0, false).is_none(),
            "step_texts must decline an entry whose first span spilled"
        );
        assert_eq!(table.render(&[0], false), "###");
        assert_eq!(table.render(&[2, 0], false), "hello#");
    }

    /// A failed default [`IncrementalDecoder::seed`] resets the decoder: an immediate `finish_into`
    /// emits nothing and later steps start a fresh stream.
    #[test]
    fn default_incremental_decoder_seed_resets_on_error() {
        struct FailDecoder {
            held: String,
        }
        impl IncrementalDecoder for FailDecoder {
            fn step(&mut self, token_id: TokenIdType) -> Result<String> {
                match token_id {
                    1 => {
                        self.held.push('p');
                        Ok(String::new())
                    }
                    2 => {
                        let mut out = std::mem::take(&mut self.held);
                        out.push('!');
                        Ok(out)
                    }
                    _ => anyhow::bail!("bad token {token_id}"),
                }
            }
            fn finish_into(&mut self, out: &mut String) -> Result<bool> {
                if self.held.is_empty() {
                    return Ok(false);
                }
                out.push_str(&self.held);
                self.held.clear();
                Ok(true)
            }
            fn reset(&mut self) {
                self.held.clear();
            }
        }

        let mut dec = FailDecoder {
            held: String::new(),
        };
        assert!(dec.seed(&[1, 99]).is_err());
        let mut out = String::new();
        assert!(!dec.finish_into(&mut out).expect("finish after failed seed"));
        assert_eq!(out, "");
        assert_eq!(dec.step(2).expect("fresh step"), "!");
    }

    /// Build a rich WordPiece tokenizer exercising custom prefixes, cleanup
    /// on/off, all eleven WordPiece cleanup patterns, prefix-only and empty
    /// tokens, U+FFFD pieces, vocabulary gaps, special tokens, and a normalized
    /// special token whose decode spelling is kept.
    fn rich_wordpiece(prefix: &str, cleanup: bool) -> HfTokenizer {
        let p = prefix;
        let entries: Vec<(u32, String)> = vec![
            (0, "[PAD]".into()),
            (1, "[CLS]".into()),
            (2, "[UNK]".into()),
            (3, "hello".into()),
            (4, format!("{p}ing")),
            (5, "world".into()),
            (6, ".".into()),
            (7, "?".into()),
            (8, "!".into()),
            (9, ",".into()),
            (10, "n't".into()),
            (11, "'m".into()),
            (12, "'s".into()),
            (13, "'ve".into()),
            (14, "'re".into()),
            (15, " ' ".into()),
            (16, "do not".into()),
            (17, p.into()),
            (18, String::new()),
            (19, "x\u{FFFD}".into()),
            (20, format!("{p}\u{FFFD}")),
            (21, "\u{FFFD}".into()),
            (22, "sp\u{FFFD}".into()),
            (23, "[NORM]".into()),
            // Gap at ids 24..27 to exercise absent slots inside the table.
            (28, "aftergap".into()),
        ];
        let mut vocab = serde_json::Map::new();
        for (id, tok) in &entries {
            vocab.insert(tok.clone(), serde_json::json!(id));
        }
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 1, "content": "[CLS]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 2, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 22, "content": "sp\u{FFFD}", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 23, "content": "[NORM]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": true}
            ],
            "normalizer": {"type": "Lowercase"},
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": {"type": "WordPiece", "prefix": p, "cleanup": cleanup},
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab}
        });
        HfTokenizer::from_bytes(serde_json::to_vec(&json).expect("wp json")).expect("wp tok")
    }

    /// Standalone `WordPiece` (cleanup on and off, `##` and `@@` prefixes) emits the window's bytes
    /// at every step and at `finish` through `Sequence`, `CachedTokenizer`, `ForwardingTokenizer`
    /// and `StopSequenceDecoder`.
    #[test]
    fn wordpiece_stream_matches_the_window_step_on_every_edge_case() {
        use crate::{
            cache::CachedTokenizer,
            stop::{SequenceDecoderStep, StopSequenceConfig, StopSequenceDecoder},
            CacheConfig,
        };

        let seeds: &[&[u32]] = &[
            &[],
            &[0],
            &[1, 25, 999],
            &[3],
            &[4],
            &[6],
            &[10],
            &[17],
            &[18],
            &[19],
            &[3, 19],
            &[3, 20],
            &[3, 22],
            &[3, 19, 17],
            &[23],
        ];
        let sequences: &[&[u32]] = &[
            &[],
            &[0],
            &[3],
            &[4, 5],
            &[3, 4, 5],
            &[3, 6, 7, 8, 9],
            &[3, 10, 11, 12, 13, 14],
            &[3, 15, 16, 5],
            &[17, 5],
            &[3, 17, 5],
            &[18, 5],
            &[3, 18, 4, 5],
            &[1, 3, 0, 4, 2, 5],
            &[0, 23, 4, 6],
            &[25, 3, 26, 28, 999],
            &[3, 19, 5],
            &[3, 19, 4],
            &[3, 19, 17, 5],
            &[3, 20, 21, 5],
            &[19, 21],
            &[1, 22, 0, 5],
            &[22],
        ];

        for (prefix, cleanup) in [
            ("##", true),
            ("##", false),
            ("@@", true),
            ("@@", false),
            ("\u{2581}", true),
        ] {
            let hf = rich_wordpiece(prefix, cleanup);
            let smg: Arc<dyn Tokenizer> =
                Arc::new(HuggingFaceTokenizer::from_tokenizer(hf.clone()));
            let cached: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
                Arc::clone(&smg),
                CacheConfig::default(),
            ));
            let cached_twice: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
                Arc::clone(&cached),
                CacheConfig::default(),
            ));
            let forwarded = ForwardingTokenizer::forwarding(Arc::clone(&smg));
            assert!(smg.incremental_decoder(false).is_none());
            assert!(smg.sequence_decoder(false).is_some());
            assert!(cached.sequence_decoder(true).is_some());

            for &seed in seeds {
                for &ids in sequences {
                    for skip in [false, true] {
                        let (want_steps, want_tail) = window_stream(smg.as_ref(), seed, ids, skip);
                        for (wrap, tok) in [
                            ("direct", &smg),
                            ("cached", &cached),
                            ("cached_twice", &cached_twice),
                            ("forwarded", &forwarded),
                        ] {
                            let mut seq = if seed.is_empty() {
                                Sequence::new_with_options(Arc::clone(tok), skip)
                            } else {
                                Sequence::with_tokens_and_options(
                                    Arc::clone(tok),
                                    seed.to_vec(),
                                    skip,
                                )
                            };
                            let mut got_steps = Vec::with_capacity(ids.len());
                            for &id in ids {
                                let mut out = String::new();
                                let appended = seq.append_token_into(id, &mut out).expect("wp");
                                got_steps.push((appended, out));
                            }
                            assert_eq!(
                                seq.token_ids(),
                                seed,
                                "{wrap} must stream without retaining generated ids in the window"
                            );
                            let got_tail = seq.finish().expect("wp finish");
                            assert_eq!(
                                got_steps, want_steps,
                                "{wrap} prefix={prefix:?} cleanup={cleanup} seed={seed:?} ids={ids:?} skip={skip}"
                            );
                            assert_eq!(
                                got_tail, want_tail,
                                "{wrap} finish prefix={prefix:?} cleanup={cleanup} seed={seed:?} ids={ids:?} skip={skip}"
                            );
                            if seed.is_empty() {
                                let whole: String = got_steps
                                    .iter()
                                    .map(|(_, text)| text.as_str())
                                    .collect::<String>()
                                    + &got_tail;
                                assert_eq!(
                                    whole,
                                    hf.decode(ids, skip).expect("hf decode"),
                                    "{wrap} hf.decode prefix={prefix:?} cleanup={cleanup} ids={ids:?} skip={skip}"
                                );
                            }

                            // Reuse after `finish` without calling `clear` starts fresh.
                            let mut reused_steps = Vec::with_capacity(ids.len());
                            for &id in ids {
                                let mut out = String::new();
                                let appended = seq.append_token_into(id, &mut out).expect("reuse");
                                reused_steps.push((appended, out));
                            }
                            assert_eq!(
                                seq.token_ids(),
                                seed,
                                "{wrap} reused stream without clear must retain only seed ids"
                            );
                            let reused_tail = seq.finish().expect("reuse finish");
                            let (fresh_steps, fresh_tail) =
                                window_stream(smg.as_ref(), &[], ids, skip);
                            assert_eq!(reused_steps, fresh_steps, "reuse without clear");
                            assert_eq!(reused_tail, fresh_tail, "reuse finish without clear");
                        }
                    }
                }
            }

            // Through `StopSequenceDecoder`: `new`, `for_stop_matching`; direct/cached/forwarded.
            for &ids in sequences {
                for skip in [false, true] {
                    let (want_steps, want_tail) = window_stream(smg.as_ref(), &[], ids, skip);
                    for (wrap, tok) in [
                        ("direct", &smg),
                        ("cached", &cached),
                        ("forwarded", &forwarded),
                    ] {
                        for eager in [false, true] {
                            let cfg = StopSequenceConfig::default();
                            let mut dec = if eager {
                                StopSequenceDecoder::for_stop_matching(Arc::clone(tok), cfg, skip)
                            } else {
                                StopSequenceDecoder::new(Arc::clone(tok), cfg, skip)
                            };
                            let mut got_steps = Vec::with_capacity(ids.len());
                            for &id in ids {
                                let mut out = String::new();
                                let step = dec.process_token_into(id, &mut out).expect("stop step");
                                let appended = matches!(
                                    step,
                                    SequenceDecoderStep::Text
                                        | SequenceDecoderStep::StoppedWithText
                                );
                                got_steps.push((appended, out));
                            }
                            assert_eq!(
                                dec.sequence_window_len(),
                                0,
                                "stop {wrap} eager={eager} must not retain a decode window"
                            );
                            let mut tail = String::new();
                            dec.finish_into(&mut tail).expect("stop finish");
                            assert_eq!(got_steps, want_steps);
                            assert_eq!(tail, want_tail);
                        }
                    }
                }
            }
        }
    }

    /// A wrapper forwarding `sequence_decoder` and returning itself from `as_any` seeds
    /// WordPiece's `TokenTextStream` as the window step does, for every seed shape.
    #[test]
    fn forwarding_wrapper_seeds_wordpiece_without_downcasting() {
        use crate::{cache::CachedTokenizer, CacheConfig};

        let hf = rich_wordpiece("##", true);
        let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        let cached: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
            Arc::clone(&smg),
            CacheConfig::default(),
        ));
        let cached_twice: Arc<dyn Tokenizer> = Arc::new(CachedTokenizer::new(
            Arc::clone(&cached),
            CacheConfig::default(),
        ));
        let forwarded = ForwardingTokenizer::forwarding(Arc::clone(&smg));
        assert!(forwarded
            .as_any()
            .downcast_ref::<HuggingFaceTokenizer>()
            .is_none());
        assert!(forwarded
            .as_any()
            .downcast_ref::<CachedTokenizer>()
            .is_none());

        let cases: &[(&str, &[u32], &[u32])] = &[
            ("empty", &[], &[4, 5]),
            ("special", &[0], &[5, 6]),
            ("continuation", &[4], &[4, 5]),
            ("cleanup_punct", &[3, 6], &[5]),
            ("cleanup_contraction", &[3, 10], &[4, 5]),
            ("fffd_seed", &[3, 19], &[5]),
        ];

        for &(label, seed, gen) in cases {
            for skip in [false, true] {
                let (want_steps, want_tail) = window_stream(smg.as_ref(), seed, gen, skip);
                if label == "fffd_seed" {
                    assert_eq!(
                        want_steps,
                        vec![(true, "hello x\u{FFFD} world".to_string())]
                    );
                }
                for (wrap, tok) in [
                    ("direct", &smg),
                    ("cached", &cached),
                    ("cached_twice", &cached_twice),
                    ("forwarded", &forwarded),
                ] {
                    let mut seq =
                        Sequence::with_tokens_and_options(Arc::clone(tok), seed.to_vec(), skip);
                    let mut got_steps = Vec::with_capacity(gen.len());
                    for &id in gen {
                        let mut out = String::new();
                        let appended = seq.append_token_into(id, &mut out).expect("step");
                        got_steps.push((appended, out));
                    }
                    assert_eq!(
                        got_steps, want_steps,
                        "{wrap} {label} seed={seed:?} gen={gen:?} skip={skip}"
                    );
                    assert_eq!(
                        seq.token_ids(),
                        seed,
                        "{wrap} {label} must retain only seed ids"
                    );
                    assert_eq!(seq.finish().expect("finish"), want_tail);
                }
            }
        }
    }

    /// A `WordPiece` decoder wrapped inside a `Sequence` decoder alongside
    /// another stage keeps the decode window instead of taking `TokenTextStream`.
    #[test]
    fn non_standalone_wordpiece_sequence_keeps_the_decode_window() {
        let mut hf = rich_wordpiece("##", true);
        hf.with_decoder(Some(DecoderSequence::new(vec![
            WordPieceDecoder::new("##".into(), true).into(),
            Strip::new('h', 1, 0).into(),
        ])));
        assert!(!TokenTextTable::applies(&hf));
        let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        assert!(smg.incremental_decoder(false).is_none());
        assert!(smg.sequence_decoder(false).is_none());
        assert!(smg.sequence_decoder(true).is_none());
        let mut seq = Sequence::new_with_options(Arc::clone(&smg), true);
        let mut out = String::new();
        for id in [3u32, 4, 5, 6] {
            let _ = seq.append_token_into(id, &mut out).expect("window step");
        }
        out.push_str(&seq.finish().expect("window finish"));
        assert_eq!(out, smg.decode(&[3, 4, 5, 6], true).expect("full decode"));
    }

    /// Direct `TokenTextStream::seed` on standalone `WordPiece` matches the forward-walk oracle and
    /// the `Sequence` window on every edge, and keeps the `seed_held` suppress/clear contract.
    #[test]
    fn wordpiece_seed_tail_and_guard_match_forward_oracle_and_window_step() {
        let configs = [
            ("hash-clean", "##", true),
            ("hash-raw", "##", false),
            ("at-clean", "@@", true),
        ];
        // Direct seed_held contract cases.
        let hf_guard = rich_wordpiece("##", true);
        let smg_guard: Arc<dyn Tokenizer> =
            Arc::new(HuggingFaceTokenizer::from_tokenizer(hf_guard));
        for skip in [false, true] {
            // 1. Immediate finish after U+FFFD-ending seed releases nothing and resets.
            let mut dec = smg_guard.sequence_decoder(skip).expect("wordpiece stream");
            dec.seed(&[3, 4, 19]).expect("seed");
            let mut out = String::new();
            assert!(!dec.finish_into(&mut out).expect("immediate finish"));
            assert_eq!(out, "");
            // 2. Fresh step after reset renders as first token (unspaced).
            assert!(dec.step_into(5, &mut out).expect("step after reset"));
            assert_eq!(out, "world");
            // 3. Re-seeding after stepping rebuilds from ids alone.
            dec.seed(&[3, 19]).expect("reseed");
            out.clear();
            assert!(!dec.finish_into(&mut out).expect("finish after reseed"));
            assert_eq!(out, "");
            // 4. Slow step clears seed_held so a generated U+FFFD tail flushes on finish.
            dec.seed(&[3, 19]).expect("seed before slow");
            assert!(!dec.step_into(20, &mut out).expect("fffd continuation"));
            assert!(dec
                .finish_into(&mut out)
                .expect("finish flushes after step"));
            assert_eq!(out, "hello x\u{FFFD}\u{FFFD}");
            // 5. Absent/skipped-special step clears seed_held too.
            out.clear();
            dec.seed(&[3, 19]).expect("seed before absent");
            assert!(!dec.step_into(25, &mut out).expect("absent id"));
            assert!(dec
                .finish_into(&mut out)
                .expect("finish flushes after absent"));
            assert_eq!(out, "hello x\u{FFFD}");
            // 6. Settling continuation after U+FFFD seed matches window bytes.
            let mut seq =
                Sequence::with_tokens_and_options(Arc::clone(&smg_guard), vec![3, 19], skip);
            let mut got = String::new();
            let step = seq.append_token_into(4, &mut got).expect("settle");
            let tail = seq.finish().expect("finish");
            let (want_steps, want_tail) = window_stream(smg_guard.as_ref(), &[3, 19], &[4], skip);
            assert_eq!((step, got), want_steps[0]);
            assert_eq!(tail, want_tail);
        }

        // Tail-read oracle + window parity across three WordPiece configs.
        let pool: [u32; 22] = [
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            10,
            15,
            16,
            17,
            18,
            19,
            20,
            21,
            22,
            23,
            24,
            28,
            99,
            255,
            u32::MAX,
        ];
        let total_random: usize = std::env::var("WP_SEED_ORACLE_SEEDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(15_000);
        let per_vocab = total_random.div_ceil(configs.len());
        let mut rng = 0x5EED_91EC_2026_1216u64;
        let next_u64 = |state: &mut u64| -> u64 {
            let mut x = *state;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *state = x;
            x
        };

        for (name, prefix, cleanup) in configs {
            let hf = rich_wordpiece(prefix, cleanup);
            let table = TokenTextTable::build(&hf).expect("wordpiece table");
            let smg: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
            let check_seed = |seed: &[u32], skip: bool, check_window: bool| {
                let want = seed_forward_oracle(&table, skip, seed);
                let mut stream = TokenTextStream::new(Arc::clone(&table), skip);
                stream.seed(seed).expect("tail seed");
                let got = (
                    stream.seen_kept,
                    stream.pending.clone(),
                    stream.fast_limit,
                    stream.seed_held,
                );
                assert_eq!(got, want, "{name} skip={skip} seed={seed:?}");
                if check_window {
                    for follow in [&[4u32][..], &[5, 4], &[6, 19, 4], &[17, 4]] {
                        let (want_steps, want_tail) =
                            window_stream(smg.as_ref(), seed, follow, skip);
                        let mut seq = Sequence::with_tokens_and_options(
                            Arc::clone(&smg),
                            seed.to_vec(),
                            skip,
                        );
                        let mut got_steps = Vec::with_capacity(follow.len());
                        for &id in follow {
                            let mut text = String::new();
                            let step = seq.append_token_into(id, &mut text).expect("step");
                            got_steps.push((step, text));
                        }
                        let got_tail = seq.finish().expect("finish");
                        assert_eq!(
                            got_steps, want_steps,
                            "{name} skip={skip} seed={seed:?} follow={follow:?}"
                        );
                        assert_eq!(got_tail, want_tail, "{name} tail skip={skip} seed={seed:?}");
                    }
                }
            };
            for skip in [false, true] {
                check_seed(&[], skip, true);
                for &id in &pool {
                    check_seed(&[id], skip, true);
                    check_seed(&[3, id], skip, true);
                    check_seed(&[0, 1, id], skip, true);
                }
                for fffd in [19u32, 20, 21, 22] {
                    for tail_fill in [0u32, 17, 18, 24, 4] {
                        for dist in 0..=5 {
                            let mut seed = vec![0u32, 3, fffd];
                            seed.extend(std::iter::repeat_n(tail_fill, dist));
                            check_seed(&seed, skip, true);
                        }
                    }
                }
            }
            let mut seed = Vec::with_capacity(16);
            for round in 0..per_vocab {
                let skip = (round & 1) == 1;
                let len = (next_u64(&mut rng) as usize) % 17;
                seed.clear();
                for _ in 0..len {
                    seed.push(pool[(next_u64(&mut rng) as usize) % pool.len()]);
                }
                check_seed(&seed, skip, round < 200);
            }
        }
    }

    /// A `WordPiece` vocabulary with oversized entries (forced into `overflow` by
    /// `build_with_limits`) streams as the window does; a failed default `seed` over a
    /// `TokenTextStream` leaves it reset.
    #[test]
    fn oversized_wordpiece_entries_stream_as_window_decoder_and_failed_seed_resets() {
        use std::any::Any;

        use crate::traits::SpecialTokens;

        struct OverWpTok {
            inner: Arc<HuggingFaceTokenizer>,
            table: Arc<TokenTextTable>,
        }
        impl Encoder for OverWpTok {
            fn encode(&self, input: &str, add_special: bool) -> Result<Encoding> {
                self.inner.encode(input, add_special)
            }
            fn encode_batch(&self, inputs: &[&str], add_special: bool) -> Result<Vec<Encoding>> {
                self.inner.encode_batch(inputs, add_special)
            }
        }
        impl Decoder for OverWpTok {
            fn decode(&self, ids: &[TokenIdType], skip: bool) -> Result<String> {
                Ok(self.table.render(ids, skip))
            }
            fn sequence_decoder(&self, skip: bool) -> Option<Box<dyn IncrementalDecoder>> {
                Some(Box::new(TokenTextStream::new(
                    Arc::clone(&self.table),
                    skip,
                )))
            }
        }
        impl Tokenizer for OverWpTok {
            fn vocab_size(&self) -> usize {
                self.inner.vocab_size()
            }
            fn get_special_tokens(&self) -> &SpecialTokens {
                self.inner.get_special_tokens()
            }
            fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
                self.inner.token_to_id(token)
            }
            fn id_to_token(&self, id: TokenIdType) -> Option<String> {
                self.inner.id_to_token(id)
            }
            fn as_any(&self) -> &dyn Any {
                self
            }
        }

        let def = serde_json::json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 5, "content": "[OVER_SPECIAL]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "model": {
                "type": "WordPiece",
                "unk_token": "[PAD]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {
                    "[PAD]": 0,
                    "hi": 1,
                    "OVER_PLAIN_WORD": 2,
                    "##OVER_CONT_SUFFIX": 3,
                    "OVER_FFFD_\u{FFFD}": 4,
                    "[OVER_SPECIAL]": 5,
                    "tail_store": 6,
                    "##tail_fffd\u{FFFD}": 7
                }
            },
            "decoder": { "type": "WordPiece", "prefix": "##", "cleanup": true }
        });
        let hf = HfTokenizer::from_bytes(serde_json::to_vec(&def).expect("json")).expect("wp");
        let table = TokenTextTable::build_with_limits(&hf, 20, 8).expect("overflow wp table");
        assert!(
            table.overflow.len() >= 5,
            "overflow={}",
            table.overflow.len()
        );
        for id in [2usize, 3, 4, 5, 6, 7] {
            assert!(
                table.later[id].flag().wrapping_sub(TEXT_PLAIN) >= 2,
                "overflow id {id} must take the out-of-line slow road"
            );
        }
        let inner = Arc::new(HuggingFaceTokenizer::from_tokenizer(hf));
        let wrapped: Arc<dyn Tokenizer> = Arc::new(OverWpTok {
            inner: Arc::clone(&inner),
            table: Arc::clone(&table),
        });

        let cases: &[(&[u32], &[u32])] = &[
            (&[], &[1, 2, 3, 5, 6, 1]),
            (&[], &[2, 4, 3, 6]),
            (&[], &[5, 2, 7, 3, 1]),
            (&[1, 2], &[3, 4, 6]),
            (&[1, 4], &[3, 5, 2]),
            (&[5, 7], &[3, 6]),
        ];
        for skip in [false, true] {
            for &(seed, ids) in cases {
                let (want_steps, want_tail) = window_stream(inner.as_ref(), seed, ids, skip);
                let mut seq = if seed.is_empty() {
                    Sequence::new_with_options(Arc::clone(&wrapped), skip)
                } else {
                    Sequence::with_tokens_and_options(Arc::clone(&wrapped), seed.to_vec(), skip)
                };
                let mut got_steps = Vec::with_capacity(ids.len());
                for &id in ids {
                    let mut text = String::new();
                    let mismatch = seq.append_token_into(id, &mut text).expect("step");
                    got_steps.push((mismatch, text));
                }
                assert!(seq.token_ids().len() == seed.len());
                let got_tail = seq.finish().expect("finish");
                assert_eq!(
                    got_steps, want_steps,
                    "skip={skip} seed={seed:?} ids={ids:?}"
                );
                assert_eq!(
                    got_tail, want_tail,
                    "tail skip={skip} seed={seed:?} ids={ids:?}"
                );
            }
        }

        // Failed default `seed` wrapping a `TokenTextStream` leaves it reset.
        struct FailOnId {
            stream: TokenTextStream,
            fail_id: u32,
        }
        impl IncrementalDecoder for FailOnId {
            fn step(&mut self, token_id: TokenIdType) -> Result<String> {
                let mut out = String::new();
                self.step_into(token_id, &mut out)?;
                Ok(out)
            }
            fn step_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
                if token_id == self.fail_id {
                    anyhow::bail!("injected seed error");
                }
                self.stream.step_into(token_id, out)
            }
            fn finish_into(&mut self, out: &mut String) -> Result<bool> {
                self.stream.finish_into(out)
            }
            fn reset(&mut self) {
                self.stream.reset();
            }
        }
        let mut failing = FailOnId {
            stream: TokenTextStream::new(Arc::clone(&table), true),
            fail_id: 99,
        };
        assert!(failing.seed(&[1, 4, 99, 3]).is_err());
        let mut out = String::new();
        assert!(!failing
            .finish_into(&mut out)
            .expect("finish after failed seed"));
        assert_eq!(out, "", "failed seed leaves no pending text");
        assert!(failing
            .step_into(1, &mut out)
            .expect("fresh step after failed seed"));
        assert_eq!(out, "hi", "fresh step renders as first token (unspaced)");
    }

    /// `Later(u64)` keeps 8-byte size/align, round-trips every bit-field boundary,
    /// and rejects lengths past 24 bits or ends past `u32::MAX`.
    #[test]
    fn later_u64_packing_round_trips_at_field_limits_and_rejects_past_them() {
        assert_eq!(size_of::<Later>(), 8);
        assert_eq!(align_of::<Later>(), 8);
        assert_eq!(Later::ABSENT.flag(), ABSENT);
        assert_eq!(Later::ABSENT.span(), 0..0);
        assert!(!Later::ABSENT.is_kept(false));

        let u32_max = u32::MAX as usize;
        for (kind, start, end, text, want_flag) in [
            (Token::Text, 0, 0, "", TEXT_ODD),
            (Token::Special, 0, 0, "", SPECIAL_ODD),
            (Token::Text, 0, 1, "a", TEXT_PLAIN),
            (Token::Special, 7, 10, "[S]", SPECIAL_PLAIN),
            (Token::Text, 0, MAX_LATER_LEN, "x", TEXT_PLAIN),
            (
                Token::Text,
                u32_max - MAX_LATER_LEN,
                u32_max,
                "x",
                TEXT_PLAIN,
            ),
            (Token::Special, u32_max - 1, u32_max, "s", SPECIAL_PLAIN),
            (Token::Text, u32_max, u32_max, "", TEXT_ODD),
            (Token::Text, 12, 15, "\u{FFFD}", TEXT_ODD),
            (Token::Special, 12, 15, "\u{FFFD}", SPECIAL_ODD),
        ] {
            let entry = Later::try_new(kind, start, end, text).expect("fits inline");
            assert_eq!(entry.flag(), want_flag);
            assert_eq!(entry.start(), start);
            assert_eq!(entry.len(), end - start);
            assert_eq!(entry.span(), start..end);
            assert!(entry.is_kept(false));
            assert_eq!(entry.is_kept(true), kind == Token::Text);
        }

        assert!(Later::try_new(Token::Text, 0, MAX_LATER_LEN + 1, "x").is_none());
        assert!(Later::try_new(Token::Text, 5, 4, "x").is_none());
        if usize::BITS > 32 {
            assert!(Later::try_new(Token::Text, u32_max, u32_max + 1, "x").is_none());
            assert!(Later::try_new(Token::Text, u32_max + 1, u32_max + 2, "x").is_none());
        }

        for (kind, flag) in [
            (Token::Text, TEXT_OVERFLOW),
            (Token::Special, SPECIAL_OVERFLOW),
        ] {
            for idx in [0usize, 1, u32_max, (u64::MAX >> 8) as usize] {
                let entry = Later::overflow(kind, idx);
                assert_eq!(entry.flag(), flag);
                assert_eq!(entry.overflow_index(), idx);
            }
        }
    }

    /// Direct slicing stays panic-free on single-piece, empty-first/last,
    /// arena-end, gap, special, and out-of-range ids across WordPiece and Metaspace.
    #[test]
    fn token_text_direct_slice_handles_edge_tables_and_hostile_ids() {
        let single_ms = serde_json::json!({
            "version": "1.0",
            "added_tokens": [],
            "model": {"type": "WordLevel", "unk_token": "solo", "vocab": {"solo": 0}},
            "decoder": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true}
        });
        let edge_wp = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "[S]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "continuing_subword_prefix": "##",
                "max_input_chars_per_word": 100,
                "vocab": {"##": 0, "mid": 1, "[S]": 2, "[UNK]": 3, "end\u{FFFD}": 4, "tail": 6, "": 7}
            },
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true}
        });
        let edge_ms = serde_json::json!({
            "version": "1.0",
            "added_tokens": [{"id": 2, "content": "<sp>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}],
            "model": {
                "type": "WordLevel",
                "unk_token": "<unk>",
                "vocab": {"\u{2581}": 0, "\u{2581}hi": 1, "<sp>": 2, "<unk>": 3, "z\u{FFFD}": 4, "last": 6, "": 7}
            },
            "decoder": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true}
        });

        for (label, json, streams) in [
            (
                "single-piece metaspace",
                single_ms,
                vec![
                    vec![0u32],
                    vec![0, 0],
                    vec![1, 0, u32::MAX, 0],
                    vec![u32::MAX],
                ],
            ),
            (
                "edge wordpiece (empty first & last, gap, arena end)",
                edge_wp,
                vec![
                    vec![0, 1, 7],
                    vec![7, 0, 2, 5, 6, 4, 6, u32::MAX, 7],
                    vec![2, 0, 3, 6, 0, 7],
                    vec![4, 0, 7],
                ],
            ),
            (
                "edge metaspace (empty first & last, gap, arena end)",
                edge_ms,
                vec![
                    vec![0, 1, 7],
                    vec![7, 0, 2, 5, 6, 4, 6, u32::MAX, 7],
                    vec![2, 0, 3, 6, 0, 7],
                    vec![4, 0, 7],
                ],
            ),
        ] {
            let hf =
                HfTokenizer::from_bytes(serde_json::to_vec(&json).expect("json")).expect("tok");
            let table = TokenTextTable::build(&hf).expect("table");
            let smg: Arc<dyn Tokenizer> =
                Arc::new(HuggingFaceTokenizer::from_tokenizer(hf.clone()));
            for skip in [false, true] {
                for ids in &streams {
                    let full_table = table.render(ids, skip);
                    let full_hf = hf.decode(ids, skip).expect("hf decode");
                    assert_eq!(full_table, full_hf, "{label} full skip={skip} ids={ids:?}");
                    let (want_steps, want_tail) = window_stream(smg.as_ref(), &[], ids, skip);
                    let mut stream = TokenTextStream::new(Arc::clone(&table), skip);
                    let got_steps: Vec<(bool, String)> = ids
                        .iter()
                        .map(|&id| {
                            let mut out = String::new();
                            (stream.step_into(id, &mut out).expect("step"), out)
                        })
                        .collect();
                    let mut tail = String::new();
                    let _ = stream.finish_into(&mut tail).expect("finish");
                    assert_eq!(
                        got_steps, want_steps,
                        "{label} step skip={skip} ids={ids:?}"
                    );
                    assert_eq!(tail, want_tail, "{label} tail skip={skip} ids={ids:?}");
                }
            }
        }
        #[cfg(debug_assertions)]
        {
            let hf = word_piece(true);
            let table = TokenTextTable::build(&hf).expect("wp table");
            for bad in [
                Later::overflow(Token::Text, 3),
                Later::overflow(Token::Special, 1),
                Later::ABSENT,
            ] {
                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _ = table.packed_later_text(bad);
                }));
                assert!(
                    res.is_err(),
                    "packed_later_text must debug-assert against {bad:?}"
                );
            }
        }
    }
}
