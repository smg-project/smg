use std::sync::Arc;

use anyhow::Result;

use crate::{
    byte_fallback::ByteFallbackStream,
    cache::CachedTokenizer,
    huggingface::HuggingFaceTokenizer,
    traits::{DecodeStep, IncrementalDecoder, TokenIdType, Tokenizer as TokenizerTrait},
};

/// Wraps `Option<Box<ByteFallbackStream>>`; `Drop` hands `Some` to a cold out-of-line helper so
/// `drop_in_place::<DecoderSlot>` stays small enough to inline into `Sequence` for other families.
struct ColdByteFallback(Option<Box<ByteFallbackStream>>);

#[cold]
#[inline(never)]
fn drop_byte_fallback(stream: Box<ByteFallbackStream>) {
    drop(stream);
}

impl Drop for ColdByteFallback {
    #[inline]
    fn drop(&mut self) {
        if let Some(s) = self.0.take() {
            drop_byte_fallback(s);
        }
    }
}

/// The generic window (`None`) and [`ByteFallbackStream`] (`Some`) share the second variant, so
/// rustc niche-packs the discriminant into the vtable word.
enum DecoderSlot {
    Incremental(Box<dyn IncrementalDecoder>),
    Other(ColdByteFallback),
}

const _: () = assert!(size_of::<DecoderSlot>() == size_of::<Option<Box<dyn IncrementalDecoder>>>());

#[cfg(test)]
impl DecoderSlot {
    fn is_some(&self) -> bool {
        !matches!(self, Self::Other(ColdByteFallback(None)))
    }
}

#[cold]
#[inline(never)]
fn byte_fallback_stream(
    tokenizer: &Arc<dyn TokenizerTrait>,
    seed: &[TokenIdType],
    skip: bool,
    eager: bool,
) -> Option<Box<ByteFallbackStream>> {
    let mut current: &dyn TokenizerTrait = tokenizer.as_ref();
    let table = loop {
        let any = current.as_any();
        if let Some(hf) = any.downcast_ref::<HuggingFaceTokenizer>() {
            break hf.byte_fallback_pieces()?;
        }
        current = any.downcast_ref::<CachedTokenizer>()?.inner().as_ref();
    };
    if !table.supports_direct_stream() {
        return None;
    }
    let tail = match seed {
        [] => None,
        _ => Some(table.seeded_plain_tail(seed, skip)?),
    };
    let s = ByteFallbackStream::new(table.clone(), tokenizer.clone(), skip, eager, tail);
    Some(Box::new(s))
}

/// Maintains state for an ongoing sequence of tokens and their decoded text.
pub struct Sequence {
    tokenizer: Arc<dyn TokenizerTrait>,

    token_ids: Vec<TokenIdType>,

    /// Tokens ever appended; not reset on drain (the logical length).
    total_tokens: usize,

    prefix_index: usize,

    cached_prefix: String,

    skip_special_tokens: bool,
    /// The per-stream decoder, if any. With a stream decoder (`Incremental` or `Other(Some)`),
    /// `token_ids` (apart from any seed), `prefix_index` and `cached_prefix` stay unused.
    incremental: DecoderSlot,
    eager_stop_matching: bool,
    /// Began from seed tokens: the window then holds only what followed the seed's set-up, and
    /// it ends through `Decoder::finish_decode` (else `finish_unseeded_decode`).
    seeded: bool,
    prefix_mismatches: u32,
    saved_ids: Vec<TokenIdType>,
    saved_prefix: String,
    saved_prefix_index: usize,
}

impl std::fmt::Debug for Sequence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Sequence")
            .field("tokenizer", &"Arc<dyn Tokenizer>")
            .field(
                "token_ids",
                &format_args!("{}", {
                    let token_ids = &self.token_ids;
                    if token_ids.len() <= 20 {
                        format!("{token_ids:?}")
                    } else {
                        let first_ten = &token_ids[..10];
                        let last_ten = &token_ids[token_ids.len() - 10..];
                        format!("{first_ten:?} ... {last_ten:?}")
                    }
                }),
            )
            .field("prefix_index", &self.prefix_index)
            .field("buffer_len", &self.token_ids.len())
            .field("total_tokens", &self.total_tokens)
            .finish()
    }
}

impl Sequence {
    pub fn new(tokenizer: Arc<dyn TokenizerTrait>) -> Self {
        Self::new_with_options(tokenizer, false)
    }

    /// Create a new empty sequence with skip_special_tokens option.
    #[inline]
    pub fn new_with_options(tokenizer: Arc<dyn TokenizerTrait>, skip_special_tokens: bool) -> Self {
        Self::new_inner(tokenizer, skip_special_tokens, false)
    }

    #[inline]
    pub(crate) fn for_stop_matching(
        tokenizer: Arc<dyn TokenizerTrait>,
        skip_special_tokens: bool,
    ) -> Self {
        Self::new_inner(tokenizer, skip_special_tokens, true)
    }

    #[inline]
    fn new_inner(tokenizer: Arc<dyn TokenizerTrait>, skip: bool, eager: bool) -> Self {
        let incremental = match tokenizer.sequence_decoder(skip) {
            Some(decoder) => DecoderSlot::Incremental(decoder),
            None => DecoderSlot::Other(ColdByteFallback(byte_fallback_stream(
                &tokenizer,
                &[],
                skip,
                eager,
            ))),
        };
        Self {
            incremental,
            eager_stop_matching: eager,
            seeded: false,
            prefix_mismatches: 0,
            tokenizer,
            token_ids: Vec::new(),
            total_tokens: 0,
            prefix_index: 0,
            cached_prefix: String::new(),
            skip_special_tokens: skip,
            saved_ids: Vec::new(),
            saved_prefix: String::new(),
            saved_prefix_index: 0,
        }
    }

    /// Create a sequence with initial tokens.
    pub fn with_tokens(tokenizer: Arc<dyn TokenizerTrait>, token_ids: Vec<TokenIdType>) -> Self {
        Self::with_tokens_and_options(tokenizer, token_ids, false)
    }

    /// Create a sequence with initial tokens and skip_special_tokens option.
    pub fn with_tokens_and_options(
        tokenizer: Arc<dyn TokenizerTrait>,
        token_ids: Vec<TokenIdType>,
        skip_special_tokens: bool,
    ) -> Self {
        let len = token_ids.len();
        // Non-empty seed tokens position the decoder; their text is not emitted.
        let incremental = match tokenizer.sequence_decoder(skip_special_tokens) {
            Some(mut decoder) => {
                if len != 0 && decoder.seed(&token_ids).is_err() {
                    DecoderSlot::Other(ColdByteFallback(None))
                } else {
                    DecoderSlot::Incremental(decoder)
                }
            }
            None => DecoderSlot::Other(ColdByteFallback(byte_fallback_stream(
                &tokenizer,
                &token_ids,
                skip_special_tokens,
                false,
            ))),
        };
        Self {
            incremental,
            eager_stop_matching: false,
            seeded: len > 0,
            prefix_mismatches: 0,
            tokenizer,
            token_ids,
            total_tokens: len,
            prefix_index: len,
            cached_prefix: String::new(),
            skip_special_tokens,
            saved_ids: Vec::new(),
            saved_prefix: String::new(),
            saved_prefix_index: 0,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.total_tokens == 0
    }

    /// Get the total number of tokens appended (logical length, not buffer size)
    #[inline]
    pub fn len(&self) -> usize {
        self.total_tokens
    }

    pub fn clear(&mut self) {
        self.token_ids.clear();
        self.total_tokens = 0;
        self.prefix_index = 0;
        self.cached_prefix.clear();
        self.prefix_mismatches = 0;
        self.seeded = false;
        self.saved_ids.clear();
        self.saved_prefix.clear();
        self.saved_prefix_index = 0;
        match &mut self.incremental {
            DecoderSlot::Incremental(decoder) => decoder.reset(),
            DecoderSlot::Other(ColdByteFallback(Some(stream))) => stream.reset(),
            DecoderSlot::Other(ColdByteFallback(None)) => {}
        }
    }

    /// Do not mix `append_text()` and `append_token()` on one instance: `append_text()` does not
    /// invalidate `cached_prefix`/`prefix_index`.
    pub fn append_text(&mut self, input: &str, add_special_tokens: bool) -> Result<()> {
        let encoding = self.tokenizer.encode(input, add_special_tokens)?;
        let ids = encoding.token_ids();
        self.token_ids.extend(ids);
        self.total_tokens += ids.len();
        Ok(())
    }

    /// Append a single token to the sequence and return newly decoded text.
    #[inline]
    pub fn append_token(&mut self, token_id: TokenIdType) -> Result<String> {
        if let DecoderSlot::Incremental(decoder) = &mut self.incremental {
            let text = decoder.step(token_id)?;
            self.total_tokens += 1;
            return Ok(text);
        }
        if let DecoderSlot::Other(ColdByteFallback(Some(stream))) = &mut self.incremental {
            let text = stream.step(token_id)?;
            self.total_tokens += 1;
            return Ok(text);
        }
        Ok(self.step_generic(token_id)?.into_text())
    }

    /// Returns whether any text was appended to `out`.
    #[inline]
    pub fn append_token_into(&mut self, token_id: TokenIdType, out: &mut String) -> Result<bool> {
        if let DecoderSlot::Incremental(decoder) = &mut self.incremental {
            let appended = decoder.step_into(token_id, out)?;
            self.total_tokens += 1;
            return Ok(appended);
        }
        if let DecoderSlot::Other(ColdByteFallback(Some(stream))) = &mut self.incremental {
            let appended = stream.step_into(token_id, out)?;
            self.total_tokens += 1;
            return Ok(appended);
        }
        self.append_token_into_window(token_id, out)
    }

    #[cold]
    #[inline(never)]
    fn append_token_into_window(&mut self, id: TokenIdType, out: &mut String) -> Result<bool> {
        let step = self.tokenizer.decode_step_into(
            id,
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
            self.skip_special_tokens,
            self.eager_stop_matching,
            out,
        )?;
        self.total_tokens += 1;
        self.prefix_mismatches += u32::from(step.prefix_mismatch);
        Ok(step.appended)
    }

    fn step_generic(&mut self, token_id: TokenIdType) -> Result<DecodeStep> {
        let step = self.tokenizer.decode_step_reporting(
            token_id,
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
            self.skip_special_tokens,
            self.eager_stop_matching,
        )?;
        self.total_tokens += 1;
        if step.prefix_mismatch {
            self.prefix_mismatches += 1;
        }
        Ok(step)
    }

    /// Drops the bytes of a character the end cut short; a seeded sequence that generated nothing
    /// releases nothing, since the decoder holds the seed's prompt text.
    #[inline]
    pub fn finish(&mut self) -> Result<String> {
        if let DecoderSlot::Incremental(decoder) = &mut self.incremental {
            let mut text = String::new();
            // In this mode `token_ids` holds the seed alone and
            // `total_tokens` grows with every token appended after it.
            if self.total_tokens > self.token_ids.len() {
                decoder.finish_into(&mut text)?;
            } else {
                decoder.reset();
            }
            return Ok(text);
        }
        self.finish_other()
    }

    #[cold]
    #[inline(never)]
    fn finish_other(&mut self) -> Result<String> {
        if let DecoderSlot::Other(ColdByteFallback(Some(stream))) = &mut self.incremental {
            return stream.finish();
        }
        let (ids, prefix, index) = (
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
        );
        let step = if self.seeded {
            self.tokenizer
                .finish_decode(ids, prefix, index, self.skip_special_tokens)?
        } else {
            self.tokenizer
                .finish_unseeded_decode(ids, prefix, index, self.skip_special_tokens)?
        };
        if step.prefix_mismatch {
            self.prefix_mismatches += 1;
        }
        Ok(step.into_text())
    }

    /// How many steps or finishes of this sequence streamed a best-effort remainder because the
    /// decoder had rewritten text already emitted.
    #[inline]
    pub fn prefix_mismatches(&self) -> u32 {
        match &self.incremental {
            DecoderSlot::Other(ColdByteFallback(Some(s))) => s.prefix_mismatches(),
            _ => self.prefix_mismatches,
        }
    }

    #[inline]
    pub(crate) fn window_len(&self) -> usize {
        match &self.incremental {
            DecoderSlot::Other(ColdByteFallback(Some(s))) => s.window_len(),
            _ => self.token_ids.len(),
        }
    }

    #[inline]
    pub(crate) fn pending_mark_pos(&self) -> usize {
        match &self.incremental {
            DecoderSlot::Incremental(decoder) => decoder.pending_mark_pos(),
            DecoderSlot::Other(ColdByteFallback(Some(stream))) => stream.pending_mark_pos(),
            DecoderSlot::Other(ColdByteFallback(None)) => {
                if self.saved_ids.is_empty() {
                    self.token_ids.len().saturating_sub(self.prefix_index)
                } else {
                    self.saved_ids.len().saturating_sub(self.saved_prefix_index)
                }
            }
        }
    }

    #[inline]
    pub(crate) fn append_token_with_marks_into(
        &mut self,
        token_id: TokenIdType,
        marks: &mut Vec<(usize, usize)>,
        resolved: &mut Vec<std::ops::Range<usize>>,
        out: &mut String,
    ) -> Result<(bool, usize)> {
        if let DecoderSlot::Incremental(decoder) = &mut self.incremental {
            let res = decoder.step_with_marks_into(token_id, marks, resolved, out)?;
            self.total_tokens += 1;
            return Ok(res);
        }
        if let DecoderSlot::Other(ColdByteFallback(Some(stream))) = &mut self.incremental {
            let res = stream.step_with_marks_into(token_id, marks, resolved, out)?;
            self.total_tokens += 1;
            return Ok(res);
        }
        self.append_token_window_with_marks_into(token_id, marks, resolved, out)
    }

    #[cold]
    #[inline(never)]
    fn append_token_window_with_marks_into(
        &mut self,
        id: TokenIdType,
        marks: &mut Vec<(usize, usize)>,
        resolved: &mut Vec<std::ops::Range<usize>>,
        out: &mut String,
    ) -> Result<(bool, usize)> {
        let had_saved = !self.saved_ids.is_empty();
        let pending_before = if had_saved {
            self.saved_ids.len().saturating_sub(self.saved_prefix_index)
        } else {
            self.token_ids.len().saturating_sub(self.prefix_index)
        };
        if pending_before == 0 && marks.is_empty() {
            let appended = self.append_token_into_window(id, out)?;
            if !appended && self.token_ids.len() > self.prefix_index {
                self.saved_ids.clear();
                self.saved_ids.extend_from_slice(&self.token_ids);
                self.saved_prefix.clear();
                self.saved_prefix.push_str(&self.cached_prefix);
                self.saved_prefix_index = self.prefix_index;
            }
            return Ok((appended, 0));
        }
        if had_saved {
            self.saved_ids.push(id);
        } else {
            self.saved_ids.clear();
            self.saved_ids.extend_from_slice(&self.token_ids);
            self.saved_ids.push(id);
            self.saved_prefix.clear();
            self.saved_prefix.push_str(&self.cached_prefix);
            self.saved_prefix_index = self.prefix_index;
        }
        let before = out.len();
        let step = self.tokenizer.decode_step_into(
            id,
            &mut self.token_ids,
            &mut self.cached_prefix,
            &mut self.prefix_index,
            self.skip_special_tokens,
            self.eager_stop_matching,
            out,
        )?;
        self.total_tokens += 1;
        self.prefix_mismatches += u32::from(step.prefix_mismatch);
        let mut prior = 0;
        if step.appended {
            let flush = WindowFlush {
                anchor: &self.saved_ids[..self.saved_prefix_index],
                old_prefix: &self.saved_prefix,
                flushed_tokens: &self.saved_ids[self.saved_prefix_index..],
                emitted: &out[before..],
                skip_special_tokens: self.skip_special_tokens,
            };
            prior = window_output_offset(self.tokenizer.as_ref(), &flush, pending_before, false);
            for (s, e) in marks.drain(..) {
                let start = window_output_offset(self.tokenizer.as_ref(), &flush, s, false);
                let end = window_output_offset(self.tokenizer.as_ref(), &flush, e, true).max(start);
                resolved.push(start..end);
            }
            self.saved_ids.clear();
            self.saved_prefix.clear();
            self.saved_prefix_index = 0;
        } else if self.prefix_index == self.token_ids.len() {
            for _ in marks.drain(..) {
                resolved.push(0..0);
            }
            self.saved_ids.clear();
            self.saved_prefix.clear();
            self.saved_prefix_index = 0;
        }
        Ok((step.appended, prior))
    }

    pub(crate) fn finish_with_marks_into(
        &mut self,
        marks: &mut Vec<(usize, usize)>,
        resolved: &mut Vec<std::ops::Range<usize>>,
        out: &mut String,
    ) -> Result<bool> {
        if let DecoderSlot::Incremental(decoder) = &mut self.incremental {
            if self.total_tokens > self.token_ids.len() {
                return decoder.finish_with_marks_into(marks, resolved, out);
            }
            decoder.reset();
            for _ in marks.drain(..) {
                resolved.push(0..0);
            }
            return Ok(false);
        }
        if let DecoderSlot::Other(ColdByteFallback(Some(stream))) = &mut self.incremental {
            return stream.finish_with_marks_into(marks, resolved, out);
        }
        if !marks.is_empty() && self.saved_ids.is_empty() {
            self.saved_ids.extend_from_slice(&self.token_ids);
            self.saved_prefix.clear();
            self.saved_prefix.push_str(&self.cached_prefix);
            self.saved_prefix_index = self.prefix_index;
        }
        let text = self.finish_other()?;
        if !marks.is_empty() {
            let flush = WindowFlush {
                anchor: &self.saved_ids[..self.saved_prefix_index],
                old_prefix: &self.saved_prefix,
                flushed_tokens: &self.saved_ids[self.saved_prefix_index..],
                emitted: &text,
                skip_special_tokens: self.skip_special_tokens,
            };
            for (s, e) in marks.drain(..) {
                let start = window_output_offset(self.tokenizer.as_ref(), &flush, s, false);
                let end = window_output_offset(self.tokenizer.as_ref(), &flush, e, true).max(start);
                resolved.push(start..end);
            }
        }
        self.saved_ids.clear();
        self.saved_prefix.clear();
        self.saved_prefix_index = 0;
        let non_empty = !text.is_empty();
        out.push_str(&text);
        Ok(non_empty)
    }

    #[inline]
    pub fn tokenizer(&self) -> &Arc<dyn TokenizerTrait> {
        &self.tokenizer
    }

    pub(crate) fn token_to_id(&self, text: &str) -> Option<TokenIdType> {
        self.tokenizer.token_to_id(text)
    }

    pub(crate) fn decode_token(&self, id: TokenIdType) -> Result<String> {
        self.tokenizer.decode(&[id], self.skip_special_tokens)
    }

    pub(crate) fn preserves_strings(
        &self,
        strings: &[String],
        markers: &[&str],
        stops_on: impl Fn(TokenIdType) -> bool,
    ) -> Result<bool> {
        for &marker in markers {
            let Some(id) = self.token_to_id(marker) else {
                return Ok(false);
            };
            if self.decode_token(id)? != marker {
                return Ok(false);
            }
        }
        if self.skip_special_tokens {
            for text in strings {
                let encoded = self.tokenizer.encode(text, false)?;
                let ids = encoded.token_ids();
                if matches!(ids, [id] if stops_on(*id)) {
                    continue;
                }
                if self.tokenizer.decode(ids, true)? != self.tokenizer.decode(ids, false)? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    #[cfg(test)]
    pub(crate) fn has_direct_stream(&self) -> bool {
        self.incremental.is_some()
    }

    /// The token ids in the buffer (a sliding window, not the full history).
    #[inline]
    pub fn token_ids(&self) -> &[TokenIdType] {
        &self.token_ids
    }

    /// After `append_token()` calls this decodes only the retained window, not the full history;
    /// build the full text from `append_token()`'s return values.
    pub fn text(&self) -> Result<String> {
        self.tokenizer
            .decode(&self.token_ids, self.skip_special_tokens)
    }

    #[inline]
    pub fn skip_special_tokens(&self) -> bool {
        self.skip_special_tokens
    }
}

pub(crate) struct WindowFlush<'a> {
    pub(crate) anchor: &'a [TokenIdType],
    pub(crate) old_prefix: &'a str,
    pub(crate) flushed_tokens: &'a [TokenIdType],
    pub(crate) emitted: &'a str,
    pub(crate) skip_special_tokens: bool,
}

fn window_remainder_len(
    tokenizer: &dyn TokenizerTrait,
    flush: &WindowFlush<'_>,
    take: usize,
) -> usize {
    if take == 0 {
        return 0;
    }
    let seeded_prefix;
    let prefix = if flush.old_prefix.is_empty() && !flush.anchor.is_empty() {
        seeded_prefix = tokenizer
            .decode(flush.anchor, flush.skip_special_tokens)
            .unwrap_or_default();
        seeded_prefix.as_str()
    } else {
        flush.old_prefix
    };
    let mut ids = Vec::with_capacity(flush.anchor.len() + take);
    ids.extend_from_slice(flush.anchor);
    ids.extend_from_slice(&flush.flushed_tokens[..take]);
    let Ok(part) =
        tokenizer.window_remainder(&ids, flush.anchor.len(), prefix, flush.skip_special_tokens)
    else {
        return 0;
    };
    if flush.emitted.starts_with(&part) {
        return part.len();
    }
    let mut common = 0;
    for (a, b) in part.chars().zip(flush.emitted.chars()) {
        if a != b {
            break;
        }
        common += a.len_utf8();
    }
    common
}

pub(crate) fn window_output_offset(
    tokenizer: &dyn TokenizerTrait,
    flush: &WindowFlush<'_>,
    token_boundary: usize,
    inclusive: bool,
) -> usize {
    if token_boundary == 0 || flush.emitted.is_empty() {
        return 0;
    }
    let take = token_boundary.min(flush.flushed_tokens.len());
    let skip = flush.skip_special_tokens;
    if take < flush.flushed_tokens.len()
        && tokenizer.uses_byte_fallback()
        && tokenizer.is_byte_fallback_piece(flush.flushed_tokens[take - 1], skip)
        && tokenizer.is_byte_fallback_piece(flush.flushed_tokens[take], skip)
    {
        let mut run_start = take - 1;
        while run_start > 0
            && tokenizer.is_byte_fallback_piece(flush.flushed_tokens[run_start - 1], skip)
        {
            run_start -= 1;
        }
        let mut run_end = take + 1;
        while run_end < flush.flushed_tokens.len()
            && tokenizer.is_byte_fallback_piece(flush.flushed_tokens[run_end], skip)
        {
            run_end += 1;
        }
        let base_offset = window_remainder_len(tokenizer, flush, run_start);
        let end_offset = if run_end == flush.flushed_tokens.len() {
            flush.emitted.len()
        } else {
            window_remainder_len(tokenizer, flush, run_end)
        }
        .clamp(base_offset, flush.emitted.len());
        let mut anchor_bytes: Vec<u8> = Vec::new();
        if run_start == 0 {
            let mut a = flush.anchor.len();
            while a > 0 && tokenizer.is_byte_fallback_piece(flush.anchor[a - 1], skip) {
                a -= 1;
            }
            for &id in &flush.anchor[a..] {
                if let Some(b) = tokenizer.byte_fallback_byte(id) {
                    anchor_bytes.push(b);
                }
            }
        }
        let mut run_raw = anchor_bytes.clone();
        let mut target_raw = anchor_bytes.len();
        for (idx, &id) in flush.flushed_tokens[run_start..run_end].iter().enumerate() {
            if let Some(b) = tokenizer.byte_fallback_byte(id) {
                run_raw.push(b);
                if run_start + idx < take {
                    target_raw += 1;
                }
            }
        }
        if std::str::from_utf8(&run_raw).is_ok() {
            let anchor_out =
                crate::byte_level::lossy_output_offset_at_raw(&run_raw, anchor_bytes.len(), false);
            let raw_out =
                crate::byte_level::lossy_output_offset_at_raw(&run_raw, target_raw, inclusive);
            return (base_offset + raw_out.saturating_sub(anchor_out))
                .clamp(base_offset, end_offset);
        }
        let rel_bytes = target_raw.saturating_sub(anchor_bytes.len());
        return (base_offset + rel_bytes * '\u{FFFD}'.len_utf8()).clamp(base_offset, end_offset);
    }
    window_remainder_len(tokenizer, flush, take).min(flush.emitted.len())
}

#[cfg(test)]
mod tests {
    use crate::{mock::MockTokenizer, *};

    #[test]
    fn test_sequence_new() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let seq = Sequence::new(tokenizer);
        assert!(seq.is_empty());
        assert_eq!(seq.len(), 0);
    }

    #[test]
    fn test_sequence_append_text() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        seq.append_text("Hello", false).unwrap();
        assert!(!seq.is_empty());

        let text = seq.text().unwrap();
        assert_eq!(text, "Hello");
    }

    #[test]
    fn test_sequence_append_token() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer.clone());

        let text1 = seq.append_token(1).unwrap();
        assert_eq!(text1, "Hello");

        let text2 = seq.append_token(2).unwrap();
        assert_eq!(text2, " world");
    }

    #[test]
    fn append_token_into_takes_the_text_only_into_a_buffer_with_no_allocation() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        let mut fresh = String::new();
        assert!(seq.append_token_into(1, &mut fresh).unwrap());
        assert_eq!(fresh, "Hello");

        let mut reused = String::with_capacity(256);
        reused.clear();
        assert!(seq.append_token_into(2, &mut reused).unwrap());
        assert_eq!(reused, " world");
        assert!(reused.capacity() >= 256);
    }

    #[test]
    fn test_sequence_clear() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        seq.append_text("Hello world", false).unwrap();
        assert!(!seq.is_empty());

        seq.clear();
        assert!(seq.is_empty());
        assert_eq!(seq.len(), 0);
    }

    #[test]
    fn test_sequence_debug() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        seq.append_text("Test", false).unwrap();
        let debug_str = format!("{seq:?}");
        assert!(debug_str.contains("Sequence"));
        assert!(debug_str.contains("total_tokens"));
    }

    #[test]
    fn test_sequence_token_drain() {
        let tokenizer = Arc::new(MockTokenizer::new());
        let mut seq = Sequence::new(tokenizer);

        let mut output = String::new();
        let mut all_token_ids = Vec::new();
        for i in 0..100 {
            let token_id = (i % 5) + 1; // cycle through mock tokens
            all_token_ids.push(token_id);
            let text = seq.append_token(token_id).unwrap();
            output.push_str(&text);
        }

        assert_eq!(seq.len(), 100);

        assert!(
            seq.token_ids().len() < 100,
            "Token buffer should be drained, but has {} entries",
            seq.token_ids().len()
        );

        let expected = seq.tokenizer().decode(&all_token_ids, false).unwrap();
        assert_eq!(
            output, expected,
            "Drained incremental output must match full decode"
        );
    }

    #[test]
    fn empty_seed_takes_unseeded_road_and_matches_fresh_sequence() {
        struct NoSeedDecoder {
            inner: Vec<TokenIdType>,
        }

        impl IncrementalDecoder for NoSeedDecoder {
            fn step(&mut self, token_id: TokenIdType) -> Result<String> {
                self.inner.push(token_id);
                Ok(format!("t{token_id}"))
            }

            fn finish_into(&mut self, out: &mut String) -> Result<bool> {
                if self.inner.is_empty() {
                    return Ok(false);
                }
                out.push_str(":end");
                self.inner.clear();
                Ok(true)
            }

            fn reset(&mut self) {
                self.inner.clear();
            }

            fn seed(&mut self, _ids: &[TokenIdType]) -> Result<()> {
                panic!("empty seed must not call IncrementalDecoder::seed");
            }
        }

        struct WrapTokenizer(MockTokenizer);

        impl Encoder for WrapTokenizer {
            fn encode(&self, input: &str, add_special_tokens: bool) -> Result<Encoding> {
                self.0.encode(input, add_special_tokens)
            }
            fn encode_batch(
                &self,
                inputs: &[&str],
                add_special_tokens: bool,
            ) -> Result<Vec<Encoding>> {
                self.0.encode_batch(inputs, add_special_tokens)
            }
        }

        impl Decoder for WrapTokenizer {
            fn decode(
                &self,
                token_ids: &[TokenIdType],
                skip_special_tokens: bool,
            ) -> Result<String> {
                self.0.decode(token_ids, skip_special_tokens)
            }
            fn sequence_decoder(
                &self,
                _skip_special_tokens: bool,
            ) -> Option<Box<dyn IncrementalDecoder>> {
                Some(Box::new(NoSeedDecoder { inner: Vec::new() }))
            }
        }

        impl TokenizerTrait for WrapTokenizer {
            fn vocab_size(&self) -> usize {
                self.0.vocab_size()
            }
            fn get_special_tokens(&self) -> &SpecialTokens {
                self.0.get_special_tokens()
            }
            fn token_to_id(&self, token: &str) -> Option<TokenIdType> {
                self.0.token_to_id(token)
            }
            fn id_to_token(&self, id: TokenIdType) -> Option<String> {
                self.0.id_to_token(id)
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        let tokenizers: [Arc<dyn TokenizerTrait>; 2] = [
            Arc::new(MockTokenizer::new()),
            Arc::new(WrapTokenizer(MockTokenizer::new())),
        ];

        for tok in tokenizers {
            let mut from_empty = Sequence::with_tokens(Arc::clone(&tok), Vec::new());
            let mut fresh = Sequence::new(Arc::clone(&tok));
            assert_eq!(from_empty.seeded, fresh.seeded);
            assert!(!from_empty.seeded);
            assert_eq!(from_empty.len(), fresh.len());
            assert_eq!(from_empty.prefix_index, fresh.prefix_index);
            assert_eq!(from_empty.skip_special_tokens, fresh.skip_special_tokens);
            assert_eq!(
                from_empty.incremental.is_some(),
                fresh.incremental.is_some()
            );
            for id in [1, 2, 3] {
                assert_eq!(
                    from_empty.append_token(id).unwrap(),
                    fresh.append_token(id).unwrap()
                );
            }
            assert_eq!(from_empty.finish().unwrap(), fresh.finish().unwrap());

            for skip in [false, true] {
                let mut from_empty =
                    Sequence::with_tokens_and_options(Arc::clone(&tok), Vec::new(), skip);
                let mut fresh = Sequence::new_with_options(Arc::clone(&tok), skip);
                assert_eq!(from_empty.seeded, fresh.seeded);
                assert!(!from_empty.seeded);
                assert_eq!(from_empty.len(), fresh.len());
                assert_eq!(from_empty.prefix_index, fresh.prefix_index);
                assert_eq!(from_empty.skip_special_tokens, fresh.skip_special_tokens);
                assert_eq!(
                    from_empty.incremental.is_some(),
                    fresh.incremental.is_some()
                );
                for id in [1, 2] {
                    assert_eq!(
                        from_empty.append_token(id).unwrap(),
                        fresh.append_token(id).unwrap()
                    );
                }
                assert_eq!(from_empty.finish().unwrap(), fresh.finish().unwrap());
            }
        }
    }
}
