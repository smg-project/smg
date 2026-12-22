use tokenizers::{
    decoders::DecoderWrapper, pattern::Pattern, pre_tokenizers::metaspace::PrependScheme,
    utils::SysRegex,
};

use crate::{
    byte_fallback::byte_token,
    byte_level::{cut_start, push_token_bytes_with_owners},
};

/// A piece of decoded text with one `(start_tok, end_tok)` half-open input-token range per byte.
/// All bytes belonging to a single UTF-8 character share the same range.
pub(crate) struct TrackedPiece {
    pub(crate) text: String,
    pub(crate) owners: Vec<(u32, u32)>,
}

impl TrackedPiece {
    pub(crate) fn new(text: String, owner: (u32, u32)) -> Self {
        let owners = vec![owner; text.len()];
        Self { text, owners }
    }
}

#[inline]
fn union_owners(slice: &[(u32, u32)]) -> (u32, u32) {
    let mut start = u32::MAX;
    let mut end = 0u32;
    for &(s, e) in slice {
        start = start.min(s);
        end = end.max(e);
    }
    if start == u32::MAX {
        (0, 0)
    } else {
        (start, end)
    }
}

/// Closes an open ByteFallback byte run into `out_text` and `out_owners`.
pub(crate) fn close_byte_run_into(
    run_bytes: &mut Vec<u8>,
    run_owners: &mut Vec<(u32, u32)>,
    out_text: &mut String,
    out_owners: &mut Vec<(u32, u32)>,
) {
    if run_bytes.is_empty() {
        return;
    }
    if let Ok(valid) = std::str::from_utf8(run_bytes) {
        for (off, ch) in valid.char_indices() {
            let len = ch.len_utf8();
            let own = union_owners(&run_owners[off..off + len]);
            out_text.push(ch);
            out_owners.extend(std::iter::repeat_n(own, len));
        }
    } else {
        for &own in run_owners.iter() {
            out_text.push('\u{FFFD}');
            out_owners.extend(std::iter::repeat_n(own, '\u{FFFD}'.len_utf8()));
        }
    }
    run_bytes.clear();
    run_owners.clear();
}

/// Runs `pieces` through `decoder` (or space-joins them when `None`), returning the final text
/// and per-byte `(start_tok, end_tok)` ownership ranges.
pub(crate) fn decode_chain_tracked(
    decoder: Option<&DecoderWrapper>,
    pieces: Vec<TrackedPiece>,
    finish: bool,
) -> Option<(String, Vec<(u32, u32)>)> {
    let Some(decoder) = decoder else {
        let mut text = String::new();
        let mut owners = Vec::new();
        for (idx, piece) in pieces.into_iter().enumerate() {
            if idx > 0 {
                let sep_owner = piece
                    .owners
                    .first()
                    .or_else(|| owners.last())
                    .copied()
                    .unwrap_or((0, 0));
                text.push(' ');
                owners.push(sep_owner);
            }
            text.push_str(&piece.text);
            owners.extend_from_slice(&piece.owners);
        }
        return Some((text, owners));
    };
    let final_pieces = apply_stage(decoder, pieces, finish)?;
    let total: usize = final_pieces.iter().map(|p| p.text.len()).sum();
    let mut text = String::with_capacity(total);
    let mut owners = Vec::with_capacity(total);
    for piece in final_pieces {
        text.push_str(&piece.text);
        owners.extend_from_slice(&piece.owners);
    }
    Some((text, owners))
}

fn apply_stage(
    decoder: &DecoderWrapper,
    pieces: Vec<TrackedPiece>,
    finish: bool,
) -> Option<Vec<TrackedPiece>> {
    match decoder {
        DecoderWrapper::Sequence(seq) => {
            let mut cur = pieces;
            for sub in seq.get_decoders() {
                cur = apply_stage(sub, cur, finish)?;
            }
            Some(cur)
        }
        DecoderWrapper::Fuse(_) => {
            let total: usize = pieces.iter().map(|p| p.text.len()).sum();
            let mut text = String::with_capacity(total);
            let mut owners = Vec::with_capacity(total);
            for piece in pieces {
                text.push_str(&piece.text);
                owners.extend_from_slice(&piece.owners);
            }
            Some(vec![TrackedPiece { text, owners }])
        }
        DecoderWrapper::Strip(rule) => Some(
            pieces
                .into_iter()
                .map(|piece| strip_piece(piece, rule.content, rule.start, rule.stop))
                .collect(),
        ),
        DecoderWrapper::ByteFallback(_) => Some(apply_byte_fallback(pieces)),
        DecoderWrapper::ByteLevel(_) => Some(vec![apply_byte_level(pieces, finish)]),
        DecoderWrapper::Replace(rule) => apply_replace(pieces, rule),
        DecoderWrapper::Metaspace(ms) => {
            let marker = ms.get_replacement();
            let drop_first = ms.get_prepend_scheme() != PrependScheme::Never;
            Some(
                pieces
                    .into_iter()
                    .enumerate()
                    .map(|(idx, piece)| {
                        apply_metaspace_piece(piece, marker, idx == 0 && drop_first)
                    })
                    .collect(),
            )
        }
        DecoderWrapper::WordPiece(wp) => {
            let mut prev_owner = (0u32, 0u32);
            Some(
                pieces
                    .into_iter()
                    .enumerate()
                    .map(|(idx, piece)| {
                        let out =
                            apply_wordpiece_piece(piece, idx, &wp.prefix, wp.cleanup, prev_owner);
                        if let Some(&last) = out.owners.last() {
                            prev_owner = (last.1, last.1);
                        }
                        out
                    })
                    .collect(),
            )
        }
        DecoderWrapper::BPE(bpe) => {
            if pieces.is_empty() {
                return Some(pieces);
            }
            let last = pieces.len() - 1;
            Some(
                pieces
                    .into_iter()
                    .enumerate()
                    .map(|(idx, mut piece)| {
                        let repl = if idx == last { "" } else { " " };
                        replace_literal(&mut piece, &bpe.suffix, repl);
                        piece
                    })
                    .collect(),
            )
        }
        DecoderWrapper::CTC(ctc) => Some(apply_ctc(
            pieces,
            &ctc.pad_token,
            &ctc.word_delimiter_token,
            ctc.cleanup,
        )),
    }
}

fn strip_piece(piece: TrackedPiece, content: char, start: usize, stop: usize) -> TrackedPiece {
    let mut start_byte = 0;
    for (idx, (off, ch)) in piece.text.char_indices().enumerate().take(start) {
        if ch == content {
            start_byte = off + ch.len_utf8();
        } else {
            let _ = idx;
            break;
        }
    }
    let mut stop_byte = piece.text.len();
    for (idx, (off, ch)) in piece.text.char_indices().rev().enumerate().take(stop) {
        if ch == content {
            stop_byte = off;
        } else {
            let _ = idx;
            break;
        }
    }
    let stop_byte = stop_byte.max(start_byte);
    TrackedPiece {
        text: piece.text[start_byte..stop_byte].to_string(),
        owners: piece.owners[start_byte..stop_byte].to_vec(),
    }
}

fn close_byte_fallback_pieces(
    run_bytes: &mut Vec<u8>,
    run_owners: &mut Vec<(u32, u32)>,
    out: &mut Vec<TrackedPiece>,
) {
    if run_bytes.is_empty() {
        return;
    }
    if let Ok(valid) = std::str::from_utf8(run_bytes) {
        let mut text = String::with_capacity(valid.len());
        let mut owners = Vec::with_capacity(valid.len());
        for (off, ch) in valid.char_indices() {
            let len = ch.len_utf8();
            let own = union_owners(&run_owners[off..off + len]);
            text.push(ch);
            owners.extend(std::iter::repeat_n(own, len));
        }
        out.push(TrackedPiece { text, owners });
    } else {
        for &own in run_owners.iter() {
            out.push(TrackedPiece::new("\u{FFFD}".to_string(), own));
        }
    }
    run_bytes.clear();
    run_owners.clear();
}

fn apply_byte_fallback(pieces: Vec<TrackedPiece>) -> Vec<TrackedPiece> {
    let mut out = Vec::with_capacity(pieces.len());
    let mut run_bytes = Vec::new();
    let mut run_owners = Vec::new();
    for piece in pieces {
        if let Some(byte) = byte_token(&piece.text) {
            run_bytes.push(byte);
            run_owners.push(union_owners(&piece.owners));
        } else {
            close_byte_fallback_pieces(&mut run_bytes, &mut run_owners, &mut out);
            out.push(piece);
        }
    }
    close_byte_fallback_pieces(&mut run_bytes, &mut run_owners, &mut out);
    out
}

fn apply_byte_level(pieces: Vec<TrackedPiece>, finish: bool) -> TrackedPiece {
    let total: usize = pieces.iter().map(|p| p.text.len()).sum();
    let mut raw_bytes = Vec::with_capacity(total);
    let mut raw_owners = Vec::with_capacity(total);
    for piece in pieces {
        push_token_bytes_with_owners(&piece.text, &piece.owners, &mut raw_bytes, &mut raw_owners);
    }
    if finish {
        let end = cut_start(&raw_bytes);
        raw_bytes.truncate(end);
        raw_owners.truncate(end);
    }
    let mut text = String::with_capacity(raw_bytes.len());
    let mut owners = Vec::with_capacity(raw_bytes.len());
    let mut raw_pos = 0;
    for chunk in raw_bytes.utf8_chunks() {
        let valid = chunk.valid();
        for (off, ch) in valid.char_indices() {
            let len = ch.len_utf8();
            let own = union_owners(&raw_owners[raw_pos + off..raw_pos + off + len]);
            text.push(ch);
            owners.extend(std::iter::repeat_n(own, len));
        }
        raw_pos += valid.len();
        let invalid = chunk.invalid();
        if !invalid.is_empty() {
            let own = union_owners(&raw_owners[raw_pos..raw_pos + invalid.len()]);
            text.push('\u{FFFD}');
            owners.extend(std::iter::repeat_n(own, '\u{FFFD}'.len_utf8()));
            raw_pos += invalid.len();
        }
    }
    TrackedPiece { text, owners }
}

fn apply_replace(
    mut pieces: Vec<TrackedPiece>,
    rule: &tokenizers::normalizers::Replace,
) -> Option<Vec<TrackedPiece>> {
    let serialized = serde_json::to_value(rule).ok()?;
    let pattern = &serialized["pattern"];
    if let Some(literal) = pattern["String"].as_str() {
        if !literal.is_empty() {
            for piece in &mut pieces {
                replace_literal(piece, literal, &rule.content);
            }
            return Some(pieces);
        }
        let regex = SysRegex::new("").ok()?;
        for piece in &mut pieces {
            replace_regex(piece, &regex, &rule.content)?;
        }
        return Some(pieces);
    }
    let expr = pattern["Regex"].as_str()?;
    let regex = SysRegex::new(expr).ok()?;
    for piece in &mut pieces {
        replace_regex(piece, &regex, &rule.content)?;
    }
    Some(pieces)
}

fn replace_literal(piece: &mut TrackedPiece, pattern: &str, content: &str) {
    if pattern.is_empty() || !piece.text.contains(pattern) {
        return;
    }
    let mut new_text = String::with_capacity(piece.text.len());
    let mut new_owners = Vec::with_capacity(piece.owners.len());
    let mut last = 0;
    for (start, matched) in piece.text.match_indices(pattern) {
        let stop = start + matched.len();
        if start > last {
            new_text.push_str(&piece.text[last..start]);
            new_owners.extend_from_slice(&piece.owners[last..start]);
        }
        if !content.is_empty() {
            let own = union_owners(&piece.owners[start..stop]);
            new_text.push_str(content);
            new_owners.extend(std::iter::repeat_n(own, content.len()));
        }
        last = stop;
    }
    if last < piece.text.len() {
        new_text.push_str(&piece.text[last..]);
        new_owners.extend_from_slice(&piece.owners[last..]);
    }
    piece.text = new_text;
    piece.owners = new_owners;
}

fn replace_regex(piece: &mut TrackedPiece, regex: &SysRegex, content: &str) -> Option<()> {
    let matches = regex.find_matches(&piece.text).ok()?;
    let mut new_text = String::with_capacity(piece.text.len());
    let mut new_owners = Vec::with_capacity(piece.owners.len());
    for ((start, stop), is_match) in matches {
        if !is_match {
            new_text.push_str(&piece.text[start..stop]);
            new_owners.extend_from_slice(&piece.owners[start..stop]);
        } else if !content.is_empty() {
            let own = if start < stop {
                union_owners(&piece.owners[start..stop])
            } else if start > 0 {
                piece.owners[start - 1]
            } else {
                piece.owners.first().copied().unwrap_or((0, 0))
            };
            new_text.push_str(content);
            new_owners.extend(std::iter::repeat_n(own, content.len()));
        }
    }
    piece.text = new_text;
    piece.owners = new_owners;
    Some(())
}

fn apply_metaspace_piece(piece: TrackedPiece, marker: char, drop_marker: bool) -> TrackedPiece {
    let mut text = String::with_capacity(piece.text.len());
    let mut owners = Vec::with_capacity(piece.owners.len());
    for (off, ch) in piece.text.char_indices() {
        let own = piece.owners[off];
        if ch == marker {
            if !drop_marker {
                text.push(' ');
                owners.push(own);
            }
        } else {
            text.push(ch);
            owners.extend(std::iter::repeat_n(own, ch.len_utf8()));
        }
    }
    TrackedPiece { text, owners }
}

fn cleanup_tracked(piece: &mut TrackedPiece) {
    const RULES: [(&str, &str); 11] = [
        (" .", "."),
        (" ?", "?"),
        (" !", "!"),
        (" ,", ","),
        (" ' ", "'"),
        (" n't", "n't"),
        (" 'm", "'m"),
        (" do not", " don't"),
        (" 's", "'s"),
        (" 've", "'ve"),
        (" 're", "'re"),
    ];
    for (pat, repl) in RULES {
        replace_literal(piece, pat, repl);
    }
}

fn apply_wordpiece_piece(
    mut piece: TrackedPiece,
    idx: usize,
    prefix: &str,
    cleanup: bool,
    fallback_owner: (u32, u32),
) -> TrackedPiece {
    if idx != 0 {
        if piece.text.starts_with(prefix) {
            let cut = prefix.len();
            piece.text.drain(..cut);
            piece.owners.drain(..cut);
        } else {
            let own = piece.owners.first().copied().unwrap_or(fallback_owner);
            piece.text.insert(0, ' ');
            piece.owners.insert(0, own);
        }
    }
    if cleanup {
        cleanup_tracked(&mut piece);
    }
    piece
}

fn apply_ctc(
    pieces: Vec<TrackedPiece>,
    pad_token: &str,
    word_delimiter_token: &str,
    cleanup: bool,
) -> Vec<TrackedPiece> {
    let mut deduped: Vec<TrackedPiece> = Vec::with_capacity(pieces.len());
    for piece in pieces {
        if let Some(prev) = deduped.last_mut().filter(|p| p.text == piece.text) {
            for (a, &b) in prev.owners.iter_mut().zip(&piece.owners) {
                a.0 = a.0.min(b.0);
                a.1 = a.1.max(b.1);
            }
        } else {
            deduped.push(piece);
        }
    }
    let mut out = Vec::with_capacity(deduped.len());
    for mut piece in deduped {
        replace_literal(&mut piece, pad_token, "");
        if cleanup {
            cleanup_tracked(&mut piece);
            replace_literal(&mut piece, word_delimiter_token, " ");
        }
        if !piece.text.is_empty() {
            out.push(piece);
        }
    }
    out
}
