use tokenizers::{
    decoders::DecoderWrapper, pattern::Pattern, pre_tokenizers::metaspace::PrependScheme,
    utils::SysRegex, Decoder as _,
};

use crate::{
    byte_fallback::byte_token,
    byte_level::{cut_start, push_token_bytes_with_owners},
};

#[cfg(test)]
thread_local! {
    static ZERO_WIDTH_PROBES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static ZERO_WIDTH_FULL_SCAN_BYTES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static ZERO_WIDTH_REPLAY_STAGES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_zero_width_probe() {
    ZERO_WIDTH_PROBES.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
fn count_zero_width_full_scan(bytes: usize) {
    ZERO_WIDTH_FULL_SCAN_BYTES.with(|c| c.set(c.get() + bytes as u64));
}

#[cfg(test)]
fn count_zero_width_replay_stage() {
    ZERO_WIDTH_REPLAY_STAGES.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
pub(crate) fn zero_width_probe_stats() -> (u64, u64) {
    (
        ZERO_WIDTH_PROBES.with(std::cell::Cell::get),
        ZERO_WIDTH_FULL_SCAN_BYTES.with(std::cell::Cell::get),
    )
}

#[cfg(test)]
pub(crate) fn zero_width_replay_stages() -> u64 {
    ZERO_WIDTH_REPLAY_STAGES.with(std::cell::Cell::get)
}

/// A piece of decoded text with one `(start_tok, end_tok)` half-open input-token range per byte
/// and its original source range `source` (retained even when `text` is empty).
#[derive(Clone)]
pub(crate) struct TrackedPiece {
    pub(crate) text: String,
    pub(crate) owners: Vec<(u32, u32)>,
    pub(crate) source: (u32, u32),
}

impl TrackedPiece {
    pub(crate) fn new(text: String, owner: (u32, u32)) -> Self {
        let owners = vec![owner; text.len()];
        Self {
            text,
            owners,
            source: owner,
        }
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

#[inline]
fn union_sources(pieces: &[TrackedPiece]) -> (u32, u32) {
    let mut start = u32::MAX;
    let mut end = 0u32;
    for p in pieces {
        start = start.min(p.source.0);
        end = end.max(p.source.1);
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

/// Lossily decodes `raw_bytes` identically to `String::from_utf8_lossy`, propagating each
/// character's unioned byte ownership from `raw_owners`.
pub(crate) fn decode_lossy_utf8_tracked(
    raw_bytes: &[u8],
    raw_owners: &[(u32, u32)],
) -> (String, Vec<(u32, u32)>) {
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
    (text, owners)
}

fn flatten_stages<'a>(decoder: &'a DecoderWrapper, out: &mut Vec<&'a DecoderWrapper>) {
    match decoder {
        DecoderWrapper::Sequence(seq) => {
            for sub in seq.get_decoders() {
                flatten_stages(sub, out);
            }
        }
        other => out.push(other),
    }
}

fn stage_always_rewrites_prefix(stage: &DecoderWrapper) -> bool {
    match stage {
        DecoderWrapper::Replace(_)
        | DecoderWrapper::Strip(_)
        | DecoderWrapper::BPE(_)
        | DecoderWrapper::CTC(_) => true,
        DecoderWrapper::WordPiece(wp) => wp.cleanup,
        DecoderWrapper::Sequence(_)
        | DecoderWrapper::Fuse(_)
        | DecoderWrapper::ByteFallback(_)
        | DecoderWrapper::ByteLevel(_)
        | DecoderWrapper::Metaspace(_) => false,
    }
}

#[derive(Clone)]
struct TextPiece {
    text: String,
    source: (u32, u32),
}

enum ReplayedPrefix {
    NotNeeded,
    Removed,
    Text(String),
}

fn union_text_sources(pieces: &[TextPiece]) -> (u32, u32) {
    let mut start = u32::MAX;
    let mut end = 0u32;
    for p in pieces {
        start = start.min(p.source.0);
        end = end.max(p.source.1);
    }
    if start == u32::MAX {
        (0, 0)
    } else {
        (start, end)
    }
}

fn close_text_byte_run(
    bytes: &mut Vec<u8>,
    sources: &mut Vec<(u32, u32)>,
    out: &mut Vec<TextPiece>,
) {
    if bytes.is_empty() {
        return;
    }
    if let Ok(valid) = std::str::from_utf8(bytes) {
        out.push(TextPiece {
            text: valid.to_string(),
            source: union_owners(sources),
        });
    } else {
        for &source in sources.iter() {
            out.push(TextPiece {
                text: "\u{FFFD}".to_string(),
                source,
            });
        }
    }
    bytes.clear();
    sources.clear();
}

fn replay_stage_text(stage: &DecoderWrapper, pieces: Vec<TextPiece>) -> Option<Vec<TextPiece>> {
    #[cfg(test)]
    count_zero_width_replay_stage();
    if pieces.is_empty() {
        return Some(pieces);
    }
    match stage {
        DecoderWrapper::Sequence(seq) => {
            let mut cur = pieces;
            for sub in seq.get_decoders() {
                cur = replay_stage_text(sub, cur)?;
            }
            Some(cur)
        }
        DecoderWrapper::Fuse(_) | DecoderWrapper::ByteLevel(_) => {
            let source = union_text_sources(&pieces);
            let texts: Vec<String> = pieces.into_iter().map(|p| p.text).collect();
            let out = stage.decode_chain(texts).ok()?;
            Some(
                out.into_iter()
                    .map(|text| TextPiece { text, source })
                    .collect(),
            )
        }
        DecoderWrapper::Replace(_)
        | DecoderWrapper::Strip(_)
        | DecoderWrapper::Metaspace(_)
        | DecoderWrapper::WordPiece(_)
        | DecoderWrapper::BPE(_) => {
            let (texts, sources): (Vec<String>, Vec<(u32, u32)>) =
                pieces.into_iter().map(|p| (p.text, p.source)).unzip();
            let out = stage.decode_chain(texts).ok()?;
            if out.len() != sources.len() {
                return None;
            }
            Some(
                out.into_iter()
                    .zip(sources)
                    .map(|(text, source)| TextPiece { text, source })
                    .collect(),
            )
        }
        DecoderWrapper::ByteFallback(_) => {
            let mut out = Vec::with_capacity(pieces.len());
            let mut run_bytes = Vec::new();
            let mut run_sources = Vec::new();
            for piece in pieces {
                if let Some(byte) = byte_token(&piece.text) {
                    run_bytes.push(byte);
                    run_sources.push(piece.source);
                } else {
                    close_text_byte_run(&mut run_bytes, &mut run_sources, &mut out);
                    out.push(piece);
                }
            }
            close_text_byte_run(&mut run_bytes, &mut run_sources, &mut out);
            Some(out)
        }
        DecoderWrapper::CTC(ctc) => {
            let mut deduped: Vec<TextPiece> = Vec::with_capacity(pieces.len());
            for piece in pieces {
                if let Some(prev) = deduped.last_mut().filter(|p| p.text == piece.text) {
                    prev.source = (
                        prev.source.0.min(piece.source.0),
                        prev.source.1.max(piece.source.1),
                    );
                } else {
                    deduped.push(piece);
                }
            }
            let mut out = Vec::with_capacity(deduped.len());
            for mut piece in deduped {
                piece.text = piece.text.replace(&ctc.pad_token, "");
                if ctc.cleanup {
                    for (pat, repl) in CLEANUP_RULES {
                        piece.text = piece.text.replace(pat, repl);
                    }
                    piece.text = piece.text.replace(&ctc.word_delimiter_token, " ");
                }
                if !piece.text.is_empty() {
                    out.push(piece);
                }
            }
            Some(out)
        }
    }
}

struct PrefixReplay<'a> {
    preceding: &'a [&'a DecoderWrapper],
    initial: &'a [TextPiece],
    always_replay: bool,
    has_byte_fallback: bool,
}

impl<'a> PrefixReplay<'a> {
    fn replay_for(&self, left_end: usize, piece_source: (u32, u32)) -> Option<ReplayedPrefix> {
        let needs_replay = self.always_replay
            || (self.has_byte_fallback
                && left_end > 0
                && left_end < self.initial.len()
                && byte_token(&self.initial[left_end - 1].text).is_some()
                && byte_token(&self.initial[left_end].text).is_some());
        if !needs_replay {
            return Some(ReplayedPrefix::NotNeeded);
        }
        let end = left_end.min(self.initial.len());
        let mut cur = self.initial[..end].to_vec();
        for &stage in self.preceding {
            cur = replay_stage_text(stage, cur)?;
        }
        match cur.into_iter().rev().find(|p| p.source.1 > piece_source.0) {
            Some(matched) => Some(ReplayedPrefix::Text(matched.text)),
            None => Some(ReplayedPrefix::Removed),
        }
    }
}

fn run_stages(
    stages: &[&DecoderWrapper],
    pieces: Vec<TrackedPiece>,
    finish: bool,
    cuts: Option<&[u32]>,
) -> Option<Vec<TrackedPiece>> {
    let has_adjacent_byte_tokens = pieces
        .windows(2)
        .any(|w| byte_token(&w[0].text).is_some() && byte_token(&w[1].text).is_some());
    let mut seen_rewrite = false;
    let mut seen_byte_fallback = false;
    let mut needs_snapshot = false;
    for &stage in stages {
        if matches!(stage, DecoderWrapper::Replace(_))
            && (seen_rewrite || (seen_byte_fallback && has_adjacent_byte_tokens))
        {
            needs_snapshot = true;
            break;
        }
        seen_rewrite |= stage_always_rewrites_prefix(stage);
        seen_byte_fallback |= matches!(stage, DecoderWrapper::ByteFallback(_));
    }
    let initial: Option<Vec<TextPiece>> = needs_snapshot.then(|| {
        pieces
            .iter()
            .map(|p| TextPiece {
                text: p.text.clone(),
                source: p.source,
            })
            .collect()
    });
    let mut has_later_replace = vec![false; stages.len()];
    let mut seen_later_replace = false;
    for idx in (0..stages.len()).rev() {
        has_later_replace[idx] = seen_later_replace;
        seen_later_replace |= matches!(stages[idx], DecoderWrapper::Replace(_));
    }

    let mut cur = pieces;
    let mut always_replay = false;
    let mut has_byte_fallback = false;
    for (idx, &stage) in stages.iter().enumerate() {
        let replay = initial.as_deref().and_then(|init| {
            (always_replay || (has_byte_fallback && has_adjacent_byte_tokens)).then_some(
                PrefixReplay {
                    preceding: &stages[..idx],
                    initial: init,
                    always_replay,
                    has_byte_fallback,
                },
            )
        });
        let stage_cuts = (!has_later_replace[idx]).then_some(cuts).flatten();
        cur = apply_single_stage(stage, cur, finish, stage_cuts, replay.as_ref())?;
        always_replay |= stage_always_rewrites_prefix(stage);
        has_byte_fallback |= matches!(stage, DecoderWrapper::ByteFallback(_));
    }
    Some(cur)
}

/// Runs `pieces` through `decoder` (or space-joins them when `None`), returning the final text
/// and per-byte `(start_tok, end_tok)` ownership ranges.
pub(crate) fn decode_chain_tracked(
    decoder: Option<&DecoderWrapper>,
    pieces: Vec<TrackedPiece>,
    finish: bool,
    cuts: Option<&[u32]>,
) -> Option<(String, Vec<(u32, u32)>)> {
    let Some(decoder) = decoder else {
        let mut text = String::new();
        let mut owners = Vec::new();
        for (idx, piece) in pieces.into_iter().enumerate() {
            if idx > 0 {
                let sep_owner = piece.owners.first().copied().unwrap_or(piece.source);
                text.push(' ');
                owners.push(sep_owner);
            }
            text.push_str(&piece.text);
            owners.extend_from_slice(&piece.owners);
        }
        return Some((text, owners));
    };
    let mut stages = Vec::new();
    flatten_stages(decoder, &mut stages);
    let final_pieces = run_stages(&stages, pieces, finish, cuts)?;
    let total: usize = final_pieces.iter().map(|p| p.text.len()).sum();
    let mut text = String::with_capacity(total);
    let mut owners = Vec::with_capacity(total);
    for piece in final_pieces {
        text.push_str(&piece.text);
        owners.extend_from_slice(&piece.owners);
    }
    Some((text, owners))
}

fn apply_single_stage(
    decoder: &DecoderWrapper,
    pieces: Vec<TrackedPiece>,
    finish: bool,
    cuts: Option<&[u32]>,
    replay: Option<&PrefixReplay<'_>>,
) -> Option<Vec<TrackedPiece>> {
    match decoder {
        DecoderWrapper::Sequence(seq) => {
            let mut sub_stages = Vec::new();
            for sub in seq.get_decoders() {
                flatten_stages(sub, &mut sub_stages);
            }
            run_stages(&sub_stages, pieces, finish, cuts)
        }
        DecoderWrapper::Fuse(_) => {
            let source = union_sources(&pieces);
            let total: usize = pieces.iter().map(|p| p.text.len()).sum();
            let mut text = String::with_capacity(total);
            let mut owners = Vec::with_capacity(total);
            for piece in pieces {
                text.push_str(&piece.text);
                owners.extend_from_slice(&piece.owners);
            }
            Some(vec![TrackedPiece {
                text,
                owners,
                source,
            }])
        }
        DecoderWrapper::Strip(rule) => Some(
            pieces
                .into_iter()
                .map(|piece| strip_piece(piece, rule.content, rule.start, rule.stop))
                .collect(),
        ),
        DecoderWrapper::ByteFallback(_) => Some(apply_byte_fallback(pieces)),
        DecoderWrapper::ByteLevel(_) => Some(vec![apply_byte_level(pieces, finish)]),
        DecoderWrapper::Replace(rule) => apply_replace(pieces, rule, cuts, replay),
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
        DecoderWrapper::WordPiece(wp) => Some(
            pieces
                .into_iter()
                .enumerate()
                .map(|(idx, piece)| apply_wordpiece_piece(piece, idx, &wp.prefix, wp.cleanup))
                .collect(),
        ),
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
    for (off, ch) in piece.text.char_indices().take(start) {
        if ch != content {
            break;
        }
        start_byte = off + ch.len_utf8();
    }
    let mut stop_byte = piece.text.len();
    for (off, ch) in piece.text.char_indices().rev().take(stop) {
        if ch != content {
            break;
        }
        stop_byte = off;
    }
    let stop_byte = stop_byte.max(start_byte);
    TrackedPiece {
        text: piece.text[start_byte..stop_byte].to_string(),
        owners: piece.owners[start_byte..stop_byte].to_vec(),
        source: piece.source,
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
        let source = union_owners(run_owners);
        out.push(TrackedPiece {
            text,
            owners,
            source,
        });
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
    let source = union_sources(&pieces);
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
    let (text, owners) = decode_lossy_utf8_tracked(&raw_bytes, &raw_owners);
    TrackedPiece {
        text,
        owners,
        source,
    }
}

struct RegexProbes<'a> {
    regex: &'a SysRegex,
    zero_width_at_end: Option<SysRegex>,
    needs_verify_on_hit: bool,
}

fn compile_wrapped_regex(prefix: &str, expr: &str, suffix: &str) -> Option<SysRegex> {
    SysRegex::new(&format!("{prefix}{expr}{suffix}"))
        .ok()
        .or_else(|| SysRegex::new(&format!("{prefix}{expr}\n{suffix}")).ok())
}

fn has_unescaped_esc(expr: &str, target: u8) -> bool {
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            let mut slashes = 0usize;
            while i < bytes.len() && bytes[i] == b'\\' {
                slashes += 1;
                i += 1;
            }
            if slashes & 1 == 1 && i < bytes.len() && bytes[i] == target {
                return true;
            }
        } else {
            i += 1;
        }
    }
    false
}

fn has_unescaped_char(expr: &str, target: u8) -> bool {
    let bytes = expr.as_bytes();
    let mut slashes = 0usize;
    for &b in bytes {
        if b == b'\\' {
            slashes += 1;
        } else {
            if b == target && slashes & 1 == 0 {
                return true;
            }
            slashes = 0;
        }
    }
    false
}

fn is_pure_zero_width(expr: &str) -> bool {
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'^' | b'$' | b'|' => i += 1,
            b'\\' => {
                if i + 1 >= bytes.len() {
                    return false;
                }
                if !matches!(bytes[i + 1], b'b' | b'B' | b'A' | b'z' | b'Z') {
                    return false;
                }
                i += 2;
            }
            b'(' => {
                let start = if bytes[i..].starts_with(b"(?=") || bytes[i..].starts_with(b"(?!") {
                    i + 3
                } else if bytes[i..].starts_with(b"(?<=") || bytes[i..].starts_with(b"(?<!") {
                    i + 4
                } else {
                    return false;
                };
                let mut depth = 1usize;
                let mut j = start;
                while j < bytes.len() && depth > 0 {
                    match bytes[j] {
                        b'\\' => {
                            j += 2;
                            continue;
                        }
                        b'[' | b'#' => return false,
                        b'(' => {
                            if bytes[j..].starts_with(b"(?#") {
                                return false;
                            }
                            depth += 1;
                        }
                        b')' => depth -= 1,
                        _ => {}
                    }
                    j += 1;
                }
                if depth != 0 {
                    return false;
                }
                i = j;
            }
            _ => return false,
        }
    }
    true
}

// Owners on the same side of every cut, by `c <= start` and by `c < end`, answer each
// `partition_point` in `sequence::resolve_window_marks` alike, so either may own an insertion.
fn owners_separated_by_cuts(left: (u32, u32), right: (u32, u32), cuts: &[u32]) -> bool {
    let start_bucket = |s: u32| cuts.partition_point(|&c| c <= s);
    let end_bucket = |e: u32| cuts.partition_point(|&c| c < e);
    start_bucket(left.0) != start_bucket(right.0) || end_bucket(left.1) != end_bucket(right.1)
}

impl<'a> RegexProbes<'a> {
    fn new(regex: &'a SysRegex, expr: &str) -> Self {
        let needs_full_prefix = has_unescaped_esc(expr, b'K')
            || has_unescaped_esc(expr, b'G')
            || expr.contains("\\g<0>")
            || expr.contains("\\g'0'")
            || expr.contains("(?R)")
            || expr.contains("(?0)");
        let pure_zero_width = !needs_full_prefix && is_pure_zero_width(expr);
        let needs_verify_on_hit = !pure_zero_width
            && (has_unescaped_char(expr, b'$')
                || has_unescaped_esc(expr, b'z')
                || has_unescaped_esc(expr, b'Z')
                || has_unescaped_esc(expr, b'b')
                || has_unescaped_esc(expr, b'B')
                || expr.contains("(?=")
                || expr.contains("(?!")
                || expr.contains("(?~"));
        // `\z(?=(?:expr)\z)\z` has fixed match length 0 with a trailing `\z`, so Oniguruma
        // jumps directly to `end` in O(1) while preserving the full prefix for lookbehinds/anchors.
        let zero_width_at_end = if needs_full_prefix {
            None
        } else {
            compile_wrapped_regex("\\z(?=(?:", expr, ")\\z)\\z")
        };
        Self {
            regex,
            zero_width_at_end,
            needs_verify_on_hit,
        }
    }

    fn left_matches_at(&self, prefix: &str) -> bool {
        let end = prefix.len();
        #[cfg(test)]
        count_zero_width_probe();
        if let Some(re) = &self.zero_width_at_end {
            if re.find_iter(prefix).next() != Some((end, end)) {
                return false;
            }
            if !self.needs_verify_on_hit {
                return true;
            }
        }
        #[cfg(test)]
        count_zero_width_full_scan(end);
        self.regex
            .find_iter(prefix)
            .any(|(s, e)| s == end && e == end)
    }

    fn left_matches_replayed(
        &self,
        replayed_text: &str,
        expected_before: &str,
        content: &str,
    ) -> bool {
        #[cfg(test)]
        count_zero_width_probe();
        #[cfg(test)]
        count_zero_width_full_scan(replayed_text.len());
        let Ok(matches) = self.regex.find_matches(replayed_text) else {
            return false;
        };
        let mut out_pos = 0usize;
        for ((s, e), is_match) in matches {
            if !is_match {
                let seg = &replayed_text[s..e];
                if !expected_before[out_pos..].starts_with(seg) {
                    return false;
                }
                out_pos += seg.len();
            } else if out_pos == expected_before.len() {
                return true;
            } else if !expected_before[out_pos..].starts_with(content) {
                return false;
            } else {
                out_pos += content.len();
            }
        }
        false
    }
}

fn apply_replace(
    mut pieces: Vec<TrackedPiece>,
    rule: &tokenizers::normalizers::Replace,
    cuts: Option<&[u32]>,
    replay: Option<&PrefixReplay<'_>>,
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
        let probes = RegexProbes::new(&regex, "");
        for piece in &mut pieces {
            replace_regex(piece, &probes, &rule.content, cuts, replay)?;
        }
        return Some(pieces);
    }
    let expr = pattern["Regex"].as_str()?;
    let regex = SysRegex::new(expr).ok()?;
    let probes = RegexProbes::new(&regex, expr);
    for piece in &mut pieces {
        replace_regex(piece, &probes, &rule.content, cuts, replay)?;
    }
    Some(pieces)
}

fn push_replaced_segment(
    matched: &str,
    matched_owners: &[(u32, u32)],
    content: &str,
    out_text: &mut String,
    out_owners: &mut Vec<(u32, u32)>,
) {
    if content.is_empty() {
        return;
    }
    let mut pfx = 0;
    for (a, b) in matched.chars().zip(content.chars()) {
        if a != b {
            break;
        }
        pfx += a.len_utf8();
    }
    let mut sfx = 0;
    for (a, b) in matched[pfx..]
        .chars()
        .rev()
        .zip(content[pfx..].chars().rev())
    {
        if a != b {
            break;
        }
        sfx += a.len_utf8();
    }
    if pfx == 0 && sfx == 0 {
        if let Some(pos) = matched.find(content) {
            if matched.rfind(content) == Some(pos) {
                out_text.push_str(content);
                out_owners.extend_from_slice(&matched_owners[pos..pos + content.len()]);
                return;
            }
        }
    }
    if pfx > 0 {
        out_text.push_str(&matched[..pfx]);
        out_owners.extend_from_slice(&matched_owners[..pfx]);
    }
    let repl_mid = &content[pfx..content.len() - sfx];
    if !repl_mid.is_empty() {
        let orig_mid_end = matched.len() - sfx;
        let own = if pfx < orig_mid_end {
            union_owners(&matched_owners[pfx..orig_mid_end])
        } else if sfx > 0 {
            matched_owners[orig_mid_end]
        } else {
            matched_owners[pfx - 1]
        };
        out_text.push_str(repl_mid);
        out_owners.extend(std::iter::repeat_n(own, repl_mid.len()));
    }
    if sfx > 0 {
        let orig_sfx = matched.len() - sfx;
        out_text.push_str(&matched[orig_sfx..]);
        out_owners.extend_from_slice(&matched_owners[orig_sfx..]);
    }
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
        push_replaced_segment(
            matched,
            &piece.owners[start..stop],
            content,
            &mut new_text,
            &mut new_owners,
        );
        last = stop;
    }
    if last < piece.text.len() {
        new_text.push_str(&piece.text[last..]);
        new_owners.extend_from_slice(&piece.owners[last..]);
    }
    piece.text = new_text;
    piece.owners = new_owners;
}

fn replace_regex(
    piece: &mut TrackedPiece,
    probes: &RegexProbes<'_>,
    content: &str,
    cuts: Option<&[u32]>,
    replay: Option<&PrefixReplay<'_>>,
) -> Option<()> {
    let matches = probes.regex.find_matches(&piece.text).ok()?;
    let mut new_text = String::with_capacity(piece.text.len());
    let mut new_owners = Vec::with_capacity(piece.owners.len());
    for ((start, stop), is_match) in matches {
        if !is_match {
            new_text.push_str(&piece.text[start..stop]);
            new_owners.extend_from_slice(&piece.owners[start..stop]);
        } else if start < stop {
            push_replaced_segment(
                &piece.text[start..stop],
                &piece.owners[start..stop],
                content,
                &mut new_text,
                &mut new_owners,
            );
        } else if !content.is_empty() {
            let own = if start == 0 {
                piece.owners.first().copied().unwrap_or(piece.source)
            } else if start == piece.text.len() {
                piece.owners.last().copied().unwrap_or(piece.source)
            } else if piece.owners[start - 1] == piece.owners[start]
                || cuts.is_some_and(|c| {
                    !owners_separated_by_cuts(piece.owners[start - 1], piece.owners[start], c)
                })
            {
                piece.owners[start]
            } else {
                let left_owner = piece.owners[start - 1];
                let raw_prefix = &piece.text[..start];
                let replayed = match replay {
                    Some(r) => r.replay_for(left_owner.1 as usize, piece.source)?,
                    None => ReplayedPrefix::NotNeeded,
                };
                let left_owns = match replayed {
                    ReplayedPrefix::Removed => false,
                    ReplayedPrefix::NotNeeded => probes.left_matches_at(raw_prefix),
                    ReplayedPrefix::Text(text) if text == raw_prefix => {
                        probes.left_matches_at(raw_prefix)
                    }
                    ReplayedPrefix::Text(text) => {
                        probes.left_matches_replayed(&text, &new_text, content)
                    }
                };
                if left_owns {
                    left_owner
                } else {
                    piece.owners[start]
                }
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
    TrackedPiece {
        text,
        owners,
        source: piece.source,
    }
}

const CLEANUP_RULES: [(&str, &str); 11] = [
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

fn cleanup_tracked(piece: &mut TrackedPiece) {
    for (pat, repl) in CLEANUP_RULES {
        replace_literal(piece, pat, repl);
    }
}

fn apply_wordpiece_piece(
    mut piece: TrackedPiece,
    idx: usize,
    prefix: &str,
    cleanup: bool,
) -> TrackedPiece {
    if idx != 0 {
        if piece.text.starts_with(prefix) {
            let cut = prefix.len();
            piece.text.drain(..cut);
            piece.owners.drain(..cut);
        } else {
            let own = piece.owners.first().copied().unwrap_or(piece.source);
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
            prev.source = (
                prev.source.0.min(piece.source.0),
                prev.source.1.max(piece.source.1),
            );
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
