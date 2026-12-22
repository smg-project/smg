use std::collections::HashMap;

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
    static ZERO_WIDTH_RENDERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static ZERO_WIDTH_RERUNS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_zero_width_probe() {
    ZERO_WIDTH_PROBES.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
fn count_zero_width_render() {
    ZERO_WIDTH_RENDERS.with(|c| c.set(c.get() + 1));
}

#[cfg(test)]
fn count_zero_width_rerun() {
    ZERO_WIDTH_RERUNS.with(|c| c.set(c.get() + 1));
}

/// Insertions checked against a left-side render, and the left-side renders decoded.
#[cfg(test)]
pub(crate) fn zero_width_probe_stats() -> (u64, u64) {
    (
        ZERO_WIDTH_PROBES.with(std::cell::Cell::get),
        ZERO_WIDTH_RENDERS.with(std::cell::Cell::get),
    )
}

#[cfg(test)]
pub(crate) fn zero_width_reruns() -> u64 {
    ZERO_WIDTH_RERUNS.with(std::cell::Cell::get)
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

const ZW_TAG: u32 = 1 << 31;

type Owner = (u32, u32);

fn zw_tag(ordinal: usize) -> Option<Owner> {
    let id = u32::try_from(ordinal).ok().filter(|&id| id < ZW_TAG)?;
    Some((ZW_TAG | id, ZW_TAG | id))
}

fn zw_tag_ordinal(owner: Owner) -> Option<usize> {
    (owner.0 >= ZW_TAG && owner.0 == owner.1).then_some((owner.0 ^ ZW_TAG) as usize)
}

/// How a run assigns an interior zero-width insertion between two different owners: a tag
/// resolved after the run, or its left owner for the listed (ascending) ordinals.
enum ZeroWidthMode<'a> {
    Tag,
    Decide(&'a [usize]),
}

/// Every interior zero-width insertion of a run in decode order, as its `(left, right)` owners.
struct ZeroWidthCtx<'a> {
    mode: ZeroWidthMode<'a>,
    events: Vec<(Owner, Owner)>,
}

struct TrackedRun {
    text: String,
    owners: Vec<Owner>,
    events: Vec<(Owner, Owner)>,
}

fn run_tracked(
    decoder: &DecoderWrapper,
    pieces: Vec<TrackedPiece>,
    finish: bool,
    mode: ZeroWidthMode<'_>,
) -> Option<TrackedRun> {
    let mut ctx = ZeroWidthCtx {
        mode,
        events: Vec::new(),
    };
    let final_pieces = apply_stage(decoder, pieces, finish, &mut ctx)?;
    let total: usize = final_pieces.iter().map(|p| p.text.len()).sum();
    let mut text = String::with_capacity(total);
    let mut owners = Vec::with_capacity(total);
    for piece in final_pieces {
        text.push_str(&piece.text);
        owners.extend_from_slice(&piece.owners);
    }
    Some(TrackedRun {
        text,
        owners,
        events: ctx.events,
    })
}

fn may_insert_zero_width(decoder: &DecoderWrapper) -> bool {
    match decoder {
        DecoderWrapper::Sequence(seq) => seq.get_decoders().iter().any(may_insert_zero_width),
        DecoderWrapper::Replace(rule) => {
            !rule.content.is_empty()
                && serde_json::to_value(rule).is_ok_and(|v| {
                    v["pattern"]["Regex"].is_string() || v["pattern"]["String"] == ""
                })
        }
        _ => false,
    }
}

/// Common prefix length of `text` and the real decoder's render of the pieces wholly before
/// dense token `boundary`.
fn left_render_prefix(
    decoder: &DecoderWrapper,
    initial: &[TrackedPiece],
    boundary: u32,
    text: &str,
) -> usize {
    let left: Vec<String> = initial
        .iter()
        .take_while(|p| p.source.1 <= boundary)
        .map(|p| p.text.clone())
        .collect();
    if left.is_empty() {
        return 0;
    }
    #[cfg(test)]
    count_zero_width_render();
    decoder.decode(left).map_or(0, |render| {
        render
            .bytes()
            .zip(text.bytes())
            .take_while(|(a, b)| a == b)
            .count()
    })
}

struct InsertionJudge<'a> {
    decoder: &'a DecoderWrapper,
    initial: &'a [TrackedPiece],
    cuts: Option<&'a [u32]>,
    rendered: HashMap<u32, usize>,
}

impl InsertionJudge<'_> {
    fn relevant(&self, left: Owner, right: Owner) -> bool {
        left != right
            && self
                .cuts
                .is_none_or(|c| owners_separated_by_cuts(left, right, c))
    }

    /// Whether the pieces before dense token `boundary` alone render `text` through `last`, the
    /// insertion's last surviving byte.
    fn covers(&mut self, boundary: u32, last: Option<usize>, text: &str) -> bool {
        let Some(last) = last else {
            return false;
        };
        #[cfg(test)]
        count_zero_width_probe();
        let (decoder, initial) = (self.decoder, self.initial);
        *self
            .rendered
            .entry(boundary)
            .or_insert_with(|| left_render_prefix(decoder, initial, boundary, text))
            > last
    }
}

/// Resolves a tagged run's insertions in order, or `None` when a stage merged a tagged byte
/// with other bytes, so that its owner depends on an undecided insertion.
fn resolve_tags(run: &TrackedRun, judge: &mut InsertionJudge<'_>) -> Option<Vec<Owner>> {
    let merged = |o: &Owner| o.1 >= ZW_TAG && zw_tag_ordinal(*o).is_none();
    let events = run.events.iter().flat_map(|(left, right)| [left, right]);
    if run.owners.iter().chain(events).any(merged) {
        return None;
    }
    let mut last = vec![None; run.events.len()];
    for (pos, &owner) in run.owners.iter().enumerate() {
        if let Some(ordinal) = zw_tag_ordinal(owner) {
            *last.get_mut(ordinal)? = Some(pos);
        }
    }
    let resolve = |owner: Owner, resolved: &[Owner]| match zw_tag_ordinal(owner) {
        Some(ordinal) => resolved.get(ordinal).copied(),
        None => Some(owner),
    };
    let mut exact = vec![None; run.events.len()];
    let mut resolved: Vec<Owner> = Vec::with_capacity(run.events.len());
    for (ordinal, &(left, right)) in run.events.iter().enumerate() {
        let (l, r) = (resolve(left, &resolved)?, resolve(right, &resolved)?);
        // Unchecked neighbors hold stand-in owners from the same buckets, but the render
        // boundary needs their exact owners; a checked insertion's decision is exact, so it is
        // recorded for the insertions that border it.
        let mut take_left = false;
        if judge.relevant(l, r) {
            let exact_left = exact_owner(left, run, &last, judge, &mut exact)?;
            let exact_right = exact_owner(right, run, &last, judge, &mut exact)?;
            take_left = exact_left != exact_right
                && judge.covers(
                    render_boundary(exact_left, exact_right),
                    last[ordinal],
                    &run.text,
                );
            *exact.get_mut(ordinal)? = Some(if take_left { exact_left } else { exact_right });
        }
        resolved.push(if take_left { l } else { r });
    }
    run.owners
        .iter()
        .map(|&owner| resolve(owner, &resolved))
        .collect()
}

/// The dense token boundary an insertion between `left` and `right` is rendered up to: the end
/// of the left owner, so tokens a decoder deletes between the two stay out of the render, or the
/// start of a right owner that overlaps it.
fn render_boundary(left: Owner, right: Owner) -> u32 {
    left.1.min(right.0)
}

/// The owner `owner` stands for with every insertion it depends on checked, cut or not.
fn exact_owner(
    owner: Owner,
    run: &TrackedRun,
    last: &[Option<usize>],
    judge: &mut InsertionJudge<'_>,
    exact: &mut [Option<Owner>],
) -> Option<Owner> {
    let Some(ordinal) = zw_tag_ordinal(owner) else {
        return Some(owner);
    };
    if let Some(done) = *exact.get(ordinal)? {
        return Some(done);
    }
    let &(left, right) = run.events.get(ordinal)?;
    let left = exact_owner(left, run, last, judge, exact)?;
    let right = exact_owner(right, run, last, judge, exact)?;
    let owner = if left != right
        && judge.covers(render_boundary(left, right), *last.get(ordinal)?, &run.text)
    {
        left
    } else {
        right
    };
    *exact.get_mut(ordinal)? = Some(owner);
    Some(owner)
}

/// Decides every insertion in order by rerunning the chain with it on its left owner, which
/// stays exact when a stage merges an inserted byte with others.
fn decide_by_reruns(
    decoder: &DecoderWrapper,
    initial: &[TrackedPiece],
    finish: bool,
    judge: &mut InsertionJudge<'_>,
) -> Option<(String, Vec<Owner>)> {
    let mut lefts = Vec::new();
    let mut run = run_tracked(
        decoder,
        initial.to_vec(),
        finish,
        ZeroWidthMode::Decide(&lefts),
    )?;
    let mut ordinal = 0;
    while ordinal < run.events.len() {
        let (left, right) = run.events[ordinal];
        if left != right {
            #[cfg(test)]
            count_zero_width_rerun();
            lefts.push(ordinal);
            let trial = run_tracked(
                decoder,
                initial.to_vec(),
                finish,
                ZeroWidthMode::Decide(&lefts),
            )?;
            let last = run
                .owners
                .iter()
                .zip(&trial.owners)
                .rposition(|(a, b)| a != b);
            if judge.covers(render_boundary(left, right), last, &run.text) {
                run = trial;
            } else {
                lefts.pop();
            }
        }
        ordinal += 1;
    }
    Some((run.text, run.owners))
}

/// Runs `pieces` through `decoder` (or space-joins them when `None`), returning the final text
/// and per-byte `(start_tok, end_tok)` ownership ranges. A zero-width regex insertion between
/// two owners goes left only when the real decoder renders it from the pieces through the left
/// owner alone (see `render_boundary`); only insertions that `cuts` tells apart are checked.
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
    if !may_insert_zero_width(decoder) {
        let run = run_tracked(decoder, pieces, finish, ZeroWidthMode::Decide(&[]))?;
        return Some((run.text, run.owners));
    }
    let initial = pieces.clone();
    let mut judge = InsertionJudge {
        decoder,
        initial: &initial,
        cuts,
        rendered: HashMap::new(),
    };
    let tagged = run_tracked(decoder, pieces, finish, ZeroWidthMode::Tag)?;
    if let Some(owners) = resolve_tags(&tagged, &mut judge) {
        return Some((tagged.text, owners));
    }
    decide_by_reruns(decoder, &initial, finish, &mut judge)
}

fn apply_stage(
    decoder: &DecoderWrapper,
    pieces: Vec<TrackedPiece>,
    finish: bool,
    ctx: &mut ZeroWidthCtx<'_>,
) -> Option<Vec<TrackedPiece>> {
    match decoder {
        DecoderWrapper::Sequence(seq) => {
            let mut cur = pieces;
            for sub in seq.get_decoders() {
                cur = apply_stage(sub, cur, finish, ctx)?;
            }
            Some(cur)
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
        DecoderWrapper::Replace(rule) => apply_replace(pieces, rule, ctx),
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

// Owners on the same side of every cut, by `c <= start` and by `c < end`, answer each
// `partition_point` in `sequence::resolve_window_marks` alike, so either may own an insertion.
fn owners_separated_by_cuts(left: (u32, u32), right: (u32, u32), cuts: &[u32]) -> bool {
    let start_bucket = |s: u32| cuts.partition_point(|&c| c <= s);
    let end_bucket = |e: u32| cuts.partition_point(|&c| c < e);
    start_bucket(left.0) != start_bucket(right.0) || end_bucket(left.1) != end_bucket(right.1)
}

fn apply_replace(
    mut pieces: Vec<TrackedPiece>,
    rule: &tokenizers::normalizers::Replace,
    ctx: &mut ZeroWidthCtx<'_>,
) -> Option<Vec<TrackedPiece>> {
    let serialized = serde_json::to_value(rule).ok()?;
    let pattern = &serialized["pattern"];
    let expr = match pattern["String"].as_str() {
        Some(literal) if !literal.is_empty() => {
            for piece in &mut pieces {
                replace_literal(piece, literal, &rule.content);
            }
            return Some(pieces);
        }
        Some(_) => "",
        None => pattern["Regex"].as_str()?,
    };
    let regex = SysRegex::new(expr).ok()?;
    for piece in &mut pieces {
        replace_regex(piece, &regex, &rule.content, ctx)?;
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
    regex: &SysRegex,
    content: &str,
    ctx: &mut ZeroWidthCtx<'_>,
) -> Option<()> {
    let matches = regex.find_matches(&piece.text).ok()?;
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
            } else {
                let (left, right) = (piece.owners[start - 1], piece.owners[start]);
                let ordinal = ctx.events.len();
                ctx.events.push((left, right));
                if left == right {
                    right
                } else {
                    match ctx.mode {
                        ZeroWidthMode::Tag => zw_tag(ordinal)?,
                        ZeroWidthMode::Decide(lefts) if lefts.binary_search(&ordinal).is_ok() => {
                            left
                        }
                        ZeroWidthMode::Decide(_) => right,
                    }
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
