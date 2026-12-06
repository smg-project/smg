//! What a checkpoint whose configuration sets `sanitize_control_tokens`
//! reads in a prompt: its special tokens as one matcher, and the marks that
//! tell a special token the request spells from one the template writes (see
//! `HuggingFaceTokenizer::apply_sanitized`).

use std::{
    collections::{hash_map::RandomState, HashMap},
    hash::{BuildHasher, Hasher},
    ops::Range,
    sync::OnceLock,
};

use serde_json::Value;

use crate::native::AddedTokens;

/// The letters a mark is written in.
const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
/// The length of the drawn part of a mark.
const DRAWN: usize = 16;
/// The length of the number of its spelling that follows the drawn part.
const NUMBER: usize = 4;
/// How many numbers there are: the count of spellings wraps past them.
const NUMBERS: usize = 36usize.pow(NUMBER as u32);

/// What a checkpoint whose configuration sets `sanitize_control_tokens`
/// reads in a prompt (see `EncoderCore::sanitized`).
pub(super) struct Sanitized {
    /// The special added tokens as one leftmost-longest matcher over the
    /// raw text.
    pub(super) specials: AddedTokens,
    /// Where the flat encode matches in the raw text an added token that is
    /// not special as well (one not `normalized`), all it matches there, the
    /// special tokens included, as one leftmost-longest matcher; `None`
    /// where it matches the special tokens alone there.
    pub(super) raw_text: Option<AddedTokens>,
    /// The vocabulary holds an added token it does not flag special: the
    /// plain text of a prompt rendered by segments still reads it.
    pub(super) keeps_other_added_tokens: bool,
}

impl Sanitized {
    /// Whether the flat encode of `text` reads a special token at each of
    /// `controls` (the renderer's control tokens, in order) and nowhere
    /// else, which makes it the segment encode. Beside another added token
    /// of the raw text it does where each control is a match of
    /// [`Self::raw_text`] as well: no such token crosses a control then, and
    /// inside the plain text between two controls the flat encode matches
    /// what the segment encode matches there.
    pub(super) fn flat_encode_is_segment_encode(
        &self,
        text: &str,
        controls: &[Range<usize>],
    ) -> bool {
        if !self.specials.ranges(text).eq(controls.iter().cloned()) {
            return false;
        }
        let Some(raw_text) = &self.raw_text else {
            return true;
        };
        let mut controls = controls.iter().peekable();
        for range in raw_text.ranges(text) {
            let Some(&control) = controls.peek() else {
                break;
            };
            if range == *control {
                controls.next();
            } else if range.end > control.start {
                return false;
            }
        }
        controls.peek().is_none()
    }

    /// Whether a string of `value` (a key of a map included) spells a
    /// special token, or neighbouring pieces of an array spell one together
    /// (see [`Self::glued`]): one scan of each string, no copy but of pieces
    /// that neighbour.
    pub(super) fn spells(&self, value: &Value) -> bool {
        match value {
            Value::String(text) => self.spells_in(text),
            Value::Array(items) => {
                items.iter().any(|item| self.spells(item)) || !self.glued(items).is_empty()
            }
            Value::Object(map) => map
                .iter()
                .any(|(key, item)| self.spells_in(key) || self.spells(item)),
            _ => false,
        }
    }

    fn spells_in(&self, text: &str) -> bool {
        self.specials.ranges(text).next().is_some()
    }

    /// `value` with each special token a string (a key of a map included)
    /// spells, overlapping ones included (`AddedTokens::overlapping`: a
    /// template that cuts the string can leave any of them), between the two
    /// marks of this process, each followed by the number of that spelling
    /// (`next`, counted up for every spelling), and each one neighbouring
    /// pieces spell together (see [`Self::glued`])
    /// from the open mark in its first piece to the close mark in its last,
    /// with a number of its own; the id of each such token goes to
    /// `spelled`, at the index of its number.
    pub(super) fn marked(&self, value: &Value, next: &mut usize, spelled: &mut Vec<u32>) -> Value {
        match value {
            Value::String(text) => Value::String(self.marked_text(text, next, spelled)),
            Value::Array(items) => {
                let mut seams = Vec::new();
                for glued in self.glued(items) {
                    let number = number(*next);
                    *next += 1;
                    spelled.push(glued.id);
                    seams.push((glued.open.0, glued.open.1, true, number.clone()));
                    seams.push((glued.close.0, glued.close.1, false, number));
                }
                // In item order, the seams of one item in the order they came.
                seams.sort_by_key(|seam| seam.0);
                Value::Array(
                    items
                        .iter()
                        .enumerate()
                        .map(|(index, item)| {
                            let seams: Vec<(usize, bool, &str)> =
                                seams_of(&seams, index, |seam| seam.0)
                                    .iter()
                                    .map(|seam| (seam.1, seam.2, seam.3.as_str()))
                                    .collect();
                            if seams.is_empty() {
                                self.marked(item, next, spelled)
                            } else {
                                self.marked_piece(item, &seams, next, spelled)
                            }
                        })
                        .collect(),
                )
            }
            Value::Object(map) => Value::Object(
                map.iter()
                    .map(|(key, item)| {
                        (
                            self.marked_text(key, next, spelled),
                            self.marked(item, next, spelled),
                        )
                    })
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    fn marked_text(&self, text: &str, next: &mut usize, spelled: &mut Vec<u32>) -> String {
        let tokens = self.specials.overlapping(text);
        if tokens.is_empty() {
            return text.to_owned();
        }
        let mut marks = Vec::with_capacity(2 * tokens.len());
        for (range, id) in tokens {
            spelled.push(id);
            marks.push((range.start, true, *next));
            marks.push((range.end, false, *next));
            *next += 1;
        }
        // In offset order, a close mark before an open one at one offset.
        marks.sort_by_key(|&(at, open, _)| (at, open));
        let marks_of = Marks::of_process();
        let mut out = String::with_capacity(text.len() + marks.len() * (DRAWN + NUMBER));
        let mut at = 0;
        for (offset, open, number) in marks {
            out.push_str(&text[at..offset]);
            out.push_str(if open {
                &marks_of.open
            } else {
                &marks_of.close
            });
            push_number(&mut out, number);
            at = offset;
        }
        out.push_str(&text[at..]);
        out
    }

    /// `item`, a piece of an array (see [`piece`]), [`Self::marked`] with
    /// the marks of `seams` (offset, whether it opens, number) in its text.
    fn marked_piece(
        &self,
        item: &Value,
        seams: &[(usize, bool, &str)],
        next: &mut usize,
        spelled: &mut Vec<u32>,
    ) -> Value {
        match item {
            Value::String(text) => Value::String(self.marked_seams(text, seams, next, spelled)),
            Value::Object(part) => Value::Object(
                part.iter()
                    .map(|(key, value)| {
                        let value = match value {
                            Value::String(text) if key == "text" => {
                                Value::String(self.marked_seams(text, seams, next, spelled))
                            }
                            other => self.marked(other, next, spelled),
                        };
                        (self.marked_text(key, next, spelled), value)
                    })
                    .collect(),
            ),
            other => self.marked(other, next, spelled),
        }
    }

    /// [`Self::marked_text`] with the marks of `seams` as well, a close mark
    /// before an open one at one offset.
    fn marked_seams(
        &self,
        text: &str,
        seams: &[(usize, bool, &str)],
        next: &mut usize,
        spelled: &mut Vec<u32>,
    ) -> String {
        let own = self.marked_text(text, next, spelled);
        let Some((text, found)) = Marks::of_process().unmark(&own) else {
            return own;
        };
        let mut marks: Vec<(usize, bool, &str)> = found
            .iter()
            .map(|mark| (mark.at, mark.open, mark.number))
            .chain(seams.iter().copied())
            .collect();
        marks.sort_by_key(|&(at, open, _)| (at, open));
        let marks_of = Marks::of_process();
        let mut out = String::with_capacity(text.len() + marks.len() * (DRAWN + NUMBER));
        let mut at = 0;
        for (offset, open, number) in marks {
            out.push_str(&text[at..offset]);
            out.push_str(if open {
                &marks_of.open
            } else {
                &marks_of.close
            });
            out.push_str(number);
            at = offset;
        }
        out.push_str(&text[at..]);
        out
    }

    /// Each special token that neighbouring pieces of `items` (see
    /// [`piece`]) spell together and no piece spells alone, which a template
    /// that writes them side by side writes whole.
    fn glued(&self, items: &[Value]) -> Vec<Glued> {
        let mut glued = Vec::new();
        let mut at = 0;
        while at < items.len() {
            let run = items[at..]
                .iter()
                .take_while(|item| piece(item).is_some())
                .count();
            if run >= 2 {
                self.glued_in(&items[at..at + run], at, &mut glued);
            }
            at += run.max(1);
        }
        glued
    }

    fn glued_in(&self, run: &[Value], first: usize, glued: &mut Vec<Glued>) {
        let mut joined = String::new();
        let mut starts = Vec::with_capacity(run.len());
        for text in run.iter().filter_map(piece) {
            starts.push(joined.len());
            joined.push_str(text);
        }
        for (range, id) in self.specials.overlapping(&joined) {
            let open = starts.partition_point(|&start| start <= range.start) - 1;
            let close = starts.partition_point(|&start| start < range.end) - 1;
            if open != close {
                glued.push(Glued {
                    open: (first + open, range.start - starts[open]),
                    close: (first + close, range.end - starts[close]),
                    id,
                });
            }
        }
    }

    /// `value` with every special token its strings spell taken out, one that
    /// neighbouring pieces spell together (see [`Self::glued`]) as well: the
    /// request [`Self::marked`] marks, each of its spellings taken out once.
    pub(super) fn unspelled(&self, value: &Value) -> Value {
        match value {
            Value::String(text) => Value::String(self.unspelled_text(text, &[])),
            Value::Array(items) => {
                // The part of each piece that a token spelled across
                // neighbouring pieces covers.
                let mut cuts = vec![Vec::new(); items.len()];
                for glued in self.glued(items) {
                    let (open, close) = (glued.open, glued.close);
                    for (index, cut) in cuts.iter_mut().enumerate().take(close.0 + 1).skip(open.0) {
                        let start = if index == open.0 { open.1 } else { 0 };
                        let end = if index == close.0 {
                            close.1
                        } else {
                            piece(&items[index]).map_or(0, str::len)
                        };
                        cut.push(start..end);
                    }
                }
                Value::Array(
                    items
                        .iter()
                        .zip(&cuts)
                        .map(|(item, cuts)| self.unspelled_piece(item, cuts))
                        .collect(),
                )
            }
            Value::Object(map) => Value::Object(
                map.iter()
                    .map(|(key, item)| (self.unspelled_text(key, &[]), self.unspelled(item)))
                    .collect(),
            ),
            other => other.clone(),
        }
    }

    /// [`Self::unspelled`] of an item of an array, with `cuts` taken out of
    /// its piece as well.
    fn unspelled_piece(&self, item: &Value, cuts: &[Range<usize>]) -> Value {
        match item {
            Value::String(text) => Value::String(self.unspelled_text(text, cuts)),
            Value::Object(part) if !cuts.is_empty() => Value::Object(
                part.iter()
                    .map(|(key, value)| {
                        let value = match value {
                            Value::String(text) if key == "text" => {
                                Value::String(self.unspelled_text(text, cuts))
                            }
                            other => self.unspelled(other),
                        };
                        (self.unspelled_text(key, &[]), value)
                    })
                    .collect(),
            ),
            other => self.unspelled(other),
        }
    }

    /// `text` with every special token it spells and every range of `cuts`
    /// taken out.
    fn unspelled_text(&self, text: &str, cuts: &[Range<usize>]) -> String {
        let mut cuts: Vec<Range<usize>> = self
            .specials
            .overlapping(text)
            .into_iter()
            .map(|(range, _)| range)
            .chain(cuts.iter().cloned())
            .collect();
        if cuts.is_empty() {
            return text.to_owned();
        }
        cuts.sort_unstable_by_key(|cut| cut.start);
        let mut out = String::with_capacity(text.len());
        let mut at = 0;
        for cut in cuts {
            if cut.start > at {
                out.push_str(&text[at..cut.start]);
            }
            at = at.max(cut.end);
        }
        out.push_str(&text[at..]);
        out
    }

    /// Whether `prompt` holds no special token beyond the ones `other` holds,
    /// each counted as often as it stands. Every kind counts: a template can
    /// rewrite a spelling into a token of a kind no spelling names.
    pub(super) fn specials_within(&self, prompt: &str, other: &str) -> bool {
        let ids = |text: &str| {
            let mut ids: Vec<u32> = self.specials.tokens(text).map(|(_, id)| id).collect();
            ids.sort_unstable();
            ids
        };
        let other = ids(other);
        let mut rest = other.iter().peekable();
        ids(prompt).into_iter().all(|id| {
            while rest.next_if(|&&left| left < id).is_some() {}
            rest.next_if(|&&left| left == id).is_some()
        })
    }

    /// The control tokens of `text`, the plain render of a request with its
    /// prefill from `prefill_at` on: every special token the matcher finds
    /// there but a spelling of the request, which is one inside the prefill
    /// or one that stands in `marked` (the render of the request with its
    /// strings [`Self::marked`], `spelled` the id of each spelling by its
    /// number) as [`MarkWalk::spells`] reads it. `None` where no spelling of
    /// the request is left: the flat encode reads every special token as the
    /// template's then. [`Parted`] where `marked` without its marks is not
    /// that render (a mark cut through or altered) but for whitespace a trim
    /// left beside a mark ([`Self::aligned`]), or where it keeps no mark
    /// while the request spells one and `reached` answers that the prompt
    /// holds a special token the render without the spellings lacks (a
    /// spelling, or a token the template writes for one): every special
    /// token of the prompt reads as text then. `reached` is asked on that
    /// path alone. A render that keeps only some marks of the request is
    /// read by the marks it keeps: there the switch is best effort (see
    /// `Marks`).
    pub(super) fn controls(
        &self,
        text: &str,
        marked: Option<&str>,
        spelled: &[u32],
        prefill_at: usize,
        reached: impl FnOnce() -> bool,
    ) -> Result<Option<Vec<Range<usize>>>, Parted> {
        let found = match marked {
            Some(marked) => {
                let (unmarked, found) = Marks::of_process().unmark(marked).ok_or(Parted)?;
                // A render that keeps no mark of a request that spells a
                // special token tells none of its spellings from the
                // template's own tokens: where the prompt holds a special
                // token the render without the spellings lacks (a spelling,
                // or a token the template writes for one), the prompt reads
                // without controls; where it holds none, the template's
                // tokens read as without a mark.
                if found.is_empty() && !spelled.is_empty() && reached() {
                    return Err(Parted);
                }
                if unmarked == text[..prefill_at] {
                    found
                } else {
                    self.aligned(&unmarked, &text[..prefill_at], found)
                        .ok_or(Parted)?
                }
            }
            None => Vec::new(),
        };
        let mut walk = MarkWalk::new(&found, spelled);
        let mut spelled_any = false;
        let controls = self
            .specials
            .tokens(text)
            .filter_map(|(range, id)| {
                let request = range.start >= prefill_at || walk.spells(&range, id);
                spelled_any |= request;
                (!request).then_some(range)
            })
            .collect();
        Ok(spelled_any.then_some(controls))
    }

    /// `found`, the marks of `unmarked`, moved onto `text` where the two
    /// differ only by whitespace runs of `unmarked` that touch a mark: a
    /// template that trims a string it cut at a spelling meets the mark
    /// first and keeps the whitespace behind it. A run that differs is
    /// aligned as a whole: its bytes ahead of its last close mark and behind
    /// its first open mark are kept (no trim leaves whitespace between a mark
    /// and the spelling it marks), and only bytes between them are dropped.
    /// Each mark moves back by the whitespace dropped ahead of it, so it
    /// keeps its place among the other bytes. `None` where the two differ
    /// otherwise, where what a run drops does not fit between those marks,
    /// or where a special token the matcher finds in either holds whitespace.
    fn aligned<'a>(
        &self,
        unmarked: &str,
        text: &str,
        found: Vec<Found<'a>>,
    ) -> Option<Vec<Found<'a>>> {
        let holds_space = |s: &str| {
            self.specials
                .tokens(s)
                .any(|(range, _)| s.as_bytes()[range].iter().any(u8::is_ascii_whitespace))
        };
        if holds_space(unmarked) || holds_space(text) {
            return None;
        }
        let (u, t) = (unmarked.as_bytes(), text.as_bytes());
        // Where a run of `unmarked` was dropped, and how long it is. The
        // drops and the marks both stand in byte order: `first` is the first
        // mark not ahead of the last run.
        let mut drops: Vec<(usize, usize)> = Vec::new();
        let mut first = 0;
        let (mut i, mut j) = (0, 0);
        while i < u.len() {
            if j < t.len() && u[i] == t[j] {
                i += 1;
                j += 1;
                continue;
            }
            if !u[i].is_ascii_whitespace() {
                return None;
            }
            let mut start = i;
            while start > 0 && u[start - 1].is_ascii_whitespace() {
                start -= 1;
            }
            let mut end = i;
            while end < u.len() && u[end].is_ascii_whitespace() {
                end += 1;
            }
            // A mark ahead of this run is ahead of every later run too.
            loop {
                #[cfg(test)]
                count_aligned_step();
                match found.get(first) {
                    Some(mark) if mark.at < start => first += 1,
                    Some(mark) if mark.at <= end => break,
                    _ => return None,
                }
            }
            // Drops stand between the last close mark of the run (its start
            // where it holds none) and its first open mark (its end where it
            // holds none).
            let (mut from, mut to) = (start, end);
            for mark in found[first..].iter().take_while(|mark| mark.at <= end) {
                #[cfg(test)]
                count_aligned_step();
                if mark.open {
                    to = to.min(mark.at);
                } else {
                    from = mark.at;
                }
            }
            // `u[start..i]` matched `text` one to one, so the run of `text`
            // starts where that match started.
            let t_start = j - (i - start);
            let mut t_end = t_start;
            while t_end < t.len() && t[t_end].is_ascii_whitespace() {
                t_end += 1;
            }
            let cut = (end - start).saturating_sub(t_end - t_start);
            if cut == 0 || to < from + cut {
                return None;
            }
            let (head, tail) = (from - start, end - to);
            if u[start..from] != t[t_start..t_start + head] || u[to..end] != t[t_end - tail..t_end]
            {
                return None;
            }
            let (mut a, mut b, stop) = (from, t_start + head, t_end - tail);
            while a < to {
                if b < stop && u[a] == t[b] {
                    a += 1;
                    b += 1;
                    continue;
                }
                let mut k = a;
                while k < to && !(b < stop && u[k] == t[b]) {
                    k += 1;
                }
                drops.push((a, k - a));
                a = k;
            }
            if b != stop {
                return None;
            }
            (i, j) = (end, t_end);
        }
        if j != t.len() {
            return None;
        }
        // Each mark moves back by the drops that end at or before it, and by
        // its share of the one it stands inside.
        let mut drops = drops.into_iter().peekable();
        let mut dropped = 0;
        Some(
            found
                .into_iter()
                .map(|mark| {
                    let mut inside = 0;
                    while let Some(&(at, len)) = drops.peek() {
                        #[cfg(test)]
                        count_aligned_step();
                        if at + len > mark.at {
                            inside = mark.at.saturating_sub(at);
                            break;
                        }
                        dropped += len;
                        drops.next();
                    }
                    Found {
                        at: mark.at - dropped - inside,
                        ..mark
                    }
                })
                .collect(),
        )
    }
}

/// The two renders of a request part beyond the marks of its strings: no
/// mark tells a special token the request spells from one the template
/// writes.
pub(super) struct Parted;

/// A special token neighbouring pieces of an array spell together (see
/// `Sanitized::glued`): the item and byte offset where it starts, the item
/// and byte offset where it ends, and its id.
struct Glued {
    open: (usize, usize),
    close: (usize, usize),
    id: u32,
}

/// The seams of the item at `index`, `item` reading the item of a seam:
/// `seams` stand in item order, so two searches find them, not a scan of
/// every seam for every item.
pub(super) fn seams_of<S>(seams: &[S], index: usize, item: impl Fn(&S) -> usize) -> &[S] {
    let start = seams.partition_point(|seam| item(seam) < index);
    let end = seams.partition_point(|seam| item(seam) <= index);
    &seams[start..end]
}

/// Where the next mark of one kind stands in a marked render, `gone` bytes of
/// it behind: `cached`, the last answer, while it is still ahead; where it is
/// passed, `find` (the offset in the rest of the render); and none where none
/// was found before, as the rest only loses its front.
pub(super) fn next_mark(
    cached: Option<usize>,
    gone: usize,
    find: impl FnOnce() -> Option<usize>,
) -> Option<usize> {
    match cached {
        Some(cached) if cached >= gone => Some(cached),
        Some(_) => find().map(|found| found + gone),
        None => None,
    }
}

/// The text an item of an array gives a template that writes the pieces of
/// a message side by side: a string, or the `text` of a part of type `text`.
fn piece(item: &Value) -> Option<&str> {
    match item {
        Value::String(text) => Some(text),
        Value::Object(part) if part.get("type").and_then(Value::as_str) == Some("text") => {
            part.get("text").and_then(Value::as_str)
        }
        _ => None,
    }
}

/// One mark in a marked render: where it stood in the render with the
/// marks out, whether it opens, and the number of its spelling.
pub(super) struct Found<'a> {
    pub(super) at: usize,
    pub(super) open: bool,
    pub(super) number: &'a str,
}

/// The walk of `Sanitized::controls` over the marks of a marked render (in
/// order), token by token in order: it passes each mark once and compares
/// the marks at the two ends of a token with each other.
pub(super) struct MarkWalk<'a> {
    found: &'a [Found<'a>],
    /// The id of each spelling by its number.
    spelled: &'a [u32],
    next: usize,
    /// Whether each mark pairs with one of its number: a close mark with the
    /// nearest open mark of its number ahead of it that no other close took.
    paired: Vec<bool>,
    /// How many pairs open in the marks passed and close behind them.
    spans: usize,
}

impl<'a> MarkWalk<'a> {
    pub(super) fn new(found: &'a [Found<'a>], spelled: &'a [u32]) -> Self {
        let mut paired = vec![false; found.len()];
        let mut opens: HashMap<&str, Vec<usize>> = HashMap::new();
        for (at, mark) in found.iter().enumerate() {
            if mark.open {
                opens.entry(mark.number).or_default().push(at);
            } else if let Some(open) = opens.get_mut(mark.number).and_then(Vec::pop) {
                paired[open] = true;
                paired[at] = true;
            }
        }
        Self {
            found,
            spelled,
            next: 0,
            paired,
            spans: 0,
        }
    }

    /// Whether the special token `id` at `range`, the next in order, is a
    /// spelling of the request: it stands between the two marks of one
    /// spelling (an open mark at or ahead of its start pairs with a close
    /// mark behind its start), whatever else of that string the template cut
    /// or wrote between them (a token the template writes there reads as
    /// text as well); or a mark stands inside it (the matcher of the render
    /// cut a spelling otherwise than the scan that marked it, where special
    /// tokens overlap at their edges); or an open mark that pairs with no
    /// close mark stands right at its start and its number spelled `id` (the
    /// template cut that copy of the string behind it, or wrote a token of
    /// that kind right behind the cut). A close mark whose open is
    /// lost reads nothing: a template that writes a token of its own right
    /// ahead of the rest of a string it cut there leaves that render as well.
    pub(super) fn spells(&mut self, range: &Range<usize>, id: u32) -> bool {
        let found = self.found;
        while found
            .get(self.next)
            .is_some_and(|mark| mark.at < range.start)
        {
            self.pass();
        }
        let first = self.next;
        while found
            .get(self.next)
            .is_some_and(|mark| mark.at == range.start)
        {
            self.pass();
        }
        let spanned = self.spans > 0;
        let inner = self.next;
        while found.get(self.next).is_some_and(|mark| mark.at < range.end) {
            self.pass();
        }
        spanned
            || self.next > inner
            || (first..inner).any(|at| {
                let open = &found[at];
                open.open && !self.paired[at] && self.spelled_as(open.number, id)
            })
    }

    /// Passes the next mark, counting the pairs open behind it.
    fn pass(&mut self) {
        if self.paired[self.next] {
            if self.found[self.next].open {
                self.spans += 1;
            } else {
                self.spans -= 1;
            }
        }
        self.next += 1;
    }

    /// Whether a spelling of `number` spelled `id` (more than one where the
    /// count wrapped past the numbers).
    fn spelled_as(&self, number: &str, id: u32) -> bool {
        self.spelled
            .iter()
            .skip(index(number))
            .step_by(NUMBERS)
            .any(|&spelled| spelled == id)
    }
}

/// The two marks of this process: letters and digits drawn once, so that
/// no request can write them. A template filter can still alter them, as a
/// change of case does, or take them off, as a trim of letters and digits
/// does: the renders part then, or the marked render keeps no mark, or it
/// keeps only some. Against the last the switch is best effort: a spelling
/// whose marks the filter took can read as a token of the template.
struct Marks {
    open: String,
    close: String,
}

impl Marks {
    fn of_process() -> &'static Self {
        static MARKS: OnceLock<Marks> = OnceLock::new();
        MARKS.get_or_init(|| {
            let open = draw();
            let close = std::iter::repeat_with(draw)
                .find(|close| *close != open)
                .unwrap_or_default();
            Self { open, close }
        })
    }

    /// `marked` with every mark out, and the marks in order; `None` where a
    /// mark is not followed by the number of a string.
    fn unmark<'a>(&self, marked: &'a str) -> Option<(String, Vec<Found<'a>>)> {
        let mut unmarked = String::with_capacity(marked.len());
        let mut found = Vec::new();
        let mut rest = marked;
        let mut next_open = rest.find(self.open.as_str());
        let mut next_close = rest.find(self.close.as_str());
        let mut gone = 0;
        loop {
            let (at, open) = match (next_open, next_close) {
                (Some(o), Some(c)) if o <= c => (o, true),
                (_, Some(c)) => (c, false),
                (Some(o), None) => (o, true),
                (None, None) => break,
            };
            let at = at - gone;
            unmarked.push_str(&rest[..at]);
            let number = rest.get(at + DRAWN..at + DRAWN + NUMBER)?;
            if !number.bytes().all(|byte| DIGITS.contains(&byte)) {
                return None;
            }
            found.push(Found {
                at: unmarked.len(),
                open,
                number,
            });
            let skipped = at + DRAWN + NUMBER;
            rest = &rest[skipped..];
            gone += skipped;
            next_open = next_mark(next_open, gone, || rest.find(self.open.as_str()));
            next_close = next_mark(next_close, gone, || rest.find(self.close.as_str()));
        }
        unmarked.push_str(rest);
        Some((unmarked, found))
    }
}

/// Sixteen letters and digits from the hasher seeds of this process.
fn draw() -> String {
    let mut mark = String::with_capacity(DRAWN);
    while mark.len() < DRAWN {
        let mut bits = RandomState::new().build_hasher().finish();
        while bits > 0 && mark.len() < DRAWN {
            mark.push(char::from(DIGITS[(bits % 36) as usize]));
            bits /= 36;
        }
    }
    mark
}

/// The number of the `index`th spelling of a special token, in four letters
/// and digits (the count wraps past them: two spellings that share a number
/// read as without the switch where either does).
fn number(index: usize) -> String {
    let mut number = String::with_capacity(NUMBER);
    push_number(&mut number, index);
    number
}

/// [`number`] written at the end of `out`.
fn push_number(out: &mut String, index: usize) {
    out.extend(
        (0..NUMBER as u32)
            .rev()
            .map(|place| char::from(DIGITS[(index / 36usize.pow(place)) % 36])),
    );
}

/// The index below [`NUMBERS`] that `number`, a [`number`], stands for.
fn index(number: &str) -> usize {
    number.bytes().fold(0, |index, byte| {
        let digit = match byte {
            b'0'..=b'9' => byte - b'0',
            b'a'..=b'z' => byte - b'a' + 10,
            _ => 0,
        };
        index * 36 + usize::from(digit)
    })
}

#[cfg(test)]
thread_local! {
    /// The marks and drops `Sanitized::aligned` read on this thread: the
    /// compare work a unit test counts, with the harness running each test on
    /// a thread of its own.
    static ALIGNED_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one mark or drop `Sanitized::aligned` read on this thread.
#[cfg(test)]
fn count_aligned_step() {
    ALIGNED_STEPS.with(|count| count.set(count.get() + 1));
}

/// The marks and drops `Sanitized::aligned` read on this thread so far.
#[cfg(test)]
pub(super) fn aligned_steps() -> u64 {
    ALIGNED_STEPS.with(std::cell::Cell::get)
}

#[cfg(test)]
thread_local! {
    /// The renders of a request with its spellings taken out (see
    /// `Sanitized::controls`) on this thread.
    static UNSPELLED_RENDERS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Counts one render of a request with its spellings taken out on this thread.
#[cfg(test)]
pub(super) fn count_unspelled_render() {
    UNSPELLED_RENDERS.with(|count| count.set(count.get() + 1));
}

/// The renders of a request with its spellings taken out on this thread so far.
#[cfg(test)]
pub(super) fn unspelled_renders() -> u64 {
    UNSPELLED_RENDERS.with(std::cell::Cell::get)
}
