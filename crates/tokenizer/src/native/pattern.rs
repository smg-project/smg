//! Pre-tokenizer patterns of byte-level BPE tokenizers, matched as the engine behind `tokenizers`'
//! `Split` does; a pattern that can match the empty string is declined.

use std::cell::Cell;

use super::{
    block, byte_split, cased, chain,
    scan::{Bits, Roles, WordScan},
    unicode,
};

#[derive(Debug, Clone, Default)]
pub(super) struct Class {
    negated: bool,
    categories: u16,
    ranges: Vec<(u32, u32)>,
    without: u16,
    ascii: AsciiSet,
    plane: PlaneSet,
}

#[derive(Clone, Copy, PartialEq)]
struct AsciiSet([bool; 128]);

impl Default for AsciiSet {
    fn default() -> Self {
        Self([false; 128])
    }
}

impl std::fmt::Debug for AsciiSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let members: String = (0u8..128)
            .filter(|&code| self.0[usize::from(code)])
            .map(char::from)
            .collect();
        f.debug_tuple("AsciiSet").field(&members).finish()
    }
}

impl AsciiSet {
    #[inline]
    fn contains(&self, code: u32) -> bool {
        debug_assert!(code < 128);
        self.0[(code & 0x7f) as usize]
    }

    fn insert(&mut self, code: u32) {
        self.0[(code & 0x7f) as usize] = true;
    }

    fn union(mut self, other: Self) -> Self {
        for (mine, theirs) in self.0.iter_mut().zip(other.0) {
            *mine |= theirs;
        }
        self
    }
}

const PLANE_WORDS: usize = 0x1_0000 / 64;

#[derive(Clone)]
struct PlaneSet(Box<[u64; PLANE_WORDS]>);

impl Default for PlaneSet {
    fn default() -> Self {
        Self(Box::new([0; PLANE_WORDS]))
    }
}

impl std::fmt::Debug for PlaneSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let members: u32 = self.0.iter().map(|word| word.count_ones()).sum();
        f.debug_tuple("PlaneSet").field(&members).finish()
    }
}

impl PlaneSet {
    #[inline]
    fn contains(&self, code: u32) -> bool {
        debug_assert!(code < 0x1_0000);
        (self.0[(code >> 6) as usize & (PLANE_WORDS - 1)] >> (code & 63)) & 1 != 0
    }

    fn insert_ranges(&mut self, ranges: &[(u32, u32)]) {
        Self::words_of(ranges, |word, mask| self.0[word] |= mask);
    }

    fn remove_ranges(&mut self, ranges: &[(u32, u32)]) {
        Self::words_of(ranges, |word, mask| self.0[word] &= !mask);
    }

    fn words_of(ranges: &[(u32, u32)], mut f: impl FnMut(usize, u64)) {
        for &(start, end) in ranges {
            let end = end.min(0xFFFF);
            if start > end {
                continue;
            }
            let (first, last) = ((start >> 6) as usize, (end >> 6) as usize);
            for word in first..=last {
                let from = if word == first { start & 63 } else { 0 };
                let to = if word == last { end & 63 } else { 63 };
                f(word, (u64::MAX >> (63 - to)) & (u64::MAX << from));
            }
        }
    }

    fn negate(&mut self) {
        for word in &mut *self.0 {
            *word = !*word;
        }
    }
}

const CAT_LETTER: u16 = 1 << 0;
const CAT_MARK: u16 = 1 << 1;
const CAT_NUMBER: u16 = 1 << 2;
const CAT_PUNCTUATION: u16 = 1 << 3;
const CAT_SYMBOL: u16 = 1 << 4;
const CAT_UPPERCASE: u16 = 1 << 5;
const CAT_LOWERCASE: u16 = 1 << 6;
const CAT_TITLECASE: u16 = 1 << 7;
const CAT_MODIFIER_LETTER: u16 = 1 << 8;
const CAT_OTHER_LETTER: u16 = 1 << 9;
const CAT_SPACE: u16 = 1 << 10;
const CAT_HAN: u16 = 1 << 11;
const CAT_DIGIT: u16 = 1 << 12;
const CAT_WORD: u16 = 1 << 13;

/// ASCII letter pairs that are the full case folding of one character (ß ẞ: ss; ﬀ: ff; ﬁ: fi;
/// ﬂ: fl; ﬃ ﬄ: ffi, ffl; ﬅ ﬆ: st): the engine matches them under `(?i:)`, this matcher does not.
const MULTI_CHARACTER_FOLDS: [[char; 2]; 5] =
    [['s', 's'], ['s', 't'], ['f', 'f'], ['f', 'i'], ['f', 'l']];

fn fold_letter(class: &mut Class, c: char) {
    let lower = c.to_ascii_lowercase();
    let upper = c.to_ascii_uppercase();
    class.ranges.push((u32::from(lower), u32::from(lower)));
    class.ranges.push((u32::from(upper), u32::from(upper)));
    if let Some((_, extra)) = unicode::FOLD_EXTRA
        .iter()
        .find(|(letter, _)| *letter == lower as u8)
    {
        for &e in *extra {
            class.ranges.push((u32::from(e), u32::from(e)));
        }
    }
}

fn folded_letters(class: Class) -> Option<Class> {
    if class.negated || class.categories != 0 || class.without != 0 {
        return None;
    }
    let mut folded = Class::default();
    for &(low, high) in &class.ranges {
        if low != high {
            return None;
        }
        let letter = char::from_u32(low).filter(char::is_ascii_alphabetic)?;
        fold_letter(&mut folded, letter);
    }
    Some(folded)
}

const CATEGORY_TABLES: [(u16, &[(u32, u32)]); 14] = [
    (CAT_LETTER, unicode::LETTER),
    (CAT_MARK, unicode::MARK),
    (CAT_NUMBER, unicode::NUMBER),
    (CAT_PUNCTUATION, unicode::PUNCTUATION),
    (CAT_SYMBOL, unicode::SYMBOL),
    (CAT_UPPERCASE, unicode::UPPERCASE),
    (CAT_LOWERCASE, unicode::LOWERCASE),
    (CAT_TITLECASE, unicode::TITLECASE),
    (CAT_MODIFIER_LETTER, unicode::MODIFIER_LETTER),
    (CAT_OTHER_LETTER, unicode::OTHER_LETTER),
    (CAT_SPACE, unicode::SPACE),
    (CAT_HAN, unicode::HAN),
    (CAT_DIGIT, unicode::DIGIT),
    (CAT_WORD, unicode::WORD),
];

#[inline]
fn in_ranges(ranges: &[(u32, u32)], code: u32) -> bool {
    let index = ranges.partition_point(|&(_, end)| end < code);
    ranges.get(index).is_some_and(|&(start, _)| start <= code)
}

fn in_categories(categories: u16, code: u32) -> bool {
    CATEGORY_TABLES
        .iter()
        .any(|&(bit, table)| categories & bit != 0 && in_ranges(table, code))
}

impl Class {
    fn single_code_point(&self) -> Option<char> {
        match (
            self.negated,
            self.categories,
            self.without,
            self.ranges.as_slice(),
        ) {
            (false, 0, 0, [(start, end)]) if start == end => char::from_u32(*start),
            _ => None,
        }
    }

    pub(super) fn same_set(&self, other: &Self) -> bool {
        self.negated == other.negated
            && self.categories == other.categories
            && self.without == other.without
            && self.ranges == other.ranges
    }

    fn finish(mut self) -> Self {
        // `in_ranges` binary-searches on the ends in start order, which a range inside another
        // breaks: sort and merge overlapping ranges here, once for every way a class is built.
        self.ranges.sort_unstable();
        self.ranges.dedup_by(|next, kept| {
            if next.0 <= kept.1 {
                kept.1 = kept.1.max(next.1);
                true
            } else {
                false
            }
        });
        let mut ascii = AsciiSet::default();
        for code in 0u32..128 {
            if self.contains_slow(code) {
                ascii.insert(code);
            }
        }
        self.ascii = ascii;
        self.plane = self.plane_set();
        self
    }

    fn plane_set(&self) -> PlaneSet {
        let mut plane = PlaneSet::default();
        plane.insert_ranges(&self.ranges);
        for &(bit, table) in &CATEGORY_TABLES {
            if self.categories & bit != 0 {
                plane.insert_ranges(table);
            }
        }
        for &(bit, table) in &CATEGORY_TABLES {
            if self.without & bit != 0 {
                plane.remove_ranges(table);
            }
        }
        if self.negated {
            plane.negate();
        }
        plane
    }

    fn contains_slow(&self, code: u32) -> bool {
        let mut hit = in_ranges(&self.ranges, code);
        if !hit && self.categories != 0 {
            hit = in_categories(self.categories, code);
        }
        if hit && self.without != 0 {
            hit = !in_categories(self.without, code);
        }
        hit != self.negated
    }

    #[inline]
    pub(super) fn contains(&self, c: char) -> bool {
        let code = u32::from(c);
        if code < 128 {
            self.ascii.contains(code)
        } else if code < 0x1_0000 {
            self.plane.contains(code)
        } else {
            self.contains_slow(code)
        }
    }

    pub(super) fn changes_from(&self, from: u32, changes: &mut Vec<u32>) {
        let mut bounds = |ranges: &[(u32, u32)]| {
            for &(start, end) in ranges {
                changes.extend([start, end + 1].into_iter().filter(|&code| code > from));
            }
        };
        bounds(&self.ranges);
        for &(bit, table) in &CATEGORY_TABLES {
            if (self.categories | self.without) & bit != 0 {
                bounds(table);
            }
        }
    }

    pub(super) fn members_among(&self, points: &[u32], members: &mut Vec<bool>) {
        let mark = |ranges: &[(u32, u32)], marks: &mut [bool]| {
            let mut ranges = ranges.iter().peekable();
            for (&point, mark) in points.iter().zip(marks) {
                while ranges.next_if(|&&(_, end)| end < point).is_some() {}
                *mark |= ranges.peek().is_some_and(|&&(start, _)| start <= point);
            }
        };
        let mut hit = vec![false; points.len()];
        let mut out = vec![false; points.len()];
        mark(&self.ranges, &mut hit);
        for &(bit, table) in &CATEGORY_TABLES {
            if self.categories & bit != 0 {
                mark(table, &mut hit);
            }
            if self.without & bit != 0 {
                mark(table, &mut out);
            }
        }
        members.clear();
        members.extend(
            hit.iter()
                .zip(&out)
                .map(|(&hit, &out)| (hit && !out) != self.negated),
        );
    }

    pub(super) fn plane_block(&self, block: usize) -> u64 {
        self.plane.0[block]
    }

    pub(super) fn may_hold_beyond_ascii(&self) -> bool {
        self.first().non_ascii
    }

    pub(super) fn whitespace_only(&self) -> bool {
        !self.negated
            && self.without == 0
            && self.categories & !CAT_SPACE == 0
            && self.ranges.iter().all(|&(start, end)| {
                (start..=end).all(|code| char::from_u32(code).is_some_and(char::is_whitespace))
            })
    }

    pub(super) fn within_printable_ascii(&self) -> bool {
        !self.negated
            && self.categories == 0
            && self
                .ranges
                .iter()
                .all(|&(start, end)| start >= 0x21 && end <= 0x7E)
    }

    fn decimal_digits(&self) -> bool {
        !self.negated && self.categories == CAT_DIGIT && self.without == 0 && self.ranges.is_empty()
    }

    fn first(&self) -> First {
        First {
            ascii: self.ascii,
            non_ascii: self.negated
                || self.categories != 0
                || self.ranges.iter().any(|&(_, end)| end >= 128),
            nullable: false,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum Node {
    Class(usize),
    ClassRepeat {
        class: usize,
        min: u32,
        max: u32,
        possessive: bool,
    },
    Repeat {
        node: Box<Node>,
        min: u32,
        max: u32,
        first: First,
    },
    Concat(Vec<Node>),
    Alt {
        alternatives: Vec<Node>,
        firsts: Vec<First>,
    },
    NotAhead(usize),
    End,
    Start,
    TextEnd,
    SearchStart,
    /// With a word-boundary end it reads the character before the position, so such a node stands
    /// only behind an atom that must consume in its alternative ([`groups_ahead_leads`]): that
    /// character is then inside any unit of the thread pool.
    GroupsAhead {
        class: usize,
        size: u32,
        min: u32,
        end: GroupsEnd,
    },
    /// Taken only as the last atom of a top-level alternative and once per pattern: `\1` names the
    /// pattern's first group wherever it stands.
    RunOfOne {
        class: usize,
        at_least: u32,
    },
    NotAheadSeq {
        first: usize,
        first_optional: bool,
        second: usize,
    },
    /// Stands only at the end of its alternative or before the lookahead over its own unit
    /// ([`unit_run_misplaced`]), where the engine's greedy repeat never gives a unit back.
    UnitRun {
        first: usize,
        second: usize,
        min: u32,
    },
    JoinedTail {
        join: usize,
        letter: usize,
        mark: usize,
    },
    /// Taken whole at the end of its alternative; neither class holds the space, so a space inside
    /// a run is its join (the thread pool's cut check relies on this).
    JoinedRun {
        join: usize,
        letter: usize,
        mark: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GroupsEnd {
    Word(usize),
    Run,
    Text,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct First {
    ascii: AsciiSet,
    non_ascii: bool,
    nullable: bool,
}

impl First {
    #[inline]
    fn may_start(&self, c: char) -> bool {
        let code = u32::from(c);
        self.nullable
            || if code < 128 {
                self.ascii.contains(code)
            } else {
                self.non_ascii
            }
    }

    fn then(self, next: First) -> First {
        if self.nullable {
            First {
                ascii: self.ascii.union(next.ascii),
                non_ascii: self.non_ascii || next.non_ascii,
                nullable: next.nullable,
            }
        } else {
            self
        }
    }

    fn or(self, other: First) -> First {
        First {
            ascii: self.ascii.union(other.ascii),
            non_ascii: self.non_ascii || other.non_ascii,
            nullable: self.nullable || other.nullable,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Pattern {
    classes: Vec<Class>,
    program: Vec<Op>,
    firsts: Vec<First>,
    matcher: Matcher,
    /// The iterator and [`Self::for_each_match`] keep the program for this pattern; only the walk
    /// over a pipeline's stages matches by this scanner.
    byte_split: Option<Box<byte_split::Scanner>>,
    part: Option<chain::Part>,
    end_anchored: bool,
    reads_word_boundary: bool,
    anchored: bool,
    bare_interval_repeat: bool,
    before_space: Vec<usize>,
    opens_with: Option<usize>,
}

#[derive(Debug, Clone)]
enum Matcher {
    Program,
    Template(Scanner),
    Cased(cased::Scanner),
}

#[derive(Clone, Copy)]
pub(super) struct CasedAscii<'p> {
    classes: &'p [Class],
    scanner: &'p cased::Scanner,
}

impl CasedAscii<'_> {
    /// `text` must be pure ASCII (`text.is_ascii()`).
    #[inline(always)]
    pub(super) fn for_each_match<F: FnMut(usize, usize)>(self, text: &str, mut f: F) {
        debug_assert!(
            text.is_ascii(),
            "the cased ASCII lean scan reads no byte beyond ASCII"
        );
        self.scanner
            .for_each_ascii_match(self.classes, text, &mut f);
    }
}

#[derive(Clone, Copy)]
pub(crate) struct ByBlocks<'p, const CASED: bool>(&'p Pattern);

impl<const CASED: bool> ByBlocks<'_, CASED> {
    #[inline(always)]
    pub(crate) fn for_each_match<F: FnMut(usize, usize)>(self, text: &str, words: bool, mut f: F) {
        // The type is made of its template alone, so no other matcher gets here.
        if CASED {
            let Matcher::Cased(scanner) = &self.0.matcher else {
                return;
            };
            if words {
                scanner.for_each_match_by_blocks::<true, F>(&self.0.classes, text, &mut f);
            } else {
                scanner.for_each_match_by_blocks::<false, F>(&self.0.classes, text, &mut f);
            }
        } else {
            let Matcher::Template(scanner) = &self.0.matcher else {
                return;
            };
            if words {
                scanner.for_each_match_by_blocks::<true, F>(&self.0.classes, text, &mut f);
            } else {
                scanner.for_each_match_by_blocks::<false, F>(&self.0.classes, text, &mut f);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
// A plain tag byte: left to the default layout the tag hides in the payload's spare values and the
// program loop decodes it at every op.
#[repr(u8)]
enum Op {
    /// One character of the class.
    Char(usize),
    Run {
        class: usize,
        min: u32,
        max: u32,
        possessive: bool,
    },
    /// Succeeds when the next character is not in the class.
    NotAhead(usize),
    /// Succeeds at the end of the text and before a newline (`$`).
    End,
    /// Succeeds at the start of the text (`\A`).
    Start,
    /// Succeeds at the end of the text (`\z`).
    TextEnd,
    /// Succeeds where the search began (`\G`).
    SearchStart,
    GroupsAhead {
        class: usize,
        size: u32,
        min: u32,
        end: GroupsEnd,
    },
    /// One character of the class, then the same character while it repeats (`at_least` in all);
    /// nothing follows it in its alternative, so the run is taken whole and leaves no choice.
    RunOfOne { class: usize, at_least: u32 },
    NotAheadSeq {
        first: usize,
        first_optional: bool,
        second: usize,
    },
    UnitRun {
        first: usize,
        second: usize,
        min: u32,
    },
    JoinedRun {
        join: usize,
        letter: usize,
        mark: usize,
    },
    /// `next` is where to go when the ops that follow fail ([`NO_NEXT`] for the last alternative);
    /// a character outside `first` takes `next` without a stack entry.
    Split { next: usize, first: usize },
    /// The end of an alternative: continue after the alternation.
    Jump(usize),
    /// The whole pattern matched up to the position.
    Match,
}

const NO_NEXT: usize = usize::MAX;

/// `pc` is the `Split` whose `next` is the way not taken, or the `Run` that may give back
/// characters, where `pos` is its run's end and `count` its characters.
#[derive(Debug, Clone, Copy, Default)]
struct Choice {
    pc: usize,
    pos: usize,
    count: u32,
}

/// Keyed by the class's index: the parser gives every lookahead over one category the same class,
/// so those ops share the memo.
#[derive(Clone, Copy)]
struct RunMemo {
    class: usize,
    from: usize,
    end: usize,
    count: u32,
}

impl Default for RunMemo {
    /// No run measured: a class index no pattern has, and an empty span.
    fn default() -> Self {
        Self {
            class: usize::MAX,
            from: 1,
            end: 0,
            count: 0,
        }
    }
}

/// A pattern that needs more choices than this is declined.
const MAX_CHOICES: usize = 32;

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
    classes: Vec<Class>,
    case_insensitive: bool,
    groups_ahead: Vec<(u16, usize)>,
    word: Option<usize>,
    captured: bool,
    bare_interval_repeat: bool,
}

impl Pattern {
    /// A run elsewhere than the first op, or any unit run, is rescanned from every start inside it,
    /// costing half the square of the run's length.
    pub(super) fn rescans_a_run(&self) -> bool {
        matches!(self.matcher, Matcher::Program)
            && self.program.iter().enumerate().any(|(i, op)| match op {
                Op::Run { max: u32::MAX, .. } => i > 0,
                Op::UnitRun { .. } => true,
                _ => false,
            })
    }

    pub(crate) fn parse(pattern: &str) -> Option<Self> {
        let mut parser = Parser {
            chars: pattern.chars().peekable(),
            classes: Vec::new(),
            case_insensitive: false,
            groups_ahead: Vec::new(),
            captured: false,
            bare_interval_repeat: false,
            word: None,
        };
        let mut root = parser.parse_alternation()?;
        if parser.chars.next().is_some() {
            return None;
        }
        if can_match_empty(&root)
            || groups_ahead_leads(&root, true)
            || misplaced_run(&root, true)
            || unit_run_misplaced(&root, &parser.classes, Follow::Nothing)
            || joined_tail_loose(&root)
        {
            return None;
        }
        first_sets(&mut root, &parser.classes);
        if choices(&root) > MAX_CHOICES {
            return None;
        }
        let matcher = match Scanner::recognize(&root, &parser.classes) {
            Some(scanner) => Matcher::Template(scanner),
            None => match cased::Scanner::recognize(&root, &parser.classes) {
                Some(scanner) => Matcher::Cased(scanner),
                None => Matcher::Program,
            },
        };
        let byte_split = match matcher {
            Matcher::Program => {
                byte_split::Scanner::recognize(&root, &parser.classes).map(Box::new)
            }
            _ => None,
        };
        let part = chain::Part::recognize(&root);
        let end_anchored = holds_end(&root);
        let reads_word_boundary = holds_word_boundary(&root);
        let anchored = holds_anchor(&root);
        let before_space = classes_before_space(&root, &parser.classes);
        let mut program = Vec::new();
        let mut firsts = Vec::new();
        compile(&root, &mut program, &mut firsts);
        program.push(Op::Match);
        let opens_with = match program.first() {
            Some(&Op::Char(class)) => Some(class),
            Some(&Op::Run { class, min, .. }) if min > 0 => Some(class),
            _ => None,
        };
        Some(Self {
            classes: parser.classes,
            program,
            firsts,
            matcher,
            byte_split,
            part,
            end_anchored,
            reads_word_boundary,
            anchored,
            bare_interval_repeat: parser.bare_interval_repeat,
            before_space,
            opens_with,
        })
    }

    pub(super) fn classes(&self) -> &[Class] {
        &self.classes
    }

    pub(super) fn opening_class(&self) -> Option<&Class> {
        self.opens_with.map(|class| &self.classes[class])
    }

    pub(super) fn part(&self) -> Option<&chain::Part> {
        self.part.as_ref()
    }

    /// The end anchor reads a `\n`, which the byte-level map moves beyond ASCII, so a pattern
    /// holding it does not cut the raw text and its image at the same places.
    pub(super) fn within_printable_ascii(&self) -> bool {
        !self.end_anchored && self.classes.iter().all(Class::within_printable_ascii)
    }

    /// Such a pattern reads the end of the text it runs over, so a text it cuts is never split into
    /// units.
    pub(super) fn end_anchored(&self) -> bool {
        self.end_anchored
    }

    pub(super) fn reads_word_boundary(&self) -> bool {
        self.reads_word_boundary
    }

    pub(super) fn anchored(&self) -> bool {
        self.anchored
    }

    /// A repeat of the interval to the engine behind `Split`, a possessive mark to tiktoken's
    /// engine, so the tiktoken constructor declines such a pattern.
    pub(super) fn repeats_bare_interval(&self) -> bool {
        self.bare_interval_repeat
    }

    pub(super) fn decimal_digits_only(&self) -> bool {
        self.classes.iter().all(Class::decimal_digits)
    }

    pub(super) fn spans_space_between(&self, before: char, after: Option<char>) -> bool {
        self.program.iter().any(|op| match *op {
            Op::JoinedRun { join, letter, mark } => {
                self.classes[join].contains(' ')
                    && (self.classes[letter].contains(before)
                        || self.classes[mark].contains(before))
                    && after.is_some_and(|after| self.classes[letter].contains(after))
            }
            _ => false,
        })
    }

    pub(super) fn joins_with_space(&self) -> bool {
        self.program
            .iter()
            .any(|op| matches!(*op, Op::JoinedRun { join, .. } if self.classes[join].contains(' ')))
    }

    pub(super) fn reads_space_after(&self, before: char) -> bool {
        self.before_space
            .iter()
            .any(|&class| self.classes[class].contains(before))
    }

    pub(super) fn reads_space_inside(&self) -> bool {
        self.joins_with_space()
            || self
                .before_space
                .iter()
                .any(|&class| !self.classes[class].whitespace_only())
    }

    #[cfg(test)]
    pub(super) fn program_only(&self) -> Self {
        Self {
            matcher: Matcher::Program,
            byte_split: None,
            ..self.clone()
        }
    }

    #[cfg(test)]
    pub(super) fn has_scanner(&self) -> bool {
        !matches!(self.matcher, Matcher::Program) || self.byte_split.is_some()
    }

    pub(crate) fn find_iter<'p, 't>(&'p self, text: &'t str) -> Matches<'p, 't> {
        Matches {
            pattern: self,
            text,
            pos: 0,
            from: 0,
            choices: [Choice::default(); MAX_CHOICES],
            memo: RunMemo::default(),
        }
    }

    pub(super) fn has_byte_split(&self) -> bool {
        self.byte_split.is_some()
    }

    #[inline(always)]
    pub(super) fn split_matches<'p, 't>(
        &'p self,
        text: &'t str,
    ) -> Option<byte_split::Matches<'p, 't>> {
        self.byte_split
            .as_ref()
            .map(|scanner| scanner.matches(&self.classes, text))
    }

    pub(crate) fn has_lean_scan(&self) -> bool {
        matches!(self.matcher, Matcher::Template(_))
    }

    #[inline]
    pub(super) fn cased_ascii(&self) -> Option<CasedAscii<'_>> {
        match &self.matcher {
            Matcher::Cased(scanner) => Some(CasedAscii {
                classes: &self.classes,
                scanner,
            }),
            _ => None,
        }
    }

    /// With `ASCII`, `text` must be all ASCII and the lean scan may stop at a piece's end before
    /// the text's end; the returned place says where.
    #[must_use = "the lean scan may stop before the text's end"]
    #[inline(always)]
    pub(crate) fn for_each_match<const ASCII: bool, F: FnMut(usize, usize)>(
        &self,
        text: &str,
        words: bool,
        mut f: F,
    ) -> usize {
        debug_assert!(
            !ASCII || text.is_ascii(),
            "the lean scan reads no byte beyond ASCII"
        );
        match &self.matcher {
            Matcher::Template(scanner) if ASCII => {
                // The lean scan may leave for the block pass, and only
                // where that pass then has a text of its bound to read.
                let head = if scanner.blocks {
                    block::HEAD.min(text.len().saturating_sub(block::MIN_BYTES))
                } else {
                    0
                };
                return scanner.for_each_match_to_marks(&self.classes, text, head, &mut f);
            }
            Matcher::Template(scanner) if words => {
                scanner.for_each_match::<true, false, F>(&self.classes, text, &mut f);
            }
            Matcher::Template(scanner) => {
                scanner.for_each_match::<false, false, F>(&self.classes, text, &mut f);
            }
            Matcher::Cased(scanner) if words => {
                scanner.for_each_match::<true, F>(&self.classes, text, &mut f);
            }
            Matcher::Cased(scanner) => {
                scanner.for_each_match::<false, F>(&self.classes, text, &mut f);
            }
            Matcher::Program => {
                for (start, end) in self.find_iter(text) {
                    f(start, end);
                }
            }
        }
        text.len()
    }

    #[inline]
    pub(crate) fn by_blocks(&self, text: &str) -> Option<ByBlocks<'_, false>> {
        match &self.matcher {
            Matcher::Template(scanner)
                if scanner.blocks
                    && text.len() >= block::MIN_BYTES
                    && block::has_stretch(text.as_bytes()) =>
            {
                Some(ByBlocks(self))
            }
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn by_cased_blocks(&self, text: &str) -> Option<ByBlocks<'_, true>> {
        match &self.matcher {
            Matcher::Cased(scanner)
                if scanner.blocks()
                    && text.len() >= block::MIN_BYTES
                    && block::has_stretch(text.as_bytes()) =>
            {
                Some(ByBlocks(self))
            }
            _ => None,
        }
    }

    fn class_run(&self, text: &str, pos: usize, class: usize, memo: &mut RunMemo) -> (usize, u32) {
        let set = &self.classes[class];
        if memo.class == class && memo.from <= pos && pos <= memo.end {
            let mut p = memo.from;
            let mut between = 0u32;
            while p < pos {
                match next_char(text, p) {
                    Some((_, len)) => {
                        p += len;
                        between += 1;
                    }
                    None => break,
                }
            }
            if p == pos {
                let count = memo.count - between;
                *memo = RunMemo {
                    class,
                    from: pos,
                    end: memo.end,
                    count,
                };
                return (memo.end, count);
            }
        } else if memo.class == class && pos < memo.from && memo.from <= memo.end {
            let mut p = pos;
            let mut between = 0u32;
            while p < memo.from {
                match next_char(text, p) {
                    Some((c, len)) if set.contains(c) => {
                        p += len;
                        between += 1;
                    }
                    _ => break,
                }
            }
            if p == memo.from {
                let count = memo.count + between;
                *memo = RunMemo {
                    class,
                    from: pos,
                    end: memo.end,
                    count,
                };
                return (memo.end, count);
            }
        }
        let mut count = 0u32;
        let mut end = pos;
        while let Some((c, len)) = next_char(text, end) {
            if !set.contains(c) {
                break;
            }
            end += len;
            count += 1;
        }
        *memo = RunMemo {
            class,
            from: pos,
            end,
            count,
        };
        (end, count)
    }

    fn match_at(
        &self,
        text: &str,
        pos: usize,
        from: usize,
        choices: &mut [Choice; MAX_CHOICES],
        memo: &mut RunMemo,
    ) -> Option<usize> {
        let mut depth = 0usize;
        let mut pc = 0usize;
        let mut pos = pos;
        loop {
            let failed = match self.program[pc] {
                Op::Char(class) => match next_char(text, pos) {
                    Some((c, len)) if self.classes[class].contains(c) => {
                        pos += len;
                        pc += 1;
                        false
                    }
                    _ => true,
                },
                Op::Run {
                    class,
                    min,
                    max,
                    possessive,
                } => {
                    let class = &self.classes[class];
                    let mut count = 0u32;
                    let mut p = pos;
                    while count < max {
                        match next_char(text, p) {
                            Some((c, len)) if class.contains(c) => {
                                p += len;
                                count += 1;
                            }
                            _ => break,
                        }
                    }
                    if count < min {
                        true
                    } else {
                        if !possessive {
                            choices[depth] = Choice { pc, pos: p, count };
                            depth += 1;
                        }
                        pos = p;
                        pc += 1;
                        false
                    }
                }
                Op::NotAhead(class) => match next_char(text, pos) {
                    Some((c, _)) if self.classes[class].contains(c) => true,
                    _ => {
                        pc += 1;
                        false
                    }
                },
                Op::End => {
                    if pos == text.len() || text.as_bytes()[pos] == b'\n' {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                Op::Start => {
                    if pos == 0 {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                Op::TextEnd => {
                    if pos == text.len() {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                Op::SearchStart => {
                    if pos == from {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                Op::GroupsAhead {
                    class,
                    size,
                    min,
                    end,
                } => {
                    let (run_end, run) = self.class_run(text, pos, class, memo);
                    let groups = run >= min * size && run.is_multiple_of(size);
                    let holds = match end {
                        GroupsEnd::Word(word) => {
                            let word = &self.classes[word];
                            let word_at = |p: usize| {
                                next_char(text, p).is_some_and(|(c, _)| word.contains(c))
                            };
                            let word_before = text[..pos]
                                .chars()
                                .next_back()
                                .is_some_and(|c| word.contains(c));
                            (groups && run > 0 && !word_at(run_end))
                                || (min == 0 && word_before != word_at(pos))
                        }
                        GroupsEnd::Run => groups,
                        GroupsEnd::Text => groups && run_end == text.len(),
                    };
                    if holds {
                        pc += 1;
                        false
                    } else {
                        true
                    }
                }
                Op::RunOfOne { class, at_least } => match next_char(text, pos) {
                    Some((c, len)) if self.classes[class].contains(c) => {
                        let mut count = 1u32;
                        let mut p = pos + len;
                        while let Some((d, n)) = next_char(text, p) {
                            if d != c {
                                break;
                            }
                            p += n;
                            count += 1;
                        }
                        if count < at_least {
                            true
                        } else {
                            pos = p;
                            pc += 1;
                            false
                        }
                    }
                    _ => true,
                },
                Op::NotAheadSeq {
                    first,
                    first_optional,
                    second,
                } => {
                    let ahead = match next_char(text, pos) {
                        Some((c, len)) => {
                            (first_optional && self.classes[second].contains(c))
                                || (self.classes[first].contains(c)
                                    && next_char(text, pos + len)
                                        .is_some_and(|(d, _)| self.classes[second].contains(d)))
                        }
                        None => false,
                    };
                    if ahead {
                        true
                    } else {
                        pc += 1;
                        false
                    }
                }
                Op::UnitRun { first, second, min } => {
                    // A lone `second` is tried before a pair, the reverse of the engine's `X?Y`:
                    // every cutting of a run into units ends at the same place and this one has the
                    // most units, so end and count against `min` match the engine's.
                    let mut count = 0u32;
                    let mut p = pos;
                    loop {
                        match next_char(text, p) {
                            Some((c, len)) if self.classes[second].contains(c) => {
                                p += len;
                                count += 1;
                            }
                            Some((c, len)) if self.classes[first].contains(c) => {
                                match next_char(text, p + len) {
                                    Some((d, n)) if self.classes[second].contains(d) => {
                                        p += len + n;
                                        count += 1;
                                    }
                                    _ => break,
                                }
                            }
                            _ => break,
                        }
                    }
                    if count < min {
                        true
                    } else {
                        pos = p;
                        pc += 1;
                        false
                    }
                }
                Op::JoinedRun { join, letter, mark } => {
                    let letter = &self.classes[letter];
                    let mark = &self.classes[mark];
                    let join = &self.classes[join];
                    match next_char(text, pos) {
                        Some((c, len)) if letter.contains(c) => {
                            let mut p = pos + len;
                            loop {
                                match next_char(text, p) {
                                    Some((c, len)) if mark.contains(c) || letter.contains(c) => {
                                        p += len;
                                    }
                                    Some((c, len)) if join.contains(c) => {
                                        match next_char(text, p + len) {
                                            Some((d, n)) if letter.contains(d) => p += len + n,
                                            _ => break,
                                        }
                                    }
                                    _ => break,
                                }
                            }
                            pos = p;
                            pc += 1;
                            false
                        }
                        _ => true,
                    }
                }
                Op::Split { next, first } => {
                    let excluded = match next_char(text, pos) {
                        Some((c, _)) => !self.firsts[first].may_start(c),
                        None => false,
                    };
                    if excluded {
                        if next == NO_NEXT {
                            true
                        } else {
                            pc = next;
                            false
                        }
                    } else {
                        if next != NO_NEXT {
                            choices[depth] = Choice { pc, pos, count: 0 };
                            depth += 1;
                        }
                        pc += 1;
                        false
                    }
                }
                Op::Jump(target) => {
                    pc = target;
                    false
                }
                Op::Match => return Some(pos),
            };
            if !failed {
                continue;
            }
            loop {
                if depth == 0 {
                    return None;
                }
                let choice = &mut choices[depth - 1];
                match self.program[choice.pc] {
                    Op::Run { min, .. } if choice.count > min => {
                        let mut p = choice.pos - 1;
                        while !text.is_char_boundary(p) {
                            p -= 1;
                        }
                        choice.pos = p;
                        choice.count -= 1;
                        pos = p;
                        pc = choice.pc + 1;
                        break;
                    }
                    Op::Run { .. } => depth -= 1,
                    Op::Split { next, .. } => {
                        pos = choice.pos;
                        pc = next;
                        depth -= 1;
                        break;
                    }
                    _ => depth -= 1,
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
enum Role {
    WordPrefix,
    Word,
    Digit,
    PunctPrefix,
    Punct,
    PunctBreak,
    BreakSpace,
    Break,
    TrailSpace,
    NotTrail,
    Space,
}

const ROLES: [Role; 11] = [
    Role::WordPrefix,
    Role::Word,
    Role::Digit,
    Role::PunctPrefix,
    Role::Punct,
    Role::PunctBreak,
    Role::BreakSpace,
    Role::Break,
    Role::TrailSpace,
    Role::NotTrail,
    Role::Space,
];

impl Role {
    #[inline(always)]
    const fn bit(self) -> Bits {
        1 << (self as u32)
    }
}

#[derive(Debug, Clone)]
struct Scanner {
    roles: Roles,
    clitics: Vec<Vec<usize>>,
    clitic_start: [bool; 128],
    clitic_beyond_ascii: bool,
    digit_cap: u32,
    blocks: bool,
}

impl Scanner {
    fn recognize(root: &Node, classes: &[Class]) -> Option<Self> {
        let Node::Alt { alternatives, .. } = root else {
            return None;
        };
        let [clitics, word, digits, punct, breaks, trail, space] = alternatives.as_slice() else {
            return None;
        };
        let Node::Alt {
            alternatives: clitic_alternatives,
            ..
        } = clitics
        else {
            return None;
        };
        let clitics = clitic_alternatives
            .iter()
            .map(|alternative| match alternative {
                Node::Class(class) => Some(vec![*class]),
                Node::Concat(nodes) => nodes.iter().map(plain_class).collect(),
                _ => None,
            })
            .collect::<Option<Vec<Vec<usize>>>>()?;
        if clitics.iter().any(Vec::is_empty) {
            return None;
        }
        let [word_prefix, word_run] = concat(word)? else {
            return None;
        };
        let (digit, digit_cap) = match digits {
            Node::Class(class) => (*class, 1),
            Node::ClassRepeat {
                class,
                min: 1,
                max,
                possessive: false,
            } => (*class, *max),
            _ => return None,
        };
        let [punct_prefix, punct_run, punct_break] = concat(punct)? else {
            return None;
        };
        let [break_space, break_run] = concat(breaks)? else {
            return None;
        };
        let [trail_space, not_trail] = concat(trail)? else {
            return None;
        };
        let Node::NotAhead(not_trail) = not_trail else {
            return None;
        };
        let of = |role: Role| -> Option<usize> {
            Some(match role {
                Role::WordPrefix => repeat(word_prefix, 0, 1)?,
                Role::Word => repeat(word_run, 1, u32::MAX)?,
                Role::Digit => digit,
                Role::PunctPrefix => repeat(punct_prefix, 0, 1)?,
                Role::Punct => repeat(punct_run, 1, u32::MAX)?,
                Role::PunctBreak => repeat(punct_break, 0, u32::MAX)?,
                Role::BreakSpace => repeat(break_space, 0, u32::MAX)?,
                Role::Break => repeat(break_run, 1, u32::MAX)?,
                Role::TrailSpace => repeat(trail_space, 1, u32::MAX)?,
                Role::NotTrail => *not_trail,
                Role::Space => repeat(space, 1, u32::MAX)?,
            })
        };
        let role_classes = ROLES
            .iter()
            .map(|&role| of(role).map(|class| &classes[class]))
            .collect::<Option<Vec<&Class>>>()?;
        let mut clitic_start = [false; 128];
        let mut clitic_beyond_ascii = false;
        for alternative in &clitics {
            let class = &classes[alternative[0]];
            for (code, start) in clitic_start.iter_mut().enumerate() {
                *start |= class.contains(char::from(code as u8));
            }
            clitic_beyond_ascii |= class.may_hold_beyond_ascii();
        }
        let mut scanner = Self {
            roles: Roles::build(&role_classes),
            clitics,
            clitic_start,
            clitic_beyond_ascii,
            digit_cap,
            blocks: false,
        };
        scanner.blocks = scanner.tiles() && scanner.reads_ascii_as_blocks(classes);
        Some(scanner)
    }

    /// The encoder's block routine tokenizes the matches alone and keeps no cursor to find a gap
    /// by.
    fn tiles(&self) -> bool {
        self.roles.every_char_holds(
            Role::Word.bit() | Role::Digit.bit() | Role::Punct.bit() | Role::Space.bit(),
        )
    }

    fn reads_ascii_as_blocks(&self, classes: &[Class]) -> bool {
        let ascii = |test: &dyn Fn(u8) -> bool| {
            (0..128u8)
                .filter(|&code| test(code))
                .fold(0u128, |set, code| set | (1 << code))
        };
        let letters = ascii(&block::is_letter);
        let digits = ascii(&block::is_digit);
        let spaces = ascii(&block::is_space);
        let breaks = ascii(&block::is_break);
        let roles = [
            (Role::WordPrefix, !(letters | digits | breaks)),
            (Role::Word, letters),
            (Role::Digit, digits),
            (Role::PunctPrefix, 1 << b' '),
            (Role::Punct, !(letters | digits | spaces)),
            (Role::PunctBreak, breaks),
            (Role::BreakSpace, spaces),
            (Role::Break, breaks),
            (Role::TrailSpace, spaces),
            (Role::NotTrail, !spaces),
            (Role::Space, spaces),
        ];
        let clitics_go_on_in_letters = self.clitics.iter().all(|clitic| {
            (2..=block::BLOCK).contains(&clitic.len())
                && clitic[1..].iter().all(|&class| {
                    ascii(&|code| classes[class].contains(char::from(code))) & !letters == 0
                })
        });
        roles
            .into_iter()
            .all(|(role, set)| self.roles.ascii_members(role.bit()) == set)
            && (0..128).all(|code| self.clitic_start[code] == (code == usize::from(b'\'')))
            && clitics_go_on_in_letters
            && (self.digit_cap < u64::BITS || self.digit_cap == u32::MAX)
    }

    #[inline(always)]
    fn for_each_match_by_blocks<const WORDS: bool, F: FnMut(usize, usize)>(
        &self,
        classes: &[Class],
        text: &str,
        f: &mut F,
    ) {
        each_match_by_blocks(
            text,
            #[inline(always)]
            |from, f| {
                block::pieces(
                    text.as_bytes(),
                    from,
                    self.digit_cap,
                    |at| clitic_match(classes, text, at, &self.clitics),
                    f,
                )
            },
            #[inline(always)]
            |pos| self.match_at::<WORDS, false>(classes, text, pos),
            f,
        );
    }

    #[inline(always)]
    fn match_at<const WORDS: bool, const ASCII: bool>(
        &self,
        classes: &[Class],
        text: &str,
        pos: usize,
    ) -> Option<usize> {
        self.match_at_marked::<WORDS, ASCII>(classes, text, pos, |_| {})
    }

    #[inline(always)]
    fn match_at_marked<const WORDS: bool, const ASCII: bool>(
        &self,
        classes: &[Class],
        text: &str,
        pos: usize,
        mark: impl FnOnce(usize),
    ) -> Option<usize> {
        let (c, len) = self.roles.at_by::<ASCII>(text, pos)?;
        let after = pos + len;
        let first = text.as_bytes()[pos];
        let may_start_clitic = if first < 0x80 {
            self.clitic_start[usize::from(first)]
        } else {
            self.clitic_beyond_ascii
        };
        if may_start_clitic {
            if let Some(end) = clitic_match(classes, text, pos, &self.clitics) {
                return Some(end);
            }
        }
        if c & Role::WordPrefix.bit() != 0 {
            if let Some((d, n)) = self.roles.at_by::<ASCII>(text, after) {
                if d & Role::Word.bit() != 0 {
                    return Some(
                        self.roles
                            .run_end_by::<{ WordScan::LETTERS }, WORDS, ASCII>(
                                text,
                                after + n,
                                Role::Word.bit(),
                            ),
                    );
                }
            }
        }
        if c & Role::Word.bit() != 0 {
            return Some(
                self.roles
                    .run_end_by::<{ WordScan::LETTERS }, WORDS, ASCII>(
                        text,
                        after,
                        Role::Word.bit(),
                    ),
            );
        }
        if c & Role::Digit.bit() != 0 {
            let mut end = after;
            let mut count = 1;
            while count < self.digit_cap {
                match self.roles.at_by::<ASCII>(text, end) {
                    Some((d, n)) if d & Role::Digit.bit() != 0 => {
                        end += n;
                        count += 1;
                    }
                    _ => break,
                }
            }
            return Some(end);
        }
        if c & Role::PunctPrefix.bit() != 0 {
            if let Some((d, n)) = self.roles.at_by::<ASCII>(text, after) {
                if d & Role::Punct.bit() != 0 {
                    let end = self
                        .roles
                        .run_end_of::<ASCII>(text, after + n, Role::Punct.bit());
                    let end = self
                        .roles
                        .run_end_of::<ASCII>(text, end, Role::PunctBreak.bit());
                    mark(end);
                    return Some(end);
                }
            }
        }
        if c & Role::Punct.bit() != 0 {
            let end = self
                .roles
                .run_end_of::<ASCII>(text, after, Role::Punct.bit());
            let end = self
                .roles
                .run_end_of::<ASCII>(text, end, Role::PunctBreak.bit());
            mark(end);
            return Some(end);
        }
        let mut end = pos;
        let mut last_break = None;
        loop {
            match self.roles.at_by::<ASCII>(text, end) {
                Some((d, n)) if d & Role::BreakSpace.bit() != 0 => {
                    if d & Role::Break.bit() != 0 {
                        last_break = Some(end);
                    }
                    end += n;
                }
                Some((d, _)) if d & Role::Break.bit() != 0 => {
                    last_break = Some(end);
                    break;
                }
                _ => break,
            }
        }
        if let Some(start) = last_break {
            return Some(
                self.roles
                    .run_end_of::<ASCII>(text, start, Role::Break.bit()),
            );
        }
        if c & Role::TrailSpace.bit() != 0 {
            let mut end = self.roles.run_end_by::<{ WordScan::SPACES }, WORDS, ASCII>(
                text,
                after,
                Role::TrailSpace.bit(),
            );
            loop {
                match self.roles.at_by::<ASCII>(text, end) {
                    Some((d, _)) if d & Role::NotTrail.bit() != 0 => {}
                    _ => return Some(end),
                }
                let shorter = previous_boundary(text, end);
                if shorter == pos {
                    break;
                }
                end = shorter;
            }
        }
        if c & Role::Space.bit() != 0 {
            return Some(self.roles.run_end_by::<{ WordScan::SPACES }, WORDS, ASCII>(
                text,
                after,
                Role::Space.bit(),
            ));
        }
        None
    }

    #[inline(always)]
    fn for_each_match<const WORDS: bool, const ASCII: bool, F: FnMut(usize, usize)>(
        &self,
        classes: &[Class],
        text: &str,
        f: &mut F,
    ) {
        // Keeps the closure inside the encoder's loop: with the word scans compiled into
        // `match_at`, the compiler's budget would leave it out of line, a call per piece.
        each_match(
            text,
            #[inline(always)]
            |pos| self.match_at::<WORDS, ASCII>(classes, text, pos),
            f,
        );
    }

    #[inline(always)]
    fn for_each_match_to_marks<F: FnMut(usize, usize)>(
        &self,
        classes: &[Class],
        text: &str,
        head: usize,
        f: &mut F,
    ) -> usize {
        let limit = Cell::new(text.len());
        let marks = Cell::new(0u32);
        let mut pos = 0;
        while pos < limit.get() {
            let end = self.match_at_marked::<true, true>(
                classes,
                text,
                pos,
                #[inline(always)]
                |end| {
                    marks.set(marks.get() + 1);
                    if marks.get() == block::MARKS
                        && end <= head
                        && block::is_broken(text.as_bytes())
                    {
                        limit.set(end);
                    }
                },
            );
            match end {
                Some(end) if end > pos => {
                    f(pos, end);
                    pos = end;
                }
                // One byte a character: the text is all ASCII.
                _ => pos += 1,
            }
        }
        pos
    }
}

#[inline(never)]
pub(super) fn clitic_match(
    classes: &[Class],
    text: &str,
    pos: usize,
    clitics: &[Vec<usize>],
) -> Option<usize> {
    'alternatives: for alternative in clitics {
        let mut p = pos;
        for &class in alternative {
            match next_char(text, p) {
                Some((d, n)) if classes[class].contains(d) => p += n,
                _ => continue 'alternatives,
            }
        }
        return Some(p);
    }
    None
}

pub(super) fn plain_class(node: &Node) -> Option<usize> {
    match node {
        Node::Class(class) => Some(*class),
        _ => None,
    }
}

pub(super) fn repeat(node: &Node, min: u32, max: u32) -> Option<usize> {
    match node {
        Node::ClassRepeat {
            class,
            min: node_min,
            max: node_max,
            possessive: false,
        } if *node_min == min && *node_max == max => Some(*class),
        _ => None,
    }
}

pub(super) fn concat(node: &Node) -> Option<&[Node]> {
    match node {
        Node::Concat(nodes) => Some(nodes),
        _ => None,
    }
}

/// The start of the character before `pos`, a character boundary past 0.
#[inline]
pub(super) fn previous_boundary(text: &str, pos: usize) -> usize {
    let mut p = pos - 1;
    while !text.is_char_boundary(p) {
        p -= 1;
    }
    p
}

fn compile(node: &Node, program: &mut Vec<Op>, firsts: &mut Vec<First>) {
    match node {
        Node::Class(class) => program.push(Op::Char(*class)),
        Node::ClassRepeat {
            class,
            min,
            max,
            possessive,
        } => program.push(Op::Run {
            class: *class,
            min: *min,
            max: *max,
            possessive: *possessive,
        }),
        Node::Repeat {
            node,
            min,
            max,
            first,
        } => match (*min, *max) {
            (_, 0) => {}
            (0, _) => {
                let split = program.len();
                let set = firsts.len();
                firsts.push(*first);
                program.push(Op::Split {
                    next: NO_NEXT,
                    first: set,
                });
                compile(node, program, firsts);
                program[split] = Op::Split {
                    next: program.len(),
                    first: set,
                };
            }
            _ => compile(node, program, firsts),
        },
        Node::Concat(nodes) => {
            for node in nodes {
                compile(node, program, firsts);
            }
        }
        Node::Alt {
            alternatives,
            firsts: sets,
        } => {
            // An alternation without its sets would compile to no ops and match empty; once per
            // pattern, so the check stays in release builds.
            assert_eq!(sets.len(), alternatives.len());
            compile_alternatives(alternatives, sets, program, firsts);
        }
        Node::NotAhead(class) => program.push(Op::NotAhead(*class)),
        Node::End => program.push(Op::End),
        Node::Start => program.push(Op::Start),
        Node::TextEnd => program.push(Op::TextEnd),
        Node::SearchStart => program.push(Op::SearchStart),
        Node::GroupsAhead {
            class,
            size,
            min,
            end,
        } => program.push(Op::GroupsAhead {
            class: *class,
            size: *size,
            min: *min,
            end: *end,
        }),
        Node::RunOfOne { class, at_least } => program.push(Op::RunOfOne {
            class: *class,
            at_least: *at_least,
        }),
        Node::NotAheadSeq {
            first,
            first_optional,
            second,
        } => program.push(Op::NotAheadSeq {
            first: *first,
            first_optional: *first_optional,
            second: *second,
        }),
        Node::UnitRun { first, second, min } => program.push(Op::UnitRun {
            first: *first,
            second: *second,
            min: *min,
        }),
        Node::JoinedRun { join, letter, mark } => program.push(Op::JoinedRun {
            join: *join,
            letter: *letter,
            mark: *mark,
        }),
        // A loose tail declines at parse (`joined_tail_loose`); a folded one is part of its run.
        Node::JoinedTail { .. } => {}
    }
}

fn compile_alternatives(
    alternatives: &[Node],
    sets: &[First],
    program: &mut Vec<Op>,
    firsts: &mut Vec<First>,
) {
    let mut jumps = Vec::new();
    lay_out_alternatives(alternatives, sets, program, firsts, &mut jumps);
    let end = program.len();
    for jump in jumps {
        program[jump] = Op::Jump(end);
    }
}

fn lay_out_alternatives(
    alternatives: &[Node],
    sets: &[First],
    program: &mut Vec<Op>,
    firsts: &mut Vec<First>,
    jumps: &mut Vec<usize>,
) {
    let run = leading_run(sets);
    let mut previous_split = None;
    let mut index = 0;
    while index < alternatives.len() {
        let split = program.len();
        if let Some(previous) = previous_split {
            if let Op::Split { first: set, .. } = program[previous] {
                program[previous] = Op::Split {
                    next: split,
                    first: set,
                };
            }
        }
        program.push(Op::Split {
            next: NO_NEXT,
            first: firsts.len(),
        });
        firsts.push(sets[index]);
        previous_split = Some(split);
        let taken = if index == 0 { run } else { 1 };
        if taken > 1 {
            lay_out_alternatives(
                &alternatives[..taken],
                &sets[..taken],
                program,
                firsts,
                jumps,
            );
        } else {
            compile(&alternatives[index], program, firsts);
        }
        index += taken;
        if index < alternatives.len() {
            jumps.push(program.len());
            program.push(Op::Jump(NO_NEXT));
        }
    }
}

fn leading_run(sets: &[First]) -> usize {
    let run = match sets.first() {
        Some(lead) if !lead.nullable => sets.iter().take_while(|set| *set == lead).count(),
        _ => 1,
    };
    if run < sets.len() {
        run
    } else {
        1
    }
}

fn choices(node: &Node) -> usize {
    match node {
        Node::Class(_)
        | Node::NotAhead(_)
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::GroupsAhead { .. }
        | Node::NotAheadSeq { .. }
        | Node::UnitRun { .. }
        | Node::JoinedTail { .. }
        | Node::JoinedRun { .. }
        | Node::RunOfOne { .. } => 0,
        Node::ClassRepeat { possessive, .. } => usize::from(!*possessive),
        Node::Repeat { node, max, .. } => {
            if *max == 0 {
                0
            } else {
                1 + choices(node)
            }
        }
        Node::Concat(nodes) => nodes.iter().map(choices).sum(),
        Node::Alt {
            alternatives,
            firsts,
        } => {
            let deepest = |nodes: &[Node]| nodes.iter().map(choices).max().unwrap_or(0);
            // The leading run stands behind a `Split` of its own
            // ([`leading_run`]): one more choice on the paths through it.
            match leading_run(firsts) {
                1 => 1 + deepest(alternatives),
                run => (2 + deepest(&alternatives[..run])).max(1 + deepest(&alternatives[run..])),
            }
        }
    }
}

pub(crate) struct Matches<'p, 't> {
    pattern: &'p Pattern,
    text: &'t str,
    pos: usize,
    /// Where the search for the next match began (the previous match's end): `\G` holds
    /// there, and the positions passed over since do not move it.
    from: usize,
    choices: [Choice; MAX_CHOICES],
    memo: RunMemo,
}

impl Iterator for Matches<'_, '_> {
    type Item = (usize, usize);

    fn next(&mut self) -> Option<(usize, usize)> {
        while self.pos < self.text.len() {
            let mut start = self.pos;
            let end = match &self.pattern.matcher {
                Matcher::Template(scanner) => {
                    scanner.match_at::<false, false>(&self.pattern.classes, self.text, start)
                }
                Matcher::Cased(scanner) => {
                    scanner.match_at::<false>(&self.pattern.classes, self.text, start)
                }
                Matcher::Program => {
                    if let Some(class) = self.pattern.opens_with {
                        let class = &self.pattern.classes[class];
                        loop {
                            let Some((c, len)) = next_char(self.text, start) else {
                                self.pos = start;
                                return None;
                            };
                            if class.contains(c) {
                                break;
                            }
                            start += len;
                        }
                    }
                    self.pattern.match_at(
                        self.text,
                        start,
                        self.from,
                        &mut self.choices,
                        &mut self.memo,
                    )
                }
            };
            match end {
                Some(end) if end > start => {
                    self.pos = end;
                    self.from = end;
                    return Some((start, end));
                }
                _ => {
                    // When the program begins with an unbounded run and this character opens it,
                    // every later start inside the run fails the same way, so the search skips past
                    // the run.
                    let (c, len) = next_char(self.text, start)?;
                    self.pos = start + len;
                    if let (
                        Matcher::Program,
                        Some(Op::Run {
                            class,
                            max: u32::MAX,
                            ..
                        }),
                    ) = (&self.pattern.matcher, self.pattern.program.first())
                    {
                        let class = &self.pattern.classes[*class];
                        if class.contains(c) {
                            while let Some((c, len)) = next_char(self.text, self.pos) {
                                if !class.contains(c) {
                                    break;
                                }
                                self.pos += len;
                            }
                        }
                    }
                }
            }
        }
        None
    }
}

/// The engine yields empty matches and `Split` cuts at them, which this matcher does not reproduce,
/// so a pattern whose root can match empty is declined.
fn can_match_empty(node: &Node) -> bool {
    match node {
        Node::Class(_) => false,
        Node::ClassRepeat { min, .. } => *min == 0,
        Node::Repeat { node, min, .. } => *min == 0 || can_match_empty(node),
        Node::Concat(nodes) => nodes.iter().all(can_match_empty),
        Node::Alt { alternatives, .. } => alternatives.iter().any(can_match_empty),
        Node::NotAhead(_)
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::NotAheadSeq { .. }
        | Node::JoinedTail { .. }
        | Node::GroupsAhead { .. } => true,
        Node::UnitRun { min, .. } => *min == 0,
        Node::RunOfOne { .. } => false,
        Node::JoinedRun { .. } => false,
    }
}

fn classes_before_space(node: &Node, classes: &[Class]) -> Vec<usize> {
    let alternatives = match node {
        Node::Alt { alternatives, .. } => alternatives.as_slice(),
        node => std::slice::from_ref(node),
    };
    let mut out = Vec::new();
    for alternative in alternatives {
        if reads_space_beyond_start(alternative, classes, true) {
            classes_of(alternative, &mut out);
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn reads_space_beyond_start(node: &Node, classes: &[Class], at_start: bool) -> bool {
    let space = |class: &usize| classes[*class].contains(' ');
    match node {
        Node::Class(class) => !at_start && space(class),
        Node::ClassRepeat { class, max, .. } => space(class) && (!at_start || *max > 1),
        Node::Repeat { node, max, .. } => {
            reads_space_beyond_start(node, classes, at_start)
                || (*max > 1 && reads_space_beyond_start(node, classes, false))
        }
        Node::Concat(nodes) => {
            let mut at_start = at_start;
            nodes.iter().any(|node| {
                let reads = reads_space_beyond_start(node, classes, at_start);
                at_start = at_start
                    && matches!(
                        node,
                        Node::NotAhead(_)
                            | Node::NotAheadSeq { .. }
                            | Node::End
                            | Node::Start
                            | Node::TextEnd
                            | Node::SearchStart
                            | Node::GroupsAhead { .. }
                    );
                reads
            })
        }
        Node::Alt { alternatives, .. } => alternatives
            .iter()
            .any(|node| reads_space_beyond_start(node, classes, at_start)),
        Node::NotAhead(_)
        | Node::NotAheadSeq { .. }
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::GroupsAhead { .. } => false,
        Node::UnitRun { first, second, .. } => space(first) || space(second),
        Node::JoinedTail { .. } | Node::JoinedRun { .. } => false,
        Node::RunOfOne { class, .. } => space(class),
    }
}

fn classes_of(node: &Node, out: &mut Vec<usize>) {
    match node {
        Node::Class(class) | Node::ClassRepeat { class, .. } | Node::RunOfOne { class, .. } => {
            out.push(*class);
        }
        Node::Repeat { node, .. } => classes_of(node, out),
        Node::Concat(nodes)
        | Node::Alt {
            alternatives: nodes,
            ..
        } => {
            nodes.iter().for_each(|node| classes_of(node, out));
        }
        Node::NotAhead(_)
        | Node::NotAheadSeq { .. }
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::GroupsAhead { .. } => {}
        Node::UnitRun { first, second, .. } => out.extend([*first, *second]),
        Node::JoinedTail { join, letter, mark } | Node::JoinedRun { join, letter, mark } => {
            out.extend([*join, *letter, *mark]);
        }
    }
}

fn joined_tail_loose(node: &Node) -> bool {
    match node {
        Node::JoinedTail { .. } => true,
        Node::Class(_)
        | Node::ClassRepeat { .. }
        | Node::NotAhead(_)
        | Node::NotAheadSeq { .. }
        | Node::UnitRun { .. }
        | Node::JoinedRun { .. }
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::GroupsAhead { .. }
        | Node::RunOfOne { .. } => false,
        Node::Repeat { node, .. } => joined_tail_loose(node),
        Node::Concat(nodes) => nodes.iter().any(joined_tail_loose),
        Node::Alt { alternatives, .. } => alternatives.iter().any(joined_tail_loose),
    }
}

fn groups_ahead_leads(node: &Node, leading: bool) -> bool {
    match node {
        Node::GroupsAhead {
            end: GroupsEnd::Word(_),
            ..
        } => leading,
        Node::Concat(nodes) => {
            let mut leading = leading;
            nodes.iter().any(|node| {
                let leads = groups_ahead_leads(node, leading);
                leading = leading && can_match_empty(node);
                leads
            })
        }
        Node::Alt { alternatives, .. } => alternatives
            .iter()
            .any(|alternative| groups_ahead_leads(alternative, leading)),
        Node::Repeat { node, .. } => groups_ahead_leads(node, leading),
        Node::Class(_)
        | Node::ClassRepeat { .. }
        | Node::NotAhead(_)
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::GroupsAhead { .. }
        | Node::NotAheadSeq { .. }
        | Node::UnitRun { .. }
        | Node::JoinedTail { .. }
        | Node::JoinedRun { .. }
        | Node::RunOfOne { .. } => false,
    }
}

fn holds(node: &Node, is: &dyn Fn(&Node) -> bool) -> bool {
    is(node)
        || match node {
            Node::Repeat { node, .. } => holds(node, is),
            Node::Concat(nodes) => nodes.iter().any(|node| holds(node, is)),
            Node::Alt { alternatives, .. } => alternatives.iter().any(|node| holds(node, is)),
            Node::Class(_)
            | Node::ClassRepeat { .. }
            | Node::NotAhead(_)
            | Node::End
            | Node::Start
            | Node::TextEnd
            | Node::SearchStart
            | Node::GroupsAhead { .. }
            | Node::NotAheadSeq { .. }
            | Node::UnitRun { .. }
            | Node::JoinedTail { .. }
            | Node::JoinedRun { .. }
            | Node::RunOfOne { .. } => false,
        }
}

fn holds_word_boundary(node: &Node) -> bool {
    holds(node, &|node| {
        matches!(
            node,
            Node::GroupsAhead {
                end: GroupsEnd::Word(_),
                ..
            }
        )
    })
}

fn holds_end(node: &Node) -> bool {
    holds(node, &|node| matches!(node, Node::End))
}

fn holds_anchor(node: &Node) -> bool {
    holds(node, &|node| {
        matches!(
            node,
            Node::Start
                | Node::TextEnd
                | Node::SearchStart
                | Node::GroupsAhead {
                    end: GroupsEnd::Text,
                    ..
                }
        )
    })
}

/// Elsewhere than at the end of a top-level alternative, the engine's greedy backreference could
/// give characters back to what follows, which the run never does, so it declines.
fn misplaced_run(node: &Node, last: bool) -> bool {
    match node {
        Node::RunOfOne { .. } => !last,
        Node::Concat(nodes) => nodes
            .iter()
            .enumerate()
            .any(|(i, node)| misplaced_run(node, last && i + 1 == nodes.len())),
        Node::Alt { alternatives, .. } => alternatives
            .iter()
            .any(|alternative| misplaced_run(alternative, last)),
        Node::Repeat { node, .. } => misplaced_run(node, false),
        Node::Class(_)
        | Node::ClassRepeat { .. }
        | Node::NotAhead(_)
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::NotAheadSeq { .. }
        | Node::UnitRun { .. }
        | Node::GroupsAhead { .. }
        | Node::JoinedTail { .. }
        | Node::JoinedRun { .. } => false,
    }
}

#[derive(Clone, Copy)]
enum Follow<'a> {
    Nothing,
    Lookahead(&'a Node),
    Other,
}

fn unit_run_misplaced(node: &Node, classes: &[Class], follow: Follow<'_>) -> bool {
    match node {
        // Anywhere but as a unit run's lookahead it could read past a pool unit's end, where the
        // whole text reads on.
        Node::NotAheadSeq { .. } => true,
        Node::UnitRun { first, second, .. } => match follow {
            Follow::Nothing => false,
            Follow::Lookahead(Node::NotAhead(class)) => {
                !classes[*class].same_set(&classes[*second])
            }
            Follow::Lookahead(Node::NotAheadSeq {
                first: ahead_first,
                second: ahead_second,
                ..
            }) => {
                !(classes[*ahead_first].same_set(&classes[*first])
                    && classes[*ahead_second].same_set(&classes[*second]))
            }
            Follow::Lookahead(_) | Follow::Other => true,
        },
        Node::JoinedRun { .. } => !matches!(follow, Follow::Nothing),
        Node::Concat(nodes) => nodes.iter().enumerate().any(|(i, node)| {
            if matches!(node, Node::NotAheadSeq { .. })
                && i > 0
                && matches!(nodes[i - 1], Node::UnitRun { .. })
            {
                return false;
            }
            let rest = &nodes[i + 1..];
            let next = match (rest, follow) {
                ([], follow) => follow,
                ([lookahead @ (Node::NotAhead(_) | Node::NotAheadSeq { .. })], Follow::Nothing) => {
                    Follow::Lookahead(lookahead)
                }
                _ => Follow::Other,
            };
            unit_run_misplaced(node, classes, next)
        }),
        Node::Alt { alternatives, .. } => alternatives
            .iter()
            .any(|alternative| unit_run_misplaced(alternative, classes, follow)),
        Node::Repeat { node, .. } => unit_run_misplaced(node, classes, Follow::Other),
        Node::Class(_)
        | Node::ClassRepeat { .. }
        | Node::NotAhead(_)
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::RunOfOne { .. }
        | Node::GroupsAhead { .. }
        | Node::JoinedTail { .. } => false,
    }
}

fn first_sets(node: &mut Node, classes: &[Class]) -> First {
    match node {
        Node::Class(class) => classes[*class].first(),
        Node::ClassRepeat { class, min, .. } => First {
            nullable: *min == 0,
            ..classes[*class].first()
        },
        Node::Repeat {
            node, min, first, ..
        } => {
            *first = first_sets(node, classes);
            First {
                nullable: *min == 0 || first.nullable,
                ..*first
            }
        }
        Node::Concat(nodes) => {
            let mut first = First {
                nullable: true,
                ..First::default()
            };
            for node in nodes {
                let next = first_sets(node, classes);
                first = first.then(next);
            }
            first
        }
        Node::Alt {
            alternatives,
            firsts,
        } => {
            *firsts = alternatives
                .iter_mut()
                .map(|alternative| first_sets(alternative, classes))
                .collect();
            firsts
                .iter()
                .fold(First::default(), |all, first| all.or(*first))
        }
        Node::NotAhead(_)
        | Node::End
        | Node::Start
        | Node::TextEnd
        | Node::SearchStart
        | Node::NotAheadSeq { .. }
        | Node::GroupsAhead { .. } => First {
            nullable: true,
            ..First::default()
        },
        Node::UnitRun { first, second, min } => First {
            nullable: *min == 0,
            ..classes[*first].first().or(classes[*second].first())
        },
        Node::RunOfOne { class, .. } => classes[*class].first(),
        Node::JoinedTail { join, .. } => First {
            nullable: true,
            ..classes[*join].first()
        },
        Node::JoinedRun { letter, .. } => classes[*letter].first(),
    }
}

#[inline(always)]
pub(super) fn each_match<M, F>(text: &str, mut match_at: M, f: &mut F)
where
    M: FnMut(usize) -> Option<usize>,
    F: FnMut(usize, usize),
{
    let mut pos = 0;
    while pos < text.len() {
        match match_at(pos) {
            Some(end) if end > pos => {
                f(pos, end);
                pos = end;
            }
            _ => {
                let Some((_, len)) = next_char(text, pos) else {
                    return;
                };
                pos += len;
            }
        }
    }
}

#[inline(always)]
pub(super) fn each_match_by_blocks<P, M, F>(text: &str, mut pass: P, mut match_at: M, f: &mut F)
where
    P: FnMut(usize, &mut F) -> usize,
    M: FnMut(usize) -> Option<usize>,
    F: FnMut(usize, usize),
{
    let mut pos = 0;
    let mut walk = 2 * block::BLOCK;
    while pos < text.len() {
        let open = pass(pos, f);
        walk = if open > pos {
            2 * block::BLOCK
        } else {
            (2 * walk).min(block::MAX_WALK)
        };
        let until = open + walk;
        pos = open;
        while pos < text.len() && pos < until {
            match match_at(pos) {
                Some(end) if end > pos => {
                    f(pos, end);
                    pos = end;
                }
                _ => {
                    let Some((_, len)) = next_char(text, pos) else {
                        return;
                    };
                    pos += len;
                }
            }
        }
    }
}

#[inline]
pub(super) fn next_char(text: &str, pos: usize) -> Option<(char, usize)> {
    let byte = *text.as_bytes().get(pos)?;
    if byte < 0x80 {
        return Some((byte as char, 1));
    }
    let c = text[pos..].chars().next()?;
    Some((c, c.len_utf8()))
}

impl Parser<'_> {
    fn add_class(&mut self, class: Class) -> usize {
        self.classes.push(class.finish());
        self.classes.len() - 1
    }

    fn ascii_letters(&self, class: usize) -> Vec<char> {
        let class = &self.classes[class];
        ('a'..='z')
            .filter(|&letter| class.contains(letter) || class.contains(letter.to_ascii_uppercase()))
            .collect()
    }

    fn parse_alternation(&mut self) -> Option<Node> {
        let mut alternatives = vec![self.parse_concat()?];
        while self.chars.peek() == Some(&'|') {
            self.chars.next();
            alternatives.push(self.parse_concat()?);
        }
        Some(if alternatives.len() == 1 {
            alternatives.pop()?
        } else {
            Node::Alt {
                alternatives,
                firsts: Vec::new(),
            }
        })
    }

    fn parse_concat(&mut self) -> Option<Node> {
        let mut nodes = Vec::new();
        let mut previous_letters: Vec<char> = Vec::new();
        while let Some(&c) = self.chars.peek() {
            if c == '|' || c == ')' {
                break;
            }
            nodes.push(self.parse_quantified()?);
            let letters = match nodes.last() {
                Some(Node::Class(class)) if self.case_insensitive => self.ascii_letters(*class),
                _ => Vec::new(),
            };
            let folds_as_one = previous_letters.iter().any(|&first| {
                letters
                    .iter()
                    .any(|&second| MULTI_CHARACTER_FOLDS.contains(&[first, second]))
            });
            if folds_as_one {
                return None;
            }
            previous_letters = letters;
        }
        Some(if nodes.len() == 1 {
            nodes.pop()?
        } else {
            Node::Concat(nodes)
        })
    }

    fn parse_quantified(&mut self) -> Option<Node> {
        let atom = self.parse_atom()?;
        let (min, max) = match self.chars.peek() {
            Some('?') => (0, 1),
            Some('*') => (0, u32::MAX),
            Some('+') => (1, u32::MAX),
            Some('{') => {
                self.chars.next();
                let min = self.parse_number()?;
                let max = match self.chars.next()? {
                    '}' => min,
                    ',' => {
                        if self.chars.peek() == Some(&'}') {
                            u32::MAX
                        } else {
                            self.parse_number()?
                        }
                    }
                    _ => return None,
                };
                if max != min && self.chars.next()? != '}' {
                    return None;
                }
                if min > max {
                    return None;
                }
                return self.quantified(atom, min, max, true);
            }
            _ => return Some(atom),
        };
        self.chars.next();
        self.quantified(atom, min, max, false)
    }

    fn quantified(&mut self, atom: Node, min: u32, max: u32, interval: bool) -> Option<Node> {
        // After an interval the engine reads a `+` as a second quantifier (a repeat of the
        // interval), not as the possessive mark: declined.
        let possessive = match self.chars.peek() {
            Some('?') => return None,
            Some('+') if interval => return None,
            Some('+') => {
                self.chars.next();
                true
            }
            _ => false,
        };
        Some(match atom {
            Node::Class(class) => Node::ClassRepeat {
                class,
                min,
                max,
                possessive,
            },
            Node::NotAhead(_)
            | Node::End
            | Node::Start
            | Node::TextEnd
            | Node::SearchStart
            | Node::GroupsAhead { .. }
            | Node::NotAheadSeq { .. }
            | Node::UnitRun { .. }
            | Node::JoinedTail { .. }
            | Node::JoinedRun { .. }
            | Node::RunOfOne { .. } => return None,
            _ if possessive => return None,
            Node::Concat(ref nodes) if min >= 1 && max == u32::MAX => {
                match (Self::unit_of(nodes), self.joined_run_of(nodes)) {
                    (Some((first, second)), _) => Node::UnitRun { first, second, min },
                    (None, Some((join, letter, mark))) if min == 1 => {
                        Node::JoinedRun { join, letter, mark }
                    }
                    _ => return None,
                }
            }
            Node::Concat(ref nodes) if min == 0 && max == u32::MAX => {
                match Self::joined_tail_of(nodes) {
                    Some((join, letter, mark)) => Node::JoinedTail { join, letter, mark },
                    None => return None,
                }
            }
            _ if max > 1 => return None,
            node => Node::Repeat {
                node: Box::new(node),
                min,
                max,
                first: First::default(),
            },
        })
    }

    fn parse_number(&mut self) -> Option<u32> {
        let mut digits = String::new();
        while let Some(&c) = self.chars.peek() {
            if c.is_ascii_digit() {
                digits.push(c);
                self.chars.next();
            } else {
                break;
            }
        }
        digits.parse().ok()
    }

    fn parse_atom(&mut self) -> Option<Node> {
        let c = self.chars.next()?;
        if self.case_insensitive && (c == '\\' || !c.is_ascii()) {
            return None;
        }
        match c {
            '(' => self.parse_group(),
            '[' => {
                let class = self.parse_class_body()?;
                let class = if self.case_insensitive {
                    folded_letters(class)?
                } else {
                    class
                };
                Some(Node::Class(self.add_class(class)))
            }
            '\\' => {
                if let Some(anchor) = match self.chars.peek() {
                    Some('A') => Some(Node::Start),
                    Some('z') => Some(Node::TextEnd),
                    Some('G') => Some(Node::SearchStart),
                    _ => None,
                } {
                    if self.case_insensitive {
                        return None;
                    }
                    self.chars.next();
                    return Some(anchor);
                }
                let class = self.parse_escape_as_class()?;
                Some(Node::Class(self.add_class(class)))
            }
            '$' => Some(Node::End),
            '.' | '^' | '*' | '+' | '?' | '{' | '}' | ')' | '|' | ']' => None,
            literal => Some(Node::Class(self.literal_class(literal))),
        }
    }

    fn parse_group(&mut self) -> Option<Node> {
        let first = self.chars.next()?;
        if first != '?' {
            return self.parse_repeated_character(first);
        }
        match self.chars.next()? {
            ':' => {
                let inner = self.parse_alternation()?;
                if self.chars.next()? != ')' {
                    return None;
                }
                Some(self.single_characters(inner))
            }
            'i' => {
                if self.chars.next()? != ':' {
                    return None;
                }
                let was = std::mem::replace(&mut self.case_insensitive, true);
                let inner = self.parse_alternation();
                self.case_insensitive = was;
                let inner = inner?;
                (self.chars.next()? == ')').then_some(inner)
            }
            '!' => {
                if self.case_insensitive {
                    return None;
                }
                let class = match self.chars.next()? {
                    '\\' => self.parse_escape_as_class()?,
                    '[' => self.parse_class_body()?,
                    _ => return None,
                };
                let first_optional = self.chars.peek() == Some(&'?');
                if first_optional {
                    self.chars.next();
                }
                let next = self.chars.next()?;
                if next == ')' {
                    if first_optional {
                        return None;
                    }
                    let class = self.add_class(class);
                    return Some(Node::NotAhead(class));
                }
                let second = match next {
                    '\\' => self.parse_escape_as_class()?,
                    '[' => self.parse_class_body()?,
                    _ => return None,
                };
                if self.chars.next()? != ')' {
                    return None;
                }
                let first = self.add_class(class);
                let second = self.add_class(second);
                Some(Node::NotAheadSeq {
                    first,
                    first_optional,
                    second,
                })
            }
            '=' => self.parse_groups_ahead(),
            _ => None,
        }
    }

    fn parse_groups_ahead(&mut self) -> Option<Node> {
        if self.case_insensitive {
            return None;
        }
        let grouped = self.chars.peek() == Some(&'(');
        if grouped {
            self.chars.next();
            if self.chars.next()? != '?' || !matches!(self.chars.next()?, ':' | '>') {
                return None;
            }
        }
        let categories = self.number_escape()?;
        if self.chars.next()? != '{' {
            return None;
        }
        let size = self.parse_number().filter(|&size| size > 0)?;
        if self.chars.next()? != '}' {
            return None;
        }
        if grouped && self.chars.next()? != ')' {
            return None;
        }
        let min = match self.chars.next()? {
            '*' if grouped => 0,
            '+' => {
                if !grouped {
                    self.bare_interval_repeat = true;
                }
                1
            }
            _ => return None,
        };
        let end = match self.chars.next()? {
            '\\' => match self.chars.next()? {
                // The boundary never falls inside a run of decimal digits, but inside a run of the
                // numbers it would, so that pair declines.
                'b' if categories == CAT_DIGIT => GroupsEnd::Word(self.word_class()),
                'z' => GroupsEnd::Text,
                _ => return None,
            },
            '(' => {
                if self.chars.next()? != '?' {
                    return None;
                }
                match self.chars.next()? {
                    ':' => {
                        if self.chars.next()? != '\\'
                            || self.chars.next()? != 'P'
                            || self.parse_property()? != categories
                        {
                            return None;
                        }
                        for expected in ['|', '$', ')'] {
                            if self.chars.next()? != expected {
                                return None;
                            }
                        }
                    }
                    '!' => {
                        if self.number_escape()? != categories || self.chars.next()? != ')' {
                            return None;
                        }
                    }
                    _ => return None,
                }
                GroupsEnd::Run
            }
            _ => return None,
        };
        if self.chars.next()? != ')' {
            return None;
        }
        let class = self.run_class(categories);
        Some(Node::GroupsAhead {
            class,
            size,
            min,
            end,
        })
    }

    fn number_escape(&mut self) -> Option<u16> {
        if self.chars.next()? != '\\' {
            return None;
        }
        match self.chars.next()? {
            'd' => Some(CAT_DIGIT),
            'p' => match self.parse_property()? {
                categories @ (CAT_DIGIT | CAT_NUMBER) => Some(categories),
                _ => None,
            },
            _ => None,
        }
    }

    fn run_class(&mut self, categories: u16) -> usize {
        if let Some(&(_, class)) = self.groups_ahead.iter().find(|(c, _)| *c == categories) {
            return class;
        }
        let class = self.add_class(Class {
            categories,
            ..Class::default()
        });
        self.groups_ahead.push((categories, class));
        class
    }

    fn word_class(&mut self) -> usize {
        if let Some(class) = self.word {
            return class;
        }
        let class = self.add_class(Class {
            categories: CAT_WORD,
            ..Class::default()
        });
        self.word = Some(class);
        class
    }

    fn parse_repeated_character(&mut self, first: char) -> Option<Node> {
        if self.case_insensitive {
            return None;
        }
        // A second group's `\1` reads the first one, unset in another alternative, where the
        // engine's `\1*` then matches nothing: one group per pattern.
        if std::mem::replace(&mut self.captured, true) {
            return None;
        }
        let class = match first {
            '\\' => self.parse_escape_as_class()?,
            '[' => self.parse_class_body()?,
            _ => return None,
        };
        if self.chars.next()? != ')' || self.chars.next()? != '\\' || self.chars.next()? != '1' {
            return None;
        }
        let at_least = match self.chars.next()? {
            '*' => 1,
            '+' => 2,
            _ => return None,
        };
        let class = self.add_class(class);
        Some(Node::RunOfOne { class, at_least })
    }

    fn unit_of(nodes: &[Node]) -> Option<(usize, usize)> {
        match nodes {
            [Node::ClassRepeat {
                class: first,
                min: 0,
                max: 1,
                possessive: false,
            }, Node::Class(second)] => Some((*first, *second)),
            _ => None,
        }
    }

    fn joined_tail_of(nodes: &[Node]) -> Option<(usize, usize, usize)> {
        match nodes {
            [Node::Class(join), Node::Class(letter), Node::ClassRepeat {
                class: mark,
                min: 0,
                max: u32::MAX,
                possessive: false,
            }] => Some((*join, *letter, *mark)),
            _ => None,
        }
    }

    /// Neither class may hold the space: the thread pool checks a cut by running the stages from a
    /// space, and a space in a class would leave no safe window start. The join is one code point
    /// in neither class, which keeps the engine's greedy path through the run the longest run.
    fn joined_run_of(&self, nodes: &[Node]) -> Option<(usize, usize, usize)> {
        let [Node::Class(letter), Node::ClassRepeat {
            class: mark,
            min: 0,
            max: u32::MAX,
            possessive: false,
        }, Node::JoinedTail {
            join,
            letter: tail_letter,
            mark: tail_mark,
        }] = nodes
        else {
            return None;
        };
        let (letter, mark, join) = (*letter, *mark, *join);
        let (letters, marks, joins) = (
            &self.classes[letter],
            &self.classes[mark],
            &self.classes[join],
        );
        let same = self.classes[*tail_letter].same_set(letters)
            && self.classes[*tail_mark].same_set(marks);
        let joined_by_one = joins
            .single_code_point()
            .is_some_and(|c| !letters.contains(c) && !marks.contains(c));
        let no_space = !letters.contains(' ') && !marks.contains(' ');
        (same && joined_by_one && no_space).then_some((join, letter, mark))
    }

    fn single_characters(&mut self, inner: Node) -> Node {
        let Node::Alt { alternatives, .. } = &inner else {
            return inner;
        };
        // The alternatives' classes are the last ones added, in order; the union takes their place.
        let Some(first) = self.classes.len().checked_sub(alternatives.len()) else {
            return inner;
        };
        if self.case_insensitive {
            return inner;
        }
        for (i, alternative) in alternatives.iter().enumerate() {
            match alternative {
                Node::Class(index)
                    if *index == first + i
                        && !self.classes[*index].negated
                        && self.classes[*index].without == 0 => {}
                _ => return inner,
            }
        }
        let mut class = Class::default();
        for member in &self.classes[first..] {
            class.categories |= member.categories;
            class.ranges.extend_from_slice(&member.ranges);
        }
        self.classes.truncate(first);
        Node::Class(self.add_class(class))
    }

    fn literal_class(&mut self, c: char) -> usize {
        let mut class = Class::default();
        if self.case_insensitive && c.is_ascii_alphabetic() {
            fold_letter(&mut class, c);
        } else {
            class.ranges.push((u32::from(c), u32::from(c)));
        }
        self.add_class(class)
    }

    fn code_point(&mut self) -> Option<char> {
        let mut code = 0;
        for _ in 0..4 {
            code = (code << 4) | self.chars.next()?.to_digit(16)?;
        }
        char::from_u32(code)
    }

    fn parse_escape_as_class(&mut self) -> Option<Class> {
        let mut class = Class::default();
        match self.chars.next()? {
            'p' => class.categories |= self.parse_property()?,
            'P' => {
                class.categories |= self.parse_property()?;
                class.negated = true;
            }
            'd' => class.categories |= CAT_DIGIT,
            's' => class.categories |= CAT_SPACE,
            'S' => {
                class.categories |= CAT_SPACE;
                class.negated = true;
            }
            'u' => {
                let c = self.code_point()?;
                class.ranges.push((u32::from(c), u32::from(c)));
            }
            other => {
                let c = escaped_literal(other)?;
                class.ranges.push((u32::from(c), u32::from(c)));
            }
        }
        Some(class)
    }

    fn parse_property(&mut self) -> Option<u16> {
        if self.chars.next()? != '{' {
            return None;
        }
        let mut name = String::new();
        loop {
            match self.chars.next()? {
                '}' => break,
                c => name.push(c),
            }
        }
        Some(match name.as_str() {
            "L" => CAT_LETTER,
            "M" => CAT_MARK,
            "N" => CAT_NUMBER,
            "P" => CAT_PUNCTUATION,
            "S" => CAT_SYMBOL,
            "Lu" => CAT_UPPERCASE,
            "Ll" => CAT_LOWERCASE,
            "Lt" => CAT_TITLECASE,
            "Lm" => CAT_MODIFIER_LETTER,
            "Lo" => CAT_OTHER_LETTER,
            "Nd" => CAT_DIGIT,
            "Han" => CAT_HAN,
            _ => return None,
        })
    }

    fn parse_subtracted_properties(&mut self) -> Option<u16> {
        if self.chars.next()? != '[' || self.chars.next()? != '^' {
            return None;
        }
        let mut categories = 0;
        loop {
            match self.chars.next()? {
                ']' if categories != 0 => return Some(categories),
                '\\' if self.chars.next()? == 'p' => categories |= self.parse_property()?,
                _ => return None,
            }
        }
    }

    fn parse_class_body(&mut self) -> Option<Class> {
        let mut class = Class::default();
        if self.chars.peek() == Some(&'^') {
            self.chars.next();
            class.negated = true;
        }
        let mut first = true;
        loop {
            let c = self.chars.next()?;
            let item = match c {
                ']' if !first => break,
                '\\' => match self.chars.next()? {
                    'p' => {
                        class.categories |= self.parse_property()?;
                        first = false;
                        continue;
                    }
                    'd' => {
                        class.categories |= CAT_DIGIT;
                        first = false;
                        continue;
                    }
                    's' => {
                        class.categories |= CAT_SPACE;
                        first = false;
                        continue;
                    }
                    'P' | 'S' | 'D' | 'w' | 'W' | 'h' | 'H' => return None,
                    'u' => self.code_point()?,
                    other => escaped_literal(other)?,
                },
                '&' if self.chars.peek() == Some(&'&') => {
                    if first {
                        return None;
                    }
                    self.chars.next();
                    class.without = self.parse_subtracted_properties()?;
                    if self.chars.next()? != ']' {
                        return None;
                    }
                    break;
                }
                '[' => return None,
                literal => literal,
            };
            first = false;
            if self.chars.peek() == Some(&'-') {
                self.chars.next();
                match self.chars.peek() {
                    Some(&']') => {
                        class.ranges.push((u32::from(item), u32::from(item)));
                        class.ranges.push((u32::from('-'), u32::from('-')));
                        continue;
                    }
                    Some(&'\\') => {
                        self.chars.next();
                        let end = match self.chars.next()? {
                            'p' | 's' | 'P' | 'S' => return None,
                            'u' => self.code_point()?,
                            other => escaped_literal(other)?,
                        };
                        if end < item {
                            return None;
                        }
                        class.ranges.push((u32::from(item), u32::from(end)));
                    }
                    Some(_) => {
                        let end = self.chars.next()?;
                        if end == '[' || end < item {
                            return None;
                        }
                        class.ranges.push((u32::from(item), u32::from(end)));
                    }
                    None => return None,
                }
            } else {
                class.ranges.push((u32::from(item), u32::from(item)));
            }
        }
        Some(class)
    }
}

fn escaped_literal(c: char) -> Option<char> {
    Some(match c {
        'r' => '\r',
        'n' => '\n',
        't' => '\t',
        'f' => '\x0C',
        'v' => '\x0B',
        'e' => '\x1B',
        'a' => '\x07',
        c if !c.is_alphanumeric() => c,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use rustc_hash::FxHashMap;
    use tiktoken_rs::CoreBPE;
    use tokenizers::utils::SysRegex;

    use super::{super::tests::pseudo_random, *};

    const GPT2: &str =
        r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
    const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const CL100K: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const TWO_DIGITS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const ANY_DIGITS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}+| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const DIGITS: &str = r"\p{N}{1,3}";
    const CJK: &str = "[一-龥぀-ゟ゠-ヿ]+";
    const DEEPSEEK: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
    const CASED: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const TEKKEN: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    const CASED_ONE_DIGIT: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    const KIMI: &str = r"[\p{Han}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    const POSSESSIVE_CLITIC_CLASS: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";
    const CLITIC_CLASS: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s";
    const JOINED_LETTERS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\u200C|\u200D)+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    const PUNCTUATION_RUNS: &str = r#"[\(\)\[\]\{\}]|([!"\#\$%\&'\*\+,\-\./:;<=>\?\\\^_`\|\~])\1*"#;

    const LINE_BREAK_RUNS: &str = r"(?:\r?\n)+(?!\r?\n)";

    const JOINED_LETTER_RUNS: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";

    const OVERLAPPING_JOINED_RUNS: &str =
        r"(?:\p{L}\p{Lu}*(?: \p{L}\p{Lu}*)*)+|(?:\p{N}\p{Han}*(?:-\p{N}\p{Han}*)*)+|\s+";

    const PATTERNS: [&str; 28] = [
        GPT2,
        QWEN2,
        QWEN35,
        CL100K,
        TWO_DIGITS,
        ANY_DIGITS,
        DIGITS,
        CJK,
        DEEPSEEK,
        CASED,
        TEKKEN,
        CASED_ONE_DIGIT,
        KIMI,
        POSSESSIVE_CLITIC_CLASS,
        CLITIC_CLASS,
        JOINED_LETTERS,
        END_SPACES,
        END_LETTERS,
        END_GROUP,
        DIGIT_GROUPS,
        PUNCTUATION_RUNS,
        WIDE_DIGIT_GROUPS,
        DIGIT_GROUP_HEAD,
        DIGIT_GROUPS_FROM_THE_START,
        LINE_BREAK_RUNS,
        NUMBER_GROUPS,
        JOINED_LETTER_RUNS,
        OVERLAPPING_JOINED_RUNS,
    ];

    const END_SPACES: &str = r"\s+$";
    const END_LETTERS: &str = r"[a-z]+$|[a-z]+";
    const END_GROUP: &str = r" ?(?:ab|b)$| ?[a-z]+";
    const DIGIT_GROUPS: &str = r"\d{1,3}(?=(?:\d{3})*\b)";
    const WIDE_DIGIT_GROUPS: &str = r"\p{Nd}{1,510}(?=(?>\p{Nd}{510})*(?:\P{Nd}|$))|\G\p{Nd}{510}";
    const DIGIT_GROUP_HEAD: &str = r"\A\p{Nd}{1,2}(?=\p{Nd}{3}+\z)";
    const DIGIT_GROUPS_FROM_THE_START: &str = r"\A\p{Nd}{3}|\G\p{Nd}{3}";

    const NUMBER_GROUPS: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    const POOL: &[char] = &[
        'a',
        'b',
        'e',
        'd',
        'l',
        'm',
        'r',
        's',
        't',
        'v',
        'A',
        'E',
        'L',
        'S',
        'T',
        'Z',
        'ſ',
        'ß',
        'é',
        'Ö',
        'ǅ',
        'ʰ',
        'ª',
        '0',
        '1',
        '9',
        '٣',
        '๒',
        '²',
        '½',
        ' ',
        '\t',
        '\n',
        '\r',
        '\u{0B}',
        '\u{0C}',
        '\u{85}',
        '\u{A0}',
        '\u{2003}',
        '\u{2028}',
        '\u{3000}',
        '\'',
        '"',
        ',',
        '.',
        '-',
        '/',
        '_',
        '~',
        '[',
        ']',
        '\\',
        '^',
        '`',
        '{',
        '|',
        '}',
        '@',
        '#',
        '$',
        '%',
        '&',
        '*',
        '+',
        ':',
        ';',
        '<',
        '=',
        '>',
        '?',
        '!',
        '(',
        ')',
        '€',
        '©',
        '→',
        '\u{301}',
        '\u{93E}',
        '\u{E31}',
        '\u{E48}',
        '\u{9BE}',
        '\u{C4D}',
        'ก',
        'ข',
        'ा',
        'क',
        'ب',
        'я',
        'Я',
        'α',
        'Ω',
        '中',
        '文',
        '龥',
        '々',
        '〇',
        '〡',
        '⺀',
        '𠀀',
        '𮯰',
        'あ',
        'ん',
        'ア',
        'ー',
        '한',
        '😀',
        '👍',
        '\u{1F3FD}',
        '\u{200D}',
        '\u{FE0F}',
        '\u{FFFD}',
        '\u{0}',
        '\u{7F}',
        '\u{AD}',
        '\u{1F}',
    ];

    fn oracle_matches(pattern: &str, text: &str) -> Vec<(usize, usize)> {
        let re = SysRegex::new(pattern).expect("the engine compiles the pattern");
        re.find_iter(text).collect()
    }

    fn random_text(state: &mut u64, len: usize) -> String {
        (0..len)
            .map(|_| POOL[(pseudo_random(state) % POOL.len() as u64) as usize])
            .collect()
    }

    #[test]
    fn every_known_pattern_parses() {
        for pattern in PATTERNS {
            assert!(Pattern::parse(pattern).is_some(), "{pattern}");
        }
    }

    fn split_chain(pattern: &Pattern, mut pc: usize) -> Vec<First> {
        let mut sets = Vec::new();
        loop {
            let Op::Split { next, first } = pattern.program[pc] else {
                panic!("op {pc} is not a split: {:?}", pattern.program[pc]);
            };
            sets.push(pattern.firsts[first]);
            if next == NO_NEXT {
                return sets;
            }
            pc = next;
        }
    }

    #[test]
    fn alternatives_know_the_characters_a_match_of_theirs_can_begin_with() {
        let parsed = Pattern::parse(QWEN2).expect("parses");
        let firsts = split_chain(&parsed, 0);
        assert_eq!(firsts.len(), 7);
        let starts = |c: char| -> Vec<usize> {
            firsts
                .iter()
                .enumerate()
                .filter(|(_, first)| first.may_start(c))
                .map(|(index, _)| index)
                .collect()
        };
        assert_eq!(starts('\''), vec![0, 1, 3]);
        assert_eq!(starts('a'), vec![1]);
        assert_eq!(starts('7'), vec![2]);
        assert_eq!(starts(','), vec![1, 3]);
        assert_eq!(starts(' '), vec![1, 3, 4, 5, 6]);
        assert_eq!(starts('\n'), vec![4, 5, 6]);
        assert!(starts('\u{E9}').contains(&1));
        assert!(!starts('\u{E9}').contains(&0));
        let clitics = split_chain(&parsed, 1);
        assert_eq!(clitics.len(), 7);
        assert!(clitics
            .iter()
            .all(|first| first.may_start('\'') && !first.may_start('s')));
        assert!(matches!(parsed.program.last(), Some(Op::Match)));
    }

    #[test]
    fn leading_alternatives_with_one_first_set_stand_behind_one_choice() {
        let chain =
            |pattern: &str, pc: usize| split_chain(&Pattern::parse(pattern).expect("parses"), pc);
        let root = chain(GPT2, 0);
        assert_eq!(root.len(), 6);
        assert!(root[0].may_start('\'') && !root[0].may_start('s') && !root[0].may_start(' '));
        let clitics = chain(GPT2, 1);
        assert_eq!(clitics.len(), 7);
        assert!(clitics.iter().all(|first| *first == root[0]));
        assert_eq!(chain("ab|ac|[0-9]+", 0).len(), 2);
        assert_eq!(chain("ab|ac|[0-9]+", 1).len(), 2);
        assert_eq!(chain(END_LETTERS, 0).len(), 2);
        assert_eq!(chain("ab|[0-9]+|ac|\u{E9}+", 0).len(), 4);
        assert_eq!(chain("[0-9]+|ab|ac|x", 0).len(), 4);
        let parsed = Pattern::parse("ab|ac|[0-9]+").expect("parses");
        for op in &parsed.program {
            if let Op::Jump(target) = op {
                assert!(!matches!(parsed.program[*target], Op::Jump(_)));
            }
        }
        let at_limit = |optionals: usize| {
            let run = "a?".repeat(optionals);
            format!("a{run}b|a{run}c|d")
        };
        let parsed = Pattern::parse(&at_limit(MAX_CHOICES - 2)).expect("parses");
        let text = "a".repeat(MAX_CHOICES - 1) + "b";
        assert_eq!(
            parsed.find_iter(&text).collect::<Vec<_>>(),
            vec![(0, text.len())]
        );
        assert!(Pattern::parse(&at_limit(MAX_CHOICES - 1)).is_none());

        const ALPHABET: [char; 12] = [
            'a', 'b', 'c', 'd', 's', 't', '\'', ' ', '7', '!', '\n', '\u{E9}',
        ];
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for pattern in [
            GPT2,
            "ab|ac|[0-9]+",
            "a+b|a+c|[a-d]+|'",
            "'s|'t|'[a-d]+|[a-z ]+|'",
            "ab|ab?c|a|[b-d]+",
            "ab|[0-9]+|ac|\u{E9}+",
        ] {
            let parsed = Pattern::parse(pattern).expect("parses").program_only();
            for round in 0..400 {
                let text: String = (0..1 + round % 24)
                    .map(|_| ALPHABET[(pseudo_random(&mut state) % ALPHABET.len() as u64) as usize])
                    .collect();
                assert_eq!(
                    parsed.find_iter(&text).collect::<Vec<_>>(),
                    oracle_matches(pattern, &text),
                    "pattern {pattern:?} text {text:?}"
                );
            }
        }
    }

    #[test]
    fn the_lookahead_text_end_is_an_anchor() {
        for (pattern, anchored) in [
            (r"\p{Nd}{1,2}(?=\p{Nd}{3}+\z)", true),
            (r"\d(?=\d{3}+\z)|[a-z]+|\s", true),
            (DIGIT_GROUP_HEAD, true),
            (DIGIT_GROUPS_FROM_THE_START, true),
            (WIDE_DIGIT_GROUPS, true),
            (r"\d{1,3}(?=(?:\d{3})*\b)|[a-z]+|\s", false),
            (GPT2, false),
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert_eq!(parsed.anchored(), anchored, "{pattern}");
        }
    }

    #[test]
    fn the_classes_read_before_a_space_inside_a_match() {
        const JOINED: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";
        const DIGIT_SPACE: &str = r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}+ ?| ?\p{L}+|\s+";
        const PUNCT_SPACE: &str =
            r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|[^\s\p{L}\p{N}]+ ?| ?\p{L}+|\s+";
        const PREFIX: &str = r"x (?:ab*(?: ab*)*)+| a[ a]{998}| (?:ab*(?: ab*)*)+";
        const START_ONLY: &str = r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+| \p{L}";
        const DIGIT_OPT_SPACE: &str = r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+| ?\p{L}+|\p{N}? |\s+";
        const PREFIX_OPT: &str = r" [ ac]{999}|x? a+|(?:ab*(?: ab*)*)+";
        for (pattern, before, reads) in [
            (JOINED, ' ', true),
            (JOINED, '\t', true),
            (JOINED, 'a', false),
            (JOINED, '1', false),
            (JOINED, ',', false),
            (DIGIT_SPACE, '1', true),
            (DIGIT_SPACE, ' ', true),
            (DIGIT_SPACE, 'a', false),
            (DIGIT_SPACE, ',', false),
            (PUNCT_SPACE, ',', true),
            (PUNCT_SPACE, '1', false),
            (PUNCT_SPACE, 'a', false),
            (PREFIX, 'x', true),
            (PREFIX, 'a', true),
            (PREFIX, 'z', false),
            (START_ONLY, ' ', false),
            (START_ONLY, 'a', false),
            (DIGIT_OPT_SPACE, '1', true),
            (DIGIT_OPT_SPACE, 'a', false),
            (PREFIX_OPT, 'x', true),
            (PREFIX_OPT, 'c', true),
            (PREFIX_OPT, 'z', false),
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert_eq!(
                parsed.reads_space_after(before),
                reads,
                "{pattern} after {before:?}"
            );
        }
    }

    #[test]
    fn a_space_inside_a_match_is_read_at_parse() {
        const JOINED: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]?|\s*[\r\n]|\s+(?!\S)|\s+";
        const DIGIT_SPACE: &str = r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+|\p{N}+ ?| ?\p{L}+|\s+";
        const LETTER_SPACE: &str = r"\p{L}+ ?| ?\p{L}+|\s+";
        const BYTE_LEVEL: &str =
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
        const BREAKS: &str = r"\s*[\r\n]|\s+(?!\S)|\s+| ?\p{L}+";
        const LEAD_ONLY: &str = r"[a-z]+| [a-z]+|\s+";
        for (pattern, reads) in [
            (JOINED, true),
            (DIGIT_SPACE, true),
            (LETTER_SPACE, true),
            (BYTE_LEVEL, false),
            (BREAKS, false),
            (LEAD_ONLY, false),
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert_eq!(parsed.reads_space_inside(), reads, "{pattern}");
        }
    }

    #[test]
    fn unsupported_syntax_is_rejected() {
        for pattern in [
            r"a.b",
            r"^a",
            r"(a)",
            r"a*?",
            r"a+?",
            r"(?:ab)?+",
            r"(?:ab|c)++",
            r"a{1,3}+",
            r"[[:alpha:]]",
            r"[a&&b]",
            r"[\p{L}&&\p{Han}]",
            r"[\p{L}&&[^a]]",
            r"[\p{L}&&[^\p{Han}]a]",
            r"[&&[^\p{Han}]]",
            r"[&&a]",
            r"[^&&a]",
            r"[\p{L}&&[^]]",
            r"(?=a)",
            r"\b",
            r"(?=\d)",
            r"(?=(?:\d{3})*)",
            r"(?=(?:\d{3})*\b)",
            r"(?=(?:\d{2,3})*\b)",
            r"(?=(?:[0-9]{3})*\b)",
            r"(?=(?:\p{N}{3})*\b)",
            r"(?=(?:\d{3})+\b)",
            r"(?=(?:\d{0})*\b)",
            r"\d(?=(?:\d{3})*\b)?",
            r"(?i:\d(?=(?:\d{3})*\b))",
            r"(?=(?:\d{3})*\b)\d",
            r"(?=(?:\d{3})*\b) [a-z]+|[a-z]+",
            r"\d?(?=(?:\d{3})*\b)\d",
            r"\d*(?=(?:\d{3})*\b)\d",
            r"(?:\d|(?=(?:\d{3})*\b))\d",
            r"\d|(?=(?:\d{3})*\b)\d",
            r"(?:(?=(?:\d{3})*\b)\d)?\d",
            r"\A+\d",
            r"\d\z?",
            r"\G*\d",
            r"\A{2}\d",
            r"\Z\d",
            r"(?i:\A\d)",
            r"\d(?=\d{3}*\z)",
            r"\d(?=\d{2,3}+\z)",
            r"\d(?=(?:\d{3})*\Z)",
            r"\d(?=(?:\d{3})*(?:\P{L}|$))",
            r"\d(?=(?:\d{3})*(?:\P{Nd}|\z))",
            r"\d(?=(?:\d{3})*\P{Nd})",
            r"\d(?=(?>\d{3})+)",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*\b)",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\d))",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{Nd}))",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?:\P{Nd}|$))",
            r"\d{1,3}(?=(?:\d{3})*(?!\p{N}))",
            r"\d{1,3}(?=(?:\d{3})*(?!\p{L}))",
            r"\d{1,3}(?=(?:\d{3})*(?![0-9]))",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}|$))",
            r"\p{N}{1,3}(?=(?:\p{No}{3})*(?!\p{No}))",
            r"\d(?=(?>\d{3}+)\z)",
            r"\p{Hiragana}",
            r"a{3,1}",
            r"[z-a]",
            r"(?:ab)+",
            r"(?: ?\p{L})*",
            r"(?:ab){2}",
            r"(?i:[a-z]|ll)",
            r"(?i:\p{Ll})",
            r"(?i:é)",
            r"\p{N}*",
            r"a?",
            r"(?!\S)",
            r"\s*|\p{L}+",
            r"(?:\p{L}+)?",
            r"a|",
            r"",
            r"(?i:'s(?![a-z]))",
            r"(?i:'s(?!\S))",
            r"(?i:ss)",
            r"(?i:'st)",
            r"(?i:fi|fl|ff)",
            r"$",
            r"^\s+",
            r"\s+$|^a",
            r"a$?",
            r"(?:a|$)",
            r"(a)\1*",
            r"([ab])\1",
            r"([ab])\1?",
            r"([ab])\2*",
            r"([ab]|c)\1*",
            r"(\p{L}\p{M})\1*",
            r"\1",
            r"([ab])\1*+",
            r"(?i:([ab])\1*)",
            r"([ab])\1*c",
            r"x|([ab])\1*y",
            r"(?:([ab])\1*)?",
            r"(?:x([ab])\1*)y",
            r"([\n])\1*$",
            r"([a])\1*|([b])\1*",
            r"([ab])\1*|([cd])\1*",
            r"(?:x|([ab])\1*)|([cd])\1*",
            r"([ab])\1*([cd])\1*",
            r"([ab])\1*|([cd])\2*",
            r"([ab])\1*|c([ab])\1*d",
            r"[a]+(?![ ][b])| [a-z]+",
            r"[a-z]+(?!\r?\n)",
            r"[a-z]+(?![b][c])",
            r"(?!\r?\n)[a-z]",
            r"a(?!\r?\n)b",
            r"(?:[ab]?[c])+x(?![ab]?[c])",
            r"a(?!b?)",
            r"a(?!\r?\n?)",
            r"a(?!\r\n\n)",
            r"a(?!ab)",
            r"a(?!\r?\n)+",
            r"(?:a[ x]*(?:-a[ x]*)*)+| [a-z]+",
            r"(?:[ a][x]*(?:-[ a][x]*)*)+",
            r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+x",
            r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+(?!\S)",
            r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)*",
            r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*){2,}",
            r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)++",
            r"\p{L}\p{M}*(?: \p{L}\p{M}*)*",
            r"(?: \p{L}\p{M}*)+",
            r"(?: \p{L}\p{M}*)*x",
            r"(?:\p{L}\p{M}*(?:\p{M}\p{L}\p{M}*)*)+",
            r"(?:\p{L}\p{M}*(?:\p{L}\p{L}\p{M}*)*)+",
            r"(?:\p{L}\p{M}*(?: \p{N}\p{M}*)*)+",
            r"(?:\p{L}\p{M}*(?: \p{L}\p{N}*)*)+",
            r"(?:\r?\n)+a",
            r"(?:\r?\n)+(?!\r?\n)a",
            r"(?:\r?\n)+(?!\S)",
            r"(?:\r?\n)+(?!\r)",
            r"(?:\r?\n)+(?!\n\r)",
            r"(?:\r?\n)+(?!\r?\n)(?!\S)",
            r"(?:[a]?[b])+(?![c])",
            r"(?:\r?\n)+|(?:\r?\n)+b",
            r"(?:\r?\n){2}",
            r"(?:\r?\n)++",
            r"(?:\r?\n)+?",
            r"(?:(?:\r?\n)+)?",
        ] {
            assert!(Pattern::parse(pattern).is_none(), "{pattern}");
        }
    }

    #[test]
    fn a_bare_interval_repeat_inside_the_lookahead_is_recorded() {
        for (pattern, bare) in [
            (DIGIT_GROUP_HEAD, true),
            (r"\d(?=\d{3}+\z)", true),
            (r"\p{N}(?=\p{N}{3}+(?!\p{N}))", true),
            (r"\p{N}(?=(?:\p{N}{3})+(?!\p{N}))", false),
            (WIDE_DIGIT_GROUPS, false),
            (DIGIT_GROUPS, false),
            (NUMBER_GROUPS, false),
        ] {
            assert_eq!(
                Pattern::parse(pattern)
                    .expect("parses")
                    .repeats_bare_interval(),
                bare,
                "{pattern}"
            );
        }
    }

    fn matches_of(pattern: &str, text: &str) -> Vec<(usize, usize)> {
        Pattern::parse(pattern)
            .expect("parses")
            .find_iter(text)
            .collect()
    }

    #[test]
    fn the_digit_class_is_the_engines() {
        let text = POOL.iter().collect::<String>() + "0123456789\u{663}\u{664}\u{6F4}\u{7C0}\u{969}\u{E52}\u{1D7D8}\u{2460}\u{216B}\u{B2}\u{BD}\u{2469}";
        for pattern in [r"\d+", r"\d", r"\d{1,3}", r"[a-z]\d*", r"\d{2}|[^\d]+"] {
            assert_eq!(
                matches_of(pattern, &text),
                oracle_matches(pattern, &text),
                "{pattern}"
            );
        }
    }

    #[test]
    fn the_digit_grouping_lookahead_counts_the_run_as_the_engine_does() {
        let runs = [
            "",
            "1",
            "12",
            "123",
            "1234",
            "12345",
            "123456",
            "1234567",
            "123456789012",
            "\u{663}\u{664}\u{665}",
            "\u{663}\u{664}\u{665}\u{666}",
            "1\u{663}4",
            "\u{969}\u{969}\u{969}",
            "1\u{B2}3",
            "\u{2460}\u{2461}\u{2462}\u{2463}",
            "\u{216B}\u{BD}",
            "12\u{2160}45\u{BC}7",
        ];
        let prefixes = ["", "x", " ", ",", "\u{663}", "_", "\u{301}"];
        let suffixes = [
            "",
            " ",
            "a",
            "\u{E9}",
            "\u{301}",
            "_",
            ",",
            ".",
            "$",
            "\u{2460}",
            "\u{216B}",
            "\u{B2}",
            "\u{BD}",
            "\u{200D}",
            "\u{AA}",
            "\u{2B0}",
            "\u{4E2D}",
            "\u{1F600}",
            "\n",
            "\u{A0}",
            "\u{663}",
        ];
        for pattern in [
            DIGIT_GROUPS,
            r"\d{1,3}(?=(?:\d{2})*\b)",
            r"\d(?=(?:\d{4})*\b)",
            r"[,a](?=(?:\d{3})*\b)",
            r"\d{2}(?=(?:\d{3})*\b)|\d",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?:\P{N}|$))",
            r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}",
            r"\d{1,3}(?=(?:\d{3})*(?!\d))",
            r"\d(?=\p{N}{3}+\z)",
            r"\p{N}{1,2}(?=\p{N}{3}+\z)",
        ] {
            for prefix in prefixes {
                for run in runs {
                    for suffix in suffixes {
                        let text = format!("{prefix}{run}{suffix}{run}{suffix}");
                        assert_eq!(
                            matches_of(pattern, &text),
                            oracle_matches(pattern, &text),
                            "{pattern} on {text:?}"
                        );
                    }
                }
            }
        }
        for text in [
            "12,345,678.90",
            "1 000 000",
            "2026-11-12T03:00Z",
            "v1.2.3",
            "1234abc 5678 90",
            "123_456",
            "007",
            "\u{663}\u{664}\u{665}\u{666}\u{667}\u{668}\u{669} \u{661}\u{662}\u{663}",
            "1\u{2460}2",
            "x1_",
            "99\n100",
        ] {
            assert_eq!(
                matches_of(DIGIT_GROUPS, text),
                oracle_matches(DIGIT_GROUPS, text),
                "{text:?}"
            );
        }
    }

    #[test]
    fn a_repeated_character_run_is_cut_as_the_engine_cuts_it() {
        fn runs(pattern: &str, text: &str) -> Vec<(usize, usize)> {
            Pattern::parse(pattern)
                .expect("parses")
                .find_iter(text)
                .collect()
        }
        for (pattern, text) in [
            (PUNCTUATION_RUNS, "a...b, c!!!d (()) ... ,,,. .,"),
            (PUNCTUATION_RUNS, "..."),
            (PUNCTUATION_RUNS, ".a.a."),
            (PUNCTUATION_RUNS, "[[]]{}()"),
            (
                PUNCTUATION_RUNS,
                "---\\\\ ``` ~~ || ^^ __ // :: ;; << == >> ?? ** ++ ,, '' \"\" ## $$ %% && ..",
            ),
            (PUNCTUATION_RUNS, "a\u{0301}..\u{0301}.\u{00e9}"),
            (r"([ab])\1*", "aaabbbab"),
            (r"([ab])\1+", "aaabbbab"),
            (r"x|([ab])\1*", "xaaxbb"),
            (r"(?:x|([ab])\1*)", "xaaxbb"),
            (r"(\p{L})\1*", "aa\u{00e9}\u{00e9}bb ccc"),
            (r"(\s)\1+", "a  b \t\t c"),
        ] {
            assert_eq!(
                runs(pattern, text),
                oracle_matches(pattern, text),
                "{pattern} on {text:?}"
            );
        }
        assert_eq!(
            runs(r"([ab])\1*", "aaabbbab"),
            vec![(0, 3), (3, 6), (6, 7), (7, 8)]
        );
        assert_eq!(runs(r"([ab])\1+", "aaabbbab"), vec![(0, 3), (3, 6)]);
        let parsed = Pattern::parse(PUNCTUATION_RUNS).expect("parses");
        assert!(matches!(parsed.matcher, Matcher::Program));
        assert!(parsed
            .program
            .iter()
            .any(|op| matches!(op, Op::RunOfOne { at_least: 1, .. })));
    }

    #[test]
    fn anchored_digit_stages_agree_with_the_engine() {
        let digits = "0123456789".repeat(111);
        let contexts = [("", ""), ("ab", ""), ("", "cd"), (" ", "\n")];
        for pattern in [
            WIDE_DIGIT_GROUPS,
            DIGIT_GROUP_HEAD,
            DIGIT_GROUPS_FROM_THE_START,
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            for len in 0..=digits.len() {
                let run = &digits[..len];
                for (before, after) in contexts {
                    let text = format!("{before}{run}{after}");
                    assert_eq!(
                        parsed.find_iter(&text).collect::<Vec<_>>(),
                        oracle_matches(pattern, &text),
                        "{pattern} on {len} digits between {before:?} and {after:?}"
                    );
                }
            }
            let arabic = |n: usize| "\u{663}".repeat(n);
            for text in [
                arabic(1021),
                arabic(1020),
                arabic(510),
                arabic(7),
                format!("{} {}", arabic(511), arabic(512)),
                format!("{}a{}", arabic(3), arabic(1020)),
                "12\u{B2}345".to_owned(),
                "\u{663}\u{664}\u{B2}\u{665}\u{666}\u{667}".to_owned(),
                "123\u{2460}456".to_owned(),
                "1234567".to_owned(),
                "ab123456".to_owned(),
                "123456ab789".to_owned(),
                "123456 789012".to_owned(),
                "12345\n678".to_owned(),
                "\u{969}\u{969}\u{969}\u{969}".to_owned(),
                digits[..1023].to_owned(),
                format!("{}\n{}", &digits[..511], &digits[..509]),
            ] {
                assert_eq!(
                    parsed.find_iter(&text).collect::<Vec<_>>(),
                    oracle_matches(pattern, &text),
                    "{pattern} on {text:?}"
                );
            }
        }
    }

    #[test]
    fn a_joined_letter_run_is_cut_as_the_engine_cuts_it() {
        for pattern in [
            JOINED_LETTER_RUNS,
            r"(?:\p{L}\p{M}*(?: \p{L}\p{M}*)*)+",
            r"(?:\p{L}\p{N}*(?:-\p{L}\p{N}*)*)+",
            r"(?:\p{L}\p{Lu}*(?: \p{L}\p{Lu}*)*)+",
            r"(?:\p{Lu}\p{L}*(?: \p{Lu}\p{L}*)*)+",
            r"(?:\p{N}\p{Han}*(?: \p{N}\p{Han}*)*)+",
            r"(?:\p{L}\p{L}*(?: \p{L}\p{L}*)*)+",
            r"(?:[a-z]\p{M}*(?: [a-z]\p{M}*)*)+",
            r"(?:[^\s\p{N}][0-9]*(?: [^\s\p{N}][0-9]*)*)+",
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert!(
                parsed
                    .program
                    .iter()
                    .any(|op| matches!(op, Op::JoinedRun { .. })),
                "{pattern}"
            );
            for text in [
                "hello world",
                "hello  world",
                "h\u{e9}llo w\u{f6}rld",
                "a b c d e",
                "a b  c",
                "ab\u{301} c\u{301}d",
                "a \u{301}b",
                "\u{301}a b",
                "x1 y2 z",
                "abc def!",
                " lead and trail ",
                "a-b-c d",
                "one two\nthree four",
                "\u{f1}and\u{fa} \u{fc}ber \u{e7}\u{e0}",
                "it's a dog's life",
                "a1b 2c d3",
                "Ab cD eF Gh",
                "ABC def GHI jkl",
                "\u{3007}\u{3021} \u{3007}x \u{3021}-\u{3007}",
                "a1 b2 c3 4 d",
                "Zo\u{eb} \u{3a9}mega \u{1c5}x",
                "",
                " ",
            ] {
                let ours: Vec<(usize, usize)> = parsed.find_iter(text).collect();
                assert_eq!(ours, oracle_matches(pattern, text), "{pattern} on {text:?}");
            }
        }
    }

    #[test]
    fn line_break_runs_and_the_sequence_lookahead_cut_as_the_engine_does() {
        fn cuts_of(pattern: &str, text: &str) -> Vec<(usize, usize)> {
            Pattern::parse(pattern)
                .expect("parses")
                .find_iter(text)
                .collect()
        }
        for (pattern, text) in [
            (LINE_BREAK_RUNS, "a\nb\r\nc\rd\n\n\ne\r\n\r\nf\n"),
            (LINE_BREAK_RUNS, "\n"),
            (LINE_BREAK_RUNS, "\r"),
            (LINE_BREAK_RUNS, "\r\n\r"),
            (LINE_BREAK_RUNS, "x\n\r\r\n\n"),
            (LINE_BREAK_RUNS, "\r\r\n"),
            (LINE_BREAK_RUNS, "no break"),
            (LINE_BREAK_RUNS, ""),
            (r"(?:[ab]?[bc]){3,}", "abc bbb abcbc ab b"),
            (r"(?:\r?\n){2,}(?!\r?\n)", "a\nb\n\nc\r\n\r\n\rd\r\n\ne"),
            (r"(?:[ab]?[c])+(?![ab]?[c])", "cacbcc acbc x"),
            (r"(?:[ab]?[c])+(?![c])", "cacbcc acbc x"),
            (r"(?:[ab]?[c])+", "cacbcc acbc x"),
            (r"(?:\r?\n){2,}", "a\nb\n\nc\r\n\r\nd\r\n\ne\n\n\n"),
            (r"(?:\r?\n){2,}(?!\r?\n)", "a\nb\n\nc\r\n\r\nd\r\n\ne\n\n\n"),
            (r"(?:\r?\n){3,}", "\n\n\r\n\n\r\n\r\n"),
            (r"(?:\r?\n)+(?!\n)", "a\nb\r\n\nc\r"),
            (r"(?:[ab]?[c]){2,}(?![c])", "cacbcc acbc x c cc"),
        ] {
            assert_eq!(
                cuts_of(pattern, text),
                oracle_matches(pattern, text),
                "{pattern} on {text:?}"
            );
        }
        assert_eq!(
            cuts_of(LINE_BREAK_RUNS, "a\nb\r\nc\rd\n\n\ne"),
            vec![(1, 2), (3, 5), (8, 11)]
        );
        let parsed = Pattern::parse(LINE_BREAK_RUNS).expect("parses");
        assert!(matches!(parsed.matcher, Matcher::Program));
        assert!(parsed
            .program
            .iter()
            .any(|op| matches!(op, Op::UnitRun { min: 1, .. })));
        let two = Pattern::parse(r"(?:\r?\n){2,}").expect("parses");
        assert!(two
            .program
            .iter()
            .any(|op| matches!(op, Op::UnitRun { min: 2, .. })));
        assert!(parsed.program.iter().any(|op| matches!(
            op,
            Op::NotAheadSeq {
                first_optional: true,
                ..
            }
        )));
    }

    #[test]
    fn a_single_character_alternation_is_its_class() {
        let pairs = [
            (
                r"(?:\p{L}|\p{M}|\u200C|\u200D)+",
                r"[\p{L}\p{M}\u200C\u200D]+",
            ),
            (r" ?(?:a|b|\u00E9)+|\p{N}", r" ?[ab\u00E9]+|\p{N}"),
            (r"(?:\p{N}|[,.])+\p{L}?", r"[\p{N},.]+\p{L}?"),
            // A range inside another: the union's ranges merge in
            // `Class::finish`, or `d`..`z` would be read as absent.
            (r"(?:[a-z]|c)+", r"[a-zc]+"),
        ];
        let mut texts: Vec<String> = code_points_swept()
            .filter_map(char::from_u32)
            .map(String::from)
            .collect();
        let pool: &[char] = &[
            'a', 'b', '\u{E9}', '\u{E01}', '\u{301}', '\u{E31}', '\u{200C}', '\u{200D}', '1',
            '\u{663}', ' ', ',', '.', '\n',
        ];
        let mut state = 0x6A09_E667_F3BC_C908u64;
        for round in 0..2000 {
            texts.push(
                (0..1 + round % 16)
                    .map(|_| pool[(pseudo_random(&mut state) % pool.len() as u64) as usize])
                    .collect(),
            );
        }
        for (alternation, class) in pairs {
            let ours = Pattern::parse(alternation).expect("the alternation parses");
            let theirs = Pattern::parse(class).expect("the class parses");
            let engine = SysRegex::new(alternation).expect("the engine compiles the alternation");
            for text in &texts {
                let cuts: Vec<(usize, usize)> = ours.find_iter(text).collect();
                assert_eq!(
                    cuts,
                    theirs.find_iter(text).collect::<Vec<_>>(),
                    "{alternation:?} on {text:?}"
                );
                assert_eq!(
                    cuts,
                    engine.find_iter(text).collect::<Vec<_>>(),
                    "the engine on {alternation:?} {text:?}"
                );
            }
        }
        let cuts = |pattern: &str, text: &str| -> Vec<(usize, usize)> {
            Pattern::parse(pattern)
                .expect("parses")
                .find_iter(text)
                .collect()
        };
        assert_eq!(cuts(r"\u0041+", "AAb"), oracle_matches(r"\u0041+", "AAb"));
        assert_eq!(cuts(r"\u0041+", "AAb"), vec![(0, 2)]);
        assert_eq!(cuts(r"[\u0041-\u0043]+", "ABCD"), vec![(0, 3)]);
        for pattern in [
            r"\u00",
            r"\u00G1",
            r"\uD800",
            r"(?:ab|c)+",
            r"(?:[^a]|b)+",
            r"(?:\p{L}|\p{M}+)+",
            r"(?i:(?:a|b)+)",
        ] {
            assert!(Pattern::parse(pattern).is_none(), "{pattern}");
        }
    }

    fn code_points_swept() -> impl Iterator<Item = u32> + Clone {
        (0u32..0x4_0000)
            .chain(0xE_0000..0xE_1000)
            .chain((0x4_0000..=0x10_FFFF).step_by(97))
    }

    #[test]
    fn han_and_the_classes_it_is_taken_out_of_agree_with_the_engine() {
        let patterns = [
            r"\p{Han}",
            r"[^\p{Han}]",
            r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]",
            r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]",
            r"[^\p{L}\p{N}&&[^\p{Han}]]",
            r"[a-z\p{M}&&[^\p{Han}\p{Lo}]]",
        ];
        let codes = code_points_swept();
        let mut buf = String::new();
        for pattern in patterns {
            let parsed = Pattern::parse(pattern).expect("parses");
            let engine = SysRegex::new(pattern).expect("the engine compiles the pattern");
            for code in codes.clone() {
                let Some(c) = char::from_u32(code) else {
                    continue;
                };
                buf.clear();
                buf.push(c);
                let ours = parsed.find_iter(&buf).next() == Some((0, buf.len()));
                let theirs = engine.find_iter(&buf).next() == Some((0, buf.len()));
                assert_eq!(ours, theirs, "{pattern} at U+{code:04X}");
            }
        }
    }

    #[test]
    fn the_tiktoken_template_classes_agree_with_the_files_own_encoder() {
        let ranks: FxHashMap<Vec<u8>, u32> = (0..=255u8).map(|b| (vec![b], u32::from(b))).collect();
        let classes = [
            r"[\p{Han}]",
            r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]",
            r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]",
            r"[^\r\n\p{L}\p{N}]",
            r"\p{L}",
            r"\p{N}",
            r"[^\s\p{L}\p{N}]",
            r"\s",
        ];
        let codes = code_points_swept();
        let mut buf = String::new();
        for class in classes {
            let parsed = Pattern::parse(class).expect("parses");
            let own = CoreBPE::new(ranks.clone(), FxHashMap::default(), class)
                .expect("the file's own encoder compiles the class");
            for code in codes.clone() {
                let Some(c) = char::from_u32(code) else {
                    continue;
                };
                buf.clear();
                buf.push(c);
                let ours = parsed.find_iter(&buf).next() == Some((0, buf.len()));
                let theirs = !own.encode_ordinary(&buf).is_empty();
                assert_eq!(ours, theirs, "{class} at U+{code:04X}");
            }
        }
    }

    #[test]
    fn matches_agree_with_the_engine_on_random_text() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for pattern in PATTERNS {
            let parsed = Pattern::parse(pattern).expect("parses");
            for round in 0..1500 {
                let text = random_text(&mut state, 1 + round % 24);
                let ours: Vec<(usize, usize)> = parsed.find_iter(&text).collect();
                assert_eq!(
                    ours,
                    oracle_matches(pattern, &text),
                    "pattern {pattern:?} text {text:?}"
                );
                if !matches!(parsed.matcher, Matcher::Program) {
                    let program: Vec<(usize, usize)> =
                        parsed.program_only().find_iter(&text).collect();
                    assert_eq!(ours, program, "pattern {pattern:?} text {text:?}");
                }
            }
        }
    }

    #[test]
    fn the_gpt4_family_template_takes_the_scanner_and_no_other_shape_does() {
        for (pattern, digit_cap) in [
            (QWEN2, 1),
            (QWEN35, 1),
            (CL100K, 3),
            (TWO_DIGITS, 2),
            (ANY_DIGITS, u32::MAX),
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            let Matcher::Template(scanner) = &parsed.matcher else {
                panic!("the template takes the scanner: {pattern}");
            };
            assert_eq!(scanner.digit_cap, digit_cap, "{pattern}");
            assert_eq!(scanner.clitics.len(), 7, "{pattern}");
            assert!(!scanner.clitic_beyond_ascii, "{pattern}");
        }
        const SWAPPED: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+|\s+(?!\S)";
        const TWO_OR_MORE: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{2,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        const LEAD_IN_RUN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]*\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        for pattern in [DIGITS, CJK, DEEPSEEK, SWAPPED, TWO_OR_MORE, LEAD_IN_RUN] {
            assert!(
                matches!(
                    Pattern::parse(pattern).expect("parses").matcher,
                    Matcher::Program
                ),
                "{pattern}"
            );
        }
        let split = Pattern::parse(GPT2).expect("parses");
        assert!(matches!(split.matcher, Matcher::Program) && split.byte_split.is_some());
    }

    #[test]
    fn the_byte_level_split_takes_its_scanner_and_no_near_miss_does() {
        let parsed = Pattern::parse(GPT2).expect("parses");
        let scanner = parsed
            .byte_split
            .as_ref()
            .expect("the byte-level split takes its scanner");
        assert_eq!(scanner.clitics(), 7);
        const CLITICS: &str = "'s|'t|'re|'ve|'m|'ll|'d";
        const RUNS: &str = r" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
        assert_eq!(format!("{CLITICS}|{RUNS}"), GPT2);
        for near_miss in [
            format!("(?i:{CLITICS})|{RUNS}"),
            RUNS.to_string(),
            format!("{CLITICS}|`s|{RUNS}"),
            GPT2.replace(r"\s+(?!\S)|\s+", r"\s+|\s+(?!\S)"),
            GPT2.replace(r" ?\p{N}+", r" ?\p{N}{1,3}"),
            GPT2.replace(r" ?\p{N}+", r"\p{N}+"),
            GPT2.replace(r" ?\p{L}+", r"\p{L}+"),
            GPT2.replace(r" ?\p{L}+", r" *\p{L}+"),
            GPT2.replace(r" ?\p{L}+", r" ?\p{L}++"),
            GPT2.replace(r"[^\s\p{L}\p{N}]+", r"[^\s\p{L}\p{N}]+[\r\n]*"),
            GPT2.replace(r"|\s+(?!\S)", ""),
        ] {
            assert_ne!(near_miss, GPT2);
            let parsed = Pattern::parse(&near_miss).expect("parses");
            assert!(!parsed.has_scanner(), "{near_miss}");
        }
    }

    #[test]
    fn the_run_sites_name_the_scans_their_roles_carry() {
        for pattern in [CL100K, QWEN2, QWEN35, TWO_DIGITS, ANY_DIGITS] {
            let parsed = Pattern::parse(pattern).expect("parses");
            let Matcher::Template(scanner) = &parsed.matcher else {
                panic!("the template takes its scanner: {pattern}");
            };
            let roles = &scanner.roles;
            assert_eq!(
                roles.scan_of(Role::Word.bit()),
                WordScan::LETTERS,
                "{pattern}"
            );
            for role in [Role::TrailSpace, Role::Space] {
                assert_eq!(
                    roles.scan_of(role.bit()),
                    WordScan::SPACES,
                    "{pattern} {role:?}"
                );
            }
            for role in [Role::Digit, Role::Punct, Role::PunctBreak, Role::Break] {
                assert_eq!(
                    roles.scan_of(role.bit()),
                    WordScan::NONE,
                    "{pattern} {role:?}"
                );
            }
        }
        for pattern in [CASED, TEKKEN, CASED_ONE_DIGIT, KIMI] {
            let parsed = Pattern::parse(pattern).expect("parses");
            let Matcher::Cased(scanner) = &parsed.matcher else {
                panic!("the cased template takes its scanner: {pattern}");
            };
            let roles = scanner.roles();
            for role in [cased::Role::Upper1, cased::Role::Upper2] {
                assert_eq!(
                    roles.scan_of(role.bit()),
                    WordScan::UPPER,
                    "{pattern} {role:?}"
                );
            }
            for role in [cased::Role::Lower1, cased::Role::Lower2] {
                assert_eq!(
                    roles.scan_of(role.bit()),
                    WordScan::LOWER,
                    "{pattern} {role:?}"
                );
            }
            for role in [cased::Role::TrailSpace, cased::Role::Space] {
                assert_eq!(
                    roles.scan_of(role.bit()),
                    WordScan::SPACES,
                    "{pattern} {role:?}"
                );
            }
            for role in [
                cased::Role::Digit,
                cased::Role::Punct,
                cased::Role::PunctBreak,
                cased::Role::Break,
                cased::Role::Run,
            ] {
                assert_eq!(
                    roles.scan_of(role.bit()),
                    WordScan::NONE,
                    "{pattern} {role:?}"
                );
            }
        }
    }

    #[test]
    fn the_cased_template_takes_its_scanner_and_no_other_shape_does() {
        for (pattern, digit_cap, clitics) in [
            (CASED, 3, 7),
            (TEKKEN, 1, 0),
            (CASED_ONE_DIGIT, 1, 7),
            (KIMI, 3, 7),
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            let Matcher::Cased(scanner) = &parsed.matcher else {
                panic!("the cased template takes its scanner: {pattern}");
            };
            assert_eq!(scanner.digit_cap(), digit_cap, "{pattern}");
            assert_eq!(scanner.clitics(), clitics, "{pattern}");
        }
        const ONE_GROUP: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        const UPPER_FIRST: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        const LEAD_IN_REQUIRED: &str = r"[^\r\n\p{L}\p{N}][\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}][\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        const GROUP_REQUIRED: &str = r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+";
        for pattern in [
            ONE_GROUP,
            UPPER_FIRST,
            LEAD_IN_REQUIRED,
            GROUP_REQUIRED,
            CL100K,
            NUMBER_GROUPS,
        ] {
            assert!(
                !matches!(
                    Pattern::parse(pattern).expect("parses").matcher,
                    Matcher::Cased(_)
                ),
                "{pattern}"
            );
        }
    }

    #[test]
    fn the_cased_template_takes_an_opening_run_no_letter_body_begins_with() {
        let run = cased::Role::Run.bit();
        let leads = cased::Role::Lead1.bit() | cased::Role::Lead2.bit();
        let roles_of = |pattern: &str| {
            let parsed = Pattern::parse(pattern).expect("parses");
            let Matcher::Cased(scanner) = &parsed.matcher else {
                panic!("the cased template takes its scanner: {pattern}");
            };
            scanner.roles().clone()
        };
        let symbols = format!(r"\p{{S}}+|{CASED}");
        let numbers = format!(r"\p{{N}}+|{TEKKEN}");
        for pattern in [KIMI, symbols.as_str(), numbers.as_str()] {
            let roles = roles_of(pattern);
            assert!(roles.some_char_holds_both(run, run), "{pattern}");
            assert!(!roles.some_char_holds_both(run, leads), "{pattern}");
        }
        let kimi = roles_of(KIMI);
        assert!(kimi.some_char_holds_both(run, cased::Role::Punct.bit()));
        assert!(kimi.some_char_holds_both(run, cased::Role::Digit.bit()));
        assert!(kimi.some_char_holds_both(leads, cased::Role::Punct.bit()));
        for pattern in [CASED, TEKKEN, CASED_ONE_DIGIT] {
            assert!(
                !roles_of(pattern).some_char_holds_both(run, run),
                "{pattern}"
            );
        }
        let (opening, seven) = KIMI.split_once('|').expect("the opening run");
        assert_eq!(opening, r"[\p{Han}]+");
        for pattern in [
            format!(r"[\p{{Han}}]+|{CASED}"),
            format!(r"\p{{Lu}}+|{CASED}"),
            format!(r"\p{{Ll}}+|{CASED}"),
            format!("{seven}|{opening}"),
            format!(r"\p{{S}}+|{KIMI}"),
            format!(r"[\p{{Han}}]++|{seven}"),
            format!(r"[\p{{Han}}]{{1,8}}|{seven}"),
            format!(r"[\p{{Han}}]|{seven}"),
        ] {
            assert!(
                matches!(
                    Pattern::parse(&pattern).expect("parses").matcher,
                    Matcher::Program
                ),
                "{pattern}"
            );
        }
    }

    #[test]
    fn the_block_pass_cuts_cased_text_as_the_scanner_does() {
        const PARTS: &[&str] = &[
            " ",
            "  ",
            "   ",
            "    ",
            "\n",
            "\n\n",
            "\r\n",
            "\t",
            "\t\t",
            "\x0B",
            "\x0C",
            "\"",
            "'",
            "'s",
            "'S",
            "'ll",
            "'LL",
            "'lL",
            "'ve",
            "'vE",
            "'Re",
            "'re",
            "'d",
            "'m",
            "'t",
            "'x",
            "'r",
            "'l",
            "'v",
            "'rex",
            "'sox",
            ":",
            ",",
            ".",
            "{",
            "}",
            "[",
            "]",
            "(",
            ")",
            "-",
            "_",
            "!",
            "?",
            "a",
            "Word",
            "word",
            "camelCase",
            "HTTPServer",
            "aB",
            "Ab",
            "ABc",
            "abC",
            "X",
            "1",
            "22",
            "333",
            "4444",
            "55555",
            "7777777",
            "x",
            "ABC",
            "/",
            "//",
            ".../",
            "\n/",
            "/\n",
            "/\n/",
            "\n//\n",
            "!\n/",
            "!\n/?",
            "?\r\n/\n",
            "/a",
            "a/",
            "/A",
            "I'M",
            "WE'LL",
            "don't",
            "don't's",
            "it'S",
            "we'vE",
            "'s'd",
            "s's",
            "s'",
            " \n",
            "  \n  ",
            ".\n",
            ".\n\n  ",
            ",\n    \"k\": ",
            "\n    ",
            "\x01",
            "\x7F",
            " .",
            " 's",
            "\t.",
            "\t's",
            " a",
            " A",
            "\ta",
            "\n a",
            ". a",
            ".a",
            ".A",
            "..a",
            " 1",
            "1a",
            "a1",
            "A1",
            " /",
            " /\n/",
            "\n/\n",
        ];
        const RUNS: &[u8] = b"aZ7 \t\n\r.'\"\x0B\x0CstlrevmdSTLREVMD\x01\x7F,/";
        const BEYOND: &[&str] = &[
            "\u{e9}",
            "\u{4e2d}",
            "\u{A0}",
            "\u{1F600}",
            "\u{2028}",
            "\u{17F}",
            "\u{c9}",
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut begun_inside = 0;
        let mut cut_by_the_pass = 0;
        for pattern in [CASED, TEKKEN, CASED_ONE_DIGIT, KIMI] {
            let parsed = Pattern::parse(pattern).expect("parses");
            let Matcher::Cased(scanner) = &parsed.matcher else {
                panic!("the cased scanner: {pattern}");
            };
            assert!(scanner.blocks(), "{pattern}");
            for round in 0..2000 {
                let (shaped, ascii) = (round % 2 == 0, round % 3 != 0);
                let mut text = String::new();
                let len = block::MIN_BYTES + (pseudo_random(&mut state) % 1500) as usize;
                while text.len() < len {
                    let pick = pseudo_random(&mut state);
                    if !ascii && pick.is_multiple_of(400) && text.len() >= 2 * block::BLOCK {
                        text.push_str(BEYOND[(pick >> 8) as usize % BEYOND.len()]);
                    } else if shaped {
                        text.push_str(PARTS[(pick >> 8) as usize % PARTS.len()]);
                    } else {
                        let c = RUNS[(pick >> 8) as usize % RUNS.len()];
                        let run = match pseudo_random(&mut state) % 32 {
                            0..=19 => 1,
                            20..=25 => 2,
                            26..=29 => 3 + pseudo_random(&mut state) % 6,
                            30 => 20 + pseudo_random(&mut state) % 50,
                            _ => 60 + pseudo_random(&mut state) % 90,
                        };
                        text.extend(std::iter::repeat_n(char::from(c), run as usize));
                    }
                }
                let by_scanner: Vec<(usize, usize)> = parsed.find_iter(&text).collect();
                let mut by_blocks = Vec::new();
                let reader = parsed.by_cased_blocks(&text).expect("a reader by blocks");
                let words = round % 4 == 1;
                reader.for_each_match(&text, words, |s, e| by_blocks.push((s, e)));
                assert_eq!(by_blocks, by_scanner, "pattern {pattern:?} text {text:?}");
                let inside = pseudo_random(&mut state) % by_scanner.len() as u64;
                for first in [0, inside as usize] {
                    let from = by_scanner[first].0;
                    let mut cut = Vec::new();
                    let open =
                        scanner.block_pass(&parsed.classes, &text, from, &mut |start, end| {
                            cut.push((start, end));
                        });
                    assert_eq!(
                        (cut.as_slice(), open),
                        (
                            &by_scanner[first..first + cut.len()],
                            by_scanner[first + cut.len()].0
                        ),
                        "from {from}: pattern {pattern:?} text {text:?}"
                    );
                    begun_inside += usize::from(first > 0 && !cut.is_empty());
                    cut_by_the_pass += cut.len();
                }
            }
        }
        let text = "Word ".repeat(block::MIN_BYTES);
        let cased = Pattern::parse(CASED).expect("parses");
        let template = Pattern::parse(CL100K).expect("parses");
        assert!(cased.by_cased_blocks(&text).is_some());
        assert!(cased.by_blocks(&text).is_none());
        assert!(template.by_cased_blocks(&text).is_none());
        assert!(cased
            .by_cased_blocks(&text[..block::MIN_BYTES - 1])
            .is_none());
        let cyrillic = "слово ".repeat(block::MIN_BYTES);
        assert!(cased.by_cased_blocks(&cyrillic).is_none());
        for other in [
            CASED.replace(r"\p{N}{1,3}", r"\p{N}{1,64}"),
            CASED.replacen("(?i:'s|'t|'re|'ve|'m|'ll|'d)?", "(?i:'s|'t)?", 1),
        ] {
            let parsed = Pattern::parse(&other).expect("parses");
            let Matcher::Cased(scanner) = &parsed.matcher else {
                panic!("the cased scanner: {other}");
            };
            assert!(!scanner.blocks(), "{other}");
            assert!(parsed.by_cased_blocks(&text).is_none(), "{other}");
        }
        assert!(
            begun_inside > 1000,
            "the pass begins inside a text: {begun_inside}"
        );
        assert!(
            cut_by_the_pass > 1_000_000,
            "the pass cuts the pieces: {cut_by_the_pass}"
        );
    }

    #[test]
    fn cased_ascii_lean_scan_matches_general_on_all_pairs_apostrophe_triples_and_rules() {
        let general_cuts = |parsed: &Pattern, text: &str| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let stopped = parsed.for_each_match::<false, _>(text, true, |s, e| out.push((s, e)));
            assert_eq!(stopped, text.len(), "general path stopped early");
            out
        };
        let lean_cuts = |parsed: &Pattern, text: &str| -> Vec<(usize, usize)> {
            let mut out = Vec::new();
            let lean = parsed
                .cased_ascii()
                .expect("cased pattern yields CasedAscii handle");
            lean.for_each_match(text, |s, e| out.push((s, e)));
            out
        };

        let cl100k = Pattern::parse(CL100K).expect("CL100K parses");
        assert!(cl100k.cased_ascii().is_none());
        assert!(cl100k.has_lean_scan());

        let shipped_cased: Vec<(String, String)> = PATTERNS
            .iter()
            .enumerate()
            .filter_map(|(idx, &raw)| {
                let parsed = Pattern::parse(raw).expect("PATTERNS entry parses");
                parsed
                    .cased_ascii()
                    .map(|_| (format!("PATTERNS[{idx}]"), raw.to_string()))
            })
            .collect();
        assert_eq!(
            shipped_cased.len(),
            4,
            "PATTERNS cased count changed: sweep any newly added cased pattern"
        );
        for (name, shipped) in [
            ("KIMI_K2_PATTERN", crate::kimi_k2_tokenizer::KIMI_K2_PATTERN),
            ("tekken::PATTERN", crate::tekken::PATTERN),
        ] {
            assert!(
                shipped_cased.iter().any(|(_, raw)| raw == shipped),
                "{name} must appear in PATTERNS cased sweep"
            );
        }

        let ascii_run = format!(r"\p{{S}}+|{CASED}");
        let ascii_run_parsed = Pattern::parse(&ascii_run).expect("ascii_run parses");
        let Matcher::Cased(ascii_run_scanner) = &ascii_run_parsed.matcher else {
            panic!("synthetic_ascii_run must parse as Matcher::Cased");
        };
        assert_ne!(
            ascii_run_scanner
                .roles()
                .ascii_members(cased::Role::Run.bit()),
            0,
            "synthetic_ascii_run must place ASCII symbols in Role::Run"
        );

        let overlap_case = CASED
            .replace(r"[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]", "[A-Z_]")
            .replace(r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]", "[a-z_]");
        let overlap_parsed = Pattern::parse(&overlap_case).expect("overlap_case parses");
        let Matcher::Cased(overlap_scanner) = &overlap_parsed.matcher else {
            panic!("synthetic_overlap_case must parse as Matcher::Cased");
        };
        assert_ne!(
            overlap_scanner
                .roles()
                .ascii_members(cased::Role::Upper1.bit())
                & overlap_scanner
                    .roles()
                    .ascii_members(cased::Role::Lower1.bit()),
            0,
            "synthetic_overlap_case must have ASCII overlap between Upper1 and Lower1"
        );
        assert_ne!(
            overlap_scanner.roles().scan_of(cased::Role::Lower1.bit()),
            WordScan::LOWER,
            "synthetic_overlap_case must force run_end_ascii byte fallback on Lower1"
        );

        let mut cases = shipped_cased;
        cases.push(("synthetic_ascii_run".to_string(), ascii_run));
        cases.push(("synthetic_overlap_case".to_string(), overlap_case));

        for (label, raw) in &cases {
            let parsed = Pattern::parse(raw).expect("cased pattern parses");
            assert!(parsed.cased_ascii().is_some(), "{label}");
            assert!(!parsed.has_lean_scan(), "{label}");

            assert_eq!(
                lean_cuts(&parsed, ""),
                general_cuts(&parsed, ""),
                "{label} empty"
            );

            let mut buf = [0u8; 4];
            for b in 0u8..128 {
                buf[0] = b;
                let s = std::str::from_utf8(&buf[..1]).unwrap();
                assert_eq!(
                    lean_cuts(&parsed, s),
                    general_cuts(&parsed, s),
                    "{label} single 0x{b:02x}"
                );
            }
            for a in 0u8..128 {
                buf[0] = a;
                for b in 0u8..128 {
                    buf[1] = b;
                    let s = std::str::from_utf8(&buf[..2]).unwrap();
                    assert_eq!(
                        lean_cuts(&parsed, s),
                        general_cuts(&parsed, s),
                        "{label} pair (0x{a:02x}, 0x{b:02x})"
                    );
                }
            }
            for a in 0u8..128 {
                buf[0] = a;
                buf[1] = b'\'';
                for c in 0u8..128 {
                    buf[2] = c;
                    let s = std::str::from_utf8(&buf[..3]).unwrap();
                    assert_eq!(
                        lean_cuts(&parsed, s),
                        general_cuts(&parsed, s),
                        "{label} apostrophe triple (0x{a:02x}, ', 0x{c:02x})"
                    );
                }
            }
            buf[0] = b'\'';
            for a in 0u8..128 {
                buf[1] = a;
                for c in *b" aElLe0\n'" {
                    buf[2] = c;
                    let s = std::str::from_utf8(&buf[..3]).unwrap();
                    assert_eq!(
                        lean_cuts(&parsed, s),
                        general_cuts(&parsed, s),
                        "{label} leading-apostrophe triple (', 0x{a:02x}, 0x{c:02x})"
                    );
                }
            }

            let leaders: [u8; 9] = *b"aZ0 \n\r!/\x00";
            for b in 0u8..128 {
                for &lead in &leaders {
                    buf[0] = lead;
                    buf[1] = b;
                    buf[2] = b'a';
                    let s = std::str::from_utf8(&buf[..3]).unwrap();
                    assert_eq!(
                        lean_cuts(&parsed, s),
                        general_cuts(&parsed, s),
                        "{label} after class 0x{lead:02x} byte 0x{b:02x}"
                    );
                    buf[0] = b;
                    buf[1] = lead;
                    buf[2] = b;
                    let s2 = std::str::from_utf8(&buf[..3]).unwrap();
                    assert_eq!(
                        lean_cuts(&parsed, s2),
                        general_cuts(&parsed, s2),
                        "{label} first/last byte 0x{b:02x} mid 0x{lead:02x}"
                    );
                }
            }

            let targeted = [
                "don't DON'T Don't it's IT'S we're WE'RE we'Re they've THEY'VE they'Ve",
                "I'm I'M you'll YOU'LL you'Ll he'd HE'D x're X'RE x'll X'LL x've X'VE",
                "a's A'S a't A'T a'm A'M a'd A'D a'x A'X 's 're '' '",
                "0 12 123 1234 1234567 a123 123a A123B",
                "a/b a//b !/ !/\n ?\r\n  \r\n\t\n  \t  a   ",
                "   a",
                "    \n",
                "     ",
                "\t\t\t\t\t\t\t\t\tx",
                "abcdefghijk ABCDEFGHIJK AbCdEfGhIjK",
                "$$$ +++ <=> ^`|~ $a +123 ~  \n",
                "A_1 A_'s AA_B_1 __1 _'s +A_1 +A_'re a_b_c_d_e_f_g_h A_B_C_D_E_F_G_H",
            ];
            for sample in targeted {
                assert_eq!(
                    lean_cuts(&parsed, sample),
                    general_cuts(&parsed, sample),
                    "{label} sample={sample:?}"
                );
            }
            for spaces in 1..=12 {
                for tail in ["", "a", "A", "1", "!", "\n", "\r\n", "\t"] {
                    let s = format!("{}{tail}", " ".repeat(spaces));
                    assert_eq!(
                        lean_cuts(&parsed, &s),
                        general_cuts(&parsed, &s),
                        "{label} spaces={spaces} tail={tail:?}"
                    );
                }
            }
            let bound_text =
                "Don't stop! A_1 12345  $$$   a/b\r\nWe're testing 512B bounds. ".repeat(10);
            for len in (0..=16).chain(62..=66).chain(126..=130).chain(509..=515) {
                let slice = &bound_text[..len];
                assert_eq!(
                    lean_cuts(&parsed, slice),
                    general_cuts(&parsed, slice),
                    "{label} boundary len={len}"
                );
            }
        }
    }

    #[test]
    fn the_lean_scan_leaves_short_pieces_to_the_block_pass() {
        let parsed = Pattern::parse(CL100K).expect("parses");
        let text = "let x = a[1]; // one, two\n".repeat(64);
        let by_scanner: Vec<(usize, usize)> = parsed.find_iter(&text).collect();
        let mut cut = Vec::new();
        let stopped = parsed.for_each_match::<true, _>(&text, false, |s, e| cut.push((s, e)));
        assert!(stopped < text.len(), "the lean scan left");
        assert_eq!(cut.last().map(|&(_, end)| end), Some(stopped));
        let rest = &text[stopped..];
        let reader = parsed.by_blocks(rest).expect("a reader by blocks");
        reader.for_each_match(rest, false, |s, e| cut.push((stopped + s, stopped + e)));
        assert_eq!(cut, by_scanner);
    }

    #[test]
    fn the_block_pass_cuts_text_as_the_scanner_does() {
        const PARTS: &[&str] = &[
            " ",
            "  ",
            "   ",
            "    ",
            "\n",
            "\n\n",
            "\r\n",
            "\t",
            "\t\t",
            "\x0B",
            "\x0C",
            "\"",
            "'",
            "'s",
            "'S",
            "'ll",
            "'LL",
            "'ve",
            "'re",
            "'d",
            "'m",
            "'t",
            "'x",
            "'r",
            "'l",
            "'v",
            "'rex",
            "'sox",
            ":",
            ",",
            ".",
            "{",
            "}",
            "[",
            "]",
            "(",
            ")",
            "-",
            "_",
            "a",
            "Word",
            "1",
            "22",
            "333",
            "4444",
            "55555",
            "7777777",
            "x",
            "ABC",
            "/",
            "//",
            ".../",
            "\n/",
            "I'M",
            "WE'LL",
            "don't",
            " \n",
            "  \n  ",
            ".\n",
            ".\n\n  ",
            ",\n    \"k\": ",
            "\n    ",
            "\x01",
            "\x7F",
            " .",
            " 's",
            "\t.",
            "\t's",
            " a",
            "\ta",
            "\n a",
            ". a",
            ".a",
            "..a",
            " 1",
            "1a",
            "a1",
        ];
        const RUNS: &[u8] = b"aZ7 \t\n\r.'\"\x0B\x0Cstlrevmd\x01\x7F,";
        const BEYOND: &[&str] = &["é", "中", "\u{A0}", "😀", "\u{2028}", "ſ"];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut begun_inside = 0;
        for pattern in [CL100K, QWEN2, QWEN35, TWO_DIGITS, ANY_DIGITS] {
            let parsed = Pattern::parse(pattern).expect("parses");
            let Matcher::Template(scanner) = &parsed.matcher else {
                panic!("the template's scanner: {pattern}");
            };
            assert!(scanner.blocks, "{pattern}");
            for round in 0..1000 {
                let (shaped, ascii) = (round % 2 == 0, round % 3 != 0);
                let mut text = String::new();
                let len = block::MIN_BYTES + (pseudo_random(&mut state) % 1500) as usize;
                while text.len() < len {
                    let pick = pseudo_random(&mut state);
                    // No non-ASCII in the first two blocks: the encoder gets a reader only if a
                    // sampled place begins an ASCII stretch.
                    if !ascii && pick.is_multiple_of(400) && text.len() >= 2 * block::BLOCK {
                        text.push_str(BEYOND[(pick >> 8) as usize % BEYOND.len()]);
                    } else if shaped {
                        text.push_str(PARTS[(pick >> 8) as usize % PARTS.len()]);
                    } else {
                        let c = RUNS[(pick >> 8) as usize % RUNS.len()];
                        let run = match pseudo_random(&mut state) % 32 {
                            0..=19 => 1,
                            20..=25 => 2,
                            26..=29 => 3 + pseudo_random(&mut state) % 6,
                            30 => 20 + pseudo_random(&mut state) % 50,
                            _ => 60 + pseudo_random(&mut state) % 90,
                        };
                        text.extend(std::iter::repeat_n(char::from(c), run as usize));
                    }
                }
                let by_scanner: Vec<(usize, usize)> = parsed.find_iter(&text).collect();
                let mut by_blocks = Vec::new();
                let reader = parsed.by_blocks(&text).expect("a reader by blocks");
                let words = round % 4 == 1;
                reader.for_each_match(&text, words, |s, e| by_blocks.push((s, e)));
                assert_eq!(by_blocks, by_scanner, "pattern {pattern:?} text {text:?}");
                let inside = pseudo_random(&mut state) % by_scanner.len() as u64;
                for first in [0, inside as usize] {
                    let from = by_scanner[first].0;
                    let mut cut = Vec::new();
                    let open = block::pieces(
                        text.as_bytes(),
                        from,
                        scanner.digit_cap,
                        |pos| clitic_match(&parsed.classes, &text, pos, &scanner.clitics),
                        &mut |start, end| cut.push((start, end)),
                    );
                    assert_eq!(
                        (cut.as_slice(), open),
                        (
                            &by_scanner[first..first + cut.len()],
                            by_scanner[first + cut.len()].0
                        ),
                        "from {from}: pattern {pattern:?} text {text:?}"
                    );
                    if first == 0 && shaped && ascii {
                        let whole = (text.len() / block::BLOCK - 1) * block::BLOCK;
                        let within = by_scanner
                            .iter()
                            .filter(|(start, _)| (1..whole).contains(start));
                        assert_eq!(
                            cut.len(),
                            within.count(),
                            "pattern {pattern:?} text {text:?}"
                        );
                    }
                    begun_inside += usize::from(first > 0 && !cut.is_empty());
                }
            }
        }
        assert!(
            begun_inside > 500,
            "the pass begins inside a text: {begun_inside}"
        );
        let text = "word ".repeat(block::MIN_BYTES);
        let template = Pattern::parse(CL100K).expect("parses");
        assert!(template.by_blocks(&text).is_some());
        assert!(template.by_blocks(&text[..block::MIN_BYTES - 1]).is_none());
        let cyrillic = "слово ".repeat(block::MIN_BYTES);
        assert!(template.by_blocks(&cyrillic).is_none());
        let late = format!("{}{text}", "я".repeat(block::SAMPLE / 2));
        let reader = template
            .by_blocks(&late)
            .expect("a stretch at the second place");
        let mut cut = Vec::new();
        reader.for_each_match(&late, false, |s, e| cut.push((s, e)));
        assert_eq!(cut, template.find_iter(&late).collect::<Vec<_>>());
        let step = 2 * block::SAMPLE;
        let stretch = &text[..2 * block::BLOCK];
        let rest = "я".repeat((block::PLACES * step - stretch.len()) / 'я'.len_utf8());
        let stretch_at = |at: usize| format!("{}{stretch}{}", &rest[..at], &rest[at..]);
        assert!(template.by_blocks(&stretch_at(step)).is_some());
        assert!(template.by_blocks(&stretch_at(block::SAMPLE)).is_none());
        let lead = "ab ".repeat(40);
        let tail = " cd".repeat(200);
        for beyond in ["\u{A0}", "\u{2028}", "é"] {
            let declined = format!("{lead}\n{}{beyond}\n x{tail}", " ".repeat(140));
            let reader = template
                .by_blocks(&declined)
                .expect("a stretch at the first place");
            let mut cut = Vec::new();
            reader.for_each_match(&declined, false, |s, e| cut.push((s, e)));
            assert_eq!(
                cut,
                template.find_iter(&declined).collect::<Vec<_>>(),
                "{beyond:?}"
            );
        }
        let to_the_end = format!("{}\n{}", "ab ".repeat(168), " ".repeat(140));
        let by_scanner: Vec<(usize, usize)> = template.find_iter(&to_the_end).collect();
        let Matcher::Template(scanner) = &template.matcher else {
            panic!("the template's scanner");
        };
        let mut cut = Vec::new();
        let open = block::pieces(
            to_the_end.as_bytes(),
            0,
            scanner.digit_cap,
            |pos| clitic_match(&template.classes, &to_the_end, pos, &scanner.clitics),
            &mut |start, end| cut.push((start, end)),
        );
        let (last, before_last) = by_scanner.split_last().expect("pieces");
        assert_eq!((cut.as_slice(), open), (before_last, last.0));
        for other in [
            CL100K.replace(r"[\r\n]*", r"[\r\n/]*"),
            CL100K.replace(r"\p{L}+", "[A-Za-z]+"),
        ] {
            let parsed = Pattern::parse(&other).expect("parses");
            let Matcher::Template(scanner) = &parsed.matcher else {
                panic!("the template's scanner: {other}");
            };
            assert!(!scanner.blocks, "{other}");
            assert!(parsed.by_blocks(&text).is_none(), "{other}");
        }
        let program = Pattern::parse(r"\s+").expect("parses");
        assert!(program.by_blocks(&text).is_none());
    }

    #[test]
    fn the_scanner_agrees_with_the_program_and_the_engine_on_shaped_text() {
        const PARTS: &[&str] = &[
            " ", "  ", "   ", "\n", "\n\n", "\r\n", "\t", "\u{A0}", "\u{2028}", "\u{3000}", "\"",
            "'", "'s", "'S", "'ll", "'LL", "'ve", "'re", "'d", "'m", "'t", "'x", "'ſ", ":", ",",
            ".", "{", "}", "[", "]", "(", ")", "-", "_", "a", "Word", "ſ", "é", "ß", "1", "22",
            "333", "4444", "٣", "²", "中", "ก", "\u{301}", "\u{93E}", "😀", "\u{200D}", "\u{FE0F}",
            "x", "ABC", "AbC", "aBC", "ǅx", "xǅ", "ʰa", "Aʰ", "中A", "A中", "\u{301}A", "/", "//",
            ".../", "\n/", "I'M", "WE'LL", "'S",
        ];
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for pattern in [
            QWEN2,
            QWEN35,
            CL100K,
            TWO_DIGITS,
            ANY_DIGITS,
            CASED,
            TEKKEN,
            CASED_ONE_DIGIT,
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert!(!matches!(parsed.matcher, Matcher::Program), "{pattern}");
            let program = parsed.program_only();
            for round in 0..2000 {
                let text: String = (0..1 + round % 40)
                    .map(|_| PARTS[(pseudo_random(&mut state) % PARTS.len() as u64) as usize])
                    .collect();
                let ours: Vec<(usize, usize)> = parsed.find_iter(&text).collect();
                assert_eq!(
                    ours,
                    program.find_iter(&text).collect::<Vec<_>>(),
                    "the program; pattern {pattern:?} text {text:?}"
                );
                assert_eq!(
                    ours,
                    oracle_matches(pattern, &text),
                    "the engine; pattern {pattern:?} text {text:?}"
                );
            }
        }
    }

    #[test]
    fn a_template_that_opens_with_a_run_cuts_as_the_program_and_the_engine_do() {
        const PARTS: &[&str] = &[
            "中", "中文", "汉字", "漢字", "㐀", "豈", "𠀀", "𮯰", "々", "〻", "〇", "〡", "〸",
            "⺀", "⿕", "あ", "ア", "ー", "한", "。", "、", "〆", "a", "word", "Word", "WORD",
            "wORD", "iPhone", "McDonald", "é", "É", "ß", "ſ", "ǅx", "xǅ", "ʰa", "Aʰ", "я", "Я",
            "α", "Ω", "ก", "क", "ा", "\u{301}", "\u{93E}", "1", "22", "333", "4444", "٣", "²", "Ⅷ",
            " ", "  ", "\t", "\n", "\n\n", "\r\n", "\u{A0}", "\u{2028}", "\u{3000}", ".", ",", "!",
            "?", "-", "_", "(", ")", "[", "]", "{", "}", "\"", "/", "...", "，", "😀", "\u{200D}",
            "\u{FE0F}", "\u{FFFD}", "'", "'s", "'S", "'t", "'re", "'RE", "'ve", "'m", "'ll", "'LL",
            "'d", "'x", "'ſ", "’s", "中A", "A中", "a中b", "中1", "1〇", "〇1", "!⺀", "⺀!", "⺀a",
            " 中", "中 ", "中's", "中\n", "\n中",
        ];
        const LONG: &[&str] = &[
            "abcdefghijklmnopqrstuvwxyz",
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            "HTTPServer",
            "          ",
        ];
        let parts: Vec<&str> = PARTS.iter().chain(LONG).copied().collect();
        let symbols = format!(r"\p{{S}}+|{CASED}");
        let numbers = format!(r"\p{{N}}+|{TEKKEN}");
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        for pattern in [KIMI, symbols.as_str(), numbers.as_str()] {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert!(matches!(parsed.matcher, Matcher::Cased(_)), "{pattern}");
            let program = parsed.program_only();
            let engine = SysRegex::new(pattern).expect("the engine compiles the pattern");
            for round in 0..3000 {
                let text: String = (0..1 + round % 40)
                    .map(|_| parts[(pseudo_random(&mut state) % parts.len() as u64) as usize])
                    .collect();
                let expected: Vec<(usize, usize)> = engine.find_iter(&text).collect();
                assert_eq!(
                    program.find_iter(&text).collect::<Vec<_>>(),
                    expected,
                    "the program; pattern {pattern:?} text {text:?}"
                );
                assert_eq!(
                    parsed.find_iter(&text).collect::<Vec<_>>(),
                    expected,
                    "the scanner; pattern {pattern:?} text {text:?}"
                );
                for words in [false, true] {
                    let mut ours = Vec::new();
                    let stopped = parsed.for_each_match::<false, _>(&text, words, |start, end| {
                        ours.push((start, end));
                    });
                    assert_eq!(
                        (&ours, stopped),
                        (&expected, text.len()),
                        "the loop, word scans {words}; pattern {pattern:?} text {text:?}"
                    );
                }
                if round % 16 != 0 {
                    continue;
                }
                for (cut, _) in text.char_indices() {
                    for part in [&text[..cut], &text[cut..]] {
                        assert_eq!(
                            parsed.find_iter(part).collect::<Vec<_>>(),
                            engine.find_iter(part).collect::<Vec<_>>(),
                            "a cut text; pattern {pattern:?} text {part:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_byte_level_scanner_agrees_with_the_program_and_the_engine() {
        const PARTS: &[&str] = &[
            " ", "  ", "   ", "\t", "\t\t", "\n", "\n\n", "\r", "\r\n", " \n", "\n ", " \t ",
            "\u{B}", "\u{C}", "\u{1C}", "\u{85}", "\u{A0}", "\u{1680}", "\u{2003}", "\u{2028}",
            "\u{2029}", "\u{202F}", "\u{205F}", "\u{3000}", "'", "''", "'s", "'S", "'t", "'T",
            "'re", "'RE", "'rE", "'ve", "'VE", "'m", "'M", "'ll", "'LL", "'l", "'d", "'D", "'x",
            "'ſ", "a", "b", "s", "t", "I", "Word", "word", "ABC", "é", "ß", "ſ", "Ω", "中", "文",
            "ก", "𐍈", "𝐀", "0", "1", "22", "333", "4444", "٣", "²", "½", "𝟗", ".", ",", "!", "?",
            ":", ";", "-", "_", "\"", "(", ")", "[", "]", "{", "}", "/", "...", "\u{301}",
            "\u{93E}", "😀", "\u{200D}", "\u{FE0F}",
        ];
        const TEXTS: &[&str] = &[
            "", " ", "  ", "\n", "\t\n ", "a", " a", "  a", "a ", "a  ", "a \n", "a\n\n", "\t\ta",
            " \ta", "a \t", "1", " 1", "  1", "1 ", " .", "  .", ". ", "'", "' ", " '", "'s",
            " 's", "'S", "''s", "I'm", "x'ſ", "a1b2", " a1 b2 ", "é ٣ ½", "中 文", "𝐀𝟗", "😀 ",
        ];
        let parsed = Pattern::parse(GPT2).expect("parses");
        let program = parsed.program_only();
        let check = |text: &str| {
            let expected = oracle_matches(GPT2, text);
            assert_eq!(
                program.find_iter(text).collect::<Vec<_>>(),
                expected,
                "the program; text {text:?}"
            );
            let scanned = parsed.split_matches(text).expect("the split's scanner");
            assert_eq!(
                scanned.collect::<Vec<_>>(),
                expected,
                "the scanner; text {text:?}"
            );
        };
        for text in TEXTS {
            check(text);
        }
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..4000 {
            let text: String = (0..1 + round % 40)
                .map(|_| PARTS[(pseudo_random(&mut state) % PARTS.len() as u64) as usize])
                .collect();
            check(&text);
        }
    }

    #[test]
    fn the_byte_level_scanner_agrees_with_the_engine_where_classes_overlap() {
        const OVERLAPPING: &str = "ab|ac|[ab]?[bc]+|[cd]?[de]+|[ef]?[fg]+|[gh]+(?![hi])|[hi]+";
        const ALPHABET: [char; 11] = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', ' '];
        let parsed = Pattern::parse(OVERLAPPING).expect("parses");
        let program = parsed.program_only();
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for round in 0..4000 {
            let text: String = (0..1 + round % 24)
                .map(|_| ALPHABET[(pseudo_random(&mut state) % ALPHABET.len() as u64) as usize])
                .collect();
            let expected = oracle_matches(OVERLAPPING, &text);
            assert_eq!(
                program.find_iter(&text).collect::<Vec<_>>(),
                expected,
                "the program; text {text:?}"
            );
            let scanned = parsed.split_matches(&text).expect("the scanner");
            assert_eq!(
                scanned.collect::<Vec<_>>(),
                expected,
                "the scanner; text {text:?}"
            );
        }
    }

    #[test]
    fn matches_agree_with_the_engine_on_clitics_and_whitespace_runs() {
        let texts = [
            "I'm sure they'RE here, it'S fine, we'll see, you'd know, I've, don't, isn'T",
            "I'ſ and WE'LL and it'ſ and 'ſ'ſ",
            "a  b   c\n\n\nd \n e\r\n\r\nf  \n  g",
            "   leading and trailing   ",
            "tabs\t\tand\u{A0}nbsp\u{3000}ideographic\u{2028}sep",
            "123456789 ١٢٣٤ ๑๒๓ 1,234.56",
            "日本語のテキストと한국어와中文混在",
            "e\u{301}cole ka\u{93E} th\u{E31}\u{E48} b\u{9BE}",
            "snake_case-kebab.dot/slash\\back `tick` ~tilde~ [br] {cu} (pa) <an>",
            "emoji 😀👍🏽 and ✨ and \u{FE0F} and \u{200D}",
            "",
            "\n",
            " ",
            "'",
            "''s",
        ];
        for pattern in PATTERNS {
            let parsed = Pattern::parse(pattern).expect("parses");
            for text in texts {
                let ours: Vec<(usize, usize)> = parsed.find_iter(text).collect();
                assert_eq!(
                    ours,
                    oracle_matches(pattern, text),
                    "pattern {pattern:?} text {text:?}"
                );
            }
        }
    }

    #[test]
    fn long_runs_do_not_recurse_per_character() {
        let parsed = Pattern::parse(QWEN35).expect("parses");
        let spaces = " ".repeat(2_000_000);
        let ours: Vec<(usize, usize)> = parsed.find_iter(&spaces).collect();
        assert_eq!(ours, vec![(0, 2_000_000)]);
        let digits = "7".repeat(300_000);
        assert_eq!(parsed.find_iter(&digits).count(), 300_000);
        let mixed = "\n".repeat(100_000) + &" ".repeat(100_000) + "x";
        let ours: Vec<(usize, usize)> = parsed.find_iter(&mixed).collect();
        assert_eq!(ours, oracle_matches(QWEN35, &mixed));
    }

    #[test]
    fn patterns_that_can_match_empty_are_declined() {
        assert_eq!(
            oracle_matches(r"\p{N}*", "ab1"),
            vec![(0, 0), (1, 1), (2, 3)]
        );
        for (pattern, text) in [
            (r"\p{N}*", "ab1"),
            (r"a?", "ab1"),
            (r"(?i:'s)?", "x's y"),
            (r"\s*|\p{L}+", "ab 1"),
            (r"\p{N}{0,3}", "ab12"),
            (r"(?!\S)", "a b"),
            (r"a*b*", "ab1"),
            (r"(?:\p{L}+)?", "ab 1"),
            (r"", "ab"),
            (r"a|", "ab"),
            (r"\A", "ab"),
            (r"\z", "ab"),
            (r"\G", "ab"),
            (r"\A\d*", "ab1"),
            (r"\G|a", "ab"),
            (r"\d(?=\d{3}+\z)|\z", "1234"),
        ] {
            if let Some(parsed) = Pattern::parse(pattern) {
                assert_eq!(
                    parsed.find_iter(text).collect::<Vec<_>>(),
                    oracle_matches(pattern, text),
                    "{pattern:?} is accepted but matches {text:?} differently from the engine"
                );
            }
            assert!(
                Pattern::parse(pattern).is_none(),
                "{pattern:?} can match empty and must be declined"
            );
        }
    }

    #[test]
    fn the_choice_stack_holds_a_pattern_at_its_limit_and_declines_one_past_it() {
        let at_limit = "a?".repeat(MAX_CHOICES) + "b";
        let parsed = Pattern::parse(&at_limit).expect("parses at the limit");
        for text in [
            "a".repeat(MAX_CHOICES) + "b",
            "a".repeat(MAX_CHOICES - 1) + "b",
            "ab b".into(),
        ] {
            assert_eq!(
                parsed.find_iter(&text).collect::<Vec<_>>(),
                oracle_matches(&at_limit, &text),
                "{text:?}"
            );
        }
        assert!(Pattern::parse(&("a?".repeat(MAX_CHOICES + 1) + "b")).is_none());
        let wide = (0..MAX_CHOICES)
            .map(|_| "a?b")
            .collect::<Vec<_>>()
            .join("|");
        assert!(Pattern::parse(&wide).is_some());
    }

    #[test]
    fn optional_groups_whose_body_can_match_empty_agree_with_the_engine() {
        for (pattern, text) in [
            (r"(?:\p{N}*|x)?x", "xx 1x x"),
            (r"(?:\p{N}*|x)?y", "xy 2y y"),
            (r"(?:\p{N}*){1}x", "x 1x 22x"),
            (r"(?:\p{N}*)?x", "x 1x 22x"),
            (r"(?:x|\p{N}*)?x", "xx 1x x"),
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert_eq!(
                parsed.find_iter(text).collect::<Vec<_>>(),
                oracle_matches(pattern, text),
                "pattern {pattern:?} text {text:?}"
            );
        }
    }

    #[test]
    fn possessive_runs_never_give_back() {
        assert_eq!(oracle_matches(r"a++a", "aaa"), Vec::<(usize, usize)>::new());
        assert_eq!(oracle_matches(r"a+a", "aaa"), vec![(0, 3)]);
        for (pattern, text) in [
            (r"a++a|a", "aaa b"),
            (r"a*+a|a", "aaa"),
            (r"a?+a|x", "aa x a"),
            (r"[^x]?+x|x", "ax xx x"),
            (r"\p{L}++\p{N}|\p{L}", "ab1 ab a"),
            (r" ?[^\s\p{L}\p{N}]++[\r\n]*|\s", " !!\n ?\r\n x"),
            (
                POSSESSIVE_CLITIC_CLASS,
                "it's 'S don't 'LL x'veY  a1 2,3 \n\n  x \r\n 'ſ",
            ),
            (
                CLITIC_CLASS,
                "it's 'S don't 'LL x'veY  a1234 2,3 \n\n  x \r\n 'ſ",
            ),
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert_eq!(
                parsed.find_iter(text).collect::<Vec<_>>(),
                oracle_matches(pattern, text),
                "pattern {pattern:?} text {text:?}"
            );
        }
        let mut parser = Parser {
            chars: "a++b+".chars().peekable(),
            classes: Vec::new(),
            case_insensitive: false,
            groups_ahead: Vec::new(),
            captured: false,
            bare_interval_repeat: false,
            word: None,
        };
        let root = parser.parse_alternation().expect("parses");
        assert_eq!(choices(&root), 1);
        for pattern in [
            r"(?:ab)++",
            r"(?:ab|c)?+",
            r"(?:'s)*+",
            r"a{2}+",
            r"a{1,3}+",
            r"a{2,}+",
        ] {
            assert!(Pattern::parse(pattern).is_none(), "{pattern}");
        }
    }

    #[test]
    fn case_insensitive_letter_classes_fold_each_letter() {
        for pattern in [
            r"'(?i:[sdmt]|ll|ve|re)",
            r"(?i:[sdmt])",
            r"(?i:[kK]|x)",
            r"(?i:[tT]|a[sd])",
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            for text in ["'S 'd 'LL 'ſ 'ß 'K '\u{212A}", "x K \u{212A} k t as AD aß"] {
                assert_eq!(
                    parsed.find_iter(text).collect::<Vec<_>>(),
                    oracle_matches(pattern, text),
                    "pattern {pattern:?} text {text:?}"
                );
            }
            let mut state = 0x5EED_0000_1234_5678u64;
            for round in 0..500 {
                let text = random_text(&mut state, 1 + round % 24);
                assert_eq!(
                    parsed.find_iter(&text).collect::<Vec<_>>(),
                    oracle_matches(pattern, &text),
                    "pattern {pattern:?} text {text:?}"
                );
            }
        }
        for pattern in [
            r"(?i:[a-z])",
            r"(?i:[s\p{L}])",
            r"(?i:[^s])",
            r"(?i:[sé])",
            r"(?i:[s1])",
            r"(?i:[s\s])",
            r"(?i:[st]s)",
            r"(?i:f[fil])",
            r"(?i:[sx][st])",
        ] {
            assert!(Pattern::parse(pattern).is_none(), "{pattern}");
        }
    }

    #[test]
    fn case_insensitive_groups_decline_classes_and_non_ascii_literals() {
        assert_eq!(
            oracle_matches(r"(?i:[a-z]+)", "ABC \u{17F} \u{212A}"),
            vec![(0, 3), (4, 6), (7, 10)]
        );
        assert_eq!(oracle_matches(r"(?i:é)", "É"), vec![(0, 2)]);
        for (pattern, text) in [
            (r"(?i:[a-z]+)", "ABC \u{17F} \u{212A}"),
            (r"(?i:[s\p{Ll}]|ll)", "'S 'LL"),
            (r"(?i:\p{Ll})", "A"),
            (r"(?i:é)", "É"),
            (r"(?i:'[a-z])", "'S"),
            (r"(?i:ǆ)", "Ǆ ǅ"),
        ] {
            if let Some(parsed) = Pattern::parse(pattern) {
                assert_eq!(
                    parsed.find_iter(text).collect::<Vec<_>>(),
                    oracle_matches(pattern, text),
                    "{pattern:?} is accepted but matches {text:?} differently from the engine"
                );
            }
            assert!(
                Pattern::parse(pattern).is_none(),
                "{pattern:?} must be declined"
            );
        }
    }

    #[test]
    fn case_insensitive_groups_decline_lookaheads_and_multi_character_folds() {
        assert_eq!(
            oracle_matches(r"(?i:'s(?![a-z]))", "'sA 'sb 's"),
            vec![(8, 10)]
        );
        assert_eq!(oracle_matches(r"(?i:ss)", "ß"), vec![(0, 2)]);
        assert_eq!(oracle_matches(r"(?i:'st)", "'ﬆ"), vec![(0, 4)]);
        for (pattern, text) in [
            (r"(?i:'s(?![a-z]))", "'sA 'sb 's"),
            (r"(?i:'s(?!\p{Ll}))", "'sA"),
            (r"(?i:'s(?!\S))", "'sA 's"),
            (r"(?i:ss)", "ß ẞ ss"),
            (r"(?i:'st|'ss)", "'ﬆ 'ß"),
            (r"(?i:fi|fl|ff)", "ﬁ ﬂ ﬀ"),
            (r"(?i:ffi)", "ﬃ"),
            (r"(?i:'s|'t|'re|'ve|'m|'ll|'d|'st)", "'ﬅ"),
        ] {
            if let Some(parsed) = Pattern::parse(pattern) {
                assert_eq!(
                    parsed.find_iter(text).collect::<Vec<_>>(),
                    oracle_matches(pattern, text),
                    "{pattern:?} is accepted but matches {text:?} differently from the engine"
                );
            }
            assert!(
                Pattern::parse(pattern).is_none(),
                "{pattern:?} must be declined"
            );
        }
        for pattern in [QWEN2, QWEN35, CL100K, CASED] {
            assert!(Pattern::parse(pattern).is_some(), "{pattern}");
        }
    }

    #[test]
    fn a_long_digit_run_is_measured_once_whatever_follows() {
        let run = "1".repeat(4096);
        let arabic = "\u{663}".repeat(301);
        for pattern in [
            DIGIT_GROUPS,
            r"\d{2}(?=(?:\d{3})*\b)|\d|[a-z]+",
            r"\d{1,3}(?=(?:\d{3})*\b)|\d{1,2}(?=(?:\d{2})*\b)|[a-z]+",
        ] {
            let parsed = Pattern::parse(pattern).expect("parses");
            for text in [
                format!("{run}a"),
                run.clone(),
                format!("{run} x"),
                format!("{}a", &run[..3999]),
                format!("{arabic}a {arabic}"),
                format!("{run}a{}", &run[..300]),
                "12 123 1234a 12345 123456 1234567a 1,234,567.89x".to_owned(),
            ] {
                let ours: Vec<(usize, usize)> = parsed.find_iter(&text).collect();
                assert_eq!(
                    ours,
                    oracle_matches(pattern, &text),
                    "{pattern} on {} bytes",
                    text.len()
                );
            }
        }
    }

    #[test]
    fn group_repeats_and_long_runs_on_a_small_stack() {
        let worker = std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                for pattern in [
                    r"(?:\r?\n)+x",
                    r"(?: ?\p{L})+\p{N}",
                    r"(?:ab)*",
                    r"(?:ab|c){2,}",
                    r"(?:'s){1,3}",
                ] {
                    assert!(Pattern::parse(pattern).is_none(), "{pattern}");
                }
                let text = "\r\n".repeat(50_000) + &" x".repeat(50_000) + &"'s".repeat(5_000);
                for pattern in [GPT2, QWEN35, CASED, LINE_BREAK_RUNS, JOINED_LETTER_RUNS] {
                    let parsed = Pattern::parse(pattern).expect("parses");
                    let ours: Vec<(usize, usize)> = parsed.find_iter(&text).collect();
                    assert_eq!(ours, oracle_matches(pattern, &text), "{pattern}");
                }
            })
            .expect("spawn");
        worker
            .join()
            .expect("the matcher must not overflow a small stack");
    }

    #[test]
    fn the_plane_bitmap_agrees_with_the_tables() {
        let plane = || (0u32..0x1_0000).filter_map(char::from_u32);
        for &(bit, table) in &CATEGORY_TABLES {
            let class = Class {
                categories: bit,
                ..Class::default()
            }
            .finish();
            for c in plane() {
                let code = u32::from(c);
                assert_eq!(
                    class.contains(c),
                    in_ranges(table, code),
                    "category {bit:#x} at U+{code:04X}"
                );
            }
        }
        let negated = Class {
            negated: true,
            categories: CAT_LETTER | CAT_MARK,
            ranges: vec![(0x80, 0x9F), (0x3000, 0x303F), (0x1F600, 0x1F64F)],
            ..Class::default()
        }
        .finish();
        for c in plane() {
            let code = u32::from(c);
            assert_eq!(
                negated.contains(c),
                negated.contains_slow(code),
                "the negated class at U+{code:04X}"
            );
        }
        let beyond = [
            '\u{1F600}',
            '\u{1F3FD}',
            '\u{20000}',
            '\u{E0001}',
            '\u{10FFFF}',
        ];
        for pattern in PATTERNS {
            let parsed = Pattern::parse(pattern).expect("the pattern parses");
            for (i, class) in parsed.classes().iter().enumerate() {
                let sample = (0u32..0x1_0000)
                    .step_by(7)
                    .filter_map(char::from_u32)
                    .chain(POOL.iter().copied())
                    .chain(beyond);
                for c in sample {
                    let code = u32::from(c);
                    assert_eq!(
                        class.contains(c),
                        class.contains_slow(code),
                        "{pattern}: class {i} at U+{code:04X}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_search_passes_over_characters_outside_the_opening_class() {
        const ALPHABET: [char; 16] = [
            '1',
            '2',
            '7',
            '\u{663}',
            'a',
            'b',
            'c',
            'x',
            ' ',
            '\u{e9}',
            '\u{6f22}',
            '\u{304b}',
            '\u{1F600}',
            '!',
            '.',
            '\n',
        ];
        let mut texts: Vec<String> = [
            "",
            "x",
            "7",
            "12",
            "123",
            "123 begins",
            "ends on 123",
            "abc123def4567",
            "no digit at all, only words",
            "\u{e9}123\u{1F600}456\u{6f22}",
            "\u{663}\u{664}\u{665} 12 345",
            "aabx abab cx",
            "\u{6f22}\u{5b57}\u{304b}\u{306a} kana \u{30ab}",
            "!!.. a.b",
        ]
        .iter()
        .map(|text| (*text).to_string())
        .collect();
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..400 {
            let len = (pseudo_random(&mut state) % 24) as usize;
            texts.push(
                (0..len)
                    .map(|_| ALPHABET[(pseudo_random(&mut state) % ALPHABET.len() as u64) as usize])
                    .collect(),
            );
        }
        let agrees = |pattern: &str, opens: bool| {
            let parsed = Pattern::parse(pattern).expect("parses");
            assert!(matches!(parsed.matcher, Matcher::Program), "{pattern}");
            assert_eq!(parsed.opens_with.is_some(), opens, "{pattern}");
            for text in &texts {
                assert_eq!(
                    parsed.find_iter(text).collect::<Vec<_>>(),
                    oracle_matches(pattern, text),
                    "{pattern} on {text:?}"
                );
            }
        };
        for pattern in [
            "[0-9][0-9][0-9]",
            r"\p{N}+",
            DIGITS,
            CJK,
            "[!-/]+",
            "[a-c]+x",
            r"\p{Nd}{2}x?",
        ] {
            agrees(pattern, true);
        }
        for pattern in [" ?[a-z]+", r"\p{N}?x", "ab|[0-9]+"] {
            agrees(pattern, false);
        }
    }
}
