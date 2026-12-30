//! One pass that cuts text as a three-stage `Split` chain (digit groups, one-class runs, a
//! six-alternative template) does; each stage sees only the pieces of the one before it.

use super::{
    block,
    pattern::{concat, plain_class, previous_boundary, repeat, Class, Node},
    scan::{Bits, Roles, WordScan},
    Pieces, Stage,
};

#[derive(Debug, Clone, Copy)]
#[repr(u8)]
enum Role {
    Digit,
    Run,
    PunctLead,
    PunctLetter,
    Lead,
    Word,
    PunctSpace,
    Punct,
    PunctBreak,
    BreakSpace,
    Break,
    TrailSpace,
    NotTrail,
    Space,
}

const ROLES: usize = 14;

/// The characters that end a stretch between the first two stages' pieces: every decision of
/// the template inside such a stretch reads one as the end of the text.
const STAGE_STOP: Bits = Role::Digit.bit() | Role::Run.bit();

/// A group with none of these bits is one piece; the lead-in and the space before punctuation are
/// left out, since each opens a match only before a character holding one of these bits.
const GROUP_CUTS: Bits = Role::Run.bit()
    | Role::PunctLead.bit()
    | Role::Word.bit()
    | Role::Punct.bit()
    | Role::BreakSpace.bit()
    | Role::Break.bit()
    | Role::TrailSpace.bit()
    | Role::Space.bit();

/// The template's roles in the order [`Part::Template`] lists their classes,
/// which is the order of their bits after the two stage classes.
const TEMPLATE_ROLES: [Role; ROLES - 2] = [
    Role::PunctLead,
    Role::PunctLetter,
    Role::Lead,
    Role::Word,
    Role::PunctSpace,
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
pub(super) enum Part {
    Run { class: usize, max: u32 },
    Template([usize; ROLES - 2]),
}

impl Part {
    pub(super) fn recognize(root: &Node) -> Option<Self> {
        match root {
            Node::Class(class) => Some(Self::Run {
                class: *class,
                max: 1,
            }),
            Node::ClassRepeat {
                class,
                min: 1,
                max,
                possessive: false,
            } => Some(Self::Run {
                class: *class,
                max: *max,
            }),
            Node::Alt { alternatives, .. } => {
                let [punct_letters, word, punct, breaks, trail, space] = alternatives.as_slice()
                else {
                    return None;
                };
                let [punct_lead, letter_run] = concat(punct_letters)? else {
                    return None;
                };
                let [lead, word_run] = concat(word)? else {
                    return None;
                };
                let [punct_space, punct_run, punct_break] = concat(punct)? else {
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
                Some(Self::Template([
                    plain_class(punct_lead)?,
                    repeat(letter_run, 1, u32::MAX)?,
                    repeat(lead, 0, 1)?,
                    repeat(word_run, 1, u32::MAX)?,
                    repeat(punct_space, 0, 1)?,
                    repeat(punct_run, 1, u32::MAX)?,
                    repeat(punct_break, 0, u32::MAX)?,
                    repeat(break_space, 0, u32::MAX)?,
                    repeat(break_run, 1, u32::MAX)?,
                    repeat(trail_space, 1, u32::MAX)?,
                    *not_trail,
                    repeat(space, 1, u32::MAX)?,
                ]))
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OtherRoute {
    AsciiWords,
    GeneralWords,
    BlocksBytewise,
    GeneralBytewise,
}

#[derive(Debug, Clone)]
pub(super) struct Scanner {
    roles: Roles,
    digits: u32,
    /// Word scans need that no stop class holds an ASCII character of the scanned sets, so a word
    /// of members never hides a stop.
    word_scans: bool,
    blocks: bool,
}

impl Scanner {
    pub(super) fn recognize(stages: &[Stage]) -> Option<Self> {
        let [first, second, third] = stages else {
            return None;
        };
        if stages
            .iter()
            .any(|stage| stage.pieces != Pieces::MatchesAndGaps)
        {
            return None;
        }
        let Some(Part::Run {
            class: digit,
            max: digits,
        }) = first.pattern.part()
        else {
            return None;
        };
        let Some(Part::Run {
            class: run,
            max: u32::MAX,
        }) = second.pattern.part()
        else {
            return None;
        };
        let Some(Part::Template(template)) = third.pattern.part() else {
            return None;
        };
        let mut classes: Vec<&Class> = Vec::with_capacity(ROLES);
        classes.push(&first.pattern.classes()[*digit]);
        classes.push(&second.pattern.classes()[*run]);
        for (role, class) in TEMPLATE_ROLES.iter().zip(template) {
            debug_assert_eq!(*role as usize, classes.len());
            classes.push(&third.pattern.classes()[*class]);
        }
        let roles = Roles::build(&classes);
        let word_scans = roles.ascii_members(STAGE_STOP) & WordScan::MEMBERS == 0;
        let blocks = Self::reads_ascii_as_blocks(&roles, *digits);
        tracing::debug!(
            word_scans,
            blocks,
            "the native encode path takes the chain scanner"
        );
        Some(Self {
            roles,
            digits: *digits,
            word_scans,
            blocks,
        })
    }

    /// [`block`]'s pass computes starts from the plain ASCII sets, so every role must hold exactly
    /// its ASCII set; the digit bound must fit a block's shifts.
    fn reads_ascii_as_blocks(roles: &Roles, digits: u32) -> bool {
        let ascii = |test: &dyn Fn(u8) -> bool| {
            (0..128u8)
                .filter(|&code| test(code))
                .fold(0u128, |set, code| set | (1 << code))
        };
        let letters = ascii(&block::is_letter);
        let digit_set = ascii(&block::is_digit);
        let spaces = ascii(&block::is_space);
        let breaks = ascii(&block::is_break);
        let controls = ascii(&|code| code.is_ascii_control()) & !spaces;
        let punct = !(letters | digit_set | spaces | controls);
        [
            (Role::Digit, digit_set),
            (Role::Run, 0),
            (Role::PunctLead, punct),
            (Role::PunctLetter, letters),
            (Role::Lead, !(letters | punct | breaks)),
            (Role::Word, letters),
            (Role::PunctSpace, 1 << b' '),
            (Role::Punct, punct),
            (Role::PunctBreak, breaks),
            (Role::BreakSpace, spaces),
            (Role::Break, breaks),
            (Role::TrailSpace, spaces),
            (Role::NotTrail, !spaces),
            (Role::Space, spaces),
        ]
        .into_iter()
        .all(|(role, set)| roles.ascii_members(role.bit()) == set)
            && (digits < u64::BITS || digits == u32::MAX)
    }

    #[cfg(test)]
    pub(super) fn pieces<F: FnMut(usize, usize)>(&self, text: &str, words: bool, f: F) {
        if words && self.by_blocks(text, true) {
            self.pieces_block_words(text, f);
        } else {
            self.pieces_other(text, words, text.is_ascii(), f);
        }
    }

    /// Caller must ensure [`Self::by_blocks`]`(text, true)` holds: otherwise the fixed ASCII pass
    /// does not match this scanner's cuts.
    pub(super) fn pieces_block_words<F: FnMut(usize, usize)>(&self, text: &str, mut f: F) {
        debug_assert!(self.by_blocks(text, true));
        self.pieces_by_blocks::<true, F>(text, &mut f);
    }

    /// Route once the word-block path is ruled out; checks the text for bytewise blocks.
    #[inline(always)]
    fn other_route(&self, text: &str, words: bool, ascii: bool) -> OtherRoute {
        if words {
            if ascii {
                OtherRoute::AsciiWords
            } else {
                OtherRoute::GeneralWords
            }
        } else if self.by_blocks(text, false) {
            OtherRoute::BlocksBytewise
        } else {
            OtherRoute::GeneralBytewise
        }
    }

    /// When `words` is true, the caller has already ruled out [`Self::by_blocks`]`(text, true)`.
    /// When `ascii` is true, `text` must be pure ASCII (`text.is_ascii()`).
    pub(super) fn pieces_other<F: FnMut(usize, usize)>(
        &self,
        text: &str,
        words: bool,
        ascii: bool,
        mut f: F,
    ) {
        match self.other_route(text, words, ascii) {
            OtherRoute::AsciiWords => {
                debug_assert!(!self.by_blocks(text, true));
                self.pieces_as::<true, true, F>(text, &mut f);
            }
            OtherRoute::GeneralWords => {
                debug_assert!(!self.by_blocks(text, true));
                self.pieces_as::<true, false, F>(text, &mut f);
            }
            OtherRoute::BlocksBytewise => self.pieces_by_blocks::<false, F>(text, &mut f),
            OtherRoute::GeneralBytewise => self.pieces_as::<false, false, F>(text, &mut f),
        }
    }

    #[inline]
    pub(super) fn by_blocks(&self, text: &str, words: bool) -> bool {
        self.blocks
            && text.len() >= block::MIN_BYTES
            && (words || text.len() >= block::SAMPLE)
            && block::has_stretch(text.as_bytes())
    }

    /// The pass may begin at any piece start: no template rule reads text before a piece's start,
    /// and a first-stage group begins at each of its cuts.
    #[inline(never)]
    fn pieces_by_blocks<const WORDS: bool, F: FnMut(usize, usize)>(&self, text: &str, f: &mut F) {
        #[cfg(test)]
        super::Walks::count_chain_by_blocks(WORDS);
        let mut pos = 0;
        let mut walk = 2 * block::BLOCK;
        while pos < text.len() {
            let open = block::chain_pieces(text.as_bytes(), pos, self.digits, f);
            // The pass reads two blocks before it cuts one, so only a stretch of four blocks says
            // the text reads by blocks here.
            walk = if open - pos >= 4 * block::BLOCK {
                2 * block::BLOCK
            } else {
                (2 * walk).min(block::MAX_WALK)
            };
            pos = self.pieces_from::<WORDS, true, false, F>(text, open, open + walk, f);
        }
    }

    #[inline(never)]
    fn aside<F: FnMut(usize, usize)>(f: &mut F, start: usize, end: usize) {
        f(start, end);
    }

    #[inline(never)]
    fn pieces_as<const WORDS: bool, const ASCII: bool, F: FnMut(usize, usize)>(
        &self,
        text: &str,
        f: &mut F,
    ) {
        #[cfg(test)]
        super::Walks::count_chain_as(WORDS, ASCII);
        self.pieces_from::<WORDS, false, ASCII, F>(text, 0, usize::MAX, f);
    }

    /// With `BOUNDED`, stops at the first piece start at or behind `until` and returns it (the
    /// text's length when there is none).
    #[inline(always)]
    fn pieces_from<
        const WORDS: bool,
        const BOUNDED: bool,
        const ASCII: bool,
        F: FnMut(usize, usize),
    >(
        &self,
        text: &str,
        from: usize,
        until: usize,
        f: &mut F,
    ) -> usize {
        if ASCII {
            debug_assert!(
                text.is_ascii(),
                "the chain ASCII scan reads no byte beyond ASCII"
            );
        }
        let mut pos = from;
        while let Some((c, len)) = self.roles.at_by::<ASCII>(text, pos) {
            if BOUNDED && pos >= until {
                break;
            }
            let after = pos + len;
            pos = if c & Role::Digit.bit() != 0 {
                let mut end = after;
                let mut count = 1;
                let mut any = c;
                while count < self.digits {
                    match self.roles.at_by::<ASCII>(text, end) {
                        Some((d, n)) if d & Role::Digit.bit() != 0 => {
                            any |= d;
                            end += n;
                            count += 1;
                        }
                        _ => break,
                    }
                }
                if any & GROUP_CUTS == 0 {
                    Self::aside(f, pos, end);
                } else {
                    self.group_pieces::<WORDS, ASCII, F>(text, pos, end, f);
                }
                end
            } else if c & Role::Run.bit() != 0 {
                // A run that the next digit ends, since the first stage cut there.
                let mut end = after;
                let mut every = c;
                while let Some((d, n)) = self.roles.at_by::<ASCII>(text, end) {
                    if d & Role::Run.bit() == 0 || d & Role::Digit.bit() != 0 {
                        break;
                    }
                    every &= d;
                    end += n;
                }
                if every & Role::Word.bit() != 0 && c & Role::PunctLead.bit() == 0 {
                    Self::aside(f, pos, end);
                    end
                } else {
                    self.template_pieces::<WORDS, false, ASCII, F>(text, pos, end, 0, usize::MAX, f)
                }
            } else {
                self.template_pieces::<WORDS, BOUNDED, ASCII, F>(
                    text,
                    pos,
                    text.len(),
                    STAGE_STOP,
                    until,
                    f,
                )
            };
        }
        pos
    }

    #[inline(never)]
    fn group_pieces<const WORDS: bool, const ASCII: bool, F: FnMut(usize, usize)>(
        &self,
        text: &str,
        start: usize,
        end: usize,
        f: &mut F,
    ) {
        let mut pos = start;
        while pos < end {
            let Some((c, len)) = self.roles.at_by::<ASCII>(text, pos) else {
                break;
            };
            let run = c & Role::Run.bit() != 0;
            let mut piece_end = pos + len;
            while piece_end < end {
                match self.roles.at_by::<ASCII>(text, piece_end) {
                    Some((d, n)) if (d & Role::Run.bit() != 0) == run => piece_end += n,
                    _ => break,
                }
            }
            self.template_pieces::<WORDS, false, ASCII, F>(text, pos, piece_end, 0, usize::MAX, f);
            pos = piece_end;
        }
    }

    /// With `stop` bits, the template cuts up to the first character holding one of them, read as
    /// the end of the text; returns where the piece ended.
    fn template_pieces<
        const WORDS: bool,
        const BOUNDED: bool,
        const ASCII: bool,
        F: FnMut(usize, usize),
    >(
        &self,
        text: &str,
        start: usize,
        end: usize,
        stop: Bits,
        until: usize,
        f: &mut F,
    ) -> usize {
        let piece = &text[start..end];
        let mut gap = 0;
        let mut pos = 0;
        while let Some((c, len)) = self.at_in::<ASCII>(piece, pos, stop) {
            match self.template_match::<WORDS, ASCII>(piece, pos, c, len, stop) {
                Some(matched) => {
                    if gap < pos {
                        Self::aside(f, start + gap, start + pos);
                    }
                    f(start + pos, start + matched);
                    pos = matched;
                    gap = matched;
                    if BOUNDED && start + matched >= until {
                        break;
                    }
                }
                None => pos += len,
            }
        }
        if gap < pos {
            Self::aside(f, start + gap, start + pos);
        }
        start + pos
    }

    #[inline(always)]
    fn at_in<const ASCII: bool>(
        &self,
        text: &str,
        pos: usize,
        stop: Bits,
    ) -> Option<(Bits, usize)> {
        self.roles
            .at_by::<ASCII>(text, pos)
            .filter(|(bits, _)| bits & stop == 0)
    }

    #[inline(always)]
    fn run_end_in<const ASCII: bool>(
        &self,
        text: &str,
        pos: usize,
        bit: Bits,
        stop: Bits,
    ) -> usize {
        self.roles.run_end_in_by::<ASCII>(text, pos, bit, stop)
    }

    #[inline(always)]
    fn run<const SCAN: u8, const WORDS: bool, const ASCII: bool>(
        &self,
        text: &str,
        pos: usize,
        bit: Bits,
        stop: Bits,
    ) -> usize {
        debug_assert!(stop & !STAGE_STOP == 0, "stop holds only stage stop bits");
        if WORDS && self.word_scans {
            self.roles
                .run_end_as_in_by::<SCAN, ASCII>(text, pos, bit, stop)
        } else {
            self.run_end_in::<ASCII>(text, pos, bit, stop)
        }
    }

    /// Takes the first of the six alternatives that matches, as the engine picks it; a character
    /// holding one of `stop` is the end of the text.
    #[inline(always)]
    fn template_match<const WORDS: bool, const ASCII: bool>(
        &self,
        text: &str,
        pos: usize,
        c: Bits,
        len: usize,
        stop: Bits,
    ) -> Option<usize> {
        let after = pos + len;
        if c & Role::PunctLead.bit() != 0 {
            if let Some((d, n)) = self.at_in::<ASCII>(text, after, stop) {
                if d & Role::PunctLetter.bit() != 0 {
                    return Some(self.run::<{ WordScan::LETTERS }, WORDS, ASCII>(
                        text,
                        after + n,
                        Role::PunctLetter.bit(),
                        stop,
                    ));
                }
            }
        }
        if c & Role::Lead.bit() != 0 {
            if let Some((d, n)) = self.at_in::<ASCII>(text, after, stop) {
                if d & Role::Word.bit() != 0 {
                    return Some(self.run::<{ WordScan::LETTERS }, WORDS, ASCII>(
                        text,
                        after + n,
                        Role::Word.bit(),
                        stop,
                    ));
                }
            }
        }
        if c & Role::Word.bit() != 0 {
            return Some(self.run::<{ WordScan::LETTERS }, WORDS, ASCII>(
                text,
                after,
                Role::Word.bit(),
                stop,
            ));
        }
        if c & Role::PunctSpace.bit() != 0 {
            if let Some((d, n)) = self.at_in::<ASCII>(text, after, stop) {
                if d & Role::Punct.bit() != 0 {
                    let end = self.run_end_in::<ASCII>(text, after + n, Role::Punct.bit(), stop);
                    return Some(self.run_end_in::<ASCII>(text, end, Role::PunctBreak.bit(), stop));
                }
            }
        }
        if c & Role::Punct.bit() != 0 {
            let end = self.run_end_in::<ASCII>(text, after, Role::Punct.bit(), stop);
            return Some(self.run_end_in::<ASCII>(text, end, Role::PunctBreak.bit(), stop));
        }
        // The greedy whitespace run gives back to the last position where a line break stands,
        // inside the run or right after it.
        let mut end = pos;
        let mut last_break = None;
        loop {
            match self.at_in::<ASCII>(text, end, stop) {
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
            return Some(self.run_end_in::<ASCII>(text, start, Role::Break.bit(), stop));
        }
        // The greedy run gives back its last character while a non-space follows it, down to one.
        if c & Role::TrailSpace.bit() != 0 {
            let mut end = self.run::<{ WordScan::SPACES }, WORDS, ASCII>(
                text,
                after,
                Role::TrailSpace.bit(),
                stop,
            );
            loop {
                match self.at_in::<ASCII>(text, end, stop) {
                    Some((d, _)) if d & Role::NotTrail.bit() != 0 => {}
                    _ => return Some(end),
                }
                let shorter = if ASCII {
                    end - 1
                } else {
                    previous_boundary(text, end)
                };
                if shorter == pos {
                    break;
                }
                end = shorter;
            }
        }
        if c & Role::Space.bit() != 0 {
            return Some(self.run::<{ WordScan::SPACES }, WORDS, ASCII>(
                text,
                after,
                Role::Space.bit(),
                stop,
            ));
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use tokenizers::{
        pre_tokenizers::{
            sequence::Sequence,
            split::{Split, SplitPattern},
            PreTokenizerWrapper,
        },
        OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer, SplitDelimiterBehavior,
    };

    use super::{
        super::{
            pattern::Pattern,
            tests::{pseudo_random, staged},
            Pieces, Stage,
        },
        *,
    };

    const DIGITS: &str = r"\p{N}{1,3}";
    const ONE_DIGIT: &str = r"\p{N}";
    const RUNS: &str = "[一-龥぀-ゟ゠-ヿ]+";
    const HEX: &str = "[0-9a-f]{1,3}";
    const LETTERS: &str = "[a-z]+";
    const TEMPLATE: &str = "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
    const GPT4: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

    fn stage(pattern: &str, pieces: Pieces) -> Stage {
        Stage {
            pattern: Pattern::parse(pattern).expect("parses"),
            pieces,
            digits: false,
        }
    }

    fn chain(patterns: &[&str]) -> Vec<Stage> {
        patterns
            .iter()
            .map(|p| stage(p, Pieces::MatchesAndGaps))
            .collect()
    }

    fn scanned(scanner: &Scanner, text: &str) -> Vec<(usize, usize)> {
        let mut pieces = Vec::new();
        scanner.pieces(text, true, &mut |start, end| pieces.push((start, end)));
        let mut bytewise = Vec::new();
        scanner.pieces(text, false, &mut |start, end| bytewise.push((start, end)));
        assert_eq!(
            pieces, bytewise,
            "the word scans and the byte loop cut {text:?} alike"
        );
        if text.is_ascii() {
            let mut ascii_words = Vec::new();
            scanner.pieces_as::<true, true, _>(text, &mut |s, e| ascii_words.push((s, e)));
            assert_eq!(pieces, ascii_words, "ASCII word scan cuts {text:?} alike");
            let mut ascii_bytes = Vec::new();
            scanner.pieces_as::<false, true, _>(text, &mut |s, e| ascii_bytes.push((s, e)));
            assert_eq!(pieces, ascii_bytes, "ASCII byte scan cuts {text:?} alike");
        }
        pieces
    }

    fn engine(patterns: &[&str], text: &str) -> Vec<(usize, usize)> {
        let stages: Vec<(&str, SplitDelimiterBehavior)> = patterns
            .iter()
            .map(|p| (*p, SplitDelimiterBehavior::Isolated))
            .collect();
        engine_with(&stages, text)
    }

    fn engine_with(stages: &[(&str, SplitDelimiterBehavior)], text: &str) -> Vec<(usize, usize)> {
        let sequence = Sequence::new(
            stages
                .iter()
                .map(|(p, behavior)| {
                    PreTokenizerWrapper::Split(
                        Split::new(SplitPattern::Regex((*p).to_owned()), *behavior, false)
                            .expect("split"),
                    )
                })
                .collect(),
        );
        let mut pretokenized = PreTokenizedString::from(text);
        sequence
            .pre_tokenize(&mut pretokenized)
            .expect("the engine splits");
        pretokenized
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(_, (start, end), _)| (start, end))
            .collect()
    }

    #[test]
    fn a_merged_stage_walks_as_the_engine_glues() {
        const LINE_BREAKS: &str = r"(?:\r?\n)+(?!\r?\n)";
        let stages = [
            stage(LINE_BREAKS, Pieces::MatchesWithNextGap),
            stage(GPT4, Pieces::MatchesAndGaps),
        ];
        let patterns = [
            (LINE_BREAKS, SplitDelimiterBehavior::MergedWithNext),
            (GPT4, SplitDelimiterBehavior::Isolated),
        ];
        for text in [
            "one\ntwo\r\nthree\rfour",
            "\n\nlead and trail\n",
            "\r\n\r\n\n",
            "a\n1\r\nb 22\n\n33 x",
            "    indented\n\tcode\n\n",
            "no break at all",
            "\n",
        ] {
            assert_eq!(
                staged(&stages, text),
                engine_with(&patterns, text),
                "text {text:?}"
            );
            assert_eq!(
                staged(&stages[..1], text),
                engine_with(&patterns[..1], text),
                "the stage alone; text {text:?}"
            );
        }
    }

    const PARTS: &[&str] = &[
        "1",
        "22",
        "333",
        "4444",
        "55555",
        "123456789012",
        "٣",
        "١٢٣٤",
        "๒๓",
        "²",
        "½",
        "中",
        "中文",
        "日本語の文章",
        "龥",
        "あ",
        "ん",
        "カタ",
        "カタ・カナ",
        "ー",
        "゛",
        "゜",
        "゠",
        "ヽ",
        "\u{3040}",
        "か\u{3099}",
        "ก",
        "กข",
        "ก\u{E31}\u{E48}",
        "क\u{93E}",
        "b\u{9BE}",
        "é",
        "e\u{301}",
        "한",
        "я",
        "α",
        " ",
        "  ",
        "   ",
        "\n",
        "\n\n",
        "\r\n",
        "\t",
        "\u{A0}",
        "\u{2028}",
        "\u{3000}",
        "\"",
        "'",
        "'s",
        "'S",
        "'ll",
        ".",
        ",",
        ":",
        "{",
        "}",
        "[",
        "]",
        "(",
        ")",
        "-",
        "_",
        "/",
        "~",
        "@x",
        "#tag",
        "a",
        "Word",
        "ſ",
        "ß",
        "😀",
        "👍🏽",
        "\u{200D}",
        "\u{FE0F}",
        "\u{FFFD}",
        "\u{0}",
        "\u{7F}",
        "\u{AD}",
        "x",
    ];

    fn shaped_text(state: &mut u64, parts: usize) -> String {
        (0..parts)
            .map(|_| PARTS[(pseudo_random(state) % PARTS.len() as u64) as usize])
            .collect()
    }

    #[test]
    fn the_walk_by_blocks_cuts_as_the_scanner_alone() {
        const PLAIN: &[&str] = &[
            "a",
            "b",
            "word",
            "Word",
            "x",
            "I",
            " ",
            " ",
            " ",
            "  ",
            "   ",
            "\t",
            "\t\t",
            "\n",
            "\n",
            "\r\n",
            "\n\n",
            " \n",
            "\n ",
            "\n  ",
            "\n\t",
            "1",
            "22",
            "333",
            "4444",
            "55555",
            "7777777",
            " 1",
            "  1",
            "   22",
            "\t1",
            "\n 1",
            "\n  1",
            ".",
            ",",
            "!",
            "?",
            "'",
            "'s",
            "'re",
            "'ll",
            "(",
            ")",
            "((",
            " (",
            " .",
            "._",
            "-",
            "--",
            "\"",
            ".\n",
            "!\r\n\r\n",
            "don't",
            "x.y",
            "_",
            "$",
            "+",
            "=",
            "\u{b}",
            "\u{c}",
        ];
        const ODD: &[&str] = &[
            "\u{1}",
            "\u{7f}",
            "\u{1}a",
            "\u{0}",
            "\u{e9}",
            "\u{65e5}\u{672c}",
            "\u{30ab}\u{30fb}",
            "\u{44f}",
            "\u{2014}",
            "\u{a0}",
            "\u{663}",
            "\u{3000}",
            "\u{1f600}",
        ];
        let shipped = Scanner::recognize(&chain(&[DIGITS, RUNS, TEMPLATE])).expect("the scanner");
        assert!(
            shipped.blocks,
            "the shipped chain reads plain ASCII by blocks"
        );
        let one = Scanner::recognize(&chain(&[ONE_DIGIT, RUNS, TEMPLATE])).expect("the scanner");
        assert!(one.blocks, "a one-digit first stage reads by blocks too");
        let overlapping =
            Scanner::recognize(&chain(&[HEX, LETTERS, TEMPLATE])).expect("the scanner");
        assert!(
            !overlapping.blocks,
            "a digit class holding a-f keeps the scanner"
        );
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for scanner in [&shipped, &one] {
            for round in 0..3000usize {
                let odd_every = [0u64, 64, 8][round % 3];
                let mut text = String::new();
                let parts = (150 + round % 250) * if round % 8 == 7 { 8 } else { 1 };
                for _ in 0..parts {
                    let pick = pseudo_random(&mut state);
                    let pool = if odd_every != 0 && (pick >> 32).is_multiple_of(odd_every) {
                        ODD
                    } else {
                        PLAIN
                    };
                    text.push_str(pool[(pick % pool.len() as u64) as usize]);
                }
                let mut alone = Vec::new();
                scanner.pieces_as::<false, false, _>(&text, &mut |start, end| {
                    alone.push((start, end));
                });
                let mut by_blocks = Vec::new();
                scanner.pieces_by_blocks::<false, _>(&text, &mut |start, end| {
                    by_blocks.push((start, end));
                });
                assert_eq!(by_blocks, alone, "text {text:?}");
                by_blocks.clear();
                scanner.pieces_by_blocks::<true, _>(&text, &mut |start, end| {
                    by_blocks.push((start, end));
                });
                assert_eq!(by_blocks, alone, "with the word scans; text {text:?}");
            }
        }
        let plain = "word, 12  345 (x) don't\n  go ".repeat(40);
        let mut cut = 0;
        let open = block::chain_pieces(plain.as_bytes(), 0, 3, &mut |_, _| cut += 1);
        assert!(
            cut > 100 && open + 3 * block::BLOCK >= plain.len(),
            "{cut} pieces, open at {open} of {}",
            plain.len()
        );
    }

    /// Blanks behind a line break that fill the block behind their first blank: whether that
    /// blank starts a piece hangs on the byte that ends the run, which the pass reads past the next
    /// block.
    #[test]
    fn a_block_of_blanks_behind_a_line_break_is_cut_as_the_engine_cuts_it() {
        const ENDS: &[&str] = &[
            "", "x", "1", "1\n", "\u{1}", "\n", "\r", "\u{e9}", "\u{663}", "\u{a0}\n",
        ];
        const BLANKS: [usize; 5] = [
            block::BLOCK - 1,
            block::BLOCK,
            block::BLOCK + 1,
            2 * block::BLOCK,
            3 * block::BLOCK,
        ];
        let words = "word ".repeat(40);
        for patterns in [[DIGITS, RUNS, TEMPLATE], [ONE_DIGIT, RUNS, TEMPLATE]] {
            let scanner = Scanner::recognize(&chain(&patterns)).expect("the scanner");
            assert!(scanner.blocks, "the chain reads plain ASCII by blocks");
            for shift in 0..block::BLOCK {
                let lead = &words[..2 * block::BLOCK + shift];
                for blanks in BLANKS {
                    let run = " ".repeat(blanks);
                    for ends_in in ENDS {
                        for tail in ["", words.as_str()] {
                            let text = format!("{lead}\n{run}{ends_in}{tail}");
                            let cut = engine(&patterns, &text);
                            let mut alone = Vec::new();
                            scanner.pieces_as::<false, false, _>(&text, &mut |start, end| {
                                alone.push((start, end));
                            });
                            assert_eq!(alone, cut, "the scanner alone; text {text:?}");
                            let mut by_blocks = Vec::new();
                            scanner.pieces_by_blocks::<false, _>(&text, &mut |start, end| {
                                by_blocks.push((start, end));
                            });
                            assert_eq!(by_blocks, cut, "by blocks; text {text:?}");
                            by_blocks.clear();
                            scanner.pieces_by_blocks::<true, _>(&text, &mut |start, end| {
                                by_blocks.push((start, end));
                            });
                            assert_eq!(by_blocks, cut, "with the word scans; text {text:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_text_is_read_by_blocks_only_with_an_ascii_stretch() {
        let scanner = Scanner::recognize(&chain(&[DIGITS, RUNS, TEMPLATE])).expect("the scanner");
        let ascii = "word ".repeat(block::MIN_BYTES);
        assert!(scanner.by_blocks(&ascii, true));
        assert!(!scanner.by_blocks(&ascii[..block::MIN_BYTES - 1], true));
        assert!(ascii.len() < block::SAMPLE);
        assert!(!scanner.by_blocks(&ascii, false));
        let cyrillic = "слово ".repeat(block::MIN_BYTES);
        assert!(cyrillic.len() >= block::SAMPLE);
        assert!(!scanner.by_blocks(&cyrillic, true));
        assert!(!scanner.by_blocks(&cyrillic, false));
        let late = format!("{}{ascii}", "я".repeat(block::SAMPLE / 2));
        assert!(scanner.by_blocks(&late, true));
        assert!(scanner.by_blocks(&late, false));
        let overlapping =
            Scanner::recognize(&chain(&[HEX, LETTERS, TEMPLATE])).expect("the scanner");
        assert!(!overlapping.by_blocks(&ascii, true));
    }

    #[test]
    fn the_chain_takes_the_scanner_and_other_stage_lists_do_not() {
        let scanner = Scanner::recognize(&chain(&[DIGITS, RUNS, TEMPLATE]))
            .expect("the chain takes the scanner");
        assert_eq!(scanner.digits, 3);
        let one = Scanner::recognize(&chain(&[ONE_DIGIT, RUNS, TEMPLATE]))
            .expect("a one-digit first stage takes the scanner");
        assert_eq!(one.digits, 1);
        let overlapping = Scanner::recognize(&chain(&[HEX, LETTERS, TEMPLATE]))
            .expect("overlapping classes take the scanner");
        assert_eq!(overlapping.digits, 3);
        assert!(scanner.word_scans, "the shipped shape takes the word scans");
        assert!(
            !overlapping.word_scans,
            "a digit class holding a-f keeps the byte loop"
        );
        for role in [Role::PunctLetter, Role::Word] {
            assert_eq!(
                scanner.roles.scan_of(role.bit()),
                WordScan::LETTERS,
                "{role:?}"
            );
        }
        for role in [Role::TrailSpace, Role::Space] {
            assert_eq!(
                scanner.roles.scan_of(role.bit()),
                WordScan::SPACES,
                "{role:?}"
            );
        }
        for stages in [
            chain(&[DIGITS, TEMPLATE]),
            chain(&[TEMPLATE]),
            chain(&[DIGITS, RUNS, TEMPLATE, GPT4]),
            chain(&[RUNS, DIGITS, TEMPLATE]),
            chain(&[DIGITS, TEMPLATE, RUNS]),
            chain(&[DIGITS, RUNS, GPT4]),
            chain(&[DIGITS, r"[一-龥]{1,3}", TEMPLATE]),
            vec![
                stage(DIGITS, Pieces::MatchesAndGaps),
                stage(RUNS, Pieces::MatchesAndGaps),
                stage(TEMPLATE, Pieces::Matches),
            ],
            vec![
                stage(DIGITS, Pieces::Gaps),
                stage(RUNS, Pieces::MatchesAndGaps),
                stage(TEMPLATE, Pieces::MatchesAndGaps),
            ],
        ] {
            assert!(
                Scanner::recognize(&stages).is_none(),
                "{} stages",
                stages.len()
            );
        }
    }

    #[test]
    fn the_scanner_agrees_with_the_stage_programs_and_the_engine_on_shaped_text() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for patterns in [
            [DIGITS, RUNS, TEMPLATE],
            [ONE_DIGIT, RUNS, TEMPLATE],
            [HEX, LETTERS, TEMPLATE],
        ] {
            let stages = chain(&patterns);
            let scanner = Scanner::recognize(&stages).expect("the scanner");
            for round in 0..3000 {
                let text = shaped_text(&mut state, 1 + round % 40);
                let ours = scanned(&scanner, &text);
                assert_eq!(
                    ours,
                    staged(&stages, &text),
                    "the programs; chain {patterns:?} text {text:?}"
                );
                assert_eq!(
                    ours,
                    engine(&patterns, &text),
                    "the engine; chain {patterns:?} text {text:?}"
                );
            }
        }
    }

    #[test]
    fn overlapping_classes_cut_a_group_by_the_run_class_and_end_a_run_at_the_digit_class() {
        let patterns = [HEX, LETTERS, TEMPLATE];
        let stages = chain(&patterns);
        let scanner = Scanner::recognize(&stages).expect("the scanner");
        for (text, pieces) in [
            ("1a2", vec![(0, 1), (1, 2), (2, 3)]),
            ("ab12cd", vec![(0, 2), (2, 3), (3, 4), (4, 6)]),
            ("xd1", vec![(0, 1), (1, 2), (2, 3)]),
            ("abcdef", vec![(0, 3), (3, 6)]),
        ] {
            let ours = scanned(&scanner, text);
            assert_eq!(ours, pieces, "text {text:?}");
            assert_eq!(ours, staged(&stages, text), "the programs; text {text:?}");
            assert_eq!(ours, engine(&patterns, text), "the engine; text {text:?}");
        }
    }

    #[test]
    fn a_run_of_letters_and_a_plain_group_are_one_piece_and_the_stages_cut_the_others() {
        const LEAD_A: &str = "[!a][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
        for (patterns, text, pieces) in [
            ([DIGITS, RUNS, TEMPLATE], "日本語の文章", vec![(0, 18)]),
            ([DIGITS, RUNS, TEMPLATE], "か\u{3099}き", vec![(0, 9)]),
            (
                [DIGITS, RUNS, TEMPLATE],
                "カタ・カナ",
                vec![(0, 6), (6, 9), (9, 15)],
            ),
            (
                [DIGITS, RUNS, TEMPLATE],
                "あ゛い",
                vec![(0, 3), (3, 6), (6, 9)],
            ),
            ([DIGITS, RUNS, TEMPLATE], "123", vec![(0, 3)]),
            ([DIGITS, RUNS, TEMPLATE], "١٢٣٤", vec![(0, 6), (6, 8)]),
            ([DIGITS, "[a-zé]+", LEAD_A], "abé", vec![(0, 2), (2, 4)]),
            ([HEX, RUNS, TEMPLATE], "1a2", vec![(0, 2), (2, 3)]),
            (
                [r"[0-9 .]{1,3}", RUNS, TEMPLATE],
                "1.2",
                vec![(0, 1), (1, 2), (2, 3)],
            ),
            (
                [r"[0-9 .]{1,3}", RUNS, TEMPLATE],
                "1 2",
                vec![(0, 1), (1, 2), (2, 3)],
            ),
            (
                ["[0-9。]{1,3}", RUNS, TEMPLATE],
                "1。2",
                vec![(0, 1), (1, 4), (4, 5)],
            ),
        ] {
            let stages = chain(&patterns);
            let scanner = Scanner::recognize(&stages).expect("the scanner");
            let ours = scanned(&scanner, text);
            assert_eq!(ours, pieces, "chain {patterns:?} text {text:?}");
            assert_eq!(
                ours,
                staged(&stages, text),
                "the programs; chain {patterns:?} text {text:?}"
            );
            assert_eq!(
                ours,
                engine(&patterns, text),
                "the engine; chain {patterns:?} text {text:?}"
            );
        }
    }

    #[test]
    fn the_scanner_agrees_with_the_engine_on_prose_code_and_scripts() {
        let texts = [
            "The year 2024 had 366 days; 1,234,567 people and 3.14159 as pi.",
            "中文和English混合, 日本語のテキスト、カタカナ・ひらがな。한국어도 있다.",
            "deepseek_v3.2-exp: x = foo(a, b) + 42 * 7 // 3; return [x, y]\n\tif (x > 0) {\n\n\t\treturn;\n\t}\n",
            "ภาษาไทยไม่มีช่องว่างระหว่างคำ และตัวเลข ๑๒๓ กับ 456",
            "I'm sure they'RE here, it'S fine, we'll see, you'd know, I've, don't",
            "a  b   c\n\n\nd \n e\r\n\r\nf  \n  g 1 22 333 4444 55555 666666",
            "   leading and trailing   ",
            "snake_case-kebab.dot/slash\\back `tick` ~tilde~ [br] {cu} (pa) <an> @at #hash",
            "emoji 😀👍🏽 and ✨ and \u{FE0F} and \u{200D} and 中😀中 and 1😀2",
            "e\u{301}cole ka\u{93E} th\u{E31}\u{E48} b\u{9BE} か\u{3099}き\u{309A}",
            "２０２４年の数字と全角の１２３、半角の123、混在の1２3",
            "",
            "\n",
            " ",
            "'",
            "7",
            "中",
            "・",
        ];
        let patterns = [DIGITS, RUNS, TEMPLATE];
        let stages = chain(&patterns);
        let scanner = Scanner::recognize(&stages).expect("the scanner");
        for text in texts {
            let ours = scanned(&scanner, text);
            assert_eq!(ours, staged(&stages, text), "the programs; text {text:?}");
            assert_eq!(ours, engine(&patterns, text), "the engine; text {text:?}");
        }
    }

    #[test]
    fn long_runs_do_not_recurse_per_character() {
        let patterns = [DIGITS, RUNS, TEMPLATE];
        let scanner = Scanner::recognize(&chain(&patterns)).expect("the scanner");
        let spaces = " ".repeat(2_000_000);
        assert_eq!(scanned(&scanner, &spaces), vec![(0, 2_000_000)]);
        let digits = "7".repeat(300_000);
        assert_eq!(scanned(&scanner, &digits).len(), 100_000);
        let ideographs = "中".repeat(100_000);
        assert_eq!(scanned(&scanner, &ideographs), vec![(0, 300_000)]);
        let mixed = "\n".repeat(100_000) + &" ".repeat(100_000) + "x1中";
        assert_eq!(scanned(&scanner, &mixed), engine(&patterns, &mixed));
    }

    #[test]
    fn ascii_scan_matches_general_on_all_singles_pairs_triples_and_bounds() {
        let check = |s: &Scanner, label: &str, text: &str| {
            let (mut g, mut w, mut b) = (Vec::new(), Vec::new(), Vec::new());
            s.pieces_as::<true, false, _>(text, &mut |x, y| g.push((x, y)));
            s.pieces_as::<true, true, _>(text, &mut |x, y| w.push((x, y)));
            s.pieces_as::<false, true, _>(text, &mut |x, y| b.push((x, y)));
            assert_eq!(w, g, "{label} word {text:?}");
            assert_eq!(b, g, "{label} byte {text:?}");
            g
        };
        let stop_word_tpl = TEMPLATE.replace(r"[\p{L}\p{M}]+", r"[\p{L}\p{M}_]+");
        let chains = [
            ("shipped", [DIGITS, RUNS, TEMPLATE]),
            ("one_digit", [ONE_DIGIT, RUNS, TEMPLATE]),
            ("overlap_hex", [HEX, LETTERS, TEMPLATE]),
            ("stop_in_word", [r"[0-9_]{1,3}", RUNS, &stop_word_tpl]),
        ];
        let reps: &[u8] = b"aAZfG09!'/._ \n\r\t\x0b\x0c\x00\x1f\x7f";
        let bound_src =
            "foo_bar!1234  \t \r\n   don't a/b 99999 x_y  1  \n  tail!ABC 007 ".repeat(12);
        let long_runs: Vec<String> = [
            "a".repeat(25),
            " ".repeat(25),
            format!("x{}y", " ".repeat(25)),
            format!("{}!", "A".repeat(25)),
            "\x08".repeat(12),
            "\x0b\x0c\r".repeat(6),
            "\x0e".repeat(12),
            "\x1f".repeat(12),
            "@".repeat(12),
            "[".repeat(12),
            "`".repeat(12),
            "{".repeat(12),
        ]
        .into_iter()
        .collect();
        for (label, patterns) in chains {
            let scanner = Scanner::recognize(&chain(&patterns)).expect("recognizes");
            check(&scanner, label, "");
            let mut buf = [0u8; 3];
            let mut run = [0u8; 44];
            for a in 0u8..128 {
                buf[0] = a;
                check(&scanner, label, std::str::from_utf8(&buf[..1]).unwrap());
                for b in 0u8..128 {
                    buf[1] = b;
                    check(&scanner, label, std::str::from_utf8(&buf[..2]).unwrap());
                }
                for len in 1..=40 {
                    run[..len].fill(a);
                    check(&scanner, label, std::str::from_utf8(&run[..len]).unwrap());
                    if label == "shipped" {
                        run[len] = b'0';
                        run[len + 1] = b'!';
                        check(
                            &scanner,
                            label,
                            std::str::from_utf8(&run[..len + 2]).unwrap(),
                        );
                        run[0] = b'a';
                        run[1] = b'1';
                        run[2..len + 2].fill(a);
                        check(
                            &scanner,
                            label,
                            std::str::from_utf8(&run[..len + 2]).unwrap(),
                        );
                        run[len + 2] = b'0';
                        run[len + 3] = b'!';
                        check(
                            &scanner,
                            label,
                            std::str::from_utf8(&run[..len + 4]).unwrap(),
                        );
                    }
                }
            }
            for &a in reps {
                buf[0] = a;
                for &b in reps {
                    buf[1] = b;
                    for &c in reps {
                        buf[2] = c;
                        check(&scanner, label, std::str::from_utf8(&buf).unwrap());
                    }
                }
                let ch = a as char;
                for ctx in [
                    format!("{ch}ab12 "),
                    format!("ab {ch} 12"),
                    format!("ab12 {ch}"),
                ] {
                    check(&scanner, label, &ctx);
                }
            }
            for sample in long_runs.iter().map(String::as_str) {
                check(&scanner, label, sample);
            }
            for sample in [
                "1 12 123 1234 12345 1234567 a1234b",
                "!abc  !abc !!\r\n !a1 _abc_123_def 's 're ''",
                "   a",
                "   \n",
                "   \r\n",
                "    ",
                " \t  a",
                "  1",
                "   123",
                "\t\t\t\t\t\t\t\t\tx",
                "abcdefghij1234567890_klmnop",
            ] {
                assert_eq!(
                    check(&scanner, label, sample),
                    engine(&patterns, sample),
                    "{label}"
                );
            }
            for len in (0..=16)
                .chain(63..=65)
                .chain(block::MIN_BYTES - 2..=block::MIN_BYTES + 2)
            {
                check(&scanner, label, &bound_src[..len]);
            }
        }
    }

    #[test]
    fn route_and_512_byte_handoff_keep_non_ascii_and_blocks_separate() {
        let shipped = Scanner::recognize(&chain(&[DIGITS, RUNS, TEMPLATE])).expect("shipped");
        let overlap = Scanner::recognize(&chain(&[HEX, LETTERS, TEMPLATE])).expect("overlap");
        let ascii = "word 123 !abc ".repeat(64);
        for (len, want_blocks) in [
            (0, false),
            (block::MIN_BYTES - 1, false),
            (block::MIN_BYTES, true),
            (block::MIN_BYTES + 1, true),
        ] {
            let s = &ascii[..len];
            assert_eq!(shipped.by_blocks(s, true), want_blocks, "shipped {len}");
            assert_eq!(shipped.other_route(s, true, true), OtherRoute::AsciiWords);
            assert_eq!(
                shipped.other_route(s, true, false),
                OtherRoute::GeneralWords
            );
            assert!(!overlap.by_blocks(s, true), "overlap {len}");
            assert_eq!(overlap.other_route(s, true, true), OtherRoute::AsciiWords);
        }
        for sample in ["\u{80}abc", "ab\u{e9}cd", "abc中"] {
            assert!(!sample.is_ascii());
            assert_eq!(
                shipped.other_route(sample, true, false),
                OtherRoute::GeneralWords
            );
            assert_eq!(
                shipped.other_route(sample, false, false),
                OtherRoute::GeneralBytewise
            );
        }
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "beyond ASCII")]
    fn ascii_scan_rejects_non_ascii_byte_in_debug() {
        let shipped = Scanner::recognize(&chain(&[DIGITS, RUNS, TEMPLATE])).expect("shipped");
        shipped.pieces_as::<true, true, _>("ab\u{e9}cd", &mut |_, _| {});
    }
}
