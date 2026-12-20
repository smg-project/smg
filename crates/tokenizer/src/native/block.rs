//! Piece starts of the GPT-4 family's pre-tokenizer template on ASCII text, in 64-byte blocks; the
//! rules hold only where the template's classes are the plain ASCII sets.

pub(super) const BLOCK: usize = 64;

/// Below this size the scanner's own loop is as fast on text the processor has learned.
pub(super) const MIN_BYTES: usize = 8 * BLOCK;

pub(super) const MAX_WALK: usize = 64 * BLOCK;

/// Moves the flag in byte `i` of a word to bit `56 + i` of the product, no
/// two flags of the eight on one bit.
const GATHER: u64 = 0x0102_0408_1020_4080;

#[inline(always)]
pub(super) fn is_letter(byte: u8) -> bool {
    (byte | 0x20).wrapping_sub(b'a') < 26
}

#[inline(always)]
pub(super) fn is_digit(byte: u8) -> bool {
    byte.wrapping_sub(b'0') < 10
}

#[inline(always)]
pub(super) fn is_space(byte: u8) -> bool {
    byte == b' ' || byte.wrapping_sub(b'\t') < 5
}

#[inline(always)]
pub(super) fn is_break(byte: u8) -> bool {
    byte == b'\n' || byte == b'\r'
}

#[inline(always)]
fn gather(flags: &[u8; BLOCK]) -> u64 {
    let mut mask = 0;
    for (eighth, lanes) in flags.as_chunks::<8>().0.iter().enumerate() {
        mask |= (u64::from_le_bytes(*lanes).wrapping_mul(GATHER) >> 56) << (8 * eighth);
    }
    mask
}

#[derive(Clone, Copy)]
struct Masks {
    letters: u64,
    digits: u64,
    /// The literal space: the one whitespace a punctuation run takes.
    spaces: u64,
    whitespace: u64,
    breaks: u64,
}

impl Masks {
    /// The flag loop has no exit and no table, so the compiler emits it as vector compares.
    #[inline(always)]
    fn of(block: &[u8; BLOCK]) -> Self {
        let mut flags = [[0u8; BLOCK]; 3];
        for (at, &byte) in block.iter().enumerate() {
            flags[0][at] = u8::from(is_space(byte));
            flags[1][at] = u8::from(is_letter(byte) || byte == b' ');
            flags[2][at] = u8::from(is_digit(byte) || is_break(byte));
        }
        let whitespace = gather(&flags[0]);
        let first = gather(&flags[1]);
        let second = gather(&flags[2]);
        Self {
            letters: first & !whitespace,
            digits: second & !whitespace,
            spaces: first & whitespace,
            whitespace,
            breaks: second & whitespace,
        }
    }
}

#[derive(Default)]
struct Edge {
    letters: u64,
    digits: u64,
    spaces: u64,
    breaks: u64,
    punct: u64,
    rest: u64,
    lead_ins: u64,
    groups: u64,
    taking_breaks: bool,
    behind_clitics: u64,
}

/// Bit `i` is the bit of the character before `i`, the first one's from the block before, `last`.
#[inline(always)]
fn before(mask: u64, last: u64) -> u64 {
    (mask << 1) | (last >> 63)
}

/// Bit `i` is the bit of the character after `i`, the last one's from the block after, `first`.
#[inline(always)]
fn after(mask: u64, first: u64) -> u64 {
    (mask >> 1) | (first << 63)
}

impl Edge {
    /// `None` when a run of blanks behind a line break ends at a character beyond ASCII, which may
    /// be whitespace too: the scanner's to say.
    #[inline(always)]
    #[expect(clippy::too_many_arguments)]
    fn starts<const CHAIN: bool, C: Fn(usize) -> Option<usize>, R: Rules>(
        &mut self,
        text: &[u8],
        base: usize,
        block: &Masks,
        next: &Masks,
        digit_cap: u32,
        clitic_end: &C,
        rules: &mut R,
    ) -> Option<u64> {
        let (letters, digits, breaks) = (block.letters, block.digits, block.breaks);
        let blanks = block.whitespace & !breaks;
        let punct = !(letters | digits | block.whitespace);

        // One addition carries through each run of breaks that begins behind punctuation (or goes
        // on from the block before) and clears it.
        let behind_punct = before(punct, self.punct);
        let punct_starts = punct & !behind_punct & !before(block.spaces, self.spaces);
        let (sum, taking_breaks) =
            breaks.overflowing_add(breaks & (behind_punct | u64::from(self.taking_breaks)));
        let rest = block.whitespace & !(breaks & !sum);
        let (punct_starts, rest, taking_breaks) = rules.punct(
            block,
            self,
            punct,
            behind_punct,
            (punct_starts, rest, taking_breaks),
        );

        let run_starts = rest & !before(rest, self.rest);
        // The chain's template never sees a digit, so there a digit ends the text for this rule as
        // whitespace does.
        let (unseen, next_unseen) = if CHAIN { (digits, next.digits) } else { (0, 0) };
        let last_blanks = blanks & !after(block.whitespace | unseen, next.whitespace | next_unseen);
        let mut starts = punct_starts | run_starts | last_blanks;
        let mut behind_break = blanks & before(breaks, self.breaks) & !starts;
        while behind_break != 0 {
            let at = behind_break.trailing_zeros();
            behind_break &= behind_break - 1;
            let end = at + (blanks >> at).trailing_ones();
            let ends_in_break = if end < u64::BITS {
                (breaks >> end) & 1 != 0
            } else {
                let next_blanks = next.whitespace & !next.breaks;
                if next_blanks == u64::MAX {
                    let beyond = text[base + 2 * BLOCK..]
                        .iter()
                        .find(|&&byte| !is_space(byte) || is_break(byte));
                    match beyond {
                        Some(&byte) if byte.is_ascii() => is_break(byte),
                        Some(_) => return None,
                        None => false,
                    }
                } else {
                    (next.breaks >> next_blanks.trailing_ones()) & 1 != 0
                }
            };
            starts |= u64::from(!ends_in_break) << at;
        }

        let lead_ins = after(letters, next.letters) & (blanks | punct_starts);
        let word_starts =
            letters & !before(letters, self.letters) & !before(lead_ins, self.lead_ins);
        let mut behind_clitics = std::mem::take(&mut self.behind_clitics);
        let mut quotes = if CHAIN || R::OWN_CLITICS {
            0
        } else {
            lead_ins & punct_starts
        };
        while quotes != 0 {
            let at = base + quotes.trailing_zeros() as usize;
            quotes &= quotes - 1;
            if text[at] != b'\'' {
                continue;
            }
            let behind =
                clitic_end(at).filter(|&end| text.get(end).is_some_and(|&byte| is_letter(byte)));
            match behind.map(|end| end - base) {
                Some(bit) if bit < BLOCK => behind_clitics |= 1 << bit,
                Some(bit) => self.behind_clitics |= 1 << (bit - BLOCK),
                None => {}
            }
        }

        let mut groups = digits & !before(digits, self.digits);
        if digit_cap == 1 {
            groups = digits;
        } else if digit_cap < u64::BITS {
            let full = (1..digit_cap).fold(digits, |full, back| {
                full & ((digits << back) | (self.digits >> (u64::BITS - back)))
            });
            let mut more =
                ((groups << digit_cap) | (self.groups >> (u64::BITS - digit_cap))) & full;
            while more != 0 {
                groups |= more;
                more = (more << digit_cap) & full;
            }
        }

        *self = Self {
            letters,
            digits,
            spaces: block.spaces,
            breaks,
            punct,
            rest,
            lead_ins,
            groups,
            taking_breaks,
            behind_clitics: self.behind_clitics,
        };
        let starts = starts | word_starts | groups | behind_clitics;
        Some(rules.letters(
            text,
            base,
            letters,
            lead_ins & punct_starts,
            clitic_end,
            starts,
        ))
    }
}

trait Rules {
    const OWN_CLITICS: bool = false;

    #[inline(always)]
    fn read(&mut self, _block: &[u8; BLOCK], _masks: &Masks) {}

    #[inline(always)]
    fn punct(
        &mut self,
        _block: &Masks,
        _edge: &Edge,
        _punct: u64,
        _behind_punct: u64,
        cut: (u64, u64, bool),
    ) -> (u64, u64, bool) {
        cut
    }

    #[inline(always)]
    fn letters<C: Fn(usize) -> Option<usize>>(
        &mut self,
        _text: &[u8],
        _base: usize,
        _letters: u64,
        _quotes: u64,
        _clitic_end: &C,
        starts: u64,
    ) -> u64 {
        starts
    }
}

impl Rules for () {}

#[derive(Default)]
struct Cased {
    take_slash: bool,
    capitals: u64,
    slashes: u64,
    letters: u64,
    smalls: u64,
    free: u64,
    in_clitics: u64,
    clitic_ends: u64,
}

impl Rules for Cased {
    const OWN_CLITICS: bool = true;

    #[inline(always)]
    fn read(&mut self, block: &[u8; BLOCK], masks: &Masks) {
        let mut flags = [0u8; BLOCK];
        for (at, &byte) in block.iter().enumerate() {
            flags[at] = u8::from(byte.wrapping_sub(b'A') < 26 || byte == b'/');
        }
        let either = gather(&flags);
        self.capitals = either & masks.letters;
        self.slashes = either & !masks.letters;
    }

    #[inline(always)]
    fn punct(
        &mut self,
        block: &Masks,
        edge: &Edge,
        punct: u64,
        behind_punct: u64,
        _: (u64, u64, bool),
    ) -> (u64, u64, bool) {
        let breaks = block.breaks;
        let joiners = breaks | if self.take_slash { self.slashes } else { 0 };
        let behind = (breaks & behind_punct) | (joiners & u64::from(edge.taking_breaks));
        let (sum, taking) = joiners.overflowing_add(behind);
        let taken = (joiners & !sum) | behind;
        let free = punct & !taken;
        let starts = free & !before(free, self.free) & !before(block.spaces, edge.spaces);
        self.free = free;
        (starts, block.whitespace & !taken, taking)
    }

    #[inline(always)]
    fn letters<C: Fn(usize) -> Option<usize>>(
        &mut self,
        text: &[u8],
        base: usize,
        letters: u64,
        quotes: u64,
        clitic_end: &C,
        starts: u64,
    ) -> u64 {
        let smalls = letters & !self.capitals;
        let case_starts = self.capitals & before(smalls, self.smalls);
        let mut in_clitics = std::mem::take(&mut self.in_clitics);
        let mut clitic_ends = std::mem::take(&mut self.clitic_ends);
        let mut quotes = quotes & before(letters, self.letters);
        while quotes != 0 {
            let bit = quotes.trailing_zeros();
            quotes &= quotes - 1;
            let at = base + bit as usize;
            if text[at] != b'\'' || (clitic_ends >> bit) & 1 != 0 {
                continue;
            }
            let Some(end) = clitic_end(at) else {
                continue;
            };
            let behind = (1u128 << (end - at)) << bit;
            let inside = behind - (1u128 << bit);
            in_clitics |= inside as u64;
            self.in_clitics |= (inside >> u64::BITS) as u64;
            clitic_ends |= behind as u64;
            self.clitic_ends |= (behind >> u64::BITS) as u64;
        }
        self.letters = letters;
        self.smalls = smalls;
        ((starts | case_starts) & !in_clitics) | clitic_ends
    }
}

/// `from` must be a piece's start: the stretch's first byte starts the open piece. Returns the
/// start of the piece it leaves open, which the caller cuts by its own matcher (`from` when the
/// pass cut nothing); it takes no stretch under two blocks.
#[inline(always)]
fn pieces_of<const CHAIN: bool, C, F, R>(
    text: &[u8],
    from: usize,
    digit_cap: u32,
    clitic_end: C,
    mut rules: R,
    piece: &mut F,
) -> usize
where
    C: Fn(usize) -> Option<usize>,
    F: FnMut(usize, usize),
    R: Rules,
{
    let [first, rest @ ..] = text[from..].as_chunks::<BLOCK>().0 else {
        return from;
    };
    if !text[from..]
        .first_chunk::<{ 2 * BLOCK }>()
        .is_some_and(|stretch| reads::<CHAIN>(stretch))
    {
        return from;
    }
    let mut open = from;
    let mut edge = Edge::default();
    let mut masks = Masks::of(first);
    rules.read(first, &masks);
    // The stretch's first byte starts the open piece and ends none.
    let mut opening = 1;
    for (index, block) in rest.iter().enumerate() {
        if !reads::<CHAIN>(block) {
            break;
        }
        let next = Masks::of(block);
        let base = from + index * BLOCK;
        let Some(starts) = edge.starts::<CHAIN, C, R>(
            text,
            base,
            &masks,
            &next,
            digit_cap,
            &clitic_end,
            &mut rules,
        ) else {
            break;
        };
        let mut starts = starts & !opening;
        opening = 0;
        while starts != 0 {
            let start = base + starts.trailing_zeros() as usize;
            starts &= starts - 1;
            piece(open, start);
            open = start;
        }
        masks = next;
        rules.read(block, &masks);
    }
    open
}

/// The ASCII test stands first and alone: it ends at the first byte beyond ASCII, so a try of the
/// pass on text in another script costs little. Under the chain's template a control character
/// leads letters in and is no punctuation, which the masks do not say, so the scanner takes it.
#[inline(always)]
fn reads<const CHAIN: bool>(bytes: &[u8]) -> bool {
    bytes.is_ascii()
        && !(CHAIN
            && bytes.iter().fold(false, |odd, &byte| {
                odd | (byte.is_ascii_control() && !is_space(byte))
            }))
}

#[inline(always)]
pub(super) fn pieces<C, F>(
    text: &[u8],
    from: usize,
    digit_cap: u32,
    clitic_end: C,
    piece: &mut F,
) -> usize
where
    C: Fn(usize) -> Option<usize>,
    F: FnMut(usize, usize),
{
    pieces_of::<false, C, F, ()>(text, from, digit_cap, clitic_end, (), piece)
}

#[inline(always)]
pub(super) fn cased_pieces<C, F>(
    text: &[u8],
    from: usize,
    digit_cap: u32,
    take_slash: bool,
    clitic_end: C,
    piece: &mut F,
) -> usize
where
    C: Fn(usize) -> Option<usize>,
    F: FnMut(usize, usize),
{
    let rules = Cased {
        take_slash,
        ..Cased::default()
    };
    pieces_of::<false, C, F, Cased>(text, from, digit_cap, clitic_end, rules, piece)
}

#[inline(always)]
pub(super) fn chain_pieces<F: FnMut(usize, usize)>(
    text: &[u8],
    from: usize,
    digit_cap: u32,
    piece: &mut F,
) -> usize {
    pieces_of::<true, _, F, ()>(text, from, digit_cap, |_| None, (), piece)
}

pub(super) const SAMPLE: usize = 64 * BLOCK;

pub(super) const PLACES: usize = 64;

pub(super) fn has_stretch(text: &[u8]) -> bool {
    let step = text.len().div_ceil(PLACES).max(SAMPLE);
    text.chunks(step).any(|part| {
        part.first_chunk::<{ 2 * BLOCK }>()
            .is_some_and(|stretch| stretch.is_ascii())
    })
}

pub(super) const MARKS: u32 = 2;

pub(super) const HEAD: usize = 4 * BLOCK;

pub(super) const SHORT_TEXT: usize = 32 * BLOCK;

#[inline(never)]
pub(super) fn is_broken(text: &[u8]) -> bool {
    text.first_chunk::<{ 2 * BLOCK }>().is_some_and(|head| {
        // Counted in a byte, so the loop is byte compares: two blocks are fewer than 256 bytes.
        let mut no_letter = 0u8;
        for &byte in head {
            no_letter += u8::from(!is_letter(byte));
        }
        let bar = if text.len() < SHORT_TEXT {
            3 * BLOCK / 8
        } else {
            2 * BLOCK / 8
        };
        usize::from(no_letter) >= bar
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_masks_hold_one_bit_per_byte_in_the_bytes_order() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..500 {
            let mut block = [0u8; BLOCK];
            for byte in &mut block {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *byte = state.to_le_bytes()[0] & 0x7F;
            }
            let bits = |test: fn(u8) -> bool| {
                block
                    .iter()
                    .rev()
                    .fold(0u64, |mask, &byte| (mask << 1) | u64::from(test(byte)))
            };
            let masks = Masks::of(&block);
            assert_eq!(masks.letters, bits(is_letter), "{block:?}");
            assert_eq!(masks.digits, bits(is_digit), "{block:?}");
            assert_eq!(masks.spaces, bits(|byte| byte == b' '), "{block:?}");
            assert_eq!(masks.whitespace, bits(is_space), "{block:?}");
            assert_eq!(masks.breaks, bits(is_break), "{block:?}");
        }
    }
}
