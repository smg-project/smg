//! Characters pre-formed as one symbol before a byte-level merge, where the vocabulary proves it
//! exact: its bytes alone merge to its token, every merge that takes the token ranks after those
//! that form it, and no token covers part of it with the bytes beside it. The engines' reference
//! encoders pre-form under the same three conditions.

use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    super::{bit, set_bit},
    Merge, MergeTable,
};

const ID_BITS: u32 = 22;
/// Fragment rules the entry's high bits can index; a character needing one more is declined.
const MAX_RULES: usize = 1 << (u32::BITS - ID_BITS);
const ID_MASK: u32 = (1 << ID_BITS) - 1;
const NO_ENTRY: u32 = u32::MAX;
/// No character: the symbol before was a byte, or there was none.
pub(super) const NO_CHAR: u32 = u32::MAX;
/// Filter bits per character pair: about one false positive in thirty, which only forgoes a cut.
const BIGRAM_BITS_PER_PAIR: usize = 32;
const LONG_RUN: usize = 32;

#[derive(Clone, Default, PartialEq, Eq, Hash)]
struct Rule {
    before: [u64; 4],
    after: [u64; 4],
    heads: Vec<Box<[u8]>>,
    tails: Vec<Box<[u8]>>,
}

pub(super) struct Preformed {
    /// Code point (BMP) -> `rule << ID_BITS | id` of the character's token, or [`NO_ENTRY`]; `rule`
    /// 0 means no fragment can cover part of the character.
    bmp: Box<[u32]>,
    rules: Vec<Rule>,
    bigrams: Box<[u64]>,
    good: [u64; 16],
    fair: [u64; 16],
    some: [u64; 16],
}

pub(super) struct Raws {
    bytes: Vec<u8>,
    spans: Vec<(u32, u32, u32)>,
    whole: bool,
}

impl Raws {
    pub(super) fn for_tokens(tokens: usize, bytes: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(bytes),
            spans: Vec::with_capacity(tokens),
            whole: true,
        }
    }

    pub(super) fn push(
        &mut self,
        id: u32,
        raw: impl IntoIterator<Item = Option<u8>>,
        keep: impl FnOnce(&[u8]) -> bool,
    ) {
        let start = self.bytes.len();
        for byte in raw {
            let Some(byte) = byte else {
                self.bytes.truncate(start);
                return;
            };
            self.bytes.push(byte);
        }
        let len = self.bytes.len() - start;
        if len > 0 && keep(&self.bytes[start..]) {
            match (u32::try_from(start), u32::try_from(len)) {
                (Ok(start), Ok(len)) => self.spans.push((id, start, len)),
                _ => self.whole = false,
            }
        } else {
            self.bytes.truncate(start);
        }
    }

    fn iter(&self) -> impl Iterator<Item = (&u32, &[u8])> {
        self.spans
            .iter()
            .map(|(id, start, len)| (id, &self.bytes[*start as usize..][..*len as usize]))
    }
}

impl Preformed {
    pub(super) fn empty() -> Self {
        Self {
            bmp: Box::default(),
            rules: vec![Rule::default()],
            bigrams: vec![0; 1].into_boxed_slice(),
            good: [0; 16],
            fair: [0; 16],
            some: [0; 16],
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.bmp.is_empty()
    }

    pub(super) fn characters(&self) -> usize {
        self.bmp.iter().filter(|&&e| e != NO_ENTRY).count()
    }

    pub(super) fn bytes(&self) -> usize {
        size_of_val(&*self.bmp)
            + size_of_val(&*self.bigrams)
            + self
                .rules
                .iter()
                .map(|r| {
                    size_of::<Rule>()
                        + r.heads
                            .iter()
                            .chain(&r.tails)
                            .map(|f| f.len() + 16)
                            .sum::<usize>()
                })
                .sum::<usize>()
    }

    /// `min_operand` holds, per id, the least rank of a merge taking the id as an operand
    /// (`u32::MAX` for none).
    pub(super) fn analyse(table: &MergeTable, mut raws: Raws, min_operand: &[u32]) -> Self {
        // A token the spans could not place is a fragment the analysis would miss: none pre-forms.
        if !raws.whole {
            return Self::empty();
        }
        let by_id = |&(id, ..): &(u32, u32, u32)| id;
        if !raws.spans.is_sorted_by_key(by_id) {
            raws.spans.sort_unstable_by_key(by_id);
        }
        let mut heads: FxHashMap<&[u8], Vec<&[u8]>> = FxHashMap::default();
        let mut tails: FxHashMap<&[u8], Vec<&[u8]>> = FxHashMap::default();
        for (_, raw) in raws.iter() {
            let lead = raw
                .iter()
                .take_while(|&&b| is_continuation(b))
                .count()
                .min(3);
            if lead > 0 && lead < raw.len() {
                tails.entry(&raw[..lead]).or_default().push(&raw[lead..]);
            }
            if let Some(p) = raw.iter().rposition(|&b| !is_continuation(b)) {
                if raw.len() - p < char_len(raw[p]) && p > 0 {
                    heads.entry(&raw[p..]).or_default().push(&raw[..p]);
                }
            }
        }
        for list in heads.values_mut().chain(tails.values_mut()) {
            list.sort_unstable();
            list.dedup();
        }
        let mut bmp = vec![NO_ENTRY; 0x1_0000];
        let mut rules = vec![Rule::default()];
        let mut rule_index: FxHashMap<Rule, u32> = FxHashMap::default();
        let mut any = false;
        for (id, raw) in raws.iter() {
            if !(2..=4).contains(&raw.len()) || *id > ID_MASK {
                continue;
            }
            let Some(c) = one_char(raw) else { continue };
            let cp = u32::from(c);
            if cp >= 0x1_0000 {
                continue;
            }
            let mut word = [0u32; 4];
            let mut wlen = raw.len();
            for (slot, &b) in word[..wlen].iter_mut().zip(raw) {
                *slot = table.byte_id(b);
            }
            let mut max_rank = 0u32;
            while wlen > 1 {
                let mut best: Option<(u32, usize, u32)> = None;
                for at in 0..wlen - 1 {
                    let merge = table.merge_of(word[at], word[at + 1]);
                    if merge != Merge::NONE && best.is_none_or(|(rank, _, _)| merge.rank() < rank) {
                        best = Some((merge.rank(), at, merge.product()));
                    }
                }
                let Some((rank, at, product)) = best else {
                    break;
                };
                max_rank = max_rank.max(rank);
                word[at] = product;
                word.copy_within(at + 2..wlen, at + 1);
                wlen -= 1;
            }
            if wlen != 1 || word[0] != *id {
                continue;
            }
            if min_operand
                .get(*id as usize)
                .is_some_and(|&rank| rank <= max_rank)
            {
                continue;
            }
            let mut rule = Rule::default();
            for k in 1..raw.len() {
                for &head in heads.get(&raw[..k]).into_iter().flatten() {
                    set_bit(&mut rule.before, head[head.len() - 1]);
                    rule.heads.push(head.into());
                }
                for &tail in tails.get(&raw[k..]).into_iter().flatten() {
                    set_bit(&mut rule.after, tail[0]);
                    rule.tails.push(tail.into());
                }
            }
            let index = if rule.heads.is_empty() && rule.tails.is_empty() {
                0
            } else {
                rule.heads.sort();
                rule.heads.dedup();
                rule.tails.sort();
                rule.tails.dedup();
                match rule_index.get(&rule) {
                    Some(&index) => index,
                    None if rules.len() >= MAX_RULES => continue,
                    None => {
                        let index = rules.len() as u32;
                        rules.push(rule.clone());
                        rule_index.insert(rule, index);
                        index
                    }
                }
            };
            bmp[cp as usize] = index << ID_BITS | *id;
            any = true;
        }
        if !any {
            return Self::empty();
        }
        let (mut good, mut fair, mut some) = ([0u64; 16], [0u64; 16], [0u64; 16]);
        for block in 0..1024usize {
            let (mut characters, mut heads_n) = (0usize, 0usize);
            for &entry in &bmp[block << 6..(block + 1) << 6] {
                if entry == NO_ENTRY {
                    continue;
                }
                characters += 1;
                let rule = &rules[(entry >> ID_BITS) as usize];
                if rule.before[2] != 0 {
                    heads_n += rule.heads.len();
                }
            }
            if characters > 0 {
                some[block >> 6] |= 1 << (block & 63);
            }
            if characters >= 8 && heads_n <= 8 * characters {
                good[block >> 6] |= 1 << (block & 63);
            }
            if characters >= 8 && heads_n <= 32 * characters {
                fair[block >> 6] |= 1 << (block & 63);
            }
        }
        let mut pairs: FxHashSet<u64> = FxHashSet::default();
        let mut last = [u64::MAX; 1 << 12];
        for (_, raw) in raws.iter() {
            let mut prev: Option<(u32, usize)> = None;
            let mut i = 0;
            while i < raw.len() {
                match whole_char(&raw[i..]) {
                    Some((c, len)) => {
                        if let Some((p, end)) = prev {
                            if end == i {
                                let pair = u64::from(p) << 21 | u64::from(c);
                                let slot = &mut last[bigram_bit(pair, last.len())];
                                if std::mem::replace(slot, pair) != pair {
                                    pairs.insert(pair);
                                }
                            }
                        }
                        prev = Some((c, i + len));
                        i += len;
                    }
                    None => {
                        prev = None;
                        i += 1;
                    }
                }
            }
        }
        let bits = (pairs.len() * BIGRAM_BITS_PER_PAIR)
            .next_power_of_two()
            .max(64);
        let mut bigrams = vec![0u64; bits / 64];
        for &pair in &pairs {
            let bit = bigram_bit(pair, bits);
            bigrams[bit >> 6] |= 1 << (bit & 63);
        }
        Self {
            bmp: bmp.into_boxed_slice(),
            rules,
            bigrams: bigrams.into_boxed_slice(),
            good,
            fair,
            some,
        }
    }

    /// Lead bytes E3 to ED (ideographs, kana, Hangul) always pay off: the frequent ones pre-form,
    /// however sparse their block.
    #[inline(always)]
    pub(super) fn pays_off(&self, bytes: &[u8]) -> bool {
        let Some(k) = bytes.iter().position(|&b| b >= 0x80) else {
            return false;
        };
        let b0 = u32::from(bytes[k]);
        let at = |j: usize| bytes.get(k + j).map_or(0, |&b| u32::from(b) & 0x3F);
        let cp = match b0 {
            0xC0..=0xDF => (b0 & 0x1F) << 6 | at(1),
            0xE3..=0xED => return true,
            0xE0..=0xEF => (b0 & 0x0F) << 12 | at(1) << 6 | at(2),
            _ => return bytes.len() > LONG_RUN,
        };
        let (word, bit) = ((cp >> 12) as usize, (cp >> 6) & 63);
        self.good[word] >> bit & 1 != 0
            || (bytes.len() > 16 && self.fair[word] >> bit & 1 != 0)
            || (bytes.len() > LONG_RUN && self.some[word] >> bit & 1 != 0)
    }

    /// Whether some token may hold the character `a` right before `b`
    /// (never `false` when one does).
    #[inline(always)]
    pub(super) fn joinable(&self, a: u32, b: u32) -> bool {
        let bit = bigram_bit(u64::from(a) << 21 | u64::from(b), self.bigrams.len() * 64);
        self.bigrams[bit >> 6] >> (bit & 63) & 1 != 0
    }

    /// The token of the character at `bytes[i..i + len]` (code point `cp`)
    /// when this occurrence pre-forms (see the module documentation).
    #[inline(always)]
    pub(super) fn token_at(&self, bytes: &[u8], i: usize, len: usize, cp: u32) -> Option<u32> {
        let entry = *self.bmp.get(cp as usize)?;
        if entry == NO_ENTRY {
            return None;
        }
        let (id, rule) = (entry & ID_MASK, entry >> ID_BITS);
        if rule != 0 {
            let rule = &self.rules[rule as usize];
            let j = i + len;
            if i > 0 && bit(&rule.before, bytes[i - 1]) {
                for head in &rule.heads {
                    if head.len() <= i && fragment_eq(&bytes[i - head.len()..i], head) {
                        return None;
                    }
                }
            }
            if j < bytes.len() && bit(&rule.after, bytes[j]) {
                for tail in &rule.tails {
                    if j + tail.len() <= bytes.len() && fragment_eq(&bytes[j..j + tail.len()], tail)
                    {
                        return None;
                    }
                }
            }
        }
        Some(id)
    }
}

/// Not slice `==`: that is a `bcmp` call, which makes `merge_preformed_in` save and reload its live
/// registers around every fragment it tests.
#[inline(always)]
fn fragment_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut k = a.len();
    while k > 0 {
        k -= 1;
        if a[k] != b[k] {
            return false;
        }
    }
    true
}

/// Bit of the pair `key` in a filter of `bits` (a power of two) bits.
#[inline(always)]
fn bigram_bit(key: u64, bits: usize) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (bits - 1)
}

#[inline(always)]
pub(super) fn is_continuation(byte: u8) -> bool {
    (0x80..0xC0).contains(&byte)
}

#[inline(always)]
pub(super) fn char_len(lead: u8) -> usize {
    match lead {
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 1,
    }
}

fn one_char(bytes: &[u8]) -> Option<char> {
    match whole_char(bytes)? {
        (cp, len) if len == bytes.len() => char::from_u32(cp),
        _ => None,
    }
}

/// The sequences accepted are those `str::from_utf8` takes as one character.
#[inline(always)]
fn whole_char(bytes: &[u8]) -> Option<(u32, usize)> {
    let lead = *bytes.first()?;
    if lead < 0x80 {
        return Some((u32::from(lead), 1));
    }
    let len = char_len(lead);
    if len == 1 || len > bytes.len() || !bytes[1..len].iter().all(|&b| is_continuation(b)) {
        return None;
    }
    let cp = code_point(bytes, len);
    let least = match len {
        2 => 0x80,
        3 => 0x800,
        _ => 0x1_0000,
    };
    (cp >= least && !(0xD800..0xE000).contains(&cp) && cp <= 0x10_FFFF).then_some((cp, len))
}

/// Range unchecked: [`whole_char`] refuses an overlong form, a surrogate or a value past U+10FFFF
/// after.
#[inline(always)]
pub(super) fn code_point(bytes: &[u8], len: usize) -> u32 {
    let b0 = u32::from(bytes[0]);
    let at = |j: usize| u32::from(bytes[j]) & 0x3F;
    match len {
        2 => (b0 & 0x1F) << 6 | at(1),
        3 => (b0 & 0x0F) << 12 | at(1) << 6 | at(2),
        _ => (b0 & 0x07) << 18 | at(1) << 12 | at(2) << 6 | at(3),
    }
}

#[cfg(test)]
mod tests;
