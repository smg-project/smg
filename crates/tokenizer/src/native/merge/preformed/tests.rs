use std::collections::BTreeSet;

use rustc_hash::FxHashMap;

use super::{
    bigram_bit, char_len, fragment_eq, one_char, whole_char, Preformed, Raws, BIGRAM_BITS_PER_PAIR,
};
use crate::native::merge::MergeTable;

/// What `whole_char` answers, read through `str::from_utf8`: the character
/// its lead byte names, where those bytes are valid UTF-8.
fn whole_char_by_from_utf8(bytes: &[u8]) -> Option<(u32, usize)> {
    let lead = *bytes.first()?;
    let len = char_len(lead);
    if lead >= 0x80 && (len == 1 || len > bytes.len()) {
        return None;
    }
    let c = std::str::from_utf8(&bytes[..len]).ok()?.chars().next()?;
    Some((u32::from(c), len))
}

/// Every sequence of one and two bytes and every three-byte sequence after
/// a lead of three; after each byte from F0 to FF (the leads of four and
/// the bytes past them), every three continuation bytes, and every second
/// byte with the last two at ten edge values in and around the
/// continuation range. Each decodes as `str::from_utf8` reads it, so an
/// overlong form, a surrogate, a code point past U+10FFFF, a lead the bytes
/// after it do not continue and a cut character are refused, and every
/// character is taken with its length.
#[test]
fn a_whole_character_is_what_from_utf8_reads() {
    let edges = [0x00u8, 0x7F, 0x80, 0x8F, 0x90, 0x9F, 0xA0, 0xBF, 0xC0, 0xFF];
    let mut checked = 0;
    let mut check = |bytes: &[u8]| {
        assert_eq!(
            whole_char(bytes),
            whole_char_by_from_utf8(bytes),
            "{bytes:02x?}"
        );
        checked += 1;
    };
    check(&[]);
    for a in 0xF0..=0xFFu8 {
        for b in 0x80..=0xBFu8 {
            for c in 0x80..=0xBFu8 {
                for d in 0x80..=0xBFu8 {
                    check(&[a, b, c, d]);
                }
            }
        }
    }
    for a in 0..=255u8 {
        check(&[a]);
        for b in 0..=255u8 {
            check(&[a, b]);
            if (0xE0..0xF0).contains(&a) {
                for c in 0..=255u8 {
                    check(&[a, b, c]);
                }
            }
            if a >= 0xF0 {
                for c in edges {
                    for d in edges {
                        check(&[a, b, c, d]);
                        check(&[a, b, c, d, b'x']);
                    }
                }
            }
        }
    }
    assert_eq!(
        checked,
        1 + 16 * (1 << 18) + 256 + (1 << 16) + 16 * (1 << 16) + 16 * 256 * 200,
        "{checked}"
    );
    // The highest code point, the replacement character, planes 1 to 16.
    for c in [
        '\u{10FFFF}',
        '\u{FFFD}',
        '\u{10000}',
        '\u{E0001}',
        '\u{F0000}',
        '\u{FFFF}',
        '\u{D7FF}',
    ] {
        let mut utf8 = [0u8; 4];
        let bytes = c.encode_utf8(&mut utf8).as_bytes();
        assert_eq!(
            whole_char(bytes),
            Some((u32::from(c), bytes.len())),
            "{c:?}"
        );
        assert_eq!(one_char(bytes), Some(c), "{c:?}");
    }
}

/// `one_char` takes exactly one character: not two, not a cut one, not one
/// with a byte after it.
#[test]
fn one_character_is_the_whole_of_the_bytes() {
    for (bytes, expected) in [
        (&b"a"[..], Some('a')),
        ("中".as_bytes(), Some('中')),
        ("中a".as_bytes(), None),
        ("ab".as_bytes(), None),
        (&"中".as_bytes()[..2], None),
        (&b"\xed\xa0\x80"[..], None),
        (&b"\xf4\x90\x80\x80"[..], None),
        (&b"\xc0\x80"[..], None),
        (&b""[..], None),
    ] {
        assert_eq!(one_char(bytes), expected, "{bytes:02x?}");
    }
}

/// A table where `中` pre-forms (its bytes merge to its token), so that the
/// analysis builds its tables; `中`'s id is 257.
fn table_with_a_preformed_character() -> MergeTable {
    let mut ranks: FxHashMap<Vec<u8>, u32> = (0..=255u8).map(|b| (vec![b], u32::from(b))).collect();
    ranks.insert(vec![0xE4, 0xB8], 256);
    ranks.insert("中".as_bytes().to_vec(), 257);
    MergeTable::from_ranks(&ranks).expect("a complete table")
}

/// The analysis of `tokens` (ids from 1,000 on) beside `中`'s own token.
fn analysed(table: &MergeTable, tokens: &[Vec<u8>]) -> Preformed {
    let mut raws = Raws::for_tokens(tokens.len() + 1, 0);
    raws.push(257, "中".bytes().map(Some), |_| true);
    for (at, token) in tokens.iter().enumerate() {
        raws.push(1000 + at as u32, token.iter().copied().map(Some), |_| true);
    }
    let analysis = Preformed::analyse(table, raws, &[u32::MAX; 258]);
    assert!(!analysis.is_empty(), "中 pre-forms");
    analysis
}

/// The bigram filter of `tokens` as `str::from_utf8` reads their characters:
/// each distinct pair of adjacent whole characters inside one token, the
/// filter sized by how many there are.
fn expected_bigrams(tokens: &[Vec<u8>]) -> (usize, Vec<u64>) {
    let mut pairs = BTreeSet::new();
    for raw in std::iter::once(&"中".as_bytes().to_vec()).chain(tokens) {
        let mut prev: Option<(u32, usize)> = None;
        let mut i = 0;
        while i < raw.len() {
            match whole_char_by_from_utf8(&raw[i..]) {
                Some((c, len)) => {
                    if let Some((p, _)) = prev.filter(|&(_, end)| end == i) {
                        pairs.insert(u64::from(p) << 21 | u64::from(c));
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
    let mut filter = vec![0u64; bits / 64];
    for &pair in &pairs {
        let bit = bigram_bit(pair, bits);
        filter[bit >> 6] |= 1 << (bit & 63);
    }
    (pairs.len(), filter)
}

fn pseudo_random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// Exactly `n` distinct pairs: two-character tokens over a set of ASCII
/// and CJK characters, each pair in three tokens (alone, twice around a
/// byte that is no character, after a cut character, where it ends the
/// token), and every token a second time after all of them. Around a power
/// of two the count decides the filter's size, so one pair more or fewer
/// shows.
#[test]
fn the_filter_is_sized_by_the_exact_count_of_distinct_pairs() {
    let table = table_with_a_preformed_character();
    let chars: Vec<char> = ('a'..='z')
        .chain((0x4E00u32..0x4E00 + 100).filter_map(char::from_u32))
        .collect();
    for n in [63, 64, 65, 4095, 4096, 4097] {
        let mut tokens = Vec::new();
        let mut made = 0;
        'all: for &a in &chars {
            for &b in &chars {
                if a == '中' || b == '中' {
                    continue;
                }
                if made == n {
                    break 'all;
                }
                let pair: String = [a, b].iter().collect();
                // Again after a byte that is no character, and after a cut
                // one: no pair crosses either.
                tokens.push(pair.clone().into_bytes());
                tokens.push([pair.as_bytes(), b"\xff", pair.as_bytes()].concat());
                tokens.push([&"中".as_bytes()[..2], pair.as_bytes()].concat());
                made += 1;
            }
        }
        // Every pair again after all of them: by then a pair whose
        // repeat-table slot a later pair took is no longer there, and only
        // the set keeps it from being counted twice.
        tokens.extend_from_within(..);
        let analysis = analysed(&table, &tokens);
        let (count, filter) = expected_bigrams(&tokens);
        assert_eq!(count, n);
        assert_eq!(*analysis.bigrams, *filter, "{n} pairs");
        assert_eq!(
            analysis.bigrams.len() * 64,
            (count * BIGRAM_BITS_PER_PAIR).next_power_of_two(),
            "{n}"
        );
    }
}

/// Random tokens of characters of every UTF-8 length, of planes 1 to 16,
/// the highest code point and the replacement character, beside sequences
/// that are no character (overlong, surrogate, past U+10FFFF, a stray
/// continuation, a lead that names more bytes than follow, a cut character
/// at a token's end): the filter is the one `str::from_utf8`'s reading
/// gives, bit for bit, at sizes past the repeat table's 4,096 slots, so
/// pairs that share a slot and pairs found again are both on the way.
#[test]
fn the_filter_holds_each_pair_of_whole_characters_inside_a_token() {
    let units: Vec<Vec<u8>> = [
        "a",
        "b",
        " ",
        "\n",
        "é",
        "ß",
        "Ω",
        "中",
        "文",
        "の",
        "가",
        "\u{FFFD}",
        "\u{D7FF}",
        "\u{E000}",
        "\u{FFFF}",
        "😀",
        "👍",
        "\u{10000}",
        "\u{E0001}",
        "\u{F0000}",
        "\u{10FFFF}",
        "\u{800}",
        "\u{80}",
    ]
    .iter()
    .map(|unit| unit.as_bytes().to_vec())
    .chain(
        [
            &b"\xc0\x80"[..],
            b"\xc1\xbf",
            b"\xe0\x80\x80",
            b"\xe0\x9f\xbf",
            b"\xed\xa0\x80",
            b"\xed\xbf\xbf",
            b"\xf0\x80\x80\x80",
            b"\xf0\x8f\xbf\xbf",
            b"\xf4\x90\x80\x80",
            b"\xf5\x80\x80\x80",
            b"\xf8\x80",
            b"\xff",
            b"\x80",
            b"\xbf",
            b"\xe4\xb8",
            b"\xf0\x9f\x98",
            b"\xc3",
        ]
        .iter()
        .map(|unit| unit.to_vec()),
    )
    .collect();
    let table = table_with_a_preformed_character();
    let mut state = 0x5EED_0FA5_0000_0001u64;
    for (tokens_n, units_n) in [(1, 2), (100, 4), (3000, 6), (20_000, 8)] {
        let mut tokens = Vec::new();
        for _ in 0..tokens_n {
            let len = 1 + pseudo_random(&mut state) as usize % units_n;
            let mut token = Vec::new();
            for _ in 0..len {
                token.extend_from_slice(&units[pseudo_random(&mut state) as usize % units.len()]);
                // A code point of the BMP or beyond, as one more unit.
                if pseudo_random(&mut state).is_multiple_of(4) {
                    let cp = 0x80 + pseudo_random(&mut state) as u32 % 0x10_FF80;
                    if let Some(c) = char::from_u32(cp) {
                        let mut utf8 = [0u8; 4];
                        token.extend_from_slice(c.encode_utf8(&mut utf8).as_bytes());
                    }
                }
            }
            tokens.push(token);
        }
        let analysis = analysed(&table, &tokens);
        let (count, filter) = expected_bigrams(&tokens);
        assert_eq!(
            *analysis.bigrams, *filter,
            "{tokens_n} tokens, {count} pairs"
        );
    }
}

/// A pair of characters that stand in two tokens only across the border
/// between them is no pair; one at a token's end and at its start is.
#[test]
fn a_pair_is_inside_one_token() {
    let table = table_with_a_preformed_character();
    let tokens = vec![b"ab".to_vec(), b"c".to_vec(), "d文".as_bytes().to_vec()];
    let analysis = analysed(&table, &tokens);
    let (count, filter) = expected_bigrams(&tokens);
    assert_eq!(count, 2);
    assert_eq!(*analysis.bigrams, *filter);
    assert!(analysis.joinable(u32::from('a'), u32::from('b')));
    assert!(analysis.joinable(u32::from('d'), u32::from('文')));
}

/// `fragment_eq` accepts equal slices and rejects a shorter slice or one
/// differing at any byte position, across lengths 0 to 20.
#[test]
fn fragment_eq_checks_length_and_every_byte() {
    for len in 0..=20usize {
        let a: Vec<u8> = (0..len).map(|i| b'a' + (i as u8)).collect();
        assert!(fragment_eq(&a, &a), "len {len}");
        if len > 0 {
            assert!(!fragment_eq(&a, &a[..len - 1]), "len {len}");
        }
        for pos in 0..len {
            let mut b = a.clone();
            b[pos] ^= 1;
            assert!(!fragment_eq(&a, &b), "len {len} pos {pos}");
        }
    }
}
