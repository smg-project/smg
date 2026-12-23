use std::collections::BTreeSet;

use rustc_hash::FxHashMap;

use super::{
    bigram_bit, char_len, fragment_eq, one_char, whole_char, Preformed, Raws, BIGRAM_BITS_PER_PAIR,
};
use crate::native::merge::MergeTable;

fn whole_char_by_from_utf8(bytes: &[u8]) -> Option<(u32, usize)> {
    let lead = *bytes.first()?;
    let len = char_len(lead);
    if lead >= 0x80 && (len == 1 || len > bytes.len()) {
        return None;
    }
    let c = std::str::from_utf8(&bytes[..len]).ok()?.chars().next()?;
    Some((u32::from(c), len))
}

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

fn table_with_a_preformed_character() -> MergeTable {
    let mut ranks: FxHashMap<Vec<u8>, u32> = (0..=255u8).map(|b| (vec![b], u32::from(b))).collect();
    ranks.insert(vec![0xE4, 0xB8], 256);
    ranks.insert("中".as_bytes().to_vec(), 257);
    MergeTable::from_ranks(&ranks).expect("a complete table")
}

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
                tokens.push(pair.clone().into_bytes());
                tokens.push([pair.as_bytes(), b"\xff", pair.as_bytes()].concat());
                tokens.push([&"中".as_bytes()[..2], pair.as_bytes()].concat());
                made += 1;
            }
        }
        // Every pair again after all of them: a pair whose repeat-table slot a later pair took
        // is gone from the table, and only the set keeps it from being counted twice.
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
