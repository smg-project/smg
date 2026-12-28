use std::collections::{hash_map::Entry, HashSet};

use rustc_hash::FxHashMap;
use tiktoken_rs::{byte_pair_split, CoreBPE};
use tokenizers::{
    models::{
        bpe::{Merges, Vocab, BPE},
        wordlevel::WordLevel,
        ModelWrapper,
    },
    Model,
};

use super::{
    super::bytes_char, ByteTokens, Merge, MergeTable, WholeTokens, BUCKET, HOT_SIDE,
    PAIR_FILTER_BITS_PER_MERGE, SHORT_PIECE_SMALL, SHORT_PIECE_SYMBOLS, SHORT_PIECE_TINY,
};
use crate::word_cache::LateBoundModel;

fn alphabet_vocab() -> (Vocab, [char; 256]) {
    let table = bytes_char();
    let mut vocab = Vocab::default();
    let mut chars: Vec<char> = table.to_vec();
    chars.sort_unstable();
    for ch in chars {
        let id = vocab.len() as u32;
        vocab.insert(ch.to_string(), id);
    }
    (vocab, table)
}

fn mapped(table: &[char; 256], piece: &[u8]) -> String {
    piece.iter().map(|&b| table[usize::from(b)]).collect()
}

fn model_with(merges: &[(&str, &str)], ignore_merges: bool) -> BPE {
    let (mut vocab, _) = alphabet_vocab();
    let mut list = Merges::new();
    for (a, b) in merges {
        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            let id = vocab.len() as u32;
            vocab.insert(merged, id);
        }
        list.push(((*a).to_owned(), (*b).to_owned()));
    }
    BPE::builder()
        .vocab_and_merges(vocab, list)
        .ignore_merges(ignore_merges)
        .build()
        .expect("a byte-level BPE")
}

fn model_with_tokens(merges: &[(&str, &str)], tokens: &[&str]) -> BPE {
    let (mut vocab, _) = alphabet_vocab();
    for token in tokens {
        if !vocab.contains_key(*token) {
            let id = vocab.len() as u32;
            vocab.insert((*token).to_owned(), id);
        }
    }
    let mut list = Merges::new();
    for (a, b) in merges {
        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            let id = vocab.len() as u32;
            vocab.insert(merged, id);
        }
        list.push(((*a).to_owned(), (*b).to_owned()));
    }
    BPE::builder()
        .vocab_and_merges(vocab, list)
        .build()
        .expect("a byte-level BPE")
}

fn model_ids(bpe: &BPE, table: &[char; 256], piece: &[u8]) -> Vec<u32> {
    bpe.tokenize(&mapped(table, piece))
        .expect("the model tokenizes every alphabet string")
        .into_iter()
        .map(|token| token.id)
        .collect()
}

fn table_of(bpe: &BPE) -> MergeTable {
    MergeTable::from_model(&ModelWrapper::BPE(bpe.clone()), ByteTokens::Alphabet, None)
        .expect("the table loads")
}

fn table_ids(table: &MergeTable, piece: &[u8]) -> Vec<u32> {
    let mut ids = Vec::new();
    table.merge(piece, &mut ids);
    ids
}

fn table_ids_preformed(table: &MergeTable, piece: &[u8]) -> (Vec<u32>, bool) {
    let mut ids = Vec::new();
    let answered = !piece.is_ascii() && table.merge_preformed(piece, &mut ids);
    if !answered {
        table.merge(piece, &mut ids);
    }
    (ids, answered)
}

fn unmapped(table: &[char; 256], entry: &str) -> Vec<u8> {
    entry
        .chars()
        .map(|c| {
            table
                .iter()
                .position(|&a| a == c)
                .expect("an alphabet character") as u8
        })
        .collect()
}

fn ranks_of(merges: &[(&str, &str)], bytes_last: bool) -> FxHashMap<Vec<u8>, u32> {
    let (_, alphabet) = alphabet_vocab();
    let mut ranks = FxHashMap::default();
    let mut next = if bytes_last { 0 } else { 256 };
    for (a, b) in merges {
        let token = unmapped(&alphabet, &format!("{a}{b}"));
        if let Entry::Vacant(slot) = ranks.entry(token) {
            slot.insert(next);
            next += 1;
        }
    }
    for byte in 0..=255u8 {
        ranks.insert(
            vec![byte],
            if bytes_last {
                next + u32::from(byte)
            } else {
                u32::from(byte)
            },
        );
    }
    ranks
}

fn own_encoder(ranks: &FxHashMap<Vec<u8>, u32>) -> CoreBPE {
    CoreBPE::new(ranks.clone(), FxHashMap::default(), r"[\s\S]+").expect("the encoder loads")
}

fn merges() -> Vec<(&'static str, &'static str)> {
    vec![
        ("t", "h"),
        ("th", "e"),
        ("Ġ", "the"),
        ("a", "a"),
        ("aa", "aa"),
        ("Ã", "©"),
        ("ä", "¸"),
        ("ä¸", "Ń"),
        ("i", "n"),
        ("in", "g"),
        ("Ġ", "t"),
        ("Ġt", "h"),
        ("Ġth", "e"),
        ("e", "r"),
        ("er", "s"),
        ("1", "2"),
        ("12", "3"),
        ("ð", "Ł"),
        ("ðŁ", "ĺ"),
        ("ðŁĺ", "Ģ"),
        ("Ċ", "Ċ"),
        ("ĊĊ", "ĊĊ"),
        ("Ġ", "Ġ"),
        ("ĠĠ", "ĠĠ"),
        ("ĠĠĠĠ", "ĠĠĠĠ"),
        ("r", "e"),
        ("th", "er"),
    ]
}

fn pieces() -> Vec<Vec<u8>> {
    let mut pieces: Vec<Vec<u8>> = [
        "a",
        "aa",
        "aaa",
        "aaaa",
        "aaaaa",
        "aaaaaaa",
        "the",
        " the",
        " there",
        "thethe",
        "theother",
        "ing",
        "ringing",
        "xyz",
        "ers",
        "123",
        "1234",
        "é",
        "éé",
        "中",
        "中文",
        "😀",
        "😀😀",
        "\n\n\n\n\n",
        "    ",
        "         ",
        " the the",
        "re",
        "other",
        "thereafter",
    ]
    .iter()
    .map(|s| s.as_bytes().to_vec())
    .collect();
    for len in [
        SHORT_PIECE_TINY - 1,
        SHORT_PIECE_TINY,
        SHORT_PIECE_TINY + 1,
        SHORT_PIECE_SMALL - 1,
        SHORT_PIECE_SMALL,
        SHORT_PIECE_SMALL + 1,
        SHORT_PIECE_SYMBOLS - 1,
        SHORT_PIECE_SYMBOLS,
        SHORT_PIECE_SYMBOLS + 1,
        40,
        100,
        257,
    ] {
        pieces.push(vec![b'a'; len]);
        pieces.push("the".repeat(len).into_bytes());
        pieces.push(" ".repeat(len).into_bytes());
        pieces.push("é".repeat(len).into_bytes());
        pieces.push("😀".repeat(len).into_bytes());
        pieces.push(b"xyz".repeat(len));
        pieces.push(b"a the1 in".repeat(len));
    }
    pieces
}

#[test]
fn every_piece_merges_to_the_models_ids() {
    let (_, alphabet) = alphabet_vocab();
    for ignore_merges in [false, true] {
        let bpe = model_with(&merges(), ignore_merges);
        let table = table_of(&bpe);
        assert_eq!(table.ignore_merges, ignore_merges);
        assert_eq!(table.merges(), merges().len());
        for piece in pieces() {
            let expected = if ignore_merges {
                let whole = mapped(&alphabet, &piece);
                match bpe.token_to_id(&whole) {
                    Some(_) => continue,
                    None => model_ids(&bpe, &alphabet, &piece),
                }
            } else {
                model_ids(&bpe, &alphabet, &piece)
            };
            assert_eq!(
                table_ids(&table, &piece),
                expected,
                "piece {:?} (ignore_merges {ignore_merges})",
                String::from_utf8_lossy(&piece)
            );
        }
    }
}

fn split_pairs(ranks: &FxHashMap<Vec<u8>, u32>) -> usize {
    ranks
        .keys()
        .filter(|token| token.len() >= 2)
        .map(|token| {
            (1..token.len())
                .filter(|&cut| {
                    ranks.contains_key(&token[..cut]) && ranks.contains_key(&token[cut..])
                })
                .count()
        })
        .sum()
}

#[test]
fn a_tiktoken_vocabulary_merges_as_its_own_encoder_does() {
    for bytes_last in [false, true] {
        let ranks = ranks_of(&merges(), bytes_last);
        let table = MergeTable::from_ranks(&ranks).expect("a complete table");
        assert!(!table.ignore_merges);
        assert_eq!(table.merges(), split_pairs(&ranks));
        let own = own_encoder(&ranks);
        let mut tokens: Vec<Vec<u8>> = ranks.keys().cloned().collect();
        tokens.sort();
        for piece in pieces().into_iter().chain(tokens) {
            let expected = match std::str::from_utf8(&piece) {
                Ok(text) => own.encode_ordinary(text),
                Err(_) => vec![ranks[&piece]],
            };
            assert_eq!(
                table_ids(&table, &piece),
                expected,
                "piece {:?} (bytes last {bytes_last})",
                String::from_utf8_lossy(&piece)
            );
        }
    }
}

#[test]
fn the_table_from_ranks_equals_the_table_from_the_equivalent_model() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (_, alphabet) = alphabet_vocab();
    let pool: &[u8] = b"abcdef \n1\xc3\xa9";
    let corpus: Vec<u8> = (0..4000)
        .map(|_| pool[next() as usize % pool.len()])
        .collect();
    let mut symbols: Vec<Vec<u8>> = corpus.iter().map(|&b| vec![b]).collect();
    let mut ranks: FxHashMap<Vec<u8>, u32> = (0..=255u8).map(|b| (vec![b], u32::from(b))).collect();
    let mut list: Vec<(String, String)> = Vec::new();
    let mut passed_over: HashSet<(Vec<u8>, Vec<u8>)> = HashSet::new();
    while list.len() < 300 {
        let mut counts: FxHashMap<(Vec<u8>, Vec<u8>), usize> = FxHashMap::default();
        for pair in symbols.windows(2) {
            let pair = (pair[0].clone(), pair[1].clone());
            if pair.0 != b" " && pair.1 != b" " && !passed_over.contains(&pair) {
                *counts.entry(pair).or_default() += 1;
            }
        }
        let Some(((a, b), _)) = counts
            .into_iter()
            .max_by_key(|((a, b), n)| (*n, std::cmp::Reverse((a.clone(), b.clone()))))
        else {
            break;
        };
        let token = [a.as_slice(), b.as_slice()].concat();
        if ranks.contains_key(&token) {
            passed_over.insert((a, b));
            continue;
        }
        ranks.insert(token.clone(), ranks.len() as u32);
        list.push((mapped(&alphabet, &a), mapped(&alphabet, &b)));
        let mut merged = Vec::with_capacity(symbols.len());
        let mut i = 0;
        while i < symbols.len() {
            if i + 1 < symbols.len() && symbols[i] == a && symbols[i + 1] == b {
                merged.push(token.clone());
                i += 2;
            } else {
                merged.push(symbols[i].clone());
                i += 1;
            }
        }
        symbols = merged;
    }
    let from_ranks = MergeTable::from_ranks(&ranks).expect("a complete table");
    let (mut vocab, _) = alphabet_vocab();
    let mut merges = Merges::new();
    for (a, b) in &list {
        let merged = format!("{a}{b}");
        let id = vocab.len() as u32;
        vocab.entry(merged).or_insert(id);
        merges.push((a.clone(), b.clone()));
    }
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .expect("a byte-level BPE");
    let from_model = table_of(&model);
    let own = own_encoder(&ranks);
    let token_of_rank: FxHashMap<u32, &Vec<u8>> =
        ranks.iter().map(|(token, &rank)| (rank, token)).collect();
    for round in 0..3000 {
        let len = 1 + round % 40;
        let piece: Vec<u8> = (0..len)
            .map(|_| pool[next() as usize % pool.len()])
            .collect();
        let text = String::from_utf8_lossy(&piece).into_owned();
        let piece = text.as_bytes();
        let expected: Vec<u32> = own.encode_ordinary(&text);
        assert_eq!(table_ids(&from_ranks, piece), expected, "ranks: {text:?}");
        let via_model: Vec<Vec<u8>> = table_ids(&from_model, piece)
            .iter()
            .map(|&id| unmapped(&alphabet, &model.id_to_token(id).expect("a token")))
            .collect();
        let via_ranks: Vec<Vec<u8>> = expected
            .iter()
            .map(|id| token_of_rank[id].to_vec())
            .collect();
        assert_eq!(via_model, via_ranks, "model: {text:?}");
    }
}

#[test]
fn a_rank_set_the_table_cannot_stand_in_for_declines() {
    let bytes = |ranks: &mut FxHashMap<Vec<u8>, u32>| {
        for byte in 0..=255u8 {
            ranks.insert(vec![byte], u32::from(byte));
        }
    };
    let mut ranks = FxHashMap::default();
    bytes(&mut ranks);
    ranks.remove([0x7Fu8].as_slice());
    assert_eq!(
        MergeTable::from_ranks(&ranks)
            .err()
            .expect("declined")
            .to_string(),
        "byte 0x7f has no token"
    );
    let mut ranks = FxHashMap::default();
    bytes(&mut ranks);
    ranks.insert(b"ab".to_vec(), 256);
    ranks.insert(b"abcd".to_vec(), 257);
    assert_eq!(
        MergeTable::from_ranks(&ranks)
            .err()
            .expect("declined")
            .to_string(),
        "token 257 is no two tokens' concatenation"
    );
    let mut ranks = FxHashMap::default();
    bytes(&mut ranks);
    ranks.insert(b"ab".to_vec(), 256);
    ranks.insert(b"bcd".to_vec(), 257);
    ranks.insert(b"bc".to_vec(), 258);
    ranks.insert(b"abcd".to_vec(), 259);
    assert_eq!(
        MergeTable::from_ranks(&ranks)
            .err()
            .expect("declined")
            .to_string(),
        "token 259 is not the merge of its bytes"
    );
    assert_eq!(own_encoder(&ranks).encode_ordinary("abcd"), vec![259]);
    ranks.remove(b"abcd".as_slice());
    assert!(MergeTable::from_ranks(&ranks).is_ok());
    ranks.insert(b"ab".to_vec(), 1 << 30);
    assert_eq!(
        MergeTable::from_ranks(&ranks)
            .err()
            .expect("declined")
            .to_string(),
        "ranks up to 1073741825 on a table bounded at 4194304"
    );
}

#[test]
fn a_token_is_declined_when_a_pair_across_its_halves_merges_first() {
    for (merges, taken) in [
        ([("b", "c"), ("a", "b"), ("c", "d"), ("ab", "cd")], false),
        ([("b", "c"), ("c", "d"), ("a", "b"), ("ab", "cd")], false),
        (
            [("a", "b"), ("ab", "ab"), ("abab", "c"), ("ab", "ababc")],
            false,
        ),
        ([("a", "b"), ("c", "d"), ("b", "c"), ("ab", "cd")], true),
        ([("ab", "a"), ("a", "b"), ("ab", "b"), ("ab", "abb")], false),
    ] {
        let ranks = ranks_of(&merges, false);
        assert_eq!(
            MergeTable::from_ranks(&ranks)
                .err()
                .map(|declined| declined.to_string()),
            (!taken).then(|| "token 259 is not the merge of its bytes".to_string()),
            "{merges:?}"
        );
        let token = format!("{}{}", merges[3].0, merges[3].1);
        assert_eq!(
            byte_pair_split(token.as_bytes(), &ranks) == [token.as_bytes()],
            taken,
            "{merges:?}"
        );
    }
}

#[test]
fn the_leftmost_of_a_repeated_pair_merges_first() {
    let bpe = model_with(&[("a", "a")], false);
    let table = table_of(&bpe);
    let aa = bpe.token_to_id("aa").expect("aa");
    let a = bpe.token_to_id("a").expect("a");
    assert_eq!(table_ids(&table, b"aaa"), vec![aa, a]);
    assert_eq!(table_ids(&table, b"aaaaa"), vec![aa, aa, a]);
    for len in [
        SHORT_PIECE_TINY,
        SHORT_PIECE_TINY + 1,
        SHORT_PIECE_SMALL,
        SHORT_PIECE_SMALL + 1,
        SHORT_PIECE_SYMBOLS,
        SHORT_PIECE_SYMBOLS + 1,
        SHORT_PIECE_SYMBOLS * 2 + 1,
    ] {
        let mut expected = vec![aa; len / 2];
        if len % 2 == 1 {
            expected.push(a);
        }
        assert_eq!(table_ids(&table, &vec![b'a'; len]), expected, "{len} a's");
    }
}

#[test]
fn rank_order_is_the_merge_lists_order_not_the_vocabularys() {
    let bpe = model_with(&[("b", "c"), ("a", "b"), ("ab", "c")], false);
    let table = table_of(&bpe);
    let (_, alphabet) = alphabet_vocab();
    assert_eq!(
        table_ids(&table, b"abc"),
        vec![
            bpe.token_to_id("a").expect("a"),
            bpe.token_to_id("bc").expect("bc")
        ]
    );
    assert_eq!(
        table_ids(&table, b"abc"),
        model_ids(&bpe, &alphabet, b"abc")
    );
}

#[test]
fn random_pieces_merge_to_the_models_ids_on_a_random_vocabulary() {
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (mut vocab, alphabet) = alphabet_vocab();
    let pool: &[u8] = b"abcde\n1 \xc4\xa0";
    let corpus: Vec<u8> = (0..6000)
        .map(|_| pool[next() as usize % pool.len()])
        .collect();
    let mut list = Merges::new();
    let mut seen = HashSet::new();
    let mapped_corpus = mapped(&alphabet, &corpus);
    let chars: Vec<char> = mapped_corpus.chars().collect();
    let mut tokens: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
    while list.len() < 400 {
        let i = next() as usize % (tokens.len() - 1);
        let (a, b) = (tokens[i].clone(), tokens[i + 1].clone());
        if !seen.insert((a.clone(), b.clone())) {
            continue;
        }
        let merged = format!("{a}{b}");
        if vocab.contains_key(&merged) {
            continue;
        }
        let id = vocab.len() as u32;
        vocab.insert(merged.clone(), id);
        list.push((a, b));
        tokens[i] = merged;
        tokens.remove(i + 1);
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, list)
        .build()
        .expect("a random BPE");
    let table = table_of(&bpe);
    for round in 0..3000 {
        let len = 1 + round % 140;
        let start = next() as usize % (corpus.len() - len);
        let piece = &corpus[start..start + len];
        assert_eq!(
            table_ids(&table, piece),
            model_ids(&bpe, &alphabet, piece),
            "piece {:?}",
            String::from_utf8_lossy(piece)
        );
    }
}

#[test]
fn a_token_produced_by_two_pairs_merges_as_the_model_does() {
    let (_, alphabet) = alphabet_vocab();
    for ignore_merges in [false, true] {
        let bpe = model_with(
            &[
                ("a", "b"),
                ("b", "c"),
                ("ab", "c"),
                ("a", "bc"),
                ("c", "a"),
                ("abc", "a"),
                ("ab", "ca"),
                ("b", "ca"),
                ("a", "bca"),
            ],
            ignore_merges,
        );
        let table = table_of(&bpe);
        for piece in [
            "abc",
            "abca",
            "abcabc",
            "xabcx",
            "ababc",
            "abcbc",
            "aabcca",
            "cabcab",
            "bcabca",
            "abcabcabcabcabcabcabcabcabcabc",
            "aaabbbcccabcabc",
        ] {
            let piece = piece.as_bytes();
            if ignore_merges && bpe.token_to_id(&mapped(&alphabet, piece)).is_some() {
                continue;
            }
            assert_eq!(
                table_ids(&table, piece),
                model_ids(&bpe, &alphabet, piece),
                "piece {:?} (ignore_merges {ignore_merges})",
                String::from_utf8_lossy(piece)
            );
        }
    }
}

fn merge_ids(bpe: &BPE) -> Vec<[u32; 3]> {
    MergeTable::merges_of(&ModelWrapper::BPE(bpe.clone()), bpe).expect("the merges resolve")
}

/// The 32 merges the gate reads, of bytes no case below uses (pairs over `q..z`),
/// put first so that a case of a few merges passes the walk's sample.
fn warmup() -> Vec<(String, String)> {
    let letters = "qrstuvwxyz";
    letters
        .chars()
        .flat_map(|a| letters.chars().map(move |b| (a.to_string(), b.to_string())))
        .take(32)
        .collect()
}

fn warmed(merges: &[(&str, &str)]) -> BPE {
    let warm = warmup();
    let all: Vec<(&str, &str)> = warm
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .chain(merges.iter().copied())
        .collect();
    model_with(&all, false)
}

fn proven_of(bpe: &BPE) -> (MergeTable, Option<WholeTokens>) {
    proven_of_list(bpe, &merge_ids(bpe))
}

fn list_ids(bpe: &BPE, list: &[(String, String)]) -> Vec<[u32; 3]> {
    let id = |token: &str| bpe.token_to_id(token).expect("an entry");
    list.iter()
        .map(|(a, b)| [id(a), id(b), id(&format!("{a}{b}"))])
        .collect()
}

fn proven_of_list(bpe: &BPE, merges: &[[u32; 3]]) -> (MergeTable, Option<WholeTokens>) {
    let read = crate::word_cache::ReadBpe {
        pairs: crate::word_cache::Pairs::new(Some(merges.to_vec().into_boxed_slice())),
        max_id: None,
        dense: false,
        tokens: None,
        index: None,
    };
    let table = MergeTable::from_model(
        &ModelWrapper::BPE(bpe.clone()),
        ByteTokens::Alphabet,
        Some(&read),
    )
    .expect("a table of the read");
    let merges = merges.to_vec();
    let proven = table
        .merges_build_up(&merges)
        .then(|| table.tokens_merged_whole(&merges, bpe.get_vocab_size(), table.byte_tokens()));
    (table, proven)
}

fn assert_proven_merge_whole(bpe: &BPE, table: &MergeTable, proven: &WholeTokens) {
    let (_, alphabet) = alphabet_vocab();
    for id in 0..bpe.get_vocab_size() as u32 {
        if proven.holds(id) {
            let entry = bpe.id_to_token(id).expect("an entry");
            let raw = unmapped(&alphabet, &entry);
            assert_eq!(table_ids(table, &raw), [id], "token {id} {entry:?}");
            assert_eq!(
                model_ids(bpe, &alphabet, &raw),
                [id],
                "token {id} {entry:?}"
            );
        }
    }
}

#[test]
fn a_token_is_proven_whole_unless_a_pair_across_its_halves_merges_first() {
    for (merges, whole) in [
        ([("b", "c"), ("a", "b"), ("c", "d"), ("ab", "cd")], false),
        ([("b", "c"), ("c", "d"), ("a", "b"), ("ab", "cd")], false),
        (
            [("a", "b"), ("ab", "ab"), ("abab", "c"), ("ab", "ababc")],
            false,
        ),
        ([("a", "b"), ("c", "d"), ("b", "c"), ("ab", "cd")], true),
        ([("ab", "a"), ("a", "b"), ("ab", "b"), ("ab", "abb")], false),
    ] {
        let bpe = warmed(&merges);
        let (table, proven) = proven_of(&bpe);
        let proven = proven.expect("the warm-up passes the sample");
        let token = format!("{}{}", merges[3].0, merges[3].1);
        let id = bpe.token_to_id(&token).expect("the last product");
        assert_eq!(proven.holds(id), whole, "{merges:?}");
        assert_eq!(
            table_ids(&table, token.as_bytes()) == [id],
            whole,
            "{merges:?}"
        );
        assert_proven_merge_whole(&bpe, &table, &proven);
    }
}

#[test]
fn an_unproven_product_is_never_a_proven_half() {
    let x = bytes_char()[0xE2].to_string();
    let xx = x.repeat(2);
    let (xxx, xxxx) = (x.repeat(3), x.repeat(4));
    let c = "c".to_string();
    let merges = [
        (x.as_str(), x.as_str()),
        (x.as_str(), xx.as_str()),
        (xx.as_str(), xx.as_str()),
        (xx.as_str(), c.as_str()),
        (xxxx.as_str(), xxx.as_str()),
    ];
    let bpe = warmed(&merges);
    let (table, proven) = proven_of(&bpe);
    let proven = proven.expect("the warm-up passes the sample");
    for token in [&xxx, &x.repeat(7)] {
        let id = bpe.token_to_id(token).expect("a product");
        let bytes = vec![0xE2; token.chars().count()];
        assert_ne!(
            table_ids(&table, &bytes),
            [id],
            "not the merge of its bytes"
        );
        assert!(!proven.holds(id), "{} bytes proven", token.chars().count());
    }
    assert!(proven.holds(bpe.token_to_id(&xxxx).expect("xxxx")));
    assert_proven_merge_whole(&bpe, &table, &proven);
}

#[test]
fn the_tokens_proven_whole_merge_whole_on_a_random_vocabulary() {
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (mut vocab, alphabet) = alphabet_vocab();
    let pool: &[u8] = b"abcab \xc4\xa0";
    let corpus: Vec<u8> = (0..4000)
        .map(|_| pool[next() as usize % pool.len()])
        .collect();
    let mut tokens: Vec<String> = mapped(&alphabet, &corpus)
        .chars()
        .map(|c| c.to_string())
        .collect();
    let mut list = Merges::new();
    while list.len() < 300 {
        let i = next() as usize % (tokens.len() - 1);
        let (a, b) = (tokens[i].clone(), tokens[i + 1].clone());
        let merged = format!("{a}{b}");
        // No pair among the first 64 is listed again, because a repeat would move after its second
        // listing, out of the order the walk's sample reads.
        if list.iter().take(64).any(|(x, y)| (x, y) == (&a, &b)) {
            tokens[i] = merged;
            tokens.remove(i + 1);
            continue;
        }
        if !vocab.contains_key(&merged) {
            let id = vocab.len() as u32;
            vocab.insert(merged.clone(), id);
        }
        list.push((a, b));
        tokens[i] = merged;
        tokens.remove(i + 1);
        if next() % 7 == 0 && list.len() > 64 {
            let again = list[64 + next() as usize % (list.len() - 64)].clone();
            list.push(again);
        }
    }
    let mut seen = HashSet::new();
    let once: Merges = list
        .iter()
        .filter(|pair| seen.insert((*pair).clone()))
        .cloned()
        .collect();
    let twice = BPE::builder()
        .vocab_and_merges(vocab.clone(), list.clone())
        .build()
        .expect("a random BPE");
    let (table, proven) = proven_of_list(&twice, &list_ids(&twice, &list));
    assert_proven_merge_whole(&twice, &table, &proven.expect("listed twice"));
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, once)
        .build()
        .expect("a random BPE");
    let (table, proven) = proven_of(&bpe);
    let proven = proven.expect("a list in learned order passes the sample");
    let size = bpe.get_vocab_size();
    let mut whole = 0;
    let mut held = 0;
    for id in 0..size as u32 {
        let entry = bpe.id_to_token(id).expect("an entry");
        let raw = unmapped(&alphabet, &entry);
        whole += usize::from(table_ids(&table, &raw) == [id] && raw.len() > 1);
        held += usize::from(proven.holds(id));
    }
    assert_proven_merge_whole(&bpe, &table, &proven);
    assert!(held > 0 && held <= whole, "{held} proven of {whole} whole");
    let short = table.tokens_merged_whole(&merge_ids(&bpe), 300, table.byte_tokens());
    assert!((300..size as u32).all(|id| !short.holds(id)));
}

fn learned_merges(bytes: &[u8], count: usize, mut state: u64) -> Vec<(String, String)> {
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (_, alphabet) = alphabet_vocab();
    let corpus: Vec<u8> = (0..count * 40)
        .map(|_| bytes[next() as usize % bytes.len()])
        .collect();
    let mut tokens: Vec<String> = mapped(&alphabet, &corpus)
        .chars()
        .map(|c| c.to_string())
        .collect();
    let mut seen = HashSet::new();
    let mut list = Vec::new();
    while list.len() < count && tokens.len() > 1 {
        let i = next() as usize % (tokens.len() - 1);
        let (a, b) = (tokens[i].clone(), tokens[i + 1].clone());
        if seen.insert(format!("{a}{b}")) {
            list.push((a.clone(), b.clone()));
        }
        tokens[i] = format!("{a}{b}");
        tokens.remove(i + 1);
    }
    list
}

fn model_of(list: &[(String, String)]) -> BPE {
    let merges: Vec<(&str, &str)> = list.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
    model_with(&merges, false)
}

#[test]
fn merges_out_of_learned_order_are_not_walked() {
    let learned = learned_merges(b"abcdefgh \xc4\xa0", 600, 0x2545_F491_4F6C_DD1D);
    let (table, proven) = proven_of(&model_of(&learned));
    assert_proven_merge_whole(&model_of(&learned), &table, &proven.expect("walked"));
    let mut reversed = learned.clone();
    reversed.reverse();
    let mut shuffled = learned.clone();
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for at in (1..shuffled.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        shuffled.swap(at, state as usize % (at + 1));
    }
    for (name, list) in [
        ("reversed", reversed),
        ("shuffled", shuffled),
        ("one merge", learned[..1].to_vec()),
        ("short of the sample", learned[..31].to_vec()),
        ("none", Vec::new()),
    ] {
        let (_, proven) = proven_of(&model_of(&list));
        assert!(proven.is_none(), "{name}");
    }
}

fn model_any_order(list: &[(String, String)]) -> BPE {
    let (mut vocab, _) = alphabet_vocab();
    for (a, b) in list {
        let id = vocab.len() as u32;
        vocab.entry(format!("{a}{b}")).or_insert(id);
    }
    BPE::builder()
        .vocab_and_merges(vocab, list.to_vec())
        .build()
        .expect("a byte-level BPE")
}

fn byte_pairs(count: usize) -> Vec<(String, String)> {
    let chars = &bytes_char()[96..];
    chars
        .iter()
        .flat_map(|&a| chars.iter().map(move |&b| (a.to_string(), b.to_string())))
        .take(count)
        .collect()
}

fn unprovable(count: usize) -> Vec<(String, String)> {
    let chars = &bytes_char()[..96];
    let halves: Vec<String> = chars
        .iter()
        .flat_map(|&a| chars.iter().map(move |&b| format!("{a}{b}")))
        .collect();
    (0..count)
        .map(|at| {
            (
                halves[at % halves.len()].clone(),
                halves[1 + at / halves.len()].clone(),
            )
        })
        .collect()
}

fn model_with_halves(list: &[(String, String)]) -> BPE {
    let (mut vocab, _) = alphabet_vocab();
    for (a, b) in list {
        for token in [a.clone(), b.clone(), format!("{a}{b}")] {
            let id = vocab.len() as u32;
            vocab.entry(token).or_insert(id);
        }
    }
    BPE::builder()
        .vocab_and_merges(vocab, list.to_vec())
        .build()
        .expect("a byte-level BPE")
}

#[test]
fn the_walk_stops_after_the_first_window_that_proves_under_a_quarter() {
    let in_window = |list: &[(String, String)], window: usize| {
        let ranks = window * 4096..(window + 1) * 4096;
        list[ranks.start..ranks.end.min(list.len())].to_vec()
    };
    for (proving, second_walked) in [(1024, true), (1023, false)] {
        let pairs = byte_pairs(proving + 20);
        let mut list = pairs[..proving].to_vec();
        let mut filler = unprovable(3 * 4096).into_iter();
        list.extend(filler.by_ref().take(4096 - proving));
        for window in 0..2 {
            list.extend(pairs[proving + 10 * window..proving + 10 * (window + 1)].to_vec());
            list.extend(filler.by_ref().take(4096 - 10));
        }
        assert_eq!(list.len(), 3 * 4096);
        let bpe = model_with_halves(&list);
        let (table, proven) = proven_of(&bpe);
        let proven = proven.expect("a stop keeps the proven tokens");
        let holds = |(a, b): &(String, String)| {
            proven.holds(bpe.token_to_id(&format!("{a}{b}")).expect("a product"))
        };
        let of_bytes = |window: usize| {
            in_window(&list, window)
                .into_iter()
                .filter(|pair| pairs.contains(pair))
                .collect::<Vec<_>>()
        };
        assert_eq!(of_bytes(0).len(), proving);
        assert_eq!((of_bytes(1).len(), of_bytes(2).len()), (10, 10));
        assert!(of_bytes(0).iter().all(holds), "{proving} proving");
        assert!(
            of_bytes(1).iter().all(|pair| holds(pair) == second_walked),
            "{proving} proving: the second window"
        );
        assert!(
            !of_bytes(2).iter().any(holds),
            "{proving} proving: the third window"
        );
        assert_proven_merge_whole(&bpe, &table, &proven);
    }
    let pairs = byte_pairs(1023);
    let mut list = pairs.clone();
    list.extend(unprovable(4096 - 1023 + 4200));
    list.push(pairs[100].clone());
    let bpe = model_with_halves(&list);
    let (table, proven) = proven_of_list(&bpe, &list_ids(&bpe, &list));
    let proven = proven.expect("a stop keeps the proven tokens");
    let again = format!("{}{}", pairs[100].0, pairs[100].1);
    assert!(!proven.holds(bpe.token_to_id(&again).expect("a product")));
    assert!(proven.holds(
        bpe.token_to_id(&format!("{}{}", pairs[99].0, pairs[99].1))
            .expect("a product")
    ));
    assert_proven_merge_whole(&bpe, &table, &proven);
}

#[test]
fn the_walk_is_asked_from_24_of_the_first_32_merges_built() {
    for (built, asked) in [(23, false), (24, true), (25, true)] {
        let later = byte_pairs(2 * (32 - built) + built);
        let mut list: Vec<(String, String)> = later[..built].to_vec();
        let late = &later[built..];
        for at in 0..32 - built {
            let (a, b) = (&late[2 * at], &late[2 * at + 1]);
            list.push((format!("{}{}", a.0, a.1), format!("{}{}", b.0, b.1)));
        }
        list.extend(late.iter().cloned());
        let bpe = model_any_order(&list);
        assert!(
            bpe.get_vocab_size() < HOT_SIDE as usize,
            "ids in the window"
        );
        let table = table_of(&bpe);
        assert_eq!(
            table.merges_build_up(&merge_ids(&bpe)),
            asked,
            "{built} built"
        );
    }
}

#[test]
fn the_walk_is_asked_from_32_merges() {
    for (count, asked) in [(31, false), (32, true), (33, true)] {
        let bpe = model_any_order(&byte_pairs(count));
        let table = table_of(&bpe);
        assert_eq!(
            table.merges_build_up(&merge_ids(&bpe)),
            asked,
            "{count} merges"
        );
    }
}

#[test]
fn a_pair_listed_again_counts_at_its_later_rank() {
    let pairs = byte_pairs(40);
    let (a, b) = pairs[34].clone();
    let ab = format!("{a}{b}");
    let c = pairs[35].1.clone();
    let mut list = pairs.clone();
    list.push((a.clone(), b.clone()));
    let bpe = model_any_order(&list);
    let (table, proven) = proven_of_list(&bpe, &list_ids(&bpe, &list));
    let proven = proven.expect("a pair listed again");
    assert!(
        proven.holds(bpe.token_to_id(&ab).expect("ab")),
        "at its later listing"
    );
    assert_proven_merge_whole(&bpe, &table, &proven);
    let mut list = pairs[..34].to_vec();
    list.push((ab.clone(), c.clone()));
    list.push((a, b));
    list.push((c.clone(), c.clone()));
    list.push((ab.clone(), c.clone()));
    let bpe = model_any_order(&list);
    let (table, proven) = proven_of_list(&bpe, &list_ids(&bpe, &list));
    let proven = proven.expect("an unproven pair listed again");
    assert!(proven.holds(bpe.token_to_id(&format!("{ab}{c}")).expect("abc")));
    assert_proven_merge_whole(&bpe, &table, &proven);
    let (b2, c2) = (pairs[34].1.clone(), pairs[36].1.clone());
    let mut list = pairs[..34].to_vec();
    list.push(pairs[34].clone());
    list.push((b2.clone(), c2.clone()));
    list.push((ab.clone(), c2.clone()));
    list.push(pairs[34].clone());
    let bpe = model_any_order(&list);
    let (table, proven) = proven_of_list(&bpe, &list_ids(&bpe, &list));
    let proven = proven.expect("a pair listed again");
    let abc = format!("{ab}{c2}");
    let id = bpe.token_to_id(&abc).expect("abc");
    let (_, alphabet) = alphabet_vocab();
    assert_ne!(table_ids(&table, &unmapped(&alphabet, &abc)), [id]);
    assert!(!proven.holds(id), "proven by the earlier listing");
    assert_proven_merge_whole(&bpe, &table, &proven);
}

#[test]
fn a_reversed_list_inside_the_window_is_not_walked() {
    let mut list = learned_merges(b"abcdef", 200, 0x51F1_5EED_0000_0001);
    list.reverse();
    let bpe = model_any_order(&list);
    assert!(
        bpe.get_vocab_size() < HOT_SIDE as usize,
        "ids in the window"
    );
    let (_, proven) = proven_of(&bpe);
    assert!(proven.is_none());
}

#[test]
fn the_seed_takes_a_proven_entrys_ids_from_the_proof() {
    let (_, alphabet) = alphabet_vocab();
    let bpe = warmed(&[("b", "c"), ("a", "b"), ("c", "d"), ("ab", "cd")]);
    let table = table_of(&bpe);
    let id = bpe.token_to_id("abcd").expect("abcd");
    assert_ne!(
        table_ids(&table, b"abcd"),
        [id],
        "abcd does not merge whole"
    );
    let size = bpe.get_vocab_size();
    let every = WholeTokens(vec![u64::MAX; size.div_ceil(64)].into_boxed_slice());
    let model = ModelWrapper::BPE(bpe);
    let seeded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::super::NativeEncoder::vocabulary_seed_proven::<false>(
            &model,
            None,
            &alphabet,
            &table,
            None,
            &every,
            std::time::Instant::now(),
        )
    }));
    assert_eq!(
        seeded.is_err(),
        cfg!(debug_assertions),
        "the seed checks the proof where debug assertions are on, and only there"
    );
    match seeded {
        Err(panic) => {
            let message = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .unwrap_or_default();
            assert!(
                message.contains("proven but not the merge of its symbols"),
                "{message}"
            );
        }
        Ok((seed, _, _)) => {
            let key = super::super::short_pieces::ShortPieceKey::of(b"abcd").expect("a key");
            let mut ids = Vec::new();
            assert!(seed.ids_into(key, &mut ids));
            assert_eq!(ids, [id], "the proof's ids");
        }
    }
}

#[test]
fn the_sentencepiece_seed_takes_a_proven_entrys_ids_from_the_proof() {
    let mut vocab = Vocab::default();
    let mut add = |token: String| {
        let id = vocab.len() as u32;
        vocab.entry(token).or_insert(id);
    };
    add("<unk>".to_owned());
    for byte in 0..=255u8 {
        add(format!("<0x{byte:02X}>"));
    }
    for token in ["a", "b", "c", "d", "bc", "ab", "cd", "abcd"] {
        add(token.to_owned());
    }
    let merges: Merges = [("b", "c"), ("a", "b"), ("c", "d"), ("ab", "cd")]
        .iter()
        .map(|&(a, b)| (a.to_owned(), b.to_owned()))
        .collect();
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .byte_fallback(true)
        .unk_token("<unk>".to_owned())
        .build()
        .expect("a byte-fallback BPE");
    let id = bpe.token_to_id("abcd").expect("abcd");
    let size = bpe.get_vocab_size();
    let model = ModelWrapper::BPE(bpe);
    let chars = super::super::sentencepiece::CharSymbols::from_model(
        &model,
        super::super::sentencepiece::Marker::Never,
        None,
    )
    .expect("the sentencepiece path");
    let (mut symbols, mut ids) = (Vec::new(), Vec::new());
    chars.merge("abcd", &mut symbols, &mut ids);
    assert_ne!(ids, [id], "abcd does not merge whole");
    let mut bits = vec![0u64; size.div_ceil(64)];
    bits[id as usize / 64] |= 1 << (id % 64);
    let only_abcd = WholeTokens(bits.into_boxed_slice());
    let seeded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        super::super::NativeEncoder::vocabulary_seed_proven::<true>(
            &model,
            None,
            &bytes_char_array(),
            chars.table(),
            Some(&chars),
            &only_abcd,
            std::time::Instant::now(),
        )
    }));
    assert_eq!(seeded.is_err(), cfg!(debug_assertions));
    match seeded {
        Err(panic) => {
            let message = panic
                .downcast_ref::<String>()
                .map(String::as_str)
                .unwrap_or_default();
            let expected = format!("entry {id} proven but not the merge of its symbols");
            assert!(message.contains(&expected), "{message}");
        }
        Ok((seed, _, _)) => {
            let key = super::super::short_pieces::ShortPieceKey::of(b"abcd").expect("a key");
            let mut ids = Vec::new();
            assert!(seed.ids_into(key, &mut ids));
            assert_eq!(ids, [id], "the proof's ids");
        }
    }
}

fn bytes_char_array() -> [char; 256] {
    let mut alphabet = [' '; 256];
    alphabet.copy_from_slice(&bytes_char()[..]);
    alphabet
}

#[test]
fn a_vocabulary_without_merges_leaves_the_bytes() {
    let bpe = model_with(&[], false);
    let table = table_of(&bpe);
    let (_, alphabet) = alphabet_vocab();
    for piece in [&b"abc"[..], "é中😀".as_bytes(), &[b'x'; 300]] {
        assert_eq!(table_ids(&table, piece), model_ids(&bpe, &alphabet, piece));
        assert_eq!(table_ids(&table, piece).len(), piece.len());
    }
}

#[test]
fn models_the_table_cannot_stand_in_for_decline() {
    let declined = |bpe: BPE| {
        MergeTable::from_model(&ModelWrapper::BPE(bpe), ByteTokens::Alphabet, None)
            .err()
            .expect("declined")
            .to_string()
    };
    let mut dropout = model_with(&merges(), false);
    dropout.dropout = Some(0.1);
    assert_eq!(declined(dropout), "the model merges with dropout");
    let mut zero_dropout = model_with(&merges(), false);
    zero_dropout.dropout = Some(0.0);
    assert_eq!(table_of(&zero_dropout).merges(), merges().len());
    let mut prefix = model_with(&merges(), false);
    prefix.continuing_subword_prefix = Some("##".to_owned());
    assert_eq!(
        declined(prefix),
        "the model marks subwords with a prefix or a suffix"
    );
    let mut suffix = model_with(&merges(), false);
    suffix.end_of_word_suffix = Some("</w>".to_owned());
    assert_eq!(
        declined(suffix),
        "the model marks subwords with a prefix or a suffix"
    );
    let mut empty_marks = model_with(&merges(), false);
    empty_marks.continuing_subword_prefix = Some(String::new());
    empty_marks.end_of_word_suffix = Some(String::new());
    let table = table_of(&empty_marks);
    let (_, alphabet) = alphabet_vocab();
    for piece in pieces() {
        assert_eq!(
            table_ids(&table, &piece),
            model_ids(&empty_marks, &alphabet, &piece),
            "piece {:?}",
            String::from_utf8_lossy(&piece)
        );
    }
    let table = bytes_char();
    let mut vocab = Vocab::default();
    for ch in table.iter().filter(|&&ch| ch != table[0x7F]) {
        let id = vocab.len() as u32;
        vocab.insert(ch.to_string(), id);
    }
    let missing = BPE::builder()
        .vocab_and_merges(vocab, Merges::new())
        .build()
        .expect("bpe");
    let without = MergeTable::from_model(&ModelWrapper::BPE(missing), ByteTokens::Alphabet, None)
        .expect("a table without the byte's token");
    assert!(without.lacks_a_token_for(&[0x7F]));
    assert!(without.lacks_a_token_for(b"a\x7fb"));
    assert!(!without.lacks_a_token_for(b"ab"));
    let word_level = ModelWrapper::WordLevel(WordLevel::default());
    assert_eq!(
        MergeTable::from_model(&word_level, ByteTokens::Alphabet, None)
            .err()
            .expect("declined")
            .to_string(),
        "the model is not BPE"
    );
}

#[test]
fn a_byte_fallback_vocabulary_merges_its_symbols_as_the_model_does() {
    let mut vocab = Vocab::default();
    let add = |vocab: &mut Vocab, token: String| {
        if !vocab.contains_key(&token) {
            let id = vocab.len() as u32;
            vocab.insert(token, id);
        }
    };
    add(&mut vocab, "<unk>".to_owned());
    for byte in 0..=255u8 {
        add(&mut vocab, format!("<0x{byte:02X}>"));
    }
    for c in "▁thequickbrownfoxé中".chars() {
        add(&mut vocab, c.to_string());
    }
    let merges = [
        ("t", "h"),
        ("th", "e"),
        ("▁", "the"),
        ("q", "u"),
        ("qu", "i"),
        ("c", "k"),
        ("qui", "ck"),
        ("▁", "qu"),
        ("é", "é"),
        ("中", "中"),
        ("▁", "é"),
    ];
    let mut list = Merges::new();
    for (a, b) in merges {
        add(&mut vocab, format!("{a}{b}"));
        list.push((a.to_owned(), b.to_owned()));
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, list)
        .byte_fallback(true)
        .unk_token("<unk>".to_owned())
        .build()
        .expect("a byte-fallback BPE");
    let table = MergeTable::from_model(&ModelWrapper::BPE(bpe.clone()), ByteTokens::Hex, None)
        .expect("the table loads with hex byte tokens");
    assert_eq!(table.merges(), merges.len());
    assert!(
        table.hot.is_empty(),
        "a table built for character symbols carries no hot grid"
    );
    assert!(table.bytes() < (HOT_SIDE * HOT_SIDE) as usize * size_of::<u64>());
    let symbols = |word: &str| -> Vec<u32> {
        let mut symbols = Vec::new();
        for c in word.chars() {
            match bpe.token_to_id(&c.to_string()) {
                Some(id) => symbols.push(id),
                None => {
                    let mut utf8 = [0u8; 4];
                    for byte in c.encode_utf8(&mut utf8).bytes() {
                        symbols.push(
                            bpe.token_to_id(&format!("<0x{byte:02X}>"))
                                .expect("a byte token"),
                        );
                    }
                }
            }
        }
        symbols
    };
    for word in [
        "▁the",
        "▁thequick",
        "▁quick▁the",
        "éé",
        "中中中",
        "▁éé",
        "thethe",
        "▁thé",
        "x",
        "😀",
        "▁😀the",
        "▁the▁quick▁brown▁fox▁the▁quick▁brown▁fox▁the▁quick▁brown▁fox",
    ] {
        let mut ids = Vec::new();
        table.merge_symbols(&symbols(word), &mut ids);
        let expected: Vec<u32> = bpe
            .tokenize(word)
            .expect("the model tokenizes the word")
            .into_iter()
            .map(|token| token.id)
            .collect();
        assert_eq!(ids, expected, "word {word:?}");
    }
}

#[test]
fn the_merges_read_are_the_models_merges_with_a_gap_in_the_ids_too() {
    let (mut vocab, alphabet) = alphabet_vocab();
    let mut list = Merges::new();
    let mut id = 300;
    for (a, b) in merges() {
        let merged = format!("{a}{b}");
        if !vocab.contains_key(&merged) {
            vocab.insert(merged, id);
            id += 1;
        }
        list.push((a.to_owned(), b.to_owned()));
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, list)
        .build()
        .expect("a vocabulary with a gap builds");
    let read: serde_json::Value =
        serde_json::from_str(&super::serialized::merges_json(&bpe).expect("the merges read"))
            .expect("the merges are json");
    let full = serde_json::to_value(&bpe).expect("the model serializes");
    assert_eq!(read, full["merges"]);
    assert_eq!(read.as_array().map(Vec::len), Some(merges().len()));
    let table = table_of(&bpe);
    for piece in pieces() {
        assert_eq!(
            table_ids(&table, &piece),
            model_ids(&bpe, &alphabet, &piece),
            "piece {:?}",
            String::from_utf8_lossy(&piece)
        );
    }
}

#[test]
fn two_byte_characters_on_one_id_merge_as_the_model_does() {
    let (mut vocab, table) = alphabet_vocab();
    let a = vocab["a"];
    vocab.insert("b".to_owned(), a);
    let ac = vocab.len() as u32;
    vocab.insert("ac".to_owned(), ac);
    vocab.insert("bc".to_owned(), ac);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("a".to_owned(), "c".to_owned())])
        .build()
        .expect("a byte-level BPE");
    let merges = table_of(&bpe);
    for piece in [&b"ac"[..], b"bc", b"abc", b"cb"] {
        assert_eq!(
            table_ids(&merges, piece),
            model_ids(&bpe, &table, piece),
            "{piece:?}"
        );
    }
    assert_eq!(table_ids(&merges, b"bc"), [ac]);
}

#[test]
fn the_tables_bytes_are_the_grid_the_filter_and_its_buckets_at_half_load_or_less() {
    let bpe = model_with(&merges(), false);
    let table = table_of(&bpe);
    let merges = merges().len();
    let grid = (HOT_SIDE * HOT_SIDE) as usize * size_of::<u64>();
    let filter = table.pair_filter_bytes();
    assert!(
        filter * 8 >= PAIR_FILTER_BITS_PER_MERGE * merges && filter.is_power_of_two(),
        "{filter} filter bytes for {merges} merges"
    );
    let analysis = table.preformed.bytes();
    let entries = (table.bytes() - size_of::<MergeTable>() - grid - filter - analysis) / 16;
    assert_eq!(
        entries,
        4 * merges.div_ceil(2).max(2),
        "{entries} entries for {merges} merges"
    );
    assert!(
        entries >= 2 * merges,
        "{entries} entries for {merges} merges"
    );
}

#[test]
fn every_merge_passes_the_pair_filter_and_a_pair_that_is_none_mostly_does_not() {
    let fillers: Vec<String> = (0..HOT_SIDE).map(|i| format!("filler{i}")).collect();
    let fillers: Vec<&str> = fillers.iter().map(String::as_str).collect();
    let bpe = model_with_tokens(&merges(), &fillers);
    let table = table_of(&bpe);
    let id = |token: &str| bpe.token_to_id(token).expect("a token of the model");
    assert!(
        merges()
            .iter()
            .any(|&(a, b)| table.hot_index(id(a), id(b)).is_none()),
        "some merge must fall outside the hot window, or the filter goes untested"
    );
    for (a, b) in merges() {
        assert!(
            table.merge_of(id(a), id(b)) != Merge::NONE,
            "the merge ({a}, {b}) is not answered"
        );
        assert!(
            table.hot_index(id(a), id(b)).is_some() || table.pair_filter_admits(id(a), id(b)),
            "the merge ({a}, {b}) fails the filter"
        );
    }
    let ids = bpe.get_vocab_size() as u64;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (mut none, mut admitted) = (0, 0);
    while none < 20_000 {
        let (a, b) = ((next() % ids) as u32, (next() % ids) as u32);
        if table.hot_index(a, b).is_some() || table.merge_of(a, b) != Merge::NONE {
            continue;
        }
        none += 1;
        admitted += usize::from(table.pair_filter_admits(a, b));
    }
    assert!(
        admitted * 20 < none,
        "{admitted} of {none} pairs that are no merge pass the filter"
    );
}

#[test]
fn a_lookup_walks_a_full_bucket_into_the_next_and_stops_at_the_first_empty_entry() {
    let bpe = model_with(&merges(), false);
    let mut table = table_of(&bpe);
    let mut by_bucket: FxHashMap<usize, Vec<(u32, u32)>> = FxHashMap::default();
    for a in 1_000_000..1_100_000u32 {
        let key = MergeTable::pair_key(a, a + 1);
        by_bucket
            .entry(table.first_bucket(key))
            .or_default()
            .push((a, a + 1));
    }
    let pairs = by_bucket
        .values()
        .max_by_key(|pairs| pairs.len())
        .expect("a bucket with candidates");
    let (inserted, rest) = pairs.split_at(BUCKET + 1);
    for (rank, &(a, b)) in inserted.iter().enumerate() {
        table.insert(a, b, Merge::new(rank as u32, a));
    }
    for (rank, &(a, b)) in inserted.iter().enumerate() {
        assert_eq!(
            table.merge_of(a, b),
            Merge::new(rank as u32, a),
            "pair {rank}"
        );
    }
    let &(a, b) = rest.first().expect("a pair left over");
    let (word, bits) = table.pair_filter_slot(MergeTable::pair_key(a, b));
    table.pair_filter[word] |= bits;
    assert!(table.pair_filter_admits(a, b));
    assert_eq!(table.merge_of(a, b), Merge::NONE);
}

#[test]
fn a_lookup_walking_past_the_last_bucket_goes_on_at_the_first() {
    let bpe = model_with(&merges(), false);
    let mut table = table_of(&bpe);
    let last = table.buckets.len() - 1;
    let pairs: Vec<(u32, u32)> = (1_000_000..1_100_000u32)
        .map(|a| (a, a + 1))
        .filter(|&(a, b)| table.first_bucket(MergeTable::pair_key(a, b)) == last)
        .collect();
    let (inserted, rest) = pairs.split_at(BUCKET + 1);
    for (rank, &(a, b)) in inserted.iter().enumerate() {
        table.insert(a, b, Merge::new(rank as u32, a));
    }
    for (rank, &(a, b)) in inserted.iter().enumerate() {
        assert_eq!(
            table.merge_of(a, b),
            Merge::new(rank as u32, a),
            "pair {rank}"
        );
    }
    let &(a, b) = rest.first().expect("a pair left over");
    let (word, bits) = table.pair_filter_slot(MergeTable::pair_key(a, b));
    table.pair_filter[word] |= bits;
    assert!(table.pair_filter_admits(a, b));
    assert_eq!(table.merge_of(a, b), Merge::NONE);
}

#[test]
fn a_table_without_the_hot_grid_answers_no_pair_from_it_whatever_the_ids() {
    let mut vocab = Vocab::default();
    vocab.insert("<unk>".to_owned(), 0);
    for byte in 0..=255u8 {
        vocab.insert(format!("<0x{byte:02X}>"), 1 + u32::from(byte));
    }
    let (a, b, ab) = (1 << 31, (1 << 31) + 1, (1 << 31) + 2);
    vocab.insert("a".to_owned(), a);
    vocab.insert("b".to_owned(), b);
    vocab.insert("ab".to_owned(), ab);
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, vec![("a".to_owned(), "b".to_owned())])
        .byte_fallback(true)
        .unk_token("<unk>".to_owned())
        .build()
        .expect("a byte-fallback BPE");
    let table = MergeTable::from_model(&ModelWrapper::BPE(bpe), ByteTokens::Hex, None)
        .expect("the table loads with ids at 2^31");
    assert!(table.hot.is_empty());
    assert_eq!(table.hot_index(a, b), None);
    assert_eq!(table.merge_of(a, b), Merge::new(0, ab));
    assert_eq!(table.merge_of(a, a), Merge::NONE);
}

#[test]
fn the_pair_filter_admits_about_one_absent_pair_in_twenty_at_a_vocabularys_size() {
    const MERGES: usize = 131_072;
    const IDS: u64 = 160_000;
    let mut state = 0x6A09_E667_F3BC_C909u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut table = MergeTable::with_capacity(MERGES, false, false);
    let mut pairs = HashSet::new();
    while pairs.len() < MERGES {
        let (a, b) = ((next() % IDS) as u32, (next() % IDS) as u32);
        if pairs.insert((a, b)) {
            let rank = pairs.len() as u32 - 1;
            table.insert(a, b, Merge::new(rank, IDS as u32 + rank));
        }
    }
    assert!(
        table.pair_filter_bytes() * 8 == PAIR_FILTER_BITS_PER_MERGE * MERGES,
        "{} filter bytes for {MERGES} merges",
        table.pair_filter_bytes()
    );
    for &(a, b) in &pairs {
        assert!(
            table.pair_filter_admits(a, b),
            "the merge ({a}, {b}) fails the filter"
        );
    }
    let (mut none, mut admitted) = (0usize, 0usize);
    while none < 200_000 {
        let (a, b) = ((next() % IDS) as u32, (next() % IDS) as u32);
        if pairs.contains(&(a, b)) {
            continue;
        }
        none += 1;
        admitted += usize::from(table.pair_filter_admits(a, b));
    }
    let rate = admitted as f64 / none as f64;
    assert!(
        (0.03..0.07).contains(&rate),
        "{admitted} of {none} absent pairs pass the filter ({:.2} %)",
        100.0 * rate
    );
}
fn random_character_model(seed: u64, merges: usize) -> (BPE, [char; 256], Vec<u8>) {
    let mut state = seed;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let (mut vocab, alphabet) = alphabet_vocab();
    let pool: &[&str] = &[
        "中", "文", "日", "本", "語", "の", "한", "국", "п", "р", "и", "в", "ε", "é", "😀", "a",
        "b", " ",
    ];
    let corpus: Vec<u8> = (0..4000)
        .flat_map(|_| pool[next() as usize % pool.len()].as_bytes().to_vec())
        .collect();
    let mut list = Merges::new();
    let mut seen = HashSet::new();
    let mapped_corpus = mapped(&alphabet, &corpus);
    let mut tokens: Vec<String> = mapped_corpus.chars().map(|c| c.to_string()).collect();
    let mut whole: Vec<String> = Vec::new();
    for entry in pool {
        let m = mapped(&alphabet, entry.as_bytes());
        if m.chars().count() > 1 && next() % 4 != 0 {
            whole.push(m);
        }
    }
    for m in &whole {
        let parts: Vec<String> = m.chars().map(|c| c.to_string()).collect();
        let mut acc = parts[0].clone();
        for part in &parts[1..] {
            let merged = format!("{acc}{part}");
            if seen.insert((acc.clone(), part.clone())) {
                if !vocab.contains_key(&merged) {
                    let id = vocab.len() as u32;
                    vocab.insert(merged.clone(), id);
                }
                list.push((acc.clone(), part.clone()));
            }
            acc = merged;
        }
    }
    let mut rebuilt: Vec<String> = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let run = whole.iter().find(|m| {
            let n = m.chars().count();
            i + n <= tokens.len() && tokens[i..i + n].concat() == **m
        });
        match run {
            Some(m) => {
                i += m.chars().count();
                rebuilt.push(m.clone());
            }
            None => {
                rebuilt.push(tokens[i].clone());
                i += 1;
            }
        }
    }
    tokens = rebuilt;
    while list.len() < merges {
        let i = next() as usize % (tokens.len() - 1);
        let (a, b) = (tokens[i].clone(), tokens[i + 1].clone());
        if !seen.insert((a.clone(), b.clone())) {
            continue;
        }
        let merged = format!("{a}{b}");
        if vocab.contains_key(&merged) {
            continue;
        }
        let id = vocab.len() as u32;
        vocab.insert(merged.clone(), id);
        list.push((a, b));
        tokens[i] = merged;
        tokens.remove(i + 1);
    }
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, list)
        .build()
        .expect("a random BPE");
    (bpe, alphabet, corpus)
}

#[test]
fn pieces_of_multi_byte_scripts_merge_to_the_models_ids_from_pre_formed_characters() {
    let mut pre_formed_somewhere = 0;
    let mut answered_somewhere = 0;
    for seed in [
        0x2545_F491_4F6C_DD1Du64,
        0x9E37_79B9_7F4A_7C15,
        0xD6E8_FEB8_6659_FD93,
    ] {
        let (bpe, alphabet, corpus) = random_character_model(seed, 900);
        let table = table_of(&bpe);
        pre_formed_somewhere += table.preformed_characters();
        let mut state = seed ^ 0xA5A5;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for round in 0..3000 {
            let len = 1 + round % 300;
            let start = next() as usize % (corpus.len() - len);
            let piece = &corpus[start..start + len];
            let (ids, answered) = table_ids_preformed(&table, piece);
            assert_eq!(
                ids,
                model_ids(&bpe, &alphabet, piece),
                "seed {seed:#x} piece {:?}",
                String::from_utf8_lossy(piece)
            );
            answered_somewhere += usize::from(answered);
        }
        assert!(
            answered_somewhere > 0,
            "seed {seed:#x}: the pre-formed path answered no piece"
        );
        answered_somewhere = 0;
    }
    assert!(pre_formed_somewhere > 0, "no draw pre-formed a character");
}

#[test]
fn a_character_pre_forms_only_under_the_three_conditions() {
    let (_, alphabet) = alphabet_vocab();
    let zhong = mapped(&alphabet, "中".as_bytes());
    let (e4, b8, ad) = (
        zhong.chars().next().expect("E4").to_string(),
        zhong.chars().nth(1).expect("B8").to_string(),
        zhong.chars().nth(2).expect("AD").to_string(),
    );
    let e4b8 = format!("{e4}{b8}");
    let bpe = model_with(
        &[(&e4, &b8), (&e4b8, &ad), (&zhong, &zhong)].map(|(a, b)| (a.as_str(), b.as_str())),
        false,
    );
    let table = table_of(&bpe);
    assert_eq!(table.preformed_characters(), 1);
    let (ids, answered) = table_ids_preformed(&table, "中中".as_bytes());
    assert!(
        answered,
        "the pre-formed path answers a piece of pre-formed characters"
    );
    assert_eq!(ids, model_ids(&bpe, &alphabet, "中中".as_bytes()));
    let bpe = model_with(
        &[(&e4, &b8), (&zhong, &zhong), (&e4b8, &ad)].map(|(a, b)| (a.as_str(), b.as_str())),
        false,
    );
    let table = table_of(&bpe);
    assert_eq!(table.preformed_characters(), 0);
    assert!(!table_ids_preformed(&table, "中中".as_bytes()).1);
    assert_eq!(
        table_ids_preformed(&table, "中中".as_bytes()).0,
        model_ids(&bpe, &alphabet, "中中".as_bytes())
    );
    let bpe = model_with_tokens(
        &[(&e4, &b8), (&zhong, &zhong)].map(|(a, b)| (a.as_str(), b.as_str())),
        &[zhong.as_str()],
    );
    assert_eq!(table_of(&bpe).preformed_characters(), 0);
    let bpe = model_with(
        &[
            (e4.as_str(), b8.as_str()),
            ("a", e4b8.as_str()),
            (e4b8.as_str(), ad.as_str()),
            (zhong.as_str(), zhong.as_str()),
        ],
        false,
    );
    let table = table_of(&bpe);
    assert_eq!(table.preformed_characters(), 1);
    assert!(!table_ids_preformed(&table, "a中".as_bytes()).1);
    assert!(table_ids_preformed(&table, "中中a".as_bytes()).1);
    for text in ["a中中", "b中中", "中中a", "a中", "中a中"] {
        assert_eq!(
            table_ids_preformed(&table, text.as_bytes()).0,
            model_ids(&bpe, &alphabet, text.as_bytes()),
            "{text}"
        );
    }
}

#[test]
fn a_rank_vocabulary_pre_forms_its_characters() {
    let (_, alphabet) = alphabet_vocab();
    let zhong = mapped(&alphabet, "中".as_bytes());
    let [e4, b8, ad] = [0, 1, 2].map(|i| zhong.chars().nth(i).expect("a byte").to_string());
    let e4b8 = format!("{e4}{b8}");
    let merges =
        [(&e4, &b8), (&e4b8, &ad), (&zhong, &zhong)].map(|(a, b)| (a.as_str(), b.as_str()));
    let ranks = ranks_of(&merges, false);
    let table = MergeTable::from_ranks(&ranks).expect("a complete table");
    assert_eq!(table.preformed_characters(), 1);
    let model = model_with(&merges, false);
    let from_model = table_of(&model);
    assert_eq!(from_model.preformed_characters(), 1);
    let own = own_encoder(&ranks);
    let token_of_rank: FxHashMap<u32, &Vec<u8>> =
        ranks.iter().map(|(token, &rank)| (rank, token)).collect();
    for text in ["中", "中中", "中中中", "a中", "中a中"] {
        let (ids, answered) = table_ids_preformed(&table, text.as_bytes());
        assert!(answered, "{text}");
        assert_eq!(ids, own.encode_ordinary(text), "{text}");
        let (model_ids, model_answered) = table_ids_preformed(&from_model, text.as_bytes());
        assert!(model_answered, "model: {text}");
        let via_model: Vec<Vec<u8>> = model_ids
            .iter()
            .map(|&id| unmapped(&alphabet, &model.id_to_token(id).expect("a token")))
            .collect();
        let via_ranks: Vec<Vec<u8>> = ids.iter().map(|id| token_of_rank[id].to_vec()).collect();
        assert_eq!(via_model, via_ranks, "model: {text}");
    }
    let ranks = ranks_of(
        &[(&e4, &b8), (&zhong, &zhong), (&e4b8, &ad)].map(|(a, b)| (a.as_str(), b.as_str())),
        false,
    );
    let table = MergeTable::from_ranks(&ranks).expect("a complete table");
    assert_eq!(table.preformed_characters(), 0);
    let own = own_encoder(&ranks);
    for text in ["中中", "a中"] {
        let (ids, answered) = table_ids_preformed(&table, text.as_bytes());
        assert!(!answered, "{text}");
        assert_eq!(ids, own.encode_ordinary(text), "{text}");
    }
}

#[test]
fn a_pre_formed_piece_of_every_length_merges_to_the_models_ids() {
    let (_, alphabet) = alphabet_vocab();
    let zhong = mapped(&alphabet, "中".as_bytes());
    let [e4, b8, ad] = [0, 1, 2].map(|i| zhong.chars().nth(i).expect("a byte").to_string());
    let e4b8 = format!("{e4}{b8}");
    let bpe = model_with(
        &[(&e4, &b8), (&e4b8, &ad), (&zhong, &zhong)].map(|(a, b)| (a.as_str(), b.as_str())),
        false,
    );
    let table = table_of(&bpe);
    assert_eq!(table.preformed_characters(), 1);
    let mut empty = Vec::new();
    assert!(!table.merge_preformed(b"", &mut empty) && empty.is_empty());
    let units: [&[u8]; 3] = [b"a", "中".as_bytes(), "é".as_bytes()];
    for len in 0..=600usize {
        for pattern in [&[1usize][..], &[1, 0], &[1, 2], &[1, 2, 0]] {
            let mut piece = Vec::new();
            let mut at = 0;
            while piece.len() < len {
                let unit = units[pattern[at % pattern.len()]];
                if piece.len() + unit.len() <= len {
                    piece.extend_from_slice(unit);
                } else {
                    piece.push(b'a');
                }
                at += 1;
            }
            assert_eq!(piece.len(), len);
            let (ids, answered) = table_ids_preformed(&table, &piece);
            assert_eq!(
                ids,
                model_ids(&bpe, &alphabet, &piece),
                "{len} bytes, pattern {pattern:?}"
            );
            assert_eq!(
                answered,
                piece.starts_with("中".as_bytes()),
                "{len} bytes, pattern {pattern:?}"
            );
        }
    }
    for piece in [
        "中".to_owned() + &"é".repeat(14) + "a",
        "中".to_owned() + &"é".repeat(15),
        "中".to_owned() + &"é".repeat(18) + "a",
    ] {
        let (ids, answered) = table_ids_preformed(&table, piece.as_bytes());
        assert_eq!(ids, model_ids(&bpe, &alphabet, piece.as_bytes()), "{piece}");
        assert!(answered, "{piece}");
    }
    for piece in ["文".repeat(10) + "ab", "文".repeat(11)] {
        let (ids, answered) = table_ids_preformed(&table, piece.as_bytes());
        assert_eq!(ids, model_ids(&bpe, &alphabet, piece.as_bytes()), "{piece}");
        assert!(!answered, "{piece}");
    }
}

#[test]
fn a_run_of_one_character_overflows_the_stack_arrays_and_a_pair_no_token_holds_is_cut() {
    let (_, alphabet) = alphabet_vocab();
    let zhong = mapped(&alphabet, "中".as_bytes());
    let wen = mapped(&alphabet, "文".as_bytes());
    let [e4, b8, ad] = [0, 1, 2].map(|i| zhong.chars().nth(i).expect("a byte").to_string());
    let [e6, x96, x87] = [0, 1, 2].map(|i| wen.chars().nth(i).expect("a byte").to_string());
    let e4b8 = format!("{e4}{b8}");
    let e696 = format!("{e6}{x96}");
    let bpe = model_with(
        &[(&e4, &b8), (&e4b8, &ad), (&zhong, &zhong)].map(|(a, b)| (a.as_str(), b.as_str())),
        false,
    );
    let table = table_of(&bpe);
    assert_eq!(table.preformed_characters(), 1);
    for n in [
        1,
        2,
        3,
        SHORT_PIECE_SYMBOLS - 1,
        SHORT_PIECE_SYMBOLS,
        SHORT_PIECE_SYMBOLS + 1,
        200,
        300,
    ] {
        let piece = "中".repeat(n);
        let (ids, answered) = table_ids_preformed(&table, piece.as_bytes());
        assert!(answered, "{n} characters");
        assert_eq!(
            ids,
            model_ids(&bpe, &alphabet, piece.as_bytes()),
            "{n} characters"
        );
    }
    let bpe = model_with(
        &[(&e4, &b8), (&e4b8, &ad), (&e6, &x96), (&e696, &x87)]
            .map(|(a, b)| (a.as_str(), b.as_str())),
        false,
    );
    let table = table_of(&bpe);
    assert_eq!(table.preformed_characters(), 2);
    for text in ["中文", "中文中文", "文中", "a中文b"] {
        let (ids, answered) = table_ids_preformed(&table, text.as_bytes());
        assert!(answered, "{text}");
        assert_eq!(ids, model_ids(&bpe, &alphabet, text.as_bytes()), "{text}");
    }
}

fn read_of(bpe: &BPE) -> LateBoundModel {
    let json =
        serde_json::to_string(&ModelWrapper::BPE(bpe.clone())).expect("the model serializes");
    serde_json::from_str(&json).expect("the loading model reads its section")
}

/// Reads the section from JSON text because the built model's serializer walks every id up to the
/// largest, which would stall on a vocabulary numbered at 2^31.
fn section_of(
    vocab: &Vocab,
    merges: &[(&str, &str)],
    byte_fallback: bool,
    unk_token: Option<&str>,
) -> LateBoundModel {
    let vocab: std::collections::BTreeMap<&str, u32> = vocab
        .iter()
        .map(|(token, &id)| (token.as_str(), id))
        .collect();
    let section = serde_json::json!({
        "type": "BPE",
        "unk_token": unk_token,
        "byte_fallback": byte_fallback,
        "vocab": vocab,
        "merges": merges,
    });
    serde_json::from_value(section).expect("the loading model reads its section")
}

#[test]
fn the_read_of_a_section_builds_the_table_the_model_builds() {
    use crate::word_cache::ModelView;
    let bpe = model_with(&[("a", "b"), ("ab", "c"), ("d", "e")], false);
    let late = read_of(&bpe);
    let read = late.read().expect("a BPE section leaves a read");
    let merges = MergeTable::merges_of(late.wrapper(), &bpe).expect("the merges resolve");
    assert_eq!(read.pairs.get().as_deref(), Some(merges.as_slice()));
    assert_eq!(read.max_id, bpe.get_vocab().values().copied().max());
    let with = MergeTable::from_model(late.wrapper(), ByteTokens::Alphabet, Some(read))
        .expect("the table loads from the read");
    let without = MergeTable::from_model(late.wrapper(), ByteTokens::Alphabet, None)
        .expect("the table loads from the model");
    assert_eq!(
        (with.merges(), with.bytes(), with.preformed_characters()),
        (
            without.merges(),
            without.bytes(),
            without.preformed_characters()
        )
    );
    for piece in [&b"abc"[..], b"ab", b"cab", b"de", b"xyz", b"abcde"] {
        assert_eq!(
            table_ids(&with, piece),
            table_ids(&without, piece),
            "{piece:?}"
        );
    }

    let mut vocab = Vocab::default();
    for (id, token) in ["a", "_b", "ab"].into_iter().enumerate() {
        vocab.insert(token.to_owned(), id as u32);
    }
    let prefixed = BPE::builder()
        .vocab_and_merges(vocab, vec![("a".to_owned(), "_b".to_owned())])
        .continuing_subword_prefix("_".to_owned())
        .build()
        .expect("a BPE with a subword prefix");
    let late = read_of(&prefixed);
    let read = late.read().expect("a BPE section leaves a read");
    assert_eq!(
        *read.pairs.get(),
        None,
        "a merge the vocabulary spells otherwise is left to the model"
    );
    assert_eq!(read.max_id, Some(2));
    assert_eq!(
        MergeTable::from_model(late.wrapper(), ByteTokens::Alphabet, Some(read)).err(),
        MergeTable::from_model(late.wrapper(), ByteTokens::Alphabet, None).err()
    );
}

#[test]
fn a_model_with_more_merges_than_the_keys_carry_is_declined() {
    use crate::word_cache::ReadBpe;
    let model = ModelWrapper::BPE(model_with(&[("a", "b")], false));
    // Zeroed memory is enough: the read is refused by its length before any entry is read.
    let read = ReadBpe {
        pairs: crate::word_cache::Pairs::new(Some(
            vec![[0u32; 3]; super::MAX_RANKS].into_boxed_slice(),
        )),
        max_id: None,
        dense: false,
        tokens: None,
        index: None,
    };
    assert_eq!(
        MergeTable::from_model(&model, ByteTokens::Alphabet, Some(&read)).err(),
        Some(super::Declined::from(
            "more merges than a short merge's keys carry"
        ))
    );
    let last = SHORT_PIECE_SYMBOLS - 1;
    let mut short = super::ShortMerge::<SHORT_PIECE_SYMBOLS>::of(
        std::iter::repeat_n(0, SHORT_PIECE_SYMBOLS),
        SHORT_PIECE_SYMBOLS,
    );
    let mut key =
        |rank: usize, product: u32, at: usize| short.set_pair(at, Merge::new(rank as u32, product));
    let whole = key(0, 0x8000_0001, 1);
    assert_eq!(
        (whole >> super::SHORT_KEY_BITS) as u32,
        0x8000_0001,
        "the key carries the product whole, as `merge_at` reads it back"
    );
    assert!(
        key(super::MAX_RANKS - 1, u32::MAX, last) < super::NO_MERGE,
        "the greatest key of a rank the keys carry is a merge"
    );
    assert!(
        key(super::MAX_RANKS - 3, u32::MAX, last) < key(super::MAX_RANKS - 2, 0, 0),
        "a lower rank sorts first whatever its product and its position"
    );
    assert!(
        key(super::MAX_RANKS, 0, 0) >= super::NO_MERGE,
        "one rank more would read as no merge"
    );
    assert!(
        short.set_pair(0, Merge::NONE) >= super::NO_MERGE,
        "a pair that is no merge reads so at the first position too"
    );
}

#[test]
fn the_entries_by_id_are_the_vocabulary_walk_or_the_walk_itself() {
    use crate::word_cache::{entries_of, ModelView};
    fn sorted(mut entries: Vec<(u32, String)>) -> Vec<(u32, String)> {
        entries.sort();
        entries
    }
    let walk = |bpe: &BPE| {
        sorted(
            bpe.get_vocab()
                .into_iter()
                .map(|(token, id)| (id, token))
                .collect(),
        )
    };

    let dense = model_with(&[("a", "b")], false);
    let late = read_of(&dense);
    assert!(late.read().is_some_and(|read| read.dense));
    assert!(
        late.read().is_some_and(|read| read.tokens.is_some()),
        "a dense vocabulary is listed"
    );
    assert_eq!(
        sorted(
            entries_of(&dense, late.read())
                .map(|(id, token)| (id, token.into_owned()))
                .collect()
        ),
        walk(&dense)
    );
    assert_eq!(
        sorted(
            entries_of(&dense, None)
                .map(|(id, token)| (id, token.into_owned()))
                .collect()
        ),
        walk(&dense)
    );

    let mut vocab = Vocab::default();
    vocab.insert("<unk>".to_owned(), 0);
    for byte in 0..=255u8 {
        vocab.insert(format!("<0x{byte:02X}>"), 1 + u32::from(byte));
    }
    vocab.insert("a".to_owned(), 1 << 31);
    vocab.insert("b".to_owned(), (1 << 31) + 1);
    vocab.insert("ab".to_owned(), (1 << 31) + 2);
    let late = section_of(&vocab, &[("a", "b")], true, Some("<unk>"));
    let sparse = BPE::builder()
        .vocab_and_merges(vocab, vec![("a".to_owned(), "b".to_owned())])
        .byte_fallback(true)
        .unk_token("<unk>".to_owned())
        .build()
        .expect("a byte-fallback BPE numbered at 2^31");
    assert!(late.read().is_some_and(|read| !read.dense));
    assert_eq!(
        late.read().and_then(|read| read.max_id),
        Some((1 << 31) + 2)
    );
    assert_eq!(
        sorted(
            entries_of(&sparse, late.read())
                .map(|(id, token)| (id, token.into_owned()))
                .collect()
        ),
        walk(&sparse)
    );

    let mut vocab = Vocab::default();
    for (token, id) in [("a", 0), ("b", 0), ("c", 2)] {
        vocab.insert(token.to_owned(), id);
    }
    // Built from the section's text because the built model's serializer writes one token per id,
    // so a read through it would see a gap at 1 and clear `dense` by the gap check, not the
    // duplicate check.
    let late = section_of(&vocab, &[], false, None);
    let doubled = BPE::builder()
        .vocab_and_merges(vocab, Vec::new())
        .build()
        .expect("a BPE with two tokens on one id");
    assert_eq!(late.read().and_then(|read| read.max_id), Some(2));
    assert!(late.read().is_some_and(|read| !read.dense));
    let entries = sorted(
        entries_of(&doubled, late.read())
            .map(|(id, token)| (id, token.into_owned()))
            .collect(),
    );
    assert_eq!(entries.len(), 3, "both tokens of the shared id");
    assert_eq!(entries, walk(&doubled));
    assert!(
        late.read().is_some_and(|read| read.tokens.is_none()),
        "two tokens on one id are walked, not listed"
    );
}

#[test]
fn the_listing_holds_every_token_under_its_id() {
    use crate::word_cache::Listing;
    let mut vocab = Vocab::default();
    for (id, token) in ["a", "b", "ab", "\u{e9}", "a\u{e9}"]
        .into_iter()
        .enumerate()
    {
        vocab.insert(token.to_owned(), id as u32);
    }
    let listing = Listing::of(&vocab).expect("a dense vocabulary lists");
    assert_eq!(listing.len(), 5);
    for (token, &id) in &vocab {
        assert_eq!(listing.get(id), Some(token.as_str()));
    }
    assert_eq!(listing.get(5), None, "past the end");
    let mut sparse = Vocab::default();
    sparse.insert("a".to_owned(), 0);
    sparse.insert("b".to_owned(), 2);
    assert!(Listing::of(&sparse).is_none(), "a gap: no listing");
    let mut twice = Vocab::default();
    twice.insert("a".to_owned(), 0);
    twice.insert("b".to_owned(), 0);
    assert!(
        Listing::of(&twice).is_none(),
        "two tokens on one id: no listing"
    );
}

#[test]
fn fragment_rules_match_every_byte_on_short_and_long_pieces() {
    let (_, alphabet) = alphabet_vocab();
    let ch = "中";
    let zhong = mapped(&alphabet, ch.as_bytes());
    let [e4, b8, ad] = [0, 1, 2].map(|i| zhong.chars().nth(i).expect("a byte").to_string());
    let e4b8 = format!("{e4}{b8}");
    let a = mapped(&alphabet, b"a");
    let b = mapped(&alphabet, b"b");
    let c = mapped(&alphabet, b"c");
    let d = mapped(&alphabet, b"d");
    let x = mapped(&alphabet, b"x");
    let y = mapped(&alphabet, b"y");
    let w = mapped(&alphabet, b"w");
    let z = mapped(&alphabet, b"z");
    let q = mapped(&alphabet, b"q");
    let ab = format!("{a}{b}");
    let dc = format!("{d}{c}");
    let xy = format!("{x}{y}");
    let zw = format!("{z}{w}");
    let bpe = model_with(
        &[
            (&a, &b),
            (&d, &c),
            (&x, &y),
            (&z, &w),
            (&ab, &e4),
            (&dc, &e4),
            (&z, &e4),
            (&ad, &xy),
            (&ad, &zw),
            (&ad, &q),
            (&e4, &b8),
            (&e4b8, &ad),
            (&zhong, &zhong),
        ]
        .map(|(l, r)| (l.as_str(), r.as_str())),
        false,
    );
    let table = table_of(&bpe);
    assert_eq!(table.preformed_characters(), 1);
    let cases = [
        (format!("ab{ch}m"), false),
        (format!("dc{ch}m"), false),
        (format!("z{ch}m"), false),
        (format!("m{ch}xy"), false),
        (format!("m{ch}zw"), false),
        (format!("m{ch}q"), false),
        (format!("cb{ch}m"), true),
        (format!("ac{ch}m"), true),
        (format!("m{ch}zy"), true),
        (format!("m{ch}xz"), true),
        (format!("{ch}xy").repeat(6), false),
        (format!("ab{ch}").repeat(6), false),
        (format!("{ch}xz").repeat(6), true),
        (format!("cb{ch}").repeat(6), true),
        (format!("{ch}xy").repeat(10), false),
        (format!("ab{ch}").repeat(10), false),
        (format!("{ch}xz").repeat(10), true),
        (format!("cb{ch}").repeat(10), true),
    ];
    for (piece, expected_answered) in &cases {
        let (ids, answered) = table_ids_preformed(&table, piece.as_bytes());
        assert_eq!(ids, model_ids(&bpe, &alphabet, piece.as_bytes()), "{piece}");
        assert_eq!(answered, *expected_answered, "{piece}");
    }
}

#[test]
fn every_short_merge_arm_and_chunk_boundary_merges_to_the_models_ids() {
    let (_, alphabet) = alphabet_vocab();
    let bpe = model_with(
        &[
            ("a", "a"),
            ("aa", "aa"),
            ("aaaa", "aaaa"),
            ("h", "i"),
            ("g", "hi"),
            ("f", "ghi"),
            ("b", "c"),
            ("bc", "d"),
            ("bcd", "e"),
            ("e", "f"),
            ("i", "b"),
            ("a", "b"),
            ("e", "a"),
        ],
        false,
    );
    let table = table_of(&bpe);
    let byte_ids = |piece: &[u8]| -> Vec<u32> { piece.iter().map(|&b| table.byte_id(b)).collect() };
    let check = |piece: &[u8], tag: &str| {
        let expected = model_ids(&bpe, &alphabet, piece);
        assert_eq!(table_ids(&table, piece), expected, "merge {tag}");
        let syms = byte_ids(piece);
        let mut got = Vec::new();
        table.merge_symbols(&syms, &mut got);
        assert_eq!(got, expected, "merge_symbols {tag}");
    };

    for piece in [
        b"" as &[u8],
        b"x",
        b"a",
        b"xy",
        b"aa",
        b"ab",
        b"ba",
        b"xyz",
        b"aax",
        b"xaa",
        b"aaa",
        b"aab",
        b"bcd",
        b"ghi",
        b"efa",
        b"hia",
    ] {
        check(piece, &format!("tiny {:?}", std::str::from_utf8(piece)));
    }

    let patterns: &[(&str, &[u8])] = &[
        ("unmerged", b"xyz"),
        ("tie-a", b"a"),
        ("l2r", b"bcde"),
        ("r2l", b"fghi"),
        ("mixed", b"aaafghibcdexy"),
    ];
    for len in 1..=140usize {
        for &(name, pat) in patterns {
            let piece: Vec<u8> = pat.iter().copied().cycle().take(len).collect();
            check(&piece, &format!("{name} len={len}"));
        }
        if len >= 2 {
            let mut tail_only = vec![b'x'; len];
            tail_only[len - 2] = b'a';
            tail_only[len - 1] = b'a';
            check(&tail_only, &format!("tail-only len={len}"));
            let mut cross = vec![b'x'; len];
            for k in (6..len.saturating_sub(3)).step_by(8) {
                cross[k..k + 4].copy_from_slice(b"fghi");
            }
            check(&cross, &format!("cross-chunk len={len}"));
        }
    }

    let aa_id = bpe.token_to_id("aa").expect("aa");
    let bc_id = bpe.token_to_id("bc").expect("bc");
    let d_id = table.byte_id(b'd');
    let x_id = table.byte_id(b'x');
    for len in [
        1, 2, 3, 4, 7, 8, 9, 16, 17, 18, 24, 25, 26, 27, 31, 32, 33, 63, 64, 65, 127, 128, 129,
    ] {
        let mut syms = Vec::with_capacity(len);
        let mut raw = Vec::new();
        for pos in 0..len {
            match pos % 4 {
                0 => {
                    syms.push(aa_id);
                    raw.extend_from_slice(b"aa");
                }
                1 => {
                    syms.push(aa_id);
                    raw.extend_from_slice(b"aa");
                }
                2 => {
                    syms.push(bc_id);
                    raw.extend_from_slice(b"bc");
                }
                _ => {
                    syms.push(if pos + 1 == len { x_id } else { d_id });
                    raw.push(if pos + 1 == len { b'x' } else { b'd' });
                }
            }
        }
        let mut got = Vec::new();
        table.merge_symbols(&syms, &mut got);
        assert_eq!(
            got,
            model_ids(&bpe, &alphabet, &raw),
            "preformed syms len={len}"
        );
    }
}
