//! The decoder chain a request for scores reads, built from the crate's own
//! tables: every answer is the answer of the chain over the pipeline, and
//! building it never builds the `tokenizers` model.

use std::ops::Range;

use tempfile::TempDir;
use tokenizers::{
    decoders::byte_level::ByteLevel as ByteLevelDecoder,
    models::bpe::{Vocab, BPE},
    pre_tokenizers::byte_level::ByteLevel,
    AddedToken, Tokenizer,
};

use crate::{
    traits::{DecoderChain, Encoder as _, Tokenizer as _},
    CacheConfig, CachedTokenizer, HuggingFaceTokenizer,
};

/// Every answer of `chain` over `ids` and over `sequences`, in one list.
fn answers(chain: &DecoderChain<'_>, ids: Range<u32>, sequences: &[Vec<u32>]) -> Vec<String> {
    let mut answers = Vec::new();
    for id in ids {
        let raw = chain.raw_bytes(id, false);
        answers.push(format!(
            "{id} {:?} {raw:?} {} {} {}",
            chain.raw_bytes(id, true),
            chain.holds_after_prefix(id),
            chain.pending_tokens(&[0xE2, 0x82], id),
            raw.as_deref()
                .is_some_and(|raw| chain.end_cuts_token(raw, &[raw.len()])),
        ));
    }
    for ids in sequences {
        let half = ids.len() / 2;
        let (window, rest) = ids.split_at(half);
        let raw: Vec<u8> = rest
            .iter()
            .enumerate()
            .filter_map(|(at, &id)| chain.raw_bytes(id, window.is_empty() && at == 0))
            .flatten()
            .collect();
        let preserved =
            chain.preserved_range(window.iter().copied(), rest.iter().copied(), &[], &raw);
        let preserved_pending =
            chain.preserved_range(window.iter().copied(), rest.iter().copied(), &[0xE2], &raw);
        for range in preserved.iter().chain(&preserved_pending) {
            assert!(
                range.end <= raw.len(),
                "preserved_range {range:?} past scored raw length {}",
                raw.len()
            );
        }
        answers.push(format!(
            "{:?} {:?} {:?}",
            chain.window_starts(ids),
            preserved,
            preserved_pending,
        ));
    }
    answers
}

/// Whether the load kept no model and none was built since.
fn unbuilt(tokenizer: &HuggingFaceTokenizer) -> bool {
    tokenizer.core.vocabulary.is_some() && tokenizer.core.whole.get().is_none()
}

/// A byte-fallback file as a sentencepiece conversion writes it (byte
/// tokens, the word marker, letters, merges), which the load keeps without
/// its model; added tokens past the model's ids: two special and one plain.
fn byte_fallback_file() -> (TempDir, String) {
    let mut vocab = serde_json::Map::new();
    let mut add = |piece: String| {
        let id = vocab.len();
        vocab.insert(piece, serde_json::Value::from(id));
    };
    for special in ["<unk>", "<s>", "</s>"] {
        add(special.to_owned());
    }
    for byte in 0u32..256 {
        add(format!("<0x{byte:02X}>"));
    }
    add("\u{2581}".to_owned());
    for letter in 'a'..='z' {
        add(letter.to_string());
    }
    let merges = [
        ("\u{2581}", "t"),
        ("\u{2581}t", "h"),
        ("a", "b"),
        ("h", "e"),
    ];
    for (a, b) in merges {
        add(format!("{a}{b}"));
    }
    let next = vocab.len();
    let added = |id: usize, content: &str, special: bool, normalized: bool| {
        serde_json::json!({
            "id": id, "content": content, "single_word": false, "lstrip": false,
            "rstrip": false, "normalized": normalized, "special": special,
        })
    };
    let file = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [
            added(0, "<unk>", true, false), added(1, "<s>", true, false), added(2, "</s>", true, false),
            added(next, "<|im_start|>", true, false), added(next + 1, "<|im_end|>", true, false),
            added(next + 2, "hello", false, false),
        ],
        "normalizer": {"type": "Sequence", "normalizers": [
            {"type": "Prepend", "prepend": "\u{2581}"},
            {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
        ]},
        "pre_tokenizer": null, "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0},
        ]},
        "model": {
            "type": "BPE", "dropout": null, "unk_token": "<unk>",
            "continuing_subword_prefix": null, "end_of_word_suffix": null,
            "fuse_unk": true, "byte_fallback": true, "vocab": vocab,
            "merges": merges.iter().map(|(a, b)| format!("{a} {b}")).collect::<Vec<_>>(),
        },
    });
    // Written as the library writes a file: its model's keys in their order.
    let file: Tokenizer = file.to_string().parse().expect("a byte-fallback file");
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("tokenizer.json");
    file.save(&path, false).expect("the file");
    let path = path.to_str().expect("a path of text").to_owned();
    (dir, path)
}

/// A byte-level BPE file with a special token, a plain added token and an
/// added token on a model token's text.
fn byte_level_file() -> (TempDir, String) {
    let mut alphabet: Vec<char> = ByteLevel::alphabet().into_iter().collect();
    alphabet.sort_unstable();
    let mut vocab = Vocab::default();
    for c in alphabet {
        let id = u32::try_from(vocab.len()).expect("an id");
        vocab.insert(c.to_string(), id);
    }
    let mut merges = Vec::new();
    for (a, b) in [("Ġ", "t"), ("Ġt", "h"), ("Ġth", "e"), ("a", "b")] {
        let id = u32::try_from(vocab.len()).expect("an id");
        vocab.entry(format!("{a}{b}")).or_insert(id);
        merges.push((a.to_owned(), b.to_owned()));
    }
    let model = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .build()
        .expect("the model");
    let mut tokenizer = Tokenizer::new(model);
    tokenizer.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
    tokenizer.with_decoder(Some(ByteLevelDecoder::default()));
    tokenizer
        .add_special_tokens([AddedToken::from("<|end|>", true)])
        .expect("the special token");
    tokenizer
        .add_tokens([
            AddedToken::from("hello", false),
            AddedToken::from("ab", false),
        ])
        .expect("the added tokens");
    let dir = tempfile::tempdir().expect("a folder");
    let path = dir.path().join("tokenizer.json");
    tokenizer.save(&path, false).expect("the file");
    let path = path.to_str().expect("a path of text").to_owned();
    (dir, path)
}

/// A byte-fallback file whose model the load keeps unbuilt (built at load
/// under the opt-in v1 pipeline), and a byte-level
/// one: the chain the crate builds answers as the chain over the pipeline on
/// every id (added and special tokens and ids past the vocabulary among
/// them) and on the ids of texts, and building it, reached through the cache
/// the gateway registers, builds nothing.
#[test]
fn the_crates_decoder_chain_answers_as_the_pipelines_and_builds_nothing() {
    let (_byte_fallback, byte_fallback_path) = byte_fallback_file();
    let (_byte_level, byte_level_path) = byte_level_file();
    // The opt-in v1 pipeline builds every model at load.
    let kept_unbuilt = !cfg!(feature = "tokenizers-v1");
    for (path, late) in [(byte_fallback_path, kept_unbuilt), (byte_level_path, false)] {
        let hf =
            std::sync::Arc::new(HuggingFaceTokenizer::from_file(&path).expect("the tokenizer"));
        assert_eq!(unbuilt(&hf), late, "{path}");
        let cached: std::sync::Arc<dyn crate::traits::Tokenizer> =
            std::sync::Arc::new(CachedTokenizer::new(hf.clone(), CacheConfig::default()));
        let mut inner = cached.as_ref();
        while let Some(cache) = inner.as_any().downcast_ref::<CachedTokenizer>() {
            inner = cache.inner().as_ref();
        }
        let ours = inner
            .as_any()
            .downcast_ref::<HuggingFaceTokenizer>()
            .expect("the Hugging Face tokenizer");
        let sequences: Vec<Vec<u32>> = [
            "hello the ab<|end|>",
            "a<|im_start|>b</think>\nab",
            " the  ab \u{1F600} caf\u{e9}",
            "<|im_end|>",
        ]
        .iter()
        .map(|text| {
            ours.encode(text, false)
                .expect("an encode")
                .into_token_ids()
        })
        .filter(|ids| !ids.is_empty())
        .collect();
        let largest = ours.max_token_id().expect("a vocabulary");
        let chain = ours.decoder_chain().expect("a chain").expect("a decoder");
        let crates = answers(&chain, 0..largest + 4, &sequences);
        assert_eq!(unbuilt(ours), late, "the chain built the model: {path}");
        let pipeline = DecoderChain::new(ours.tokenizers_pipeline()).expect("the pipeline's chain");
        assert_eq!(
            crates,
            answers(&pipeline, 0..largest + 4, &sequences),
            "{path}"
        );
    }
}

/// No decoder: no chain. A decoder the scores cannot follow: an error, as
/// [`DecoderChain::new`] declines it.
#[test]
fn a_chain_is_none_without_a_decoder_and_an_error_for_one_it_cannot_follow() {
    let (dir, path) = byte_fallback_file();
    let text = std::fs::read_to_string(&path).expect("the file");
    for (decoder, outcome) in [
        (serde_json::Value::Null, "none"),
        (
            serde_json::json!({"type": "BPEDecoder", "suffix": "</w>"}),
            "error",
        ),
    ] {
        let mut file: serde_json::Value = serde_json::from_str(&text).expect("json");
        file["decoder"] = decoder;
        let path = dir.path().join("decoder.json");
        std::fs::write(&path, file.to_string()).expect("the file");
        let ours = HuggingFaceTokenizer::from_file(path.to_str().expect("a path of text"))
            .expect("the tokenizer");
        let late = unbuilt(&ours);
        let chain = ours.decoder_chain();
        let read = match &chain {
            Ok(None) => "none",
            Ok(Some(_)) => "chain",
            Err(_) => "error",
        };
        assert_eq!(read, outcome);
        // Only the piece table's decoder chain keeps the model unbuilt at
        // load; under any other decoder the load builds it (`from_file`).
        assert!(!late, "the load kept the model unbuilt under {outcome}");
        assert!(
            DecoderChain::new(ours.tokenizers_pipeline()).is_none(),
            "the pipeline's chain declines it too"
        );
    }
}
