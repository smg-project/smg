//! Pins the allocation counts of the hottest tokenizer paths, so a change that adds a copy fails a
//! test.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

mod common;

use std::{collections::BTreeSet, sync::Arc};

use common::counting_alloc::{bytes, calls, Counting};
use llm_tokenizer::{
    cache::L1Cache,
    chat_template::ChatTemplateParams,
    encoders::{
        kimi_k25_tools::encode_tools_to_typescript,
        kimi_k3_xtml::{apply_kimi_k3_xtml, apply_kimi_k3_xtml_with_effort_default, KimiXtml},
    },
    traits::{Encoder, Encoding, PromptEncoding, Tokenizer},
    CacheConfig, CachedTokenizer, HuggingFaceTokenizer, Sequence, StopRules, StopSequenceConfig,
    StopSequenceDecoder, TiktokenTokenizer,
};
use tokenizers::{
    decoders::{
        byte_fallback::ByteFallback, fuse::Fuse, sequence::Sequence as DecoderSequence,
        strip::Strip,
    },
    models::bpe::{Merges, Vocab, BPE},
    normalizers::Replace,
    AddedToken, DecoderWrapper, Tokenizer as HfTokenizer,
};

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = calls();
    let out = work();
    (out, calls() - before)
}

fn byte_level() -> Arc<dyn Tokenizer> {
    Arc::new(HuggingFaceTokenizer::from_tokenizer(
        common::byte_level_bpe(&common::FEW_MERGES, &[]),
    ))
}

const SHORT_PIECES: std::ops::Range<u32> = 3..7;
const LONG_PIECES: std::ops::Range<u32> = 7..12;

fn byte_fallback() -> Arc<dyn Tokenizer> {
    byte_fallback_with(&[])
}

fn byte_fallback_with(extra: &[&str]) -> Arc<dyn Tokenizer> {
    let pieces = [
        "<unk>",
        "<s>",
        "</s>",
        "\u{2581}the",
        "\u{2581}fox",
        "\u{2581}dog",
        ".",
        "\u{2581}quick",
        "\u{2581}brown",
        "\u{2581}jumps",
        "\u{2581}over",
        "\u{2581}lazy",
        "<0xC3>",
        "<0xA9>",
        "<0xE4>",
        "<0xB8>",
        "<0xAD>",
    ];
    let mut vocab = Vocab::default();
    for (id, piece) in pieces.iter().chain(extra.iter()).enumerate() {
        vocab.insert((*piece).to_string(), id as u32);
    }
    let model = BPE::builder()
        .vocab_and_merges(vocab, Merges::new())
        .byte_fallback(true)
        .unk_token("<unk>".into())
        .build()
        .expect("a byte-fallback BPE");
    let mut tokenizer = HfTokenizer::new(model);
    let chain: Vec<DecoderWrapper> = vec![
        Replace::new("\u{2581}", " ")
            .expect("the marker replace")
            .into(),
        ByteFallback::new().into(),
        Fuse::new().into(),
        Strip::new(' ', 1, 0).into(),
    ];
    tokenizer.with_decoder(Some(DecoderSequence::new(chain)));
    tokenizer
        .add_special_tokens([
            AddedToken::from("<s>", true),
            AddedToken::from("</s>", true),
        ])
        .expect("the special tokens");
    Arc::new(HuggingFaceTokenizer::from_tokenizer(tokenizer))
}

const LONG_PROMPT_LINES: usize = 683;

#[test]
fn an_exact_cache_hit_of_an_8k_id_prompt_copies_the_ids_once() {
    let cached = CachedTokenizer::new(
        byte_level(),
        CacheConfig {
            enable_l0: true,
            enable_l1: false,
            ..CacheConfig::default()
        },
    );
    let prompt = "hello the world ".repeat(LONG_PROMPT_LINES);
    let first = cached.encode(&prompt, false).expect("the miss encodes");
    let ids = first.token_ids().len();
    assert!(
        (8_100..8_300).contains(&ids),
        "the prompt is meant to be about 8,200 ids, not {ids}"
    );
    let (warm, _) = allocations_during(|| cached.encode(&prompt, false).expect("a hit"));
    assert_eq!(
        warm.token_ids(),
        first.token_ids(),
        "the hit is the miss's ids"
    );
    let (again, hit) = allocations_during(|| cached.encode(&prompt, false).expect("a hit"));
    assert_eq!(
        again.token_ids(),
        first.token_ids(),
        "the hit is the miss's ids"
    );
    assert_eq!(
        hit,
        1,
        "an exact-cache hit of {ids} ids allocated {hit} times: today the hit copies the cached \
         ids once, into the encoding it hands out ({} bytes), and nothing else; handing out the \
         shared encoding instead takes this to 0, and a second copy takes it to 2",
        ids * 4
    );
}

fn allocations_per_step(tokenizer: Arc<dyn Tokenizer>, ids: &[u32]) -> (Vec<usize>, String) {
    let mut sequence = Sequence::new(tokenizer);
    let mut out = String::with_capacity(64);
    let mut text = String::new();
    let mut steps = Vec::with_capacity(ids.len());
    for &id in ids {
        out.clear();
        let (appended, calls) =
            allocations_during(|| sequence.append_token_into(id, &mut out).expect("a step"));
        assert!(appended, "every token of the stream has text of its own");
        steps.push(calls);
        text.push_str(&out);
    }
    (steps, text)
}

fn distinct(steps: &[usize]) -> BTreeSet<usize> {
    steps.iter().copied().collect()
}

/// The opt-in v1 pipeline, when compiled in, puts a BPE tokenizer in front of the direct path, so
/// this pin of the direct path's merge is built without that feature.
#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn a_first_sight_of_a_forty_byte_piece_merges_without_the_heap() {
    let tokenizer = byte_level();
    for letter in ["a", "b", "c", "d", "e", "f"] {
        let settled = letter.repeat(40);
        tokenizer.encode(&settled, false).expect("an encode");
    }
    let piece = "hello".repeat(8);
    let (encoding, calls) = allocations_during(|| tokenizer.encode(&piece, false));
    let encoding = encoding.expect("an encode");
    assert_eq!(encoding.token_ids().len(), 24, "h e llo, eight times");
    assert_eq!(
        calls, 4,
        "a first sight of a 40-byte piece allocated {calls} times: the ids and the cache entry \
         are four (the units live inline), the merge itself none"
    );
}

#[test]
fn a_decode_step_on_a_byte_level_vocabulary_allocates_nothing() {
    let tokenizer = byte_level();
    let prompt = "hello the world ".repeat(400);
    let encoding = tokenizer.encode(&prompt, false).expect("an encode");
    let ids = &encoding.token_ids()[..1_000];
    let (steps, text) = allocations_per_step(Arc::clone(&tokenizer), ids);
    assert_eq!(
        text,
        tokenizer.decode(ids, false).expect("a decode"),
        "the stream is the decode"
    );
    assert!(
        steps.iter().all(|&calls| calls == 0),
        "a 1,000-token stream on a byte-level vocabulary allocated {:?} times per token ({} on \
         the first): every step borrows the whole token's text from the table and appends it \
         into the stream's buffer",
        distinct(&steps),
        steps[0]
    );
}

#[test]
fn a_decode_step_on_a_byte_fallback_vocabulary_allocates_nothing_on_a_plain_piece() {
    let tokenizer = byte_fallback();
    for (pieces, name) in [
        (SHORT_PIECES, "up to four bytes"),
        (LONG_PIECES, "longer than four bytes"),
    ] {
        let count = pieces.len() as u32;
        let ids: Vec<u32> = (0..1_000).map(|k| pieces.start + k % count).collect();
        let (steps, text) = allocations_per_step(Arc::clone(&tokenizer), &ids);
        assert_eq!(
            text,
            tokenizer.decode(&ids, false).expect("a decode"),
            "the stream is the decode"
        );
        let (first, steady) = steps.split_first().expect("a thousand steps");
        assert!(
            steady.iter().all(|&calls| calls == 0),
            "a 1,000-token stream of pieces {name} on a byte-fallback vocabulary allocated {:?} \
             times per steady step (and {first} on the first): today a plain piece after a \
             settled window goes from the table into the stream's buffer and becomes the window \
             on its own without a render, as the byte-level decoder streams a whole token; a \
             step that copies the piece out of the table or renders the one-id window into a \
             new prefix string takes this to 2 (and to 3 for a piece longer than four bytes), \
             and a step that goes back to the two window decodes per token to 4 or more",
            distinct(steady)
        );
    }
}

#[test]
fn a_decode_step_on_a_byte_fallback_vocabulary_allocates_nothing_across_a_byte_run() {
    let tokenizer = byte_fallback();
    let line = [3, 14, 15, 16, 4, 12, 13, 6];
    let ids: Vec<u32> = line.iter().copied().cycle().take(700).collect();
    let mut sequence = Sequence::new(Arc::clone(&tokenizer));
    let mut out = String::with_capacity(64);
    let mut text = String::new();
    let mut steps = Vec::with_capacity(ids.len());
    for &id in &ids {
        out.clear();
        let (_, calls) =
            allocations_during(|| sequence.append_token_into(id, &mut out).expect("a step"));
        steps.push(calls);
        text.push_str(&out);
    }
    assert_eq!(
        text,
        tokenizer.decode(&ids, false).expect("a decode"),
        "the stream is the decode"
    );
    let (warm, steady) = steps.split_at(2 * line.len());
    assert!(
        steady.iter().all(|&calls| calls == 0),
        "a 700-token stream through byte runs on a byte-fallback vocabulary allocated {:?} \
         times per steady step (and {warm:?} in its first two lines): today a window step \
         renders into buffers its thread keeps and appends its text to the stream's buffer, \
         the new prefix copied into the one the stream keeps; a step that renders into a new \
         string, collects a byte run into a new buffer or returns its text as a string of its \
         own takes the held step to 2 and the closing one to 5",
        distinct(steady)
    );
}

#[test]
fn a_seeded_byte_fallback_stream_keeps_bounded_state_for_100k_ids() {
    let tokenizer = byte_fallback();
    let plain_seed = vec![3u32; 100_000];
    let (mut seq, ctor_calls) = allocations_during(|| {
        Sequence::with_tokens_and_options(Arc::clone(&tokenizer), plain_seed, true)
    });
    assert_eq!(
        ctor_calls, 1,
        "a 100,000-id plain-tail seed on a byte-fallback vocabulary should allocate only the \
         48-byte stream (1 call), never copying the seed ids"
    );
    let mut out = String::with_capacity(256);
    for i in 0..33u32 {
        let (_, step_calls) = allocations_during(|| {
            seq.append_token_into(3 + (i % 4), &mut out)
                .expect("a fast step")
        });
        assert_eq!(
            step_calls, 0,
            "fast step {i} after a 100,000-id plain-tail seed must allocate nothing"
        );
    }

    let mut byte_seed = vec![3u32; 99_983];
    byte_seed.extend([14u32, 15, 16].into_iter().cycle().take(17));
    let (mut byte_seq, byte_ctor_calls) = allocations_during(|| {
        Sequence::with_tokens_and_options(Arc::clone(&tokenizer), byte_seed, true)
    });
    assert_eq!(
        byte_ctor_calls, 0,
        "a 100,000-id byte-tail seed must fall straight to the window road with 0 allocations"
    );
    out.clear();
    let _ = byte_seq
        .append_token_into(16, &mut out)
        .expect("window step completing cut UTF-8 run across seed boundary");
    assert_eq!(out, "中中中中中中");
}

#[test]
fn a_byte_fallback_stream_finish_moves_held_text_without_extra_copy() {
    let direct = byte_fallback();
    // Same vocabulary with one non-special empty piece so it stays on Sequence's
    // own window road (`finish_unseeded_decode` returning `step.into_text()` directly).
    let window = byte_fallback_with(&[""]);

    for tok in [&direct, &window] {
        let mut warm = Sequence::new_with_options(Arc::clone(tok), true);
        let _ = warm.append_token(13).expect("warm invalid byte");
        assert_eq!(warm.finish().expect("warm finish"), "\u{FFFD}");
    }

    let mut sd = Sequence::new_with_options(Arc::clone(&direct), true);
    assert_eq!(sd.append_token(13).expect("direct invalid byte"), "");
    assert!(
        sd.token_ids().is_empty(),
        "`direct` must take the direct stream"
    );
    let (d_flushed, d_calls) = allocations_during(|| sd.finish().expect("direct finish"));
    let mut sw = Sequence::new_with_options(Arc::clone(&window), true);
    assert_eq!(sw.append_token(13).expect("window invalid byte"), "");
    // Only the window road keeps the held id in `token_ids()`; were `window` on
    // the direct stream too, this pin would compare the stream with itself.
    assert!(
        !sw.token_ids().is_empty(),
        "`window` must stay on Sequence's window road"
    );
    let (w_flushed, w_calls) = allocations_during(|| sw.finish().expect("window finish"));
    assert_eq!(d_flushed, "\u{FFFD}");
    assert_eq!(w_flushed, "\u{FFFD}");
    assert_eq!(
        d_calls, w_calls,
        "direct finish() on held U+FFFD allocated {d_calls} times vs window's {w_calls}: moving \
         step.into_text() must add 0 allocations above the window path"
    );

    // Incomplete UTF-8 lead `<0xE4>` (id 14) drops at finish with the same
    // allocation count as the window road.
    let mut d_cut = Sequence::new_with_options(Arc::clone(&direct), true);
    assert_eq!(d_cut.append_token(14).expect("direct incomplete byte"), "");
    assert!(
        d_cut.token_ids().is_empty(),
        "`direct` must take the direct stream"
    );
    let (d_dropped, d_cut_calls) = allocations_during(|| d_cut.finish().expect("direct cut"));
    let mut w_cut = Sequence::new_with_options(Arc::clone(&window), true);
    assert_eq!(w_cut.append_token(14).expect("window incomplete byte"), "");
    assert!(
        !w_cut.token_ids().is_empty(),
        "`window` must stay on Sequence's window road"
    );
    let (w_dropped, w_cut_calls) = allocations_during(|| w_cut.finish().expect("window cut"));
    assert_eq!(d_dropped, "");
    assert_eq!(w_dropped, "");
    assert_eq!(
        d_cut_calls, w_cut_calls,
        "direct finish() after incomplete <0xE4> allocated {d_cut_calls} times vs window's \
         {w_cut_calls}"
    );
}

fn segmented_tiktoken_dir() -> tempfile::TempDir {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let dir = tempfile::tempdir().expect("a temporary directory");
    let model: String = (0u32..256)
        .map(|b| format!("{} {b}\n", STANDARD.encode([b as u8])))
        .collect();
    std::fs::write(dir.path().join("tiktoken.model"), model).expect("the model");
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder": {
            "300": {"content": "<|open|>", "special": false},
            "301": {"content": "<|close|>", "special": false},
            "302": {"content": "<|sep|>", "special": false},
            "303": {"content": "<|end_of_msg|>", "special": true}
        }}"#,
    )
    .expect("the tokenizer config");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures": ["KimiK3ForConditionalGeneration"], "model_type": "kimi_k3"}"#,
    )
    .expect("the model config");
    dir
}

fn forty_messages() -> Vec<serde_json::Value> {
    (0..40)
        .map(|k| {
            let (role, text) = if k % 2 == 0 {
                (
                    "user",
                    "Please summarize the paragraph about the history of computing.",
                )
            } else {
                (
                    "assistant",
                    "Computing began with mechanical calculators and grew into networks.",
                )
            };
            serde_json::json!({"role": role, "content": format!("{text} ({k})")})
        })
        .collect()
}

const PIN_SEGMENTED_ENCODE_CALLS: usize = 829;

#[test]
fn a_segmented_render_of_forty_turns_encodes_its_ids_into_one_buffer() {
    let dir = segmented_tiktoken_dir();
    let tokenizer = TiktokenTokenizer::from_dir(dir.path()).expect("the tokenizer loads");
    let messages = forty_messages();
    let params = || ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };
    let render = || {
        tokenizer
            .apply_chat_template_with_encoding(&messages, params(), None)
            .expect("the render")
    };
    let warm = render();
    let PromptEncoding::Deferred(job) = warm.encoding else {
        panic!("the segmented renderer defers its encode");
    };
    let expected_ids = job.run().expect("the encode").token_ids().to_vec();
    let rendered = render();
    let PromptEncoding::Deferred(job) = rendered.encoding else {
        panic!("the segmented renderer defers its encode");
    };
    let (ids, calls) = allocations_during(|| job.run().expect("the encode"));
    assert_eq!(ids.token_ids(), expected_ids, "the ids are the render's");
    assert_eq!(
        calls,
        PIN_SEGMENTED_ENCODE_CALLS,
        "encoding the segments of a forty-turn render ({} ids; about twenty segments per turn, \
         every piece of a tag's attributes one of them) allocated {calls} times: the direct \
         encoder's encodes make almost all of it (an ids list per piece; the units live inline), the \
         ids buffer sized up front at one id per three bytes makes one and its regrowths on \
         this one-id-per-byte vocabulary the rest of its share, and nothing is made per \
         segment by the segmented encode itself; a list per segment (the checkpoint's cut of \
         a segment shorter than its bounds, or a vector around the text) moves this up by the \
         segment count (about 760), a tighter or looser sizing rule by the regrowths it saves \
         or adds, and a change of the encoder by what its encodes make",
        ids.token_ids().len()
    );
}

const TURN_END: &str = "<|im_end|>";

fn turn(k: usize) -> String {
    format!("turn {k:04} the hello{TURN_END}the end")
}

#[test]
fn a_prefix_cache_entry_costs_its_shared_ids_and_an_eviction_round_nothing() {
    let inner: Arc<dyn Tokenizer> = Arc::new(HuggingFaceTokenizer::from_tokenizer(
        common::byte_level_bpe(&common::FEW_MERGES, &[TURN_END]),
    ));
    let prefix_cached = |budget: usize| {
        CachedTokenizer::new(
            Arc::clone(&inner),
            CacheConfig {
                enable_l0: false,
                enable_l1: true,
                l1_max_memory: budget,
                ..CacheConfig::default()
            },
        )
    };
    let texts: Vec<String> = (0..4).map(turn).collect();
    let roomy = prefix_cached(1 << 20);
    for text in &texts {
        roomy.encode(text, false).expect("the miss encodes");
    }
    let stats = roomy.l1_cache_stats().expect("the prefix cache is on");
    assert_eq!(stats.entries, 4, "a one-turn text seeds one prefix entry");
    let size = stats.memory_bytes / 4;
    assert_eq!(
        size * 4,
        stats.memory_bytes,
        "the four entries are of one size"
    );
    let roomless = prefix_cached(size - 1);
    roomless.encode(&texts[0], false).expect("a miss");
    let (_, no_insert) = allocations_during(|| roomless.encode(&texts[1], false).expect("a miss"));
    assert_eq!(roomless.l1_cache_stats().map(|s| s.entries), Some(0));
    let cached = prefix_cached(3 * size);
    for text in &texts {
        cached.encode(text, false).expect("a miss");
    }
    cached.clear_cache();
    cached.encode(&texts[0], false).expect("a miss");
    let (_, steady) = allocations_during(|| cached.encode(&texts[1], false).expect("a miss"));
    cached.encode(&texts[2], false).expect("a miss");
    assert_eq!(cached.l1_cache_stats().map(|s| s.entries), Some(3));
    let (_, evicting) = allocations_during(|| cached.encode(&texts[3], false).expect("a miss"));
    assert_eq!(
        cached.l1_cache_stats().map(|s| (s.entries, s.memory_bytes)),
        Some((3, 3 * size)),
        "the fourth entry took the room of one"
    );
    assert!(
        steady >= no_insert,
        "the miss that inserted allocated {steady} times, the one that could not {no_insert}"
    );
    assert_eq!(
        steady - no_insert,
        1,
        "inserting a prefix entry allocated {} times beyond the miss path that leads to it \
         ({no_insert}): today the entry's shared ids, and nothing else; a box around the entry's \
         timestamp moves this to 2, a copy of the ids to 2 as well (the miss that had to make room \
         allocated {evicting} times)",
        steady - no_insert
    );
    assert_eq!(
        evicting, steady,
        "the miss that had to make room allocated {evicting} times where one with room allocated \
         {steady}: an eviction round draws its samples from the key index, reads them and removes \
         one without allocating; a sample list per round moves this up by one, an iterator over \
         a map per sample by one for every shard of that map it crosses"
    );
}

struct OneBlockBytes;

impl Encoder for OneBlockBytes {
    fn encode(&self, input: &str, _add_special_tokens: bool) -> anyhow::Result<Encoding> {
        Ok(Encoding::Plain(input.bytes().map(u32::from).collect()))
    }

    fn encode_batch(
        &self,
        inputs: &[&str],
        add_special_tokens: bool,
    ) -> anyhow::Result<Vec<Encoding>> {
        inputs
            .iter()
            .map(|input| self.encode(input, add_special_tokens))
            .collect()
    }
}

#[test]
fn a_long_miss_with_one_boundary_allocates_what_a_short_one_does() {
    let miss = |bytes: usize| {
        let text = "a".repeat(bytes) + "|next";
        let cache = L1Cache::new(1 << 30);
        let (encoding, allocated) = allocations_during(|| {
            cache
                .populate_and_encode(&text, &OneBlockBytes, &["|"], false)
                .expect("the miss encodes")
        });
        assert_eq!(encoding.token_ids().len(), text.len());
        assert_eq!(cache.len(), 1, "one boundary seeds one prefix entry");
        allocated
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .expect("a pool of two threads");
    let (short, long) = pool.install(|| {
        miss(1 << 10);
        (miss(1 << 10), miss(1 << 20))
    });
    assert_eq!(
        long, short,
        "a miss with one boundary allocated {long} times with a megabyte in front of the boundary \
         and {short} times with a kilobyte: one segment has nothing to share with a pool, so its \
         ids go straight into the ids the miss returns, as they do below the pool's size; a \
         vector of its own for the segment and a join of one move the long miss up by two or more"
    );
}

fn stop_config() -> StopSequenceConfig {
    StopSequenceConfig::default()
        .with_stop_sequence("\n\nHuman:")
        .with_stop_sequence("</s>")
        .with_stop_sequence("###")
        .with_stop_sequence("Observation:")
        .with_stop_token(2)
        .with_stop_token(50_256)
}

#[test]
fn a_choices_stop_decoder_copies_the_requests_rules_instead_of_building_them() {
    let tokenizer = byte_level();
    let (rules, build) = allocations_during(|| StopRules::new(stop_config()));
    let (_, copying) = allocations_during(|| rules.clone());
    assert_eq!(
        copying, 0,
        "a copy of the rules of four stop strings allocated {copying} times: the patterns and the \
         automaton share their tables, the ids live inline"
    );
    assert!(
        build > copying,
        "the build allocated {build} times and the copy {copying}: the automaton's build and the \
         ids' sort are paid once"
    );
    let many = (0..12u32).fold(stop_config(), |config, i| config.with_stop_token(1_000 + i));
    let (rules_many, _) = allocations_during(|| StopRules::new(many));
    let (_, copying_many) = allocations_during(|| rules_many.clone());
    assert_eq!(
        copying_many, 0,
        "a copy of the rules of fourteen stop token ids allocated {copying_many} times: a set past \
         the inline room is shared behind a reference count"
    );
    let (none, no_copy) = allocations_during(|| StopRules::new(StopSequenceConfig::default()));
    let (_, copying_none) = allocations_during(|| none.clone());
    assert_eq!(
        (no_copy, copying_none),
        (0, 0),
        "the rules of no stops allocate nothing to build ({no_copy}) and nothing to copy \
         ({copying_none})"
    );
    let (_, state_only) =
        allocations_during(|| StopSequenceDecoder::with_rules(Arc::clone(&tokenizer), none, false));
    let (_, from_copy) = allocations_during(|| {
        StopSequenceDecoder::with_rules(Arc::clone(&tokenizer), rules.clone(), false)
    });
    let (_, from_config) = allocations_during(|| {
        StopSequenceDecoder::new(Arc::clone(&tokenizer), stop_config(), false)
    });
    assert_eq!(
        from_copy,
        state_only + copying,
        "a decoder over a copy of the rules allocated {from_copy} times: the copy ({copying}) and \
         its own decode state ({state_only})"
    );
    assert!(
        from_config > from_copy,
        "a decoder built from the request's parameters allocated {from_config} times, one over a \
         copy of its rules {from_copy}"
    );
    let (_, first_choice) = allocations_during(|| {
        let rules = StopRules::new(stop_config());
        StopSequenceDecoder::with_rules(Arc::clone(&tokenizer), rules.clone(), false)
    });
    assert_eq!(
        first_choice,
        build + state_only,
        "a stream's first choice, its decoder over the rules built for the request, allocated \
         {first_choice} times: the build ({build}) and its state ({state_only}), what a decoder \
         from the parameters pays ({from_config}); the copy adds nothing"
    );
}

const PARTS_TEMPLATE: &str = r"{%- for message in messages -%}
{{- '<|' + message['role'] + '|>' -}}
{%- if message['content'] is string -%}
{{- message['content'] | trim -}}
{%- elif message['content'] is sequence -%}
{%- for item in message['content'] -%}
{{- item['text'] | trim + ' ' -}}
{%- endfor -%}
{%- endif -%}
{{- '<|end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|assistant|>' -}}{%- endif -%}";

const STRING_TEMPLATE: &str = r"{%- for message in messages -%}
{{- '<|' + message['role'] + '|>' -}}
{%- if message['content'] is string -%}
{{- message['content'] | trim -}}
{%- endif -%}
{{- '<|end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|assistant|>' -}}{%- endif -%}";

fn parts_template_tokenizer() -> (tempfile::TempDir, HuggingFaceTokenizer) {
    tokenizer_of_template(PARTS_TEMPLATE)
}

fn tokenizer_of_template(chat_template: &str) -> (tempfile::TempDir, HuggingFaceTokenizer) {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let json = dir.path().join("tokenizer.json");
    common::byte_level_bpe(&common::FEW_MERGES, &[])
        .save(&json, false)
        .expect("the vocabulary file");
    let template = dir.path().join("chat_template.jinja");
    std::fs::write(&template, chat_template).expect("the template file");
    let tokenizer = HuggingFaceTokenizer::from_file_with_chat_template(
        json.to_str().expect("a utf-8 path"),
        Some(template.to_str().expect("a utf-8 path")),
    )
    .expect("the tokenizer loads");
    (dir, tokenizer)
}

fn tool_conversation(city: &str) -> Vec<serde_json::Value> {
    let call = |id: &str, city: &str| {
        serde_json::json!({"role": "assistant", "content": null, "tool_calls": [{"id": id, "type": "function",
            "function": {"name": "weather", "arguments": format!("{{\"city\": \"{city}\"}}")}}]})
    };
    let result = |id: &str, text: &str| serde_json::json!({"role": "tool", "tool_call_id": id, "content": text});
    vec![
        serde_json::json!({"role": "system", "content": "You answer with the tools you have."}),
        serde_json::json!({"role": "user", "content": format!("What is the weather in {city}?")}),
        call("call-1", city),
        result("call-1", "{\"sky\": \"clear\", \"celsius\": 18}"),
        serde_json::json!({"role": "user", "content": "And in Bern?"}),
        call("call-2", "Bern"),
        result("call-2", "{\"sky\": \"rain\", \"celsius\": 7}"),
    ]
}

fn renders_of(tokenizer: &dyn Tokenizer) -> (usize, usize) {
    let params = || ChatTemplateParams {
        add_generation_prompt: true,
        ..ChatTemplateParams::default()
    };
    tokenizer
        .apply_chat_template_with_encoding(&tool_conversation("Rome"), params(), None)
        .expect("the warm-up render");
    let borrowed_messages = tool_conversation("Oslo");
    let (borrowed, borrowed_calls) = allocations_during(|| {
        tokenizer
            .apply_chat_template_with_encoding(&borrowed_messages, params(), None)
            .expect("the borrowed render")
    });
    let owned_messages = tool_conversation("Lima");
    let (owned, owned_calls) = allocations_during(|| {
        tokenizer
            .apply_chat_template_with_encoding_owned(owned_messages, params(), None)
            .expect("the owned render")
    });
    assert_eq!(
        owned.text.replace("Lima", "Oslo"),
        borrowed.text,
        "the same prompt either way"
    );
    assert!(
        borrowed.text.contains("<|tool|>{\"sky\": \"clear\""),
        "the tool results stay strings: {}",
        borrowed.text
    );
    (borrowed_calls, owned_calls)
}

/// The render of an OpenAI-format template wraps every string content as a
/// one-item part list first. On a borrowed slice that is a copy of every
/// message; on a vector the caller hands over it happens in place, the
/// prompt the same. Today: 172 calls against 97 for the seven messages of
/// a two-turn tool conversation, after a warm-up render; a copy added to
/// either path moves its count.
#[test]
fn an_owned_render_of_an_openai_format_template_wraps_in_place_and_copies_no_message() {
    let (_dir, tokenizer) = parts_template_tokenizer();
    assert_eq!(
        tokenizer.chat_template_content_format(),
        llm_tokenizer::chat_template::ChatTemplateContentFormat::OpenAI,
        "the template is detected as the parts format"
    );
    let (borrowed_calls, owned_calls) = renders_of(&tokenizer);
    assert_eq!(
        (borrowed_calls, owned_calls),
        (172, 97),
        "allocation calls of the borrowed and the owned render of seven messages"
    );
}

/// The render of a template that reads string content rewrites no message.
/// A borrowed slice is converted whole into maps of the template engine,
/// every field of every message; a vector the caller hands over goes to the
/// template as it stands, each message an object that owns its JSON and
/// converts a field when the template reads it. Today: 63 calls against 50 for
/// the seven messages of a two-turn tool conversation, after a warm-up
/// render.
#[test]
fn an_owned_render_of_a_string_format_template_converts_only_the_fields_read() {
    let (_dir, tokenizer) = tokenizer_of_template(STRING_TEMPLATE);
    assert_eq!(
        tokenizer.chat_template_content_format(),
        llm_tokenizer::chat_template::ChatTemplateContentFormat::String,
        "the template is detected as the string format"
    );
    let (borrowed_calls, owned_calls) = renders_of(&tokenizer);
    assert_eq!(
        (borrowed_calls, owned_calls),
        (63, 50),
        "allocation calls of the borrowed and the owned render of seven messages"
    );
}

/// The gateway renders through the cached wrapper, whose owned entry must
/// reach the renderer's for the in-place wrap to hold on the serving path.
/// Today: 172 calls against 97 through the wrapper, as through the renderer.
#[test]
fn the_cached_wrappers_owned_render_wraps_in_place_as_the_renderers_does() {
    let (_dir, tokenizer) = parts_template_tokenizer();
    let inner: Arc<dyn Tokenizer> = Arc::new(tokenizer);
    let cached = CachedTokenizer::new(
        inner,
        CacheConfig {
            enable_l0: true,
            enable_l1: false,
            ..CacheConfig::default()
        },
    );
    let (borrowed_calls, owned_calls) = renders_of(&cached);
    assert_eq!(
        (borrowed_calls, owned_calls),
        (172, 97),
        "allocation calls of the borrowed and the owned render through the cached wrapper"
    );
}

/// The opt-in v1 pipeline loads a BPE tokenizer in front of the direct path, so this pin of the
/// direct path's load is built without that feature.
#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn a_merge_more_costs_a_load_no_block_for_its_tokens_bytes() {
    let pairs: Vec<(String, String)> = ('a'..='j')
        .flat_map(|x| ('a'..='t').map(move |y| (x.to_string(), y.to_string())))
        .collect();
    let more: Vec<(&str, &str)> = common::FEW_MERGES
        .iter()
        .copied()
        .chain(pairs.iter().map(|(a, b)| (a.as_str(), b.as_str())))
        .collect();
    let load = |merges: &[(&str, &str)]| {
        let tokenizer = common::byte_level_bpe(merges, &[]);
        allocations_during(|| HuggingFaceTokenizer::from_tokenizer(tokenizer)).1
    };
    assert_eq!(
        (load(&more) - load(&common::FEW_MERGES)) / pairs.len(),
        9,
        "allocator calls a merge adds to a load"
    );
}

/// Loading a byte-fallback BPE file inside a single-thread Rayon pool runs the
/// vocabulary seed on the counted thread: adding 210 marker-prefixed entries
/// allocates no per-entry `str::replace` `String`, pinning exact load calls.
#[cfg(not(feature = "tokenizers-v1"))]
#[test]
fn a_token_more_costs_the_load_of_a_byte_fallback_file_no_string() {
    let folder = tempfile::tempdir().expect("a folder");
    let marker_roots: Vec<(String, String)> = ('m'..='v')
        .map(|x| ("\u{2581}".to_owned(), x.to_string()))
        .collect();
    let marker_pairs: Vec<(String, String)> = ('m'..='v')
        .flat_map(|x| ('a'..='t').map(move |y| (format!("\u{2581}{x}"), y.to_string())))
        .collect();
    let added = marker_roots.len() + marker_pairs.len();
    let more: Vec<(&str, &str)> = common::WORD_MARK_MERGES
        .iter()
        .copied()
        .chain(marker_roots.iter().map(|(a, b)| (a.as_str(), b.as_str())))
        .chain(marker_pairs.iter().map(|(a, b)| (a.as_str(), b.as_str())))
        .collect();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("single-thread rayon pool");
    let load = |merges: &[(&str, &str)]| {
        let path = folder.path().join(format!("{}.json", merges.len()));
        let file = common::word_mark_bpe(merges)
            .to_string(false)
            .expect("the file's text");
        std::fs::write(&path, file).expect("the file");
        let path = path.to_str().expect("a path of text");
        pool.install(|| {
            allocations_during(|| HuggingFaceTokenizer::from_file(path).expect("the tokenizer"))
        })
    };
    // Warm one-time process statics so `(few, many)` stays exact under `--test-threads=64`.
    let _ = load(&common::WORD_MARK_MERGES);
    let (_, few) = load(&common::WORD_MARK_MERGES);
    let (ours, many) = load(&more);
    // Floor proves the thread-local counter observed the single-thread Rayon seed work.
    assert!(
        few >= 1_000,
        "expected seed allocations on the counted Rayon thread, saw only {few}"
    );
    assert_eq!(
        (few, many),
        (1_548, 1_552),
        "adding {added} marker-prefixed entries must not allocate a per-entry key String"
    );
    // The model the accessor builds at its first ask is the file's, as
    // `tokenizers` reads it alone.
    let path = folder.path().join(format!("{}.json", more.len()));
    let file = tokenizers::Tokenizer::from_file(&path).expect("the file by `tokenizers`");
    assert!(
        ours.tokenizers_pipeline().get_model() == file.get_model(),
        "the model built at the first ask is not the file's"
    );
}

#[test]
fn a_token_more_costs_the_load_of_a_rank_file_no_allocator_call() {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let load = |pairs: u8| {
        let dir = tempfile::tempdir().expect("a temporary directory");
        let model: String = (0..=255u8)
            .map(|byte| vec![byte])
            .chain((0..pairs).map(|k| vec![b'a' + k / 16, b'a' + k % 16]))
            .zip(0u32..)
            .map(|(token, rank)| format!("{} {rank}\n", STANDARD.encode(token)))
            .collect();
        std::fs::write(dir.path().join("tiktoken.model"), model).expect("the model");
        allocations_during(|| TiktokenTokenizer::from_dir(dir.path()).expect("the load")).1
    };
    // No subtraction: a load of more tokens may make fewer calls.
    let (many, few) = (load(240), load(40));
    assert!(
        many < few + 200,
        "a load of 200 tokens more makes {many} allocator calls against {few}"
    );
}

fn untabled(
    tokens: u32,
    gap: bool,
    from_file: bool,
) -> (Option<tempfile::TempDir>, Arc<dyn Tokenizer>) {
    let mut vocab: serde_json::Map<String, serde_json::Value> = (0..tokens)
        .map(|id| (format!("w{id}"), id.into()))
        .collect();
    if gap {
        vocab.insert("far".to_owned(), (tokens + 1_000).into());
    }
    let (model, decoder) = if from_file {
        (
            serde_json::json!({"type": "BPE", "vocab": vocab, "merges": []}),
            serde_json::json!({"type": "ByteFallback"}),
        )
    } else {
        (
            serde_json::json!({"type": "WordLevel", "unk_token": "w0", "vocab": vocab}),
            serde_json::json!({"type": "Fuse"}),
        )
    };
    let definition = serde_json::json!({
        "version": "1.0", "added_tokens": [], "model": model, "decoder": decoder
    });
    let definition = serde_json::to_vec(&definition).expect("the definition");
    if from_file {
        let dir = tempfile::TempDir::new().expect("a folder");
        let file = dir.path().join("tokenizer.json");
        std::fs::write(&file, definition).expect("the file");
        let file = file.to_str().expect("a path");
        let tokenizer = HuggingFaceTokenizer::from_file(file).expect("the load");
        (Some(dir), Arc::new(tokenizer))
    } else {
        let native = HfTokenizer::from_bytes(definition).expect("the tokenizer");
        (None, Arc::new(HuggingFaceTokenizer::from_tokenizer(native)))
    }
}

#[test]
fn the_first_step_over_a_vocabulary_no_table_reads_copies_none_of_it() {
    const TOKENS: u32 = 4_096;
    for (gap, from_file) in [(false, false), (true, false), (false, true), (true, true)] {
        let (_dir, tokenizer) = untabled(TOKENS, gap, from_file);
        let mut decoder = StopSequenceDecoder::new(tokenizer, StopSequenceConfig::default(), true);
        let (step, calls) = allocations_during(|| decoder.process_token(1));
        assert!(
            step.is_ok(),
            "gap={gap} from_file={from_file}: the first step"
        );
        assert!(
            calls < TOKENS as usize / 8,
            "gap={gap} from_file={from_file}: the first step made {calls} allocator calls"
        );
    }
}

fn tools_of_references(references: usize, fields: usize) -> Vec<serde_json::Value> {
    let definition: serde_json::Map<String, serde_json::Value> = (0..fields)
        .map(|at| (format!("f{at}"), serde_json::json!({"type": "string"})))
        .collect();
    let properties: serde_json::Map<String, serde_json::Value> = (0..references)
        .map(|at| (format!("r{at}"), serde_json::json!({"$ref": "#/$defs/D"})))
        .collect();
    vec![
        serde_json::json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object",
            "$defs": {"D": {"type": "object", "properties": definition}},
            "properties": properties
        }}}),
    ]
}

#[test]
fn a_tool_schema_reference_allocates_the_same_for_a_definition_of_any_size() {
    let more_references = |fields| {
        let encoded = |references| {
            let tools = tools_of_references(references, fields);
            allocations_during(|| encode_tools_to_typescript(&tools).expect("a TypeScript text")).1
        };
        encoded(65) - encoded(1)
    };
    let (small, large) = (more_references(1), more_references(256));
    assert!(
        large < small + 64,
        "64 more references made {small} allocator calls beside a definition of one field, {large} beside one of 256"
    );
}

/// A Unigram tokenizer of the common shape whose precompiled character map
/// has no entry: a trie of the root's block alone, each of its units naming
/// no byte.
fn unigram_without_map_entries() -> HuggingFaceTokenizer {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    let mut units = vec![0u32; 512];
    units[0] = 256 << 10;
    let mut charsmap = 2048u32.to_le_bytes().to_vec();
    charsmap.extend(units.iter().flat_map(|unit| unit.to_le_bytes()));
    let metaspace = serde_json::json!({
        "type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "always", "split": true,
    });
    let definition = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": {"type": "Precompiled", "precompiled_charsmap": STANDARD.encode(charsmap)},
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [{"type": "WhitespaceSplit"}, metaspace.clone()],
        },
        "post_processor": null,
        "decoder": metaspace,
        "model": {
            "type": "Unigram",
            "unk_id": 0,
            "vocab": [
                ["<unk>", 0.0], ["\u{2581}", -2.0], ["\u{4e2d}", -3.0], ["\u{6587}", -3.0],
                ["a", -2.0], ["b", -2.0], ["c", -2.0],
            ],
        },
    });
    let tokenizer: HfTokenizer = definition
        .to_string()
        .parse()
        .expect("the definition is a tokenizer");
    HuggingFaceTokenizer::from_tokenizer(tokenizer)
}

#[test]
fn ideographs_beside_ascii_are_mapped_without_the_librarys_string() {
    let tokenizer = unigram_without_map_entries();
    let more_stretches = |stretch: &str| {
        let encoded = |count| {
            let text = stretch.repeat(count);
            let (ids, calls) = allocations_during(|| {
                tokenizer
                    .encode(&text, false)
                    .expect("the tokenizer encodes")
            });
            assert!(
                matches!(ids, Encoding::Plain(_)),
                "the direct encoder encodes {stretch:?}"
            );
            calls
        };
        encoded(65) - encoded(1)
    };
    let joined = more_stretches("\u{4e2d}\u{301}\u{6587}abc");
    for stretch in [
        "\u{4e2d}\u{6587}abc",
        "\u{304b}\u{306a}abc",
        "\u{9580}\u{9fa0}abc",
        "\u{ff21}\u{ff22}\u{ff23}abc",
    ] {
        let alone = more_stretches(stretch);
        assert!(
            alone < 16,
            "64 more stretches of {stretch:?} made {alone} more allocator calls ({joined} with a mark)"
        );
    }
    assert!(
        joined >= 64,
        "64 more stretches of an ideograph and its mark made {joined} more allocator calls"
    );
}

#[test]
fn stopping_classes_go_to_the_library_and_cjk_stretches_walk_whole() {
    let tokenizer = unigram_without_map_entries();
    let more_stretches = |stretch: &str| {
        let encoded = |count| {
            let text = stretch.repeat(count);
            let (ids, calls) = allocations_during(|| {
                tokenizer
                    .encode(&text, false)
                    .expect("the tokenizer encodes")
            });
            assert!(
                matches!(ids, Encoding::Plain(_)),
                "the direct encoder encodes {stretch:?}"
            );
            calls
        };
        encoded(65) - encoded(1)
    };
    for stretch in [
        "abc\u{301} ",
        "abc\u{e01} ",
        "abc\u{200d} ",
        "abc\u{302a} ",
        "abc\u{3099} ",
        "abc\u{4dc0} ",
        "abc\u{d55c} ",
        "abc\u{fe0f} ",
        "abc\u{ff71} ",
        "abc\u{1f600} ",
        "abc\r ",
        "\u{4e2d}\u{d55c}abc",
        "\u{4e2d}\u{6587}\u{d55c}abc",
    ] {
        let calls = more_stretches(stretch);
        assert!(
            calls >= 64,
            "64 more stretches of {stretch:?} made {calls} more allocator calls"
        );
    }
    for stretch in [
        "abc\u{e9} ",
        "abc\u{2014} ",
        "abc\u{201c}\u{4e2d}\u{201d} ",
        "abc\u{43f}\u{440}\u{438}\u{432}\u{435}\u{442} ",
        "abc\u{3b1}\u{3b2}\u{5d0}\u{627} ",
        "\u{4e2d}\u{e9}abc",
        "\u{4e2d}\u{6587}\u{e9}abc",
        "\u{4e2d}\n\u{6587}abc",
        "\u{3400}\u{4dbf}abc",
        "\u{f900}\u{faff}abc",
        "\u{3000}\u{303f}\u{31f0}abc",
    ] {
        let calls = more_stretches(stretch);
        assert!(
            calls < 16,
            "64 more stretches of {stretch:?} made {calls} more allocator calls"
        );
    }
}

/// Warm 20-turn DeepSeek V3.2 and V4.1 each make 11 allocs (all in `marks::strip`'s unhinted
/// `collect()`), 0 per turn, skipping all 7 fresh prompt-buffer growths.
#[test]
fn deepseek_prompt_render_reuses_per_thread_scratch() {
    use llm_tokenizer::encoders::{deepseek_v32, deepseek_v41};
    use serde_json::json;

    let mut turns_v32 = vec![json!({ "role": "system", "content": "s".repeat(300) })];
    for i in 0..19 {
        let role = if i % 2 == 0 { "user" } else { "assistant" };
        turns_v32.push(json!({ "role": role, "content": "m".repeat(300) }));
    }

    std::thread::spawn(move || {
        let p32 = deepseek_v32::EncodeParams::default();
        let (first, fresh_calls) = allocations_during(|| {
            deepseek_v32::encode_messages(&turns_v32, deepseek_v32::ThinkingMode::Chat, &p32)
                .expect("v32 fresh render")
        });
        let (second, warm_calls) = allocations_during(|| {
            deepseek_v32::encode_messages(&turns_v32, deepseek_v32::ThinkingMode::Chat, &p32)
                .expect("v32 warm render")
        });
        assert_eq!(first, second);
        let same_len_one_turn = vec![json!({ "role": "user", "content": "m".repeat(6000) })];
        let (_, one_turn_warm) = allocations_during(|| {
            deepseek_v32::encode_messages(
                &same_len_one_turn,
                deepseek_v32::ThinkingMode::Chat,
                &p32,
            )
            .expect("v32 one-turn render")
        });
        assert_eq!(warm_calls, 11, "warm 20-turn V3.2 made {warm_calls} allocs");
        assert_eq!(
            warm_calls, one_turn_warm,
            "20-turn ({warm_calls}) vs 1-turn ({one_turn_warm}) must add 0 per-turn allocs"
        );
        assert_eq!(
            fresh_calls, 18,
            "fresh 20-turn V3.2 made {fresh_calls} allocs"
        );
    })
    .join()
    .expect("v32 pin thread");

    std::thread::spawn(move || {
        let p41 = deepseek_v41::EncodeParams::default();
        let mut turns_v41 = vec![json!({ "role": "system", "content": "s".repeat(300) })];
        for i in 0..19 {
            if i % 2 == 0 {
                turns_v41.push(json!({
                    "role": "user",
                    "content": "",
                    "content_blocks": [
                        { "type": "text", "text": "a".repeat(150) },
                        { "type": "text", "text": "b".repeat(150) },
                    ],
                }));
            } else {
                turns_v41.push(json!({ "role": "assistant", "content": "m".repeat(300) }));
            }
        }
        let (first, fresh_calls) = allocations_during(|| {
            deepseek_v41::encode_messages(&turns_v41, deepseek_v41::ThinkingMode::Chat, &p41)
                .expect("v41 fresh render")
        });
        let (second, warm_calls) = allocations_during(|| {
            deepseek_v41::encode_messages(&turns_v41, deepseek_v41::ThinkingMode::Chat, &p41)
                .expect("v41 warm render")
        });
        assert_eq!(first, second);
        assert_eq!(warm_calls, 11, "warm 20-turn V4.1 made {warm_calls} allocs");
        assert!(
            warm_calls + 7 <= fresh_calls,
            "warm V4.1 ({warm_calls}) did not save >= 7 scratch growths vs fresh ({fresh_calls})"
        );
    })
    .join()
    .expect("v41 pin thread");
}

/// DeepSeek V4.1 skips cloning and merging on 100 KB tool-less turns while still merging tools,
/// consecutive users, non-string contents, and `content_blocks` identically to the merge path.
#[test]
fn deepseek_v41_zero_copy_fast_road_and_merge_shapes() {
    use llm_tokenizer::encoders::{deepseek_v32::ThinkingMode, deepseek_v41};
    use serde_json::json;

    // 1. Fast road taken on a 100 KB borrowed turn: no allocation beyond `marks::strip`'s
    //    output growth (5 calls at 10 B, 15 at 100 KB), caller's slice untouched.
    std::thread::spawn(|| {
        let p41 = deepseek_v41::EncodeParams::default();
        let big = "a".repeat(100_000);
        let turns_big = vec![json!({ "role": "user", "content": big })];
        let turns_small = vec![json!({ "role": "user", "content": "0123456789" })];
        let expected_big = turns_big.clone();
        let _ =
            deepseek_v41::encode_messages(&turns_big, ThinkingMode::Chat, &p41).expect("warm big");
        let (out_big, calls_big) = allocations_during(|| {
            deepseek_v41::encode_messages(&turns_big, ThinkingMode::Chat, &p41).expect("big")
        });
        assert_eq!(turns_big, expected_big, "borrowed messages must not mutate");
        assert!(out_big.len() > 100_000);
        // Warm 100 KB render: 0 message clones (only `marks::strip`'s unhinted String growths).
        let (_, calls_small) = allocations_during(|| {
            deepseek_v41::encode_messages(&turns_small, ThinkingMode::Chat, &p41).expect("small")
        });
        assert_eq!(
            (calls_small, calls_big),
            (5, 15),
            "warm 10 B vs 100 KB V4.1 fast-road allocs"
        );
    })
    .join()
    .expect("fast road thread");

    // 2. Shapes that must NOT take the fast road (and non-string / task / content_blocks shapes).
    let p41 = deepseek_v41::EncodeParams::default();
    let with_tool = vec![
        json!({ "role": "user", "content": "ask" }),
        json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "f", "arguments": "{}" } }]
        }),
        json!({ "role": "tool", "tool_call_id": "c1", "content": "answer" }),
    ];
    let out_tool = deepseek_v41::encode_messages(&with_tool, ThinkingMode::Chat, &p41)
        .expect("tool merge must run");
    assert!(out_tool.contains("ask") && out_tool.contains("<tool_result>answer</tool_result>"));

    // Merged user + tool: `take` moves user content into `content_blocks[0]["text"]` intact.
    let user_then_tool = vec![
        json!({ "role": "user", "content": "keep-this-user-text" }),
        json!({ "role": "tool", "tool_call_id": "c1", "content": "tool-body" }),
    ];
    let out_ut = deepseek_v41::encode_messages(&user_then_tool, ThinkingMode::Chat, &p41)
        .expect("user+tool merge");
    assert!(
        out_ut.contains("keep-this-user-text\n\n<tool_result>tool-body</tool_result>"),
        "merged user+tool lost content: {out_ut}"
    );

    // Consecutive users merge when `task` is absent/null, stay separate when `task` is non-null.
    let two_users = vec![
        json!({ "role": "user", "content": "first" }),
        json!({ "role": "user", "content": "second" }),
    ];
    let out_two = deepseek_v41::encode_messages(&two_users, ThinkingMode::Chat, &p41)
        .expect("consecutive users");
    assert_eq!(out_two.matches("<｜User｜>").count(), 1);
    assert!(out_two.contains("first\n\nsecond"));

    let tasked_users = vec![
        json!({ "role": "user", "content": "first", "task": "query" }),
        json!({ "role": "user", "content": "second" }),
    ];
    let out_tasked = deepseek_v41::encode_messages(&tasked_users, ThinkingMode::Chat, &p41)
        .expect("tasked users");
    assert_eq!(out_tasked.matches("<｜User｜>").count(), 2);

    // Non-string content, single text-part aliases, and incoming `content_blocks` render
    // identically to the equivalent plain-string conversation.
    let expected_empty = deepseek_v41::encode_messages(
        &[json!({ "role": "user", "content": "" })],
        ThinkingMode::Chat,
        &p41,
    )
    .expect("empty baseline");
    let expected_part = deepseek_v41::encode_messages(
        &[json!({ "role": "user", "content": "part-ok" })],
        ThinkingMode::Chat,
        &p41,
    )
    .expect("part baseline");
    let expected_blocks = deepseek_v41::encode_messages(
        &[json!({ "role": "user", "content": "b1\n\nb2" })],
        ThinkingMode::Chat,
        &p41,
    )
    .expect("blocks baseline");
    for (msg, expected) in [
        (json!({ "role": "user", "content": null }), &expected_empty),
        (json!({ "role": "user", "content": 42 }), &expected_empty),
        (json!({ "role": "user" }), &expected_empty),
        (json!({ "role": "user", "content": [] }), &expected_empty),
        (
            json!({ "role": "user", "content": [{ "type": "text", "text": "part-ok" }] }),
            &expected_part,
        ),
        (
            json!({ "role": "user", "content": [{ "type": "input_text", "text": "part-ok" }] }),
            &expected_part,
        ),
        (
            json!({ "role": "user", "content": [{ "type": "output_text", "text": "part-ok" }] }),
            &expected_part,
        ),
        (
            json!({ "role": "user", "content": "part-ok", "content_blocks": [] }),
            &expected_part,
        ),
        (
            json!({ "role": "user", "content": "part-ok", "content_blocks": "not-array" }),
            &expected_part,
        ),
        (
            json!({
                "role": "user",
                "content": "ignored",
                "content_blocks": [
                    { "type": "text", "text": "b1" },
                    { "type": "text", "text": "b2" },
                ],
            }),
            &expected_blocks,
        ),
    ] {
        let out =
            deepseek_v41::encode_messages(&[msg], ThinkingMode::Chat, &p41).expect("shape renders");
        assert_eq!(&out, expected);
    }
}

/// Through `HuggingFaceTokenizer` (`DeepseekV41ForCausalLM`), 100 KB renders skip `to_vec()` and
/// preserve `wo_eos` parity. Today: 6 calls borrowed (string) and 7 owned (single text part).
#[test]
fn deepseek_v41_tokenizer_entry_skips_message_clone() {
    use serde_json::json;

    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["DeepseekV41ForCausalLM"]}"#,
    )
    .expect("write config.json");
    let specials = [
        "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}User\u{ff5c}>",
        "<\u{ff5c}Assistant\u{ff5c}>",
        "<\u{ff5c}System\u{ff5c}>",
        "<think>",
        "</think>",
    ];
    let hf_raw = common::byte_level_bpe(&common::FEW_MERGES, &specials);
    let tok_path = dir.path().join("tokenizer.json");
    hf_raw.save(&tok_path, false).expect("save tokenizer.json");
    let tok = Arc::new(
        HuggingFaceTokenizer::from_file(tok_path.to_str().expect("utf8 path"))
            .expect("load deepseek v4.1 tokenizer"),
    );

    std::thread::spawn(move || {
        let big = "a".repeat(100_000);
        let str_msgs = vec![json!({ "role": "user", "content": big })];
        let part_msgs = vec![json!({
            "role": "user",
            "content": [{ "type": "text", "text": "a".repeat(100_000) }],
        })];
        let str_snapshot = str_msgs.clone();
        let params = || ChatTemplateParams {
            add_generation_prompt: true,
            ..ChatTemplateParams::default()
        };

        // Warm scratch once outside counted windows.
        let _ = tok
            .apply_chat_template_with_encoding(&str_msgs, params(), None)
            .expect("warm v41");
        let (out_bor, calls_bor) = allocations_during(|| {
            tok.apply_chat_template_with_encoding(&str_msgs, params(), None)
                .expect("borrowed str")
        });
        assert_eq!(str_msgs, str_snapshot, "borrowed slice must not mutate");
        let flat = tok
            .apply_chat_template(&str_msgs, params())
            .expect("apply_chat_template");
        assert_eq!(flat, out_bor.text);

        let owned_part = part_msgs.clone();
        let (out_own, calls_own) = allocations_during(|| {
            tok.apply_chat_template_with_encoding_owned(owned_part, params(), None)
                .expect("owned part")
        });
        assert_eq!(out_own.text, out_bor.text);

        // `continue_final_message: true` inserts `wo_eos` without mutating borrowed input.
        let cont_msgs = vec![
            json!({ "role": "user", "content": "hi" }),
            json!({ "role": "assistant", "content": "partial" }),
        ];
        let cont_snapshot = cont_msgs.clone();
        let cont_params = || ChatTemplateParams {
            add_generation_prompt: false,
            continue_final_message: true,
            ..ChatTemplateParams::default()
        };
        let cb = tok
            .apply_chat_template_with_encoding(&cont_msgs, cont_params(), None)
            .expect("cont borrowed");
        let co = tok
            .apply_chat_template_with_encoding_owned(cont_msgs.clone(), cont_params(), None)
            .expect("cont owned");
        assert_eq!(
            cont_msgs, cont_snapshot,
            "wo_eos must not mutate borrowed slice"
        );
        assert_eq!(co.text, cb.text);
        assert!(co.continued_final_message && cb.continued_final_message);
        assert!(!co
            .text
            .ends_with("<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>"));

        assert_eq!(
            (calls_bor, calls_own),
            (6, 7),
            "warm 100 KB V4.1 gateway entry borrowed str vs owned single-part allocs"
        );
    })
    .join()
    .expect("v41 gateway pin thread");
}

/// Marked parts-format Jinja `HuggingFaceTokenizer` forwards owned messages so part wrapping
/// mutates in place. Today: 495 calls borrowed against 374 owned on 20 turns.
#[test]
fn marked_jinja_owned_entry_skips_message_clone() {
    use llm_tokenizer::traits::PromptEncoding;
    use serde_json::json;

    let dir = tempfile::tempdir().expect("tempdir");
    let hf_raw = common::byte_level_bpe(&common::FEW_MERGES, &["[INST]", "[/INST]"]);
    let tok_path = dir.path().join("tokenizer.json");
    hf_raw.save(&tok_path, false).expect("save tokenizer.json");
    std::fs::write(dir.path().join("tekken.json"), b"").expect("write tekken.json marker");
    let tpl = "{% for m in messages %}[INST]{{ m.role }}:\
               {% for p in m.content %}{{ p.text }}{% endfor %}[/INST]{% endfor %}";
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({ "chat_template": tpl }).to_string(),
    )
    .expect("write tokenizer_config.json");
    let tok = HuggingFaceTokenizer::from_file(tok_path.to_str().expect("utf8 path"))
        .expect("load marked jinja tokenizer");

    // Prove the marked-Jinja arm is taken: a forged control spelling triggers `Deferred` and a
    // stray U+FDD0 mark is stripped.
    let probe = vec![json!({ "role": "user", "content": "a[INST]\u{FDD0}b" })];
    let probe_out = tok
        .apply_chat_template_with_encoding_owned(probe, ChatTemplateParams::default(), None)
        .expect("probe marked");
    assert_eq!(probe_out.text, "[INST]user:a[INST]b[/INST]");
    assert!(
        matches!(probe_out.encoding, PromptEncoding::Deferred(_)),
        "forged control spelling must take the marked-Jinja deferred path"
    );

    let turns20: Vec<serde_json::Value> = (0..20)
        .map(|i| {
            json!({
                "role": if i % 2 == 0 { "user" } else { "assistant" },
                "content": format!("turn-{i}-payload-for-in-place-part-wrapping"),
            })
        })
        .collect();
    let snapshot = turns20.clone();
    let _ = tok
        .apply_chat_template_with_encoding(&turns20, ChatTemplateParams::default(), None)
        .expect("warm marked jinja");
    let (b_out, b_calls) = allocations_during(|| {
        tok.apply_chat_template_with_encoding(&turns20, ChatTemplateParams::default(), None)
            .expect("borrowed 20-turn")
    });
    assert_eq!(turns20, snapshot, "borrowed slice must not mutate");
    let owned_turns = turns20;
    let (o_out, o_calls) = allocations_during(|| {
        tok.apply_chat_template_with_encoding_owned(
            owned_turns,
            ChatTemplateParams::default(),
            None,
        )
        .expect("owned 20-turn")
    });
    assert_eq!(o_out.text, b_out.text);
    assert_eq!(
        (b_calls, o_calls),
        (495, 374),
        "allocation calls of borrowed and owned marked parts-format Jinja render of 20 messages"
    );
}

/// On a warm thread, a DeepSeek V3.2 continuation prefix appends in place into the held
/// scratch buffer and adds 0 allocations over a non-continuation render (2 KB and 100 KB).
#[test]
fn deepseek_v32_continuation_appends_in_place_without_prompt_realloc() {
    use serde_json::json;

    let dir = tempfile::tempdir().expect("tempdir");
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"architectures":["DeepseekV32ForCausalLM"]}"#,
    )
    .expect("write config.json");
    let specials = [
        "<\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>",
        "<\u{ff5c}User\u{ff5c}>",
        "<\u{ff5c}Assistant\u{ff5c}>",
        "</think>",
    ];
    let hf_raw = common::byte_level_bpe(&common::FEW_MERGES, &specials);
    let tok_path = dir.path().join("tokenizer.json");
    hf_raw.save(&tok_path, false).expect("save tokenizer.json");
    let tok = Arc::new(
        HuggingFaceTokenizer::from_file(tok_path.to_str().expect("utf8 path"))
            .expect("load deepseek v3.2 tokenizer"),
    );

    for (label, body_len) in [("2kb", 2_000usize), ("100kb", 100_000usize)] {
        let tok = Arc::clone(&tok);
        std::thread::spawn(move || {
            let msgs = vec![
                json!({ "role": "user", "content": "u".repeat(body_len / 2) }),
                json!({ "role": "assistant", "content": "a".repeat(body_len / 2) }),
                json!({ "role": "user", "content": "continue" }),
            ];
            let p100 = "p".repeat(100);
            let warm_out = tok
                .apply_chat_template_with_encoding(&msgs, ChatTemplateParams::default(), None)
                .expect("warm render");
            let (base_out, base_calls) = allocations_during(|| {
                tok.apply_chat_template_with_encoding(&msgs, ChatTemplateParams::default(), None)
                    .expect("base render")
            });
            let (c1_out, c1_calls) = allocations_during(|| {
                tok.apply_chat_template_with_encoding(
                    &msgs,
                    ChatTemplateParams::default(),
                    Some("x"),
                )
                .expect("1-byte continuation")
            });
            let (c100_out, c100_calls) = allocations_during(|| {
                tok.apply_chat_template_with_encoding(
                    &msgs,
                    ChatTemplateParams::default(),
                    Some(&p100),
                )
                .expect("100-byte continuation")
            });
            let after_out = tok
                .apply_chat_template_with_encoding(&msgs, ChatTemplateParams::default(), None)
                .expect("post-continuation render");
            assert_eq!(base_out.text, warm_out.text);
            assert_eq!(after_out.text, base_out.text);
            assert_eq!(c1_out.text, format!("{}x", base_out.text));
            assert_eq!(c100_out.text, format!("{}{p100}", base_out.text));
            assert_eq!(
                base_calls, 2,
                "warm V3.2 {label} base render made {base_calls} allocs (flatten text + controls)"
            );
            assert_eq!(
                c1_calls, base_calls,
                "warm V3.2 {label} 1-byte continuation allocated {c1_calls} vs {base_calls}"
            );
            assert_eq!(
                c100_calls, base_calls,
                "warm V3.2 {label} 100-byte continuation allocated {c100_calls} vs {base_calls}"
            );
        })
        .join()
        .expect("v32 continuation thread");
    }
}

#[test]
fn kimi_k3_xtml_no_clone_road_and_borrowed_attrs_pin() {
    use serde_json::{json, Map, Value};

    const BODY_LEN: usize = 102_400;
    let body = "x".repeat(BODY_LEN);
    let plain = vec![json!({"role": "user", "content": body})];
    let mut with_extra_obj = Map::new();
    with_extra_obj.insert("role".to_string(), Value::String("user".to_string()));
    with_extra_obj.insert("content".to_string(), Value::String(body));
    with_extra_obj.insert(
        "unused_payload".to_string(),
        Value::String("b".repeat(BODY_LEN)),
    );
    for i in 0..40 {
        with_extra_obj.insert(format!("ignored_{i}"), Value::String(format!("val_{i}")));
    }
    let with_extra = vec![Value::Object(with_extra_obj)];

    let params = ChatTemplateParams {
        add_generation_prompt: true,
        ..Default::default()
    };
    let b0 = bytes();
    let (plain_out, plain_calls) = allocations_during(|| {
        apply_kimi_k3_xtml_with_effort_default(KimiXtml::K3, &plain, &params)
            .expect("render plain 100 KB")
    });
    let plain_bytes = bytes().wrapping_sub(b0);
    let b1 = bytes();
    let (extra_out, extra_calls) = allocations_during(|| {
        apply_kimi_k3_xtml_with_effort_default(KimiXtml::K3, &with_extra, &params)
            .expect("render 100 KB with extra fields")
    });
    let extra_bytes = bytes().wrapping_sub(b1);
    assert_eq!(plain_out, extra_out);
    assert_eq!(
        extra_calls, plain_calls,
        "41 extra fields (40 keys + unused_payload) must add 0 allocs ({extra_calls} vs {plain_calls})"
    );
    assert_eq!(
        plain_calls, 51,
        "100 KB single-turn XTML render made {plain_calls} allocs (main: 87)"
    );
    // Reads 310,620 today (body copy into segment, flattened output growth, tags).
    // The floor rejects a zero counter; one more full copy of the message adds at
    // least another `BODY_LEN` and crosses the ceiling.
    assert!(
        (2 * BODY_LEN..340_000).contains(&plain_bytes),
        "100 KB render allocated {plain_bytes} bytes (expected in {}..340000)",
        2 * BODY_LEN
    );
    assert_eq!(
        extra_bytes, plain_bytes,
        "100 KB ignored field must allocate 0 extra bytes ({extra_bytes} vs {plain_bytes})"
    );

    let mut msgs = vec![json!({"role": "system", "content": "sys"})];
    for i in 0..8 {
        msgs.push(json!({"role": "user", "content": format!("u{i}")}));
        msgs.push(json!({"role": "assistant", "content": format!("a{i}")}));
    }
    msgs.push(json!({
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "call_1",
            "function": {"name": "lookup", "arguments": {"q": "k", "n": 3}}
        }]
    }));
    msgs.push(json!({
        "role": "tool",
        "tool_call_id": "call_1",
        "name": "lookup",
        "content": "res"
    }));
    msgs.push(json!({"role": "user", "content": "done"}));

    let mut msgs_extra = msgs.clone();
    if let Some(obj) = msgs_extra[0].as_object_mut() {
        for i in 0..40 {
            obj.insert(format!("ignored_{i}"), Value::String(format!("val_{i}")));
        }
    }
    let (d_out, d_calls) =
        allocations_during(|| apply_kimi_k3_xtml(&msgs, &params).expect("render 20-turn"));
    let (d_extra_out, d_extra_calls) = allocations_during(|| {
        apply_kimi_k3_xtml(&msgs_extra, &params).expect("render 20-turn extra")
    });
    assert_eq!(d_out, d_extra_out);
    assert_eq!(
        d_extra_calls, d_calls,
        "20-turn in-order tool run must stay on the no-clone road ({d_extra_calls} vs {d_calls})"
    );
    assert_eq!(
        d_calls, 433,
        "20-turn tool XTML render made {d_calls} allocs (main: 944)"
    );
}

#[test]
fn kimi_k3_xtml_non_string_call_id_converts_once_pin() {
    use serde_json::json;

    let params = ChatTemplateParams {
        add_generation_prompt: false,
        ..Default::default()
    };
    let build = |first_id: serde_json::Value| {
        let mut msgs = vec![json!({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": first_id, "function": {"name": "fa", "arguments": {}}},
                {"id": "b", "function": {"name": "fb", "arguments": {}}}
            ]
        })];
        for _ in 0..200 {
            msgs.push(json!({
                "role": "tool",
                "tool_call_id": "b",
                "name": "fb",
                "content": "r"
            }));
        }
        msgs
    };
    let str_msgs = build(json!("a"));
    let obj_msgs = build(json!({"payload": "x".repeat(65_536)}));
    let (str_out, str_calls) = allocations_during(|| {
        apply_kimi_k3_xtml(&str_msgs, &params).expect("render string-id turn")
    });
    let (obj_out, obj_calls) = allocations_during(|| {
        apply_kimi_k3_xtml(&obj_msgs, &params).expect("render object-id turn")
    });
    assert_eq!(str_out, obj_out);
    assert!(str_calls > 0 && obj_calls >= str_calls);
    // One serialization of the 64 KiB object id (3 allocs) plus the 2-entry map
    // (1 alloc); scanning instead re-serializes it for each of the 200 results
    // (+600 over the string id).
    assert_eq!(
        obj_calls - str_calls,
        4,
        "object call id added {} allocs across 200 results ({obj_calls} vs {str_calls})",
        obj_calls - str_calls
    );
}

#[test]
fn kimi_k3_xtml_stale_name_non_string_call_id_indexes_once_pin() {
    use serde_json::json;
    let params = ChatTemplateParams {
        add_generation_prompt: true,
        thinking: Some(false),
        ..Default::default()
    };
    let build = |unused_id: serde_json::Value| {
        vec![
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "b", "function": {"name": "fb", "arguments": {}}},
                    {"id": unused_id, "function": {"name": "fa", "arguments": {}}}
                ]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "b",
                "name": "stale_name",
                "content": "r"
            }),
        ]
    };
    let str_msgs = build(json!("a"));
    let obj_msgs = build(json!({"payload": "x".repeat(65_536)}));
    let (str_out, str_calls) = allocations_during(|| {
        apply_kimi_k3_xtml(&str_msgs, &params).expect("render stale string-id turn")
    });
    let (obj_out, obj_calls) = allocations_during(|| {
        apply_kimi_k3_xtml(&obj_msgs, &params).expect("render stale object-id turn")
    });
    assert_eq!(str_out, obj_out);
    assert!(str_out.contains("role=\"tool\" tool=\"fb\" index=\"1\"<|sep|>r"));
    assert!(!str_out.contains("stale_name"));
    // One map build (1 alloc) + one serialization of the 64 KiB object id (3 allocs)
    // + one assistant-message clone inside normalization (3 allocs); rebuilding the
    // map in the normalizer adds +4 (11 over the string id).
    assert_eq!(
        obj_calls - str_calls,
        7,
        "stale-name object call id added {} allocs ({obj_calls} vs {str_calls})",
        obj_calls - str_calls
    );
}
