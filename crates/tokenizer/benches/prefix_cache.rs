//! The tokenizer caches on the request path: what one request costs with the
//! caches off, on an L0 hit, on an L1 prefix hit (the next turn of a
//! conversation whose earlier turns were seen), on an L1 miss and under
//! pressure (a working set twice the L1 budget, requested with a skew), next
//! to the steps a lookup is made of, per vocabulary and prompt size.
//!
//! `PREFIX_BENCH_TOKENIZERS=name=dir[,name=dir...]` (directories holding a
//! `tokenizer.json`), `PREFIX_BENCH_TOKENS=2048,8192,32768,81920` (the prompt
//! sizes, default as shown), `PREFIX_BENCH_VARIANTS=40` (distinct requests
//! prepared per scenario), `PREFIX_BENCH_SCENARIOS=encode,l0,l1,both,pressure,components`
//! (the scenario groups to run, default all; a group left out constructs no
//! cached tokenizer, so the inner tokenizer sees only that group's encodes).
//! One JSON line per measurement and a table at the end. The L1 rows that
//! store (`l1_next_turn_10`, `l1_next_turn_1`, `l1_unique`) each run on a
//! cache at its working size: the default budget, filled before the clock
//! starts, so a timed request evicts and stores into freed memory as on a
//! serving process; an `l1_at_budget` line tells the charge and the
//! evictions of the row. Where the fill evicts nothing (a tokenizer that
//! registers none of the special tokens the bench writes stores nothing),
//! the row is left out and an `l1_not_at_budget` line stands in its place.
//!
//! The group `agent` runs only when `PREFIX_BENCH_SCENARIOS` names it (it
//! replays whole conversations and takes minutes): long tool-using
//! conversations (`corpora/conversations.rs`), L1 alone against no cache.
//! Its steps, per prompt size (`PREFIX_BENCH_AGENT_TOKENS=50000,100000,200000,300000`)
//! and encode thread count (`PREFIX_BENCH_AGENT_THREADS=1,8`): the plain
//! encode with the encoder's piece cache warm and cold (a tokenizer instance
//! that never saw the text), the next turn with the previous turn cached,
//! with the previous turn missing, with the shared system prompt alone
//! cached, a miss warm and cold, and the boundary scan and the prefix hash
//! of a lookup by themselves (`PREFIX_BENCH_AGENT_SAMPLES=9` per row). Its
//! replay: `PREFIX_BENCH_AGENT_CONVERSATIONS=16` conversations interleaved,
//! each growing from about 10k tokens to the largest size, requested without
//! a cache and then with one cache that sees every turn (`one`) or two
//! caches that take turns (`alternate`) or draw the request (`random`), per
//! budget (`PREFIX_BENCH_AGENT_BUDGETS_MIB=50,1024,4096`): the time of a
//! request at p50 and p99 by prompt size, the reused fraction (matched bytes
//! over input bytes), evictions per lookup, entries, charged bytes and the
//! growth of the resident set (run with `MALLOC_MMAP_THRESHOLD_=65536` so
//! freed buffers leave it). Every cached result is compared with the
//! uncached ids. `PREFIX_BENCH_AGENT_PARTS=steps,replay` selects a part.
#![expect(
    clippy::expect_used,
    clippy::print_stdout,
    reason = "benchmark setup and output"
)]

use std::{
    hash::{BuildHasher, DefaultHasher, Hasher},
    hint::black_box,
    sync::Arc,
    time::{Duration, Instant},
};

use aho_corasick::{AhoCorasick, MatchKind};
use llm_tokenizer::{
    create_tokenizer,
    traits::{Encoder, Encoding, Tokenizer},
    CacheConfig, CachedTokenizer, HuggingFaceTokenizer,
};
use serde_json::json;

#[path = "corpora/conversations.rs"]
mod conversations;

const PROSE: &[&str] = &[
    "The harbour wakes before the town does. Fishing boats slip out past the breakwater while the \
     streetlights are still on, and by the time the bakery opens its shutters the first catch is \
     already being sorted on the quay. Visitors who arrive at noon see only the quiet version.",
    "A good map is a story told in one glance: where the rivers bend, which roads were built for \
     carts and which for cars, why the old centre sits on the hill. Reading it slowly rewards you \
     with the reasons behind the shapes, and those reasons rarely change.",
    "Bread dough does not care about schedules. It rises when the kitchen is warm and sulks when \
     it is cold, and the baker who learns to read it by touch stops looking at the clock. The \
     crust tells the rest of the story once the loaf comes out of the oven.",
    "The library kept its card catalogue long after the computers arrived, partly from habit and \
     partly because the cards held notes in the handwriting of librarians who had retired. Each \
     drawer was a small archive of how people had once looked for things.",
    "Mountain weather turns in minutes. A clear morning can close into cloud by the time the \
     path reaches the ridge, and the walkers who packed a jacket despite the forecast are the \
     ones still smiling at the hut. Experience is mostly remembered discomfort.",
    "Every workshop has a drawer of parts that fit nothing currently owned. They are kept because \
     throwing them away feels like admitting the project they came from will never return, and \
     once in a while one of them is exactly what a repair needs.",
];

const CJK: &[&str] = &[
    "清晨的市场里，摊贩们把蔬菜一筐一筐地摆好，水珠还挂在菜叶上。买菜的人不多，大家慢慢地挑选，偶尔聊几句天气和价格。",
    "这座桥建于两百多年前，石块之间没有用一点水泥，却经受住了无数次洪水。当地人说，桥的秘密在于每一块石头都知道自己的位置。",
    "图书馆的旧阅览室保留着木质的长桌和绿色的台灯。虽然现在大家都用电脑查资料，但下雨的午后，那里仍然坐满了人。",
    "山里的茶农在清明前后最忙，一天要采好几次。嫩芽要在太阳出来之前摘下，摊开晾在竹匾上，等到傍晚才开始炒制。",
];

const CODE: &[&str] = &[
    "fn parse_header(line: &str) -> Option<(&str, &str)> {\n    let (name, value) = line.split_once(':')?;\n    \
     Some((name.trim(), value.trim()))\n}\n",
    "def rolling_mean(values, window):\n    total = sum(values[:window])\n    out = [total / window]\n    \
     for i in range(window, len(values)):\n        total += values[i] - values[i - window]\n        \
     out.append(total / window)\n    return out\n",
    "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue\nFROM orders\nWHERE placed_at >= DATE '2024-01-01'\n\
     GROUP BY region\nORDER BY revenue DESC;\n",
];

/// How a vocabulary's chat markers wrap a turn: enough structure for the
/// boundaries a real conversation has (two special tokens per turn), without
/// depending on a template file.
enum Family {
    ChatMl,
    Llama3,
    MiniMax,
    Glm,
    Sentence,
}

impl Family {
    fn detect(specials: &[String]) -> Self {
        let has = |s: &str| specials.iter().any(|t| t == s);
        if has("<|im_start|>") && has("<|im_end|>") {
            Self::ChatMl
        } else if has("<|start_header_id|>") && has("<|eot_id|>") {
            Self::Llama3
        } else if has("]~b]") && has("[e~[") {
            Self::MiniMax
        } else if has("<|user|>") && has("<|assistant|>") {
            Self::Glm
        } else {
            Self::Sentence
        }
    }

    fn prelude(&self) -> &'static str {
        match self {
            Self::ChatMl | Self::MiniMax => "",
            Self::Llama3 => "<|begin_of_text|>",
            Self::Glm => "[gMASK]<sop>",
            Self::Sentence => "<s>",
        }
    }

    fn turn(&self, role: &str, body: &str) -> String {
        match self {
            Self::ChatMl => format!("<|im_start|>{role}\n{body}<|im_end|>\n"),
            Self::Llama3 => {
                format!("<|start_header_id|>{role}<|end_header_id|>\n\n{body}<|eot_id|>")
            }
            Self::MiniMax => format!("]~b]{role}\n{body}[e~[\n"),
            Self::Glm => format!("<|{role}|>\n{body}"),
            Self::Sentence => format!("<|{role}|>\n{body}</s>\n"),
        }
    }

    fn generation(&self) -> &'static str {
        match self {
            Self::ChatMl => "<|im_start|>assistant\n",
            Self::Llama3 => "<|start_header_id|>assistant<|end_header_id|>\n\n",
            Self::MiniMax => "]~b]assistant\n",
            Self::Glm | Self::Sentence => "<|assistant|>\n",
        }
    }
}

/// The special-token strings the cache scans for, gathered as the cache
/// gathers them (bos, eos, unk, sep, pad, cls, mask, then the additional
/// ones; duplicates included).
fn cache_specials(tokenizer: &dyn Tokenizer) -> Vec<String> {
    let s = tokenizer.get_special_tokens();
    let mut out = Vec::new();
    for token in [
        &s.bos_token,
        &s.eos_token,
        &s.unk_token,
        &s.sep_token,
        &s.pad_token,
        &s.cls_token,
        &s.mask_token,
    ]
    .into_iter()
    .flatten()
    {
        out.push(token.clone());
    }
    out.extend(s.additional_special_tokens.iter().cloned());
    out
}

const SYLLABLES: &[&str] = &[
    "ka", "ri", "to", "ne", "mu", "sa", "lo", "vi", "dek", "pon", "tra", "sel", "qui", "zam",
    "for", "bli", "ost", "ure", "chi", "wen",
];

/// A body of about `bytes` bytes of pseudo-words (two to four syllables),
/// digits and short CJK runs: a vocabulary wide enough that the encoders'
/// word and piece caches rarely hit, unlike [`body`]'s repeated paragraphs.
fn body_varied(seed: u64, bytes: usize) -> String {
    let mut text = String::with_capacity(bytes + 64);
    let mut k = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        k = k
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        k >> 33
    };
    let mut in_sentence = 0;
    while text.len() < bytes {
        let roll = next();
        match roll % 11 {
            0 => {
                let n = 3 + (next() % 6) as usize;
                for _ in 0..n {
                    let c = char::from_u32(0x4E00 + (next() % 2000) as u32).unwrap_or('\u{4E2D}');
                    text.push(c);
                }
            }
            1 => text.push_str(&format!("{}", next() % 100_000)),
            _ => {
                let n = 2 + (next() % 3) as usize;
                for _ in 0..n {
                    text.push_str(SYLLABLES[(next() % SYLLABLES.len() as u64) as usize]);
                }
            }
        }
        in_sentence += 1;
        if in_sentence >= 8 + (roll % 7) as usize {
            text.push_str(".\n");
            in_sentence = 0;
        } else {
            text.push(' ');
        }
    }
    text
}

/// A body of about `bytes` bytes of mixed prose, CJK text and code, with a
/// nonce woven in so two seeds never produce the same text; or, with
/// `PREFIX_BENCH_CORPUS=varied`, pseudo-words that defeat the word caches.
fn body(seed: u64, bytes: usize) -> String {
    if std::env::var("PREFIX_BENCH_CORPUS").is_ok_and(|v| v == "varied") {
        return body_varied(seed, bytes);
    }
    let mut text = String::with_capacity(bytes + 256);
    let mut k = seed;
    while text.len() < bytes {
        let pick = k % 13;
        let piece = if pick < 6 {
            PROSE[(pick as usize) % PROSE.len()]
        } else if pick < 10 {
            CJK[(pick as usize - 6) % CJK.len()]
        } else {
            CODE[(pick as usize - 10) % CODE.len()]
        };
        text.push_str(piece);
        text.push_str(&format!(" (ref {seed}-{k})\n"));
        k = k.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1) >> 3;
    }
    text
}

fn ids(tokenizer: &dyn Tokenizer, text: &str) -> Vec<u32> {
    tokenizer
        .encode(text, false)
        .expect("encode")
        .token_ids()
        .to_vec()
}

struct Stat {
    median_ms: f64,
    min_ms: f64,
    n: usize,
}

/// Runs `f(i)` for `i` in `0..count` (each at most once) until the budget is
/// spent, at least five times; the median and the minimum of the samples.
fn timed(count: usize, budget: Duration, mut f: impl FnMut(usize)) -> Stat {
    timed_with(count, budget, |i| i, |&i| f(i))
}

/// Like [`timed`], with the input of each sample built by `input(i)` before
/// its clock starts and dropped after it stops: a row that encodes a fresh
/// request times the encode, as the `encode` row does, and not the assembly
/// of the request's text.
fn timed_with<T>(
    count: usize,
    budget: Duration,
    mut input: impl FnMut(usize) -> T,
    mut f: impl FnMut(&T),
) -> Stat {
    let mut samples = Vec::new();
    let started = Instant::now();
    for i in 0..count {
        let value = input(i);
        let t0 = Instant::now();
        f(&value);
        samples.push(t0.elapsed().as_secs_f64() * 1e3);
        if samples.len() >= 5 && started.elapsed() > budget {
            break;
        }
    }
    samples.sort_by(f64::total_cmp);
    Stat {
        median_ms: samples[samples.len() / 2],
        min_ms: samples[0],
        n: samples.len(),
    }
}

fn cached(inner: &Arc<dyn Tokenizer>, l0: bool, l1: bool) -> CachedTokenizer {
    CachedTokenizer::new(
        Arc::clone(inner),
        CacheConfig {
            enable_l0: l0,
            l0_max_entries: 10_000,
            l0_max_memory: 1 << 30,
            enable_l1: l1,
            l1_max_memory: 1 << 30,
        },
    )
}

fn counters(t: &CachedTokenizer) -> [u64; 4] {
    let l0 = t.cache_stats();
    let l1 = t.l1_cache_stats();
    [
        l0.as_ref().map_or(0, |s| s.hits),
        l0.as_ref().map_or(0, |s| s.misses),
        l1.as_ref().map_or(0, |s| s.hits),
        l1.as_ref().map_or(0, |s| s.misses),
    ]
}

/// An L1 cache at its working size, as a serving process keeps one: the
/// default budget, filled before any clock starts by the texts of `filler`
/// (of about `tokens` ids each) until it evicts. A request timed on it stores
/// into memory an eviction freed. On a cache that still grows it would pay the
/// page faults of new memory, or not, by whether the allocator kept what the
/// cache dropped before it: a state of the process, not of the code under test.
///
/// `None` where the fill evicted nothing: the cache is not at its budget (it
/// stores nothing at all for a tokenizer that registers none of the special
/// tokens the texts hold), so the row `scenario` is not timed and an
/// `l1_not_at_budget` line says so in its place.
fn at_budget(
    inner: &Arc<dyn Tokenizer>,
    tokens: usize,
    filler: impl Fn(usize) -> String,
    model: &str,
    scenario: &str,
) -> Option<CachedTokenizer> {
    let budget = CacheConfig::default().l1_max_memory;
    let t = l1_only(inner, budget);
    let evicted = l1_evictions();
    // A text with a special-token boundary stores at least the prefix at its
    // deepest one, nearly all of its ids, so this many of them go over the
    // budget.
    for v in 0..=budget / (tokens * size_of::<u32>()) {
        t.encode(&filler(v), false).expect("fill");
    }
    if l1_evictions() > evicted {
        return Some(t);
    }
    println!(
        "{}",
        json!({"kind":"l1_not_at_budget","model":model,"tokens":tokens,"scenario":scenario,
            "budget_bytes":budget,
            "charged_bytes":t.l1_cache_stats().map_or(0, |s| s.memory_bytes)})
    );
    None
}

/// What a row timed on [`at_budget`] says beside its time: the charge the
/// cache holds against its budget and the evictions since `evicted`.
fn at_budget_line(model: &str, scenario: &str, tokens: usize, t: &CachedTokenizer, evicted: u64) {
    println!(
        "{}",
        json!({"kind":"l1_at_budget","model":model,"tokens":tokens,"scenario":scenario,
            "budget_bytes":CacheConfig::default().l1_max_memory,
            "charged_bytes":t.l1_cache_stats().map_or(0, |s| s.memory_bytes),
            "evictions":l1_evictions() - evicted})
    );
}

/// A conversation of `turns` user/assistant exchanges after a system prompt,
/// plus distinct last user messages: `head + turn(user, tail[v]) + generation`.
struct Shape {
    head: String,
    tails: Vec<String>,
    generation: &'static str,
    family: Family,
}

impl Shape {
    fn request(&self, v: usize) -> String {
        let mut text = self.head.clone();
        text.push_str(&self.family.turn("user", &self.tails[v]));
        text.push_str(self.generation);
        text
    }

    /// The bytes past the boundary before the last user turn: what an L1 hit
    /// at that boundary still encodes.
    fn suffix(&self, v: usize) -> String {
        let mut text = self.family.turn("user", &self.tails[v]);
        text.push_str(self.generation);
        text
    }
}

fn shape(
    family: Family,
    seed: u64,
    bytes_per_token: f64,
    tokens: usize,
    tail_fraction: f64,
    variants: usize,
) -> Shape {
    let total = tokens as f64 * bytes_per_token;
    let tail_bytes = (total * tail_fraction) as usize;
    let head_bytes = total as usize - tail_bytes;
    // Fixed per-turn overhead of the markers is small against the bodies.
    let turns = 4usize;
    let per_turn = head_bytes / (turns * 2 + 1);
    let mut head = String::from(family.prelude());
    head.push_str(&family.turn("system", &body(seed * 1000, per_turn)));
    for t in 0..turns {
        head.push_str(&family.turn("user", &body(seed * 1000 + 1 + t as u64 * 2, per_turn)));
        head.push_str(&family.turn("assistant", &body(seed * 1000 + 2 + t as u64 * 2, per_turn)));
    }
    let tails = (0..variants)
        .map(|v| body(seed * 1000 + 500 + v as u64, tail_bytes.max(24)))
        .collect();
    let generation = family.generation();
    Shape {
        head,
        tails,
        generation,
        family,
    }
}

fn main() {
    let specs = std::env::var("PREFIX_BENCH_TOKENIZERS").expect("PREFIX_BENCH_TOKENIZERS");
    let sizes: Vec<usize> = std::env::var("PREFIX_BENCH_TOKENS")
        .unwrap_or_else(|_| "2048,8192,32768,81920".into())
        .split(',')
        .map(|s| s.trim().parse().expect("token count"))
        .collect();
    let variants: usize = std::env::var("PREFIX_BENCH_VARIANTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    assert!(variants >= 3, "PREFIX_BENCH_VARIANTS must be at least 3");
    let groups: Vec<String> = std::env::var("PREFIX_BENCH_SCENARIOS")
        .map(|v| v.split(',').map(|g| g.trim().to_owned()).collect())
        .unwrap_or_default();
    let wanted = |group: &str| groups.is_empty() || groups.iter().any(|g| g == group);
    let budget = Duration::from_millis(300);
    let mut table: Vec<(String, String, usize, String, f64)> = Vec::new();
    let mut agent_table: Vec<String> = Vec::new();

    for spec in specs.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let (name, dir) = spec.split_once('=').expect("name=dir");
        let inner: Arc<dyn Tokenizer> = create_tokenizer(dir).expect("tokenizer loads");
        let specials = cache_specials(inner.as_ref());
        let probe = body(7, 40_000);
        let sample = inner.encode(&probe, false).expect("probe encode");
        let path = match (
            inner
                .as_any()
                .downcast_ref::<HuggingFaceTokenizer>()
                .is_some_and(HuggingFaceTokenizer::uses_v1_encoder),
            &sample,
        ) {
            (true, _) => "v1",
            (false, Encoding::Plain(_)) => "native",
            (false, _) => "hf-0.23",
        };
        let bytes_per_token = probe.len() as f64 / sample.token_ids().len() as f64;
        let mut distinct = specials.clone();
        distinct.sort();
        distinct.dedup();
        let automaton = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(&distinct)
            .expect("automaton");
        println!(
            "{}",
            json!({"kind":"model","model":name,"path":path,"special_strings":specials.len(),
                "distinct_special_strings":distinct.len(),"bytes_per_token":bytes_per_token})
        );

        for &tokens in &sizes {
            let mut rows: Vec<(String, Stat, [u64; 4])> = Vec::new();
            let tail10 = shape(
                Family::detect(&specials),
                1,
                bytes_per_token,
                tokens,
                0.10,
                variants,
            );
            let tail1 = shape(
                Family::detect(&specials),
                2,
                bytes_per_token,
                tokens,
                0.01,
                variants,
            );
            let unique: Vec<String> = (0..variants)
                .map(|v| {
                    shape(
                        Family::detect(&specials),
                        100 + v as u64,
                        bytes_per_token,
                        tokens,
                        0.10,
                        1,
                    )
                    .request(0)
                })
                .collect();
            let text0 = tail10.request(0);
            let reference = ids(inner.as_ref(), &text0);
            let measured_tokens = reference.len();

            // The encode itself, the baseline every cache row is read against.
            if wanted("encode") {
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(inner.encode(&text0, false).expect("encode"));
                });
                rows.push(("encode".into(), stat, [0; 4]));
            }

            // L0 alone: a repeat (hit) and distinct inputs (miss + insert).
            if wanted("l0") {
                let t = cached(&inner, true, false);
                assert_eq!(ids(&t, &text0), reference);
                let before = counters(&t);
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(t.encode(&text0, false).expect("encode"));
                });
                rows.push(("l0_hit".into(), stat, delta(before, counters(&t))));
                let t = cached(&inner, true, false);
                let before = counters(&t);
                let stat = timed(variants, budget, |v| {
                    black_box(t.encode(&unique[v], false).expect("encode"));
                });
                rows.push(("l0_miss".into(), stat, delta(before, counters(&t))));
            }

            // L1 alone: the same text again (a hit at the deepest boundary), the
            // next turn of a seen conversation (10 % and 1 % new text; each
            // request's text is built before its clock starts), and distinct
            // conversations (a miss that seeds geometric checkpoints plus the
            // deepest boundary). Each row that stores runs on a cache of its
            // own at its working size, or is left out where that cache never
            // reaches it (`at_budget`).
            if wanted("l1") {
                let t = cached(&inner, false, true);
                assert_eq!(ids(&t, &text0), reference);
                let before = counters(&t);
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(t.encode(&text0, false).expect("encode"));
                });
                rows.push(("l1_repeat".into(), stat, delta(before, counters(&t))));
                // What fills a cache before a row that stores: conversations of
                // the row's size that share no prefix with it or with each
                // other (the text ahead of the first special token differs).
                let filler = |v: usize| {
                    let family = Family::detect(&specials);
                    let seed = 1_000_000 + v as u64;
                    let conversation = shape(family, seed, bytes_per_token, tokens, 0.10, 1);
                    format!("{v} {}", conversation.request(0))
                };
                for (label, sh) in [("l1_next_turn_10", &tail10), ("l1_next_turn_1", &tail1)] {
                    let Some(t) = at_budget(&inner, measured_tokens, filler, name, label) else {
                        continue;
                    };
                    let first = sh.request(0);
                    t.encode(&first, false).expect("warm");
                    let second = sh.request(1);
                    assert_eq!(ids(&t, &second), ids(inner.as_ref(), &second), "{label}");
                    let (before, evicted) = (counters(&t), l1_evictions());
                    let stat = timed_with(
                        variants - 2,
                        budget,
                        |v| sh.request(v + 2),
                        |request| {
                            black_box(t.encode(request, false).expect("encode"));
                        },
                    );
                    rows.push((label.into(), stat, delta(before, counters(&t))));
                    at_budget_line(name, label, measured_tokens, &t, evicted);
                }
                if let Some(t) = at_budget(&inner, measured_tokens, filler, name, "l1_unique") {
                    let (before, evicted) = (counters(&t), l1_evictions());
                    let stat = timed(variants, budget, |v| {
                        black_box(t.encode(&unique[v], false).expect("encode"));
                    });
                    rows.push(("l1_unique".into(), stat, delta(before, counters(&t))));
                    at_budget_line(name, "l1_unique", measured_tokens, &t, evicted);
                }
            }

            // Both caches, the gateway's shape when L1 is switched on.
            if wanted("both") {
                let t = cached(&inner, true, true);
                t.encode(&tail10.request(0), false).expect("warm");
                let before = counters(&t);
                let stat = timed_with(
                    variants - 1,
                    budget,
                    |v| tail10.request(v + 1),
                    |request| {
                        black_box(t.encode(request, false).expect("encode"));
                    },
                );
                rows.push((
                    "both_next_turn_10".into(),
                    stat,
                    delta(before, counters(&t)),
                ));
                let t = cached(&inner, true, true);
                let before = counters(&t);
                let stat = timed(variants, budget, |v| {
                    black_box(t.encode(&unique[v], false).expect("encode"));
                });
                rows.push(("both_unique".into(), stat, delta(before, counters(&t))));
            }

            // L1 under pressure: four times the variants' conversations at a
            // budget that holds half of what they retain, requested with a
            // skew (the hottest quarter of them gets half of the requests).
            // The hit rate reads the sampler's choice of victim; the time per
            // request, its cost. The same binary reads the same sequence.
            if wanted("pressure") {
                let set: Vec<String> = (0..4 * variants)
                    .map(|v| {
                        shape(
                            Family::detect(&specials),
                            10_000 + v as u64,
                            bytes_per_token,
                            tokens,
                            0.10,
                            1,
                        )
                        .request(0)
                    })
                    .collect();
                let whole = cached(&inner, false, true);
                for text in &set {
                    whole.encode(text, false).expect("encode");
                }
                let retained = whole.l1_cache_stats().map_or(0, |s| s.memory_bytes);
                let t = CachedTokenizer::new(
                    Arc::clone(&inner),
                    CacheConfig {
                        enable_l0: false,
                        enable_l1: true,
                        l1_max_memory: retained / 2,
                        ..CacheConfig::default()
                    },
                );
                let mut state: u64 = 0x2545_F491_4F6C_DD1D;
                let order: Vec<usize> = (0..10 * set.len())
                    .map(|_| {
                        state ^= state << 13;
                        state ^= state >> 7;
                        state ^= state << 17;
                        let u = (state >> 11) as f64 / (1u64 << 53) as f64;
                        ((u * u) * set.len() as f64) as usize
                    })
                    .collect();
                let (before, evictions_before) = (counters(&t), l1_evictions());
                let started = Instant::now();
                let stat = timed(order.len(), Duration::MAX, |i| {
                    black_box(t.encode(&set[order[i]], false).expect("encode"));
                });
                let total_ms = started.elapsed().as_secs_f64() * 1e3;
                let counts = delta(before, counters(&t));
                println!(
                    "{}",
                    json!({"kind":"pressure","model":name,"path":path,"tokens":measured_tokens,
                        "conversations":set.len(),"retained_bytes":retained,"budget_bytes":retained / 2,
                        "requests":order.len(),"l1_hits":counts[2],"l1_misses":counts[3],
                        "hit_rate":counts[2] as f64 / order.len() as f64,
                        "evictions":l1_evictions() - evictions_before,"total_ms":total_ms})
                );
                rows.push(("l1_pressure".into(), stat, counts));
            }

            // The steps a lookup is made of, on the same text.
            if wanted("components") {
                let text_bytes = text0.as_bytes();
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(boundaries_per_string(&text0, &specials));
                });
                rows.push(("scan_per_special_string".into(), stat, [0; 4]));
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(boundaries_one_pass(&text0, &automaton));
                });
                rows.push(("scan_one_pass".into(), stat, [0; 4]));
                let boundaries = boundaries_one_pass(&text0, &automaton);
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(prefix_digests(text_bytes, &boundaries));
                });
                rows.push(("hash_blake3_prefixes".into(), stat, [0; 4]));
                let stat = timed(usize::MAX, budget, |_| {
                    let mut h = DefaultHasher::new();
                    h.write(text_bytes);
                    black_box(h.finish());
                });
                rows.push(("hash_siphash_text".into(), stat, [0; 4]));
                let keys = foldhash::fast::RandomState::default();
                let stat = timed(usize::MAX, budget, |_| {
                    let mut h = keys.build_hasher();
                    h.write(text_bytes);
                    h.write_u8(0);
                    black_box(h.finish());
                });
                rows.push(("hash_foldhash_text".into(), stat, [0; 4]));
                let copy = text0.clone();
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(text_bytes == copy.as_bytes());
                });
                rows.push(("memcmp_text".into(), stat, [0; 4]));
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(reference.clone());
                });
                rows.push(("memcpy_ids".into(), stat, [0; 4]));
                let stat = timed(usize::MAX, budget, |_| {
                    black_box(text0.to_string());
                });
                rows.push(("memcpy_text".into(), stat, [0; 4]));
                for (label, sh) in [("encode_suffix_10", &tail10), ("encode_suffix_1", &tail1)] {
                    let suffix = sh.suffix(0);
                    let stat = timed(usize::MAX, budget, |_| {
                        black_box(inner.encode(&suffix, false).expect("encode"));
                    });
                    rows.push((label.into(), stat, [0; 4]));
                }
            }

            for (scenario, stat, counts) in rows {
                println!(
                    "{}",
                    json!({"kind":"row","model":name,"path":path,"tokens":measured_tokens,
                        "bytes":text0.len(),"scenario":scenario,"median_ms":stat.median_ms,
                        "min_ms":stat.min_ms,"n":stat.n,"ns_per_token":stat.median_ms*1e6/measured_tokens as f64,
                        "l0_hits":counts[0],"l0_misses":counts[1],"l1_hits":counts[2],"l1_misses":counts[3]})
                );
                table.push((
                    name.to_string(),
                    path.to_string(),
                    measured_tokens,
                    scenario,
                    stat.median_ms,
                ));
            }
        }

        if groups.iter().any(|g| g == "agent") {
            let agent = Agent {
                model: name,
                path,
                dir,
                inner: &inner,
                family: Family::detect(&specials),
                automaton: &automaton,
            };
            agent.run(&mut agent_table);
        }
    }

    println!(
        "\n{:<24} {:<8} {:>8} {:<26} {:>10}",
        "model", "path", "tokens", "scenario", "median ms"
    );
    for (model, path, tokens, scenario, ms) in &table {
        println!("{model:<24} {path:<8} {tokens:>8} {scenario:<26} {ms:>10.3}");
    }
    if !agent_table.is_empty() {
        println!(
            "\n{:<16} {:>2} {:<44} {:>7} {:>5} {:>9} {:>9} {:>9} {:>9} {:>7}",
            "model", "th", "row", "tokens", "n", "off p50", "off p99", "on p50", "on p99", "reused"
        );
        for line in &agent_table {
            println!("{line}");
        }
    }
}

/// The process-wide count of L1 evictions so far.
fn l1_evictions() -> u64 {
    llm_tokenizer::cache::cache_activity_stats()
        .iter()
        .find(|stats| stats.layer == "l1")
        .map_or(0, |stats| stats.evictions)
}

fn delta(before: [u64; 4], after: [u64; 4]) -> [u64; 4] {
    [
        after[0] - before[0],
        after[1] - before[1],
        after[2] - before[2],
        after[3] - before[3],
    ]
}

/// The boundary scan the cache did before the one-pass matcher: every special
/// string searched over the whole text on its own.
fn boundaries_per_string(text: &str, specials: &[String]) -> Vec<usize> {
    let mut boundaries = Vec::new();
    for token in specials {
        let mut start = 0;
        while let Some(pos) = text[start..].find(token.as_str()) {
            let boundary = start + pos + token.len();
            if boundary < text.len() {
                boundaries.push(boundary);
            }
            start = boundary;
        }
    }
    boundaries.sort_unstable();
    boundaries.dedup();
    boundaries
}

/// One pass over the text with every special string in one automaton,
/// leftmost-longest as the tokenizer's own added-token extraction matches.
fn boundaries_one_pass(text: &str, automaton: &AhoCorasick) -> Vec<usize> {
    automaton
        .find_iter(text)
        .map(|m| m.end())
        .filter(|&end| end < text.len())
        .collect()
}

/// What the `agent` group needs of one tokenizer.
struct Agent<'a> {
    model: &'a str,
    path: &'a str,
    dir: &'a str,
    inner: &'a Arc<dyn Tokenizer>,
    family: Family,
    automaton: &'a AhoCorasick,
}

/// A conversation rendered once: its text and where the history of each
/// request ends (after the task, then after every tool result).
struct Rendered {
    text: String,
    ends: Vec<usize>,
    generation: &'static str,
}

impl Rendered {
    fn new(family: &Family, messages: &[conversations::Message]) -> Self {
        let mut text = String::from(family.prelude());
        let mut ends = Vec::new();
        for message in messages {
            text.push_str(&family.turn(message.role, &message.text));
            if message.role == "user" || message.role == "tool" {
                ends.push(text.len());
            }
        }
        Self {
            text,
            ends,
            generation: family.generation(),
        }
    }

    /// The prompt of request `step`: the history up to it and the generation prompt.
    fn request(&self, step: usize) -> String {
        let mut text = String::with_capacity(self.ends[step] + self.generation.len());
        text.push_str(&self.text[..self.ends[step]]);
        text.push_str(self.generation);
        text
    }
}

fn env_list<T: std::str::FromStr>(name: &str, default: &str) -> Vec<T> {
    std::env::var(name)
        .unwrap_or_else(|_| default.into())
        .split(',')
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(|value| value.parse().ok().expect("a comma-separated list"))
        .collect()
}

/// The resident set of this process in bytes; 0 where the system does not tell.
fn resident_bytes() -> u64 {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|statm| statm.split_whitespace().nth(1)?.parse::<u64>().ok())
        .map_or(0, |pages| pages * 4096)
}

/// The process-wide L1 counters: hits, evictions, reused bytes.
fn l1_activity() -> [u64; 3] {
    llm_tokenizer::cache::cache_activity_stats()
        .iter()
        .find(|stats| stats.layer == "l1")
        .map_or([0; 3], |stats| {
            [stats.hits, stats.evictions, stats.reused_bytes]
        })
}

fn l1_only(inner: &Arc<dyn Tokenizer>, budget: usize) -> CachedTokenizer {
    CachedTokenizer::new(
        Arc::clone(inner),
        CacheConfig {
            enable_l0: false,
            enable_l1: true,
            l1_max_memory: budget,
            ..CacheConfig::default()
        },
    )
}

/// One encode, timed: its milliseconds and its result, which the caller
/// compares and drops outside the time.
fn timed_encode(tokenizer: &dyn Tokenizer, text: &str) -> (f64, Encoding) {
    let t0 = Instant::now();
    let encoding = tokenizer.encode(text, false).expect("encode");
    (t0.elapsed().as_secs_f64() * 1e3, encoding)
}

/// The median and the 99th percentile of the samples (the highest of a small set).
fn p50_p99(samples: &mut [f64]) -> (f64, f64) {
    if samples.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    samples.sort_by(f64::total_cmp);
    let at = |q: f64| samples[((samples.len() - 1) as f64 * q).ceil() as usize];
    (at(0.5), at(0.99))
}

/// The key of every prefix that ends at a boundary, as a lookup computes
/// them: each segment hashed once, each key the keyed digest of its segment
/// under the key before it.
fn prefix_digests(bytes: &[u8], boundaries: &[usize]) -> Vec<[u8; 32]> {
    let mut key = *blake3::hash(&[0u8]).as_bytes();
    let mut last = 0;
    let mut keys = Vec::with_capacity(boundaries.len());
    for &boundary in boundaries {
        key = *blake3::keyed_hash(&key, &bytes[last..boundary]).as_bytes();
        keys.push(key);
        last = boundary;
    }
    keys
}

impl Agent<'_> {
    fn run(&self, table: &mut Vec<String>) {
        let sizes: Vec<usize> = env_list("PREFIX_BENCH_AGENT_TOKENS", "50000,100000,200000,300000");
        let threads: Vec<usize> = env_list("PREFIX_BENCH_AGENT_THREADS", "1,8");
        let parts: Vec<String> = env_list("PREFIX_BENCH_AGENT_PARTS", "steps,replay");
        let sample = Rendered::new(&self.family, &conversations::conversation(0, 96 << 10));
        let bytes_per_token =
            sample.text.len() as f64 / ids(self.inner.as_ref(), &sample.text).len() as f64;
        println!(
            "{}",
            json!({"kind":"agent_corpus","model":self.model,"bytes_per_token":bytes_per_token})
        );
        let largest = sizes.iter().copied().max().unwrap_or(300_000);
        for &threads in &threads {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("thread pool");
            pool.install(|| {
                if parts.iter().any(|part| part == "steps") {
                    for &tokens in &sizes {
                        self.steps(table, threads, (tokens as f64 * bytes_per_token) as usize);
                    }
                }
                if parts.iter().any(|part| part == "replay") {
                    self.replay(table, threads, (largest as f64 * bytes_per_token) as usize);
                }
            });
        }
    }

    /// One line of the group: the samples without a cache beside the samples
    /// of the row, in milliseconds.
    #[expect(clippy::too_many_arguments, reason = "one table line")]
    fn row(
        &self,
        table: &mut Vec<String>,
        threads: usize,
        row: &str,
        tokens: usize,
        off: &mut [f64],
        on: &mut [f64],
        reused: f64,
    ) {
        let (off50, off99) = p50_p99(off);
        let (on50, on99) = p50_p99(on);
        let n = on.len().max(off.len());
        println!(
            "{}",
            json!({"kind":"agent","model":self.model,"path":self.path,"threads":threads,"row":row,
                "tokens":tokens,"n":n,"off_p50_ms":off50,"off_p99_ms":off99,"on_p50_ms":on50,
                "on_p99_ms":on99,"reused_fraction":reused})
        );
        table.push(format!(
            "{:<16} {threads:>2} {row:<44} {tokens:>7} {n:>5} {off50:>9.3} {off99:>9.3} {on50:>9.3} {on99:>9.3} {reused:>7.3}",
            self.model
        ));
    }

    /// The steps of one request of about `bytes` bytes on the current pool:
    /// the plain encode beside each way a lookup can go.
    fn steps(&self, table: &mut Vec<String>, threads: usize, bytes: usize) {
        let samples = env_list("PREFIX_BENCH_AGENT_SAMPLES", "9")
            .first()
            .copied()
            .unwrap_or(9usize);
        let own = Rendered::new(&self.family, &conversations::conversation(1, bytes));
        let other = Rendered::new(&self.family, &conversations::conversation(2, bytes));
        let last = own.ends.len() - 1;
        let request = own.request(last);
        let reference = ids(self.inner.as_ref(), &request);
        let tokens = reference.len();
        let fresh = || create_tokenizer(self.dir).expect("tokenizer loads");
        let plain = |tokenizer: &Arc<dyn Tokenizer>| {
            let (ms, encoding) = timed_encode(tokenizer.as_ref(), &request);
            assert_eq!(encoding.token_ids(), reference, "plain encode");
            ms
        };
        let mut warm: Vec<f64> = (0..samples).map(|_| plain(self.inner)).collect();
        let mut cold: Vec<f64> = (0..samples).map(|_| plain(&fresh())).collect();
        self.row(
            table,
            threads,
            "steps encode, piece cache cold",
            tokens,
            &mut cold,
            &mut [],
            f64::NAN,
        );

        // A row of the cache: each sample on a cache of its own that saw
        // `seen` (nothing for a miss), over a tokenizer that knows the text
        // or, for a cold piece cache, never saw it.
        let mut cached_row = |row: &str, cold_pieces: bool, seen: Option<&str>| {
            let mut on = Vec::with_capacity(samples);
            let before = l1_activity();
            for _ in 0..samples {
                let inner = if cold_pieces {
                    fresh()
                } else {
                    Arc::clone(self.inner)
                };
                let cache = l1_only(&inner, 1 << 30);
                if let Some(seen) = seen {
                    cache.encode(seen, false).expect("encode");
                }
                let (ms, encoding) = timed_encode(&cache, &request);
                assert_eq!(encoding.token_ids(), reference, "{row}");
                on.push(ms);
            }
            let reused = (l1_activity()[2] - before[2]) as f64 / (samples * request.len()) as f64;
            let off = if cold_pieces { &mut cold } else { &mut warm };
            self.row(table, threads, row, tokens, off, &mut on, reused);
        };
        cached_row(
            "steps next turn, previous turn cached",
            false,
            Some(&own.request(last - 1)),
        );
        cached_row(
            "steps next turn, previous turn missing",
            false,
            Some(&own.request(last - 2)),
        );
        cached_row(
            "steps next turn, shared system prompt alone",
            false,
            Some(&other.request(other.ends.len() - 1)),
        );
        cached_row("steps miss", false, None);
        cached_row("steps miss, piece cache cold", true, None);

        // What a lookup does before it can answer, on one thread whatever the pool.
        let clock = |f: &dyn Fn()| -> Vec<f64> {
            (0..samples)
                .map(|_| {
                    let t0 = Instant::now();
                    f();
                    t0.elapsed().as_secs_f64() * 1e3
                })
                .collect()
        };
        let boundaries = boundaries_one_pass(&request, self.automaton);
        let mut scan = clock(&|| {
            black_box(boundaries_one_pass(&request, self.automaton));
        });
        let mut hash = clock(&|| {
            black_box(prefix_digests(request.as_bytes(), &boundaries));
        });
        self.row(
            table,
            threads,
            "steps lookup: boundary scan",
            tokens,
            &mut warm,
            &mut scan,
            f64::NAN,
        );
        let row = format!("steps lookup: prefix hash, {} boundaries", boundaries.len());
        self.row(table, threads, &row, tokens, &mut warm, &mut hash, f64::NAN);
    }

    /// Interleaved conversations that grow to `bytes` bytes on the current
    /// pool: every request without a cache, then with L1 in each arm and
    /// budget, the cached ids compared with the uncached ones.
    fn replay(&self, table: &mut Vec<String>, threads: usize, bytes: usize) {
        let count = env_list("PREFIX_BENCH_AGENT_CONVERSATIONS", "16")
            .first()
            .copied()
            .unwrap_or(16usize);
        let budgets: Vec<usize> = env_list("PREFIX_BENCH_AGENT_BUDGETS_MIB", "50,1024,4096");
        let arms: Vec<String> = env_list("PREFIX_BENCH_AGENT_ARMS", "one,alternate,random");
        let set: Vec<Rendered> = (0..count)
            .map(|c| {
                Rendered::new(
                    &self.family,
                    &conversations::conversation(1000 + c as u64, bytes),
                )
            })
            .collect();

        // The requests in order: step by step, the conversations of a step in
        // a drawn order, each with the replica the `random` arm sends it to.
        let mut state: u64 = 0x2545_F491_4F6C_DD1D;
        let mut draw = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let steps = set.iter().map(|c| c.ends.len()).max().unwrap_or(0);
        let mut order: Vec<(usize, usize, usize)> = Vec::new();
        for step in 0..steps {
            let mut round: Vec<usize> = (0..count).filter(|&c| step < set[c].ends.len()).collect();
            for i in (1..round.len()).rev() {
                round.swap(i, (draw() % (i as u64 + 1)) as usize);
            }
            for c in round {
                order.push((c, step, (draw() >> 7) as usize % 2));
            }
        }

        // Without a cache: one pass that brings the piece cache to its steady
        // state, then the timed pass (tokens, bytes, milliseconds, digest of the ids).
        let keys = foldhash::fast::RandomState::default();
        let mut off: Vec<(usize, usize, f64, u64)> = Vec::with_capacity(order.len());
        for timed in [false, true] {
            for &(c, step, _) in &order {
                let request = set[c].request(step);
                let (ms, encoding) = timed_encode(self.inner.as_ref(), &request);
                if timed {
                    let ids = encoding.token_ids();
                    off.push((ids.len(), request.len(), ms, keys.hash_one(ids)));
                }
            }
        }

        for arm in &arms {
            for &budget in &budgets {
                let label = format!("replay {arm} {budget} MiB");
                let resident_before = resident_bytes();
                let caches: Vec<CachedTokenizer> = (0..if arm == "one" { 1 } else { 2 })
                    .map(|_| l1_only(self.inner, budget << 20))
                    .collect();
                let start = l1_activity();
                // Milliseconds and reused bytes of every request.
                let mut on: Vec<(f64, u64)> = Vec::with_capacity(order.len());
                for (at, &(c, step, drawn)) in order.iter().enumerate() {
                    let request = set[c].request(step);
                    let replica = match arm.as_str() {
                        "one" => 0,
                        "alternate" => (step + c) % 2,
                        _ => drawn,
                    };
                    let reused_before = l1_activity()[2];
                    let (ms, encoding) = timed_encode(&caches[replica], &request);
                    assert_eq!(
                        keys.hash_one(encoding.token_ids()),
                        off[at].3,
                        "{label}: the cached ids of request {at} are not the uncached ones"
                    );
                    on.push((ms, l1_activity()[2] - reused_before));
                }
                let end = l1_activity();
                let (entries, charged) = caches
                    .iter()
                    .filter_map(CachedTokenizer::l1_cache_stats)
                    .fold((0, 0), |(entries, charged), stats| {
                        (entries + stats.entries, charged + stats.memory_bytes)
                    });
                let resident_after = resident_bytes();
                drop(caches);
                let held = resident_after.saturating_sub(resident_bytes());
                let lookups = order.len() as f64;
                let input: usize = off.iter().map(|request| request.1).sum();
                let hit_rate = (end[0] - start[0]) as f64 / lookups;
                let evictions = (end[1] - start[1]) as f64 / lookups;
                let reused = (end[2] - start[2]) as f64 / input as f64;
                println!(
                    "{}",
                    json!({"kind":"agent_replay","model":self.model,"path":self.path,"threads":threads,
                        "arm":arm,"budget_mib":budget,"conversations":count,"requests":order.len(),
                        "hit_rate":hit_rate,"evictions_per_lookup":evictions,"reused_fraction":reused,
                        "entries":entries,"charged_bytes":charged,"resident_held_bytes":held,
                        "resident_growth_bytes":resident_after.saturating_sub(resident_before)})
                );
                table.push(format!(
                    "{:<16} {threads:>2} {label}: {} requests, hit rate {hit_rate:.3}, reused {reused:.3}, evictions a lookup {evictions:.2}, entries {entries}, charged {:.1} MiB, resident held {:.1} MiB",
                    self.model,
                    order.len(),
                    charged as f64 / 1048576.0,
                    held as f64 / 1048576.0,
                ));
                for (name, low, high) in [
                    ("under 50k", 0, 50_000),
                    ("50k to 100k", 50_000, 100_000),
                    ("100k to 200k", 100_000, 200_000),
                    ("200k and up", 200_000, usize::MAX),
                    ("all", 0, usize::MAX),
                ] {
                    let picked: Vec<usize> = (0..order.len())
                        .filter(|&at| (low..high).contains(&off[at].0))
                        .collect();
                    if picked.is_empty() {
                        continue;
                    }
                    let mut tokens: Vec<usize> = picked.iter().map(|&at| off[at].0).collect();
                    tokens.sort_unstable();
                    let mut off_ms: Vec<f64> = picked.iter().map(|&at| off[at].2).collect();
                    let mut on_ms: Vec<f64> = picked.iter().map(|&at| on[at].0).collect();
                    let reused = picked.iter().map(|&at| on[at].1).sum::<u64>() as f64
                        / picked.iter().map(|&at| off[at].1).sum::<usize>() as f64;
                    self.row(
                        table,
                        threads,
                        &format!("{label}, {name}"),
                        tokens[tokens.len() / 2],
                        &mut off_ms,
                        &mut on_ms,
                        reused,
                    );
                }
            }
        }
    }
}
