//! gigatoken-tok: the adapter of gigatoken 0.11.0, read as a Rust library (`gigatoken_rs`), without its Python wrapper.
//!
//! Encode is the call behind the Python `Tokenizer.encode`: one document, on the calling thread, through the one
//! encoder object whose pretoken cache persists across calls (`encode_with_added_tokens_flat` for byte-level BPE,
//! `encode_raw_cb` with one `EncodeState` for SentencePiece-style BPE). Those calls take the encoder mutably, so the
//! adapter holds it behind a mutex: threads that share the tokenizer encode one at a time. Nothing on that path
//! starts a thread.
//!
//! The batch call is the library's public one (`encode_docs_ragged`, `sp_encode_docs_ragged`), which fans out over
//! rayon's global pool; its sequential forms are private to the crate. The adapter builds that pool with one thread
//! on the first batch call, so a batch runs on one worker thread (which inherits the affinity of the process) while
//! the calling thread waits. A batch of one chunk (under 1 MiB of text) is encoded on the calling thread.
//!
//! What the library does not have, and the adapter does not supply: a post-processor (`encode` with special tokens
//! added is an error here), an incremental decoder (the streamer is an error), token strings in the tokenizer.json
//! spelling (the vocabulary is raw bytes). Decode is the library's (`decode`: the tokens' bytes, read lossily); it has
//! no option that skips special tokens, so the adapter drops the ids that the tokenizer files mark `special` first.
#![allow(clippy::expect_used)]

#[path = "../../cells.rs"]
mod cells;

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, OnceLock},
};

use cells::{Streamer, Tok};
use gigatoken_rs::{
    encode_docs_ragged,
    load_tokenizer::{
        hf::{load_hf_slice, HfTokenizer},
        tiktoken::load_tiktoken,
    },
    pretokenize::PretokenizerType,
    sp_encode_docs_ragged, EncodeState, Tokenizer, WorkerPool,
};
use serde_json::{json, Value};

enum Inner {
    /// Byte-level BPE (tokenizer.json without `byte_fallback`, or a tiktoken ranks file).
    Bpe {
        tok: Mutex<Tokenizer>,
        /// The batch call forks its workers from the tokenizer on first use and keeps them here.
        pool: WorkerPool,
    },
    /// SentencePiece-style BPE (tokenizer.json with `byte_fallback`).
    Sp {
        model: Sp,
        state: Mutex<EncodeState>,
    },
}

/// The library's SentencePiece-style model. Its type (`SentencePieceBPE`) has no public path, so the calls on it are
/// closures made where the loader hands the model over: one indirect call per operation.
struct Sp {
    encode: Box<dyn Fn(&mut EncodeState, &str, &mut Vec<u32>) + Send + Sync>,
    batch: Box<dyn Fn(&[&str]) -> (Vec<u32>, Vec<i64>) + Send + Sync>,
    decode: Box<dyn Fn(&[u32]) -> Vec<u8> + Send + Sync>,
    vocab: Box<dyn Fn(&mut dyn FnMut(u32, &[u8])) + Send + Sync>,
    vocab_size: usize,
}

/// rayon's global pool with one thread, built before the first batch call (see the module text).
fn one_rayon_thread() -> Result<(), String> {
    static BUILT: OnceLock<Result<(), String>> = OnceLock::new();
    BUILT
        .get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build_global()
                .map_err(|e| format!("rayon global pool: {e}"))
        })
        .clone()
}

/// What the cells ask about the vocabulary, built on the first such call so that the load time and the resident set
/// after the load are the library's own.
struct Meta {
    /// The bytes of every id; empty where the vocabulary has no token.
    tokens: Vec<Vec<u8>>,
    ids: HashMap<Vec<u8>, u32>,
    /// The added tokens of the tokenizer files: content, id, and the `special` flag.
    added: Vec<(String, u32, bool)>,
    special: Vec<bool>,
}

struct Giga {
    inner: Inner,
    kind: String,
    /// The file the added tokens are read from, and whether it is a `tokenizer_config.json`.
    added_from: (PathBuf, bool),
    meta: OnceLock<Meta>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    // a panic inside an encode poisons the mutex; the cells that count panics go on with the same object
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn read_added(from: &(PathBuf, bool)) -> Vec<(String, u32, bool)> {
    let v: Value = std::fs::read_to_string(&from.0)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(Value::Null);
    let mut out = Vec::new();
    let special = |e: &Value| e.get("special").and_then(Value::as_bool).unwrap_or(false);
    if from.1 {
        if let Some(map) = v.get("added_tokens_decoder").and_then(Value::as_object) {
            for (id, e) in map {
                if let (Ok(id), Some(c)) =
                    (id.parse::<u32>(), e.get("content").and_then(Value::as_str))
                {
                    out.push((c.to_string(), id, special(e)));
                }
            }
        }
    } else if let Some(list) = v.get("added_tokens").and_then(Value::as_array) {
        for e in list {
            if let (Some(id), Some(c)) = (
                e.get("id").and_then(Value::as_u64),
                e.get("content").and_then(Value::as_str),
            ) {
                out.push((c.to_string(), id as u32, special(e)));
            }
        }
    }
    out.sort_by_key(|(_, id, _)| *id);
    out
}

impl Giga {
    fn meta(&self) -> &Meta {
        self.meta.get_or_init(|| {
            let n = self.vocab_size();
            let mut tokens: Vec<Vec<u8>> = vec![Vec::new(); n];
            let mut put = |id: u32, bytes: &[u8]| {
                if let Some(slot) = tokens.get_mut(id as usize) {
                    *slot = bytes.to_vec();
                }
            };
            match &self.inner {
                Inner::Bpe { tok, .. } => lock(tok).vocab_entries().for_each(|(id, b)| put(id, b)),
                Inner::Sp { model, .. } => (model.vocab)(&mut put),
            }
            let mut ids = HashMap::with_capacity(n);
            for (id, bytes) in tokens.iter().enumerate() {
                if !bytes.is_empty() {
                    ids.entry(bytes.clone()).or_insert(id as u32);
                }
            }
            let added = read_added(&self.added_from);
            let mut special = vec![false; n];
            for (content, id, sp) in &added {
                if let Some(slot) = special.get_mut(*id as usize) {
                    *slot = *sp;
                }
                // an added token's content names its own id, also where a vocabulary entry has the same bytes
                ids.insert(content.as_bytes().to_vec(), *id);
            }
            Meta {
                tokens,
                ids,
                added,
                special,
            }
        })
    }
}

struct NoStream;

impl Streamer for NoStream {
    fn step(&mut self, _id: u32, _out: &mut String) -> Result<bool, String> {
        Err("unsupported: gigatoken has no incremental decoder".to_string())
    }
    fn finish(&mut self, _out: &mut String) -> Result<(), String> {
        Err("unsupported: gigatoken has no incremental decoder".to_string())
    }
}

const NO_POST: &str =
    "unsupported: gigatoken has no post-processor (encode that adds special tokens)";

impl Tok for Giga {
    fn backend(&self) -> String {
        format!(
            "gigatoken 0.11.0 {} (single-document encode, one encoder behind a mutex, pretoken cache kept across calls)",
            self.kind
        )
    }
    fn encode(&self, text: &str, special: bool) -> Result<Vec<u32>, String> {
        // the reservation of the library's own sequential batch call: a quarter of the bytes
        let mut out = Vec::with_capacity(text.len() / 4 + 16);
        self.encode_into(text, special, &mut out)?;
        Ok(out)
    }
    fn encode_into(&self, text: &str, special: bool, out: &mut Vec<u32>) -> Result<(), String> {
        if special {
            return Err(NO_POST.to_string());
        }
        match &self.inner {
            Inner::Bpe { tok, .. } => lock(tok).encode_with_added_tokens_flat(text.as_bytes(), out),
            Inner::Sp { model, state } => (model.encode)(&mut lock(state), text, out),
        }
        Ok(())
    }
    fn decode(&self, ids: &[u32], skip: bool) -> Result<String, String> {
        let n = self.vocab_size();
        if let Some(bad) = ids.iter().find(|&&id| id as usize >= n) {
            return Err(format!("id {bad} is outside the vocabulary of {n}"));
        }
        let special = if skip {
            Some(&self.meta().special)
        } else {
            None
        };
        let kept = ids
            .iter()
            .copied()
            .filter(|&id| special.is_none_or(|s| !s[id as usize]));
        let bytes: Vec<u8> = match &self.inner {
            Inner::Bpe { tok, .. } => {
                // the library's token id type has no public path either
                let kept: Vec<_> = kept.map(Into::into).collect();
                lock(tok).decode(kept.as_slice()).collect()
            }
            Inner::Sp { model, .. } => (model.decode)(&kept.collect::<Vec<u32>>()),
        };
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
    fn stream<'a>(&'a self, _skip: bool) -> Box<dyn Streamer + 'a> {
        Box::new(NoStream)
    }
    fn vocab_size(&self) -> usize {
        match &self.inner {
            Inner::Bpe { tok, .. } => lock(tok).vocab_size(),
            Inner::Sp { model, .. } => model.vocab_size,
        }
    }
    /// The token's bytes read lossily: the library keeps no token strings.
    fn id_to_token(&self, id: u32) -> Option<String> {
        self.meta()
            .tokens
            .get(id as usize)
            .filter(|b| !b.is_empty())
            .map(|b| String::from_utf8_lossy(b).into_owned())
    }
    /// By the token's bytes (` hello`, not the tokenizer.json spelling `Ġhello`).
    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.meta().ids.get(token.as_bytes()).copied()
    }
    fn is_special(&self, id: u32) -> Option<bool> {
        Some(
            self.meta()
                .special
                .get(id as usize)
                .copied()
                .unwrap_or(false),
        )
    }
    fn encode_batch(&self, texts: &[&str], special: bool) -> Option<Result<Vec<Vec<u32>>, String>> {
        if special {
            return Some(Err(NO_POST.to_string()));
        }
        if let Err(e) = one_rayon_thread() {
            return Some(Err(e));
        }
        let (flat, lens) = match &self.inner {
            Inner::Bpe { tok, pool } => {
                let docs: Vec<&[u8]> = texts.iter().map(|t| t.as_bytes()).collect();
                encode_docs_ragged(pool, &lock(tok), &docs)
            }
            Inner::Sp { model, .. } => (model.batch)(texts),
        };
        let mut rows = Vec::with_capacity(lens.len());
        let mut at = 0usize;
        for len in lens {
            let end = at + len as usize;
            rows.push(flat[at..end].to_vec());
            at = end;
        }
        Some(Ok(rows))
    }
    fn eos_ids(&self) -> Vec<u32> {
        Vec::new()
    }
    fn specials(&self) -> Value {
        let m = self.meta();
        json!({"added_tokens": m.added.len(), "special": m.added.iter().filter(|a| a.2).count()})
    }
    fn added_tokens(&self) -> Vec<String> {
        self.meta().added.iter().map(|a| a.0.clone()).collect()
    }
    fn byte_token_id(&self, byte: u8) -> Option<u32> {
        self.meta()
            .ids
            .get([byte].as_slice())
            .copied()
            .or_else(|| cells::byte_token_id_default(self, byte))
    }
}

/// The tiktoken ranks file of a directory without a tokenizer.json, where `tokenizer_config.json` names the one line
/// the library's Python loader registers (`gigatoken/_load/hf.py`: class `TikTokenTokenizer` of the module
/// `tokenization_kimi` or `tokenization_moonshot`, the `kimi` pretokenizer, the config's added tokens as specials).
fn load_ranks(dir: &Path) -> Result<Giga, String> {
    let config_path = dir.join("tokenizer_config.json");
    let config: Value = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("no tokenizer.json, and {}: {e}", config_path.display()))
        .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))?;
    let class = config.get("tokenizer_class").and_then(Value::as_str);
    let module = config
        .pointer("/auto_map/AutoTokenizer")
        .and_then(|e| match e {
            Value::Array(list) => list.iter().find_map(Value::as_str),
            other => other.as_str(),
        })
        .and_then(|e| e.split('.').next());
    let registered = class == Some("TikTokenTokenizer")
        && module.is_none_or(|m| m == "tokenization_kimi" || m == "tokenization_moonshot");
    if !registered {
        return Err(format!(
            "no tokenizer.json, and tokenizer_config.json names no tokenizer line gigatoken registers (class {class:?}, module {module:?})"
        ));
    }
    let added_from = (config_path, true);
    let specials = read_added(&added_from)
        .into_iter()
        .map(|(content, id, _)| (content, id))
        .collect();
    let tok = load_tiktoken(dir.join("tiktoken.model"), PretokenizerType::Kimi, specials)
        .map_err(|e| format!("{e:#}"))?;
    Ok(Giga {
        inner: Inner::Bpe {
            tok: Mutex::new(tok),
            pool: WorkerPool::new(),
        },
        kind: "tiktoken.model ranks, pretokenizer Kimi".to_string(),
        added_from,
        meta: OnceLock::new(),
    })
}

/// `tokenizer.json` of the directory (or `--file <name>`), else its `tiktoken.model`; local files only.
fn factory(dir: &Path, flags: &HashMap<String, String>) -> Result<Box<dyn Tok>, String> {
    let file = match flags.get("file") {
        Some(f) => dir.join(f),
        None => dir.join("tokenizer.json"),
    };
    if !file.exists() && !flags.contains_key("file") && dir.join("tiktoken.model").exists() {
        return load_ranks(dir).map(|g| Box::new(g) as Box<dyn Tok>);
    }
    let data = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let (inner, kind) = match load_hf_slice(&data).map_err(|e| format!("{e:#}"))? {
        HfTokenizer::Bpe(tok) => {
            let kind = format!("byte-level BPE, pretokenizer {:?}", tok.pretokenizer_type());
            (
                Inner::Bpe {
                    tok: Mutex::new(tok),
                    pool: WorkerPool::new(),
                },
                kind,
            )
        }
        HfTokenizer::SentencePiece(model) => {
            let state = Mutex::new(EncodeState::with_budget(model.max_cache_bytes()));
            let vocab_size = model.vocab_size();
            let model = Arc::new(model);
            let (m1, m2, m3, m4) = (model.clone(), model.clone(), model.clone(), model);
            let sp = Sp {
                encode: Box::new(move |state, text, out| {
                    m1.encode_raw_cb(state, text, &mut |tokens| {
                        out.extend(tokens.iter().map(|&t| u32::from(t)));
                    });
                }),
                batch: Box::new(move |texts| sp_encode_docs_ragged(&m2, texts)),
                decode: Box::new(move |ids| {
                    let ids: Vec<_> = ids.iter().map(|&id| id.into()).collect();
                    m3.decode(ids.as_slice())
                }),
                vocab: Box::new(move |f| m4.vocab_entries().for_each(|(id, b)| f(id, b))),
                vocab_size,
            };
            (
                Inner::Sp { model: sp, state },
                "SentencePiece-style BPE with byte fallback".to_string(),
            )
        }
    };
    drop(data);
    Ok(Box::new(Giga {
        inner,
        kind,
        added_from: (file, false),
        meta: OnceLock::new(),
    }))
}

fn main() {
    cells::run(factory, "gigatoken-tok");
}
