use std::{
    cell::Cell,
    collections::{hash_map::Entry, HashMap, HashSet, VecDeque},
    hash::Hash,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock, PoisonError,
    },
    time::Duration,
};

use bytes::Bytes;
use llm_tokenizer::traits::Tokenizer;
use serde_json::{json, Value};
use smg_grpc_client::common_proto::GetTokenizerChunk;

use crate::{
    config::{Config, SchedulerWire},
    engine::ErrorCause,
};

pub const ALL: &str = "all";

#[derive(Clone, Debug, PartialEq)]
pub enum MatchedStop {
    Token(u32),
    Text(String),
}

impl MatchedStop {
    pub fn to_json(&self) -> Value {
        match self {
            Self::Token(id) => json!(id),
            Self::Text(text) => json!(text),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub output_ids: Vec<u32>,
    pub output_text: Option<Vec<String>>,
    pub finish_reason: String,
    pub matched_stop: Option<MatchedStop>,
    pub cached_tokens: u32,
    pub prompt_tokens: Option<u32>,
    /// Completion tokens reported, as an engine counted them (one more than the output where it
    /// took a matched stop token off). Unset: the output's own count.
    pub completion_tokens: Option<u32>,
    pub logprobs: Option<Vec<f32>>,
    pub sampled_logprobs: bool,
    /// The request must ask for logprobs too, since the engine computes the row only then, or it is
    /// refused.
    pub token_id_logprobs: Option<Vec<f32>>,
    pub stall: Duration,
    pub delay: Duration,
    pub chunk_tokens: usize,
    pub chunks: Option<Vec<usize>>,
    pub status: Option<Refusal>,
    pub error: Option<ErrorCause>,
    pub(crate) recorded_wire: Option<SchedulerWire>,
    pub(crate) recorded_complete: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub code: i32,
    pub message: String,
    pub trailers: Vec<(String, String)>,
}

impl Refusal {
    pub(crate) fn status(&self) -> tonic::Status {
        let mut status = tonic::Status::new(tonic::Code::from(self.code), self.message.clone());
        for (name, value) in &self.trailers {
            if let (Ok(name), Ok(value)) = (
                tonic::metadata::AsciiMetadataKey::from_bytes(name.as_bytes()),
                value.parse::<tonic::metadata::AsciiMetadataValue>(),
            ) {
                status.metadata_mut().insert(name, value);
            }
        }
        status
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub ids: Vec<u32>,
    pub pieces: Vec<String>,
    pub logprobs: Vec<f32>,
    pub last: bool,
}

impl Frame {
    pub fn text(&self) -> String {
        self.pieces.concat()
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TopAlternatives {
    pub ids: Vec<u32>,
    pub values: Vec<f32>,
}

/// Keyed by value, not by position: a repeated entry reads the same alternatives wherever it
/// stands, so a streamed chunk reads as the whole answer does.
pub(crate) struct TopTable<T> {
    k: usize,
    looked: usize,
    first: Option<HashMap<T, usize>>,
    picked: HashMap<T, Vec<T>>,
}

impl<T: Clone + Eq + Hash> TopTable<T> {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            looked: 0,
            first: None,
            picked: HashMap::new(),
        }
    }

    fn top(&mut self, pool: &[T], sampled: &T, logprob: f32) -> (Vec<T>, Vec<f32>) {
        if self.k == 1 {
            return (vec![sampled.clone()], vec![logprob]);
        }
        if self.first.is_none() && self.looked > pool.len() {
            let mut first = HashMap::new();
            for (at, entry) in pool.iter().enumerate() {
                if !first.contains_key(entry) {
                    first.insert(entry.clone(), at);
                }
            }
            self.first = Some(first);
        }
        let picked = match &self.first {
            None => {
                let at = pool.iter().position(|entry| entry == sampled);
                let (picked, walked) = self.walk(pool, sampled, at.map_or(0, |at| at + 1));
                self.looked += at.map_or(pool.len(), |at| at + 1) + walked;
                picked
            }
            Some(first) => match self.picked.get(sampled) {
                Some(picked) => picked.clone(),
                None => {
                    let start = first.get(sampled).map_or(0, |at| at + 1);
                    let (picked, _) = self.walk(pool, sampled, start);
                    self.picked.insert(sampled.clone(), picked.clone());
                    picked
                }
            },
        };
        let values = (0..picked.len())
            .map(|rank| logprob - 0.5 * rank as f32)
            .collect();
        (picked, values)
    }

    fn walk(&self, pool: &[T], sampled: &T, start: usize) -> (Vec<T>, usize) {
        let mut picked = vec![sampled.clone()];
        let mut looked = 0;
        for other in pool.iter().cycle().skip(start).take(pool.len()) {
            if picked.len() == self.k {
                break;
            }
            looked += 1;
            if !picked.contains(other) {
                picked.push(other.clone());
            }
        }
        (picked, looked)
    }
}

pub struct Scripted {
    pub key: Option<String>,
    pub prompt_contains: Option<String>,
    pub answer: Answer,
}

impl Answer {
    pub(crate) fn stall_of(answers: &[Answer]) -> Duration {
        answers
            .iter()
            .map(|answer| answer.stall)
            .max()
            .unwrap_or_default()
    }

    pub fn parse(value: &Value) -> Result<Scripted, String> {
        let object = value.as_object().ok_or("an answer is a JSON object")?;
        let known = [
            "key",
            "input_ids",
            "prompt_contains",
            "output_ids",
            "output_text",
            "finish_reason",
            "matched_stop",
            "cached_tokens",
            "prompt_tokens",
            "completion_tokens",
            "logprobs",
            "token_id_logprobs",
            "stall_ms",
            "delay_ms",
            "chunk_tokens",
            "chunks",
            "status",
            "error",
            "recorded",
        ];
        if let Some(unknown) = object.keys().find(|k| !known.contains(&k.as_str())) {
            return Err(format!("unknown field {unknown:?}"));
        }
        let ids = |name: &str| -> Result<Option<Vec<u32>>, String> {
            match object.get(name) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Array(items)) => items
                    .iter()
                    .map(|item| {
                        item.as_u64()
                            .and_then(|id| u32::try_from(id).ok())
                            .ok_or_else(|| format!("{name}: {item} is not a token id"))
                    })
                    .collect::<Result<Vec<u32>, String>>()
                    .map(Some),
                Some(other) => Err(format!("{name}: expected an array, got {other}")),
            }
        };
        let key = match (object.get("key"), ids("input_ids")?) {
            (Some(_), Some(_)) => return Err("key and input_ids exclude each other".to_string()),
            (Some(Value::String(key)), None) => Some(key.clone()),
            (Some(other), None) => return Err(format!("key: expected a string, got {other}")),
            (None, Some(input_ids)) => Some(script_key(&input_ids)),
            (None, None) => None,
        };
        let key = match (key, object.get("recorded").and_then(|r| r.get("asked"))) {
            (Some(key), Some(asked)) if !asked.is_null() => Some(asked_key(&key, ask_fold(asked))),
            (key, _) => key,
        };
        let recorded_wire = match object.get("recorded").and_then(|r| r.get("wire")) {
            None | Some(Value::Null) => None,
            Some(Value::String(wire)) => Some(
                wire.parse::<SchedulerWire>()
                    .map_err(|_| format!("recorded.wire: {wire:?} is no gRPC wire"))?,
            ),
            Some(other) => return Err(format!("recorded.wire: expected a string, got {other}")),
        };
        let recorded_complete = object
            .get("recorded")
            .and_then(|r| r.get("complete_ids"))
            .is_some_and(Value::is_u64);
        let prompt_contains = match object.get("prompt_contains") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) if text.is_empty() => {
                return Err("prompt_contains: every prompt holds an empty text".to_string())
            }
            Some(Value::String(text)) => Some(text.clone()),
            Some(other) => return Err(format!("prompt_contains: expected a string, got {other}")),
        };
        if key.is_some() && prompt_contains.is_some() {
            return Err("prompt_contains and a prompt key exclude each other".to_string());
        }
        let output_ids = ids("output_ids")?.unwrap_or_default();
        let output_text = match object.get("output_text") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) if text.is_empty() && output_ids.is_empty() => {
                Some(Vec::new())
            }
            Some(Value::String(text)) => Some(vec![text.clone()]),
            Some(Value::Array(pieces)) => Some(
                pieces
                    .iter()
                    .map(|piece| {
                        piece
                            .as_str()
                            .map(str::to_string)
                            .ok_or_else(|| format!("output_text: {piece} is not a string"))
                    })
                    .collect::<Result<Vec<String>, String>>()?,
            ),
            Some(other) => {
                return Err(format!(
                    "output_text: expected a string or an array of strings, got {other}"
                ))
            }
        };
        let error = match object.get("error") {
            None | Some(Value::Null) => None,
            Some(value) => Some(parse_error(value)?),
        };
        if output_ids.is_empty() && output_text.is_none() && error.is_none() {
            return Err("an answer needs output_ids or output_text".to_string());
        }
        if let Some(pieces) = &output_text {
            if !output_ids.is_empty() && pieces.len() != 1 && pieces.len() != output_ids.len() {
                return Err(format!(
                    "output_text has {} pieces for {} output ids: one per id, or one string",
                    pieces.len(),
                    output_ids.len()
                ));
            }
        }
        let finish_reason = match object.get("finish_reason") {
            None | Some(Value::Null)
                if error.is_some() || object.get("status").is_some_and(|s| !s.is_null()) =>
            {
                "error".to_string()
            }
            None | Some(Value::Null) => "stop".to_string(),
            Some(Value::String(reason)) => reason.clone(),
            Some(other) => return Err(format!("finish_reason: expected a string, got {other}")),
        };
        let matched_stop = match object.get("matched_stop") {
            None | Some(Value::Null) => None,
            Some(Value::String(text)) => Some(MatchedStop::Text(text.clone())),
            Some(Value::Number(id)) => Some(MatchedStop::Token(
                id.as_u64()
                    .and_then(|id| u32::try_from(id).ok())
                    .ok_or_else(|| format!("matched_stop: {id} is not a token id"))?,
            )),
            Some(other) => {
                return Err(format!(
                    "matched_stop: expected a token id or a string, got {other}"
                ))
            }
        };
        let count = |name: &str| -> Result<Option<u64>, String> {
            match object.get(name) {
                None | Some(Value::Null) => Ok(None),
                Some(value) => value
                    .as_u64()
                    .map(Some)
                    .ok_or_else(|| format!("{name}: expected a count, got {value}")),
            }
        };
        let to_u32 = |name: &str, value: u64| -> Result<u32, String> {
            u32::try_from(value).map_err(|_| format!("{name}: {value} is out of range"))
        };
        let cached_tokens = count("cached_tokens")?
            .map(|n| to_u32("cached_tokens", n))
            .transpose()?
            .unwrap_or(0);
        let prompt_tokens = count("prompt_tokens")?
            .map(|n| to_u32("prompt_tokens", n))
            .transpose()?;
        let completion_tokens = count("completion_tokens")?
            .map(|n| to_u32("completion_tokens", n))
            .transpose()?;
        let mut sampled_logprobs = false;
        let logprobs = match object.get("logprobs") {
            None | Some(Value::Null) => None,
            Some(Value::String(mode)) if mode == "sampled" => {
                sampled_logprobs = true;
                None
            }
            Some(Value::Array(values)) => {
                let logprobs = values
                    .iter()
                    .map(|value| {
                        logprob(value).ok_or_else(|| format!("logprobs: {value} is not a number"))
                    })
                    .collect::<Result<Vec<f32>, String>>()?;
                let units = if output_ids.is_empty() {
                    output_text.as_ref().map_or(0, Vec::len)
                } else {
                    output_ids.len()
                };
                if logprobs.len() != units {
                    return Err(format!(
                        "logprobs has {} values for {units} output tokens",
                        logprobs.len()
                    ));
                }
                Some(logprobs)
            }
            Some(other) => {
                return Err(format!(
                    "logprobs: expected an array or \"sampled\", got {other}"
                ))
            }
        };
        let token_id_logprobs = match object.get("token_id_logprobs") {
            None | Some(Value::Null) => None,
            Some(Value::Array(values)) => Some(
                values
                    .iter()
                    .map(|value| {
                        logprob(value)
                            .ok_or_else(|| format!("token_id_logprobs: {value} is not a number"))
                    })
                    .collect::<Result<Vec<f32>, String>>()?,
            ),
            Some(other) => {
                return Err(format!("token_id_logprobs: expected an array, got {other}"))
            }
        };
        let stall = Duration::from_millis(count("stall_ms")?.unwrap_or(0));
        let delay = Duration::from_millis(count("delay_ms")?.unwrap_or(0));
        let chunk_tokens = match count("chunk_tokens")? {
            None => 1,
            Some(0) => return Err("chunk_tokens must be at least 1".to_string()),
            Some(n) => {
                usize::try_from(n).map_err(|_| format!("chunk_tokens: {n} is out of range"))?
            }
        };
        let units = if output_ids.is_empty() {
            output_text.as_ref().map_or(0, Vec::len)
        } else {
            output_ids.len()
        };
        let chunks = match object.get("chunks") {
            None | Some(Value::Null) => None,
            Some(Value::Array(sizes)) => {
                let sizes = sizes
                    .iter()
                    .map(|size| {
                        size.as_u64()
                            .and_then(|size| usize::try_from(size).ok())
                            .ok_or_else(|| format!("chunks: {size} is not a count"))
                    })
                    .collect::<Result<Vec<usize>, String>>()?;
                if total(&sizes) != Some(units) && total(&sizes) != Some(0) {
                    return Err(format!(
                        "chunks add up to {} for {units} output tokens",
                        total(&sizes).map_or_else(
                            || "more than a count holds".to_string(),
                            |n| n.to_string()
                        )
                    ));
                }
                Some(sizes)
            }
            Some(other) => return Err(format!("chunks: expected an array, got {other}")),
        };
        let status = match object.get("status") {
            None | Some(Value::Null) => None,
            Some(status) => Some(Refusal {
                // The code of a failure: 0 is OK, which ends no call ahead
                // of its answer, and a number past 16 names no code.
                code: status
                    .get("code")
                    .and_then(Value::as_i64)
                    .filter(|code| (1..=16).contains(code))
                    .and_then(|code| i32::try_from(code).ok())
                    .ok_or(
                        "status: expected {\"code\": <the gRPC code of a failure, 1 to 16>, \
                         \"message\": ...}",
                    )?,
                message: status
                    .get("message")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                trailers: match status.get("trailers") {
                    None | Some(Value::Null) => Vec::new(),
                    Some(Value::Object(trailers)) => trailers
                        .iter()
                        .map(|(name, value)| {
                            let text = value.as_str().filter(|text| {
                                tonic::metadata::AsciiMetadataKey::from_bytes(name.as_bytes())
                                    .is_ok()
                                    && text.parse::<tonic::metadata::AsciiMetadataValue>().is_ok()
                            });
                            text.map(|text| (name.clone(), text.to_string()))
                                .ok_or_else(|| {
                                    format!("status: {name}: {value} is not a gRPC trailer")
                                })
                        })
                        .collect::<Result<Vec<(String, String)>, String>>()?,
                    Some(other) => {
                        return Err(format!("status: trailers: expected an object, got {other}"))
                    }
                },
            }),
        };
        if error.is_some() {
            if finish_reason != "error" {
                return Err(format!(
                    "error requires finish_reason \"error\", got {finish_reason:?}"
                ));
            }
            if status.is_some() {
                return Err("status and error exclude each other".to_string());
            }
            if matched_stop.is_some() {
                return Err("matched_stop and error exclude each other".to_string());
            }
            if token_id_logprobs.is_some() {
                return Err("token_id_logprobs and error exclude each other".to_string());
            }
            if object.get("recorded").is_some_and(|v| !v.is_null()) {
                return Err("recorded and error exclude each other".to_string());
            }
        }
        Ok(Scripted {
            key,
            prompt_contains,
            answer: Answer {
                output_ids,
                output_text,
                finish_reason,
                matched_stop,
                cached_tokens,
                prompt_tokens,
                completion_tokens,
                logprobs,
                sampled_logprobs,
                token_id_logprobs,
                stall,
                delay,
                chunk_tokens,
                chunks,
                status,
                error,
                recorded_wire,
                recorded_complete,
            },
        })
    }

    pub fn encoded_with(mut self, tokenizer: &dyn Tokenizer) -> Result<Self, String> {
        if !self.output_ids.is_empty() {
            self.synthesize_logprobs();
            return Ok(self);
        }
        let Some(pieces) = &self.output_text else {
            return Ok(self);
        };
        let text = pieces.concat();
        let encoding = tokenizer
            .encode(&text, false)
            .map_err(|e| format!("encoding the scripted text: {e}"))?;
        self.output_ids = encoding.token_ids().to_vec();
        self.synthesize_logprobs();
        // Per-piece logprobs align with the ids only when the pieces were tokens, which the encode
        // does not promise.
        if let Some(logprobs) = &self.logprobs {
            if logprobs.len() != self.output_ids.len() {
                return Err(format!(
                    "{} logprobs for {} encoded ids: give output_ids with logprobs on a token wire",
                    logprobs.len(),
                    self.output_ids.len()
                ));
            }
        }
        Ok(self)
    }

    pub fn cut_to(mut self, max_new_tokens: Option<u32>) -> Self {
        let Some(limit) = max_new_tokens else {
            return self;
        };
        let limit = usize::try_from(limit).unwrap_or(usize::MAX);
        let units = if self.output_ids.is_empty() {
            self.output_text.as_ref().map_or(0, Vec::len)
        } else {
            self.output_ids.len()
        };
        if units <= limit {
            return self;
        }
        self.output_ids.truncate(limit);
        match &mut self.output_text {
            Some(pieces) if pieces.len() == units => pieces.truncate(limit),
            _ => self.output_text = None,
        }
        match &mut self.logprobs {
            Some(logprobs) if logprobs.len() == units => logprobs.truncate(limit),
            _ => self.logprobs = None,
        }
        self.finish_reason = "length".to_string();
        self.matched_stop = None;
        self.error = None;
        self.chunks = None;
        self.completion_tokens = None;
        self
    }

    pub fn http_cut_refusal(&self, max_new_tokens: Option<u32>) -> Option<String> {
        let limit = usize::try_from(max_new_tokens?).unwrap_or(usize::MAX);
        let ids = self.output_ids.len();
        if limit == 0 || limit >= ids {
            return None;
        }
        let pieces = self.output_text.as_deref()?;
        if pieces.len() == ids || pieces.iter().all(String::is_empty) {
            return None;
        }
        let noun = if pieces.len() == 1 { "piece" } else { "pieces" };
        Some(format!(
            "output_text is {} {noun} for {ids} output_ids; token limit {limit} cuts inside it and an HTTP worker has no tokenizer: give one piece per id",
            pieces.len(),
        ))
    }

    pub(crate) fn counted_on(mut self, wire: SchedulerWire) -> Self {
        if self.recorded_wire.is_some_and(|recorded| recorded != wire) {
            let carried = u32::try_from(self.output_ids.len()).unwrap_or(u32::MAX);
            self.completion_tokens = self.completion_tokens.map(|stated| stated.max(carried));
        }
        self
    }

    pub(crate) fn left_open(&self) -> bool {
        self.status.is_some() && self.finish_reason == "error" && !self.recorded_complete
    }

    pub fn prompt_tokens(&self, prompt_len: usize) -> u32 {
        self.prompt_tokens
            .unwrap_or_else(|| u32::try_from(prompt_len).unwrap_or(u32::MAX))
    }

    pub fn completion_tokens(&self) -> u32 {
        if let Some(stated) = self.completion_tokens {
            return stated;
        }
        let units = if self.output_ids.is_empty() {
            self.output_text.as_ref().map_or(0, Vec::len)
        } else {
            self.output_ids.len()
        };
        u32::try_from(units).unwrap_or(u32::MAX)
    }

    fn synthesize_logprobs(&mut self) {
        if self.sampled_logprobs && self.logprobs.is_none() {
            self.logprobs = Some(
                (0..self.output_ids.len())
                    .map(|i| -0.125 * ((i % 8) as f32 + 1.0))
                    .collect(),
            );
        }
    }

    pub fn text(&self) -> String {
        self.output_text
            .as_ref()
            .map_or_else(String::new, |pieces| pieces.concat())
    }

    pub fn token_frames(&self) -> Vec<Frame> {
        let units = self.output_ids.len();
        self.frames(
            units,
            |range| self.output_ids[range].to_vec(),
            |range| match &self.output_text {
                Some(pieces) if pieces.len() == units => pieces[range].to_vec(),
                _ => Vec::new(),
            },
        )
    }

    pub(crate) fn chunk_frames(&self) -> Vec<Frame> {
        match &self.chunks {
            Some(cuts) if !self.output_ids.is_empty() && total(cuts) == Some(0) => {
                let count = cuts.len();
                (1..=count)
                    .map(|n| Frame {
                        ids: Vec::new(),
                        pieces: Vec::new(),
                        logprobs: Vec::new(),
                        last: n == count,
                    })
                    .collect()
            }
            _ => self.token_frames(),
        }
    }

    pub fn text_frames(&self) -> Vec<Frame> {
        let Some(pieces) = &self.output_text else {
            return Vec::new();
        };
        let units = pieces.len();
        self.frames(
            units,
            |range| {
                if self.output_ids.len() == units {
                    self.output_ids[range].to_vec()
                } else {
                    Vec::new()
                }
            },
            |range| pieces[range].to_vec(),
        )
    }

    pub fn top_logprobs(&self, ids: &[u32], logprobs: &[f32], k: usize) -> Vec<TopAlternatives> {
        self.top_logprobs_in(&mut TopTable::new(k), ids, logprobs)
    }

    pub(crate) fn top_logprobs_in(
        &self,
        table: &mut TopTable<u32>,
        ids: &[u32],
        logprobs: &[f32],
    ) -> Vec<TopAlternatives> {
        if table.k == 0 || ids.len() != logprobs.len() {
            return Vec::new();
        }
        ids.iter()
            .zip(logprobs)
            .map(|(sampled, &logprob)| {
                let (ids, values) = table.top(&self.output_ids, sampled, logprob);
                TopAlternatives { ids, values }
            })
            .collect()
    }

    pub fn top_pieces(
        &self,
        pieces: &[String],
        logprobs: &[f32],
        k: usize,
    ) -> Vec<Vec<(String, f32)>> {
        self.top_pieces_in(&mut TopTable::new(k), pieces, logprobs)
    }

    pub(crate) fn top_pieces_in(
        &self,
        table: &mut TopTable<String>,
        pieces: &[String],
        logprobs: &[f32],
    ) -> Vec<Vec<(String, f32)>> {
        if table.k == 0 || pieces.len() != logprobs.len() {
            return Vec::new();
        }
        let pool = self.output_text.as_deref().unwrap_or(&[]);
        pieces
            .iter()
            .zip(logprobs)
            .map(|(sampled, &logprob)| {
                let (pieces, values) = table.top(pool, sampled, logprob);
                pieces.into_iter().zip(values).collect()
            })
            .collect()
    }

    fn frames(
        &self,
        units: usize,
        ids: impl Fn(std::ops::Range<usize>) -> Vec<u32>,
        pieces: impl Fn(std::ops::Range<usize>) -> Vec<String>,
    ) -> Vec<Frame> {
        let step = self.chunk_tokens.max(1);
        let cuts: Vec<(usize, usize)> = match &self.chunks {
            Some(sizes) if total(sizes) == Some(units) => sizes
                .iter()
                .scan(0, |start, size| {
                    let cut = (*start, *start + size);
                    *start += size;
                    Some(cut)
                })
                .collect(),
            _ => (0..units)
                .step_by(step)
                .map(|start| (start, (start + step).min(units)))
                .collect(),
        };
        let count = cuts.len();
        cuts.into_iter()
            .enumerate()
            .map(|(n, (start, end))| {
                let range = start..end;
                let logprobs = match &self.logprobs {
                    Some(logprobs) if logprobs.len() == units => logprobs[range.clone()].to_vec(),
                    _ => Vec::new(),
                };
                Frame {
                    ids: ids(range.clone()),
                    pieces: pieces(range),
                    logprobs,
                    last: n + 1 == count,
                }
            })
            .collect()
    }
}

pub fn script_key(ids: &[u32]) -> String {
    let mut h: u64 = 0;
    for &id in ids {
        h = h.wrapping_mul(1_099_511_628_211) ^ u64::from(id);
    }
    format!("{}:{}", ids.len(), h)
}

/// A temperature left unstated reads 1.0, a `top_k` that is off reads 0 and the seed is left out,
/// so a line recorded on one wire is found on the other two.
fn wire_neutral(asked: &serde_json::Map<String, Value>) -> serde_json::Map<String, Value> {
    let mut asked = asked.clone();
    asked.remove("seed");
    if asked.get("temperature").is_some_and(Value::is_null) {
        asked.insert("temperature".to_string(), json!(1.0));
    }
    let off = |top_k: &Value| top_k.is_null() || top_k.as_i64().is_some_and(|k| k <= 0);
    if asked.get("top_k").is_some_and(off) {
        asked.insert("top_k".to_string(), json!(0));
    }
    asked
}

pub(crate) fn ask_fold(asked: &Value) -> u64 {
    fn write(value: &Value, text: &mut String) {
        match value {
            Value::Object(fields) => {
                let mut names: Vec<&String> = fields.keys().collect();
                names.sort();
                text.push('{');
                for name in names {
                    text.push_str(&Value::from(name.as_str()).to_string());
                    text.push(':');
                    write(&fields[name], text);
                    text.push(',');
                }
                text.push('}');
            }
            Value::Array(items) => {
                text.push('[');
                for item in items {
                    write(item, text);
                    text.push(',');
                }
                text.push(']');
            }
            other => text.push_str(&other.to_string()),
        }
    }
    let mut text = String::new();
    match asked {
        Value::Object(fields) => write(&Value::Object(wire_neutral(fields)), &mut text),
        other => write(other, &mut text),
    }
    fold_bytes(text.as_bytes())
}

fn total(sizes: &[usize]) -> Option<usize> {
    sizes
        .iter()
        .try_fold(0_usize, |sum, size| sum.checked_add(*size))
}

/// Starts from the FNV offset basis so a zero byte moves the fold; the prompt key keeps its own
/// start, as its length stands beside its fold.
pub(crate) fn fold_bytes(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, byte| {
        h.wrapping_mul(1_099_511_628_211) ^ u64::from(*byte)
    })
}

fn asked_key(key: &str, ask: u64) -> String {
    format!("{key}/{ask:016x}")
}

fn names_an_ask(key: &str) -> bool {
    key.contains('/')
}

fn asked_prompt(key: &str) -> Option<&str> {
    key.split_once('/').map(|(prompt, _)| prompt)
}

fn logprob(value: &Value) -> Option<f32> {
    match value.as_str() {
        Some(text @ ("NaN" | "inf" | "-inf")) => text.parse().ok(),
        Some(_) => None,
        None => value.as_f64().map(|v| v as f32),
    }
}

fn parse_error(value: &Value) -> Result<ErrorCause, String> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("error: expected a JSON object, got {value}"))?;
    const KNOWN: [&str; 3] = ["code", "message", "retryable"];
    if let Some(unknown) = object.keys().find(|k| !KNOWN.contains(&k.as_str())) {
        return Err(format!("error: unknown field {unknown:?}"));
    }
    let code = match object.get("code") {
        None | Some(Value::Null) => return Err("error.code: required non-empty string".to_string()),
        Some(Value::String(code)) if code.is_empty() => {
            return Err("error.code: must not be empty".to_string())
        }
        Some(Value::String(code)) => code.clone(),
        Some(other) => return Err(format!("error.code: expected a string, got {other}")),
    };
    let message = match object.get("message") {
        None | Some(Value::Null) => "injected".to_string(),
        Some(Value::String(message)) => message.clone(),
        Some(other) => return Err(format!("error.message: expected a string, got {other}")),
    };
    let retryable = match object.get("retryable") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(retryable)) => *retryable,
        Some(other) => return Err(format!("error.retryable: expected a boolean, got {other}")),
    };
    Ok(ErrorCause {
        code,
        message,
        retryable,
    })
}

type InfoAnswers = Vec<(String, Vec<u8>)>;

fn info_beside(path: &Path) -> Result<Option<InfoAnswers>, String> {
    let path = path.with_extension("info.jsonl");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let mut answers = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let bad = |what: &str| format!("{}:{}: {what}", path.display(), n + 1);
        let value: Value = serde_json::from_str(line).map_err(|e| bad(&e.to_string()))?;
        let field = |name: &str| value.get(name).and_then(Value::as_str);
        let call = field("path").ok_or_else(|| bad("an info line needs path"))?;
        let hex = field("answer_hex").ok_or_else(|| bad("an info line needs answer_hex"))?;
        let bytes = (0..hex.len())
            .step_by(2)
            .map(|at| u8::from_str_radix(hex.get(at..at + 2)?, 16).ok())
            .collect::<Option<Vec<u8>>>()
            .ok_or_else(|| bad("answer_hex is not hex"))?;
        answers.push((call.to_string(), bytes));
    }
    Ok(Some(answers))
}

struct Info {
    bytes: Bytes,
    unread: Option<String>,
}

impl Info {
    fn kept(call: &str, answer: Vec<u8>) -> Self {
        let unread = unread_fetch(call, &answer);
        Self {
            bytes: answer.into(),
            unread,
        }
    }

    fn fetch(&self) -> Result<Bytes, tonic::Status> {
        match &self.unread {
            Some(why) => Err(tonic::Status::internal(why.clone())),
            None => Ok(self.bytes.clone()),
        }
    }
}

fn unread_fetch(call: &str, answer: &[u8]) -> Option<String> {
    use prost::Message as _;

    if call.rsplit('/').next() != Some("GetTokenizer") {
        return None;
    }
    let mut chunk = GetTokenizerChunk::default();
    let mut rest = answer;
    while !rest.is_empty() {
        chunk.clear();
        if let Err(e) = chunk.merge_length_delimited(&mut rest) {
            return Some(format!("the recorded tokenizer: {e}"));
        }
    }
    None
}

const ASKED_KEPT: usize = 8;

#[derive(Default)]
pub(crate) struct Asked {
    pub(crate) request_id: String,
    pub(crate) prompt_ids: Vec<u32>,
    pub(crate) choices: usize,
    pub(crate) max_new: Option<u32>,
    pub(crate) stream: bool,
    pub(crate) logprobs: Option<i64>,
    pub(crate) score_ids: Vec<u32>,
    pub(crate) traceparent: Option<String>,
}

impl Asked {
    fn to_json(&self) -> Value {
        let mut asked = json!({
            "request_id": self.request_id,
            "prompt_ids": self.prompt_ids,
            "n": self.choices,
            "max_new_tokens": self.max_new,
            "stream": self.stream,
            "logprobs": self.logprobs,
            "score_ids": self.score_ids,
        });
        if let Some(traceparent) = &self.traceparent {
            asked["traceparent"] = json!(traceparent);
        }
        asked
    }
}

#[derive(Default)]
struct Store {
    keyed: HashMap<String, (Vec<Answer>, usize)>,
    recorded_prompts: HashSet<String>,
    recorded: bool,
    queues: HashMap<String, VecDeque<Answer>>,
    marked: HashMap<String, Vec<(String, Answer)>>,
    hits: HashMap<String, u64>,
    misses: HashMap<String, u64>,
    active: bool,
    loaded: HashMap<PathBuf, usize>,
    info: HashMap<String, Info>,
    workers: HashSet<String>,
    asked: HashMap<String, VecDeque<Arc<Asked>>>,
}

impl Store {
    fn load(&mut self, path: &Path) -> Result<usize, String> {
        if let Some(count) = self.loaded.get(path) {
            return Ok(*count);
        }
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut answers = Vec::new();
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let value: Value = serde_json::from_str(line)
                .map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
            let scripted =
                Answer::parse(&value).map_err(|e| format!("{}:{}: {e}", path.display(), n + 1))?;
            let key = scripted.key.ok_or_else(|| {
                format!(
                    "{}:{}: a script line needs key or input_ids",
                    path.display(),
                    n + 1
                )
            })?;
            answers.push((key, scripted.answer));
        }
        // A recorder's info file is read only beside a record file that holds a recorded line or
        // none at all; a file of hand-written answers is read alone.
        if answers.is_empty() || answers.iter().any(|(key, _)| names_an_ask(key)) {
            if let Some(info) = info_beside(path)? {
                for (call, answer) in info {
                    if let Entry::Vacant(first) = self.info.entry(call) {
                        let answer = Info::kept(first.key(), answer);
                        first.insert(answer);
                    }
                }
                // A file with no line beside that info file is a recording
                // that holds nothing: every request misses it.
                if answers.is_empty() {
                    self.recorded = true;
                    RECORDED.store(true, Ordering::Release);
                }
            }
        }
        self.activate();
        let count = answers.len();
        self.loaded.insert(path.to_path_buf(), count);
        for (key, answer) in answers {
            if let Some(prompt) = asked_prompt(&key) {
                self.keep_prompt(prompt);
                self.keyed.entry(key).or_default().0.push(answer);
                self.recorded = true;
                RECORDED.store(true, Ordering::Release);
            } else {
                self.keyed.insert(key, (vec![answer], 0));
            }
        }
        Ok(count)
    }

    fn activate(&mut self) {
        self.active = true;
        ACTIVE.store(true, Ordering::Release);
    }

    fn take(&mut self, worker: &str, key: &str, prompt_text: Option<&str>) -> Option<Answer> {
        self.take_n(worker, key, None, prompt_text, 1)
            .ok()
            .flatten()
            .and_then(|mut answers| answers.pop())
    }

    fn has_marked(&self, worker: &str) -> bool {
        [worker, ALL].iter().any(|scope| {
            self.marked
                .get(*scope)
                .is_some_and(|filed| !filed.is_empty())
        })
    }

    fn has_any_for(&self, worker: &str) -> bool {
        [worker, ALL].iter().any(|scope| {
            self.queues.get(*scope).is_some_and(|q| !q.is_empty())
                || self.marked.get(*scope).is_some_and(|m| !m.is_empty())
        }) || self
            .keyed
            .iter()
            .any(|(key, (listed, _))| !names_an_ask(key) && !listed.is_empty())
    }

    fn refuses_batch_or_misses(&mut self, worker: &str) -> bool {
        if self.has_any_for(worker) {
            return true;
        }
        if self.active {
            *self.misses.entry(worker.to_string()).or_insert(0) += 1;
        }
        false
    }

    fn marked_for(&self, worker: &str, prompt_text: &str) -> Option<(String, usize)> {
        [worker, ALL].iter().find_map(|scope| {
            self.marked
                .get(*scope)?
                .iter()
                .position(|(text, _)| prompt_text.contains(text.as_str()))
                .map(|at| ((*scope).to_string(), at))
        })
    }

    fn take_n(
        &mut self,
        worker: &str,
        key: &str,
        ask: Option<u64>,
        prompt_text: Option<&str>,
        n: usize,
    ) -> Result<Option<Vec<Answer>>, String> {
        let queued = [worker, ALL]
            .iter()
            .map(|queue| self.queues.get(*queue).map_or(0, VecDeque::len))
            .sum::<usize>();
        let marked = prompt_text.and_then(|text| self.marked_for(worker, text));
        let asked = ask.map(|ask| asked_key(key, ask));
        let keyed = if self.keyed.contains_key(key) {
            Some(key)
        } else {
            asked
                .as_deref()
                .filter(|asked| self.keyed.contains_key(*asked))
        };
        if queued == 0 && marked.is_none() && keyed.is_none() {
            if self.active {
                *self.misses.entry(worker.to_string()).or_insert(0) += 1;
            }
            return Ok(None);
        }
        if n > CHOICES_LIMIT {
            return Err(format!(
                "n = {n} choices is above the mock's limit of {CHOICES_LIMIT} per request"
            ));
        }
        if queued < n && marked.is_none() && keyed.is_none() {
            return Err(format!(
                "n = {n} choices need {n} scripted answers for this prompt, {queued} queued"
            ));
        }
        let mut answers = Vec::with_capacity(n);
        for queue in [worker, ALL] {
            if let Some(queue) = self.queues.get_mut(queue) {
                while answers.len() < n {
                    match queue.pop_front() {
                        Some(answer) => answers.push(answer),
                        None => break,
                    }
                }
            }
        }
        if answers.len() < n {
            let filed = marked.and_then(|(scope, at)| {
                let filed = self.marked.get_mut(&scope)?;
                (at < filed.len()).then(|| filed.remove(at).1)
            });
            if let Some(answer) = filed.as_ref() {
                while answers.len() < n {
                    answers.push(answer.clone());
                }
            } else if let Some((listed, served)) = keyed.and_then(|key| self.keyed.get_mut(key)) {
                if !listed.is_empty() {
                    // The turn moves by a whole call: where the queues answered the first choices,
                    // the rest read their own lines of this call, and the next call reads its own.
                    for at in answers.len()..n {
                        answers.push(listed[(*served + at) % listed.len()].clone());
                    }
                    *served += n;
                }
            }
        }
        *self.hits.entry(worker.to_string()).or_insert(0) +=
            u64::try_from(answers.len()).unwrap_or(u64::MAX);
        Ok(Some(answers))
    }

    fn knows(&self, worker: &str) -> bool {
        worker == ALL || self.workers.contains(worker)
    }

    fn registered(&self) -> Vec<String> {
        let mut names: Vec<String> = self.workers.iter().cloned().collect();
        names.sort();
        names
    }

    fn info_bytes(&self, call: &str) -> Option<Bytes> {
        self.info.get(call).map(|info| info.bytes.clone())
    }

    fn info_fetch(&self, call: &str) -> Option<Result<Bytes, tonic::Status>> {
        self.info.get(call).map(Info::fetch)
    }

    fn keep_prompt(&mut self, prompt: &str) {
        if !self.recorded_prompts.contains(prompt) {
            self.recorded_prompts.insert(prompt.to_string());
        }
    }

    fn holds_prompt(&self, key: &str) -> bool {
        self.recorded_prompts.contains(key)
    }

    fn enqueue(&mut self, worker: &str, answers: Vec<Scripted>) {
        self.activate();
        for scripted in answers {
            match (scripted.key, scripted.prompt_contains) {
                (Some(key), _) => {
                    if let Some(prompt) = asked_prompt(&key) {
                        self.keep_prompt(prompt);
                        self.recorded = true;
                        RECORDED.store(true, Ordering::Release);
                    }
                    self.keyed.insert(key, (vec![scripted.answer], 0));
                }
                (None, Some(text)) => self
                    .marked
                    .entry(worker.to_string())
                    .or_default()
                    .push((text, scripted.answer)),
                (None, None) => self
                    .queues
                    .entry(worker.to_string())
                    .or_default()
                    .push_back(scripted.answer),
            }
        }
    }

    fn status(&self, worker: &str) -> Value {
        let queued = self.queues.get(worker).map_or(0, VecDeque::len);
        let marked = self.marked.get(worker).map_or(0, Vec::len);
        let (hits, misses) = if worker == ALL {
            (self.hits.values().sum(), self.misses.values().sum())
        } else {
            (
                self.hits.get(worker).copied().unwrap_or(0),
                self.misses.get(worker).copied().unwrap_or(0),
            )
        };
        json!({
            "worker": worker,
            "queued": queued,
            "marked": marked,
            "hits": hits,
            "misses": misses,
            "keyed": self.keyed.values().map(|(listed, _)| listed.len()).sum::<usize>(),
        })
    }

    fn clear(&mut self, worker: &str) {
        if worker == ALL {
            self.queues.clear();
            self.marked.clear();
        } else {
            self.queues.remove(worker);
            self.marked.remove(worker);
        }
    }

    fn start(&mut self, worker: &str) {
        self.queues.remove(worker);
        self.marked.remove(worker);
        self.hits.remove(worker);
        self.misses.remove(worker);
        self.asked.remove(worker);
        self.workers.insert(worker.to_string());
    }

    fn note_asked(&mut self, worker: &str, asked: Asked) {
        let asked = Arc::new(asked);
        match self.asked.get_mut(worker) {
            Some(kept) => {
                if kept.len() == ASKED_KEPT {
                    kept.pop_front();
                }
                kept.push_back(asked);
            }
            None => {
                self.asked
                    .insert(worker.to_string(), VecDeque::from([asked]));
            }
        }
    }

    fn asked(&self, worker: &str) -> Vec<Arc<Asked>> {
        self.asked
            .get(worker)
            .map(|kept| kept.iter().cloned().collect())
            .unwrap_or_default()
    }
}

static STORE: OnceLock<Mutex<Store>> = OnceLock::new();
static ACTIVE: AtomicBool = AtomicBool::new(false);
static RECORDED: AtomicBool = AtomicBool::new(false);

fn store() -> std::sync::MutexGuard<'static, Store> {
    STORE
        .get_or_init(|| Mutex::new(Store::default()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

pub fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

pub(crate) fn refuses_batch_or_misses(worker: &str) -> bool {
    store().refuses_batch_or_misses(worker)
}

pub(crate) fn recorded() -> bool {
    RECORDED.load(Ordering::Acquire)
}

pub(crate) fn recorded_info(call: &str) -> Option<Bytes> {
    if !active() {
        return None;
    }
    store().info_bytes(call)
}

pub(crate) fn recorded_fetch(call: &str) -> Option<Result<Bytes, tonic::Status>> {
    if !active() {
        return None;
    }
    store().info_fetch(call)
}

#[cold]
pub(crate) fn not_recorded(prompt_ids: &[u32], ask: u64) -> Option<(String, bool)> {
    not_recorded_in(&store(), prompt_ids, ask)
}

fn not_recorded_in(store: &Store, prompt_ids: &[u32], ask: u64) -> Option<(String, bool)> {
    if !store.recorded {
        return None;
    }
    let key = script_key(prompt_ids);
    let prompt = store.holds_prompt(&key);
    let why = format!(
        "mock-worker: no recorded answer under the key {}: {}",
        asked_key(&key, ask),
        if prompt {
            "this prompt is recorded, asked otherwise (the lines of the record file with these \
             input_ids say how under recorded.asked)"
        } else {
            "this prompt is not in the record file"
        }
    );
    Some((why, prompt))
}

/// A ZMQ rank's index must be unique among live ranks: a second live rank of one index would start
/// the first rank's entry clean while it still serves.
pub fn register(worker: &str) {
    store().start(worker);
}

pub(crate) fn knows(worker: &str) -> bool {
    store().knows(worker)
}

pub fn registered() -> Vec<String> {
    store().registered()
}

type LoadedTokenizer = Result<Arc<dyn Tokenizer>, String>;
static TOKENIZERS: OnceLock<Mutex<HashMap<String, LoadedTokenizer>>> = OnceLock::new();

pub fn tokenizer(cfg: &Config) -> LoadedTokenizer {
    let mut loaded = TOKENIZERS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    loaded
        .entry(cfg.tokenizer_path.clone())
        .or_insert_with(|| load_tokenizer(cfg))
        .clone()
}

fn load_tokenizer(cfg: &Config) -> LoadedTokenizer {
    // Local files only: the mock never fetches a tokenizer from a hub, because the hub loader
    // blocks on a runtime of its own, which a worker's request path must not do.
    let path = Path::new(&cfg.tokenizer_path);
    if !path.exists() {
        return Err(format!(
            "tokenizer {}: not a local file or directory",
            cfg.tokenizer_path
        ));
    }
    llm_tokenizer::factory::create_tokenizer_from_file(&cfg.tokenizer_path)
        .map_err(|e| format!("tokenizer {}: {e}", cfg.tokenizer_path))
}

type OutputTable = Option<Arc<[u32]>>;

#[derive(Default)]
struct OutputTableCache {
    tables: HashMap<String, OutputTable>,
    warned: HashSet<String>,
}

impl OutputTableCache {
    fn resolve(&mut self, cfg: &Config) -> (OutputTable, Option<String>) {
        if let Some(cached) = self.tables.get(&cfg.tokenizer_path) {
            return (cached.clone(), None);
        }
        let (table, loaded, warning) = load_output_table(cfg);
        if loaded {
            self.tables
                .insert(cfg.tokenizer_path.clone(), table.clone());
            return (table, warning);
        }
        let warning = warning.filter(|_| self.warned.insert(cfg.tokenizer_path.clone()));
        (None, warning)
    }
}

pub(crate) fn output_table(cfg: &Config) -> OutputTable {
    static CACHE: OnceLock<Mutex<OutputTableCache>> = OnceLock::new();
    let (table, warning) = CACHE
        .get_or_init(|| Mutex::new(OutputTableCache::default()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .resolve(cfg);
    if let Some(warning) = warning {
        tracing::warn!("{warning}");
    }
    table
}

#[cfg(test)]
fn build_output_table(cfg: &Config) -> (OutputTable, Option<String>) {
    let (table, _, warning) = load_output_table(cfg);
    (table, warning)
}

fn load_output_table(cfg: &Config) -> (OutputTable, bool, Option<String>) {
    let mut loaded = TOKENIZERS
        .get_or_init(|| Mutex::new(HashMap::new()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    let kept = match loaded.get(&cfg.tokenizer_path) {
        Some(kept) => kept.clone(),
        None => {
            let fresh = load_tokenizer(cfg);
            if let Ok(tokenizer) = &fresh {
                loaded.insert(cfg.tokenizer_path.clone(), Ok(Arc::clone(tokenizer)));
            }
            fresh
        }
    };
    drop(loaded);
    let tokenizer = match kept {
        Ok(tokenizer) => tokenizer,
        Err(e) => {
            let local = Path::new(&cfg.tokenizer_path).exists();
            let warning = local.then(|| format!("{e}: synthetic output keeps the IDs drawn"));
            return (None, false, warning);
        }
    };
    let (table, any_decodes) = output_table_of(tokenizer.as_ref());
    let warning = (!any_decodes).then(|| {
        format!(
            "tokenizer {}: decodes no ID of the synthetic output range: \
             synthetic output keeps the IDs drawn",
            cfg.tokenizer_path
        )
    });
    (table, true, warning)
}

fn output_table_of(tokenizer: &dyn Tokenizer) -> (OutputTable, bool) {
    let eos = tokenizer.eos_token_ids();
    let any_decodes = Cell::new(false);
    let table = crate::engine::output_table(|id| {
        let decodes = !eos.contains(&id)
            && tokenizer
                .decode(&[id], true)
                .is_ok_and(|text| !text.is_empty() && !text.contains('\u{fffd}'));
        any_decodes.set(any_decodes.get() || decodes);
        decodes
    });
    (table, any_decodes.get())
}

fn prompt_text_when_marked(
    cfg: &Config,
    worker: &str,
    prompt_ids: &[u32],
    rendered: &str,
) -> Result<Option<String>, String> {
    if !store().has_marked(worker) {
        return Ok(None);
    }
    if !rendered.is_empty() {
        return Ok(Some(rendered.to_string()));
    }
    tokenizer(cfg)
        .and_then(|tokenizer| {
            tokenizer
                .decode(prompt_ids, true)
                .map_err(|e| format!("decoding the prompt: {e}"))
        })
        .map(Some)
        .map_err(|e| {
            tracing::error!(
                "{worker}: the prompt cannot be read for the answers filed under a text: {e}"
            );
            format!("the prompt cannot be read for the answers filed under a text: {e}")
        })
}

pub fn take_ids(cfg: &Config, worker: &str, prompt_ids: &[u32]) -> Result<Option<Answer>, String> {
    if !active() {
        return Ok(None);
    }
    let prompt_text = prompt_text_when_marked(cfg, worker, prompt_ids, "")?;
    let key = script_key(prompt_ids);
    let Some(answer) = store().take(worker, &key, prompt_text.as_deref()) else {
        return Ok(None);
    };
    encode_for_wire(cfg, worker, answer).map(Some)
}

fn encode_for_wire(cfg: &Config, worker: &str, mut answer: Answer) -> Result<Answer, String> {
    if !answer.output_ids.is_empty() || answer.output_text.as_ref().is_none_or(Vec::is_empty) {
        answer.synthesize_logprobs();
        return Ok(answer);
    }
    answer = tokenizer(cfg)
        .and_then(|tokenizer| answer.encoded_with(tokenizer.as_ref()))
        .map_err(|e| {
            tracing::error!("{worker}: a scripted text cannot go on this wire: {e}");
            format!("the scripted answer cannot go on this wire: {e}")
        })?;
    // No ids to send: an empty text, or its pieces would be counted as tokens.
    if answer.output_ids.is_empty() {
        answer.output_text = Some(Vec::new());
    }
    Ok(answer)
}

pub const CHOICES_LIMIT: usize = 128;

pub fn take_per_choice(
    worker: &str,
    prompt_ids: &[u32],
    prompt_text: Option<&str>,
    n: usize,
) -> Result<Option<Vec<Answer>>, String> {
    if !active() {
        return Ok(None);
    }
    take_asked(worker, prompt_ids, None, prompt_text, n, None)
}

fn take_asked(
    worker: &str,
    prompt_ids: &[u32],
    ask: Option<u64>,
    prompt_text: Option<&str>,
    n: usize,
    kept: Option<&dyn Fn() -> Asked>,
) -> Result<Option<Vec<Answer>>, String> {
    let key = script_key(prompt_ids);
    let mut store = store();
    let taken = store.take_n(worker, &key, ask, prompt_text, n.max(1));
    match (&taken, kept) {
        (Ok(Some(_)), Some(kept)) => store.note_asked(worker, kept()),
        (Err(why), _) => tracing::error!("{worker}: {why}"),
        _ => {}
    }
    taken
}

pub fn take_ids_per_choice(
    cfg: &Config,
    worker: &str,
    prompt_ids: &[u32],
    rendered: &str,
    n: usize,
    ask: Option<u64>,
) -> Result<Option<Vec<Answer>>, String> {
    take_ids_kept(cfg, worker, prompt_ids, rendered, n, ask, None)
}

pub(crate) fn take_ids_kept(
    cfg: &Config,
    worker: &str,
    prompt_ids: &[u32],
    rendered: &str,
    n: usize,
    ask: Option<u64>,
    kept: Option<&dyn Fn() -> Asked>,
) -> Result<Option<Vec<Answer>>, String> {
    if !active() {
        return Ok(None);
    }
    let prompt_text = prompt_text_when_marked(cfg, worker, prompt_ids, rendered)?;
    let Some(answers) = take_asked(worker, prompt_ids, ask, prompt_text.as_deref(), n, kept)?
    else {
        return Ok(None);
    };
    answers
        .into_iter()
        .map(|answer| encode_for_wire(cfg, worker, answer))
        .collect::<Result<Vec<Answer>, String>>()
        .map(Some)
}

pub fn load(path: &Path) -> Result<usize, String> {
    store().load(path)
}

pub fn ensure_loaded(cfg: &Config) -> Result<(), String> {
    match &cfg.replay.script {
        Some(path) => load(path).map(|_| ()),
        None => Ok(()),
    }
}

pub fn take(worker: &str, prompt_ids: &[u32]) -> Option<Answer> {
    if !active() {
        return None;
    }
    let key = script_key(prompt_ids);
    store().take(worker, &key, None)
}

pub fn enqueue(worker: &str, answers: Vec<Scripted>) -> Option<Value> {
    let mut store = store();
    if !store.knows(worker) {
        return None;
    }
    store.enqueue(worker, answers);
    Some(store.status(worker))
}

pub fn status(worker: &str) -> Option<Value> {
    let store = store();
    store.knows(worker).then(|| store.status(worker))
}

pub fn clear(worker: &str) -> Option<Value> {
    let mut store = store();
    if !store.knows(worker) {
        return None;
    }
    store.clear(worker);
    Some(store.status(worker))
}

pub fn asked(worker: &str) -> Option<Vec<Value>> {
    let store = store();
    let kept = store.knows(worker).then(|| store.asked(worker));
    drop(store);
    Some(kept?.iter().map(|call| call.to_json()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> Result<Scripted, String> {
        Answer::parse(&serde_json::from_str(text).expect("test JSON"))
    }

    #[test]
    fn the_key_is_the_length_and_the_fold_of_the_ids() {
        assert_eq!(script_key(&[]), "0:0");
        assert_eq!(script_key(&[7]), "1:7");
        // (7 * 1099511628211) ^ 9
        assert_eq!(script_key(&[7, 9]), "2:7696581397484");
        assert_ne!(script_key(&[7, 9]), script_key(&[9, 7]), "order counts");
    }

    #[test]
    fn an_answer_reads_its_fields_and_defaults() {
        let scripted = parse(
            r#"{"input_ids": [1, 2], "output_ids": [10, 11, 12], "output_text": ["a", "b", "c"],
                "finish_reason": "length", "matched_stop": "</s>", "cached_tokens": 1,
                "prompt_tokens": 5, "logprobs": [-0.5, -1.0, -1.5], "delay_ms": 3, "chunk_tokens": 2}"#,
        )
        .expect("a full answer");
        assert_eq!(scripted.key.as_deref(), Some(script_key(&[1, 2]).as_str()));
        let answer = scripted.answer;
        assert_eq!(answer.output_ids, vec![10, 11, 12]);
        assert_eq!(answer.text(), "abc");
        assert_eq!(answer.finish_reason, "length");
        assert_eq!(
            answer.matched_stop,
            Some(MatchedStop::Text("</s>".to_string()))
        );
        assert_eq!((answer.cached_tokens, answer.prompt_tokens), (1, Some(5)));
        assert_eq!(answer.prompt_tokens(99), 5);
        assert_eq!(answer.completion_tokens(), 3);
        assert_eq!(answer.delay, Duration::from_millis(3));

        let minimal = parse(r#"{"output_text": "hi"}"#).expect("text only").answer;
        assert_eq!(minimal.finish_reason, "stop");
        assert_eq!(minimal.output_ids, Vec::<u32>::new());
        assert_eq!(minimal.completion_tokens(), 1);
        assert_eq!(minimal.prompt_tokens(4), 4);
        assert_eq!(minimal.chunk_tokens, 1);
        let token =
            parse(r#"{"key": "1:7", "output_ids": [3], "matched_stop": 3}"#).expect("keyed");
        assert_eq!(token.key.as_deref(), Some("1:7"));
        assert_eq!(token.answer.matched_stop, Some(MatchedStop::Token(3)));
    }

    #[test]
    fn an_empty_text_is_no_tokens_alone_and_one_piece_beside_ids() {
        let silent = parse(r#"{"output_text": ""}"#).expect("no tokens").answer;
        assert_eq!(silent.completion_tokens(), 0);
        assert_eq!(silent.text(), "");
        let eos = parse(r#"{"output_ids": [2], "output_text": ""}"#)
            .expect("ids beside an empty string")
            .answer;
        assert_eq!(eos.output_ids, vec![2]);
        assert_eq!(eos.completion_tokens(), 1);
        assert_eq!(eos.text(), "");
    }

    #[test]
    fn an_answer_parses_refuses_and_cuts_scripted_error_causes() {
        let minimal = parse(r#"{"error": {"code": "validation_error"}}"#)
            .expect("error-only answer")
            .answer;
        assert_eq!(minimal.output_ids, Vec::<u32>::new());
        assert_eq!(minimal.output_text, None);
        assert_eq!(minimal.finish_reason, "error");
        assert_eq!(
            minimal.error,
            Some(ErrorCause {
                code: "validation_error".to_string(),
                message: "injected".to_string(),
                retryable: false,
            })
        );

        let full = parse(
            r#"{"input_ids": [1, 2], "output_ids": [10, 11], "output_text": ["a", "b"],
                "finish_reason": "error", "cached_tokens": 1, "prompt_tokens": 5,
                "completion_tokens": 2, "logprobs": [-0.5, -1.0], "stall_ms": 4, "delay_ms": 3,
                "chunk_tokens": 2, "chunks": [1, 1],
                "error": {"code": "engine_paused", "message": "", "retryable": true}}"#,
        )
        .expect("full error answer")
        .answer;
        assert_eq!(full.output_ids, vec![10, 11]);
        assert_eq!(
            full.output_text,
            Some(vec!["a".to_string(), "b".to_string()])
        );
        assert_eq!(full.finish_reason, "error");
        assert_eq!(full.cached_tokens, 1);
        assert_eq!(full.prompt_tokens, Some(5));
        assert_eq!(full.completion_tokens, Some(2));
        assert_eq!(full.logprobs, Some(vec![-0.5, -1.0]));
        assert_eq!(full.stall, Duration::from_millis(4));
        assert_eq!(full.delay, Duration::from_millis(3));
        assert_eq!(full.chunk_tokens, 2);
        assert_eq!(full.chunks, Some(vec![1, 1]));
        assert_eq!(
            full.error,
            Some(ErrorCause {
                code: "engine_paused".to_string(),
                message: String::new(),
                retryable: true,
            })
        );

        let explicit_nulls = parse(
            r#"{"error": {"code": "validation_error", "message": null, "retryable": null},
                "finish_reason": null}"#,
        )
        .expect("null defaults inside error")
        .answer;
        assert_eq!(explicit_nulls.finish_reason, "error");
        assert_eq!(
            explicit_nulls.error,
            Some(ErrorCause {
                code: "validation_error".to_string(),
                message: "injected".to_string(),
                retryable: false,
            })
        );

        let cleared = parse(r#"{"output_ids": [1], "error": null}"#)
            .expect("null error")
            .answer;
        assert_eq!(cleared.finish_reason, "stop");
        assert_eq!(cleared.error, None);

        // `cut_to` preserves the cause when within the limit and drops it when truncating to length.
        let kept = full.clone().cut_to(Some(2));
        assert_eq!(kept.finish_reason, "error");
        assert_eq!(kept.error, full.error);
        let cut = full.cut_to(Some(1));
        assert_eq!(cut.output_ids, vec![10]);
        assert_eq!(cut.finish_reason, "length");
        assert_eq!(cut.error, None);

        // Direct helper check on `parse_error`.
        assert_eq!(
            parse_error(&json!({"code": "validation_error", "message": "bad", "retryable": true})),
            Ok(ErrorCause {
                code: "validation_error".to_string(),
                message: "bad".to_string(),
                retryable: true,
            })
        );

        for (bad, want) in [
            (
                r#"{"error": "boom"}"#,
                r#"error: expected a JSON object, got "boom""#,
            ),
            (
                r#"{"error": {"code": "x", "extra": 1}}"#,
                r#"error: unknown field "extra""#,
            ),
            (
                r#"{"error": {"message": "m"}}"#,
                "error.code: required non-empty string",
            ),
            (
                r#"{"error": {"code": null}}"#,
                "error.code: required non-empty string",
            ),
            (
                r#"{"error": {"code": ""}}"#,
                "error.code: must not be empty",
            ),
            (
                r#"{"error": {"code": 400}}"#,
                "error.code: expected a string, got 400",
            ),
            (
                r#"{"error": {"code": "x", "message": 7}}"#,
                "error.message: expected a string, got 7",
            ),
            (
                r#"{"error": {"code": "x", "retryable": "yes"}}"#,
                r#"error.retryable: expected a boolean, got "yes""#,
            ),
            (
                r#"{"error": {"code": "x"}, "finish_reason": "stop"}"#,
                r#"error requires finish_reason "error", got "stop""#,
            ),
            (
                r#"{"error": {"code": "x"}, "finish_reason": "length"}"#,
                r#"error requires finish_reason "error", got "length""#,
            ),
            (
                r#"{"error": {"code": "x"}, "finish_reason": "abort"}"#,
                r#"error requires finish_reason "error", got "abort""#,
            ),
            (
                r#"{"error": {"code": "x"}, "status": {"code": 14, "message": "boom"}}"#,
                "status and error exclude each other",
            ),
            (
                r#"{"error": {"code": "x"}, "output_ids": [1], "matched_stop": 1}"#,
                "matched_stop and error exclude each other",
            ),
            (
                r#"{"error": {"code": "x"}, "token_id_logprobs": [-0.5]}"#,
                "token_id_logprobs and error exclude each other",
            ),
            (
                r#"{"error": {"code": "x"}, "recorded": {"wire": "vllm"}}"#,
                "recorded and error exclude each other",
            ),
        ] {
            let Err(err) = parse(bad) else {
                panic!("expected parse error for {bad}");
            };
            assert_eq!(err, want, "input: {bad}");
        }
    }

    #[test]
    fn an_answer_refuses_what_it_cannot_mean() {
        for bad in [
            r#"{"finish_reason": "stop"}"#,
            r#"{"output_ids": [1, 2], "output_text": ["a", "b", "c"]}"#,
            r#"{"output_ids": [1, 2], "logprobs": [-1.0]}"#,
            r#"{"output_ids": [1], "chunk_tokens": 0}"#,
            r#"{"output_ids": [1], "key": "1:1", "input_ids": [1]}"#,
            r#"{"output_ids": [1], "matched_stop": true}"#,
            r#"{"output_ids": [1], "delay": 5}"#,
            r#"{"output_ids": ["x"]}"#,
            r#"{"output_ids": [1], "recorded": {"wire": "http"}}"#,
            r#"{"output_ids": [1], "recorded": {"wire": 1}}"#,
            r"[1]",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_long_run_of_one_token_is_one_frame_under_a_chunk_of_its_length() {
        let run = serde_json::json!({"output_ids": vec![65_533; 131_072], "chunk_tokens": 131_072});
        let answer = Answer::parse(&run).expect("a long run").answer;
        let frames = answer.chunk_frames();
        assert_eq!(frames.len(), 1);
        let frame = frames.first().expect("one frame");
        assert_eq!(frame.ids.len(), 131_072);
        assert!(frame.last);
    }

    #[test]
    fn a_stall_is_read_in_milliseconds_and_a_call_takes_the_longest() {
        let held = parse(r#"{"output_ids": [1], "stall_ms": 250}"#)
            .expect("a stalled answer")
            .answer;
        assert_eq!(held.stall, Duration::from_millis(250));
        let plain = parse(r#"{"output_ids": [1]}"#).expect("an answer").answer;
        assert_eq!(plain.stall, Duration::ZERO);
        assert_eq!(
            Answer::stall_of(&[plain.clone(), held, plain]),
            Duration::from_millis(250)
        );
        assert_eq!(Answer::stall_of(&[]), Duration::ZERO);
    }

    #[test]
    fn frames_cut_the_output_by_chunk_tokens_and_carry_what_aligns() {
        let answer = parse(
            r#"{"output_ids": [10, 11, 12], "output_text": ["a", "b", "c"], "logprobs": [-1, -2, -3], "chunk_tokens": 2}"#,
        )
        .expect("answer")
        .answer;
        let frames = answer.token_frames();
        assert_eq!(frames.len(), 2);
        assert_eq!(
            frames[0],
            Frame {
                ids: vec![10, 11],
                pieces: vec!["a".to_string(), "b".to_string()],
                logprobs: vec![-1.0, -2.0],
                last: false
            }
        );
        assert_eq!(frames[0].text(), "ab");
        assert_eq!(
            frames[1],
            Frame {
                ids: vec![12],
                pieces: vec!["c".to_string()],
                logprobs: vec![-3.0],
                last: true
            }
        );
        assert_eq!(answer.text_frames(), frames, "pieces per id: the same cuts");

        let whole = parse(r#"{"output_ids": [10, 11], "output_text": "ab", "logprobs": [-1, -2]}"#)
            .expect("answer")
            .answer;
        assert!(whole.token_frames().iter().all(|f| f.pieces.is_empty()));
        assert_eq!(
            whole.text_frames(),
            vec![Frame {
                ids: vec![],
                pieces: vec!["ab".to_string()],
                logprobs: vec![],
                last: true
            }]
        );
        let text_only = parse(r#"{"output_text": "ab"}"#).expect("answer").answer;
        assert!(
            text_only.token_frames().is_empty(),
            "no ids, no token frames"
        );
        assert_eq!(text_only.text_frames().len(), 1);
    }

    #[test]
    fn a_store_serves_queues_before_keys_and_counts_misses_once_active() {
        let mut store = Store::default();
        let worker = "grpc:19000";
        assert!(
            store.take(worker, &script_key(&[1, 2, 3]), None).is_none(),
            "nothing scripted"
        );
        assert_eq!(
            store.status(worker)["misses"],
            0,
            "no script yet: no miss counted"
        );

        assert!(
            !store.knows(worker) && store.knows(ALL),
            "the workers register their names"
        );

        store.workers.insert(worker.to_string());

        assert!(store.knows(worker));

        let keyed = parse(r#"{"input_ids": [1, 2, 3], "output_ids": [7]}"#).expect("keyed");
        let first = parse(r#"{"output_ids": [1]}"#).expect("queued");
        let second = parse(r#"{"output_ids": [2]}"#).expect("queued");
        let shared = parse(r#"{"output_ids": [3]}"#).expect("shared");
        store.enqueue(worker, vec![keyed, first, second]);
        assert_eq!(store.status(worker)["queued"], 2);
        store.enqueue(ALL, vec![shared]);

        let ids = |answer: Option<Answer>| answer.map(|a| a.output_ids);
        assert_eq!(
            ids(store.take(worker, &script_key(&[9]), None)),
            Some(vec![1])
        );
        assert_eq!(
            ids(store.take(worker, &script_key(&[9]), None)),
            Some(vec![2])
        );
        assert_eq!(
            ids(store.take(worker, &script_key(&[9]), None)),
            Some(vec![3]),
            "the shared queue"
        );
        assert_eq!(
            ids(store.take(worker, &script_key(&[1, 2, 3]), None)),
            Some(vec![7]),
            "the key"
        );
        assert_eq!(
            ids(store.take(worker, &script_key(&[1, 2, 3]), None)),
            Some(vec![7]),
            "a key stays"
        );
        assert!(store.take(worker, &script_key(&[9]), None).is_none());
        let state = store.status(worker);
        assert_eq!(
            (state["hits"].as_u64(), state["misses"].as_u64()),
            (Some(5), Some(1))
        );
        assert_eq!(store.status(ALL)["misses"], 1, "the totals");

        store.enqueue(
            worker,
            vec![parse(r#"{"output_ids": [4]}"#).expect("queued")],
        );
        store.clear(worker);
        assert_eq!(store.status(worker)["queued"], 0);
        assert!(
            store.take(worker, &script_key(&[9]), None).is_none(),
            "cleared"
        );
    }

    #[test]
    fn store_refuses_batch_for_each_source_and_misses_when_empty() {
        let mut store = Store::default();
        let worker = "http:18001";
        let other = "http:18002";
        store.start(worker);
        store.start(other);
        let misses = |s: &Store| s.status(worker)["misses"].as_u64();

        assert!(!store.refuses_batch_or_misses(worker));
        assert_eq!(misses(&store), Some(0), "inactive store records no miss");

        store.enqueue(worker, Vec::new());
        assert!(!store.refuses_batch_or_misses(worker));
        assert_eq!(misses(&store), Some(1), "empty enqueue still misses");

        store.enqueue(worker, vec![parse(r#"{"output_text": "own"}"#).unwrap()]);
        assert!(store.refuses_batch_or_misses(worker));
        assert_eq!(store.status(worker)["queued"], 1);
        assert_eq!(misses(&store), Some(1));
        store.clear(worker);
        assert!(!store.refuses_batch_or_misses(worker));
        assert_eq!(misses(&store), Some(2));

        store.enqueue(worker, vec![parse(r#"{"output_text": "drain"}"#).unwrap()]);
        assert!(store.take(worker, &script_key(&[1]), None).is_some());
        assert!(!store.refuses_batch_or_misses(worker));
        assert_eq!(misses(&store), Some(3));

        store.enqueue(ALL, vec![parse(r#"{"output_text": "shared"}"#).unwrap()]);
        assert!(store.refuses_batch_or_misses(worker));
        assert_eq!(store.status(ALL)["queued"], 1);
        assert_eq!(misses(&store), Some(3));
        store.clear(ALL);
        assert!(!store.refuses_batch_or_misses(worker));
        assert_eq!(misses(&store), Some(4));

        store.enqueue(
            worker,
            vec![parse(r#"{"prompt_contains": "apricot", "output_text": "m"}"#).unwrap()],
        );
        assert!(store.refuses_batch_or_misses(worker));
        assert_eq!(store.status(worker)["marked"], 1);
        assert_eq!(misses(&store), Some(4));
        store.clear(worker);
        assert!(!store.refuses_batch_or_misses(worker));
        assert_eq!(misses(&store), Some(5));

        store.enqueue(
            ALL,
            vec![parse(r#"{"prompt_contains": "bramble", "output_text": "sm"}"#).unwrap()],
        );
        assert!(store.refuses_batch_or_misses(worker));
        assert_eq!(store.status(ALL)["marked"], 1);
        assert_eq!(misses(&store), Some(5));
        store.clear(ALL);
        assert!(!store.refuses_batch_or_misses(worker));
        assert_eq!(misses(&store), Some(6));

        store.enqueue(
            other,
            vec![
                parse(r#"{"output_text": "other-q"}"#).unwrap(),
                parse(r#"{"prompt_contains": "quince", "output_text": "other-m"}"#).unwrap(),
            ],
        );
        assert!(!store.refuses_batch_or_misses(worker));
        assert_eq!(misses(&store), Some(7));
        assert_eq!(
            (
                store.status(other)["queued"].as_u64(),
                store.status(other)["marked"].as_u64()
            ),
            (Some(1), Some(1))
        );

        store.enqueue(
            worker,
            vec![parse(
                r#"{"input_ids": [9, 9], "output_ids": [1], "recorded": {"asked": {"stream": false}}}"#,
            )
            .unwrap()],
        );
        assert!(
            !store.refuses_batch_or_misses(worker),
            "an ask-named recording cannot be taken without an ask"
        );
        assert_eq!(store.status(worker)["keyed"], 1);
        assert_eq!(misses(&store), Some(8));

        store.enqueue(
            worker,
            vec![parse(r#"{"input_ids": [9, 9], "output_text": "keyed"}"#).unwrap()],
        );
        assert!(store.refuses_batch_or_misses(worker));
        assert_eq!(store.status(worker)["keyed"], 2);
        assert_eq!(misses(&store), Some(8));
    }

    #[test]
    fn a_name_bound_again_starts_with_nothing_of_its_predecessor() {
        let mut store = Store::default();
        let worker = "grpc:19002";
        let marked = |text: &str, id: u32| {
            parse(&format!(
                r#"{{"prompt_contains": "{text}", "output_ids": [{id}]}}"#
            ))
            .expect("an answer filed under a text")
        };
        let key = script_key(&[9]);
        store.start(worker);
        store.enqueue(
            worker,
            vec![
                parse(r#"{"output_ids": [1]}"#).expect("queued"),
                marked("quince", 4),
            ],
        );
        assert!(
            store.take(worker, &key, None).is_some(),
            "the queued answer"
        );
        assert!(store.take(worker, &key, None).is_none(), "a miss");
        let before = store.status(worker);
        assert_eq!(
            (
                before["hits"].as_u64(),
                before["misses"].as_u64(),
                before["marked"].as_u64()
            ),
            (Some(1), Some(1), Some(1)),
            "{before}"
        );

        store.start(worker);
        let after = store.status(worker);
        assert!(store.knows(worker), "still a worker of the process");
        assert_eq!(
            (after["queued"].as_u64(), after["marked"].as_u64()),
            (Some(0), Some(0)),
            "{after}"
        );
        assert_eq!(
            (after["hits"].as_u64(), after["misses"].as_u64()),
            (Some(0), Some(0)),
            "{after}"
        );

        store.enqueue(worker, vec![marked("apricot", 20), marked("bramble", 30)]);
        let ids = |answer: Option<Answer>| answer.map(|a| a.output_ids);
        assert_eq!(
            ids(store.take(worker, &key, Some("say bramble"))),
            Some(vec![30])
        );
        assert_eq!(
            ids(store.take(worker, &key, Some("say apricot"))),
            Some(vec![20])
        );
        assert!(
            store.take(worker, &key, Some("say say")).is_none(),
            "a miss"
        );
        let state = store.status(worker);
        assert_eq!(
            (
                state["marked"].as_u64(),
                state["hits"].as_u64(),
                state["misses"].as_u64()
            ),
            (Some(0), Some(2), Some(1)),
            "{state}"
        );
    }

    #[test]
    fn registering_a_name_again_starts_it_clean_on_the_process_store() {
        let worker = "grpc:19003";
        register(worker);
        enqueue(
            worker,
            vec![parse(r#"{"output_ids": [1]}"#).expect("queued")],
        )
        .expect("a known worker");
        assert!(take(worker, &[9]).is_some(), "the queued answer");
        assert!(take(worker, &[9]).is_none(), "a miss");
        let before = status(worker).expect("a known worker");
        assert_eq!(
            (before["hits"].as_u64(), before["misses"].as_u64()),
            (Some(1), Some(1)),
            "{before}"
        );

        register(worker);
        let after = status(worker).expect("still a known worker");
        assert_eq!(
            (
                after["queued"].as_u64(),
                after["hits"].as_u64(),
                after["misses"].as_u64()
            ),
            (Some(0), Some(0), Some(0)),
            "{after}"
        );
    }

    #[test]
    fn an_answer_filed_under_a_text_serves_the_first_prompt_that_holds_it_once() {
        let mut store = Store::default();
        let worker = "grpc:19001";
        store.workers.insert(worker.to_string());
        let marked = |text: &str, id: u32| {
            parse(&format!(
                r#"{{"prompt_contains": "{text}", "output_ids": [{id}]}}"#
            ))
            .expect("an answer filed under a text")
        };
        store.enqueue(ALL, vec![marked("apricot", 1), marked("bramble", 2)]);
        store.enqueue(worker, vec![marked("bramble", 3)]);
        assert_eq!(store.status(ALL)["marked"], 2);
        assert_eq!(store.status(worker)["marked"], 1);
        let key = script_key(&[9]);
        let ids = |answer: Option<Answer>| answer.map(|a| a.output_ids);

        assert_eq!(
            ids(store.take(worker, &key, Some("say cobalt"))),
            None,
            "a prompt that holds no filed text is a miss"
        );
        assert_eq!(
            ids(store.take(worker, &key, None)),
            None,
            "an unread prompt matches nothing"
        );
        assert_eq!(
            ids(store.take(worker, &key, Some("say bramble"))),
            Some(vec![3]),
            "the worker's own answer before the shared one"
        );
        assert_eq!(
            ids(store.take(worker, &key, Some("say bramble"))),
            Some(vec![2]),
            "then the shared one"
        );
        assert_eq!(
            ids(store.take(worker, &key, Some("say bramble"))),
            None,
            "each is served once"
        );
        store.enqueue(
            worker,
            vec![parse(r#"{"output_ids": [4]}"#).expect("queued")],
        );
        assert_eq!(
            ids(store.take(worker, &key, Some("say apricot"))),
            Some(vec![4]),
            "the queues come first"
        );
        let two = store
            .take_n(worker, &key, None, Some("say apricot"), 2)
            .expect("filled")
            .expect("scripted");
        assert_eq!(
            two.iter().map(|a| a.output_ids.clone()).collect::<Vec<_>>(),
            vec![vec![1], vec![1]],
            "a filed answer fills every choice, like a keyed one"
        );
        assert_eq!(store.status(ALL)["marked"], 0);
        let state = store.status(worker);
        assert_eq!(
            (state["hits"].as_u64(), state["misses"].as_u64()),
            (Some(5), Some(3))
        );

        store.enqueue(ALL, vec![marked("cobalt", 5)]);
        store.enqueue(worker, vec![marked("dahlia", 6)]);
        store.clear(worker);
        assert_eq!(
            store.status(worker)["marked"],
            0,
            "a worker's clear drops its own filed answers"
        );
        assert_eq!(store.status(ALL)["marked"], 1, "and not the shared ones");
        store.clear(ALL);
        assert_eq!(
            store.status(ALL)["marked"],
            0,
            "the shared clear drops them all"
        );
    }

    #[test]
    fn a_text_to_file_an_answer_under_is_one_of_the_prompts_handles_and_not_empty() {
        let filed = parse(r#"{"prompt_contains": "apricot", "output_ids": [1]}"#)
            .expect("an answer filed under a text");
        assert_eq!(
            (filed.key, filed.prompt_contains.as_deref()),
            (None, Some("apricot"))
        );
        assert!(parse(r#"{"prompt_contains": "", "output_ids": [1]}"#)
            .err()
            .expect("an empty text is refused")
            .contains("every prompt holds an empty text"));
        assert!(parse(r#"{"prompt_contains": 7, "output_ids": [1]}"#).is_err());
        assert!(
            parse(r#"{"prompt_contains": "apricot", "input_ids": [1], "output_ids": [1]}"#)
                .err()
                .expect("a text and a key exclude each other")
                .contains("exclude each other")
        );
        assert!(
            parse(r#"{"prompt_contains": "apricot", "key": "1:1", "output_ids": [1]}"#).is_err()
        );

        let mut store = Store::default();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("filed.jsonl");
        std::fs::write(
            &path,
            "{\"prompt_contains\": \"apricot\", \"output_ids\": [1]}\n",
        )
        .expect("write");
        assert!(store
            .load(&path)
            .expect_err("a script line is keyed by its prompt, never by a text")
            .contains("needs key or input_ids"));
    }

    #[test]
    fn more_logprobs_than_encoded_ids_are_refused() {
        use llm_tokenizer::{traits::Encoder, MockTokenizer};
        let tokenizer = MockTokenizer::new();
        let ids = tokenizer
            .encode("hello world", false)
            .expect("the mock tokenizer encodes")
            .token_ids()
            .len();
        let pieces: Vec<String> = "hello world".chars().map(|c| format!("\"{c}\"")).collect();
        let (count, pieces) = (pieces.len(), pieces.join(","));
        assert!(ids < count, "fewer ids than characters");
        let logprobs = vec!["-0.5"; count].join(",");
        let line = format!(r#"{{"output_text": [{pieces}], "logprobs": [{logprobs}]}}"#);
        let refused = parse(&line)
            .expect("an answer of a piece a character")
            .answer
            .encoded_with(&tokenizer)
            .expect_err("logprobs that outnumber the encoded ids are refused");
        let counts = format!("{count} logprobs for {ids} encoded ids");
        assert!(refused.starts_with(&counts), "{refused}");
        assert!(refused.contains("give output_ids"), "{refused}");
    }

    #[test]
    fn fewer_logprobs_than_encoded_ids_are_refused() {
        use llm_tokenizer::{traits::Encoder, MockTokenizer};
        let tokenizer = MockTokenizer::new();
        let ids = tokenizer
            .encode("Hello world", false)
            .expect("the mock tokenizer encodes")
            .token_ids()
            .len();
        assert!(ids > 1, "more ids than the one logprob");
        let refused = parse(r#"{"output_text": "Hello world", "logprobs": [-0.5]}"#)
            .expect("an answer of one piece")
            .answer
            .encoded_with(&tokenizer)
            .expect_err("logprobs that fall short of the encoded ids are refused");
        let counts = format!("1 logprobs for {ids} encoded ids");
        assert!(refused.starts_with(&counts), "{refused}");
        assert!(refused.contains("give output_ids"), "{refused}");
    }

    #[test]
    fn sampled_logprobs_are_made_up_once_the_ids_are_known() {
        use llm_tokenizer::MockTokenizer;
        let tokenizer = MockTokenizer::new();
        let answer = parse(r#"{"output_text": "hello world", "logprobs": "sampled"}"#)
            .expect("answer")
            .answer;
        assert_eq!(answer.logprobs, None, "nothing before the encode");
        let encoded = answer.encoded_with(&tokenizer).expect("encoded");
        let logprobs = encoded.logprobs.expect("one logprob per id");
        assert_eq!(logprobs.len(), encoded.output_ids.len());
        assert!(logprobs.iter().all(|lp| *lp < 0.0));
        let with_ids = parse(r#"{"output_ids": [4, 5], "logprobs": "sampled"}"#)
            .expect("answer")
            .answer
            .encoded_with(&tokenizer)
            .expect("encoded");
        assert_eq!(with_ids.logprobs, Some(vec![-0.125, -0.25]));
        assert_eq!(with_ids.token_frames().len(), 2, "one logprob per frame");
        assert!(parse(r#"{"output_text": "x", "logprobs": "random"}"#).is_err());
    }

    #[test]
    fn an_answer_scripted_with_ids_gets_its_sampled_logprobs_on_the_wire() {
        let worker = "zmq:sampled-logprobs";
        register(worker);
        let scripted = parse(
            r#"{"input_ids": [4101, 4102, 4103], "output_ids": [4, 5], "logprobs": "sampled"}"#,
        )
        .expect("answer");
        assert!(enqueue(worker, vec![scripted]).is_some());
        let answer = take_ids(&Config::default(), worker, &[4101, 4102, 4103])
            .expect("nothing to encode, so no tokenizer is needed")
            .expect("the scripted answer");
        assert_eq!(answer.output_ids, vec![4, 5]);
        assert_eq!(answer.logprobs, Some(vec![-0.125, -0.25]));
        assert_eq!(answer.token_frames().len(), 2, "one logprob per frame");
    }

    #[test]
    fn the_output_table_holds_the_ids_the_tokenizer_decodes() {
        use llm_tokenizer::MockTokenizer;
        let words: Vec<(String, u32)> = (100..164).map(|id| (format!("w{id}"), id)).collect();
        let words: Vec<(&str, u32)> = words
            .iter()
            .map(|(word, id)| (word.as_str(), *id))
            .collect();
        // The mock tokenizer holds `<bos>` (1,000), which it skips as a special token, and three
        // plain tokens from 1,001; `</s>` takes the end-of-sequence id (999) and decodes to its
        // text.
        let tokenizer = MockTokenizer::new()
            .with_tokens(&words)
            .with_tokens(&[("\u{fffd}", 2_500)])
            .with_eos_token("</s>");
        let table = output_table_of(&tokenizer).0.expect("a table");
        assert_eq!(table.len(), 30_000);
        assert!(
            table
                .iter()
                .all(|id| (100..164).contains(id) || (1_001..1_004).contains(id)),
            "only ids that decode"
        );
        let kept: Vec<u32> = (100..164).collect();
        assert_eq!(&table[..64], &kept[..], "an id that decodes stays");
        assert_eq!(table[1_001 - 100], 1_001);
        assert_ne!(table[999 - 100], 999, "the end-of-sequence id");
        assert_ne!(table[1_000 - 100], 1_000, "a special token");
        assert_ne!(table[2_500 - 100], 2_500, "a part of a character");
    }

    #[test]
    fn a_workers_engine_takes_the_table_of_its_local_tokenizer() {
        let dir = tempfile::tempdir().expect("temp dir");
        let late = Config {
            tokenizer_path: dir.path().join("late").display().to_string(),
            ..Config::default()
        };
        std::fs::create_dir(&late.tokenizer_path).expect("a folder");
        assert!(late.engine_for("grpc:19000").output_table.is_none());
        let vocab: Vec<String> = (0..300).map(|id| format!(r#""w{id}":{id}"#)).collect();
        let special = r#"{"id":300,"content":"</s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}"#;
        let model = format!(
            r#"{{"type":"WordLevel","vocab":{{{}}},"unk_token":"w0"}}"#,
            vocab.join(",")
        );
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[{special}],"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":null,"model":{model}}}"#
        );
        std::fs::write(dir.path().join("tokenizer.json"), &json).expect("tokenizer.json");
        std::fs::write(
            Path::new(&late.tokenizer_path).join("tokenizer.json"),
            &json,
        )
        .expect("tokenizer.json");
        assert!(tokenizer(&late).is_ok(), "the files written later load");
        let cfg = Config {
            tokenizer_path: dir.path().display().to_string(),
            ..Config::default()
        };
        let table = cfg.engine_for("grpc:19000").output_table.expect("a table");
        assert_eq!(table.len(), 30_000);
        assert!(
            table.iter().all(|id| (100..300).contains(id)),
            "ids of the vocabulary, its special token left out"
        );
        assert_eq!(table[0], 100, "an id that decodes stays");

        let unnamed = Config {
            tokenizer_path: "no-such-tokenizer".to_string(),
            ..Config::default()
        };
        assert!(unnamed.engine_for("grpc:19000").output_table.is_none());
    }

    fn write_word_tokenizer(dir: &str, size: u32) {
        let vocab: Vec<String> = (0..size).map(|id| format!(r#""w{id}":{id}"#)).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{{"type":"Whitespace"}},"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"w0"}}}}"#,
            vocab.join(",")
        );
        std::fs::write(Path::new(dir).join("tokenizer.json"), json).expect("tokenizer.json");
    }

    #[test]
    fn local_tokenizer_files_that_give_no_table_owe_a_warning() {
        let dir = tempfile::tempdir().expect("temp dir");
        let at = |name: &str| {
            let cfg = Config {
                tokenizer_path: dir.path().join(name).display().to_string(),
                ..Config::default()
            };
            std::fs::create_dir(&cfg.tokenizer_path).expect("a folder");
            cfg
        };

        let unloadable = at("unloadable");
        let (table, warning) = build_output_table(&unloadable);
        assert!(table.is_none());
        let warning = warning.expect("files that do not load");
        assert!(
            warning.starts_with(&format!("tokenizer {}: ", unloadable.tokenizer_path)),
            "{warning}"
        );
        assert!(
            warning.ends_with(": synthetic output keeps the IDs drawn"),
            "{warning}"
        );

        let small = at("small");
        write_word_tokenizer(&small.tokenizer_path, 50);
        let (table, warning) = build_output_table(&small);
        assert!(table.is_none());
        assert_eq!(
            warning,
            Some(format!(
                "tokenizer {}: decodes no ID of the synthetic output range: \
                 synthetic output keeps the IDs drawn",
                small.tokenizer_path
            ))
        );

        let decoding = at("decoding");
        write_word_tokenizer(&decoding.tokenizer_path, 300);
        let (table, warning) = build_output_table(&decoding);
        assert!(table.is_some());
        assert_eq!(warning, None, "files that give a table");

        let hub = Config {
            tokenizer_path: "no-such-org/no-such-model".to_string(),
            ..Config::default()
        };
        assert_eq!(build_output_table(&hub), (None, None), "no local file");
    }

    #[test]
    fn an_http_workers_engine_takes_the_table_of_its_local_tokenizer() {
        let dir = tempfile::tempdir().expect("temp dir");
        let cfg = Config {
            tokenizer_path: dir.path().display().to_string(),
            ..Config::default()
        };
        assert!(cfg.engine_for("http:18000").output_table.is_none());
        write_word_tokenizer(&cfg.tokenizer_path, 300);
        let grpc = cfg
            .engine_for("grpc:19000")
            .output_table
            .expect("late-arriving tokenizer loads for gRPC");
        let http = cfg
            .engine_for("http:18001")
            .output_table
            .expect("and for a later HTTP worker");
        assert_eq!(http, grpc);

        let unnamed = Config {
            tokenizer_path: "no-such-tokenizer".to_string(),
            ..Config::default()
        };
        assert!(unnamed.engine_for("http:18000").output_table.is_none());
        assert!(unnamed.engine_for("http:18001").output_table.is_none());
    }

    #[test]
    fn output_table_cache_retries_failed_loads_and_warns_once() {
        let dir = tempfile::tempdir().expect("temp dir");
        let late = Config {
            tokenizer_path: dir.path().join("late").display().to_string(),
            ..Config::default()
        };
        std::fs::create_dir(&late.tokenizer_path).expect("late dir");
        let mut cache = OutputTableCache::default();

        let (first, warn1) = cache.resolve(&late);
        assert!(
            first.is_none() && warn1.is_some(),
            "first failed local load warns"
        );
        let (second, warn2) = cache.resolve(&late);
        assert!(
            second.is_none() && warn2.is_none(),
            "second failed load does not re-warn"
        );
        assert!(!cache.tables.contains_key(&late.tokenizer_path));

        write_word_tokenizer(&late.tokenizer_path, 300);
        let (table, warn3) = cache.resolve(&late);
        assert!(table.is_some() && warn3.is_none());
        assert!(cache.tables.contains_key(&late.tokenizer_path));

        let small = Config {
            tokenizer_path: dir.path().join("small").display().to_string(),
            ..Config::default()
        };
        std::fs::create_dir(&small.tokenizer_path).expect("small dir");
        write_word_tokenizer(&small.tokenizer_path, 50);
        let (none1, warn_small) = cache.resolve(&small);
        assert!(none1.is_none() && warn_small.is_some());
        assert!(
            cache.tables.get(&small.tokenizer_path) == Some(&None),
            "definitive None from a loaded tokenizer is cached"
        );
        let (none2, warn_small2) = cache.resolve(&small);
        assert!(none2.is_none() && warn_small2.is_none());

        let non_local = Config {
            tokenizer_path: "no-such-org/no-such-model".to_string(),
            ..Config::default()
        };
        assert_eq!(cache.resolve(&non_local), (None, None));
        assert_eq!(cache.resolve(&non_local), (None, None));
        assert!(!cache.tables.contains_key(&non_local.tokenizer_path));
    }

    #[test]
    fn alternatives_need_one_logprob_a_position() {
        let answer = parse(r#"{"output_ids": [4, 5], "output_text": "hello world"}"#)
            .expect("answer")
            .answer;
        assert_eq!(answer.top_logprobs(&[4, 5], &[-0.5, -1.0], 2).len(), 2);
        assert!(answer.top_logprobs(&[4, 5], &[-0.5], 2).is_empty());
        assert!(answer.top_logprobs(&[4], &[-0.5, -1.0], 2).is_empty());
        assert!(answer.top_logprobs(&[4, 5], &[-0.5, -1.0], 0).is_empty());

        let pieces = ["hello".to_string(), " world".to_string()];
        assert_eq!(answer.top_pieces(&pieces, &[-0.5, -1.0], 2).len(), 2);
        assert!(answer.top_pieces(&pieces, &[-0.5], 2).is_empty());
        assert!(answer.top_pieces(&pieces[..1], &[-0.5, -1.0], 2).is_empty());
        assert!(answer.top_pieces(&pieces, &[-0.5, -1.0], 0).is_empty());
    }

    thread_local! {
        static COMPARES: Cell<u64> = const { Cell::new(0) };
        static HASHES: Cell<u64> = const { Cell::new(0) };
    }

    #[derive(Clone, Debug)]
    struct Counted(u32);

    impl PartialEq for Counted {
        fn eq(&self, other: &Self) -> bool {
            COMPARES.with(|compares| compares.set(compares.get() + 1));
            self.0 == other.0
        }
    }

    impl Eq for Counted {}

    impl Hash for Counted {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            HASHES.with(|hashes| hashes.set(hashes.get() + 1));
            self.0.hash(state);
        }
    }

    #[test]
    fn a_table_asked_for_one_position_hashes_nothing() {
        let pool = (0..8_000).map(Counted).collect::<Vec<_>>();
        COMPARES.with(|compares| compares.set(0));
        HASHES.with(|hashes| hashes.set(0));
        TopTable::new(5).top(&pool, &pool[0], -0.5);
        assert!(COMPARES.with(Cell::get) < 20);
        assert_eq!(HASHES.with(Cell::get), 0);
    }

    #[test]
    fn alternatives_of_a_whole_answer_grow_with_its_length() {
        fn compares(pool: &[Counted]) -> u64 {
            let mut table = TopTable::new(5);
            COMPARES.with(|compares| compares.set(0));
            for sampled in pool {
                table.top(pool, sampled, -0.5);
            }
            COMPARES.with(Cell::get)
        }
        let distinct = |len: u32| (0..len).map(Counted).collect::<Vec<_>>();
        let one_entry = |len: u32| (0..len).map(|_| Counted(7)).collect::<Vec<_>>();
        for (shape, short, long) in [
            (
                "all distinct",
                compares(&distinct(1_000)),
                compares(&distinct(8_000)),
            ),
            (
                "one entry",
                compares(&one_entry(1_000)),
                compares(&one_entry(8_000)),
            ),
        ] {
            assert!(
                long < 16 * short,
                "{shape}: {short} compares at 1,000 entries, {long} at 8,000"
            );
        }
    }

    #[test]
    fn a_table_walks_the_pool_from_an_entrys_first_place() {
        let pool = [3, 1, 3, 2, 1, 4];
        let mut three = TopTable::new(3);
        for (sampled, picked) in [
            (3, [3, 1, 2]),
            (1, [1, 3, 2]),
            (2, [2, 1, 4]),
            (4, [4, 3, 1]),
            (9, [9, 3, 1]),
            (3, [3, 1, 2]),
        ] {
            assert_eq!(three.top(&pool, &sampled, -1.0).0, picked, "{sampled}");
        }
        assert_eq!(three.top(&pool, &2, -1.0).1, [-1.0, -1.5, -2.0]);
        assert_eq!(TopTable::new(6).top(&pool, &2, -1.0).0, [2, 1, 4, 3]);
    }

    #[test]
    fn sampled_logprobs_repeat_after_eight_values() {
        use llm_tokenizer::MockTokenizer;
        let ids: Vec<u32> = (1..=16).collect();
        let sampled = parse(&format!(
            r#"{{"output_ids": {ids:?}, "logprobs": "sampled"}}"#
        ))
        .expect("answer")
        .answer
        .encoded_with(&MockTokenizer::new())
        .expect("encoded");
        let cycle = [-0.125_f32, -0.25, -0.375, -0.5, -0.625, -0.75, -0.875, -1.0];
        assert_eq!(sampled.logprobs, Some([cycle, cycle].concat()));
    }

    #[test]
    fn a_text_only_answer_takes_its_ids_from_the_tokenizer() {
        use llm_tokenizer::{traits::Encoder, MockTokenizer};
        let tokenizer = MockTokenizer::new();
        let expected: Vec<u32> = tokenizer
            .encode("hello world", false)
            .expect("the mock tokenizer encodes")
            .token_ids()
            .to_vec();
        assert!(!expected.is_empty());

        let text_only = parse(r#"{"output_text": "hello world"}"#)
            .expect("answer")
            .answer;
        let encoded = text_only.encoded_with(&tokenizer).expect("encoded");
        assert_eq!(encoded.output_ids, expected);
        assert_eq!(encoded.text(), "hello world", "the text stays");
        if expected.len() != 1 {
            let with_logprob = parse(r#"{"output_text": "hello world", "logprobs": [-0.5]}"#)
                .expect("answer")
                .answer;
            let refused = with_logprob
                .encoded_with(&tokenizer)
                .expect_err("per-piece logprobs that do not align with the ids are refused");
            assert!(refused.contains("give output_ids"), "{refused}");
        }

        let with_ids = parse(r#"{"output_ids": [4, 5], "output_text": "hello world"}"#)
            .expect("answer")
            .answer;
        let kept = with_ids.clone().encoded_with(&tokenizer).expect("kept");
        assert_eq!(kept, with_ids, "an answer with ids is not re-encoded");
        let ids_only = parse(r#"{"output_ids": [4, 5]}"#).expect("answer").answer;
        assert_eq!(
            ids_only.clone().encoded_with(&tokenizer).expect("kept"),
            ids_only
        );
    }

    #[test]
    fn encode_for_wire_stores_zero_id_text_as_an_empty_answer() {
        let dir = tempfile::tempdir().expect("temp dir");
        std::fs::write(
            dir.path().join("tokenizer.json"),
            r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"one":1,"two":2},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
        )
        .expect("write tokenizer");
        let cfg = Config {
            tokenizer_path: dir.path().display().to_string(),
            ..Config::default()
        };
        let try_encode = |raw| encode_for_wire(&cfg, "w", parse(raw).expect("answer").answer);
        let empty = try_encode(r#"{"output_text": ""}"#).expect("empty");
        for raw in [
            r#"{"output_text": "   "}"#,
            r#"{"output_text": [" ", " "]}"#,
        ] {
            let encoded = try_encode(raw).expect("encoded");
            assert!(encoded.output_ids.is_empty(), "{raw}");
            assert_eq!(encoded.completion_tokens(), 0, "{raw}");
            assert_eq!(encoded, empty, "{raw}");
            for limit in [0, 1] {
                let cut = encoded.clone().cut_to(Some(limit));
                assert_eq!(cut.completion_tokens(), 0, "{raw} limit={limit}");
                assert_eq!(cut.finish_reason, "stop", "{raw} limit={limit}");
            }
        }
        assert!(try_encode(r#"{"output_text": "   ", "logprobs": [-0.5]}"#).is_err());
        let stated = try_encode(r#"{"output_text": "   ", "completion_tokens": 3}"#).expect("ok");
        assert_eq!(stated.output_text.as_deref(), Some(&[][..]));
        assert_eq!(stated.completion_tokens(), 3);
        let ids = try_encode(r#"{"output_text": "one two"}"#).expect("encoded");
        assert_eq!(ids.output_ids, [1, 2]);
        assert_eq!(ids.text(), "one two");
        let kept = parse(r#"{"output_text": "   "}"#)
            .expect("answer")
            .answer
            .encoded_with(tokenizer(&cfg).expect("tokenizer").as_ref())
            .expect("encoded");
        assert!(kept.output_ids.is_empty());
        assert_eq!(kept.text(), "   ");
    }

    #[test]
    fn a_script_file_loads_once_and_needs_a_key_per_line() {
        let mut store = Store::default();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("script.jsonl");
        std::fs::write(
            &path,
            "{\"input_ids\": [5, 6], \"output_ids\": [8, 9], \"finish_reason\": \"length\"}\n\n{\"key\": \"1:4\", \"output_text\": \"four\"}\n",
        )
        .expect("write");
        assert_eq!(store.load(&path).expect("loads"), 2);
        std::fs::remove_file(&path).expect("remove the script: a second load does not read it");
        assert_eq!(
            store.load(&path).expect("loads again"),
            2,
            "a second load is a no-op"
        );
        assert_eq!(store.keyed.len(), 2);
        let answer = store
            .take("http:9000", &script_key(&[5, 6]), None)
            .expect("the keyed answer");
        assert_eq!(
            (answer.output_ids, answer.finish_reason),
            (vec![8, 9], "length".to_string())
        );
        assert_eq!(
            store
                .take("zmq:0", &script_key(&[4]), None)
                .map(|a| a.text()),
            Some("four".to_string())
        );

        let unkeyed = dir.path().join("unkeyed.jsonl");
        std::fs::write(&unkeyed, "{\"output_ids\": [1]}\n").expect("write");
        let error = store
            .load(&unkeyed)
            .expect_err("a line without a key is refused");
        assert!(error.contains("needs key or input_ids"), "{error}");
        assert!(store.load(&dir.path().join("missing.jsonl")).is_err());
    }

    #[test]
    fn a_file_of_hand_written_answers_is_read_alone() {
        let mut store = Store::default();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("answers.jsonl");
        let row = "{\"input_ids\": [5, 6], \"output_ids\": [8, 9]}\n";
        std::fs::write(&path, row).expect("write");
        std::fs::write(dir.path().join("answers.info.jsonl"), row).expect("write");
        assert_eq!(store.load(&path).expect("loads"), 1);
        assert!(store.info.is_empty());
    }

    #[test]
    fn the_readers_of_an_info_answer_hold_the_bytes_the_store_keeps() {
        let (answer, fetch) = ("/the.Readers/GetModelInfo", "/the.Readers/GetTokenizer");
        {
            let mut store = store();
            store.activate();
            for call in [answer, fetch] {
                let kept = Info::kept(call, vec![0x04, 0x0a, 0x02, 0x61, 0x62]);
                store.info.insert(call.to_string(), kept);
            }
        }
        let read = || recorded_info(answer).expect("the answer is kept");
        let (one, other) = (read(), read());
        assert_eq!(one, other);
        assert_eq!(
            one.as_ptr(),
            other.as_ptr(),
            "each reader holds a copy of its own of the answer"
        );
        let read = || {
            let chunks = recorded_fetch(fetch).expect("the fetch is kept");
            chunks.expect("it decodes")
        };
        let (one, other) = (read(), read());
        assert_eq!(one, other);
        assert_eq!(
            one.as_ptr(),
            other.as_ptr(),
            "each fetch holds a copy of its own of the chunks"
        );
    }

    #[test]
    fn a_tokenizer_fetch_that_does_not_decode_is_found_as_its_record_is_loaded() {
        let dir = tempfile::tempdir().expect("temp dir");
        let record = dir.path().join("record.jsonl");
        std::fs::write(&record, "").expect("write");
        let (whole, cut) = ("040a026162", "040a026162100a");
        let info = [
            ("/a.Service/GetTokenizer", whole),
            ("/b.Service/GetTokenizer", cut),
            ("/b.Service/GetModelInfo", cut),
        ]
        .map(|(call, hex)| format!("{{\"path\": \"{call}\", \"answer_hex\": \"{hex}\"}}\n"))
        .concat();
        std::fs::write(dir.path().join("record.info.jsonl"), info).expect("write");
        let mut store = Store::default();
        assert_eq!(store.load(&record).expect("loads"), 0);
        let fetch = |call: &str| store.info.get(call).expect("the answer is kept").fetch();
        assert_eq!(
            fetch("/a.Service/GetTokenizer")
                .expect("it decodes")
                .as_ref(),
            [0x04, 0x0a, 0x02, 0x61, 0x62]
        );
        let status = fetch("/b.Service/GetTokenizer").expect_err("a record cut short");
        assert_eq!(status.code(), tonic::Code::Internal);
        assert!(
            status.message().starts_with("the recorded tokenizer: "),
            "{}",
            status.message()
        );
        let other = store.info.get("/b.Service/GetModelInfo");
        assert_eq!(other.expect("the answer is kept").unread, None);
    }

    #[test]
    fn a_file_with_no_line_is_a_recording_beside_the_info_file_of_a_recorder() {
        let dir = tempfile::tempdir().expect("temp dir");
        let record = dir.path().join("record.jsonl");
        std::fs::write(&record, "").expect("write");
        std::fs::write(dir.path().join("record.info.jsonl"), "").expect("write");
        let mut store = Store::default();
        assert_eq!(store.load(&record).expect("loads"), 0);
        assert!(store.recorded, "every request misses this recording");
        let script = dir.path().join("script.jsonl");
        std::fs::write(&script, "").expect("write");
        let mut store = Store::default();
        assert_eq!(store.load(&script).expect("loads"), 0);
        assert!(!store.recorded);
    }

    #[test]
    fn a_recorded_line_is_filed_under_its_prompt_and_what_its_request_asked() {
        let streamed = json!({"stream": true, "max_new_tokens": 16});
        let reordered: Value =
            serde_json::from_str(r#"{"max_new_tokens": 16, "stream": true}"#).expect("json");
        assert_eq!(ask_fold(&streamed), ask_fold(&reordered));
        let plain = json!({"stream": false, "max_new_tokens": 16});
        assert_ne!(ask_fold(&streamed), ask_fold(&plain));
        let on_one_wire = json!({"temperature": null, "top_k": 0, "seed": 7, "top_p": 0.95});
        let on_another = json!({"temperature": 1.0, "top_k": -1, "seed": null, "top_p": 0.95});
        let cooler = json!({"temperature": 0.5, "top_k": 0, "seed": 7, "top_p": 0.95});
        assert_eq!(ask_fold(&on_one_wire), ask_fold(&on_another));
        assert_ne!(ask_fold(&on_one_wire), ask_fold(&cooler));

        let mut store = Store::default();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("record.jsonl");
        let line = |output: u32, asked: &Value| {
            json!({"input_ids": [5, 6], "output_ids": [output], "recorded": {"asked": asked}})
                .to_string()
        };
        std::fs::write(
            &path,
            [
                line(1, &streamed),
                line(2, &plain),
                line(3, &reordered),
                r#"{"input_ids": [7], "output_ids": [8]}"#.to_string(),
                r#"{"input_ids": [7], "output_ids": [9]}"#.to_string(),
            ]
            .join("\n"),
        )
        .expect("write");
        std::fs::write(
            dir.path().join("record.info.jsonl"),
            r#"{"path": "/a.Service/GetModelInfo", "answer_hex": "0a01ff"}"#,
        )
        .expect("write");
        assert_eq!(store.load(&path).expect("loads"), 5);
        assert!(store.recorded);
        assert_eq!(
            store
                .info
                .get("/a.Service/GetModelInfo")
                .map(|info| &info.bytes),
            Some(&Bytes::from_static(&[0x0a, 0x01, 0xff]))
        );

        let worker = "grpc:9000";
        let key = script_key(&[5, 6]);
        let mut served = |ask: &Value| {
            store
                .take_n(worker, &key, Some(ask_fold(ask)), None, 1)
                .expect("one choice")
                .map(|answers| answers[0].output_ids.clone())
        };
        assert_eq!(served(&plain), Some(vec![2]));
        assert_eq!(served(&streamed), Some(vec![1]));
        assert_eq!(served(&streamed), Some(vec![3]));
        assert_eq!(served(&streamed), Some(vec![1]));
        assert_eq!(served(&plain), Some(vec![2]));
        assert_eq!(served(&json!({"stream": true, "max_new_tokens": 17})), None);
        assert!(store.take(worker, &key, None).is_none());
        assert_eq!(store.misses.get(worker), Some(&2));

        let by_hand = script_key(&[7]);
        for ask in [None, Some(ask_fold(&streamed))] {
            let answers = store
                .take_n(worker, &by_hand, ask, None, 1)
                .expect("one choice")
                .expect("the keyed answer");
            assert_eq!(answers[0].output_ids, vec![9]);
        }
    }

    #[test]
    fn cuts_that_add_up_past_any_count_are_refused() {
        let wrapped = format!(
            r#"{{"output_ids": [1, 2, 3], "chunks": [{}, 4]}}"#,
            usize::MAX
        );
        assert!(parse(&wrapped).is_err());

        let mut built = parse(r#"{"output_ids": [1, 2, 3]}"#)
            .expect("an answer of three tokens")
            .answer;
        built.chunks = Some(vec![usize::MAX, 4]);
        let streamed: usize = (built.token_frames().iter())
            .map(|frame| frame.ids.len())
            .sum();
        assert_eq!(streamed, 3);
    }

    #[test]
    fn a_choice_is_left_open_by_a_status_whose_line_states_no_completion() {
        for (line, open) in [
            (r#"{"output_ids": [1], "status": {"code": 14}}"#, true),
            (
                r#"{"output_ids": [1], "status": {"code": 14}, "finish_reason": "error"}"#,
                true,
            ),
            (
                r#"{"output_ids": [1], "status": {"code": 14}, "finish_reason": "stop"}"#,
                false,
            ),
            (r#"{"output_ids": [1], "finish_reason": "error"}"#, false),
            (r#"{"output_ids": [1]}"#, false),
        ] {
            let answer = parse(line).expect("answer").answer;
            assert_eq!(answer.left_open(), open, "{line}");
        }
    }

    #[test]
    fn a_status_states_the_code_of_a_failure() {
        let stating = |code: i32| {
            parse(&format!(
                r#"{{"output_text": "", "status": {{"code": {code}}}}}"#
            ))
        };
        for code in [0, 17, -1] {
            assert!(
                stating(code).is_err_and(|refused| refused.contains("1 to 16")),
                "code {code} is no code of a failure"
            );
        }
        for code in [1, 16] {
            let status = stating(code).expect("the code of a failure").answer.status;
            assert_eq!(status.map(|status| status.code), Some(code));
        }
    }

    #[test]
    fn a_recorded_count_of_complete_ids_holds_a_completed_choice() {
        for (complete_ids, open) in [
            (json!(2), false),
            (json!(0), false),
            (Value::Null, true),
            (json!("2"), true),
            (json!(-1), true),
        ] {
            let line = json!({
                "output_ids": [1], "status": {"code": 14}, "finish_reason": "error",
                "recorded": {"complete_ids": complete_ids},
            });
            let answer = Answer::parse(&line).expect("answer").answer;
            assert_eq!(answer.left_open(), open, "{line}");
        }
    }

    #[test]
    fn a_cut_of_no_tokens_is_a_frame_and_a_stated_count_is_the_one_reported() {
        let opened = parse(r#"{"output_text": "", "chunks": [0], "completion_tokens": 1}"#)
            .expect("a cut of no tokens")
            .answer;
        let frames = opened.token_frames();
        assert_eq!(frames.len(), 1);
        assert!(frames[0].ids.is_empty() && frames[0].last);
        assert_eq!(opened.completion_tokens(), 1);

        let cuts = parse(r#"{"output_ids": [1, 2, 3], "chunks": [0, 2, 0, 1]}"#)
            .expect("empty cuts among the others")
            .answer;
        let sizes: Vec<usize> = (cuts.token_frames().iter())
            .map(|frame| frame.ids.len())
            .collect();
        assert_eq!(sizes, [0, 2, 0, 1]);
        assert_eq!(cuts.completion_tokens(), 3);
        assert!(parse(r#"{"output_ids": [1, 2], "chunks": [1]}"#).is_err());

        for (stated, empty_frames) in [("[]", 0), ("[0]", 1), ("[0, 0]", 2)] {
            let alone = parse(&format!(
                r#"{{"output_ids": [7, 8, 9], "chunks": {stated}}}"#
            ))
            .expect("cuts that hold none of the output")
            .answer;
            let frames = alone.chunk_frames();
            assert_eq!(frames.len(), empty_frames, "{stated}");
            assert!(frames.iter().all(|frame| frame.ids.is_empty()), "{stated}");
            assert_eq!(
                frames.last().map(|frame| frame.last),
                (empty_frames > 0).then_some(true)
            );
            let sizes: Vec<usize> = (alone.token_frames().iter())
                .map(|frame| frame.ids.len())
                .collect();
            assert_eq!(sizes, [1, 1, 1], "{stated}");
            assert_eq!(alone.completion_tokens(), 3);
        }
        assert_eq!(cuts.chunk_frames(), cuts.token_frames());
        let text = parse(r#"{"output_text": "ab", "chunks": [0, 0]}"#)
            .expect("cuts that hold none of a text output")
            .answer;
        let sizes: Vec<usize> = (text.chunk_frames().iter())
            .map(|frame| frame.ids.len() + frame.pieces.len())
            .collect();
        assert_eq!(sizes, [0, 0]);

        let cut = parse(r#"{"output_ids": [1, 2, 3], "completion_tokens": 4}"#)
            .expect("a stated count")
            .answer
            .cut_to(Some(2));
        assert_eq!(cut.completion_tokens(), 2);
    }

    #[test]
    fn cut_to_drops_text_pieces_and_logprobs_that_are_not_one_per_unit() {
        let answer = |raw: &str| parse(raw).expect("answer").answer;
        let ids_pieces = answer(r#"{"output_ids":[10,11,12],"output_text":["a","b","c"]}"#);
        let mut two_lp = ids_pieces.clone();
        two_lp.logprobs = Some(vec![-0.1, -0.2]);
        let rows = [
            (
                "ids only",
                answer(r#"{"output_ids":[10,11,12],"matched_stop":12,"token_id_logprobs":[-0.4]}"#),
                true,
                0,
                0,
            ),
            (
                "pieces only",
                answer(r#"{"output_text":["a","b","c"],"matched_stop":"\n"}"#),
                false,
                3,
                0,
            ),
            ("3 ids + 3 pieces", ids_pieces, true, 3, 0),
            (
                "3 ids + 1 piece",
                answer(
                    r#"{"output_ids":[10,11,12],"output_text":"abc","token_id_logprobs":[-0.4]}"#,
                ),
                true,
                1,
                0,
            ),
            (
                "3 ids + 1 piece + 3 logprobs",
                answer(
                    r#"{"output_ids":[10,11,12],"output_text":"abc","logprobs":[-0.1,-0.2,-0.3]}"#,
                ),
                true,
                1,
                3,
            ),
            ("3 ids + 3 pieces + 2 logprobs", two_lp, true, 3, 2),
        ];
        for (name, base, has_ids, piece_len, lp_len) in rows {
            for limit in [Some(0), Some(1), Some(2), Some(3), None] {
                let cut = base.clone().cut_to(limit);
                let Some(n) = limit.filter(|&n| n < 3) else {
                    assert_eq!(cut, base, "{name} uncut at {limit:?}");
                    assert_eq!(
                        (cut.completion_tokens(), cut.finish_reason.as_str()),
                        (3, "stop")
                    );
                    continue;
                };
                let n = n as usize;
                let exp_ids = if has_ids {
                    vec![10, 11, 12][..n].to_vec()
                } else {
                    Vec::new()
                };
                let exp_text = (piece_len == 3).then(|| {
                    ["a", "b", "c"][..n]
                        .iter()
                        .map(|s| (*s).to_string())
                        .collect()
                });
                let exp_lp = (lp_len == 3).then(|| vec![-0.1, -0.2, -0.3][..n].to_vec());
                assert_eq!(cut.output_ids, exp_ids, "{name} ids at {n}");
                assert_eq!(cut.output_text, exp_text, "{name} pieces at {n}");
                assert_eq!(cut.logprobs, exp_lp, "{name} logprobs at {n}");
                assert_eq!(cut.completion_tokens(), n as u32, "{name} count at {n}");
                assert_eq!(
                    (cut.finish_reason.as_str(), cut.matched_stop),
                    ("length", None)
                );
                assert_eq!(
                    cut.token_id_logprobs, base.token_id_logprobs,
                    "{name} at {n}"
                );
            }
        }
    }

    #[test]
    fn cut_to_after_encoded_with_drops_unmatched_text_and_reports_zero_at_limit_zero() {
        let encoded = parse(r#"{"output_text": "Hello world test"}"#)
            .expect("answer")
            .answer
            .encoded_with(&llm_tokenizer::MockTokenizer::new())
            .expect("encoded");
        assert!(
            encoded.output_ids.len() > 1,
            "ids: {:?}",
            encoded.output_ids
        );
        let zero = encoded.clone().cut_to(Some(0));
        assert_eq!(
            (
                zero.output_ids.len(),
                zero.output_text.as_ref(),
                zero.completion_tokens(),
                zero.finish_reason.as_str(),
            ),
            (0, None, 0, "length")
        );
        let one = encoded.cut_to(Some(1));
        assert_eq!(
            (
                one.output_ids.len(),
                one.output_text.as_ref(),
                one.completion_tokens(),
                one.finish_reason.as_str(),
            ),
            (1, None, 1, "length")
        );
    }

    #[test]
    fn http_cut_refusal_refuses_only_positive_cuts_inside_unmatched_non_empty_text() {
        let answer = |raw: &str| parse(raw).expect("answer").answer;
        let unmatched = answer(r#"{"output_ids":[10,11,12],"output_text":"one two three"}"#);
        for limit in [Some(1), Some(2)] {
            let why = unmatched
                .http_cut_refusal(limit)
                .expect("positive cut inside unmatched text is refused");
            assert!(why.contains("1 piece for 3 output_ids"), "{why}");
            assert!(why.contains(&format!("limit {}", limit.unwrap())), "{why}");
            assert!(why.contains("give one piece per id"), "{why}");
        }
        for limit in [Some(0), Some(3), Some(5), None] {
            assert_eq!(unmatched.http_cut_refusal(limit), None, "{limit:?}");
        }
        let mut two_pieces = unmatched.clone();
        two_pieces.output_text = Some(vec!["one".to_string(), " two three".to_string()]);
        let why = two_pieces
            .http_cut_refusal(Some(2))
            .expect("2 pieces for 3 ids is refused");
        assert!(why.contains("2 pieces for 3 output_ids"), "{why}");

        let mut two_empty = unmatched;
        two_empty.output_text = Some(vec![String::new(), String::new()]);
        let allowed = [
            answer(r#"{"output_ids":[10,11,12]}"#),
            answer(r#"{"output_text":["a","b","c"]}"#),
            answer(r#"{"output_text":"abc"}"#),
            answer(r#"{"output_ids":[10,11,12],"output_text":["a","b","c"]}"#),
            answer(r#"{"output_ids":[10,11,12],"output_text":""}"#),
            two_empty,
        ];
        for item in &allowed {
            assert_eq!(item.http_cut_refusal(Some(1)), None, "{item:?}");
            assert_eq!(item.http_cut_refusal(Some(2)), None, "{item:?}");
        }
    }

    #[test]
    fn a_queued_answer_leaves_the_calls_of_a_key_whole() {
        let mut store = Store::default();
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("record.jsonl");
        let asked = json!({"n": 2});
        let lines: Vec<String> = (1..=4)
            .map(|output| {
                json!({"input_ids": [5, 6], "output_ids": [output], "recorded": {"asked": asked}})
                    .to_string()
            })
            .collect();
        std::fs::write(&path, lines.join("\n")).expect("write");
        assert_eq!(store.load(&path).expect("loads"), 4);
        let worker = "grpc:9000";
        let queued = parse(r#"{"output_ids": [9]}"#).expect("an answer");
        store.enqueue(worker, vec![queued]);
        let key = script_key(&[5, 6]);
        let mut call = || {
            let answers = store
                .take_n(worker, &key, Some(ask_fold(&asked)), None, 2)
                .expect("two choices")
                .expect("the recorded call");
            [answers[0].output_ids[0], answers[1].output_ids[0]]
        };
        assert_eq!([call(), call(), call()], [[9, 2], [3, 4], [1, 2]]);
    }

    #[test]
    fn a_logprob_json_has_no_number_for_reads_back_as_written() {
        let scored = parse(r#"{"output_ids": [1, 2], "logprobs": ["-inf", -0.5]}"#)
            .expect("a logprob of no number")
            .answer;
        assert_eq!(scored.logprobs, Some(vec![f32::NEG_INFINITY, -0.5]));
        assert!(parse(r#"{"output_ids": [1], "logprobs": ["-0.5"]}"#).is_err());
    }

    #[test]
    fn a_miss_asks_the_recorded_prompts_however_many_lines_are_held() {
        let recorded = |prompt: u32| {
            let line = json!({
                "input_ids": [prompt],
                "output_ids": [1],
                "recorded": {"asked": {"stream": true}},
            });
            parse(&line.to_string()).expect("a recorded line")
        };
        let miss = |store: &Store, prompt: u32| {
            let (_, held) =
                not_recorded_in(store, &[prompt], 7).expect("the store holds a recording");
            held
        };
        let (mut prompts, mut absent, mut asked_otherwise) = (Vec::new(), Vec::new(), Vec::new());
        for lines in [1_u32, 10, 100] {
            let mut store = Store::default();
            store.enqueue(ALL, (0..lines).map(recorded).collect());
            prompts.push(store.recorded_prompts.len());
            absent.push(miss(&store, lines));
            asked_otherwise.push(miss(&store, 0));
        }
        assert_eq!(prompts, [1, 10, 100], "the recorded prompts the set holds");
        assert_eq!(absent, [false; 3], "recorded or not at 1, 10 and 100 lines");
        assert_eq!(asked_otherwise, [true; 3]);

        let mut store = Store::default();
        store.enqueue(
            ALL,
            vec![
                parse(r#"{"key": "1:70/a/b", "output_ids": [1]}"#).expect("a key with slashes"),
                parse(r#"{"input_ids": [7], "output_ids": [1]}"#).expect("a prompt alone"),
            ],
        );
        assert_eq!(store.recorded_prompts.len(), 1);
        assert!(miss(&store, 70));
        assert!(!miss(&store, 7));

        store.recorded_prompts.clear();
        assert!(!miss(&store, 70));
    }

    #[test]
    fn a_worker_keeps_its_newest_scripted_calls() {
        let mut store = Store::default();
        for call in 0..9 {
            store.note_asked(
                "w",
                Asked {
                    request_id: call.to_string(),
                    ..Asked::default()
                },
            );
        }
        let ids: Vec<String> = store
            .asked("w")
            .iter()
            .map(|call| call.request_id.clone())
            .collect();
        assert_eq!(ids, ["1", "2", "3", "4", "5", "6", "7", "8"]);
        assert!(store.asked("other").is_empty());
        store.clear("w");
        assert_eq!(store.asked("w").len(), 8);
        store.start("w");
        assert!(store.asked("w").is_empty());
    }
}
