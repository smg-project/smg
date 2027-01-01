//! TokenSpeed `BatchTokenIDOutSlim`, a tagged msgspec array_like struct: a positional msgpack array
//! with the tag at element 0. Field order is the wire contract; do not reorder.

use std::collections::BTreeMap;

use serde::{
    de::{DeserializeSeed, Error as DeError, IgnoredAny, MapAccess, SeqAccess, Visitor},
    ser::SerializeTuple,
    Deserialize, Deserializer, Serialize, Serializer,
};

use crate::{
    codec::{decode_msgpack_seed, FrameStr},
    error::{Error, Result},
    protocol::{
        control::{read_control_reply_after_tag, ControlReplySlim, CONTROL_REPLY_SLIM_TAG},
        positional::{expect_tag, next_field},
        EngineOutput,
    },
};

/// The msgspec tag for [`BatchTokenIDOutSlim`] (element 0 on the wire).
pub const BATCH_TOKEN_ID_OUT_SLIM_TAG: &str = "BatchTokenIDOutSlim";

/// The column an engine may declare and append to its slim batch with each request's HTTP-style
/// finish status, parallel to `finished_reasons`.
pub const FINISHED_STATUS_CODES: &str = "finished_status_codes";
/// The column an engine may declare beside it, with the words of each request's finish reason.
pub const FINISHED_MESSAGES: &str = "finished_messages";

/// The column a TokenSpeed engine carries each request's full finish reason under: a map with its
/// `type` and, for an abort, `message` and `status_code` (`None` while the request runs).
pub const FINISH_REASON_DETAILS: &str = "finish_reason_details";

/// Optional per-rank context-token count, independent of allocator occupancy.
pub const NUM_RESIDENT_TOKENS: &str = "num_resident_tokens";
/// Optional per-rank prompt work remaining after prefix matching.
pub const NUM_WAITING_UNCACHED_TOKENS: &str = "num_waiting_uncached_tokens";
const ESTIMATED_RUNNING_PREFILL_TOKENS: &str = "estimated_running_prefill_tokens";
const ESTIMATED_PREFILL_TOKEN_RATE: &str = "estimated_prefill_token_rate";
/// Optional per-request monotonic engine timestamps, emitted on terminal rows.
pub const REQUEST_TIMING: &str = "request_timing";

/// A column holds one entry per request in a frame where some request carries one, and is empty for
/// the whole frame otherwise.
pub const INPUT_TOKEN_LOGPROBS_VAL: &str = "input_token_logprobs_val";
/// The column of each prompt position's token id, beside [`INPUT_TOKEN_LOGPROBS_VAL`]; empty for a
/// frame where no request carries prompt logprobs.
pub const INPUT_TOKEN_LOGPROBS_IDX: &str = "input_token_logprobs_idx";
/// The column of each prompt position's top-k logprobs; empty for a frame where no request
/// carries them.
pub const INPUT_TOP_LOGPROBS_VAL: &str = "input_top_logprobs_val";
/// See [`INPUT_TOKEN_LOGPROBS_VAL`].
pub const INPUT_TOP_LOGPROBS_IDX: &str = "input_top_logprobs_idx";
/// See [`INPUT_TOKEN_LOGPROBS_VAL`].
pub const OUTPUT_TOP_LOGPROBS_VAL: &str = "output_top_logprobs_val";
/// See [`INPUT_TOKEN_LOGPROBS_VAL`].
pub const OUTPUT_TOP_LOGPROBS_IDX: &str = "output_top_logprobs_idx";

/// The columns every engine emits, in wire order (the field indices of a declared layout, the tag
/// not counted).
pub const BASE_COLUMN_NAMES: [&str; 13] = [
    "rids",
    "output_ids",
    "finished_reasons",
    "prompt_tokens",
    "completion_tokens",
    "cached_tokens",
    "output_token_logprobs_val",
    "output_token_logprobs_idx",
    "engine_index",
    "num_running",
    "num_waiting",
    "kv_active_pages",
    "kv_total_pages",
];

/// Optional column positions read off the engine's declared layout; `None` means the column is
/// undeclared and never read. Columns are found by name, never by a pinned position.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlimOutputLayout {
    pub num_resident_tokens: Option<usize>,
    pub num_waiting_uncached_tokens: Option<usize>,
    pub estimated_running_prefill_tokens: Option<usize>,
    pub estimated_prefill_token_rate: Option<usize>,
    pub request_timing: Option<usize>,
    pub finish_status: Option<usize>,
    pub finish_message: Option<usize>,
    pub finish_details: Option<usize>,
    pub input_logprobs_val: Option<usize>,
    pub input_logprobs_idx: Option<usize>,
    pub input_top_logprobs_val: Option<usize>,
    /// The field index of [`INPUT_TOP_LOGPROBS_IDX`].
    pub input_top_logprobs_idx: Option<usize>,
    /// The field index of [`OUTPUT_TOP_LOGPROBS_VAL`].
    pub output_top_logprobs_val: Option<usize>,
    /// The field index of [`OUTPUT_TOP_LOGPROBS_IDX`].
    pub output_top_logprobs_idx: Option<usize>,
}

impl SlimOutputLayout {
    /// A name declared inside the base prefix is not the column this client knows and is left
    /// unread.
    pub fn declared(layouts: &BTreeMap<String, Vec<String>>) -> Self {
        let names = layouts.get(BATCH_TOKEN_ID_OUT_SLIM_TAG);
        let position = |name: &str| -> Option<usize> {
            names?
                .iter()
                .position(|field| field == name)
                .filter(|&index| index >= BASE_COLUMN_NAMES.len())
        };
        Self {
            num_resident_tokens: position(NUM_RESIDENT_TOKENS),
            num_waiting_uncached_tokens: position(NUM_WAITING_UNCACHED_TOKENS),
            estimated_running_prefill_tokens: position(ESTIMATED_RUNNING_PREFILL_TOKENS),
            estimated_prefill_token_rate: position(ESTIMATED_PREFILL_TOKEN_RATE),
            request_timing: position(REQUEST_TIMING),
            finish_status: position(FINISHED_STATUS_CODES),
            finish_message: position(FINISHED_MESSAGES),
            finish_details: position(FINISH_REASON_DETAILS),
            input_logprobs_val: position(INPUT_TOKEN_LOGPROBS_VAL),
            input_logprobs_idx: position(INPUT_TOKEN_LOGPROBS_IDX),
            input_top_logprobs_val: position(INPUT_TOP_LOGPROBS_VAL),
            input_top_logprobs_idx: position(INPUT_TOP_LOGPROBS_IDX),
            output_top_logprobs_val: position(OUTPUT_TOP_LOGPROBS_VAL),
            output_top_logprobs_idx: position(OUTPUT_TOP_LOGPROBS_IDX),
        }
    }

    /// Whether the engine reports prompt logprobs: it declares both their value and token-id
    /// columns.
    pub fn carries_prompt_logprobs(&self) -> bool {
        self.input_logprobs_val.is_some() && self.input_logprobs_idx.is_some()
    }

    /// Whether the engine reports each new token's top-k alternatives: it declares both their value
    /// and token-id columns.
    pub fn carries_top_logprobs(&self) -> bool {
        self.output_top_logprobs_val.is_some() && self.output_top_logprobs_idx.is_some()
    }

    /// Preserves only optional column positions agreed on by every rank.
    pub fn shared(layouts: &[Self]) -> Self {
        let Some((first, rest)) = layouts.split_first() else {
            return Self::default();
        };
        let mut shared = first.clone();
        macro_rules! agree {
            ($($f:ident),+ $(,)?) => {
                for other in rest {
                    $(if shared.$f != other.$f { shared.$f = None; })+
                }
            };
        }
        agree!(
            num_resident_tokens,
            num_waiting_uncached_tokens,
            estimated_running_prefill_tokens,
            estimated_prefill_token_rate,
            request_timing,
            finish_status,
            finish_message,
            finish_details,
            input_logprobs_val,
            input_logprobs_idx,
            input_top_logprobs_val,
            input_top_logprobs_idx,
            output_top_logprobs_val,
            output_top_logprobs_idx,
        );
        shared
    }
}

/// Monotonic nanosecond boundaries (`ts_mono_ns`) from a TokenSpeed `RequestTiming` record.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestTiming {
    pub accepted_ns: Option<u64>,
    pub kv_ready_ns: Option<u64>,
    pub finished_ns: Option<u64>,
}

impl RequestTiming {
    /// Prefill duration (`kv_ready - accepted`) and decode tail (`finished - kv_ready`, `0.0` when
    /// absent or earlier) in seconds; `None` when prefill bounds are absent or non-positive.
    pub fn prefill_timing_secs(self) -> Option<(f64, f64)> {
        let kv_ready = self.kv_ready_ns?;
        let prefill_secs = kv_ready.checked_sub(self.accepted_ns?).filter(|&n| n > 0)? as f64 / 1e9;
        let tail_ns = self
            .finished_ns
            .map_or(0, |fin| fin.saturating_sub(kv_ready));
        (prefill_secs.is_finite() && prefill_secs > 0.0)
            .then_some((prefill_secs, tail_ns as f64 / 1e9))
    }
}

type DeResult<T, E> = std::result::Result<T, E>;

enum TimingKey {
    Events,
    Accepted,
    KvReady,
    Finished,
    TsMonoNs,
}

macro_rules! timing_seed {
    ($name:ident => $val:ty, $default:expr, $($body:tt)*) => {
        struct $name;
        impl<'de> DeserializeSeed<'de> for $name {
            type Value = $val;
            fn deserialize<D: Deserializer<'de>>(self, d: D) -> DeResult<$val, D::Error> {
                d.deserialize_any(self)
            }
        }
        impl<'de> Visitor<'de> for $name {
            type Value = $val;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(stringify!($name))
            }
            fn visit_bool<E: DeError>(self, _: bool) -> DeResult<$val, E> { Ok($default) }
            fn visit_f64<E: DeError>(self, _: f64) -> DeResult<$val, E> { Ok($default) }
            fn visit_bytes<E: DeError>(self, _: &[u8]) -> DeResult<$val, E> { Ok($default) }
            fn visit_none<E: DeError>(self) -> DeResult<$val, E> { Ok($default) }
            fn visit_unit<E: DeError>(self) -> DeResult<$val, E> { Ok($default) }
            fn visit_newtype_struct<D: Deserializer<'de>>(self, d: D) -> DeResult<$val, D::Error> {
                IgnoredAny::deserialize(d)?;
                Ok($default)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> DeResult<$val, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok($default)
            }
            $($body)*
        }
    };
    (scalar $name:ident => $val:ty, $($body:tt)*) => {
        timing_seed!($name => Option<$val>, None,
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> DeResult<Option<$val>, A::Error> {
                while m.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(None)
            }
            $($body)*
        );
    };
    (map $name:ident => $val:ty, $default:expr, |$map:ident| $body:block) => {
        timing_seed!($name => $val, $default,
            fn visit_i64<E: DeError>(self, _: i64) -> DeResult<$val, E> { Ok($default) }
            fn visit_u64<E: DeError>(self, _: u64) -> DeResult<$val, E> { Ok($default) }
            fn visit_str<E: DeError>(self, _: &str) -> DeResult<$val, E> { Ok($default) }
            fn visit_map<A: MapAccess<'de>>(self, mut $map: A) -> DeResult<$val, A::Error> $body
        );
    };
}

timing_seed!(scalar KeySeed => TimingKey,
    fn visit_i64<E: DeError>(self, _: i64) -> DeResult<Option<TimingKey>, E> { Ok(None) }
    fn visit_u64<E: DeError>(self, _: u64) -> DeResult<Option<TimingKey>, E> { Ok(None) }
    fn visit_str<E: DeError>(self, v: &str) -> DeResult<Option<TimingKey>, E> {
        Ok(match v {
            "events" => Some(TimingKey::Events),
            "accepted" => Some(TimingKey::Accepted),
            "kv_ready" => Some(TimingKey::KvReady),
            "finished" => Some(TimingKey::Finished),
            "ts_mono_ns" => Some(TimingKey::TsMonoNs),
            _ => None,
        })
    }
);

timing_seed!(scalar NanosSeed => u64,
    fn visit_i64<E: DeError>(self, v: i64) -> DeResult<Option<u64>, E> { Ok(u64::try_from(v).ok()) }
    fn visit_u64<E: DeError>(self, v: u64) -> DeResult<Option<u64>, E> { Ok(Some(v)) }
    fn visit_str<E: DeError>(self, v: &str) -> DeResult<Option<u64>, E> { Ok(v.parse().ok()) }
);

timing_seed!(map StampSeed => Option<u64>, None, |map| {
    let mut ts = None;
    while let Some(key) = map.next_key_seed(KeySeed)? {
        match key {
            Some(TimingKey::TsMonoNs) => ts = map.next_value_seed(NanosSeed)?,
            _ => drop(map.next_value::<IgnoredAny>()?),
        }
    }
    Ok(ts)
});

timing_seed!(map EventsSeed => RequestTiming, RequestTiming::default(), |map| {
    let mut out = RequestTiming::default();
    while let Some(key) = map.next_key_seed(KeySeed)? {
        match key {
            Some(TimingKey::Accepted) => out.accepted_ns = map.next_value_seed(StampSeed)?,
            Some(TimingKey::KvReady) => out.kv_ready_ns = map.next_value_seed(StampSeed)?,
            Some(TimingKey::Finished) => out.finished_ns = map.next_value_seed(StampSeed)?,
            _ => drop(map.next_value::<IgnoredAny>()?),
        }
    }
    Ok(out)
});

timing_seed!(map EntrySeed => RequestTiming, RequestTiming::default(), |map| {
    let mut out = RequestTiming::default();
    while let Some(key) = map.next_key_seed(KeySeed)? {
        match key {
            Some(TimingKey::Events) => out = map.next_value_seed(EventsSeed)?,
            _ => drop(map.next_value::<IgnoredAny>()?),
        }
    }
    Ok(out)
});

impl<'de> Deserialize<'de> for RequestTiming {
    fn deserialize<D: Deserializer<'de>>(d: D) -> DeResult<Self, D::Error> {
        EntrySeed.deserialize(d)
    }
}

#[derive(Debug, Deserialize)]
struct FinishDetails {
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    status_code: Option<u16>,
}

/// Decode one slim batch, reading the optional columns where `layout` puts them and skipping every
/// other appended column.
pub fn decode_slim_batch(bytes: &[u8], layout: &SlimOutputLayout) -> Result<BatchTokenIDOutSlim> {
    decode_msgpack_seed(bytes, layout)
}

/// A batch of per-request token outputs from one engine step.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BatchTokenIDOutSlim {
    pub rids: Vec<FrameStr>,
    pub output_ids: Vec<Vec<u32>>,
    /// An empty string means "not finished".
    pub finished_reasons: Vec<String>,
    pub prompt_tokens: Vec<u32>,
    pub completion_tokens: Vec<u32>,
    pub cached_tokens: Vec<u32>,
    pub output_token_logprobs_val: Vec<Vec<f64>>,
    pub output_token_logprobs_idx: Vec<Vec<u32>>,
    /// Producing DP rank's engine index. The output PULL socket carries no
    /// routing identity, so under DP the batch itself names its rank. Appended
    /// tail field: an older (pre-DP) sender emits 9 elements and this defaults
    /// to `0`, which is also the sole rank of a single-engine worker.
    pub engine_index: u32,
    /// Piggybacked scheduler-load snapshot, sampled by the producing rank at
    /// send time (the msgpack wire drops control replies, so the output batch
    /// is the only in-band load channel). Appended tail fields: all default
    /// to `0` from older senders, and `kv_total_pages == 0` means "no
    /// snapshot" — the decoder then reports no load at all rather than a
    /// fabricated zero.
    pub num_running: u64,
    pub num_waiting: u64,
    pub kv_active_pages: u64,
    pub kv_total_pages: u64,
    pub num_resident_tokens: Option<u64>,
    /// Remaining uncached prompt tokens; absence differs from a reported zero.
    pub num_waiting_uncached_tokens: Option<u64>,
    pub estimated_running_prefill_tokens: Option<f64>,
    pub estimated_prefill_token_rate: Option<f64>,
    pub finished_status_codes: Vec<Option<u16>>,
    pub finished_messages: Vec<Option<String>>,
    pub input_logprobs_val: Vec<Vec<Option<f64>>>,
    pub input_logprobs_idx: Vec<Vec<u32>>,
    pub input_top_logprobs_val: Vec<Vec<Option<Vec<f64>>>>,
    pub input_top_logprobs_idx: Vec<Vec<Option<Vec<u32>>>>,
    /// Each new token's top-k alternatives, when requested.
    pub output_top_logprobs_val: Vec<Vec<Vec<f64>>>,
    /// See `output_top_logprobs_val`.
    pub output_top_logprobs_idx: Vec<Vec<Vec<u32>>>,
    pub request_timing: Vec<Option<RequestTiming>>,
}

impl Serialize for BatchTokenIDOutSlim {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        // Keep the finish-detail slots before token counts so their positions
        // stay fixed even on batches without a finish reason.
        let prefill_work = self.estimated_running_prefill_tokens.is_some()
            || self.estimated_prefill_token_rate.is_some();
        let token_work = prefill_work
            || self.num_resident_tokens.is_some()
            || self.num_waiting_uncached_tokens.is_some();
        let detailed = token_work
            || !self.finished_status_codes.is_empty()
            || !self.finished_messages.is_empty();
        let fields = 14
            + usize::from(detailed) * 2
            + usize::from(token_work) * 2
            + usize::from(prefill_work) * 2;
        let mut tuple = serializer.serialize_tuple(fields)?;
        tuple.serialize_element(BATCH_TOKEN_ID_OUT_SLIM_TAG)?;
        tuple.serialize_element(&self.rids)?;
        tuple.serialize_element(&self.output_ids)?;
        tuple.serialize_element(&self.finished_reasons)?;
        tuple.serialize_element(&self.prompt_tokens)?;
        tuple.serialize_element(&self.completion_tokens)?;
        tuple.serialize_element(&self.cached_tokens)?;
        tuple.serialize_element(&self.output_token_logprobs_val)?;
        tuple.serialize_element(&self.output_token_logprobs_idx)?;
        tuple.serialize_element(&self.engine_index)?;
        tuple.serialize_element(&self.num_running)?;
        tuple.serialize_element(&self.num_waiting)?;
        tuple.serialize_element(&self.kv_active_pages)?;
        tuple.serialize_element(&self.kv_total_pages)?;
        if detailed {
            tuple.serialize_element(&self.finished_status_codes)?;
            tuple.serialize_element(&self.finished_messages)?;
        }
        if token_work {
            tuple.serialize_element(&self.num_resident_tokens)?;
            tuple.serialize_element(&self.num_waiting_uncached_tokens)?;
        }
        if prefill_work {
            tuple.serialize_element(&self.estimated_running_prefill_tokens)?;
            tuple.serialize_element(&self.estimated_prefill_token_rate)?;
        }
        tuple.end()
    }
}

impl<'de> Deserialize<'de> for BatchTokenIDOutSlim {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        DeserializeSeed::deserialize(&SlimOutputLayout::default(), deserializer)
    }
}

impl<'de> DeserializeSeed<'de> for &SlimOutputLayout {
    type Value = BatchTokenIDOutSlim;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct BatchVisitor<'a>(&'a SlimOutputLayout);

        impl<'de> Visitor<'de> for BatchVisitor<'_> {
            type Value = BatchTokenIDOutSlim;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a tagged BatchTokenIDOutSlim positional array")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                expect_tag(&mut seq, BATCH_TOKEN_ID_OUT_SLIM_TAG)?;
                read_token_batch_after_tag(&mut seq, self.0)
            }
        }

        deserializer.deserialize_seq(BatchVisitor(self))
    }
}

fn read_token_batch_after_tag<'de, A: SeqAccess<'de>>(
    seq: &mut A,
    layout: &SlimOutputLayout,
) -> std::result::Result<BatchTokenIDOutSlim, A::Error> {
    let mut batch = BatchTokenIDOutSlim {
        rids: next_field(seq, "rids")?,
        output_ids: next_field(seq, "output_ids")?,
        finished_reasons: next_field(seq, "finished_reasons")?,
        prompt_tokens: next_field(seq, "prompt_tokens")?,
        completion_tokens: next_field(seq, "completion_tokens")?,
        cached_tokens: next_field(seq, "cached_tokens")?,
        output_token_logprobs_val: next_field(seq, "output_token_logprobs_val")?,
        output_token_logprobs_idx: next_field(seq, "output_token_logprobs_idx")?,
        engine_index: seq.next_element::<u32>()?.unwrap_or(0),
        num_running: seq.next_element::<u64>()?.unwrap_or(0),
        num_waiting: seq.next_element::<u64>()?.unwrap_or(0),
        kv_active_pages: seq.next_element::<u64>()?.unwrap_or(0),
        kv_total_pages: seq.next_element::<u64>()?.unwrap_or(0),
        num_resident_tokens: None,
        num_waiting_uncached_tokens: None,
        estimated_running_prefill_tokens: None,
        estimated_prefill_token_rate: None,
        finished_status_codes: Vec::new(),
        finished_messages: Vec::new(),
        input_logprobs_val: Vec::new(),
        input_logprobs_idx: Vec::new(),
        input_top_logprobs_val: Vec::new(),
        input_top_logprobs_idx: Vec::new(),
        output_top_logprobs_val: Vec::new(),
        output_top_logprobs_idx: Vec::new(),
        request_timing: Vec::new(),
    };
    let mut index = BASE_COLUMN_NAMES.len();
    macro_rules! column {
        ($field:expr) => {{
            let Some(column) = seq.next_element()? else {
                break;
            };
            $field = column;
        }};
    }
    loop {
        if Some(index) == layout.num_resident_tokens {
            column!(batch.num_resident_tokens);
        } else if Some(index) == layout.num_waiting_uncached_tokens {
            column!(batch.num_waiting_uncached_tokens);
        } else if Some(index) == layout.estimated_running_prefill_tokens {
            column!(batch.estimated_running_prefill_tokens);
        } else if Some(index) == layout.estimated_prefill_token_rate {
            column!(batch.estimated_prefill_token_rate);
        } else if Some(index) == layout.request_timing {
            let Some(column) = seq.next_element::<Option<Vec<Option<RequestTiming>>>>()? else {
                break;
            };
            batch.request_timing = column.unwrap_or_default();
        } else if Some(index) == layout.finish_details {
            let Some(details) = seq.next_element::<Vec<Option<FinishDetails>>>()? else {
                break;
            };
            batch.finished_status_codes = details
                .iter()
                .map(|details| details.as_ref().and_then(|details| details.status_code))
                .collect();
            batch.finished_messages = details
                .into_iter()
                .map(|details| details.and_then(|details| details.message))
                .collect();
        } else if Some(index) == layout.input_logprobs_val {
            column!(batch.input_logprobs_val);
        } else if Some(index) == layout.input_logprobs_idx {
            column!(batch.input_logprobs_idx);
        } else if Some(index) == layout.input_top_logprobs_val {
            column!(batch.input_top_logprobs_val);
        } else if Some(index) == layout.input_top_logprobs_idx {
            column!(batch.input_top_logprobs_idx);
        } else if Some(index) == layout.output_top_logprobs_val {
            column!(batch.output_top_logprobs_val);
        } else if Some(index) == layout.output_top_logprobs_idx {
            column!(batch.output_top_logprobs_idx);
        } else if Some(index) == layout.finish_status {
            let Some(column) = seq.next_element()? else {
                break;
            };
            batch.finished_status_codes = column;
        } else if Some(index) == layout.finish_message {
            let Some(column) = seq.next_element()? else {
                break;
            };
            batch.finished_messages = column;
        } else if seq.next_element::<IgnoredAny>()?.is_none() {
            break;
        }
        index += 1;
    }
    match (
        batch.estimated_running_prefill_tokens,
        batch.estimated_prefill_token_rate,
    ) {
        (None, None) => {}
        (Some(tokens), Some(rate))
            if tokens.is_finite()
                && tokens >= 0.
                && rate.is_finite()
                && rate >= 0.
                && (tokens == 0. || rate > 0.) => {}
        _ => {
            // An unusable routing estimate must not discard token outputs or finishes.
            batch.estimated_running_prefill_tokens = None;
            batch.estimated_prefill_token_rate = None;
        }
    }
    Ok(batch)
}

/// One output message on the wire, told apart by its tag: the token batch (boxed: by far the larger
/// and the common case), or the control reply of a scheduler of the control-wire revision.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenSpeedWireOutput {
    Tokens(Box<BatchTokenIDOutSlim>),
    ControlReply(ControlReplySlim),
}

/// The decode seed for one wire output: a token batch reads its optional columns where the
/// connection's layout puts them.
pub struct WireOutputSeed<'a>(pub &'a SlimOutputLayout);

impl<'de> DeserializeSeed<'de> for WireOutputSeed<'_> {
    type Value = TokenSpeedWireOutput;

    fn deserialize<D: Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> std::result::Result<Self::Value, D::Error> {
        struct WireVisitor<'a>(&'a SlimOutputLayout);

        impl<'de> Visitor<'de> for WireVisitor<'_> {
            type Value = TokenSpeedWireOutput;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "a tagged TokenSpeed output positional array")
            }

            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let tag: String = next_field(&mut seq, "tag")?;
                match tag.as_str() {
                    BATCH_TOKEN_ID_OUT_SLIM_TAG => read_token_batch_after_tag(&mut seq, self.0)
                        .map(|batch| TokenSpeedWireOutput::Tokens(Box::new(batch))),
                    CONTROL_REPLY_SLIM_TAG => read_control_reply_after_tag(&mut seq)
                        .map(TokenSpeedWireOutput::ControlReply),
                    other => Err(serde::de::Error::custom(format!(
                        "wrong msgspec tag: expected `{BATCH_TOKEN_ID_OUT_SLIM_TAG}` or \
                         `{CONTROL_REPLY_SLIM_TAG}`, got `{other}`"
                    ))),
                }
            }
        }

        deserializer.deserialize_seq(WireVisitor(self.0))
    }
}

impl<'de> Deserialize<'de> for TokenSpeedWireOutput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        WireOutputSeed(&SlimOutputLayout::default()).deserialize(deserializer)
    }
}

/// Decode one wire output (a token batch or a control reply), reading the batch's optional columns
/// where `layout` puts them.
pub fn decode_wire_output(bytes: &[u8], layout: &SlimOutputLayout) -> Result<TokenSpeedWireOutput> {
    decode_msgpack_seed(bytes, WireOutputSeed(layout))
}

/// One request's slice of a [`BatchTokenIDOutSlim`], in the engine-neutral shape the connector
/// routes to per-request streams.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TokenSpeedOutput {
    pub request_id: FrameStr,
    pub output_ids: Vec<u32>,
    pub finish_reason: Option<String>,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub cached_tokens: u32,
    pub output_logprobs_val: Vec<f64>,
    pub output_logprobs_idx: Vec<u32>,
    pub finish_status: Option<u16>,
    pub finish_message: Option<String>,
    pub input_logprobs_val: Vec<Option<f64>>,
    pub input_logprobs_idx: Vec<u32>,
    pub input_top_logprobs_val: Vec<Option<Vec<f64>>>,
    pub input_top_logprobs_idx: Vec<Option<Vec<u32>>>,
    /// Each new token's top-k alternatives, when requested.
    pub output_top_logprobs_val: Vec<Vec<f64>>,
    /// See `output_top_logprobs_val`.
    pub output_top_logprobs_idx: Vec<Vec<u32>>,
    pub request_timing: Option<RequestTiming>,
}

impl EngineOutput for TokenSpeedOutput {
    fn request_id(&self) -> &str {
        self.request_id.as_str()
    }

    fn own_request_id(&mut self, id: FrameStr) {
        self.request_id = id;
    }

    fn request_id_shared(&self) -> FrameStr {
        self.request_id.clone()
    }

    fn finished(&self) -> bool {
        self.finish_reason.is_some()
    }
}

impl BatchTokenIDOutSlim {
    /// Split the parallel columns into one [`TokenSpeedOutput`] per request.
    pub fn into_outputs(self) -> Result<Vec<TokenSpeedOutput>> {
        let n = self.rids.len();
        // An optional column is absent (empty) or parallel to the rest.
        let detail_ragged = |len: usize| len != 0 && len != n;
        let ragged = self.output_ids.len() != n
            || self.finished_reasons.len() != n
            || self.prompt_tokens.len() != n
            || self.completion_tokens.len() != n
            || self.cached_tokens.len() != n
            || self.output_token_logprobs_val.len() != n
            || self.output_token_logprobs_idx.len() != n
            || detail_ragged(self.finished_status_codes.len())
            || detail_ragged(self.finished_messages.len())
            || detail_ragged(self.input_logprobs_val.len())
            || detail_ragged(self.input_logprobs_idx.len())
            || detail_ragged(self.input_top_logprobs_val.len())
            || detail_ragged(self.input_top_logprobs_idx.len())
            || detail_ragged(self.output_top_logprobs_val.len())
            || detail_ragged(self.output_top_logprobs_idx.len());
        if ragged {
            return Err(Error::Decode {
                target_type: "BatchTokenIDOutSlim",
                message: format!(
                    "ragged columns: rids={}, output_ids={}, finished_reasons={}, \
                     prompt_tokens={}, completion_tokens={}, cached_tokens={}, \
                     output_token_logprobs_val={}, output_token_logprobs_idx={}, \
                     finished_status_codes={}, finished_messages={}",
                    n,
                    self.output_ids.len(),
                    self.finished_reasons.len(),
                    self.prompt_tokens.len(),
                    self.completion_tokens.len(),
                    self.cached_tokens.len(),
                    self.output_token_logprobs_val.len(),
                    self.output_token_logprobs_idx.len(),
                    self.finished_status_codes.len(),
                    self.finished_messages.len(),
                ),
            });
        }

        let BatchTokenIDOutSlim {
            rids,
            output_ids,
            finished_reasons,
            prompt_tokens,
            completion_tokens,
            cached_tokens,
            output_token_logprobs_val,
            output_token_logprobs_idx,
            finished_status_codes,
            finished_messages,
            input_logprobs_val,
            input_logprobs_idx,
            input_top_logprobs_val,
            input_top_logprobs_idx,
            output_top_logprobs_val,
            output_top_logprobs_idx,
            request_timing,
            // Batch-level fields, not per-request columns; the caller reads
            // them off the batch before splitting.
            engine_index: _,
            num_running: _,
            num_waiting: _,
            kv_active_pages: _,
            kv_total_pages: _,
            num_resident_tokens: _,
            num_waiting_uncached_tokens: _,
            estimated_running_prefill_tokens: _,
            estimated_prefill_token_rate: _,
        } = self;

        let request_timing = if detail_ragged(request_timing.len()) {
            tracing::warn!(
                rids = n,
                request_timing = request_timing.len(),
                "discarding misaligned request_timing column on BatchTokenIDOutSlim"
            );
            Vec::new()
        } else {
            request_timing
        };

        let mut statuses = finished_status_codes.into_iter();
        let mut messages = finished_messages.into_iter();
        let mut input_val = input_logprobs_val.into_iter();
        let mut input_idx = input_logprobs_idx.into_iter();
        let mut input_top_val = input_top_logprobs_val.into_iter();
        let mut input_top_idx = input_top_logprobs_idx.into_iter();
        let mut output_top_val = output_top_logprobs_val.into_iter();
        let mut output_top_idx = output_top_logprobs_idx.into_iter();
        let mut timings = request_timing.into_iter();
        Ok(rids
            .into_iter()
            .zip(output_ids)
            .zip(finished_reasons)
            .zip(prompt_tokens)
            .zip(completion_tokens)
            .zip(cached_tokens)
            .zip(output_token_logprobs_val)
            .zip(output_token_logprobs_idx)
            .map(
                |(
                    ((((((rid, ids), reason), prompt), completion), cached), logprobs_val),
                    logprobs_idx,
                )| {
                    TokenSpeedOutput {
                        request_id: rid,
                        output_ids: ids,
                        finish_reason: (!reason.is_empty()).then_some(reason),
                        prompt_tokens: prompt,
                        completion_tokens: completion,
                        cached_tokens: cached,
                        output_logprobs_val: logprobs_val,
                        output_logprobs_idx: logprobs_idx,
                        finish_status: statuses.next().flatten(),
                        finish_message: messages.next().flatten(),
                        input_logprobs_val: input_val.next().unwrap_or_default(),
                        input_logprobs_idx: input_idx.next().unwrap_or_default(),
                        input_top_logprobs_val: input_top_val.next().unwrap_or_default(),
                        input_top_logprobs_idx: input_top_idx.next().unwrap_or_default(),
                        output_top_logprobs_val: output_top_val.next().unwrap_or_default(),
                        output_top_logprobs_idx: output_top_idx.next().unwrap_or_default(),
                        request_timing: timings.next().flatten(),
                    }
                },
            )
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use rmpv::Value;

    use super::*;
    use crate::codec::{decode_msgpack, decode_value, encode_msgpack, hex};

    const PYTHON_OUTPUT_VECTOR: &str =
        "9eb34261746368546f6b656e49444f7574536c696d91a57665632d3191920a0b91a66c656e\
         6774689103910291019192cbbfe0000000000000cbbfd000000000000091920a0b01020564\
         cd0190";

    const PYTHON_OUTPUT_VECTOR_PRE_LOAD: &str =
        "9ab34261746368546f6b656e49444f7574536c696d91a57665632d3191920a0b91a66c656e\
         6774689103910291019192cbbfe0000000000000cbbfd000000000000091920a0b01";

    const PYTHON_OUTPUT_VECTOR_PRE_DP: &str =
        "99b34261746368546f6b656e49444f7574536c696d91a57665632d3191920a0b91a66c656e\
         6774689103910291019192cbbfe0000000000000cbbfd000000000000091920a0b";

    fn python_output_bytes() -> Vec<u8> {
        hex(PYTHON_OUTPUT_VECTOR)
    }

    fn vector_batch() -> BatchTokenIDOutSlim {
        BatchTokenIDOutSlim {
            rids: vec!["vec-1".into()],
            output_ids: vec![vec![10, 11]],
            finished_reasons: vec!["length".into()],
            prompt_tokens: vec![3],
            completion_tokens: vec![2],
            cached_tokens: vec![1],
            output_token_logprobs_val: vec![vec![-0.5, -0.25]],
            output_token_logprobs_idx: vec![vec![10, 11]],
            engine_index: 1,
            num_running: 2,
            num_waiting: 5,
            kv_active_pages: 100,
            kv_total_pages: 400,
            finished_status_codes: Vec::new(),
            finished_messages: Vec::new(),
            ..Default::default()
        }
    }

    #[test]
    fn python_output_vector_decodes() {
        let decoded: BatchTokenIDOutSlim = decode_msgpack(&python_output_bytes()).unwrap();
        assert_eq!(decoded, vector_batch());

        let outputs = decoded.into_outputs().unwrap();
        assert_eq!(outputs.len(), 1);
        assert_eq!(outputs[0].request_id, "vec-1");
        assert_eq!(outputs[0].output_ids, vec![10, 11]);
        assert_eq!(outputs[0].finish_reason.as_deref(), Some("length"));
        assert_eq!(outputs[0].prompt_tokens, 3);
        assert_eq!(outputs[0].completion_tokens, 2);
        assert_eq!(outputs[0].cached_tokens, 1);
        assert_eq!(outputs[0].output_logprobs_val, vec![-0.5, -0.25]);
        assert_eq!(outputs[0].output_logprobs_idx, vec![10, 11]);
    }

    #[test]
    fn encoder_matches_python_bytes() {
        let encoded = encode_msgpack(&vector_batch()).unwrap();
        assert_eq!(encoded, python_output_bytes());
    }

    #[test]
    fn batch_output_serializes_as_tagged_fourteen_element_array() {
        let encoded = encode_msgpack(&vector_batch()).unwrap();
        let Value::Array(array) = decode_value(&encoded).unwrap() else {
            panic!("expected positional array");
        };
        assert_eq!(array.len(), 14);
        assert_eq!(array[0], Value::from(BATCH_TOKEN_ID_OUT_SLIM_TAG));
        assert_eq!(array[1], Value::Array(vec![Value::from("vec-1")])); // rids
        assert_eq!(array[3], Value::Array(vec![Value::from("length")])); // finished_reasons
        assert_eq!(array[6], Value::Array(vec![Value::from(1)])); // cached_tokens
        assert_eq!(array[9], Value::from(1)); // engine_index
        assert_eq!(array[10], Value::from(2));
        assert_eq!(array[11], Value::from(5));
        assert_eq!(array[12], Value::from(100));
        assert_eq!(array[13], Value::from(400));
    }

    #[test]
    fn pre_dp_nine_element_batch_decodes_as_rank_zero() {
        let decoded: BatchTokenIDOutSlim =
            decode_msgpack(&hex(PYTHON_OUTPUT_VECTOR_PRE_DP)).unwrap();
        assert_eq!(
            decoded,
            BatchTokenIDOutSlim {
                engine_index: 0,
                num_running: 0,
                num_waiting: 0,
                kv_active_pages: 0,
                kv_total_pages: 0,
                ..vector_batch()
            }
        );
    }

    #[test]
    fn pre_load_ten_element_batch_decodes_with_zero_snapshot() {
        let decoded: BatchTokenIDOutSlim =
            decode_msgpack(&hex(PYTHON_OUTPUT_VECTOR_PRE_LOAD)).unwrap();
        assert_eq!(
            decoded,
            BatchTokenIDOutSlim {
                num_running: 0,
                num_waiting: 0,
                kv_active_pages: 0,
                kv_total_pages: 0,
                ..vector_batch()
            }
        );
    }

    #[test]
    fn decode_rejects_wrong_tag() {
        let mut bytes = python_output_bytes();
        bytes[2] = b'X'; // "BatchTokenIDOutSlim" -> "XatchTokenIDOutSlim"
        let error = decode_msgpack::<BatchTokenIDOutSlim>(&bytes).unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("wrong msgspec tag"), "{rendered}");
    }

    #[test]
    fn decode_tolerates_appended_trailing_columns() {
        let mut with_extra = match decode_value(&python_output_bytes()).unwrap() {
            Value::Array(array) => array,
            other => panic!("expected array, got {other:?}"),
        };
        with_extra.push(Value::Array(vec![Value::from(99)]));
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &Value::Array(with_extra)).unwrap();
        let decoded: BatchTokenIDOutSlim = decode_msgpack(&bytes).unwrap();
        assert_eq!(decoded, vector_batch());
    }

    #[test]
    fn into_outputs_splits_columns_and_maps_finish() {
        let batch = BatchTokenIDOutSlim {
            rids: vec!["a".into(), "b".into()],
            output_ids: vec![vec![10], vec![20, 21]],
            finished_reasons: vec![String::new(), "stop".into()],
            prompt_tokens: vec![3, 4],
            completion_tokens: vec![1, 2],
            cached_tokens: vec![0, 1],
            output_token_logprobs_val: vec![vec![-0.5], vec![-1.0, -2.0]],
            output_token_logprobs_idx: vec![vec![10], vec![20, 21]],
            ..Default::default()
        };
        let outputs = batch.into_outputs().unwrap();
        assert_eq!(outputs.len(), 2);
        assert_eq!(outputs[0].request_id, "a");
        assert_eq!(outputs[0].output_ids, vec![10]);
        assert!(!outputs[0].finished()); // empty reason -> still generating
        assert_eq!(outputs[0].output_logprobs_val, vec![-0.5]);
        assert_eq!(outputs[0].output_logprobs_idx, vec![10]);
        assert_eq!(outputs[1].request_id, "b");
        assert_eq!(outputs[1].finish_reason.as_deref(), Some("stop"));
        assert!(outputs[1].finished());
        assert_eq!(outputs[1].completion_tokens, 2);
        assert_eq!(outputs[1].output_logprobs_val, vec![-1.0, -2.0]);
        assert_eq!(outputs[1].output_logprobs_idx, vec![20, 21]);
    }

    #[test]
    fn into_outputs_leaves_logprobs_empty_when_not_requested() {
        let batch = BatchTokenIDOutSlim {
            rids: vec!["a".into()],
            output_ids: vec![vec![10]],
            finished_reasons: vec![String::new()],
            prompt_tokens: vec![3],
            completion_tokens: vec![1],
            cached_tokens: vec![0],
            output_token_logprobs_val: vec![vec![]],
            output_token_logprobs_idx: vec![vec![]],
            ..Default::default()
        };
        let outputs = batch.into_outputs().unwrap();
        assert!(outputs[0].output_logprobs_val.is_empty());
        assert!(outputs[0].output_logprobs_idx.is_empty());
    }

    #[test]
    fn into_outputs_rejects_ragged_columns() {
        let batch = BatchTokenIDOutSlim {
            rids: vec!["a".into(), "b".into()],
            output_ids: vec![vec![10]],
            finished_reasons: vec![String::new(), String::new()],
            prompt_tokens: vec![3, 4],
            completion_tokens: vec![1, 2],
            cached_tokens: vec![0, 1],
            output_token_logprobs_val: vec![vec![], vec![]],
            output_token_logprobs_idx: vec![vec![], vec![]],
            ..Default::default()
        };
        assert!(batch.into_outputs().is_err());
    }

    #[test]
    fn into_outputs_rejects_ragged_logprob_columns() {
        let batch = BatchTokenIDOutSlim {
            rids: vec!["a".into(), "b".into()],
            output_ids: vec![vec![10], vec![20]],
            finished_reasons: vec![String::new(), String::new()],
            prompt_tokens: vec![3, 4],
            completion_tokens: vec![1, 1],
            cached_tokens: vec![0, 0],
            output_token_logprobs_val: vec![vec![]],
            output_token_logprobs_idx: vec![vec![], vec![]],
            ..Default::default()
        };
        assert!(batch.into_outputs().is_err());
    }

    fn layout_of(names: &[&str]) -> SlimOutputLayout {
        let mut layouts = BTreeMap::new();
        layouts.insert(
            BATCH_TOKEN_ID_OUT_SLIM_TAG.to_string(),
            names.iter().map(|name| name.to_string()).collect(),
        );
        SlimOutputLayout::declared(&layouts)
    }

    fn names_with(appended: &[&str]) -> Vec<&'static str> {
        let mut names = BASE_COLUMN_NAMES.to_vec();
        for name in appended {
            names.push(match *name {
                FINISHED_STATUS_CODES => FINISHED_STATUS_CODES,
                FINISHED_MESSAGES => FINISHED_MESSAGES,
                "spec_verify_ct" => "spec_verify_ct",
                "accept_draft_tokens" => "accept_draft_tokens",
                other => panic!("unexpected test column {other}"),
            });
        }
        names
    }

    #[test]
    fn prefill_work_survives_load_only_frames_and_invalid_pairs_preserve_outputs() {
        let mut names = BASE_COLUMN_NAMES.to_vec();
        names.extend([
            FINISHED_STATUS_CODES,
            FINISHED_MESSAGES,
            NUM_RESIDENT_TOKENS,
            NUM_WAITING_UNCACHED_TOKENS,
            ESTIMATED_RUNNING_PREFILL_TOKENS,
            ESTIMATED_PREFILL_TOKEN_RATE,
        ]);
        let layout = layout_of(&names);
        for (work, rate) in [
            (Some(3_000_000_000.), Some(8000.)),
            (Some(0.), Some(0.)),
            (None, None),
        ] {
            let batch = BatchTokenIDOutSlim {
                estimated_running_prefill_tokens: work,
                estimated_prefill_token_rate: rate,
                kv_total_pages: 64,
                ..Default::default()
            };
            let bytes = rmp_serde::to_vec(&batch).unwrap();
            assert_eq!(decode_slim_batch(&bytes, &layout).unwrap(), batch);
        }
        for (work, rate) in [
            (Some(-1.), Some(8000.)),
            (Some(1.), Some(-1.)),
            (Some(1.), None),
            (None, Some(8000.)),
            (Some(f64::NAN), Some(8000.)),
            (Some(1.), Some(f64::INFINITY)),
            (Some(1.), Some(0.)),
        ] {
            let batch = BatchTokenIDOutSlim {
                estimated_running_prefill_tokens: work,
                estimated_prefill_token_rate: rate,
                ..vector_batch()
            };
            let bytes = rmp_serde::to_vec(&batch).unwrap();
            assert_eq!(decode_slim_batch(&bytes, &layout).unwrap(), vector_batch());
        }
    }

    #[test]
    fn token_work_columns_follow_the_declared_layout() {
        let mut names = BASE_COLUMN_NAMES.to_vec();
        names.extend([
            NUM_WAITING_UNCACHED_TOKENS,
            "unknown_column",
            NUM_RESIDENT_TOKENS,
        ]);
        let layout = layout_of(&names);
        for (resident, pending) in [
            (Some(5_000_000_000u64), Some(17u64)),
            (Some(0), Some(0)),
            (None, None),
        ] {
            let Value::Array(mut fields) = decode_value(&python_output_bytes()).unwrap() else {
                panic!("expected an array");
            };
            fields.extend([
                pending.map_or(Value::Nil, Value::from),
                Value::from("ignored"),
                resident.map_or(Value::Nil, Value::from),
            ]);
            let bytes = encode_msgpack(&Value::Array(fields)).unwrap();
            let decoded = decode_slim_batch(&bytes, &layout).unwrap();
            assert_eq!(decoded.num_resident_tokens, resident);
            assert_eq!(decoded.num_waiting_uncached_tokens, pending);
            assert_eq!(decoded.output_ids, vector_batch().output_ids);
            assert_eq!(
                decode_slim_batch(&bytes, &SlimOutputLayout::default()).unwrap(),
                vector_batch()
            );
        }
        assert_eq!(
            decode_slim_batch(&python_output_bytes(), &layout).unwrap(),
            vector_batch()
        );
    }

    const REFUSAL: &str =
        "Invalid request: the input (8191 tokens) exceeds the engine's maximum input length \
         (8190 tokens)";

    fn detailed_batch() -> BatchTokenIDOutSlim {
        BatchTokenIDOutSlim {
            rids: vec!["edge".into(), "running".into()],
            output_ids: vec![vec![], vec![12]],
            finished_reasons: vec!["abort".into(), String::new()],
            prompt_tokens: vec![8191, 4],
            completion_tokens: vec![0, 1],
            cached_tokens: vec![0, 0],
            output_token_logprobs_val: vec![vec![], vec![]],
            output_token_logprobs_idx: vec![vec![], vec![]],
            finished_status_codes: vec![Some(400), None],
            finished_messages: vec![Some(REFUSAL.to_string()), None],
            ..Default::default()
        }
    }

    #[test]
    fn the_layout_finds_the_detail_columns_by_name() {
        assert_eq!(
            layout_of(&names_with(&[FINISHED_STATUS_CODES, FINISHED_MESSAGES])),
            SlimOutputLayout {
                finish_status: Some(13),
                finish_message: Some(14),
                ..Default::default()
            }
        );
        assert_eq!(
            layout_of(&names_with(&[
                "spec_verify_ct",
                "accept_draft_tokens",
                FINISHED_STATUS_CODES,
                FINISHED_MESSAGES,
            ])),
            SlimOutputLayout {
                finish_status: Some(15),
                finish_message: Some(16),
                ..Default::default()
            }
        );
        assert_eq!(
            layout_of(&names_with(&[FINISHED_MESSAGES])),
            SlimOutputLayout {
                finish_status: None,
                finish_message: Some(13),
                ..Default::default()
            }
        );
        assert_eq!(layout_of(&names_with(&[])), SlimOutputLayout::default());
        assert_eq!(
            SlimOutputLayout::declared(&BTreeMap::new()),
            SlimOutputLayout::default()
        );
        let mut inside_the_prefix = BASE_COLUMN_NAMES.to_vec();
        inside_the_prefix[2] = FINISHED_STATUS_CODES;
        assert_eq!(layout_of(&inside_the_prefix), SlimOutputLayout::default());
    }

    #[test]
    fn the_detail_columns_round_trip_under_the_declared_layout_and_are_skipped_without() {
        let batch = detailed_batch();
        let bytes = encode_msgpack(&batch).unwrap();
        match decode_value(&bytes).unwrap() {
            Value::Array(array) => assert_eq!(array.len(), 16),
            other => panic!("expected array, got {other:?}"),
        }
        let layout = layout_of(&names_with(&[FINISHED_STATUS_CODES, FINISHED_MESSAGES]));
        assert_eq!(decode_slim_batch(&bytes, &layout).unwrap(), batch);
        let skipped = BatchTokenIDOutSlim {
            finished_status_codes: Vec::new(),
            finished_messages: Vec::new(),
            ..batch
        };
        assert_eq!(
            decode_msgpack::<BatchTokenIDOutSlim>(&bytes).unwrap(),
            skipped
        );
        assert_eq!(
            decode_slim_batch(&bytes, &SlimOutputLayout::default()).unwrap(),
            skipped
        );
    }

    #[test]
    fn the_detail_columns_are_read_behind_columns_this_client_skips() {
        let mut array = match decode_value(&encode_msgpack(&vector_batch()).unwrap()).unwrap() {
            Value::Array(array) => array,
            other => panic!("expected array, got {other:?}"),
        };
        array.push(Value::Array(vec![Value::Array(vec![Value::from(-0.1)])]));
        array.push(Value::Array(vec![Value::Array(vec![Value::from(10)])]));
        array.push(Value::Array(vec![Value::from(429)]));
        array.push(Value::Array(vec![Value::from("the queue is full")]));
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &Value::Array(array)).unwrap();
        let layout = layout_of(&names_with(&[
            "spec_verify_ct",
            "accept_draft_tokens",
            FINISHED_STATUS_CODES,
            FINISHED_MESSAGES,
        ]));
        let decoded = decode_slim_batch(&bytes, &layout).unwrap();
        assert_eq!(decoded.finished_status_codes, vec![Some(429)]);
        assert_eq!(
            decoded.finished_messages,
            vec![Some("the queue is full".to_string())]
        );
        assert_eq!(
            BatchTokenIDOutSlim {
                finished_status_codes: Vec::new(),
                finished_messages: Vec::new(),
                ..decoded
            },
            vector_batch()
        );
        let short = decode_slim_batch(&python_output_bytes(), &layout).unwrap();
        assert_eq!(short, vector_batch());
    }

    #[test]
    fn into_outputs_carries_the_finish_details_per_request() {
        let outputs = detailed_batch().into_outputs().unwrap();
        assert_eq!(outputs[0].finish_reason.as_deref(), Some("abort"));
        assert_eq!(outputs[0].finish_status, Some(400));
        assert_eq!(outputs[0].finish_message.as_deref(), Some(REFUSAL));
        assert_eq!(outputs[1].finish_reason, None);
        assert_eq!(outputs[1].finish_status, None);
        assert_eq!(outputs[1].finish_message, None);
        let plain = vector_batch().into_outputs().unwrap();
        assert_eq!(
            (plain[0].finish_status, plain[0].finish_message.clone()),
            (None, None)
        );
        let ragged = BatchTokenIDOutSlim {
            finished_status_codes: vec![Some(400)],
            ..detailed_batch()
        };
        let error = ragged.into_outputs().unwrap_err().to_string();
        assert!(error.contains("ragged columns"), "{error}");
        assert!(error.contains("finished_status_codes=1"), "{error}");
    }

    /// The columns a TokenSpeed engine host emits and declares, in its order
    /// (`ts-wire`'s `BatchTokenIDOutSlim::FIELDS`).
    const TOKENSPEED_COLUMNS: [&str; 22] = [
        "rids",
        "output_ids",
        "finished_reasons",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "output_token_logprobs_val",
        "output_token_logprobs_idx",
        "engine_index",
        "num_running",
        "num_waiting",
        "kv_active_pages",
        "kv_total_pages",
        "finish_reason_details",
        "spec_verify_ct",
        "accept_draft_tokens",
        "input_token_logprobs_val",
        "input_token_logprobs_idx",
        "input_top_logprobs_val",
        "input_top_logprobs_idx",
        "output_top_logprobs_val",
        "output_top_logprobs_idx",
    ];

    /// A TokenSpeed batch is read by its declared column names: the finish
    /// details give an abort's status and words, the prompt logprobs and both
    /// top-k columns reach their requests, and the speculative columns this
    /// client does not read are skipped.
    #[test]
    fn a_tokenspeed_batch_is_read_by_its_declared_column_names() {
        let mut layouts = BTreeMap::new();
        layouts.insert(
            BATCH_TOKEN_ID_OUT_SLIM_TAG.to_string(),
            TOKENSPEED_COLUMNS
                .iter()
                .map(|name| name.to_string())
                .collect(),
        );
        let layout = SlimOutputLayout::declared(&layouts);
        assert!(layout.carries_prompt_logprobs() && layout.carries_top_logprobs());
        let batch = serde_json::json!([
            BATCH_TOKEN_ID_OUT_SLIM_TAG,
            ["scored", "refused"],
            [[7], []],
            ["length", "abort"],
            [3, 9000],
            [1, 0],
            [0, 0],
            [[-0.5], []],
            [[7], []],
            0, 1, 0, 4, 100,
            [
                {"type": "length", "length": 1},
                {"type": "abort", "message": "the prompt is too long", "status_code": 400}
            ],
            [],
            [],
            [[null, -1.25, -2.5], []],
            [[1, 2, 3], []],
            [[null, [-1.25, -3.0], [-2.5, -2.75]], []],
            [[null, [2, 9], [3, 8]], []],
            [[[-0.5, -1.5]], []],
            [[[7, 4]], []],
        ]);
        let bytes = rmp_serde::to_vec(&batch).unwrap();
        let outputs = decode_slim_batch(&bytes, &layout)
            .unwrap()
            .into_outputs()
            .unwrap();
        let [scored, refused] = outputs.as_slice() else {
            panic!("two outputs");
        };
        assert_eq!(scored.input_logprobs_val, [None, Some(-1.25), Some(-2.5)]);
        assert_eq!(scored.input_logprobs_idx, [1, 2, 3]);
        assert_eq!(
            scored.input_top_logprobs_val,
            [None, Some(vec![-1.25, -3.0]), Some(vec![-2.5, -2.75])]
        );
        assert_eq!(scored.input_top_logprobs_idx[1], Some(vec![2, 9]));
        assert_eq!(scored.output_top_logprobs_val, [vec![-0.5, -1.5]]);
        assert_eq!(scored.output_top_logprobs_idx, [vec![7, 4]]);
        assert_eq!(
            (scored.finish_status, scored.finish_message.as_deref()),
            (None, None)
        );
        assert_eq!(refused.finish_status, Some(400));
        assert_eq!(
            refused.finish_message.as_deref(),
            Some("the prompt is too long")
        );
        assert!(refused.input_logprobs_val.is_empty());

        // A frame where no request carries prompt logprobs or top-k leaves
        // those columns empty for the whole frame.
        let mut quiet = batch;
        for column in 16..22 {
            quiet[column + 1] = serde_json::json!([]);
        }
        let bytes = rmp_serde::to_vec(&quiet).unwrap();
        let outputs = decode_slim_batch(&bytes, &layout)
            .unwrap()
            .into_outputs()
            .unwrap();
        assert!(outputs
            .iter()
            .all(|output| output.input_logprobs_val.is_empty()
                && output.output_top_logprobs_val.is_empty()));
    }

    const UPSTREAM_OUTPUT_SLIM_TIMING: &str =
        "dc0021b34261746368546f6b656e49444f7574536c696d92a161a162929107910892a473746f70a561626f72\
         749203029201019200009291cbbfd0000000000000909291079000000000009282a474797065a473746f70a7\
         6d6174636865640784a474797065a561626f7274a76d657373616765b9496e76616c69642072657175657374\
         3a20746f6f206d616e79a86572725f74797065cd020aab7374617475735f636f6465cd019092020092cb3ff8\
         000000000000c09293c0cbbff0000000000000cbc004000000000000909293010203909293c092cbbfe00000\
         00000000cbbff000000000000092cbbfe8000000000000cbc004000000000000909293c09209029204039092\
         9192cbbfd0000000000000cbc00800000000000090929192070190009291cb3fe800000000000090920100c0\
         c09287a4726f6c65a66465636f6465a764705f72616e6b02a774705f72616e6b03a5636c6f636b84a7686f73\
         745f6964a8776f726b65722d61b370726f636573735f696e7374616e63655f6964a970726f636573732d61aa\
         636c6f636b5f73796e63a7756e6b6e6f776eb4636c6f636b5f756e6365727461696e74795f6e73a23137a665\
         76656e747383a8616363657074656482aa74735f756e69785f6e73b331373030303030303030303030303030\
         303031aa74735f6d6f6e6f5f6e73b039303037313939323534373430393933a86b765f726561647982aa7473\
         5f756e69785f6e73b331373030303030303030323030303030303032aa74735f6d6f6e6f5f6e73b039303037\
         313939343534373430393934a866696e697368656482aa74735f756e69785f6e73b331373030303030303030\
         353030303030303033aa74735f6d6f6e6f5f6e73b039303037313939373534373430393935b06b765f6f7574\
         7075745f746f6b656e7301ad6532655f6c6174656e63795f73cb3fe8000000000000c090c0c09293c092cbbf\
         f0000000000000cbc01e000000000000c090";

    #[test]
    fn upstream_request_timing_fixture_decodes_and_older_layout_skips_it() {
        let mut columns = TOKENSPEED_COLUMNS.to_vec();
        columns.extend([
            "kv_used_pages",
            "output_token_cumulative_probs_val",
            "reasoning_tokens",
            NUM_RESIDENT_TOKENS,
            NUM_WAITING_UNCACHED_TOKENS,
            REQUEST_TIMING,
            "output_full_vocab_topk",
            ESTIMATED_RUNNING_PREFILL_TOKENS,
            ESTIMATED_PREFILL_TOKEN_RATE,
            "input_token_ids_logprobs_val",
        ]);
        let layout = layout_of(&columns);
        assert_eq!(layout.request_timing, Some(27));
        let bytes = hex(UPSTREAM_OUTPUT_SLIM_TIMING);
        let outputs = decode_slim_batch(&bytes, &layout)
            .unwrap()
            .into_outputs()
            .unwrap();
        assert_eq!(outputs.len(), 2);
        let expected = RequestTiming {
            accepted_ns: Some(9_007_199_254_740_993),
            kv_ready_ns: Some(9_007_199_454_740_994),
            finished_ns: Some(9_007_199_754_740_995),
        };
        assert_eq!(outputs[0].request_timing, Some(expected));
        assert_eq!(outputs[1].request_timing, None);
        let (prefill, tail) = expected.prefill_timing_secs().unwrap();
        assert!((prefill - 0.2).abs() < 1e-6, "{prefill}");
        assert!((tail - 0.3).abs() < 1e-6, "{tail}");

        let legacy_layout = layout_of(&TOKENSPEED_COLUMNS);
        assert_eq!(legacy_layout.request_timing, None);
        let legacy = decode_slim_batch(&bytes, &legacy_layout)
            .unwrap()
            .into_outputs()
            .unwrap();
        assert!(legacy.iter().all(|o| o.request_timing.is_none()));
    }

    #[test]
    fn request_timing_handles_dynamic_position_edge_cases_and_ragged_column() {
        let mut inside_prefix = BASE_COLUMN_NAMES.to_vec();
        inside_prefix[3] = REQUEST_TIMING;
        assert_eq!(layout_of(&inside_prefix).request_timing, None);

        let mut columns = BASE_COLUMN_NAMES.to_vec();
        columns.extend(["unknown_col", REQUEST_TIMING]);
        let layout = layout_of(&columns);
        assert_eq!(layout.request_timing, Some(14));

        let stamp = |mono: serde_json::Value| serde_json::json!({"ts_unix_ns": "1700000000000000000", "ts_mono_ns": mono});
        let frame = serde_json::json!([
            BATCH_TOKEN_ID_OUT_SLIM_TAG,
            ["a", "b", "c", "d"],
            [[1], [2], [3], [4]],
            ["stop", "stop", "stop", "stop"],
            [10, 10, 10, 10],
            [1, 1, 1, 1],
            [0, 0, 0, 0],
            [[], [], [], []],
            [[], [], [], []],
            0, 0, 0, 0, 10,
            "skipped",
            [
                {"events": {"accepted": stamp("not-a-num".into()), "kv_ready": stamp("2000".into()), "finished": stamp("".into())}},
                {"events": {"accepted": stamp("18446744073709551616".into()), "kv_ready": stamp(serde_json::Value::Null)}},
                {"events": {"accepted": stamp("5000000000".into()), "kv_ready": stamp("5000000000".into())}},
                {"events": {"accepted": stamp("6000000000".into()), "kv_ready": stamp("5000000000".into())}},
            ],
        ]);
        let bytes = rmp_serde::to_vec(&frame).unwrap();
        let outputs = decode_slim_batch(&bytes, &layout)
            .unwrap()
            .into_outputs()
            .unwrap();
        assert_eq!(
            outputs[0].request_timing,
            Some(RequestTiming {
                accepted_ns: None,
                kv_ready_ns: Some(2000),
                finished_ns: None,
            })
        );
        for output in &outputs {
            assert_eq!(
                output
                    .request_timing
                    .and_then(RequestTiming::prefill_timing_secs),
                None
            );
        }

        assert_eq!(
            RequestTiming {
                accepted_ns: Some(u64::MAX - 20_000_000),
                kv_ready_ns: Some(u64::MAX),
                finished_ns: None,
            }
            .prefill_timing_secs(),
            Some((0.02, 0.0))
        );
        assert_eq!(
            RequestTiming {
                accepted_ns: Some(1_000_000_000),
                kv_ready_ns: None,
                finished_ns: Some(1_020_000_000),
            }
            .prefill_timing_secs(),
            None
        );

        let ragged = BatchTokenIDOutSlim {
            rids: vec!["a".into(), "b".into()],
            output_ids: vec![vec![1], vec![2]],
            finished_reasons: vec!["stop".into(), "stop".into()],
            prompt_tokens: vec![3, 3],
            completion_tokens: vec![1, 1],
            cached_tokens: vec![0, 0],
            output_token_logprobs_val: vec![vec![], vec![]],
            output_token_logprobs_idx: vec![vec![], vec![]],
            request_timing: vec![Some(RequestTiming::default())],
            ..Default::default()
        };
        let preserved = ragged
            .into_outputs()
            .expect("misaligned request_timing must not reject valid terminal outputs");
        assert_eq!(preserved.len(), 2);
        assert_eq!(preserved[0].request_id, "a");
        assert_eq!(preserved[0].output_ids, vec![1]);
        assert_eq!(preserved[0].finish_reason.as_deref(), Some("stop"));
        assert_eq!(preserved[0].request_timing, None);
        assert_eq!(preserved[1].request_id, "b");
        assert_eq!(preserved[1].output_ids, vec![2]);
        assert_eq!(preserved[1].finish_reason.as_deref(), Some("stop"));
        assert_eq!(preserved[1].request_timing, None);
    }

    #[test]
    fn malformed_request_timing_shapes_preserve_outputs_and_decode_integers() {
        let mut columns = BASE_COLUMN_NAMES.to_vec();
        columns.push(REQUEST_TIMING);
        let layout = layout_of(&columns);
        let frame = serde_json::json!([
            BATCH_TOKEN_ID_OUT_SLIM_TAG,
            ["null_events", "neg_int", "pos_int", "bad_stamp", "bad_entry"],
            [[1], [2], [3], [4], [5]],
            ["stop", "stop", "stop", "stop", "stop"],
            [10, 10, 10, 10, 10],
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0],
            [[], [], [], [], []],
            [[], [], [], [], []],
            0, 0, 0, 0, 10,
            [
                {"role": "plain", "events": null},
                {"role": "plain", "events": {"accepted": {"ts_mono_ns": -1}, "kv_ready": {"ts_mono_ns": 2000}}},
                {"role": "plain", "events": {"accepted": {"ts_mono_ns": 1000}, "kv_ready": {"ts_mono_ns": 3000}}},
                {"role": "plain", "events": {"accepted": 42, "kv_ready": {"ts_mono_ns": "4000"}}},
                "bad-entry",
            ],
        ]);
        let bytes = rmp_serde::to_vec(&frame).unwrap();
        let outputs = decode_slim_batch(&bytes, &layout)
            .unwrap()
            .into_outputs()
            .unwrap();
        assert_eq!(outputs.len(), 5);
        assert_eq!(outputs[0].request_timing, Some(RequestTiming::default()));
        assert_eq!(
            outputs[1].request_timing,
            Some(RequestTiming {
                accepted_ns: None,
                kv_ready_ns: Some(2000),
                finished_ns: None,
            })
        );
        assert_eq!(
            outputs[2].request_timing,
            Some(RequestTiming {
                accepted_ns: Some(1000),
                kv_ready_ns: Some(3000),
                finished_ns: None,
            })
        );
        assert_eq!(
            outputs[3].request_timing,
            Some(RequestTiming {
                accepted_ns: None,
                kv_ready_ns: Some(4000),
                finished_ns: None,
            })
        );
        assert_eq!(outputs[4].request_timing, Some(RequestTiming::default()));

        let mut raw = match decode_value(&bytes).unwrap() {
            Value::Array(array) => array,
            other => panic!("expected array, got {other:?}"),
        };
        if let Value::Array(ref mut entries) = raw[14] {
            let ext = || Value::Ext(-1, vec![0; 8]);
            entries[0] = ext();
            entries[1] = Value::Map(vec![(Value::from("events"), ext())]);
            entries[2] = Value::Map(vec![(
                Value::from("events"),
                Value::Map(vec![(
                    Value::from("accepted"),
                    Value::Map(vec![(Value::from("ts_mono_ns"), ext())]),
                )]),
            )]);
            entries[3] = Value::Map(vec![(
                Value::from("events"),
                Value::Map(vec![(Value::from("accepted"), ext())]),
            )]);
            entries[4] = Value::Map(vec![
                (Value::from(123), Value::from("ignored")),
                (ext(), Value::from("ignored")),
            ]);
        }
        let raw_bytes = encode_msgpack(&Value::Array(raw)).unwrap();
        let decoded = decode_slim_batch(&raw_bytes, &layout)
            .unwrap()
            .into_outputs()
            .unwrap();
        for output in &decoded {
            assert_eq!(output.request_timing, Some(RequestTiming::default()));
        }
    }
}
