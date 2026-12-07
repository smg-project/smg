//! Worker-reported token usage extraction and per-tenant Prometheus metric
//! recording for the HTTP router across buffered JSON and streamed SSE
//! responses on `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.
//!
//! The same reading states an answer's tokens on its request's end
//! ([`RequestEnd::add_tokens`]), under a spec that limits tokens and under
//! no other ([`end_reads`]): on those three routes and on
//! `/v1/completions`, for the regular router and for the disaggregated
//! router's decode side. One scan of an answer feeds both readers. Where
//! the answer states a cached part of its prompt, the reading states it
//! beside the two ([`RequestEnd::add_cached_tokens`]). A pair's decode
//! answer is read for the two alone ([`CachedPart`]).
//!
//! A whole `/generate` answer states its tokens on its request's end too,
//! read by the tenant rate limiter's own reader ([`usage_from_body`]). A
//! `/generate` stream states the counts of each sample's last frame
//! ([`SseUsageTracker::generate_frame`]).
//!
//! Under a spec that limits tokens the worker of a chat or completions
//! stream is asked for its usage frame ([`asks_frame`]): its request's end
//! states the stream's tokens by it. A client that did not ask for the
//! frame reads the stream without it ([`StreamUsageObserver::read`]).

use std::{fmt, marker::PhantomData, sync::Arc};

use axum::response::Response;
use bytes::Bytes;
use openai_protocol::event_types::ResponseEvent;
use serde::{
    de::{DeserializeSeed, Error, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::value::RawValue;

use super::tenant_rate_limit::usage_from_body;
use crate::{
    observability::metrics::{metrics_labels, Metrics},
    routers::common::{place_request::Callers, placement::RequestEnd},
};

#[derive(Deserialize)]
struct UsageOnly<'a> {
    #[serde(borrow)]
    usage: Option<&'a RawValue>,
}

/// A chunk of a chat or completions stream, read for its usage and for
/// whether it holds a choice.
#[derive(Deserialize)]
struct StreamChunk<'a> {
    #[serde(borrow)]
    usage: Option<&'a RawValue>,
    choices: Option<Vec<serde::de::IgnoredAny>>,
}

pub(crate) const CHAT_COMPLETIONS_ROUTE: &str = "/v1/chat/completions";
pub(crate) const RESPONSES_ROUTE: &str = "/v1/responses";
pub(crate) const MESSAGES_ROUTE: &str = "/v1/messages";
/// Its answers carry chat's `usage`. It is read for a request's end alone:
/// the tenant metrics do not cover it.
const COMPLETIONS_ROUTE: &str = "/v1/completions";
/// Its answers report their counts in `meta_info`, an entry a sample. They
/// are read for a request's end alone: a whole answer by the tenant rate
/// limiter's reader ([`generate_usage`]), a stream by each sample's last
/// frame ([`SseUsageTracker::generate_frame`]).
const GENERATE_ROUTE: &str = "/generate";

/// Bound buffered SSE line/event bytes so an oversized frame cannot bloat
/// memory while passive usage sniffing runs on a stream.
const MAX_SSE_USAGE_EVENT_BYTES: usize = 1 << 20;

/// Whether `route` is covered by HTTP per-tenant usage extraction.
pub(crate) fn is_usage_route(route: &str) -> bool {
    matches!(
        route,
        CHAT_COMPLETIONS_ROUTE | RESPONSES_ROUTE | MESSAGES_ROUTE
    )
}

/// Whether the usage of an answer to `route` is read here: the tenant
/// metrics' three routes and `/v1/completions`. A request's end takes its
/// tokens on these four, and on `/generate` ([`end_reads`]). The metrics'
/// own routes stay [`is_usage_route`]'s.
fn reads_usage(route: &str) -> bool {
    is_usage_route(route) || route == COMPLETIONS_ROUTE
}

/// Whether the request's `end` takes an answer's tokens at all: a stage
/// hears that end, and the spec in force limits tokens
/// ([`Callers::limits_tokens`]). A limit of tokens is what asks for an
/// answer's own counts, so under every other spec no answer is read for
/// its end.
///
/// It is the test a route makes ahead of a reader: a route builds a
/// reader's arguments behind it, and a request no reader is owed builds
/// none. The handle is tested first, where the route made it: a request the
/// classic policies placed pays the one test of the word its guard keeps
/// nothing in. Laid by force into its routes.
#[inline(always)]
pub(crate) fn end_takes(end: &RequestEnd, callers: &Callers) -> bool {
    !end.is_empty() && callers.limits_tokens()
}

/// Whether the worker of a stream to `route` is asked for its usage frame:
/// a chat or completions stream under a spec that limits tokens. Such a
/// stream states its tokens in that frame alone, where its request asks. A
/// route tests this for a request that streams, where it writes the body.
/// The callers' word is asked first: a spec that limits no tokens pays one
/// load and no compare of the route.
#[inline]
pub(crate) fn asks_frame(route: &str, callers: &Callers) -> bool {
    callers.limits_tokens() && matches!(route, CHAT_COMPLETIONS_ROUTE | COMPLETIONS_ROUTE)
}

/// Whether the request's `end` takes the tokens of an answer to `route`,
/// whole or streamed: [`end_takes`], and the route's usage is read here or
/// the route is `/generate`. Laid by force into a stream's observer and
/// into [`read_whole`], which are laid by force into their routes.
#[inline(always)]
fn end_reads(route: &str, end: &RequestEnd, callers: &Callers) -> bool {
    end_takes(end, callers) && (reads_usage(route) || route == GENERATE_ROUTE)
}

/// Normalized worker-reported token counts for a single response.
///
/// `cached_tokens` and `cache_write_tokens` are subsets of `input_tokens`,
/// matching `smg_router_tokens_total`. `None` distinguishes an unreported or
/// protocol-unsupported field from an explicit `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReportedUsage {
    pub(crate) input_tokens: u64,
    pub(crate) output_tokens: u64,
    pub(crate) cached_tokens: Option<u64>,
    pub(crate) cache_write_tokens: Option<u64>,
}

/// Whether a request's end takes the cached part an answer states
/// ([`RequestEnd::add_cached_tokens`]). The answer of a pair's decode
/// states the prefix its engine was handed, whatever the cache held: the
/// pair's readers take the two counts alone, and the pair states no cached
/// part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CachedPart {
    /// One worker's answer: the cached part it states is the request's.
    Stated,
    /// A pair's decode answer: its cached part is not read.
    NotRead,
}

impl ReportedUsage {
    /// States the prompt's tokens and the output's on a request's end, each
    /// saturating at `u32::MAX`. The cached tokens are part of the prompt's:
    /// they are stated beside the two where `cached` takes them and the
    /// answer states a count over zero. A count of zero is stated by no
    /// call, and the tokens an answer wrote to a cache are no cached part.
    fn state(&self, end: &RequestEnd, cached: CachedPart) {
        let count = |tokens: u64| u32::try_from(tokens).unwrap_or(u32::MAX);
        end.add_tokens(count(self.input_tokens), count(self.output_tokens));
        if let (CachedPart::Stated, Some(part @ 1..)) = (cached, self.cached_tokens) {
            end.add_cached_tokens(count(part));
        }
    }
}

/// Final token-usage accounting verdict for a selected HTTP response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UsageOutcome {
    Reported(ReportedUsage),
    Unreported,
    Interrupted,
}

/// Authenticated tenant and route metadata for recording a response's usage.
#[derive(Debug, Clone)]
pub(crate) struct TenantUsageTarget {
    tenant_id: Arc<str>,
    model: String,
    route: &'static str,
    endpoint: &'static str,
}

impl TenantUsageTarget {
    pub(crate) fn new(
        tenant_id: Arc<str>,
        model: impl Into<String>,
        route: &'static str,
        endpoint: &'static str,
    ) -> Self {
        Self {
            tenant_id,
            model: model.into(),
            route,
            endpoint,
        }
    }

    pub(crate) fn route(&self) -> &'static str {
        self.route
    }

    pub(crate) fn record(&self, outcome: UsageOutcome) {
        let outcome_label = match outcome {
            UsageOutcome::Reported(usage) => {
                Metrics::record_tenant_tokens(
                    &self.tenant_id,
                    &self.model,
                    self.endpoint,
                    usage.input_tokens,
                    usage.output_tokens,
                    usage.cached_tokens,
                    usage.cache_write_tokens,
                );
                metrics_labels::USAGE_OUTCOME_REPORTED
            }
            UsageOutcome::Unreported => metrics_labels::USAGE_OUTCOME_UNREPORTED,
            UsageOutcome::Interrupted => metrics_labels::USAGE_OUTCOME_INTERRUPTED,
        };
        Metrics::record_tenant_usage_outcome(
            &self.tenant_id,
            &self.model,
            self.endpoint,
            outcome_label,
        );
    }
}

/// Response extension carried by the error answer to a buffered body whose
/// read failed after a successful head. The outcome is recorded only where
/// that answer is the request's final one, so a retried attempt drops it
/// unrecorded.
#[derive(Clone)]
pub(crate) struct InterruptedUsage(TenantUsageTarget);

impl InterruptedUsage {
    pub(crate) fn mark(response: &mut Response, target: TenantUsageTarget) {
        response.extensions_mut().insert(Self(target));
    }

    /// Record `interrupted` for a final answer that carries the mark.
    pub(crate) fn record_final(response: &mut Response) {
        if let Some(Self(target)) = response.extensions_mut().remove::<Self>() {
            target.record(UsageOutcome::Interrupted);
        }
    }
}

/// A whole answer's usage, read once for both of its readers. The tenant
/// metrics record it for `target`, where the route holds one, as they did
/// before a request's end read it. The request's `end` takes the answer's
/// tokens under a spec that limits tokens ([`end_reads`]): they are stated
/// ahead of the end's report.
///
/// `samples` is how many answers each prompt of the request gets, where the
/// route read its request: a `/generate` answer is counted by it
/// ([`generate_usage`]). The answer of a request that went unread states
/// none on that route.
///
/// With neither reader the body is not read: both tests stand in the
/// route, laid there by force, and the reading is a call behind them. A
/// route makes the same two tests first, in its own text ([`end_takes`],
/// and its target's), and calls this behind them: so it asks a guard for
/// its handle, and builds this call's arguments, only where a reader is
/// owed.
///
/// `cached` says whether the end takes the answer's cached part too: a
/// pair's decode answer is read for its two counts alone ([`CachedPart`]).
#[inline(always)]
pub(crate) fn read_whole(
    route: &str,
    body: &[u8],
    target: Option<&TenantUsageTarget>,
    end: &RequestEnd,
    callers: &Callers,
    samples: Option<u32>,
    cached: CachedPart,
) {
    let stated = end_reads(route, end, callers);
    if target.is_some() || stated {
        read_for(route, body, target, end, stated.then_some(cached), samples);
    }
}

/// [`read_whole`]'s reading: for a `target`, for an `end` that is `stated`
/// the answer's tokens, or for both. `stated` is `None` where the end takes
/// none, and else whether it takes the cached part. Out of line: an answer
/// nobody reads never comes here.
#[inline(never)]
fn read_for(
    route: &str,
    body: &[u8],
    target: Option<&TenantUsageTarget>,
    end: &RequestEnd,
    stated: Option<CachedPart>,
    samples: Option<u32>,
) {
    let reported = match target {
        // A target reads by its own route, as it always did.
        Some(target) => extract_buffered_usage(target.route, body),
        None if route == GENERATE_ROUTE => generate_usage(samples, body),
        None => extract_buffered_usage(route, body),
    };
    if let (Some(cached), Some(usage)) = (stated, reported) {
        usage.state(end, cached);
    }
    if let Some(target) = target {
        target.record(reported.map_or(UsageOutcome::Unreported, UsageOutcome::Reported));
    }
}

/// The usage of a whole `/generate` answer, by the tenant rate limiter's
/// reader ([`usage_from_body`]): a reservation settles by these counts, so
/// a spec's limit and the limiter count one number. `samples` is how many
/// answers each prompt of the request gets: every entry of a prompt repeats
/// its count, and the reader counts each prompt once. `None` where nobody
/// read the request, and for an answer the reader does not read whole.
fn generate_usage(samples: Option<u32>, body: &[u8]) -> Option<ReportedUsage> {
    let usage = usage_from_body(GENERATE_ROUTE, samples?, body)?;
    Some(ReportedUsage {
        input_tokens: u64::from(usage.actual_input_tokens),
        output_tokens: u64::from(usage.completion_tokens),
        cached_tokens: None,
        cache_write_tokens: None,
    })
}

/// Extract worker-reported usage from a buffered JSON response body.
pub(crate) fn extract_buffered_usage(route: &str, body: &[u8]) -> Option<ReportedUsage> {
    if !reads_usage(route) {
        return None;
    }

    parse_route_usage(route, &body_usage(body)?)
}

/// The counts of the `usage` object of a whole JSON answer: `None` for a
/// body that is not JSON, and for a `usage` that is absent, `null` or not
/// an object. The rest of the answer is scanned past, not built.
pub(crate) fn body_usage(body: &[u8]) -> Option<UsageCounts> {
    let raw_usage = serde_json::from_slice::<UsageOnly<'_>>(body).ok()?.usage?;
    read_usage(raw_usage.get()).ok()?
}

/// How many entries a `/generate` answer holds and the sums of their
/// `meta_info.prompt_tokens` and `meta_info.completion_tokens`.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct GenerateCounts {
    pub(crate) entries: u64,
    pub(crate) prompt_tokens: u64,
    pub(crate) completion_tokens: u64,
}

/// The counts of a whole `/generate` answer: one entry, or a non-empty
/// array of them, each reporting both counts of its `meta_info` as `u32`s.
/// `None` for a body that is not JSON and for an answer of any other shape.
/// The body is read whole and as a `serde_json::Value` reads it, but no
/// tree is built: the text of an entry is scanned past.
pub(crate) fn generate_counts(body: &[u8]) -> Option<GenerateCounts> {
    let mut deserializer = serde_json::Deserializer::from_slice(body);
    let GenerateAnswer(counts) = whole::<GenerateAnswer>()
        .deserialize(&mut deserializer)
        .ok()?;
    deserializer.end().ok()?;
    counts
}

fn parse_route_usage(route: &str, usage: &UsageCounts) -> Option<ReportedUsage> {
    match route {
        CHAT_COMPLETIONS_ROUTE | COMPLETIONS_ROUTE => parse_openai_usage(
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.prompt_cached,
        ),
        RESPONSES_ROUTE => {
            parse_openai_usage(usage.input_tokens, usage.output_tokens, usage.input_cached)
        }
        MESSAGES_ROUTE => parse_messages_usage(usage),
        _ => None,
    }
}

fn parse_openai_usage(input: Count, output: Count, cached: Count) -> Option<ReportedUsage> {
    let input_tokens = input.required()?;
    let output_tokens = output.required()?;
    let cached_tokens = cached.optional()?.map(|cached| cached.min(input_tokens));
    Some(ReportedUsage {
        input_tokens,
        output_tokens,
        cached_tokens,
        cache_write_tokens: None,
    })
}

fn parse_messages_usage(usage: &UsageCounts) -> Option<ReportedUsage> {
    let raw_input = usage.input_tokens.required()?;
    let output_tokens = usage.output_tokens.required()?;
    let cache_read = usage.cache_read_input_tokens.optional()?;
    let cache_write = usage.cache_creation_input_tokens.optional()?;
    let input_tokens = raw_input
        .checked_add(cache_read.unwrap_or(0))?
        .checked_add(cache_write.unwrap_or(0))?;
    Some(ReportedUsage {
        input_tokens,
        output_tokens,
        cached_tokens: cache_read,
        cache_write_tokens: cache_write,
    })
}

/// Reads the counts of a usage value from its text: `None` where the value
/// is not an object. Every value is read whole and as a `serde_json::Value`
/// reads it, so the text a `Value` refuses is refused, but no tree is built.
fn read_usage(text: &str) -> serde_json::Result<Option<UsageCounts>> {
    read_text::<Usage>(text).map(|Usage(counts)| counts)
}

/// Reads a JSON text whole, as `T` takes it.
fn read_text<T: Take>(text: &str) -> serde_json::Result<T> {
    let mut deserializer = serde_json::Deserializer::from_str(text);
    let value = whole::<T>().deserialize(&mut deserializer)?;
    deserializer.end()?;
    Ok(value)
}

/// One count of a usage object, as `serde_json::Value::as_u64` reads it.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) enum Count {
    /// The key is absent or its value is `null`.
    #[default]
    Missing,
    /// A whole number a `u64` holds.
    Number(u64),
    /// Any other value.
    Invalid,
}

impl Count {
    /// A count the usage must state.
    pub(crate) fn required(self) -> Option<u64> {
        match self {
            Self::Number(count) => Some(count),
            Self::Missing | Self::Invalid => None,
        }
    }

    /// A count the usage must state, where a `u32` holds it.
    pub(crate) fn as_u32(self) -> Option<u32> {
        u32::try_from(self.required()?).ok()
    }

    /// A count the usage may leave out or state as `null`: any other value
    /// voids the read.
    pub(crate) fn optional(self) -> Option<Option<u64>> {
        match self {
            Self::Missing => Some(None),
            Self::Number(count) => Some(Some(count)),
            Self::Invalid => None,
        }
    }
}

/// The counts of a usage object the routes read. A repeated key keeps its
/// last value, as in a `serde_json::Value`.
#[derive(Debug, Default)]
pub(crate) struct UsageCounts {
    pub(crate) prompt_tokens: Count,
    pub(crate) completion_tokens: Count,
    /// The `cached_tokens` of `prompt_tokens_details`.
    prompt_cached: Count,
    pub(crate) input_tokens: Count,
    pub(crate) output_tokens: Count,
    /// The `cached_tokens` of `input_tokens_details`.
    input_cached: Count,
    pub(crate) cache_read_input_tokens: Count,
    pub(crate) cache_creation_input_tokens: Count,
    /// The totals of an Interactions usage.
    pub(crate) total_input_tokens: Count,
    pub(crate) total_output_tokens: Count,
    pub(crate) total_thought_tokens: Count,
    pub(crate) total_tool_use_tokens: Count,
}

/// A key of a usage object or of its details, or of an entry of a
/// `/generate` answer or of its `meta_info`.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum UsageKey {
    PromptTokens,
    CompletionTokens,
    PromptTokensDetails,
    InputTokens,
    OutputTokens,
    InputTokensDetails,
    CacheReadInputTokens,
    CacheCreationInputTokens,
    CachedTokens,
    TotalInputTokens,
    TotalOutputTokens,
    TotalThoughtTokens,
    TotalToolUseTokens,
    MetaInfo,
    /// The key `serde_json` (its `raw_value` feature) reads an object by,
    /// where it comes first, as the JSON text of its one value: a `Value`
    /// parses `{"$serde_json::private::RawValue": "[1, 2]"}` as `[1, 2]`.
    #[serde(rename = "$serde_json::private::RawValue")]
    RawValue,
    #[serde(other)]
    Other,
}

/// What a usage read keeps of one JSON value: a shape it does not take is
/// walked to its end and kept as [`Take::OTHER`].
trait Take: Sized {
    const OTHER: Self;

    fn null() -> Self {
        Self::OTHER
    }

    fn number(_count: u64) -> Self {
        Self::OTHER
    }

    fn object<'de, A: MapAccess<'de>>(mut keys: Keys<A>) -> Result<Self, A::Error> {
        while keys.next()?.is_some() {
            keys.skip()?;
        }
        Ok(Self::OTHER)
    }

    fn array<'de, A: SeqAccess<'de>>(mut items: A) -> Result<Self, A::Error> {
        while items.next_element_seed(whole::<Skip>())?.is_some() {}
        Ok(Self::OTHER)
    }
}

/// A value no route reads.
struct Skip;

impl Take for Skip {
    const OTHER: Self = Self;
}

impl Take for Count {
    const OTHER: Self = Self::Invalid;

    fn null() -> Self {
        Self::Missing
    }

    fn number(count: u64) -> Self {
        Self::Number(count)
    }
}

/// The `cached_tokens` of a details object: details absent or `null` read
/// as [`Count::Missing`], details of any other shape as [`Count::Invalid`].
struct Details(Count);

impl Take for Details {
    const OTHER: Self = Self(Count::Invalid);

    fn null() -> Self {
        Self(Count::Missing)
    }

    fn object<'de, A: MapAccess<'de>>(mut keys: Keys<A>) -> Result<Self, A::Error> {
        let mut cached = Count::Missing;
        while let Some(key) = keys.next()? {
            match key {
                UsageKey::CachedTokens => cached = keys.value()?,
                _ => keys.skip()?,
            }
        }
        Ok(Self(cached))
    }
}

/// A usage value: its counts where it is an object.
struct Usage(Option<UsageCounts>);

impl Take for Usage {
    const OTHER: Self = Self(None);

    fn object<'de, A: MapAccess<'de>>(mut keys: Keys<A>) -> Result<Self, A::Error> {
        let mut counts = UsageCounts::default();
        while let Some(key) = keys.next()? {
            match key {
                UsageKey::PromptTokens => counts.prompt_tokens = keys.value()?,
                UsageKey::CompletionTokens => counts.completion_tokens = keys.value()?,
                UsageKey::PromptTokensDetails => {
                    counts.prompt_cached = keys.value::<Details>()?.0;
                }
                UsageKey::InputTokens => counts.input_tokens = keys.value()?,
                UsageKey::OutputTokens => counts.output_tokens = keys.value()?,
                UsageKey::InputTokensDetails => counts.input_cached = keys.value::<Details>()?.0,
                UsageKey::CacheReadInputTokens => counts.cache_read_input_tokens = keys.value()?,
                UsageKey::CacheCreationInputTokens => {
                    counts.cache_creation_input_tokens = keys.value()?;
                }
                UsageKey::TotalInputTokens => counts.total_input_tokens = keys.value()?,
                UsageKey::TotalOutputTokens => counts.total_output_tokens = keys.value()?,
                UsageKey::TotalThoughtTokens => counts.total_thought_tokens = keys.value()?,
                UsageKey::TotalToolUseTokens => counts.total_tool_use_tokens = keys.value()?,
                UsageKey::CachedTokens
                | UsageKey::MetaInfo
                | UsageKey::RawValue
                | UsageKey::Other => keys.skip()?,
            }
        }
        Ok(Self(Some(counts)))
    }
}

/// A `/generate` answer: its counts where it is one entry or a non-empty
/// array of entries that each report both counts.
struct GenerateAnswer(Option<GenerateCounts>);

impl Take for GenerateAnswer {
    const OTHER: Self = Self(None);

    fn object<'de, A: MapAccess<'de>>(keys: Keys<A>) -> Result<Self, A::Error> {
        let Entry(counts) = Entry::object(keys)?;
        Ok(Self(
            counts.map(|counts| GenerateCounts::default().add(counts)),
        ))
    }

    fn array<'de, A: SeqAccess<'de>>(mut items: A) -> Result<Self, A::Error> {
        let mut sums = Some(GenerateCounts::default());
        while let Some(Entry(counts)) = items.next_element_seed(whole())? {
            sums = sums.zip(counts).map(|(sums, counts)| sums.add(counts));
        }
        Ok(Self(sums.filter(|sums| sums.entries > 0)))
    }
}

impl GenerateCounts {
    /// These counts with one entry more, of `prompt` and `completion`.
    fn add(self, (prompt, completion): (u32, u32)) -> Self {
        Self {
            entries: self.entries + 1,
            prompt_tokens: self.prompt_tokens + u64::from(prompt),
            completion_tokens: self.completion_tokens + u64::from(completion),
        }
    }
}

/// An entry of a `/generate` answer: the counts of its `meta_info`.
struct Entry(Option<(u32, u32)>);

impl Take for Entry {
    const OTHER: Self = Self(None);

    fn object<'de, A: MapAccess<'de>>(mut keys: Keys<A>) -> Result<Self, A::Error> {
        let mut counts = None;
        while let Some(key) = keys.next()? {
            match key {
                UsageKey::MetaInfo => counts = keys.value::<MetaInfo>()?.0,
                _ => keys.skip()?,
            }
        }
        Ok(Self(counts))
    }
}

/// The `meta_info` of a `/generate` entry: its `prompt_tokens` and
/// `completion_tokens` where both are `u32`s.
struct MetaInfo(Option<(u32, u32)>);

impl Take for MetaInfo {
    const OTHER: Self = Self(None);

    fn object<'de, A: MapAccess<'de>>(mut keys: Keys<A>) -> Result<Self, A::Error> {
        let (mut prompt, mut completion) = (Count::Missing, Count::Missing);
        while let Some(key) = keys.next()? {
            match key {
                UsageKey::PromptTokens => prompt = keys.value()?,
                UsageKey::CompletionTokens => completion = keys.value()?,
                _ => keys.skip()?,
            }
        }
        Ok(Self(prompt.as_u32().zip(completion.as_u32())))
    }
}

/// The keys of an object a usage read takes apart, the first one already
/// read: the visitor reads it first to see whether it is
/// [`UsageKey::RawValue`].
struct Keys<A> {
    first: Option<UsageKey>,
    map: A,
}

impl<'de, A: MapAccess<'de>> Keys<A> {
    fn next(&mut self) -> Result<Option<UsageKey>, A::Error> {
        match self.first.take() {
            Some(key) => Ok(Some(key)),
            None => self.map.next_key(),
        }
    }

    /// The value of the key last read, as `T` takes it.
    fn value<T: Take>(&mut self) -> Result<T, A::Error> {
        self.map.next_value_seed(whole())
    }

    /// Walks the value of the key last read to its end.
    fn skip(&mut self) -> Result<(), A::Error> {
        self.value::<Skip>().map(|Skip| ())
    }
}

/// The value of an object keyed first by [`UsageKey::RawValue`]: a string
/// whose JSON text is read as the object.
struct RawText<T>(PhantomData<T>);

impl<'de, T: Take> DeserializeSeed<'de> for RawText<T> {
    type Value = T;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<T, D::Error> {
        deserializer.deserialize_str(self)
    }
}

impl<T: Take> Visitor<'_> for RawText<T> {
    type Value = T;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON text")
    }

    fn visit_str<E: Error>(self, text: &str) -> Result<T, E> {
        read_text(text).map_err(E::custom)
    }
}

/// Reads one JSON value whole, as `T` takes it.
struct Whole<T>(PhantomData<T>);

fn whole<T>() -> Whole<T> {
    Whole(PhantomData)
}

impl<'de, T: Take> DeserializeSeed<'de> for Whole<T> {
    type Value = T;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<T, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de, T: Take> Visitor<'de> for Whole<T> {
    type Value = T;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("any JSON value")
    }

    fn visit_unit<E: Error>(self) -> Result<T, E> {
        Ok(T::null())
    }

    fn visit_u64<E: Error>(self, count: u64) -> Result<T, E> {
        Ok(T::number(count))
    }

    fn visit_i64<E: Error>(self, count: i64) -> Result<T, E> {
        Ok(u64::try_from(count).map_or(T::OTHER, T::number))
    }

    fn visit_f64<E: Error>(self, _: f64) -> Result<T, E> {
        Ok(T::OTHER)
    }

    fn visit_bool<E: Error>(self, _: bool) -> Result<T, E> {
        Ok(T::OTHER)
    }

    fn visit_str<E: Error>(self, _: &str) -> Result<T, E> {
        Ok(T::OTHER)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, items: A) -> Result<T, A::Error> {
        T::array(items)
    }

    /// An object whose first key is [`UsageKey::RawValue`] reads as the JSON
    /// text of its value, as a `Value` reads it.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<T, A::Error> {
        match map.next_key()? {
            Some(UsageKey::RawValue) => map.next_value_seed(RawText(PhantomData)),
            first => T::object(Keys { first, map }),
        }
    }
}

/// Incremental SSE scanner that extracts final worker-reported usage without
/// allocating JSON trees on normal token-delta frames.
pub(crate) struct SseUsageTracker {
    route: &'static str,
    line_buf: Vec<u8>,
    event_data: Vec<u8>,
    skip_line: bool,
    skip_event: bool,
    /// The previous chunk ended on CR: a leading LF completes that CRLF.
    after_cr: bool,
    /// The scan of the open event's data on `/generate` once it passes the
    /// bound ([`FrameScan`]), beside `skip_event`. Boxed: a stream that never
    /// passes the bound keeps a pointer for it, not the scan's state.
    frame: Option<Box<FrameScan>>,
    latest: Option<ReportedUsage>,
    messages: MessagesStreamState,
}

#[derive(Default)]
struct MessagesStreamState {
    saw_start: bool,
    saw_delta: bool,
    saw_stop: bool,
    invalid: bool,
    raw_input: Option<u64>,
    output_tokens: Option<u64>,
    cache_read: Option<u64>,
    cache_write: Option<u64>,
}

impl MessagesStreamState {
    fn apply_usage(&mut self, usage: Option<&UsageCounts>, require_input: bool) {
        let Some(usage) = usage else {
            self.invalid = true;
            return;
        };
        let input = usage.input_tokens.optional();
        let output = usage.output_tokens.optional();
        let cache_read = usage.cache_read_input_tokens.optional();
        let cache_write = usage.cache_creation_input_tokens.optional();

        let (Some(input), Some(output), Some(cache_read), Some(cache_write)) =
            (input, output, cache_read, cache_write)
        else {
            self.invalid = true;
            return;
        };

        if require_input && input.is_none() {
            self.invalid = true;
            return;
        }
        if let Some(n) = input {
            self.raw_input = Some(n);
        }
        if let Some(n) = output {
            self.output_tokens = Some(n);
        }
        if let Some(n) = cache_read {
            self.cache_read = Some(n);
        }
        if let Some(n) = cache_write {
            self.cache_write = Some(n);
        }
    }

    fn finish(&self) -> Option<ReportedUsage> {
        if self.invalid || !self.saw_start || !(self.saw_delta || self.saw_stop) {
            return None;
        }
        let raw_input = self.raw_input?;
        let output_tokens = self.output_tokens?;
        let input_tokens = raw_input
            .checked_add(self.cache_read.unwrap_or(0))?
            .checked_add(self.cache_write.unwrap_or(0))?;
        Some(ReportedUsage {
            input_tokens,
            output_tokens,
            cached_tokens: self.cache_read,
            cache_write_tokens: self.cache_write,
        })
    }
}

impl SseUsageTracker {
    pub(crate) fn new(route: &'static str) -> Self {
        Self {
            route,
            line_buf: Vec::new(),
            event_data: Vec::new(),
            skip_line: false,
            skip_event: false,
            after_cr: false,
            frame: None,
            latest: None,
            messages: MessagesStreamState::default(),
        }
    }

    /// Feed a body chunk. Lines end at CR, LF, or CRLF; a CRLF split across
    /// chunks is one line end.
    ///
    /// A line that lies whole in the chunk is read where it lies, and so is
    /// an event of one `data:` line that ends in the same chunk: only a line
    /// or an event that a chunk end cuts is copied into a buffer.
    pub(crate) fn feed(&mut self, chunk: &[u8]) {
        self.scan(chunk, |_, _| {});
    }

    /// [`Self::feed`], telling `ended` each event that ends in `chunk`: how
    /// many of the chunk's bytes stand ahead of the end of its blank line,
    /// and whether it is a frame of usage alone ([`Self::process_event`]).
    fn scan(&mut self, chunk: &[u8], mut ended: impl FnMut(usize, bool)) {
        let mut rest = chunk;
        if self.after_cr && !rest.is_empty() {
            self.after_cr = false;
            rest = rest.strip_prefix(b"\n").unwrap_or(rest);
        }
        // The open event's only `data:` payload so far, lent by `chunk`.
        let mut pending: Option<&[u8]> = None;
        while let Some(end) = memchr::memchr2(b'\n', b'\r', rest) {
            let line = &rest[..end];
            let event = if self.skip_line || !self.line_buf.is_empty() {
                // The line began in an earlier chunk.
                self.push_line_bytes(line);
                self.finish_line()
            } else if line.len() > MAX_SSE_USAGE_EVENT_BYTES {
                let before = pending.take().unwrap_or(&self.event_data);
                let payload = Self::data_payload(line);
                Self::pass_bound(
                    self.route,
                    &mut self.frame,
                    self.skip_event,
                    before,
                    payload,
                );
                self.skip_event = true;
                self.event_data.clear();
                None
            } else {
                self.finish_whole_line(line, &mut pending)
            };
            let is_cr = rest[end] == b'\r';
            rest = &rest[end + 1..];
            if is_cr {
                if rest.is_empty() {
                    self.after_cr = true;
                } else {
                    rest = rest.strip_prefix(b"\n").unwrap_or(rest);
                }
            }
            if let Some(alone) = event {
                ended(chunk.len() - rest.len(), alone);
            }
        }
        if let Some(payload) = pending {
            self.event_data.extend_from_slice(payload);
        }
        self.push_line_bytes(rest);
    }

    /// The usage the events fed so far report: what a stream that ends
    /// cleanly here is recorded with ([`Self::finish_clean`]).
    fn reported(&self) -> Option<ReportedUsage> {
        match self.route {
            MESSAGES_ROUTE => self.messages.finish(),
            CHAT_COMPLETIONS_ROUTE | COMPLETIONS_ROUTE | RESPONSES_ROUTE => self.latest,
            GENERATE_ROUTE => self.latest,
            _ => None,
        }
    }

    /// The outcome of a stream that ended cleanly. A trailing line or event
    /// without its terminating blank line is discarded, as SSE requires.
    pub(crate) fn finish_clean(self) -> UsageOutcome {
        self.reported()
            .map_or(UsageOutcome::Unreported, UsageOutcome::Reported)
    }

    fn push_line_bytes(&mut self, bytes: &[u8]) {
        if self.skip_line {
            // A `data:` line past the bound goes on to the frame's scan.
            if let Some(frame) = self.frame.as_mut() {
                frame.feed(bytes);
            }
            return;
        }
        if bytes.is_empty() {
            return;
        }
        if self.line_buf.len().saturating_add(bytes.len()) > MAX_SSE_USAGE_EVENT_BYTES {
            // Enough of the line to tell a `data:` line and its payload.
            let head = b"data: ".len().saturating_sub(self.line_buf.len());
            let (head, rest) = bytes.split_at(head.min(bytes.len()));
            self.line_buf.extend_from_slice(head);
            let payload = Self::data_payload(&self.line_buf);
            Self::pass_bound(
                self.route,
                &mut self.frame,
                self.skip_event,
                &self.event_data,
                payload,
            );
            if let Some(frame) = self.frame.as_mut() {
                frame.feed(rest);
            }
            self.line_buf.clear();
            self.skip_line = true;
            return;
        }
        self.line_buf.extend_from_slice(bytes);
    }

    /// The payload of a `data:` line, `None` for a line of another field.
    fn data_payload(line: &[u8]) -> Option<&[u8]> {
        let after_colon = line.strip_prefix(b"data:")?;
        Some(after_colon.strip_prefix(b" ").unwrap_or(after_colon))
    }

    /// A line of the open event passes the bound, and the event is not
    /// kept. On `/generate` a `data:` line's `payload` goes on to the
    /// frame's scan instead, behind the event's data so far (`before`):
    /// the event is then read as it passes ([`FrameScan`]).
    fn pass_bound(
        route: &str,
        frame: &mut Option<Box<FrameScan>>,
        skip_event: bool,
        before: &[u8],
        payload: Option<&[u8]>,
    ) {
        match (frame.as_mut(), payload) {
            (Some(scan), Some(payload)) => {
                scan.feed(b"\n");
                scan.feed(payload);
            }
            (None, Some(payload)) if !skip_event && route == GENERATE_ROUTE => {
                *frame = Some(Box::new(FrameScan::new(before, payload)));
            }
            _ => *frame = None,
        }
    }

    /// The end of a line that began in an earlier chunk. `Some` where the
    /// line is blank and ends an event: [`Self::flush_event`]'s word of it.
    fn finish_line(&mut self) -> Option<bool> {
        if self.skip_line {
            self.skip_line = false;
            self.skip_event = true;
            self.event_data.clear();
            return None;
        }
        let line = self.line_buf.as_slice();
        let mut event = None;
        if line.is_empty() {
            event = Some(self.flush_event(None));
        } else if let Some(payload) = Self::data_payload(line) {
            Self::join_data(
                self.route,
                &mut self.event_data,
                &mut self.skip_event,
                &mut self.frame,
                payload,
            );
        }
        self.line_buf.clear();
        event
    }

    /// The end of a line that lies whole in the chunk. `pending` is the
    /// payload of the open event's only `data:` line while the chunk still
    /// lends it: an event that ends there is read in place. `Some` where the
    /// line is blank and ends an event, as [`Self::finish_line`] answers.
    fn finish_whole_line<'a>(
        &mut self,
        line: &'a [u8],
        pending: &mut Option<&'a [u8]>,
    ) -> Option<bool> {
        if line.is_empty() {
            return Some(self.flush_event(pending.take()));
        }
        if let Some(payload) = Self::data_payload(line) {
            if !self.skip_event && pending.is_none() && self.event_data.is_empty() {
                if !payload.is_empty() {
                    *pending = Some(payload);
                }
                return None;
            }
            if let Some(first) = pending.take() {
                self.event_data.extend_from_slice(first);
            }
            Self::join_data(
                self.route,
                &mut self.event_data,
                &mut self.skip_event,
                &mut self.frame,
                payload,
            );
        }
        None
    }

    /// Append one `data:` payload to the open event, its lines joined by LF.
    /// Data that passes the bound is not kept ([`Self::pass_bound`]).
    fn join_data(
        route: &str,
        event_data: &mut Vec<u8>,
        skip_event: &mut bool,
        frame: &mut Option<Box<FrameScan>>,
        payload: &[u8],
    ) {
        if let Some(scan) = frame.as_mut() {
            scan.feed(b"\n");
            scan.feed(payload);
            return;
        }
        if *skip_event {
            return;
        }
        let extra = usize::from(!event_data.is_empty()) + payload.len();
        if event_data.len().saturating_add(extra) > MAX_SSE_USAGE_EVENT_BYTES {
            Self::pass_bound(route, frame, false, event_data, Some(payload));
            event_data.clear();
            *skip_event = true;
        } else {
            if !event_data.is_empty() {
                event_data.push(b'\n');
            }
            event_data.extend_from_slice(payload);
        }
    }

    /// The blank line that ends an event. Its data is `lent` where the
    /// event was one `data:` line its chunk still lends, else the buffer.
    /// Answers whether the event is a frame of usage alone
    /// ([`Self::process_event`]): an event that is not read is none.
    fn flush_event(&mut self, lent: Option<&[u8]>) -> bool {
        if self.skip_event {
            self.skip_event = false;
            self.event_data.clear();
            if let Some((placed, prompt, completion)) =
                self.frame.take().and_then(|scan| scan.end())
            {
                Self::sample_ended(&mut self.latest, placed, prompt, completion);
            }
            return false;
        }
        let data = lent.unwrap_or(&self.event_data);
        if data.is_empty() {
            return false;
        }
        let mut alone = false;
        Self::process_event(
            self.route,
            &mut self.latest,
            &mut self.messages,
            data,
            &mut alone,
        );
        self.event_data.clear();
        alone
    }

    /// Read one event's data, wherever it lies, into the fields it reports to.
    /// `alone` is set where the event is a frame of usage alone: a chunk of a
    /// chat or completions stream that states a usage object and holds no
    /// choice, which is the frame a worker writes where its request asks.
    fn process_event(
        route: &'static str,
        latest: &mut Option<ReportedUsage>,
        messages: &mut MessagesStreamState,
        data: &[u8],
        alone: &mut bool,
    ) {
        if data == b"[DONE]" {
            return;
        }
        let has_usage = memchr::memmem::find(data, b"usage").is_some();
        match route {
            // A completions stream carries chat's frame of `usage`.
            CHAT_COMPLETIONS_ROUTE | COMPLETIONS_ROUTE => {
                if !has_usage {
                    return;
                }
                let Ok(frame) = serde_json::from_slice::<StreamChunk<'_>>(data) else {
                    return;
                };
                let Some(raw_usage) = frame.usage else {
                    return;
                };
                if let Ok(usage) = read_usage(raw_usage.get()) {
                    if let Some(parsed) = usage
                        .as_ref()
                        .and_then(|usage| parse_route_usage(CHAT_COMPLETIONS_ROUTE, usage))
                    {
                        *latest = Some(parsed);
                    }
                    *alone = usage.is_some() && frame.choices.is_none_or(|held| held.is_empty());
                }
            }
            RESPONSES_ROUTE => {
                if !has_usage {
                    return;
                }
                #[derive(Deserialize)]
                struct ResponseFrame<'a> {
                    #[serde(rename = "type")]
                    event_type: Option<&'a str>,
                    #[serde(borrow)]
                    response: Option<&'a RawValue>,
                }
                let Ok(frame) = serde_json::from_slice::<ResponseFrame<'_>>(data) else {
                    return;
                };
                if !matches!(
                    frame.event_type,
                    Some(ResponseEvent::COMPLETED | ResponseEvent::INCOMPLETE)
                ) {
                    return;
                }
                let Some(raw_response) = frame.response else {
                    return;
                };
                let Ok(resp) = serde_json::from_str::<UsageOnly<'_>>(raw_response.get()) else {
                    return;
                };
                let Some(raw_usage) = resp.usage else {
                    return;
                };
                if let Ok(Some(usage)) = read_usage(raw_usage.get()) {
                    if let Some(parsed) = parse_route_usage(RESPONSES_ROUTE, &usage) {
                        *latest = Some(parsed);
                    }
                }
            }
            MESSAGES_ROUTE => {
                if !has_usage && memchr::memmem::find(data, b"message_stop").is_none() {
                    return;
                }
                #[derive(Deserialize)]
                struct MessagesFrame<'a> {
                    #[serde(rename = "type")]
                    event_type: Option<&'a str>,
                    #[serde(borrow)]
                    message: Option<&'a RawValue>,
                    #[serde(borrow)]
                    usage: Option<&'a RawValue>,
                }
                let Ok(frame) = serde_json::from_slice::<MessagesFrame<'_>>(data) else {
                    return;
                };
                match frame.event_type {
                    Some("message_start") => {
                        let Some(raw_message) = frame.message else {
                            return;
                        };
                        let Ok(msg) = serde_json::from_str::<UsageOnly<'_>>(raw_message.get())
                        else {
                            return;
                        };
                        let Some(raw_usage) = msg.usage else {
                            return;
                        };
                        if let Ok(usage) = read_usage(raw_usage.get()) {
                            messages.saw_start = true;
                            messages.apply_usage(usage.as_ref(), true);
                        }
                    }
                    Some("message_delta") => {
                        let Some(raw_usage) = frame.usage else {
                            return;
                        };
                        if let Ok(usage) = read_usage(raw_usage.get()) {
                            messages.saw_delta = true;
                            messages.apply_usage(usage.as_ref(), false);
                        }
                    }
                    Some("message_stop") => {
                        messages.saw_stop = true;
                    }
                    _ => {}
                }
            }
            GENERATE_ROUTE => Self::generate_frame(latest, data),
            _ => {}
        }
    }

    /// Reads one frame of a `/generate` stream. Every frame carries its
    /// sample's counts so far in `meta_info`, and a sample's last frame a
    /// finish reason: that frame's two counts are the sample's, and no
    /// other frame is read. A frame that states a null finish reason is
    /// scanned past unparsed, as a frame without `usage` is on the other
    /// routes. The scan runs from the frame's end, where `meta_info` stands
    /// behind the frame's text.
    ///
    /// A stream of one prompt with one sample names no place in its frames,
    /// and reports its prompt and its output. A frame of a batch or of
    /// several samples names its place (`index`): such a stream reports the
    /// sum of its outputs and no prompt, whichever of its samples end. Every
    /// sample of a prompt repeats the prompt's count, and nobody here knows
    /// how many of them share one. A second sample that ends takes the
    /// first's prompt back too. A count that nobody stated corrects nothing.
    fn generate_frame(latest: &mut Option<ReportedUsage>, data: &[u8]) {
        #[derive(Deserialize)]
        struct Frame {
            index: Option<serde::de::IgnoredAny>,
            meta_info: Counts,
        }
        #[derive(Deserialize)]
        struct Counts {
            finish_reason: Option<serde::de::IgnoredAny>,
            prompt_tokens: u64,
            completion_tokens: u64,
        }
        if memchr::memmem::rfind(data, b"\"finish_reason\":null").is_some() {
            return;
        }
        let Ok(Frame { index, meta_info }) = serde_json::from_slice::<Frame>(data) else {
            return;
        };
        if meta_info.finish_reason.is_none() {
            return;
        }
        let (prompt, completion) = (meta_info.prompt_tokens, meta_info.completion_tokens);
        Self::sample_ended(latest, index.is_some(), prompt, completion);
    }

    /// A sample ended, by its last frame: whether the frame names its place,
    /// and the frame's two counts ([`Self::generate_frame`]).
    fn sample_ended(
        latest: &mut Option<ReportedUsage>,
        placed: bool,
        prompt: u64,
        completion: u64,
    ) {
        let alone = !placed && latest.is_none();
        let outputs = latest.map_or(0, |ended| ended.output_tokens);
        *latest = Some(ReportedUsage {
            input_tokens: if alone { prompt } else { 0 },
            output_tokens: outputs.saturating_add(completion),
            cached_tokens: None,
            cache_write_tokens: None,
        });
    }
}

/// The keys a [`FrameScan`] reads, a bit each: the frame's `index` and
/// `meta_info`, and in `meta_info` its finish reason and its two counts.
const INDEX: u8 = 1;
const META_INFO: u8 = 1 << 1;
const FINISH_REASON: u8 = 1 << 2;
const PROMPT_TOKENS: u8 = 1 << 3;
const COMPLETION_TOKENS: u8 = 1 << 4;

/// Reads a `/generate` frame whose data passes the bound as its bytes pass,
/// and keeps none of them: the frame's `index` and its `meta_info`'s
/// `finish_reason`, `prompt_tokens` and `completion_tokens`, the values
/// [`SseUsageTracker::generate_frame`] reads of a frame under the bound.
/// Every other value is passed over by its strings and its brackets. It
/// checks no JSON grammar, so it reads as that parse does for a well-formed
/// frame alone: a malformed frame may state counts where that parse states
/// none. A frame that is not an object, that repeats a key it reads, that
/// writes any key of its own or of its `meta_info` with an escape (which
/// that parse decodes), or whose count is no whole number states nothing.
#[derive(Default)]
struct FrameScan {
    /// Open brackets: the frame's own is 1, a value of one of its keys 2.
    depth: u32,
    /// The bracket open at depth 2 is the frame's `meta_info`.
    meta: bool,
    in_string: bool,
    escaped: bool,
    /// The open string is a key where keys are read: depth 1, or 2 in
    /// `meta_info`.
    key_string: bool,
    /// The first bytes of the open or last string: `usize::MAX` long where
    /// it is longer than the room or holds an escape.
    head: [u8; 17],
    head_len: usize,
    /// Where keys are read, the next string is a key.
    expect_key: bool,
    /// Behind a key where keys are read: its value begins at the next byte
    /// that is not blank.
    colon: bool,
    /// The read key of the value behind `colon`, or of the count being read.
    key: u8,
    /// The digits of a count so far.
    count: Option<u64>,
    /// The read keys met so far.
    seen: u8,
    placed: bool,
    finished: bool,
    prompt: Option<u64>,
    completion: Option<u64>,
    /// How many bytes of `:null` follow a string `finish_reason`, plus one:
    /// [`SseUsageTracker::generate_frame`] reads a frame whose bytes hold
    /// `"finish_reason":null` as a running one.
    tail: usize,
    broken: bool,
    /// The frame's object closed.
    closed: bool,
}

impl FrameScan {
    /// The scan of an event whose data passes the bound with `payload`,
    /// behind the event's data so far, `before`.
    fn new(before: &[u8], payload: &[u8]) -> Self {
        let mut scan = Self::default();
        scan.feed(before);
        if !before.is_empty() {
            scan.feed(b"\n");
        }
        scan.feed(payload);
        scan
    }

    fn feed(&mut self, mut bytes: &[u8]) {
        while let Some((&byte, rest)) = bytes.split_first() {
            if self.broken {
                return;
            }
            if !self.in_string {
                self.byte(byte);
                bytes = rest;
            } else if self.escaped {
                self.escaped = false;
                bytes = rest;
            } else {
                // A string is passed over to its next quote or backslash.
                let end = memchr::memchr2(b'"', b'\\', bytes).unwrap_or(bytes.len());
                self.note(&bytes[..end]);
                match bytes.get(end) {
                    Some(b'\\') => {
                        self.escaped = true;
                        self.head_len = usize::MAX;
                        self.broken |= self.key_string;
                    }
                    Some(_) => {
                        self.in_string = false;
                        self.string_end();
                    }
                    None => {}
                }
                bytes = bytes.get(end + 1..).unwrap_or_default();
            }
        }
    }

    /// Notes a run of the open string's bytes in its head.
    fn note(&mut self, run: &[u8]) {
        let len = self.head_len;
        match self.head.get_mut(len..len.saturating_add(run.len())) {
            Some(room) => {
                room.copy_from_slice(run);
                self.head_len += run.len();
            }
            None => self.head_len = usize::MAX,
        }
    }

    /// The open string closed: a key where keys are read names what its
    /// value is read for.
    fn string_end(&mut self) {
        let head = self.head.get(..self.head_len).unwrap_or_default();
        if head == b"finish_reason" {
            self.tail = 1;
        }
        if !std::mem::take(&mut self.key_string) {
            return;
        }
        self.expect_key = false;
        self.key = match (self.depth, head) {
            (1, b"index") => INDEX,
            (1, b"meta_info") => META_INFO,
            (2, b"finish_reason") => FINISH_REASON,
            (2, b"prompt_tokens") => PROMPT_TOKENS,
            (2, b"completion_tokens") => COMPLETION_TOKENS,
            _ => 0,
        };
        self.broken |= (self.seen & self.key) != 0;
        self.seen |= self.key;
    }

    /// One byte outside the frame's strings.
    fn byte(&mut self, byte: u8) {
        if self.tail > 0 {
            self.tail = match b":null".get(self.tail - 1) {
                Some(&next) if next == byte => self.tail + 1,
                _ => 0,
            };
            self.broken |= self.tail > b":null".len();
        }
        if let Some(count) = self.count {
            if byte.is_ascii_digit() {
                // A whole number has no leading zero.
                self.count = count
                    .checked_mul(10)
                    .and_then(|tens| tens.checked_add(u64::from(byte - b'0')))
                    .filter(|_| count > 0);
                self.broken |= self.count.is_none();
                return;
            }
            self.count = None;
            if self.key == PROMPT_TOKENS {
                self.prompt = Some(count);
            } else {
                self.completion = Some(count);
            }
            self.key = 0;
            self.broken |= matches!(byte, b'.' | b'e' | b'E');
        }
        if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
            return;
        }
        if self.depth == 0 {
            // The frame is one object, and only blanks follow it.
            self.broken |= byte != b'{' || self.closed;
            self.depth = 1;
            self.expect_key = true;
            return;
        }
        let reads = self.depth == 1 || (self.depth == 2 && self.meta);
        if std::mem::take(&mut self.colon) {
            self.begin(byte);
        }
        match byte {
            b'"' => {
                self.in_string = true;
                self.head_len = 0;
                self.key_string = reads && self.expect_key;
            }
            b'{' | b'[' => {
                self.depth = self.depth.saturating_add(1);
                self.broken |= self.depth == u32::MAX;
                self.expect_key = self.depth == 2 && self.meta;
            }
            b'}' | b']' => {
                self.meta &= self.depth != 2;
                self.depth -= 1;
                self.closed = self.depth == 0;
            }
            b',' => self.expect_key = reads,
            b':' => self.colon = reads,
            _ => {}
        }
    }

    /// The first byte of the value of a key where keys are read.
    fn begin(&mut self, byte: u8) {
        match self.key {
            INDEX => self.placed = byte != b'n',
            FINISH_REASON => self.finished = byte != b'n',
            META_INFO => {
                self.meta = byte == b'{';
                self.broken |= !self.meta;
            }
            PROMPT_TOKENS | COMPLETION_TOKENS => {
                self.count = byte.is_ascii_digit().then(|| u64::from(byte - b'0'));
                self.broken |= self.count.is_none();
                return;
            }
            _ => {}
        }
        self.key = 0;
    }

    /// The sample the frame ended, by [`SseUsageTracker::sample_ended`]'s
    /// words, where the frame ends one.
    fn end(&self) -> Option<(bool, u64, u64)> {
        if self.broken || !self.closed || !self.finished {
            return None;
        }
        Some((self.placed, self.prompt?, self.completion?))
    }
}

/// Streaming usage observer owned by `stream_relay::Relay`: one scan of a
/// stream for whoever reads its usage. The tenant metrics record it for
/// `target`, where the route holds one. The request's end takes the tokens
/// the stream reports, under a spec that limits tokens ([`Self::state`]).
pub(crate) struct StreamUsageObserver {
    target: Option<TenantUsageTarget>,
    tracker: SseUsageTracker,
    /// Whether the request's end takes the stream's tokens ([`end_reads`]),
    /// and with them the cached part or not. `None` where it takes none.
    states: Option<CachedPart>,
    /// `Some` where the gateway asked the stream's worker for its usage
    /// frame, which is then kept from the client ([`Self::read`]): the bytes
    /// of the event the stream has open, which wait for its end.
    held: Option<Vec<u8>>,
}

impl StreamUsageObserver {
    pub(crate) fn new(target: TenantUsageTarget) -> Self {
        let tracker = SseUsageTracker::new(target.route());
        Self {
            target: Some(target),
            tracker,
            states: None,
            held: None,
        }
    }

    /// The observer of a stream to `route` for its readers: the tenant
    /// metrics' `target`, where the route holds one, and the request's
    /// `end`, where it takes the stream's tokens ([`end_reads`]). `None`
    /// where neither reads: the stream is then not scanned, and a classic
    /// request's stream pays the test of its empty handle. Both tests stand
    /// in the route, laid there by force, and the observer is made behind
    /// them. A route makes the same two tests first, in its own text
    /// ([`end_takes`], and its target's), and builds this call's arguments
    /// behind them.
    ///
    /// `cached` says whether the end takes the stream's cached part too: a
    /// pair's decode stream is read for its two counts alone
    /// ([`CachedPart`]).
    #[inline(always)]
    pub(crate) fn for_readers(
        target: Option<TenantUsageTarget>,
        route: &'static str,
        end: &RequestEnd,
        callers: &Callers,
        cached: CachedPart,
    ) -> Option<Self> {
        let states = end_reads(route, end, callers).then_some(cached);
        if target.is_none() && states.is_none() {
            return None;
        }
        Some(Self::reading(target, route, states))
    }

    /// [`Self::for_readers`]'s observer: for a `target`, for an end that
    /// takes the stream's tokens (`states`), or for both. Out of line: a
    /// stream nobody reads never comes here.
    #[inline(never)]
    fn reading(
        target: Option<TenantUsageTarget>,
        route: &'static str,
        states: Option<CachedPart>,
    ) -> Self {
        match target {
            Some(target) => Self {
                states,
                ..Self::new(target)
            },
            None => Self {
                target: None,
                tracker: SseUsageTracker::new(route),
                states,
                held: None,
            },
        }
    }

    /// [`Self::for_readers`], for a route that may have asked the stream's
    /// worker for its usage frame ([`asks_frame`]). `asked` says that it
    /// wrote the ask. The observer of such a stream stands whoever reads,
    /// and keeps the frame from the client ([`Self::read`]). `cached` is
    /// [`Self::for_readers`]'s word on the stream's cached part.
    #[inline(always)]
    pub(crate) fn for_stream(
        target: Option<TenantUsageTarget>,
        route: &'static str,
        end: &RequestEnd,
        callers: &Callers,
        cached: CachedPart,
        asked: bool,
    ) -> Option<Self> {
        if !asked {
            return Self::for_readers(target, route, end, callers, cached);
        }
        let states = end_reads(route, end, callers).then_some(cached);
        let mut observer = Self::reading(target, route, states);
        observer.held = Some(Vec::new());
        Some(observer)
    }

    pub(crate) fn feed(&mut self, chunk: &[u8]) {
        self.tracker.feed(chunk);
    }

    /// Reads `chunk` as [`Self::feed`] does, and answers what of it the
    /// client reads: all of it, but on a stream whose usage frame the
    /// gateway asked for ([`Self::for_stream`]). `None` where the client
    /// reads none of it yet, which only such a stream answers.
    #[inline]
    pub(crate) fn read(&mut self, chunk: Bytes) -> Option<Bytes> {
        if self.held.is_none() {
            self.feed(&chunk);
            return Some(chunk);
        }
        Some(self.keep(chunk)).filter(|read| !read.is_empty())
    }

    /// [`Self::read`] on a stream whose usage frame the gateway asked for.
    /// The client reads every event but a frame of usage alone
    /// ([`SseUsageTracker::process_event`]). An event goes on at its blank
    /// line, where it is known: the bytes of an event `chunk` leaves open
    /// wait for its end. An event that outgrows the scan's bound is not
    /// read: from there its bytes go on as they come. A chunk of whole
    /// events with no such frame goes on as it is. A line feed that a chunk
    /// end parts from its carriage return goes on with the next event,
    /// behind a kept frame too.
    #[inline(never)]
    fn keep(&mut self, mut chunk: Bytes) -> Bytes {
        let (tracker, Some(held)) = (&mut self.tracker, self.held.as_mut()) else {
            return chunk;
        };
        // What the client reads, once it is not the chunk's own first bytes.
        let mut out = (!held.is_empty()).then(|| std::mem::take(held));
        let mut start = 0;
        tracker.scan(&chunk, |end, alone| {
            match &mut out {
                Some(out) if !alone => out.extend_from_slice(&chunk[start..end]),
                // What waited is the frame's own first bytes.
                Some(out) if start == 0 => out.clear(),
                Some(_) => {}
                None if alone => out = Some(chunk[..start].to_vec()),
                None => {}
            }
            start = end;
        });
        // No event ended in the chunk: what waited waits on.
        if start == 0 {
            *held = out.take().unwrap_or_default();
        }
        held.extend_from_slice(&chunk[start..]);
        if held.len() > MAX_SSE_USAGE_EVENT_BYTES || tracker.skip_event {
            tracker.skip_event = true;
            tracker.event_data.clear();
            let mut all = out.unwrap_or_else(|| chunk[..start].to_vec());
            all.append(held);
            return all.into();
        }
        match out {
            Some(out) => out.into(),
            None => {
                chunk.truncate(start);
                chunk
            }
        }
    }

    /// `tail`, and behind it the bytes of an event the stream left open
    /// ([`Self::keep`]): what the client is owed where its worker's stream
    /// ends. It read such bytes before the gateway asked for the frame.
    pub(crate) fn behind(&mut self, tail: Bytes) -> Bytes {
        let Some(held) = self.held.as_mut().filter(|held| !held.is_empty()) else {
            return tail;
        };
        let mut owed = tail.to_vec();
        owed.append(held);
        owed.into()
    }

    /// States the tokens the stream's events reported on its request's
    /// `end`, ahead of that end's good report. Nothing where the end takes
    /// none, and nothing for a stream that reported no usage: zero stays
    /// the word for a count nobody stated.
    pub(crate) fn state(&self, end: &RequestEnd) {
        let Some(cached) = self.states else {
            return;
        };
        if let Some(usage) = self.tracker.reported() {
            usage.state(end, cached);
        }
    }

    pub(crate) fn finish_clean(self) {
        if let Some(target) = self.target {
            target.record(self.tracker.finish_clean());
        }
    }

    pub(crate) fn finish_interrupted(self) {
        if let Some(target) = self.target {
            target.record(UsageOutcome::Interrupted);
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/routers/http/usage/tests.rs"]
mod tests;
