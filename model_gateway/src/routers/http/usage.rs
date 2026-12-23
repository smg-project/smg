//! Extracts worker-reported token usage over JSON and SSE answers, for per-tenant Prometheus
//! metrics and, under a spec that limits tokens, for the request's end.

use std::{fmt, marker::PhantomData, sync::Arc};

use axum::response::Response;
use bytes::Bytes;
use openai_protocol::event_types::ResponseEvent;
use serde::{
    de::{DeserializeSeed, Error, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};

#[cfg(test)]
use super::tenant_rate_limit::usage_from_body;
use crate::{
    observability::metrics::{metrics_labels, Metrics},
    routers::common::{place_request::Callers, placement::RequestEnd},
};

#[derive(Deserialize)]
struct UsageOnly {
    usage: Option<Usage>,
    #[serde(default)]
    choices: ChoicesMeta,
}

#[derive(Deserialize)]
struct StreamChunk {
    usage: Option<Usage>,
    #[serde(default)]
    choices: ChoicesMeta,
}

#[derive(Deserialize)]
struct ChoiceCheck {
    #[serde(default)]
    choices: ChoicesMeta,
}

pub(crate) const CHAT_COMPLETIONS_ROUTE: &str = "/v1/chat/completions";
pub(crate) const RESPONSES_ROUTE: &str = "/v1/responses";
pub(crate) const MESSAGES_ROUTE: &str = "/v1/messages";
const COMPLETIONS_ROUTE: &str = "/v1/completions";
const GENERATE_ROUTE: &str = "/generate";

const MAX_SSE_USAGE_EVENT_BYTES: usize = 1 << 20;

pub(crate) fn is_usage_route(route: &str) -> bool {
    matches!(
        route,
        CHAT_COMPLETIONS_ROUTE | RESPONSES_ROUTE | MESSAGES_ROUTE
    )
}

fn reads_usage(route: &str) -> bool {
    is_usage_route(route) || route == COMPLETIONS_ROUTE
}

#[inline(always)]
pub(crate) fn end_takes(end: &RequestEnd, callers: &Callers) -> bool {
    !end.is_empty() && callers.reads_usage()
}

#[inline]
pub(crate) fn asks_frame(route: &str, callers: &Callers) -> bool {
    callers.limits_tokens() && matches!(route, CHAT_COMPLETIONS_ROUTE | COMPLETIONS_ROUTE)
}

#[inline(always)]
fn end_reads(route: &str, end: &RequestEnd, callers: &Callers) -> bool {
    end_takes(end, callers) && (reads_usage(route) || route == GENERATE_ROUTE)
}

/// `cached_tokens` and `cache_write_tokens` are subsets of `input_tokens`; `None` is an unreported
/// or unsupported field, distinct from an explicit `0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReportedUsage {
    pub(crate) input_tokens: u64,
    pub(crate) output_tokens: u64,
    pub(crate) cached_tokens: Option<u64>,
    pub(crate) cache_write_tokens: Option<u64>,
}

/// A pair's decode answer states the prefix its engine was handed, whatever the cache held, so the
/// pair's readers take the two counts alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CachedPart {
    Stated,
    NotRead,
}

impl ReportedUsage {
    /// Each count saturates at `u32::MAX`; tokens an answer wrote to a cache are no cached part.
    fn state(&self, end: &RequestEnd, cached: CachedPart) {
        let count = |tokens: u64| u32::try_from(tokens).unwrap_or(u32::MAX);
        end.add_tokens(count(self.input_tokens), count(self.output_tokens));
        if let (CachedPart::Stated, Some(part @ 1..)) = (cached, self.cached_tokens) {
            end.add_cached_tokens(count(part));
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UsageOutcome {
    Reported(ReportedUsage),
    Unreported,
    Interrupted,
}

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

/// The outcome is recorded only where this error answer is the request's final one, so a retried
/// attempt drops it unrecorded.
#[derive(Clone)]
pub(crate) struct InterruptedUsage(TenantUsageTarget);

impl InterruptedUsage {
    pub(crate) fn mark(response: &mut Response, target: TenantUsageTarget) {
        response.extensions_mut().insert(Self(target));
    }

    pub(crate) fn record_final(response: &mut Response) {
        if let Some(Self(target)) = response.extensions_mut().remove::<Self>() {
            target.record(UsageOutcome::Interrupted);
        }
    }
}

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
        read_for(
            route,
            body,
            target,
            end,
            stated.then_some(cached),
            callers.limits_tokens(),
            samples,
        );
    }
}

#[inline(never)]
fn read_for(
    route: &str,
    body: &[u8],
    target: Option<&TenantUsageTarget>,
    end: &RequestEnd,
    stated: Option<CachedPart>,
    limits_tokens: bool,
    samples: Option<u32>,
) {
    let (reported, multi) = match target {
        // A target reads by its own route.
        Some(target) => extract_buffered_usage_and_multi(target.route, body, samples),
        None if route == GENERATE_ROUTE => generate_usage_with_multi(samples, body)
            .map_or((None, false), |(usage, multi)| (Some(usage), multi)),
        None => extract_buffered_usage_and_multi(route, body, samples),
    };
    if let (Some(cached), Some(usage)) = (stated.filter(|_| !multi || limits_tokens), reported) {
        usage.state(end, cached);
    }
    if let Some(target) = target {
        target.record(reported.map_or(UsageOutcome::Unreported, UsageOutcome::Reported));
    }
}

/// Every entry of a prompt repeats its count and the reader counts each prompt once; `samples` is
/// `None` where nobody read the request, in which case a single-object answer infers one sample
/// while an array stays uncounted.
fn generate_usage_with_multi(samples: Option<u32>, body: &[u8]) -> Option<(ReportedUsage, bool)> {
    let counts = generate_counts(body)?;
    let samples = match samples {
        Some(samples) => samples,
        None if !counts.is_array => 1,
        None => return None,
    };
    let samples = u64::from(samples.max(1));
    if !counts.entries.is_multiple_of(samples) {
        return None;
    }
    let input_tokens = u32::try_from(counts.prompt_tokens.div_ceil(samples)).ok()?;
    let output_tokens = u32::try_from(counts.completion_tokens).ok()?;
    let cached_tokens = counts
        .cached_tokens
        .map(|cached| (cached / samples).min(u64::from(input_tokens)));
    Some((
        ReportedUsage {
            input_tokens: u64::from(input_tokens),
            output_tokens: u64::from(output_tokens),
            cached_tokens,
            cache_write_tokens: None,
        },
        counts.entries > 1,
    ))
}

#[cfg(test)]
fn generate_usage(samples: Option<u32>, body: &[u8]) -> Option<ReportedUsage> {
    generate_usage_with_multi(samples, body).map(|(usage, _)| usage)
}

fn extract_buffered_usage_and_multi(
    route: &str,
    body: &[u8],
    samples: Option<u32>,
) -> (Option<ReportedUsage>, bool) {
    if !reads_usage(route) {
        return (None, false);
    }
    let Some((counts, choices)) = body_usage_and_choices(body) else {
        return (None, false);
    };
    let multi = matches!(route, CHAT_COMPLETIONS_ROUTE | COMPLETIONS_ROUTE)
        && (samples.is_some_and(|n| n > 1) || choices.is_multi());
    (parse_route_usage(route, &counts), multi)
}

pub(crate) fn extract_buffered_usage(route: &str, body: &[u8]) -> Option<ReportedUsage> {
    if !reads_usage(route) {
        return None;
    }

    parse_route_usage(route, &body_usage(body)?)
}

fn body_usage_and_choices(body: &[u8]) -> Option<(UsageCounts, ChoicesMeta)> {
    let parsed = serde_json::from_slice::<UsageOnly>(body).ok()?;
    Some((parsed.usage?.0?, parsed.choices))
}

pub(crate) fn body_usage(body: &[u8]) -> Option<UsageCounts> {
    body_usage_and_choices(body).map(|(counts, _)| counts)
}

#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct GenerateCounts {
    pub(crate) entries: u64,
    pub(crate) is_array: bool,
    pub(crate) prompt_tokens: u64,
    pub(crate) completion_tokens: u64,
    pub(crate) cached_tokens: Option<u64>,
}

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
        RESPONSES_ROUTE
            if matches!(
                (usage.input_tokens, usage.output_tokens),
                (Count::Missing, Count::Missing)
            ) =>
        {
            parse_openai_usage(
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.prompt_cached,
            )
        }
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

#[derive(Debug, Clone, Copy, Default)]
pub(crate) enum Count {
    #[default]
    Missing,
    Number(u64),
    Invalid,
}

impl Count {
    pub(crate) fn required(self) -> Option<u64> {
        match self {
            Self::Number(count) => Some(count),
            Self::Missing | Self::Invalid => None,
        }
    }

    pub(crate) fn as_u32(self) -> Option<u32> {
        u32::try_from(self.required()?).ok()
    }

    pub(crate) fn optional(self) -> Option<Option<u64>> {
        match self {
            Self::Missing => Some(None),
            Self::Number(count) => Some(Some(count)),
            Self::Invalid => None,
        }
    }
}

/// A repeated key keeps its last value, as in a `serde_json::Value`.
#[derive(Debug, Default)]
pub(crate) struct UsageCounts {
    pub(crate) prompt_tokens: Count,
    pub(crate) completion_tokens: Count,
    prompt_cached: Count,
    pub(crate) input_tokens: Count,
    pub(crate) output_tokens: Count,
    input_cached: Count,
    pub(crate) cache_read_input_tokens: Count,
    pub(crate) cache_creation_input_tokens: Count,
    pub(crate) total_input_tokens: Count,
    pub(crate) total_output_tokens: Count,
    pub(crate) total_thought_tokens: Count,
    pub(crate) total_tool_use_tokens: Count,
}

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
    Index,
    #[serde(other)]
    Other,
}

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

struct Usage(Option<UsageCounts>);

impl<'de> Deserialize<'de> for Usage {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        whole().deserialize(deserializer)
    }
}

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
                UsageKey::CachedTokens | UsageKey::MetaInfo | UsageKey::Index | UsageKey::Other => {
                    keys.skip()?;
                }
            }
        }
        Ok(Self(Some(counts)))
    }
}

#[derive(Clone, Copy, Default)]
struct ChoicesMeta {
    count: u32,
    max_index: u32,
}

impl ChoicesMeta {
    fn is_multi(self) -> bool {
        self.count > 1 || self.max_index > 0
    }
}

impl<'de> Deserialize<'de> for ChoicesMeta {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        whole().deserialize(deserializer)
    }
}

impl Take for ChoicesMeta {
    const OTHER: Self = Self {
        count: 0,
        max_index: 0,
    };

    fn array<'de, A: SeqAccess<'de>>(mut items: A) -> Result<Self, A::Error> {
        let mut meta = Self::OTHER;
        while let Some(ChoiceEntry(idx)) = items.next_element_seed(whole())? {
            meta.count = meta.count.saturating_add(1);
            meta.max_index = meta.max_index.max(idx);
        }
        Ok(meta)
    }
}

struct ChoiceEntry(u32);

impl Take for ChoiceEntry {
    const OTHER: Self = Self(0);

    fn object<'de, A: MapAccess<'de>>(mut keys: Keys<A>) -> Result<Self, A::Error> {
        let mut idx = 0;
        while let Some(key) = keys.next()? {
            match key {
                UsageKey::Index => idx = keys.value::<Count>()?.as_u32().unwrap_or(0),
                _ => keys.skip()?,
            }
        }
        Ok(Self(idx))
    }
}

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
        let mut sums = Some(GenerateCounts {
            is_array: true,
            ..GenerateCounts::default()
        });
        while let Some(Entry(counts)) = items.next_element_seed(whole())? {
            sums = sums.zip(counts).map(|(sums, counts)| sums.add(counts));
        }
        Ok(Self(sums.filter(|sums| sums.entries > 0)))
    }
}

impl GenerateCounts {
    fn add(self, (prompt, completion, cached): (u32, u32, Option<u64>)) -> Self {
        let cached_tokens = if self.entries == 0 {
            cached
        } else {
            self.cached_tokens.zip(cached).map(|(a, b)| a + b)
        };
        Self {
            entries: self.entries + 1,
            is_array: self.is_array,
            prompt_tokens: self.prompt_tokens + u64::from(prompt),
            completion_tokens: self.completion_tokens + u64::from(completion),
            cached_tokens,
        }
    }
}

struct Entry(Option<(u32, u32, Option<u64>)>);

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

struct MetaInfo(Option<(u32, u32, Option<u64>)>);

impl Take for MetaInfo {
    const OTHER: Self = Self(None);

    fn object<'de, A: MapAccess<'de>>(mut keys: Keys<A>) -> Result<Self, A::Error> {
        let (mut prompt, mut completion, mut cached) =
            (Count::Missing, Count::Missing, Count::Missing);
        while let Some(key) = keys.next()? {
            match key {
                UsageKey::PromptTokens => prompt = keys.value()?,
                UsageKey::CompletionTokens => completion = keys.value()?,
                UsageKey::CachedTokens => cached = keys.value()?,
                _ => keys.skip()?,
            }
        }
        let Some((prompt, completion)) = prompt.as_u32().zip(completion.as_u32()) else {
            return Ok(Self(None));
        };
        let cached = match cached {
            Count::Number(n) => Some(n.min(u64::from(prompt))),
            Count::Missing | Count::Invalid => None,
        };
        Ok(Self(Some((prompt, completion, cached))))
    }
}

struct Keys<A>(A);

impl<'de, A: MapAccess<'de>> Keys<A> {
    fn next(&mut self) -> Result<Option<UsageKey>, A::Error> {
        self.0.next_key()
    }

    fn value<T: Take>(&mut self) -> Result<T, A::Error> {
        self.0.next_value_seed(whole())
    }

    fn skip(&mut self) -> Result<(), A::Error> {
        self.value::<Skip>().map(|Skip| ())
    }
}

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

    fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
        T::object(Keys(map))
    }
}

pub(crate) struct SseUsageTracker {
    route: &'static str,
    line_buf: Vec<u8>,
    event_data: Vec<u8>,
    skip_line: bool,
    skip_event: bool,
    /// The previous chunk ended on CR: a leading LF completes that CRLF.
    after_cr: bool,
    frame: Option<Box<FrameScan>>,
    latest: Option<ReportedUsage>,
    multi_sequence: bool,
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
    fn started(&mut self, usage: Option<&UsageCounts>) {
        self.saw_start = true;
        self.apply_usage(usage, true);
    }

    fn delta(&mut self, usage: Option<&UsageCounts>) {
        self.saw_delta = true;
        self.apply_usage(usage, false);
    }

    fn stopped(&mut self) {
        self.saw_stop = true;
    }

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
            multi_sequence: false,
            messages: MessagesStreamState::default(),
        }
    }

    /// Lines end at CR, LF or CRLF; a CRLF split across chunks is one end.
    pub(crate) fn feed(&mut self, chunk: &[u8]) {
        self.scan(chunk, |_, _| {});
    }

    fn scan(&mut self, chunk: &[u8], mut ended: impl FnMut(usize, bool)) {
        let mut rest = chunk;
        if self.after_cr && !rest.is_empty() {
            self.after_cr = false;
            rest = rest.strip_prefix(b"\n").unwrap_or(rest);
        }
        let mut pending: Option<&[u8]> = None;
        while let Some(end) = memchr::memchr2(b'\n', b'\r', rest) {
            let line = &rest[..end];
            let event = if self.skip_line || !self.line_buf.is_empty() {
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

    fn reported(&self) -> Option<ReportedUsage> {
        match self.route {
            MESSAGES_ROUTE => self.messages.finish(),
            CHAT_COMPLETIONS_ROUTE | COMPLETIONS_ROUTE | RESPONSES_ROUTE => self.latest,
            GENERATE_ROUTE => self.latest,
            _ => None,
        }
    }

    /// A trailing line or event without its terminating blank line is discarded, as SSE requires.
    pub(crate) fn finish_clean(self) -> UsageOutcome {
        self.reported()
            .map_or(UsageOutcome::Unreported, UsageOutcome::Reported)
    }

    fn push_line_bytes(&mut self, bytes: &[u8]) {
        if self.skip_line {
            if let Some(frame) = self.frame.as_mut() {
                frame.feed(bytes);
            }
            return;
        }
        if bytes.is_empty() {
            return;
        }
        if self.line_buf.len().saturating_add(bytes.len()) > MAX_SSE_USAGE_EVENT_BYTES {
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

    fn data_payload(line: &[u8]) -> Option<&[u8]> {
        let after_colon = line.strip_prefix(b"data:")?;
        Some(after_colon.strip_prefix(b" ").unwrap_or(after_colon))
    }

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

    fn flush_event(&mut self, lent: Option<&[u8]>) -> bool {
        if self.skip_event {
            self.skip_event = false;
            self.event_data.clear();
            if let Some((placed, prompt, completion, cached)) =
                self.frame.take().and_then(|scan| scan.end())
            {
                Self::sample_ended(
                    &mut self.latest,
                    &mut self.multi_sequence,
                    placed,
                    prompt,
                    completion,
                    cached,
                );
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
            &mut self.multi_sequence,
            &mut self.messages,
            data,
            &mut alone,
        );
        self.event_data.clear();
        alone
    }

    fn process_event(
        route: &'static str,
        latest: &mut Option<ReportedUsage>,
        multi_sequence: &mut bool,
        messages: &mut MessagesStreamState,
        data: &[u8],
        alone: &mut bool,
    ) {
        if data == b"[DONE]" {
            return;
        }
        let has_usage = memchr::memmem::find(data, b"usage").is_some();
        match route {
            CHAT_COMPLETIONS_ROUTE | COMPLETIONS_ROUTE => {
                if !*multi_sequence && !has_usage && has_nonfirst_choice_hint(data) {
                    *multi_sequence |= serde_json::from_slice::<ChoiceCheck>(data)
                        .is_ok_and(|chunk| chunk.choices.is_multi());
                }
                if !has_usage {
                    return;
                }
                let Ok(frame) = serde_json::from_slice::<StreamChunk>(data) else {
                    return;
                };
                *multi_sequence |= frame.choices.is_multi();
                if let Some(Usage(Some(usage))) = frame.usage {
                    if let Some(parsed) = parse_route_usage(CHAT_COMPLETIONS_ROUTE, &usage) {
                        *latest = Some(parsed);
                    }
                    *alone = frame.choices.count == 0;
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
                    response: Option<UsageOnly>,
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
                if let Some(Usage(Some(usage))) = frame.response.and_then(|resp| resp.usage) {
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
                    message: Option<UsageOnly>,
                    usage: Option<Usage>,
                }
                let Ok(frame) = serde_json::from_slice::<MessagesFrame<'_>>(data) else {
                    return;
                };
                match frame.event_type {
                    Some("message_start") => {
                        if let Some(Usage(usage)) = frame.message.and_then(|msg| msg.usage) {
                            messages.started(usage.as_ref());
                        }
                    }
                    Some("message_delta") => {
                        if let Some(Usage(usage)) = frame.usage {
                            messages.delta(usage.as_ref());
                        }
                    }
                    Some("message_stop") => {
                        messages.stopped();
                    }
                    _ => {}
                }
            }
            GENERATE_ROUTE => Self::generate_frame(latest, multi_sequence, data),
            _ => {}
        }
    }

    /// A sample's last frame carries a finish reason and its counts are the sample's; a batch or
    /// multi-sample stream reports the sum of outputs and no prompt, since each sample repeats the
    /// prompt count.
    fn generate_frame(latest: &mut Option<ReportedUsage>, multi_sequence: &mut bool, data: &[u8]) {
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
            cached_tokens: Option<u64>,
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
        let (prompt, completion, cached) = (
            meta_info.prompt_tokens,
            meta_info.completion_tokens,
            meta_info.cached_tokens,
        );
        Self::sample_ended(
            latest,
            multi_sequence,
            index.is_some(),
            prompt,
            completion,
            cached,
        );
    }

    fn sample_ended(
        latest: &mut Option<ReportedUsage>,
        multi_sequence: &mut bool,
        placed: bool,
        prompt: u64,
        completion: u64,
        cached: Option<u64>,
    ) {
        let alone = !placed && latest.is_none();
        *multi_sequence |= !alone;
        let outputs = latest.map_or(0, |ended| ended.output_tokens);
        *latest = Some(ReportedUsage {
            input_tokens: if alone { prompt } else { 0 },
            output_tokens: outputs.saturating_add(completion),
            cached_tokens: if alone {
                cached.map(|cached| cached.min(prompt))
            } else {
                None
            },
            cache_write_tokens: None,
        });
    }
}

fn has_nonfirst_choice_hint(mut data: &[u8]) -> bool {
    while let Some(pos) = memchr::memmem::find(data, b"\"index\"") {
        data = &data[pos + b"\"index\"".len()..];
        let mut rest = data.iter().copied().skip_while(u8::is_ascii_whitespace);
        if rest.next() != Some(b':') {
            continue;
        }
        let mut rest = rest.skip_while(u8::is_ascii_whitespace);
        match (rest.next(), rest.next()) {
            (Some(b'0'), next) if !next.is_some_and(|b| b.is_ascii_digit()) => continue,
            (Some(_), _) => return true,
            (None, _) => return false,
        }
    }
    false
}

const INDEX: u8 = 1;
const META_INFO: u8 = 1 << 1;
const FINISH_REASON: u8 = 1 << 2;
const PROMPT_TOKENS: u8 = 1 << 3;
const COMPLETION_TOKENS: u8 = 1 << 4;
const CACHED_TOKENS: u8 = 1 << 5;

/// The scan checks no JSON grammar, so a malformed frame may state counts where the parse states
/// none.
#[derive(Default)]
struct FrameScan {
    depth: u32,
    meta: bool,
    in_string: bool,
    escaped: bool,
    key_string: bool,
    /// `head_len` is `usize::MAX` where the string is longer than the room or holds an escape.
    head: [u8; 17],
    head_len: usize,
    expect_key: bool,
    colon: bool,
    key: u8,
    count: Option<u64>,
    seen: u8,
    placed: bool,
    finished: bool,
    prompt: Option<u64>,
    completion: Option<u64>,
    cached: Option<u64>,
    /// A frame holding `"finish_reason":null` is a running one.
    tail: usize,
    broken: bool,
    closed: bool,
}

impl FrameScan {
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
            (2, b"cached_tokens") => CACHED_TOKENS,
            _ => 0,
        };
        self.broken |= (self.seen & self.key) != 0;
        self.seen |= self.key;
    }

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
            match self.key {
                PROMPT_TOKENS => self.prompt = Some(count),
                COMPLETION_TOKENS => self.completion = Some(count),
                CACHED_TOKENS => self.cached = Some(count),
                _ => {}
            }
            self.key = 0;
            self.broken |= matches!(byte, b'.' | b'e' | b'E');
        }
        if matches!(byte, b' ' | b'\t' | b'\n' | b'\r') {
            return;
        }
        if self.depth == 0 {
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

    fn begin(&mut self, byte: u8) {
        match self.key {
            INDEX => self.placed = byte != b'n',
            FINISH_REASON => self.finished = byte != b'n',
            META_INFO => {
                self.meta = byte == b'{';
                self.broken |= !self.meta;
            }
            CACHED_TOKENS if byte == b'n' => {}
            PROMPT_TOKENS | COMPLETION_TOKENS | CACHED_TOKENS => {
                self.count = byte.is_ascii_digit().then(|| u64::from(byte - b'0'));
                self.broken |= self.count.is_none();
                return;
            }
            _ => {}
        }
        self.key = 0;
    }

    fn end(&self) -> Option<(bool, u64, u64, Option<u64>)> {
        if self.broken || !self.closed || !self.finished {
            return None;
        }
        Some((self.placed, self.prompt?, self.completion?, self.cached))
    }
}

pub(crate) struct StreamUsageObserver {
    target: Option<TenantUsageTarget>,
    tracker: SseUsageTracker,
    states: Option<CachedPart>,
    limits_tokens: bool,
    /// `Some` where the gateway asked the worker for its usage frame, which is kept
    /// from the client ([`Self::read`]): the open event's bytes, which wait for its end.
    held: Option<Vec<u8>>,
}

impl StreamUsageObserver {
    pub(crate) fn new(target: TenantUsageTarget) -> Self {
        let tracker = SseUsageTracker::new(target.route());
        Self {
            target: Some(target),
            tracker,
            states: None,
            limits_tokens: false,
            held: None,
        }
    }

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
        Some(Self::reading(
            target,
            route,
            states,
            callers.limits_tokens(),
        ))
    }

    #[inline(never)]
    fn reading(
        target: Option<TenantUsageTarget>,
        route: &'static str,
        states: Option<CachedPart>,
        limits_tokens: bool,
    ) -> Self {
        match target {
            Some(target) => Self {
                states,
                limits_tokens,
                ..Self::new(target)
            },
            None => Self {
                target: None,
                tracker: SseUsageTracker::new(route),
                states,
                limits_tokens,
                held: None,
            },
        }
    }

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
        let mut observer = Self::reading(target, route, states, callers.limits_tokens());
        observer.held = Some(Vec::new());
        Some(observer)
    }

    pub(crate) fn with_samples(mut self, samples: Option<u32>) -> Self {
        self.tracker.multi_sequence |= samples.is_some_and(|n| n > 1);
        self
    }

    pub(crate) fn feed(&mut self, chunk: &[u8]) {
        self.tracker.feed(chunk);
    }

    /// `None` where the client reads none of the chunk yet, which only a stream whose usage frame
    /// the gateway asked for answers.
    #[inline]
    pub(crate) fn read(&mut self, chunk: Bytes) -> Option<Bytes> {
        if self.held.is_none() {
            self.feed(&chunk);
            return Some(chunk);
        }
        Some(self.keep(chunk)).filter(|read| !read.is_empty())
    }

    /// An event goes on at its blank line; a line feed that a chunk end parts from its carriage
    /// return goes on with the next event, behind a kept frame too.
    #[inline(never)]
    fn keep(&mut self, mut chunk: Bytes) -> Bytes {
        let (tracker, Some(held)) = (&mut self.tracker, self.held.as_mut()) else {
            return chunk;
        };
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

    pub(crate) fn behind(&mut self, tail: Bytes) -> Bytes {
        let Some(held) = self.held.as_mut().filter(|held| !held.is_empty()) else {
            return tail;
        };
        let mut owed = tail.to_vec();
        owed.append(held);
        owed.into()
    }

    /// Nothing is stated for a stream that reported no usage: zero stays the word for a count
    /// nobody stated.
    pub(crate) fn state(&self, end: &RequestEnd) {
        let Some(cached) = self
            .states
            .filter(|_| !self.tracker.multi_sequence || self.limits_tokens)
        else {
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
