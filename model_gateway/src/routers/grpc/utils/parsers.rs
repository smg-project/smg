use std::sync::Arc;

use llm_tokenizer::{
    chat_template::{ThinkingKeyName, ThinkingToggle},
    traits::Tokenizer,
};
pub use openai_protocol::worker::TagVocabulary;
use openai_protocol::{
    chat::{thinking_from_reasoning_effort, ChatCompletionRequest, ChatMessage, MessageContent},
    model_card::ModelCard,
    profile::ProviderProfile,
    worker::{ConstrainedDecoding, GrammarStart},
};
use serde_json::Value;
use smg_worker::identity::basic::{Worker, WorkerType};

use crate::routers::{
    common::snapshot::WorkerRegistry,
    grpc::{context::WorkerSelection, regular::symphony::ByAlias},
};

/// Resolves the parser names for a model from its workers' cards, the configured names and aliases.
#[derive(Clone)]
pub struct ParserResolver {
    /// `None` disables card lookups (parser-free endpoints, tests).
    worker_registry: Option<Arc<WorkerRegistry>>,
    flags: Names,
    by_alias: Arc<[ByAlias]>,
}

impl ParserResolver {
    pub fn new(
        worker_registry: Arc<WorkerRegistry>,
        configured_tool_parser: Option<String>,
        configured_reasoning_parser: Option<String>,
    ) -> Self {
        Self {
            worker_registry: Some(worker_registry),
            flags: Names {
                table: None,
                tool: configured_tool_parser,
                reasoning: configured_reasoning_parser,
            },
            by_alias: Arc::new([]),
        }
    }

    #[must_use]
    pub(crate) fn reading_by_alias(mut self, by_alias: Arc<[ByAlias]>) -> Self {
        self.by_alias = by_alias;
        self
    }

    /// `None` where no alias reads any served model, so the request writes no shared count for it.
    pub(crate) fn by_alias(&self) -> Option<Arc<[ByAlias]>> {
        (!self.by_alias.is_empty()).then(|| Arc::clone(&self.by_alias))
    }

    #[cfg(test)]
    pub(crate) fn with_flags(
        worker_registry: Arc<WorkerRegistry>,
        tool: Option<String>,
        reasoning: Option<String>,
    ) -> Self {
        Self::new(worker_registry, tool, reasoning)
    }

    #[cfg(test)]
    pub(crate) fn disabled() -> Self {
        Self {
            worker_registry: None,
            flags: Names::default(),
            by_alias: Arc::new([]),
        }
    }

    #[cfg(test)]
    pub(crate) fn names(&self, model: &str) -> ModelNames<'_> {
        ModelNames {
            labels: self.card_names(model),
            flags: &self.flags,
            by_alias: &self.by_alias,
        }
    }

    pub(crate) fn names_of(&self, cards: Names) -> ModelNames<'_> {
        ModelNames {
            labels: if self.worker_registry.is_some() {
                cards
            } else {
                Names::default()
            },
            flags: &self.flags,
            by_alias: &self.by_alias,
        }
    }

    pub(crate) fn names_for(&self, resolved: Option<&Names>, model: &str) -> ModelNames<'_> {
        ModelNames {
            labels: resolved.map_or_else(|| self.card_names(model), Names::clone),
            flags: &self.flags,
            by_alias: &self.by_alias,
        }
    }

    fn card_names(&self, model: &str) -> Names {
        self.worker_registry
            .as_ref()
            .map_or_else(Names::default, |registry| {
                Self::card_names_among(&registry.get_by_model(model), model)
            })
    }

    /// Where cards conflict (e.g. mid rolling-upgrade) each kind takes the lexicographically
    /// smallest name, so the choice does not depend on the registry's iteration order.
    pub(crate) fn card_names_among(workers: &[Arc<dyn Worker>], model: &str) -> Names {
        let mut tool = CardPick::default();
        let mut reasoning = CardPick::default();
        // Two workers cannot mark two tables; the first found in the walk's order stands.
        let mut table = None;
        for worker in workers {
            let Some(card) = worker.metadata().spec.models.find(model) else {
                table = table.or_else(|| {
                    symphony::formats::table_for_card::<&str>(&[], None, worker.model_id())
                });
                continue;
            };
            table = table.or_else(|| {
                symphony::formats::table_for_card(
                    &card.architectures,
                    card.hf_model_type.as_deref(),
                    &card.id,
                )
            });
            tool.offer(ParserKind::Tool.of(card));
            reasoning.offer(ParserKind::Reasoning.of(card));
        }
        Names {
            table,
            tool: tool.chosen(model, ParserKind::Tool.label()),
            reasoning: reasoning.chosen(model, ParserKind::Reasoning.label()),
        }
    }
}

#[derive(Clone, Copy)]
enum ParserKind {
    Tool,
    Reasoning,
}

impl ParserKind {
    fn of(self, card: &ModelCard) -> Option<&String> {
        match self {
            Self::Tool => card.tool_parser.as_ref(),
            Self::Reasoning => card.reasoning_parser.as_ref(),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Tool => "tool",
            Self::Reasoning => "reasoning",
        }
    }
}

#[derive(Default)]
struct CardPick<'a> {
    chosen: Option<&'a String>,
    conflict: bool,
}

impl<'a> CardPick<'a> {
    fn offer(&mut self, name: Option<&'a String>) {
        let Some(name) = name else {
            return;
        };
        match self.chosen {
            None => self.chosen = Some(name),
            Some(existing) if existing != name => {
                self.conflict = true;
                if name < existing {
                    self.chosen = Some(name);
                }
            }
            Some(_) => {}
        }
    }

    fn chosen(self, model: &str, kind: &'static str) -> Option<String> {
        if self.conflict {
            tracing::debug!(
                model,
                kind,
                chosen = self.chosen.map(String::as_str),
                "Workers for this model declare conflicting parser overrides; \
                 using the lexicographically smallest"
            );
        }
        self.chosen.cloned()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Names {
    pub tool: Option<String>,
    pub reasoning: Option<String>,
    /// `None` in the flags, and where no card marks one.
    pub table: Option<symphony::formats::Table>,
}

static NO_NAMES: Names = Names {
    table: None,
    tool: None,
    reasoning: None,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ModelNames<'a> {
    pub labels: Names,
    pub flags: &'a Names,
    pub by_alias: &'a [ByAlias],
}

impl Default for ModelNames<'_> {
    fn default() -> Self {
        Self {
            labels: Names::default(),
            flags: &NO_NAMES,
            by_alias: &[],
        }
    }
}

#[cfg(test)]
impl ModelNames<'_> {
    pub(crate) fn labeled(labels: Names) -> ModelNames<'static> {
        ModelNames {
            labels,
            flags: &NO_NAMES,
            by_alias: &[],
        }
    }

    pub(crate) fn flagged(flags: &Names) -> ModelNames<'_> {
        ModelNames {
            labels: Names::default(),
            flags,
            by_alias: &[],
        }
    }
}

/// A template without a switch cannot turn thinking off: when its generation prompt opens the think
/// block (GLM-5.3), the parser must start there too.
pub fn should_mark_reasoning_started(
    user_thinking: Option<bool>,
    tokenizer: &dyn Tokenizer,
) -> bool {
    match tokenizer.thinking_toggle() {
        ThinkingToggle::None => tokenizer.prefill_opens_think_block(),
        ThinkingToggle::DefaultOn => user_thinking != Some(false),
        ThinkingToggle::DefaultOff => user_thinking == Some(true),
    }
}

pub(crate) fn extract_thinking_from_kwargs(
    kwargs: Option<&std::collections::HashMap<String, Value>>,
    reasoning_effort: Option<&str>,
    tokenizer: &dyn Tokenizer,
) -> Option<bool> {
    let key = tokenizer.thinking_key_name();
    if matches!(
        key,
        Some(ThinkingKeyName::Thinking | ThinkingKeyName::EnableThinking)
    ) && tokenizer.renderer_capabilities().thinking_mode_words
    {
        match kwargs
            .and_then(|kwargs| kwargs.get("thinking_mode"))
            .and_then(Value::as_str)
        {
            Some("thinking") => return Some(true),
            Some("chat") => return Some(false),
            _ => {}
        }
    }
    match key {
        Some(ThinkingKeyName::EnableThinking) => {
            kwargs?.get("enable_thinking").and_then(Value::as_bool)
        }
        // `thinking` wins over vLLM's `enable_thinking` alias when both are present, the order the
        // DeepSeek shims render in.
        Some(ThinkingKeyName::Thinking) => {
            let kwargs = kwargs?;
            kwargs.get("thinking").and_then(Value::as_bool).or_else(|| {
                tokenizer
                    .renderer_capabilities()
                    .enable_thinking_alias
                    .then(|| kwargs.get("enable_thinking").and_then(Value::as_bool))
                    .flatten()
            })
        }
        Some(ThinkingKeyName::ReasoningEffort) => {
            let effort = reasoning_effort_as_rendered(kwargs, reasoning_effort)?;
            native_effort_thinking(effort, tokenizer)
        }
        // Tri-state string toggle: adaptive adds no reasoning prefix.
        Some(ThinkingKeyName::ThinkingMode) => {
            match kwargs?.get("thinking_mode").and_then(Value::as_str) {
                Some("enabled") => Some(true),
                Some("disabled") => Some(false),
                _ => None,
            }
        }
        None => None,
    }
}

fn extract_template_effort_thinking(
    kwargs: Option<&std::collections::HashMap<String, Value>>,
    reasoning_effort: Option<&str>,
    tokenizer: &dyn Tokenizer,
) -> Option<bool> {
    if tokenizer.native_reasoning_effort_values().is_empty()
        && tokenizer.native_reasoning_effort_off_values().is_empty()
    {
        return None;
    }
    let effort = reasoning_effort_as_rendered(kwargs, reasoning_effort)?;
    native_effort_thinking(effort, tokenizer)
}

/// The request-level field is written over a `chat_template_kwargs` entry, as the engine's own
/// server renders it.
fn reasoning_effort_as_rendered<'a>(
    kwargs: Option<&'a std::collections::HashMap<String, Value>>,
    reasoning_effort: Option<&'a str>,
) -> Option<&'a str> {
    reasoning_effort.or_else(|| {
        kwargs
            .and_then(|k| k.get("reasoning_effort"))
            .and_then(Value::as_str)
    })
}

/// A renderer that declares its own off words is read by those alone; the protocol's
/// `"none"`/`"minimal"` switch must not apply.
fn native_effort_thinking(effort: &str, tokenizer: &dyn Tokenizer) -> Option<bool> {
    let off_values = tokenizer.native_reasoning_effort_off_values();
    let on_values = tokenizer.native_reasoning_effort_values();
    if off_values.is_empty() {
        if thinking_from_reasoning_effort(Some(effort)) == Some(false) {
            return Some(false);
        }
        return on_values.contains(&effort).then_some(true);
    }
    if off_values.contains(&effort) {
        return Some(false);
    }
    Some(
        on_values.contains(&effort)
            || matches!(tokenizer.thinking_toggle(), ThinkingToggle::DefaultOn),
    )
}

fn resolve_thinking_pref(
    explicit: Option<bool>,
    template_effort: Option<bool>,
    typed: Option<bool>,
    effort_thinking: Option<bool>,
) -> Option<bool> {
    explicit.or(template_effort).or(typed).or(effort_thinking)
}

/// A renderer that natively continues a trailing assistant message renders it past its `</think>`,
/// so the parser must not be armed.
pub fn reasoning_starts_in_prefill(
    kwargs: Option<&std::collections::HashMap<String, Value>>,
    reasoning_effort: Option<&str>,
    thinking: Option<bool>,
    continues_final_assistant: bool,
    tokenizer: &dyn Tokenizer,
    provider: ProviderProfile,
) -> bool {
    if continues_final_assistant
        && tokenizer
            .renderer_capabilities()
            .native_assistant_continuation
    {
        return false;
    }
    should_mark_reasoning_started(
        resolve_user_thinking(kwargs, reasoning_effort, thinking, tokenizer, provider),
        tokenizer,
    )
}

/// [`chat_reasoning_starts_in_rendered_prefill_for`] with the model's provider
/// profile derived here, as the tests ask it.
#[cfg(test)]
pub fn chat_reasoning_starts_in_rendered_prefill(
    request: &ChatCompletionRequest,
    generation_prompt: bool,
    continued_final_message: bool,
    tokenizer: &dyn Tokenizer,
) -> bool {
    chat_reasoning_starts_in_rendered_prefill_for(
        request,
        ProviderProfile::for_model(&request.model),
        generation_prompt,
        continued_final_message,
        tokenizer,
    )
}

/// `reasoning_starts_in_prefill` for a chat request whose prompt is
/// rendered, with the model's provider profile already derived (the
/// preparation stage derives it once per request and the later reads take
/// that copy): `generation_prompt` and `continued_final_message` are the
/// rendered prompt's (`ProcessedMessages`), not the request's. A renderer
/// with an encoder of its own writes the generation header whatever the
/// request asked, as the engines' own encoders do, and its prompt arms as
/// before; a prompt rendered without the header (`add_generation_prompt:
/// false`, honoured by the renderer, and no continued message) opens no
/// `<think>`: the completion starts in content mode after the closed last
/// message.
pub fn chat_reasoning_starts_in_rendered_prefill_for(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
    generation_prompt: bool,
    continued_final_message: bool,
    tokenizer: &dyn Tokenizer,
) -> bool {
    if !generation_prompt && !continued_final_message {
        return false;
    }
    reasoning_starts_in_prefill(
        request.chat_template_kwargs.as_ref(),
        request.effective_reasoning_effort(),
        request.thinking_toggle(),
        continued_final_message,
        tokenizer,
        provider,
    )
}

#[cfg(test)]
pub fn messages_reasoning_starts_in_prefill(
    request: &openai_protocol::messages::CreateMessageRequest,
    generation_prompt: bool,
    continued_final_message: bool,
    tokenizer: &dyn Tokenizer,
) -> bool {
    messages_reasoning_starts_in_prefill_for(
        request,
        ProviderProfile::for_model(&request.model),
        generation_prompt,
        continued_final_message,
        tokenizer,
    )
}

/// [`reasoning_starts_in_prefill`] for a Messages API request, with the
/// model's provider profile already derived (the preparation stage derives it
/// once per request): the `thinking` block is the user's preference
/// (`enabled`/`adaptive` on, `disabled` off, absent → the template's default),
/// and `generation_prompt` and `continued_final_message` are the rendered
/// prompt's (a trailing assistant message with text and no tool call is
/// continued where the template can; one left closed gets no generation
/// header and opens no `<think>`). `output_config.effort` is the
/// `reasoning_effort` the template renders, as a Chat request's effective
/// effort is. The tests ask through `messages_reasoning_starts_in_prefill`,
/// which derives the profile first.
pub fn messages_reasoning_starts_in_prefill_for(
    request: &openai_protocol::messages::CreateMessageRequest,
    provider: ProviderProfile,
    generation_prompt: bool,
    continued_final_message: bool,
    tokenizer: &dyn Tokenizer,
) -> bool {
    if !generation_prompt && !continued_final_message {
        return false;
    }
    let kwargs =
        super::message_utils::messages_thinking_kwargs(request.thinking_toggle(), tokenizer);
    reasoning_starts_in_prefill(
        kwargs.as_ref(),
        request.reasoning_effort(),
        request.thinking_toggle(),
        continued_final_message,
        tokenizer,
        provider,
    )
}

/// [`resolve_user_thinking`] for a Messages API request, its `thinking` block handed to the
/// renderer as the prompt is rendered with it.
pub fn messages_user_thinking_for(
    request: &openai_protocol::messages::CreateMessageRequest,
    provider: ProviderProfile,
    tokenizer: &dyn Tokenizer,
) -> Option<bool> {
    let kwargs =
        super::message_utils::messages_thinking_kwargs(request.thinking_toggle(), tokenizer);
    resolve_user_thinking(
        kwargs.as_ref(),
        request.reasoning_effort(),
        request.thinking_toggle(),
        tokenizer,
        provider,
    )
}

/// The selected worker's constrained decoding; under PD the decode worker's, whose engine generates
/// the tokens the grammar constrains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerDecoding {
    pub policy: ConstrainedDecoding,
    pub start: GrammarStart,
    pub vocabulary: TagVocabulary,
    /// The engine says it compiles the grammar a strict tool's calls take under `auto`; under PD
    /// the prefill engine, which is sent it too, as well.
    pub strict_tools: bool,
}

impl WorkerDecoding {
    pub fn of(workers: Option<&WorkerSelection>) -> Self {
        match workers {
            Some(WorkerSelection::Single { worker }) => Self::of_worker(&**worker),
            Some(WorkerSelection::Disaggregated {
                prefill, decode, ..
            }) => {
                let decode = Self::of_worker(&**decode);
                Self {
                    strict_tools: decode.strict_tools && prefill.metadata().decoding.compiles_tags,
                    ..decode
                }
            }
            None => Self {
                policy: ConstrainedDecoding::Requested,
                start: GrammarStart::Unknown,
                vocabulary: TagVocabulary::Current,
                strict_tools: false,
            },
        }
    }

    fn of_worker(worker: &dyn Worker) -> Self {
        let labels = worker.metadata().decoding;
        Self {
            policy: labels.policy,
            start: labels.start,
            vocabulary: labels.vocabulary,
            strict_tools: labels.compiles_tags,
        }
    }

    /// Whether the engine constrains every turn with a grammar that starts at the first token.
    pub fn takes_the_whole_turn(self) -> bool {
        self.policy == ConstrainedDecoding::Always && self.start == GrammarStart::FirstToken
    }

    /// A prefill worker generates no token a grammar constrains.
    pub fn decides_alike(self, worker: &dyn Worker) -> bool {
        if *worker.worker_type() == WorkerType::Prefill {
            return true;
        }
        let other = Self::of_worker(worker);
        other.policy == self.policy
            && other.takes_the_whole_turn() == self.takes_the_whole_turn()
            && (!self.takes_the_whole_turn() || other.vocabulary == self.vocabulary)
    }
}

/// Resolve the user's effective thinking preference: the answer of a renderer that resolves the
/// mode by its own rule, else the generic precedence of [`resolve_thinking_pref`].
pub fn resolve_user_thinking(
    kwargs: Option<&std::collections::HashMap<String, Value>>,
    reasoning_effort: Option<&str>,
    thinking: Option<bool>,
    tokenizer: &dyn Tokenizer,
    provider: ProviderProfile,
) -> Option<bool> {
    let effort_thinking = provider.thinking_from_reasoning_effort(reasoning_effort);
    if let Some(mode) = rendered_thinking_mode(
        kwargs,
        reasoning_effort,
        thinking.or(effort_thinking),
        tokenizer,
        provider,
    ) {
        return Some(mode);
    }
    resolve_thinking_pref(
        extract_thinking_from_kwargs(kwargs, reasoning_effort, tokenizer),
        extract_template_effort_thinking(kwargs, reasoning_effort, tokenizer),
        thinking,
        effort_thinking,
    )
}

/// Whether the selected chat renderer switched thinking off for this budget.
pub fn chat_budget_has_disabled_thinking(
    request: &ChatCompletionRequest,
    provider: ProviderProfile,
    tokenizer: &dyn Tokenizer,
    prompt: &str,
    format: impl FnOnce() -> Option<Arc<::symphony::Format>>,
    render_history: impl FnOnce(&ChatCompletionRequest) -> Option<super::super::ProcessedMessages>,
) -> bool {
    if !request
        .resolved_thinking_token_budget()
        .is_ok_and(|budget| budget.is_some())
    {
        return false;
    }
    if let Some(enabled) = rendered_thinking_mode(
        request.chat_template_kwargs.as_ref(),
        request.effective_reasoning_effort(),
        request.template_thinking_for(provider),
        tokenizer,
        provider,
    ) {
        return !enabled;
    }
    let Some(format) = format() else {
        return false;
    };
    let Some(thought) = format.layout().and_then(|layout| layout.thought.as_ref()) else {
        return false;
    };
    let (Some(opener), Some(close)) = (format.turn_opener(), thought.close.as_deref()) else {
        return false;
    };
    let Some(before_close) = prompt
        .strip_suffix(&*thought.after)
        .and_then(|tail| tail.strip_suffix(close))
    else {
        return false;
    };

    // Render without the generation header. History, the selected tool template
    // and its kwargs stay the same; a closing marker in history is no proof.
    let mut without_header = request.clone();
    without_header.add_generation_prompt = Some(false);
    let Some(history) = render_history(&without_header) else {
        return false;
    };
    if history.generation_prompt || history.text.is_empty() {
        return false;
    }
    let Some(header) = before_close.strip_prefix(&history.text) else {
        return false;
    };
    let Some(before) = header.strip_prefix(opener).map(str::trim) else {
        return false;
    };
    // The added header can contain only the assistant role and the optional
    // thought opener. A template may even echo the last turn inside its header.
    if !before.is_empty()
        && !(format.terminal_texts().any(|marker| marker == before)
            && format.reasoning_open(header))
    {
        return false;
    }
    let generation_thought = prompt[history.text.len() + opener.len()..].trim();
    let echoed = |text: &str| text.trim() == generation_thought || text.trim() == close;
    !matches!(request.messages.last(), Some(ChatMessage::User { content, .. }) if match content {
        MessageContent::Text(text) => echoed(text),
        MessageContent::Parts(parts) => parts.iter().filter_map(|part| part.text()).any(echoed),
    })
}

/// The mode a renderer with its own thinking rule renders for the request,
/// asked with the inputs the render receives (`build_chat_template_kwargs`
/// and `resolve_template_thinking` in `chat_utils` build the same for the
/// render): the request's template kwargs with the `reasoning_effort` entry
/// as the request's provider profile hands it to the template
/// (`ProviderProfile::template_reasoning_effort`, written over any entry
/// under that key whatever its type, the entry removed when the profile hands
/// none, given the thinking preference the render resolves: the template's
/// own switch among the kwargs where the template reads that key, else
/// `template_thinking`), the kwargs as they
/// are when the request carries no field, and `template_thinking`: the typed
/// toggle or the profile's reading of the effort. `None` for every other
/// renderer.
fn rendered_thinking_mode(
    kwargs: Option<&std::collections::HashMap<String, Value>>,
    reasoning_effort: Option<&str>,
    template_thinking: Option<bool>,
    tokenizer: &dyn Tokenizer,
    provider: ProviderProfile,
) -> Option<bool> {
    if reasoning_effort.is_none() {
        return tokenizer.native_thinking_mode(kwargs, template_thinking);
    }
    let mut as_rendered = kwargs.cloned().unwrap_or_default();
    let explicit = matches!(
        tokenizer.thinking_key_name(),
        Some(ThinkingKeyName::ThinkingMode)
    )
    .then(|| provider.thinking_from_template_kwargs(kwargs))
    .flatten();
    let thinking = explicit.or(template_thinking);
    match provider.template_reasoning_effort(reasoning_effort, thinking) {
        Some(effort) => {
            as_rendered.insert(
                "reasoning_effort".to_string(),
                Value::String(effort.to_string()),
            );
        }
        None => {
            as_rendered.remove("reasoning_effort");
        }
    }
    tokenizer.native_thinking_mode(Some(&as_rendered), template_thinking)
}

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/parsers/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/parsers/parser_resolver_tests.rs"]
mod parser_resolver_tests;

#[cfg(test)]
#[path = "../../../../tests/unit/routers/grpc/utils/parsers/hy_v4_tests.rs"]
mod hy_v4_tests;
