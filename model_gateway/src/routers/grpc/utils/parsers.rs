//! Reasoning and tool parser helpers.

use std::sync::Arc;

use llm_tokenizer::{
    chat_template::{ThinkingKeyName, ThinkingToggle},
    traits::Tokenizer,
};
/// The structural-tag vocabulary label lives beside `ConstrainedDecoding` in the
/// protocol crate; it is re-exported here, where the routers read it.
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

/// Per-request parser-name resolution.
///
/// Lookups borrow straight from worker metadata (no card clones); only the
/// resolved name is cloned.
#[derive(Clone)]
pub struct ParserResolver {
    /// `None` disables card lookups (parser-free endpoints, tests).
    worker_registry: Option<Arc<WorkerRegistry>>,
    /// The gateway's `--tool-call-parser` and `--reasoning-parser`.
    flags: Names,
    /// The served models a `--model-alias` reads under Symphony, as the context of this
    /// resolver read them at its start ([`Self::reading_by_alias`]); none until then.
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

    /// This resolver with the record of the served models an alias reads, as its context read
    /// them at the start (`regular::symphony::read_by_alias`): the names it hands Symphony
    /// ([`Self::names_of`], [`Self::names_for`]) carry that record, and no other context's.
    #[must_use]
    pub(crate) fn reading_by_alias(mut self, by_alias: Arc<[ByAlias]>) -> Self {
        self.by_alias = by_alias;
        self
    }

    /// The record [`Self::reading_by_alias`] gave, for what owns the names of a model past this
    /// resolver's borrow (`regular::symphony::AutoTag`); `None` where no alias reads any served
    /// model, so a request of such a gateway writes no shared count for it.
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

    /// Resolver that never consults model cards and carries no configured
    /// names — preserves the parser-free endpoints' behavior.
    #[cfg(test)]
    pub(crate) fn disabled() -> Self {
        Self {
            worker_registry: None,
            flags: Names::default(),
            by_alias: Arc::new([]),
        }
    }

    /// [`Self::names_of`] over this resolver's own registry walk, for the
    /// tests: a request's readers take the names its preparation resolved
    /// ([`Self::names_for`]).
    #[cfg(test)]
    pub(crate) fn names(&self, model: &str) -> ModelNames<'_> {
        ModelNames {
            labels: self.card_names(model),
            flags: &self.flags,
            by_alias: &self.by_alias,
        }
    }

    /// The parser names set for a model, apart by who set them: its cards'
    /// (its workers' labels), `cards` as [`Self::card_names_among`] read them
    /// among the model's workers, which a resolver without a registry does
    /// not read; and the gateway's flags as set. A request's preparation
    /// hands in the card names the registry's membership snapshot keeps of
    /// that walk, so no request walks the workers for them. Symphony reads
    /// the table the cards' facts mark first, where they mark one, then the
    /// two in that order with its registry between
    /// (`regular::symphony::names::reads`).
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

    /// [`Self::names_of`] for a request whose preparation resolved the card names once
    /// (`ProcessingState::parser_names`): `resolved` as they were then, with the flags, and no
    /// second walk over the model's workers; `None` resolves them now, over the registry's walk.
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

    /// Both names `model`'s cards set among `workers`, in one walk. Cards
    /// built by the label pipeline agree across the workers of one model; where
    /// they do not (mixed labels, e.g. mid rolling-upgrade) each kind takes
    /// the lexicographically smallest name, so the choice does not depend on
    /// the registry's iteration order. Registration logs the conflict as a
    /// warning; here it is debug.
    pub(crate) fn card_names_among(workers: &[Arc<dyn Worker>], model: &str) -> Names {
        let mut tool = CardPick::default();
        let mut reasoning = CardPick::default();
        // The table the cards' facts mark: the card of the model where a worker holds one, the
        // worker's own id where it holds none. One row of the registry says marks, so two
        // workers cannot mark two tables; the first found in the walk's order stands.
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

/// Which of a card's two parser names a reader asks for.
#[derive(Clone, Copy)]
enum ParserKind {
    Tool,
    Reasoning,
}

impl ParserKind {
    /// The card's name of this kind, borrowed.
    fn of(self, card: &ModelCard) -> Option<&String> {
        match self {
            Self::Tool => card.tool_parser.as_ref(),
            Self::Reasoning => card.reasoning_parser.as_ref(),
        }
    }

    /// The kind's word in the conflict log.
    fn label(self) -> &'static str {
        match self {
            Self::Tool => "tool",
            Self::Reasoning => "reasoning",
        }
    }
}

/// One parser kind's choice over a model's cards: the name the cards agree
/// on, or the lexicographically smallest where they conflict.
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

/// The parser names one source sets for a model: the tool-call parser's and the reasoning
/// parser's, each `None` when nothing names one. A source is a model's card (its workers' labels,
/// or the operator's card for it) or the gateway's `--tool-call-parser` and `--reasoning-parser`
/// flags, which every model shares; [`ModelNames`] holds a model's two. A card's source also holds
/// the table the card's facts mark, when they mark one (`table`): it reads the model ahead of both
/// names.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Names {
    pub tool: Option<String>,
    pub reasoning: Option<String>,
    /// The table the facts of the model's cards mark (`symphony::formats::table_for_card`): it
    /// reads the model ahead of every name. `None` in the flags, and where no card marks one.
    pub table: Option<symphony::formats::Table>,
}

/// No names at all.
static NO_NAMES: Names = Names {
    table: None,
    tool: None,
    reasoning: None,
};

/// The parser names set for one model, apart by who set them ([`ParserResolver::names_of`]): the
/// names of its card, which its workers' labels (or the operator's card) set for the one model,
/// and the gateway's flags, which every model shares. Symphony reads the two in that order ahead
/// of its registry (`regular::symphony::names::reads`): the table the card's facts mark, when
/// they mark one (`Names::table`), else the card's names when they select
/// anything, else the flags when they select anything (a reasoning name alone that selects a table
/// excepted, `regular::symphony::names::flags_read_first`), else the registry's table for a model it
/// knows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ModelNames<'a> {
    pub labels: Names,
    pub flags: &'a Names,
    /// The served models a `--model-alias` reads, as the context of these names read them at
    /// its start (`regular::symphony::read_by_alias`): Symphony reads a model by them where no
    /// name is set for it. Empty where the context read none.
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
    /// The names a model's workers label it with, and no flags.
    pub(crate) fn labeled(labels: Names) -> ModelNames<'static> {
        ModelNames {
            labels,
            flags: &NO_NAMES,
            by_alias: &[],
        }
    }

    /// The gateway's flags, for a model whose workers label nothing.
    pub(crate) fn flagged(flags: &Names) -> ModelNames<'_> {
        ModelNames {
            labels: Names::default(),
            flags,
            by_alias: &[],
        }
    }
}

/// Determine if thinking is effectively ON based on the template's thinking
/// toggle and the user's request.
///
/// `user_thinking`: `Some(true)` = user enabled thinking, `Some(false)` = user
/// disabled it, `None` = not specified (use template default).
///
/// A template without a switch cannot turn thinking off, whatever the request
/// asks: when its generation prompt opens the think block (GLM-5.3), the
/// completion starts inside it and the parser must start there too, or the
/// reasoning streams as content.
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

/// Extract the user's thinking preference from chat_template_kwargs.
///
/// Only checks the key that the template actually uses (e.g. `enable_thinking`
/// for Qwen3, `thinking` for Kimi-K2.5), plus vLLM's `enable_thinking` alias
/// for renderers that declare it (`RendererCapabilities::enable_thinking_alias`).
/// This prevents mismatches where the user passes a key name the template
/// ignores. A template keyed on `reasoning_effort` is read from the value it
/// sees: the request-level field written over a kwargs entry, as the render's
/// merge does.
pub(crate) fn extract_thinking_from_kwargs(
    kwargs: Option<&std::collections::HashMap<String, Value>>,
    reasoning_effort: Option<&str>,
    tokenizer: &dyn Tokenizer,
) -> Option<bool> {
    match tokenizer.thinking_key_name() {
        Some(ThinkingKeyName::EnableThinking) => {
            kwargs?.get("enable_thinking").and_then(Value::as_bool)
        }
        // Renderers that honour vLLM's `enable_thinking` alias (DeepSeek-V3.2,
        // V4 and V4.1) read it too; `thinking` wins when both are present, the
        // order their shims render in (V3.2 and V4 resolve a disagreeing pair
        // silently that way; V4.1 rejects it before anything is dispatched).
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
        // The template's own on/off words for `reasoning_effort`, read from
        // the value the template renders (`reasoning_effort_as_rendered`).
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

/// The thinking preference implied by `reasoning_effort` for a renderer that
/// reads the kwarg natively, so the reasoning parser is armed consistently
/// with the rendered prompt: `Some(true)` for one of its on words, `Some(false)`
/// for one of its off words (which short-circuits the generic
/// `reasoning_effort` fallback in `resolve_thinking_pref`), `None` otherwise.
/// Mirrors the template-kwargs merge: the request-level `reasoning_effort`
/// is written over an explicit kwargs entry, as sent
/// ([`reasoning_effort_as_rendered`] names where the MiniMax render differs).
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

/// The `reasoning_effort` a renderer with its own effort words sees: the
/// request-level field (`thinking.effort`, else the top-level field), written
/// over a `chat_template_kwargs` entry as the engine's own server renders it,
/// else the entry. The render's merge (`build_chat_template_kwargs` in
/// `chat_utils`) writes the same under every profile but MiniMax, where it
/// writes the profile's reading of the field instead; no MiniMax template
/// declares effort words, so the arming reads the same there.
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

/// What a `reasoning_effort` value means to this renderer, wherever it
/// arrives (kwargs or top-level; the gateway forwards both to the template).
/// A renderer that declares its own off words (Hy4's `no_think`) is read by
/// those alone: an off word disarms the parser and every other value renders
/// the template's default, so the protocol switch must not apply. One that
/// declares none is switched off by the protocol's `"none"`/`"minimal"`,
/// which the DeepSeek renderers render as chat mode, and armed by an on word.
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

/// Precedence for the effective thinking preference: an explicit template
/// toggle always wins, then a native template effort for renderers that
/// support it, then the typed `thinking.type` toggle, then the provider
/// profile's reading of `reasoning_effort`
/// ([`ProviderProfile::thinking_from_reasoning_effort`]: the OpenAI mapping
/// for every profile but MiniMax, where `none` alone switches off).
/// The typed rank matches where K3, V3.2 and V4.1 read `params.thinking`;
/// V4 ranks it above its native effort, so a typed `disabled` plus a native
/// effort disagrees there.
fn resolve_thinking_pref(
    explicit: Option<bool>,
    template_effort: Option<bool>,
    typed: Option<bool>,
    effort_thinking: Option<bool>,
) -> Option<bool> {
    explicit.or(template_effort).or(typed).or(effort_thinking)
}

/// Whether the reasoning parser must start in reasoning mode, i.e. whether
/// the rendered prompt ends inside `<think>`.
///
/// The effective thinking preference decides, with one exception: a renderer
/// that continues a trailing assistant message natively
/// (`continue_final_message`, see `RendererCapabilities`) renders that
/// message past its `</think>`, so the completion starts in content mode and
/// the parser must not be armed. `continues_final_assistant` says whether
/// the prompt does that. Once the prompt is rendered it is the prompt's
/// `continued_final_message`, not the request's ask: a template that cannot
/// continue the message appends its text after the generation prompt, and
/// the completion then starts wherever that prompt leaves it.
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

/// `reasoning_starts_in_prefill` for a chat request, without its rendered
/// prompt (the Go binding): a trailing assistant message is taken to be
/// continued whenever the request asks for it, and the generation header to
/// be rendered unless the request asks for none. The gateway decides from the
/// rendered prompt with `chat_reasoning_starts_in_rendered_prefill`.
pub fn chat_reasoning_starts_in_prefill(
    request: &ChatCompletionRequest,
    tokenizer: &dyn Tokenizer,
) -> bool {
    let continues_final_assistant = request.continues_final_assistant();
    chat_reasoning_starts_in_rendered_prefill(
        request,
        request.adds_generation_prompt() || continues_final_assistant,
        continues_final_assistant,
        tokenizer,
    )
}

/// `reasoning_starts_in_prefill` for a chat request whose prompt is
/// rendered: `generation_prompt` and `continued_final_message` are the
/// rendered prompt's (`ProcessedMessages`), not the request's. A renderer
/// with an encoder of its own writes the generation header whatever the
/// request asked, as the engines' own encoders do, and its prompt arms as
/// before; a prompt rendered without the header (`add_generation_prompt:
/// false`, honoured by the renderer, and no continued message) opens no
/// `<think>`: the completion starts in content mode after the closed last
/// message.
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

/// [`chat_reasoning_starts_in_rendered_prefill`] with the model's provider
/// profile already derived: the preparation stage derives it once per request
/// and the later reads take that copy.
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

/// [`messages_reasoning_starts_in_prefill_for`] with the model's provider
/// profile derived here, as the tests ask it.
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

/// [`resolve_user_thinking`] for a Messages API request, its `thinking` block
/// handed to the renderer as the prompt is rendered with it.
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

/// The selected worker's constrained decoding; under PD the decode worker's,
/// whose engine generates the tokens the grammar constrains. Request building
/// decides a request's constraint on it (`regular::symphony::worker_constraint`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkerDecoding {
    /// Whether the engine takes a grammar on every turn or only when the
    /// request asks, from the worker's spec or its `constrained_decoding`
    /// label ([`ConstrainedDecoding::of`]); `requested` without a selection.
    pub policy: ConstrainedDecoding,
    /// Where the engine starts a grammar on a prompt that ends inside the
    /// model's thinking block, from the worker's `constrained_decoding_start`
    /// label (the servicers advertise it off the engine's config); unknown
    /// without a selection or a label.
    pub start: GrammarStart,
    /// The vocabulary of structural-tag nodes the engine's grammar compiler
    /// takes, from the worker's `structural_tag_vocabulary` label; the
    /// current one without a selection or a label.
    pub vocabulary: TagVocabulary,
}

impl WorkerDecoding {
    pub fn of(workers: Option<&WorkerSelection>) -> Self {
        match workers {
            Some(WorkerSelection::Single { worker }) => Self::of_worker(&**worker),
            Some(WorkerSelection::Disaggregated { decode, .. }) => Self::of_worker(&**decode),
            None => Self {
                policy: ConstrainedDecoding::Requested,
                start: GrammarStart::Unknown,
                vocabulary: TagVocabulary::Current,
            },
        }
    }

    /// The worker's labels as its metadata parsed them at construction
    /// (`WorkerMetadata::decoding`): no lookup on a request path.
    fn of_worker(worker: &dyn Worker) -> Self {
        let labels = worker.metadata().decoding;
        Self {
            policy: labels.policy,
            start: labels.start,
            vocabulary: labels.vocabulary,
        }
    }

    /// The whole turn's grammar applies: the engine takes a grammar on every
    /// turn and starts it at the first token.
    pub fn takes_the_whole_turn(self) -> bool {
        self.policy == ConstrainedDecoding::Always && self.start == GrammarStart::FirstToken
    }

    /// Whether `worker` decides a request's constraint as this one does: the
    /// same policy, the whole turn's grammar on both or on neither, and, where
    /// the whole turn's applies, the same vocabulary of structural-tag nodes.
    /// A plan whose constraint the policy chose holds a retry to such workers,
    /// since the decision reads the request, which is gone once the plan is
    /// built; the attempt stamp shapes a tag for the start of the worker the
    /// retry takes (`helpers::ToolConstraintStamp`), and the whole turn's tag,
    /// spelled once for the first worker's compiler, for its start only. A
    /// prefill worker generates no token a grammar constrains.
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

/// Resolve the user's effective thinking preference: the answer of a
/// renderer that resolves the mode by its own rule, else the generic
/// precedence of [`resolve_thinking_pref`]. `provider` reads the protocol's
/// `reasoning_effort` by its contract; the typed `thinking.type` toggle
/// ranks above that reading under every profile (a renderer's native
/// template effort still ranks above the toggle, see
/// [`resolve_thinking_pref`]), so under a renderer without native efforts an
/// explicit `disabled` next to an effort disarms the parser the way the
/// prompt was rendered (`ChatCompletionRequest::template_thinking` resolves
/// the render the same way).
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
    // The template's own switch counts where the template reads that key, as
    // the render gates it.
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
