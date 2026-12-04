//! Name resolution: which table reads a model's responses, from the parser names set for it and
//! the registry, and the checks on those names at startup and at a worker's registration.

use std::{borrow::Cow, collections::BTreeMap, sync::Arc};

use llm_tokenizer::traits::Tokenizer;
use symphony::{
    formats::{detected_channels, for_model_shared, reasoning_table, table_for, Table},
    Emits, Format,
};

use super::{telemetry, template::Templates, SymphonyError};
use crate::{
    config::TEMPLATE_PARSER,
    routers::grpc::utils::{answering_to, gives_way, ModelNames, Names},
};

/// The selector that leaves one output channel as ordinary text.
const PASSTHROUGH: &str = "passthrough";

fn is_named(name: Option<&str>, what: &str) -> bool {
    name.is_some_and(|name| name.trim().eq_ignore_ascii_case(what))
}

fn is_passthrough(name: Option<&str>) -> bool {
    is_named(name, PASSTHROUGH)
}

/// Whether the parser names select the response template's table: either name is
/// [`TEMPLATE_PARSER`]; [`check_names`] binds the other to it or to nothing.
fn names_template(names: &Names) -> bool {
    is_named(names.tool.as_deref(), TEMPLATE_PARSER)
        || is_named(names.reasoning.as_deref(), TEMPLATE_PARSER)
}

/// The tool selector's table, or the reasoning selector's table when the tool selector is absent.
fn named_table(names: &Names) -> Option<Table> {
    names
        .tool
        .as_deref()
        .or(names.reasoning.as_deref())
        .and_then(answering_to)
}

/// The tokenizer template, a named format, or a source that leaves selection to another source.
enum Selection {
    Template,
    Table(Table),
    Nothing,
}

fn selection(names: &Names) -> Selection {
    if names_template(names) {
        return Selection::Template;
    }
    match named_table(names) {
        // A reasoning name alone that gives way: [`decision`] reads with its table where
        // neither source selects anything.
        Some(_) if names.tool.is_none() && names.reasoning.as_deref().is_some_and(gives_way) => {
            Selection::Nothing
        }
        Some(table) => Selection::Table(table),
        None if names.tool.is_none() && !is_passthrough(names.reasoning.as_deref()) => {
            Selection::Nothing
        }
        None => Selection::Nothing,
    }
}

/// Whether `names`, one source's, select nothing (no name at all, or a reasoning name alone that no
/// table answers to, `passthrough` excepted, or that gives way), so that [`decision`] passes them
/// over for the next source: a worker labeled so is read by the registry's table, as an unlabeled
/// one is. Names that hold a table the cards mark select it: [`decision`] reads it first.
pub(crate) fn labels_select_nothing(names: &Names) -> bool {
    names.table.is_none() && matches!(selection(names), Selection::Nothing)
}

/// Whether the table the facts of a model's cards mark reads over `names`, one source's:
/// [`decision`] takes the mark ahead of every name, so names that are set and do not select
/// `marked` itself are not asked for the model. Registration says which
/// (`workflow::steps::local::check_local_worker`).
pub(crate) fn read_over_by_the_mark(names: &Names, marked: Table) -> bool {
    (names.tool.is_some() || names.reasoning.is_some())
        && !matches!(selection(names), Selection::Table(named) if named == marked)
}

pub(super) enum Decision {
    Template,
    Table(Arc<Format>),
}

/// Model cards take precedence over names. A reasoning-only fleet selector defers
/// to a known checkpoint so its call syntax stays correct.
pub(super) fn decision(names: &ModelNames<'_>, model: &str) -> Decision {
    if let Some(table) = names.labels.table {
        return Decision::Table(format_of(table, model));
    }
    // A table selected by a worker is its full format. Explicitly disabling
    // one channel, however, leaves the other channel's selector in force.
    let labels = &names.labels;
    let source = if !labels_select_nothing(labels)
        || (labels.reasoning.is_some() && labels_select_nothing(names.flags))
    {
        labels
    } else {
        names.flags
    };
    if names_template(source) {
        return Decision::Template;
    }
    let tool_name = source.tool.as_deref().or_else(|| {
        is_passthrough(source.reasoning.as_deref())
            .then_some(names.flags.tool.as_deref())
            .flatten()
    });
    let reason_name = source.reasoning.as_deref().or_else(|| {
        is_passthrough(source.tool.as_deref())
            .then_some(names.flags.reasoning.as_deref())
            .flatten()
    });
    let known = for_model_shared(model);
    if tool_name.is_none() && reason_name.is_none() {
        if let Some(format) = known {
            return Decision::Table(format);
        }
        let (tool, reason) = detected_channels(model);
        if tool.is_none() && reason.is_none() {
            if let Some((_, format, _)) = by_alias(names, model) {
                return Decision::Table(Arc::clone(format));
            }
        }
        return Decision::Table(channels(tool.map(Table::shared), reason.map(Table::shared)));
    }

    let tool = tool_name.and_then(answering_to);
    let reason = reason_name.and_then(reasoning_table);
    if is_passthrough(tool_name) || is_passthrough(reason_name) {
        let (auto_tool, auto_reason) = if known.is_none() {
            detected_channels(model)
        } else {
            (None, None)
        };
        let format = if !is_passthrough(tool_name) {
            tool.map(|t| format_of(t, model))
                .or(known)
                .or_else(|| auto_tool.map(Table::shared))
        } else if !is_passthrough(reason_name) {
            reason
                .map(|t| format_of(t, model))
                .or(known)
                .or_else(|| auto_reason.map(Table::shared))
        } else {
            None
        };
        return Decision::Table(super::reader::asked(
            format.unwrap_or_else(|| Table::Plain.shared()),
            is_passthrough(tool_name),
            is_passthrough(reason_name),
        ));
    }
    if let Some(tool) = tool {
        let calls = format_of(tool, model);
        return Decision::Table(match reason {
            Some(r) => channels(Some(calls), Some(format_of(r, model))),
            None => calls,
        });
    }
    // A fleet-wide reasoning selector also used by other model families leaves
    // an exact checkpoint's native syntax intact. A worker's own label selects
    // the format of that worker.
    if let Some(native) = known {
        if labels_select_nothing(&names.labels) || reason_name.is_some_and(gives_way) {
            return Decision::Table(native);
        }
    }
    Decision::Table(reason.unwrap_or(Table::Plain).shared())
}

/// Registered format pairs are finite. Compile a mixed pair once and reuse the
/// same table for grammar generation, prompt replay and decoding on every request.
fn channels(calls: Option<Arc<Format>>, thought: Option<Arc<Format>>) -> Arc<Format> {
    match (calls, thought) {
        (None, None) => Table::Plain.shared(),
        (Some(calls), None) => super::reader::asked(calls, false, true),
        (None, Some(thought)) => super::reader::asked(thought, true, false),
        (Some(calls), Some(thought))
            if calls.name() == thought.name()
                || (thought.name() == "base"
                    && matches!(
                        calls.name(),
                        "qwen3" | "glm" | "glm4" | "llama_nemotron" | "kimi_k2"
                    )) =>
        {
            calls
        }
        (Some(calls), Some(thought)) => {
            type Key = (usize, usize);
            type Entry = (Arc<Format>, Arc<Format>, Arc<Format>);
            static PAIRS: std::sync::LazyLock<
                parking_lot::RwLock<rustc_hash::FxHashMap<Key, Entry>>,
            > = std::sync::LazyLock::new(Default::default);
            let key = (Arc::as_ptr(&calls) as usize, Arc::as_ptr(&thought) as usize);
            if let Some((_, _, built)) = PAIRS.read().get(&key) {
                return Arc::clone(built);
            }
            let format = Arc::new((*calls).clone().with_reasoning_from(&thought));
            let mut pairs = PAIRS.write();
            Arc::clone(&pairs.entry(key).or_insert((calls, thought, format)).2)
        }
    }
}

/// What the names decide for `model` ahead of the registry ([`decision`]): the labels', else the
/// flags' where they read first ([`flags_read_first`]); `None` when neither selects anything,
/// which leaves the decision to the registry.
fn named(names: &ModelNames<'_>, model: &str) -> Option<Decision> {
    if let Some(decided) = decided_by(&names.labels, model) {
        return Some(decided);
    }
    if flags_read_first(names.flags) {
        return decided_by(names.flags, model);
    }
    None
}

/// Whether `model` itself marks the table [`decision`] reads it with: the facts of its cards
/// mark one, or no name of the labels or the flags decides ([`named`]) and the registry knows
/// the model by its name. `false` where a name decides, the name of the same table too; where
/// the registry does not know the model's name, so that a name's table or the table of an alias
/// reads it; and where no table reads it. Request building asks it for a table that names stop
/// tokens: the ids of the format's own encoding stand in only for a model that marks the table
/// (`helpers::table_stop_ids`).
pub(crate) fn marked_by_the_model(names: &ModelNames<'_>, model: &str) -> bool {
    names.labels.table.is_some() || (named(names, model).is_none() && table_for(model).is_some())
}

/// The named format or tokenizer template selected by one source.
fn decided_by(names: &Names, model: &str) -> Option<Decision> {
    Some(match selection(names) {
        Selection::Nothing => return None,
        Selection::Template => Decision::Template,
        Selection::Table(table) => Decision::Table(format_of(table, model)),
    })
}

/// `table`'s format for `model`: the registry's own format of it where the registry gives `model`
/// the same table, so the model keeps its own turn opener; the table's shared format for another
/// model, or one the registry does not know.
fn format_of(table: Table, model: &str) -> Arc<Format> {
    match for_model_shared(model) {
        Some(format) if table_for(model) == Some(table) => format,
        _ => table.shared(),
    }
}

/// Whether the gateway's flags decide ahead of the registry ([`decision`]): they do unless they
/// select a table through a reasoning name alone. That name is the usual engine flag of a whole
/// family (`--reasoning-parser qwen3` for every Qwen 3 model), and its table need not read the call
/// syntax the registry reads the model with (the JSON calls of `qwen3` for a model the registry
/// reads with the tagged calls of `qwen3_tagged`), so the registry reads a model it knows, as it
/// does where a reasoning name alone that no table answers to selects nothing. A worker's labels
/// are not asked this: a reasoning name alone in them names the table for their one model.
pub(crate) fn flags_read_first(flags: &Names) -> bool {
    flags.tool.is_some()
        || is_passthrough(flags.reasoning.as_deref())
        || !matches!(selection(flags), Selection::Table(_))
}

/// The request's resolved format and whether it was compiled from a tokenizer template.
#[derive(Clone)]
pub(crate) struct Reading(pub Arc<Format>, pub bool);

pub(crate) fn reading(
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
) -> Result<Reading, SymphonyError> {
    Ok(match decision(names, model) {
        Decision::Template => Reading(
            templates.format(model).map_err(SymphonyError::Template)?,
            true,
        ),
        Decision::Table(format) => Reading(format, false),
    })
}

/// The format selected by the same resolver used in preparation.
#[cfg(test)]
pub(crate) fn reads(
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
) -> Result<Option<Arc<Format>>, SymphonyError> {
    reading(names, model, templates).map(|Reading(format, _)| Some(format))
}

/// The bounded metric label for the model's resolved format, also published when a worker
/// registers.
pub(crate) fn table_label_read(names: &ModelNames<'_>, model: &str) -> &'static str {
    match decision(names, model) {
        Decision::Template => telemetry::TEMPLATE,
        Decision::Table(format) => telemetry::table_label(format.name()),
    }
}

/// What the gateway's flags select for `model`, a model the registry knows, that the precedence of
/// [`decision`] sets aside for a worker labeling no parser: the registry's table, which reads the
/// model, and the table a reasoning name alone in the flags selects, spelled for a log line (`the
/// table 'qwen3'`). Only such a name is set aside ([`flags_read_first`]); `None` for flags that
/// read first, flags that select nothing or the registry's own table, and a model the registry
/// does not know. Registration warns with it once per model
/// (`workflow::steps::local::check_local_worker`).
pub(crate) fn set_aside_by_the_registry(
    flags: &Names,
    model: &str,
) -> Option<(Table, Cow<'static, str>)> {
    if flags_read_first(flags) {
        return None;
    }
    let table = table_for(model)?;
    match selection(flags) {
        Selection::Table(named) if named != table => {
            Some((table, Cow::Owned(format!("the table '{}'", named.name()))))
        }
        _ => None,
    }
}

/// A served model an alias reads ([`read_by_alias`]): its served name, the table that reads it,
/// and each `--model-alias` of it the registry knows with its table, in the aliases' sorted order.
pub(crate) type ByAlias = (String, Arc<Format>, Vec<(String, Table)>);

/// Resolve served names through configured model aliases at startup. An exact checkpoint or
/// recognized family takes precedence over the alias.
pub(crate) fn read_by_alias<'a>(
    aliases: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Vec<ByAlias> {
    let mut of_served: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (alias, served) in aliases {
        of_served.entry(served).or_default().push(alias);
    }
    // The map hands out the served names in their order, so the record is sorted by them.
    let mut by_alias = Vec::new();
    for (served, mut aliases) in of_served {
        let read_by_its_name =
            table_for(served).is_some() || detected_channels(served) != (None, None);
        if read_by_its_name {
            continue;
        }
        aliases.sort_unstable();
        if let Some(format) = aliases.iter().find_map(|alias| for_model_shared(alias)) {
            let tables = aliases
                .iter()
                .filter_map(|alias| Some(((*alias).to_string(), table_for(alias)?)))
                .collect();
            by_alias.push((served.to_string(), format, tables));
        }
    }
    by_alias
}

/// The record of the served model `model` among those the context of `names` reads by an alias
/// ([`read_by_alias`]), where one reads it. No lock is taken and no shared count written; where
/// no alias reads any served model the search ends on the empty record.
fn by_alias<'a>(names: &ModelNames<'a>, model: &str) -> Option<&'a ByAlias> {
    let at = names
        .by_alias
        .binary_search_by(|(served, ..)| served.as_str().cmp(model))
        .ok()?;
    names.by_alias.get(at)
}

/// The `--model-alias` names of `model` the registry knows, each with its table, in the aliases'
/// sorted order, where [`decision`] reads `model` by the first of them: no name is set for the
/// model and an alias reads it ([`read_by_alias`]). Empty where the decision does not reach the
/// aliases or none reads the model. Registration says the first once per model, and warns where
/// a later one names another table (`workflow::steps::local::check_local_worker`).
pub(crate) fn tables_by_alias(names: &ModelNames<'_>, model: &str) -> Vec<(String, Table)> {
    if names.labels != Names::default() || *names.flags != Names::default() {
        return Vec::new();
    }
    by_alias(names, model).map_or_else(Vec::new, |(_, _, tables)| tables.clone())
}

/// Validate selectors at startup and registration. A compiled tokenizer template owns both
/// channels.
pub(crate) fn check_names(names: &Names) -> Result<(), SymphonyError> {
    for (kind, name, other) in [
        (
            "tool-call",
            names.tool.as_deref(),
            names.reasoning.as_deref(),
        ),
        (
            "reasoning",
            names.reasoning.as_deref(),
            names.tool.as_deref(),
        ),
    ] {
        let Some(name) = name else { continue };
        if is_named(Some(name), TEMPLATE_PARSER) {
            if let Some(other) = other.filter(|name| !is_named(Some(name), TEMPLATE_PARSER)) {
                return Err(SymphonyError::Name(format!(
                    "{kind} parser '{name}' reads with the model's response template, so the other parser must name '{TEMPLATE_PARSER}' or nothing, not '{other}'"
                )));
            }
        } else if answering_to(name).is_none() {
            return Err(SymphonyError::Name(format!(
                "unknown {kind} parser '{name}'"
            )));
        }
    }
    Ok(())
}

/// Resolve the model's table and replay the rendered prompt to find the initial thought state.
pub(crate) fn reasoning_open(
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
    prompt: &str,
) -> Option<PromptThought> {
    match reading(names, model, templates) {
        // No tag is built from this replay, so the answer's state is not asked.
        Ok(read) => Some(reasoning_open_for(&read, prompt, false)),
        Err(_) => None,
    }
}

/// [`reasoning_open`] over the table decision already read for the request (`read`): the
/// thought's state in `prompt` where a table reads the response, `None` where none does.
/// `answer_asked` says a tag of the request reads where the answer stands: the table's tag
/// holds its answer to a JSON schema
/// ([`Asks::answers_in_json`](super::constraint::Asks::answers_in_json)) or the request owes a
/// call ([`Asks::owes_a_call`](super::constraint::Asks::owes_a_call)). Only then is the prompt
/// asked whether it opened the answer ([`PromptThought::answer_opened`]), by the one replay
/// that reads its thought ([`Format::left_inside`]), so a request with no such tag pays
/// nothing for the question.
pub(crate) fn reasoning_open_for(
    read: &Reading,
    prompt: &str,
    answer_asked: bool,
) -> PromptThought {
    match read {
        // Gemma 4's prompt decides its thought state on its own.
        Reading(format, _) => {
            // The prompt ends in one state, so one replay says the thought and the answer; a
            // request that does not ask about the answer asks the thought alone, as before.
            let inside = if answer_asked {
                format.left_inside(prompt)
            } else {
                format.reasoning_open(prompt).then_some(Emits::Reasoning)
            };
            PromptThought {
                open: inside == Some(Emits::Reasoning),
                closed: format.thought_closed(prompt),
                alone: format.name() == Table::Gemma4.name(),
                answer_opened: inside == Some(Emits::Content),
            }
        }
    }
}

/// The thought's state in the rendered prompt as the table that reads the response sees it
/// ([`reasoning_open`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptThought {
    /// The prompt leaves the model inside its thought.
    pub open: bool,
    /// The prompt closed the thought itself and wrote what the template writes after the close
    /// (thinking switched off), so the tag owes none of it ([`Format::thought_closed`]) and the
    /// model starts past the thought, whatever the request's thinking switch says.
    pub closed: bool,
    /// The model can infer a preopened thought from its prompt alone. Gemma 4 uses this after a
    /// tool response.
    pub alone: bool,
    /// The prompt opened the answer itself and leaves the model inside it (a template that writes
    /// the opener of the answer's region, thinking switched off: [`Format::answer_opened`]): the
    /// model is past the thought whatever the request's thinking switch says, and a JSON answer
    /// owes the schema and the answer's end alone, from the first token, where a call the
    /// request owes starts inside that answer. Asked only for a request whose answer the
    /// table's tag holds to a JSON schema or that owes a call ([`reasoning_open_for`]); `false`
    /// for every other request, which keeps the switch's answer.
    pub answer_opened: bool,
}

/// A table's replay of a rendered prompt ([`reasoning_open`]'s answer): the thought's state where
/// a table reads the response, `None` where none does. Preparation keeps its replay for request
/// building (`ProcessingState::prompt_thought`), which decides over the same prompt.
pub(crate) type PromptReplay = Option<PromptThought>;

impl PromptThought {
    /// Whether the prompt leaves the model inside its thought, as request building decides it:
    /// the replay's answer, or the request's thinking `switch` where the replay does not decide
    /// alone. A prompt that closed the thought is past it whatever the switch says: a template
    /// may close the thought for a request that names no switch while the switch's default says
    /// thinking. So is a prompt that opened the answer: no thought follows inside it.
    pub fn or_switch(self, switch: impl FnOnce() -> bool) -> bool {
        !self.closed && !self.answer_opened && (self.open || (!self.alone && switch()))
    }
}

/// [`keeps_special_tokens_for`] over the table decision read here ([`reading`]; `None` when it
/// errs), as the tests ask it.
#[cfg(test)]
pub(crate) fn keeps_special_tokens(
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
    tokenizer: &Arc<dyn Tokenizer>,
) -> Option<bool> {
    match reading(names, model, templates) {
        Ok(read) => Some(keeps_special_tokens_for(&read, model, templates, tokenizer)),
        Err(_) => None,
    }
}

/// Whether any marker used by the selected format would be lost if the stop decoder skipped special
/// tokens. The tokenizer and table share a cached decision for each model.
pub(crate) fn keeps_special_tokens_for(
    read: &Reading,
    model: &str,
    templates: &Templates,
    tokenizer: &Arc<dyn Tokenizer>,
) -> bool {
    match read {
        Reading(format, _) => templates.markers_hidden(model, format, tokenizer, || {
            markers_hidden_by_the_decoder(format, tokenizer.as_ref())
        }),
    }
}

/// Whether one of `format`'s markers loses text when its tokens are decoded with the special
/// tokens dropped: the marker as the tokenizer encodes it decodes back to itself with them kept.
pub(super) fn markers_hidden_by_the_decoder(format: &Format, tokenizer: &dyn Tokenizer) -> bool {
    format.terminal_texts().any(|marker| {
        let Ok(encoding) = tokenizer.encode(marker, false) else {
            return false;
        };
        let ids = encoding.token_ids();
        let kept = tokenizer.decode(ids, false);
        let dropped = tokenizer.decode(ids, true);
        matches!((kept, dropped), (Ok(kept), Ok(dropped)) if kept == marker && dropped != marker)
    })
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/symphony/names/tests.rs"]
mod tests;
