//! Name resolution: which table reads a model's responses, from the parser names set for it and
//! the registry, and the checks on those names at startup and at a worker's registration.

use std::{collections::BTreeMap, sync::Arc};

use llm_tokenizer::traits::Tokenizer;
use symphony::{
    formats::{for_model_shared, table_for, Table},
    Emits, Format,
};

use super::{telemetry, template::Templates, SymphonyError};
use crate::{
    config::TEMPLATE_PARSER,
    routers::grpc::utils::{ModelNames, Names},
};

fn is_template(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case(TEMPLATE_PARSER)
}

/// A source names one format. When it sets both selectors its tool selector wins.
fn selector(names: &Names) -> Option<&str> {
    names.tool.as_deref().or(names.reasoning.as_deref())
}

pub(crate) fn labels_select_nothing(names: &Names) -> bool {
    names.table.is_none() && selector(names).is_none()
}

/// Whether the table the facts of a model's cards mark reads over `names`, one source's:
/// [`decision`] takes the mark ahead of every name, so names that are set and do not select
/// `marked` itself are not asked for the model. Registration says which
/// (`workflow::steps::local::check_local_worker`).
pub(crate) fn read_over_by_the_mark(names: &Names, marked: Table) -> bool {
    selector(names).is_some_and(|name| Table::named(name) != Some(marked))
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
    if let Some(decided) = before_checkpoint(names).and_then(|name| selected(name, model)) {
        return decided;
    }
    if let Some(format) = for_model_shared(model) {
        return Decision::Table(format);
    }
    if let Some(decided) = selector(names.flags).and_then(|name| selected(name, model)) {
        return decided;
    }
    let format = by_alias(names, model)
        .map(|(_, format, _)| Arc::clone(format))
        .unwrap_or_else(|| Table::Plain.shared());
    Decision::Table(format)
}

/// Worker selectors and explicit tool or template flags take precedence over the checkpoint.
fn before_checkpoint<'a>(names: &'a ModelNames<'_>) -> Option<&'a str> {
    selector(&names.labels).or_else(|| {
        if flags_read_first(names.flags) {
            selector(names.flags)
        } else {
            None
        }
    })
}

/// Whether `model` itself marks the table [`decision`] reads it with: the facts of its cards
/// mark one, or no name of the labels or the flags decides ([`before_checkpoint`]) and the registry knows
/// the model by its name. `false` where a name decides, the name of the same table too; where
/// the registry does not know the model's name, so that a name's table or the table of an alias
/// reads it; and where no table reads it. Request building asks it for a table that names stop
/// tokens: the ids of the format's own encoding stand in only for a model that marks the table
/// (`helpers::table_stop_ids`).
pub(crate) fn marked_by_the_model(names: &ModelNames<'_>, model: &str) -> bool {
    names.labels.table.is_some()
        || (before_checkpoint(names).is_none() && table_for(model).is_some())
}

/// The named format or tokenizer template selected by one source.
fn selected(name: &str, model: &str) -> Option<Decision> {
    if is_template(name) {
        Some(Decision::Template)
    } else {
        Table::named(name).map(|table| Decision::Table(format_of(table, model)))
    }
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

/// A reasoning-only fleet setting supplies a default for unregistered checkpoints.
fn flags_read_first(flags: &Names) -> bool {
    flags.tool.is_some() || flags.reasoning.as_deref().is_some_and(is_template)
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

/// Whether [`decision`] reads `model` with the plain table only because nothing selects another:
/// no mark of its cards, no name of the labels or the flags, no registry row for its name and no
/// alias. The plain table finds no reasoning and no tool call in a response. Registration warns of it once per model
/// (`workflow::steps::local::check_local_worker`).
pub(crate) fn read_as_plain_by_default(names: &ModelNames<'_>, model: &str) -> bool {
    labels_select_nothing(&names.labels)
        && selector(names.flags).is_none()
        && for_model_shared(model).is_none()
        && by_alias(names, model).is_none()
}

/// The checkpoint table and the different table a fleet-wide reasoning flag would select.
/// Registration reports the checkpoint's precedence once per model.
pub(crate) fn set_aside_by_the_registry(flags: &Names, model: &str) -> Option<(Table, Table)> {
    if flags_read_first(flags) {
        return None;
    }
    let table = table_for(model)?;
    let named = Table::named(flags.reasoning.as_deref()?)?;
    (table != named).then_some((table, named))
}

/// A served model an alias reads ([`read_by_alias`]): its served name, the table that reads it,
/// and each `--model-alias` of it the registry knows with its table, in the aliases' sorted order.
pub(crate) type ByAlias = (String, Arc<Format>, Vec<(String, Table)>);

/// Resolve served names through configured model aliases at startup.
/// A registered checkpoint keeps its own table.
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
        if table_for(served).is_some() {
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
pub(crate) fn check_names(
    tool: Option<&str>,
    reasoning: Option<&str>,
) -> Result<(), SymphonyError> {
    for (kind, name, other) in [
        ("tool-call", tool, reasoning),
        ("reasoning", reasoning, tool),
    ] {
        let Some(name) = name else { continue };
        if is_template(name) {
            if let Some(other) = other.filter(|name| !is_template(name)) {
                return Err(SymphonyError::Name(format!(
                    "{kind} parser '{name}' reads with the model's response template, so the other parser must name '{TEMPLATE_PARSER}' or nothing, not '{other}'"
                )));
            }
        } else if Table::named(name).is_none() {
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
