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

fn before_checkpoint<'a>(names: &'a ModelNames<'_>) -> Option<&'a str> {
    selector(&names.labels).or_else(|| {
        if flags_read_first(names.flags) {
            selector(names.flags)
        } else {
            None
        }
    })
}

pub(crate) fn marked_by_the_model(names: &ModelNames<'_>, model: &str) -> bool {
    names.labels.table.is_some()
        || (before_checkpoint(names).is_none() && table_for(model).is_some())
}

fn selected(name: &str, model: &str) -> Option<Decision> {
    if is_template(name) {
        Some(Decision::Template)
    } else {
        Table::named(name).map(|table| Decision::Table(format_of(table, model)))
    }
}

/// Uses the registry's own format where it gives `model` the same table, so the model keeps its own
/// turn opener.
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

#[cfg(test)]
pub(crate) fn reads(
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
) -> Result<Option<Arc<Format>>, SymphonyError> {
    reading(names, model, templates).map(|Reading(format, _)| Some(format))
}

pub(crate) fn table_label_read(names: &ModelNames<'_>, model: &str) -> &'static str {
    match decision(names, model) {
        Decision::Template => telemetry::TEMPLATE,
        Decision::Table(format) => telemetry::table_label(format.name()),
    }
}

pub(crate) fn set_aside_by_the_registry(flags: &Names, model: &str) -> Option<(Table, Table)> {
    if flags_read_first(flags) {
        return None;
    }
    let table = table_for(model)?;
    let named = Table::named(flags.reasoning.as_deref()?)?;
    (table != named).then_some((table, named))
}

pub(crate) type ByAlias = (String, Arc<Format>, Vec<(String, Table)>);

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

fn by_alias<'a>(names: &ModelNames<'a>, model: &str) -> Option<&'a ByAlias> {
    let at = names
        .by_alias
        .binary_search_by(|(served, ..)| served.as_str().cmp(model))
        .ok()?;
    names.by_alias.get(at)
}

pub(crate) fn tables_by_alias(names: &ModelNames<'_>, model: &str) -> Vec<(String, Table)> {
    if names.labels != Names::default() || *names.flags != Names::default() {
        return Vec::new();
    }
    by_alias(names, model).map_or_else(Vec::new, |(_, _, tables)| tables.clone())
}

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

pub(crate) fn reasoning_open(
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
    prompt: &str,
) -> Option<PromptThought> {
    match reading(names, model, templates) {
        Ok(read) => Some(reasoning_open_for(&read, prompt, false)),
        Err(_) => None,
    }
}

pub(crate) fn reasoning_open_for(
    read: &Reading,
    prompt: &str,
    answer_asked: bool,
) -> PromptThought {
    match read {
        Reading(format, _) => {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PromptThought {
    pub open: bool,
    /// The prompt closed the thought itself, so the tag owes none of it and the model starts past
    /// the thought whatever the thinking switch says.
    pub closed: bool,
    /// The model can infer a preopened thought from its prompt alone. Gemma 4 uses this after a
    /// tool response.
    pub alone: bool,
    /// Asked only for a request whose tag holds its answer to a JSON schema or that owes a call;
    /// `false` for every other request, which keeps the switch's answer.
    pub answer_opened: bool,
}

pub(crate) type PromptReplay = Option<PromptThought>;

impl PromptThought {
    /// Whether the prompt leaves the model inside its thought, as request building decides it: the
    /// replay's answer, or the request's thinking `switch` where the replay does not decide alone.
    pub fn or_switch(self, switch: impl FnOnce() -> bool) -> bool {
        !self.closed && !self.answer_opened && (self.open || (!self.alone && switch()))
    }

    /// Whether the thought is open (`reasoning_open`, [`Self::or_switch`]'s answer) though the
    /// prompt wrote no opener, so the model writes it.
    pub fn opened_by_the_switch(self, reasoning_open: bool) -> bool {
        reasoning_open && !self.open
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
        Ok(read) => Some(keeps_special_tokens_for(
            &read, model, templates, tokenizer, false,
        )),
        Err(_) => None,
    }
}

pub(crate) fn keeps_special_tokens_for(
    read: &Reading,
    model: &str,
    templates: &Templates,
    tokenizer: &Arc<dyn Tokenizer>,
    past_the_end: bool,
) -> bool {
    match read {
        Reading(format, _) => {
            templates.markers_hidden(model, format, tokenizer, || {
                markers_hidden_by_the_decoder(format, tokenizer.as_ref())
            }) || (past_the_end && stops_hidden_by_the_decoder(format, tokenizer.as_ref()))
        }
    }
}

pub(super) fn markers_hidden_by_the_decoder(format: &Format, tokenizer: &dyn Tokenizer) -> bool {
    format
        .terminal_texts()
        .any(|marker| hidden_by_the_decoder(marker, tokenizer))
}

/// Past the end the engine finds a stop that is no terminal in the text, so the decoder must
/// show it. Asked for each request that ignores the end, and for no other.
pub(super) fn stops_hidden_by_the_decoder(format: &Format, tokenizer: &dyn Tokenizer) -> bool {
    format
        .stops_found_in_text()
        .iter()
        .any(|stop| hidden_by_the_decoder(stop, tokenizer))
}

fn hidden_by_the_decoder(text: &str, tokenizer: &dyn Tokenizer) -> bool {
    let Ok(encoding) = tokenizer.encode(text, false) else {
        return false;
    };
    let ids = encoding.token_ids();
    let kept = tokenizer.decode(ids, false);
    let dropped = tokenizer.decode(ids, true);
    matches!((kept, dropped), (Ok(kept), Ok(dropped)) if kept == text && dropped != text)
}

#[cfg(test)]
#[path = "../../../../../tests/unit/routers/grpc/regular/symphony/names/tests.rs"]
mod tests;
