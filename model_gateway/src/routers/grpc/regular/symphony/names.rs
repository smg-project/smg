//! Name resolution: which table reads a model's responses, from the parser names set for it and
//! the registry, and the checks on those names at startup and at a worker's registration.

use std::{
    borrow::Cow,
    collections::BTreeMap,
    sync::{Arc, LazyLock},
};

use llm_tokenizer::traits::Tokenizer;
use symphony::{
    formats::{
        for_model_shared, sarashina, table_for, table_for_name_part, thought_table_for_name_part,
        NamePart, Table,
    },
    Emits, Format, ThoughtStart,
};

use super::{
    reader::{asked, paired, thought_read_alone},
    telemetry,
    template::Templates,
    SymphonyError,
};
use crate::{
    config::{ParserChoice, TEMPLATE_PARSER},
    routers::grpc::utils::{answering_to, gives_way, thought_only, ModelNames, Names},
};

/// The name that leaves its channel as written: an operator's choice that the table reading the
/// model hands that channel on unread ([`Unread`]). It selects no table itself.
const PASSTHROUGH: &str = "passthrough";

fn is_named(name: Option<&str>, what: &str) -> bool {
    name.is_some_and(|name| name.trim().eq_ignore_ascii_case(what))
}

fn is_passthrough(name: Option<&str>) -> bool {
    is_named(name, PASSTHROUGH)
}

/// The name of one kind that names a reader: none where it is `passthrough`, which names none.
fn reader_named(name: Option<&str>) -> Option<&str> {
    name.filter(|name| !is_passthrough(Some(name)))
}

/// The legacy tool-call name the `llama4` table answers to. Its legacy parser read the calls
/// beside whatever reasoning parser read the thought, and the table reads no thought: the table
/// reads the calls and the thought is read as the reasoning side names it ([`decided_by`]).
const PYTHONIC: &str = "pythonic";

/// The legacy tool-call name the `steptml` table answers to, read as [`PYTHONIC`] is: its
/// legacy parser read the calls alone, beside whatever reasoning parser read the thought. The
/// legacy reasoning parser of the same name read the thought beside whatever read the calls:
/// as a reasoning name alone it selects nothing ([`selection`]), and the table's thought side
/// reads the thought where nothing else reads the model ([`thought_named`]).
const STEP3: &str = "step3";

/// The legacy tool-call name no table of the registry answers to: its own table
/// (`symphony::formats::sarashina`) reads the calls ([`unanswered`]).
const SARASHINA: &str = "sarashina";

/// [`SARASHINA`]'s table, built once and shared with every request that reads with it.
static SARASHINA_TABLE: LazyLock<Arc<Format>> = LazyLock::new(|| Arc::new(sarashina()));

/// The table whose thought side reads the thought of `model` where another table reads the
/// calls ([`with_thought`]), as the legacy parsers chose the reasoning side apart from the
/// tool-call side: the table the reasoning name in force answers to or reads the thought for,
/// the labels' name before the flags' (`passthrough` names no reader, and neither does a name
/// no table knows); with no reasoning name set, the table a part of the served name marks for
/// its thought (`symphony::formats::thought_table_for_name_part`).
fn thought_table(names: &ModelNames<'_>, model: &str) -> Option<Table> {
    match reasoning_in_force(names) {
        Some(name) => reader_named(Some(name))
            .and_then(|name| answering_to(name).or_else(|| thought_only(name))),
        None => thought_table_for_name_part(model),
    }
}

/// `calls` with the thought read as `thought` reads it, the pair built once and kept
/// ([`paired`]). With no such table nothing reads the thought, which stays in the content as
/// written, as under a legacy tool-call parser with no reasoning parser beside it: `calls`
/// without its own thought, which is its pair with the plain table, that reads none.
fn with_thought(calls: Arc<Format>, thought: Option<Table>) -> Arc<Format> {
    paired(calls, thought.unwrap_or(Table::Plain))
}

/// The reasoning name in force for a model: the labels' before the flags', as the legacy
/// parsers take it.
fn reasoning_in_force<'a>(names: &'a ModelNames<'_>) -> Option<&'a str> {
    names
        .labels
        .reasoning
        .as_deref()
        .or(names.flags.reasoning.as_deref())
}

/// What the `passthrough` names set for a model leave unread of the table that reads it: its
/// calls, by `passthrough` as the tool-call name ([`decision`]); its thought, by `passthrough`
/// as the reasoning name, alone or beside a `passthrough` tool-call name
/// ([`thought_left_unread`]). Beside any other tool-call name the reasoning name is not asked,
/// as for every name: that name's table reads the thought.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Unread {
    calls: bool,
    thought: bool,
}

impl Unread {
    /// What one source's names leave unread.
    fn of_source(names: &Names) -> Self {
        let calls = is_passthrough(names.tool.as_deref());
        Self {
            calls,
            thought: (calls || names.tool.is_none()) && is_passthrough(names.reasoning.as_deref()),
        }
    }

    /// What the names set for a model leave unread: nothing where the model's cards mark a table,
    /// which reads the model whole ahead of every name, `passthrough` among them ([`decided`]);
    /// else the labels' cut always; the flags' where the
    /// labels select nothing, since a source that selects a reader decides alone, as it does
    /// among the readers. The cuts of the two add up, the thought's by the name in force: the
    /// flags' `passthrough` leaves the thought unread only where the labels name no reasoning
    /// name, since theirs is in force before the flags' ([`decided`]).
    fn of(names: &ModelNames<'_>) -> Self {
        if names.labels.table.is_some() {
            return Self::default();
        }
        let labels = Self::of_source(&names.labels);
        let flags = Self::of_source(names.flags);
        if flags == Self::default() || !labels_select_nothing(&names.labels) {
            return labels;
        }
        Self {
            calls: labels.calls || flags.calls,
            thought: labels.thought || (names.labels.reasoning.is_none() && flags.thought),
        }
    }
}

/// Whether the names set for a model hand its thought on unread (`passthrough` as the reasoning
/// name in force, [`Unread`]). The assignment alone asks: it takes the table that reads the
/// response without its thought, as for a request that keeps the reasoning in the content
/// (`assign_for`), so the thought reaches the content as written. The table itself stays whole
/// ([`decision`]): what a request asks of it is answered as without the name.
pub(crate) fn thought_left_unread(names: &ModelNames<'_>) -> bool {
    Unread::of(names).thought
}

/// Whether the parser names select the response template's table: either name is
/// [`TEMPLATE_PARSER`]; [`check_names`] binds the other to it or to nothing.
pub(crate) fn names_template(names: &Names) -> bool {
    is_named(names.tool.as_deref(), TEMPLATE_PARSER)
        || is_named(names.reasoning.as_deref(), TEMPLATE_PARSER)
}

/// What one source's parser names select: the response template's table ([`TEMPLATE_PARSER`] in
/// either name); a table, the tool-call name's, else the reasoning name's when no tool-call
/// name is set, where the name is one a table answers to ([`answering_to`]: its own, a legacy
/// parser's that reads its format, or a launcher's for a family whose table has no older
/// parser); a legacy tool-call name no table of the registry answers to ([`unanswered`]); or
/// nothing, by no name at all, or a reasoning name alone that no table answers to, since every
/// table reads the thought channel, or one that gives way ([`gives_way`]), or [`STEP3`], whose
/// table answers to the tool-call name. A `passthrough` name
/// names no reader ([`reader_named`]): the other name of the source selects as if it stood
/// alone, and `passthrough` alone, or in both names, selects nothing. None of it is asked for a
/// model whose cards mark a table: [`decided`] takes the mark first ([`read_over_by_the_mark`]).
enum Selection {
    Template,
    Table(Table),
    Legacy,
    Nothing,
}

fn selection(names: &Names) -> Selection {
    if names_template(names) {
        return Selection::Template;
    }
    let tool = reader_named(names.tool.as_deref());
    let reasoning = reader_named(names.reasoning.as_deref());
    match tool.or(reasoning).and_then(answering_to) {
        // A reasoning name alone that gives way: [`decision`] reads with its table where
        // neither source selects anything. [`STEP3`] alone as the reasoning name: the next
        // source or the registry reads the model, and the name reads the thought where
        // neither does ([`thought_named`]).
        Some(_) if tool.is_none() && reasoning.is_some_and(selects_nothing_alone) => {
            Selection::Nothing
        }
        Some(table) => Selection::Table(table),
        None if tool.is_none() => Selection::Nothing,
        None => Selection::Legacy,
    }
}

/// Whether `name`, a reasoning name a table answers to, selects nothing where it stands alone
/// in a source: one that gives way ([`gives_way`]), or [`STEP3`], whose legacy reasoning parser
/// read the thought beside whatever read the calls.
fn selects_nothing_alone(name: &str) -> bool {
    gives_way(name) || is_named(Some(name), STEP3)
}

/// The table whose thought side reads the thought under `name`, a reasoning name that stands
/// alone and selects nothing, over a model nothing else reads ([`thought_named`]): the table
/// that reads the thought alone for the name ([`thought_only`]), and the table of [`STEP3`].
fn thought_alone(name: &str) -> Option<Table> {
    if is_named(Some(name), STEP3) {
        answering_to(name)
    } else {
        thought_only(name)
    }
}

/// The legacy reasoning names whose parser began inside the thought whatever the prompt held
/// and whatever the request's thinking switch said ([`ThoughtStart::Inside`]); the parser of
/// every other name [`thought_alone`] reads for (`base`, `glm45`, `nano_v3`) began outside it
/// unless the switch marked the thought as begun ([`ThoughtStart::BySwitch`]).
const BEGINS_INSIDE: [&str; 3] = [STEP3, "deepseek_r1", "qwen3_thinking"];

/// The table that reads the thought alone under `name` ([`thought_alone`]) as the reader of a
/// whole output, in the place of the name's legacy reasoning parser, which took no prompt:
/// without its calls, handed on unread in the content as written, and beginning as that
/// parser began ([`BEGINS_INSIDE`]), so no text of a prompt decides where the thought starts
/// (an opener an earlier message quotes opens none). Kept once per table and start
/// ([`thought_read_alone`]).
fn read_for_the_thought(name: &str) -> Option<Arc<Format>> {
    let table = thought_alone(name)?;
    let inside = BEGINS_INSIDE
        .iter()
        .any(|legacy| is_named(Some(name), legacy));
    let starts = if inside {
        ThoughtStart::Inside
    } else {
        ThoughtStart::BySwitch
    };
    Some(thought_read_alone(table.shared(), starts))
}

/// Whether `names`, one source's, select nothing (no name at all, or a reasoning name alone that no
/// table answers to, or that gives way, or `passthrough` and no other name), so that [`decision`]
/// passes them over for the next source: a worker labeled so is read by the registry's table, as
/// an unlabeled one is, without what its `passthrough` leaves unread ([`Unread`]). Names that hold
/// a table the cards mark select it: [`decision`] reads it first.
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

/// What reads a model's responses under Symphony ([`decision`]).
pub(super) enum Decision {
    /// The response template's table, compiled when the request comes ([`Templates`]), and
    /// whether it reads without the calls a `passthrough` tool-call name leaves unread.
    Template(bool),
    /// A table, shared with every request and engine that reads with it: the registry's, or
    /// the one the names select, or the pair of two where the names give the calls and the
    /// thought apart ([`with_thought`]), or its kept variant without the calls a `passthrough`
    /// tool-call name leaves unread.
    Table(Arc<Format>),
}

/// The reader of `model`'s responses under Symphony: what the precedence gives ([`decided`]),
/// without the calls a `passthrough` tool-call name set for the model leaves unread ([`Unread`]).
/// `passthrough` keeps its meaning under a table: as the tool-call name it hands the calls on
/// unread, in the content as written, and the thought is read by the table the other names, the
/// next source or the registry give; beside `passthrough` as the reasoning name the whole output
/// is content, which is the plain table for any model. Alone as the reasoning name it changes
/// nothing here: the table reads the model whole, so what a request asks of the table (its
/// constraint, its whole turn's grammar, the decoder's special tokens) is answered as without
/// the name, but for a JSON answer, which takes no tag ([`stands_for_the_legacy_parsers`]),
/// and the assignment alone hands the thought on unread ([`thought_left_unread`]).
/// Beside a reasoning name in force that a table reads the thought alone for ([`thought_alone`]:
/// `deepseek_r1`, and `step3`, whose table answers to the tool-call name), a
/// `passthrough` tool-call name gives that name's table without its calls for every model: the
/// calls are handed on as written and the thought is read by the name. Every model has a
/// reader: one nothing else reads is read by the plain table ([`by_name_part`]).
pub(super) fn decision(names: &ModelNames<'_>, model: &str) -> Decision {
    let unread = Unread::of(names);
    if !unread.calls {
        return decided(names, model);
    }
    if unread.thought {
        return Decision::Table(Table::Plain.shared());
    }
    if let Some(format) = reasoning_in_force(names).and_then(read_for_the_thought) {
        return Decision::Table(format);
    }
    match decided(names, model) {
        Decision::Table(format) => Decision::Table(asked(format, true, false)),
        Decision::Template(_) => Decision::Template(true),
    }
}

/// The reader of `model`'s responses under Symphony, by the one precedence among the parser names
/// set for the model ([`ModelNames`]) and the registry: the names of the model's card (its
/// workers' labels), when they select anything; else the gateway's `--tool-call-parser` and
/// `--reasoning-parser`, when they select anything; else the registry's table, for a model it
/// knows (`symphony::formats::for_model`); else the table the reasoning name in force gives
/// ([`thought_named`]); else the table a part of the served name marks, the registry's table
/// for a configured alias the model is served under (`--model-alias`) or the plain table
/// ([`by_name_part`]). A reasoning name alone in the flags does not come
/// before the registry ([`flags_read_first`]): a table that answers to it reads only the models
/// the registry does not know, and one no table answers to selects nothing. A table the labels or
/// the flags select reads a model the registry gives the same table with the model's own turn
/// opener; another model, or one the registry does not know, replays from the table's own. A
/// reasoning name alone that gives way ([`gives_way`]: `kimi`) is passed over in either source,
/// as before its table came, and its table reads the model where neither source selects
/// anything and it is the reasoning name in force, the labels' before the flags'. Where the
/// legacy parsers chose the reader of the calls apart from the reader of the thought, one table
/// reads both as they did, the calls' table with the thought side of the other laid on it
/// ([`with_thought`]): under the tool-call names [`PYTHONIC`], [`STEP3`] and [`SARASHINA`]
/// ([`decided_by`]), under a reasoning name alone beside a part of the served name
/// ([`thought_named`]) and under a part of the served name ([`by_name_part`]).
/// The registry is asked once per path, as before the flags came
/// apart: the path that reaches the aliases reads what the start recorded of them. Ahead of every
/// name stands the table the facts of the model's cards mark
/// (`symphony::formats::table_for_card`), when they mark one: it reads the model whatever the
/// labels and the flags name, with the model's own turn opener where the registry gives the model
/// the same table. A `passthrough` name names no reader here ([`selection`]); what it leaves
/// unread is [`Unread`]'s.
fn decided(names: &ModelNames<'_>, model: &str) -> Decision {
    // The table the facts of the model's cards mark reads the model ahead of every name, the
    // registry's own format of it where the registry gives `model` the same table, as a
    // name's table is taken ([`decided_by`]).
    if let Some(table) = names.labels.table {
        return Decision::Table(format_of(table, model));
    }
    if let Some(decided) = named(names, model) {
        return decided;
    }
    match for_model_shared(model) {
        Some(format) => Decision::Table(format),
        // The registry does not know the model: a table a reasoning name alone in the flags
        // selects reads it, from the table's own opener.
        None => match selection(names.flags) {
            Selection::Template => Decision::Template(false),
            Selection::Table(table) => Decision::Table(table.shared()),
            Selection::Legacy => Decision::Table(unanswered(names.flags, names, model)),
            Selection::Nothing => Decision::Table(
                thought_named(names, model).unwrap_or_else(|| by_name_part(names, model)),
            ),
        },
    }
}

/// What the names decide for `model` ahead of the registry ([`decision`]): the labels', else the
/// flags' where they read first ([`flags_read_first`]); `None` when neither selects anything,
/// which leaves the decision to the registry.
fn named(names: &ModelNames<'_>, model: &str) -> Option<Decision> {
    if let Some(decided) = decided_by(&names.labels, names, model) {
        return Some(decided);
    }
    if flags_read_first(names.flags) {
        return decided_by(names.flags, names, model);
    }
    None
}

/// Whether `model` itself marks the table [`decision`] reads it with: the facts of its cards
/// mark one, or no name of the labels or the flags decides ([`named`]) and the registry knows
/// the model by its name. `false` where a name decides, the name of the same table too, and
/// where the registry does not know the model's name, so that a name's table, the table of an
/// alias, the table a part of the name marks or the plain table reads it
/// ([`thought_named`], [`by_name_part`]). Request building asks it for a table that names stop
/// tokens: the ids of the format's own encoding stand in only for a model that marks the table
/// (`helpers::table_stop_ids`).
pub(crate) fn marked_by_the_model(names: &ModelNames<'_>, model: &str) -> bool {
    names.labels.table.is_some() || (named(names, model).is_none() && table_for(model).is_some())
}

/// The table that reads a model nothing else reads ([`decided`]: the registry does not know the
/// served name, and no name names a reader or the reasoning name in force is one no table
/// knows), from the table's own opener: the table a part of the name marks
/// (`symphony::formats::table_for_name_part`: the legacy parsers' name rules as marks of the
/// rows, asked last). A part that marks a table whole reads the calls by it and the thought by
/// the table a part of the name marks for its thought ([`with_thought`]), as the legacy
/// tool-call rule and the legacy reasoning rule of the name read the two apart; a part that
/// marks a table for the thought alone reads without its calls, as the legacy reasoning parser
/// of that rule read the thought and nothing read a call. Where no part marks a row, the
/// registry's table for an alias the model is served under reads the model ([`by_alias`]); with
/// no such alias, [`SARASHINA`]'s table reads the calls where the longest part marks no row,
/// and the plain table reads a name no part of which marks anything: its whole output is
/// content.
fn by_name_part(names: &ModelNames<'_>, model: &str) -> Arc<Format> {
    let aliased = || by_alias(names, model).map(|(_, format, _)| Arc::clone(format));
    let calls = match table_for_name_part(model) {
        Some(NamePart::Whole(table)) => table.shared(),
        Some(NamePart::Thought(table)) => return asked(table.shared(), true, false),
        Some(NamePart::NoRow) => match aliased() {
            Some(format) => return format,
            None => Arc::clone(&SARASHINA_TABLE),
        },
        None => return aliased().unwrap_or_else(|| Table::Plain.shared()),
    };
    with_thought(calls, thought_table_for_name_part(model))
}

/// The table the reasoning name in force gives a model nothing else reads ([`decided`]: both
/// sources select nothing and the registry does not know `model`). The name in force is the
/// labels' before the flags', as the legacy parsers take it. One that gives way ([`gives_way`])
/// reads with its table, whole. One a table reads the thought for ([`thought_alone`]:
/// `deepseek_r1`, `qwen3_thinking`, `base`, `glm45`, `nano_v3`, and `step3`, whose table
/// answers to the tool-call name) reads the thought with the name's own table: without its calls where the served name holds no part, or one that marks a
/// table for the thought alone (`symphony::formats::table_for_name_part`), so the calls are
/// handed on unread, in the content as written; laid on the table that reads the calls
/// ([`paired`]) where a part of the served name marks a table whole, or where its longest part
/// marks no row ([`SARASHINA`]'s table), as the legacy tool-call rule of that part read the
/// calls beside the named reasoning parser. `None` for any other name, and for none.
fn thought_named(names: &ModelNames<'_>, model: &str) -> Option<Arc<Format>> {
    let name = reader_named(names.labels.reasoning.as_deref())
        .or_else(|| reader_named(names.flags.reasoning.as_deref()))?;
    if gives_way(name) {
        return answering_to(name).map(Table::shared);
    }
    let table = thought_alone(name)?;
    Some(match table_for_name_part(model) {
        Some(NamePart::Whole(calls)) => paired(calls.shared(), table),
        Some(NamePart::NoRow) => paired(Arc::clone(&SARASHINA_TABLE), table),
        Some(NamePart::Thought(_)) | None => read_for_the_thought(name)?,
    })
}

/// What one source's names selected while the legacy parsers read under Symphony:
/// [`selection`], but for the names a table has read in those parsers' place since. A
/// tool-call name no table answered to selected the legacy parsers, [`PYTHONIC`] and
/// [`STEP3`] among them (their aliases came with the tables that took the place), and so did
/// `passthrough`, as the tool-call name or alone as the reasoning name.
fn selected_under_the_legacy_parsers(names: &Names) -> Selection {
    if names_template(names) {
        return Selection::Template;
    }
    let tool = names.tool.as_deref();
    let reasoning = names.reasoning.as_deref();
    let answered = tool
        .or(reasoning)
        .filter(|name| !is_named(Some(name), PYTHONIC) && !is_named(Some(name), STEP3))
        .and_then(answering_to);
    match answered {
        Some(_) if tool.is_none() && reasoning.is_some_and(gives_way) => Selection::Nothing,
        Some(table) => Selection::Table(table),
        None if tool.is_none() && !is_passthrough(reasoning) => Selection::Nothing,
        None => Selection::Legacy,
    }
}

/// Whether a table reads `model` under `names` in the place of the legacy parsers: the cells
/// in which those parsers read under Symphony, by the precedence of [`decided`] over what the
/// names selected then ([`selected_under_the_legacy_parsers`]). A source that selected them,
/// the labels before the flags; else, where neither source selected anything and the
/// registry does not know `model`, a reasoning name in force that does not give way, or no
/// reasoning name and no alias the model is served under with a table ([`by_alias`]). Never
/// a model whose cards mark a table. No table gave a JSON answer a tag in these cells, and
/// preparation gives such an answer none where the table that reads writes the answer where
/// its output starts (`stages::reading::prepare`): it asks for that answer alone, by the
/// names and, of the format that reads, by where it writes its answer.
pub(crate) fn stands_for_the_legacy_parsers(names: &ModelNames<'_>, model: &str) -> bool {
    if names.labels.table.is_some() {
        return false;
    }
    let labels = selected_under_the_legacy_parsers(&names.labels);
    if !matches!(labels, Selection::Nothing) {
        return matches!(labels, Selection::Legacy);
    }
    match selected_under_the_legacy_parsers(names.flags) {
        Selection::Legacy => true,
        Selection::Template | Selection::Table(_) => false,
        Selection::Nothing if table_for(model).is_some() => false,
        Selection::Nothing => match reasoning_in_force(names) {
            Some(name) => !(gives_way(name) && answering_to(name).is_some()),
            None => by_alias(names, model).is_none(),
        },
    }
}

/// What one source's names decide for `model` ahead of the registry ([`decision`]): the response
/// template, or a table, the registry's own format of it where the registry gives `model` the
/// same table, so the model keeps its own turn opener; `None` when they select nothing, which
/// leaves the decision to the next source. Under the tool-call names [`PYTHONIC`] and [`STEP3`]
/// the table reads the calls and the thought is read as the reasoning side names it among all
/// the names set for the model, `names` ([`thought_table`], [`with_thought`]): the legacy
/// parsers read the two apart under these names.
fn decided_by(source: &Names, names: &ModelNames<'_>, model: &str) -> Option<Decision> {
    let tool = source.tool.as_deref();
    Some(match selection(source) {
        Selection::Nothing => return None,
        Selection::Template => Decision::Template(false),
        Selection::Legacy => Decision::Table(unanswered(source, names, model)),
        Selection::Table(table) if is_named(tool, PYTHONIC) || is_named(tool, STEP3) => {
            Decision::Table(with_thought(
                format_of(table, model),
                thought_table(names, model),
            ))
        }
        Selection::Table(table) => Decision::Table(format_of(table, model)),
    })
}

/// The table for a legacy tool-call name of `source` that no table of the registry answers to
/// ([`Selection::Legacy`]): under [`SARASHINA`] its own table reads the calls and the thought is
/// read as the reasoning side names it ([`thought_table`], [`with_thought`]); any other such
/// name names no reader, and the plain table reads the model: its whole output is content.
fn unanswered(source: &Names, names: &ModelNames<'_>, model: &str) -> Arc<Format> {
    if is_named(source.tool.as_deref(), SARASHINA) {
        with_thought(Arc::clone(&SARASHINA_TABLE), thought_table(names, model))
    } else {
        Table::Plain.shared()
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

/// Whether the gateway's flags decide ahead of the registry ([`decision`]): they do unless they
/// select a table through a reasoning name alone. That name is the usual engine flag of a whole
/// family (`--reasoning-parser qwen3` for every Qwen 3 model), and its table need not read the call
/// syntax the registry reads the model with (the JSON calls of `qwen3` for a model the registry
/// reads with the tagged calls of `qwen3_tagged`), so the registry reads a model it knows, as it
/// does where a reasoning name alone that no table answers to selects nothing. A worker's labels
/// are not asked this: a reasoning name alone in them names the table for their one model. A
/// `passthrough` tool-call name is a tool-call name set: beside it the flags decide, and the
/// reasoning name's table reads the thought of every model, without its calls ([`Unread`]).
pub(crate) fn flags_read_first(flags: &Names) -> bool {
    flags.tool.is_some() || !matches!(selection(flags), Selection::Table(_))
}

/// What reads a model's responses under a parser ([`reading`]). Preparation reads it once per
/// request and keeps it (`ProcessingState::reading`) for the readers after it: the replay, the
/// constraint, the decoder's special tokens, the assignment.
#[derive(Clone)]
pub(crate) enum Reading {
    /// A table, and whether it is the response template's, compiled for the model: a constraint
    /// is compiled against it, and a worker may take its whole turn's grammar. The template's
    /// table without the calls a `passthrough` tool-call name leaves unread is not held to
    /// that: the variant has no tag for a forced call, so what a request asks of it is left to
    /// the older registry as under a registry table with no tag, and the call is written under
    /// its JSON schema.
    Table(Arc<Format>, bool),
    /// The legacy parsers, by the gateway's choice: `--parser legacy`, or the request's header.
    Legacy,
}

/// Whether the `legacy` choice gives a model to the legacy parsers: it does, except for a model
/// whose cards mark a table. One rule for what reads a request ([`reading`]) and for the table
/// whose series a registration publishes (`workflow::steps::local::check_local_worker`).
pub(crate) fn legacy_choice_reads(parser: ParserChoice, names: &ModelNames<'_>) -> bool {
    parser != ParserChoice::Symphony && names.labels.table.is_none()
}

/// What reads `model`'s responses under `parser`. Under `legacy` the legacy parsers, except for a
/// model whose cards mark a table (`symphony::formats::table_for_card`): no legacy parser reads
/// such a model's format, so its table reads it under either choice. Else what [`decision`]
/// gives, the response template's table compiled for the model (an error when the model has none
/// that compiles, which refuses the request, since the names ask for what the model cannot
/// give), or another table.
pub(crate) fn reading(
    parser: ParserChoice,
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
) -> Result<Reading, SymphonyError> {
    // The table the facts of the model's cards mark stands ahead of the choice as it stands
    // ahead of every name ([`decision`]): the legacy parsers would hand the model's thought
    // and calls on as content.
    if legacy_choice_reads(parser, names) {
        return Ok(Reading::Legacy);
    }
    Ok(match decision(names, model) {
        Decision::Template(without_calls) => Reading::Table(
            asked(
                templates.format(model).map_err(SymphonyError::Template)?,
                without_calls,
                false,
            ),
            !without_calls,
        ),
        Decision::Table(format) => Reading::Table(format, false),
    })
}

/// The table that reads `model`'s responses under `parser`, if one does ([`reading`]), and whether
/// it is the response template's. `None` when the legacy parsers read the response, by the
/// `legacy` choice.
pub(super) fn table_reading(
    parser: ParserChoice,
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
) -> Result<Option<(Arc<Format>, bool)>, SymphonyError> {
    Ok(match reading(parser, names, model, templates)? {
        Reading::Table(format, compiled) => Some((format, compiled)),
        Reading::Legacy => None,
    })
}

/// The table that reads `model`'s responses under `parser`, if one does: the response template's,
/// the registry's, or the one the parser names select, by the precedence [`decision`] states; `None`
/// when the legacy parsers read the response ([`reading`]). What a request asks of the
/// channels takes a variant of the table ([`assign_for`](super::reader::assign_for)). Preparation
/// decides through [`reading`] once and carries the decision; the `auto` tag decides with this
/// predicate for the selected worker. The table comes shared, built once for every request and
/// engine that reads with it; a variant is a copy.
pub(crate) fn reads(
    parser: ParserChoice,
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
) -> Result<Option<Arc<Format>>, SymphonyError> {
    table_reading(parser, names, model, templates).map(|read| read.map(|(format, _)| format))
}

/// The `table` label under which Symphony counts `model`'s outputs ([`telemetry`]): the table
/// [`decision`] gives for the names set for the model, or the response template's name for a
/// model read through its template. Asked at the model's
/// first registration, so the table's series exist at zero before its first output
/// (`workflow::steps::local::check_local_worker`).
pub(crate) fn table_label_read(names: &ModelNames<'_>, model: &str) -> &'static str {
    match decision(names, model) {
        Decision::Template(_) => telemetry::TEMPLATE,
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

/// The served models an alias reads, sorted by served name, read once at the start: for each
/// served name among `aliases` (`--model-alias`, the alias and the name it is served under) that
/// the registry does not know and neither legacy registry detects a parser for, the registry's
/// table for the first of its aliases the registry knows, in their sorted order. A served name a
/// legacy registry detects a parser for gets no record, whatever table an alias of it names:
/// the parts of its own name say what reads it ([`by_name_part`]); an absent registry detects
/// nothing. The context
/// that asked keeps the record and hands it on with the names of a model ([`ModelNames`]), and
/// [`decision`] reads it where no name set for the model names a reader: a request asks neither the aliases
/// nor the legacy registries, and one context reads nothing another recorded.
pub(crate) fn read_by_alias<'a>(
    aliases: impl IntoIterator<Item = (&'a str, &'a str)>,
    tools: Option<&tool_parser::ParserFactory>,
    reasoning: Option<&reasoning_parser::ParserFactory>,
) -> Vec<ByAlias> {
    let mut of_served: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (alias, served) in aliases {
        of_served.entry(served).or_default().push(alias);
    }
    // The map hands out the served names in their order, so the record is sorted by them.
    let mut by_alias = Vec::new();
    for (served, mut aliases) in of_served {
        let read_by_its_name = table_for(served).is_some()
            || tools.is_some_and(|tools| tools.registry().has_parser_for_model(served))
            || reasoning.is_some_and(|reasoning| reasoning.registry().has_parser_for_model(served));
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
/// aliases, none reads the model, or a `passthrough` name is set, under which the alias's table
/// reads what the name leaves it and registration says nothing of it. Registration says the first
/// once per model, and warns where
/// a later one names another table (`workflow::steps::local::check_local_worker`).
pub(crate) fn tables_by_alias(names: &ModelNames<'_>, model: &str) -> Vec<(String, Table)> {
    if names.labels != Names::default() || *names.flags != Names::default() {
        return Vec::new();
    }
    by_alias(names, model).map_or_else(Vec::new, |(_, _, tables)| tables.clone())
}

/// Whether the parser names set for a model (the flags, or one worker's labels) are names the
/// gateway reads with under `parser`: a legacy parser's, or, with Symphony on, a table's or
/// [`TEMPLATE_PARSER`]. `tools` and `reasoning` are the legacy registries; a name whose registry
/// is absent is not checked (its parsers are unused in that configuration). A name no legacy
/// parser of its own kind has that a table answers to (the table's own name, a launcher's name
/// for a family whose table has no older parser, or a legacy parser's name of the other kind),
/// and [`TEMPLATE_PARSER`], bind the other name to the same table or to nothing: the two names
/// are one selection. A legacy parser's name a table answers to is the legacy name it is in
/// its own kind, and selects its table in the other. The error says what is wrong with which
/// name, for the startup or registration failure.
pub(crate) fn check_names(
    parser: ParserChoice,
    names: &Names,
    tools: Option<&tool_parser::ParserFactory>,
    reasoning: Option<&reasoning_parser::ParserFactory>,
) -> Result<(), SymphonyError> {
    checked_names(parser, names, tools, reasoning).map_err(SymphonyError::Name)
}

/// [`check_names`], with what is wrong with which name as the text.
fn checked_names(
    parser: ParserChoice,
    names: &Names,
    tools: Option<&tool_parser::ParserFactory>,
    reasoning: Option<&reasoning_parser::ParserFactory>,
) -> Result<(), String> {
    let symphony = parser == ParserChoice::Symphony;
    // Whether a kind's legacy registry has the name; an absent registry checks nothing, so
    // every name is its kind's there.
    let legacy_tool = |name: &str| tools.is_none_or(|factory| factory.has_parser(name));
    let legacy_reasoning =
        |name: &str| reasoning.is_none_or(|factory| factory.registry().has_parser(name));
    let kinds = [
        (
            "tool-call",
            names.tool.as_deref(),
            &legacy_tool as &dyn Fn(&str) -> bool,
            names.reasoning.as_deref(),
        ),
        (
            "reasoning",
            names.reasoning.as_deref(),
            &legacy_reasoning as &dyn Fn(&str) -> bool,
            names.tool.as_deref(),
        ),
    ];
    for (kind, name, legacy, other) in kinds {
        let Some(name) = name else {
            continue;
        };
        if is_named(Some(name), TEMPLATE_PARSER) {
            if !symphony {
                return Err(format!(
                    "unknown {kind} parser '{name}': the model's response template, which \
                     --parser symphony reads with"
                ));
            }
            if let Some(other) = other.filter(|other| !is_named(Some(other), TEMPLATE_PARSER)) {
                return Err(format!(
                    "{kind} parser '{name}' reads with the model's response template, so the \
                     other parser must name '{TEMPLATE_PARSER}' or nothing, not '{other}'"
                ));
            }
            continue;
        }
        if legacy(name) {
            continue;
        }
        // The table a name selects when no legacy parser of its kind has it: the table named
        // so, else the one that answers to it, a legacy parser's name of the other kind among
        // them, unless its own kind's registry has the name spelled its way (a table answers
        // in any case, the registries in theirs).
        let table = Table::named(name).or_else(|| {
            let spelled = name.trim().to_ascii_lowercase();
            (!legacy(&spelled)).then(|| answering_to(name)).flatten()
        });
        match (symphony, table) {
            (true, Some(selected)) => {
                if let Some(other) = other {
                    if answering_to(other) != Some(selected) {
                        return Err(format!(
                            "{kind} parser '{name}' selects the Symphony table '{}' and is no \
                             legacy {kind} parser's name, so the other parser must name the \
                             same table or nothing, not '{other}'",
                            selected.name()
                        ));
                    }
                }
            }
            (true, None) => {
                return Err(format!(
                    "unknown {kind} parser '{name}': neither a legacy {kind} parser nor a \
                     Symphony table"
                ));
            }
            (false, Some(selected)) => {
                return Err(format!(
                    "unknown {kind} parser '{name}': the Symphony table '{}', which --parser \
                     symphony reads with",
                    selected.name()
                ));
            }
            (false, None) => return Err(format!("unknown {kind} parser '{name}'")),
        }
    }
    Ok(())
}

/// Whether the rendered `prompt` leaves the model inside its thought as the table reads it: the
/// table's replay of the prompt ([`Format::reasoning_open`]), which starts a turn the prompt leaves
/// unopened inside the thought where the template writes no opener (DeepSeek's after a system
/// message a latest reminder follows, or the checkpoint's own encoder file's after any system
/// message). The grammar built for the request takes it OR'd with the request's
/// thinking switch, so the tag and the engine read the prompt the same way: a JSON answer the
/// switch would place at the first token follows the thought's close instead of streaming as
/// reasoning. A prompt that closed the thought itself overrules the switch
/// ([`PromptThought::or_switch`]). `None` when no table reads the response, leaving the switch's
/// answer as it was; where a table reads, no legacy parser is built to be asked about the prompt:
/// the table's replay answers, alone for the family whose legacy rule set the switch aside
/// ([`PromptThought::alone`]).
pub(crate) fn reasoning_open(
    parser: ParserChoice,
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
    prompt: &str,
) -> Option<PromptThought> {
    match reading(parser, names, model, templates) {
        // No tag is built from this replay, so the answer's state is not asked.
        Ok(read) => reasoning_open_for(&read, prompt, false),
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
) -> Option<PromptThought> {
    match read {
        // The registry's Gemma 4 table carries the rule; a Gemma 4 model read through its own
        // response template (a table named for the template) is left to the switch beside the
        // replay, as every other table is: telling that model apart would take the legacy
        // registry's pattern match, which it offers only by building the parser, and no Gemma 4
        // tokenizer ships a response template today.
        // A pair takes the rule with the thought laid on it: it goes with the thought read.
        Reading::Table(format, _) => {
            // The prompt ends in one state, so one replay says the thought and the answer; a
            // request that does not ask about the answer asks the thought alone, as before.
            let inside = if answer_asked {
                format.left_inside(prompt)
            } else {
                format.reasoning_open(prompt).then_some(Emits::Reasoning)
            };
            Some(PromptThought {
                open: inside == Some(Emits::Reasoning),
                closed: format.thought_closed(prompt),
                alone: format.thought_is_by_prompt_alone(),
                answer_opened: inside == Some(Emits::Content),
                begun: false,
            })
        }
        Reading::Legacy => None,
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
    /// The replay decides alone, without the request's thinking switch: Gemma 4 prefills an open
    /// thought channel only after a tool response, so thinking enabled on a new turn says nothing
    /// about the prompt. The rule its legacy reasoning parser applied in place of the switch,
    /// kept here without building one.
    pub alone: bool,
    /// The prompt opened the answer itself and leaves the model inside it (a template that writes
    /// the opener of the answer's region, thinking switched off: [`Format::answer_opened`]): the
    /// model is past the thought whatever the request's thinking switch says, and a JSON answer
    /// owes the schema and the answer's end alone, from the first token, where a call the
    /// request owes starts inside that answer. Asked only for a request whose answer the
    /// table's tag holds to a JSON schema or that owes a call ([`reasoning_open_for`]); `false`
    /// for every other request, which keeps the switch's answer.
    pub answer_opened: bool,
    /// The decision preparation took over this replay and the request's thinking switch
    /// ([`Self::or_switch`]): the output begins inside the thought. Request building's
    /// assignment hands it to the table's own question of where its reader starts
    /// (`Format::seed`), which asks it for a table that begins by the switch alone
    /// ([`ThoughtStart::BySwitch`]). `false` until preparation decides ([`Self::decided`]).
    pub begun: bool,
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

    /// The replay with the decision taken over it (`begun`: [`Self::or_switch`]'s answer for
    /// the request), kept for the assignment ([`Self::begun`]).
    #[must_use]
    pub fn decided(self, begun: bool) -> Self {
        Self { begun, ..self }
    }
}

/// [`keeps_special_tokens_for`] over the table decision read here ([`reading`]; `None` when it
/// errs), as the tests ask it.
#[cfg(test)]
pub(crate) fn keeps_special_tokens(
    parser: ParserChoice,
    names: &ModelNames<'_>,
    model: &str,
    templates: &Templates,
    tokenizer: &Arc<dyn Tokenizer>,
) -> Option<bool> {
    match reading(parser, names, model, templates) {
        Ok(read) => keeps_special_tokens_for(&read, model, templates, tokenizer),
        Err(_) => None,
    }
}

/// Whether the table that reads `model`'s responses (`read`, the table decision, which preparation
/// reads once for the request, `regular::stages::reading::prepare`) needs the vocabulary's special
/// tokens kept in the decoded output: one of its markers is, or holds, a token the stop decoder
/// would drop with `skip_special_tokens` (Muse Spark's `<|message|>` and `<|eom|>`, Kimi K3's
/// `<|open|>` and `<|sep|>`). A legacy reasoning parser says so of itself
/// (`requires_special_tokens`); a table says nothing, so the gateway asks the tokenizer: a marker
/// whose tokens decode to its text with the special tokens kept and to something else with them
/// dropped is such a marker. `false` when every marker survives the decoder either way (Qwen3's
/// `<think>` and `<tool_call>` are added tokens the decoder keeps), so a model the older rule
/// already serves is read as before. Asking the tokenizer encodes and decodes every marker, and the
/// answer depends on the tokenizer and the markers alone, so it is decided once per model and kept
/// with them ([`Templates::markers_hidden`]). `None` when no table reads the response: the legacy
/// parsers answer for themselves then, and where a table reads they are not built to be asked,
/// since the table's markers alone decide what its reader needs. The tests ask through
/// `keeps_special_tokens`, which reads the decision first.
pub(crate) fn keeps_special_tokens_for(
    read: &Reading,
    model: &str,
    templates: &Templates,
    tokenizer: &Arc<dyn Tokenizer>,
) -> Option<bool> {
    match read {
        Reading::Table(format, _) => {
            Some(templates.markers_hidden(model, format, tokenizer, || {
                markers_hidden_by_the_decoder(format, tokenizer.as_ref())
            }))
        }
        Reading::Legacy => None,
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
