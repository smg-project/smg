//! Which paths and choices of the policy spec's schema the cells use, held
//! against the known gaps file. A path is written as the schema nests it:
//! `[]` for a list's items, `{}` for a map's values, `{prefill}` for a map
//! key the schema names. A choice is a `const`, an enum value or an example,
//! written after its path: `sessions.{}.recovery = latest`. See `docs/coverage.md`.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt, fs,
    path::Path,
};

use anyhow::{ensure, Context, Result};
use serde::de::{self, DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};

use crate::cell::{Cell, Expectation, Loaded, Step, SPEC_FILE};

const SCHEMA: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../grand_central/policyspec.schema.json"
);
const KNOWN_GAPS: &str = "coverage-gaps.txt";
/// What reading a spec may build, at the gateway's figure: 80 bytes a byte of 128 KiB.
const SPEC_BUILT_BYTES: usize = 80 * 128 * 1024;
const CELLS_NAMED: usize = 3;

/// The cells that use each path and choice of the spec's schema and each
/// kind of the cell file, beside the lines of the known gaps file.
#[derive(Debug)]
pub struct Coverage {
    cells_by_path: BTreeMap<String, Vec<String>>,
    cells_by_kind: BTreeMap<String, Vec<String>>,
    known_gaps: Vec<String>,
}

impl Coverage {
    /// What `cells` use, held against the crate's schema and known gaps file.
    pub fn read(cells: &[Loaded]) -> Result<Self> {
        let schema = fs::read(SCHEMA).with_context(|| format!("reading {SCHEMA}"))?;
        let schema =
            serde_json::from_slice(&schema).with_context(|| format!("the schema {SCHEMA}"))?;
        let gaps = Path::new(env!("CARGO_MANIFEST_DIR")).join(KNOWN_GAPS);
        let gaps_text =
            fs::read_to_string(&gaps).with_context(|| format!("reading {}", gaps.display()))?;
        Self::of(&schema, &gaps_text, cells)
    }

    fn of(schema: &Value, gaps_text: &str, cells: &[Loaded]) -> Result<Self> {
        let no_definitions = Map::new();
        let definitions = schema.get("$defs").and_then(Value::as_object);
        let schema = inlined(schema, definitions.unwrap_or(&no_definitions), &[])?;
        let mut cells_by_path: BTreeMap<String, Vec<String>> = paths(&schema, Walk::Every)
            .into_iter()
            .map(|path| (path, Vec::new()))
            .collect();
        let mut cells_by_kind: BTreeMap<String, Vec<String>> = CELL_FILE_KINDS
            .iter()
            .map(|&kind| (kind.to_string(), Vec::new()))
            .collect();
        for cell in cells {
            let mut seen = BTreeSet::new();
            for (file, bytes) in accepted_specs(cell)? {
                let spec = read_spec(bytes)
                    .with_context(|| format!("the {file} of the cell {}", cell.name))?;
                seen.extend(paths(&schema, Walk::Value(&spec)));
            }
            for path in seen {
                cells_by_path
                    .entry(path)
                    .or_default()
                    .push(cell.name.clone());
            }
            for kind in kinds_of(&cell.cell) {
                cells_by_kind
                    .get_mut(kind)
                    .with_context(|| format!("no coverage row for `{kind}`"))?
                    .push(cell.name.clone());
            }
        }
        let known_gaps = gaps_text.lines().map(str::to_string).collect();
        Ok(Self {
            cells_by_path,
            cells_by_kind,
            known_gaps,
        })
    }

    /// Each path and choice, then each cell file kind, with how many cells
    /// use it and the first of them.
    pub fn tables(&self) -> String {
        let paths = self
            .cells_by_path
            .iter()
            .map(|(path, cells)| (path.as_str(), cells.as_slice()));
        let kinds = self
            .cells_by_kind
            .iter()
            .map(|(kind, cells)| (kind.as_str(), cells.as_slice()));
        format!(
            "{}\n{}",
            table("spec path or choice", paths),
            table("cell file kind", kinds)
        )
    }

    /// Where the known gaps file is not exactly the paths and choices that
    /// no cell uses, one line each.
    pub fn findings(&self) -> Vec<String> {
        let mut findings = Vec::new();
        let gaps: BTreeSet<&str> = self.known_gaps.iter().map(String::as_str).collect();
        for (path, cells) in &self.cells_by_path {
            let listed = gaps.contains(path.as_str());
            if cells.is_empty() && !listed {
                findings.push(format!(
                    "no cell uses `{path}`, and {KNOWN_GAPS} does not list it"
                ));
            } else if !cells.is_empty() && listed {
                findings.push(format!(
                    "{KNOWN_GAPS} lists `{path}`, which cells use now ({}): remove the line",
                    first_of(cells)
                ));
            }
        }
        let stale = gaps
            .iter()
            .filter(|gap| !self.cells_by_path.contains_key(**gap));
        findings.extend(stale.map(|gap| {
            format!("{KNOWN_GAPS} lists `{gap}`, which is no path or choice of the schema")
        }));
        let neighbours = self.known_gaps.iter().zip(self.known_gaps.iter().skip(1));
        for (before, after) in neighbours.filter(|(before, after)| before >= after) {
            findings.push(format!(
                "{KNOWN_GAPS} lists `{after}` after `{before}`: each line stands once, in sorted order"
            ));
        }
        findings
    }

    pub fn totals(&self) -> String {
        let covered = self
            .cells_by_path
            .values()
            .filter(|cells| !cells.is_empty())
            .count();
        format!(
            "coverage: {covered} of {} spec paths, {} known gaps",
            self.cells_by_path.len(),
            self.known_gaps.len()
        )
    }
}

fn accepted_specs(cell: &Loaded) -> Result<Vec<(&str, &[u8])>> {
    let mut files = vec![(SPEC_FILE, cell.spec_text.as_slice())];
    let mut seen = BTreeSet::from([SPEC_FILE]);
    for step in &cell.cell.script {
        let Step::Spec(change) = step else { continue };
        if change.refused || !seen.insert(change.file.as_str()) {
            continue;
        }
        let bytes = cell.specs.get(&change.file).with_context(|| {
            format!(
                "the `{}` of the cell {} was not loaded",
                change.file, cell.name
            )
        })?;
        files.push((change.file.as_str(), bytes.as_slice()));
    }
    Ok(files)
}

fn read_spec(bytes: &[u8]) -> Result<Value> {
    let yaml = serde_yaml::Deserializer::from_slice(bytes);
    let mut left = SPEC_BUILT_BYTES;
    Ok(SpecValue(&mut left).deserialize(yaml)?)
}

/// A spec's YAML read into the JSON values it writes, within the bytes left
/// to build. A key is the text written, so `1` and `0x10` are keys of those
/// characters. What one JSON value cannot hold, a key written twice or a
/// number JSON does not write, is refused. The gateway's other refusals, its
/// bounds and its tags, are not repeated: the cell's run hands the gateway
/// these bytes, and a refusal fails that run.
struct SpecValue<'a>(&'a mut usize);

impl SpecValue<'_> {
    fn hold<E: de::Error>(&mut self, bytes: usize) -> Result<(), E> {
        *self.0 = self.0.checked_sub(bytes).ok_or_else(|| {
            E::custom(format_args!(
                "the spec builds more than {SPEC_BUILT_BYTES} bytes: an alias reads as its anchor's value at each use"
            ))
        })?;
        Ok(())
    }
}

impl<'de> DeserializeSeed<'de> for SpecValue<'_> {
    type Value = Value;

    fn deserialize<D: Deserializer<'de>>(mut self, deserializer: D) -> Result<Value, D::Error> {
        self.hold(size_of::<Value>())?;
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for SpecValue<'_> {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a value JSON writes")
    }

    fn visit_bool<E: de::Error>(self, value: bool) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_i64<E: de::Error>(self, value: i64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    fn visit_u64<E: de::Error>(self, value: u64) -> Result<Value, E> {
        Ok(Value::from(value))
    }

    /// A whole number past 64 bits reads as a fraction, as the gateway reads it.
    fn visit_i128<E: de::Error>(self, value: i128) -> Result<Value, E> {
        self.visit_f64(value as f64)
    }

    fn visit_u128<E: de::Error>(self, value: u128) -> Result<Value, E> {
        self.visit_f64(value as f64)
    }

    fn visit_f64<E: de::Error>(self, value: f64) -> Result<Value, E> {
        Number::from_f64(value)
            .map(Value::Number)
            .ok_or_else(|| E::custom(format_args!("the number {value} is none JSON writes")))
    }

    fn visit_str<E: de::Error>(mut self, text: &str) -> Result<Value, E> {
        self.hold(text.len())?;
        Ok(Value::from(text))
    }

    fn visit_unit<E: de::Error>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Value, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element_seed(SpecValue(&mut *self.0))? {
            items.push(item);
        }
        Ok(Value::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(mut self, mut map: A) -> Result<Value, A::Error> {
        let mut fields = Map::new();
        while let Some(key) = map.next_key::<String>()? {
            self.hold(size_of::<String>() + key.len())?;
            if fields.contains_key(&key) {
                let refusal = format_args!("the key `{key}` is written twice");
                return Err(de::Error::custom(refusal));
            }
            fields.insert(key, map.next_value_seed(SpecValue(&mut *self.0))?);
        }
        Ok(Value::Object(fields))
    }
}

/// A new step or expectation needs a row even before a cell uses it.
macro_rules! cell_file_kinds {
    (
        script { $($step:pat => $step_kind:literal,)+ }
        expect { $($expectation:pat => $expect_kind:literal,)+ }
    ) => {
        const CELL_FILE_KINDS: &[&str] = &[
            $(concat!("script[].", $step_kind),)+
            $(concat!("expect[].", $expect_kind),)+
        ];

        fn kinds_of(cell: &Cell) -> BTreeSet<&'static str> {
            let steps = cell.script.iter().map(|step| match step {
                $($step => {
                    debug_assert_eq!(step.word(), $step_kind);
                    concat!("script[].", $step_kind)
                },)+
            });
            let expectations = cell.expect.iter().map(|entry| match &entry.expectation {
                $($expectation => {
                    debug_assert_eq!(entry.word(), $expect_kind);
                    concat!("expect[].", $expect_kind)
                },)+
            });
            steps.chain(expectations).collect()
        }
    };
}

cell_file_kinds! {
    script {
        Step::Send(_) => "send",
        Step::Wait(_) => "wait",
        Step::Until(_) => "until",
        Step::StateLoad(_) => "state_load",
        Step::Mark(_) => "mark",
        Step::Join(_) => "join",
        Step::Leave(_) => "leave",
        Step::Restart(_) => "restart",
        Step::Pause(_) => "pause",
        Step::Resume(_) => "resume",
        Step::Kill(_) => "kill",
        Step::Health(_) => "health",
        Step::Reports(_) => "reports",
        Step::Spec(_) => "spec",
        Step::Load(_) => "load",
        Step::LoadRate(_) => "load_rate",
        Step::EndLoad(_) => "end_load",
        Step::Together(_) => "together",
    }
    expect {
        Expectation::Answers(_) => "answers",
        Expectation::Received(_) => "received",
        Expectation::Peak(_) => "peak",
        Expectation::Metric(_) => "metric",
    }
}

fn table<'a>(heading: &str, rows: impl Iterator<Item = (&'a str, &'a [String])> + Clone) -> String {
    let width = rows
        .clone()
        .map(|(name, _)| name.len())
        .fold(heading.len(), usize::max);
    let mut text = format!("cells  {heading:<width$}  first cells\n");
    for (name, cells) in rows {
        let row = format!("{:>5}  {name:<width$}  {}", cells.len(), first_of(cells));
        text.push_str(row.trim_end());
        text.push('\n');
    }
    text
}

fn first_of(cells: &[String]) -> String {
    let named = cells.iter().take(CELLS_NAMED).map(String::as_str);
    let named = named.collect::<Vec<_>>().join(", ");
    match cells.len().saturating_sub(CELLS_NAMED) {
        0 => named,
        more => format!("{named} and {more} more"),
    }
}

fn inlined(schema: &Value, definitions: &Map<String, Value>, within: &[&str]) -> Result<Value> {
    match schema {
        Value::Object(fields) => {
            if let Some(reference) = fields.get("$ref") {
                let name = reference
                    .as_str()
                    .and_then(|text| text.strip_prefix("#/$defs/"));
                let definition = name.and_then(|name| definitions.get_key_value(name));
                let (name, definition) = definition.with_context(|| {
                    format!("the schema's `$ref` {reference} names no definition")
                })?;
                let name = name.as_str();
                ensure!(
                    !within.contains(&name),
                    "the schema's `$ref` {reference} stands inside the definition it names: a recursive schema has no finite set of paths"
                );
                return inlined(definition, definitions, &[within, &[name]].concat());
            }
            fields
                .iter()
                .filter(|(key, _)| key.as_str() != "$defs")
                .map(|(key, field)| Ok((key.clone(), inlined(field, definitions, within)?)))
                .collect::<Result<Map<String, Value>>>()
                .map(Value::Object)
        }
        Value::Array(items) => items
            .iter()
            .map(|item| inlined(item, definitions, within))
            .collect::<Result<Vec<Value>>>()
            .map(Value::Array),
        other => Ok(other.clone()),
    }
}

/// A walk of the schema: over every path it states, or over the paths that
/// one value of a spec writes.
#[derive(Debug, Clone, Copy)]
enum Walk<'a> {
    Every,
    Value(&'a Value),
}

impl Walk<'_> {
    fn takes(self, choice: &Value) -> bool {
        match self {
            Self::Every => true,
            Self::Value(value) => value == choice,
        }
    }

    fn enters(self, branch: &Value) -> bool {
        match self {
            Self::Every => true,
            Self::Value(value) => fits(branch, value),
        }
    }

    fn field(self, key: &str) -> Option<Self> {
        match self {
            Self::Every => Some(Self::Every),
            Self::Value(value) => value.get(key).map(Self::Value),
        }
    }

    fn map_values(self) -> Vec<Self> {
        match self {
            Self::Every => vec![Self::Every],
            Self::Value(value) => value
                .as_object()
                .into_iter()
                .flat_map(Map::values)
                .map(Self::Value)
                .collect(),
        }
    }

    fn items(self) -> Vec<Self> {
        match self {
            Self::Every => vec![Self::Every],
            Self::Value(value) => value
                .as_array()
                .into_iter()
                .flatten()
                .map(Self::Value)
                .collect(),
        }
    }
}

/// The paths and choices that `walk` reaches in `schema`, a schema whose
/// `$ref`s are inlined.
fn paths(schema: &Value, walk: Walk<'_>) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    visit(schema, walk, "", &mut found);
    found
}

fn visit(schema: &Value, walk: Walk<'_>, path: &str, found: &mut BTreeSet<String>) {
    for choice in named(schema).filter(|choice| walk.takes(choice)) {
        let text = choice
            .as_str()
            .map_or_else(|| choice.to_string(), str::to_string);
        found.insert(format!("{path} = {text}"));
    }
    for branch in listed(schema, "/anyOf").chain(listed(schema, "/oneOf")) {
        if walk.enters(branch) {
            visit(branch, walk, path, found);
        }
    }
    let properties = schema.get("properties").and_then(Value::as_object);
    for (key, property) in properties.into_iter().flatten() {
        if retired(property) {
            continue;
        }
        let Some(field) = walk.field(key) else {
            continue;
        };
        let path = if path.is_empty() {
            key.clone()
        } else {
            format!("{path}.{key}")
        };
        visit(property, field, &path, found);
        found.insert(path);
    }
    if let Some(values) = schema
        .get("additionalProperties")
        .filter(|values| values.is_object())
    {
        let names = schema
            .get("propertyNames")
            .map_or_else(Vec::new, stated_values);
        for key in names.into_iter().filter_map(Value::as_str) {
            if walk.field(key).is_some() {
                found.insert(format!("{path}.{{{key}}}"));
            }
        }
        let path = format!("{path}.{{}}");
        for value in walk.map_values() {
            visit(values, value, &path, found);
        }
    }
    if let Some(items) = schema.get("items").filter(|items| items.is_object()) {
        let path = format!("{path}[]");
        for item in walk.items() {
            visit(items, item, &path, found);
        }
    }
}

fn stated_values(schema: &Value) -> Vec<&Value> {
    let branches = listed(schema, "/anyOf").chain(listed(schema, "/oneOf"));
    named(schema)
        .chain(branches.flat_map(stated_values))
        .collect()
}

fn named(schema: &Value) -> impl Iterator<Item = &Value> {
    schema
        .get("const")
        .into_iter()
        .chain(listed(schema, "/enum"))
        .chain(listed(schema, "/examples"))
}

fn listed<'a>(schema: &'a Value, pointer: &str) -> impl Iterator<Item = &'a Value> {
    schema
        .pointer(pointer)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

/// A key whose schema is `null` alone is a retired word, kept so that a spec
/// still writing it is refused by its path: no cell can use it.
fn retired(property: &Value) -> bool {
    property.get("type").and_then(Value::as_str) == Some("null")
}

/// Whether `value` has the shape of `schema`. A pattern is not read: no two
/// branches of the spec's schema differ by a pattern alone.
fn fits(schema: &Value, value: &Value) -> bool {
    let typed = schema
        .get("type")
        .is_none_or(|types| has_type(types, value));
    let constant = schema.get("const").is_none_or(|constant| constant == value);
    let enumerated = schema
        .get("enum")
        .and_then(Value::as_array)
        .is_none_or(|choices| choices.contains(value));
    let negated = schema
        .get("not")
        .is_some_and(|negation| fits(negation, value));
    let mut branches = listed(schema, "/anyOf")
        .chain(listed(schema, "/oneOf"))
        .peekable();
    let branched = branches.peek().is_none() || branches.any(|branch| fits(branch, value));
    let keyed = value
        .as_object()
        .is_none_or(|fields| keys_fit(schema, fields));
    typed && constant && enumerated && !negated && branched && keyed
}

fn keys_fit(schema: &Value, fields: &Map<String, Value>) -> bool {
    let required = listed(schema, "/required")
        .filter_map(Value::as_str)
        .all(|key| fields.contains_key(key));
    let properties = schema.get("properties").and_then(Value::as_object);
    let closed = schema.get("additionalProperties") == Some(&Value::Bool(false));
    let known = fields
        .keys()
        .all(|key| properties.is_some_and(|properties| properties.contains_key(key)));
    let names = schema.get("propertyNames");
    let named = fields
        .keys()
        .all(|key| names.is_none_or(|names| fits(names, &Value::from(key.as_str()))));
    required && (!closed || known) && named
}

fn has_type(types: &Value, value: &Value) -> bool {
    let named = |name: &Value| match name.as_str() {
        Some("null") => value.is_null(),
        Some("boolean") => value.is_boolean(),
        Some("integer") => value.is_i64() || value.is_u64(),
        Some("number") => value.is_number(),
        Some("string") => value.is_string(),
        Some("array") => value.is_array(),
        Some("object") => value.is_object(),
        _ => false,
    };
    match types.as_array() {
        Some(names) => names.iter().any(named),
        None => named(types),
    }
}

#[cfg(test)]
#[path = "../tests/unit/coverage/tests.rs"]
mod tests;
