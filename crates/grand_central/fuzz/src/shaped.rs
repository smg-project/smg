//! Spec-shaped documents: a committed policy spec with a few edits the fuzz bytes choose.
//!
//! The **bases** are the documents the Grand Central crate already holds (`SOURCES`): its spec
//! fixtures, each corpus item's expected spec and the specs its pages show. The bytes pick one
//! and up to [`MAX_EDITS`] edits. An edit walks down as far as the bytes say and there sets a scalar,
//! removes the node, or grafts or inserts what a base holds at the same **slot**. A value's slots
//! are its key and each of its parent's slots with `/*` appended, so every profile is in
//! `profiles/*` and every binding in `bindings/*`.
//!
//! The same bytes give the same document, and empty bytes the first base unedited. An edit that
//! uses the last byte may have been cut short, and is left out. An edit adds at most one node of
//! a base, so a document is no larger than [`MAX_EDITS`] + 1 bases. A key is one a base writes:
//! a field no base writes is out of this generator's reach.
//!
//! The bases are read where the crate was built. Bytes mean a document only beside the bases
//! they were made with, and libFuzzer keeps a failure as its bytes. While the bases are those
//! that found it, `cargo fuzz fmt spec_shaped <artifact>` prints the failure's document
//! ([`Shaped`]). Kept, that YAML replays through `spec_bytes` at any later commit.

use std::{collections::BTreeMap, fmt, fs, path::Path, sync::LazyLock};

use libfuzzer_sys::arbitrary::{Arbitrary, Result, Unstructured};
use serde_yaml::{Mapping, Value};

/// The most edits one input makes to its base.
pub const MAX_EDITS: usize = 8;

/// Where the bases are, under the Grand Central crate: a page, or a folder of files. A `.yaml`
/// file is one document, and a `.md` page holds one in each fenced `yaml` block that reads as
/// YAML and writes `profiles`. A fixture that does not read stops the harness, and so does a
/// source that gives no base; a page's block that does not read is prose's business and is left
/// out.
const SOURCES: [&str; 5] = [
    "tests/specs",
    "tests/corpus",
    "README.md",
    "REFERENCE.md",
    "docs",
];

/// The longest string an edit makes up rather than takes from the bases.
const MAX_STRING: usize = 16;

/// The bases, every node of theirs by slot, and every string and key they write.
#[derive(Default)]
struct Bases {
    specs: Vec<Value>,
    nodes: BTreeMap<String, Vec<Value>>,
    strings: Vec<String>,
}

static BASES: LazyLock<Bases> = LazyLock::new(|| {
    let mut bases = Bases::default();
    let root = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/.."));
    for source in SOURCES.map(|source| root.join(source)) {
        let before = bases.specs.len();
        let mut paths = vec![source.clone()];
        if source.extension().is_none() {
            let entries = fs::read_dir(&source)
                .unwrap_or_else(|error| panic!("{}: {error}", source.display()));
            paths = entries
                .map(|entry| entry.map(|entry| entry.path()))
                .collect::<std::io::Result<_>>()
                .unwrap_or_else(|error| panic!("{}: {error}", source.display()));
            // Sorted, so a byte picks the same base on every machine.
            paths.sort();
        }
        for path in paths {
            let page = path.extension().is_some_and(|extension| extension == "md");
            if !page && path.extension().is_none_or(|extension| extension != "yaml") {
                continue;
            }
            let text = fs::read_to_string(&path)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            let documents = if page { fenced(&text) } else { vec![text] };
            for document in documents {
                let spec = match serde_yaml::from_str::<Value>(&document) {
                    // A page's block that writes no profile is a fragment, not a spec.
                    Ok(spec) if !page || spec.get("profiles").is_some() => spec,
                    Err(error) if !page => panic!("{}: {error}", path.display()),
                    _ => continue,
                };
                bases.file(&spec, &[String::new()]);
                bases.specs.push(spec);
            }
        }
        // A source that moved or lost its specs would narrow the generator without a word.
        assert!(
            bases.specs.len() > before,
            "{}: no spec to start from",
            source.display()
        );
    }
    bases.strings.sort();
    bases.strings.dedup();
    bases
});

/// The fenced `yaml` blocks of a Markdown page, read by its lines so that a page checked out
/// with either line ending gives the same blocks. A block under a list item stands indented:
/// its lines lose the indentation of the fence that opens it.
pub(crate) fn fenced(page: &str) -> Vec<String> {
    let indent = |line: &str| line.len() - line.trim_start().len();
    let mut blocks = Vec::new();
    // The `yaml` block that stands open, and where its opening fence begins.
    let mut open: Option<(String, usize)> = None;
    // Whether a block of another language stands open: the bare fence that closes it opens
    // nothing.
    let mut other = false;
    for line in page.lines() {
        let fence = line.trim().strip_prefix("```").map(str::trim);
        match (open.take(), fence) {
            (Some((block, _)), Some("")) => blocks.push(block),
            (Some((mut block, margin)), _) => {
                block.push_str(&line[indent(line).min(margin)..]);
                block.push('\n');
                open = Some((block, margin));
            }
            (None, Some("yaml")) if !other => open = Some((String::new(), indent(line))),
            (None, Some(language)) => other = !other || !language.is_empty(),
            (None, None) => {}
        }
    }
    blocks
}

/// Every base, unedited, as [`document`] writes one.
pub fn bases() -> impl Iterator<Item = String> {
    let written = |spec| serde_yaml::to_string(spec).unwrap_or_default();
    BASES.specs.iter().map(written)
}

/// The slots of a child of a node in `slots`: its key, where it has one, and each of `slots`
/// with `/*`.
fn under(slots: &[String], key: Option<&Value>) -> Vec<String> {
    let key = key.and_then(Value::as_str).map(String::from);
    key.into_iter()
        .chain(slots.iter().map(|slot| format!("{slot}/*")))
        .collect()
}

impl Bases {
    fn file(&mut self, node: &Value, slots: &[String]) {
        for slot in slots {
            let filed = self.nodes.entry(slot.clone()).or_default();
            filed.push(node.clone());
        }
        match node {
            Value::String(text) => self.strings.push(text.clone()),
            Value::Sequence(items) => items
                .iter()
                .for_each(|item| self.file(item, &under(slots, None))),
            Value::Mapping(map) => map.iter().for_each(|(key, value)| {
                self.strings.extend(key.as_str().map(String::from));
                self.file(value, &under(slots, Some(key)));
            }),
            _ => {}
        }
    }

    /// One of `slots`, then one of the nodes filed under it.
    fn pick(&self, slots: &[String], u: &mut Unstructured) -> Result<&Value> {
        let slot = self.nodes.get(u.choose(slots)?);
        u.choose(slot.map_or(&[][..], Vec::as_slice))
    }
}

/// A base, edited as `data` says and written back as YAML.
pub fn document(data: &[u8]) -> String {
    let bases = &*BASES;
    let mut u = Unstructured::new(data);
    let mut spec = u.choose(&bases.specs).cloned().unwrap_or(Value::Null);
    let edits = u.int_in_range(0..=MAX_EDITS).unwrap_or(0);
    for _ in 0..edits {
        // An edit that ends with the bytes may have been cut short, and out of bytes every
        // choice is its first: the first base grafted onto the root, whatever the edits before
        // it made. Such an edit is left out.
        let mut edited = spec.clone();
        if edit(&mut edited, &[String::new()], &mut u, bases).is_err() || u.is_empty() {
            break;
        }
        spec = edited;
    }
    serde_yaml::to_string(&spec).unwrap_or_default()
}

/// The document [`document`] makes of a fuzz input, as the target's input type: its `Debug` is
/// the YAML, so a failure's report and `cargo fuzz fmt` print the document the bytes meant.
pub struct Shaped(pub String);

impl<'a> Arbitrary<'a> for Shaped {
    fn arbitrary(u: &mut Unstructured<'a>) -> Result<Self> {
        Ok(Self(document(u.bytes(u.len())?)))
    }
}

impl fmt::Debug for Shaped {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Walks down from `node` while the bytes say so and changes the node it stops at. Returns
/// whether the caller is to remove that node.
fn edit(node: &mut Value, slots: &[String], u: &mut Unstructured, bases: &Bases) -> Result<bool> {
    let children =
        node.as_mapping().map_or(0, Mapping::len) + node.as_sequence().map_or(0, Vec::len);
    if children > 0 && u.ratio(2, 3)? {
        let index = u.choose_index(children)?;
        let found = match node {
            Value::Mapping(map) => map
                .iter_mut()
                .nth(index)
                .map(|(key, child)| (Some(key.clone()), child)),
            Value::Sequence(items) => items.get_mut(index).map(|child| (None, child)),
            _ => None,
        };
        if let Some((key, child)) = found {
            if edit(child, &under(slots, key.as_ref()), u, bases)? {
                match (node, key) {
                    (Value::Mapping(map), Some(key)) => drop(map.shift_remove(&key)),
                    (Value::Sequence(items), _) => drop(items.remove(index)),
                    _ => {}
                }
            }
        }
        return Ok(false);
    }
    // The root stays a spec: it is grafted or grows, never set to a scalar or removed.
    let root = slots.first().is_some_and(String::is_empty);
    let op = u.int_in_range(if root { 2..=3 } else { 0..=3u8 })?;
    match (op, &mut *node) {
        (0, _) => *node = scalar(node, u, bases)?,
        (1, _) => return Ok(true),
        (2, _) => *node = bases.pick(slots, u)?.clone(),
        (_, Value::Mapping(map)) => {
            // An entry that a mapping of the same slot has.
            if let Value::Mapping(other) = bases.pick(slots, u)? {
                if let Some((key, value)) = other.iter().nth(u.choose_index(other.len())?) {
                    map.insert(key.clone(), value.clone());
                }
            }
        }
        (_, Value::Sequence(items)) => {
            let item = bases.pick(&under(slots, None), u)?.clone();
            items.insert(u.choose_index(items.len() + 1)?, item);
        }
        _ => *node = scalar(node, u, bases)?,
    }
    Ok(false)
}

/// A scalar, mostly of the kind `old` is so that the document still reads; one in four of any
/// kind, so that the reader meets a wrong type.
fn scalar(old: &Value, u: &mut Unstructured, bases: &Bases) -> Result<Value> {
    let kinds = match old {
        _ if u.ratio(1, 4)? => 0..=6,
        Value::Number(number) if number.is_f64() => 2..=2,
        Value::Number(_) => 0..=1,
        Value::Bool(_) => 3..=3,
        Value::String(_) => 5..=6,
        _ => 0..=6,
    };
    Ok(match u.int_in_range(kinds)? {
        0 => {
            // Zero, or two to a power: 64, the largest sample, or an integer width's bound. One
            // either side, of either sign. One past 64 bits is written as the nearest double.
            let edge = match *u.choose(&[0, 6, 8, 15, 16, 31, 32, 63, 64])? {
                0 => 0,
                bit => 1i128 << bit,
            } + i128::from(u.int_in_range(-1..=1i8)?);
            let edge = if u.arbitrary()? { -edge } else { edge };
            let wide = u64::try_from(edge).map(Value::from);
            i64::try_from(edge)
                .map(Value::from)
                .or(wide)
                .unwrap_or(Value::from(edge as f64))
        }
        1 => Value::from(u.arbitrary::<i64>()?),
        2 => Value::from(u.arbitrary::<f64>()?),
        3 => Value::Bool(u.arbitrary()?),
        4 => Value::Null,
        5 => Value::String(u.choose(&bases.strings)?.clone()),
        _ => {
            let len = u.int_in_range(0..=MAX_STRING)?;
            Value::String(String::from_utf8_lossy(u.bytes(len)?).into_owned())
        }
    })
}
