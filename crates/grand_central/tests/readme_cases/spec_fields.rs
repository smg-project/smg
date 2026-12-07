//! The spec field reference, held against the committed JSON schema. Each
//! name the schema gives a field of the policy spec, at its root or in a
//! definition, is written on the page in a code span: by itself, or as one
//! part of a path such as `spill.abs` or `sources[].header`. So a field of
//! a new name fails this case until the page writes it. A field whose name
//! the page already writes passes with no row of its own: `weight`, `mode`
//! and `share` each belong to several blocks. A row's type, bounds and
//! default are not read here.

use std::{collections::BTreeSet, fs, path::Path};

use serde_json::Value;

/// The page, by its path in the crate.
const PAGE: &str = "docs/spec-field-reference.md";

/// The committed schema, by its path in the crate.
const SCHEMA: &str = "policyspec.schema.json";

/// The marks a path of fields is written with: each splits a code span
/// into the names it holds.
const MARKS: &str = ".[]<> ,:{}";

/// Adds the name of each field `schema` gives to `into`: every key of a
/// `properties` map, at any depth.
fn fields(schema: &Value, into: &mut BTreeSet<String>) {
    match schema {
        Value::Object(map) => {
            let properties = map.get("properties").and_then(Value::as_object);
            into.extend(
                properties
                    .into_iter()
                    .flat_map(|named| named.keys().cloned()),
            );
            map.values().for_each(|value| fields(value, into));
        }
        Value::Array(items) => items.iter().for_each(|item| fields(item, into)),
        _ => {}
    }
}

/// The names `page` writes in its code spans: each span as written, and
/// each part of it between the marks of a path.
fn named(page: &str) -> BTreeSet<&str> {
    let mut names = BTreeSet::new();
    for span in page.split('`').skip(1).step_by(2) {
        names.insert(span);
        names.extend(
            span.split(|mark| MARKS.contains(mark))
                .filter(|part| !part.is_empty()),
        );
    }
    names
}

/// The fields of `schema` that `page` writes in no code span, in the
/// order of their names.
fn missing(schema: &Value, page: &str) -> Vec<String> {
    let mut all = BTreeSet::new();
    fields(schema, &mut all);
    let written = named(page);
    all.into_iter()
        .filter(|field| !written.contains(field.as_str()))
        .collect()
}

#[test]
fn the_field_reference_names_every_field_of_the_schema() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let schema = fs::read_to_string(root.join(SCHEMA)).expect("the schema is readable");
    let schema: Value = serde_json::from_str(&schema).expect("the schema is JSON");
    let page = fs::read_to_string(root.join(PAGE)).expect("the field reference is readable");
    let unlisted = missing(&schema, &page);
    assert!(
        unlisted.is_empty(),
        "the spec field reference lists no row for these fields of the schema: {}",
        unlisted.join(", ")
    );
}

#[test]
fn the_check_of_the_fields_reads_names_and_paths() {
    let schema: Value = serde_json::from_str(
        r##"{"properties": {"view": {"$ref": "#/$defs/View"}},
            "$defs": {"View": {"properties": {"headers": {}, "block_size": {}}},
                      "Stage": {"oneOf": [{"properties": {"least-load": {}}}]}}}"##,
    )
    .expect("the short schema is JSON");
    // A name by itself, a part of a dotted path and a part behind brackets
    // each write their field.
    let page = "| `view` | `view.headers` | `stages[].least-load` | `block_size` |";
    assert!(missing(&schema, page).is_empty());
    // A field in plain text is not written, and neither is one inside a
    // longer name.
    let page = "| `view` | headers | `least-load` | `block_sizes` |";
    assert_eq!(missing(&schema, page), ["block_size", "headers"]);
}
