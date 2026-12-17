use std::{
    path::{Path, PathBuf},
    slice,
};

use serde_json::json;

use super::*;
use crate::cell;

#[test]
fn every_path_and_choice_of_the_spec_is_used_by_a_cell_or_listed_as_a_known_gap() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells");
    let dirs = cell::find(&root).unwrap();
    let cells: Vec<Loaded> = dirs
        .iter()
        .map(|dir| cell::load(&root, dir).unwrap())
        .collect();
    let findings = Coverage::read(&cells).unwrap().findings();
    assert!(findings.is_empty(), "{}", findings.join("\n"));
}

/// Each form the walk reads, in the shapes the spec's schema writes them.
fn schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "apiVersion": { "type": "string", "const": "v1" },
            "mode": { "$ref": "#/$defs/Mode" },
            "queue_size": { "type": "null" },
            "profiles": { "type": "object", "additionalProperties": { "$ref": "#/$defs/Profile" } },
            "load_limits": {
                "type": "object",
                "propertyNames": { "enum": ["single", "prefill"] },
                "additionalProperties": { "type": "array", "items": { "type": "integer" } }
            }
        },
        "$defs": {
            "Mode": {
                "oneOf": [
                    { "type": "string", "const": "count-only" },
                    { "type": "string", "const": "enforce" }
                ]
            },
            "Profile": {
                "type": "object",
                "properties": {
                    "pick": { "$ref": "#/$defs/Pick" },
                    "sides": {
                        "type": ["array", "null"],
                        "items": { "type": "string", "enum": ["prefill", "decode"] }
                    },
                    "terms": {
                        "type": "object",
                        "propertyNames": { "anyOf": [{ "enum": ["load.running"] }, { "pattern": "^signal\\." }] },
                        "additionalProperties": { "type": "number" }
                    }
                },
                "additionalProperties": false
            },
            "Pick": {
                "anyOf": [
                    { "type": "string", "examples": ["best", "round-robin"] },
                    { "oneOf": [{
                        "type": "object",
                        "properties": {
                            "best": { "type": "object", "properties": { "sample": { "type": "integer" } } }
                        },
                        "required": ["best"],
                        "additionalProperties": false
                    }] },
                    {
                        "type": "object",
                        "propertyNames": { "not": { "enum": ["best"] } },
                        "additionalProperties": { "type": "object" }
                    }
                ]
            }
        }
    })
}

fn cell_with(name: &str, spec: &str) -> Loaded {
    let cell = cell::parse(
        "
shows: A cell.
workers: [{ name: only }]
script: [{ send: { as: one } }, { wait: { ms: 1 } }]
expect: [{ answers: { of: one, status: 200 } }]
",
    )
    .unwrap();
    Loaded {
        name: name.to_string(),
        dir: PathBuf::from(name),
        cell,
        spec_text: spec.as_bytes().to_vec(),
        specs: BTreeMap::new(),
    }
}

fn used(coverage: &Coverage) -> Vec<&str> {
    let paths = coverage.cells_by_path.iter();
    paths
        .filter(|(_, cells)| !cells.is_empty())
        .map(|(path, _)| path.as_str())
        .collect()
}

#[test]
fn a_path_is_written_as_the_schema_nests_it_and_a_retired_word_is_no_path() {
    let coverage = Coverage::of(&schema(), "", &[]).unwrap();
    let paths: Vec<&str> = coverage.cells_by_path.keys().map(String::as_str).collect();
    assert_eq!(
        paths,
        [
            "apiVersion",
            "apiVersion = v1",
            "load_limits",
            "load_limits.{prefill}",
            "load_limits.{single}",
            "mode",
            "mode = count-only",
            "mode = enforce",
            "profiles",
            "profiles.{}.pick",
            "profiles.{}.pick = best",
            "profiles.{}.pick = round-robin",
            "profiles.{}.pick.best",
            "profiles.{}.pick.best.sample",
            "profiles.{}.sides",
            "profiles.{}.sides[] = decode",
            "profiles.{}.sides[] = prefill",
            "profiles.{}.terms",
            "profiles.{}.terms.{load.running}",
        ]
    );
}

#[test]
fn a_spec_uses_the_paths_and_choices_it_writes() {
    let spec = "
apiVersion: v1
mode: enforce
load_limits: { prefill: [1] }
profiles:
  tuned:
    pick: { best: { sample: 2 } }
    sides: [decode]
    terms: { load.running: 1, signal.queue: 2 }
";
    let coverage = Coverage::of(&schema(), "", &[cell_with("one", spec)]).unwrap();
    assert_eq!(
        used(&coverage),
        [
            "apiVersion",
            "apiVersion = v1",
            "load_limits",
            "load_limits.{prefill}",
            "mode",
            "mode = enforce",
            "profiles",
            "profiles.{}.pick",
            "profiles.{}.pick.best",
            "profiles.{}.pick.best.sample",
            "profiles.{}.sides",
            "profiles.{}.sides[] = decode",
            "profiles.{}.terms",
            "profiles.{}.terms.{load.running}",
        ]
    );
}

#[test]
fn a_spec_key_is_the_text_written() {
    let spec = "profiles: { 1: { pick: best }, 0x10: { pick: best }, 16: { sides: [] } }";
    let coverage = Coverage::of(&schema(), "", &[cell_with("one", spec)]).unwrap();
    assert_eq!(
        used(&coverage),
        [
            "profiles",
            "profiles.{}.pick",
            "profiles.{}.pick = best",
            "profiles.{}.sides"
        ]
    );
}

#[test]
fn a_number_json_cannot_write_is_refused_and_a_wide_one_reads_as_a_fraction() {
    let refused = [cell_with(
        "a",
        "profiles: { p: { pick: best, sides: .inf } }",
    )];
    let refusal = format!("{:#}", Coverage::of(&schema(), "", &refused).unwrap_err());
    assert!(
        refusal.contains("the number inf is none JSON writes"),
        "{refusal}"
    );
    let wide = [cell_with("a", "mode: 18446744073709551616")];
    assert_eq!(used(&Coverage::of(&schema(), "", &wide).unwrap()), ["mode"]);
}

#[test]
fn a_spec_with_a_local_yaml_tag_is_refused() {
    for spec in ["!mine mode: enforce", "mode: !mine enforce"] {
        let cells = [cell_with("a", spec)];
        let refusal = format!("{:#}", Coverage::of(&schema(), "", &cells).unwrap_err());
        assert!(refusal.contains("the tag `!mine`"), "{spec}: {refusal}");
    }
}

#[test]
fn a_spec_that_repeats_a_key_is_refused() {
    for (spec, refused) in [
        (
            "mode: count-only\nmode: enforce\n",
            "the key `mode` is written twice",
        ),
        (
            "profiles: { 1: { pick: best }, \"1\": { pick: best } }",
            "the key `1` is written twice",
        ),
    ] {
        let cells = [cell_with("a", spec)];
        let refusal = format!("{:#}", Coverage::of(&schema(), "", &cells).unwrap_err());
        assert!(
            refusal.contains("the spec.yaml of the cell a") && refusal.contains(refused),
            "{refusal}"
        );
    }
}

#[test]
fn a_stock_stages_bare_name_is_its_choice_and_a_host_stage_uses_the_path_alone() {
    let cells = [
        cell_with("bare", "profiles: { p: { pick: best } }"),
        cell_with("host-bare", "profiles: { p: { pick: host-picker } }"),
        cell_with(
            "host-keyed",
            "profiles: { p: { pick: { host-picker: {} } } }",
        ),
    ];
    let coverage = Coverage::of(&schema(), "", &cells).unwrap();
    assert_eq!(
        used(&coverage),
        ["profiles", "profiles.{}.pick", "profiles.{}.pick = best"]
    );
    assert_eq!(
        coverage.cells_by_path["profiles.{}.pick"],
        ["bare", "host-bare", "host-keyed"]
    );
    assert_eq!(coverage.cells_by_path["profiles.{}.pick = best"], ["bare"]);
}

#[test]
fn a_row_names_the_cells_that_use_it_and_a_kind_no_cell_writes_names_none() {
    let cells = [
        cell_with("a", "mode: enforce"),
        cell_with("b", "mode: count-only"),
    ];
    let coverage = Coverage::of(&schema(), "", &cells).unwrap();
    assert_eq!(coverage.cells_by_path["mode"], ["a", "b"]);
    assert_eq!(coverage.cells_by_path["mode = enforce"], ["a"]);
    assert_eq!(coverage.cells_by_kind["script[].wait"], ["a", "b"]);
    assert_eq!(coverage.cells_by_kind["expect[].answers"], ["a", "b"]);
    assert!(coverage.cells_by_kind["expect[].metric"].is_empty());
}

#[test]
fn every_kind_has_a_row_that_counts_each_cell_once() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("cells/scorers");
    let cells = [
        cell_with("basic", "{}"),
        cell::load(&root, &root.join("fewest-sessions"))?,
        cell::load(&root, &root.join("least-cost"))?,
    ];
    let empty = Coverage::of(&schema(), "", &[])?;
    let coverage = Coverage::read(&cells)?;
    assert!(empty.cells_by_kind.values().all(Vec::is_empty));
    assert!(empty.cells_by_kind.keys().eq(coverage.cells_by_kind.keys()));
    let all = &["basic", "fewest-sessions", "least-cost"];
    let scorers = &["fewest-sessions", "least-cost"];
    let rows: &[(&str, &[&str])] = &[
        ("script[].send", all),
        ("script[].wait", &["basic"]),
        ("script[].until", &["least-cost"]),
        ("script[].state_load", &["least-cost"]),
        ("expect[].answers", all),
        ("expect[].received", scorers),
        ("expect[].metric", scorers),
    ];
    let unsupported: Cell = serde_yaml::from_str(
        "
shows: Kinds the harness can read but cannot run.
workers: [{ name: a }]
script:
  - mark: start
  - join: a
  - leave: a
  - restart: a
  - pause: a
  - resume: a
  - kill: a
  - health: { worker: a, serving: false }
  - reports: { worker: a, muted: true }
  - spec: { file: other.yaml }
  - load: { as: traffic, rate: 1 }
  - load_rate: { of: traffic, rate: 2 }
  - end_load: traffic
  - together: [{ send: { as: one } }]
expect: [{ peak: { a: 1 } }]
",
    )?;
    let steps = unsupported
        .script
        .iter()
        .map(|step| format!("script[].{}", step.word()));
    let expectations = unsupported
        .expect
        .iter()
        .map(|entry| format!("expect[].{}", entry.word()));
    assert_eq!(
        coverage.cells_by_kind.len(),
        rows.len() + unsupported.script.len() + unsupported.expect.len()
    );
    for kind in steps.chain(expectations) {
        assert!(coverage.cells_by_kind[&kind].is_empty(), "{kind}");
    }
    for &(kind, names) in rows {
        assert_eq!(coverage.cells_by_kind[kind].as_slice(), names, "{kind}");
    }
    Ok(())
}

#[test]
fn a_table_row_counts_the_cells_and_names_the_first_three() {
    let cells = ["a", "b", "c", "d", "e"].map(|name| cell_with(name, "mode: enforce"));
    let tables = Coverage::of(&schema(), "", &cells).unwrap().tables();
    assert_eq!(
        row(&tables, "mode"),
        ["5", "mode", "a,", "b,", "c", "and", "2", "more"]
    );
    assert_eq!(row(&tables, "load_limits"), ["0", "load_limits"]);
    assert_eq!(
        row(&tables, "script[].send"),
        ["5", "script[].send", "a,", "b,", "c", "and", "2", "more"]
    );
}

fn row<'a>(tables: &'a str, name: &str) -> Vec<&'a str> {
    let line = tables
        .lines()
        .find(|line| line.split_whitespace().nth(1) == Some(name));
    line.unwrap().split_whitespace().collect()
}

fn gaps_of(cells: &[Loaded]) -> Vec<String> {
    let coverage = Coverage::of(&schema(), "", cells).unwrap();
    let paths = coverage.cells_by_path.into_iter();
    paths
        .filter(|(_, cells)| cells.is_empty())
        .map(|(path, _)| path)
        .collect()
}

#[test]
fn the_check_names_a_gap_left_out_a_line_a_cell_uses_and_a_line_of_no_path() {
    let cells = [cell_with("a", "mode: enforce")];
    let gaps = gaps_of(&cells);
    let findings = |text: &str| Coverage::of(&schema(), text, &cells).unwrap().findings();

    assert!(findings(&gaps.join("\n")).is_empty());
    let one_left_out: Vec<String> = gaps
        .iter()
        .filter(|gap| *gap != "profiles.{}.sides")
        .cloned()
        .collect();
    assert_eq!(
        findings(&one_left_out.join("\n")),
        ["no cell uses `profiles.{}.sides`, and coverage-gaps.txt does not list it"]
    );
    let mut two_more = gaps.clone();
    two_more.extend(["mode".to_string(), "mode = auto".to_string()]);
    two_more.sort_unstable();
    assert_eq!(
        findings(&two_more.join("\n")),
        [
            "coverage-gaps.txt lists `mode`, which cells use now (a): remove the line",
            "coverage-gaps.txt lists `mode = auto`, which is no path or choice of the schema",
        ]
    );
}

#[test]
fn the_check_names_a_gap_line_out_of_order_or_repeated() {
    let cells = [cell_with("a", "mode: enforce")];
    let findings = |gaps: &[String]| {
        let coverage = Coverage::of(&schema(), &gaps.join("\n"), &cells).unwrap();
        coverage.findings()
    };
    let mut swapped = gaps_of(&cells);
    swapped.swap(0, 1);
    assert_eq!(
        findings(&swapped),
        ["coverage-gaps.txt lists `apiVersion` after `apiVersion = v1`: each line stands once, in sorted order"]
    );
    let mut repeated = gaps_of(&cells);
    repeated.insert(0, "apiVersion".to_string());
    assert_eq!(
        findings(&repeated),
        ["coverage-gaps.txt lists `apiVersion` after `apiVersion`: each line stands once, in sorted order"]
    );
}

#[test]
fn the_check_reads_each_gap_line_as_written() {
    let cells = [cell_with("a", "mode: enforce")];
    let mut gaps = gaps_of(&cells);
    let last = gaps.pop().unwrap();
    assert_eq!(last, "profiles.{}.terms.{load.running}");
    let findings = |written: &str| {
        let text = format!("{}\n{written}", gaps.join("\n"));
        Coverage::of(&schema(), &text, &cells).unwrap().findings()
    };
    let left_out = format!("no cell uses `{last}`, and coverage-gaps.txt does not list it");
    let no_path = |line: &str| {
        format!("coverage-gaps.txt lists `{line}`, which is no path or choice of the schema")
    };
    let unsorted = |line: &str| {
        format!(
            "coverage-gaps.txt lists `{line}` after `profiles.{{}}.terms`: each line stands once, in sorted order"
        )
    };
    let leading = format!(" {last}");
    assert_eq!(
        findings(&leading),
        [left_out.clone(), no_path(&leading), unsorted(&leading)]
    );
    let trailing = format!("{last} ");
    assert_eq!(findings(&trailing), [left_out, no_path(&trailing)]);
    assert_eq!(findings(&format!("\n{last}")), [no_path(""), unsorted("")]);
}

#[test]
fn the_totals_count_the_paths_used_of_all_and_the_lines_of_the_known_gaps_file() {
    let cells = [cell_with("a", "mode: enforce")];
    let coverage = Coverage::of(&schema(), "mode = count-only\nprofiles\n", &cells).unwrap();
    assert_eq!(
        coverage.totals(),
        "coverage: 2 of 19 spec paths, 2 known gaps"
    );
}

#[test]
fn a_spec_whose_aliases_build_past_the_gateways_bound_is_refused() {
    let shared = "profiles: { a: &shared { sides: [decode] }, b: *shared }";
    let coverage = Coverage::of(&schema(), "", &[cell_with("a", shared)]).unwrap();
    assert_eq!(
        coverage.cells_by_path["profiles.{}.sides[] = decode"],
        ["a"]
    );

    let text = "x".repeat(100_000);
    let multiplied = format!("a: &text {text}\nb: [{}]\n", ["*text"; 200].join(", "));
    let cells = [cell_with("a", &multiplied)];
    let refusal = format!("{:#}", Coverage::of(&schema(), "", &cells).unwrap_err());
    assert!(
        refusal.contains("the spec.yaml of the cell a")
            && refusal.contains("an alias reads as its anchor's value at each use"),
        "{refusal}"
    );
}

#[test]
fn a_ref_that_names_no_definition_or_one_it_stands_inside_is_refused() {
    let missing = json!({ "properties": { "mode": { "$ref": "#/$defs/Missing" } } });
    let recursive = json!({
        "properties": { "match": { "$ref": "#/$defs/Match" } },
        "$defs": {
            "Match": { "properties": { "any": { "items": { "$ref": "#/$defs/Any" } } } },
            "Any": { "anyOf": [{ "$ref": "#/$defs/Match" }] }
        }
    });
    for (schema, refused) in [
        (
            missing,
            "the schema's `$ref` \"#/$defs/Missing\" names no definition",
        ),
        (
            recursive,
            "the schema's `$ref` \"#/$defs/Match\" stands inside the definition it names",
        ),
    ] {
        let refusal = format!("{:#}", Coverage::of(&schema, "", &[]).unwrap_err());
        assert!(refusal.contains(refused), "{refusal}");
    }
}

#[test]
fn coverage_counts_accepted_replacement_specs_once_and_skips_refused() {
    let cell = cell::parse(
        "
shows: Switches mode in a live spec edit.
workers: [{ name: only }]
script:
  - send: { as: one }
  - spec: { file: spec-2.yaml }
  - spec: { file: bad.yaml, refused: true }
expect: [{ answers: { of: one, status: 200 } }]
",
    )
    .unwrap();
    let loaded = Loaded {
        name: "switch".to_string(),
        dir: PathBuf::from("switch"),
        cell,
        spec_text: b"mode: count-only\n".to_vec(),
        specs: BTreeMap::from([
            ("spec-2.yaml".to_string(), b"mode: enforce\n".to_vec()),
            ("bad.yaml".to_string(), b"not: [valid\n".to_vec()),
        ]),
    };
    let coverage = Coverage::of(&schema(), "", slice::from_ref(&loaded)).unwrap();
    assert_eq!(coverage.cells_by_path["mode"], ["switch"]);
    assert_eq!(coverage.cells_by_path["mode = count-only"], ["switch"]);
    assert_eq!(coverage.cells_by_path["mode = enforce"], ["switch"]);

    let mut missing = loaded;
    missing.specs.remove("spec-2.yaml");
    let refusal = format!("{:#}", Coverage::of(&schema(), "", &[missing]).unwrap_err());
    assert!(refusal.contains("spec-2.yaml"), "{refusal}");
}

#[test]
fn coverage_counts_accepted_rollback_to_spec_file_when_spec_text_differs() {
    let cell = cell::parse(
        "
shows: Rolls back to spec.yaml after an accepted edit.
workers: [{ name: only }]
script:
  - send: { as: one }
  - spec: { file: spec-2.yaml }
  - spec: { file: spec.yaml }
expect: [{ answers: { of: one, status: 200 } }]
",
    )
    .unwrap();
    let loaded = Loaded {
        name: "rollback".to_string(),
        dir: PathBuf::from("rollback"),
        cell,
        spec_text: b"apiVersion: v1\n".to_vec(),
        specs: BTreeMap::from([
            ("spec-2.yaml".to_string(), b"mode: enforce\n".to_vec()),
            (SPEC_FILE.to_string(), b"mode: count-only\n".to_vec()),
        ]),
    };
    let coverage = Coverage::of(&schema(), "", slice::from_ref(&loaded)).unwrap();
    assert_eq!(coverage.cells_by_path["apiVersion"], ["rollback"]);
    assert_eq!(coverage.cells_by_path["mode = enforce"], ["rollback"]);
    assert_eq!(coverage.cells_by_path["mode = count-only"], ["rollback"]);
    assert_eq!(coverage.cells_by_path["mode"], ["rollback"]);

    let mut missing = loaded;
    missing.specs.remove(SPEC_FILE);
    let refusal = format!("{:#}", Coverage::of(&schema(), "", &[missing]).unwrap_err());
    assert!(refusal.contains(SPEC_FILE), "{refusal}");
}
