//! The presets' page (`docs/presets.md`): its two tables of stages, each
//! row against the spec the crate's constructor builds.
//!
//! - The table of presets holds one row for each preset of the crate, in
//!   the crate's order: the preset's name, linked to its heading, the
//!   scorers of its one profile and its picker;
//! - the table of the forms of `PolicySpec::power_of_two` holds one row
//!   for each load metric, with the scorer and the picker the form builds,
//!   and the metrics this case builds are the ones `declared` reads off
//!   the crate's source, and no other.
//!
//! A row is held whole: a word beside a stage's name fails it. A table is
//! the rows right under its heading row and a ruled line, outside a fenced
//! block: `rows_under` and `ruled` state the two rules. A line opens or
//! closes a fenced block where the root's `fence` reads a fence.
//!
//! The documents the page shows are held by the case of the test's root:
//! each is the crate's preset of its name but for its `generation`.

use std::{fs, path::Path};

use smg_grand_central::{
    document::{PolicySpec, ShadowSpec, SpecError, PRESETS},
    engine::{
        Candidate, Constraints, PairPools, Phase, PoolFacts, RequestFacts, Role, Scratch, WorkerId,
    },
    policies::power_of_two::PowerOfTwoMetric,
    stages::StageRegistry,
};

use crate::{blocks, fence, presets, spans};

const TRY_A_CHANGE: &str = include_str!("../../docs/try-a-change-safely.md");

/// The ruled line under the heading row of a table of three columns.
const RULE: &str = "|---|---|---|";

/// The cells of a row: the texts between its bars, each trimmed. A bar
/// behind a backslash parts two cells as any other. None where the row
/// does not start and end with a bar.
fn columns(row: &str) -> Option<Vec<&str>> {
    let inner = row.strip_prefix('|')?.strip_suffix('|')?;
    Some(inner.split('|').map(str::trim).collect())
}

/// Whether `line` rules a table under the heading row `heading`: each
/// starts and ends with a bar, and the line holds as many cells as the
/// heading row, each of dashes with a colon allowed at either end.
fn ruled(line: &str, heading: &str) -> bool {
    let dashes = |cell: &str| {
        let cell = cell.strip_prefix(':').unwrap_or(cell);
        let cell = cell.strip_suffix(':').unwrap_or(cell);
        !cell.is_empty() && cell.bytes().all(|byte| byte == b'-')
    };
    match (columns(line), columns(heading)) {
        (Some(rule), Some(head)) => rule.len() == head.len() && rule.into_iter().all(dashes),
        _ => false,
    }
}

/// The rows of the table under the heading row `heading`: the lines that
/// start with a bar, right under the heading's ruled line. None where no
/// line outside a fenced block is the heading row, or the line under the
/// first such line is not ruled.
fn rows_under<'a>(page: &'a str, heading: &str) -> Option<Vec<&'a str>> {
    let mut fenced = false;
    let mut lines = page.lines();
    while let Some(line) = lines.next() {
        if fence(line).is_some() {
            fenced = !fenced;
        } else if !fenced && line == heading {
            if !lines.next().is_some_and(|line| ruled(line, heading)) {
                return None;
            }
            return Some(lines.take_while(|row| row.starts_with('|')).collect());
        }
    }
    None
}

/// The stages of a spec's profile `name` as a row's two last cells state
/// them: each scorer's name in a code span, or `None` for no scorer, and
/// the picker's name in a code span. None where the spec holds no profile
/// of that name.
fn cells(spec: &PolicySpec, name: &str) -> Option<String> {
    let profile = spec.profiles.get(name)?;
    let scorers: Vec<String> = profile
        .score
        .iter()
        .map(|scorer| format!("`{}`", scorer.name()))
        .collect();
    let scorers = if scorers.is_empty() {
        "None".to_owned()
    } else {
        scorers.join(", ")
    };
    Some(format!("{scorers} | `{}` |", profile.pick.name()))
}

/// The name of a load metric as its row states it: the variant's own
/// name, read off the value the case builds the form from.
fn metric(form: PowerOfTwoMetric) -> String {
    let shown = format!("{form:?}");
    let name = shown.split(|c: char| !c.is_alphanumeric()).next();
    name.unwrap_or_default().to_owned()
}

/// A line of a declaration behind the attributes that start it: each is
/// read from its `#[` to the first `]` behind it.
fn bare(mut line: &str) -> &str {
    while let Some(rest) = line.strip_prefix("#[") {
        line = rest
            .split_once(']')
            .map_or("", |(_, behind)| behind.trim_start());
    }
    line
}

/// The load metrics as this walk reads them off the crate's source: behind
/// the first `pub enum PowerOfTwoMetric {` of the text, each name that
/// starts a line with an uppercase letter, behind the attributes `bare`
/// reads off the line. The walk ends at the first closing brace that
/// starts a line: with no such start, or no such brace, it reads none.
fn declared(source: &str) -> Vec<&str> {
    source
        .split_once("pub enum PowerOfTwoMetric {")
        .and_then(|(_, rest)| rest.split_once("\n}"))
        .map(|(body, _)| {
            body.lines()
                .map(|line| bare(line.trim()))
                .filter(|line| line.starts_with(char::is_uppercase))
                .map(|line| {
                    line.split(|c: char| !c.is_alphanumeric())
                        .next()
                        .unwrap_or(line)
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The rows `rows_under` reads under `heading`, each as the row the case
/// builds is: none where it reads no table there.
fn shown(page: &str, heading: &str) -> Vec<Option<String>> {
    rows_under(page, heading)
        .unwrap_or_default()
        .into_iter()
        .map(|row| Some(row.to_owned()))
        .collect()
}

#[test]
fn the_presets_page_names_the_stages_each_constructor_builds() {
    let page = fs::read_to_string(presets()).expect("the presets' page is readable");
    let mut faults = Vec::new();
    // The table of presets: one row for each preset, in the crate's order.
    let built: Vec<Option<String>> = PRESETS
        .iter()
        .map(|name| {
            let spec = PolicySpec::preset(name).expect("a preset of the crate");
            Some(format!("| [`{name}`](#{name}) | {}", cells(&spec, name)?))
        })
        .collect();
    let rows = shown(&page, "| Preset | Scorers | Picker |");
    if rows != built {
        faults.push(format!(
            "the table of presets shows {rows:?}, and the constructors build {built:?}"
        ));
    }
    // The table of the forms of `power_of_two`: one row for each load
    // metric, named by the value its form is built from.
    let forms = [
        PowerOfTwoMetric::ExpectedWait,
        PowerOfTwoMetric::Requests,
        PowerOfTwoMetric::LeastRequests,
        PowerOfTwoMetric::ResidentTokens { request_tokens: 1 },
    ];
    let built: Vec<Option<String>> = forms
        .iter()
        .map(|form| {
            let spec = PolicySpec::power_of_two(*form).expect("a form of the preset");
            let stages = cells(&spec, "power_of_two")?;
            Some(format!("| `{}` | {stages}", metric(*form)))
        })
        .collect();
    let rows = shown(&page, "| Metric | Scorer | Picker |");
    if rows != built {
        faults.push(format!(
            "the table of the forms of power_of_two shows {rows:?}, and the constructor builds {built:?}"
        ));
    }
    // The forms this case builds are the metrics `declared` reads off the
    // crate's source.
    let source = fs::read_to_string(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("src/policies/power_of_two.rs"),
    )
    .expect("the preset's source is readable");
    let named: Vec<String> = forms.iter().map(|form| metric(*form)).collect();
    let in_source = declared(&source);
    if in_source != named {
        faults.push(format!(
            "the crate declares the load metrics {in_source:?}, and this case builds {named:?}"
        ));
    }
    assert!(
        faults.is_empty(),
        "the presets' page's tables are not the constructors':\n{}",
        faults.join("\n")
    );
}

#[test]
fn each_canary_selector_works_in_the_example_spec() {
    let example = blocks(TRY_A_CHANGE)
        .into_iter()
        .find(|block| block.language == "yaml" && block.body.contains("canary:"))
        .expect("the canary spec");
    let (before, after) = example.body.split_once("percent: 5").expect("the share");
    let heading = "| Form | Example | Which requests the canary decides |";
    let rows = rows_under(TRY_A_CHANGE, heading).expect("the three canary forms");
    let forms = ["percent", "tenants", "header"];
    assert_eq!(rows.len(), forms.len());
    let stages = StageRegistry::builtin().stating_tenants();
    for (row, form) in rows.into_iter().zip(forms) {
        assert_eq!(spans(row, 1).next(), Some(form));
        let selector = spans(row, 2).next().expect("the canary selector");
        assert_eq!(selector.split_once(':').map(|(key, _)| key), Some(form));
        let declaration = spans(row, 3)
            .find(|span| span.starts_with("tenants:") || span.starts_with("view:"))
            .unwrap_or_default();
        let text = format!("{before}{selector}{after}\n{declaration}");
        let spec: PolicySpec = serde_yaml::from_str(&text).expect("the example parses");
        if form == "tenants" {
            let canary = spec.bindings[0].canary.as_ref().expect("the canary");
            assert_eq!(canary.tenants, ["auth:acme"], "the gateway's tenant key");
        }
        spec.validate_in(&stages, &[])
            .unwrap_or_else(|error| panic!("{row}: {error}"));
    }
}

#[test]
fn the_pair_table_shows_which_profile_each_pick_or_refusal_traces() {
    let heading = "| Pair decision | No canary | Prefill only | Decode only | Both sides |";
    let rows = rows_under(TRY_A_CHANGE, heading).expect("profiles for pair picks and refusals");
    let mut spec = PolicySpec::pair_presets("round_robin", "round_robin").expect("pair presets");
    for (side, name) in [("prefill", "next-p"), ("decode", "next-d")] {
        let profile = spec.profiles[side].clone();
        spec.profiles.insert(name.into(), profile);
    }
    let stages = StageRegistry::builtin().following_first_decisions();
    let changes = [
        None,
        Some("prefill: next-p"),
        Some("decode: next-d"),
        Some("prefill: next-p, decode: next-d"),
    ];
    let engines = changes.map(|change| {
        spec.bindings[0].canary = change.map(|sides| {
            let rule = format!("profile: {{ {sides} }}\npercent: 100");
            serde_yaml::from_str(&rule).expect("a pair's canary")
        });
        spec.validate_in(&stages, &[]).expect("a pair binding")
    });

    let mut request = RequestFacts::default();
    request.model = "m";
    request.phase = Phase::Prefill;
    let mut prefills = [Candidate::ready(0, WorkerId(1), Role::Prefill)];
    let mut decodes = [Candidate::ready(0, WorkerId(2), Role::Decode)];
    prefills[0].pair_class = 1;
    decodes[0].pair_class = 1;
    let pool = PoolFacts::default();
    let prefill = Constraints::default();
    let mut decode = Constraints::default();
    decode.places = Some(&[0]);
    // Naming a second decode forces a refusal after the prefill pick.
    let cases = [
        ("Pair picked", 1, None),
        ("Prefill profile finds no worker", 0, None),
        (
            "All decode attempts refused after a prefill pick",
            1,
            Some(1),
        ),
    ];
    let expected = cases.map(|(outcome, count, target)| {
        let pools = PairPools::of(&prefills[..count], &decodes);
        decode.target_worker = target;
        let picked = count == 1 && target.is_none();
        let profiles = engines.each_ref().map(|engine| {
            let mut scratch = Scratch::new();
            let decision =
                engine.decide_pair(&request, &pool, pools, &prefill, &decode, &mut scratch);
            assert_eq!(decision.pick().is_some(), picked, "{outcome}");
            let at = decision.trace().made_under().expect("a profile ran");
            format!("`{}`", engine.profiles()[usize::from(at)].name)
        });
        format!("| {outcome} | {} |", profiles.join(" | "))
    });
    assert_eq!(rows, expected);
}

#[test]
fn the_canary_table_shows_which_presets_work_with_and_without_a_shadow() {
    let heading = "| Live profile | Canary profile | No shadow | With a `round_robin` shadow |";
    let rows = rows_under(TRY_A_CHANGE, heading).expect("the canary table");
    let preset = |name: &str| PolicySpec::preset(name).expect("a built-in preset");
    let accepted = |spec: &PolicySpec| match spec.validate() {
        Ok(_) => "Yes",
        Err(SpecError::NotInBuild { path, .. }) if path == "bindings[0].canary.profile" => "No",
        Err(error) => panic!("unexpected refusal: {error}"),
    };
    let mut expected = Vec::new();
    for (live, canary) in [("cache_aware", "least_load"), ("least_load", "cache_aware")] {
        let mut spec = preset(live);
        spec.profiles.extend(preset(canary).profiles);
        let share = format!("profile: {canary}\npercent: 5");
        spec.bindings[0].canary = Some(serde_yaml::from_str(&share).expect("a canary"));
        let without_shadow = accepted(&spec);
        spec.profiles.extend(preset("round_robin").profiles);
        spec.bindings[0].shadow = Some(ShadowSpec::Profile("round_robin".into()));
        let with_shadow = accepted(&spec);
        expected.push(format!(
            "| `{live}` | `{canary}` | {without_shadow} | {with_shadow} |"
        ));
    }
    assert_eq!(rows, expected);
}

#[test]
fn the_walk_of_a_table_of_stages_holds_each_rule_on_a_short_text() {
    let heading = "| Preset | Scorers | Picker |";
    let row = "| [`random`](#random) | None | `random` |";
    let table = format!("{heading}\n{RULE}\n{row}\n\nBehind the table.\n");
    // The page's form: the rows right under the ruled line, up to the first
    // line that is no row.
    assert_eq!(rows_under(&table, heading), Some(vec![row]));
    // A ruled line may align its columns, and set a space round a cell.
    for rule in ["|:---|---|---:|", "| :-- | - | :-: |"] {
        let aligned = format!("{heading}\n{rule}\n{row}\n");
        assert_eq!(rows_under(&aligned, heading), Some(vec![row]), "{rule}");
    }
    // With no ruled line the walk reads no table. A blank line is none, and
    // neither is a rule of fewer cells than the heading row, or of more.
    // Nor is a line with an empty cell, with a cell of colons alone, or
    // with no bar at its ends.
    let unruled = [
        "",
        "|---|---|",
        "|---|---|---|---|",
        "|---||---|",
        "|:::|:::|:::|",
        "--- | --- | ---",
    ];
    for rule in unruled {
        let page = format!("{heading}\n{rule}\n{row}\n");
        assert_eq!(rows_under(&page, heading), None, "{rule:?}");
    }
    // A table inside a fenced block is a block of text, where the fence
    // stands indented too.
    assert_eq!(rows_under(&format!("```text\n{table}```\n"), heading), None);
    let indented = format!("  ```text\n{table}  ```\n");
    assert_eq!(rows_under(&indented, heading), None);
    // The metrics are read off the declaration, a variant a line, behind an
    // attribute that shares the line.
    let source = "pub enum PowerOfTwoMetric {\n    /// One.\n    ExpectedWait,\n    \
                  #[doc = \"Two.\"] Requests,\n    ResidentTokens { request_tokens: u32 },\n}\n";
    assert_eq!(
        declared(source),
        ["ExpectedWait", "Requests", "ResidentTokens"]
    );
    assert!(declared("pub enum Other {\n    One,\n}\n").is_empty());
    // A metric's name is its variant's, whatever the variant holds.
    let resident = PowerOfTwoMetric::ResidentTokens { request_tokens: 1 };
    assert_eq!(metric(resident), "ResidentTokens");
}
