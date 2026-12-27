use std::{fs, path::Path};

use smg_grand_central::engine::refuses_under;

use crate::{extending, table};

const HEADING: &str = "| Name | Name | Name | Name |";

const KEPT: &str = "pub(crate) const KEPT: [&str; ";

pub(super) fn kept(source: &str) -> Option<usize> {
    let (_, rest) = source.split_once(KEPT)?;
    let (count, _) = rest.split_once("] = [")?;
    count.parse().ok()
}

fn listed(page: &str) -> Vec<&str> {
    (1..=4)
        .flat_map(|cell| table(page, HEADING, cell))
        .collect()
}

pub(super) fn faults(names: &[&str], kept: Option<usize>) -> Vec<String> {
    let mut faults = Vec::new();
    for (at, name) in names.iter().enumerate() {
        if !refuses_under(name) {
            faults.push(format!("`{name}` is no name the engine keeps"));
        }
        if names.iter().take(at).any(|earlier| earlier == name) {
            faults.push(format!("`{name}` stands twice"));
        }
    }
    match kept {
        Some(count) if count == names.len() => {}
        Some(count) => faults.push(format!(
            "the table lists {} names, and the engine keeps {count}",
            names.len()
        )),
        None => faults.push("the engine's source opens no array of kept names".to_owned()),
    }
    faults
}

#[test]
fn the_extending_page_lists_each_refusal_name_the_engine_keeps() {
    let page = fs::read_to_string(extending()).expect("the extending page is readable");
    let source =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine/decision.rs"))
            .expect("the engine's source is readable");
    let faults = faults(&listed(&page), kept(&source));
    assert!(
        faults.is_empty(),
        "the extending page's table of refusal names is not the engine's:\n{}",
        faults.join("\n")
    );
}

#[test]
fn the_check_of_the_names_holds_each_rule_on_a_short_text() {
    let page = |rows: &str| format!("{HEADING}\n|---|---|---|---|\n{rows}\n\nBehind the table.\n");
    let two_rows = page(
        "| `binding` | `none` | `budget` | `admits` |\n| `wires` | plain | `places` | `vision` |",
    );
    let names = listed(&two_rows);
    assert_eq!(
        names,
        ["binding", "wires", "none", "budget", "places", "admits", "vision"]
    );
    assert!(faults(&names, Some(7)).is_empty());
    assert_eq!(faults(&names, Some(8)).len(), 1);
    assert_eq!(faults(&names, None).len(), 1);
    let wrong = page("| `binding` | `least-load` | `binding` | plain |");
    let names = listed(&wrong);
    assert_eq!(names, ["binding", "least-load", "binding"]);
    assert_eq!(faults(&names, Some(3)).len(), 2);
    assert_eq!(kept("pub(crate) const KEPT: [&str; 28] = [\n"), Some(28));
    assert_eq!(kept("pub(crate) const KEPT: [&str; N] = [\n"), None);
    assert_eq!(kept("const OTHER: [&str; 2] = [\n"), None);
}
