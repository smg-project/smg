//! The page of reference tables, held against what it lists. Its flag
//! table names each flag the standalone binary's own command line declares,
//! the two the parser adds among them, and no other: the discovery build's
//! flags stand on the service's page. Its refusal names, the ones a row of
//! its table explains and the ones a sentence behind the table lists, are
//! the names the engine keeps, each once. The page's three stage tables are
//! held in the root, with the stages' page's.

use std::{fs, path::Path};

use crate::{
    declared, flag_rows, kept_names, reference_tables, spans, table, COMMAND_LINE, PARSERS_OWN,
};

/// The heading row of the page's table of refusal names: two cells.
const NAMES: &str = "| Name | When |";

/// The words that open the sentence of the names the table leaves out.
const OTHERS: &str = "The other names of the set are ";

#[test]
fn the_reference_tables_name_each_flag_of_the_binarys_own_command_line() {
    let page = fs::read_to_string(reference_tables()).expect("the page is readable");
    let held: Vec<String> = declared(COMMAND_LINE).collect();
    let named: Vec<&str> = flag_rows(&page)
        .into_iter()
        .flat_map(|row| spans(row, 1))
        .collect();
    let left_out: Vec<&str> = held
        .iter()
        .map(String::as_str)
        .chain(PARSERS_OWN)
        .filter(|flag| !named.contains(flag))
        .collect();
    let gone: Vec<&str> = named
        .iter()
        .copied()
        .filter(|name| !PARSERS_OWN.contains(name) && !held.iter().any(|flag| flag == name))
        .collect();
    assert!(
        !held.is_empty() && left_out.is_empty() && gone.is_empty(),
        "the reference tables' flag table leaves out {left_out:?}, and it names {gone:?}, which \
         the binary's own command line does not declare"
    );
}

#[test]
fn the_reference_tables_list_each_refusal_name_the_engine_keeps() {
    let page = fs::read_to_string(reference_tables()).expect("the page is readable");
    let source =
        fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine/decision.rs"))
            .expect("the engine's source is readable");
    // A row of the table explains a name; one sentence behind the table
    // lists the rest.
    let names: Vec<&str> = table(&page, NAMES, 1)
        .into_iter()
        .chain(
            page.lines()
                .filter(|row| row.starts_with(OTHERS))
                .flat_map(|row| row.split('`').skip(1).step_by(2)),
        )
        .collect();
    let faults = kept_names::faults(&names, kept_names::kept(&source));
    assert!(
        faults.is_empty(),
        "the reference tables' refusal names are not the engine's:\n{}",
        faults.join("\n")
    );
}
