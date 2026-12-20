//! No stock stage or policy reads the age a row states of its report.

#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use std::{
    fs,
    path::{Path, PathBuf},
};

/// The Rust files under `folder` that name the age a row states of its
/// report, each by its path. A longer name that ends in the field's is no
/// naming of it.
fn names_the_report_age(folder: &Path, named: &mut Vec<PathBuf>) {
    let entries = fs::read_dir(folder).expect("a folder of the crate's source");
    for entry in entries {
        let path = entry.expect("an entry of the folder").path();
        if path.is_dir() {
            names_the_report_age(&path, named);
        } else if path.extension().is_some_and(|kind| kind == "rs") {
            let text = fs::read_to_string(&path).expect("a source file");
            let names = text.match_indices("report_age_ms").any(|(at, _)| {
                let before = at.checked_sub(1).and_then(|at| text.as_bytes().get(at));
                before != Some(&b'_')
            });
            if names {
                named.push(path);
            }
        }
    }
}

/// No stock stage and no stock policy names the age a row states of its
/// report (`LoadRow::report_age_ms`): each judges a report by its sample's
/// instant. The age is stamped for the readers outside them: a plugin's
/// view and a stage of a host's own. A stock stage that begins to read the
/// field fails here first, so the engine's rule on the rows it stamps is
/// read again with it.
#[test]
fn no_stock_stage_or_policy_names_a_rows_report_age() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut named = Vec::new();
    for folder in ["stages", "policies"] {
        names_the_report_age(&source.join(folder), &mut named);
    }
    assert_eq!(named, Vec::<PathBuf>::new(), "a stock stage names the age");

    // The walk finds a naming where one stands: a plugin's view reads the age.
    let mut read = Vec::new();
    names_the_report_age(&source.join("plugins"), &mut read);
    assert!(
        read.iter().any(|path| path.ends_with("wasm/view.rs")),
        "the walk finds the view that reads the age"
    );
}
