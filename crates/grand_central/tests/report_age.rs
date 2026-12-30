#![expect(clippy::expect_used, reason = "tests that stop on a broken setup")]

use std::{
    fs,
    path::{Path, PathBuf},
};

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

/// No stock stage or policy names `LoadRow::report_age_ms`; each judges a report by its sample's
/// instant; the age is stamped for plugin views and a host's own stages.
#[test]
fn no_stock_stage_or_policy_names_a_rows_report_age() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut named = Vec::new();
    for folder in ["stages", "policies"] {
        names_the_report_age(&source.join(folder), &mut named);
    }
    assert_eq!(named, Vec::<PathBuf>::new(), "a stock stage names the age");

    let mut read = Vec::new();
    names_the_report_age(&source.join("plugins"), &mut read);
    assert!(
        read.iter().any(|path| path.ends_with("wasm/view.rs")),
        "the walk finds the view that reads the age"
    );
}
