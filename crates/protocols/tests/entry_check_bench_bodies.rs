//! Checks that the body every `bench_family::<T>` call in
//! `benches/entry_check.rs` passes is a `const NAME_BODY: &str` with a
//! one-line literal, and that the literal appears byte for byte in
//! `tests/allocation_pins.rs`.
//!
//! Checks substring containment in `tests/allocation_pins.rs` only: it holds
//! neither row names nor request types, and reads nothing else of
//! `tests/allocation_pins.rs`, which may hold additional bodies or code in any
//! form.

use std::collections::{BTreeMap, BTreeSet};

const BENCH_SRC: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/benches/entry_check.rs"
));
const PINS_SRC: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/allocation_pins.rs"
));
const VALIDATED_SRC: &str = include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/validated.rs"));

#[test]
fn every_entry_check_bench_body_appears_in_allocation_pins() {
    let code_lines: Vec<&str> = BENCH_SRC
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect();

    let mut bodies = BTreeMap::new();
    let mut iter = code_lines.iter().copied();
    while let Some(line) = iter.next() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("const ") else {
            continue;
        };
        let Some((name, after_eq)) = rest.split_once(": &str =") else {
            continue;
        };
        let name = name.trim();
        assert!(
            name.ends_with("_BODY"),
            "benches/entry_check.rs const {name}: &str must end with _BODY"
        );
        let rhs = after_eq.trim();
        let raw = if rhs.is_empty() {
            iter.next().map(str::trim).unwrap_or_default()
        } else {
            rhs
        };
        let literal = raw
            .strip_suffix(';')
            .unwrap_or_else(|| {
                panic!(
                    "benches/entry_check.rs {name} must end its line with ';': a one-line literal and no trailing comment"
                )
            })
            .trim();
        let is_str_lit = (literal.starts_with('"') && literal.ends_with('"'))
            || (literal.starts_with('r') && (literal.ends_with('"') || literal.ends_with('#')));
        assert!(
            is_str_lit,
            "benches/entry_check.rs {name} must be a single-line string literal, got {literal:?}"
        );
        assert!(
            bodies.insert(name, literal).is_none(),
            "duplicate body constant {name} in benches/entry_check.rs"
        );
    }
    assert!(
        !bodies.is_empty(),
        "no *_BODY constants found in benches/entry_check.rs"
    );

    let code = code_lines.join("\n");
    let mut used = BTreeSet::new();
    for chunk in code.split("bench_family::<").skip(1) {
        let (_, after_open) = chunk
            .split_once('(')
            .expect("malformed bench_family::<...> call in benches/entry_check.rs");
        let (args, _) = after_open
            .split_once(");")
            .expect("missing ');' after bench_family::<...> call in benches/entry_check.rs");
        let body_arg = args
            .trim_end()
            .trim_end_matches(',')
            .rsplit(',')
            .next()
            .map(str::trim)
            .unwrap_or_default();
        assert!(
            bodies.contains_key(body_arg),
            "benches/entry_check.rs bench_family call ({}) must pass, as its last argument, a `const NAME_BODY: &str` line this test reads",
            args.trim()
        );
        used.insert(body_arg);
    }
    for &name in bodies.keys() {
        assert!(
            used.contains(name),
            "benches/entry_check.rs constant {name} is not passed to any bench_family::<T> call"
        );
    }

    for (name, literal) in &bodies {
        assert!(
            PINS_SRC.contains(literal),
            "benches/entry_check.rs {name} ({literal}) is missing from tests/allocation_pins.rs"
        );
    }
}

fn const_usize_expr<'a>(src: &'a str, name: &str) -> Option<&'a str> {
    let prefix = format!("const {name}: usize =");
    src.lines()
        .map(str::trim)
        .filter(|line| !line.starts_with("//"))
        .find_map(|line| line.strip_prefix(&prefix))
        .and_then(|rhs| rhs.trim().strip_suffix(';'))
        .map(str::trim)
}

#[test]
fn offload_bench_body_size_matches_parse_offload_threshold() {
    let bench = const_usize_expr(BENCH_SRC, "OFFLOAD_BODY_BYTES");
    let validated = const_usize_expr(VALIDATED_SRC, "PARSE_OFFLOAD_MIN_BYTES");
    assert!(
        bench.is_some(),
        "missing `const OFFLOAD_BODY_BYTES: usize = ...;` in benches/entry_check.rs"
    );
    assert!(
        validated.is_some(),
        "missing `const PARSE_OFFLOAD_MIN_BYTES: usize = ...;` in src/validated.rs"
    );
    assert_eq!(
        bench, validated,
        "benches/entry_check.rs OFFLOAD_BODY_BYTES must match src/validated.rs PARSE_OFFLOAD_MIN_BYTES"
    );
}
