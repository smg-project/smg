use std::path::Path;

use clap::{error::ErrorKind, CommandFactory, Parser};

use super::{Operation, Spec};

fn parse(args: &[&str]) -> Result<Spec, clap::Error> {
    let mut full = vec![
        "spec",
        "--controller",
        "http://127.0.0.1:30101",
        "--principal",
        "operator",
    ];
    full.extend_from_slice(args);
    Spec::try_parse_from(full)
}

#[test]
fn spec_command_passes_clap_debug_assert_and_lists_only_get_and_apply() {
    Spec::command().debug_assert();
    let help = Spec::command().render_help().to_string();
    assert!(help.contains("get"), "{help}");
    assert!(help.contains("apply"), "{help}");
    assert!(!help.contains("rollback"), "{help}");
    assert!(!help.contains("roll back"), "{help}");

    let mut command = Spec::command();
    let apply_help = command
        .find_subcommand_mut("apply")
        .expect("apply subcommand")
        .render_help()
        .to_string();
    assert!(apply_help.contains("--dry-run"), "{apply_help}");
    assert!(apply_help.contains("--expected-digest"), "{apply_help}");
    assert!(!apply_help.contains("--unguarded"), "{apply_help}");
}

#[test]
fn spec_accepts_get_and_dry_run_apply_with_optional_expected_digest() {
    let parsed = parse(&["get"]).expect("get parses");
    assert!(matches!(parsed.operation, Operation::Get));

    let parsed = parse(&["apply", "policy.yaml", "--dry-run"]).expect("dry-run apply parses");
    assert!(matches!(
        parsed.operation,
        Operation::Apply {
            file,
            dry_run: true,
            expected_digest: None,
            ..
        } if file == Path::new("policy.yaml")
    ));

    let parsed = parse(&[
        "apply",
        "--dry-run",
        "--expected-digest",
        "sha256:abc",
        "policy.yaml",
    ])
    .expect("guarded dry-run apply parses");
    assert!(matches!(
        parsed.operation,
        Operation::Apply {
            file,
            dry_run: true,
            expected_digest: Some(digest),
            ..
        } if file == Path::new("policy.yaml") && digest == "sha256:abc"
    ));
}

#[test]
fn spec_refuses_rollback_unguarded_and_apply_without_dry_run() {
    for (args, expected_kind, expected_text) in [
        (
            &["rollback", "1"][..],
            ErrorKind::InvalidSubcommand,
            "rollback",
        ),
        (
            &["apply", "policy.yaml"],
            ErrorKind::MissingRequiredArgument,
            "--dry-run",
        ),
        (
            &["apply", "policy.yaml", "--expected-digest", "sha256:abc"],
            ErrorKind::MissingRequiredArgument,
            "--dry-run",
        ),
        (
            &["apply", "policy.yaml", "--unguarded"],
            ErrorKind::UnknownArgument,
            "--unguarded",
        ),
        (
            &["apply", "--dry-run", "--unguarded", "policy.yaml"],
            ErrorKind::UnknownArgument,
            "--unguarded",
        ),
        (
            &["apply", "policy.yaml", "--dry-run", "--expected-digest", ""],
            ErrorKind::InvalidValue,
            "--expected-digest",
        ),
    ] {
        let Err(error) = parse(args) else {
            panic!("{args:?} must fail CLI parse");
        };
        assert_eq!(error.kind(), expected_kind, "{args:?}: {error}");
        let rendered = error.to_string();
        assert!(rendered.contains(expected_text), "{args:?}: {rendered}");
    }
}
