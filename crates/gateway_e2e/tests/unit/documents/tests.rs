use std::{
    env,
    os::unix::fs::{symlink, PermissionsExt},
    path::Component,
};

use super::*;

fn built_gateway() -> Result<PathBuf> {
    // Test executables live in the profile's deps folder, one level below smg.
    let here = env::current_exe()?;
    let profile = here
        .parent()
        .and_then(Path::parent)
        .context("finding the build folder")?;
    bed::program(&profile.join("smg"))
}

/// `path` written from the current folder.
fn relative(path: &Path) -> Result<PathBuf> {
    let here = env::current_dir()?;
    let shared = here
        .components()
        .zip(path.components())
        .take_while(|(a, b)| a == b)
        .count();
    let up = here.components().skip(shared).map(|_| Component::ParentDir);
    Ok(up.chain(path.components().skip(shared)).collect())
}

fn stand_in(dir: &Path, script: &str) -> Result<PathBuf> {
    let gateway = dir.join("smg");
    fs::write(&gateway, format!("#!/bin/sh\n{script}"))?;
    fs::set_permissions(&gateway, fs::Permissions::from_mode(0o700))?;
    Ok(gateway)
}

#[test]
fn a_refusal_requires_the_check_command_a_nonzero_exit_and_a_reason() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("spec.yaml"), "unknown: field")?;
    let read = |command: &str, fields: &str| {
        let case = format!("kind: refused\ncommand: smg {command}\nspec: spec.yaml\n{fields}");
        fs::write(dir.path().join("case.yaml"), case)?;
        read_case(dir.path())
    };
    let valid = "exit: 1\ncontains: [unknown]";
    read(CHECK, valid)?;
    assert!(read(PRINT, valid).is_err());
    for fields in [
        "exit: 0\ncontains: [unknown]",
        "exit: 1\ncontains: []",
        "exit: 1\ncontains: [unknown, ' ']",
    ] {
        assert!(read(CHECK, fields).is_err(), "{fields}");
    }
    Ok(())
}

#[test]
fn a_selection_keeps_each_name_once_and_rejects_unknown_names() -> Result<()> {
    let name = "syntax/unknown-key".to_owned();
    let cases = load(&[name.clone(), name.clone()])?;
    assert_eq!(cases.len(), 1);
    assert!(cases.contains_key(&name));

    let missing = "syntax/no-such-case";
    let Err(error) = load(&[name, missing.to_owned()]) else {
        bail!("unknown case accepted");
    };
    assert!(error.to_string().contains(missing), "{error:#}");
    Ok(())
}

#[tokio::test]
#[ignore = "requires smg in the test profile"]
async fn every_document_case_passes_against_smg() -> Result<()> {
    let cases = load(&[])?;
    let gateway = built_gateway()?;
    let out = tempfile::tempdir()?;
    let count = cases.len();
    let outcomes = run_cases(cases, &gateway, out.path(), 4).await?;
    assert_eq!(outcomes.len(), count);
    let failed: Vec<_> = outcomes.iter().filter(|case| !case.passed()).collect();
    if !failed.is_empty() {
        bail!(
            "{failed:#?}\nThe run folder is kept at {}",
            out.keep().display()
        );
    }
    Ok(())
}

#[tokio::test]
#[ignore = "requires smg in the test profile"]
async fn changing_one_expected_text_fails_each_of_five_refusals() -> Result<()> {
    let names = [
        "syntax/unknown-key",
        "bindings/unknown-profile",
        "profiles/sample-range",
        "view/boundary-order",
        "rates/burst-range",
    ]
    .map(str::to_owned);
    let mut cases = load(&names)?;
    let gateway = built_gateway()?;
    let out = tempfile::tempdir()?;
    for (name, case) in &mut cases {
        let dir = out.path().join("original").join(name);
        fs::create_dir_all(&dir)?;
        case.check(&gateway, &dir)
            .await
            .with_context(|| format!("original case {name}"))?;
        let Case::Refused { contains, .. } = case else {
            bail!("expected a refusal in {name}");
        };
        contains
            .last_mut()
            .context("no expected text")?
            .clone_from(name);
    }
    let outcomes = run_cases(cases, &gateway, &out.path().join("changed"), 2).await?;
    assert_eq!(outcomes.len(), names.len());
    assert_eq!(suite::exit_code(&outcomes), suite::A_CELL_FAILED);
    for outcome in outcomes {
        let missing = format!("stderr did not contain {:?}", outcome.name);
        assert!(
            matches!(&outcome.findings[..], [reason] if reason.contains(&missing)),
            "{outcome:?}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_relative_gateway_path_reaches_each_case_folder_whole() -> Result<()> {
    let (programs, out) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let gateway = stand_in(programs.path(), "echo \"$0\"\nexit 1")?;
    let names = ["syntax/unknown-key".to_owned()];
    let (_, _, outcomes) = run(&relative(&gateway)?, &names, Some(out.path()), Some(1)).await?;
    let [outcome] = outcomes.as_slice() else {
        bail!("expected one result, got {outcomes:?}");
    };
    let started = files::read_document(&outcome.dir.join("check.stdout"))?;
    let whole = format!("{}\n", gateway.canonicalize()?.display());
    assert_eq!(String::from_utf8(started)?, whole, "{outcome:?}");
    Ok(())
}

#[tokio::test]
async fn io_errors_abort_while_an_observed_mismatch_fails_a_case() -> Result<()> {
    for (name, mode, script, expected) in [
        (
            "syntax/unknown-key",
            0o600,
            "#!/bin/sh\nexit 1",
            Err("starting smg"),
        ),
        (
            "flags/resident-tokens",
            0o700,
            "#!/no-such-interpreter\nexit 1",
            Err("starting smg"),
        ),
        (
            "syntax/unknown-key",
            0o700,
            "#!/bin/sh\n/bin/rm check.stderr || exit 3\nexit 1",
            Err("check.stderr"),
        ),
        (
            "syntax/unknown-key",
            0o700,
            "#!/bin/sh\n/bin/rm check.stderr && /bin/mkdir check.stderr || exit 3\nexit 1",
            Err("check.stderr"),
        ),
        (
            "syntax/unknown-key",
            0o700,
            "#!/bin/sh\nexit 3",
            Ok(suite::A_CELL_FAILED),
        ),
    ] {
        let root = tempfile::tempdir()?;
        let gateway = root.path().join("smg");
        fs::write(&gateway, script)?;
        fs::set_permissions(&gateway, fs::Permissions::from_mode(mode))?;
        let out = root.path().join("out");
        let result = run(&gateway, &[name.to_owned()], Some(&out), Some(1)).await;
        match expected {
            Err(message) => {
                let error = result.expect_err("an I/O error must fail the run");
                assert!(error.is::<io::Error>(), "{error:#}");
                assert!(format!("{error:#}").contains(message), "{error:#}");
            }
            Ok(code) => {
                let (_, _, outcomes) = result?;
                assert_eq!(outcomes.len(), 1);
                assert_eq!(suite::exit_code(&outcomes), code);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_named_run_folder_is_made_kept_and_refused_once_it_holds_files() -> Result<()> {
    let (programs, root) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let gateway = stand_in(programs.path(), "exit 1")?;
    let out = root.path().join("runs").join("documents");
    let names = ["syntax/unknown-key".to_owned()];
    let (dir, made, outcomes) = run(&gateway, &names, Some(&out), Some(1)).await?;
    assert_eq!(dir, out.canonicalize()?);
    assert!(made.is_none(), "a named folder has no cleanup handle");
    let [outcome] = outcomes.as_slice() else {
        bail!("expected one result, got {outcomes:?}");
    };
    assert!(outcome.dir.join("check.stderr").is_file(), "{outcome:?}");

    let Err(error) = run(&gateway, &names, Some(&out), Some(1)).await else {
        bail!("a run folder that holds files was accepted");
    };
    assert!(error.to_string().contains("is not empty"), "{error:#}");
    Ok(())
}

#[test]
fn a_named_run_folder_must_be_apart_from_the_fixtures() -> Result<()> {
    let root = tempfile::tempdir()?;
    let fixtures = root.path().join("fixtures");
    fs::create_dir(&fixtures)?;
    let alias = root.path().join("alias");
    symlink(&fixtures, &alias)?;
    for (out, overlaps) in [
        (root.path().to_path_buf(), true),
        (fixtures.clone(), true),
        (fixtures.join("results"), true),
        (alias.join("results"), true),
        (root.path().join("fixtures-results"), false),
        (fixtures.join("missing/group/../../../results"), false),
    ] {
        let error = new_or_empty(&out, &fixtures).err();
        let reason = error.as_ref().map(ToString::to_string);
        assert_eq!(
            reason.as_ref().map(|text| text.contains("are not apart")),
            overlaps.then_some(true),
            "{}: {error:?}",
            out.display()
        );
    }
    assert!(fs::read_dir(&fixtures)?.next().is_none());
    Ok(())
}

#[test]
fn a_named_run_folder_distinguishes_an_entry_from_a_read_error() -> Result<()> {
    let out = Path::new("output");
    for (entries, expected) in [
        (Ok(None), None),
        (Ok(Some(Ok(()))), Some("is not empty")),
        (
            Err(io::Error::other("cannot open folder")),
            Some("cannot open folder"),
        ),
        (
            Ok(Some(Err(io::Error::other("cannot read entry")))),
            Some("cannot read entry"),
        ),
    ] {
        let error = require_empty(out, entries.map(Option::into_iter)).err();
        match expected {
            None => assert!(error.is_none(), "{error:?}"),
            Some(expected) => {
                let error = error.context("expected the folder check to fail")?;
                assert!(format!("{error:#}").contains(expected), "{error:#}");
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn every_case_folder_is_ready_before_any_gateway_command_starts() -> Result<()> {
    for blocked in [None, Some("a"), Some("z")] {
        let root = tempfile::tempdir()?;
        let out = root.path().join("out");
        fs::create_dir(&out)?;
        if let Some(group) = blocked {
            fs::write(out.join(group), "")?;
        }
        let gateway = stand_in(root.path(), ": > \"$0.started\"\necho reason >&2\nexit 1")?;
        let cases = ["a/check", "z/check"]
            .into_iter()
            .map(|name| {
                let case = Case::Refused {
                    input: "input.yaml",
                    bytes: Vec::new(),
                    exit: 1,
                    contains: vec!["reason".to_owned()],
                };
                (name.to_owned(), case)
            })
            .collect();
        let result = run_cases(cases, &gateway, &out, 1).await;
        let reason = result.as_ref().err().map(ToString::to_string);
        let expected =
            blocked.map(|group| format!("creating {}", out.join(group).join("check").display()));
        assert_eq!(reason, expected, "{result:?}");
        assert_eq!(
            gateway.with_extension("started").exists(),
            blocked.is_none()
        );
    }
    Ok(())
}

#[tokio::test]
async fn a_refusal_cannot_match_a_phrase_from_the_case_path() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gateway = stand_in(out.path(), "echo \"cannot parse $5\" >&2\nexit 1")?;
    fs::write(out.path().join("spec.missing_field"), "filters: []")?;
    fs::write(
        out.path().join("case.yaml"),
        "kind: refused
command: smg --check-policy-spec
spec: spec.missing_field
exit: 1
contains: [missing_field]
",
    )?;
    let dir = out.path().join("missing_field");
    fs::create_dir(&dir)?;
    let error = read_case(out.path())?
        .check(&gateway, &dir)
        .await
        .expect_err("a filename alone cannot supply the reason");
    assert!(
        error
            .to_string()
            .contains("stderr did not contain \"missing_field\""),
        "{error:#}"
    );
    Ok(())
}

#[tokio::test]
async fn refusals_require_the_exact_status_and_every_phrase_on_stderr() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gateway = stand_in(out.path(), "echo reason\necho 'bad field' >&2\nexit 1")?;
    let rows = [
        ("bad-status", 2, ["bad", "field"], Some("expected exit 2")),
        (
            "missing-first",
            1,
            ["reason", "field"],
            Some("stderr did not contain \"reason\""),
        ),
        (
            "missing-last",
            1,
            ["bad", "reason"],
            Some("stderr did not contain \"reason\""),
        ),
        ("pass", 1, ["bad", "field"], None),
    ];
    let cases = rows
        .iter()
        .map(|&(name, exit, contains, _)| {
            let case = Case::Refused {
                input: "input.yaml",
                bytes: b"unknown: field".to_vec(),
                exit,
                contains: contains.map(str::to_owned).into(),
            };
            (name.to_owned(), case)
        })
        .collect();
    let outcomes = run_cases(cases, &gateway, out.path(), 1).await?;
    assert_eq!(suite::exit_code(&outcomes), suite::A_CELL_FAILED);
    assert_eq!(outcomes.len(), rows.len());
    for (outcome, (name, _, _, expected)) in outcomes.iter().zip(rows) {
        assert_eq!(outcome.name, name);
        match expected {
            None => assert!(outcome.passed(), "{outcome:?}"),
            Some(expected) => assert!(
                matches!(&outcome.findings[..], [reason] if reason.contains(expected)),
                "{outcome:?}"
            ),
        }
    }
    Ok(())
}

#[tokio::test]
async fn matching_yaml_cannot_hide_a_failed_print() -> Result<()> {
    let out = tempfile::tempdir()?;
    // smg can print the complete document before reporting its refusal.
    let gateway = stand_in(out.path(), "echo 'a: 1'\nexit 1")?;
    let case = Case::Printed {
        flags: Vec::new(),
        expected: serde_yaml::from_str("a: 1")?,
    };
    let error = case
        .check(&gateway, out.path())
        .await
        .expect_err("the print failed");
    let message = format!("{error:#}");
    assert!(
        message.starts_with(PRINT) && message.contains("expected exit 0"),
        "{message}"
    );
    Ok(())
}

#[tokio::test]
async fn compares_parsed_yaml_and_checks_the_original_output() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gateway = stand_in(
        out.path(),
        r#"case "$1" in
    --print-policy-spec) echo '{b: 2, a: 1}' ;;
    --check-policy-spec)
        IFS= read -r line < "$5" && [ "$line" = '{b: 2, a: 1}' ] && echo checked ;;
    *) exit 2 ;;
esac
"#,
    )?;
    let case = |expected| Case::Printed {
        flags: Vec::new(),
        expected,
    };
    let pass = out.path().join("pass");
    fs::create_dir(&pass)?;
    case(serde_yaml::from_str("a: 1\nb: 2")?)
        .check(&gateway, &pass)
        .await?;
    assert!(files::log_holds(&pass.join("check.stdout"), "checked"));

    let fail = out.path().join("fail");
    fs::create_dir(&fail)?;
    let changed: Value = serde_yaml::from_str("a: '1'\nb: 2")?;
    let error = case(changed.clone())
        .check(&gateway, &fail)
        .await
        .expect_err("a string cannot stand for a number");
    assert!(error.to_string().contains("different YAML"), "{error:#}");
    let saved = files::read_document(&fail.join("expected.yaml"))?;
    assert_eq!(serde_yaml::from_slice::<Value>(&saved)?, changed);
    Ok(())
}

#[tokio::test]
async fn a_matching_print_fails_if_the_gateway_refuses_it() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gateway = stand_in(
        out.path(),
        r#"case "$1" in
    --print-policy-spec) echo "policy: $3" ;;
    --check-policy-spec) echo "no profiles" >&2; exit 1 ;;
    *) exit 2 ;;
esac
"#,
    )?;
    let case = Case::Printed {
        flags: vec!["--policy".into(), "manual".into()],
        expected: serde_yaml::from_str("policy: manual")?,
    };
    let error = case
        .check(&gateway, out.path())
        .await
        .expect_err("the gateway refused the matching print");
    let message = format!("{error:#}");
    assert!(
        message.starts_with(CHECK) && message.contains("no profiles"),
        "{message}"
    );
    Ok(())
}
