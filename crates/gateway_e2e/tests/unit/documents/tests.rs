use std::{
    env,
    os::unix::fs::PermissionsExt,
    path::Component,
    sync::{Arc, Barrier},
};

use super::*;

fn built_gateway() -> Result<Option<PathBuf>> {
    // Test executables live in the profile's deps folder, one level below smg.
    let here = env::current_exe()?;
    let profile = here
        .parent()
        .and_then(Path::parent)
        .context("finding the build folder")?;
    let gateway = profile.join("smg");
    Ok(gateway.try_exists()?.then_some(gateway))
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
async fn every_document_case_reads_and_runs_when_smg_is_built() -> Result<()> {
    let cases = load(&[])?;
    let Some(gateway) = built_gateway()? else {
        return Ok(());
    };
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
    let Some(gateway) = built_gateway()? else {
        return Ok(());
    };
    let out = tempfile::tempdir()?;
    for (name, case) in &mut cases {
        case.check(&gateway, &out.path().join("original").join(name))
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
async fn a_named_run_folder_is_made_kept_and_refused_once_it_holds_files() -> Result<()> {
    let (programs, root) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let gateway = stand_in(programs.path(), "exit 1")?;
    let out = root.path().join("runs").join("documents");
    let names = ["syntax/unknown-key".to_owned()];
    let (dir, made, outcomes) = run(&gateway, &names, Some(&out), Some(1)).await?;
    assert_eq!(dir, out);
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
    let error = read_case(out.path())?
        .check(&gateway, &out.path().join("missing_field"))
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
    let refusal = |exit, text: &str| Case::Refused {
        input: "input.yaml",
        bytes: b"unknown: field".to_vec(),
        exit,
        contains: vec!["bad".to_owned(), text.to_owned()],
    };
    let cases = BTreeMap::from([
        ("bad-status".to_owned(), refusal(2, "field")),
        ("only-on-stdout".to_owned(), refusal(1, "reason")),
        ("pass".to_owned(), refusal(1, "field")),
    ]);
    let outcomes = run_cases(cases, &gateway, out.path(), 1).await?;
    let [bad_status, only_on_stdout, pass] = outcomes.as_slice() else {
        bail!("expected all three results, got {outcomes:?}");
    };
    assert!(pass.passed(), "{pass:?}");
    assert_eq!(suite::exit_code(&outcomes), suite::A_CELL_FAILED);
    for (outcome, missing) in [
        (bad_status, "expected exit 2"),
        (only_on_stdout, "stderr did not contain \"reason\""),
    ] {
        assert!(
            matches!(&outcome.findings[..], [reason] if reason.contains(missing)),
            "{outcome:?}"
        );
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
    case(serde_yaml::from_str("a: 1\nb: 2")?)
        .check(&gateway, &pass)
        .await?;
    assert!(files::log_holds(&pass.join("check.stdout"), "checked"));

    let fail = out.path().join("fail");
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

#[tokio::test]
async fn an_invocation_retries_while_the_gateway_file_is_open_for_writing() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gateway = stand_in(out.path(), "echo 'bad field' >&2\nexit 1")?;
    let writer = fs::OpenOptions::new().write(true).open(&gateway)?;
    let ready = Arc::new(Barrier::new(2));
    let wait = Arc::clone(&ready);
    let holder = thread::spawn(move || {
        wait.wait();
        thread::sleep(Duration::from_millis(50));
        drop(writer);
    });
    ready.wait();
    let case = Case::Refused {
        input: "input.yaml",
        bytes: b"unknown: field".to_vec(),
        exit: 1,
        contains: vec!["bad field".to_owned()],
    };
    let checked = case.check(&gateway, &out.path().join("run")).await;
    let joined = holder.join();
    checked?;
    assert!(joined.is_ok());
    Ok(())
}
