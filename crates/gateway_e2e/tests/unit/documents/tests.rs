use std::{env, os::unix::fs::PermissionsExt, path::Component};

use super::*;

fn built_program(name: &str) -> Result<Option<PathBuf>> {
    // Test binaries sit under `target/<profile>/deps/` (or deeper under a cache wrapper).
    let here = env::current_exe()?;
    for dir in here.ancestors().skip(1).take(5) {
        let binary = dir.join(name);
        if binary.try_exists()? && binary.is_file() {
            return Ok(Some(binary));
        }
    }
    Ok(None)
}

fn resolved(gateway: PathBuf) -> Programs {
    Programs {
        gateway,
        controller: None,
        mock_worker: None,
    }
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

fn stand_in(dir: &Path, name: &str, script: &str) -> Result<PathBuf> {
    let program = dir.join(name);
    fs::write(&program, format!("#!/bin/sh\n{script}"))?;
    fs::set_permissions(&program, fs::Permissions::from_mode(0o700))?;
    Ok(program)
}

#[test]
fn a_refusal_requires_a_supported_command_nonzero_exit_and_reason() -> Result<()> {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("spec.yaml"), "unknown: field")?;
    let read = |body: &str| {
        fs::write(dir.path().join("case.yaml"), body)?;
        read_case(dir.path())
    };
    read("kind: refused\ncommand: smg --check-policy-spec\nspec: spec.yaml\nexit: 1\ncontains: [unknown]")?;
    read("kind: refused\ncommand: smg-grand-central --spec-file\nspec: spec.yaml\nexit: 1\ncontains: [unknown]")?;
    read("kind: refused\ncommand: smg --print-policy-spec\nflags: [--backend, openai]\nexit: 1\ncontains: [openai]")?;

    for bad in [
        "kind: refused\ncommand: smg --unknown\nspec: spec.yaml\nexit: 1\ncontains: [unknown]",
        "kind: refused\ncommand: smg --check-policy-spec\nspec: spec.yaml\nexit: 0\ncontains: [unknown]",
        "kind: refused\ncommand: smg --check-policy-spec\nspec: spec.yaml\nexit: 1\ncontains: []",
        "kind: refused\ncommand: smg --check-policy-spec\nspec: spec.yaml\nexit: 1\ncontains: [unknown, ' ']",
        "kind: refused\ncommand: smg --check-policy-spec\nflags: [--policy, random]\nexit: 1\ncontains: [unknown]",
        "kind: refused\ncommand: smg --print-policy-spec\nspec: spec.yaml\nexit: 1\ncontains: [unknown]",
        "kind: refused\ncommand: smg --print-policy-spec\nflags: []\nexit: 1\ncontains: [unknown]",
        "kind: refused\ncommand: smg-grand-central --spec-file\nspec: spec.yaml\nflags: [--x]\nexit: 1\ncontains: [unknown]",
    ] {
        assert!(read(bad).is_err(), "{bad}");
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

#[test]
fn resolve_programs_only_looks_for_binaries_selected_cases_need() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let gw = stand_in(dir.path(), "smg", "exit 0")?;
    let absent = dir.path().join("absent");
    let programs = Programs {
        gateway: gw,
        controller: Some(absent.clone()),
        mock_worker: Some(absent),
    };

    let syntax = load(&["syntax/unknown-key".to_owned()])?;
    let res = resolve_programs(&programs, &syntax)?;
    assert!(res.controller.is_none());
    assert!(res.mock_worker.is_none());

    let ctl = load(&["controller/refusal-block".to_owned()])?;
    let err = resolve_programs(&programs, &ctl)
        .err()
        .context("absent controller should fail")?;
    assert!(err.to_string().contains("absent"), "{err:#}");

    let parity = load(&["flags/least-load".to_owned()])?;
    let err = resolve_programs(&programs, &parity)
        .err()
        .context("absent mock-worker should fail")?;
    assert!(err.to_string().contains("absent"), "{err:#}");
    Ok(())
}

#[tokio::test]
async fn every_document_case_reads_and_runs_when_binaries_are_built() -> Result<()> {
    let mut cases = load(&[])?;
    let Some(gateway) = built_program("smg")? else {
        return Ok(());
    };
    let controller = built_program("smg-grand-central")?;
    let mock_worker = built_program("mock-worker")?;
    if controller.is_none() {
        cases.retain(|_, case| !case.needs_controller());
    }
    if mock_worker.is_none() {
        for case in cases.values_mut() {
            if let Case::Printed { decisions, .. } = case {
                *decisions = None;
            }
        }
    }
    let programs = Programs {
        gateway,
        controller,
        mock_worker,
    };
    let out = tempfile::tempdir()?;
    let count = cases.len();
    let outcomes = run_cases(cases, &programs, out.path(), 4).await?;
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
    let Some(gateway) = built_program("smg")? else {
        return Ok(());
    };
    let programs = resolved(gateway);
    let out = tempfile::tempdir()?;
    for (name, case) in &mut cases {
        case.check(&programs, &out.path().join("original").join(name))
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
    let outcomes = run_cases(cases, &programs, &out.path().join("changed"), 2).await?;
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
async fn every_controller_refusal_passes_gateway_and_fails_when_valid() -> Result<()> {
    let (Some(gateway), Some(controller)) =
        (built_program("smg")?, built_program("smg-grand-central")?)
    else {
        return Ok(());
    };
    let cases = load(&[])?;
    let controller_cases: Vec<_> = cases
        .into_iter()
        .filter(|(_, case)| case.needs_controller())
        .collect();
    assert!(!controller_cases.is_empty(), "expected controller cases");

    let out = tempfile::tempdir()?;
    for (name, case) in &controller_cases {
        let Case::Refused {
            target: RefusalTarget::ControllerStart { input, bytes },
            ..
        } = case
        else {
            bail!("unexpected case shape for {name}");
        };
        let gw_dir = out.path().join("gateway").join(name);
        files::own_folders().recursive(true).create(&gw_dir)?;
        files::publish(&gw_dir.join(input), bytes)?;
        check_gateway_spec(&gateway, &gw_dir, input, 0, &[])
            .await
            .with_context(|| format!("gateway should accept controller refusal {name}"))?;
    }

    let valid_dir = out.path().join("accepted");
    files::own_folders().recursive(true).create(&valid_dir)?;
    files::publish(
        &valid_dir.join("input.yaml"),
        b"apiVersion: smg.policy/v1\nprofiles:\n  main: { filter: [healthy], pick: round-robin }\nbindings:\n  - match: { model: \"*\" }\n    profile: main\n",
    )?;
    let err = check_controller_spec(
        &controller,
        &valid_dir,
        "input.yaml",
        1,
        &["unused".to_owned()],
    )
    .await
    .expect_err("valid spec must fail a controller refusal check");
    assert!(err.to_string().contains("accepted the spec"), "{err:#}");
    Ok(())
}

#[tokio::test]
async fn a_relative_gateway_path_reaches_each_case_folder_whole() -> Result<()> {
    let (programs, out) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let gateway = stand_in(programs.path(), "smg", "echo \"$0\"\nexit 1")?;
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
    let gateway = stand_in(programs.path(), "smg", "exit 1")?;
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
    let gateway = stand_in(out.path(), "smg", "echo \"cannot parse $5\" >&2\nexit 1")?;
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
        .check(&resolved(gateway), &out.path().join("missing_field"))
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
    let gateway = stand_in(
        out.path(),
        "smg",
        "echo reason\necho 'bad field' >&2\nexit 1",
    )?;
    let refusal = |exit, text: &str| Case::Refused {
        target: RefusalTarget::GatewayCheck {
            input: "input.yaml",
            bytes: b"unknown: field".to_vec(),
        },
        exit,
        contains: vec!["bad".to_owned(), text.to_owned()],
    };
    let cases = BTreeMap::from([
        ("bad-status".to_owned(), refusal(2, "field")),
        ("only-on-stdout".to_owned(), refusal(1, "reason")),
        ("pass".to_owned(), refusal(1, "field")),
    ]);
    let outcomes = run_cases(cases, &resolved(gateway), out.path(), 1).await?;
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
async fn controller_refusal_checks_stdout_and_fails_fast_when_spec_is_applied() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gw_ok = stand_in(out.path(), "smg", "exit 0")?;
    let refuser = stand_in(
        out.path(),
        "ctl-refuse",
        "echo 'bad controller field'\necho 'stderr-only' >&2\nexit 1",
    )?;
    let accepter = stand_in(
        out.path(),
        "ctl-accept",
        "echo 'policy spec applied generation=1'\nsleep 30",
    )?;
    let make_case = |phrase: &str| Case::Refused {
        target: RefusalTarget::ControllerStart {
            input: "input.yaml",
            bytes: b"apiVersion: smg.policy/v1\n".to_vec(),
        },
        exit: 1,
        contains: vec![phrase.to_owned()],
    };
    let with_ctl = |ctl| Programs {
        gateway: gw_ok.clone(),
        controller: Some(ctl),
        mock_worker: None,
    };

    make_case("bad controller field")
        .check(&with_ctl(refuser.clone()), &out.path().join("pass"))
        .await?;

    let err = make_case("stderr-only")
        .check(&with_ctl(refuser), &out.path().join("stderr-only"))
        .await
        .expect_err("stderr-only phrase cannot satisfy controller stdout check");
    assert!(
        err.to_string()
            .contains("stdout did not contain \"stderr-only\""),
        "{err:#}"
    );

    let started = Instant::now();
    let err = make_case("anything")
        .check(&with_ctl(accepter), &out.path().join("accepted"))
        .await
        .expect_err("accepted spec must fail controller refusal");
    assert!(err.to_string().contains("accepted the spec"), "{err:#}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "accepted controller should be killed promptly"
    );
    Ok(())
}

#[tokio::test]
async fn refused_print_checks_status_and_stderr() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gateway = stand_in(
        out.path(),
        "smg",
        "echo stdout-only\necho 'error: mode = openai' >&2\nexit 1",
    )?;
    let case = |exit, phrase: &str| Case::Refused {
        target: RefusalTarget::GatewayPrint {
            flags: vec!["--backend".into(), "openai".into()],
        },
        exit,
        contains: vec![phrase.to_owned()],
    };
    case(1, "mode = openai")
        .check(&resolved(gateway.clone()), &out.path().join("pass"))
        .await?;

    let err = case(1, "stdout-only")
        .check(&resolved(gateway.clone()), &out.path().join("stdout"))
        .await
        .expect_err("stdout-only phrase must fail");
    assert!(
        err.to_string()
            .contains("stderr did not contain \"stdout-only\""),
        "{err:#}"
    );

    let err = case(2, "mode = openai")
        .check(&resolved(gateway), &out.path().join("exit"))
        .await
        .expect_err("wrong exit must fail");
    assert!(format!("{err:#}").contains("expected exit 2"), "{err:#}");
    Ok(())
}

#[tokio::test]
async fn matching_yaml_cannot_hide_a_failed_print() -> Result<()> {
    let out = tempfile::tempdir()?;
    // smg can print the complete document before reporting its refusal.
    let gateway = stand_in(out.path(), "smg", "echo 'a: 1'\nexit 1")?;
    let case = Case::Printed {
        flags: Vec::new(),
        expected: serde_yaml::from_str("a: 1")?,
        decisions: None,
    };
    let error = case
        .check(&resolved(gateway), out.path())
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
        "smg",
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
        decisions: None,
    };
    let pass = out.path().join("pass");
    case(serde_yaml::from_str("a: 1\nb: 2")?)
        .check(&resolved(gateway.clone()), &pass)
        .await?;
    assert!(files::log_holds(&pass.join("check.stdout"), "checked"));

    let fail = out.path().join("fail");
    let changed: Value = serde_yaml::from_str("a: '1'\nb: 2")?;
    let error = case(changed.clone())
        .check(&resolved(gateway), &fail)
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
        "smg",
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
        decisions: None,
    };
    let error = case
        .check(&resolved(gateway), out.path())
        .await
        .expect_err("the gateway refused the matching print");
    let message = format!("{error:#}");
    assert!(
        message.starts_with(CHECK) && message.contains("no profiles"),
        "{message}"
    );
    Ok(())
}

#[test]
fn decision_parity_rejects_invalid_definitions() -> Result<()> {
    for bad in [
        "workers: []\nrequests: [{}]",
        "workers: [{name: a}]\nrequests: []",
        "workers: [{name: a}, {name: a}]\nrequests: [{}]",
        "workers: [{name: BadName}]\nrequests: [{}]",
        "workers: [{name: a}]\nrequests: [{worker: missing}]",
        "workers: [{name: a, load: 5}]\nrequests: [{}]",
        "workers: [{name: a, load: {ranks: 5}}]\nrequests: [{}]",
        "workers: [{name: a, load: {ranks: []}}]\nrequests: [{}]",
        "workers: [{name: a, load: {ranks: [{}, {}]}}]\nrequests: [{}]",
        "workers: [{name: a, load: {ranks: [1]}}]\nrequests: [{}]",
        "workers: [{name: a}]\nrequests: [{loads: {missing: {num_running_reqs: 1}}}]",
        "workers: [{name: a}]\nrequests: [{error_code: ' '}]",
    ] {
        let parsed: Decisions = serde_yaml::from_str(bad)?;
        assert!(parsed.validate().is_err(), "{bad}");
    }
    Ok(())
}

#[test]
fn decision_parity_detects_mismatched_decisions_and_writes_report() -> Result<()> {
    let out = tempfile::tempdir()?;
    let decisions: Decisions =
        serde_yaml::from_str("workers: [{name: a}, {name: b}]\nrequests: [{count: 2, worker: a}]")?;
    let decisions = decisions.validate()?;
    let a = parity::Answer {
        status: 200,
        worker: Some("a".to_owned()),
        error_code: None,
    };
    let b = parity::Answer {
        status: 200,
        worker: Some("b".to_owned()),
        error_code: None,
    };
    parity::compare(
        out.path(),
        &decisions,
        &[a.clone(), a.clone()],
        &[a.clone(), a.clone()],
    )?;

    let err = parity::compare(
        out.path(),
        &decisions,
        &[a.clone(), a.clone()],
        &[a.clone(), b],
    )
    .expect_err("different workers must fail");
    assert!(err.to_string().contains("request 1"), "{err:#}");
    assert!(out.path().join("decisions.json").is_file());
    Ok(())
}

#[test]
fn decision_parity_rejects_agreed_but_wrong_expectations() -> Result<()> {
    let out = tempfile::tempdir()?;
    let a = parity::Answer {
        status: 200,
        worker: Some("a".to_owned()),
        error_code: None,
    };
    let b = parity::Answer {
        status: 200,
        worker: Some("b".to_owned()),
        error_code: None,
    };

    let want_503 =
        serde_yaml::from_str::<Decisions>("workers: [{name: a}]\nrequests: [{status: 503}]")?
            .validate()?;
    let err = parity::compare(
        out.path(),
        &want_503,
        std::slice::from_ref(&a),
        std::slice::from_ref(&a),
    )
    .expect_err("agreed wrong status must fail");
    assert!(err.to_string().contains("expected status 503"), "{err:#}");

    let want_a = serde_yaml::from_str::<Decisions>(
        "workers: [{name: a}, {name: b}]\nrequests: [{worker: a}]",
    )?
    .validate()?;
    let err = parity::compare(
        out.path(),
        &want_a,
        std::slice::from_ref(&b),
        std::slice::from_ref(&b),
    )
    .expect_err("agreed wrong worker must fail");
    assert!(err.to_string().contains("expected worker `a`"), "{err:#}");

    let want_shed = serde_yaml::from_str::<Decisions>(
        "workers: [{name: a}]\nrequests: [{status: 503, error_code: worker_overload_protection_shed}]",
    )?
    .validate()?;
    let wrong_code = parity::Answer {
        status: 503,
        worker: None,
        error_code: Some("no_available_workers".to_owned()),
    };
    let err = parity::compare(
        out.path(),
        &want_shed,
        std::slice::from_ref(&wrong_code),
        std::slice::from_ref(&wrong_code),
    )
    .expect_err("agreed wrong error_code must fail");
    assert!(
        err.to_string()
            .contains("expected error_code `worker_overload_protection_shed`"),
        "{err:#}"
    );

    let routed_503 = parity::Answer {
        status: 503,
        worker: Some("a".to_owned()),
        error_code: Some("worker_overload_protection_shed".to_owned()),
    };
    let err = parity::compare(
        out.path(),
        &want_shed,
        std::slice::from_ref(&routed_503),
        std::slice::from_ref(&routed_503),
    )
    .expect_err("503 refusal with routed worker must fail");
    assert!(
        err.to_string().contains("expected no routed worker"),
        "{err:#}"
    );
    Ok(())
}

#[tokio::test]
async fn parity_check_catches_real_flag_vs_spec_divergence() -> Result<()> {
    let (Some(gateway), Some(mock_worker)) = (built_program("smg")?, built_program("mock-worker")?)
    else {
        return Ok(());
    };
    let out = tempfile::tempdir()?;
    let spec_path = out.path().join("different.yaml");
    files::publish(
        &spec_path,
        b"apiVersion: smg.policy/v1\nprofiles:\n  rr: { filter: [healthy, not-overloaded], pick: round-robin }\nbindings:\n  - match: { model: \"*\" }\n    profile: rr\n    overload: { enabled: true, shed_when_all_vetoed: false }\n",
    )?;
    let decisions: Decisions = serde_yaml::from_str(
        "workers:\n  - name: busy\n    load: { num_running_reqs: 1, num_waiting_reqs: 10, token_usage: 0.9 }\nrequests:\n  - status: 503\n",
    )?;
    let decisions = decisions.validate()?;
    let flags = vec![
        "--policy".to_owned(),
        "round_robin".to_owned(),
        "--worker-overload-shed".to_owned(),
    ];
    let err = parity::check(
        &gateway,
        &mock_worker,
        out.path(),
        &flags,
        &spec_path,
        &decisions,
    )
    .await
    .expect_err("flags (503) vs non-shedding spec (200) must diverge");
    let text = format!("{err:#}");
    assert!(
        text.contains("flags decided (status 503")
            && text.contains("printed spec decided (status 200"),
        "{text}"
    );
    assert!(out.path().join("decisions.json").is_file());
    Ok(())
}

#[test]
fn decision_parity_rejects_missing_or_unknown_worker_on_2xx() -> Result<()> {
    let out = tempfile::tempdir()?;
    let decisions =
        serde_yaml::from_str::<Decisions>("workers: [{name: a}]\nrequests: [{}]")?.validate()?;
    let missing = parity::Answer {
        status: 200,
        worker: None,
        error_code: None,
    };
    let err = parity::compare(
        out.path(),
        &decisions,
        std::slice::from_ref(&missing),
        std::slice::from_ref(&missing),
    )
    .expect_err("2xx without routed worker header must fail");
    assert!(err.to_string().contains("routed worker"), "{err:#}");

    let unknown = parity::Answer {
        status: 200,
        worker: Some("http://127.0.0.1:9999".to_owned()),
        error_code: None,
    };
    let err = parity::compare(
        out.path(),
        &decisions,
        std::slice::from_ref(&unknown),
        std::slice::from_ref(&unknown),
    )
    .expect_err("2xx with unknown worker must fail");
    assert!(err.to_string().contains("routed worker"), "{err:#}");
    Ok(())
}

#[tokio::test]
async fn controller_refusal_bounds_runtime_threads_and_reports_stderr_on_exit_mismatch(
) -> Result<()> {
    let out = tempfile::tempdir()?;
    let gw_ok = stand_in(out.path(), "smg", "exit 0")?;
    let checked_threads = stand_in(
        out.path(),
        "ctl-threads",
        "if [ \"$TOKIO_WORKER_THREADS\" != \"4\" ]; then echo \"bad threads: $TOKIO_WORKER_THREADS\"; exit 9; fi\necho 'bad field'\nexit 1",
    )?;
    let stderr_only_exit = stand_in(
        out.path(),
        "ctl-clap",
        "echo 'clap parse error on stderr' >&2\nexit 2",
    )?;
    let make_case = || Case::Refused {
        target: RefusalTarget::ControllerStart {
            input: "input.yaml",
            bytes: b"apiVersion: smg.policy/v1\n".to_vec(),
        },
        exit: 1,
        contains: vec!["bad field".to_owned()],
    };
    let with_ctl = |ctl| Programs {
        gateway: gw_ok.clone(),
        controller: Some(ctl),
        mock_worker: None,
    };

    make_case()
        .check(&with_ctl(checked_threads), &out.path().join("threads"))
        .await?;

    let err = make_case()
        .check(&with_ctl(stderr_only_exit), &out.path().join("stderr-exit"))
        .await
        .expect_err("wrong exit status must fail");
    let text = format!("{err:#}");
    assert!(
        text.contains("expected exit 1") && text.contains("clap parse error on stderr"),
        "{text}"
    );
    Ok(())
}

#[tokio::test]
async fn parity_check_retries_gateway_on_taken_port_with_fresh_ports() -> Result<()> {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
    };

    let out = tempfile::tempdir()?;
    let run_dir = out.path().join("run");
    files::own_folders().create(&run_dir)?;
    let worker_pipe = out.path().join("worker.ready");
    let gw_pipe = out.path().join("gateway.ready");
    for pipe in [&worker_pipe, &gw_pipe] {
        assert!(std::process::Command::new("mkfifo")
            .arg(pipe)
            .status()?
            .success());
    }
    let worker_pipe_bg = worker_pipe.clone();
    thread::spawn(move || {
        let line = fs::read_to_string(worker_pipe_bg).unwrap();
        let mut parts = line.split_whitespace().map(|p| p.parse::<u16>().unwrap());
        let (port, admin) = (parts.next().unwrap(), parts.next().unwrap());
        let ops = format!(r#"{{"workers":[{{"worker":"http:{port}"}}]}}"#);
        for (listen_port, body) in [(port, "ok".to_owned()), (admin, ops)] {
            let listener = TcpListener::bind(("127.0.0.1", listen_port)).unwrap();
            thread::spawn(move || {
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                for stream in listener.incoming().flatten() {
                    let mut stream = stream;
                    let _ = stream.read(&mut [0_u8; 4096]);
                    let _ = stream.write_all(response.as_bytes());
                }
            });
        }
    });

    let gw_pipe_bg = gw_pipe.clone();
    thread::spawn(move || {
        for _ in 0..2 {
            // An empty read is the end of the stand-in before, which still held the pipe open.
            let line = loop {
                let file = fs::File::open(&gw_pipe_bg).unwrap();
                let mut line = String::new();
                BufReader::new(file).read_line(&mut line).unwrap();
                if !line.trim().is_empty() {
                    break line;
                }
            };
            let mut parts = line.split_whitespace();
            let port: u16 = parts.next().unwrap().parse().unwrap();
            let worker_url = parts.next().unwrap().to_owned();
            let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
            thread::spawn(move || {
                for stream in listener.incoming().flatten() {
                    let mut stream = stream;
                    let mut buf = [0_u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let response = if req.starts_with("GET /workers") {
                        let body = format!(
                            r#"{{"workers":[{{"url":"{worker_url}","is_healthy":true}}]}}"#
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else {
                        let body = "{}";
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-smg-routed-worker-id: {worker_url}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    };
                    let _ = stream.write_all(response.as_bytes());
                }
            });
        }
    });

    let mock_worker = stand_in(
        out.path(),
        "mock-worker",
        &format!(
            r#"port=""
admin=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --http-base-port) port="$2"; shift 2 ;;
    --admin-port) admin="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$port $admin" > "{}"
exec sleep 60"#,
            worker_pipe.display()
        ),
    )?;
    let ports_log = out.path().join("gw.ports");
    let first_marker = out.path().join("gw.first");
    let gateway = stand_in(
        out.path(),
        "smg",
        &format!(
            r#"port=""
worker=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --worker-urls) worker="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$port" >> "{}"
if [ ! -e "{}" ]; then
  : > "{}"
  echo "bind failed: Address already in use" >&2
  exit 1
fi
echo "$port $worker" > "{}"
exec sleep 60"#,
            ports_log.display(),
            first_marker.display(),
            first_marker.display(),
            gw_pipe.display()
        ),
    )?;
    let spec = out.path().join("printed.yaml");
    files::publish(&spec, b"apiVersion: smg.policy/v1\n")?;
    let decisions =
        serde_yaml::from_str::<Decisions>("workers: [{name: a}]\nrequests: [{worker: a}]")?
            .validate()?;

    parity::check(&gateway, &mock_worker, &run_dir, &[], &spec, &decisions).await?;

    let tried: Vec<u16> = fs::read_to_string(&ports_log)?
        .lines()
        .map(|l| l.parse().unwrap())
        .collect();
    assert_eq!(
        tried.len(),
        3,
        "expected 2 flags tries + 1 spec try: {tried:?}"
    );
    assert_ne!(
        tried[0], tried[1],
        "retry must pick a fresh port: {tried:?}"
    );
    Ok(())
}

#[tokio::test]
async fn wait_worker_ready_requires_own_listener_and_live_process() -> Result<()> {
    use std::{
        io::{Read, Write},
        net::TcpListener,
    };

    let serve = |body: String| -> Result<u16> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        thread::spawn(move || {
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            for stream in listener.incoming().flatten() {
                let mut stream = stream;
                let _ = stream.read(&mut [0_u8; 4096]);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        Ok(port)
    };

    let client = crate::http::client()?;
    let out = tempfile::tempdir()?;
    let sleeper = stand_in(out.path(), "sleeper", "exec sleep 60")?;
    let dead = stand_in(out.path(), "dead", "exit 7")?;

    // 1) Admin returns 200 without listing the worker's listener: must not pass.
    let worker_port = serve("ok".to_owned())?;
    let wrong_admin = serve(r#"{"workers":[]}"#.to_owned())?;
    let worker = parity::RunningWorker {
        name: "a".to_owned(),
        url: format!("http://127.0.0.1:{worker_port}"),
        admin: format!("http://127.0.0.1:{wrong_admin}"),
        listener: format!("http:{worker_port}"),
        load: None,
    };
    let mut live_procs =
        vec![bed::Program::spawn("worker-a".to_owned(), Command::new(&sleeper), out.path()).await?];
    let err = parity::wait_worker_ready(
        &client,
        &worker,
        &mut live_procs,
        Instant::now() + Duration::from_millis(200),
    )
    .await
    .expect_err("unlisted listener must not satisfy readiness");
    assert!(err.to_string().contains("did not answer"), "{err:#}");
    bed::stop_all(&mut live_procs).await;

    // 2) Both endpoints answer validly (impostor), but the worker process exited: must fail.
    let right_admin = serve(format!(
        r#"{{"workers":[{{"worker":"http:{worker_port}"}}]}}"#
    ))?;
    let worker = parity::RunningWorker {
        admin: format!("http://127.0.0.1:{right_admin}"),
        ..worker
    };
    let mut dead_procs =
        vec![bed::Program::spawn("worker-dead".to_owned(), Command::new(&dead), out.path()).await?];
    timeout(Duration::from_secs(5), async {
        while bed::standing(&mut dead_procs).is_ok() {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .context("dead stand-in process did not exit")?;
    let err = parity::wait_worker_ready(
        &client,
        &worker,
        &mut dead_procs,
        Instant::now() + Duration::from_secs(2),
    )
    .await
    .expect_err("exited worker process must fail post-probe liveness check");
    assert!(err.to_string().contains("worker-dead ended"), "{err:#}");
    Ok(())
}

#[tokio::test]
async fn controller_refusal_rejects_spec_applied_before_immediate_exit() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gw_ok = stand_in(out.path(), "smg", "exit 0")?;
    let apply_then_exit = stand_in(
        out.path(),
        "ctl-apply-exit",
        "echo 'policy spec applied generation=1'\necho 'later error'\nexit 1",
    )?;
    let case = Case::Refused {
        target: RefusalTarget::ControllerStart {
            input: "input.yaml",
            bytes: b"apiVersion: smg.policy/v1\n".to_vec(),
        },
        exit: 1,
        contains: vec!["later error".to_owned()],
    };
    let programs = Programs {
        gateway: gw_ok,
        controller: Some(apply_then_exit),
        mock_worker: None,
    };
    let err = case
        .check(&programs, &out.path().join("apply-exit"))
        .await
        .expect_err("controller that applied the spec before exiting must fail");
    let text = err.to_string();
    assert!(
        text.contains("applied the spec") || text.contains("accepted the spec"),
        "{err:#}"
    );
    Ok(())
}

#[tokio::test]
async fn controller_refusal_fails_if_gateway_also_refuses_spec() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gw_refuse = stand_in(out.path(), "smg", "echo 'gateway refused' >&2\nexit 1")?;
    let ctl_refuse = stand_in(out.path(), "ctl", "echo 'controller refused'\nexit 1")?;
    let case = Case::Refused {
        target: RefusalTarget::ControllerStart {
            input: "input.yaml",
            bytes: b"apiVersion: smg.policy/v1\n".to_vec(),
        },
        exit: 1,
        contains: vec!["controller refused".to_owned()],
    };
    let programs = Programs {
        gateway: gw_refuse,
        controller: Some(ctl_refuse),
        mock_worker: None,
    };
    let err = case
        .check(&programs, &out.path().join("gw-refused"))
        .await
        .expect_err("gateway refusal must fail a controller-only refusal case");
    let text = format!("{err:#}");
    assert!(
        text.contains(CHECK) && text.contains("gateway refused"),
        "{text}"
    );
    Ok(())
}

#[tokio::test]
async fn parity_check_waits_for_next_load_poll_and_pins_single_runtime_thread() -> Result<()> {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc,
        },
    };

    let out = tempfile::tempdir()?;
    let run_dir = out.path().join("run");
    files::own_folders().create(&run_dir)?;
    let worker_pipe = out.path().join("worker.ready");
    let gw_pipe = out.path().join("gateway.ready");
    for pipe in [&worker_pipe, &gw_pipe] {
        assert!(std::process::Command::new("mkfifo")
            .arg(pipe)
            .status()?
            .success());
    }
    let http_loads = Arc::new(AtomicUsize::new(1));
    let worker_pipe_bg = worker_pipe.clone();
    let loads_for_admin = Arc::clone(&http_loads);
    thread::spawn(move || {
        let line = fs::read_to_string(worker_pipe_bg).unwrap();
        let mut parts = line.split_whitespace().map(|p| p.parse::<u16>().unwrap());
        let (port, admin) = (parts.next().unwrap(), parts.next().unwrap());
        let health = TcpListener::bind(("127.0.0.1", port)).unwrap();
        thread::spawn(move || {
            let response = "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok";
            for mut stream in health.incoming().flatten() {
                let _ = stream.read(&mut [0_u8; 4096]);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let admin_listener = TcpListener::bind(("127.0.0.1", admin)).unwrap();
        let ops_calls = AtomicUsize::new(0);
        thread::spawn(move || {
            for mut stream in admin_listener.incoming().flatten() {
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if req.starts_with("POST /admin/load/") {
                    "{}".to_owned()
                } else {
                    // Advance http_load every few admin polls so each gateway must wait for it.
                    let seen = ops_calls.fetch_add(1, Ordering::SeqCst);
                    let count = 1 + (seen / 3);
                    loads_for_admin.store(count, Ordering::SeqCst);
                    format!(
                        r#"{{"workers":[{{"worker":"http:{port}","calls":{{"http_load":{count}}}}}]}}"#
                    )
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
    });

    let gw_pipe_bg = gw_pipe.clone();
    let loads_for_gw = Arc::clone(&http_loads);
    thread::spawn(move || {
        for _ in 0..2 {
            let line = loop {
                let file = fs::File::open(&gw_pipe_bg).unwrap();
                let mut line = String::new();
                BufReader::new(file).read_line(&mut line).unwrap();
                if !line.trim().is_empty() {
                    break line;
                }
            };
            let mut parts = line.split_whitespace();
            let port: u16 = parts.next().unwrap().parse().unwrap();
            let worker_url = parts.next().unwrap().to_owned();
            let baseline = loads_for_gw.load(Ordering::SeqCst);
            let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
            let loads_for_req = Arc::clone(&loads_for_gw);
            thread::spawn(move || {
                for mut stream in listener.incoming().flatten() {
                    let mut buf = [0_u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let response = if req.starts_with("GET /workers") {
                        let body = format!(
                            r#"{{"workers":[{{"url":"{worker_url}","is_healthy":true,"engine_load":{{"loads":[{{"num_running_reqs":1}}]}}}}]}}"#
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else if loads_for_req.load(Ordering::SeqCst) < baseline + 2 {
                        let body = r#"{"error":{"code":"stale_load"}}"#;
                        format!(
                            "HTTP/1.1 500 Internal Server Error\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else {
                        let body = "{}";
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-smg-routed-worker-id: {worker_url}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    };
                    let _ = stream.write_all(response.as_bytes());
                }
            });
        }
    });

    let mock_worker = stand_in(
        out.path(),
        "mock-worker",
        &format!(
            r#"port=""
admin=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --http-base-port) port="$2"; shift 2 ;;
    --admin-port) admin="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$port $admin" > "{}"
exec sleep 60"#,
            worker_pipe.display()
        ),
    )?;
    let gateway = stand_in(
        out.path(),
        "smg",
        &format!(
            r#"port=""
worker=""
threads=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --worker-urls) worker="$2"; shift 2 ;;
    --runtime-worker-threads) threads="$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ "$threads" != "1" ]; then
  echo "expected --runtime-worker-threads 1, got '$threads'" >&2
  exit 1
fi
echo "$port $worker" > "{}"
exec sleep 60"#,
            gw_pipe.display()
        ),
    )?;
    let spec = out.path().join("printed.yaml");
    files::publish(&spec, b"apiVersion: smg.policy/v1\n")?;
    let decisions = serde_yaml::from_str::<Decisions>(
        "workers: [{name: a, load: {num_running_reqs: 1}}]\nrequests: [{worker: a}]",
    )?
    .validate()?;

    parity::check(&gateway, &mock_worker, &run_dir, &[], &spec, &decisions).await?;

    for bad_flags in [
        vec!["--runtime-worker-threads".to_owned(), "2".to_owned()],
        vec!["--runtime-worker-threads=2".to_owned()],
    ] {
        let err = parity::check(
            &gateway,
            &mock_worker,
            &out.path().join("run-multi"),
            &bad_flags,
            &spec,
            &decisions,
        )
        .await
        .expect_err("multi-thread flags with stated loads must be refused");
        assert!(
            err.to_string().contains("--runtime-worker-threads 1"),
            "{err:#}"
        );
    }
    let req_load_decisions = serde_yaml::from_str::<Decisions>(
        "workers: [{name: a}]\nrequests: [{loads: {a: {num_running_reqs: 1}}, worker: a}]",
    )?
    .validate()?;
    let err = parity::check(
        &gateway,
        &mock_worker,
        &out.path().join("run-req-multi"),
        &["--runtime-worker-threads=2".to_owned()],
        &spec,
        &req_load_decisions,
    )
    .await
    .expect_err("multi-thread flags with request loads must be refused");
    assert!(
        err.to_string().contains("--runtime-worker-threads 1"),
        "{err:#}"
    );
    Ok(())
}

#[tokio::test]
async fn parity_check_waits_three_polls_after_request_load_update_and_deletes_on_reset(
) -> Result<()> {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc, Mutex,
        },
    };

    let out = tempfile::tempdir()?;
    let run_dir = out.path().join("run");
    files::own_folders().create(&run_dir)?;
    let worker_pipe = out.path().join("worker.ready");
    let gw_pipe = out.path().join("gateway.ready");
    for pipe in [&worker_pipe, &gw_pipe] {
        assert!(std::process::Command::new("mkfifo")
            .arg(pipe)
            .status()?
            .success());
    }
    let http_loads = Arc::new(AtomicUsize::new(1));
    let post_base = Arc::new(AtomicUsize::new(0));
    let admin_ops: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let worker_pipe_bg = worker_pipe.clone();
    let loads_for_admin = Arc::clone(&http_loads);
    let post_base_for_admin = Arc::clone(&post_base);
    let ops_for_admin = Arc::clone(&admin_ops);
    thread::spawn(move || {
        let line = fs::read_to_string(worker_pipe_bg).unwrap();
        let mut parts = line.split_whitespace().map(|p| p.parse::<u16>().unwrap());
        let (port, admin) = (parts.next().unwrap(), parts.next().unwrap());
        let health = TcpListener::bind(("127.0.0.1", port)).unwrap();
        thread::spawn(move || {
            let response = "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok";
            for mut stream in health.incoming().flatten() {
                let _ = stream.read(&mut [0_u8; 4096]);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let admin_listener = TcpListener::bind(("127.0.0.1", admin)).unwrap();
        let ops_calls = AtomicUsize::new(0);
        thread::spawn(move || {
            for mut stream in admin_listener.incoming().flatten() {
                let mut buf = [0_u8; 4096];
                let n = stream.read(&mut buf).unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if req.starts_with("POST /admin/load/") {
                    ops_for_admin.lock().unwrap().push("POST".to_owned());
                    let seen = ops_calls.fetch_add(2, Ordering::SeqCst) + 2;
                    let count = 1 + (seen / 2);
                    loads_for_admin.store(count, Ordering::SeqCst);
                    post_base_for_admin.store(count, Ordering::SeqCst);
                    "{}".to_owned()
                } else if req.starts_with("DELETE /admin/load/") {
                    ops_for_admin.lock().unwrap().push("DELETE".to_owned());
                    "{}".to_owned()
                } else {
                    let seen = ops_calls.fetch_add(1, Ordering::SeqCst);
                    let count = 1 + (seen / 2);
                    loads_for_admin.store(count, Ordering::SeqCst);
                    format!(
                        r#"{{"workers":[{{"worker":"http:{port}","calls":{{"http_load":{count}}}}}]}}"#
                    )
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
    });

    let gw_pipe_bg = gw_pipe.clone();
    let loads_for_gw = Arc::clone(&http_loads);
    let post_base_for_gw = Arc::clone(&post_base);
    thread::spawn(move || {
        for _ in 0..2 {
            let line = loop {
                let file = fs::File::open(&gw_pipe_bg).unwrap();
                let mut line = String::new();
                BufReader::new(file).read_line(&mut line).unwrap();
                if !line.trim().is_empty() {
                    break line;
                }
            };
            let mut parts = line.split_whitespace();
            let port: u16 = parts.next().unwrap().parse().unwrap();
            let worker_url = parts.next().unwrap().to_owned();
            let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
            let loads_for_req = Arc::clone(&loads_for_gw);
            let post_base_for_req = Arc::clone(&post_base_for_gw);
            thread::spawn(move || {
                for mut stream in listener.incoming().flatten() {
                    let mut buf = [0_u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let response = if req.starts_with("GET /workers") {
                        // Named field `num_running_reqs: 0` already matches before the POST.
                        let body = format!(
                            r#"{{"workers":[{{"url":"{worker_url}","is_healthy":true,"engine_load":{{"loads":[{{"num_running_reqs":0,"num_waiting_reqs":10}}]}}}}]}}"#
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else if loads_for_req.load(Ordering::SeqCst)
                        < post_base_for_req.load(Ordering::SeqCst) + 3
                    {
                        let body = r#"{"error":{"code":"stale_load"}}"#;
                        format!(
                            "HTTP/1.1 500 Internal Server Error\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else {
                        let body = "{}";
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-smg-routed-worker-id: {worker_url}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    };
                    let _ = stream.write_all(response.as_bytes());
                }
            });
        }
    });

    let mock_worker = stand_in(
        out.path(),
        "mock-worker",
        &format!(
            r#"port=""
admin=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --http-base-port) port="$2"; shift 2 ;;
    --admin-port) admin="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$port $admin" > "{}"
exec sleep 60"#,
            worker_pipe.display()
        ),
    )?;
    let gateway = stand_in(
        out.path(),
        "smg",
        &format!(
            r#"port=""
worker=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --worker-urls) worker="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$port $worker" > "{}"
exec sleep 60"#,
            gw_pipe.display()
        ),
    )?;
    let spec = out.path().join("printed.yaml");
    files::publish(&spec, b"apiVersion: smg.policy/v1\n")?;
    let decisions = serde_yaml::from_str::<Decisions>(
        "workers: [{name: a}]\nrequests: [{loads: {a: {num_running_reqs: 0}}, worker: a}]",
    )?
    .validate()?;

    parity::check(&gateway, &mock_worker, &run_dir, &[], &spec, &decisions).await?;
    assert_eq!(
        *admin_ops.lock().unwrap(),
        vec!["DELETE", "POST", "DELETE", "POST"]
    );
    Ok(())
}

#[tokio::test]
async fn parity_check_waits_for_unchanged_active_worker_on_partial_load_update() -> Result<()> {
    use std::{
        collections::HashMap,
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
        sync::{
            atomic::{AtomicU16, AtomicUsize, Ordering},
            Arc, Mutex,
        },
    };

    let out = tempfile::tempdir()?;
    let run_dir = out.path().join("run");
    files::own_folders().create(&run_dir)?;
    let worker_pipe = out.path().join("worker.ready");
    let gw_pipe = out.path().join("gateway.ready");
    for pipe in [&worker_pipe, &gw_pipe] {
        assert!(std::process::Command::new("mkfifo")
            .arg(pipe)
            .status()?
            .success());
    }

    let polls_by_port: Arc<Mutex<HashMap<u16, Arc<AtomicUsize>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let loads_by_port: Arc<Mutex<HashMap<u16, usize>>> = Arc::new(Mutex::new(HashMap::new()));
    let post_bases: Arc<Mutex<HashMap<u16, usize>>> = Arc::new(Mutex::new(HashMap::new()));
    let port_a_cell = Arc::new(AtomicU16::new(0));

    let worker_pipe_bg = worker_pipe.clone();
    let polls_for_workers = Arc::clone(&polls_by_port);
    let loads_for_workers = Arc::clone(&loads_by_port);
    let bases_for_workers = Arc::clone(&post_bases);
    let port_a_for_workers = Arc::clone(&port_a_cell);
    thread::spawn(move || {
        // The reader holds a write end of the pipe until the second line. A stand-in that opens
        // the pipe behind the first one's line finds a reader, and its own line waits there.
        let mut ends = fs::OpenOptions::new();
        let mut held = Some(ends.read(true).write(true).open(&worker_pipe_bg).unwrap());
        let mut seen = 0;
        while seen < 2 {
            let file = fs::File::open(&worker_pipe_bg).unwrap();
            for line in BufReader::new(file).lines().map_while(Result::ok) {
                if line.trim().is_empty() {
                    continue;
                }
                seen += 1;
                if seen == 2 {
                    drop(held.take());
                }
                let mut parts = line.split_whitespace().map(|p| p.parse::<u16>().unwrap());
                let (port, admin) = (parts.next().unwrap(), parts.next().unwrap());
                let counter = Arc::new(AtomicUsize::new(1));
                polls_for_workers
                    .lock()
                    .unwrap()
                    .insert(port, Arc::clone(&counter));
                let health = TcpListener::bind(("127.0.0.1", port)).unwrap();
                thread::spawn(move || {
                    let response =
                        "HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok";
                    for mut stream in health.incoming().flatten() {
                        let _ = stream.read(&mut [0_u8; 4096]);
                        let _ = stream.write_all(response.as_bytes());
                    }
                });
                let admin_listener = TcpListener::bind(("127.0.0.1", admin)).unwrap();
                let all_polls = Arc::clone(&polls_for_workers);
                let loads_for_admin = Arc::clone(&loads_for_workers);
                let bases_for_admin = Arc::clone(&bases_for_workers);
                let port_a_for_admin = Arc::clone(&port_a_for_workers);
                let ops_calls = AtomicUsize::new(0);
                thread::spawn(move || {
                    for mut stream in admin_listener.incoming().flatten() {
                        let mut buf = [0_u8; 4096];
                        let n = stream.read(&mut buf).unwrap_or(0);
                        let req = String::from_utf8_lossy(&buf[..n]);
                        let body = if req.starts_with("POST /admin/load/") {
                            let running = if req.contains("\"num_running_reqs\":5") {
                                5
                            } else {
                                0
                            };
                            loads_for_admin.lock().unwrap().insert(port, running);
                            let mut bases = bases_for_admin.lock().unwrap();
                            for (&p, c) in all_polls.lock().unwrap().iter() {
                                bases.insert(p, c.load(Ordering::SeqCst));
                            }
                            "{}".to_owned()
                        } else {
                            // Delay worker `a`'s load polls relative to `b`.
                            let step_divisor = if port_a_for_admin.load(Ordering::SeqCst) == port {
                                3
                            } else {
                                1
                            };
                            let seen = ops_calls.fetch_add(1, Ordering::SeqCst);
                            let count = 1 + (seen / step_divisor);
                            counter.store(count, Ordering::SeqCst);
                            format!(
                                r#"{{"workers":[{{"worker":"http:{port}","calls":{{"http_load":{count}}}}}]}}"#
                            )
                        };
                        let response = format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        );
                        let _ = stream.write_all(response.as_bytes());
                    }
                });
            }
        }
    });

    let gw_pipe_bg = gw_pipe.clone();
    let polls_for_gw = Arc::clone(&polls_by_port);
    let loads_for_gw = Arc::clone(&loads_by_port);
    let bases_for_gw = Arc::clone(&post_bases);
    let port_a_for_gw = Arc::clone(&port_a_cell);
    thread::spawn(move || {
        for _ in 0..2 {
            let line = loop {
                let file = fs::File::open(&gw_pipe_bg).unwrap();
                let mut line = String::new();
                BufReader::new(file).read_line(&mut line).unwrap();
                if !line.trim().is_empty() {
                    break line;
                }
            };
            let mut parts = line.split_whitespace();
            let port: u16 = parts.next().unwrap().parse().unwrap();
            let url_a = parts.next().unwrap().to_owned();
            let url_b = parts.next().unwrap().to_owned();
            let port_a: u16 = url_a.rsplit(':').next().unwrap().parse().unwrap();
            let port_b: u16 = url_b.rsplit(':').next().unwrap().parse().unwrap();
            port_a_for_gw.store(port_a, Ordering::SeqCst);
            let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
            let polls_for_req = Arc::clone(&polls_for_gw);
            let loads_for_req = Arc::clone(&loads_for_gw);
            let bases_for_req = Arc::clone(&bases_for_gw);
            let chat_reqs = AtomicUsize::new(0);
            thread::spawn(move || {
                for mut stream in listener.incoming().flatten() {
                    let mut buf = [0_u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let response = if req.starts_with("GET /workers") {
                        let loads = loads_for_req.lock().unwrap();
                        let a_running = loads.get(&port_a).copied().unwrap_or(0);
                        let b_running = loads.get(&port_b).copied().unwrap_or(5);
                        let body = format!(
                            r#"{{"workers":[{{"url":"{url_a}","is_healthy":true,"engine_load":{{"loads":[{{"num_running_reqs":{a_running}}}]}}}},{{"url":"{url_b}","is_healthy":true,"engine_load":{{"loads":[{{"num_running_reqs":{b_running}}}]}}}}]}}"#
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else if chat_reqs.fetch_add(1, Ordering::SeqCst) == 0 {
                        let body = "{}";
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-smg-routed-worker-id: {url_a}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else {
                        let polls = polls_for_req.lock().unwrap();
                        let bases = bases_for_req.lock().unwrap();
                        let a_now = polls[&port_a].load(Ordering::SeqCst);
                        let b_now = polls[&port_b].load(Ordering::SeqCst);
                        let a_base = bases[&port_a];
                        let b_base = bases[&port_b];
                        if a_now < a_base + 3 || b_now < b_base + 3 {
                            let body = r#"{"error":{"code":"stale_unchanged_worker"}}"#;
                            format!(
                                "HTTP/1.1 500 Internal Server Error\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                                body.len()
                            )
                        } else {
                            let body = "{}";
                            format!(
                                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-smg-routed-worker-id: {url_b}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                                body.len()
                            )
                        }
                    };
                    let _ = stream.write_all(response.as_bytes());
                }
            });
        }
    });

    let mock_worker = stand_in(
        out.path(),
        "mock-worker",
        &format!(
            r#"port=""
admin=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --http-base-port) port="$2"; shift 2 ;;
    --admin-port) admin="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$port $admin" > "{}"
exec sleep 60"#,
            worker_pipe.display()
        ),
    )?;
    let gateway = stand_in(
        out.path(),
        "smg",
        &format!(
            r#"port=""
workers=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --worker-urls) shift; while [ "$#" -gt 0 ]; do workers="$workers $1"; shift; done ;;
    *) shift ;;
  esac
done
echo "$port$workers" > "{}"
exec sleep 60"#,
            gw_pipe.display()
        ),
    )?;
    let spec = out.path().join("printed.yaml");
    files::publish(&spec, b"apiVersion: smg.policy/v1\n")?;
    let decisions = serde_yaml::from_str::<Decisions>(
        r"workers:
  - name: a
    load: { num_running_reqs: 0 }
  - name: b
    load: { num_running_reqs: 5 }
requests:
  - worker: a
  - loads: { b: { num_running_reqs: 0 } }
    worker: b",
    )?
    .validate()?;

    parity::check(&gateway, &mock_worker, &run_dir, &[], &spec, &decisions).await?;
    Ok(())
}

#[tokio::test]
async fn wait_load_polls_reports_actual_stall_cause() -> Result<()> {
    use std::{
        io::{Read, Write},
        net::TcpListener,
    };

    let serve = |status: &'static str, body: String| -> Result<u16> {
        let listener = TcpListener::bind(("127.0.0.1", 0))?;
        let port = listener.local_addr()?.port();
        thread::spawn(move || {
            let response = format!(
                "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            for mut stream in listener.incoming().flatten() {
                let _ = stream.read(&mut [0_u8; 4096]);
                let _ = stream.write_all(response.as_bytes());
            }
        });
        Ok(port)
    };

    let client = crate::http::client()?;
    let out = tempfile::tempdir()?;
    let sleeper = stand_in(out.path(), "sleeper", "exec sleep 60")?;
    let mut gw =
        bed::Program::spawn("flags".to_owned(), Command::new(&sleeper), out.path()).await?;
    let mut worker_procs =
        vec![bed::Program::spawn("worker-a".to_owned(), Command::new(&sleeper), out.path()).await?];

    // 1) Polls reached their target, but /workers still reports the wrong load.
    let worker_url = "http://127.0.0.1:41001".to_owned();
    let ready_admin = serve(
        "200 OK",
        r#"{"workers":[{"worker":"http:41001","calls":{"http_load":5}}]}"#.to_owned(),
    )?;
    let stale_gw = serve(
        "200 OK",
        format!(
            r#"{{"workers":[{{"url":"{worker_url}","is_healthy":true,"engine_load":{{"loads":[{{"num_running_reqs":9}}]}}}}]}}"#
        ),
    )?;
    let worker = parity::RunningWorker {
        name: "a".to_owned(),
        url: worker_url.clone(),
        admin: format!("http://127.0.0.1:{ready_admin}"),
        listener: "http:41001".to_owned(),
        load: Some(serde_json::json!({ "num_running_reqs": 1 })),
    };
    let workers = [worker.clone()];
    let targets = [(&workers[0], 5_u64)];
    let err = parity::wait_load_polls(
        &client,
        &format!("http://127.0.0.1:{stale_gw}"),
        &workers,
        &targets,
        &mut gw,
        &mut worker_procs,
        Instant::now() + Duration::from_millis(150),
    )
    .await
    .expect_err("mismatched /workers load must time out");
    let text = format!("{err:#}");
    assert!(
        text.contains("/workers") && text.contains("num_running_reqs") && text.contains("9"),
        "expected /workers mismatch diagnostic, got: {text}"
    );

    // 2) Polls never reached their target.
    let slow_targets = [(&workers[0], 9_u64)];
    let err = parity::wait_load_polls(
        &client,
        &format!("http://127.0.0.1:{stale_gw}"),
        &workers,
        &slow_targets,
        &mut gw,
        &mut worker_procs,
        Instant::now() + Duration::from_millis(150),
    )
    .await
    .expect_err("incomplete polls must time out");
    let text = format!("{err:#}");
    assert!(
        text.contains("answered 5 of 9"),
        "expected missing poll count diagnostic, got: {text}"
    );

    // 3) Reading /admin/ops/all fails.
    let bad_admin = serve("500 Internal Server Error", "{}".to_owned())?;
    let broken_worker = parity::RunningWorker {
        admin: format!("http://127.0.0.1:{bad_admin}"),
        ..worker.clone()
    };
    let broken_workers = [broken_worker];
    let broken_targets = [(&broken_workers[0], 5_u64)];
    let err = parity::wait_load_polls(
        &client,
        &format!("http://127.0.0.1:{stale_gw}"),
        &broken_workers,
        &broken_targets,
        &mut gw,
        &mut worker_procs,
        Instant::now() + Duration::from_millis(150),
    )
    .await
    .expect_err("admin poll read error must time out");
    let text = format!("{err:#}");
    assert!(
        text.contains("reading `a`'s /v1/loads polls"),
        "expected admin read error diagnostic, got: {text}"
    );

    // 4) Polls reached their target, but reading /workers fails.
    let bad_gw = serve("500 Internal Server Error", "{}".to_owned())?;
    let err = parity::wait_load_polls(
        &client,
        &format!("http://127.0.0.1:{bad_gw}"),
        &workers,
        &targets,
        &mut gw,
        &mut worker_procs,
        Instant::now() + Duration::from_millis(150),
    )
    .await
    .expect_err("failing /workers endpoint must time out");
    let text = format!("{err:#}");
    assert!(
        text.contains("/workers") && text.contains("500"),
        "expected /workers read error diagnostic, got: {text}"
    );

    gw.stop().await;
    bed::stop_all(&mut worker_procs).await;
    Ok(())
}

#[tokio::test]
async fn parity_check_distinguishes_503_error_codes_from_body() -> Result<()> {
    use std::{
        io::{BufRead, BufReader, Read, Write},
        net::TcpListener,
    };

    let out = tempfile::tempdir()?;
    let run_dir = out.path().join("run");
    files::own_folders().create(&run_dir)?;
    let worker_pipe = out.path().join("worker.ready");
    let gw_pipe = out.path().join("gateway.ready");
    for pipe in [&worker_pipe, &gw_pipe] {
        assert!(std::process::Command::new("mkfifo")
            .arg(pipe)
            .status()?
            .success());
    }
    let worker_pipe_bg = worker_pipe.clone();
    thread::spawn(move || {
        let line = fs::read_to_string(worker_pipe_bg).unwrap();
        let mut parts = line.split_whitespace().map(|p| p.parse::<u16>().unwrap());
        let (port, admin) = (parts.next().unwrap(), parts.next().unwrap());
        let ops = format!(r#"{{"workers":[{{"worker":"http:{port}"}}]}}"#);
        for (listen_port, body) in [(port, "ok".to_owned()), (admin, ops)] {
            let listener = TcpListener::bind(("127.0.0.1", listen_port)).unwrap();
            thread::spawn(move || {
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                );
                for mut stream in listener.incoming().flatten() {
                    let _ = stream.read(&mut [0_u8; 4096]);
                    let _ = stream.write_all(response.as_bytes());
                }
            });
        }
    });

    let gw_pipe_bg = gw_pipe.clone();
    thread::spawn(move || {
        for code in ["worker_overload_protection_shed", "no_available_workers"] {
            // An empty read is the end of the stand-in before, which still held the pipe open.
            let line = loop {
                let file = fs::File::open(&gw_pipe_bg).unwrap();
                let mut line = String::new();
                BufReader::new(file).read_line(&mut line).unwrap();
                if !line.trim().is_empty() {
                    break line;
                }
            };
            let mut parts = line.split_whitespace();
            let port: u16 = parts.next().unwrap().parse().unwrap();
            let worker_url = parts.next().unwrap().to_owned();
            let listener = TcpListener::bind(("127.0.0.1", port)).unwrap();
            thread::spawn(move || {
                for mut stream in listener.incoming().flatten() {
                    let mut buf = [0_u8; 4096];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let response = if req.starts_with("GET /workers") {
                        let body = format!(
                            r#"{{"workers":[{{"url":"{worker_url}","is_healthy":true}}]}}"#
                        );
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    } else {
                        let body = format!(r#"{{"error":{{"code":"{code}"}}}}"#);
                        format!(
                            "HTTP/1.1 503 Service Unavailable\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len()
                        )
                    };
                    let _ = stream.write_all(response.as_bytes());
                }
            });
        }
    });

    let mock_worker = stand_in(
        out.path(),
        "mock-worker",
        &format!(
            r#"port=""
admin=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --http-base-port) port="$2"; shift 2 ;;
    --admin-port) admin="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$port $admin" > "{}"
exec sleep 60"#,
            worker_pipe.display()
        ),
    )?;
    let gateway = stand_in(
        out.path(),
        "smg",
        &format!(
            r#"port=""
worker=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --worker-urls) worker="$2"; shift 2 ;;
    *) shift ;;
  esac
done
echo "$port $worker" > "{}"
exec sleep 60"#,
            gw_pipe.display()
        ),
    )?;
    let spec = out.path().join("printed.yaml");
    files::publish(&spec, b"apiVersion: smg.policy/v1\n")?;
    let decisions =
        serde_yaml::from_str::<Decisions>("workers: [{name: a}]\nrequests: [{status: 503}]")?
            .validate()?;

    let err = parity::check(&gateway, &mock_worker, &run_dir, &[], &spec, &decisions)
        .await
        .expect_err("different 503 error codes must diverge");
    let text = format!("{err:#}");
    assert!(
        text.contains("worker_overload_protection_shed") && text.contains("no_available_workers"),
        "{text}"
    );
    Ok(())
}

#[test]
fn workers_ready_accepts_single_rank_load_override() {
    let worker = parity::RunningWorker {
        name: "a".to_owned(),
        url: "http://127.0.0.1:9001".to_owned(),
        admin: "http://127.0.0.1:9002".to_owned(),
        listener: "http:9001".to_owned(),
        load: Some(serde_json::json!({
            "token_usage": 0.25,
            "ranks": [{ "num_running_reqs": 2 }]
        })),
    };
    let list = serde_json::json!({
        "workers": [{
            "url": "http://127.0.0.1:9001",
            "is_healthy": true,
            "engine_load": {
                "loads": [{ "num_running_reqs": 2, "token_usage": 0.25 }]
            }
        }]
    });
    assert!(
        parity::workers_ready(&list, &[worker]),
        "single-rank `ranks` load override must match reported rank-0 row"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn an_invocation_retries_while_the_gateway_file_is_open_for_writing() -> Result<()> {
    let out = tempfile::tempdir()?;
    let gateway = stand_in(out.path(), "smg", "echo 'bad field' >&2\nexit 1")?;
    let writer = fs::OpenOptions::new().write(true).open(&gateway)?;
    // On one runtime thread, this task cannot drop the writer until the busy retry yields.
    let mut releaser = JoinSet::new();
    releaser.spawn(async move {
        drop(writer);
    });
    let case = Case::Refused {
        target: RefusalTarget::GatewayCheck {
            input: "input.yaml",
            bytes: b"unknown: field".to_vec(),
        },
        exit: 1,
        contains: vec!["bad field".to_owned()],
    };
    case.check(&resolved(gateway), &out.path().join("run"))
        .await?;
    releaser
        .join_next()
        .await
        .context("writer releaser task missing")??;
    Ok(())
}
