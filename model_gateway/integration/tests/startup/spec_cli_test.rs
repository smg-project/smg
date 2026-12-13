//! The smg executable against the controller's control and gateway listeners.

use std::{
    fs,
    net::{Ipv4Addr, SocketAddr},
    path::Path,
    time::Duration,
};

use anyhow::{Context, Result};
use smg_grand_central::{
    document::operator::{Format, MAX_DOCUMENT_BYTES},
    service::controller::{Config, Controller, LeasePlace, Listener, Scope, State, Tls},
};
use smg_test_harness::test_certs::TestCertificates;
use tokio::{process::Command, sync::oneshot, time::timeout};

const FIRST: &str =
    "# keep this comment\napiVersion: smg.policy/v1\nprofiles:\n  default:\n    pick: random\n";
const SECOND: &str =
    r#"{"apiVersion":"smg.policy/v1","profiles":{"default":{"pick":"round-robin"}}}"#;

fn config(name: &str) -> Config {
    let local = SocketAddr::from((Ipv4Addr::LOCALHOST, 0));
    let listeners = Scope::ALL
        .into_iter()
        .map(|scope| Listener::of(scope.to_string(), local, vec![scope], None))
        .collect();
    let mut config = Config::of(name.to_owned(), listeners, local);
    config.shutdown_settle = Duration::ZERO;
    config.decide_shards = 1;
    config
}

async fn serve(
    config: Config,
    source: &Path,
    role: State,
    check: impl AsyncFnOnce(SocketAddr, SocketAddr) -> Result<()>,
) -> Result<()> {
    let mut controller = Controller::bind(config).await?;
    controller.identity_as_told("control")?;
    if source.is_dir() {
        controller.spec_store(source).await?;
    } else {
        controller.spec_file(source).await?;
    }
    let addresses = controller.addresses();
    let control = addresses.of(Scope::Control).context("control listener")?;
    let gateway = addresses.of(Scope::Gateway).context("gateway listener")?;
    let mut ready = controller.readiness();
    let (stop, stopped) = oneshot::channel::<()>();
    let serving = Box::pin(controller.serve(async {
        let _ = stopped.await;
    }));
    let exercise = async move {
        let state = timeout(Duration::from_secs(30), ready.wait_for(role)).await?;
        assert_eq!(state, Some(role));
        let result = check(control, gateway).await;
        drop(stop);
        result
    };
    let (served, result) = tokio::join!(serving, exercise);
    served?;
    result
}

async fn leader(source: &Path, check: impl AsyncFnOnce(SocketAddr) -> Result<()>) -> Result<()> {
    serve(
        config("single"),
        source,
        State::Leader,
        async move |control, _| check(control).await,
    )
    .await
}

fn client(url: &str, principal: &str) -> Command {
    let mut client = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"));
    client
        .args(["spec", "--controller", url, "--principal", principal])
        .env("SMG_API_KEY_FILE", "/missing/gateway-secret")
        .env("ATP_POOL_MIN", "unused");
    client
}

async fn command(url: &str, principal: &str, args: &[&str], exit: i32) -> Result<(String, String)> {
    let output = client(url, principal).args(args).output().await?;
    let stderr = String::from_utf8(output.stderr)?;
    assert_eq!(output.status.code(), Some(exit), "{args:?} {stderr}");
    if exit != 0 {
        assert!(
            output.stdout.is_empty(),
            "{args:?} wrote to stdout on failure"
        );
    }
    Ok((String::from_utf8(output.stdout)?, stderr))
}

async fn spec(address: SocketAddr, args: &[&str], exit: i32) -> Result<(String, String)> {
    command(&format!("http://{address}"), "operator", args, exit).await
}

#[tokio::test]
async fn spec_get_writes_only_the_running_document() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("policy.yaml");
    fs::write(&file, FIRST)?;
    serve(
        config("one"),
        &file,
        State::Leader,
        async |control, gateway| {
            let (document, metadata) = spec(control, &["get"], 0).await?;
            assert_eq!(document, FIRST);
            for field in ["generation=1", "digest=sha256:", "format=yaml"] {
                assert!(metadata.contains(field), "{metadata}");
            }
            let (_, denied) = spec(gateway, &["get"], 1).await?;
            assert!(denied.contains("listener"), "{denied}");
            let url = format!("http://{control}");
            let (_, denied) = command(&url, "two,names", &["get"], 1).await?;
            assert!(denied.contains("principal"), "{denied}");
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn apply_reads_version_flags_after_the_delimiter_as_file_names() -> Result<()> {
    let store = tempfile::tempdir()?;
    let files = tempfile::tempdir()?;
    leader(store.path(), async |control| {
        let other = FIRST.replace("random", "round-robin");
        for (name, document) in [
            ("--version", FIRST),
            ("-V", other.as_str()),
            ("--version-verbose", FIRST),
        ] {
            let (version, _) = spec(control, &[name, "--", "ignored"], 0).await?;
            assert!(
                version.starts_with(&smg::version::get_version_string()),
                "{version}"
            );
            fs::write(files.path().join(name), document)?;
            let output = client(&format!("http://{control}"), "operator")
                .current_dir(files.path())
                .args(["apply", "--unguarded", "--", name])
                .output()
                .await?;
            assert!(output.status.success(), "{output:?}");
            assert!(output.stdout.is_empty(), "{output:?}");
            assert_eq!(spec(control, &["get"], 0).await?.0, document);
        }
        Ok(())
    })
    .await
}

#[tokio::test]
async fn a_controller_apply_survives_restart_and_rolls_back() -> Result<()> {
    let store = tempfile::tempdir()?;
    let files = tempfile::tempdir()?;
    let first = files.path().join("first.yaml");
    let second = files.path().join("second.JSON");
    fs::write(&first, FIRST)?;
    fs::write(&second, SECOND)?;
    let first = first.to_str().context("first path")?;
    let second = second.to_str().context("second path")?;
    let digest = Format::Yaml.read(FIRST.as_bytes())?.digest()?.to_string();
    leader(store.path(), async |control| {
        let (_, preview) = spec(control, &["apply", first, "--dry-run"], 0).await?;
        assert!(
            preview.contains("generation=1") && preview.contains(&digest),
            "{preview}"
        );
        let (_, absent) = spec(control, &["get"], 1).await?;
        assert!(absent.contains("no document"), "{absent}");
        spec(control, &["apply", first, "--unguarded"], 0).await?;
        let (_, applied) =
            spec(control, &["apply", second, "--expected-digest", &digest], 0).await?;
        assert!(applied.contains("generation=2"), "{applied}");
        Ok(())
    })
    .await?;
    leader(store.path(), async |control| {
        let (document, metadata) = spec(control, &["get"], 0).await?;
        assert_eq!(document, SECOND);
        assert!(
            metadata.contains("format=json") && metadata.contains("generation=2"),
            "{metadata}"
        );
        let (_, missing) = spec(control, &["rollback", "99"], 1).await?;
        assert!(missing.contains("99"), "{missing}");
        let (_, restored) = spec(control, &["rollback", "1"], 0).await?;
        assert!(
            restored.contains("generation=3") && restored.contains(&digest),
            "{restored}"
        );
        assert_eq!(spec(control, &["get"], 0).await?.0, FIRST);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn a_refused_controller_apply_prints_the_field_and_reason() -> Result<()> {
    let store = tempfile::tempdir()?;
    let file = tempfile::NamedTempFile::new()?;
    let path = file.path().to_str().context("spec path")?;
    fs::write(path, FIRST)?;
    leader(store.path(), async |control| {
        spec(control, &["apply", path, "--unguarded"], 0).await?;
        fs::write(path, FIRST.replace("pick:", "filter: [nowhere]\n    pick:"))?;
        for mode in ["--dry-run", "--unguarded"] {
            let (_, error) = spec(control, &["apply", path, mode], 1).await?;
            assert!(error.contains("profiles.default.filter"), "{error}");
            assert!(error.contains(r#"unknown filter "nowhere""#), "{error}");
        }
        fs::write(path, format!("{FIRST}plugins:\n  missing: {{}}\n"))?;
        let (_, error) = spec(control, &["apply", path, "--unguarded"], 1).await?;
        assert_eq!(error.matches("plugins.missing").count(), 1, "{error}");
        assert!(error.contains("plugin missing"), "{error}");
        assert!(error.contains("no plugin of that name"), "{error}");
        file.as_file().set_len(MAX_DOCUMENT_BYTES + 1)?;
        let (_, error) = spec(control, &["apply", path, "--unguarded"], 1).await?;
        assert!(error.contains(&MAX_DOCUMENT_BYTES.to_string()), "{error}");
        let (document, metadata) = spec(control, &["get"], 0).await?;
        assert_eq!(document, FIRST);
        assert!(metadata.contains("generation=1"), "{metadata}");
        Ok(())
    })
    .await
}

#[tokio::test]
async fn a_refusal_escapes_controls_in_the_plugin_field_and_message() -> Result<()> {
    let store = tempfile::tempdir()?;
    let file = tempfile::NamedTempFile::new()?;
    let path = file.path().to_str().context("spec path")?;
    let name = r#""bad\nrow\r\u001b[31m\u2028end""#;
    let shown = r"bad\nrow\r\u{1b}[31m\u{2028}end";
    leader(store.path(), async |control| {
        for (document, expected) in [
            (
                format!("{FIRST}plugins:\n  {name}: {{}}\n"),
                format!("plugin {shown}: plugins.{shown}: no plugin of that name"),
            ),
            (
                FIRST.replace("default:", &format!("{name}:\n    filter: [nowhere]")),
                format!("profiles.{shown}.filter: "),
            ),
        ] {
            fs::write(path, document)?;
            let (_, error) = spec(control, &["apply", path, "--unguarded"], 1).await?;
            assert!(error.contains(&expected), "{error:?}");
            assert_eq!(error.lines().count(), 2, "{error:?}");
            assert!(!error.contains(['\r', '\x1b', '\u{2028}']), "{error:?}");
        }
        Ok(())
    })
    .await
}

#[tokio::test]
async fn a_stale_controller_digest_cannot_replace_the_spec() -> Result<()> {
    let store = tempfile::tempdir()?;
    let file = tempfile::NamedTempFile::new()?;
    let path = file.path().to_str().context("spec path")?;
    fs::write(path, FIRST)?;
    let stale = Format::Json.read(SECOND.as_bytes())?.digest()?.to_string();
    leader(store.path(), async |control| {
        spec(control, &["apply", path, "--unguarded"], 0).await?;
        fs::write(path, SECOND)?;
        for preview in [true, false] {
            let mut args = vec!["apply", path, "--expected-digest", &stale];
            if preview {
                args.push("--dry-run");
            }
            let (_, refused) = spec(control, &args, 1).await?;
            assert!(
                refused.contains("expected_digest") && refused.contains("generation 1"),
                "{refused}"
            );
        }
        assert_eq!(spec(control, &["get"], 0).await?.0, FIRST);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn a_file_controller_explains_a_read_only_write() -> Result<()> {
    let file = tempfile::NamedTempFile::new()?;
    let path = file.path().to_str().context("spec path")?;
    fs::write(path, FIRST)?;
    leader(file.path(), async |control| {
        spec(control, &["apply", path, "--dry-run"], 0).await?;
        for args in [&["apply", path, "--unguarded"][..], &["rollback", "1"]] {
            let (_, refused) = spec(control, args, 1).await?;
            assert!(
                refused.contains("read-only") && refused.contains("--spec-file"),
                "{refused}"
            );
        }
        assert_eq!(spec(control, &["get"], 0).await?.0, FIRST);
        Ok(())
    })
    .await
}

#[tokio::test]
async fn a_standby_refuses_a_spec_preview() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("policy.yaml");
    fs::write(&file, FIRST)?;
    let replica = |name| {
        let mut cfg = config(name);
        cfg.election.lease = LeasePlace::File(dir.path().join("lease"));
        cfg
    };
    serve(replica("first"), &file, State::Leader, async |_, _| {
        serve(
            replica("second"),
            &file,
            State::Follower,
            async |control, _| {
                let path = file.to_str().context("spec path")?;
                let (_, error) = spec(control, &["apply", path, "--dry-run"], 1).await?;
                assert!(error.contains("does not lead"), "{error}");
                Ok(())
            },
        )
        .await
    })
    .await
}

#[tokio::test]
async fn spec_names_a_ca_file_with_no_usable_root() -> Result<()> {
    let file = tempfile::NamedTempFile::new()?;
    let path = file.path().to_str().context("CA path")?;
    for pem in [
        "",
        "private text",
        "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n",
        "-----BEGIN private text\n",
    ] {
        fs::write(path, pem)?;
        let args = ["--ca-cert", path, "get"];
        let (_, error) = command("https://127.0.0.1:1", "operator", &args, 1).await?;
        assert!(error.contains("invalid --ca-cert"), "{error}");
        assert!(error.contains(path), "{error}");
        assert!(!error.contains("private text"), "{error}");
    }
    Ok(())
}

#[tokio::test]
async fn spec_trusts_the_controllers_private_ca() -> Result<()> {
    let files = TestCertificates::generate().expect("test certificates");
    let other = TestCertificates::generate().expect("unrelated authority");
    let file = files.temp_dir.path().join("policy.yaml");
    fs::write(&file, FIRST)?;
    let mut cfg = config("one");
    let tls = Tls::of(
        files.server_cert_path.clone(),
        files.server_key_path.clone(),
        None,
    );
    for listener in &mut cfg.listeners {
        listener.tls = Some(tls.clone());
    }
    serve(cfg, &file, State::Leader, async |control, _| {
        let url = format!("https://{control}");
        let wrong = ["--ca-cert", other.ca_cert_str(), "get"];
        command(&url, "operator", &wrong, 1).await?;
        let args = ["--ca-cert", files.ca_cert_str(), "get"];
        assert_eq!(command(&url, "operator", &args, 0).await?.0, FIRST);
        #[cfg(target_os = "linux")]
        {
            use std::{ffi::OsStr, os::unix::ffi::OsStrExt};

            let dir = files.temp_dir.path();
            let ca = dir.join(OsStr::from_bytes(b"ca-\xff.pem"));
            let policy = dir.join(OsStr::from_bytes(b"policy-\xfe.json"));
            fs::copy(&files.ca_cert_path, &ca)?;
            fs::write(&policy, SECOND)?;
            let output = client(&url, "operator")
                .arg("--ca-cert")
                .arg(ca)
                .args(["apply", "--dry-run"])
                .arg(policy)
                .output()
                .await?;
            assert!(output.status.success(), "{output:?}");
            assert!(String::from_utf8(output.stderr)?.contains("dry-run generation=2"));
        }
        Ok(())
    })
    .await
}

fn assert_spec_usage(error: &str, reason: &str) {
    let first = error.lines().next().unwrap_or_default();
    assert!(first.contains(reason), "{error:?}");
    assert!(error.contains("\nUsage: smg spec "), "{error:?}");
    assert!(error.ends_with("try '--help'.\n"), "{error:?}");
}

#[tokio::test]
async fn spec_rejects_invalid_principals_before_reading_files() -> Result<()> {
    let http = "http://127.0.0.1:1";
    let https = "https://127.0.0.1:1";
    for (name, url, args) in [
        ("op\nerator", http, &["get"][..]),
        ("", http, &["rollback", "1"]),
        ("op\terator", http, &["apply", "policy.yaml", "--dry-run"]),
        ("ops team", http, &["get"]),
        ("op\rerator", http, &["get"]),
        ("op\x7ferator", http, &["get"]),
        ("op\x1b[31m", http, &["get"]),
        ("opérator", https, &["--ca-cert", "missing.pem", "get"]),
    ] {
        let (_, error) = command(url, name, args, 2).await?;
        assert_spec_usage(&error, "--principal");
        assert!(name.is_empty() || !error.contains(name), "{error:?}");
    }
    Ok(())
}

#[tokio::test]
async fn spec_after_gateway_options_shows_the_required_order() -> Result<()> {
    let url = "http://127.0.0.1:1";
    for flag in ["--prefill", "--encode"] {
        let output = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
            .args([flag, url, "spec"])
            .args(["--controller", url, "--principal", "operator", "get"])
            .output()
            .await?;
        let error = String::from_utf8(output.stderr)?;
        assert_eq!(output.status.code(), Some(2), "{flag} {error}");
        assert!(output.stdout.is_empty());
        assert_spec_usage(&error, "spec must precede all options");
    }
    Ok(())
}

#[tokio::test]
async fn spec_rejects_ambiguous_writes_and_gateway_arguments_before_dialing() -> Result<()> {
    let url = "http://127.0.0.1:1";
    let (help, _) = command(url, "operator", &["--help"], 0).await?;
    for word in [
        "smg spec",
        "--controller",
        "--principal",
        "--ca-cert",
        "get",
        "apply",
        "rollback",
    ] {
        assert!(help.contains(word), "{help}");
    }
    let (help, _) = command(url, "operator", &["apply", "--help"], 0).await?;
    for flag in ["--dry-run", "--expected-digest", "--unguarded"] {
        assert!(help.contains(flag), "{help}");
    }
    for args in [
        &["apply", "policy.yaml"][..],
        &["apply", "policy.yaml", "--expected-digest", ""],
        &[
            "apply",
            "policy.yaml",
            "--unguarded",
            "--expected-digest",
            "old",
        ],
        &["apply", "policy.yaml", "--dry-run", "--unguarded"],
        &["rollback", "0"],
        &["--prefill", "http://example.com", "get"],
    ] {
        command(url, "operator", args, 2).await?;
    }
    for (controller, args) in [
        (url, &["--ca-cert", "root.pem", "get"][..]),
        ("https://localhost", &["get"]),
    ] {
        let (_, error) = command(controller, "operator", args, 2).await?;
        assert_spec_usage(&error, "--ca-cert");
    }
    for bad in [
        "http://user:secret@localhost",
        "http://localhost/?secret",
        "http://localhost/#secret",
        "http://127.0.0.1:1/secret/..",
        "http:///127.0.0.1:1",
        "http:localhost",
    ] {
        let (_, error) = command(bad, "operator", &["get"], 2).await?;
        assert_spec_usage(&error, "--controller");
        assert!(!error.contains("secret"), "{error}");
    }
    Ok(())
}
