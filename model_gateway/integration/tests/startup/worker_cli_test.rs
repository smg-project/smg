//! The `smg worker` executable against the controller's control and gateway listeners.

use std::{
    fs,
    net::{Ipv4Addr, SocketAddr},
    path::Path,
    time::Duration,
};

use anyhow::{Context, Result};
use smg_grand_central::service::controller::{
    Config, Controller, LeasePlace, Listener, Scope, State, Tls,
};
use smg_test_harness::test_certs::TestCertificates;
use tokio::{process::Command, sync::oneshot, time::timeout};

const POLICY: &str = "apiVersion: smg.policy/v1\nprofiles:\n  default:\n    pick: random\n";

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
    spec_file: Option<&Path>,
    role: State,
    check: impl AsyncFnOnce(SocketAddr, SocketAddr) -> Result<()>,
) -> Result<()> {
    let mut controller = Controller::bind(config).await?;
    controller.identity_as_told("control")?;
    if let Some(spec_file) = spec_file {
        controller.spec_file(spec_file).await?;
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

async fn leader(check: impl AsyncFnOnce(SocketAddr, SocketAddr) -> Result<()>) -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("policy.yaml");
    fs::write(&file, POLICY)?;
    serve(config("single"), Some(&file), State::Leader, check).await
}

fn client(url: &str, principal: &str) -> Command {
    let mut client = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"));
    client
        .args(["worker", "--controller", url, "--principal", principal])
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

async fn worker(address: SocketAddr, args: &[&str], exit: i32) -> Result<(String, String)> {
    command(&format!("http://{address}"), "operator", args, exit).await
}

fn field<'a>(text: &'a str, key: &str) -> Result<&'a str> {
    let prefix = format!("{key}=");
    text.split_whitespace()
        .find_map(|token| token.strip_prefix(&prefix))
        .with_context(|| format!("missing {key}= in {text:?}"))
}

fn assert_worker_usage(error: &str, reason: &str) {
    let first = error.lines().next().unwrap_or_default();
    assert!(first.contains(reason), "{error:?}");
    assert!(error.contains("\nUsage: smg worker "), "{error:?}");
    assert!(error.ends_with("try '--help'.\n"), "{error:?}");
}

#[tokio::test]
async fn register_list_patch_and_deregister_round_trip() -> Result<()> {
    leader(async |control, gateway| {
        let (rows, meta) = worker(control, &["list"], 0).await?;
        assert!(rows.is_empty(), "{rows:?}");
        assert!(meta.contains("workers=0"), "{meta}");

        let (out, added) = worker(
            control,
            &[
                "register",
                "--url",
                "grpc://127.0.0.1:30001",
                "--wire",
                "grpc",
                "--role",
                "single",
                "--runtime",
                "sglang",
                "--model",
                "meta-llama/Llama-3.1-8B",
                "--label",
                "tier=gpu",
                "--label",
                "tokenizer_path=/models/llama",
                "--health-checks",
                "off",
                "--kv-events",
                "on",
            ],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(added.starts_with("registered "), "{added}");
        assert_eq!(field(&added, "revision")?, "1");
        for expected in [
            "status=ready",
            "wire=grpc",
            "role=single",
            "runtime=sglang",
            "models=meta-llama/Llama-3.1-8B",
            "url=grpc://127.0.0.1:30001",
            "health_checks=off",
            "kv_events=on",
            "labels=tier=gpu,tokenizer_path=/models/llama",
        ] {
            assert!(added.contains(expected), "missing {expected} in {added}");
        }
        let id = field(&added, "id")?.to_owned();
        assert_eq!(id.len(), 16, "{id}");

        let (rows, meta) = worker(control, &["list"], 0).await?;
        assert!(meta.contains("workers=1"), "{meta}");
        assert!(meta.contains("truncated=false"), "{meta}");
        assert_eq!(rows.lines().count(), 1, "{rows}");
        assert!(rows.contains(&format!("id={id}")), "{rows}");
        assert!(rows.contains("status=ready"), "{rows}");
        assert!(rows.contains("health_checks=off"), "{rows}");
        assert!(rows.contains("kv_events=on"), "{rows}");

        let (empty, meta) = worker(control, &["list", "--model", "other"], 0).await?;
        assert!(empty.is_empty(), "{empty}");
        assert!(meta.contains("workers=0"), "{meta}");
        let (filtered, _) =
            worker(control, &["list", "--model", "meta-llama/Llama-3.1-8B"], 0).await?;
        assert!(filtered.contains(&format!("id={id}")), "{filtered}");

        let (out, patched) = worker(
            control,
            &[
                "patch",
                "--id",
                &id,
                "--revision",
                "1",
                "--label",
                "tier=canary",
                "--label",
                "zone=a",
                "--remove-label",
                "tokenizer_path",
            ],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(patched.starts_with("relabelled "), "{patched}");
        assert_eq!(field(&patched, "revision")?, "2");
        assert!(patched.contains("labels=tier=canary,zone=a"), "{patched}");
        assert!(!patched.contains("tokenizer_path"), "{patched}");

        let (_, stale) = worker(
            control,
            &["patch", "--id", &id, "--revision", "1", "--label", "a=b"],
            1,
        )
        .await?;
        assert!(stale.contains("revision 2"), "{stale}");

        let (out, upserted) = worker(
            control,
            &[
                "register",
                "--url",
                "grpc://127.0.0.1:30001",
                "--mode",
                "upsert",
                "--label",
                "tier=prod",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(upserted.starts_with("relabelled "), "{upserted}");
        assert_eq!(field(&upserted, "id")?, id);
        assert_eq!(field(&upserted, "revision")?, "3");
        assert!(upserted.contains("health_checks=off"), "{upserted}");
        assert!(upserted.contains("labels=tier=prod"), "{upserted}");

        // Omitting --health-checks off on upsert re-enables probes and drops the flag in output.
        let (out, probed) = worker(
            control,
            &[
                "register",
                "--url",
                "grpc://127.0.0.1:30001",
                "--mode",
                "upsert",
                "--label",
                "tier=prod",
            ],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(probed.starts_with("relabelled "), "{probed}");
        assert_eq!(field(&probed, "id")?, id);
        assert_eq!(field(&probed, "revision")?, "4");
        assert!(!probed.contains("health_checks=off"), "{probed}");

        let (out, replaced) = worker(
            control,
            &[
                "register",
                "--url",
                "grpc://127.0.0.1:30001",
                "--mode",
                "replace",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(replaced.starts_with("replaced "), "{replaced}");
        assert_eq!(field(&replaced, "old")?, id);
        let new_id = field(&replaced, "id")?.to_owned();
        assert_ne!(new_id, id);
        assert_eq!(field(&replaced, "revision")?, "1");
        assert!(replaced.contains("status=ready"), "{replaced}");
        assert!(replaced.contains("health_checks=off"), "{replaced}");

        let (out, drained) = worker(
            control,
            &["deregister", "--id", &new_id, "--revision", "1", "--drain"],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(drained.starts_with("status "), "{drained}");
        assert!(drained.contains(&format!("id={new_id}")), "{drained}");
        assert!(drained.contains("new=draining"), "{drained}");

        let (_, again) = worker(
            control,
            &["deregister", "--id", &new_id, "--revision", "1", "--drain"],
            0,
        )
        .await?;
        assert!(again.starts_with("relabelled "), "{again}");
        assert!(again.contains("status=draining"), "{again}");

        let (out, removed) = worker(
            control,
            &["deregister", "--id", &new_id, "--revision", "1"],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(removed.starts_with("removed "), "{removed}");
        assert!(removed.contains(&format!("id={new_id}")), "{removed}");
        assert!(removed.contains("draining=true"), "{removed}");

        let (rows, meta) = worker(control, &["list"], 0).await?;
        assert!(rows.is_empty(), "{rows:?}");
        assert!(meta.contains("workers=0"), "{meta}");

        let (_, denied) = worker(gateway, &["list"], 1).await?;
        assert!(denied.contains("listener"), "{denied}");
        let url = format!("http://{control}");
        let (_, denied) = command(&url, "two,names", &["list"], 1).await?;
        assert!(denied.contains("principal"), "{denied}");
        Ok(())
    })
    .await
}

#[tokio::test]
async fn worker_refusals_and_control_character_escaping() -> Result<()> {
    leader(async |control, _| {
        let (_, missing_wire) = worker(
            control,
            &[
                "register",
                "--url",
                "grpc://127.0.0.1:30002",
                "--mode",
                "upsert",
                "--model",
                "m1",
            ],
            1,
        )
        .await?;
        assert!(missing_wire.contains("spec.wire"), "{missing_wire}");

        let (_, absent) = worker(
            control,
            &[
                "register",
                "--url",
                "grpc://127.0.0.1:30002",
                "--mode",
                "replace",
            ],
            1,
        )
        .await?;
        assert!(absent.contains("no worker"), "{absent}");

        let dirty = "note=bad\nrow\r\x1b[31m\u{2028}end";
        let shown = r"note=bad\nrow\r\u{1b}[31m\u{2028}end";
        let (_, added) = worker(
            control,
            &[
                "register",
                "--url",
                "http://127.0.0.1:30003",
                "--wire",
                "http",
                "--role",
                "decode",
                "--model",
                "m1",
                "--label",
                dirty,
            ],
            0,
        )
        .await?;
        assert_eq!(field(&added, "status")?, "pending");
        assert!(!added.contains("health_checks=off"), "{added:?}");
        assert!(added.contains(shown), "{added:?}");
        assert_eq!(added.lines().count(), 1, "{added:?}");
        assert!(!added.contains(['\r', '\x1b', '\u{2028}']), "{added:?}");

        let (rows, _) = worker(control, &["list"], 0).await?;
        assert_eq!(field(&rows, "status")?, "pending");
        assert!(!rows.contains("health_checks=off"), "{rows:?}");
        assert!(rows.contains(shown), "{rows:?}");
        assert_eq!(rows.lines().count(), 1, "{rows:?}");
        assert!(!rows.contains(['\r', '\x1b', '\u{2028}']), "{rows:?}");

        let id = field(&added, "id")?.to_owned();
        let (_, dup) = worker(
            control,
            &[
                "register",
                "--url",
                "http://127.0.0.1:30003",
                "--wire",
                "http",
                "--role",
                "decode",
                "--model",
                "m1",
            ],
            1,
        )
        .await?;
        assert!(dup.contains(&id), "{dup}");

        let (_, both) = worker(
            control,
            &[
                "patch",
                "--id",
                &id,
                "--revision",
                "1",
                "--label",
                "k=v",
                "--remove-label",
                "k",
            ],
            1,
        )
        .await?;
        assert!(both.contains("remove_labels"), "{both}");

        let (_, missing) = worker(
            control,
            &["deregister", "--id", "deadbeef", "--revision", "1"],
            1,
        )
        .await?;
        assert!(missing.contains("no worker"), "{missing}");
        Ok(())
    })
    .await
}

#[tokio::test]
async fn a_standby_refuses_worker_writes() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("policy.yaml");
    fs::write(&file, POLICY)?;
    let replica = |name| {
        let mut cfg = config(name);
        cfg.election.lease = LeasePlace::File(dir.path().join("lease"));
        cfg
    };
    serve(
        replica("first"),
        Some(&file),
        State::Leader,
        async |_, _| {
            serve(
                replica("second"),
                Some(&file),
                State::Follower,
                async |control, _| {
                    let (_, error) = worker(
                        control,
                        &[
                            "register",
                            "--url",
                            "grpc://127.0.0.1:30001",
                            "--wire",
                            "grpc",
                            "--role",
                            "single",
                            "--runtime",
                            "sglang",
                            "--model",
                            "m1",
                        ],
                        1,
                    )
                    .await?;
                    assert!(error.contains("does not lead"), "{error}");
                    let (_, error) =
                        worker(control, &["deregister", "--id", "1", "--revision", "1"], 1).await?;
                    assert!(error.contains("does not lead"), "{error}");
                    Ok(())
                },
            )
            .await
        },
    )
    .await
}

#[tokio::test]
async fn worker_trusts_the_controllers_private_ca() -> Result<()> {
    let files = TestCertificates::generate().expect("test certificates");
    let other = TestCertificates::generate().expect("unrelated authority");
    let file = files.temp_dir.path().join("policy.yaml");
    fs::write(&file, POLICY)?;
    let mut cfg = config("one");
    let tls = Tls::of(
        files.server_cert_path.clone(),
        files.server_key_path.clone(),
        None,
    );
    for listener in &mut cfg.listeners {
        listener.tls = Some(tls.clone());
    }
    serve(cfg, Some(&file), State::Leader, async |control, _| {
        let url = format!("https://{control}");
        let wrong = ["--ca-cert", other.ca_cert_str(), "list"];
        command(&url, "operator", &wrong, 1).await?;
        let args = ["--ca-cert", files.ca_cert_str(), "list"];
        let (_, meta) = command(&url, "operator", &args, 0).await?;
        assert!(meta.contains("workers=0"), "{meta}");
        Ok(())
    })
    .await
}

#[tokio::test]
async fn worker_rejects_bad_arguments_before_dialing() -> Result<()> {
    let url = "http://127.0.0.1:1";
    let (help, _) = command(url, "operator", &["--help"], 0).await?;
    for word in [
        "smg worker",
        "--controller",
        "--principal",
        "--ca-cert",
        "register",
        "patch",
        "deregister",
        "list",
    ] {
        assert!(help.contains(word), "{help}");
    }
    let (help, _) = command(url, "operator", &["register", "--help"], 0).await?;
    for flag in [
        "--url",
        "--wire",
        "--role",
        "--model",
        "--runtime",
        "--label",
        "--health-checks",
        "--kv-events",
        "--mode",
    ] {
        assert!(help.contains(flag), "{help}");
    }

    let output = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
        .args(["--prefill", url, "worker"])
        .args(["--controller", url, "--principal", "operator", "list"])
        .output()
        .await?;
    let error = String::from_utf8(output.stderr)?;
    assert_eq!(output.status.code(), Some(2), "{error}");
    assert!(output.stdout.is_empty());
    assert_worker_usage(&error, "worker must precede all options");

    for args in [
        &["register"][..],
        &["register", "--url", "grpc://127.0.0.1:30001"],
        &[
            "register",
            "--url",
            "grpc://127.0.0.1:30001",
            "--mode",
            "add",
        ],
        &[
            "register",
            "--url",
            "grpc://127.0.0.1:30001",
            "--wire",
            "grpc",
            "--role",
            "single",
        ],
        &["patch", "--id", "1", "--label", "a=b"],
        &["patch", "--id", "1", "--revision", "1"],
        &["patch", "--id", "0", "--revision", "1", "--label", "a=b"],
        &[
            "patch",
            "--id",
            "nothex",
            "--revision",
            "1",
            "--label",
            "a=b",
        ],
        &["patch", "--id", "1", "--revision", "0", "--label", "a=b"],
        &[
            "patch",
            "--id",
            "1",
            "--revision",
            "1",
            "--label",
            "badlabel",
        ],
        &[
            "patch",
            "--id",
            "1",
            "--revision",
            "1",
            "--label",
            "=emptykey",
        ],
        &["deregister", "--id", "1"],
        &["deregister", "--id", "1", "--revision", "0"],
    ] {
        command(url, "operator", args, 2).await?;
    }

    for (controller, args) in [
        (url, &["--ca-cert", "root.pem", "list"][..]),
        ("https://localhost", &["list"]),
    ] {
        let (_, error) = command(controller, "operator", args, 2).await?;
        assert_worker_usage(&error, "--ca-cert");
    }
    for bad in [
        "http://user:secret@localhost",
        "http://localhost/?secret",
        "http://127.0.0.1:1/secret/..",
    ] {
        let (_, error) = command(bad, "operator", &["list"], 2).await?;
        assert_worker_usage(&error, "--controller");
        assert!(!error.contains("secret"), "{error}");
    }
    let (_, error) = command(url, "op\nerator", &["list"], 2).await?;
    assert_worker_usage(&error, "--principal");
    assert!(!error.contains("op\nerator"), "{error:?}");
    Ok(())
}

#[tokio::test]
async fn worker_rejects_missing_or_unsupported_grpc_runtime() -> Result<()> {
    let url = "http://127.0.0.1:1";
    for args in [
        &[
            "register",
            "--url",
            "grpc://127.0.0.1:30001",
            "--wire",
            "grpc",
            "--role",
            "single",
            "--model",
            "m1",
        ][..],
        &[
            "register",
            "--url",
            "grpc://127.0.0.1:30001",
            "--wire",
            "grpc",
            "--role",
            "single",
            "--runtime",
            "generic",
            "--model",
            "m1",
        ],
        &[
            "register",
            "--url",
            "grpc://127.0.0.1:30001",
            "--wire",
            "grpc",
            "--role",
            "single",
            "--runtime",
            "bogus",
            "--model",
            "m1",
        ],
        &[
            "register",
            "--url",
            "grpc://127.0.0.1:30001",
            "--mode",
            "upsert",
            "--runtime",
            "bogus",
        ],
        &[
            "register",
            "--mode",
            "upsert",
            "--url",
            "grpc://127.0.0.1:30001",
            "--wire",
            "grpc",
            "--role",
            "single",
            "--model",
            "m1",
        ],
        &[
            "register",
            "--mode",
            "upsert",
            "--url",
            "http://127.0.0.1:30001",
            "--wire",
            "grpc",
            "--role",
            "single",
            "--model",
            "m1",
        ],
        &[
            "register",
            "--mode",
            "replace",
            "--url",
            "http://127.0.0.1:30001",
            "--wire",
            "grpc",
        ],
    ] {
        let (_, error) = command(url, "operator", args, 2).await?;
        assert_worker_usage(&error, "--runtime");
    }
    for args in [
        &[
            "register",
            "--mode",
            "upsert",
            "--url",
            "http://127.0.0.1:30001",
            "--runtime",
            "generic",
        ][..],
        &[
            "register",
            "--mode",
            "upsert",
            "--url",
            "http://127.0.0.1:30001",
            "--runtime",
            "bogus",
        ],
        &[
            "register",
            "--mode",
            "replace",
            "--url",
            "http://127.0.0.1:30001",
            "--runtime",
            "generic",
        ],
        &[
            "register",
            "--mode",
            "replace",
            "--url",
            "http://127.0.0.1:30001",
            "--runtime",
            "bogus",
        ],
    ] {
        let (_, error) = command(url, "operator", args, 2).await?;
        assert_worker_usage(&error, "--runtime");
        assert!(error.contains("--wire http"), "{error}");
    }
    Ok(())
}

#[tokio::test]
async fn worker_rejects_invalid_or_wire_mismatched_urls() -> Result<()> {
    let url = "http://127.0.0.1:1";
    let (_, error) = command(
        url,
        "operator",
        &[
            "register",
            "--url",
            "grpcs://user:s3cret@worker:8443",
            "--wire",
            "grpc",
            "--role",
            "single",
            "--runtime",
            "sglang",
            "--model",
            "m1",
        ],
        2,
    )
    .await?;
    assert_worker_usage(&error, "grpcs://");
    assert!(!error.contains("s3cret"), "{error}");

    for args in [
        &[
            "register",
            "--url",
            "https://127.0.0.1:30001",
            "--wire",
            "grpc",
            "--role",
            "single",
            "--runtime",
            "sglang",
            "--model",
            "m1",
        ][..],
        &[
            "register",
            "--url",
            "grpc://127.0.0.1:30001",
            "--wire",
            "http",
            "--role",
            "single",
            "--model",
            "m1",
        ],
        &["register", "--url", "ipc:///tmp/worker", "--mode", "upsert"],
        &[
            "register",
            "--url",
            "tcp://127.0.0.1:30001",
            "--mode",
            "replace",
        ],
        &[
            "register",
            "--url",
            "HTTP://127.0.0.1:30001",
            "--wire",
            "http",
            "--role",
            "single",
            "--model",
            "m1",
        ],
    ] {
        let (_, error) = command(url, "operator", args, 2).await?;
        assert_worker_usage(&error, "--url");
    }
    Ok(())
}

#[tokio::test]
async fn worker_rejects_kv_events_on_for_http_workers() -> Result<()> {
    let url = "http://127.0.0.1:1";
    for args in [
        &[
            "register",
            "--url",
            "http://127.0.0.1:30001",
            "--wire",
            "http",
            "--role",
            "single",
            "--model",
            "m1",
            "--kv-events",
            "on",
        ][..],
        &[
            "register",
            "--url",
            "http://127.0.0.1:30001",
            "--mode",
            "upsert",
            "--kv-events",
            "on",
        ],
        &[
            "register",
            "--url",
            "https://127.0.0.1:30001",
            "--mode",
            "replace",
            "--kv-events",
            "on",
        ],
    ] {
        let (_, error) = command(url, "operator", args, 2).await?;
        assert_worker_usage(&error, "--kv-events");
    }
    Ok(())
}

#[tokio::test]
async fn worker_rejects_duplicate_label_keys() -> Result<()> {
    let url = "http://127.0.0.1:1";
    for args in [
        &[
            "register",
            "--url",
            "http://127.0.0.1:30001",
            "--wire",
            "http",
            "--role",
            "single",
            "--model",
            "m1",
            "--label",
            "tier=gpu",
            "--label",
            "tier=canary",
        ][..],
        &[
            "patch",
            "--id",
            "1",
            "--revision",
            "1",
            "--label",
            "k\n1=a",
            "--label",
            "k\n1=b",
        ],
    ] {
        let (_, error) = command(url, "operator", args, 2).await?;
        assert_worker_usage(&error, "duplicate --label key");
        assert!(!error.contains("k\n1"), "{error:?}");
    }
    Ok(())
}

#[tokio::test]
async fn worker_redacts_credentials_in_mutation_and_list_output() -> Result<()> {
    leader(async |control, _| {
        let (_, added) = worker(
            control,
            &[
                "register",
                "--url",
                "http://user:s3cret@127.0.0.1:30004/v1?token=s3cret",
                "--wire",
                "http",
                "--role",
                "single",
                "--model",
                "m1",
            ],
            0,
        )
        .await?;
        assert!(
            added.contains("url=http://***@127.0.0.1:30004/v1"),
            "{added}"
        );
        assert!(!added.contains("s3cret"), "{added}");

        let (rows, _) = worker(control, &["list"], 0).await?;
        assert!(rows.contains("url=http://127.0.0.1:30004/v1"), "{rows}");
        assert!(!rows.contains("s3cret"), "{rows}");
        assert!(!rows.contains("token="), "{rows}");

        let id = field(&added, "id")?.to_owned();
        let (_, removed) =
            worker(control, &["deregister", "--id", &id, "--revision", "1"], 0).await?;
        assert!(
            removed.contains("url=http://***@127.0.0.1:30004/v1"),
            "{removed}"
        );
        assert!(!removed.contains("s3cret"), "{removed}");
        Ok(())
    })
    .await
}

#[tokio::test]
async fn sourceless_controller_serves_worker_list() -> Result<()> {
    serve(
        config("sourceless"),
        None,
        State::Leader,
        async |control, _| {
            let (rows, meta) = worker(control, &["list"], 0).await?;
            assert!(rows.is_empty(), "{rows:?}");
            assert!(meta.contains("workers=0"), "{meta}");
            Ok(())
        },
    )
    .await
}

#[tokio::test]
async fn http_url_grpc_worker_upsert_enables_kv_events_in_place() -> Result<()> {
    leader(async |control, _| {
        let (_, added) = worker(
            control,
            &[
                "register",
                "--url",
                "http://127.0.0.1:30005",
                "--wire",
                "grpc",
                "--role",
                "single",
                "--runtime",
                "sglang",
                "--model",
                "m1",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(added.starts_with("registered "), "{added}");
        assert_eq!(field(&added, "revision")?, "1");
        assert_eq!(field(&added, "wire")?, "grpc");
        assert_eq!(field(&added, "url")?, "http://127.0.0.1:30005");
        assert_eq!(field(&added, "status")?, "ready");
        assert!(!added.contains("kv_events=on"), "{added}");
        let id = field(&added, "id")?.to_owned();

        let (out, updated) = worker(
            control,
            &[
                "register",
                "--mode",
                "upsert",
                "--url",
                "http://127.0.0.1:30005",
                "--wire",
                "grpc",
                "--runtime",
                "sglang",
                "--kv-events",
                "on",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(updated.starts_with("relabelled "), "{updated}");
        assert_eq!(field(&updated, "id")?, id);
        assert_eq!(field(&updated, "revision")?, "2");
        assert_eq!(field(&updated, "wire")?, "grpc");
        assert_eq!(field(&updated, "status")?, "ready");
        assert!(updated.contains("health_checks=off"), "{updated}");
        assert!(updated.contains("kv_events=on"), "{updated}");

        let (rows, meta) = worker(control, &["list"], 0).await?;
        assert!(meta.contains("workers=1"), "{meta}");
        assert_eq!(rows.lines().count(), 1, "{rows}");
        assert_eq!(field(&rows, "id")?, id);
        assert_eq!(field(&rows, "url")?, "http://127.0.0.1:30005");
        assert_eq!(field(&rows, "wire")?, "grpc");
        assert!(rows.contains("kv_events=on"), "{rows}");
        Ok(())
    })
    .await
}

#[tokio::test]
async fn http_url_grpc_worker_switch_to_http_clears_kv_events() -> Result<()> {
    leader(async |control, _| {
        let (_, added) = worker(
            control,
            &[
                "register",
                "--url",
                "http://127.0.0.1:30006",
                "--wire",
                "grpc",
                "--role",
                "single",
                "--runtime",
                "sglang",
                "--model",
                "m1",
                "--kv-events",
                "on",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(added.starts_with("registered "), "{added}");
        assert_eq!(field(&added, "wire")?, "grpc");
        assert!(added.contains("kv_events=on"), "{added}");
        let grpc_id = field(&added, "id")?.to_owned();

        let (out, switched) = worker(
            control,
            &[
                "register",
                "--mode",
                "upsert",
                "--url",
                "http://127.0.0.1:30006",
                "--wire",
                "http",
                "--runtime",
                "generic",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(out.is_empty(), "{out:?}");
        assert!(switched.starts_with("replaced "), "{switched}");
        assert_eq!(field(&switched, "old")?, grpc_id);
        let http_id = field(&switched, "id")?.to_owned();
        assert_ne!(http_id, grpc_id);
        assert_eq!(field(&switched, "wire")?, "http");
        assert_eq!(field(&switched, "runtime")?, "generic");
        assert_eq!(field(&switched, "status")?, "ready");
        assert!(!switched.contains("kv_events=on"), "{switched}");

        let (rows, meta) = worker(control, &["list"], 0).await?;
        assert!(meta.contains("workers=1"), "{meta}");
        assert_eq!(field(&rows, "id")?, http_id);
        assert_eq!(field(&rows, "wire")?, "http");
        assert_eq!(field(&rows, "runtime")?, "generic");
        assert!(!rows.contains("kv_events=on"), "{rows}");

        let (_, back_to_grpc) = worker(
            control,
            &[
                "register",
                "--mode",
                "upsert",
                "--url",
                "http://127.0.0.1:30006",
                "--wire",
                "grpc",
                "--runtime",
                "sglang",
                "--kv-events",
                "on",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert_eq!(field(&back_to_grpc, "wire")?, "grpc");
        assert!(back_to_grpc.contains("kv_events=on"), "{back_to_grpc}");

        let (_, replaced_http) = worker(
            control,
            &[
                "register",
                "--mode",
                "replace",
                "--url",
                "http://127.0.0.1:30006",
                "--wire",
                "http",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(replaced_http.starts_with("replaced "), "{replaced_http}");
        assert_eq!(field(&replaced_http, "wire")?, "http");
        assert!(!replaced_http.contains("kv_events=on"), "{replaced_http}");

        let (rows, _) = worker(control, &["list"], 0).await?;
        assert_eq!(field(&rows, "wire")?, "http");
        assert!(!rows.contains("kv_events=on"), "{rows}");
        Ok(())
    })
    .await
}

#[tokio::test]
async fn http_worker_runtime_upsert_preserves_load_and_scrape_signals() -> Result<()> {
    use smg_grand_central::service::{
        proto::{
            grand_central_client::GrandCentralClient, register_worker_request::Mode,
            snapshot_request::Slice, HealthPolicy, RegisterWorkerRequest, Role, Signals,
            SnapshotRequest, WireMode, WorkerSpec,
        },
        protocol::PRINCIPAL_ENTRY,
    };
    use tonic::{metadata::AsciiMetadataValue, Request};

    fn with_principal<T>(message: T) -> Request<T> {
        let mut req = Request::new(message);
        req.metadata_mut()
            .insert(PRINCIPAL_ENTRY, AsciiMetadataValue::from_static("operator"));
        req
    }

    leader(async |control, _| {
        let mut rpc = GrandCentralClient::connect(format!("http://{control}")).await?;

        let register_with_signals = |url: &str, wire: WireMode, events: bool| {
            let mut policy = HealthPolicy::default();
            policy.disabled = true;
            let mut signals = Signals::default();
            signals.events = events;
            signals.loads = true;
            signals.scrape = true;
            signals.scrape_interval_ms = 2_500;
            signals.scrape_family = "sglang".to_owned();
            let mut spec = WorkerSpec::default();
            spec.url = url.to_owned();
            spec.wire = wire as i32;
            spec.role = Role::Single as i32;
            spec.runtime = "sglang".to_owned();
            spec.models = vec!["m1".to_owned()];
            spec.health_policy = Some(policy);
            spec.signals = Some(signals);
            let mut req = RegisterWorkerRequest::default();
            req.spec = Some(spec);
            req.mode = Mode::Add as i32;
            req.wait_ready = true;
            req
        };

        let http_url = "http://127.0.0.1:30007";
        rpc.register_worker(with_principal(register_with_signals(
            http_url,
            WireMode::Http,
            false,
        )))
        .await?;

        let (_, updated) = worker(
            control,
            &[
                "register",
                "--mode",
                "upsert",
                "--url",
                http_url,
                "--wire",
                "http",
                "--runtime",
                "generic",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(updated.starts_with("relabelled "), "{updated}");
        assert_eq!(field(&updated, "wire")?, "http");
        assert_eq!(field(&updated, "runtime")?, "generic");

        let mut snap_req = SnapshotRequest::default();
        snap_req.slices = vec![Slice::Workers as i32];
        let snap = rpc
            .get_snapshot(with_principal(snap_req.clone()))
            .await?
            .into_inner();
        let row = snap
            .workers
            .iter()
            .find(|row| row.url == http_url)
            .context("http worker missing from snapshot")?;
        let signals = row.signals.as_ref().context("missing signals block")?;
        assert!(!signals.events, "{signals:?}");
        assert!(signals.loads, "{signals:?}");
        assert!(signals.scrape, "{signals:?}");
        assert_eq!(signals.scrape_interval_ms, 2_500, "{signals:?}");

        let grpc_url = "http://127.0.0.1:30008";
        rpc.register_worker(with_principal(register_with_signals(
            grpc_url,
            WireMode::Grpc,
            true,
        )))
        .await?;

        let (_, switched) = worker(
            control,
            &[
                "register",
                "--mode",
                "upsert",
                "--url",
                grpc_url,
                "--wire",
                "http",
                "--runtime",
                "generic",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(switched.starts_with("replaced "), "{switched}");
        assert_eq!(field(&switched, "wire")?, "http");
        assert!(!switched.contains("kv_events=on"), "{switched}");

        let snap = rpc
            .get_snapshot(with_principal(snap_req.clone()))
            .await?
            .into_inner();
        let row = snap
            .workers
            .iter()
            .find(|row| row.url == grpc_url)
            .context("switched worker missing from snapshot")?;
        let signals = row.signals.as_ref().context("missing signals block")?;
        assert!(!signals.events, "{signals:?}");
        assert!(signals.loads, "{signals:?}");
        assert!(signals.scrape, "{signals:?}");
        assert_eq!(signals.scrape_interval_ms, 2_500, "{signals:?}");

        // Explicit --kv-events off/on updates only events and preserves load and scrape settings.
        let kv_toggle_url = "http://127.0.0.1:30009";
        rpc.register_worker(with_principal(register_with_signals(
            kv_toggle_url,
            WireMode::Grpc,
            true,
        )))
        .await?;

        let (_, events_off) = worker(
            control,
            &[
                "register",
                "--mode",
                "upsert",
                "--url",
                kv_toggle_url,
                "--wire",
                "grpc",
                "--runtime",
                "sglang",
                "--kv-events",
                "off",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(!events_off.contains("kv_events=on"), "{events_off}");
        let snap = rpc
            .get_snapshot(with_principal(snap_req.clone()))
            .await?
            .into_inner();
        let row = snap
            .workers
            .iter()
            .find(|row| row.url == kv_toggle_url)
            .context("toggled worker missing from snapshot")?;
        let signals = row.signals.as_ref().context("missing signals block")?;
        assert!(!signals.events, "{signals:?}");
        assert!(signals.loads, "{signals:?}");
        assert!(signals.scrape, "{signals:?}");
        assert_eq!(signals.scrape_interval_ms, 2_500, "{signals:?}");

        let (_, events_on) = worker(
            control,
            &[
                "register",
                "--mode",
                "upsert",
                "--url",
                kv_toggle_url,
                "--wire",
                "grpc",
                "--runtime",
                "sglang",
                "--kv-events",
                "on",
                "--health-checks",
                "off",
            ],
            0,
        )
        .await?;
        assert!(events_on.contains("kv_events=on"), "{events_on}");
        let snap = rpc
            .get_snapshot(with_principal(snap_req.clone()))
            .await?
            .into_inner();
        let row = snap
            .workers
            .iter()
            .find(|row| row.url == kv_toggle_url)
            .context("re-enabled worker missing from snapshot")?;
        let signals = row.signals.as_ref().context("missing signals block")?;
        assert!(signals.events, "{signals:?}");
        assert!(signals.loads, "{signals:?}");
        assert!(signals.scrape, "{signals:?}");
        assert_eq!(signals.scrape_interval_ms, 2_500, "{signals:?}");

        // Direct RPC wire-only round trip (gRPC -> HTTP -> gRPC with signals omitted) preserves events.
        let rpc_round_trip_url = "http://127.0.0.1:30010";
        rpc.register_worker(with_principal(register_with_signals(
            rpc_round_trip_url,
            WireMode::Grpc,
            true,
        )))
        .await?;
        let wire_only = |wire: WireMode| {
            let mut policy = HealthPolicy::default();
            policy.disabled = true;
            let mut spec = WorkerSpec::default();
            spec.url = rpc_round_trip_url.to_owned();
            spec.wire = wire as i32;
            spec.health_policy = Some(policy);
            let mut req = RegisterWorkerRequest::default();
            req.spec = Some(spec);
            req.mode = Mode::Upsert as i32;
            req.wait_ready = true;
            req
        };
        rpc.register_worker(with_principal(wire_only(WireMode::Http)))
            .await?;
        rpc.register_worker(with_principal(wire_only(WireMode::Grpc)))
            .await?;
        let snap = rpc
            .get_snapshot(with_principal(snap_req))
            .await?
            .into_inner();
        let row = snap
            .workers
            .iter()
            .find(|row| row.url == rpc_round_trip_url)
            .context("round-trip worker missing from snapshot")?;
        let signals = row.signals.as_ref().context("missing signals block")?;
        assert!(signals.events, "{signals:?}");
        assert!(signals.loads, "{signals:?}");
        assert!(signals.scrape, "{signals:?}");
        assert_eq!(signals.scrape_interval_ms, 2_500, "{signals:?}");
        Ok(())
    })
    .await
}
