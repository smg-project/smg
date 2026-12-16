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
    spec_file: &Path,
    role: State,
    check: impl AsyncFnOnce(SocketAddr, SocketAddr) -> Result<()>,
) -> Result<()> {
    let mut controller = Controller::bind(config).await?;
    controller.identity_as_told("control")?;
    controller.spec_file(spec_file).await?;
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
    serve(config("single"), &file, State::Leader, check).await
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
        for expected in [
            "revision=1",
            "status=ready",
            "wire=grpc",
            "role=single",
            "runtime=sglang",
            "models=meta-llama/Llama-3.1-8B",
            "url=grpc://127.0.0.1:30001",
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
        assert!(patched.contains("revision=2"), "{patched}");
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
        assert!(upserted.contains("revision=3"), "{upserted}");
        assert!(upserted.contains("labels=tier=prod"), "{upserted}");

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
        assert!(replaced.contains("revision=1"), "{replaced}");
        assert!(replaced.contains("status=ready"), "{replaced}");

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
        assert!(added.contains(shown), "{added:?}");
        assert_eq!(added.lines().count(), 1, "{added:?}");
        assert!(!added.contains(['\r', '\x1b', '\u{2028}']), "{added:?}");

        let (rows, _) = worker(control, &["list"], 0).await?;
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
    serve(replica("first"), &file, State::Leader, async |_, _| {
        serve(
            replica("second"),
            &file,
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
    })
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
    serve(cfg, &file, State::Leader, async |control, _| {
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
