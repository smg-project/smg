//! With autoload enabled (the default), the CLI checks local paths before the runtime starts
//! or any listener binds. It checks `--tokenizer-path` or, if omitted, `--model-path`.
//! A missing local source is allowed if a gRPC worker may register. The first such worker
//! can supply the tokenizer. IGW allows late registration. Without IGW or discovery here,
//! worker URLs select the mode and HTTP alone offers no fallback. Even with IGW, validation
//! rejects unrecognized tokenizer layouts and missing or empty chat template files.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::allow_attributes)]

use std::{
    fs::{self, File},
    net::{Ipv4Addr, SocketAddr, TcpStream},
    path::Path,
    process::{Command, ExitStatus, Stdio},
    thread,
    time::{Duration, Instant},
};

use crate::gateway_launch::{free_ports, serial};

const IP: Ipv4Addr = Ipv4Addr::LOCALHOST;
const EXIT_TIMEOUT: Duration = Duration::from_secs(60);

struct Launch {
    /// `None` if the harness tried to kill the child after a connection or timeout.
    status: Option<ExitStatus>,
    listened: bool,
    log: String,
}

/// Bypass proxies so a lazy hub fetch fails locally on loopback port 9, assumed unused.
fn launch(args: &[&str], log_path: &Path) -> Launch {
    // Another test in this binary could take a picked port and make the connect succeed.
    let _serial = serial();
    let [port, metrics_port] = free_ports();
    let ip = IP.to_string();
    let log = File::create(log_path).expect("log file");
    let mut gateway = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"));
    for proxy in ["HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"] {
        gateway.env_remove(proxy).env_remove(proxy.to_lowercase());
    }
    let mut child = gateway
        .args(["--host", &ip, "--port", &port.to_string()])
        .args(["--prometheus-host", &ip])
        .args(["--prometheus-port", &metrics_port.to_string()])
        .args(args)
        .env("HF_ENDPOINT", "http://127.0.0.1:9")
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone().expect("log handle")))
        .stderr(Stdio::from(log))
        .spawn()
        .expect("spawn the gateway");
    let deadline = Instant::now() + EXIT_TIMEOUT;
    let address = SocketAddr::from((IP, port));
    let mut listened = false;
    let status = loop {
        if let Some(status) = child.try_wait().expect("poll the gateway") {
            break Some(status);
        }
        listened = TcpStream::connect_timeout(&address, Duration::from_millis(200)).is_ok();
        if listened || Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(50));
    };
    Launch {
        status,
        listened,
        log: fs::read_to_string(log_path).unwrap_or_default(),
    }
}

/// Layout validation checks for `tokenizer.json` by name. Parsing runs in the background.
fn tokenizer_dir(dir: &Path) -> String {
    let tok = dir.join("tok");
    fs::create_dir(&tok).expect("the tokenizer directory");
    fs::write(tok.join("tokenizer.json"), "{}").expect("the tokenizer file");
    tok.to_str().expect("a UTF-8 path").to_string()
}

#[test]
fn an_unreadable_tokenizer_source_refuses_to_start() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let tok = tokenizer_dir(dir.path());
    let empty_dir = dir.path().join("empty-dir");
    fs::create_dir(&empty_dir).expect("the empty directory");
    let missing_template = dir.path().join("missing.jinja");
    let empty_template = dir.path().join("empty.jinja");
    fs::write(&empty_template, "").expect("the empty template");
    let empty_dir = empty_dir.to_str().expect("a UTF-8 path");
    let missing_template = missing_template.to_str().expect("a UTF-8 path");
    let empty_template = empty_template.to_str().expect("a UTF-8 path");
    let missing_model = dir.path().join("models").join("missing");
    let missing_model = missing_model.to_str().expect("a UTF-8 path");

    let cases: [(&str, Vec<&str>, &str, &str); 4] = [
        (
            "tokenizer-empty-dir",
            vec!["--enable-igw", "--tokenizer-path", empty_dir],
            "tokenizer_path",
            empty_dir,
        ),
        (
            "chat-template-missing",
            vec![
                "--enable-igw",
                "--tokenizer-path",
                &tok,
                "--chat-template",
                missing_template,
            ],
            "chat_template",
            missing_template,
        ),
        (
            "chat-template-empty",
            vec![
                "--enable-igw",
                "--tokenizer-path",
                &tok,
                "--chat-template",
                empty_template,
            ],
            "chat_template",
            empty_template,
        ),
        (
            "model-missing-http-only",
            vec![
                "--worker-urls",
                "http://127.0.0.1:1",
                "--model-path",
                missing_model,
            ],
            "model_path",
            missing_model,
        ),
    ];
    for (name, args, field, path) in cases {
        let launch = launch(&args, &dir.path().join(format!("{name}.log")));
        let log = &launch.log;
        assert!(
            !launch.listened,
            "{name}: the gateway served with a tokenizer source it cannot read\n{log}"
        );
        let status = launch.status.unwrap_or_else(|| {
            panic!("{name}: the gateway neither exited nor listened within {EXIT_TIMEOUT:?}\n{log}")
        });
        assert!(
            !status.success(),
            "{name}: the gateway exited successfully\n{log}"
        );
        assert!(
            !log.contains("panicked"),
            "{name}: a panic is not a configuration error\n{log}"
        );
        assert!(
            log.contains(field) && log.contains(path),
            "{name}: the error names neither the field nor the path\n{log}"
        );
    }
}

#[test]
fn a_present_tokenizer_source_or_a_hub_id_serves() {
    let dir = tempfile::tempdir().expect("a temp dir");
    let tok = tokenizer_dir(dir.path());
    let template = dir.path().join("template.jinja");
    fs::write(&template, "{{ messages }}").expect("the template");
    let template = template.to_str().expect("a UTF-8 path");
    let on_the_worker = dir.path().join("models").join("on-the-worker");
    let on_the_worker = on_the_worker.to_str().expect("a UTF-8 path");
    let cases: [(&str, Vec<&str>); 5] = [
        (
            "local-layout",
            vec![
                "--enable-igw",
                "--tokenizer-path",
                &tok,
                "--chat-template",
                template,
            ],
        ),
        (
            "hub-id",
            vec!["--enable-igw", "--tokenizer-path", "some-org/some-model"],
        ),
        // Worker initialization runs in the background, so the gateway can serve
        // before the worker with the model path registers.
        (
            "grpc-model-on-the-worker",
            vec![
                "--worker-urls",
                "grpc://127.0.0.1:1",
                "--model-path",
                on_the_worker,
            ],
        ),
        (
            "igw-model-missing",
            vec!["--enable-igw", "--model-path", on_the_worker],
        ),
        (
            "igw-tokenizer-missing",
            vec!["--enable-igw", "--tokenizer-path", on_the_worker],
        ),
    ];
    for (name, args) in cases {
        let launch = launch(&args, &dir.path().join(format!("{name}.log")));
        assert!(
            launch.listened,
            "{name}: the gateway did not serve (status {:?})\n{}",
            launch.status, launch.log
        );
    }
}
