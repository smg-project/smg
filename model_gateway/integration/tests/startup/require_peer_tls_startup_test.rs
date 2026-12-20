//! The gateway runs as a process on purpose: the worker URL door and the dial hold the switch for
//! the whole process, and the binary is what wires them.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::allow_attributes
)]
use std::{
    fs::{self, File},
    net::SocketAddr,
    path::PathBuf,
    process::{Child, Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use gateway_launch::{
    base_args, free_ports, launch_in, log_with_line, serial, Serial, Until, EXIT_TIMEOUT, IP,
};
use smg_peer_tls::{
    testing::{Authority, PlainFiles, GATEWAY, ROUTER},
    Connector, Names,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    runtime::{Builder, Runtime},
    time,
};

use crate::gateway_launch;

const ENGINES: &str = "spiffe://example/engine/{model}";
const ONLY_GRPCS: &str = "it takes grpcs:// workers and no other";
const IO_TIMEOUT: Duration = Duration::from_secs(5);
const PLAIN_WORKERS: [&str; 5] = [
    "grpc://127.0.0.1:9",
    "http://127.0.0.1:9",
    "https://127.0.0.1:9",
    "tcp://127.0.0.1:9",
    "ipc:///tmp/no-such-engine.sock",
];

struct Deployment {
    router: PlainFiles,
    client: PlainFiles,
}

impl Deployment {
    fn new() -> Self {
        let authority = Authority::new();
        let router = authority.issue(ROUTER);
        let client = authority.issue(GATEWAY);
        Self {
            router: PlainFiles::new(&authority, &router, &[]),
            client: PlainFiles::new(&authority, &client, &[&router.serial]),
        }
    }

    fn flags(&self, set: [(&str, &str); 3], names: (&str, &str)) -> Vec<String> {
        let mut flags = Vec::new();
        for (flag, file) in set {
            flags.push(flag.to_string());
            flags.push(self.router.path(file).to_string_lossy().into_owned());
        }
        flags.extend([names.0.to_string(), names.1.to_string()]);
        flags
    }

    fn listener_end(&self) -> Vec<String> {
        self.flags(
            [
                ("--tls-cert-path", "chain.pem"),
                ("--tls-key-path", "key.pem"),
                ("--tls-client-ca-paths", "roots.pem"),
            ],
            ("--tls-client-peer-names", GATEWAY),
        )
    }

    fn worker_end(&self) -> Vec<String> {
        self.flags(
            [
                ("--client-cert-path", "chain.pem"),
                ("--client-key-path", "key.pem"),
                ("--ca-cert-paths", "roots.pem"),
            ],
            ("--worker-peer-names", ENGINES),
        )
    }

    fn both_ends(&self) -> Vec<String> {
        let mut flags = vec!["--require-peer-tls".to_string()];
        flags.extend(self.listener_end());
        flags.extend(self.worker_end());
        flags
    }

    fn dial(&self) -> Connector {
        self.client
            .trust()
            .connector(Names::one_of([ROUTER]).expect("names"), &[b"http/1.1"])
            .expect("a connector")
    }
}

fn strings(flags: &[&str]) -> Vec<String> {
    flags.iter().map(|flag| (*flag).to_string()).collect()
}

fn refused(case: &str, flags: &[String], variables: &[(&str, &str)]) -> String {
    let _serial = serial();
    let dir = tempfile::tempdir().expect("a temp dir");
    let [port, metrics_port] = free_ports();
    let mut args = base_args(port, metrics_port);
    args.extend(flags.iter().cloned());
    let launch = launch_in(
        &args,
        variables,
        &[port, metrics_port],
        Until::Bound,
        &dir.path().join("gateway.log"),
    );
    let log = launch.log;
    assert!(
        launch.bound.is_none(),
        "{case}: the gateway bound port {:?}\n{log}",
        launch.bound
    );
    let status = launch.status.unwrap_or_else(|| {
        panic!("{case}: the gateway neither exited nor listened within {EXIT_TIMEOUT:?}\n{log}")
    });
    assert!(
        !status.success(),
        "{case}: the gateway exited in success\n{log}"
    );
    log
}

struct Serving {
    child: Child,
    log: PathBuf,
    addr: SocketAddr,
    dial: Connector,
    runtime: Runtime,
    _dir: tempfile::TempDir,
    _serial: Serial,
}

impl Serving {
    fn start(deployment: &Deployment, flags: &[String]) -> Self {
        let serial = serial();
        let dir = tempfile::tempdir().expect("a temp dir");
        let log = dir.path().join("gateway.log");
        let [port, metrics_port] = free_ports();
        let mut args = base_args(port, metrics_port);
        args.extend(deployment.both_ends());
        args.extend(flags.iter().cloned());
        let file = File::create(&log).expect("log file");
        let child = Command::new(env!("CARGO_BIN_EXE_smg-test-gateway"))
            .args(&args)
            .env_remove("RUST_LOG")
            .stdin(Stdio::null())
            .stdout(Stdio::from(file.try_clone().expect("log handle")))
            .stderr(Stdio::from(file))
            .spawn()
            .expect("spawn the gateway");
        let mut serving = Self {
            child,
            log,
            addr: SocketAddr::from((IP, port)),
            dial: deployment.dial(),
            runtime: Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("a runtime"),
            _dir: dir,
            _serial: serial,
        };
        let deadline = Instant::now() + EXIT_TIMEOUT;
        loop {
            if let Some(status) = serving.child.try_wait().expect("poll the gateway") {
                panic!(
                    "the gateway exited ({status}) before serving\n{}",
                    serving.log()
                );
            }
            if serving
                .call("GET", "/health", None)
                .is_some_and(|(status, _)| status == 200)
            {
                return serving;
            }
            assert!(
                Instant::now() < deadline,
                "the gateway did not serve within {EXIT_TIMEOUT:?}\n{}",
                serving.log()
            );
            thread::sleep(Duration::from_millis(50));
        }
    }

    fn log(&self) -> String {
        fs::read_to_string(&self.log).unwrap_or_default()
    }

    fn call(&self, method: &str, path: &str, body: Option<&str>) -> Option<(u16, String)> {
        self.runtime.block_on(async {
            let tcp = time::timeout(IO_TIMEOUT, TcpStream::connect(self.addr))
                .await
                .ok()?
                .ok()?;
            let (mut stream, _live) = time::timeout(IO_TIMEOUT, self.dial.connect(tcp))
                .await
                .ok()?
                .ok()?;
            let body = body.unwrap_or("");
            let request = format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\
                 Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(request.as_bytes()).await.ok()?;
            let mut answer = Vec::new();
            let _ = time::timeout(IO_TIMEOUT, stream.read_to_end(&mut answer)).await;
            let answer = String::from_utf8_lossy(&answer).into_owned();
            let status = answer.split(' ').nth(1)?.parse().ok()?;
            let body = answer
                .split_once("\r\n\r\n")
                .map(|(_, body)| body.to_string())
                .unwrap_or_default();
            Some((status, body))
        })
    }
}

impl Drop for Serving {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn with_the_switch_on_smg_refuses_to_start_without_the_tls_settings_of_both_ends() {
    let deployment = Deployment::new();
    let switch = || strings(&["--require-peer-tls"]);
    let cases = [
        ("neither end", Vec::new(), "--worker-peer-names"),
        (
            "the listener's end alone",
            deployment.listener_end(),
            "--worker-peer-names",
        ),
        (
            "the workers' end alone",
            deployment.worker_end(),
            "--tls-client-peer-names",
        ),
    ];
    for (case, one_end, lacking) in cases {
        let mut flags = switch();
        flags.extend(one_end);
        let log = refused(case, &flags, &[]);
        assert!(log.contains("--require-peer-tls: "), "{case}\n{log}");
        assert!(log.contains(lacking), "{case}\n{log}");
    }

    let serving = Serving::start(&deployment, &[]);
    assert_eq!(
        serving
            .call("GET", "/health", None)
            .map(|(status, _)| status),
        Some(200),
        "{}",
        serving.log()
    );
}

#[test]
fn with_the_switch_on_smg_refuses_to_start_with_each_listed_feature() {
    let deployment = Deployment::new();
    let dir = tempfile::tempdir().expect("a temp dir");
    let mcp = dir.path().join("mcp.yaml");
    fs::write(
        &mcp,
        "servers:\n  - name: tools\n    protocol: sse\n    url: \"http://127.0.0.1:9/sse\"\n",
    )
    .expect("the MCP configuration");
    let mcp = mcp.to_string_lossy().into_owned();

    let by_a_flag: [(&[&str], &str); 10] = [
        (
            &["--enable-mesh", "--mesh-advertise-host", "127.0.0.1"],
            "the mesh",
        ),
        (&["--mm-pixel-rdma"], "the RDMA lane"),
        (&["--rdma-listen-ip", "10.0.0.1"], "the RDMA lane"),
        (
            &["--multimodal-tensor-transport", "shm"],
            "a media transport other than inline",
        ),
        (
            &["--multimodal-tensor-transport", "auto"],
            "a media transport other than inline",
        ),
        (
            &["--multimodal-tensor-transport", "rdma"],
            "a media transport other than inline",
        ),
        (
            &[
                "--history-backend",
                "postgres",
                "--postgres-db-url",
                "postgres://user@127.0.0.1:9/history",
            ],
            "a history backend other than memory or none",
        ),
        (
            &[
                "--history-backend",
                "redis",
                "--redis-url",
                "redis://127.0.0.1:9",
            ],
            "a history backend other than memory or none",
        ),
        (
            &[
                "--backend",
                "openai",
                "--worker-urls",
                "https://api.example.com",
            ],
            "an external provider",
        ),
        (&["--mcp-config-path", &mcp], "MCP servers"),
    ];
    let by_a_variable = [
        (
            ("SMG_MM_TENSOR_TRANSPORT", "shm"),
            "a media transport other than inline",
        ),
        (("SMG_MM_PIXEL_RDMA", "1"), "the RDMA lane"),
        (("SMG_RDMA_LISTEN_IP", "10.0.0.1"), "the RDMA lane"),
        (
            ("SMG_CACHE_TRACE_HEADER", "1"),
            "the cache-trace response header",
        ),
    ];
    let cases = by_a_flag
        .iter()
        .map(|(flags, feature)| (strings(flags), None, *feature))
        .chain(
            by_a_variable
                .iter()
                .map(|(variable, feature)| (Vec::new(), Some(*variable), *feature)),
        );
    for (feature_flags, variable, feature) in cases {
        let case = format!("{feature_flags:?} {variable:?}");
        let mut flags = deployment.both_ends();
        flags.extend(feature_flags);
        let variables: Vec<(&str, &str)> = variable.into_iter().collect();
        let log = refused(&case, &flags, &variables);
        assert!(
            log.contains(&format!(
                "--require-peer-tls: the gateway cannot start with {feature}"
            )),
            "{case}\n{log}"
        );
    }
}

#[test]
fn with_the_switch_on_a_plaintext_worker_is_refused_from_every_source() {
    let deployment = Deployment::new();

    for worker in PLAIN_WORKERS {
        let mut flags = deployment.both_ends();
        flags.extend(strings(&["--worker-urls", worker]));
        let log = refused(worker, &flags, &[]);
        assert!(log.contains(ONLY_GRPCS), "{worker}\n{log}");
    }

    let dir = tempfile::tempdir().expect("a temp dir");
    let manifest = dir.path().join("workers.json");
    fs::write(
        &manifest,
        r#"{"version": 1, "workers": [{"url": "grpc://127.0.0.1:9"}]}"#,
    )
    .expect("the manifest");
    let serving = Serving::start(
        &deployment,
        &strings(&[
            "--discovery-provider",
            "file",
            "--discovery-file",
            &manifest.to_string_lossy(),
        ]),
    );
    let refusal = "invalid url: the gateway requires TLS to its workers";
    if let Err(log) = log_with_line(&serving.log, refusal, EXIT_TIMEOUT) {
        panic!("the manifest's plain worker was not refused\n{log}");
    }

    for worker in PLAIN_WORKERS {
        let body = format!(r#"{{"url": "{worker}"}}"#);
        let (status, answer) = serving
            .call("POST", "/workers", Some(&body))
            .unwrap_or_else(|| panic!("{worker}: no answer\n{}", serving.log()));
        assert_eq!(status, 400, "{worker}: {answer}");
        assert!(answer.contains(ONLY_GRPCS), "{worker}: {answer}");
    }

    let (status, listed) = serving
        .call("GET", "/workers", None)
        .unwrap_or_else(|| panic!("no list of workers\n{}", serving.log()));
    assert_eq!(status, 200, "{listed}");
    assert!(!listed.contains("127.0.0.1:9"), "{listed}");
    assert!(!listed.contains("no-such-engine"), "{listed}");
}
