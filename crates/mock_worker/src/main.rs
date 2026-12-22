//! mock-worker: many mock HTTP and/or gRPC inference workers in one process, to scale-test the SMG
//! gateway's routing and runtime behavior.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a command-line tool reports on its standard streams"
)]

use std::{io::IsTerminal, pin::pin, process::ExitCode, sync::Arc};

use mock_worker::{admin, config::Config, drain, grpc, http, replay::Capture, zmq};
#[cfg(unix)]
use tokio::signal::unix::Signal;
use tokio::sync::watch;

#[tokio::main]
async fn main() -> ExitCode {
    // Before anything builds a TLS configuration or an HTTP client.
    mock_worker::tls::install_crypto_provider();
    tracing_subscriber::fmt()
        .with_max_level(tracing::Level::INFO)
        .with_ansi(std::io::stdout().is_terminal())
        .init();

    if std::env::args()
        .skip(1)
        .any(|arg| arg == "-h" || arg == "--help")
    {
        println!("{}", mock_worker::config::usage());
        return ExitCode::SUCCESS;
    }

    let cfg = match Config::from_args() {
        Ok(cfg) => Arc::new(cfg),
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };

    // A capture file that cannot be opened is a config error. Check it once here: a gRPC worker
    // that failed to open it later would stop while the process kept running.
    if let Some(path) = &cfg.replay.capture {
        if let Err(e) = Capture::open(path) {
            eprintln!(
                "mock-worker: cannot open capture file {}: {e}",
                path.display()
            );
            return ExitCode::from(2);
        }
    }

    if let Some(path) = &cfg.replay.script {
        match mock_worker::script::load(path) {
            Ok(answers) => tracing::info!(
                "mock-worker: {answers} scripted answers from {}",
                path.display()
            ),
            Err(e) => {
                eprintln!("mock-worker: cannot load script: {e}");
                return ExitCode::from(2);
            }
        }
    }

    tracing::info!(
        "mock-worker: {} http from :{}, {} grpc from :{}, model={}",
        cfg.http_count,
        cfg.http_base_port,
        cfg.grpc_count,
        cfg.grpc_base_port,
        cfg.model_id,
    );

    // Before any port is bound: as PID 1 of a container the process would drop a SIGTERM that
    // arrives once it is reachable.
    let mut signals = Signals::install();
    let (stop, stopped) = watch::channel(false);

    let mut workers = tokio::task::JoinSet::new();
    let mut admin = tokio::task::JoinSet::new();
    for i in 0..cfg.http_count {
        let Some(port) = cfg.http_base_port.checked_add(i) else {
            tracing::warn!("http port range overflowed u16 at offset {i}; stopping early");
            break;
        };
        workers.spawn(http::serve_until(
            cfg.clone(),
            cfg.host.clone(),
            port,
            stop_requested(stopped.clone()),
        ));
    }
    for i in 0..cfg.grpc_count {
        let Some(port) = cfg.grpc_base_port.checked_add(i) else {
            tracing::warn!("grpc port range overflowed u16 at offset {i}; stopping early");
            break;
        };
        workers.spawn(grpc::serve_until(
            cfg.clone(),
            cfg.host.clone(),
            port,
            stop_requested(stopped.clone()),
        ));
    }
    if let Some(port) = cfg.admin_port {
        admin.spawn(admin::serve_until(
            cfg.clone(),
            cfg.host.clone(),
            port,
            stop_requested(stopped.clone()),
        ));
    }
    if let Some(handshake) = cfg.zmq_handshake.clone() {
        for i in 0..cfg.zmq_count {
            let engine_index = cfg.zmq_start_index + i as u32;
            workers.spawn(zmq::serve_until(
                cfg.clone(),
                handshake.clone(),
                engine_index,
                stop_requested(stopped.clone()),
            ));
        }
    }

    tracing::info!(
        "started {} mock workers; SIGTERM or ctrl-c to stop",
        workers.len()
    );

    let signal = {
        let mut next = pin!(signals.next());
        loop {
            tokio::select! {
                Some(joined) = workers.join_next() => {
                    if let Err(e) = joined {
                        tracing::error!("mock worker task panicked: {e}");
                    }
                    if workers.is_empty() {
                        // A warning: a launcher quotes the last ERROR line, the worker's own
                        // reason.
                        tracing::warn!(
                            "the last mock worker stopped; nothing left to serve, exiting with a failure status"
                        );
                        return ExitCode::FAILURE;
                    }
                    tracing::warn!(
                        "a mock worker stopped (likely a port bind failure); {} still serving",
                        workers.len()
                    );
                }
                Some(joined) = admin.join_next() => {
                    match joined {
                        Ok(()) => tracing::warn!(
                            "the admin API stopped (likely a port bind failure); the workers keep serving"
                        ),
                        Err(e) => tracing::error!("admin API task panicked: {e}"),
                    }
                }
                signal = &mut next => break signal,
            }
        }
    };

    let deadline = cfg.drain_timeout;
    tracing::info!(
        "{signal}: draining {} in-flight request(s), up to {:.1} s",
        drain::in_flight(),
        deadline.as_secs_f64()
    );
    let _ = stop.send(true);
    let drain = async {
        while let Some(joined) = workers.join_next().await {
            if let Err(e) = joined {
                tracing::error!("mock worker task panicked: {e}");
            }
        }
        while let Some(joined) = admin.join_next().await {
            if let Err(e) = joined {
                tracing::error!("admin API task panicked: {e}");
            }
        }
    };
    tokio::select! {
        drained = tokio::time::timeout(deadline, drain) => match drained {
            Ok(()) => tracing::info!("drained; exiting"),
            Err(_) => tracing::warn!(
                "drain deadline of {:.1} s reached with {} request(s) still in flight; exiting",
                deadline.as_secs_f64(),
                drain::in_flight()
            ),
        },
        again = signals.next() => tracing::warn!(
            "{again} during the drain: exiting now with {} request(s) in flight",
            drain::in_flight()
        ),
    }
    ExitCode::SUCCESS
}

async fn stop_requested(mut stopped: watch::Receiver<bool>) {
    let _ = stopped.wait_for(|stop| *stop).await;
}

#[cfg(unix)]
struct Signals {
    terminate: Option<Signal>,
    interrupt: Option<Signal>,
}

#[cfg(unix)]
impl Signals {
    fn install() -> Self {
        use tokio::signal::unix::{signal, SignalKind};

        let listen = |kind: SignalKind, name: &str| match signal(kind) {
            Ok(signal) => Some(signal),
            Err(e) => {
                tracing::error!("failed to listen for {name}: {e}");
                None
            }
        };
        Self {
            terminate: listen(SignalKind::terminate(), "SIGTERM"),
            interrupt: listen(SignalKind::interrupt(), "SIGINT"),
        }
    }

    async fn next(&mut self) -> &'static str {
        let Self {
            terminate,
            interrupt,
        } = self;
        let terminate = async {
            match terminate {
                Some(terminate) => {
                    terminate.recv().await;
                }
                None => std::future::pending::<()>().await,
            }
        };
        let interrupt = async {
            match interrupt {
                Some(interrupt) => {
                    interrupt.recv().await;
                }
                None => std::future::pending::<()>().await,
            }
        };
        tokio::select! {
            () = terminate => "SIGTERM",
            () = interrupt => "SIGINT",
        }
    }
}

#[cfg(not(unix))]
struct Signals;

#[cfg(not(unix))]
impl Signals {
    fn install() -> Self {
        Self
    }

    async fn next(&mut self) -> &'static str {
        if let Err(e) = tokio::signal::ctrl_c().await {
            tracing::error!("failed to listen for ctrl-c: {e}");
            std::future::pending::<()>().await;
        }
        "SIGINT"
    }
}
