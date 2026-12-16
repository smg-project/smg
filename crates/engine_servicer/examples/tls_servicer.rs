//! A servicer under TLS over a mock engine: a real listener to dial, with
//! no engine to run.
//!
//! The vLLM servicer serves its gRPC listener under the files and the method
//! lists given, and a mock engine behind it answers every generation with
//! `--tokens` tokens, one per step. It is for a test that needs the far end
//! of a TLS dial as a deployment has it: of a gateway's `grpcs://` workers,
//! of a set of certificates and lists, of a method list.
//!
//! ```text
//! cargo run -p engine-servicer --example tls_servicer -- \
//!     --bind 127.0.0.1:50051 \
//!     --cert chain.pem --key key.pem --roots roots.pem \
//!     --deny-list deny.txt --allow-list allow.txt \
//!     --caller spiffe://cluster/router=/vllm.grpc.engine.VllmEngine/Generate,/vllm.grpc.engine.VllmEngine/GetModelInfo
//! ```
//!
//! `--roots` and `--caller` repeat. A caller is a name and the methods it
//! may call, by their full names, after `=` and between commas; a name alone
//! connects and calls nothing. `--model` names the model the servicer
//! reports (`org/model` without it), `--tokens` the tokens of a generation
//! (16), `--step-ms` the time between two steps of the engine (10).
//!
//! It prints `listening on <ip:port>` once the engine is ready, and serves
//! until the process is ended.
#![allow(clippy::print_stdout, clippy::print_stderr)]

use std::{collections::BTreeSet, path::PathBuf, process::ExitCode, time::Duration};

use engine_servicer::{
    CallerRule, PeerTlsFiles, ServicerConfig, ServicerTls, VllmModelInfo, VllmServicerConfig,
    VllmServicerServer,
};
use engine_zmq_client::{
    mock_engine::{connect_to_frontend, default_ready_response, EngineInbound, MockEngine},
    protocol::{
        handshake::EngineCoreReadyResponse,
        vllm::output::{
            EngineCoreFinishReason, EngineCoreOutput, EngineCoreOutputs, RequestBatchOutputs,
        },
    },
    EngineId,
};
use tokio::sync::mpsc;

/// What the command line asks for.
struct Args {
    bind: String,
    files: PeerTlsFiles,
    callers: Vec<CallerRule>,
    model: String,
    tokens: u32,
    step: Duration,
}

impl Args {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self, String> {
        let mut bind = None;
        let (mut cert, mut key) = (None, None);
        let mut roots = Vec::new();
        let (mut deny_list, mut allow_list) = (None, None);
        let mut callers = Vec::new();
        let mut model = "org/model".to_string();
        let (mut tokens, mut step_ms) = (16, 10);
        while let Some(flag) = args.next() {
            let value = args.next().ok_or_else(|| format!("{flag} takes a value"))?;
            let number = |value: &str| {
                value
                    .parse::<u32>()
                    .map_err(|error| format!("{flag} {value}: {error}"))
            };
            match flag.as_str() {
                "--bind" => bind = Some(value),
                "--cert" => cert = Some(PathBuf::from(value)),
                "--key" => key = Some(PathBuf::from(value)),
                "--roots" => roots.push(PathBuf::from(value)),
                "--deny-list" => deny_list = Some(PathBuf::from(value)),
                "--allow-list" => allow_list = Some(PathBuf::from(value)),
                "--caller" => callers.push(caller(&value)),
                "--model" => model = value,
                "--tokens" => tokens = number(&value)?.max(1),
                "--step-ms" => step_ms = number(&value)?,
                other => return Err(format!("{other}: no such flag")),
            }
        }
        if roots.is_empty() {
            return Err("--roots is needed".to_string());
        }
        Ok(Self {
            bind: bind.ok_or("--bind is needed")?,
            files: PeerTlsFiles {
                cert_chain: cert.ok_or("--cert is needed")?,
                private_key: key.ok_or("--key is needed")?,
                roots,
                deny_list,
                allow_list,
            },
            callers,
            model,
            tokens,
            step: Duration::from_millis(u64::from(step_ms)),
        })
    }
}

/// `name=method,method`, or a name alone.
fn caller(value: &str) -> CallerRule {
    let (name, methods) = value.split_once('=').unwrap_or((value, ""));
    CallerRule::new(name, methods.split(',').filter(|method| !method.is_empty()))
}

/// The mock engine's side: every request joins the running set, and each
/// step sends the next token of every running request, with a `length`
/// finish on a request's last. An abort takes its requests off the set.
async fn answer(engine: MockEngine, tokens: u32, step: Duration) {
    let (mut input, mut output) = engine.split();
    let (inbound, mut arrived) = mpsc::unbounded_channel();
    #[expect(
        clippy::disallowed_methods,
        reason = "the reader ends with the servicer's socket, as the mock engine does"
    )]
    let _reader = tokio::spawn(async move {
        while let Ok(message) = input.recv().await {
            if inbound.send(message).is_err() {
                return;
            }
        }
    });
    let mut running: Vec<(String, u32)> = Vec::new();
    loop {
        let mut next = if running.is_empty() {
            match arrived.recv().await {
                Some(message) => Some(message),
                None => return,
            }
        } else {
            arrived.try_recv().ok()
        };
        while let Some(message) = next {
            match message {
                EngineInbound::Add(request) => running.push((request.request_id.clone(), 0)),
                EngineInbound::Abort(ids) => running.retain(|(id, _)| !ids.contains(id)),
                _ => {}
            }
            next = arrived.try_recv().ok();
        }
        if running.is_empty() {
            continue;
        }
        tokio::time::sleep(step).await;
        for (_, sent) in &mut running {
            *sent += 1;
        }
        let finished: BTreeSet<String> = running
            .iter()
            .filter(|(_, sent)| *sent == tokens)
            .map(|(id, _)| id.clone())
            .collect();
        let outputs = EngineCoreOutputs::RequestBatch(RequestBatchOutputs {
            engine_index: 0,
            outputs: running
                .iter()
                .map(|(id, sent)| EngineCoreOutput {
                    request_id: id.clone().into(),
                    new_token_ids: vec![sent + 9],
                    finish_reason: (*sent == tokens).then_some(EngineCoreFinishReason::Length),
                    ..Default::default()
                })
                .collect(),
            finished_requests: (!finished.is_empty()).then_some(finished),
            ..Default::default()
        });
        if output.send_outputs(&outputs).await.is_err() {
            return;
        }
        running.retain(|(_, sent)| *sent < tokens);
    }
}

async fn run(args: Args) -> Result<(), String> {
    let dir = tempfile::tempdir().map_err(|error| error.to_string())?;
    let handshake = format!("ipc://{}", dir.path().join("handshake").display());
    let servicer = ServicerConfig {
        tls: Some(ServicerTls::new(args.files, args.callers)),
        ..ServicerConfig::new(
            args.bind,
            format!("ipc://{}", dir.path().join("engine").display()),
            &handshake,
        )
    };
    let server = VllmServicerServer::start(VllmServicerConfig {
        parallel_config: Default::default(),
        servicer,
        model: VllmModelInfo {
            model_path: args.model.clone(),
            served_model_name: args.model.clone(),
            tokenizer_path: args.model,
            is_generation: true,
            max_context_length: 4096,
            vocab_size: 1024,
            data_parallel_size: 1,
            ..Default::default()
        },
        media_processor: None,
    })
    .map_err(|error| error.to_string())?;
    // The mock names a vLLM release before the cap on distinct stop ids, so
    // the servicer reads no `VLLM_MAX_STOP_TOKEN_IDS` of the shell.
    let ready = EngineCoreReadyResponse {
        vllm_version: "0.33.0".to_string(),
        ..default_ready_response()
    };
    let engine = connect_to_frontend(&handshake, EngineId::from_engine_index(0), ready)
        .await
        .map_err(|error| format!("the mock engine's handshake: {error}"))?;
    while !server.engine_ready() {
        // A link that failed never comes ready.
        if let Some(error) = server.last_error().map_err(|error| error.to_string())? {
            return Err(format!("the engine's link: {error}"));
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    println!("listening on {}", server.address());
    answer(engine, args.tokens, args.step).await;
    Err("the servicer closed the engine's sockets".to_string())
}

#[tokio::main]
async fn main() -> ExitCode {
    let outcome = match Args::parse(std::env::args().skip(1)) {
        Ok(args) => run(args).await,
        Err(usage) => Err(usage),
    };
    match outcome {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("tls_servicer: {reason}");
            ExitCode::FAILURE
        }
    }
}
