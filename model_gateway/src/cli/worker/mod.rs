//! Operator worker-membership commands on the Grand Central control listener.

mod controller;

use std::{
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
    time::Duration,
};

use anyhow::{Context, Result};
use clap::{
    builder::NonEmptyStringValueParser, error::ErrorKind, ArgAction, Args, CommandFactory, Parser,
    Subcommand,
};
use tokio::{runtime::Builder, time::timeout};
use tonic::metadata::AsciiMetadataValue;
use url::Url;

use crate::cli::spec::{controller::Client, origin, read_ca, PrincipalParser};

/// Register, patch, deregister or list workers on a Grand Central controller
#[derive(Parser, Debug)]
#[command(bin_name = "smg worker")]
pub(super) struct Worker {
    /// HTTP or HTTPS URL of the controller's control listener
    #[arg(long, value_name = "URL")]
    controller: String,
    /// Operator name the controller accepts without verification
    #[arg(long, value_name = "NAME", value_parser = PrincipalParser)]
    principal: AsciiMetadataValue,
    /// PEM root certificate for HTTPS (required, at most 1 MiB)
    #[arg(long, value_name = "FILE")]
    ca_cert: Option<PathBuf>,
    #[command(subcommand)]
    operation: Operation,
}

#[derive(Args, Debug)]
pub(super) struct Target {
    /// Hexadecimal worker ID from register or list
    #[arg(long, value_name = "HEX", value_parser = parse_worker_id)]
    pub(super) id: u64,
    /// Current row revision from register or list
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    pub(super) revision: u64,
}

#[derive(Args, Debug)]
pub(super) struct RegisterArgs {
    /// Worker URL (e.g. grpc://host:port or http://host:port)
    #[arg(long, value_name = "URL", value_parser = NonEmptyStringValueParser::new())]
    pub(super) url: String,
    /// Wire protocol (required for --mode add)
    #[arg(long, value_parser = ["grpc", "http"])]
    pub(super) wire: Option<String>,
    /// Worker role (required for --mode add)
    #[arg(long, value_parser = ["single", "prefill", "decode", "encode"])]
    pub(super) role: Option<String>,
    /// Model ID served by the worker; repeat for multiple (required for --mode add)
    #[arg(long = "model", value_name = "MODEL", action = ArgAction::Append, value_parser = NonEmptyStringValueParser::new())]
    pub(super) models: Vec<String>,
    /// Engine runtime name (e.g. sglang, vllm, trtllm; required for gRPC engines)
    #[arg(long, value_name = "NAME", value_parser = NonEmptyStringValueParser::new())]
    pub(super) runtime: Option<String>,
    /// Worker label as KEY=VALUE; repeat for multiple
    #[arg(long = "label", value_name = "KEY=VALUE", action = ArgAction::Append, value_parser = parse_label)]
    pub(super) labels: Vec<(String, String)>,
    /// Controller health probes (`off` marks the worker ready immediately)
    #[arg(long, value_parser = ["on", "off"], default_value = "on")]
    pub(super) health_checks: String,
    /// Subscribe to KV-cache events on this worker
    #[arg(long, value_parser = ["on", "off"])]
    pub(super) kv_events: Option<String>,
    /// Registration mode
    #[arg(long, value_parser = ["add", "replace", "upsert"], default_value = "add")]
    pub(super) mode: String,
}

#[derive(Subcommand, Debug)]
pub(super) enum Operation {
    /// Register, update or replace a worker
    Register(RegisterArgs),
    /// Set or remove labels on a worker at a known revision
    Patch {
        #[command(flatten)]
        target: Target,
        /// Set label as KEY=VALUE; repeat for multiple
        #[arg(long = "label", value_name = "KEY=VALUE", action = ArgAction::Append, required_unless_present = "remove_labels", value_parser = parse_label)]
        labels: Vec<(String, String)>,
        /// Remove label key; repeat for multiple
        #[arg(long = "remove-label", value_name = "KEY", action = ArgAction::Append, required_unless_present = "labels", value_parser = NonEmptyStringValueParser::new())]
        remove_labels: Vec<String>,
    },
    /// Drain or remove a worker at a known revision
    Deregister {
        #[command(flatten)]
        target: Target,
        /// Mark the worker draining instead of removing it immediately
        #[arg(long)]
        drain: bool,
    },
    /// List registered workers (rows on stdout, metadata on stderr)
    List {
        /// Filter to workers serving this model ID; repeat for multiple
        #[arg(long = "model", value_name = "MODEL", action = ArgAction::Append, value_parser = NonEmptyStringValueParser::new())]
        models: Vec<String>,
    },
}

pub(super) fn usage_error(kind: ErrorKind, message: &str) -> clap::Error {
    Worker::command().error(kind, message)
}

fn parse_worker_id(raw: &str) -> Result<u64, String> {
    let hex = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    if hex.is_empty() || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err("expected a hexadecimal worker id".to_owned());
    }
    let id = u64::from_str_radix(hex, 16)
        .map_err(|_| "worker id must fit in 64-bit hexadecimal".to_owned())?;
    (id != 0)
        .then_some(id)
        .ok_or_else(|| "worker id must be non-zero".to_owned())
}

fn parse_label(raw: &str) -> Result<(String, String), String> {
    let Some((key, value)) = raw.split_once('=') else {
        return Err("expected KEY=VALUE".to_owned());
    };
    if key.is_empty() {
        return Err("label key must not be empty".to_owned());
    }
    Ok((key.to_owned(), value.to_owned()))
}

impl Worker {
    pub(super) fn run(self) -> ExitCode {
        let Some(url) = origin(&self.controller) else {
            usage_error(
                ErrorKind::InvalidValue,
                "--controller requires an HTTP or HTTPS origin without credentials, path, query or fragment",
            )
            .exit();
        };
        if (url.scheme() == "https") != self.ca_cert.is_some() {
            usage_error(
                ErrorKind::InvalidValue,
                "HTTPS requires --ca-cert and HTTP does not accept it",
            )
            .exit();
        }
        if let Operation::Register(args) = &self.operation {
            if args.mode == "add"
                && (args.wire.is_none() || args.role.is_none() || args.models.is_empty())
            {
                usage_error(
                    ErrorKind::MissingRequiredArgument,
                    "--mode add requires --wire, --role and at least one --model",
                )
                .exit();
            }
        }
        match self.execute(url) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                let _ = writeln!(io::stderr(), "error: {error:#}");
                ExitCode::FAILURE
            }
        }
    }

    fn execute(self, url: Url) -> Result<()> {
        let ca = self.ca_cert.as_deref().map(read_ca).transpose()?;
        let runtime = Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut client = Client::new(&url, self.principal, ca)?;
            timeout(
                Duration::from_secs(30),
                controller::send(&mut client, self.operation),
            )
            .await
            .context("controller request timed out, check the worker list before retrying")?
        })
    }
}
