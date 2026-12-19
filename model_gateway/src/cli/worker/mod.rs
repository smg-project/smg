//! Operator worker-membership commands on the Grand Central control listener.

mod controller;

use std::{collections::HashSet, process::ExitCode};

use clap::{
    builder::NonEmptyStringValueParser, error::ErrorKind, ArgAction, Args, CommandFactory, Parser,
    Subcommand, ValueEnum,
};
#[cfg(test)]
pub(in crate::cli) use controller::write_event;
use smg_worker::identity::basic::RuntimeType;

use crate::{
    cli::spec::{controller::one_line, ControlArgs},
    config::validate_worker_url,
};

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(super) enum Wire {
    Grpc,
    Http,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(super) enum WorkerRole {
    Single,
    Prefill,
    Decode,
    Encode,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(super) enum Toggle {
    On,
    Off,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
pub(super) enum RegisterMode {
    Add,
    Replace,
    Upsert,
}

/// Register, patch, deregister or list workers on a Grand Central controller
#[derive(Parser, Debug)]
#[command(bin_name = "smg worker")]
pub(super) struct Worker {
    #[command(flatten)]
    control: ControlArgs,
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
    /// Worker URL (http://, https:// or grpc://)
    #[arg(long, value_name = "URL", value_parser = NonEmptyStringValueParser::new())]
    pub(super) url: String,
    /// Wire protocol (required for --mode add)
    #[arg(long, value_enum)]
    pub(super) wire: Option<Wire>,
    /// Worker role (required for --mode add)
    #[arg(long, value_enum)]
    pub(super) role: Option<WorkerRole>,
    /// Model ID served by the worker; repeat for multiple (required for --mode add)
    #[arg(long = "model", value_name = "MODEL", action = ArgAction::Append, value_parser = NonEmptyStringValueParser::new())]
    pub(super) models: Vec<String>,
    /// Engine runtime name (sglang, vllm, trtllm, mlx, tokenspeed; required with --wire grpc)
    #[arg(long, value_name = "NAME", value_parser = NonEmptyStringValueParser::new())]
    pub(super) runtime: Option<String>,
    /// Worker label as KEY=VALUE; repeat for multiple
    #[arg(long = "label", value_name = "KEY=VALUE", action = ArgAction::Append, value_parser = parse_label)]
    pub(super) labels: Vec<(String, String)>,
    /// Controller health probes (`off` waits for readiness; unset on upsert/replace re-enables probes)
    #[arg(long, value_enum, default_value = "on")]
    pub(super) health_checks: Toggle,
    /// Subscribe to KV-cache events on this gRPC worker
    #[arg(long, value_enum)]
    pub(super) kv_events: Option<Toggle>,
    /// Registration mode (upsert and replace take labels and health checks whole from this call; --kv-events updates only events and preserves load and scrape settings)
    #[arg(long, value_enum, default_value = "add")]
    pub(super) mode: RegisterMode,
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

fn is_grpc_runtime(raw: &str) -> bool {
    matches!(
        raw.parse::<RuntimeType>(),
        Ok(RuntimeType::Sglang
            | RuntimeType::Vllm
            | RuntimeType::Trtllm
            | RuntimeType::Mlx
            | RuntimeType::TokenSpeed)
    )
}

fn check_unique_labels(labels: &[(String, String)]) -> Result<(), (ErrorKind, String)> {
    let mut seen = HashSet::with_capacity(labels.len());
    for (key, _) in labels {
        if !seen.insert(key.as_str()) {
            return Err((
                ErrorKind::InvalidValue,
                format!("duplicate --label key '{}'", one_line(key)),
            ));
        }
    }
    Ok(())
}

impl Operation {
    fn validate(&self) -> Result<(), (ErrorKind, String)> {
        match self {
            Self::Register(args) => validate_register(args),
            Self::Patch { labels, .. } => check_unique_labels(labels),
            Self::Deregister { .. } | Self::List { .. } => Ok(()),
        }
    }
}

fn validate_register(args: &RegisterArgs) -> Result<(), (ErrorKind, String)> {
    let invalid = |msg: &str| (ErrorKind::InvalidValue, msg.to_owned());
    let missing = |msg: &str| (ErrorKind::MissingRequiredArgument, msg.to_owned());
    if args.mode == RegisterMode::Add
        && (args.wire.is_none() || args.role.is_none() || args.models.is_empty())
    {
        return Err(missing(
            "--mode add requires --wire, --role and at least one --model",
        ));
    }
    if let Err(error) = validate_worker_url(&args.url) {
        return Err((
            ErrorKind::InvalidValue,
            format!("--url: {}", one_line(&error.to_string())),
        ));
    }
    let scheme = args.url.split_once("://").map_or("", |(s, _)| s);
    match (args.wire, scheme) {
        (Some(Wire::Grpc), "grpc" | "http")
        | (Some(Wire::Http), "http" | "https")
        | (None, "http" | "https" | "grpc") => {}
        (Some(Wire::Grpc), _) => {
            return Err(invalid(
                "--wire grpc requires a grpc:// or http:// worker --url",
            ))
        }
        (Some(Wire::Http), _) => {
            return Err(invalid(
                "--wire http requires an http:// or https:// worker --url",
            ))
        }
        (None, _) => {
            return Err(invalid(
                "--url requires an http://, https:// or grpc:// scheme",
            ))
        }
    }
    const GRPC_RUNTIMES: &str = "sglang, vllm, trtllm, mlx or tokenspeed";
    let grpc = args.wire == Some(Wire::Grpc) || scheme == "grpc";
    let may_be_grpc = grpc || (args.wire.is_none() && scheme == "http");
    match args.runtime.as_deref() {
        None if args.wire == Some(Wire::Grpc) => {
            return Err(missing(&format!(
                "--wire grpc requires --runtime ({GRPC_RUNTIMES})"
            )));
        }
        Some(runtime) if grpc && !is_grpc_runtime(runtime) => {
            return Err(invalid(&format!(
                "--wire grpc requires a supported --runtime ({GRPC_RUNTIMES})"
            )));
        }
        Some(runtime) if may_be_grpc && !is_grpc_runtime(runtime) => {
            return Err(invalid(&format!(
                "--runtime on an http:// URL without --wire must be a supported gRPC runtime ({GRPC_RUNTIMES}); pass --wire http for an HTTP worker runtime"
            )));
        }
        _ => {}
    }
    if args.kv_events == Some(Toggle::On) && !grpc {
        return Err(invalid(
            "--kv-events on requires --wire grpc or a grpc:// worker --url",
        ));
    }
    check_unique_labels(&args.labels)
}

impl Worker {
    pub(super) fn run(self) -> ExitCode {
        if let Err((kind, message)) = self.operation.validate() {
            usage_error(kind, &message).exit();
        }
        self.control.run(
            usage_error,
            "controller request timed out, check the worker list before retrying",
            async |client| controller::send(client, self.operation).await,
        )
    }
}
