//! Operator commands on the Grand Central control listener.

pub(in crate::cli) mod controller;

use std::{
    ffi::OsStr,
    fs::File,
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    time::Duration,
};

use anyhow::{anyhow, ensure, Context, Result};
use clap::{
    builder::{NonEmptyStringValueParser, TypedValueParser},
    error::ErrorKind,
    Args, CommandFactory, Parser, Subcommand,
};
use rustls::{
    pki_types::{pem::PemObject, CertificateDer},
    RootCertStore,
};
use smg_grand_central::document::operator::{Format, MAX_DOCUMENT_BYTES};
use tokio::{runtime::Builder, time::timeout};
use tonic::metadata::AsciiMetadataValue;
use url::Url;

#[derive(Args, Debug)]
pub(in crate::cli) struct ControlArgs {
    /// HTTP or HTTPS URL of the controller's control listener
    #[arg(long, value_name = "URL")]
    controller: String,
    /// Operator name the controller accepts without verification
    #[arg(long, value_name = "NAME", value_parser = PrincipalParser)]
    principal: AsciiMetadataValue,
    /// PEM root certificate for HTTPS (required, at most 1 MiB)
    #[arg(long, value_name = "FILE")]
    ca_cert: Option<PathBuf>,
}

/// Read, apply or roll back a Grand Central controller's policy spec
#[derive(Parser, Debug)]
#[command(bin_name = "smg spec")]
pub(super) struct Spec {
    #[command(flatten)]
    control: ControlArgs,
    #[command(subcommand)]
    operation: Operation,
}

#[derive(Subcommand, Debug)]
enum Operation {
    /// Write the current document to stdout and its metadata to stderr
    Get,
    /// Validate and apply up to 128 KiB of YAML or JSON (.json)
    Apply {
        file: PathBuf,
        #[arg(long, help = "Validate without changing the running spec")]
        dry_run: bool,
        /// Match the digest from get (required unless --dry-run or --unguarded)
        #[arg(
            long,
            required_unless_present_any = ["dry_run", "unguarded"],
            value_parser = NonEmptyStringValueParser::new()
        )]
        expected_digest: Option<String>,
        /// Skip the digest check, including for the first apply to an empty store
        #[arg(long, conflicts_with_all = ["expected_digest", "dry_run"])]
        unguarded: bool,
    },
    /// Revalidate and restore a retained generation without a digest check
    Rollback {
        #[arg(value_parser = clap::value_parser!(u64).range(1..))]
        generation: u64,
    },
}

pub(super) fn usage_error(kind: ErrorKind, message: &str) -> clap::Error {
    Spec::command().error(kind, message)
}

// A function parser would echo the rejected name, including control characters.
#[derive(Clone)]
struct PrincipalParser;

impl TypedValueParser for PrincipalParser {
    type Value = AsciiMetadataValue;

    fn parse_ref(
        &self,
        cmd: &clap::Command,
        _: Option<&clap::Arg>,
        value: &OsStr,
    ) -> Result<Self::Value, clap::Error> {
        value
            .to_str()
            .filter(|name| !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_graphic()))
            .and_then(|name| name.parse().ok())
            .ok_or_else(|| {
                cmd.clone().error(
                    ErrorKind::InvalidValue,
                    "--principal requires a nonempty name in visible ASCII",
                )
            })
    }
}

// Check the spelling before URL parsing can discard a path or extra slash.
fn origin(input: &str) -> Option<Url> {
    let (scheme, rest) = input.split_once("://")?;
    let authority = rest.strip_suffix('/').unwrap_or(rest);
    if !(scheme.eq_ignore_ascii_case("http") || scheme.eq_ignore_ascii_case("https"))
        || authority.contains(['/', '\\', '@', '?', '#'])
        || authority
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    Url::parse(input).ok()
}

impl ControlArgs {
    pub(in crate::cli) fn run(
        self,
        usage: fn(ErrorKind, &str) -> clap::Error,
        timeout_message: &'static str,
        send: impl AsyncFnOnce(&mut controller::Client) -> Result<()>,
    ) -> ExitCode {
        let Some(url) = origin(&self.controller) else {
            usage(
                ErrorKind::InvalidValue,
                "--controller requires an HTTP or HTTPS origin without credentials, path, query or fragment",
            )
            .exit();
        };
        if (url.scheme() == "https") != self.ca_cert.is_some() {
            usage(
                ErrorKind::InvalidValue,
                "HTTPS requires --ca-cert and HTTP does not accept it",
            )
            .exit();
        }
        match self.execute(url, timeout_message, send) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                let _ = writeln!(io::stderr(), "error: {error:#}");
                ExitCode::FAILURE
            }
        }
    }

    fn execute(
        self,
        url: Url,
        timeout_message: &'static str,
        send: impl AsyncFnOnce(&mut controller::Client) -> Result<()>,
    ) -> Result<()> {
        let ca = self.ca_cert.as_deref().map(read_ca).transpose()?;
        let runtime = Builder::new_current_thread().enable_all().build()?;
        runtime.block_on(async {
            let mut client = controller::Client::new(&url, self.principal, ca)?;
            timeout(Duration::from_secs(30), send(&mut client))
                .await
                .context(timeout_message)?
        })
    }
}

impl Spec {
    pub(super) fn run(self) -> ExitCode {
        self.control.run(
            usage_error,
            "controller request timed out, check the running spec before retrying",
            async |client| self.operation.send(client).await,
        )
    }
}

impl Operation {
    async fn send(self, client: &mut controller::Client) -> Result<()> {
        match self {
            Self::Get => client.get().await,
            Self::Apply {
                file,
                dry_run,
                expected_digest,
                ..
            } => {
                let document = read(&file, MAX_DOCUMENT_BYTES)?;
                client
                    .apply(document, Format::of(&file), dry_run, expected_digest)
                    .await
            }
            Self::Rollback { generation } => client.rollback(generation).await,
        }
    }
}

fn read_ca(path: &Path) -> Result<RootCertStore> {
    let pem = read(path, 1024 * 1024).context("invalid --ca-cert")?;
    // A PEM decoder error can quote the file.
    let certs = CertificateDer::pem_slice_iter(&pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| anyhow!("invalid --ca-cert {path:?}: malformed PEM"))?;
    let mut roots = RootCertStore::empty();
    roots.add_parsable_certificates(certs);
    ensure!(
        !roots.is_empty(),
        "invalid --ca-cert {path:?}: no usable root certificate"
    );
    Ok(roots)
}

fn read(path: &Path, limit: u64) -> Result<Vec<u8>> {
    #[cfg(unix)]
    let file = {
        use rustix::fs::{open, Mode, OFlags};

        let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOCTTY | OFlags::CLOEXEC;
        open(path, flags, Mode::empty()).map(File::from)
    };
    #[cfg(not(unix))]
    let file = File::open(path);
    let file = file.with_context(|| format!("cannot open {path:?}"))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("cannot inspect {path:?}"))?;
    ensure!(metadata.is_file(), "{path:?} is not a regular file");
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("cannot read {path:?}"))?;
    ensure!(
        bytes.len() as u64 <= limit,
        "{path:?} exceeds the limit of {limit} bytes"
    );
    Ok(bytes)
}
