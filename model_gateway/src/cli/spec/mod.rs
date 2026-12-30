//! Operator commands on the Grand Central control listener.

mod controller;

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
    CommandFactory, Parser, Subcommand,
};
use rustls::{
    pki_types::{pem::PemObject, CertificateDer},
    RootCertStore,
};
use smg_grand_central::document::operator::{Format, MAX_DOCUMENT_BYTES};
use tokio::{runtime::Builder, time::timeout};
use tonic::metadata::AsciiMetadataValue;
use url::Url;

/// Read or preview a Grand Central controller's policy spec
///
/// To change the running spec, edit the controller's --spec-file.
#[derive(Parser, Debug)]
#[command(bin_name = "smg spec")]
pub(super) struct Spec {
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

#[derive(Subcommand, Debug)]
enum Operation {
    /// Write the current document to stdout and its metadata to stderr
    Get,
    /// Dry-run up to 128 KiB of YAML or JSON (.json) against the leader
    ///
    /// To change the running spec, edit the controller's --spec-file.
    Apply {
        file: PathBuf,
        /// Validate without changing the running spec (required)
        #[arg(long, required = true)]
        dry_run: bool,
        /// Match the current digest from get
        #[arg(long, value_parser = NonEmptyStringValueParser::new())]
        expected_digest: Option<String>,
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
        _: &clap::Command,
        _: Option<&clap::Arg>,
        value: &OsStr,
    ) -> Result<Self::Value, clap::Error> {
        value
            .to_str()
            .filter(|name| !name.is_empty() && name.bytes().all(|byte| byte.is_ascii_graphic()))
            .and_then(|name| name.parse().ok())
            .ok_or_else(|| {
                usage_error(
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

impl Spec {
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
            let client = controller::Client::new(&url, self.principal, ca)?;
            timeout(Duration::from_secs(30), self.operation.send(client))
                .await
                .context("controller request timed out")?
        })
    }
}

impl Operation {
    async fn send(self, mut client: controller::Client) -> Result<()> {
        match self {
            Self::Get => client.get().await,
            Self::Apply {
                file,
                dry_run: _,
                expected_digest,
            } => {
                let document = read(&file, MAX_DOCUMENT_BYTES)?;
                client
                    .apply(document, Format::of(&file), expected_digest)
                    .await
            }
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

#[cfg(test)]
#[path = "../../../tests/unit/cli/spec/tests.rs"]
mod tests;
