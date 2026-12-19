//! The controller validates and applies a change in one RPC.

use std::{
    io::{self, Write},
    time::Duration,
};

use anyhow::{bail, ensure, Context, Result};
use rustls::RootCertStore;
use smg_grand_central::{
    document::operator::Format,
    service::{
        proto::{
            grand_central_client::GrandCentralClient, ApplyMode, ApplyRequest, ApplyResult,
            DeregisterWorkerRequest, GetPolicySpecRequest, PatchWorkerRequest,
            RegisterWorkerRequest, RollbackRequest, Snapshot, SnapshotRequest, WorkerEvent,
        },
        protocol::PRINCIPAL_ENTRY,
    },
};
use tonic::{
    metadata::AsciiMetadataValue,
    transport::{Channel, ClientTlsConfig, Endpoint},
    Request,
};
use url::Url;

use crate::server::install_crypto_provider;

pub(in crate::cli) struct Client {
    rpc: GrandCentralClient<Channel>,
    principal: AsciiMetadataValue,
}

impl Client {
    pub(super) fn new(
        url: &Url,
        principal: AsciiMetadataValue,
        ca: Option<RootCertStore>,
    ) -> Result<Self> {
        let mut endpoint =
            Endpoint::from_shared(url.to_string())?.connect_timeout(Duration::from_secs(5));
        if let Some(roots) = ca {
            install_crypto_provider();
            let name = url
                .host_str()
                .context("missing controller host")?
                .trim_matches(['[', ']']);
            let tls = ClientTlsConfig::new()
                .domain_name(name)
                .trust_anchors(roots.roots);
            endpoint = endpoint
                .tls_config(tls)
                .context("cannot configure controller TLS")?;
        }
        Ok(Self {
            rpc: GrandCentralClient::new(endpoint.connect_lazy()),
            principal,
        })
    }

    fn request<T>(&self, message: T) -> Request<T> {
        let mut request = Request::new(message);
        request
            .metadata_mut()
            .insert(PRINCIPAL_ENTRY, self.principal.clone());
        request
    }

    pub(in crate::cli) async fn register_worker(
        &mut self,
        request: RegisterWorkerRequest,
    ) -> Result<WorkerEvent> {
        let call = self.request(request);
        Ok(self.rpc.register_worker(call).await?.into_inner())
    }

    pub(in crate::cli) async fn patch_worker(
        &mut self,
        request: PatchWorkerRequest,
    ) -> Result<WorkerEvent> {
        let call = self.request(request);
        Ok(self.rpc.patch_worker(call).await?.into_inner())
    }

    pub(in crate::cli) async fn deregister_worker(
        &mut self,
        request: DeregisterWorkerRequest,
    ) -> Result<WorkerEvent> {
        let call = self.request(request);
        Ok(self.rpc.deregister_worker(call).await?.into_inner())
    }

    pub(in crate::cli) async fn get_snapshot(
        &mut self,
        request: SnapshotRequest,
    ) -> Result<Snapshot> {
        let call = self.request(request);
        Ok(self.rpc.get_snapshot(call).await?.into_inner())
    }

    pub(super) async fn get(&mut self) -> Result<()> {
        let read = self.request(GetPolicySpecRequest::default());
        let spec = self.rpc.get_policy_spec(read).await?.into_inner();
        let mut err = io::stderr().lock();
        writeln!(
            err,
            "generation={} digest={} format={} mode={} applied_unix_micros={}",
            spec.generation,
            one_line(&spec.digest),
            one_line(&spec.format),
            spec.mode().as_str_name(),
            spec.applied_unix_micros
        )?;
        for ack in spec.acks {
            writeln!(
                err,
                "gateway={} generation={} accepted={} error={:?}",
                one_line(&ack.gateway_id),
                ack.generation,
                ack.accepted,
                ack.error
            )?;
        }
        let mut out = io::stdout().lock();
        out.write_all(&spec.document)?;
        out.flush()?;
        Ok(())
    }

    pub(super) async fn apply(
        &mut self,
        document: Vec<u8>,
        format: Format,
        dry_run: bool,
        expected: Option<String>,
    ) -> Result<()> {
        let mut apply = ApplyRequest::default();
        apply.document = document;
        format.as_str().clone_into(&mut apply.format);
        apply.set_mode(if dry_run {
            ApplyMode::DryRun
        } else {
            ApplyMode::Enforce
        });
        apply.expected_digest = expected.unwrap_or_default();
        let write = self.request(apply);
        verdict(
            self.rpc.apply_policy_spec(write).await?.into_inner(),
            dry_run,
        )
    }

    pub(super) async fn rollback(&mut self, generation: u64) -> Result<()> {
        let mut rollback = RollbackRequest::default();
        rollback.generation = generation;
        let write = self.request(rollback);
        verdict(
            self.rpc.rollback_policy_spec(write).await?.into_inner(),
            false,
        )
    }
}

pub(in crate::cli) fn one_line(text: &str) -> String {
    let mut line = String::with_capacity(text.len());
    for ch in text.chars() {
        if ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') {
            line.extend(ch.escape_default());
        } else {
            line.push(ch);
        }
    }
    line
}

fn verdict(result: ApplyResult, dry_run: bool) -> Result<()> {
    let mut err = io::stderr().lock();
    for issue in result.issues {
        if !issue.plugin.is_empty() {
            write!(err, "plugin {}: ", one_line(&issue.plugin))?;
        }
        if !issue.field_path.is_empty()
            && !issue.message.contains(&format!("{}:", issue.field_path))
        {
            write!(err, "{}: ", one_line(&issue.field_path))?;
        }
        writeln!(err, "{}", one_line(&issue.message))?;
    }
    if result.read_only && !dry_run {
        bail!("controller is read-only, edit --spec-file or use a controller with --spec-store");
    }
    ensure!(result.accepted, "controller refused the spec");
    let label = if dry_run { "dry-run" } else { "current" };
    writeln!(
        err,
        "{label} generation={} digest={}",
        result.generation,
        one_line(&result.digest)
    )?;
    Ok(())
}
