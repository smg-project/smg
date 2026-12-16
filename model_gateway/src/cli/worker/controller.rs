//! Worker membership and snapshot RPCs on the Grand Central control listener.

use std::io::{self, Write};

use anyhow::{bail, Result};
use smg_grand_central::service::proto::{
    register_worker_request::Mode, snapshot_request::Slice, worker_event::Event,
    DeregisterWorkerRequest, HealthPolicy, PatchWorkerRequest, RegisterWorkerRequest, Role,
    Signals, SnapshotRequest, WireMode, WorkerEvent, WorkerRow, WorkerSpec, WorkerStatus,
};

use super::{Operation, RegisterArgs};
use crate::cli::spec::controller::{one_line, Client};

pub(super) async fn send(client: &mut Client, operation: Operation) -> Result<()> {
    match operation {
        Operation::Register(args) => {
            let call = client.request(register_request(args));
            write_event(&client.rpc.register_worker(call).await?.into_inner())
        }
        Operation::Patch {
            target,
            labels,
            remove_labels,
        } => {
            let mut request = PatchWorkerRequest::default();
            request.worker_id = target.id;
            request.revision = target.revision;
            request.labels = labels.into_iter().collect();
            request.remove_labels = remove_labels;
            let call = client.request(request);
            write_event(&client.rpc.patch_worker(call).await?.into_inner())
        }
        Operation::Deregister { target, drain } => {
            let mut request = DeregisterWorkerRequest::default();
            request.worker_id = target.id;
            request.revision = target.revision;
            request.drain = drain;
            let call = client.request(request);
            write_event(&client.rpc.deregister_worker(call).await?.into_inner())
        }
        Operation::List { models } => list(client, models).await,
    }
}

fn register_request(args: RegisterArgs) -> RegisterWorkerRequest {
    let mut spec = WorkerSpec::default();
    spec.url = args.url;
    if let Some(wire) = args.wire.as_deref() {
        spec.set_wire(if wire == "grpc" {
            WireMode::Grpc
        } else {
            WireMode::Http
        });
    }
    if let Some(role) = args.role.as_deref() {
        spec.set_role(match role {
            "single" => Role::Single,
            "prefill" => Role::Prefill,
            "decode" => Role::Decode,
            _ => Role::Encode,
        });
    }
    spec.models = args.models;
    spec.runtime = args.runtime.unwrap_or_default();
    spec.labels = args.labels.into_iter().collect();
    let probes_off = args.health_checks == "off";
    if probes_off {
        let mut policy = HealthPolicy::default();
        policy.disabled = true;
        spec.health_policy = Some(policy);
    }
    if let Some(events) = args.kv_events {
        let mut signals = Signals::default();
        signals.events = events == "on";
        spec.signals = Some(signals);
    }
    let mut request = RegisterWorkerRequest::default();
    request.spec = Some(spec);
    request.set_mode(match args.mode.as_str() {
        "replace" => Mode::Replace,
        "upsert" => Mode::Upsert,
        _ => Mode::Add,
    });
    // Controller accepts wait_ready only when probes are off, returning post-connect status.
    request.wait_ready = probes_off;
    request
}

async fn list(client: &mut Client, models: Vec<String>) -> Result<()> {
    let mut request = SnapshotRequest::default();
    // Ask only the worker slice so synced standbys and sourceless controllers serve it.
    request.slices = vec![Slice::Workers as i32];
    request.models = models;
    let call = client.request(request);
    let snapshot = client.rpc.get_snapshot(call).await?.into_inner();
    writeln!(
        io::stderr().lock(),
        "controller={} term={} generation={} workers={} truncated={}",
        one_line(&snapshot.controller_id),
        snapshot.term,
        snapshot.generation,
        snapshot.workers.len(),
        snapshot.truncated,
    )?;
    let mut out = io::stdout().lock();
    for row in &snapshot.workers {
        write_row(&mut out, row)?;
        out.write_all(b"\n")?;
    }
    out.flush()?;
    Ok(())
}

fn write_event(event: &WorkerEvent) -> Result<()> {
    let mut err = io::stderr().lock();
    let (seq, epoch, term) = (event.seq, event.membership_epoch, event.term);
    match event.event.as_ref() {
        Some(Event::Registered(row) | Event::Relabelled(row)) => {
            let label = if matches!(event.event, Some(Event::Registered(_))) {
                "registered"
            } else {
                "relabelled"
            };
            write!(err, "{label} ")?;
            write_row(&mut err, row)?;
            writeln!(err, " seq={seq} epoch={epoch} term={term}")?;
        }
        Some(Event::Replaced(replaced)) => {
            let old = replaced.old.as_ref().map_or(0, |row| row.id);
            let Some(new) = replaced.new.as_ref() else {
                bail!("controller returned a replacement without a new worker row");
            };
            write!(
                err,
                "replaced old={old:016x} state_carried={} ",
                replaced.state_carried
            )?;
            write_row(&mut err, new)?;
            writeln!(err, " seq={seq} epoch={epoch} term={term}")?;
        }
        Some(Event::Status(status)) => writeln!(
            err,
            "status id={:016x} old={} new={} seq={seq} epoch={epoch} term={term}",
            status.worker_id,
            status_name(status.old),
            status_name(status.new),
        )?,
        Some(Event::Removed(removed)) => writeln!(
            err,
            "removed id={:016x} revision={} draining={} url={} seq={seq} epoch={epoch} term={term}",
            removed.worker_id,
            removed.revision,
            removed.draining,
            one_line(&removed.registration_key),
        )?,
        _ => bail!("controller returned an unexpected worker event"),
    }
    Ok(())
}

fn write_row(out: &mut impl Write, row: &WorkerRow) -> io::Result<()> {
    let models = row
        .models
        .iter()
        .map(|model| one_line(model))
        .collect::<Vec<_>>()
        .join(",");
    write!(
        out,
        "id={:016x} revision={} status={} wire={} role={} runtime={} models={models} url={}",
        row.id,
        row.revision,
        status_name(row.status),
        wire_name(row.wire),
        role_name(row.role),
        one_line(&row.runtime),
        one_line(&row.url),
    )?;
    if row.signals.as_ref().is_some_and(|signals| signals.events) {
        out.write_all(b" kv_events=on")?;
    }
    if !row.labels.is_empty() {
        let mut labels: Vec<_> = row.labels.iter().collect();
        labels.sort_unstable();
        let formatted = labels
            .into_iter()
            .map(|(key, value)| format!("{}={}", one_line(key), one_line(value)))
            .collect::<Vec<_>>()
            .join(",");
        write!(out, " labels={formatted}")?;
    }
    Ok(())
}

fn status_name(raw: i32) -> &'static str {
    match WorkerStatus::try_from(raw) {
        Ok(WorkerStatus::Pending) => "pending",
        Ok(WorkerStatus::Ready) => "ready",
        Ok(WorkerStatus::NotReady) => "not_ready",
        Ok(WorkerStatus::Draining) => "draining",
        Ok(WorkerStatus::Failed) => "failed",
        _ => "unspecified",
    }
}

fn role_name(raw: i32) -> &'static str {
    match Role::try_from(raw) {
        Ok(Role::Single) => "single",
        Ok(Role::Prefill) => "prefill",
        Ok(Role::Decode) => "decode",
        Ok(Role::Encode) => "encode",
        _ => "unspecified",
    }
}

// WorkerRow.wire encodes WireMode values as a bitmask.
fn wire_name(bits: i32) -> String {
    let flags = [
        (WireMode::Http as i32, "http"),
        (WireMode::Grpc as i32, "grpc"),
        (WireMode::Zmq as i32, "zmq"),
    ];
    let known = flags.iter().fold(0, |mask, (flag, _)| mask | flag);
    if bits == 0 {
        return "unspecified".to_owned();
    }
    if bits & !known != 0 {
        return bits.to_string();
    }
    flags
        .iter()
        .filter(|(flag, _)| bits & flag != 0)
        .map(|(_, name)| *name)
        .collect::<Vec<_>>()
        .join("+")
}
