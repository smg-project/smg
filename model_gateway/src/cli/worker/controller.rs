//! Worker membership and snapshot RPCs on the Grand Central control listener.

use std::{
    borrow::Cow,
    io::{self, Write},
};

use anyhow::{bail, Result};
use smg_grand_central::service::proto::{
    register_worker_request::Mode, snapshot_request::Slice, worker_event::Event,
    DeregisterWorkerRequest, HealthPolicy, PatchWorkerRequest, RegisterWorkerRequest, Role,
    Signals, Snapshot, SnapshotRequest, WireMode, WorkerEvent, WorkerRow, WorkerSpec, WorkerStatus,
};
use smg_worker::identity::endpoint::Endpoint;

use super::{Operation, RegisterArgs, RegisterMode, Toggle, Wire, WorkerRole};
use crate::cli::spec::controller::{one_line, Client};

pub(super) async fn send(client: &mut Client, operation: Operation) -> Result<()> {
    match operation {
        Operation::Register(args) => {
            let request = register_request(args);
            let wait_ready = request.wait_ready;
            let event = client.register_worker(request).await?;
            report_register(&mut io::stderr().lock(), &event, wait_ready)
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
            let event = client.patch_worker(request).await?;
            write_event(&mut io::stderr().lock(), &event)?;
            Ok(())
        }
        Operation::Deregister { target, drain } => {
            let mut request = DeregisterWorkerRequest::default();
            request.worker_id = target.id;
            request.revision = target.revision;
            request.drain = drain;
            let event = client.deregister_worker(request).await?;
            write_event(&mut io::stderr().lock(), &event)?;
            Ok(())
        }
        Operation::List { models } => {
            let mut request = SnapshotRequest::default();
            // Ask only the worker slice so synced standbys and sourceless controllers serve it.
            request.slices = vec![Slice::Workers as i32];
            request.models = models;
            let snapshot = client.get_snapshot(request).await?;
            write_snapshot(
                &mut io::stdout().lock(),
                &mut io::stderr().lock(),
                &snapshot,
            )
        }
    }
}

fn register_request(args: RegisterArgs) -> RegisterWorkerRequest {
    let mut spec = WorkerSpec::default();
    spec.url = args.url;
    if let Some(wire) = args.wire {
        spec.set_wire(match wire {
            Wire::Grpc => WireMode::Grpc,
            Wire::Http => WireMode::Http,
        });
    }
    if let Some(role) = args.role {
        spec.set_role(match role {
            WorkerRole::Single => Role::Single,
            WorkerRole::Prefill => Role::Prefill,
            WorkerRole::Decode => Role::Decode,
            WorkerRole::Encode => Role::Encode,
        });
    }
    spec.models = args.models;
    spec.runtime = args.runtime.unwrap_or_default();
    spec.labels = args.labels.into_iter().collect();
    let probes_off = args.health_checks == Toggle::Off;
    if probes_off {
        let mut policy = HealthPolicy::default();
        policy.disabled = true;
        spec.health_policy = Some(policy);
    }
    if let Some(events) = args.kv_events {
        let mut signals = Signals::default();
        signals.events = events == Toggle::On;
        spec.signals = Some(signals);
    } else if args.wire == Some(Wire::Http) {
        // Explicit --wire http clears any inherited gRPC kv_events bit on upsert/replace.
        spec.signals = Some(Signals::default());
    }
    let mut request = RegisterWorkerRequest::default();
    request.spec = Some(spec);
    request.set_mode(match args.mode {
        RegisterMode::Add => Mode::Add,
        RegisterMode::Replace => Mode::Replace,
        RegisterMode::Upsert => Mode::Upsert,
    });
    // Controller accepts wait_ready only when probes are off, returning post-connect status.
    request.wait_ready = probes_off;
    request
}

fn write_snapshot(out: &mut impl Write, err: &mut impl Write, snapshot: &Snapshot) -> Result<()> {
    writeln!(
        err,
        "controller={} term={} generation={} workers={} truncated={}",
        one_line(&snapshot.controller_id),
        snapshot.term,
        snapshot.generation,
        snapshot.workers.len(),
        snapshot.truncated,
    )?;
    if snapshot.truncated {
        bail!(
            "worker list was truncated at {} rows; narrow the query with --model",
            snapshot.workers.len(),
        );
    }
    for row in &snapshot.workers {
        write_row(out, row)?;
        out.write_all(b"\n")?;
    }
    out.flush()?;
    Ok(())
}

fn report_register(err: &mut impl Write, event: &WorkerEvent, wait_ready: bool) -> Result<()> {
    let row = write_event(err, event)?;
    if wait_ready {
        let Some(row) = row else {
            bail!("controller returned a registration event without a worker row");
        };
        if WorkerStatus::try_from(row.status) != Ok(WorkerStatus::Ready) {
            bail!(
                "worker {:016x} registered without readiness (status={}); retry the same command with --mode upsert",
                row.id,
                status_name(row.status),
            );
        }
    }
    Ok(())
}

pub(in crate::cli) fn write_event<'a>(
    err: &mut impl Write,
    event: &'a WorkerEvent,
) -> Result<Option<&'a WorkerRow>> {
    let (seq, epoch, term) = (event.seq, event.membership_epoch, event.term);
    match event.event.as_ref() {
        Some(Event::Registered(row) | Event::Relabelled(row)) => {
            let label = if matches!(event.event, Some(Event::Registered(_))) {
                "registered"
            } else {
                "relabelled"
            };
            write!(err, "{label} ")?;
            write_row(err, row)?;
            writeln!(err, " seq={seq} epoch={epoch} term={term}")?;
            Ok(Some(row))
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
            write_row(err, new)?;
            writeln!(err, " seq={seq} epoch={epoch} term={term}")?;
            Ok(Some(new))
        }
        Some(Event::Status(status)) => {
            writeln!(
                err,
                "status id={:016x} old={} new={} seq={seq} epoch={epoch} term={term}",
                status.worker_id,
                status_name(status.old),
                status_name(status.new),
            )?;
            Ok(None)
        }
        Some(Event::Removed(removed)) => {
            writeln!(
                err,
                "removed id={:016x} revision={} draining={} url={} seq={seq} epoch={epoch} term={term}",
                removed.worker_id,
                removed.revision,
                removed.draining,
                redacted_url(&removed.registration_key),
            )?;
            Ok(None)
        }
        _ => bail!("controller returned an unexpected worker event"),
    }
}

fn redacted_url(url: &str) -> String {
    one_line(&Endpoint::redacted_url(url))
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
        redacted_url(&row.url),
    )?;
    if row
        .health_policy
        .as_ref()
        .is_some_and(|policy| policy.disabled)
    {
        out.write_all(b" health_checks=off")?;
    }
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

fn status_name(raw: i32) -> Cow<'static, str> {
    match WorkerStatus::try_from(raw) {
        Ok(WorkerStatus::Unspecified) => Cow::Borrowed("unspecified"),
        Ok(WorkerStatus::Pending) => Cow::Borrowed("pending"),
        Ok(WorkerStatus::Ready) => Cow::Borrowed("ready"),
        Ok(WorkerStatus::NotReady) => Cow::Borrowed("not_ready"),
        Ok(WorkerStatus::Draining) => Cow::Borrowed("draining"),
        Ok(WorkerStatus::Failed) => Cow::Borrowed("failed"),
        Ok(_) | Err(_) => Cow::Owned(raw.to_string()),
    }
}

fn role_name(raw: i32) -> Cow<'static, str> {
    match Role::try_from(raw) {
        Ok(Role::Unspecified) => Cow::Borrowed("unspecified"),
        Ok(Role::Single) => Cow::Borrowed("single"),
        Ok(Role::Prefill) => Cow::Borrowed("prefill"),
        Ok(Role::Decode) => Cow::Borrowed("decode"),
        Ok(Role::Encode) => Cow::Borrowed("encode"),
        Ok(_) | Err(_) => Cow::Owned(raw.to_string()),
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

#[cfg(test)]
#[path = "../../../tests/unit/cli/worker/controller/tests.rs"]
mod tests;
