//! Standbys and gateway watchers share the decoding of worker snapshots, watch pages and
//! membership events. See `followed_row` for the gateway's extra runtime and transport number.
//! Refuse unrepresentable fields by path to avoid diverging from the leader. Reserved pairing
//! fields and unknown HTTP versions have separate rules in [`told_row`].
//! Tests live with the writer in `service::controller::workers::worker_wire`.

use std::time::{Duration, Instant};

use crate::{
    engine::{
        view::{Role, WireModes, WorkerId},
        DemandFacts,
    },
    service::proto::{self, worker_event::Event},
    store::{
        EncodeHandoff, EncodeOffer, GatewayId, HealthPolicy, HttpVersion, MembershipChange,
        Overload, ProviderKeyError, Reachability, Registrant, Signals, WorkerFacts, WorkerRow,
        WorkerStatus,
    },
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Refused {
    pub(crate) path: &'static str,
    pub(crate) why: &'static str,
}

pub(crate) const fn refused(path: &'static str, why: &'static str) -> Refused {
    Refused { path, why }
}

/// Registrations and told rows must both fit `decoding` into one byte.
pub(crate) fn demand_facts(
    block: &proto::DemandFacts,
    path: &'static str,
) -> Result<DemandFacts<()>, Refused> {
    // Keep this and the offer exhaustive so new fields break the build.
    let proto::DemandFacts {
        runtime,
        references,
        host_pipeline,
        window,
        decoding,
    } = block;
    let decoding = u8::try_from(*decoding)
        .map_err(|_| refused(path, "a way to decide a constraint is at most 255"))?;
    Ok(DemandFacts {
        runtime: *runtime,
        references: *references,
        host_pipeline: *host_pipeline,
        window: *window,
        decoding,
        // The worker's labels supply the other facts.
        ..DemandFacts::default()
    })
}

/// Registrations and told rows reject unknown forms at `handoff`. Treat connector and
/// contract as opaque text bounded only by the row. Compare each whole and take empty
/// as absent so the standby accepts the same text as the leader.
pub(crate) fn offer(
    block: &proto::EncodeOffer,
    handoff: &'static str,
) -> Result<EncodeOffer, Refused> {
    let proto::EncodeOffer {
        handoff: form,
        producer,
        consumer,
        connector: name,
        references,
        contract,
    } = block;
    let form = match proto::EncodeHandoff::try_from(*form) {
        Ok(proto::EncodeHandoff::Unspecified) => EncodeHandoff::None,
        Ok(proto::EncodeHandoff::Push) => EncodeHandoff::Push,
        Ok(proto::EncodeHandoff::Rendezvous) => EncodeHandoff::Rendezvous,
        Ok(proto::EncodeHandoff::PreparedInput) => EncodeHandoff::PreparedInput,
        Err(_) => {
            return Err(refused(
                handoff,
                "an encode handoff this build does not know",
            ))
        }
    };
    Ok(EncodeOffer {
        handoff: form,
        producer: *producer,
        consumer: *consumer,
        connector: (!name.is_empty()).then(|| name.clone()),
        references: *references,
        contract: (!contract.is_empty()).then(|| contract.clone()),
    })
}

const fn unknown(path: &'static str) -> Refused {
    refused(path, "a value this build does not know")
}

pub(crate) fn narrow(value: u32, path: &'static str) -> Result<u16, Refused> {
    u16::try_from(value).map_err(|_| refused(path, "past the store's width"))
}

fn told_status(status: i32) -> Option<WorkerStatus> {
    Some(match proto::WorkerStatus::try_from(status).ok()? {
        proto::WorkerStatus::Pending => WorkerStatus::Pending,
        proto::WorkerStatus::Ready => WorkerStatus::Ready,
        proto::WorkerStatus::NotReady => WorkerStatus::NotReady,
        proto::WorkerStatus::Failed => WorkerStatus::Failed,
        proto::WorkerStatus::Draining => WorkerStatus::Draining,
        proto::WorkerStatus::Unspecified => return None,
    })
}

fn overloaded(health: u32) -> bool {
    health & proto::HealthFlag::Overloaded as u32 != 0
}

/// Subtract the admission age in milliseconds from `now`, falling back to `now` on underflow.
/// Accept the leader's URL, model, zone and label text without a second validation.
/// The wire's `PairingDescriptor` carries only the bootstrap port. No controller call
/// supplies the store's typed descriptor, so leave it at its default.
pub(crate) fn told_row(told: &proto::WorkerRow, now: Instant) -> Result<WorkerRow, Refused> {
    use proto::reachability::Scope;
    let status = told_status(told.status).ok_or_else(|| unknown("row.status"))?;
    let role = match proto::Role::try_from(told.role) {
        Ok(proto::Role::Single) => Role::Single,
        Ok(proto::Role::Prefill) => Role::Prefill,
        Ok(proto::Role::Decode) => Role::Decode,
        Ok(proto::Role::Encode) => Role::Encode,
        Ok(proto::Role::Unspecified) | Err(_) => return Err(unknown("row.role")),
    };
    // A wire this build does not know is a bit `from_bits` drops.
    let wire_modes = u8::try_from(told.wire)
        .map(WireModes::from_bits)
        .ok()
        .filter(|modes| i32::from(modes.bits()) == told.wire)
        .ok_or_else(|| unknown("row.wire"))?;
    let reachable_from = match told.reachable.as_ref().and_then(|from| from.scope.as_ref()) {
        Some(Scope::Any(true)) => Reachability::Any,
        Some(Scope::GatewayId(gateway)) => u64::from_str_radix(gateway, 16)
            .map(|gateway| Reachability::Gateway(GatewayId(gateway)))
            .map_err(|_| unknown("row.reachable"))?,
        Some(Scope::Any(false)) | None => return Err(unknown("row.reachable")),
    };
    let overload = told
        .overload
        .as_ref()
        .ok_or_else(|| unknown("row.overload"))?;
    let signals = told
        .signals
        .as_ref()
        .ok_or_else(|| unknown("row.signals"))?;
    let policy = told
        .health_policy
        .as_ref()
        .ok_or_else(|| unknown("row.health_policy"))?;
    // Reject extra decoded pairing data. The generated reader skips reserved field
    // numbers, so those leave only the port to check.
    let port = told
        .pairing
        .as_ref()
        .map_or(0, |pairing| pairing.bootstrap_port);
    let port_alone = proto::PairingDescriptor {
        bootstrap_port: port,
        ..Default::default()
    };
    if told
        .pairing
        .as_ref()
        .is_some_and(|told| *told != port_alone)
    {
        return Err(unknown("row.pairing"));
    }
    let bootstrap_port = narrow(port, "row.pairing.bootstrap_port")?;
    let facts = WorkerFacts {
        key: told.registration_key.clone(),
        engine: told.engine.clone(),
        incarnation: told.incarnation,
        role,
        wire_modes,
        engine_kind: told.runtime.clone(),
        models: told.models.clone(),
        dp_rank: narrow(told.dp_rank, "row.dp_rank")?,
        dp_size: narrow(told.dp_size, "row.dp_size")?,
        labels: told
            .labels
            .iter()
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect(),
        zone: (!told.zone.is_empty()).then(|| told.zone.clone()),
        max_running: (told.max_running != 0).then_some(told.max_running),
        kv_block_size: (told.kv_block_size != 0).then_some(told.kv_block_size),
        bootstrap_port: (bootstrap_port != 0).then_some(bootstrap_port),
        reachable_from,
        signals: Signals {
            events: signals.events,
            loads: signals.loads,
            scrape_interval_ms: signals.scrape_interval_ms,
        },
        health: HealthPolicy {
            failure_threshold: policy.failure_threshold,
            success_threshold: policy.success_threshold,
            check_interval_ms: policy.check_interval_ms,
            timeout_ms: policy.timeout_ms,
            probes: !policy.disabled,
        },
        overload: Overload {
            kv_usage_permille: overload
                .kv_usage_permille
                .map(|permille| narrow(permille, "row.overload.kv_usage_permille"))
                .transpose()?,
            waiting_requests: overload.queue_limit,
        },
        demand_facts: told
            .demand_facts
            .as_ref()
            .map(|block| demand_facts(block, "row.demand_facts.decoding"))
            .transpose()?
            .unwrap_or_default(),
        vision: told.vision,
        encode: told
            .encode
            .as_ref()
            .map(|block| offer(block, "row.encode.handoff"))
            .transpose()?
            .unwrap_or_default(),
        priority: told.priority,
        drain_settle_secs: told.drain_settle_secs,
        // Unknown versions default to HTTP/1.1 on cleartext HTTP. HTTPS negotiates.
        http_version: match told.http_version() {
            proto::HttpVersion::Unspecified => HttpVersion::Unknown,
            proto::HttpVersion::Http11 => HttpVersion::Http11,
            proto::HttpVersion::Http2 => HttpVersion::Http2,
        },
        ..WorkerFacts::default()
    };
    let maker = match &told.maker {
        None => Registrant::Control,
        Some(by) => match Registrant::provider(by.provider.clone(), by.key.clone()) {
            Ok(maker) => maker,
            Err(ProviderKeyError::Provider(why)) => return Err(refused("row.maker.provider", why)),
            Err(ProviderKeyError::Key(why)) => return Err(refused("row.maker.key", why)),
        },
    };
    let age = Duration::from_millis(told.admitted_age_ms);
    Ok(WorkerRow {
        id: WorkerId(told.id),
        facts,
        status,
        overloaded: overloaded(told.health),
        revision: told.revision,
        admitted_at: now.checked_sub(age).unwrap_or(now),
        maker,
    })
}

/// Unlike a standby, the watcher keeps the controller's [`WorkerFacts::wire_number`]
/// (zero if absent) for requests restricted to a runtime and transport. The controller
/// derives it when sending a row or deciding.
#[cfg(feature = "follower")]
pub(crate) fn followed_row(told: &proto::WorkerRow, now: Instant) -> Result<WorkerRow, Refused> {
    let mut row = told_row(told, now)?;
    row.facts.wire_number = told.wire_number;
    Ok(row)
}

/// Apply the [`followed_row`] rule to any row returned by [`told_change`].
#[cfg(feature = "follower")]
pub(crate) fn followed_change(
    told: &proto::WorkerEvent,
    now: Instant,
) -> Result<(u64, MembershipChange, Option<WorkerRow>), Refused> {
    let (epoch, change, mut row) = told_change(told, now)?;
    let told = match told.event.as_ref() {
        Some(Event::Registered(told) | Event::Relabelled(told)) => Some(told),
        Some(Event::Replaced(replaced)) => replaced.new.as_ref(),
        _ => None,
    };
    if let (Some(row), Some(told)) = (row.as_mut(), told) {
        row.facts.wire_number = told.wire_number;
    }
    Ok((epoch, change, row))
}

/// Return the epoch, change and any resulting row for [`crate::store::MemoryStore::follow`].
/// A resize travels as a relabel. The store distinguishes them by their widths.
pub(crate) fn told_change(
    told: &proto::WorkerEvent,
    now: Instant,
) -> Result<(u64, MembershipChange, Option<WorkerRow>), Refused> {
    let (change, row) = match told.event.as_ref() {
        Some(Event::Registered(row)) => {
            let row = told_row(row, now)?;
            (MembershipChange::Registered { id: row.id }, Some(row))
        }
        Some(Event::Relabelled(row)) => {
            let row = told_row(row, now)?;
            (MembershipChange::Relabelled { id: row.id }, Some(row))
        }
        Some(Event::Replaced(replaced)) => {
            let (Some(old), Some(new)) = (&replaced.old, &replaced.new) else {
                return Err(unknown("membership.replaced"));
            };
            let row = told_row(new, now)?;
            let change = MembershipChange::Replaced {
                old: WorkerId(old.id),
                new: row.id,
            };
            (change, Some(row))
        }
        Some(Event::Removed(removed)) => {
            let id = WorkerId(removed.worker_id);
            (MembershipChange::Removed { id }, None)
        }
        Some(Event::Status(status)) => {
            let id = WorkerId(status.worker_id);
            let from = told_status(status.old).ok_or_else(|| unknown("membership.status.old"))?;
            let to = told_status(status.new).ok_or_else(|| unknown("membership.status.new"))?;
            let overloaded = overloaded(status.health);
            (
                MembershipChange::StatusChanged {
                    id,
                    from,
                    to,
                    overloaded,
                },
                None,
            )
        }
        // A multi-rank registration reply has no place on a watch. Abandon that stream.
        Some(Event::Ranks(_)) => {
            return Err(refused(
                "membership.ranks",
                "a registration's answer rides no watch",
            ));
        }
        Some(Event::Snapshot(_) | Event::Needs(_) | Event::SnapshotRequired(_)) | None => {
            return Err(unknown("membership.event"));
        }
    };
    Ok((told.membership_epoch, change, row))
}
