//! A worker's row as the log tells it, read back into the store's words: a
//! row of a watch's page or of a snapshot, and a membership event whole. A
//! standby reads its leader's rows here and a gateway's watcher reads its
//! controller's. Both read one rule, so the two hold the same row, but
//! for one fact: a gateway's watcher keeps the number its controller told
//! of the row's runtime over its transport ([`followed_row`]), and a
//! standby holds none, as its leader's own row does.
//!
//! A value this build cannot hold is refused by its path ([`Refused`]),
//! never guessed.
//!
//! The cases of these items are a controller build's: they stand with the
//! cases of `service::controller::workers::worker_wire`, the file that writes the
//! rows read here.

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

/// A request field the door refuses: its path in the request, and why.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Refused {
    pub(crate) path: &'static str,
    pub(crate) why: &'static str,
}

pub(crate) const fn refused(path: &'static str, why: &'static str) -> Refused {
    Refused { path, why }
}

/// The store's facts of the contract's block. The way to decide a
/// constraint is a byte in the store: a wider number is refused by `path`,
/// in a registration and in a told row alike.
pub(crate) fn demand_facts(
    block: &proto::DemandFacts,
    path: &'static str,
) -> Result<DemandFacts, Refused> {
    // Every field by its name: one the contract gains stops the build here,
    // so none passes unread.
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
        // No field of the block states it: a row's labels do, and its
        // worker's object answers for them where a host states its rows'
        // fixed facts.
        realtime: false,
    })
}

/// The store's offer of the contract's block, in a registration and in a
/// told row alike. A form this build does not know is refused by the path
/// `handoff`: no reader can hold it. The connector and the contract are
/// read as told, with no rule of their words: each is the store's text,
/// compared whole and never parsed, and its one bound is the row's. So a
/// row a leader's store took is a row its standby reads. An empty one
/// states none.
pub(crate) fn offer(
    block: &proto::EncodeOffer,
    handoff: &'static str,
) -> Result<EncodeOffer, Refused> {
    // Every field by its name: one the contract gains stops the build here,
    // so none passes unread.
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

/// A count the wire carries wide and the store holds narrow.
pub(crate) fn narrow(value: u32, path: &'static str) -> Result<u16, Refused> {
    u16::try_from(value).map_err(|_| refused(path, "past the store's width"))
}

/// The store's status of the wire's; `None` for a word this build does not
/// know.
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

/// The store's row of the wire's, the standby's half of `row`: every fact
/// the wire's row tells, as told, the admission instant `now` less the age
/// the row crossed with. Of a pairing descriptor the wire's row tells the
/// bootstrap port alone. The one fact it does not tell, the store's typed
/// descriptor, stands at the store's default: no call states it in this
/// build.
///
/// A value this build cannot hold (a status, a role, a scope or an encode
/// handoff it does not know, a count past the store's width) is refused by
/// its path: a standby that guessed would hold another row than its
/// leader's. A fact's text is read as told, an encode offer's connector as
/// a URL, a model id, a zone and a label are: the leader's store took it,
/// and the reader asks no second rule of it.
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
    // Of a descriptor the leader tells the bootstrap port alone ([`row`]):
    // one that tells more is of a build this one does not follow. A number
    // the contract reserves is no field: the generated reader passes over
    // it, so a row that states one reads as the row of its port alone.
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
        // A number this build does not know reads as none found: the
        // row's worker is dialed over HTTP/1.1.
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

/// [`told_row`] as a gateway's watcher takes a row of its controller's:
/// the row keeps the number the controller told of its runtime over its
/// transport ([`WorkerFacts::wire_number`]), and zero where it told none.
/// A request held to one runtime and transport is asked by that number.
/// A standby reads no such number into its row: a controller derives it
/// where it tells a row and where it decides.
#[cfg(feature = "follower")]
pub(crate) fn followed_row(told: &proto::WorkerRow, now: Instant) -> Result<WorkerRow, Refused> {
    let mut row = told_row(told, now)?;
    row.facts.wire_number = told.wire_number;
    Ok(row)
}

/// [`told_change`] as a gateway's watcher takes an event of its
/// controller's: the row the event tells keeps the number the controller
/// told with it ([`followed_row`]).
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

/// A membership event of the leader's stream as a standby's store takes it
/// ([`crate::store::MemoryStore::follow`]): the epoch, the change, and the
/// row the write left where the event tells one. A resize crosses as a
/// relabel; the store reads which it was from the widths.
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
        // The answer of a registration that states several ranks: no watch
        // tells it, and a reader lets the stream go by its name.
        Some(Event::Ranks(_)) => {
            return Err(refused(
                "membership.ranks",
                "a registration's answer rides no watch",
            ));
        }
        // A watch's own cases, and one this build does not know.
        Some(Event::Snapshot(_) | Event::Needs(_) | Event::SnapshotRequired(_)) | None => {
            return Err(unknown("membership.event"));
        }
    };
    Ok((told.membership_epoch, change, row))
}
