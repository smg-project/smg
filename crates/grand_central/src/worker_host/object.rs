//! The worker object a row makes: the module's one table, as code.

use std::{borrow::Cow, collections::HashMap, sync::Arc};

use smg_worker::{
    health::overload::OverloadThresholds,
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    worker::{
        ConnectionMode, HealthCheckConfig, OverloadUpdate, WorkerSpec,
        WorkerStatus as ObjectStatus, WorkerType,
    },
    workflow::build_model_card,
};

use crate::{
    engine::view::{Role, WireModes},
    store::{HealthPolicy, HttpVersion, Overload, WorkerFacts, WorkerRow, WorkerStatus},
};

/// The label a worker's KV connector is read from where its spec names
/// none. A row holds its worker's connector under it
/// ([`facts`](super::facts)), and a row's object takes it back into its own
/// field ([`builder`]).
pub(super) const KV_CONNECTOR_LABEL: &str = "kv_connector";

/// The label a row holds its worker's KV transfer engine id under: the id
/// a handoff to the worker is minted for. A row's object takes it back into
/// its own field, as it takes the connector.
pub(super) const KV_ENGINE_ID_LABEL: &str = "kv_engine_id";

/// The worker object of `row`: every fact of the row a collector or the
/// connector reads, each in the field the module's table names, and the
/// row's status as the object's first. It is built with no connector, no
/// credential and no alias of a host's: none is a row's fact.
///
/// The facts are taken apart with no rest pattern, so a fact added to the
/// row does not build until this function and the table name it.
pub fn object(row: &WorkerRow) -> Arc<dyn Worker> {
    Arc::new(builder(row, &HashMap::new()).build())
}

/// [`object`] before its build, each card with the aliases of `aliases` that
/// name its model: an alias to its model, the host's own. The holder can
/// give it the host's connector, its credential and its HTTP client.
pub(super) fn builder(row: &WorkerRow, aliases: &HashMap<String, String>) -> BasicWorkerBuilder {
    let WorkerFacts {
        key,
        engine: _,
        incarnation: _,
        role,
        wire_modes,
        engine_kind,
        models,
        dp_rank,
        dp_size,
        labels,
        zone: _,
        pairing: _,
        encode: _,
        vision: _,
        max_running: _,
        kv_block_size,
        bootstrap_port,
        priority: _,
        reachable_from: _,
        signals: _,
        health,
        overload: _,
        drain_settle_secs,
        demand_facts: _,
        // The holder hands the object its HTTP client by it.
        http_version: _,
        wire_number: _,
    } = &row.facts;
    let mut spec = WorkerSpec::new(key.clone());
    spec.labels = labels
        .iter()
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    // A row holds its worker's KV connector and its KV transfer engine id
    // as labels, where the reading of a worker wrote them. One that names
    // something leaves the labels for the object's own field, as a
    // registration takes it: a host's dispatch reads the fields. An empty
    // one names nothing. A registration drops it. Here it stays a label,
    // so the reading of the object states every label of the row again.
    for (label, field) in [
        (KV_CONNECTOR_LABEL, &mut spec.kv_connector),
        (KV_ENGINE_ID_LABEL, &mut spec.kv_engine_id),
    ] {
        if spec
            .labels
            .get(label)
            .is_some_and(|named| !named.is_empty())
        {
            *field = spec.labels.remove(label);
        }
    }
    // Each card as a registration builds one, by the worker crate's own
    // conversion: from the row's labels, with the host's aliases for its
    // model. A row holds no card of an operator's and no alias.
    let cards = {
        let labels = card_labels(&spec.labels, models.len());
        models
            .iter()
            .map(|model| build_model_card(model, &spec, &labels, aliases))
            .collect::<Vec<_>>()
    };
    spec.models = cards.into();
    spec.worker_type = match role {
        Role::Single => WorkerType::Regular,
        Role::Prefill => WorkerType::Prefill,
        Role::Decode => WorkerType::Decode,
        Role::Encode => WorkerType::Encode,
    };
    spec.connection_mode = wire(*wire_modes);
    spec.runtime_type = engine_kind.parse().unwrap_or_default();
    spec.kv_block_size = kv_block_size.and_then(|size| usize::try_from(size).ok());
    spec.bootstrap_port = *bootstrap_port;
    let address = dial_address(&row.facts);
    let ranked = address != key;
    if ranked {
        spec.dp_base_url = Some(address.to_owned());
    }
    if *dp_size > 1 {
        // A row under its engine's own address that states no rank is the
        // engine whole: the width it states is no rank's.
        let whole = !ranked && *dp_rank == 0;
        spec.dp_rank = (!whole).then(|| usize::from(*dp_rank));
        spec.dp_size = Some(usize::from(*dp_size));
    }
    <BasicWorkerBuilder>::from_spec(spec)
        .health_config(checks(health, *drain_settle_secs))
        .status(status(row.status))
}

/// The most class labels the cards of one row hold together: the bytes a
/// row's bound gives one label's value, so no label map a row states
/// outright can pass it.
const CLASS_LABELS_A_ROW: u64 = 4_096;

/// The labels a row's cards are built from: the row's own, with
/// `num_labels` only where it reads as the worker crate's conversion reads
/// it and asks for at most [`CLASS_LABELS_A_ROW`] class labels over the
/// row's `cards` cards together. That conversion writes a label map of
/// that many entries on each card and holds the count to no bound, and a
/// row's bound holds a value's bytes, not what the value counts. A row
/// past the bound gets cards with no label map; the object's own labels
/// stay the row's. The guard goes when that conversion bounds the count
/// itself.
fn card_labels(labels: &HashMap<String, String>, cards: usize) -> Cow<'_, HashMap<String, String>> {
    let Some(count) = labels.get("num_labels") else {
        return Cow::Borrowed(labels);
    };
    let cards = u64::try_from(cards).unwrap_or(u64::MAX);
    let within = count
        .parse::<u32>()
        .is_ok_and(|asked| u64::from(asked).saturating_mul(cards) <= CLASS_LABELS_A_ROW);
    if within {
        return Cow::Borrowed(labels);
    }
    let mut held = labels.clone();
    held.remove("num_labels");
    Cow::Owned(held)
}

/// [`builder`] with the checks off, whatever the row's policy says: what
/// the holder builds from for a row its host cannot dial.
pub(super) fn unchecked(row: &WorkerRow, aliases: &HashMap<String, String>) -> BasicWorkerBuilder {
    let facts = &row.facts;
    builder(row, aliases).health_config(HealthCheckConfig {
        disable_health_check: true,
        ..checks(&facts.health, facts.drain_settle_secs)
    })
}

/// The row's own overload thresholds in the worker crate's form: what an
/// object states where its host's load monitor judges overload by it
/// ([`Objects::with_overload_thresholds`](super::Objects::with_overload_thresholds)).
/// The usage goes back from permille to the ratio an engine reports: the
/// object's own registration reads it back as the same permille
/// ([`facts`](super::facts)).
pub(super) fn thresholds(overload: &Overload) -> OverloadUpdate {
    OverloadUpdate {
        waiting_requests: overload
            .waiting_requests
            .map(|waiting| usize::try_from(waiting).unwrap_or(usize::MAX)),
        token_usage: overload
            .kv_usage_permille
            .map(|permille| f64::from(permille) / 1_000.0),
    }
}

/// Whether `engine_kind` names the external runtime: an endpoint of another
/// party's API. A host's default thresholds are no such row's
/// ([`Objects::with_overload_thresholds`](super::Objects::with_overload_thresholds)).
pub(super) fn external(engine_kind: &str) -> bool {
    engine_kind.parse() == Ok(smg_worker::worker::RuntimeType::External)
}

/// The runtime a row that names `engine_kind` is read as, by the worker
/// crate's own reader of a name. Four readers take it. The pair rule and
/// the encode rule take it from the host's two derivations. A controller's
/// store takes it for its count of the members outside a generation's list
/// of engine families, and a controller's registration takes it to hold a
/// scrape's family to the row's runtime.
///
/// A kind that reader takes for a runtime is the worker crate's one name
/// of it, so every spelling the reader knows of a runtime is one name. A
/// kind it takes for no runtime is no name: the empty string. A kind it
/// does not know stays as the row states it, and an empty one is no name
/// either. One thing stays apart there: the four hold such a kind, unless
/// it is empty, for a runtime, and two spellings of it for two, where the
/// row's object holds no runtime ([`builder`]).
#[cfg(feature = "in-process")]
pub(crate) fn runtime(engine_kind: &str) -> &str {
    match engine_kind.parse::<smg_worker::worker::RuntimeType>() {
        Ok(read) if read.is_specified() => read.as_str(),
        Ok(_) => "",
        Err(_) => engine_kind,
    }
}

/// Whether an object built from a row that states `overload` and
/// `engine_kind` states a threshold of `defaults`:
/// an engine's row that names none for a signal `defaults` state. The rows
/// a host's overload switch changes
/// ([`Objects::state_overload_switch`](super::Objects::state_overload_switch)).
pub(super) fn takes_default(
    overload: Overload,
    engine_kind: &str,
    defaults: OverloadThresholds,
) -> bool {
    let Overload {
        kv_usage_permille,
        waiting_requests,
    } = overload;
    let waiting = waiting_requests.is_none() && defaults.waiting_requests.is_some();
    let usage = kv_usage_permille.is_none() && defaults.token_usage.is_some();
    !external(engine_kind) && (waiting || usage)
}

/// The store's role for a worker object.
pub(super) fn role(worker_type: WorkerType) -> Role {
    Role::from(worker_type)
}

/// The address the row's object dials, as written. A row that names no
/// engine dials its key.
pub(crate) fn dial_address(facts: &WorkerFacts) -> &str {
    if facts.engine.is_empty() {
        &facts.key
    } else {
        &facts.engine
    }
}

/// The one wire an object speaks, of the set its row holds: gRPC first, then
/// HTTP, then the host-local wire. A row that names none is dialed over
/// HTTP, the object's own default.
fn wire(modes: WireModes) -> ConnectionMode {
    if modes.contains(WireModes::GRPC) {
        ConnectionMode::Grpc
    } else if modes.contains(WireModes::ZMQ) && !modes.contains(WireModes::HTTP) {
        ConnectionMode::Zmq
    } else {
        ConnectionMode::Http
    }
}

/// The least number a controller gives a row's runtime over its transport
/// ([`wire_number`]). A registering party numbers its runtimes below it
/// ([`DemandFacts::runtime`](crate::engine::DemandFacts::runtime)), so no
/// number of a party's own is ever a controller's.
#[cfg(feature = "in-process")]
pub(crate) const WIRE_NUMBERS_FROM: u32 = 1 << 24;

/// The number a controller gives the runtime and transport of a row that
/// names `engine_kind` and holds the wires `modes`: the runtime as the
/// row's object states it ([`builder`]), over the one wire that object
/// speaks ([`wire`]). Two rows have one number exactly where their objects
/// are one runtime over one transport, so a request held to a runtime and
/// transport is held to the rows of one number. Nothing reads more of the
/// number than whether two are equal. It is never under
/// [`WIRE_NUMBERS_FROM`], and so never zero, which states none.
///
/// A controller tells the number with each row, and takes it for the
/// runtime of a row whose registration stated none
/// ([`Objects::numbering_wires`](super::Objects::numbering_wires)).
#[cfg(feature = "in-process")]
pub(crate) fn wire_number(engine_kind: &str, modes: WireModes) -> u32 {
    use smg_worker::worker::RuntimeType;

    // The runtime as the row's object reads the name, and a name the
    // worker crate does not read as none of them. Every runtime by its
    // name and no rest: one added later does not build until it has a
    // number of its own, and no number a controller told moves with the
    // order of that crate's list.
    let runtime = match engine_kind.parse::<RuntimeType>().unwrap_or_default() {
        RuntimeType::Unspecified => 0,
        RuntimeType::Sglang => 1,
        RuntimeType::Vllm => 2,
        RuntimeType::Trtllm => 3,
        RuntimeType::Mlx => 4,
        RuntimeType::TokenSpeed => 5,
        RuntimeType::Generic => 6,
        RuntimeType::External => 7,
    };
    // Every transport by its name and no rest: one added later does not
    // build until it has a number of its own.
    let transport = match wire(modes) {
        ConnectionMode::Http => 1,
        ConnectionMode::Grpc => 2,
        ConnectionMode::Zmq => 3,
    };
    // The transport stands in the low byte: no two pairs share a number.
    WIRE_NUMBERS_FROM | (runtime << 8) | transport
}

/// Whether `row`'s object dials its worker over HTTP: the one wire it
/// speaks is HTTP ([`wire`]).
pub(super) fn dials_http(row: &WorkerRow) -> bool {
    wire(row.facts.wire_modes) == ConnectionMode::Http
}

/// Whether `row` states that its worker answered HTTP/2 by prior knowledge
/// on a clear-text URL its object dials over HTTP. A host whose own clients
/// are built for HTTP/2 upstreams dials such a worker so. Under `https://`
/// the handshake picks the version, whatever the row states.
pub(super) fn answers_http2(row: &WorkerRow) -> bool {
    row.facts.http_version == HttpVersion::Http2
        && dials_http(row)
        && !row.facts.key.starts_with("https://")
}

/// The object's health checks under the row's policy, with the row's drain
/// window where it states one: else the window is the object's default.
/// A threshold is at least one: the object's state machine judges a row
/// that states none as one that states one, and no probe moves a worker by
/// a count of zero.
fn checks(policy: &HealthPolicy, drain_settle_secs: Option<u32>) -> HealthCheckConfig {
    let default = HealthCheckConfig::default();
    HealthCheckConfig {
        timeout_secs: seconds(policy.timeout_ms),
        check_interval_secs: seconds(policy.check_interval_ms),
        success_threshold: policy.success_threshold.max(1),
        failure_threshold: policy.failure_threshold.max(1),
        disable_health_check: !policy.probes,
        drain_settle_secs: drain_settle_secs.map_or(default.drain_settle_secs, u64::from),
    }
}

/// A policy's milliseconds in the whole seconds an object counts: a part of
/// a second is one, and so is none, since no check waits zero seconds.
fn seconds(milliseconds: u32) -> u64 {
    u64::from(milliseconds).div_ceil(1_000).max(1)
}

pub(super) fn status(status: WorkerStatus) -> ObjectStatus {
    match status {
        WorkerStatus::Pending => ObjectStatus::Pending,
        WorkerStatus::Ready => ObjectStatus::Ready,
        WorkerStatus::NotReady => ObjectStatus::NotReady,
        WorkerStatus::Failed => ObjectStatus::Failed,
        WorkerStatus::Draining => ObjectStatus::Draining,
    }
}

/// [`status`] read back: the store's status for an object's.
pub(super) fn row_status(status: ObjectStatus) -> WorkerStatus {
    match status {
        ObjectStatus::Pending => WorkerStatus::Pending,
        ObjectStatus::Ready => WorkerStatus::Ready,
        ObjectStatus::NotReady => WorkerStatus::NotReady,
        ObjectStatus::Failed => WorkerStatus::Failed,
        ObjectStatus::Draining => WorkerStatus::Draining,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/object/tests.rs"]
mod tests;
