//! Build worker objects from membership rows.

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

/// Fallback when the spec names no KV connector. [`facts()`](super::facts) uses this row label.
pub(super) const KV_CONNECTOR_LABEL: &str = "kv_connector";

/// Row label for the KV transfer engine id used to mint handoffs to this worker.
pub(super) const KV_ENGINE_ID_LABEL: &str = "kv_engine_id";

/// Start at the row's status without host aliases, credentials or an engine connector.
/// The worker crate derives the bootstrap host when the transport provides a host address.
/// Spec fields left at worker defaults include `provider`, `priority`, `cost`, `kv_role`,
/// `pairing_protocol`, `constrained_decoding`, `max_connection_attempts`,
/// `load_monitor_interval_secs`, `multimodal_tensor_transport`, `multimodal_shm_min_bytes`,
/// `zmq_handshake_address` and the `health`, `http_pool` and `resilience` overrides.
/// Labels with those names stay labels.
pub fn object(row: &WorkerRow) -> Arc<dyn Worker> {
    Arc::new(builder(row, &HashMap::new()).build())
}

/// The holder can add its connector, credential and HTTP client before building.
/// Destructure exhaustively so every new row fact requires a mapping decision.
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
        max_running,
        kv_block_size,
        bootstrap_port,
        priority: _,
        reachable_from: _,
        signals: _,
        health,
        overload: _,
        drain_settle_secs,
        demand_facts: _,
        http_version: _,
        wire_number: _,
    } = &row.facts;
    let mut spec = WorkerSpec::new(key.clone());
    spec.labels = labels
        .iter()
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    // Dispatch reads these fields. Registration drops empty values, but here they must
    // remain labels so `facts` recovers them.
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
    // Rows hold no operator cards or aliases. Host aliases map to model ids. No ids means
    // a wildcard. Labels can supply card windows independently of the row's demand window.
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
        // Rank zero at the engine's own address represents the whole engine at this width.
        let whole = !ranked && *dp_rank == 0;
        spec.dp_rank = (!whole).then(|| usize::from(*dp_rank));
        spec.dp_size = Some(usize::from(*dp_size));
    }
    let running_window = max_running
        .filter(|&window| window > 0)
        .map(|window| u16::try_from(window).unwrap_or(u16::MAX));
    <BasicWorkerBuilder>::from_spec(spec)
        .running_window(running_window)
        .health_config(checks(health, *drain_settle_secs))
        .status(status(row.status))
}

/// Cap generated class labels across all cards at the byte limit of one row label value.
/// A single explicit label map within that limit cannot exceed this count.
const CLASS_LABELS_A_ROW: u64 = 4_096;

/// Row limits bound bytes. Without nonempty `id2label_json` the worker conversion can expand
/// `num_labels` entries per card without a count limit. Match its parser and omit invalid
/// or excessive counts from card construction alone, leaving the object's labels intact.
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

/// Disable probes regardless of policy for a row the host cannot dial.
pub(super) fn unchecked(row: &WorkerRow, aliases: &HashMap<String, String>) -> BasicWorkerBuilder {
    let facts = &row.facts;
    builder(row, aliases).health_config(HealthCheckConfig {
        disable_health_check: true,
        ..checks(&facts.health, facts.drain_settle_secs)
    })
}

/// When [`Objects::with_overload_thresholds`](super::Objects::with_overload_thresholds) applies,
/// convert usage from permille to the engine's ratio. `facts` must recover the same permille.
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

/// Rows naming the external runtime never inherit this holder's default thresholds.
pub(super) fn external(engine_kind: &str) -> bool {
    engine_kind.parse() == Ok(smg_worker::worker::RuntimeType::External)
}

/// Pairing, encoding, controller family counts and registration scrape checks must agree on
/// runtime names. Collapse known aliases and use the empty string for no runtime. Preserve
/// unknown nonempty names as distinct by spelling, even though [`builder`] gives those
/// objects an unspecified runtime.
#[cfg(feature = "in-process")]
pub(crate) fn runtime(engine_kind: &str) -> &str {
    match engine_kind.parse::<smg_worker::worker::RuntimeType>() {
        Ok(read) if read.is_specified() => read.as_str(),
        Ok(_) => "",
        Err(_) => engine_kind,
    }
}

/// The host's overload switch affects only nonexternal rows missing a threshold for
/// a signal the host supplies by default. Row thresholds still apply with the switch off.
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

pub(super) fn role(worker_type: WorkerType) -> Role {
    Role::from(worker_type)
}

/// Dial the engine address verbatim, falling back to the row key.
pub(crate) fn dial_address(facts: &WorkerFacts) -> &str {
    if facts.engine.is_empty() {
        &facts.key
    } else {
        &facts.engine
    }
}

/// Prefer gRPC, then HTTP, then host-local. An empty set defaults to HTTP.
fn wire(modes: WireModes) -> ConnectionMode {
    if modes.contains(WireModes::GRPC) {
        ConnectionMode::Grpc
    } else if modes.contains(WireModes::ZMQ) && !modes.contains(WireModes::HTTP) {
        ConnectionMode::Zmq
    } else {
        ConnectionMode::Http
    }
}

/// Lower bound for controller runtime numbers. Registrants must stay below it to avoid collisions.
#[cfg(feature = "in-process")]
pub(crate) const WIRE_NUMBERS_FROM: u32 = 1 << 24;

/// For equality tests only. Two rows share a number exactly when [`builder`] gives their
/// objects the same runtime and transport, including unspecified runtimes. The controller
/// reports it with each row and uses it as the runtime number when registration gives none.
/// Zero means absent and is outside the controller's range.
#[cfg(feature = "in-process")]
pub(crate) fn wire_number(engine_kind: &str, modes: WireModes) -> u32 {
    use smg_worker::worker::RuntimeType;

    // The engine's exhaustive table must assign each new runtime or transport a number.
    let runtime = engine_kind.parse::<RuntimeType>().unwrap_or_default();
    WIRE_NUMBERS_FROM | crate::engine::wire_number(runtime, wire(modes))
}

pub(super) fn dials_http(row: &WorkerRow) -> bool {
    wire(row.facts.wire_modes) == ConnectionMode::Http
}

/// A host configured for HTTP/2 upstreams can use prior knowledge on clear-text HTTP
/// when the row reports HTTP/2. HTTPS negotiates regardless of the row.
pub(super) fn answers_http2(row: &WorkerRow) -> bool {
    row.facts.http_version == HttpVersion::Http2
        && dials_http(row)
        && !row.facts.key.starts_with("https://")
}

/// An omitted drain window uses the worker default. The health machine treats a zero
/// threshold as one because a probe cannot change status on a count of zero.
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

/// Round policy milliseconds up to whole seconds, with a one-second minimum even for zero.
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
