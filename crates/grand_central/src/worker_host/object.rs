use std::{borrow::Cow, collections::HashMap, sync::Arc};

use smg_worker::{
    health::overload::OverloadThresholds,
    identity::{
        basic::Worker, builder::BasicWorkerBuilder, endpoint::strip_scheme,
        running_window::WINDOW_LABELS,
    },
    worker::{
        ConnectionMode, HealthCheckConfig, OverloadUpdate, WorkerSpec,
        WorkerStatus as ObjectStatus, WorkerType,
    },
    workflow::{build_model_card, build_model_card_quiet, MAX_SYNTHETIC_CLASS_LABELS},
};

use crate::{
    engine::view::{Role, WireModes},
    store::{HealthPolicy, HttpVersion, Overload, WorkerFacts, WorkerRow, WorkerStatus},
};

pub(super) const KV_CONNECTOR_LABEL: &str = "kv_connector";

pub(super) const KV_ENGINE_ID_LABEL: &str = "kv_engine_id";

pub(super) const DISCOVERED_WINDOW_LABEL: &str = "smg.internal/discovered_window";

/// Start at the row's status without host aliases, credentials or an engine connector.
pub fn object(row: &WorkerRow) -> Arc<dyn Worker> {
    Arc::new(builder(row, &HashMap::new(), true).build())
}

/// Destructure exhaustively so every new row fact requires a mapping decision.
pub(super) fn builder(
    row: &WorkerRow,
    aliases: &HashMap<String, String>,
    warn_labels: bool,
) -> BasicWorkerBuilder {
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
        http_version: _,
        wire_number: _,
    } = &row.facts;
    let mut spec = WorkerSpec::new(key.clone());
    spec.labels = labels
        .iter()
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    // Registration drops empty values, but here they must remain labels so `facts` recovers them.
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
    let discovered_window = spec.labels.remove(DISCOVERED_WINDOW_LABEL);
    // The base comes before the cards: a card's warning names the row by the spec's own mask.
    let address = dial_address(&row.facts);
    let ranked = address != key;
    if ranked {
        spec.dp_base_url = Some(address.to_owned());
    }
    // Rows hold no operator cards or aliases. Host aliases map to model ids. No ids means
    // a wildcard. Labels can supply card windows independently of the row's demand window.
    let cards = {
        let labels = card_labels(&spec.labels, models.len());
        models
            .iter()
            .enumerate()
            .map(|(index, model)| {
                if warn_labels && index == 0 {
                    build_model_card(model, &spec, &labels, aliases)
                } else {
                    build_model_card_quiet(model, &spec, &labels, aliases)
                }
            })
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
    if *dp_size > 1 {
        // Rank zero at the engine's own address represents the whole engine at this width.
        let whole = !ranked && *dp_rank == 0;
        spec.dp_rank = (!whole).then(|| usize::from(*dp_rank));
        spec.dp_size = Some(usize::from(*dp_size));
    }
    let mut built = <BasicWorkerBuilder>::from_spec(spec)
        .health_config(checks(health, *drain_settle_secs))
        .status(status(row.status));
    if let Some((k, v)) = discovered_window
        .as_deref()
        .and_then(|s| s.split_once('='))
        .filter(|(k, v)| WINDOW_LABELS.contains(k) && !v.is_empty())
    {
        built = built.discovered_labels(HashMap::from([(k.to_owned(), v.to_owned())]));
    }
    built
}

const CLASS_LABELS_A_ROW: u64 = MAX_SYNTHETIC_CLASS_LABELS as u64;

/// Without valid `id2label_json` the worker conversion caps one card at `MAX_SYNTHETIC_CLASS_LABELS`;
/// enforce the shared budget across all cards in a row by omitting invalid or excessive counts.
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

pub(super) fn unchecked(
    row: &WorkerRow,
    aliases: &HashMap<String, String>,
    warn_labels: bool,
) -> BasicWorkerBuilder {
    let facts = &row.facts;
    builder(row, aliases, warn_labels).health_config(HealthCheckConfig {
        disable_health_check: true,
        ..checks(&facts.health, facts.drain_settle_secs)
    })
}

/// Convert usage from permille to the engine's ratio; `facts` must recover the same permille.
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

/// Pairing, encoding, controller family counts and registration scrape checks must agree on runtime
/// names; unknown nonempty names stay distinct by spelling.
#[cfg(feature = "in-process")]
pub(crate) fn runtime(engine_kind: &str) -> &str {
    match engine_kind.parse::<smg_worker::worker::RuntimeType>() {
        Ok(read) if read.is_specified() => read.as_str(),
        Ok(_) => "",
        Err(_) => engine_kind,
    }
}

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

pub(crate) fn dial_address(facts: &WorkerFacts) -> &str {
    if facts.engine.is_empty() {
        &facts.key
    } else {
        &facts.engine
    }
}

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

/// Zero means absent and is outside the controller's range.
#[cfg(feature = "in-process")]
pub(crate) fn wire_number(engine_kind: &str, modes: WireModes) -> u32 {
    use smg_worker::worker::RuntimeType;

    let runtime = engine_kind.parse::<RuntimeType>().unwrap_or_default();
    WIRE_NUMBERS_FROM | crate::engine::wire_number(runtime, wire(modes))
}

pub(super) fn dials_http(row: &WorkerRow) -> bool {
    wire(row.facts.wire_modes) == ConnectionMode::Http
}

pub(crate) fn is_https_url(url: &str) -> bool {
    strip_scheme(url, "https://").is_some()
}

/// HTTPS negotiates regardless of the row.
pub(super) fn answers_http2(row: &WorkerRow) -> bool {
    row.facts.http_version == HttpVersion::Http2
        && dials_http(row)
        && !is_https_url(&row.facts.key)
        && !is_https_url(dial_address(&row.facts))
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
