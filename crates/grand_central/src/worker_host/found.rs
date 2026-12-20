use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use smg_worker::{
    identity::basic::{Worker, CONTEXT_WINDOW_LABELS},
    labels::{accepts_media_refs, runs_gateway_pipeline, SUPPORTS_VISION_LABEL},
    pd::{
        encode::{ec_role, encode_handoff, prepared_contract, EncodeHandoff as Form},
        pairing::PAIRING_PROTOCOL_LABEL,
        prepared_input::PreparedInputCapability,
    },
    worker::{
        ConnectionMode, ConstrainedDecoding, HealthCheckConfig, RuntimeType, WorkerSpec, WorkerType,
    },
};

use super::{
    membership_writer::Over,
    object::{role, CARD_CONTEXT_LENGTHS_LABEL, KV_CONNECTOR_LABEL, KV_ENGINE_ID_LABEL},
};
#[cfg(feature = "controller")]
use crate::engine::view::Role;
use crate::{
    engine::{
        demands::DemandFacts,
        view::{threshold_permille, WireModes},
    },
    store::{
        pairing::{PairingDescriptor, LAYOUT_FACTS},
        EncodeHandoff, EncodeOffer, HealthPolicy, HttpVersion, Overload, WorkerFacts, WorkerRow,
    },
};

/// Keep the registered engine address verbatim. A join base would strip a trailing HTTP slash.
pub(super) fn engine_of(worker: &dyn Worker) -> &str {
    let spec = &worker.metadata().spec;
    spec.dp_base_url.as_deref().unwrap_or(&spec.url)
}

/// Use the widest window so no request its model accepts is rejected; no cards or any missing or
/// zero window leaves the worker unbounded.
fn cards(worker: &dyn Worker) -> (Vec<String>, Option<u32>, Vec<Option<u32>>) {
    let mut ids = Vec::new();
    let mut windows = Vec::new();
    let mut widest = Some(0_u32);
    worker.any_model(&mut |card| {
        ids.push(card.id.clone());
        let own = card.context_length.filter(|&window| window > 0);
        windows.push(own);
        widest = widest.zip(own).map(|(held, own)| held.max(own));
        false
    });
    (ids, widest.filter(|&window| window > 0), windows)
}

/// Only a literal `false` in `supports_vision` excludes images; a missing label means supported.
pub(crate) fn takes_images<'a>(label: impl FnOnce(&str) -> Option<&'a String>) -> bool {
    label(SUPPORTS_VISION_LABEL).is_none_or(|says| says != "false")
}

#[cfg(feature = "in-process")]
pub(super) fn lends_images(kind: WorkerType, runtime: RuntimeType, own: bool) -> bool {
    let held_to_no_word =
        kind == WorkerType::Decode && runtime.is_specified() && !runtime.decode_held_to_vision();
    own || held_to_no_word
}

const EC_CONNECTOR_LABEL: &str = "ec_connector";

/// Match store normalization (trim connectors, drop blanks) so rereading the row is stable.
pub(crate) fn encode_offer(
    runtime: RuntimeType,
    kind: WorkerType,
    labels: &HashMap<String, String>,
    references: bool,
    prepared: Option<&PreparedInputCapability>,
) -> EncodeOffer {
    let handoff = match encode_handoff(runtime) {
        Some(Form::Push) => EncodeHandoff::Push,
        Some(Form::Rendezvous) => EncodeHandoff::Rendezvous,
        Some(Form::PreparedInput) => EncodeHandoff::PreparedInput,
        None => EncodeHandoff::None,
    };
    let refers = matches!(handoff, EncodeHandoff::Push | EncodeHandoff::PreparedInput);
    let contract = prepared
        .filter(|_| handoff == EncodeHandoff::PreparedInput)
        .and_then(|stated| prepared_contract(stated, kind));
    let offer = EncodeOffer {
        handoff,
        producer: ec_role(labels, "ec_producer"),
        consumer: ec_role(labels, "ec_consumer"),
        connector: labels.get(EC_CONNECTOR_LABEL).cloned(),
        references: refers && references,
        contract,
    };
    offer.normalized()
}

/// Registration carries no prepared-input capability, so that form offers no usable handoff without
/// an explicit offer.
#[cfg(feature = "controller")]
pub(crate) fn unstated_end(
    engine_kind: &str,
    role: Role,
    labels: &HashMap<String, String>,
    references: bool,
) -> EncodeOffer {
    let kind = match role {
        Role::Encode => WorkerType::Encode,
        Role::Prefill => WorkerType::Prefill,
        Role::Single | Role::Decode => return EncodeOffer::default(),
    };
    match engine_kind.parse::<RuntimeType>() {
        Ok(runtime) => encode_offer(runtime, kind, labels, references, None),
        Err(_) => EncodeOffer::default(),
    }
}

/// The worker's current models and facts, read over `standing` or, where it is `None`, over the
/// store's defaults.
pub fn facts(worker: &dyn Worker, standing: Option<&WorkerFacts>) -> WorkerFacts {
    reading(worker, standing).0
}

fn reading(worker: &dyn Worker, standing: Option<&WorkerFacts>) -> (WorkerFacts, Option<u32>) {
    let defaults = WorkerFacts::default();
    let standing = standing.unwrap_or(&defaults);
    let metadata = worker.metadata();
    let spec = &metadata.spec;
    let checks = &metadata.health_config;
    let (models, widest, windows) = cards(worker);
    let context_window = widest.filter(|_| spec.connection_mode == ConnectionMode::Grpc);
    let references = accepts_media_refs(worker);
    let encode = match spec.worker_type {
        kind @ (WorkerType::Encode | WorkerType::Prefill) => {
            let prepared = worker.prepared_input();
            encode_offer(spec.runtime_type, kind, &spec.labels, references, prepared)
        }
        WorkerType::Regular | WorkerType::Decode => standing.encode.clone(),
    };
    let facts = WorkerFacts {
        key: spec.url.clone(),
        engine: engine_of(worker).to_owned(),
        incarnation: standing.incarnation,
        role: role(spec.worker_type),
        wire_modes: WireModes::from(spec.connection_mode),
        engine_kind: if spec.runtime_type.is_specified() {
            spec.runtime_type.as_str().to_owned()
        } else {
            String::new()
        },
        models,
        dp_rank: u16::try_from(spec.dp_rank.unwrap_or(0)).unwrap_or(u16::MAX),
        dp_size: u16::try_from(spec.dp_size.unwrap_or(1)).unwrap_or(u16::MAX),
        labels: labels(spec, worker.kv_engine_id(), &windows),
        zone: standing.zone.clone(),
        pairing: standing.pairing.clone(),
        encode,
        vision: takes_images(|name| spec.labels.get(name)),
        max_running: standing.max_running,
        kv_block_size: spec
            .kv_block_size
            .map(|size| u32::try_from(size).unwrap_or(u32::MAX)),
        // Keep `bootstrap_port` operator-configured so `RowRemainder::row` does not promote a
        // label-derived port into `spec.bootstrap_port` and shadow later label patches.
        bootstrap_port: spec.bootstrap_port,
        priority: standing.priority,
        reachable_from: standing.reachable_from,
        signals: standing.signals,
        health: HealthPolicy {
            failure_threshold: checks.failure_threshold,
            success_threshold: checks.success_threshold,
            check_interval_ms: milliseconds(checks.check_interval_secs),
            timeout_ms: milliseconds(checks.timeout_secs),
            probes: !checks.disable_health_check,
        },
        overload: {
            let own = thresholds(spec);
            Overload {
                kv_usage_permille: own
                    .kv_usage_permille
                    .or(standing.overload.kv_usage_permille),
                waiting_requests: own.waiting_requests.or(standing.overload.waiting_requests),
            }
        },
        drain_settle_secs: window(checks, standing.drain_settle_secs),
        demand_facts: DemandFacts {
            window: context_window.unwrap_or(standing.demand_facts.window),
            references,
            host_pipeline: runs_gateway_pipeline(worker),
            ..standing.demand_facts
        },
        http_version: standing.http_version,
        wire_number: standing.wire_number,
    };
    (facts, context_window)
}

/// A blank protocol removes the label.
fn labels(
    spec: &WorkerSpec,
    engine_id: Option<String>,
    windows: &[Option<u32>],
) -> BTreeMap<String, String> {
    let mut labels: BTreeMap<String, String> = spec
        .labels
        .iter()
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
    labels.remove(CARD_CONTEXT_LENGTHS_LABEL);
    if spec.connection_mode == ConnectionMode::Http {
        let scalar = CONTEXT_WINDOW_LABELS
            .iter()
            .find_map(|k| spec.labels.get(*k)?.parse::<u32>().ok().filter(|&n| n > 0));
        if windows.iter().any(|&w| w != scalar) {
            let encoded = windows
                .iter()
                .map(|w| w.map_or(String::new(), |n| n.to_string()))
                .collect::<Vec<_>>()
                .join(",");
            if labels.len() < WorkerFacts::LABELS && encoded.len() <= WorkerFacts::LABEL_VALUE_BYTES
            {
                labels.insert(CARD_CONTEXT_LENGTHS_LABEL.to_owned(), encoded);
            }
        }
    }
    match spec.pairing_protocol.as_deref().map(str::trim) {
        Some("") => {
            labels.remove(PAIRING_PROTOCOL_LABEL);
        }
        Some(protocol) => {
            labels.insert(PAIRING_PROTOCOL_LABEL.to_owned(), protocol.to_owned());
        }
        None => {}
    }
    if let Some(policy) = spec.constrained_decoding {
        let named = policy.as_label().to_owned();
        labels.insert(ConstrainedDecoding::LABEL.to_owned(), named);
    }
    if let Some(connector) = spec.kv_connector.as_deref().filter(|name| !name.is_empty()) {
        labels.insert(KV_CONNECTOR_LABEL.to_owned(), connector.to_owned());
    }
    if let Some(id) = engine_id.filter(|id| !id.is_empty()) {
        labels.insert(KV_ENGINE_ID_LABEL.to_owned(), id);
    }
    labels
}

pub(super) fn untold_engine_id(worker: &dyn Worker) -> Option<String> {
    let in_force = worker.kv_engine_id().filter(|id| !id.is_empty())?;
    let built_with = &worker.metadata().spec.kv_engine_id;
    (built_with.as_ref() != Some(&in_force)).then_some(in_force)
}

pub(super) fn as_built(row: &WorkerRow, worker: &dyn Worker) -> WorkerRow {
    let spec = &worker.metadata().spec;
    let preserved = row.facts.labels.get(CARD_CONTEXT_LENGTHS_LABEL).cloned();
    let mut row = row.clone();
    row.facts.labels = labels(spec, spec.kv_engine_id.clone(), &[]);
    if let Some(windows) = preserved {
        row.facts
            .labels
            .insert(CARD_CONTEXT_LENGTHS_LABEL.to_owned(), windows);
    }
    row
}

fn thresholds(spec: &WorkerSpec) -> Overload {
    Overload {
        kv_usage_permille: spec.overload.token_usage.map(threshold_permille),
        waiting_requests: spec
            .overload
            .waiting_requests
            .map(|waiting| u32::try_from(waiting).unwrap_or(u32::MAX)),
    }
}

/// Preserve an explicit default drain window only when `standing` states that same number.
fn window(checks: &HealthCheckConfig, standing: Option<u32>) -> Option<u32> {
    let own = u32::try_from(checks.drain_settle_secs).unwrap_or(u32::MAX);
    let default = HealthCheckConfig::default().drain_settle_secs;
    (checks.drain_settle_secs != default || standing == Some(own)).then_some(own)
}

#[cfg_attr(
    not(any(test, feature = "discovery")),
    expect(dead_code, reason = "the replica's own door reads a worker so")
)]
pub(crate) fn stated(
    built: &dyn Worker,
    standing: Option<&WorkerFacts>,
    over: Option<Over<'_>>,
) -> WorkerFacts {
    let (facts, context_window) = reading(built, standing);
    match over {
        Some(Over::Replaced(_)) => {
            let metadata = built.metadata();
            WorkerFacts {
                overload: thresholds(&metadata.spec),
                drain_settle_secs: window(&metadata.health_config, None),
                demand_facts: DemandFacts {
                    window: context_window.unwrap_or(0),
                    ..facts.demand_facts
                },
                http_version: answered(built),
                ..facts
            }
        }
        Some(Over::Updated(_)) => facts,
        None => WorkerFacts {
            http_version: answered(built),
            ..facts
        },
    }
}

/// HTTPS negotiates its HTTP version on each dial, so it reports none here.
fn answered(built: &dyn Worker) -> HttpVersion {
    let metadata = built.metadata();
    let spec = &metadata.spec;
    if spec.connection_mode != ConnectionMode::Http || spec.url.starts_with("https://") {
        HttpVersion::Unknown
    } else if metadata.http2() {
        HttpVersion::Http2
    } else {
        HttpVersion::Http11
    }
}

/// Prepared input is excluded even when offered; holders read the contract from the worker object.
pub fn pairing_descriptor(worker: &dyn Worker) -> Option<Arc<PairingDescriptor>> {
    let offered = worker.pd_pairing();
    let mut descriptor = PairingDescriptor {
        protocol: offered.explicit().map(str::to_owned),
        transport: offered.transport().map(str::to_owned),
        version: offered.version().map(str::to_owned),
        ..PairingDescriptor::default()
    };
    for (name, value) in offered.kv_layout() {
        let slot = LAYOUT_FACTS.iter().position(|&(_, fact)| fact == name);
        if let Some(slot) = slot {
            descriptor.kv_layout[slot] = Some(value.to_owned());
        }
    }
    descriptor.normalize();
    (descriptor != PairingDescriptor::default()).then(|| Arc::new(descriptor))
}

/// `None` means reuse the stated descriptor; with none stated, the worker offers neither a mapped
/// descriptor nor a contract.
#[cfg(feature = "in-process")]
pub(super) fn left_to_object(
    stated: Option<&PairingDescriptor>,
    worker: &dyn Worker,
) -> Option<Arc<PairingDescriptor>> {
    let prepared = worker.pd_pairing().prepared();
    let Some(stated) = stated else {
        let mut offered = pairing_descriptor(worker);
        if let Some(prepared) = prepared {
            let offered = offered.get_or_insert_with(Arc::default);
            Arc::make_mut(offered).prepared_input = Some(prepared.to_owned());
        }
        return offered;
    };
    if stated.prepared_input.as_deref() == prepared {
        return None;
    }
    Some(Arc::new(PairingDescriptor {
        prepared_input: prepared.map(str::to_owned),
        ..stated.clone()
    }))
}

fn milliseconds(seconds: u64) -> u32 {
    u32::try_from(seconds.saturating_mul(1_000)).unwrap_or(u32::MAX)
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/found/tests.rs"]
pub(super) mod tests;
