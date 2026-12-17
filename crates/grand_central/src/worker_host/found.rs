//! The facts a worker object states of its row.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use smg_worker::{
    identity::basic::Worker,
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
    object::{role, KV_CONNECTOR_LABEL, KV_ENGINE_ID_LABEL},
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

/// `any_model` preserves `Worker::models` order on the worker crate's object and default
/// implementation without requiring a copy of each card's chat template here.
/// One row covers all models. Use the widest window to avoid rejecting a request its model
/// would accept. No cards or any missing or zero window leaves the worker unbounded by cards.
fn cards(worker: &dyn Worker) -> (Vec<String>, Option<u32>) {
    let mut ids = Vec::new();
    let mut widest = Some(0_u32);
    worker.any_model(&mut |card| {
        ids.push(card.id.clone());
        let own = card.context_length.filter(|&window| window > 0);
        widest = widest.zip(own).map(|(held, own)| held.max(own));
        false
    });
    (ids, widest.filter(|&window| window > 0))
}

/// Match gateway selection for [`facts`] and new registrations with no explicit vision flag.
/// Only a literal `false` in `supports_vision` excludes images. Missing means supported.
pub(crate) fn takes_images<'a>(label: impl FnOnce(&str) -> Option<&'a String>) -> bool {
    label(SUPPORTS_VISION_LABEL).is_none_or(|says| says != "false")
}

/// The engine trusts the list's vision flag. Match gateway selection using the object's type
/// and runtime. A decode exempt under [`RuntimeType::decode_held_to_vision`] can receive a
/// forwarded image regardless of the label. Lend it as capable without changing the row.
/// Keep the row's flag for unspecified runtimes, including names only the registering host knows.
#[cfg(feature = "in-process")]
pub(super) fn lends_images(kind: WorkerType, runtime: RuntimeType, own: bool) -> bool {
    let held_to_no_word =
        kind == WorkerType::Decode && runtime.is_specified() && !runtime.decode_held_to_vision();
    own || held_to_no_word
}

const EC_CONNECTOR_LABEL: &str = "ec_connector";

/// Match gateway selection using the worker crate's handoff, role and contract rules.
/// Accept the worker's parts separately so new registrations with no explicit offer can use
/// the same rules as [`facts`]. `references` means the worker processes media by reference.
/// Only push and prepared input can use references. Rendezvous takes only host-processed items.
/// Match store normalization (trim connectors and drop blanks) so rereading the row is stable.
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

/// For a new registration without an explicit offer, derive [`encode_offer`] from the runtime
/// name, role, labels and the demand facts' media reference flag. Only recognized runtimes
/// on encoders and prefills qualify. Registration carries no prepared-input capability, so
/// that form alone offers no usable handoff. Its contract needs an explicit offer.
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

/// Read the worker's current models and facts over `standing` or store defaults.
/// Vision, media references and host processing override the row as in gateway selection.
/// Media handling follows the worker crate's rules for runtime, wire and `mm_processor`.
/// Only encoders and prefills override the encode offer. Keep the row's runtime number,
/// constraint rule, pairing descriptor and HTTP version. The object's version is host-specific.
/// The controller log omits the descriptor. See [`pairing_descriptor`] for the worker's own.
/// Rows without one use pairing labels. Labels also carry any decoding policy and KV engine id.
///
/// Keep omitted overload thresholds. At the default drain window keep only an explicit match.
/// As in the gateway, use the widest card window only for gRPC with at least one card and all
/// windows positive. Otherwise keep the row's window. Replacement by id subsequently clears
/// omitted thresholds, a default drain window and the row's window if the worker supplies none.
pub fn facts(worker: &dyn Worker, standing: Option<&WorkerFacts>) -> WorkerFacts {
    reading(worker, standing).0
}

/// Return the worker's own context window separately for replacement by id.
fn reading(worker: &dyn Worker, standing: Option<&WorkerFacts>) -> (WorkerFacts, Option<u32>) {
    let defaults = WorkerFacts::default();
    let standing = standing.unwrap_or(&defaults);
    let metadata = worker.metadata();
    let spec = &metadata.spec;
    let checks = &metadata.health_config;
    let (models, widest) = cards(worker);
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
        labels: labels(spec, worker.kv_engine_id()),
        zone: standing.zone.clone(),
        pairing: standing.pairing.clone(),
        encode,
        vision: takes_images(|name| spec.labels.get(name)),
        max_running: standing.max_running,
        kv_block_size: spec
            .kv_block_size
            .map(|size| u32::try_from(size).unwrap_or(u32::MAX)),
        // Keep `WorkerFacts.bootstrap_port` strictly operator-configured so
        // `RowRemainder::row` does not promote a label-derived port into
        // `spec.bootstrap_port` and shadow later label patches.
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

/// Preserve pairing and grammar selection. The spec's protocol, nonempty KV connector and
/// constrained decoding policy override labels. A blank protocol removes the label. Rebuilt
/// workers read protocol and policy from labels and take the connector back into its field.
/// The KV engine id from the last health refresh or the spec wins only when nonempty.
fn labels(spec: &WorkerSpec, engine_id: Option<String>) -> BTreeMap<String, String> {
    let mut labels: BTreeMap<String, String> = spec
        .labels
        .iter()
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect();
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

/// A nonempty KV transfer engine id changed since build needs a row write.
/// `Objects::tell_engine_id` checks again on the next passing probe.
pub(super) fn untold_engine_id(worker: &dyn Worker) -> Option<String> {
    let in_force = worker.kv_engine_id().filter(|id| !id.is_empty())?;
    let built_with = &worker.metadata().spec.kv_engine_id;
    (built_with.as_ref() != Some(&in_force)).then_some(in_force)
}

/// Reconstruct the original labels with the build-time id while [`untold_engine_id`] is pending.
pub(super) fn as_built(row: &WorkerRow, worker: &dyn Worker) -> WorkerRow {
    let spec = &worker.metadata().spec;
    let mut row = row.clone();
    row.facts.labels = labels(spec, spec.kv_engine_id.clone());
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

/// An omitted drain window builds with the default. Preserve an explicit default only when
/// `standing` states that same number. Saturate larger windows at the row's limit in seconds.
fn window(checks: &HealthCheckConfig, standing: Option<u32>) -> Option<u32> {
    let own = u32::try_from(checks.drain_settle_secs).unwrap_or(u32::MAX);
    let default = HealthCheckConfig::default().drain_settle_secs;
    (checks.drain_settle_secs != default || standing == Some(own)).then_some(own)
}

/// Upserts, in-place updates and retried adds over a standing rank inherit as in [`facts`].
/// A new rank has no row to inherit from. [`Over::Replaced`] takes thresholds and both windows
/// from `built` alone.
/// Only registrations that dialed the worker report the HTTP version it answered.
/// An in-place update makes no probe and keeps the standing version.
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

/// Registration probes clear-text HTTP for prior-knowledge HTTP/2, falling back to HTTP/1.1.
/// Other transports report no version here. HTTPS negotiates on each dial.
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

/// Map the same build-time descriptor as the gateway pair index, without rereading labels.
/// Keep only layout facts with store slots, in store order. Return `None` for an empty mapping.
/// When reporting a worker without a stored row, supply this descriptor alongside [`facts`].
///
/// Prepared input is excluded even when offered. Holders read the contract from the worker
/// object. Hosts deriving their own pair classes read `PdPairing::prepared` into the descriptor
/// they pass to the rule.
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

/// Use `stated` or, if absent, [`pairing_descriptor`]. In either case the object's prepared
/// contract wins, even when absent. The worker reader trims it and drops blanks, matching
/// row normalization.
/// Return `None` to reuse a stated descriptor without copying if its contract matches the
/// worker's (including both absent). With no stated descriptor, return `None` only when
/// the worker offers neither a mapped descriptor nor a contract.
#[cfg(feature = "in-process")]
pub(super) fn left_to_object(
    stated: Option<&PairingDescriptor>,
    worker: &dyn Worker,
) -> Option<Arc<PairingDescriptor>> {
    let prepared = worker.pd_pairing().prepared();
    let Some(stated) = stated else {
        // The mapped descriptor is uniquely owned here.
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

/// Convert worker seconds to policy milliseconds, saturating at the row's limit.
fn milliseconds(seconds: u64) -> u32 {
    u32::try_from(seconds.saturating_mul(1_000)).unwrap_or(u32::MAX)
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/found/tests.rs"]
pub(super) mod tests;
