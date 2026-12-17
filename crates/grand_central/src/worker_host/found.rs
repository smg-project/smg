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

/// The engine a worker's rows stand under: the address its ranks share, or
/// its own, as it was registered. A join base is not that key: it drops an
/// HTTP address's trailing slash.
pub(super) fn engine_of(worker: &dyn Worker) -> &str {
    let spec = &worker.metadata().spec;
    spec.dp_base_url.as_deref().unwrap_or(&spec.url)
}

/// What `worker`'s model cards state, read in one walk of them
/// ([`Worker::any_model`]): the ids of the models it serves now, in the
/// order the walk hands its cards, and the context window of the cards
/// together. The worker crate's object and the trait's own body hand the
/// cards in the order of [`Worker::models`]. Each id is copied, and no
/// card: a card holds its chat template, and [`Worker::models`] copies
/// every card whole.
///
/// A worker has one row whatever it serves, and a row holds one window. So
/// the window is the widest its cards state, which refuses no request that
/// the card of the model asked would take. It is `None` where a card
/// states no window, where one states zero, and for a worker with no card:
/// such a worker is held to no window by its cards.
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

/// Whether a worker takes images, as a gateway's own selection reads its
/// labels: every worker but one whose `supports_vision` label says `false`.
/// A worker under no such label takes them, and so does one whose label
/// says anything else. `label` reads the worker's label of a name.
///
/// Both doors read a worker by this one rule: the reading of a found worker
/// ([`facts`]), and a registration call's new row that states no word of
/// its own.
pub(crate) fn takes_images<'a>(label: impl FnOnce(&str) -> Option<&'a String>) -> bool {
    label(SUPPORTS_VISION_LABEL).is_none_or(|says| says != "false")
}

/// Whether a holder lends a worker as one that takes images, where the
/// worker's row says `own`: the row's word, but for a decode of a runtime
/// whose decode is held to no such word. Which runtime holds its decode to
/// its `supports_vision` label is the worker crate's rule
/// ([`RuntimeType::decode_held_to_vision`]), and a gateway's own selection
/// reads a decode by the same rule: its files call that method. A decode
/// the rule holds to no label takes a request that forwards an image to
/// its decode, whatever the label says. So such a decode is lent as one
/// that takes images, and its row keeps its word.
///
/// `kind` and `runtime` are the worker's own, as its object states them. A
/// decode whose runtime name the worker crate reads as none keeps its
/// row's word: a registering host may name a runtime of its own, and on
/// such a runtime the row's word is the only one.
///
/// The engine applies no rule of a runtime's own: it holds every decode to
/// the word its host says with the list
/// ([`EncodeLists`](crate::engine::EncodeLists)). A gateway's own host
/// says the same word of such a decode, so a request is decided alike in
/// a gateway's own process and under a controller.
#[cfg(feature = "in-process")]
pub(super) fn lends_images(kind: WorkerType, runtime: RuntimeType, own: bool) -> bool {
    let held_to_no_word =
        kind == WorkerType::Decode && runtime.is_specified() && !runtime.decode_held_to_vision();
    own || held_to_no_word
}

/// The label that names the connector a worker states its role on.
const EC_CONNECTOR_LABEL: &str = "ec_connector";

/// A worker's end of the encode handoff, as a gateway's own selection reads
/// a worker: the form its runtime hands an encoded item on in, the roles
/// its labels state on a connector, that connector, whether it takes an
/// item's references, and under a prepared input its contract. The form,
/// the roles and the contract are the worker crate's rules
/// ([`encode_handoff`], [`ec_role`], [`prepared_contract`]).
///
/// The parts are the worker's own: its `runtime`, its type, its `labels`,
/// whether it processes media by reference (`references`), and the
/// prepared-input capability it carries (`prepared`). No worker object is
/// read, so a door reads a worker by this one rule wherever it holds the
/// parts. The reading of a found worker does ([`facts`]), and so does a
/// registration call's new row that states no end of its own, where a
/// build holds that door.
///
/// An end takes an item's references where the worker processes them and
/// its form is a push or a prepared input: a worker that meets at a
/// rendezvous takes the items its host processed, and no other.
///
/// The offer is stated as the store's door holds one
/// ([`EncodeOffer::normalized`]): a connector past the blanks around it,
/// and a blank one as none. So a worker that states its row again finds
/// the row unmoved.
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

/// The end of the encode handoff of a registration call's new row whose
/// registration states no block of one: what a found worker's row states
/// ([`encode_offer`]), read off the registration's own words. Those are
/// the row's runtime as its registration names it (`engine_kind`), its
/// role, the registration's `labels`, and whether the worker processes
/// media by reference, as the row's demand facts say (`references`).
///
/// A row of another role than an encoder's or a prefill's states no end,
/// as the reading of a found worker reads none of such a worker. A runtime
/// is read as the worker crate reads a name: one that crate does not know
/// is no runtime, and states no end.
///
/// A registration carries no prepared-input capability. So under a
/// prepared input the row states the form and no contract, which is no
/// end: a contract is a registration's block to state.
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

/// The facts a provider states of a worker it found, from the object to the
/// row as the module's table describes. Facts the object does not carry
/// come from the standing row, or from the store's defaults. The models are
/// the ones the object serves now, and a threshold of its own registration
/// is stated over the standing row's. A threshold it leaves out stays the
/// standing row's: this reading keeps it under every verb. A door that
/// writes a replacement by id ([`Over::Replaced`]) clears it past this
/// reading. A drain window at the default goes the same way: this reading
/// keeps the number where the standing row states it, and a replacement by
/// id states none.
///
/// The context window of the row's demand facts goes the thresholds' way.
/// A worker on the gRPC wire states the widest window its cards state,
/// where every card states one above zero, over the standing row's: that
/// is the wire on which a gateway's own selection holds a worker to its
/// window. On another wire, with no card, and where a card states none or
/// zero, this reading keeps the standing row's window, and a door that
/// writes a replacement by id states none past it.
///
/// Whether the worker processes media by reference, and whether by its
/// registering host's own pipeline, are the worker's own word, and no
/// standing row's. This reading takes both of the worker crate's rule for a
/// worker ([`accepts_media_refs`], [`runs_gateway_pipeline`]): a gateway's
/// own selection reads a worker by the same rule, which its own file
/// calls. So a registration that moves either writes it in place, whatever
/// the standing row states, and a word laid on a standing row by another
/// hand does not outlast this reading. The block's two other parts, the
/// number of the worker's runtime and the way it decides a constraint, are
/// the standing row's: the object states neither.
///
/// Whether the worker takes images is the worker's own word, and no
/// standing row's. This reading takes it of the worker's `supports_vision`
/// label, as a gateway's own selection reads that label: a worker takes
/// images unless the label says `false`. So a registration whose label
/// moves the bit writes it in place, whatever the standing row states,
/// and a bit laid on a standing row by another hand does not outlast
/// this reading.
///
/// An encoder's and a prefill's end of the encode handoff is the worker's
/// own word too, and no standing row's. This reading takes it of the
/// worker's runtime, its labels and the prepared-input capability it
/// carries, by the worker crate's rules ([`encode_handoff`], [`ec_role`],
/// [`prepared_contract`]), as a gateway's own selection reads a worker. So
/// a registration whose labels move the end writes it in place, whatever
/// the standing row states, and an end laid on a standing row by another
/// hand does not outlast this reading. A worker of another role keeps the
/// standing row's end: no rule reads an end of it.
///
/// The pairing descriptor is the standing row's here too. A host that
/// states the worker's own reads it of the worker ([`pairing_descriptor`]).
/// The controller's door states none: its log carries no descriptor. A row
/// that states none pairs by what its labels report, so the row's labels
/// hold every pairing fact the worker's spec holds: its pairing protocol
/// and its KV connector are laid among them. So is the KV transfer engine
/// id in force on the worker, and the policy its spec states for
/// constrained decoding, under its label ([`ConstrainedDecoding::LABEL`]).
///
/// The HTTP version is the standing row's as well. The object holds the
/// version its own host dials by, which is not what the worker answered.
pub fn facts(worker: &dyn Worker, standing: Option<&WorkerFacts>) -> WorkerFacts {
    reading(worker, standing).0
}

/// [`facts`], and beside them the context window `worker` states of its
/// own, where it states one: what a replacement by id states alone.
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
        // Values wider than a row's fields take the largest value they hold.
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

/// The labels a row takes of a worker: the worker's own, and among them
/// three facts its spec may hold. One is its policy for constrained
/// decoding, under the label a worker reads where its spec states none
/// ([`ConstrainedDecoding::LABEL`]). The others are its two pairing facts,
/// its operator's pairing protocol and its KV connector, each under the
/// label a worker's pairing facts read it from. A worker reads its spec
/// ahead of that label, so the spec's value stands over a label of the
/// name, and a blank protocol on the spec, which a worker reads as none,
/// takes the label out. The object a holder builds of the row holds the
/// protocol as its label and the connector in its own field again, and
/// offers a partner what this worker offers ([`pairing_descriptor`]).
///
/// `engine_id` is the KV transfer engine id in force on the worker: the one
/// its engine last reported where a health loop read it again, else its
/// spec's. It is laid under its own label, over a label of the name. A
/// worker in force of none leaves the label as it stands.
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
    // The spec's policy stands over a label of the name, as a worker reads
    // the two. The object a holder builds of the row holds the label alone,
    // and is read through a grammar when this worker is.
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

/// The KV transfer engine id in force on `worker` where no row states it
/// yet: a health loop read it again of the engine, so it is not the id
/// the object was built with. The row's write is owed, and a holder's
/// tell makes it behind the next probe that passes. `None` where the two
/// are one, and where none is in force.
pub(super) fn untold_engine_id(worker: &dyn Worker) -> Option<String> {
    let in_force = worker.kv_engine_id().filter(|id| !id.is_empty())?;
    let built_with = &worker.metadata().spec.kv_engine_id;
    (built_with.as_ref() != Some(&in_force)).then_some(in_force)
}

/// `row`, read back off `worker`, with the labels of the row `worker` was
/// built of: [`labels`] with the KV transfer engine id the object was
/// built with in the place of the one in force. The two differ while an
/// id is untold ([`untold_engine_id`]).
pub(super) fn as_built(row: &WorkerRow, worker: &dyn Worker) -> WorkerRow {
    let spec = &worker.metadata().spec;
    let mut row = row.clone();
    row.facts.labels = labels(spec, spec.kv_engine_id.clone());
    row
}

/// The thresholds a worker's own registration states.
fn thresholds(spec: &WorkerSpec) -> Overload {
    Overload {
        kv_usage_permille: spec.overload.token_usage.map(threshold_permille),
        waiting_requests: spec
            .overload
            .waiting_requests
            .map(|waiting| u32::try_from(waiting).unwrap_or(u32::MAX)),
    }
}

/// The drain window a row states of an object that waits `checks`' window:
/// the window itself where it is not the default, or the widest number a
/// row holds where the window is wider. The object built from a row takes
/// the default where the row states none. So at the default the window is
/// a fact of the row only where the row states the default's own number
/// (`standing`): the row's object waits that number, and it reads back.
fn window(checks: &HealthCheckConfig, standing: Option<u32>) -> Option<u32> {
    let own = u32::try_from(checks.drain_settle_secs).unwrap_or(u32::MAX);
    let default = HealthCheckConfig::default().drain_settle_secs;
    (checks.drain_settle_secs != default || standing == Some(own)).then_some(own)
}

/// The facts `built` states at a write that names `over`: [`facts`], and at
/// a replacement by id the thresholds, the drain window and the context
/// window with no word of the standing row. A threshold the replacement
/// leaves out is cleared, a replacement that waits the default window
/// states none, and so does one that states no context window of its own.
/// That is a worker on another wire than gRPC, one with no card, and one
/// with a card that states no window above zero.
///
/// Every other write reads the three over the row that stands, where one
/// does: an upsert, an update in place, and an add tried again over a rank
/// that stands. There a threshold the worker leaves out stays the row's.
/// So does the row's drain window, where it states the default's number
/// and the worker waits the default, and so does the row's context window
/// where the worker states none. An add over no standing rank finds no row
/// to keep any of them from.
///
/// The HTTP version is stated here and by no other reading: a registration
/// dialed `built`, so it holds what the worker answered ([`answered`]). An
/// update in place dials no worker and keeps the row's.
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

/// The HTTP version the worker of `built` answered its registration, as a
/// row states it. The registration's probes found it where the worker
/// speaks HTTP on a clear-text URL: HTTP/2 by prior knowledge where that
/// probe was answered, else HTTP/1.1. A worker on another wire states
/// none, and neither does one under `https://`, where the handshake picks
/// the version at each dial.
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

/// The pairing facts `worker` offers a partner, as a row states them: the
/// protocol its operator set, its KV transport, its version, and its KV
/// layout facts in the store's order. The worker derived them once, at its
/// build, and a gateway's own pair index reads the same descriptor. So the
/// fields are mapped here and no label is read: one rule says what a worker
/// reports. A layout fact the store keeps no slot for is left out, since
/// its rule could not read it. `None` where the worker reports none of
/// these facts, as the rule reads a row with no descriptor.
///
/// The mapping states every pairing fact but one: the prepared-input
/// contract the worker states. A holder of worker objects reads that
/// contract of the worker object and of no row, so a row laid with this
/// descriptor states none. A host that derives its pair classes itself
/// reads the contract through the worker crate's reader
/// (`PdPairing::prepared`), into the descriptor its member hands the rule.
///
/// A host that tells a worker it keeps no row of states them over
/// [`facts`]' reading of the worker alone.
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

/// What the pair rule reads of `worker` where a pairing fact is its worker
/// object's to state, by the rule of
/// [`Objects::pair_classes`](super::Objects::pair_classes). `stated` is the
/// descriptor the row states. Where the row states none, every fact is the
/// object's: what `worker` offers ([`pairing_descriptor`]). Either is read
/// with the prepared-input contract `worker` states in place of its own,
/// a contract or none: that one fact is the worker object's alone. It is
/// read through the worker crate's reader, and no label is read. That
/// crate reads a contract past the blanks around it and states no blank
/// one, so the descriptor made here is normalized as `stated` is.
///
/// `None` where the rule reads what the row states as it stands. Either
/// the row states no descriptor and `worker` offers nothing, no contract
/// either. Or `stated` and `worker` state one contract, or neither states
/// any, and no copy is made of `stated`.
#[cfg(feature = "in-process")]
pub(super) fn left_to_object(
    stated: Option<&PairingDescriptor>,
    worker: &dyn Worker,
) -> Option<Arc<PairingDescriptor>> {
    let prepared = worker.pd_pairing().prepared();
    let Some(stated) = stated else {
        // The mapping's descriptor has this one owner, so the contract is
        // written into it where it stands.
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

/// Convert the worker's seconds to the policy's milliseconds, up to the
/// largest interval the row can hold.
fn milliseconds(seconds: u64) -> u32 {
    u32::try_from(seconds.saturating_mul(1_000)).unwrap_or(u32::MAX)
}

#[cfg(test)]
#[path = "../../tests/unit/worker_host/found/tests.rs"]
pub(super) mod tests;
