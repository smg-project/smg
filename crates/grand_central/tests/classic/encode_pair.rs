//! The classic encode-pair rows: a fleet of encoders, prefills and decodes,
//! what the gateway reads of each from its registration, a list of requests
//! and what the gateway's selection stage answered each: the pair, the
//! encoders it offered the request's items and each item's encoder, or a
//! refusal by its name. Nothing is drawn.
//!
//! A row replays in two parts. The encode rule's part is which encoders
//! hand to which prefill ([`EncodeClasses`]). A placed request with items was
//! offered the encoders of its prefill's class, those that were ready and
//! take the request's media, and no other. A refusal that names a permanent
//! gap of the encode side says no class serves the request: no prefill with
//! a partner names a class that holds an encoder taking its media. A
//! request without items reads no encoder.
//!
//! The decision's part is every answer whole, through the engine's entry
//! for an encode request ([`InProcess::decide_encode_at`]) over the
//! row's fleet as a host of the engine keeps it: the prefills, the decodes
//! and the encoders as three lists of worker objects, each lent with its
//! cell and with what the host says of its workers. A worker's state and
//! the requests the router holds on it are its object's own. The pair
//! replays pick for pick, and with it whether the items were placed as one
//! key, each key's encoder, and a refusal by its name. A ring's owner is
//! not one identity in the gateway's ring and this crate's, so under
//! consistent hashing a key is held to the encoders it was offered and
//! equal keys to one encoder. The pair's own refusal is replayed by its
//! name alone.
//!
//! A row that places its items on the ring is replayed a second time with
//! a ring lent for the items ([`EncodeItems::ring`]), built from the row's
//! own answer ([`ByAnswer`]): from where a key stands, its walk reaches the
//! encoder the gateway's ring gave that key first. That replay holds every
//! key to its recorded encoder, pick for pick, and the one key by its
//! recorded text. It shows that the engine places an item on the first
//! offered encoder of the lent ring's walk from the item's own text, as
//! the gateway's selection places it
//! (`model_gateway/src/routers/grpc/common/stages/worker_selection.rs`,
//! lines 2637 to 2649 and 2722 to 2772 at 6aa129a5c). It does not show
//! that a gateway's ring walks in that order: no row records a ring's
//! order, and that proof is the gateway's, with its recorder.
//!
//! A row under the sticky routing-key override states the sticky map's
//! `assignment`, and a request of it the routing key its header carries.
//! The gateway's sticky map places each side of the pair under that key
//! and no encoder: it asks the encode policy itself, with each item's own
//! key (`PolicyRegistry::select_worker_for_model` in
//! `model_gateway/src/policies/registry.rs`; `encode_selection_over` and
//! `assign_encode_workers` in
//! `model_gateway/src/routers/grpc/common/stages/worker_selection.rs`).
//! Such a row replays through the one call of a host in process
//! ([`InProcess::place`]), under the engine of the document a gateway's
//! routing settings give for it ([`RoutingSettings::policy_document`]):
//! the encode mode with the row's three policies, and the override on
//! with the row's assignment. A request's key travels as its header, and
//! a request that states `loads` writes them on the worker objects first.
//! Each placement is told sent on both sides and then ended, as its host
//! tells it. The pair replays pick for pick. An item's encoder replays
//! pick for pick too, or on the ring as the encoder its key took first in
//! the row, whatever routing key the requests carry. A row that places
//! its items on the ring replays a second time, with a ring lent as the
//! request's own and built from the row's answers: there an item is held
//! to its recorded encoder, which the walk reaches first from the item's
//! own key and from no routing key.
//!
//! A row records the handoff's form on its encoders. The gateway reads a
//! prefill's form as it reads an encoder's, from the runtime, so a prefill
//! here states the form its runtime's encoders state in the row.
//!
//! Each recorded form holds one thing more ([`found_forms`]): the form the
//! crate's own reading states of an encoder a controller finds ([`facts`]).
//! The encoder is built as a worker object of the runtime its row records,
//! and the reading states the recorded form of it. A row's runtime is read
//! there as its sheet spells it, so this holds a recorded sheet and not the
//! inline rows, whose runtimes are tokens.
//!
//! The recorder writes three forms, and a row states what this crate's
//! encode rule reads of each: a role on a connector under a push, nothing
//! under a rendezvous, and under a prepared input the contract of an
//! encoder and of a prefill, one text each. An encoder of that third form
//! may state the limit of running requests its registration holds, which
//! its worker object carries here as a host's does.
//!
//! A request placed on a pair of that third form under consistent hashing
//! records more of the gateway's ring: where each key stands, and the
//! offered encoders in the order the ring's walk reaches them from there.
//! Its second replay lends that ring ([`ByWalk`]) and holds each key to its
//! recorded encoder: the encode policy passes an encoder at its load bound,
//! so the walk's first encoder is not always the key's.
//!
//! Several items placed on a pair of that third form are a spread
//! ([`Row::spreads`]). The gateway offers them the light encoders
//! ([`Encoder::light`]), a chunk of items each, and the answer's keys are
//! its chunks': each the first item of its chunk. The replay holds each
//! key to the run of items the decision names for its encoder
//! ([`EncodePlaced::runs`]), and each chunk to its recorded encoder.

use std::{sync::Arc, time::Instant};

use serde::Deserialize;
use smg_grand_central::{
    document::{
        AppliedSpec, Assignment, LoadMetricSetting, ModeSettings, PolicySettings, PolicySpec,
        RoutingKeyOverrideSettings, RoutingSettings,
    },
    engine::{
        fingerprint, Decision, EncodeClasses, EncodeItems, EncodeLists, EncodeMember, EncodePlaced,
        EncoderFacts, FixedFacts, HeaderRead, Identity, InProcess, LendsLists, LentList, ListCell,
        PairAdmission, PairLists, PartnerClasses, Phase, PlaceRequest, Request as HostRequest,
        RequestFacts, RequestMaker, Unplaced, WorkerLists,
    },
    policies::consistent_hashing::LentRing,
    store::{EncodeHandoff, EncodeOffer},
    tracking::{Outcome as Ended, Side as Sent, TransportClass},
    worker_host::facts,
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{HealthCheckConfig, RuntimeType, WorkerStatus, WorkerType},
};

/// The model every worker of a row serves.
const MODEL: &str = "m";

/// The classic policy these rows record, as a sheet's head names it.
pub const POLICY: &str = "encode_pair";

/// The refusals that name a permanent gap of the encode side: membership
/// proves one, so no class serves the request.
const PERMANENT: [&str; 3] = [
    "ec_incompatible",
    "encode_not_supported",
    "encode_vision_unsupported",
];

/// The form a row records for a runtime's encode handoff: one of the three
/// the recorder writes.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Form {
    Push,
    Rendezvous,
    /// `prepared_input` in a row, whose encoders and prefills state a
    /// contract.
    PreparedInput,
}

/// An encoder as the gateway reads it from its registration, and whether
/// it is ready.
#[derive(Debug, Deserialize)]
struct Encoder {
    runtime: String,
    /// `None` where the row records no form: its runtime states none, or
    /// states the third and the encoder does not advertise it.
    handoff: Option<Form>,
    ec_producer: bool,
    connector: Option<String>,
    images: bool,
    references: bool,
    open: bool,
    in_flight: u32,
    /// The contract the gateway states for it under a prepared input.
    #[serde(default)]
    contract: Option<String>,
    /// The limit of running requests its registration states, where the
    /// row records one.
    #[serde(default)]
    limit: Option<u16>,
}

#[derive(Debug, Deserialize)]
struct Prefill {
    runtime: String,
    ec_consumer: bool,
    connector: Option<String>,
    open: bool,
    in_flight: u32,
    /// The decodes the gateway pairs it with, by index.
    partners: Vec<u32>,
    /// The contract the gateway states for it under a prepared input.
    #[serde(default)]
    contract: Option<String>,
}

/// A decode as the gateway reads it: whether its registration says it
/// takes images, and whether it is ready.
#[derive(Debug, Deserialize)]
struct Decode {
    runtime: String,
    images: bool,
    open: bool,
    in_flight: u32,
}

/// What a request asks of an encoder.
#[derive(Debug, Deserialize)]
struct Request {
    /// The keys of its encode items.
    items: Vec<String>,
    references: bool,
    images: bool,
    /// The decode of the pair must take images.
    decode_images: bool,
    /// Each item is encoded on its own; without it a pushing runtime
    /// places the items as one key.
    fanout: bool,
    /// The routing key the request's header carries, in a row under the
    /// sticky routing-key override.
    #[serde(default)]
    key: Option<String>,
    /// The requests the router holds on each prefill and on each decode,
    /// from this request on.
    #[serde(default)]
    loads: Option<[Vec<u32>; 2]>,
}

impl Encoder {
    /// Whether the gateway's spread takes the encoder for a chunk: it
    /// holds fewer than two requests, and fewer than its limit.
    fn light(&self) -> bool {
        self.in_flight < 2
            && self
                .limit
                .is_none_or(|limit| self.in_flight < u32::from(limit))
    }
}

impl Row {
    /// Whether the answer that names `encoders` for `request` is a spread:
    /// several items on a pair whose encoders take a prepared input, read
    /// off the first encoder the answer names.
    fn spreads(&self, request: &Request, encoders: &[u32]) -> bool {
        let named = encoders
            .first()
            .and_then(|&at| self.encoders.get(at as usize));
        let prepared = named.is_some_and(|of| of.handoff == Some(Form::PreparedInput));
        prepared && request.items.len() > 1
    }
}

impl Request {
    /// Whether `encoder` takes the request's media: references only when
    /// it processes them itself, images only when it takes them.
    fn taken_by(&self, encoder: &Encoder) -> bool {
        (!self.references || encoder.references) && (!self.images || encoder.images)
    }
}

/// The gateway's answer to one request.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Answer {
    Placed {
        prefill: usize,
        decode: usize,
        /// The encoders the request's items were offered, by index.
        offered: Vec<u32>,
        /// The keys the items were placed by: each item's, or the one key.
        keys: Vec<String>,
        /// Each key's encoder, by index.
        encoders: Vec<u32>,
        /// Where each key stands on the gateway's ring, where the row
        /// records it: for a pair that takes a prepared input.
        #[serde(default)]
        places: Vec<u64>,
        /// The offered encoders in the order that ring's walk reaches them
        /// from each key's place, where the row records it.
        #[serde(default)]
        walks: Vec<Vec<u32>>,
    },
    Refused {
        name: String,
    },
}

#[derive(Debug, Deserialize)]
struct Outcome {
    sequence: Vec<Answer>,
}

#[derive(Debug, Deserialize)]
struct Row {
    name: String,
    prefill_policy: String,
    decode_policy: String,
    encode_policy: String,
    /// The sticky map's assignment, in a row under the sticky routing-key
    /// override: in the spelling the gateway's configuration and this
    /// crate's document share.
    #[serde(default)]
    assignment: Option<Assignment>,
    encoders: Vec<Encoder>,
    prefills: Vec<Prefill>,
    decodes: Vec<Decode>,
    requests: Vec<Request>,
    outcome: Outcome,
}

#[derive(Debug, Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

/// A row's form in this crate's words.
fn handoff(form: Option<Form>) -> EncodeHandoff {
    match form {
        Some(Form::Push) => EncodeHandoff::Push,
        Some(Form::Rendezvous) => EncodeHandoff::Rendezvous,
        Some(Form::PreparedInput) => EncodeHandoff::PreparedInput,
        None => EncodeHandoff::None,
    }
}

/// Each worker's end of the encode handoff in this crate's shape: the
/// encoders', then the prefills'. A row has none, and the error says why,
/// when the encoders of a prefill's runtime state two forms, which leaves
/// that prefill no one form.
fn offers(row: &Row) -> Result<(Vec<EncodeOffer>, Vec<EncodeOffer>), String> {
    let forms: Vec<EncodeHandoff> = (row.encoders.iter())
        .map(|encoder| handoff(encoder.handoff))
        .collect();
    let form_of = |runtime: &str| {
        let mut stated = row
            .encoders
            .iter()
            .zip(&forms)
            .filter(|(encoder, _)| encoder.runtime == runtime)
            .map(|(_, form)| *form);
        let first = stated.next();
        stated
            .all(|form| Some(form) == first)
            .then_some(first.unwrap_or_default())
    };
    let encoders = row
        .encoders
        .iter()
        .zip(&forms)
        .map(|(encoder, form)| {
            let mut offer = EncodeOffer::default();
            offer.handoff = *form;
            offer.producer = encoder.ec_producer;
            offer.consumer = false;
            offer.connector.clone_from(&encoder.connector);
            offer.references = encoder.references;
            offer.contract.clone_from(&encoder.contract);
            offer
        })
        .collect();
    let prefills = row
        .prefills
        .iter()
        .map(|prefill| {
            let mut offer = EncodeOffer::default();
            offer.handoff = form_of(&prefill.runtime)?;
            offer.producer = false;
            offer.consumer = prefill.ec_consumer;
            offer.connector.clone_from(&prefill.connector);
            offer.references = false;
            offer.contract.clone_from(&prefill.contract);
            Some(offer)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "the encoders of one runtime state two forms".to_string())?;
    Ok((encoders, prefills))
}

/// The recorded forms of a row that the crate's own reading of a found
/// encoder does not state. Each encoder whose row records a form, of a
/// runtime the worker crate knows by its name, is built as an encoder of
/// that runtime, with no label: a form is its runtime's alone.
fn found_forms(row: &Row) -> Vec<String> {
    let encoders = row.encoders.iter().enumerate();
    let unstated = encoders.filter_map(|(at, encoder)| {
        let recorded = handoff(Some(encoder.handoff?));
        let runtime = encoder.runtime.parse::<RuntimeType>().ok()?;
        let built = <BasicWorkerBuilder>::new(address("encoders", at))
            .worker_type(WorkerType::Encode)
            .runtime_type(runtime)
            .build();
        let stated = facts(&built, None).encode.handoff;
        let differs = stated != recorded;
        differs.then(|| format!("encoder {at}: found, it states {stated:?} for {recorded:?}"))
    });
    unstated.collect()
}

/// What of the encode rule's part of one row does not replay, request by
/// request. A row with no offers in this crate's shape ([`offers`]) is not
/// replayed: the one line says why.
fn replay(row: &Row) -> Vec<String> {
    let (of_encoders, of_prefills) = match offers(row) {
        Ok(offers) => offers,
        Err(why) => return vec![why],
    };
    let classes = EncodeClasses::derive(
        row.encoders
            .iter()
            .zip(&of_encoders)
            .map(|(worker, offer)| EncodeMember::of(&worker.runtime, offer)),
        row.prefills
            .iter()
            .zip(&of_prefills)
            .map(|(worker, offer)| EncodeMember::of(&worker.runtime, offer)),
    );
    let mut found = found_forms(row);
    if row.requests.len() != row.outcome.sequence.len() {
        found.push(format!(
            "{} requests and {} answers",
            row.requests.len(),
            row.outcome.sequence.len()
        ));
    }
    let answered = row.requests.iter().zip(&row.outcome.sequence);
    for (at, (request, answer)) in answered.enumerate() {
        if request.items.is_empty() {
            // A request without items reads no encoder: an answer that
            // offers it one is a defect, whatever the classes hold.
            let offered: &[u32] = match answer {
                Answer::Placed { offered, .. } => offered,
                Answer::Refused { .. } => &[],
            };
            if !offered.is_empty() {
                found.push(format!(
                    "request {at}: it carries no item, yet it was offered the encoders {offered:?}"
                ));
            }
            continue;
        }
        let encoder = |place: u32| row.encoders.get(place as usize);
        let takes = |place: u32| encoder(place).is_some_and(|encoder| request.taken_by(encoder));
        match answer {
            Answer::Placed {
                prefill, offered, ..
            } => {
                let class = classes.list(classes.prefill_class(*prefill));
                let mut here: Vec<u32> = class
                    .iter()
                    .copied()
                    .filter(|&place| {
                        takes(place) && encoder(place).is_some_and(|encoder| encoder.open)
                    })
                    .collect();
                // A spread is offered the light ones of those, where one
                // is light.
                let light = |place: &u32| encoder(*place).is_some_and(Encoder::light);
                if row.spreads(request, offered) && here.iter().any(light) {
                    here.retain(light);
                }
                if here != *offered {
                    found.push(format!(
                        "request {at}: prefill {prefill} was offered the encoders {offered:?}; its class holds {class:?}, of which {here:?} are ready and take the request's media"
                    ));
                }
            }
            Answer::Refused { name } if PERMANENT.contains(&name.as_str()) => {
                let partnered = row
                    .prefills
                    .iter()
                    .enumerate()
                    .filter(|(_, prefill)| !prefill.partners.is_empty());
                for (prefill, _) in partnered {
                    let class = classes.list(classes.prefill_class(prefill));
                    if let Some(place) = class.iter().copied().find(|&place| takes(place)) {
                        found.push(format!(
                            "request {at}: refused as {name}, yet the class of prefill {prefill} holds encoder {place}, which takes the request's media"
                        ));
                    }
                }
            }
            Answer::Refused { .. } => {}
        }
    }
    if let Some(assignment) = row.assignment {
        let sticky = |lent| decided_sticky(row, assignment, &classes, &of_encoders, lent);
        found.extend(sticky(false));
        if row.encode_policy != FEWEST {
            found.extend(
                sticky(true)
                    .into_iter()
                    .map(|why| format!("on a ring lent for the items: {why}")),
            );
        }
        return found;
    }
    found.extend(decided(row, &classes, &of_encoders, false));
    // A row that places its items on the ring, a second time: with a ring
    // lent for the items, built from the row's own answer.
    if row.encode_policy != FEWEST {
        let again = decided(row, &classes, &of_encoders, true);
        found.extend(
            again
                .into_iter()
                .map(|why| format!("on a ring lent for the items: {why}")),
        );
    }
    found
}

/// The pair policy every row records, and the one an item's encoder is
/// picked by where no ring places it.
const FEWEST: &str = "power_of_two:least_requests";

/// The engine of a row's three policies under the `epd` plan, as a host of
/// worker lists holds it: each side of the pair takes the worker that holds
/// fewer requests, and so does an item's encoder unless the row places
/// items on the ring. `None` for a policy this replay does not build.
fn engine(row: &Row) -> Option<InProcess> {
    if row.prefill_policy != FEWEST || row.decode_policy != FEWEST {
        return None;
    }
    let encode = match row.encode_policy.as_str() {
        FEWEST => "power_of_two",
        "consistent_hashing" => "consistent_hashing",
        _ => return None,
    };
    let mut spec = PolicySpec::epd_presets(encode, "power_of_two", "power_of_two").ok()?;
    for (name, profile) in &mut spec.profiles {
        if name != "encode" || encode == "power_of_two" {
            profile.pick = "count-first".into();
        }
    }
    let applied = AppliedSpec::validate(&spec).ok()?;
    Some(InProcess::new(applied))
}

/// The address the worker at `at` of a row's list `list` is registered at.
fn address(list: &str, at: usize) -> String {
    format!("http://{list}-{at}:8000")
}

/// One worker object of a row's list: ready or not, with the requests the
/// router holds on it as its object's own count, and with `limit` as the
/// limit of running requests its registration states, where the row
/// records one.
fn object(
    list: &str,
    at: usize,
    role: WorkerType,
    (open, in_flight): (bool, u32),
    limit: Option<u16>,
) -> Arc<dyn Worker> {
    let mut made = <BasicWorkerBuilder>::new(address(list, at))
        .worker_type(role)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        });
    if let Some(limit) = limit {
        made = made.label("max_running_requests", limit.to_string());
    }
    let object = made.build();
    object.set_status(if open {
        WorkerStatus::Ready
    } else {
        WorkerStatus::NotReady
    });
    for _ in 0..in_flight {
        object.increment_load();
    }
    Arc::new(object)
}

/// What a host says of a worker beside its object: whether it takes images.
fn takes_images(vision: bool) -> FixedFacts {
    let mut said = FixedFacts::default();
    said.vision = vision;
    said
}

/// A pair's host with no limit of its own: every prefill has capacity and
/// every decode a room.
#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _: usize) -> bool {
        true
    }

    fn has_room(&self, _: usize) -> bool {
        true
    }
}

/// A row's fleet as a host of the engine keeps it: the prefills, the
/// decodes and the encoders as three lists of worker objects, what the host
/// says of each list's workers, the cell kept beside each list, and the
/// pair classes of the row's partner lists.
struct Fleet {
    lists: [Arc<[Arc<dyn Worker>]>; 3],
    said: [Vec<FixedFacts>; 3],
    cells: [ListCell; 3],
    partners: PartnerClasses,
}

impl Fleet {
    fn of(row: &Row) -> Self {
        let pushes = |runtime: &str| {
            let mut of_runtime = row.encoders.iter().filter(|w| w.runtime == runtime);
            of_runtime.any(|w| w.handoff == Some(Form::Push))
        };
        let prefills = (row.prefills.iter().enumerate()).map(|(at, w)| {
            let held = (w.open, w.in_flight);
            object("prefill", at, WorkerType::Prefill, held, None)
        });
        let decodes = (row.decodes.iter().enumerate()).map(|(at, w)| {
            let held = (w.open, w.in_flight);
            object("decode", at, WorkerType::Decode, held, None)
        });
        let encoders = (row.encoders.iter().enumerate()).map(|(at, w)| {
            let held = (w.open, w.in_flight);
            object("encode", at, WorkerType::Encode, held, w.limit)
        });
        // The gateway holds the decodes of a pushing runtime to what their
        // registration says of images, and no other runtime's.
        let said = [
            row.prefills.iter().map(|_| takes_images(false)).collect(),
            (row.decodes.iter())
                .map(|w| takes_images(w.images || !pushes(&w.runtime)))
                .collect(),
            (row.encoders.iter())
                .map(|w| takes_images(w.images))
                .collect(),
        ];
        // Each prefill's partners as places of the decode list, ascending,
        // each once.
        let partners: Vec<Vec<u32>> = (row.prefills.iter())
            .map(|prefill| {
                let mut list = prefill.partners.clone();
                list.sort_unstable();
                list.dedup();
                list
            })
            .collect();
        Self {
            lists: [prefills.collect(), decodes.collect(), encoders.collect()],
            said,
            cells: Default::default(),
            partners: PartnerClasses::number(row.decodes.len(), partners.iter().map(Vec::as_slice)),
        }
    }

    /// The list at `list` as its host lends it for one decision.
    fn lent(&self, list: usize) -> LentList<'_> {
        let mut lent = LentList::of(&self.lists[list], &self.cells[list]);
        lent.facts = Some(&self.said[list]);
        lent
    }
}

/// One request of a row, over the fleet's three lists as they are lent.
struct Asked<'a> {
    request: HostRequest<'a>,
    lists: EncodeLists<'a>,
}

impl RequestMaker for Asked<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> HostRequest<'w> {
        self.request
    }
}

impl LendsLists for Asked<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Encode(self.lists)
    }
}

/// The recorded name of a refusal, read from the stage a shed names: the
/// encode side's stages by their names, the pair's own refusal for every
/// other.
fn refusal(stage: &str) -> &'static str {
    match stage {
        "encoders" => "unavailable",
        "encode-vision" => "encode_vision_unsupported",
        "ec-compatible" => "ec_incompatible",
        "encode-media" => "encode_not_supported",
        "decode-vision" => "decode_vision_unsupported",
        _ => "placement",
    }
}

/// A caller's ring built from one recorded answer, for the second replay of
/// a row that places its items on the ring. A key the answer placed stands
/// at its place among the answer's keys, equal keys at one place, and the
/// walk from there reaches the encoder the gateway's ring gave that key
/// first, then every other encoder of the row in the list's order. The
/// order behind the first is this replay's own: no row records it.
#[derive(Debug)]
struct ByAnswer<'a> {
    /// The keys the answer placed: each item's, or the one key.
    keys: &'a [String],
    /// Each placed key's encoder, by its place in the row's list.
    encoders: &'a [u32],
    /// The encoders the row lists.
    listed: usize,
}

impl LentRing for ByAnswer<'_> {
    fn position(&self, key: &str) -> u64 {
        let at = self.keys.iter().position(|placed| placed == key);
        at.unwrap_or(self.keys.len()) as u64
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        let first = self.encoders.get(position as usize).map(|&at| at as usize);
        let rest = (0..self.listed).filter(|at| Some(*at) != first);
        let _ = first
            .into_iter()
            .chain(rest)
            .any(|at| take(&address("encode", at)));
    }
}

/// A caller's ring read off one recorded answer that states its keys'
/// places and walks: a request placed on a pair that takes a prepared
/// input. A key the answer placed stands where the gateway's ring put it,
/// and the walk from there reaches the offered encoders in the order that
/// ring's walk reached them. Nothing of the order is this replay's own.
#[derive(Debug)]
struct ByWalk<'a> {
    /// The keys the answer placed.
    keys: &'a [String],
    /// Each placed key's place on the gateway's ring.
    places: &'a [u64],
    /// The offered encoders in the order of the walk from each key's place.
    walks: &'a [Vec<u32>],
}

impl LentRing for ByWalk<'_> {
    fn position(&self, key: &str) -> u64 {
        let at = self.keys.iter().position(|placed| placed == key);
        let place = at.and_then(|at| self.places.get(at));
        place.copied().unwrap_or(u64::MAX)
    }

    fn walk(&self, position: u64, take: &mut dyn FnMut(&str) -> bool) {
        let at = self.places.iter().position(|place| *place == position);
        let reached = at.and_then(|at| self.walks.get(at));
        let _ = (reached.into_iter().flatten()).any(|&at| take(&address("encode", at as usize)));
    }
}

/// What of one row's answers the decision does not replay, request by
/// request. `offers` are the ends its encoders state, in the row's order.
/// With `lent`, each request whose answer placed keys is lent a ring for
/// its items, the one key carries its recorded text, and every key is held
/// to its recorded encoder. The ring is the answer's own record of the
/// gateway's ring where it states one ([`ByWalk`]), and else one built
/// from the answer ([`ByAnswer`]).
fn decided(row: &Row, classes: &EncodeClasses, offers: &[EncodeOffer], lent: bool) -> Vec<String> {
    let Some(engine) = engine(row) else {
        return vec!["a policy this replay does not build".to_string()];
    };
    let ring = row.encode_policy != FEWEST;
    let fleet = Fleet::of(row);
    // What the decision reads of each encoder, by the rule a host derives
    // it by.
    let of_encoders: Vec<EncoderFacts> = classes.encoder_facts(offers);
    let prefill_classes: Vec<u32> = (0..row.prefills.len())
        .map(|at| classes.prefill_class(at))
        .collect();
    let lists = EncodeLists::of(
        PairLists::of(fleet.lent(0), fleet.lent(1), &fleet.partners, &Open),
        fleet.lent(2),
        &of_encoders,
        &prefill_classes,
    );
    let now = Instant::now();
    let mut placed = EncodePlaced::new();
    let mut found = Vec::new();
    let answered = row.requests.iter().zip(&row.outcome.sequence);
    for (at, (request, answer)) in answered.enumerate() {
        let keys: Vec<Identity<'_>> = (request.items.iter())
            .map(|item| Identity::plain(item))
            .collect();
        // The items taken as one: the caller's digest, any value its
        // callers agree on.
        let digest = Identity::hashed(fingerprint(request.items.concat().as_bytes()));
        // On a lent ring the answer's keys are the ring's: its own ring of
        // this answer, and the one key by the text the gateway placed it by.
        let (of_answer, of_walk, one_text) = match answer {
            Answer::Placed {
                keys: placed_by,
                encoders: recorded,
                places,
                walks,
                ..
            } if lent && !placed_by.is_empty() => {
                let of_answer = ByAnswer {
                    keys: placed_by,
                    encoders: recorded,
                    listed: row.encoders.len(),
                };
                let of_walk = (!walks.is_empty()).then_some(ByWalk {
                    keys: placed_by,
                    places,
                    walks,
                });
                // A spread's keys are its chunks', and none is the one key.
                let one = !row.spreads(request, recorded) && *placed_by != request.items;
                (
                    Some(of_answer),
                    of_walk,
                    one.then(|| placed_by.first()).flatten(),
                )
            }
            _ => (None, None, None),
        };
        let one = match one_text {
            Some(text) => Some(Identity::plain(text)),
            None => (!request.fanout && !keys.is_empty()).then_some(digest),
        };
        let mut items = EncodeItems::default();
        items.keys = &keys;
        items.one = one;
        items.references = request.references;
        items.decode_images = request.decode_images;
        items.ring = match (&of_walk, &of_answer) {
            (Some(ring), _) => Some(ring as &dyn LentRing),
            (None, Some(ring)) => Some(ring as &dyn LentRing),
            (None, None) => None,
        };
        let seed = at as u64 + 1;
        let id = seed.to_le_bytes();
        // The request as its host makes it for the prefill phase: held to
        // no wire, its decode sent with its prefill.
        let asked = Asked {
            request: HostRequest::of(&id, {
                let mut facts = RequestFacts::default();
                facts.model = MODEL;
                facts.phase = Phase::Prefill;
                facts.media.images = u16::from(request.images);
                facts.seed = seed;
                facts
            }),
            lists,
        };
        let decision = match engine.decide_encode_at(&asked, items, &mut placed, || now) {
            Ok((decided, _)) => decided.decision,
            Err(refused) => {
                found.push(format!("request {at}: no decision: {refused:?}"));
                continue;
            }
        };
        match (answer, &decision) {
            (
                Answer::Placed {
                    prefill,
                    decode,
                    offered,
                    keys: placed_by,
                    encoders: recorded,
                    ..
                },
                Decision::Pick(pick),
            ) => {
                let target = pick.targets.first();
                let pair = target.map(|t| {
                    let decode = t.pair.map(|pair| pair.decode_position as usize);
                    (t.position as usize, decode)
                });
                if pair != Some((*prefill, Some(*decode))) {
                    found.push(format!(
                        "request {at}: the pair of prefill {prefill} and decode {decode}, replayed {pair:?}"
                    ));
                }
                let spread = row.spreads(request, recorded);
                let one = !spread && *placed_by != request.items;
                if placed.one() != one {
                    found.push(format!(
                        "request {at}: the items placed as one key: {one}, replayed {}",
                        placed.one()
                    ));
                }
                // A spread's keys are its chunks': each the first item of
                // the run the decision names for its encoder.
                if spread {
                    let runs = placed.runs(request.items.len());
                    let firsts: Vec<_> =
                        runs.map(|(_, run)| request.items.get(run.start)).collect();
                    if !firsts.iter().copied().eq(placed_by.iter().map(Some)) {
                        found.push(format!(
                            "request {at}: the chunks' keys {placed_by:?}, replayed {firsts:?}"
                        ));
                    }
                }
                let here: Vec<u32> = placed.encoders().iter().map(|t| t.position).collect();
                let same = if ring && !lent {
                    // Equal keys take one encoder, and the chunks of a
                    // spread an encoder each.
                    let of_keys = || placed_by.iter().zip(&here).enumerate();
                    here.len() == recorded.len()
                        && here.iter().all(|encoder| offered.contains(encoder))
                        && of_keys().all(|(at, (key, encoder))| {
                            of_keys().all(|(other_at, (other, of_other))| {
                                if spread {
                                    at == other_at || encoder != of_other
                                } else {
                                    key != other || encoder == of_other
                                }
                            })
                        })
                } else {
                    here == *recorded
                };
                if !same {
                    found.push(format!(
                        "request {at}: the encoders {recorded:?} of the offered {offered:?}, replayed {here:?}"
                    ));
                }
            }
            (Answer::Refused { name }, Decision::Shed(shed)) => {
                let here = refusal(shed.emptied_by);
                if here != name {
                    found.push(format!(
                        "request {at}: refused as {name}, replayed {here} (the stage {})",
                        shed.emptied_by
                    ));
                }
            }
            (Answer::Placed { .. }, other) => {
                found.push(format!("request {at}: placed, replayed {other:?}"));
            }
            (Answer::Refused { name }, other) => {
                found.push(format!(
                    "request {at}: refused as {name}, replayed {other:?}"
                ));
            }
        }
    }
    found
}

/// The header a request's routing key travels in.
const HEADER: &str = "x-smg-routing-key";

/// The document a gateway's routing settings give for a row under the
/// sticky routing-key override: the encode mode with the row's three
/// policies, the override on under the row's assignment, and every other
/// setting at its default. The main policy is the recorder's, which no
/// request of a row reads. Or the settings' refusal, in its own words.
fn sticky_spec(row: &Row, assignment: Assignment) -> Result<PolicySpec, String> {
    let side = |policy: &str| match policy {
        FEWEST => Ok(PolicySettings::PowerOfTwo {
            load_metric: LoadMetricSetting::LeastRequests,
        }),
        "consistent_hashing" => Ok(PolicySettings::ConsistentHashing),
        other => Err(format!("a policy this replay does not build: {other}")),
    };
    let settings = RoutingSettings {
        policy: PolicySettings::Random,
        mode: ModeSettings::EncodePrefillDecode {
            encode_policy: Some(side(&row.encode_policy)?),
            prefill_policy: Some(side(&row.prefill_policy)?),
            decode_policy: Some(side(&row.decode_policy)?),
        },
        routing_key_override: RoutingKeyOverrideSettings {
            enabled: true,
            headers: vec![HEADER.into()],
            eviction_interval_secs: 60,
            max_idle_secs: 14_400,
            assignment_mode: assignment,
        },
        ..RoutingSettings::default()
    };
    settings.policy_document().map_err(|err| err.to_string())
}

/// What of the answers of a row under the sticky routing-key override does
/// not replay, request by request, through the one call of a host in
/// process under the settings' own document ([`sticky_spec`]). With
/// `lent`, each request whose answer placed keys states a ring built from
/// that answer ([`ByAnswer`]) as its own, and every key is held to its
/// recorded encoder.
fn decided_sticky(
    row: &Row,
    assignment: Assignment,
    classes: &EncodeClasses,
    offers: &[EncodeOffer],
    lent: bool,
) -> Vec<String> {
    let applied = sticky_spec(row, assignment)
        .and_then(|spec| AppliedSpec::validate(&spec).map_err(|err| err.to_string()));
    let applied = match applied {
        Ok(applied) => applied,
        Err(refusal) => return vec![format!("refused here: {refusal}")],
    };
    // The engine as a host holds it: for the life of the process.
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let ring = row.encode_policy != FEWEST;
    let fleet = Fleet::of(row);
    let of_encoders: Vec<EncoderFacts> = classes.encoder_facts(offers);
    let prefill_classes: Vec<u32> = (0..row.prefills.len())
        .map(|at| classes.prefill_class(at))
        .collect();
    let lists = EncodeLists::of(
        PairLists::of(fleet.lent(0), fleet.lent(1), &fleet.partners, &Open),
        fleet.lent(2),
        &of_encoders,
        &prefill_classes,
    );
    let place = |list: usize, worker: &Arc<dyn Worker>| {
        let mut listed = fleet.lists[list].iter();
        listed.position(|listed| Arc::ptr_eq(listed, worker))
    };
    // On the ring, the encoder each item's key took first in the row.
    let mut owners: Vec<(&str, u32)> = Vec::new();
    let mut found = Vec::new();
    let answered = row.requests.iter().zip(&row.outcome.sequence);
    for (at, (request, answer)) in answered.enumerate() {
        if let Some(loads) = &request.loads {
            for (list, loads) in fleet.lists.iter().zip(loads) {
                for (object, &want) in list.iter().zip(loads) {
                    while object.load() < want as usize {
                        object.increment_load();
                    }
                    while object.load() > want as usize {
                        object.decrement_load();
                    }
                }
            }
        }
        let keys: Vec<Identity<'_>> = (request.items.iter())
            .map(|item| Identity::plain(item))
            .collect();
        let digest = Identity::hashed(fingerprint(request.items.concat().as_bytes()));
        // On a lent ring the answer's keys are the ring's, and the one key
        // carries the text the gateway placed it by.
        let of_answer = match answer {
            Answer::Placed {
                keys: placed_by,
                encoders: recorded,
                ..
            } if lent && !placed_by.is_empty() => Some(ByAnswer {
                keys: placed_by,
                encoders: recorded,
                listed: row.encoders.len(),
            }),
            _ => None,
        };
        let one_text = (of_answer.as_ref())
            .filter(|ring| ring.keys != request.items.as_slice())
            .and_then(|ring| ring.keys.first());
        let mut items = EncodeItems::default();
        items.keys = &keys;
        items.one = match one_text {
            Some(text) => Some(Identity::plain(text)),
            None => (!request.fanout && !keys.is_empty()).then_some(digest),
        };
        items.references = request.references;
        items.decode_images = request.decode_images;
        let keyed;
        let headers: &dyn HeaderRead = match &request.key {
            Some(key) => {
                keyed = [(HEADER, key.as_str())];
                &keyed
            }
            None => &(),
        };
        let mut asked = PlaceRequest::of(MODEL, WorkerLists::Encode(lists));
        asked.headers = headers;
        asked.media.images = u16::from(request.images);
        asked.ring = of_answer.as_ref().map(|ring| ring as &dyn LentRing);
        asked.encode = Some(items);
        let mut placement = match (engine.place(&asked), answer) {
            (Ok(placement), Answer::Placed { .. }) => placement,
            (Ok(_), Answer::Refused { name }) => {
                found.push(format!("request {at}: refused as {name}, placed here"));
                continue;
            }
            (Err(Unplaced::Shed { emptied_by, .. }), Answer::Refused { name }) => {
                let here = refusal(emptied_by);
                if here != name {
                    found.push(format!(
                        "request {at}: refused as {name}, replayed {here} (the stage {emptied_by})"
                    ));
                }
                continue;
            }
            (Err(unplaced), _) => {
                found.push(format!("request {at}: no placement: {unplaced:?}"));
                continue;
            }
        };
        let Answer::Placed {
            prefill,
            decode,
            offered,
            keys: placed_by,
            encoders: recorded,
            ..
        } = answer
        else {
            continue;
        };
        let pair = (
            place(0, &placement.worker),
            placement
                .decode
                .as_ref()
                .and_then(|decode| place(1, decode)),
        );
        if pair != (Some(*prefill), Some(*decode)) {
            found.push(format!(
                "request {at}: the pair of prefill {prefill} and decode {decode}, replayed {pair:?}"
            ));
        }
        let one = *placed_by != request.items;
        if placement.encoders.one() != one {
            found.push(format!(
                "request {at}: the items placed as one key: {one}, replayed {}",
                placement.encoders.one()
            ));
        }
        let here: Vec<u32> = (placement.encoders.workers().iter())
            .filter_map(|encoder| place(2, encoder))
            .filter_map(|at| u32::try_from(at).ok())
            .collect();
        let same = if ring && !lent {
            // A ring's owner is not one identity in the gateway's ring and
            // this crate's: a key is held to the encoders it was offered,
            // and to the encoder it took first in the row.
            here.len() == recorded.len()
                && here.iter().all(|encoder| offered.contains(encoder))
                && (placed_by.iter().map(String::as_str).zip(&here)).all(|(key, &encoder)| {
                    match owners.iter().find(|(owned, _)| *owned == key) {
                        Some(&(_, first)) => first == encoder,
                        None => {
                            owners.push((key, encoder));
                            true
                        }
                    }
                })
        } else {
            here == *recorded
        };
        if !same {
            found.push(format!(
                "request {at}: the encoders {recorded:?} of the offered {offered:?}, replayed {here:?}"
            ));
        }
        for side in [Sent::Prefill, Sent::Decode] {
            placement.sent(side);
        }
        for side in [Sent::Prefill, Sent::Decode] {
            placement.ended(side, Ended::reported(200, TransportClass::Ok));
        }
    }
    found
}

/// The rows of a sheet replayed: how many, and what did not replay.
pub fn replay_rows(text: &str, source: &str) -> (usize, Vec<String>) {
    let sheet: Sheet = match serde_json::from_str(text) {
        Ok(sheet) => sheet,
        Err(err) => {
            return (
                0,
                vec![format!("{source} is not a sheet of {POLICY} rows: {err}")],
            )
        }
    };
    let defects = sheet
        .rows
        .iter()
        .flat_map(|row| {
            let name = &row.name;
            replay(row)
                .into_iter()
                .map(move |why| format!("{source}: {name}: {why}"))
        })
        .collect();
    (sheet.rows.len(), defects)
}

/// Rows copied from the recorded sheet, one or more of each form the
/// rule's part reads, with every runtime replaced by a token. The rule
/// compares runtimes for equality and reads none, and the tokens keep the
/// names' order, so a copied row is its sheet's row under one renaming: the
/// pair index's rule for a copied row holds these rows to that too.
pub const INLINE: &str = r#"{
  "recorded_from": "2142b16e83d8fff75dd16c478bb460a24dbb2ed4",
  "policy": "encode_pair",
  "rows": [
    {
      "name": "two-runtimes-the-items-go-to-the-encoders-of-the-pushing-pair",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": true, "references": true, "open": true, "in_flight": 3},
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": true, "references": true, "open": true, "in_flight": 1},
        {"runtime": "sigma", "handoff": "rendezvous", "ec_producer": false, "connector": null, "images": true, "references": false, "open": true, "in_flight": 2},
        {"runtime": "sigma", "handoff": "rendezvous", "ec_producer": false, "connector": null, "images": true, "references": false, "open": true, "in_flight": 0}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": true, "connector": "c1", "open": true, "in_flight": 0, "partners": [0]},
        {"runtime": "sigma", "ec_consumer": false, "connector": null, "open": true, "in_flight": 4, "partners": [1]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0},
        {"runtime": "sigma", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01", "02", "03"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 1], "keys": ["01", "02", "03"], "encoders": [1, 1, 1]}}
      ]}
    },
    {
      "name": "two-runtimes-the-pair-is-picked-where-an-encoder-is-ready-the-rendezvous-encoders-are-not",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": true, "references": true, "open": true, "in_flight": 0},
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": true, "references": true, "open": true, "in_flight": 1},
        {"runtime": "sigma", "handoff": "rendezvous", "ec_producer": false, "connector": null, "images": true, "references": false, "open": false, "in_flight": 3},
        {"runtime": "sigma", "handoff": "rendezvous", "ec_producer": false, "connector": null, "images": true, "references": false, "open": false, "in_flight": 2}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": true, "connector": "c1", "open": true, "in_flight": 4, "partners": [0]},
        {"runtime": "sigma", "ec_consumer": false, "connector": null, "open": true, "in_flight": 0, "partners": [1]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0},
        {"runtime": "sigma", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01", "02"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 1], "keys": ["01", "02"], "encoders": [0, 0]}}
      ]}
    },
    {
      "name": "push-a-prefill-takes-the-encoders-of-its-connector-the-one-that-holds-fewer",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": true, "references": true, "open": true, "in_flight": 2},
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c2", "images": true, "references": true, "open": true, "in_flight": 0},
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c2", "images": true, "references": true, "open": true, "in_flight": 1}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": true, "connector": "c1", "open": true, "in_flight": 4, "partners": [0, 1]},
        {"runtime": "zeta", "ec_consumer": true, "connector": "c2", "open": true, "in_flight": 0, "partners": [0, 1]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0},
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 1}
      ],
      "requests": [
        {"items": ["01", "02", "03"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"placed": {"prefill": 1, "decode": 0, "offered": [1, 2], "keys": ["01", "02", "03"], "encoders": [1, 1, 1]}}
      ]}
    },
    {
      "name": "push-a-producer-and-a-consumer-on-two-connectors-are-refused",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": true, "references": true, "open": true, "in_flight": 0}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": true, "connector": "c2", "open": true, "in_flight": 0, "partners": [0]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"refused": {"name": "ec_incompatible"}}
      ]}
    },
    {
      "name": "push-an-encoder-without-the-producer-role-is-refused",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": false, "connector": "c1", "images": true, "references": true, "open": true, "in_flight": 0}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": true, "connector": "c1", "open": true, "in_flight": 0, "partners": [0]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"refused": {"name": "ec_incompatible"}}
      ]}
    },
    {
      "name": "push-a-role-without-a-connector-is-no-role",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": false, "connector": null, "images": true, "references": true, "open": true, "in_flight": 0}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": false, "connector": null, "open": true, "in_flight": 0, "partners": [0]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"refused": {"name": "ec_incompatible"}}
      ]}
    },
    {
      "name": "push-a-role-on-a-connector-without-a-name-is-no-role",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": false, "connector": null, "images": true, "references": true, "open": true, "in_flight": 0}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": false, "connector": null, "open": true, "in_flight": 0, "partners": [0]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"refused": {"name": "ec_incompatible"}}
      ]}
    },
    {
      "name": "rendezvous-references-are-not-supported",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "sigma", "handoff": "rendezvous", "ec_producer": false, "connector": null, "images": true, "references": false, "open": true, "in_flight": 2},
        {"runtime": "sigma", "handoff": "rendezvous", "ec_producer": false, "connector": null, "images": true, "references": false, "open": true, "in_flight": 1}
      ],
      "prefills": [
        {"runtime": "sigma", "ec_consumer": false, "connector": null, "open": true, "in_flight": 0, "partners": [0]}
      ],
      "decodes": [
        {"runtime": "sigma", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": true, "images": true, "decode_images": false, "fanout": true},
        {"items": ["01"], "references": true, "images": false, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"refused": {"name": "encode_not_supported"}},
        {"refused": {"name": "encode_not_supported"}}
      ]}
    },
    {
      "name": "push-references-go-to-the-encoders-that-process-them",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": true, "references": false, "open": true, "in_flight": 0},
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": true, "references": true, "open": true, "in_flight": 3}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": true, "connector": "c1", "open": true, "in_flight": 0, "partners": [0]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01", "02"], "references": true, "images": true, "decode_images": false, "fanout": true},
        {"items": ["01", "02"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"placed": {"prefill": 0, "decode": 0, "offered": [1], "keys": ["01", "02"], "encoders": [1, 1]}},
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 1], "keys": ["01", "02"], "encoders": [0, 0]}}
      ]}
    },
    {
      "name": "images-without-an-encoder-that-takes-them-are-refused",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "zeta", "handoff": "push", "ec_producer": true, "connector": "c1", "images": false, "references": true, "open": true, "in_flight": 0}
      ],
      "prefills": [
        {"runtime": "zeta", "ec_consumer": true, "connector": "c1", "open": true, "in_flight": 0, "partners": [0]}
      ],
      "decodes": [
        {"runtime": "zeta", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": false, "images": true, "decode_images": false, "fanout": true},
        {"items": ["01"], "references": false, "images": false, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"refused": {"name": "encode_vision_unsupported"}},
        {"placed": {"prefill": 0, "decode": 0, "offered": [0], "keys": ["01"], "encoders": [0]}}
      ]}
    },
    {
      "name": "prepared-an-owner-at-its-own-limit-is-passed",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "consistent_hashing",
      "encoders": [
        {"runtime": "kappa", "handoff": "prepared_input", "ec_producer": false, "connector": null, "images": true, "references": true, "open": true, "in_flight": 2, "contract": "7:weights;9:processor;8:bfloat16;1:a;"},
        {"runtime": "kappa", "handoff": "prepared_input", "ec_producer": false, "connector": null, "images": true, "references": true, "open": true, "in_flight": 2, "contract": "7:weights;9:processor;8:bfloat16;1:a;", "limit": 2},
        {"runtime": "kappa", "handoff": "prepared_input", "ec_producer": false, "connector": null, "images": true, "references": true, "open": true, "in_flight": 2, "contract": "7:weights;9:processor;8:bfloat16;1:a;"}
      ],
      "prefills": [
        {"runtime": "kappa", "ec_consumer": false, "connector": null, "open": true, "in_flight": 0, "partners": [0], "contract": "7:weights;9:processor;8:bfloat16;1:a;"}
      ],
      "decodes": [
        {"runtime": "kappa", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": false, "images": true, "decode_images": false, "fanout": true},
        {"items": ["04"], "references": false, "images": true, "decode_images": false, "fanout": true},
        {"items": ["06"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 1, 2], "keys": ["01"], "encoders": [2], "places": [8990451476558726738], "walks": [[1, 2, 0]]}},
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 1, 2], "keys": ["04"], "encoders": [0], "places": [12855596765954078318], "walks": [[0, 2, 1]]}},
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 1, 2], "keys": ["06"], "encoders": [2], "places": [11368160932617108262], "walks": [[2, 0, 1]]}}
      ]}
    },
    {
      "name": "prepared-a-prefill-is-offered-the-encoders-of-its-contract",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "consistent_hashing",
      "encoders": [
        {"runtime": "kappa", "handoff": "prepared_input", "ec_producer": false, "connector": null, "images": true, "references": true, "open": true, "in_flight": 0, "contract": "7:weights;9:processor;8:bfloat16;1:a;"},
        {"runtime": "kappa", "handoff": "prepared_input", "ec_producer": false, "connector": null, "images": true, "references": true, "open": true, "in_flight": 0, "contract": "7:weights;9:processor;8:bfloat16;1:b;"},
        {"runtime": "kappa", "handoff": "prepared_input", "ec_producer": false, "connector": null, "images": true, "references": true, "open": true, "in_flight": 0, "contract": "7:weights;9:processor;8:bfloat16;1:a;"}
      ],
      "prefills": [
        {"runtime": "kappa", "ec_consumer": false, "connector": null, "open": true, "in_flight": 0, "partners": [0], "contract": "7:weights;9:processor;8:bfloat16;1:a;"}
      ],
      "decodes": [
        {"runtime": "kappa", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": false, "images": true, "decode_images": false, "fanout": true},
        {"items": ["04"], "references": false, "images": true, "decode_images": false, "fanout": true},
        {"items": ["06"], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 2], "keys": ["01"], "encoders": [2], "places": [8990451476558726738], "walks": [[2, 0]]}},
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 2], "keys": ["04"], "encoders": [0], "places": [12855596765954078318], "walks": [[0, 2]]}},
        {"placed": {"prefill": 0, "decode": 0, "offered": [0, 2], "keys": ["06"], "encoders": [2], "places": [11368160932617108262], "walks": [[2, 0]]}}
      ]}
    },
    {
      "name": "an-encoder-whose-runtime-states-no-handoff-serves-no-item",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "encode_policy": "power_of_two:least_requests",
      "encoders": [
        {"runtime": "kappa", "handoff": null, "ec_producer": false, "connector": null, "images": true, "references": false, "open": true, "in_flight": 0}
      ],
      "prefills": [
        {"runtime": "kappa", "ec_consumer": false, "connector": null, "open": true, "in_flight": 0, "partners": [0]}
      ],
      "decodes": [
        {"runtime": "kappa", "images": true, "open": true, "in_flight": 0}
      ],
      "requests": [
        {"items": ["01"], "references": false, "images": true, "decode_images": false, "fanout": true},
        {"items": ["01"], "references": false, "images": false, "decode_images": false, "fanout": true},
        {"items": [], "references": false, "images": true, "decode_images": false, "fanout": true}
      ],
      "outcome": {"sequence": [
        {"refused": {"name": "encode_not_supported"}},
        {"refused": {"name": "unavailable"}},
        {"placed": {"prefill": 0, "decode": 0, "offered": [], "keys": [], "encoders": []}}
      ]}
    }
  ]
}"#;
