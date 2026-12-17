//! Replay deterministic encode-pair rows. Check encoder offers separately from the
//! decision. A placed request with items must be offered the ready encoders in its
//! prefill's class that take its media, subject to the spread filter in `replay`.
//! A request without items consults no encoder.
//!
//! Compare the pair and whether items share one key. Compare refusals by name.
//! The engine's ring and the gateway's ring can assign a key to different encoders.
//! On the engine's ring each pick must be offered. In `decided`, equal keys within a
//! request must share an encoder unless the items form a spread, whose chunks must
//! use distinct encoders. See `decided_sticky` for the check across requests.
//! Off the ring and on the second replay with a lent ring, each key must match its
//! recorded encoder. A combined key uses its recorded text on the lent ring.
//!
//! When a sticky request carries a routing key, the gateway uses it for both sides of
//! the pair. The encode policy still uses item keys independently of that header.
//! See `PolicyRegistry::select_worker_for_model`, `encode_selection_over` and
//! `assign_encode_workers`.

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

const MODEL: &str = "m";

pub const POLICY: &str = "encode_pair";

/// For requests with items, these refusals mean no partnered prefill has an encoder
/// in its class that takes the media, regardless of readiness.
const PERMANENT: [&str; 3] = [
    "ec_incompatible",
    "encode_not_supported",
    "encode_vision_unsupported",
];

/// The rule reads connector roles for push, no extra data for rendezvous and a contract
/// from each side for prepared input.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Form {
    Push,
    Rendezvous,
    PreparedInput,
}

#[derive(Debug, Deserialize)]
struct Encoder {
    runtime: String,
    /// Absent if the runtime has no form or the encoder does not advertise prepared input
    /// on a runtime that uses it.
    handoff: Option<Form>,
    ec_producer: bool,
    connector: Option<String>,
    images: bool,
    references: bool,
    open: bool,
    in_flight: u32,
    #[serde(default)]
    contract: Option<String>,
    /// Optional registered limit on running requests for prepared input.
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
    #[serde(default)]
    contract: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Decode {
    runtime: String,
    images: bool,
    open: bool,
    in_flight: u32,
}

#[derive(Debug, Deserialize)]
struct Request {
    /// The keys of its encode items.
    items: Vec<String>,
    references: bool,
    images: bool,
    /// The decode of the pair must take images.
    decode_images: bool,
    /// Fanout encodes items separately. Without it a pushing runtime uses one key.
    fanout: bool,
    /// Routing header value for the sticky override.
    #[serde(default)]
    key: Option<String>,
    /// In sticky rows, optional prefill and decode loads apply from this request onward.
    #[serde(default)]
    loads: Option<[Vec<u32>; 2]>,
}

impl Encoder {
    /// Eligibility for a chunk in the gateway's spread.
    fn light(&self) -> bool {
        self.in_flight < 2
            && self
                .limit
                .is_none_or(|limit| self.in_flight < u32::from(limit))
    }
}

impl Row {
    /// Several prepared-input items form a spread. The first named encoder identifies the
    /// handoff for the pair.
    fn spreads(&self, request: &Request, encoders: &[u32]) -> bool {
        let named = encoders
            .first()
            .and_then(|&at| self.encoders.get(at as usize));
        let prepared = named.is_some_and(|of| of.handoff == Some(Form::PreparedInput));
        prepared && request.items.len() > 1
    }
}

impl Request {
    /// References require the encoder itself to process them.
    fn taken_by(&self, encoder: &Encoder) -> bool {
        (!self.references || encoder.references) && (!self.images || encoder.images)
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Answer {
    Placed {
        prefill: usize,
        decode: usize,
        /// The encoders the request's items were offered, by index.
        offered: Vec<u32>,
        /// Placement keys may represent individual items, spread chunks or the entire request.
        keys: Vec<String>,
        /// Each key's encoder, by index.
        encoders: Vec<u32>,
        /// Recorded key positions for prepared-input ring placements.
        #[serde(default)]
        places: Vec<u64>,
        /// Offered encoders in walk order from each recorded position.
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
    /// Sticky assignment uses the same spelling in gateway settings and the spec.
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

fn handoff(form: Option<Form>) -> EncodeHandoff {
    match form {
        Some(Form::Push) => EncodeHandoff::Push,
        Some(Form::Rendezvous) => EncodeHandoff::Rendezvous,
        Some(Form::PreparedInput) => EncodeHandoff::PreparedInput,
        None => EncodeHandoff::None,
    }
}

/// The gateway derives both handoffs from runtime, but rows record forms only on
/// encoders. Those sharing a prefill's runtime must agree so it has one form.
/// Return encoder offers first, then prefill offers, each in row order.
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

/// For recorded forms with recognized runtime names, discovery must infer the form
/// without labels. This check needs the sheet's real names, unlike the inline tokens.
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
                // For a spread, restrict the offer to light encoders only if any qualify.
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

/// Both sides of the pair use this policy, as do encoders off the ring.
const FEWEST: &str = "power_of_two:least_requests";

/// Use count-first to replay least requests on each applicable side of the EPD plan.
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

fn address(list: &str, at: usize) -> String {
    format!("http://{list}-{at}:8000")
}

/// Readiness, in-flight count and any registered running limit belong on the object.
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

fn takes_images(vision: bool) -> FixedFacts {
    let mut said = FixedFacts::default();
    said.vision = vision;
    said
}

/// The replay host imposes no pair admission limits.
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

/// Lists, fixed facts and cells share the order prefill, decode, encode.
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
        // The gateway checks registered decode image support only for pushing runtimes.
        let said = [
            row.prefills.iter().map(|_| takes_images(false)).collect(),
            (row.decodes.iter())
                .map(|w| takes_images(w.images || !pushes(&w.runtime)))
                .collect(),
            (row.encoders.iter())
                .map(|w| takes_images(w.images))
                .collect(),
        ];
        // Partner classes need sorted, distinct decode positions.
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

    fn lent(&self, list: usize) -> LentList<'_> {
        let mut lent = LentList::of(&self.lists[list], &self.cells[list]);
        lent.facts = Some(&self.said[list]);
        lent
    }
}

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

/// Pair refusals share the name `placement` outside the named stage cases.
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

/// Synthetic walk for an answer without a recorded walk. Equal keys share a position.
/// Put the recorded encoder first, then the others in list order. This tests selection
/// of the first offered encoder from the item's own key. The gateway's actual walk
/// order cannot be inferred from that answer.
#[derive(Debug)]
struct ByAnswer<'a> {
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

/// Prepared-input answers can supply actual positions and walks over offered encoders.
/// The policy skips encoders at their load bound, so the first reached need not win.
#[derive(Debug)]
struct ByWalk<'a> {
    keys: &'a [String],
    places: &'a [u64],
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

/// `offers` follows encoder order. For placed keys the lent replay uses `ByWalk`
/// when recorded, otherwise `ByAnswer`.
fn decided(row: &Row, classes: &EncodeClasses, offers: &[EncodeOffer], lent: bool) -> Vec<String> {
    let Some(engine) = engine(row) else {
        return vec!["a policy this replay does not build".to_string()];
    };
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
    let now = Instant::now();
    let mut placed = EncodePlaced::new();
    let mut found = Vec::new();
    let answered = row.requests.iter().zip(&row.outcome.sequence);
    for (at, (request, answer)) in answered.enumerate() {
        let keys: Vec<Identity<'_>> = (request.items.iter())
            .map(|item| Identity::plain(item))
            .collect();
        // Callers must agree on the combined digest. Its value is otherwise arbitrary.
        let digest = Identity::hashed(fingerprint(request.items.concat().as_bytes()));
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
        // The prefill request has no wire constraint and sends its decode with it.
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
                // Each chunk's key must be the first item of the corresponding run.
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

const HEADER: &str = "x-smg-routing-key";

/// Use the recorded assignment and three policies with the sticky override enabled.
/// No load limits; other settings keep their defaults. These requests ignore the recorder's main policy.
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
        ..super::sticky_override::replay_settings()
    };
    settings.policy_document().map_err(|err| err.to_string())
}

/// Sticky rows use `InProcess::place`. In the lent replay the request supplies
/// `ByAnswer` for placed keys. Report both sides sent before ending either.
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
            // With the engine's ring, each item key must keep its first encoder across the row
            // even when the routing header changes.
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

/// Examples of each form use one order-preserving renaming of runtimes, as the copied
/// row check requires. The encode rule compares runtime names only for equality.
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
