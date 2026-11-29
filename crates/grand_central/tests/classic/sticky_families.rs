//! The classic rows of one key that comes as a single request, as a token
//! count and as a pair under the sticky routing-key override: a pool of
//! single workers, a prefill pool and a decode pool of two models, the main
//! policy, the policy each side runs under, the sticky map's assignment,
//! and a list of steps. A step is a single request, a token count, a pair,
//! a worker of a pool that stops or starts being routable, the requests a
//! pool's workers hold, or the requests of one key in flight on them. A
//! request states the key its header carries, the key of its own id and
//! its model. Each request is answered by the worker or the pair it was
//! placed on, and a drawn row counts how often each single worker took its
//! last request.
//!
//! A gateway of many routers holds the three pools under one registry and
//! one sticky map (`create_igw_routers` in
//! `model_gateway/src/routers/factory.rs`). The map tags a key by its
//! model and its role, single, prefill or decode (`select_sticky` in
//! `model_gateway/src/policies/registry.rs`), so one key holds three pins
//! apart. A token count is a single request placed among the prefill
//! workers (`route_messages_count_tokens` in
//! `model_gateway/src/routers/http/pd_router.rs`): it reads the pin a
//! single request reads, over another pool. The count a cap reads is the
//! worker's own count of the key's text, whatever the role of the requests
//! that hold it.
//!
//! The replay places each request through the one call of a host in
//! process ([`InProcess::place`]), under the engine of the document a
//! gateway's routing settings give for the row
//! ([`RoutingSettings::policy_document`]): a gateway of many routers with
//! the row's main policy and its two side policies, and the override on
//! with the row's assignment. That document binds the pair and, behind
//! it, every other request, each under the override's rule. A single
//! request is placed over the list of single workers, a token count over
//! the prefill list lent as one list, and a pair over the two lists. A
//! row's workers are worker objects, and a step writes the object itself:
//! its status, its requests, and its requests of one key under the key's
//! text, which is the count a host's own guard keeps. A placement is told
//! sent and then ended, as its host tells it: a decision claims a pin for
//! a key that has none, and its dispatch writes it.

use std::sync::Arc;

use serde::Deserialize;
use smg_grand_central::{
    document::{
        AppliedSpec, Assignment, LoadMetricSetting, ModeSettings, PolicySettings, PolicySpec,
        RoutingKeyOverrideSettings, RoutingSettings,
    },
    engine::{
        HeaderRead, InProcess, LentList, ListCell, PairAdmission, PairLists, PartnerClasses,
        PlaceRequest, WorkerLists,
    },
    tracking::{Outcome as Ended, Side as Sent, TransportClass},
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{HealthCheckConfig, WorkerModels, WorkerStatus, WorkerType},
    UNKNOWN_MODEL_ID,
};

use crate::{same_shares, shares};

/// What a sheet's head names these rows.
pub const POLICY: &str = "sticky-families";

/// The model every worker of a row serves. A request names its own.
const MODEL: &str = "m";

/// The second model a row's workers serve, as the recorder's do.
const OTHER: &str = "n";

/// The header a request's routing key travels in.
const HEADER: &str = "x-smg-routing-key";

/// What a request answers where a worker of its list does not serve its
/// model. The gateway's own lookup gives a named model the workers that
/// serve it alone, and the replay lends a row's lists whole. A request
/// that names no model is none of the replay's: the gateway looks its
/// workers up by rules of its own, and no row of the sheet asks for it.
const UNSERVED: &str = "a request of a model that a worker of its list does not serve";

/// The draws a replay makes of a drawn row: not the sheet's `draws`, which
/// counts the recording's and is a hundred times this ([`replayed`]).
const REPLAY_DRAWS: u32 = 6_000;

/// The policy that takes the fewest requests in flight, with no draw and no
/// state, in the gateway's spelling.
const FEWEST: &str = "power_of_two:least_requests";

/// What the router holds of a worker besides its requests, at a row's
/// start.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum State {
    /// Ready and under its overload thresholds.
    Free,
    /// Not ready.
    Down,
}

/// One worker of a row.
#[derive(Clone, Debug, Deserialize)]
struct Member {
    in_flight: u32,
    state: State,
    transport: Option<String>,
}

/// A pool of the row.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Pool {
    Single,
    Prefill,
    Decode,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Step {
    /// One single request, placed among the single workers: the routing
    /// key its header carries, the key of its own id, and its model.
    Single {
        key: Option<String>,
        #[serde(default)]
        id: Option<String>,
        model: String,
    },
    /// One token count, a single request placed among the prefill
    /// workers: the routing key its header carries, and its model.
    Count { key: Option<String>, model: String },
    /// One pair: its key, the key of its own id, and its model.
    Pair {
        key: Option<String>,
        #[serde(default)]
        id: Option<String>,
        model: String,
    },
    /// A worker of a pool stops being routable.
    Down(Pool, usize),
    /// The worker is routable again.
    Up(Pool, usize),
    /// The requests the router holds on each worker of a pool, from here
    /// on.
    Loads(Pool, Vec<u32>),
    /// The requests of one routing key in flight on each worker of a pool,
    /// from here on: the count the rule's cap reads.
    Held {
        key: String,
        pool: Pool,
        on: Vec<u32>,
    },
}

/// Where one request went: a single request or a token count to a worker,
/// by its place in the pool it was placed among, and a pair to the
/// prefill's place and the decode's.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Went {
    Worker(usize),
    Pair(usize, usize),
}

/// What a row recorded: where each request went, in order, or how often
/// each single worker took a drawn row's last request.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Outcome {
    Sequence(Vec<Went>),
    Counts { draws: u32, workers: Vec<u32> },
}

/// What this crate answers a row, in the form its outcome was recorded in.
#[derive(Debug)]
enum Replayed {
    Sequence(Vec<Went>),
    Counts(Vec<u32>),
}

#[derive(Debug, Deserialize)]
struct Row {
    name: String,
    /// The main policy: it places a single request and a token count.
    policy: String,
    prefill_policy: String,
    decode_policy: String,
    /// The sticky map's assignment, in the spelling the gateway's
    /// configuration and this crate's document share.
    assignment: Assignment,
    singles: Vec<Member>,
    prefills: Vec<Member>,
    decodes: Vec<Member>,
    steps: Vec<Step>,
    outcome: Outcome,
}

#[derive(Deserialize)]
struct Sheet {
    rows: Vec<Row>,
}

/// The document a gateway's routing settings give for the row: a gateway
/// of many routers with the row's main policy, each side's policy, the
/// override on under the row's assignment, and every other setting at its
/// default. Or the settings' refusal, in its own words.
fn spec(row: &Row) -> Result<PolicySpec, String> {
    let named = |policy: &str| match policy {
        FEWEST => Ok(PolicySettings::PowerOfTwo {
            load_metric: LoadMetricSetting::LeastRequests,
        }),
        "random" => Ok(PolicySettings::Random),
        other => Err(format!("a policy this replay does not build: {other}")),
    };
    let settings = RoutingSettings {
        policy: named(&row.policy)?,
        mode: ModeSettings::PrefillDecode {
            prefill_policy: Some(named(&row.prefill_policy)?),
            decode_policy: Some(named(&row.decode_policy)?),
        },
        enable_igw: true,
        routing_key_override: RoutingKeyOverrideSettings {
            enabled: true,
            headers: vec![HEADER.into()],
            eviction_interval_secs: 60,
            max_idle_secs: 14_400,
            assignment_mode: row.assignment,
        },
        ..RoutingSettings::default()
    };
    settings.policy_document().map_err(|err| err.to_string())
}

/// A host with no admission of its own: every prefill has capacity and
/// every decode a room.
#[derive(Debug)]
struct Open;

impl PairAdmission for Open {
    fn has_capacity(&self, _prefill: usize) -> bool {
        true
    }

    fn has_room(&self, _decode: usize) -> bool {
        true
    }
}

/// A row's three lists of worker objects in the row's starting state, with
/// the pair classes of the two sides' transports, under the row's engine.
struct Bed<'r> {
    engine: &'static InProcess,
    singles: Arc<[Arc<dyn Worker>]>,
    prefills: Arc<[Arc<dyn Worker>]>,
    decodes: Arc<[Arc<dyn Worker>]>,
    classes: PartnerClasses,
    /// The cell its host keeps beside each list: the single workers', the
    /// prefills' and the decodes'.
    cells: [ListCell; 3],
    /// What separates this run's keys from another run's under the one
    /// engine: nothing for a sequence row, the draw's number for a drawn
    /// one.
    run: &'r str,
}

/// One worker object of a row's list, in the row's state, with the requests
/// the router holds on it as its object's own count. It serves the sheet's
/// two models, as the recorder's workers do.
fn object(pool: &str, at: usize, role: WorkerType, member: &Member) -> Arc<dyn Worker> {
    let object = <BasicWorkerBuilder>::new(format!("http://{pool}-{at}:8000"))
        .worker_type(role)
        .models(WorkerModels::Multi(vec![
            ModelCard::new(MODEL),
            ModelCard::new(OTHER),
        ]))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        })
        .build();
    object.set_status(match member.state {
        State::Down => WorkerStatus::NotReady,
        State::Free => WorkerStatus::Ready,
    });
    for _ in 0..member.in_flight {
        object.increment_load();
    }
    Arc::new(object)
}

impl<'r> Bed<'r> {
    fn new(row: &Row, engine: &'static InProcess, run: &'r str) -> Self {
        let list = |pool: &str, role: WorkerType, members: &[Member]| -> Arc<[Arc<dyn Worker>]> {
            (members.iter().enumerate())
                .map(|(at, member)| object(pool, at, role, member))
                .collect()
        };
        // Each prefill's partners as places of the decode list, ascending.
        let pairs =
            |prefill: &Member, decode: &Member| match (&prefill.transport, &decode.transport) {
                (Some(ours), Some(theirs)) => ours == theirs,
                _ => true,
            };
        let partners: Vec<Vec<u32>> = (row.prefills.iter())
            .map(|prefill| {
                (0u32..)
                    .zip(&row.decodes)
                    .filter(|(_, decode)| pairs(prefill, decode))
                    .map(|(place, _)| place)
                    .collect()
            })
            .collect();
        Self {
            engine,
            singles: list("single", WorkerType::Regular, &row.singles),
            prefills: list("prefill", WorkerType::Prefill, &row.prefills),
            decodes: list("decode", WorkerType::Decode, &row.decodes),
            classes: PartnerClasses::number(row.decodes.len(), partners.iter().map(Vec::as_slice)),
            cells: [
                ListCell::default(),
                ListCell::default(),
                ListCell::default(),
            ],
            run,
        }
    }

    /// A key of the row as this run states it.
    fn key(&self, key: &str) -> String {
        format!("{key}{}", self.run)
    }

    /// The list of a pool with the cell its host keeps beside it.
    fn list(&self, pool: Pool) -> (&Arc<[Arc<dyn Worker>]>, &ListCell) {
        let [single, prefill, decode] = &self.cells;
        match pool {
            Pool::Single => (&self.singles, single),
            Pool::Prefill => (&self.prefills, prefill),
            Pool::Decode => (&self.decodes, decode),
        }
    }

    /// One single request placed over the list of `among` through the one
    /// call, sent and ended, as a host commits it: the worker's place in
    /// that list.
    fn alone(
        &self,
        among: Pool,
        key: Option<&str>,
        id: Option<&str>,
        model: &str,
    ) -> Result<Went, &'static str> {
        let (workers, cell) = self.list(among);
        if !workers.iter().all(|worker| worker.supports_model(model)) {
            return Err(UNSERVED);
        }
        let (key, id) = (key.map(|key| self.key(key)), id.map(|id| self.key(id)));
        let keyed;
        let headers: &dyn HeaderRead = match &key {
            Some(key) => {
                keyed = [(HEADER, key.as_str())];
                &keyed
            }
            None => &(),
        };
        let lent = LentList::of(workers, cell);
        let mut request = PlaceRequest::of(model, WorkerLists::Single(lent));
        request.headers = headers;
        request.request_id = id.as_deref();
        let Ok(mut placement) = self.engine.place(&request) else {
            return Err("a single request this crate places nowhere");
        };
        let at = (workers.iter()).position(|listed| Arc::ptr_eq(listed, &placement.worker));
        let at = at.ok_or("a placement names a worker of no list")?;
        placement.sent(Sent::Single);
        placement.ended(Sent::Single, Ended::reported(200, TransportClass::Ok));
        Ok(Went::Worker(at))
    }

    /// One pair placed through the one call and sent on both sides, as a
    /// host commits it: the pair it was placed on.
    fn pair(&self, key: Option<&str>, id: Option<&str>, model: &str) -> Result<Went, &'static str> {
        let (prefills, prefill_cell) = self.list(Pool::Prefill);
        let (decodes, decode_cell) = self.list(Pool::Decode);
        let mut sides = prefills.iter().chain(decodes.iter());
        if !sides.all(|worker| worker.supports_model(model)) {
            return Err(UNSERVED);
        }
        let lists = PairLists::of(
            LentList::of(prefills, prefill_cell),
            LentList::of(decodes, decode_cell),
            &self.classes,
            &Open,
        );
        let (key, id) = (key.map(|key| self.key(key)), id.map(|id| self.key(id)));
        let keyed;
        let headers: &dyn HeaderRead = match &key {
            Some(key) => {
                keyed = [(HEADER, key.as_str())];
                &keyed
            }
            None => &(),
        };
        let mut request = PlaceRequest::of(model, WorkerLists::Pair(lists));
        request.headers = headers;
        request.request_id = id.as_deref();
        let Ok(mut placement) = self.engine.place(&request) else {
            return Err("a pair this crate places nowhere");
        };
        let at = |list: &[Arc<dyn Worker>], worker: &Arc<dyn Worker>| {
            let place = list.iter().position(|listed| Arc::ptr_eq(listed, worker));
            place.ok_or("a placement names a worker of no list")
        };
        let decode = placement.decode.as_ref().ok_or("a pair with no decode")?;
        let went = Went::Pair(at(prefills, &placement.worker)?, at(decodes, decode)?);
        for side in [Sent::Prefill, Sent::Decode] {
            placement.sent(side);
        }
        for side in [Sent::Prefill, Sent::Decode] {
            placement.ended(side, Ended::reported(200, TransportClass::Ok));
        }
        Ok(went)
    }

    /// One step of the row; a request answers where it was placed.
    fn step(&self, step: &Step) -> Result<Option<Went>, &'static str> {
        match step {
            Step::Single { key, id, model } => {
                let (key, id) = (key.as_deref(), id.as_deref());
                return self.alone(Pool::Single, key, id, model).map(Some);
            }
            // A token count's key travels in its header alone.
            Step::Count { key, model } => {
                return self
                    .alone(Pool::Prefill, key.as_deref(), None, model)
                    .map(Some);
            }
            Step::Pair { key, id, model } => {
                return self.pair(key.as_deref(), id.as_deref(), model).map(Some);
            }
            Step::Down(pool, at) => self.list(*pool).0[*at].set_status(WorkerStatus::NotReady),
            Step::Up(pool, at) => self.list(*pool).0[*at].set_status(WorkerStatus::Ready),
            Step::Loads(pool, loads) => {
                for (worker, &want) in self.list(*pool).0.iter().zip(loads) {
                    while worker.load() < want as usize {
                        worker.increment_load();
                    }
                    while worker.load() > want as usize {
                        worker.decrement_load();
                    }
                }
            }
            Step::Held { key, pool, on } => {
                let key = self.key(key);
                for (worker, &want) in self.list(*pool).0.iter().zip(on) {
                    while worker.routing_key_inflight(&key) < want as usize {
                        worker.increment_routing_key_load(&key);
                    }
                    while worker.routing_key_inflight(&key) > want as usize {
                        worker.decrement_routing_key_load(&key);
                    }
                }
            }
        }
        Ok(None)
    }
}

/// The row's steps run once over fresh lists: where each request went, in
/// order. `run` separates the keys of a drawn row's runs.
fn run(row: &Row, engine: &'static InProcess, run: &str) -> Result<Vec<Went>, &'static str> {
    let bed = Bed::new(row, engine, run);
    let mut answers = Vec::new();
    for step in &row.steps {
        answers.extend(bed.step(step)?);
    }
    Ok(answers)
}

/// The row replayed in the form its outcome was recorded in, under the
/// engine of `spec` as a host holds it: for the life of the process.
///
/// The gateway records each draw from a fresh sticky map. The engine keeps
/// its session table for its life, so every draw runs under the row's one
/// engine with keys of its own, the row's with the draw's number behind
/// them: no draw meets a pin of another.
///
/// A drawn row is recorded over a hundred times the draws its replay
/// makes, so one deviation of the recording is a tenth of a replay's. A
/// row recorded over fewer is refused.
fn replayed(row: &Row, spec: &PolicySpec) -> Result<Replayed, String> {
    let applied = AppliedSpec::validate(spec).map_err(|err| err.to_string())?;
    let engine: &'static InProcess = Box::leak(Box::new(InProcess::new(applied)));
    let Outcome::Counts { draws, workers } = &row.outcome else {
        return Ok(Replayed::Sequence(run(row, engine, "")?));
    };
    if *draws / 100 < REPLAY_DRAWS {
        return Err(format!(
            "a drawn row recorded over {draws} draws, fewer than 100 replays of {REPLAY_DRAWS}"
        ));
    }
    let mut counts = vec![0u32; workers.len()];
    for draw in 0..REPLAY_DRAWS {
        let answers = run(row, engine, &format!("-{draw}"))?;
        let Some(Went::Worker(at)) = answers.last() else {
            return Err("a drawn row ends with a single request".to_string());
        };
        let count = counts.get_mut(*at).ok_or("a worker of no recorded count")?;
        *count += 1;
    }
    Ok(Replayed::Counts(counts))
}

/// What separates this crate's answers from the recorded ones: a sequence
/// answer for answer, a drawn row share for share. Each side's shares are
/// of its own draws: the sheet's `draws` counts the recording's, and a
/// replay's are the sum of its counts.
fn differences(recorded: &Outcome, here: &Replayed) -> Vec<String> {
    match (recorded, here) {
        (Outcome::Sequence(recorded), Replayed::Sequence(here)) if recorded.len() == here.len() => {
            (recorded.iter().zip(here).enumerate())
                .filter(|(_, (recorded, here))| recorded != here)
                .map(|(at, (recorded, here))| {
                    format!("request {at}: recorded {recorded:?}, replayed {here:?}")
                })
                .collect()
        }
        (Outcome::Counts { draws, workers }, Replayed::Counts(here)) => {
            // Each recorded draw answered once. The sum is four times as
            // wide as a count: no list of counts a process holds wraps it.
            let answered: u128 = workers.iter().copied().map(u128::from).sum();
            if answered != u128::from(*draws) {
                return vec![format!(
                    "recorded {workers:?}: {answered} answers of {draws} draws"
                )];
            }
            let made: u32 = here.iter().sum();
            if same_shares(&shares(here, made), &shares(workers, *draws), made) {
                Vec::new()
            } else {
                vec![format!(
                    "recorded {workers:?} of {draws} draws, replayed {here:?} of {made}"
                )]
            }
        }
        (recorded, here) => vec![format!("recorded {recorded:?}, replayed {here:?}")],
    }
}

/// What of one row's outcome this crate does not replay: nothing when its
/// answers are the recorded ones. A row the settings write no document for
/// is a defect, in the refusal's own words.
fn replay(row: &Row) -> Vec<String> {
    let spec = match spec(row) {
        Ok(spec) => spec,
        Err(refusal) => return vec![format!("refused here: {refusal}")],
    };
    match replayed(row, &spec) {
        Ok(here) => differences(&row.outcome, &here),
        Err(refused) => vec![format!("refused here: {refused}")],
    }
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

/// The inline rows replay by themselves, so a run that reads no sheet
/// still replays a row of each form: a key's worker and its pair kept past
/// the loads, a key from a single request's id, a token count beside the
/// key's single request and apart from its pair's prefill, a prefill's one
/// count of the key, a prefill down, the map's own assignments, and a
/// drawn row.
#[test]
fn the_sticky_families_rows_replay_answer_for_answer() {
    let (rows, found) = replay_rows(INLINE, "inline");
    assert_eq!(rows, 9);
    assert_eq!(found, Vec::<String>::new());
}

/// A drawn row's replay makes [`REPLAY_DRAWS`] draws, whatever the sheet
/// recorded, and a row recorded over fewer than a hundred times as many is
/// a defect.
#[test]
fn a_drawn_families_row_is_replayed_over_a_hundredth_of_its_recorded_draws() {
    let sheet: Sheet = serde_json::from_str(INLINE).expect("the inline rows");
    let drawn = sheet.rows.iter().find_map(|row| match &row.outcome {
        Outcome::Counts { draws, .. } => Some((row, *draws)),
        Outcome::Sequence(_) => None,
    });
    let (row, recorded) = drawn.expect("a drawn row");
    assert_eq!(recorded, 100 * REPLAY_DRAWS);
    let spec = spec(row).expect("the row's document");
    let made: Option<u32> = match replayed(row, &spec) {
        Ok(Replayed::Counts(counts)) => Some(counts.iter().sum()),
        _ => None,
    };
    assert_eq!(made, Some(REPLAY_DRAWS));
    // The same row under a recording one draw short of a hundred replays.
    let stated = format!("\"draws\": {recorded}");
    let thin = INLINE.replace(&stated, &format!("\"draws\": {}", recorded - 1));
    assert_ne!(thin, INLINE);
    let (_, found) = replay_rows(&thin, "inline");
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("recorded over 599999 draws"), "{found:?}");
    // A recording that states one draw more than its counts answer is one
    // too.
    let more = INLINE.replace(&stated, &format!("\"draws\": {}", recorded + 1));
    let (_, found) = replay_rows(&more, "inline");
    assert_eq!(found.len(), 1, "{found:?}");
    assert!(found[0].contains("answers of 600001 draws"), "{found:?}");
    // So is one whose counts answer a draw more than it states, and one
    // whose counts a sum of their own width would wrap back to its draws.
    let counts = match &row.outcome {
        Outcome::Counts { workers, .. } => workers.clone(),
        Outcome::Sequence(_) => Vec::new(),
    };
    let here = Replayed::Counts(vec![1; counts.len()]);
    let mut over = counts.clone();
    over[0] += 1;
    let mut wide = counts;
    wide.extend([u32::MAX, 1]);
    for (workers, answers) in [(over, "600001 answers"), (wide, "4295567296 answers")] {
        let stated = Outcome::Counts {
            draws: recorded,
            workers,
        };
        let found = differences(&stated, &here);
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].contains(answers), "{found:?}");
    }
}

/// A row's lists are lent whole, so every worker of a request's list
/// serves its model: the gateway's own lookup gives a named model the
/// workers that serve it alone. A row that asks for a model its workers
/// do not serve is a defect, whatever the request: a single one, a token
/// count or a pair. So is a row that asks for the word the gateway gives a
/// request that names no model: the replay holds none of the gateway's
/// rules for it. The one row that holds the request is replayed, a row of
/// a sequence: no draw is made.
#[test]
fn a_families_row_that_asks_for_a_model_its_workers_do_not_serve_is_a_defect() {
    for asked in ["z", UNKNOWN_MODEL_ID] {
        let asks = |row: &Row| {
            row.steps.iter().any(|step| {
                matches!(
                    step,
                    Step::Single { model, .. } | Step::Count { model, .. } | Step::Pair { model, .. }
                        if model == asked
                )
            })
        };
        for kind in ["single", "count", "pair"] {
            let named = format!("{{\"{kind}\": {{\"key\": \"k1\", \"model\": \"m\"}}}}");
            let other = named.replace("\"m\"", &format!("\"{asked}\""));
            let text = INLINE.replacen(&named, &other, 1);
            let sheet: Sheet = serde_json::from_str(&text).expect("the inline rows");
            let rows: Vec<&Row> = sheet.rows.iter().filter(|row| asks(row)).collect();
            let what = format!("{kind} of {asked}");
            assert_eq!(rows.len(), 1, "{what}");
            let row = rows[0];
            assert!(matches!(row.outcome, Outcome::Sequence(_)), "{what}");
            let found = replay(row);
            let refused = found.iter().filter(|why| why.ends_with(UNSERVED)).count();
            assert_eq!((found.len(), refused), (1, 1), "{what}: {found:?}");
        }
    }
}

/// Rows copied from the recorded sheet, whole.
pub const INLINE: &str = r#"{
  "recorded_from": "670e901da5fa6592a748534ef9c52c40753ff733",
  "policy": "sticky-families",
  "rows": [
    {
      "name": "sticky-families-delegate-a-key-keeps-its-worker-and-its-pair-past-the-loads",
      "policy": "power_of_two:least_requests",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "singles": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"single": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}},
        {"loads": ["single", [0, 5, 2]]},
        {"loads": ["prefill", [0, 5, 2]]},
        {"loads": ["decode", [0, 5, 1]]},
        {"single": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}},
        {"single": {"key": "k2", "model": "m"}},
        {"pair": {"key": "k2", "model": "m"}},
        {"single": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"worker": 1}, {"pair": [1, 1]}, {"worker": 1}, {"pair": [1, 1]}, {"worker": 0}, {"pair": [0, 0]}, {"worker": 1}, {"pair": [1, 1]}]}
    },
    {
      "name": "sticky-families-a-key-from-a-single-requests-id-pins-as-a-headers-does-and-behind-it",
      "policy": "power_of_two:least_requests",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "singles": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"single": {"key": "k1", "model": "m"}},
        {"loads": ["single", [0, 5, 2]]},
        {"single": {"key": null, "id": "k2", "model": "m"}},
        {"loads": ["single", [9, 9, 0]]},
        {"single": {"key": null, "id": "k1", "model": "m"}},
        {"single": {"key": "k1", "id": "k2", "model": "m"}},
        {"single": {"key": "k3", "id": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"worker": 1}, {"worker": 0}, {"worker": 1}, {"worker": 1}, {"worker": 2}]}
    },
    {
      "name": "sticky-families-delegate-a-token-count-pins-beside-the-keys-single-request",
      "policy": "power_of_two:least_requests",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "singles": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"single": {"key": "k1", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}},
        {"loads": ["single", [0, 5, 2]]},
        {"loads": ["prefill", [0, 5, 2]]},
        {"single": {"key": "k1", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}},
        {"count": {"key": "k2", "model": "m"}},
        {"single": {"key": "k2", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}},
        {"single": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"worker": 1}, {"worker": 1}, {"worker": 1}, {"worker": 1}, {"worker": 0}, {"worker": 0}, {"worker": 1}, {"worker": 1}]}
    },
    {
      "name": "sticky-families-a-token-count-and-a-pairs-prefill-pin-apart-on-one-pool",
      "policy": "power_of_two:least_requests",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "singles": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pair": {"key": "k1", "model": "m"}},
        {"loads": ["prefill", [0, 5, 2]]},
        {"count": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}},
        {"loads": ["prefill", [9, 9, 0]]},
        {"count": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"worker": 0}, {"pair": [1, 1]}, {"worker": 0}, {"pair": [1, 1]}]}
    },
    {
      "name": "sticky-families-a-prefills-count-of-the-key-is-one-for-a-token-count-and-a-pair",
      "policy": "power_of_two:least_requests",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "singles": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "steps": [
        {"pair": {"key": "k1", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "pool": "prefill", "on": [0, 2, 0]}},
        {"loads": ["prefill", [0, 3, 2]]},
        {"count": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}},
        {"held": {"key": "k1", "pool": "prefill", "on": [0, 0, 0]}},
        {"loads": ["prefill", [9, 0, 9]]},
        {"count": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"pair": [1, 1]}, {"worker": 1}, {"worker": 0}, {"pair": [0, 1]}, {"worker": 0}, {"pair": [0, 1]}]}
    },
    {
      "name": "sticky-families-delegate-a-prefill-down-moves-the-pairs-prefill-and-the-token-count",
      "policy": "power_of_two:least_requests",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "delegate",
      "singles": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "steps": [
        {"single": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}},
        {"down": ["prefill", 1]},
        {"pair": {"key": "k1", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}},
        {"single": {"key": "k1", "model": "m"}},
        {"up": ["prefill", 1]},
        {"pair": {"key": "k1", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"worker": 1}, {"pair": [1, 1]}, {"worker": 1}, {"pair": [0, 1]}, {"worker": 0}, {"worker": 1}, {"pair": [0, 1]}, {"worker": 0}]}
    },
    {
      "name": "sticky-families-min-load-a-single-worker-down-lends-the-key-another-until-it-is-back",
      "policy": "random",
      "prefill_policy": "random",
      "decode_policy": "random",
      "assignment": "min_load",
      "singles": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "steps": [
        {"single": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}},
        {"down": ["single", 1]},
        {"single": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}},
        {"up": ["single", 1]},
        {"single": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"worker": 1}, {"pair": [1, 1]}, {"worker": 0}, {"pair": [1, 1]}, {"worker": 1}, {"pair": [1, 1]}]}
    },
    {
      "name": "sticky-families-min-group-a-new-key-takes-each-pools-fewest-keys",
      "policy": "random",
      "prefill_policy": "random",
      "decode_policy": "random",
      "assignment": "min_group",
      "singles": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 5, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 5, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 5, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null}
      ],
      "steps": [
        {"held": {"key": "x1", "pool": "single", "on": [1, 0, 1]}},
        {"held": {"key": "x2", "pool": "single", "on": [1, 0, 0]}},
        {"held": {"key": "x1", "pool": "prefill", "on": [1, 0, 1]}},
        {"held": {"key": "x2", "pool": "prefill", "on": [0, 0, 1]}},
        {"held": {"key": "x1", "pool": "decode", "on": [1, 1, 0]}},
        {"held": {"key": "x2", "pool": "decode", "on": [0, 1, 0]}},
        {"single": {"key": "k1", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}},
        {"single": {"key": "k1", "model": "m"}},
        {"count": {"key": "k1", "model": "m"}},
        {"pair": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"sequence": [{"worker": 1}, {"worker": 1}, {"pair": [1, 2]}, {"worker": 1}, {"worker": 1}, {"pair": [1, 2]}]}
    },
    {
      "name": "sticky-families-random-a-keys-single-request-is-drawn-beside-its-pair",
      "policy": "power_of_two:least_requests",
      "prefill_policy": "power_of_two:least_requests",
      "decode_policy": "power_of_two:least_requests",
      "assignment": "random",
      "singles": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "prefills": [
        {"in_flight": 3, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null},
        {"in_flight": 2, "state": "free", "transport": null}
      ],
      "decodes": [
        {"in_flight": 2, "state": "free", "transport": null},
        {"in_flight": 0, "state": "free", "transport": null},
        {"in_flight": 1, "state": "free", "transport": null}
      ],
      "steps": [
        {"pair": {"key": "k1", "model": "m"}},
        {"single": {"key": "k1", "model": "m"}}
      ],
      "outcome": {"counts": {"draws": 600000, "workers": [199561, 200171, 200268]}}
    }
  ]
}"#;
