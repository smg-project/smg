//! Replay hard demands over the full worker list, even for a retry tied to one wire.
//! As in the recorder, sample round-robin placements and compare the set of positions,
//! ignoring frequency. Refusals compare status and code, excluding message and retry hint.
//! Each sheet maps its own shed stages and delegates other sheds to `pool_refusal`.

use std::{collections::BTreeSet, sync::Arc, time::Instant};

use serde::{de::DeserializeOwned, Deserialize};
use smg_grand_central::{
    document::{AppliedSpec, BindingSpec, OverloadSpec, PolicySpec, ProfileNames},
    engine::{
        Constraints, Decides, Decision, DemandFacts, Demands, FixedFacts, InProcess, LendsLists,
        LentList, ListCell, PlaceRequest, Request, RequestFacts, RequestMaker, ShedReason,
        Unplaced, WireModes, WorkerId, WorkerLists,
    },
    store::GatewayId,
};
use smg_worker::{
    identity::{basic::Worker, builder::BasicWorkerBuilder},
    model_card::ModelCard,
    worker::{ConnectionMode, HealthCheckConfig, WorkerStatus},
};

const MODEL: &str = "m";

/// Match the recorder's rounds per worker. Count an empty pool as one for sampling.
const ROUNDS: usize = 16;

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// Ready and under its thresholds.
    Free,
    /// Ready and over its thresholds.
    Over,
    /// Not ready.
    Down,
}

/// The wire a retry's retained plan was built for.
#[derive(Debug, Deserialize)]
pub struct Wire {
    pub runtime: String,
    pub transport: String,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
pub struct Refusal {
    status: u16,
    code: String,
}

impl Refusal {
    pub fn of(status: u16, code: &str) -> Self {
        Self {
            status,
            code: code.to_string(),
        }
    }
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Answer {
    Placed(BTreeSet<usize>),
    Refused(Refusal),
}

pub fn wire_of(transport: &str) -> Result<WireModes, String> {
    match transport {
        "grpc" => Ok(WireModes::GRPC),
        "zmq" => Ok(WireModes::ZMQ),
        other => Err(format!("no wire is named {other}")),
    }
}

/// One local number per runtime spelling. Zero means no runtime.
#[derive(Default)]
pub struct Runtimes(Vec<String>);

impl Runtimes {
    pub fn number(&mut self, spelling: &str) -> u32 {
        let known = self.0.iter().position(|known| known == spelling);
        let at = known.unwrap_or_else(|| {
            self.0.push(spelling.to_string());
            self.0.len() - 1
        });
        u32::try_from(at + 1).unwrap_or(u32::MAX)
    }

    /// A first attempt has no wire constraint.
    pub fn stays_on(&mut self, wire: Option<&Wire>) -> Result<(WireModes, u32), String> {
        match wire {
            None => Ok((WireModes::NONE, 0)),
            Some(wire) => Ok((wire_of(&wire.transport)?, self.number(&wire.runtime))),
        }
    }
}

/// For sheds outside the sheet's demands, saturation takes precedence. Otherwise the
/// gateway treats a retry with no worker on its wire like a model with no workers.
pub fn pool_refusal(reason: ShedReason, emptied_by: &str) -> Refusal {
    match (reason, emptied_by) {
        (ShedReason::Saturated, _) => Refusal::of(503, "worker_overload_protection_shed"),
        (_, "none" | "wires") => Refusal::of(404, "model_not_found"),
        _ => Refusal::of(503, "no_available_workers"),
    }
}

pub struct Pooled {
    pub wire_modes: WireModes,
    pub state: State,
    /// Whether it takes images: its record's own bit.
    pub vision: bool,
    pub facts: DemandFacts,
}

/// `InProcess::place` borrows the engine for the life of the process. A decision-only
/// bed owns its engine.
enum Kept {
    Own(Box<InProcess>),
    Standing(&'static InProcess),
}

impl Kept {
    fn get(&self) -> &InProcess {
        match self {
            Self::Own(engine) => engine,
            Self::Standing(engine) => engine,
        }
    }
}

/// Keep one list cell and one set of fixed facts per worker list, with facts in list order.
pub struct Bed {
    engine: Kept,
    list: Arc<[Arc<dyn Worker>]>,
    facts: Vec<FixedFacts>,
    cell: ListCell,
    now: Instant,
    seed: u64,
}

struct Asked<'a> {
    request: Request<'a>,
    lent: LentList<'a>,
}

impl RequestMaker for Asked<'_> {
    fn model(&self) -> &str {
        self.request.facts.model
    }

    fn make<'w>(&'w self, _: &'w AppliedSpec) -> Request<'w> {
        self.request
    }
}

impl LendsLists for Asked<'_> {
    fn workers(&self) -> WorkerLists<'_> {
        WorkerLists::Single(self.lent)
    }
}

/// The one wire `wires` names, as a worker object dials one.
pub fn dialed(wires: WireModes) -> Result<ConnectionMode, String> {
    match wires {
        WireModes::HTTP => Ok(ConnectionMode::Http),
        WireModes::GRPC => Ok(ConnectionMode::Grpc),
        WireModes::ZMQ => Ok(ConnectionMode::Zmq),
        other => Err(format!("one wire is dialed, not {other:?}")),
    }
}

/// Worker facts and retry demands must use the same number for each runtime and transport
/// pair. An absent runtime stays zero on every transport.
fn on_wire(runtime: u32, wire: ConnectionMode) -> u32 {
    let transport = match wire {
        ConnectionMode::Http => 0,
        ConnectionMode::Grpc => 1,
        ConnectionMode::Zmq => 2,
    };
    if runtime == 0 {
        0
    } else {
        runtime.saturating_mul(3).saturating_add(transport)
    }
}

fn object(place: usize, worker: &Pooled) -> Result<Arc<dyn Worker>, String> {
    let built = <BasicWorkerBuilder>::new(format!("http://w{place}:8000"))
        .connection_mode(dialed(worker.wire_modes)?)
        .model(ModelCard::new(MODEL))
        .health_config(HealthCheckConfig {
            disable_health_check: true,
            ..HealthCheckConfig::default()
        });
    let object = built.build();
    object.set_status(match worker.state {
        State::Down => WorkerStatus::NotReady,
        State::Free | State::Over => WorkerStatus::Ready,
    });
    if worker.state == State::Over {
        object.set_overloaded(true);
    }
    Ok(Arc::new(object))
}

impl Bed {
    /// Enable `shed` to refuse a pool when every eligible worker exceeds its thresholds.
    pub fn new(shed: bool, workers: &[Pooled]) -> Result<Self, String> {
        Self::made(shed, workers, false)
    }

    /// Use this constructor for `answer_by_rule`.
    pub fn standing(shed: bool, workers: &[Pooled]) -> Result<Self, String> {
        Self::made(shed, workers, true)
    }

    fn made(shed: bool, workers: &[Pooled], standing: bool) -> Result<Self, String> {
        let mut document = PolicySpec::preset("round_robin").map_err(|err| err.to_string())?;
        document.generation = 1;
        let profile = document.profiles.keys().next().cloned();
        let mut binding = BindingSpec::default();
        binding.profile = Some(ProfileNames::One(profile.ok_or("the preset's profile")?));
        binding.overload = Some({
            let mut overload = OverloadSpec::default();
            overload.shed_when_all_vetoed = shed;
            overload
        });
        document.bindings = vec![binding];
        let applied = AppliedSpec::validate(&document).map_err(|err| err.to_string())?;
        let engine = Box::new(InProcess::new(applied));
        let objects: Result<Vec<_>, String> = (0..)
            .zip(workers)
            .map(|(place, worker)| object(place, worker))
            .collect();
        let list: Arc<[Arc<dyn Worker>]> = objects?.into();
        let stated = |(worker, object): (&Pooled, &Arc<dyn Worker>)| {
            let mut facts = FixedFacts::default();
            facts.vision = worker.vision;
            facts.demands = worker.facts;
            facts.demands.runtime = on_wire(worker.facts.runtime, *object.connection_mode());
            facts
        };
        let facts = workers.iter().zip(list.iter()).map(stated).collect();
        Ok(Self {
            // Leak only after all fallible setup so a failed build drops the engine.
            engine: if standing {
                Kept::Standing(Box::leak(engine))
            } else {
                Kept::Own(engine)
            },
            list,
            facts,
            cell: ListCell::default(),
            now: Instant::now(),
            seed: 0,
        })
    }

    /// A retry must supply both runtime and transport. Their combined demand alone restricts
    /// the retry to its wire, so the host can lend the entire list without a wire filter.
    fn stated(mut constraints: Constraints<'_>) -> Result<Constraints<'_>, String> {
        match (
            constraints.demands.runtime,
            constraints.wire_modes.is_empty(),
        ) {
            (0, true) => {}
            (0, false) => return Err("a transport stated with no runtime".to_string()),
            (_, true) => return Err("a runtime stated with no transport".to_string()),
            (runtime, false) => {
                let wire = dialed(constraints.wire_modes)?;
                constraints.demands.runtime = on_wire(runtime, wire);
                constraints.wire_modes = WireModes::NONE;
            }
        }
        Ok(constraints)
    }

    /// Return a refusal on an initial shed. A shed after a pick is a replay error.
    pub fn answer(
        &mut self,
        constraints: Constraints<'_>,
        refusal: impl Fn(ShedReason, &str) -> Refusal,
    ) -> Result<Answer, String> {
        let constraints = Self::stated(constraints)?;
        let mut placed = BTreeSet::new();
        for _ in 0..ROUNDS * self.list.len().max(1) {
            self.seed += 1;
            let id = self.seed.to_le_bytes();
            let asked = Asked {
                request: {
                    let mut request = Request::of(&id, {
                        let mut facts = RequestFacts::default();
                        facts.model = MODEL;
                        facts.seed = self.seed;
                        facts
                    });
                    request.constraints = constraints;
                    request
                },
                lent: {
                    let mut lent = LentList::of(&self.list, &self.cell);
                    lent.facts = Some(&self.facts);
                    lent
                },
            };
            // A maker that says no request plain is answered whole.
            let engine = self.engine.get();
            let decided = engine.decide_under(GatewayId::LOCAL, &asked, self.now);
            let decided = decided.map_err(|refused| format!("no decision: {refused:?}"))?;
            let (decided, _) = decided.whole().ok_or("a place alone")?;
            match decided.decision {
                Decision::Pick(pick) => {
                    let target = pick.targets.first().ok_or("a pick that names no worker")?;
                    let place = target.position as usize;
                    // The target's position and worker id must identify the same object.
                    let object = self.list.get(place).ok_or("a worker of no place")?;
                    if target.id != WorkerId::from_address(object.url()) {
                        return Err(format!("place {place} under another worker's id"));
                    }
                    placed.insert(place);
                }
                Decision::Shed(shed) if placed.is_empty() => {
                    return Ok(Answer::Refused(refusal(shed.reason, shed.emptied_by)));
                }
                Decision::Shed(shed) => {
                    return Err(format!(
                        "shed under {} after its workers took it",
                        shed.emptied_by
                    ));
                }
                Decision::Queue(_) => return Err("a queue ticket".to_string()),
            }
        }
        Ok(Answer::Placed(placed))
    }

    /// Use a standing bed with ready workers under their thresholds, as in the recordings.
    /// The gateway checks hints before worker state and reports a hint mismatch itself.
    /// The engine may instead name the worker state in a shed.
    ///
    /// Supply one `takes` value per worker in list order. The engine has no fact for this
    /// host rule. Retries follow `Self::stated`. With round robin, `InProcess::place` checks
    /// the rule on every worker before deciding. The rule must check both `takes` and the
    /// demands. Pass the demands separately too. If they exclude everyone, the shed names
    /// the demand regardless of the rule. Otherwise the engine chooses among workers the
    /// rule accepts or names the rule in a shed if it accepts none.
    pub fn answer_by_rule(
        &self,
        demands: Demands,
        wires: WireModes,
        takes: &[bool],
        refusal: impl Fn(ShedReason, &str) -> Refusal,
    ) -> Result<Answer, String> {
        let Kept::Standing(engine) = self.engine else {
            return Err("a request by rule on a bed whose engine does not stand".to_string());
        };
        if takes.len() != self.list.len() {
            return Err(format!(
                "a rule of length {} on a list of length {}",
                takes.len(),
                self.list.len()
            ));
        }
        let mut constraints = Constraints::default();
        constraints.wire_modes = wires;
        constraints.demands = demands;
        let demands = Self::stated(constraints)?.demands;
        let rule = |worker: &dyn Worker| {
            let place = self.list.iter().position(|own| own.url() == worker.url());
            place.is_some_and(|place| {
                let facts = &self.facts[place];
                takes[place] && demands.met_by(facts.vision, facts.demands)
            })
        };
        let mut placed = BTreeSet::new();
        for _ in 0..ROUNDS * self.list.len().max(1) {
            let mut lent = LentList::of(&self.list, &self.cell);
            lent.facts = Some(&self.facts);
            let mut request = PlaceRequest::of(MODEL, WorkerLists::Single(lent));
            request.demands = demands;
            request.admits = Some(&rule);
            // Drop each placement unsent so the next sees the recorded state.
            match engine.place(&request) {
                Ok(placement) => {
                    let named = |own: &Arc<dyn Worker>| Arc::ptr_eq(own, &placement.worker);
                    let place = self.list.iter().position(named);
                    placed.insert(place.ok_or("a worker of no place")?);
                }
                Err(Unplaced::Shed {
                    reason, emptied_by, ..
                }) if placed.is_empty() => {
                    return Ok(Answer::Refused(refusal(reason, emptied_by)));
                }
                Err(unplaced) => return Err(format!("no worker: {unplaced:?}")),
            }
        }
        Ok(Answer::Placed(placed))
    }
}

/// Replay must return answers in recorded request order.
pub trait Replayed {
    fn name(&self) -> &str;
    fn recorded(&self) -> &[Answer];
    fn replay(&self) -> Result<Vec<Answer>, String>;
}

#[derive(Deserialize)]
struct Sheet<R> {
    rows: Vec<R>,
}

pub fn replay_rows<R: Replayed + DeserializeOwned>(
    text: &str,
    source: &str,
    policy: &str,
) -> (usize, Vec<String>) {
    let sheet: Sheet<R> = match serde_json::from_str(text) {
        Ok(sheet) => sheet,
        Err(err) => {
            return (
                0,
                vec![format!("{source} is not a sheet of {policy} rows: {err}")],
            )
        }
    };
    let defects = sheet
        .rows
        .iter()
        .filter_map(|row| {
            let why = match row.replay() {
                Ok(here) if here == row.recorded() => None,
                Ok(here) => Some(format!("recorded {:?}, replayed {here:?}", row.recorded())),
                Err(why) => Some(format!("refused here: {why}")),
            };
            why.map(|why| format!("{source}: {}: {why}", row.name()))
        })
        .collect();
    (sheet.rows.len(), defects)
}
