//! Hand-built pools cover cases missing from the recorded sheet, including mismatched
//! columns, other plans and the affinity entries seen by stages. Both `pushing` and
//! `prepared` default to encoders that do not accept references.

use std::sync::{
    atomic::{AtomicU32, Ordering},
    Arc,
};

use super::*;
use crate::{
    document::{
        spec::{self, PolicySpec},
        ModeSettings, PolicySettings, RoutingSettings,
    },
    engine::{
        framework::{self, PairTable, Profile, StagePlan},
        view::{Health, MediaCounts, Role, WorkerId},
        LiftedVeto, Pick, PlacedBy,
    },
    load::signals::{SignalCell, SignalCells, SignalColumn},
    policies::consistent_hashing::tests::InOrder,
    tracking::lease::{Lease, Side},
};

mod bound_families;
mod by_request;
mod canary;
mod canary_by_request;
mod item_placement;
mod lent_rings;
mod masks;
mod pins_and_claims;
mod places;
mod prepared_input;
mod rotations;
mod scratch;
mod sheds_and_declines;
mod vision;
mod wires;

fn own(profile: &mut Arc<Profile>) -> &mut Profile {
    Arc::get_mut(profile).expect("a profile held once")
}

/// Call after changing a built engine's filters. Each pair side checks the cached
/// filter tests before running the stages.
fn refold(engine: &mut Engine) {
    use crate::stages::filters::RowTests;

    let fold = |profile: &Arc<Profile>| RowTests::of(&profile.filters);
    engine.row_tests = engine.profiles.iter().map(fold).collect();
    engine.plans = engine.profiles.iter().map(|p| StagePlan::of(p)).collect();
}

fn document() -> PolicySpec {
    let mut spec = PolicySpec::epd_presets("power_of_two", "power_of_two", "power_of_two")
        .expect("the presets");
    for profile in spec.profiles.values_mut() {
        profile.pick = "count-first".into();
    }
    spec
}

/// The `epd` plan with every side taking the row that holds fewer requests.
fn engine() -> Engine {
    document().validate().expect("the form validates")
}

fn row(at: u32, role: Role, pair_class: u32, in_flight: u32) -> Candidate {
    let id = match role {
        Role::Prefill => 1_000,
        Role::Decode => 2_000,
        _ => 3_000,
    } + u64::from(at);
    Candidate {
        in_flight,
        pair_class,
        vision: true,
        key: id as u32,
        ..Candidate::ready(at, WorkerId(id), role)
    }
}

fn unready(row: Candidate) -> Candidate {
    Candidate {
        health: Health::default(),
        ..row
    }
}

fn pushing(class: u32) -> EncoderFacts {
    EncoderFacts {
        class,
        handoff: EncodeHandoff::Push,
        references: false,
    }
}

fn prepared(class: u32) -> EncoderFacts {
    EncoderFacts {
        class,
        handoff: EncodeHandoff::PreparedInput,
        references: false,
    }
}

struct Bed {
    prefills: Vec<Candidate>,
    decodes: Vec<Candidate>,
    encoders: Vec<Candidate>,
    facts: Vec<EncoderFacts>,
    prefill_classes: Vec<u32>,
    prefill_affinity: Vec<AffinityFacts>,
    decode_affinity: Vec<AffinityFacts>,
    encode_affinity: Vec<AffinityFacts>,
    /// One cell per row for a single signal in each pool. Empty means no cells supplied.
    prefill_cells: Vec<SignalCell>,
    decode_cells: Vec<SignalCell>,
    encode_cells: Vec<SignalCell>,
    keys: Vec<Identity<'static>>,
    one: Option<Identity<'static>>,
    references: bool,
    decode_images: bool,
    images: u16,
    /// Video count, zero by default.
    video: u16,
    /// Wire modes supplied by the host, none by default.
    wires: WireModes,
    /// The caller may lend a ring for items. By default it lends none.
    ring: Option<Box<dyn LentRing>>,
    /// Hard encode demand and each encoder's response, both absent by default.
    demands: Demands,
    stated: Vec<DemandFacts>,
    /// Running request limits by encoder position. The default empty list supplies no limit.
    limits: Vec<u32>,
}

impl Bed {
    /// One prefill and decode in pair class 1, a push encoder in encode class 1 and one image item.
    fn new() -> Self {
        Self {
            prefills: vec![row(0, Role::Prefill, 1, 0)],
            decodes: vec![row(0, Role::Decode, 1, 0)],
            encoders: vec![row(0, Role::Encode, 0, 0)],
            facts: vec![pushing(1)],
            prefill_classes: vec![1],
            prefill_affinity: Vec::new(),
            decode_affinity: Vec::new(),
            encode_affinity: Vec::new(),
            prefill_cells: Vec::new(),
            decode_cells: Vec::new(),
            encode_cells: Vec::new(),
            keys: vec![Identity::hashed(11)],
            one: None,
            references: false,
            decode_images: false,
            images: 1,
            video: 0,
            wires: WireModes::NONE,
            ring: None,
            demands: Demands::default(),
            stated: Vec::new(),
            limits: Vec::new(),
        }
    }

    fn asked(&self) -> (RequestFacts<'static>, PoolFacts<'static>) {
        let facts = RequestFacts {
            model: "m",
            media: MediaCounts {
                images: self.images,
                video: self.video,
                ..MediaCounts::default()
            },
            seed: 7,
            ..RequestFacts::default()
        };
        let pool = PoolFacts {
            pool_size: self.prefills.len() as u32,
            generation: 1,
            ..PoolFacts::default()
        };
        (facts, pool)
    }

    fn pools(&self) -> PairPools<'_> {
        PairPools {
            prefill_affinity: &self.prefill_affinity,
            decode_affinity: &self.decode_affinity,
            ..PairPools::of(&self.prefills, &self.decodes)
        }
    }

    fn pair(&self, engine: &Engine) -> Decision {
        let (facts, pool) = self.asked();
        let cx = Constraints::default();
        engine.decide_pair(&facts, &pool, self.pools(), &cx, &cx, &mut Scratch::new())
    }

    fn decide_with(&self, engine: &Engine) -> (Decision, EncodePlaced) {
        let (facts, pool) = self.asked();
        self.decide_asked(engine, &facts, &pool)
    }

    fn decide_asked(
        &self,
        engine: &Engine,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
    ) -> (Decision, EncodePlaced) {
        self.decide_asked_in(engine, facts, pool, &mut Scratch::new())
    }

    /// Inspect `scratch.shed_over` for the list named by a shed, if any.
    fn decide_in(&self, engine: &Engine, scratch: &mut Scratch) -> Decision {
        let (facts, pool) = self.asked();
        self.decide_asked_in(engine, &facts, &pool, scratch).0
    }

    fn decide_asked_in(
        &self,
        engine: &Engine,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        scratch: &mut Scratch,
    ) -> (Decision, EncodePlaced) {
        fn cells(of: &[SignalCell]) -> Option<SignalCells> {
            (!of.is_empty()).then(|| SignalCells::new(of.to_vec(), 1))
        }
        let prefill = cells(&self.prefill_cells);
        let decode = cells(&self.decode_cells);
        let encoders = cells(&self.encode_cells);
        let pools = PairPools {
            prefill_signal_cells: prefill.as_ref(),
            decode_signal_cells: decode.as_ref(),
            ..self.pools()
        };
        let limit = |at: usize| self.limits.get(at).copied().unwrap_or(u32::MAX);
        let limit: &dyn Fn(usize) -> u32 = &limit;
        let encode = EncodePool {
            encoders: &self.encoders,
            facts: &self.facts,
            prefill_classes: &self.prefill_classes,
            affinity: &self.encode_affinity,
            signal_cells: encoders.as_ref(),
            demands: &self.stated,
            limit: (!self.limits.is_empty()).then_some(limit),
        };
        let items = EncodeItems {
            keys: &self.keys,
            one: self.one,
            references: self.references,
            decode_images: self.decode_images,
            ring: self.ring.as_deref(),
        };
        let cx = Constraints::default();
        let encode_cx = Constraints {
            wire_modes: self.wires,
            demands: self.demands,
            ..Constraints::default()
        };
        let mut placed = EncodePlaced::new();
        let decision = engine.decide_encode_pair(
            facts,
            pool,
            pools,
            encode,
            items,
            &cx,
            &cx,
            &encode_cx,
            scratch,
            &mut placed,
        );
        (decision, placed)
    }

    fn decide(&self) -> (Decision, EncodePlaced) {
        self.decide_with(&engine())
    }

    fn stage(&self) -> &'static str {
        match self.decide().0 {
            Decision::Shed(shed) => shed.emptied_by,
            other => panic!("a shed, not {other:?}"),
        }
    }

    /// Prefill and decode positions, encoder positions by placed key, and whether `one` was placed.
    fn placed(&self) -> ((u32, u32), Vec<u32>, bool) {
        let (decision, placed) = self.decide();
        let Decision::Pick(Pick { targets, .. }) = decision else {
            panic!("a pick, not {decision:?}");
        };
        let target = targets.first().expect("a target");
        let decode = target.pair.expect("a pair").decode_position;
        let encoders = placed.encoders().iter().map(|t| t.position).collect();
        ((target.position, decode), encoders, placed.one())
    }
}

fn dialed_on(wire: WireModes, at: u32, in_flight: u32) -> Candidate {
    Candidate {
        wire_modes: wire,
        ..row(at, Role::Encode, 0, in_flight)
    }
}

#[derive(Debug)]
struct RefusesOne(WorkerId);

impl framework::Filter for RefusesOne {
    fn name(&self) -> &'static str {
        "refuses-one"
    }

    fn keep(&self, _: &RequestFacts<'_>, row: &Candidate, _: &Constraints<'_>) -> bool {
        row.id != self.0
    }
}

fn overloaded(row: Candidate) -> Candidate {
    Candidate {
        health: Health {
            overloaded: true,
            ..row.health
        },
        ..row
    }
}

#[derive(Debug)]
struct RefusesTheKey;

impl framework::Filter for RefusesTheKey {
    fn name(&self) -> &'static str {
        "refuses-the-key"
    }

    fn keep(&self, facts: &RequestFacts<'_>, _: &Candidate, _: &Constraints<'_>) -> bool {
        facts.session_key != Identity::hashed(12)
    }
}

/// Pass `sides` in prefill, decode, encode order.
fn decide_under(
    bed: &Bed,
    engine: &Engine,
    facts: &RequestFacts<'_>,
    pools: PairPools<'_>,
    sides: [&Constraints<'_>; 3],
) -> (Decision, EncodePlaced) {
    decide_under_in(bed, engine, facts, pools, sides, &mut Scratch::new())
}

/// Same side order as [`decide_under`]. The caller can inspect `scratch.shed_over`.
fn decide_under_in(
    bed: &Bed,
    engine: &Engine,
    facts: &RequestFacts<'_>,
    pools: PairPools<'_>,
    sides: [&Constraints<'_>; 3],
    scratch: &mut Scratch,
) -> (Decision, EncodePlaced) {
    let (_, pool) = bed.asked();
    let encode = EncodePool {
        encoders: &bed.encoders,
        facts: &bed.facts,
        prefill_classes: &bed.prefill_classes,
        affinity: &bed.encode_affinity,
        ..EncodePool::default()
    };
    let items = EncodeItems {
        keys: &bed.keys,
        one: bed.one,
        references: bed.references,
        decode_images: bed.decode_images,
        ring: None,
    };
    let [cx, decode_cx, encode_cx] = sides;
    let mut placed = EncodePlaced::new();
    let decision = engine.decide_encode_pair(
        facts,
        &pool,
        pools,
        encode,
        items,
        cx,
        decode_cx,
        encode_cx,
        scratch,
        &mut placed,
    );
    (decision, placed)
}

fn shed_of(decision: &Decision) -> (ShedReason, &'static str) {
    match decision {
        Decision::Shed(shed) => (shed.reason, shed.emptied_by),
        other => panic!("a shed, not {other:?}"),
    }
}

/// The constraints of a host whose standing veto masks the rows `at`.
fn masking(at: &[u32]) -> Constraints<'_> {
    Constraints {
        stalled: at,
        ..Constraints::default()
    }
}

/// The prefill's and the decode's rows of a pick.
fn pair_of(decision: &Decision) -> (u32, u32) {
    let Decision::Pick(Pick { targets, .. }) = decision else {
        panic!("a pick, not {decision:?}");
    };
    let target = targets.first().expect("a target");
    (
        target.position,
        target.pair.expect("a pair").decode_position,
    )
}

/// Stage inputs for one row. `blocks` is `None` when the affinity column has no entry for it.
#[derive(Clone, Debug, PartialEq)]
struct Noted {
    phase: Phase,
    at: u32,
    blocks: Option<u32>,
    cells: bool,
    mask: Vec<u32>,
}

/// What [`NotesItsRows`] noted, in the order it was asked.
type Notes = Arc<parking_lot::Mutex<Vec<Noted>>>;

#[derive(Debug)]
struct NotesItsRows {
    notes: Notes,
    soft: bool,
}

impl framework::Filter for NotesItsRows {
    fn name(&self) -> &'static str {
        "notes-its-rows"
    }

    fn keep(&self, facts: &RequestFacts<'_>, row: &Candidate, cx: &Constraints<'_>) -> bool {
        let entry = facts.affinity.get(row.position as usize);
        self.notes.lock().push(Noted {
            phase: facts.phase,
            at: row.position,
            blocks: entry.map(|of| of.overlap_blocks),
            cells: facts.signal_cells.is_some(),
            mask: cx.stalled.to_vec(),
        });
        true
    }

    fn soft(&self) -> bool {
        self.soft
    }
}

/// The opening pass checks only hard filters. A soft encode filter therefore records
/// only the rows seen by a key's run.
fn noting(engine: &mut Engine) -> Notes {
    let notes = Notes::default();
    let binding = engine.binding("m", Phase::Prefill).expect("the binding");
    let Plan::Epd { encode } = binding.plan else {
        panic!("the epd plan");
    };
    let decode = binding.decode_profile.unwrap_or(binding.profile);
    for (profile, soft) in [(decode, false), (encode, true)] {
        let profile = usize::from(profile);
        let filter = NotesItsRows {
            notes: Arc::clone(&notes),
            soft,
        };
        let filters = &mut own(&mut engine.profiles[profile]).filters;
        filters.push(Box::new(filter));
        engine.marks[profile] =
            framework::Marks::of(&engine.profiles[profile], engine.orders[profile]);
    }
    refold(engine);
    notes
}

fn noted_under(notes: &Notes, phase: Phase) -> Vec<Noted> {
    let notes = notes.lock();
    let of_phase = notes.iter().filter(|note| note.phase == phase);
    of_phase.cloned().collect()
}
