//! The framework: profiles of filters, weighted scorers and one picker, plans that sequence
//! profiles, and the engine that resolves a request to its binding and decides. A scorer or picker
//! allocates nothing per decision: scratch lives in the per-thread [`Scratch`] the host keeps.

use std::{
    any::Any,
    collections::HashMap,
    fmt::Debug,
    ops::{ControlFlow, Deref, Range},
    sync::{atomic::AtomicU64, Arc, OnceLock},
};

use rustc_hash::FxHashMap;

use self::builder::SentOf;
#[cfg(feature = "in-process")]
use super::{
    decision::PairFallback,
    demands::Demands,
    records::{PoolRecords, RowWords},
    RefusedPlaces,
};
use crate::{
    document::spec::{Assignment, Needs},
    engine::{
        decision::{
            Decision, LiftedVeto, Overlap, PairSide, Pick, Shed, ShedReason, Survivors, Target,
            Targets, Trace, AFFINITY_COLUMN, BINDING, EC_COMPATIBLE, MAX_TARGETS, NO_STAGE,
            PARTNERED, PARTNERS, SHADOW_FRAMES, TARGET_WORKER, TRACE_TOP, VISION, WRITTEN_ROWS,
        },
        explain::shadow::SHADOW_FLOOR,
        id_set::{needs_index, Exclusions, IdSets, NOT_TRIED_INDEX_MIN_KEPT},
        masks::AscendingMask,
        sticky_sessions::{self, Claim, SessionPins, SessionRule, SessionTable, SessionVerdict},
        view::{
            mean_in_flight, AffinityRows, Candidate, Constraints, HardExclusions, MaskDigest,
            ModelFingerprint, Phase, PoolFacts, RequestFacts, Session, WorkerId,
        },
        warm_up::WarmUpRule,
    },
    load::signals::SignalCells,
    policies::{
        consistent_hashing::LentRing, prefix_hash::HeadRule, random::Random,
        round_robin::RoundRobin,
    },
    stages::{
        filters::{retain_has_room_with_healthy, Healthy, NotTried, RowTests},
        lifecycle::{sized_plugins_of, Lifecycle},
        pickers::{draw_four_alike, push_drawn, push_turn, target_of, Best},
        scorers::{FewestSessions, LeastRequests},
    },
    tracking::{
        dispatch_credit::{DispatchCredit, SentSettings},
        lease::{EventKind, EventSet},
    },
    Draw,
};
#[cfg(feature = "in-process")]
use crate::{
    policies::cache_aware::DEFAULT_THRESHOLD,
    stages::{filters::reads_running_window, lifecycle::forwarding_graph},
};

#[cfg(feature = "in-process")]
pub(crate) mod admission;
mod alone;
mod binding_labels;
mod builder;
mod canary;
mod encode;
pub(crate) mod encode_classes;
mod engines;
mod issuing;
mod keyed;
#[cfg(feature = "in-process")]
mod limit_hint;
#[cfg(feature = "in-process")]
pub(crate) mod limits;
mod pair;
pub(crate) mod pair_classes;
mod pair_pools;
mod places;
mod profiles;
mod request_match;
mod request_sharing;
#[cfg(feature = "in-process")]
mod series;
mod stage_plan;
mod stage_run;
mod vetoed;

#[cfg(feature = "in-process")]
pub(crate) use alone::{AloneAsks, MatchedTaker, ModelTakers, SingleTakers};
pub use alone::{AloneProfile, InTheWay, NotAlone, Place};
#[cfg(feature = "in-process")]
pub(crate) use canary::NumberHolds;
pub(crate) use canary::{Canary, CanaryBy};
use canary::{ASKED, OWN, TAKEN};
pub use encode::{EncodeItems, EncodePlaced, EncodePool};
pub use encode_classes::EncoderFacts;
use engines::{run_engines, run_owned};
#[cfg(feature = "in-process")]
pub(crate) use issuing::{Apart, Issuing, Stated, Stood};
pub use keyed::PoolRows;
#[cfg(all(test, feature = "in-process"))]
pub(crate) use pair::DecodeTurn;
#[cfg(feature = "in-process")]
pub(crate) use pair::{
    prefill_row, DecodeOrigin, FollowsBy, KeptTurn, LeftTurn, Lent, PairTurns, PrefillOrigin,
};
pub use pair_pools::{FirstPartners, FirstPartnersError, PairPools, PairTable, PairTableError};
#[cfg(feature = "in-process")]
pub(crate) use request_match::TenantBands;
pub(crate) use request_match::{HeaderAsked, RequestMatch, Tenant};
pub(crate) use request_sharing::{BesideAPair, CountedRings, HoldersNamed, OfOneModel, RingRead};
#[cfg(feature = "in-process")]
pub(crate) use series::{render_hosts, render_session_table_full, render_spec};
use stage_plan::{FilterParts, Planned, StagePlan};
use stage_run::{
    combine_stages, keep_folded_rows, retain_rows, retain_soft_stage, STAGE_BATCH,
    STAGE_BATCH_MAX_ROWS,
};
use vetoed::{AllVetoed, Count, Half};

/// Drops candidates before scoring; a `soft` filter steps aside when it would leave nothing.
pub trait Filter: Any + Send + Sync + Debug {
    /// The filter's one name for its whole life.
    fn name(&self) -> &'static str;

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, cx: &Constraints<'_>) -> bool;

    /// Whether the filter steps aside where it would leave nothing.
    fn soft(&self) -> bool {
        false
    }

    /// A row-wise filter is promised no order of the rows it is asked about, and its word on a row
    /// must not turn on how often it is asked.
    fn row_wise(&self) -> bool {
        false
    }

    /// What the host must feed for this filter to mean anything.
    fn needs(&self) -> Needs {
        Needs::default()
    }

    /// Whether a shared plugin behind this filter reads prompt sizes from lease events.
    fn sizes_leases(&self) -> bool {
        false
    }

    #[doc(hidden)]
    fn plugins_of(&self, _visit: &mut dyn FnMut(usize, bool)) {}

    /// The per-decision scope this stage reads, if it holds one.
    fn scope(&self) -> Option<&dyn DecisionScope> {
        None
    }

    /// A stage that says nothing is taken as one that may refuse by a late report; it is read once,
    /// where the engine is built.
    fn refuses_by_reports(&self) -> bool {
        true
    }

    /// Drops from `kept` (positions into `candidates`, in order) the rows this
    /// filter refuses, in place: one call per decision, with [`Filter::keep`]
    /// inlined into the loop. A filter that answers for the whole pool at
    /// once overrides it, and must drop exactly the rows [`Filter::keep`]
    /// refuses: the pair plan's partner and routable passes still ask `keep`
    /// row by row.
    fn retain(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        kept: &mut Vec<u32>,
    ) {
        retain_rows(kept, candidates, |c| self.keep(facts, c, cx));
    }
}

/// Rows whose combined score is within this band of the best remaining score tie and are drawn from
/// uniformly by the seed; a scorer returns it on its `0.0..=1.0` scale.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(clippy::exhaustive_structs, reason = "its one value is the record")]
pub struct TieBand(pub f32);

impl TieBand {
    /// The band of a scorer whose written values are exact in their own right: equal is a tie, a
    /// rounding difference is not.
    pub const NORMALIZED: Self = Self(1e-6);
}

/// How the values a scorer writes for the rows of one decision lie ([`Scorer::spread`]).
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ScoreSpread {
    Any,
    Levels(f32),
    /// One value, 1.0, for every row, so the band it returns must be `TieBand(0.0)`: a debug build
    /// checks it at every ask.
    Alike,
}

/// What a rank's answer left in front, said beside its scores ([`Scorer::score_front`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScoreFront {
    Unsaid,
    Alike,
    At(u32),
    Whole,
}

impl ScoreFront {
    /// What a stage's scores say of the rows in front under `spread`, read in one pass at the most.
    #[must_use]
    pub fn of(spread: ScoreSpread, stage: &[f32]) -> Self {
        let step = match spread {
            ScoreSpread::Levels(step) => step,
            ScoreSpread::Alike => return Self::Alike,
            ScoreSpread::Any => return Self::Unsaid,
        };
        let mut ceilings = 0u32;
        let mut under = 0u32;
        for &value in stage {
            ceilings += u32::from(value >= 1.0);
            under += u32::from(value <= 1.0 - step && value < 1.0);
        }
        let rows = stage.len();
        if ceilings as usize == rows {
            Self::Alike
        } else if (ceilings + under) as usize == rows {
            Self::At(ceilings)
        } else {
            Self::Unsaid
        }
    }
}

/// `out[i]` is the score of `kept[i]`, normalized to `0.0..=1.0` with higher better; a scorer
/// writes in place and allocates nothing.
pub trait Scorer: Lifecycle + Debug {
    /// The scorer's one name for its whole life.
    fn name(&self) -> &'static str;

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand;

    /// A no for a phase promises one value for every row handed and that [`Self::score`] writes
    /// nothing the stage reads later, so the engine may leave it unasked.
    fn orders_at(&self, phase: Phase) -> bool {
        let _ = phase;
        true
    }

    /// Whether the scorer may be handed the rows a picker drew first ([`Picker::draw_first`]),
    /// where no pass over the pool ran before it.
    fn row_wise(&self) -> bool {
        false
    }

    /// Whether the scorer weighs every holder of a request: every row that holds a leading part of
    /// it, as a host names them in the affinity column's place ([`AffinityRows::holders`]).
    fn weighs_every_holder(&self) -> bool {
        false
    }

    /// A yes promises that an ask left out turns none of the scorer's later answers: what its score
    /// writes, a later ask writes again before it reads, or it writes nothing.
    fn front_wise(&self) -> bool {
        false
    }

    /// The engine reads this word once at its build, so a scorer must answer the same for its life.
    fn orders_by_its_rows(&self) -> bool {
        false
    }

    /// Whether this scorer orders `phase`'s rows by a figure over them: the word the build reads,
    /// once, for each phase it may hold.
    fn orders_by_its_rows_at(&self, phase: Phase) -> bool {
        self.orders_by_its_rows() && self.orders_at(phase)
    }

    /// Whether this scorer places a keyed request by itself ([`Self::own`]), read once at build;
    /// the engine asks `own` first where this is the profile's one weighted scorer.
    fn owns(&self) -> bool {
        false
    }

    /// On `false` nothing is decided, what `kept` holds is dropped and the profile's run decides;
    /// it reads no value of the seed's stream.
    fn own(
        &self,
        _facts: &RequestFacts<'_>,
        _pool: &PoolFacts<'_>,
        _candidates: &[Candidate],
        _keep: &mut dyn FnMut(&Candidate) -> bool,
        _kept: &mut Vec<u32>,
    ) -> bool {
        false
    }

    /// A scorer that states this hook by [`Self::own_by_place_most`] writes that one too: as
    /// provided, each would ask the other without end.
    fn own_by_place(
        &self,
        _facts: &RequestFacts<'_>,
        _rows: usize,
        _place_of: &dyn Fn(WorkerId) -> Option<u32>,
        _keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        0
    }

    /// `most` is one or more and [`MAX_TARGETS`] at the most. An override may ask about no place
    /// behind the one that makes them `most`; the provided one asks about every place.
    fn own_by_place_most(
        &self,
        facts: &RequestFacts<'_>,
        rows: usize,
        most: usize,
        place_of: &dyn Fn(WorkerId) -> Option<u32>,
        keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        let _ = most;
        self.own_by_place(facts, rows, place_of, keep)
    }

    /// How this scorer's values lie ([`ScoreSpread`]), asked once when the engine is built.
    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Any
    }

    /// `out[i]` is the score of `asked[i]`: a stage may read a kept row it is not asked of, and
    /// writes the rows asked alone.
    fn score_front(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        _kept: &[u32],
        asked: &[u32],
        out: &mut [f32],
    ) -> (TieBand, ScoreFront) {
        (
            self.score(facts, candidates, asked, out),
            ScoreFront::Unsaid,
        )
    }

    /// Whether this scorer says what a pick's first target holds of its request ([`Self::said`]);
    /// no entry of the engine reads it.
    fn states_overlap(&self) -> bool {
        false
    }

    /// Asked once a decision, behind it, on the thread that made it: a second row asked of the same
    /// decision may read no margin held.
    fn said(&self, _facts: &RequestFacts<'_>, _candidates: &[Candidate], _row: u32) -> Overlap {
        Overlap::default()
    }

    /// What the host must feed for this scorer to mean anything.
    fn needs(&self) -> Needs {
        Needs::default()
    }

    /// A stage that answers no and reads another fact of the request reads that fact's default.
    fn reads_request(&self) -> bool {
        true
    }

    /// Whether the scorer weighs load against affinity by a gate of its own: it places a request by
    /// who holds its prefix, and its gate bounds where it sends the request by the workers' load.
    fn balances_load_against_affinity(&self) -> bool {
        false
    }

    /// The per-decision scope this stage reads, if it holds one.
    fn scope(&self) -> Option<&dyn DecisionScope> {
        None
    }

    /// As [`Filter::refuses_by_reports`], for a scorer.
    fn refuses_by_reports(&self) -> bool {
        true
    }

    /// Whether the stage places a request where the ring its caller lends ([`RequestFacts::ring`])
    /// puts the routing value's own text, as the hash ring keyed by no prefix does.
    fn places_by_key_text(&self) -> bool {
        false
    }

    /// How the stage cuts a request into the heads it places it by on a ring its caller lends
    /// ([`RequestFacts::ring`]), as the prefix form of the hash ring does; else `None`.
    fn places_by_heads(&self) -> Option<HeadRule<'_>> {
        None
    }

    /// The warm-up ruling this stage applies, where it applies one: what a host that names a pool's
    /// warming rows enters ([`WarmUpRule::list_warming_rows`]).
    fn warm_up_rule(&self) -> Option<WarmUpRule> {
        None
    }

    fn match_threshold(&self) -> Option<f32> {
        None
    }

    /// The engine arms the pins for the record it hands the scorer: a wrapper hands that record on.
    fn reads_session_pins(&self) -> bool {
        false
    }

    /// Whether this scorer or a shared plugin behind it reads prompt sizes from lease events.
    fn sizes_leases(&self) -> bool {
        self.needs().prompt_size && self.hears().intersects(EventSet::LEASE)
    }
}

/// Two counts over the survivors a picker's narrowing reordered, not a list
/// of its own: the first `compared` are
/// the set it compares, and the next `alternates` are survivors it passed
/// over that still follow its pick as alternates, in the order it left them.
/// They follow a pick and never stand in for one: when the picker pushes no
/// target, none is appended.
///
/// The record gains counts: code outside this crate makes it by
/// [`Shortlist::all`] or [`Shortlist::new`], and matches it with `..`.
///
/// ```
/// use smg_grand_central::engine::Shortlist;
/// let shortlist = Shortlist::new(2, 1);
/// assert_eq!((shortlist.compared, shortlist.alternates), (2, 1));
/// assert_eq!(Shortlist::all(5), Shortlist::new(5, 0));
/// ```
///
/// ```compile_fail
/// use smg_grand_central::engine::Shortlist;
/// let _ = Shortlist { compared: 2, alternates: 1 };
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Shortlist {
    pub compared: usize,
    pub alternates: usize,
}

impl Shortlist {
    /// Every survivor is compared.
    pub const fn all(survivors: usize) -> Self {
        Self {
            compared: survivors,
            alternates: 0,
        }
    }

    /// The first `compared` survivors are compared, and the next `alternates` follow the pick as
    /// alternates.
    #[must_use]
    pub const fn new(compared: usize, alternates: usize) -> Self {
        Self {
            compared,
            alternates,
        }
    }
}

/// The most refused rows a draw of one or two picks may see before it stops drawing.
pub const DRAW_BOUND: u32 = 8;

/// The smallest pool at which a picker that draws first is asked to draw rather than run the pass.
pub const DRAW_FROM: usize = 16;

pub(crate) const RANK_FROM: usize = DRAW_FROM;

// A decision compares the pool's size with one floor for the draw and the ranks.
const _: () = assert!(RANK_FROM == DRAW_FROM);

/// What a picker draws ([`Picker::unit`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DrawUnit {
    #[default]
    Row,
    Engine,
}

/// `scores[i]` belongs to `kept[i]`; the picker pushes its pick first and its alternates after it,
/// and allocates nothing.
pub trait Picker: Lifecycle + Debug {
    /// The picker's one name for its whole life.
    fn name(&self) -> &'static str;

    /// Names the set the picker compares, before the scorers run: it moves that set to the front of
    /// `kept` and says how many survivors behind it follow the pick as alternates.
    fn narrow(
        &self,
        _facts: &RequestFacts<'_>,
        _candidates: &[Candidate],
        kept: &mut [u32],
    ) -> Shortlist {
        Shortlist::all(kept.len())
    }

    /// Handed what `narrow` left, or every survivor as a plugin hands its fallback: a picker that
    /// narrows then takes its part here, by the draws its narrowing would have made.
    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    );

    /// Whether the picker draws first ([`Picker::draw_first`]), read once per profile at the build;
    /// the engine asks it to draw over a pool of [`DRAW_FROM`] rows or more.
    fn draws_first(&self) -> bool {
        false
    }

    /// The unit the picker draws ([`DrawUnit`]); a row by default.
    fn unit(&self) -> DrawUnit {
        DrawUnit::Row
    }

    /// On `false` nothing is decided and the whole pass runs; `draw` is the seed's stream, and the
    /// picker takes its values from it and from nowhere else.
    fn draw_first(
        &self,
        _facts: &RequestFacts<'_>,
        _pool: &PoolFacts<'_>,
        _candidates: &[Candidate],
        _keep: &mut dyn FnMut(&Candidate) -> bool,
        _kept: &mut Vec<u32>,
        _draw: &mut Draw,
    ) -> bool {
        false
    }

    /// [`Picker::draw_first`] over the `open` places by rank, or by position where the view cannot
    /// narrow them: the retries it took, lost ranks included, or `None` to run the whole pass.
    #[cfg(feature = "in-process")]
    fn draw_first_open(
        &self,
        _candidates: &[Candidate],
        _keep: &mut dyn FnMut(&Candidate) -> bool,
        _kept: &mut Vec<u32>,
        _draw: &mut Draw,
        _refused: &dyn RefusedPlaces,
        _open: usize,
    ) -> Option<u32> {
        None
    }

    /// Orders the rows [`Picker::draw_first`] left in `kept`; `scores[i]` belongs to `kept[i]`.
    fn order_drawn(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    ) {
        self.pick(facts, candidates, kept, scores, band, out);
    }

    /// Whether the rows a host named in the affinity column's place ([`AffinityRows`]) that every
    /// filter keeps join, behind them, the rows this picker draws first.
    fn joined_by_named(&self) -> bool {
        false
    }

    /// Whether a picker the rows named join ([`Picker::joined_by_named`]) draws for every request
    /// when no stage of its profile declares [`Needs::affinity`].
    fn draws_without_named(&self) -> bool {
        false
    }

    /// Whether the picker takes its targets from the best of the rows it is handed and reads no row
    /// behind them.
    fn front_wise(&self) -> bool {
        false
    }

    /// Whether the picker compares every row it is handed and takes its targets from the best
    /// scores in their order, drawing only between equal scores.
    fn takes_best(&self) -> bool {
        false
    }

    /// What the host must feed for this picker to mean anything.
    fn needs(&self) -> Needs {
        Needs::default()
    }

    /// Whether this picker or a shared plugin behind it reads prompt sizes from lease events.
    fn sizes_leases(&self) -> bool {
        self.needs().prompt_size && self.hears().intersects(EventSet::LEASE)
    }

    /// As [`Scorer::reads_request`], for a picker: whether it reads a fact of the request it picks
    /// for beside the request's seed and the decision's instant.
    fn reads_request(&self) -> bool {
        true
    }

    /// The per-decision scope this stage reads, if it holds one.
    fn scope(&self) -> Option<&dyn DecisionScope> {
        None
    }

    /// As [`Filter::refuses_by_reports`], for a picker.
    fn refuses_by_reports(&self) -> bool {
        true
    }

    /// Whether the picker leaves the placement to its binding's sessions assignment (the `manual`
    /// picker), so the engine places the profile's requests without asking it.
    fn by_assignment(&self) -> bool {
        false
    }

    /// Whether the picker places a request over a pool's workers by itself
    /// ([`Picker::pick_alone`]), reading no row, no score and no count.
    fn picks_alone(&self) -> bool {
        false
    }

    /// A picker that takes turns reads no value of the seed's stream in its draw (debug-asserted),
    /// and must answer the same for its life: the build reads it once.
    fn takes_turns(&self) -> bool {
        false
    }

    /// `Some` is the position picked, which `keep` kept; `None` where the rule kept no worker, and
    /// a rule that did not ask every worker leaves the pool to its caller.
    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        let _ = (pool, keep);
        None
    }

    /// Its `None` then says that no worker of the pool passes, and the caller does not read the
    /// pool a second time.
    fn asks_every_worker(&self) -> bool {
        false
    }

    /// Asked with one worker or more; `set` is a name only, and nothing of a worker is read out of
    /// it.
    fn pick_among(&self, set: u64, passed: usize) -> usize {
        let _ = (set, passed);
        0
    }
}

/// What a picker that places over a pool's workers by itself is handed ([`Picker::pick_alone`]):
/// the pool's size and its own word.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PoolWord<'a> {
    pub rows: usize,
    pub word: &'a AtomicU64,
}

impl<'a> PoolWord<'a> {
    #[must_use]
    pub const fn of(rows: usize, word: &'a AtomicU64) -> Self {
        Self { rows, word }
    }
}

/// The engine closes every scope whose open returned, on every path out, so an `open` that stops
/// half-way undoes what it did itself, and a `close` that stops half-way leaves its scope closed.
pub trait DecisionScope: Send + Sync + Debug {
    fn open(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], pool: &PoolFacts<'_>);

    fn close(&self);

    /// The longest a decision waits for one answer behind this scope, in microseconds: a plugin's
    /// own frame.
    fn frame_micros(&self) -> u32 {
        0
    }
}

/// A scorer with its weight in the profile's combination.
#[derive(Debug)]
#[non_exhaustive]
pub struct WeightedScorer {
    pub scorer: Box<dyn Scorer>,
    pub weight: f32,
}

impl WeightedScorer {
    #[must_use]
    pub fn of(scorer: Box<dyn Scorer>, weight: f32) -> Self {
        Self { scorer, weight }
    }

    /// A weight's share of itself need not be one, and under a weight too small to invert it is not
    /// finite.
    #[inline]
    fn sole_share(&self) -> f32 {
        self.weight * (1.0 / self.weight)
    }
}

/// One profile: an ordered set of filters, scorers and exactly one picker.
#[derive(Debug)]
#[non_exhaustive]
pub struct Profile {
    pub name: String,
    pub filters: Vec<Box<dyn Filter>>,
    pub scorers: Vec<WeightedScorer>,
    pub picker: Box<dyn Picker>,
}

impl Profile {
    /// A profile of one picker, with no filter and no scorer: a caller assigns the two lists over
    /// it.
    #[must_use]
    pub fn of(name: String, picker: Box<dyn Picker>) -> Self {
        Self {
            name,
            filters: Vec::new(),
            scorers: Vec::new(),
            picker,
        }
    }

    /// What this profile's filters, scorers and picker read from the host beyond the facts every
    /// view carries; the sample counts only where the profile draws first.
    pub fn needs(&self) -> Needs {
        let filters = self.filters.iter().map(|f| f.needs());
        let scorers = self.scorers.iter().map(|w| w.scorer.needs());
        let needs = filters.chain(scorers).fold(self.picker.needs(), Needs::or);
        Needs {
            sample: if draws_first(self) { needs.sample } else { 0 },
            ..needs
        }
    }

    fn warm_rules(&self) -> impl Iterator<Item = WarmUpRule> + '_ {
        let stages = self.scorers.iter();
        stages.filter_map(|stage| stage.scorer.warm_up_rule())
    }

    fn weighs_every_holder(&self) -> bool {
        let mut scorers = self.scorers.iter();
        scorers.any(|stage| stage.scorer.weighs_every_holder())
    }

    fn named_cap(&self) -> u32 {
        let needs = self.needs();
        let mut rules = self.warm_rules();
        let first = rules.next();
        let one = first.is_none_or(|first| rules.all(|rule| rule == first));
        if !(needs.affinity && one) {
            return 0;
        }
        match needs.sample {
            0 if self.scoped() => 0,
            0 => u32::MAX,
            _ if self.weighs_every_holder() => u32::MAX,
            sample => sample,
        }
    }

    fn asked_by_row(&self, folded: bool) -> bool {
        let behind = |needs: Needs| needs.affinity || needs.session_in_flight;
        let later = self.filters.iter().any(|filter| behind(filter.needs()));
        let called = || !self.scoped() && self.filters.iter().all(|filter| filter.row_wise());
        !later && (folded || called())
    }

    fn reads_sent_alone(&self) -> bool {
        let needs = || self.scorers.iter().map(|stage| stage.scorer.needs());
        needs().any(|needs| needs.sent_prefixes)
            && !needs().any(|needs| needs.events && needs.token_hashes)
    }

    fn reads_tree_alone(&self) -> bool {
        let holders = |needs: Needs| needs.events && needs.token_hashes;
        self.reads_sent_alone()
            && !self.filters.iter().any(|filter| holders(filter.needs()))
            && !holders(self.picker.needs())
    }

    fn named_by(&self, folded: Option<RowTests>) -> NamedBy {
        let cap = self.named_cap();
        let mut rules = self.warm_rules();
        let first = rules.next();
        let rule = first.filter(|&first| rules.all(|rule| rule == first));
        let held = match folded {
            _ if !self.asked_by_row(folded.is_some()) => Held::Unasked,
            Some(tests) => Held::Folded(tests),
            None => Held::Called,
        };
        let needs = self.needs();
        NamedBy {
            cap,
            rule,
            sent: needs.affinity && needs.sent_prefixes,
            sent_alone: self.reads_sent_alone(),
            tree_alone: self.reads_tree_alone(),
            sizes_sends: false,
            accounting: 0,
            held,
        }
    }

    pub(super) fn sized_plugins(&self, f: &mut dyn FnMut(usize)) {
        for w in &self.scorers {
            sized_plugins_of(&*w.scorer, f);
        }
        sized_plugins_of(&*self.picker, f);
    }

    /// Whether any stage holds a [`DecisionScope`].
    pub fn scoped(&self) -> bool {
        self.scopes().next().is_some()
    }

    fn scopes(&self) -> impl Iterator<Item = &dyn DecisionScope> {
        self.filters
            .iter()
            .filter_map(|f| f.scope())
            .chain(self.scorers.iter().filter_map(|w| w.scorer.scope()))
            .chain(self.picker.scope())
    }

    fn refuses_by_reports(&self) -> bool {
        self.filters.iter().any(|f| f.refuses_by_reports())
            || self.scorers.iter().any(|w| w.scorer.refuses_by_reports())
            || self.picker.refuses_by_reports()
    }

    pub(crate) fn places_by_key_text(&self) -> bool {
        let mut scorers = self.scorers.iter();
        scorers.any(|stage| stage.scorer.places_by_key_text())
    }

    #[cold]
    #[inline(never)]
    fn open<'a>(
        &'a self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        pool: &PoolFacts<'_>,
    ) -> Opened<'a> {
        // If an open unwinds, the scopes whose open returned are closed, and neither the scope that
        // panicked nor any after it.
        let mut opening = Opening {
            profile: self,
            returned: 0,
        };
        for scope in self.scopes() {
            scope.open(facts, candidates, pool);
            opening.returned += 1;
        }
        // Every open returned: the decision's guard closes them all.
        opening.returned = 0;
        Opened(self)
    }
}

struct Opened<'a>(&'a Profile);

impl Drop for Opened<'_> {
    fn drop(&mut self) {
        close_scopes(self.0);
    }
}

thread_local! {
    static SHADOW_RUN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The mark stands from ahead of the opens until every scope is closed, on the one thread the
/// decision runs on.
pub(crate) struct ShadowRun {
    was: bool,
}

impl ShadowRun {
    fn enter() -> Self {
        Self {
            was: SHADOW_RUN.replace(true),
        }
    }

    #[cfg(feature = "wasm")]
    pub(crate) fn on_this_thread() -> bool {
        SHADOW_RUN.get()
    }
}

impl Drop for ShadowRun {
    fn drop(&mut self) {
        SHADOW_RUN.set(self.was);
    }
}

thread_local! {
    static ACTIVE_SESSION_PINS: std::cell::Cell<(usize, SessionPins)> =
        const { std::cell::Cell::new((0, [WorkerId(0); 2])) };
}

pub(super) struct SessionPinsGuard {
    was: (usize, SessionPins),
}

impl SessionPinsGuard {
    #[inline]
    pub(super) fn enter(facts: &RequestFacts<'_>, pins: SessionPins) -> Self {
        let armed = (std::ptr::from_ref(facts).addr(), pins);
        let was = ACTIVE_SESSION_PINS.replace(armed);
        Self { was }
    }
}

impl Drop for SessionPinsGuard {
    #[inline]
    fn drop(&mut self) {
        ACTIVE_SESSION_PINS.set(self.was);
    }
}

/// The pins armed for this very record, or empty: any other record, a copy of it too, reads none.
#[inline]
pub(crate) fn active_session_pins(facts: &RequestFacts<'_>) -> SessionPins {
    let (armed, pins) = ACTIVE_SESSION_PINS.get();
    if armed != std::ptr::from_ref(facts).addr() {
        return [WorkerId(0); 2];
    }
    pins
}

/// The fields drop in their order: the scopes close first, and the mark stands until they are
/// closed.
struct ShadowScope<'a> {
    _opened: Opened<'a>,
    _run: ShadowRun,
}

/// Each close runs under a catch; where a panic is already unwinding, a close's panic stops here,
/// since letting it out would end the process.
#[cold]
#[inline(never)]
fn close_scopes(profile: &Profile) {
    let mut first = None;
    for scope in profile.scopes() {
        let closed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| scope.close()));
        let Err(payload) = closed else { continue };
        if first.is_none() && !std::thread::panicking() {
            first = Some(payload);
        } else {
            release(payload);
        }
    }
    if let Some(payload) = first {
        std::panic::resume_unwind(payload);
    }
}

struct Opening<'a> {
    profile: &'a Profile,
    returned: usize,
}

impl Drop for Opening<'_> {
    fn drop(&mut self) {
        for scope in self.profile.scopes().take(self.returned) {
            contained(|| scope.close());
        }
    }
}

/// Runs `f` where a panic of it must stop: on a path already unwinding, or behind a caught panic
/// its caller resumes.
pub(crate) fn contained(f: impl FnOnce()) {
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        release(payload);
    }
}

const RELEASE_DEPTH: usize = 4;

/// A payload's own destructor can panic, so the drop runs under a catch; only a payload past
/// [`RELEASE_DEPTH`] is forgotten. Nested releases inside a payload's destructor share this
/// thread's depth and aggregate budget (`RELEASE_DEPTH - 1` nested drops per outermost release or
/// drain), so re-entrant destructors across many workers cannot fan out exponentially.
#[cold]
#[inline(never)]
pub(crate) fn release(payload: Box<dyn Any + Send>) {
    release_all(std::iter::once(payload));
}

#[cold]
#[inline(never)]
pub(crate) fn release_all(payloads: impl IntoIterator<Item = Box<dyn Any + Send>>) {
    thread_local! {
        static ACTIVE: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }
    struct Restore(usize, bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = ACTIVE.try_with(|s| {
                s.set(if self.1 { (0, 0) } else { (self.0, s.get().1) });
            });
        }
    }
    let Ok(entry) = ACTIVE.try_with(|s| s.get().0) else {
        payloads.into_iter().for_each(std::mem::forget);
        return;
    };
    let outer = entry == 0;
    let _outer = Restore(entry, outer);
    for payload in payloads {
        let mut next = Some(payload);
        let mut nested = !outer;
        while let Some(payload) = next.take() {
            let Ok((depth, used)) = ACTIVE.try_with(std::cell::Cell::get) else {
                std::mem::forget(payload);
                break;
            };
            let next_used = if nested {
                if used >= RELEASE_DEPTH - 1 {
                    std::mem::forget(payload);
                    break;
                }
                used + 1
            } else {
                used
            };
            let _step = Restore(depth, false);
            let _ = ACTIVE.try_with(|s| s.set((depth + 1, next_used)));
            next = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))).err();
            nested = true;
        }
    }
}

/// Per-decision scratch the framework owns; kept by the host per thread so a decision allocates
/// nothing after the first.
#[derive(Debug, Default)]
pub struct Scratch {
    single: Buffers,
    decode: Buffers,
    classes: Vec<u32>,
    marks: ClassBits,
    firsts: Vec<u32>,
    among_first: bool,
    encode: Option<Box<encode::EncodeScratch>>,
    sessions_found: SessionsFound,
    decode_found: SessionsFound,
    found: Option<u32>,
    #[cfg(debug_assertions)]
    kept_last: bool,
    /// The list the last pair's decision or encode decision made with
    /// this scratch shed its request over, where it says one
    /// ([`Self::shed_over`]).
    shed_over: Option<ShedOver>,
    /// The last pair's prefill set key, `0` when none. [`Self::prefill_turn`] reads no other
    /// source, so a decision that sets `single.turned` sets this key too.
    #[cfg(feature = "in-process")]
    prefill_key: u32,
}

/// The list a decision shed its request over, by the decision's own word
/// ([`Scratch::shed_over`]). A decision says one of its shed as
/// saturated, under a binding that sheds a list wholly over its
/// thresholds, and under no other. An encode decision says a list of two
/// sheds with no endpoint too, both under the places' name: its encoders
/// ([`Self::Encoders`]), and its decodes ([`Self::Decodes`]). A shed's
/// trace does not say it: a pair's shed made over its decodes carries the
/// prefill's trace, as one made over its prefills does.
///
/// A pair's decision that sheds behind its prefill side's shed is
/// saturated exactly where the list the gateway's own pair selection
/// judges is wholly over its thresholds, by that selection's own count
/// (`vetoed::Half::count`), and it says that list: no such shed is
/// saturated with no word, and none says a word the count does not bear.
///
/// That holds over whole lists. Behind a part of a list
/// ([`PairPools::part`]) the question is not asked, and the stage that
/// ended the pass names the shed. A shed the overload veto named says
/// its list there as it did before the question stood: the prefills
/// that pair where no prefill stands, and else the decode list whole,
/// each where wholly over its thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShedOver {
    Encoders,
    Prefills,
    Decodes,
}

/// The table as a keeping decision read it: its commit then moves the pins, so that request's
/// shadow takes these and not the table.
#[derive(Clone, Copy, Debug, Default)]
struct SessionsFound {
    /// A key of `0` is no reading: a present key is never `0`.
    key: u64,
    now_micros: u64,
    seed: u64,
    pins: [WorkerId; 2],
    stood: bool,
    standing: [WorkerId; 2],
}

impl SessionsFound {
    fn is_of(&self, key: u64, facts: &RequestFacts<'_>) -> bool {
        self.key == key && self.now_micros == facts.now_micros && self.seed == facts.seed
    }

    fn record(&mut self, key: u64, facts: &RequestFacts<'_>, pins: SessionPins) {
        self.key = key;
        self.now_micros = facts.now_micros;
        self.seed = facts.seed;
        self.pins = pins;
        self.stood = false;
    }

    fn forget(&mut self) {
        self.key = 0;
    }
}

#[derive(Debug, Default)]
struct Buffers {
    kept: Vec<u32>,
    scores: Vec<f32>,
    stage: Vec<f32>,
    /// Also holds pair classes, and in `run_drawn_written` the row indices already written from the
    /// draw, including across the two asks of a `DrawLeft`.
    before_soft: Vec<u32>,
    undoubted: Vec<Candidate>,
    /// No other pass clears this mark, so a decision that reads it clears it first.
    lifted: LiftedVeto,
    room: usize,
    unread: bool,
    first_alone: bool,
    whole: WholeRows,
    turnless: bool,
    counted: Vec<u32>,
    #[cfg(feature = "in-process")]
    left: Option<DrawLeft>,
    #[cfg(feature = "in-process")]
    fallback_reported: bool,
    exclusions: Exclusions,
    #[cfg(feature = "in-process")]
    turned: Option<u16>,
    #[cfg(feature = "in-process")]
    partners: u32,
    #[cfg(feature = "in-process")]
    kept_turn: Option<u32>,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
struct DrawLeft {
    of: DrawOf,
    state: u64,
    drew: bool,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DrawOf {
    seed: u64,
    instant: u64,
    profile: usize,
    list: (usize, usize),
}

#[cfg(feature = "in-process")]
impl DrawOf {
    fn of(profile: &Arc<Profile>, facts: &RequestFacts<'_>, fixed: &[Candidate]) -> Self {
        Self {
            seed: facts.seed,
            instant: facts.now_micros,
            profile: Arc::as_ptr(profile).addr(),
            list: (fixed.as_ptr().addr(), fixed.len()),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct WholeRows {
    at: usize,
    len: usize,
    key: u64,
}

impl WholeRows {
    /// A count no slice has, so no pass reads it for its rows.
    #[cfg(feature = "in-process")]
    const LEFT: Self = Self {
        at: 0,
        len: usize::MAX,
        key: 0,
    };

    #[cfg(feature = "in-process")]
    fn is_left(&self) -> bool {
        self.len == usize::MAX
    }

    #[cfg(feature = "in-process")]
    fn said(rows: &[Candidate], key: u64) -> Self {
        Self {
            at: rows.as_ptr().addr(),
            len: rows.len(),
            key,
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn take_back(&mut self) {
        self.len = 0;
    }

    /// Matched by the slice's address and count: the front holds those rows shared until its
    /// decisions are answered, and the next borrow takes the word back.
    #[inline(always)]
    fn of(self, candidates: &[Candidate]) -> Option<Self> {
        (self.len == candidates.len() && self.len != 0 && self.at == candidates.as_ptr().addr())
            .then_some(self)
    }
}

impl Buffers {
    #[inline(always)]
    fn traced(&self) -> &[f32] {
        if self.unread {
            &[]
        } else {
            &self.scores
        }
    }

    #[inline(always)]
    fn scores(&self) -> &[f32] {
        &self.scores
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn set_unread(&mut self, unread: bool) {
        self.unread = unread;
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn say_whole(&mut self, rows: &[Candidate], key: u64) {
        self.whole = WholeRows::said(rows, key);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn no_whole(&mut self) {
        self.whole.take_back();
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn leave(&mut self, of: DrawOf, state: u64, drew: bool) {
        self.left = Some(DrawLeft { of, state, drew });
        self.whole = WholeRows::LEFT;
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn forget_draw(&mut self) {
        self.left = None;
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn keep_left(&mut self) {
        if !self.whole.is_left() {
            self.left = None;
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn draw_left(
        &mut self,
        profile: &Arc<Profile>,
        facts: &RequestFacts<'_>,
        fixed: &[Candidate],
    ) -> Option<DrawLeft> {
        let left = self.left.take()?;
        taken_up(left, profile, facts, fixed)
    }

    #[inline(always)]
    fn whole_of(&self, candidates: &[Candidate]) -> Option<WholeRows> {
        self.whole.of(candidates)
    }

    #[cfg(any(test, feature = "in-process"))]
    fn count_among(&mut self, places: &[u32]) {
        self.counted.clear();
        self.counted.extend_from_slice(places);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn count_meeting(&mut self, records: &PoolRecords, demands: Demands, places: &[u32]) {
        let _ = records.meeting(demands, Some(places), &mut self.counted);
    }

    #[inline(always)]
    fn hold_counted_to_vision(&mut self, decodes: &[Candidate]) {
        encode::hold_to_vision(&mut self.counted, decodes);
    }

    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }

    #[inline(always)]
    fn kept_all(&self, rows: usize) -> bool {
        self.kept.len() == rows
    }

    #[inline(never)]
    fn score_turned(
        &mut self,
        profile: Planned<'_>,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        targets: &mut Targets,
        set: u64,
    ) {
        score_and(
            profile,
            facts,
            candidates,
            self,
            targets,
            turn_by_key(profile, facts, candidates, set),
        );
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn keeps(&self, row: u32) -> bool {
        self.kept.contains(&row)
    }

    #[inline(always)]
    fn survivors(&self) -> Survivors {
        Survivors::counted(self.kept.len() as u32)
    }

    #[inline(always)]
    fn kept_where(&self, mut test: impl FnMut(u32) -> bool) -> Option<u32> {
        self.kept.iter().copied().find(|&row| {
            #[cfg(test)]
            KEPT_WHERE_TESTED.with(|count| count.set(count.get() + 1));
            test(row)
        })
    }

    /// `sorted` requires `self.kept` strictly ascending; a narrowing picker may have permuted it.
    #[inline(always)]
    fn keeps_row(&self, row: u32, rows: usize, sorted: bool) -> bool {
        if self.kept.is_empty() {
            return false;
        }
        if self.kept.len() == rows {
            return (row as usize) < rows;
        }
        if sorted {
            places::debug_assert_ascending(&self.kept);
            self.kept.binary_search(&row).is_ok()
        } else {
            self.kept.contains(&row)
        }
    }

    #[inline]
    fn kept_id(
        &self,
        candidates: &[Candidate],
        places: Option<&FxHashMap<WorkerId, u32>>,
        id: WorkerId,
        sorted: bool,
    ) -> Option<u32> {
        if let Some(places) = places.filter(|places| places.len() == candidates.len()) {
            match places.get(&id) {
                Some(&row) if candidates.get(row as usize).is_some_and(|c| c.id == id) => {
                    return self.keeps_row(row, candidates.len(), sorted).then_some(row);
                }
                Some(_) => {}
                None => {
                    debug_assert!(
                        !self.any_kept(|k| candidates[k as usize].id == id),
                        "places map misses a kept candidate id"
                    );
                    return None;
                }
            }
        }
        self.kept_where(|i| candidates[i as usize].id == id)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn first_kept<T>(&self, mut of: impl FnMut(u32) -> Option<T>) -> Option<T> {
        self.kept.iter().find_map(|&row| of(row))
    }

    #[inline(always)]
    fn least_kept<T: Ord>(&self, mut of: impl FnMut(u32) -> Option<T>) -> Option<T> {
        self.kept.iter().filter_map(|&row| of(row)).min()
    }

    #[inline(always)]
    fn any_kept(&self, mut test: impl FnMut(u32) -> bool) -> bool {
        self.kept.iter().any(|&row| test(row))
    }

    #[inline(always)]
    fn all_kept(&self, mut test: impl FnMut(u32) -> bool) -> bool {
        self.kept.iter().all(|&row| test(row))
    }

    #[inline(always)]
    fn turned_at(
        &self,
        mut first: impl FnMut(u32) -> bool,
    ) -> Option<impl Iterator<Item = u32> + '_> {
        let at = self.kept.iter().position(|&row| first(row))?;
        let (before, from) = self.kept.split_at(at);
        Some(from.iter().chain(before).copied())
    }

    #[inline(always)]
    fn keep_front(&mut self, rows: usize) {
        self.kept.truncate(rows);
    }

    #[cfg(feature = "in-process")]
    #[expect(
        clippy::too_many_arguments,
        reason = "the profile, index, request/pool facts, rows, kept position, and lifted veto"
    )]
    fn keep_place<const TRACED: bool>(
        &mut self,
        profile: Planned<'_>,
        index: u16,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: &[Candidate],
        place: u32,
        lifted: LiftedVeto,
    ) -> Option<Decision> {
        let turn = if self.kept.get(place as usize) == Some(&place) {
            place as usize
        } else {
            self.kept.binary_search(&place).ok()?
        };
        if !profile.scorers.is_empty() {
            self.combine(profile, facts, rows);
        } else if TRACED {
            self.score_alike();
        }
        let mut targets = Targets::new();
        push_turn(rows, &self.kept, turn, &mut targets);
        let mut trace = if TRACED {
            trace_of(index, facts, pool, rows, &self.kept, self.traced())
        } else {
            Trace::default()
        };
        trace.lifted = lifted;
        Some(Decision::Pick(Pick {
            targets,
            trace,
            session_verdict: SessionVerdict::None,
        }))
    }
    #[inline(always)]
    fn own_by<S: Scorer + ?Sized>(
        &mut self,
        stage: &S,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
    ) -> bool {
        stage.own(facts, pool, candidates, keep, &mut self.kept)
    }

    #[inline(always)]
    fn narrow<P: Picker + ?Sized>(
        &mut self,
        picker: &P,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
    ) -> (usize, usize) {
        let narrowed = picker.narrow(facts, candidates, &mut self.kept);
        let compared = narrowed.compared.min(self.kept.len());
        let alternates = narrowed.alternates.min(self.kept.len() - compared);
        (compared, alternates)
    }

    #[inline(always)]
    fn compared(&self, compared: usize) -> &[u32] {
        &self.kept[..compared]
    }

    #[inline(always)]
    fn alternates(&self, compared: usize, alternates: usize) -> &[u32] {
        &self.kept[compared..compared + alternates]
    }

    #[inline(always)]
    fn no_lift(&mut self) {
        self.lifted = LiftedVeto::None;
    }

    #[inline(always)]
    fn lift_overload(&mut self) {
        self.lifted = LiftedVeto::Overload;
    }

    #[inline(always)]
    fn lift_liveness(&mut self) {
        self.lifted = LiftedVeto::Liveness;
    }

    #[inline(always)]
    fn keep_lifted(
        &mut self,
        lifted: LiftedVeto,
        read: &[Candidate],
        cx: &Constraints<'_>,
        mut stands: impl FnMut(&Candidate) -> bool,
    ) {
        self.reserve_empty(read.len());
        self.open(read, cx);
        self.retain(|at| stands(&read[at as usize]));
        self.lifted = lifted;
    }

    /// A pass empties the list ahead of each set it writes: `open`, `keep_rows` and `keep_among`
    /// write behind the rows that stand and empty nothing.
    #[inline(always)]
    fn keep_none(&mut self) {
        self.kept.clear();
    }

    #[inline(always)]
    fn open(&mut self, candidates: &[Candidate], cx: &Constraints<'_>) {
        places::open(&mut self.kept, candidates, cx);
    }

    #[inline(always)]
    fn keep_rows(&mut self, rows: impl IntoIterator<Item = u32>) {
        self.kept.extend(rows);
    }

    #[inline(always)]
    fn keep_among(&mut self, rows: &[u32], mut keep: impl FnMut(u32) -> bool) {
        for &row in rows {
            if keep(row) {
                self.kept.push(row);
            }
        }
    }

    #[inline(always)]
    fn reset_exclusions(&mut self) {
        self.exclusions.reset();
    }

    #[inline(always)]
    fn reserve_exclusions(
        &mut self,
        rows: Option<RowTests>,
        tried: &[WorkerId],
        excluded: &[WorkerId],
    ) {
        if needs_index(tried, excluded) && rows.is_none_or(RowTests::tests_tried) {
            self.exclusions.reserve(tried.len(), excluded.len());
        }
    }

    #[inline(always)]
    fn keep_folded(
        &mut self,
        tests: RowTests,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
    ) -> bool {
        keep_folded(tests, facts, candidates, cx, self)
    }

    #[inline(always)]
    fn keep_held(
        &mut self,
        tests: RowTests,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
    ) -> bool {
        keep_held(tests, facts, candidates, cx, self)
    }

    #[inline(always)]
    fn keep_side_folded(
        &mut self,
        tests: RowTests,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        classes: &[u32],
        cx: &Constraints<'_>,
    ) -> bool {
        keep_side_folded(tests, facts, candidates, classes, cx, self)
    }

    #[inline(always)]
    fn keep_side_held(
        &mut self,
        tests: RowTests,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        classes: &[u32],
        cx: &Constraints<'_>,
    ) -> bool {
        keep_side_held(tests, facts, candidates, classes, cx, self)
    }

    #[inline(always)]
    fn reserve_empty(&mut self, rows: usize) {
        self.reserve(rows);
        self.kept.clear();
    }

    #[inline(always)]
    fn draw_first<P: Picker + ?Sized>(
        &mut self,
        picker: &P,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        draw: &mut Draw,
    ) -> bool {
        picker.draw_first(facts, pool, candidates, keep, &mut self.kept, draw)
    }

    /// The rows drawn stand where a soft filter's rows stood, which nothing reads behind the
    /// filters, and the rows kept stay as they are.
    #[inline(always)]
    fn draw_turn<P: Picker + ?Sized>(
        &mut self,
        picker: &P,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        mut passes: impl FnMut(&Candidate) -> bool,
        draw: &mut Draw,
    ) -> bool {
        let Self {
            kept,
            before_soft: drawn,
            ..
        } = self;
        drawn.clear();
        let all = kept.len() == candidates.len();
        let mut keeps = |row: &Candidate| {
            let passed = passes(row);
            let at = candidates.element_offset(row);
            passed && (all || at.is_some_and(|at| kept.contains(&(at as u32))))
        };
        picker.draw_first(facts, pool, candidates, &mut keeps, drawn, draw)
    }

    #[inline(always)]
    fn drawn(&self) -> &[u32] {
        &self.before_soft
    }

    #[inline(always)]
    fn join_named(
        &mut self,
        facts: &RequestFacts<'_>,
        named: &AffinityRows<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
    ) -> (f32, bool) {
        join_named(facts, named, candidates, keep, &mut self.kept)
    }

    #[inline(always)]
    fn join_or_none(
        &mut self,
        facts: &RequestFacts<'_>,
        named: &AffinityRows<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
    ) -> Option<(f32, bool)> {
        join_or_none(facts, named, candidates, keep, &mut self.kept)
    }

    #[inline(always)]
    fn retain(&mut self, mut keep: impl FnMut(u32) -> bool) {
        self.kept.retain(|&row| keep(row));
    }

    #[inline(always)]
    fn retain_by<F: Filter + ?Sized>(
        &mut self,
        filter: &F,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
    ) {
        filter.retain(facts, candidates, cx, &mut self.kept);
        places::debug_assert_ascending(&self.kept);
    }

    /// The rows are copied to the backup and back, not swapped: a swap would hand the rows kept the
    /// backup's smaller buffer.
    #[inline(always)]
    fn retain_soft<H>(
        &mut self,
        soft: &H,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
    ) where
        H: Deref<Target = dyn Filter>,
    {
        self.before_soft.clear();
        self.before_soft.extend_from_slice(&self.kept);
        if needs_index(facts.tried, cx.excluded) {
            self.retain_soft_indexed(soft, facts, candidates, cx);
        } else {
            soft.retain(facts, candidates, cx, &mut self.kept);
        }
        if self.kept.is_empty() {
            self.kept.extend_from_slice(&self.before_soft);
        }
        places::debug_assert_ascending(&self.kept);
    }

    #[cold]
    #[inline(never)]
    fn retain_soft_indexed<H>(
        &mut self,
        soft: &H,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
    ) where
        H: Deref<Target = dyn Filter>,
    {
        let filter: &dyn Filter = &**soft;
        if (filter as &dyn Any).is::<NotTried>() && self.kept.len() > NOT_TRIED_INDEX_MIN_KEPT {
            self.exclusions
                .retain_not_tried(facts.tried, cx.excluded, candidates, &mut self.kept);
            return;
        }
        self.retain_by(filter, facts, candidates, cx);
    }

    #[inline(always)]
    fn name_row(&mut self, number: u32, counted: Option<Counted<'_>>) -> bool {
        named_row(&mut self.kept, &self.counted, number, counted)
    }

    #[inline(always)]
    fn combine(
        &mut self,
        profile: Planned<'_>,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
    ) -> TieBand {
        combine(
            profile,
            facts,
            candidates,
            &self.kept,
            &mut self.scores,
            &mut self.stage,
        )
    }

    #[inline(always)]
    fn combine_compared(
        &mut self,
        profile: Planned<'_>,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        compared: usize,
    ) -> TieBand {
        combine(
            profile,
            facts,
            candidates,
            &self.kept[..compared],
            &mut self.scores,
            &mut self.stage,
        )
    }

    #[inline(always)]
    fn combine_drawn(
        &mut self,
        profile: Planned<'_>,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
    ) -> TieBand {
        combine(
            profile,
            facts,
            candidates,
            &self.before_soft,
            &mut self.scores,
            &mut self.stage,
        )
    }

    #[inline(always)]
    fn combine_ranked(
        &mut self,
        profile: Planned<'_>,
        order: Order,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        compared: usize,
    ) -> (TieBand, usize) {
        let least = self.least_front();
        combine_ranked(
            profile,
            order,
            facts,
            candidates,
            &self.kept[..compared],
            &mut self.scores,
            &mut self.stage,
            &mut self.before_soft,
            least,
        )
    }

    #[inline(always)]
    const fn least_front(&self) -> usize {
        if self.first_alone {
            1
        } else {
            MAX_TARGETS
        }
    }

    #[inline(always)]
    fn front(&mut self, few: usize) -> (&[u32], &[f32]) {
        let (asked, places) = self.before_soft.split_at(few);
        self.stage.clear();
        self.stage
            .extend(places.iter().take(few).map(|&at| self.scores[at as usize]));
        (asked, &self.stage)
    }

    #[inline(always)]
    fn one_in_front(&self) -> u32 {
        self.before_soft[0]
    }

    #[inline(always)]
    fn score_alike(&mut self) {
        self.scores.clear();
        self.scores.resize(self.kept.len(), 0.0);
    }

    /// Sized and not cleared: only for a scorer that writes every score it is handed.
    #[inline(always)]
    fn size_scores(&mut self) {
        self.scores.resize(self.kept.len(), 0.0);
    }

    #[inline(always)]
    fn score_by<S: Scorer + ?Sized>(
        &mut self,
        scorer: &S,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
    ) -> TieBand {
        debug_assert_eq!(
            self.scores.len(),
            self.kept.len(),
            "a score for every row kept"
        );
        scorer.score(facts, candidates, &self.kept, &mut self.scores)
    }

    fn reserve(&mut self, rows: usize) {
        if self.room < rows {
            self.grow(rows);
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self, rows: usize) {
        fn room<T>(buffer: &mut Vec<T>, rows: usize) {
            buffer.reserve(rows.saturating_sub(buffer.len()));
        }
        let stage_rows = rows.max(rows.min(STAGE_BATCH_MAX_ROWS).saturating_mul(STAGE_BATCH));
        room(&mut self.kept, rows);
        room(&mut self.scores, rows);
        room(&mut self.stage, stage_rows);
        room(&mut self.before_soft, rows);
        self.room = rows;
    }
}

impl Scratch {
    pub fn new() -> Self {
        Self::default()
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn count_among(&mut self, places: &[u32]) {
        self.decode.count_among(places);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn count_meeting(
        &mut self,
        records: &PoolRecords,
        demands: Demands,
        places: &[u32],
    ) {
        self.decode.count_meeting(records, demands, places);
    }

    #[inline(always)]
    pub(crate) fn hold_counted_to_vision(&mut self, decodes: &[Candidate]) {
        self.decode.hold_counted_to_vision(decodes);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn unread(&mut self, unread: bool) {
        self.single.set_unread(unread);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn first_alone(&mut self, first_alone: bool) {
        self.single.first_alone = first_alone;
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn forget_draw(&mut self) {
        self.single.forget_draw();
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn keep_left(&mut self) {
        self.single.keep_left();
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn whole(&mut self, rows: &[Candidate], key: u64) {
        self.single.say_whole(rows, key);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn whole_prefills(&mut self, rows: &[Candidate], key: u64) {
        self.single.say_whole(rows, key);
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn whole_decodes(&mut self, rows: &[Candidate], key: u64) {
        self.decode.say_whole(rows, key);
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn turnless(&mut self, sides: [bool; 2]) {
        self.single.turnless = sides[0];
        self.decode.turnless = sides[1];
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn prefill_turn(&self) -> Option<PrefillOrigin> {
        let (profile, set_key) = (self.single.turned?, self.prefill_key);
        (set_key != 0).then_some(PrefillOrigin { profile, set_key })
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn decode_turn(&self) -> Option<DecodeOrigin> {
        self.decode.turned.map(|profile| DecodeOrigin {
            profile,
            among_first: self.among_first,
        })
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn set_decode_turn(&mut self, turn: Option<DecodeOrigin>) {
        self.decode.turned = turn.map(|origin| {
            self.among_first = origin.among_first;
            origin.profile
        });
        if turn.is_none() {
            (self.single.partners, self.decode.partners) = (0, 0);
            (self.single.turned, self.prefill_key) = (None, 0);
            (self.single.kept_turn, self.decode.kept_turn) = (None, None);
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn pair_turns(&self) -> PairTurns {
        (self.prefill_turn(), self.decode_turn())
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn set_pair_turns(&mut self, (prefill, decode): PairTurns) {
        self.set_decode_turn(decode);
        self.single.turned = prefill.map(|o| o.profile);
        self.prefill_key = prefill.map_or(0, |o| o.set_key);
    }

    /// Whether the last decision of a pair made with this scratch kept a
    /// place ([`Self::found`]): the binding it ran under names a shadow
    /// for a side of its pair. A host asks a pair's side shadows only
    /// behind this one read ([`Engine::shadow_found`]). So a pair whose
    /// binding names none pays this test and nothing more of them,
    /// whatever another binding of the document names.
    ///
    /// A decision that answered ahead of its lookup wrote nothing, and the
    /// word is then an earlier decision's. The shadows' own first test
    /// turns such a request away: no profile made its decision.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn sides_shadowed(&self) -> bool {
        self.found.is_some()
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn no_whole(&mut self) {
        self.single.no_whole();
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn no_whole_sides(&mut self) {
        self.single.no_whole();
        self.decode.no_whole();
    }

    /// The word is read only behind such a decision's shed; a request answered ahead of both
    /// decisions leaves the word of the one before.
    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(
            dead_code,
            reason = "the one reader is the engine over worker lists, built under `in-process`"
        )
    )]
    pub(crate) fn shed_over(&self) -> Option<ShedOver> {
        self.shed_over
    }
}

#[derive(Debug, Default)]
struct ClassBits {
    words: Vec<u64>,
}

impl ClassBits {
    fn reset(&mut self, width: usize) {
        self.words.clear();
        self.words.resize(width.div_ceil(64), 0);
    }

    /// A number the set was not sized for is left out.
    fn insert(&mut self, class: u32) -> bool {
        let Some(word) = self.words.get_mut(class as usize / 64) else {
            return false;
        };
        *word |= 1 << (class % 64);
        true
    }

    fn has(&self, class: u32) -> bool {
        Self::has_in(&self.words, class)
    }

    fn words(&self) -> &[u64] {
        &self.words
    }

    fn has_in(words: &[u64], class: u32) -> bool {
        words
            .get(class as usize / 64)
            .is_some_and(|word| word >> (class % 64) & 1 == 1)
    }

    fn classes(&self) -> impl Iterator<Item = u32> + '_ {
        self.words.iter().zip(0u32..).flat_map(|(&word, at)| {
            std::iter::successors((word != 0).then_some(word), |&left| {
                let left = left & (left - 1);
                (left != 0).then_some(left)
            })
            .map(move |left| at * 64 + left.trailing_zeros())
        })
    }
}

#[inline(always)]
fn combine(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &mut Vec<f32>,
    stage: &mut Vec<f32>,
) -> TieBand {
    combine_stages(profile, facts, candidates, kept, scores, stage)
}

#[inline(always)]
fn score_and_pick<const TURNLESS: bool>(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    targets: &mut Targets,
) {
    score_and(
        profile,
        facts,
        candidates,
        buf,
        targets,
        |kept, scores, band, targets| {
            let picker = &profile.picker;
            if TURNLESS {
                let set = RoundRobin::set_key(candidates, kept);
                let set = RoundRobin::key_with(set, TURNLESS_NAME);
                let turn = picker.pick_among(set, kept.len());
                push_turn(candidates, kept, turn, targets);
            } else {
                picker.pick(facts, candidates, kept, scores, band, targets);
            }
        },
    );
}

#[inline(always)]
fn score_and(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    targets: &mut Targets,
    pick: impl FnOnce(&[u32], &[f32], TieBand, &mut Targets),
) {
    let (compared, alternates) = buf.narrow(&*profile.picker, facts, candidates);
    let band = buf.combine_compared(profile, facts, candidates, compared);
    let before = targets.len();
    pick(buf.compared(compared), buf.scores(), band, targets);
    if targets.len() == before {
        return;
    }
    for &i in buf
        .alternates(compared, alternates)
        .iter()
        .take(MAX_TARGETS)
    {
        targets.push(target_of(&candidates[i as usize]));
    }
}

fn bandless(weighted: &WeightedScorer, band: TieBand) -> bool {
    weighted.scorer.spread() != ScoreSpread::Alike || band.0 == 0.0
}

fn as_said(spread: ScoreSpread, said: ScoreFront, stage: &[f32]) -> bool {
    let ceilings = stage.iter().filter(|&&value| value >= 1.0).count();
    match said {
        ScoreFront::Unsaid | ScoreFront::Whole => true,
        ScoreFront::Alike => ceilings == stage.len(),
        ScoreFront::At(n) => {
            let step = match spread {
                ScoreSpread::Levels(step) => step,
                ScoreSpread::Any | ScoreSpread::Alike => 0.0,
            };
            ceilings == n as usize
                && stage
                    .iter()
                    .all(|&value| value >= 1.0 || value <= 1.0 - step)
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "combine's inputs, the build's word, the list of the rows in front and a front's least count"
)]
fn combine_ranked(
    profile: Planned<'_>,
    order: Order,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &mut Vec<f32>,
    stage: &mut Vec<f32>,
    tied: &mut Vec<u32>,
    least: usize,
) -> (TieBand, usize) {
    let rows = kept.len();
    scores.clear();
    scores.resize(rows, 0.0);
    if tied.capacity() < rows {
        tied.reserve(rows - tied.len());
    }
    if rows == 0 {
        return (TieBand::NORMALIZED, 0);
    }
    let stages = &profile.scorers[..];
    let shares = profile.shares();
    let ranks = usize::from(order.ranks).min(stages.len());
    let mut band = 0.0f32;
    let mut held = 0.0f32;
    let mut front = ScoreFront::Alike;
    let mut i = 0;
    while i < ranks {
        let weighted = &stages[i];
        let share = shares[i];
        i += 1;
        if order.alike(i - 1) {
            held += share;
            continue;
        }
        stage.clear();
        stage.resize(rows, 0.0);
        let (mut stage_band, mut said) = weighted
            .scorer
            .score_front(facts, candidates, kept, kept, stage);
        if said == ScoreFront::Whole {
            // A row the plain answer leaves unwritten must read zero, as in the zeroed buffer the
            // whole pass hands.
            stage.fill(0.0);
            stage_band = weighted.scorer.score(facts, candidates, kept, stage);
            said = ScoreFront::Unsaid;
        }
        if said == ScoreFront::Unsaid && least < MAX_TARGETS {
            said = ScoreFront::of(weighted.scorer.spread(), stage);
        }
        debug_assert!(
            as_said(weighted.scorer.spread(), said, stage),
            "{} said {said:?} of scores that read otherwise",
            weighted.scorer.name()
        );
        band += share * stage_band.0.clamp(0.0, 1.0);
        if said == ScoreFront::Alike {
            held += share;
            continue;
        }
        for (sum, value) in scores.iter_mut().zip(stage.iter()) {
            *sum = held + share * value.clamp(0.0, 1.0);
        }
        front = said;
        break;
    }
    match front {
        ScoreFront::Alike => scores.fill(held),
        ScoreFront::At(n)
            if order.fronts(i - 1)
                && n as usize >= least
                && n as usize * 2 <= rows
                && i < stages.len() =>
        {
            let n = n as usize;
            // The list is filled only as it grows: every entry read was written for this decision
            // first.
            if tied.len() < 2 * n {
                tied.resize(2 * n, 0);
            }
            let (asked, places) = tied[..2 * n].split_at_mut(n);
            let mut next = 0;
            for (at, &value) in stage.iter().enumerate() {
                if value >= 1.0 && next < n {
                    asked[next] = kept[at];
                    places[next] = at as u32;
                    next += 1;
                }
            }
            if next == n {
                if n == 1 && band <= order.room {
                    return (TieBand(band), 1);
                }
                let decided = combine_few(
                    profile, order, facts, candidates, kept, scores, stage, tied, n, i, band,
                );
                if let Some(decided) = decided {
                    return decided;
                }
            }
        }
        ScoreFront::At(_) | ScoreFront::Unsaid | ScoreFront::Whole => {}
    }
    for at in i..stages.len() {
        let (weighted, share) = (&stages[at], shares[at]);
        if order.alike(at) {
            scores.iter_mut().for_each(|sum| *sum += share);
            continue;
        }
        stage.clear();
        stage.resize(rows, 0.0);
        let stage_band = weighted.scorer.score(facts, candidates, kept, stage);
        debug_assert!(
            bandless(weighted, stage_band),
            "{} orders nothing and returned a band",
            weighted.scorer.name()
        );
        band += share * stage_band.0.clamp(0.0, 1.0);
        for (sum, value) in scores.iter_mut().zip(stage.iter()) {
            *sum += share * value.clamp(0.0, 1.0);
        }
    }
    (TieBand(band), 0)
}

#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "combine's inputs and what the ranks before left"
)]
fn combine_few(
    profile: Planned<'_>,
    order: Order,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &mut [f32],
    stage: &mut Vec<f32>,
    tied: &mut [u32],
    mut few: usize,
    from: usize,
    mut band: f32,
) -> Option<(TieBand, usize)> {
    let first = few;
    debug_assert!(
        stage.capacity() >= 2 * first,
        "the stage's buffer holds a score for every row"
    );
    stage.clear();
    stage.resize(2 * first, 0.0);
    let (outs, sums) = stage.split_at_mut(first);
    for (sum, &place) in sums.iter_mut().zip(&tied[first..2 * first]) {
        *sum = scores[place as usize];
    }
    let last = profile.scorers.len() - 1;
    let mut whole = false;
    let mut level = true;
    let (stages, shares) = (&profile.scorers[from..], &profile.shares()[from..]);
    for (off, (weighted, &share)) in stages.iter().zip(shares).enumerate() {
        let i = from + off;
        if order.alike(i) {
            for sum in &mut sums[..few] {
                *sum += share;
            }
            continue;
        }
        // A row a stage leaves unwritten reads nothing, as in the zeroed
        // buffer the whole pass hands: not the score of the stage before.
        let out = &mut outs[..few];
        out.fill(0.0);
        let asked = &tied[..few];
        let (stage_band, said) = weighted
            .scorer
            .score_front(facts, candidates, kept, asked, out);
        debug_assert!(
            bandless(weighted, stage_band),
            "{} orders nothing and returned a band",
            weighted.scorer.name()
        );
        if said == ScoreFront::Whole {
            whole = true;
            break;
        }
        debug_assert!(
            as_said(weighted.scorer.spread(), said, out),
            "{} said {said:?} of scores that read otherwise",
            weighted.scorer.name()
        );
        band += share * stage_band.0.clamp(0.0, 1.0);
        for (sum, value) in sums[..few].iter_mut().zip(out.iter()) {
            *sum += share * value.clamp(0.0, 1.0);
        }
        match said {
            ScoreFront::At(front) if level && order.fronts(i) && i < last => {
                let left = fewer(out, tied, sums, few, front as usize);
                level = left < few || front as usize == few;
                few = left;
            }
            ScoreFront::Alike => {}
            ScoreFront::At(_) | ScoreFront::Unsaid | ScoreFront::Whole => level = false,
        }
    }
    if whole || band > order.room {
        return None;
    }
    for (&sum, &place) in sums[..few].iter().zip(&tied[few..2 * few]) {
        scores[place as usize] = sum;
    }
    Some((TieBand(band), few))
}

fn fewer(stage: &[f32], tied: &mut [u32], sums: &mut [f32], few: usize, front: usize) -> usize {
    let at = stage.iter().filter(|&&value| value >= 1.0).count();
    if at != front || front < MAX_TARGETS || front * 2 > few {
        return few;
    }
    // The candidates and their sums first, then the places: each is written
    // at or before the entry it is read from.
    let mut next = 0;
    for at in 0..few {
        if stage[at] >= 1.0 {
            tied[next] = tied[at];
            sums[next] = sums[at];
            next += 1;
        }
    }
    let mut next = 0;
    for at in 0..few {
        if stage[at] >= 1.0 {
            tied[front + next] = tied[few + at];
            next += 1;
        }
    }
    front
}

#[inline(never)]
fn run_ranked(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    let profile = engine.planned_at(index);
    let candidates = set.candidates;
    if let Some(emptied_by) = filter(profile, facts, cx, buf, set) {
        return single_emptied(
            profile, index, facts, pool, candidates, emptied_by, buf, None,
        );
    }
    rank_survivors(engine, index, facts, pool, candidates, buf)
}

#[inline(never)]
fn rank_survivors(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
) -> Decision {
    let at = usize::from(index);
    let (profile, order) = (engine.planned_at(index), engine.orders[at]);
    let (compared, alternates) = buf.narrow(&*profile.picker, facts, candidates);
    let (band, few) = buf.combine_ranked(profile, order, facts, candidates, compared);

    let mut targets = Targets::new();
    if few == 0 {
        profile.picker.pick(
            facts,
            candidates,
            buf.compared(compared),
            buf.scores(),
            band,
            &mut targets,
        );
    } else if few == 1 {
        let row = buf.one_in_front();
        targets.push(target_of(&candidates[row as usize]));
    } else {
        let (asked, sums) = buf.front(few);
        profile
            .picker
            .pick(facts, candidates, asked, sums, band, &mut targets);
    }
    let trace = trace_of(index, facts, pool, candidates, &buf.kept, buf.traced());
    if targets.is_empty() {
        return shed(ShedReason::PolicyDeclined, profile.picker.name(), trace);
    }
    for &i in buf
        .alternates(compared, alternates)
        .iter()
        .take(MAX_TARGETS)
    {
        targets.push(target_of(&candidates[i as usize]));
    }
    Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    })
}

/// Class 0 is outside any pairing, whatever a list names.
fn classed(classes: &[u32], class: u32) -> bool {
    class != 0 && classes.binary_search(&class).is_ok()
}

fn only(classes: &[u32]) -> Option<u32> {
    match classes {
        [one] if *one != 0 => Some(*one),
        _ => None,
    }
}

#[cfg(test)]
thread_local! {
    static STANDALONE_HEALTHY_RETAINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn standalone_healthy_retains() -> usize {
    STANDALONE_HEALTHY_RETAINS.with(std::cell::Cell::get)
}

#[inline(always)]
pub(crate) fn retain_healthy_rows<P>(
    kept: &mut Vec<u32>,
    mut before_soft: Option<&mut Vec<u32>>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    prepare: impl FnOnce() -> P,
    mut keep: impl FnMut(&mut P, &Candidate) -> bool,
) -> bool {
    let (mut any, mut write, mut backed, stalled) = (false, 0usize, false, !cx.stalled.is_empty());
    let mut mask = AscendingMask::new(cx.stalled);
    let mut state: Option<P> = None;
    let mut prep = Some(prepare);
    for read in 0..kept.len() {
        let i = kept[read];
        let c = &candidates[i as usize];
        if c.health.routable_ignoring_overload() && !(stalled && mask.contains(i)) {
            any = true;
            let state = match &mut state {
                Some(s) => s,
                None => {
                    let Some(f) = prep.take() else {
                        continue;
                    };
                    state.insert(f())
                }
            };
            if keep(state, c) {
                if backed {
                    if let Some(saved) = before_soft.as_deref_mut() {
                        saved.push(i);
                    }
                }
                kept[write] = i;
                write += 1;
            } else if let Some(saved) = before_soft.as_deref_mut() {
                if !backed {
                    saved.clear();
                    saved.extend_from_slice(&kept[..write]);
                    backed = true;
                }
                saved.push(i);
            }
        }
    }
    kept.truncate(write);
    if any && kept.is_empty() {
        if let Some(saved) = before_soft {
            kept.extend_from_slice(saved);
        }
    }
    places::debug_assert_ascending(kept);
    any
}

#[inline(always)]
fn open_set(
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: &Set<'_>,
) -> ControlFlow<Option<&'static str>, bool> {
    let Set {
        candidates,
        class,
        partnered,
        encode,
        ..
    } = *set;
    buf.reserve(candidates.len());
    buf.reserve_exclusions(set.fold, facts.tried, cx.excluded);
    buf.keep_none();
    let mut intact = false;
    match class {
        Some(classes) if places::stated(cx) => {
            buf.open(candidates, cx);
            buf.retain(|i| classed(classes, candidates[i as usize].pair_class));
            if buf.is_empty() {
                return ControlFlow::Break(Some(PARTNERS));
            }
            if let Some(number) = cx.target_worker {
                let counted = cx.counted.then_some((candidates, classes));
                if !buf.name_row(number, counted) {
                    return ControlFlow::Break(Some(TARGET_WORKER));
                }
            }
        }
        Some(classes) => {
            let rows = 0..candidates.len() as u32;
            match only(classes) {
                Some(one) => {
                    buf.keep_rows(rows.filter(|&i| candidates[i as usize].pair_class == one));
                }
                None => buf.keep_rows(
                    rows.filter(|&i| classed(classes, candidates[i as usize].pair_class)),
                ),
            }
            if buf.is_empty() {
                return ControlFlow::Break(Some(PARTNERS));
            }
        }
        None if places::stated(cx) => {
            if open_held(facts, cx, buf, set) {
                return ControlFlow::Break(None);
            }
        }
        None => {
            buf.keep_rows(0..candidates.len() as u32);
            intact = true;
        }
    }
    if buf.is_empty() {
        return ControlFlow::Break(Some(empty_open_stage(candidates, cx)));
    }
    if let Some(p) = partnered {
        intact = false;
        match only(p) {
            Some(one) => buf.retain(|i| candidates[i as usize].pair_class == one),
            None => buf.retain(|i| classed(p, candidates[i as usize].pair_class)),
        }
        if buf.is_empty() {
            return ControlFlow::Break(Some(PARTNERED));
        }
    }
    if encode {
        intact = false;
        buf.retain(|i| candidates[i as usize].ec_compatible);
        if buf.is_empty() {
            return ControlFlow::Break(Some(EC_COMPATIBLE));
        }
        buf.retain(|i| vision_fits(facts, &candidates[i as usize]));
        if buf.is_empty() {
            return ControlFlow::Break(Some(VISION));
        }
    }
    ControlFlow::Continue(intact)
}

#[cold]
#[inline(never)]
fn filter_with_healthy(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> Option<&'static str> {
    if let ControlFlow::Break(done) = open_set(facts, cx, buf, &set) {
        return done;
    }
    let candidates = set.candidates;
    let parts = profile.filter_parts();
    let (hard_len, soft_len) = match parts {
        FilterParts::InOrder(h, s) => (h.len(), s.len()),
        FilterParts::Reordered(h, s) => (h.len(), s.len()),
    };
    let hard_at = |k: usize| -> &dyn Filter {
        match parts {
            FilterParts::InOrder(h, _) => &*h[k],
            FilterParts::Reordered(h, _) => &*profile.filters[h[k] as usize],
        }
    };
    let soft_at = |k: usize| -> &dyn Filter {
        match parts {
            FilterParts::InOrder(_, s) => &*s[k],
            FilterParts::Reordered(_, s) => &*profile.filters[s[k] as usize],
        }
    };
    let mut first_soft = 0;
    if hard_len == 0 && facts.tried.is_empty() && cx.excluded.is_empty() {
        while first_soft < soft_len && (soft_at(first_soft) as &dyn Any).is::<NotTried>() {
            first_soft += 1;
        }
    }
    let mut intact = false;
    let (hard_start, soft_start) = if hard_len > 0 && hard_at(0).row_wise() {
        let first = hard_at(0);
        let any = retain_healthy_rows(
            &mut buf.kept,
            None,
            candidates,
            cx,
            || (),
            |(), c| first.keep(facts, c, cx),
        );
        if buf.is_empty() {
            let by = if any { first.name() } else { Healthy.name() };
            return Some(vetoed::emptied(by, profile, facts, cx, buf, set));
        }
        (1, 0)
    } else if hard_len == 0 && first_soft < soft_len && soft_at(first_soft).row_wise() {
        let first = soft_at(first_soft);
        let any = if let Some(any) = retain_has_room_with_healthy(
            first,
            facts,
            candidates,
            cx,
            (&mut buf.kept, &mut buf.before_soft),
        ) {
            any
        } else if needs_index(facts.tried, cx.excluded)
            && (first as &dyn Any).is::<NotTried>()
            && buf.kept.len() > NOT_TRIED_INDEX_MIN_KEPT
        {
            retain_healthy_rows(
                &mut buf.kept,
                Some(&mut buf.before_soft),
                candidates,
                cx,
                || buf.exclusions.prepare(facts.tried, cx.excluded),
                |ids, c| !ids.contains(c.id),
            )
        } else {
            retain_healthy_rows(
                &mut buf.kept,
                Some(&mut buf.before_soft),
                candidates,
                cx,
                || (),
                |(), c| first.keep(facts, c, cx),
            )
        };
        if !any {
            let by = Healthy.name();
            return Some(vetoed::emptied(by, profile, facts, cx, buf, set));
        }
        (0, first_soft + 1)
    } else {
        #[cfg(test)]
        STANDALONE_HEALTHY_RETAINS.with(|n| n.set(n.get() + 1));
        buf.retain_by(&Healthy, facts, candidates, cx);
        if buf.is_empty() {
            let by = Healthy.name();
            return Some(vetoed::emptied(by, profile, facts, cx, buf, set));
        }
        (0, first_soft)
    };
    for k in hard_start..hard_len {
        let f = hard_at(k);
        buf.retain_by(f, facts, candidates, cx);
        if buf.is_empty() {
            return Some(vetoed::emptied(f.name(), profile, facts, cx, buf, set));
        }
    }
    for k in soft_start..soft_len {
        retain_soft_stage(buf, &soft_at(k), facts, candidates, cx, &mut intact);
    }
    None
}

#[inline(always)]
fn filter(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> Option<&'static str> {
    if set.healthy {
        filter_with_healthy(profile, facts, cx, buf, set)
    } else {
        filter_plain(profile, facts, cx, buf, set)
    }
}

fn filter_plain(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> Option<&'static str> {
    let mut intact = match open_set(facts, cx, buf, &set) {
        ControlFlow::Continue(intact) => intact,
        ControlFlow::Break(done) => return done,
    };
    let candidates = set.candidates;
    let (hard, soft) = match profile.filter_parts() {
        FilterParts::InOrder(hard, soft) => (hard, soft),
        FilterParts::Reordered(h, s) => {
            std::hint::cold_path();
            for &i in h {
                let f = &*profile.filters[i as usize];
                buf.retain_by(f, facts, candidates, cx);
                if buf.is_empty() {
                    return Some(vetoed::emptied(f.name(), profile, facts, cx, buf, set));
                }
            }
            if !s.is_empty() {
                intact &= buf.kept_all(candidates.len());
                for &i in s {
                    retain_soft_stage(
                        buf,
                        &profile.filters[i as usize],
                        facts,
                        candidates,
                        cx,
                        &mut intact,
                    );
                }
            }
            return None;
        }
    };
    for hard in hard {
        buf.retain_by(&**hard, facts, candidates, cx);
        if buf.is_empty() {
            return Some(vetoed::emptied(hard.name(), profile, facts, cx, buf, set));
        }
    }
    if !soft.is_empty() {
        intact &= buf.kept_all(candidates.len());
        for s in soft {
            retain_soft_stage(buf, s, facts, candidates, cx, &mut intact);
        }
    }
    None
}

fn single_survivors(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Option<Decision> {
    let emptied_by = filter(profile, facts, cx, buf, set)?;
    let rows = set.candidates;
    if !buf.is_empty() {
        return Some(vetoed::steered(None, index, facts, pool, rows, buf, None));
    }
    Some(single_emptied(
        profile, index, facts, pool, rows, emptied_by, buf, None,
    ))
}

fn fold_survivors(
    facts: &RequestFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    let Some(tests) = set.fold else {
        return false;
    };
    if set.plain() {
        let Some(asked) = leads(tests, facts, set.candidates, cx, buf) else {
            return false;
        };
        buf.reserve(set.candidates.len());
        return buf.keep_folded(asked, facts, set.candidates, cx);
    }
    fold_side(facts, set, cx, buf)
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "the shed's arguments, then the decode a pair's decision named"
)]
fn single_emptied(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    emptied_by: &'static str,
    buf: &mut Buffers,
    first: Option<(WorkerId, u16)>,
) -> Decision {
    if !buf.is_empty() {
        return vetoed::steered(Some(profile), index, facts, pool, candidates, buf, first);
    }
    shed(
        reason_of(emptied_by),
        emptied_by,
        trace_of(index, facts, pool, candidates, &[], &[]),
    )
}

fn trace_of(
    profile: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &[f32],
) -> Trace {
    trace_by::<false>(profile, facts, pool, candidates, kept, scores)
}

fn trace_drawn(
    profile: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &[f32],
) -> Trace {
    trace_by::<true>(profile, facts, pool, candidates, kept, scores)
}

fn trace_ordered(
    profile: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    best: impl IntoIterator<Item = (WorkerId, f32)>,
) -> Trace {
    let mut trace = Trace {
        profile,
        survivors: Survivors::NOT_COUNTED,
        seed: facts.seed,
        generation: pool.generation,
        ..Trace::default()
    };
    let mut len = 0;
    for (slot, row) in trace.top.iter_mut().zip(best) {
        *slot = row;
        len += 1;
    }
    trace.top_len = len;
    trace
}

#[inline(always)]
fn trace_by<const DRAWN: bool>(
    profile: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    scores: &[f32],
) -> Trace {
    let mut trace = Trace {
        profile,
        survivors: if DRAWN {
            Survivors::NOT_COUNTED
        } else {
            Survivors::counted(kept.len() as u32)
        },
        seed: facts.seed,
        generation: pool.generation,
        ..Trace::default()
    };
    let mut top = [(0, f32::NEG_INFINITY); TRACE_TOP];
    let len = if DRAWN {
        top_drawn(scores, &mut top)
    } else {
        top_pass(scores, &mut top)
    };
    for (slot, &(i, score)) in top.iter().enumerate().take(len) {
        trace.top[slot] = (candidates[kept[i] as usize].id, score);
    }
    trace.top_len = len as u8;
    trace
}

#[inline(always)]
pub(crate) fn top_pass<const K: usize>(scores: &[f32], top: &mut [(usize, f32); K]) -> usize {
    let mut rows = scores.iter().enumerate();
    let mut len = 0usize;
    while len < K {
        let Some((i, &score)) = rows.next() else {
            return len;
        };
        let mut slot = len;
        while slot > 0 && score > top[slot - 1].1 {
            top[slot] = top[slot - 1];
            slot -= 1;
        }
        top[slot] = (i, score);
        len += 1;
    }
    let Some(&(_, mut lowest)) = top.last() else {
        return len;
    };
    for (i, &score) in rows {
        if score <= lowest {
            continue;
        }
        let mut slot = K - 1;
        while slot > 0 && score > top[slot - 1].1 {
            top[slot] = top[slot - 1];
            slot -= 1;
        }
        top[slot] = (i, score);
        lowest = top[K - 1].1;
    }
    len
}

#[inline(always)]
pub(crate) fn top_drawn<const K: usize>(scores: &[f32], top: &mut [(usize, f32); K]) -> usize {
    if scores.len() >= KEYED_FROM
        && scores.len() <= 1 << PLACE_BITS
        && !scores.iter().fold(false, |nan, score| nan | score.is_nan())
    {
        return top_keyed(scores, top);
    }
    top_pass(scores, top)
}

const KEYED_FROM: usize = 16;

const PLACE_BITS: u32 = 20;

#[inline(always)]
fn top_keyed<const K: usize>(scores: &[f32], top: &mut [(usize, f32); K]) -> usize {
    let places = (1u64 << PLACE_BITS) - 1;
    let mut keys = [0.0f64; K];
    for (i, &score) in scores.iter().enumerate() {
        // A negative zero reads as zero. The sign bit is turned, and under
        // a set sign every other bit, so the bits order as the scores do.
        let bits = (score + 0.0).to_bits();
        let order = bits ^ (((bits as i32 >> 31) as u32) | 0x8000_0000);
        let mut key = ((u64::from(order) << PLACE_BITS | (places - i as u64)) as i64) as f64;
        for slot in &mut keys {
            let held = *slot;
            *slot = held.max(key);
            key = held.min(key);
        }
    }
    let len = scores.len().min(K);
    for (slot, &key) in top.iter_mut().zip(&keys).take(len) {
        let i = (places - (key as u64 & places)) as usize;
        *slot = (i, scores[i]);
    }
    len
}

fn shed(reason: ShedReason, emptied_by: &'static str, trace: Trace) -> Decision {
    Decision::Shed(Shed {
        reason,
        emptied_by,
        retry_after_secs: 1,
        wait_allowed: false,
        amount: None,
        side: None,
        trace,
    })
}

/// The overload filter empties a pool only when every row was over its thresholds, so that stage
/// alone means saturation.
fn reason_of(emptied_by: &str) -> ShedReason {
    if emptied_by == "not-overloaded" {
        ShedReason::Saturated
    } else {
        ShedReason::NoEndpoints
    }
}

#[derive(Clone, Copy)]
struct Set<'a> {
    candidates: &'a [Candidate],
    class: Option<&'a [u32]>,
    partnered: Option<&'a [u32]>,
    fold: Option<RowTests>,
    encode: bool,
    /// Require [`Healthy`] ahead of profile filters for a sessions rule whose
    /// profile omits it.
    healthy: bool,
    vetoed: AllVetoed,
}

impl<'a> Set<'a> {
    const fn plain(&self) -> bool {
        self.class.is_none() && self.partnered.is_none() && !self.encode
    }

    const fn side(
        candidates: &'a [Candidate],
        class: Option<&'a [u32]>,
        partnered: Option<&'a [u32]>,
    ) -> Self {
        Self {
            candidates,
            class,
            partnered,
            fold: None,
            encode: false,
            healthy: false,
            vetoed: AllVetoed::Unasked,
        }
    }

    const fn shedding(self) -> Self {
        Self {
            vetoed: AllVetoed::Unasked,
            ..self
        }
    }

    const fn ruled(self, vetoed: AllVetoed) -> Self {
        Self { vetoed, ..self }
    }

    const fn folded(self, fold: Option<RowTests>) -> Self {
        Self { fold, ..self }
    }

    const fn with_healthy(self, healthy: bool) -> Self {
        Self { healthy, ..self }
    }
}

fn vision_fits(facts: &RequestFacts<'_>, c: &Candidate) -> bool {
    !facts.media.holds_pixels() || c.vision
}

#[inline(always)]
fn score_survivors(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    first: Option<(WorkerId, u16)>,
) -> Decision {
    let mut targets = Targets::new();
    pick_survivors(profile, facts, candidates, buf, first, &mut targets);
    let trace = trace_of(index, facts, pool, candidates, &buf.kept, buf.traced());
    if targets.is_empty() {
        return shed(ShedReason::PolicyDeclined, profile.picker.name(), trace);
    }
    Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    })
}

#[inline(always)]
fn pick_survivors(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    first: Option<(WorkerId, u16)>,
    targets: &mut Targets,
) {
    if !first.is_some_and(|first| keep_first(candidates, buf, first, targets)) {
        score_and_pick::<false>(profile, facts, candidates, buf, targets);
    } else if !profile.scorers.is_empty() {
        buf.combine(profile, facts, candidates);
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the scoring half's inputs, the first decode, whether it turns a set and the room"
)]
fn score_side<const TOP: bool>(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    first: Option<(WorkerId, u16)>,
    turns: bool,
    room: &mut Decision,
) {
    *room = Decision::Pick(Pick {
        targets: Targets::new(),
        trace: Trace::default(),
        session_verdict: SessionVerdict::None,
    });
    let Decision::Pick(pick) = room else {
        return;
    };
    let turned = buf
        .whole_of(candidates)
        .filter(|_| turns && first.is_none() && buf.kept_all(candidates.len()));
    match turned {
        Some(whole) => buf.score_turned(profile, facts, candidates, &mut pick.targets, whole.key),
        None => pick_survivors(profile, facts, candidates, buf, first, &mut pick.targets),
    }
    if pick.targets.is_empty() {
        let trace = trace_of(index, facts, pool, candidates, &buf.kept, buf.traced());
        *room = shed(ShedReason::PolicyDeclined, profile.picker.name(), trace);
        return;
    }
    if TOP {
        pick.trace = trace_by::<false>(index, facts, pool, candidates, &buf.kept, buf.traced());
    }
}

#[inline(always)]
fn turn_by_key<'a>(
    profile: Planned<'a>,
    facts: &'a RequestFacts<'a>,
    candidates: &'a [Candidate],
    set: u64,
) -> impl FnOnce(&[u32], &[f32], TieBand, &mut Targets) + 'a {
    move |kept, scores, band, targets| {
        if kept.len() != candidates.len() {
            return profile
                .picker
                .pick(facts, candidates, kept, scores, band, targets);
        }
        debug_assert_eq!(
            set,
            RoundRobin::set_key(candidates, kept),
            "the list's key is the key of every row kept"
        );
        let turn = profile.picker.pick_among(set, kept.len());
        push_turn(candidates, kept, turn, targets);
    }
}

#[inline(never)]
fn turn_whole(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
    set: u64,
) -> Decision {
    let mut targets = Targets::new();
    score_and(
        profile,
        facts,
        candidates,
        buf,
        &mut targets,
        turn_by_key(profile, facts, candidates, set),
    );
    let trace = trace_of(index, facts, pool, candidates, &buf.kept, buf.traced());
    if targets.is_empty() {
        return shed(ShedReason::PolicyDeclined, profile.picker.name(), trace);
    }
    Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    })
}

#[cfg(feature = "in-process")]
const TRIED_ROWS: usize = 8;

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn turn_at_rest(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    fixed: &[Candidate],
    unread: bool,
) -> Option<Decision> {
    let at = usize::from(index);
    if !engine.turns_at_rest(at) {
        return None;
    }
    let profile = &engine.profiles[at];
    let mut tried = [0u32; TRIED_ROWS];
    let mut gone = 0;
    let mut set = RoundRobin::KEY_OF_NONE;
    for (place, row) in fixed.iter().enumerate() {
        if facts.tried.contains(&row.id) {
            *tried.get_mut(gone)? = place as u32;
            gone += 1;
        } else {
            set = RoundRobin::key_with(set, RoundRobin::name_of(row));
        }
    }
    let passed = fixed.len() - gone;
    if passed == 0 {
        return None;
    }
    let tried = &tried[..gone];
    let kept = |among: usize| {
        let mut place = among;
        for &row in tried {
            if row as usize > place {
                break;
            }
            place += 1;
        }
        &fixed[place]
    };
    let turn = profile.picker.pick_among(set, passed);
    let mut targets = Targets::new();
    for step in 0..MAX_TARGETS.min(passed) {
        targets.push(target_of(kept((turn + step) % passed)));
    }
    let mut trace = Trace {
        profile: index,
        survivors: Survivors::counted(passed as u32),
        seed: facts.seed,
        generation: pool.generation,
        ..Trace::default()
    };
    if !unread {
        let named = TRACE_TOP.min(passed);
        for (among, top) in trace.top.iter_mut().enumerate().take(named) {
            *top = (kept(among).id, 0.0);
        }
        trace.top_len = named as u8;
    }
    Some(Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    }))
}

#[expect(
    clippy::too_many_arguments,
    reason = "a side's run and the room of its decision"
)]
fn run_profile(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    room: &mut Decision,
) {
    run_side::<false, true>(profile, index, facts, pool, set, cx, buf, None, false, room);
}

/// No stage of the crate bears this word, and no decision is refused under it.
pub(crate) const UNWRITTEN: &str = "unwritten";

#[inline(always)]
pub(crate) fn undecided() -> Decision {
    shed(ShedReason::PolicyDeclined, UNWRITTEN, Trace::default())
}

pub(crate) fn written(decision: &Decision) -> bool {
    *decision != undecided()
}

pub(crate) const UNWRITTEN_ROOM: &str = "a road of the decision returned ahead of its room's write";

#[expect(
    clippy::too_many_arguments,
    reason = "a side's run and the room of its decision"
)]
fn run_pair_side(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    turns: bool,
    room: &mut Decision,
) {
    #[cfg(feature = "in-process")]
    if !cx.excluded.is_empty() {
        let (side, asked) = ((profile, index), (facts, pool, cx));
        return pair::side_asked_again::<true>(side, asked, set, buf, turns, None, room);
    }
    run_side::<true, true>(profile, index, facts, pool, set, cx, buf, None, turns, room);
}

#[expect(
    clippy::too_many_arguments,
    reason = "a side's run and the room of its decision"
)]
fn run_profile_joined(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    turns: bool,
    #[cfg(feature = "in-process")] partners: (&PairPools<'_>, u32, bool),
    room: &mut Decision,
) {
    #[cfg(feature = "in-process")]
    if cx.excluded.is_empty() {
        run_side::<true, false>(profile, index, facts, pool, set, cx, buf, None, turns, room);
    } else {
        pair::side_asked_again::<false>(
            (profile, index),
            (facts, pool, cx),
            set,
            buf,
            turns,
            Some(partners),
            room,
        );
    }
    #[cfg(not(feature = "in-process"))]
    run_side::<true, false>(profile, index, facts, pool, set, cx, buf, None, turns, room);
    #[cfg(feature = "in-process")]
    if !buf.turnless && matches!(room, Decision::Pick(p) if p.trace.lifted != LiftedVeto::Liveness)
    {
        buf.turned = Some(index);
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "a side's run, beside the decode the pair's first decision named and the room"
)]
fn run_side<const OF_A_PAIR: bool, const TOP: bool>(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    first: Option<(WorkerId, u16)>,
    turns: bool,
    room: &mut Decision,
) {
    let candidates = set.candidates;
    let folded = set.fold.is_some() && fold_side(facts, set, cx, buf);
    if !folded {
        let emptied = if OF_A_PAIR {
            filter_side(profile, facts, cx, buf, set)
        } else {
            filter(profile, facts, cx, buf, set)
        };
        if let Some(emptied_by) = emptied {
            if OF_A_PAIR {
                return side_emptied::<TOP>(
                    profile, index, facts, pool, candidates, emptied_by, buf, room,
                );
            }
            *room = single_emptied(
                profile, index, facts, pool, candidates, emptied_by, buf, first,
            );
            return;
        }
    }
    score_side::<TOP>(
        profile, index, facts, pool, candidates, buf, first, turns, room,
    );
}

const TURNLESS_NAME: u64 = 0x6e6f_5f74_7572_6e00;

#[inline(never)]
fn filter_side(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> Option<&'static str> {
    if buf.turnless {
        return Some(stages_turnless(profile, facts, cx, buf, set));
    }
    filter(profile, facts, cx, buf, set)
}

/// Read the picker's name before writing the cell, so no host code runs between the write and the
/// read.
#[cold]
#[inline(never)]
fn stages_turnless(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> &'static str {
    let candidates = set.candidates;
    if let Some(emptied_by) = filter(profile, facts, cx, buf, set) {
        return emptied_by;
    }
    let mut targets = Targets::new();
    score_and_pick::<true>(profile, facts, candidates, buf, &mut targets);
    let name = profile.picker.name();
    TURNLESS_PICK.set(Some(targets));
    name
}

thread_local! {
    /// The two calls stand one behind the other in a side's run, on one thread, so nothing waits
    /// here between two runs.
    static TURNLESS_PICK: std::cell::Cell<Option<Targets>> =
        const { std::cell::Cell::new(None) };
}

#[cold]
#[inline(never)]
#[expect(clippy::too_many_arguments, reason = "single_emptied's, and the room")]
fn side_emptied<const TOP: bool>(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    emptied_by: &'static str,
    buf: &mut Buffers,
    room: &mut Decision,
) {
    let Some(targets) = TURNLESS_PICK.take() else {
        *room = single_emptied(
            profile, index, facts, pool, candidates, emptied_by, buf, None,
        );
        return;
    };
    let scores = if TOP || targets.is_empty() {
        buf.traced()
    } else {
        &[]
    };
    let trace = trace_of(index, facts, pool, candidates, &buf.kept, scores);
    if targets.is_empty() {
        *room = shed(ShedReason::PolicyDeclined, emptied_by, trace);
        return;
    }
    *room = Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    });
}

#[inline(never)]
fn fold_side(
    facts: &RequestFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    let (tests, classes) = match side_fold(facts, set, cx) {
        SideFold::Whole(tests, classes) => (tests, classes),
        SideFold::Held(tests, classes) => {
            return fold_side_held(tests, facts, set.candidates, classes, cx, buf);
        }
        SideFold::Stages => return false,
    };
    buf.reserve(set.candidates.len());
    buf.keep_side_folded(tests, facts, set.candidates, classes, cx)
}

#[inline(never)]
fn fold_side_held(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    classes: &[u32],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    if buf.turnless {
        return false;
    }
    buf.reserve(candidates.len());
    buf.keep_side_held(tests, facts, candidates, classes, cx)
}

enum SideFold<'a> {
    Stages,
    Whole(RowTests, &'a [u32]),
    Held(RowTests, &'a [u32]),
}

#[inline(always)]
fn side_fold<'a>(facts: &RequestFacts<'_>, set: Set<'a>, cx: &Constraints<'_>) -> SideFold<'a> {
    let Some(tests) = set.fold else {
        return SideFold::Stages;
    };
    let classes = match (set.class, set.partnered) {
        (Some(classes), None) | (None, Some(classes)) => classes,
        _ => return SideFold::Stages,
    };
    if set.encode {
        return SideFold::Stages;
    }
    if places::stated(cx) {
        if cx.target_worker.is_some() || cx.has_hard_exclusions() {
            return SideFold::Stages;
        }
        return SideFold::Held(tests.asked(facts, cx), classes);
    }
    SideFold::Whole(tests.asked(facts, cx), classes)
}

#[inline(always)]
fn uses_tried_index(tests: RowTests, facts: &RequestFacts<'_>, cx: &Constraints<'_>) -> bool {
    tests.tests_tried() && needs_index(facts.tried, cx.excluded)
}

#[inline(always)]
fn keep_side_folded(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    classes: &[u32],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    debug_assert!(
        !places::stated(cx),
        "a side held to places has a pass of its own"
    );
    buf.kept.clear();
    match only(classes) {
        Some(one) if !tests.masked(cx) && !uses_tried_index(tests, facts, cx) => {
            let kept = &mut buf.kept;
            side_pass(tests, facts, candidates, cx, kept, false, None, |c| {
                c.pair_class == one
            })
        }
        _ => keep_side_unusual(tests, facts, candidates, classes, cx, buf),
    }
}

#[inline(never)]
fn keep_side_unusual(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    classes: &[u32],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    let masked = tests.masked(cx);
    if masked && cx.stalled.len() >= candidates.len() {
        return false;
    }
    let (kept, exclusions) = (&mut buf.kept, &mut buf.exclusions);
    let tried =
        uses_tried_index(tests, facts, cx).then(|| exclusions.prepare(facts.tried, cx.excluded));
    match only(classes) {
        Some(one) => side_pass(tests, facts, candidates, cx, kept, masked, tried, |c| {
            c.pair_class == one
        }),
        None => side_pass(tests, facts, candidates, cx, kept, masked, tried, |c| {
            classed(classes, c.pair_class)
        }),
    }
}

#[inline(always)]
fn keep_side_held(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    classes: &[u32],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    buf.kept.clear();
    match only(classes) {
        Some(one) if !tests.masked(cx) && !uses_tried_index(tests, facts, cx) => {
            let rows = places::held(candidates, cx);
            let kept = &mut buf.kept;
            side_pass_over::<true>(tests, facts, rows, cx, kept, false, None, |c| {
                c.pair_class == one
            })
        }
        _ => keep_side_held_unusual(tests, facts, candidates, classes, cx, buf),
    }
}

#[inline(never)]
fn keep_side_held_unusual(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    classes: &[u32],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    let masked = tests.masked(cx);
    if masked && cx.stalled.len() >= candidates.len() {
        return false;
    }
    let (kept, exclusions) = (&mut buf.kept, &mut buf.exclusions);
    let tried =
        uses_tried_index(tests, facts, cx).then(|| exclusions.prepare(facts.tried, cx.excluded));
    let rows = places::held(candidates, cx);
    match only(classes) {
        Some(one) => side_pass_over::<true>(tests, facts, rows, cx, kept, masked, tried, |c| {
            c.pair_class == one
        }),
        None => side_pass_over::<true>(tests, facts, rows, cx, kept, masked, tried, |c| {
            classed(classes, c.pair_class)
        }),
    }
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "forwards optional exclusion table alongside the side pass state"
)]
fn side_pass(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    kept: &mut Vec<u32>,
    masked: bool,
    tried: Option<IdSets<'_>>,
    of_class: impl Fn(&Candidate) -> bool,
) -> bool {
    let rows = (0u32..).zip(candidates);
    side_pass_over::<false>(tests, facts, rows, cx, kept, masked, tried, of_class)
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "optional exclusion table folds away on the common unindexed path"
)]
fn side_pass_over<'r, const HELD: bool>(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    mut rows: impl Iterator<Item = (u32, &'r Candidate)>,
    cx: &Constraints<'_>,
    kept: &mut Vec<u32>,
    masked: bool,
    tried: Option<IdSets<'_>>,
    of_class: impl Fn(&Candidate) -> bool,
) -> bool {
    let row_tests = tests.for_tried(tried);
    let mut stalled = AscendingMask::new(cx.stalled);
    let mut refused = 0;
    loop {
        let Some((i, c)) = rows.next() else {
            return false;
        };
        if !of_class(c) {
            continue;
        }
        if !row_tests.keeps_with(facts, c, cx, tried) {
            refused += 1;
            if refused == FOLD_LEAD {
                return false;
            }
        } else if !(masked && stalled.contains(i)) {
            kept.push(i);
            break;
        }
    }
    if !HELD || places::count(cx) <= ROOM_PAYS {
        for (i, c) in rows {
            if of_class(c)
                && row_tests.keeps_with(facts, c, cx, tried)
                && !(masked && stalled.contains(i))
            {
                kept.push(i);
            }
        }
        return true;
    }
    // Room for the places less one holds every row that can come behind the first one kept.
    let first = kept.len();
    kept.resize(first + places::count(cx).saturating_sub(1), 0);
    let room = kept.get_mut(first..).unwrap_or_default();
    debug_assert!(
        rows.size_hint().1.is_some_and(|most| most <= room.len()),
        "the rows behind the first one kept are fewer than the places stated"
    );
    let mut len = 0;
    for (i, c) in rows {
        if of_class(c)
            && row_tests.keeps_with(facts, c, cx, tried)
            && !(masked && stalled.contains(i))
        {
            let Some(slot) = room.get_mut(len) else {
                break;
            };
            *slot = i;
            len += 1;
        }
    }
    kept.truncate(first + len);
    true
}

fn with_lent<'f>(
    facts: &RequestFacts<'f>,
    lent: Option<(&'f dyn LentRing, &'f [u64])>,
) -> Option<RequestFacts<'f>> {
    lent.map(|(ring, places)| RequestFacts {
        ring: Some(ring),
        ring_positions: places,
        ..*facts
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "a side's inputs, its optional kept decode, and its shadow ring lender"
)]
fn run_side_lent<'l>(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    first: Option<(WorkerId, u16)>,
    kept: Option<u32>,
    ahead: bool,
    lent: &dyn Fn() -> Option<(&'l dyn LentRing, &'l [u64])>,
) -> Decision {
    let candidates = set.candidates;
    let state = || with_lent(facts, lent());
    let stated = if ahead { state() } else { None };
    let shown = stated.as_ref().unwrap_or(facts);
    let emptied = filter(profile, shown, cx, buf, set);
    if let Some(emptied_by) = emptied.filter(|_| buf.is_empty()) {
        return single_emptied(
            profile, index, shown, pool, candidates, emptied_by, buf, None,
        );
    }
    let stated = if ahead { stated } else { state() };
    let facts = stated.as_ref().unwrap_or(facts);
    #[cfg(feature = "in-process")]
    if let Some(at) = kept {
        let lifted = emptied.map_or(LiftedVeto::None, |_| buf.lifted);
        if lifted != LiftedVeto::Liveness {
            if let Some(pick) =
                buf.keep_place::<true>(profile, index, facts, pool, candidates, at, lifted)
            {
                return pick;
            }
        }
    }
    #[cfg(not(feature = "in-process"))]
    let _ = kept;
    if let Some(emptied_by) = emptied {
        return single_emptied(
            profile, index, facts, pool, candidates, emptied_by, buf, first,
        );
    }
    score_survivors(profile, index, facts, pool, candidates, buf, first)
}

#[inline]
fn keeps_its_first(profile: Planned<'_>) -> bool {
    profile.picker.takes_turns() && (profile.scorers.is_empty() || profile.picker.picks_alone())
}

fn keep_first(
    candidates: &[Candidate],
    buf: &mut Buffers,
    first: (WorkerId, u16),
    targets: &mut Targets,
) -> bool {
    let Some(turned) = buf.turned_at(|row| {
        let row = &candidates[row as usize];
        (row.id, row.dp_rank) == first
    }) else {
        return false;
    };
    for row in turned.take(MAX_TARGETS) {
        targets.push(target_of(&candidates[row as usize]));
    }
    buf.score_alike();
    true
}

#[inline(always)]
fn run_single(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    let candidates = set.candidates;
    if let Some(emptied_by) = filter(profile, facts, cx, buf, set) {
        return single_emptied(
            profile, index, facts, pool, candidates, emptied_by, buf, None,
        );
    }
    score_survivors(profile, index, facts, pool, candidates, buf, None)
}

#[inline(never)]
fn run_whole(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    whole_pass(engine, index, facts, pool, set, cx, buf, false)
}

#[inline(always)]
fn run_whole_for_caller<const HARD: bool>(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    if HARD && cx.has_hard_exclusions() {
        return run_whole_hard(engine, index, facts, pool, set, cx, buf);
    }
    if buf.first_alone {
        return run_whole_first(engine, index, facts, pool, set, cx, buf);
    }
    run_whole(engine, index, facts, pool, set, cx, buf)
}

#[cold]
#[inline(never)]
fn run_whole_hard(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    mut set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    let at = usize::from(index);
    let profile = || engine.planned_at(index);
    set.fold = engine.row_tests[at].map(|t| if set.healthy { t.with_healthy() } else { t });
    let by_rank = buf.first_alone
        && engine.marks[at].ranked()
        && engine.orders[at].fronts != 0
        && pool.reported;
    if by_rank {
        return run_ranked(engine, index, facts, pool, set, cx, buf);
    }
    if let (Some(hard), Some(turns)) = (cx.hard_excluded, engine.hard_retry_turns(at)) {
        let candidates = set.candidates;
        let has_rows = cx.places.map_or(!candidates.is_empty(), |p| {
            !valid_places(candidates.len(), p).is_empty()
        });
        if has_rows {
            let eff_tests = set.fold;
            let profile_has_healthy =
                eff_tests.map_or_else(|| engine.unfolded_has_healthy(index), RowTests::has_healthy);
            let has_healthy = set.healthy || profile_has_healthy;
            let key = hard_retry_turn_key(
                buf.turnless,
                &engine.profiles[at],
                facts,
                pool,
                candidates,
                cx,
                has_healthy,
                eff_tests,
                hard,
            );
            return run_whole_hard_turns(engine, turns, index, facts, pool, set, cx, buf, key, &[]);
        }
    }
    run_single(profile(), index, facts, pool, set, cx, buf)
}

#[inline(never)]
fn run_whole_behind_draw(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    run_whole_for_caller::<true>(engine, index, facts, pool, set, cx, buf)
}

#[inline(never)]
fn run_whole_first(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    let at = usize::from(index);
    let by_rank = engine.marks[at].ranked() && engine.orders[at].fronts != 0 && pool.reported;
    whole_pass(engine, index, facts, pool, set, cx, buf, by_rank)
}

#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "the whole pass's inputs and the word of its scoring half"
)]
fn whole_pass(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    mut set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    by_rank: bool,
) -> Decision {
    let at = usize::from(index);
    let profile = || engine.planned_at(index);
    let rows = engine.row_tests[at].map(|t| if set.healthy { t.with_healthy() } else { t });
    set.fold = rows;
    let candidates = set.candidates;
    let led = match rows {
        Some(tests) if set.plain() => leads_places(tests, facts, candidates, cx, buf),
        _ => None,
    };
    if let Some(tests) = led {
        buf.reserve(candidates.len());
        if buf.keep_folded(tests, facts, candidates, cx) {
            let turned = buf
                .whole_of(candidates)
                .filter(|_| engine.set_turns[at] && buf.kept_all(candidates.len()));
            if let Some(whole) = turned {
                return turn_whole(profile(), index, facts, pool, candidates, buf, whole.key);
            }
            if by_rank {
                return rank_survivors(engine, index, facts, pool, candidates, buf);
            }
            return score_survivors(profile(), index, facts, pool, candidates, buf, None);
        }
    }
    if by_rank {
        return run_ranked(engine, index, facts, pool, set, cx, buf);
    }
    run_single(profile(), index, facts, pool, set, cx, buf)
}

const FOLD_LEAD: usize = 4;

const ROOM_PAYS: usize = 8;

#[inline(always)]
fn leads(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Option<RowTests> {
    if cx.has_hard_exclusions() {
        return None;
    }
    leads_places(tests, facts, candidates, cx, buf)
}

#[inline(always)]
fn leads_places(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Option<RowTests> {
    debug_assert!(
        !cx.has_hard_exclusions(),
        "hard exclusions bypass whole-pool folding"
    );
    if cx.places.is_some() {
        return None;
    }
    let tests = tests.asked(facts, cx);
    if !tests.tests_tried() {
        return candidates
            .iter()
            .take(FOLD_LEAD)
            .any(|c| tests.without_tried().keeps(facts, c, cx))
            .then_some(tests);
    }
    if needs_index(facts.tried, cx.excluded) {
        return leads_indexed(tests, facts, candidates, cx, &mut buf.exclusions);
    }
    candidates
        .iter()
        .take(FOLD_LEAD)
        .any(|c| tests.keeps(facts, c, cx))
        .then_some(tests)
}

#[cold]
#[inline(never)]
fn leads_indexed(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    exclusions: &mut Exclusions,
) -> Option<RowTests> {
    let row_tests = tests.without_tried();
    let lead = candidates.iter().take(FOLD_LEAD);
    if !lead.clone().any(|c| row_tests.keeps(facts, c, cx)) {
        exclusions.reserve(facts.tried.len(), cx.excluded.len());
        return None;
    }
    let ids = exclusions.prepare(facts.tried, cx.excluded);
    lead.filter(|c| row_tests.keeps(facts, c, cx))
        .any(|c| !ids.contains(c.id))
        .then_some(tests)
}

#[inline(never)]
fn keep_folded(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    debug_assert!(
        !places::stated(cx),
        "a request held to places is the staged pass's"
    );
    if uses_tried_index(tests, facts, cx) {
        return keep_folded_indexed(tests, facts, candidates, cx, buf);
    }
    keep_folded_rows::<false>(tests, facts, candidates, cx, &mut buf.kept, |_| true)
}

#[inline(never)]
fn keep_folded_indexed(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    if tests.masked(cx) && cx.stalled.len() >= candidates.len() {
        buf.kept.clear();
        return false;
    }
    let row_tests = tests.without_tried();
    let (kept, exclusions) = (&mut buf.kept, &mut buf.exclusions);
    match exclusions.prepare(facts.tried, cx.excluded) {
        IdSets::One(set) => {
            keep_folded_rows::<true>(row_tests, facts, candidates, cx, kept, |id| {
                !set.contains(id)
            })
        }
        ids @ IdSets::Pair { .. } => {
            keep_folded_rows::<true>(row_tests, facts, candidates, cx, kept, |id| {
                !ids.contains(id)
            })
        }
    }
}

#[inline(never)]
fn keep_held(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> bool {
    buf.kept.clear();
    let masked = tests.masked(cx);
    let indexed = uses_tried_index(tests, facts, cx);
    if masked || indexed {
        return keep_held_unusual(tests, facts, candidates, cx, buf, masked, indexed);
    }
    let rows = places::held(candidates, cx);
    side_pass_over::<true>(tests, facts, rows, cx, &mut buf.kept, false, None, |_| true)
}

#[inline(never)]
fn keep_held_unusual(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    masked: bool,
    indexed: bool,
) -> bool {
    if masked && cx.stalled.len() >= candidates.len() {
        return false;
    }
    let Buffers {
        kept, exclusions, ..
    } = buf;
    let tried = indexed.then(|| exclusions.prepare(facts.tried, cx.excluded));
    let rows = places::held(candidates, cx);
    side_pass_over::<true>(tests, facts, rows, cx, kept, masked, tried, |_| true)
}

#[cold]
#[inline(never)]
fn open_held(
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: &Set<'_>,
) -> bool {
    if !cx.has_hard_exclusions() {
        if let Some(tests) = set.fold {
            if set.plain() && buf.keep_held(tests.asked(facts, cx), facts, set.candidates, cx) {
                return true;
            }
        }
    }
    buf.open(set.candidates, cx);
    false
}

fn draws_first(profile: &Profile) -> bool {
    let plain = profile.picker.draws_first()
        && profile.filters.iter().all(|f| f.row_wise())
        && profile.scorers.iter().all(|w| w.scorer.row_wise())
        && (profile.picker.joined_by_named() || !profile.weighs_every_holder());
    plain
        || (profile.filters.is_empty()
            && profile.scorers.is_empty()
            && profile.picker.name() == PICKS_THE_BEST_SCORE
            && profile.picker.takes_best())
}

#[inline(always)]
fn drawn_spill_load(
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    has_holders: bool,
) -> (f32, bool) {
    if !has_holders {
        return (mean_in_flight(facts, candidates, kept), false);
    }
    let mut sum = 0u64;
    let mut idle = false;
    for &i in kept {
        let row = &candidates[i as usize];
        let local = facts.in_flight(row);
        sum += u64::from(local);
        idle |= !idle && local == 0 && row.load.as_ref().is_some_and(|load| load.queue_idle());
    }
    (sum as f32 / kept.len().max(1) as f32, idle)
}

fn join_named(
    facts: &RequestFacts<'_>,
    named: &AffinityRows<'_>,
    candidates: &[Candidate],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
) -> (f32, bool) {
    let loads = drawn_spill_load(facts, candidates, kept, !named.holders.is_empty());
    let holders = named.holders.iter().map(|holder| holder.row);
    for row in holders.chain(named.warming.iter().copied()) {
        if !kept.contains(&row) && candidates.get(row as usize).is_some_and(&mut *keep) {
            kept.push(row);
        }
    }
    loads
}

fn join_or_none(
    facts: &RequestFacts<'_>,
    named: &AffinityRows<'_>,
    candidates: &[Candidate],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
) -> Option<(f32, bool)> {
    let loads = drawn_spill_load(facts, candidates, kept, !named.holders.is_empty());
    let drawn = kept.len();
    for holder in named.holders {
        let row = holder.row;
        if !kept.contains(&row) && candidates.get(row as usize).is_some_and(&mut *keep) {
            kept.push(row);
        }
    }
    if kept.len() == drawn && named.asks_again() && !draws_a_holder(named, kept) {
        return None;
    }
    for &row in named.warming {
        if !kept.contains(&row) && candidates.get(row as usize).is_some_and(&mut *keep) {
            kept.push(row);
        }
    }
    Some(loads)
}

#[cold]
#[inline(never)]
fn draws_a_holder(named: &AffinityRows<'_>, kept: &[u32]) -> bool {
    named
        .holders
        .iter()
        .any(|holder| kept.contains(&holder.row))
}

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn again_behind_draw(
    index: u16,
    named: &AffinityRows<'_>,
    drew: bool,
    kept: &[u32],
    passes: Option<&mut dyn FnMut(u32) -> bool>,
) -> Option<Decision> {
    if !named.asks_again() {
        return None;
    }
    if drew {
        return (!draws_a_holder(named, kept)).then(|| Decision::again_under(index));
    }
    let Some(passes) = passes else {
        return Some(Decision::again());
    };
    let stands = named.holders.iter().any(|holder| passes(holder.row));
    (!stands).then(|| Decision::again_under(index))
}

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn taken_up(
    left: DrawLeft,
    profile: &Arc<Profile>,
    facts: &RequestFacts<'_>,
    fixed: &[Candidate],
) -> Option<DrawLeft> {
    let again = facts.named.is_some_and(|named| named.asked_again());
    (again && left.of == DrawOf::of(profile, facts, fixed)).then_some(left)
}

#[inline(never)]
fn order_joined<const AGAIN: bool>(
    profile: Planned<'_>,
    after: &RequestFacts<'_>,
    named: AffinityRows<'_>,
    candidates: &[Candidate],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    buf: &mut Buffers,
    out: &mut Targets,
) {
    let (mean, drawn_idle_peer) = if AGAIN {
        let Some(loads) = buf.join_or_none(after, &named, candidates, keep) else {
            return;
        };
        loads
    } else {
        buf.join_named(after, &named, candidates, keep)
    };
    let joined = RequestFacts {
        named: Some(AffinityRows {
            mean_in_flight: Some(mean),
            drawn_idle_peer,
            ..named
        }),
        ..*after
    };
    let band = buf.combine(profile, &joined, candidates);
    profile
        .picker
        .order_drawn(&joined, candidates, &buf.kept, buf.scores(), band, out);
}

const SAMPLED_BEST: &str = "best";

#[inline(always)]
fn draws_four_alike(
    engine: &Engine,
    at: usize,
    profile: &Profile,
    facts: &RequestFacts<'_>,
    rows: usize,
) -> bool {
    let sample = engine.profile_needs[at].sample as usize;
    sample >= MAX_TARGETS
        && profile.filters.is_empty()
        && profile.scorers.is_empty()
        && facts.named.is_none()
        && rows > 2 * sample
        && profile.picker.joined_by_named()
        && profile.picker.draws_without_named()
        && profile.picker.name() == SAMPLED_BEST
}

#[inline(always)]
fn finish_drawn_four_alike(
    index: u16,
    _profile: &Profile,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    rows: &[Candidate],
    buf: &mut Buffers,
) -> Decision {
    // Sizes `scores` to the rows drawn so `trace_drawn` never indexes past `kept`.
    buf.score_alike();
    let mut targets = Targets::new();
    push_drawn(rows, &buf.kept, &mut targets);
    let trace = trace_drawn(index, facts, pool, rows, &buf.kept, buf.traced());
    Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    })
}

#[inline(never)]
fn run_drawn_four_alike(
    index: u16,
    profile: &Profile,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
) -> Decision {
    buf.reserve_empty(candidates.len());
    let mut draw = Draw::new(facts.seed);
    draw_four_alike(candidates.len(), &mut buf.kept, &mut draw, |_| {});
    finish_drawn_four_alike(index, profile, facts, pool, candidates, buf)
}

#[cfg(feature = "in-process")]
#[expect(
    clippy::too_many_arguments,
    reason = "the draw's inputs and the host's two halves of a row"
)]
#[inline(never)]
fn run_drawn_written_four_alike(
    index: u16,
    profile: &Profile,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    buf: &mut Buffers,
) -> Decision {
    #[cfg(debug_assertions)]
    for (row, fixed) in rows.iter_mut().zip(fixed) {
        *row = unwritten(fixed);
    }
    buf.reserve_empty(fixed.len());
    let mut draw = Draw::new(facts.seed);
    draw_four_alike(fixed.len(), &mut buf.kept, &mut draw, |row| {
        if let (Some(src), Some(dst)) = (fixed.get(row), rows.get_mut(row)) {
            write(src, dst);
        }
    });
    finish_drawn_four_alike(index, profile, facts, pool, rows, buf)
}

/// Whole-pass fallback for catalog `RoundRobin` profiles that started in `draw_turns_hard`,
/// advancing the same cursor so probe exhaustion never repeats a primary on the next draw.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "whole-pass fallback sharing the hard-retry rotation cursor"
)]
fn run_whole_hard_turns(
    engine: &Engine,
    turns: &RoundRobin,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    mut set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    retry_key: u64,
    defer_turns_for: &[u32],
) -> Decision {
    let at = usize::from(index);
    let profile = engine.planned_at(index);
    set.fold = engine.row_tests[at].map(|t| if set.healthy { t.with_healthy() } else { t });
    let candidates = set.candidates;
    if let Some(emptied_by) = filter(profile, facts, cx, buf, set) {
        return single_emptied(
            profile, index, facts, pool, candidates, emptied_by, buf, None,
        );
    }
    let rows = candidates.len();
    let mut targets = Targets::new();
    score_and(
        profile,
        facts,
        candidates,
        buf,
        &mut targets,
        |kept, _, _, targets| {
            if kept.is_empty() {
                return;
            }
            debug_assert!(
                kept.windows(2).all(|w| w[0] < w[1]),
                "survivor indices must remain sorted ascending for retry-cursor lookup"
            );
            // A soft-restored session pin is reused without consuming a turn for fresh keys.
            let chosen = if let Some(idx) = defer_turns_for
                .iter()
                .find_map(|&pos| kept.binary_search(&pos).ok())
            {
                idx
            } else if let Some(places) = cx
                .places
                .map(|p| valid_places(rows, p))
                .filter(|p| !p.is_empty())
            {
                let total = places.len();
                turns.advance_to(retry_key, |cur| {
                    let at = (cur as usize) % total;
                    let start_pos = places[at];
                    let idx = kept.partition_point(|&pos| pos < start_pos) % kept.len();
                    let pos = kept[idx];
                    let chosen_slot = places.binary_search(&pos).unwrap_or(at);
                    let step = (chosen_slot + total - at) % total + 1;
                    (idx, step as u64)
                })
            } else {
                turns.advance_to(retry_key, |cur| {
                    let at = (cur as usize) % rows;
                    let idx = kept.partition_point(|&pos| (pos as usize) < at) % kept.len();
                    let pos = kept[idx] as usize;
                    let step = (pos + rows - at) % rows + 1;
                    (idx, step as u64)
                })
            };
            push_turn(candidates, kept, chosen, targets);
        },
    );
    let trace = trace_of(index, facts, pool, candidates, &buf.kept, buf.traced());
    if targets.is_empty() {
        return shed(ShedReason::PolicyDeclined, profile.picker.name(), trace);
    }
    Decision::Pick(Pick {
        targets,
        trace,
        session_verdict: SessionVerdict::None,
    })
}

#[cfg(feature = "in-process")]
#[expect(
    clippy::large_enum_variant,
    reason = "returned by value on the cold claim_hard path to avoid boxing Decision"
)]
pub(crate) enum HardClaimOutcome {
    Decided(Decision),
    ScanPool,
    ReuseRows { reported: bool },
}

#[inline]
fn valid_places(candidates_len: usize, places: &[u32]) -> &[u32] {
    let end = places.partition_point(|&p| (p as usize) < candidates_len);
    &places[..end]
}

#[cfg(test)]
thread_local! {
    pub(crate) static HARD_CANDIDATE_READS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[inline(always)]
pub(crate) fn count_hard_candidate_read() {
    #[cfg(test)]
    HARD_CANDIDATE_READS.with(|reads| reads.set(reads.get().saturating_add(1)));
}

/// Domain-separated turn key for hard-excluded catalog `RoundRobin` retries, distinguishing
/// ordered membership identity, exclusions, vetoes, and request-dependent filter asks.
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "turn key hashes turn mode, profile filters, facts, pool, candidates, constraints, health flag, folded tests, and hard exclusions"
)]
fn hard_retry_turn_key(
    turnless: bool,
    profile: &Profile,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    has_healthy: bool,
    tests: Option<RowTests>,
    hard: &HardExclusions<'_>,
) -> u64 {
    use std::hash::Hasher;

    use rustc_hash::FxHasher;

    use crate::stages::filters::hash_request_filter_asks;

    let mut key = FxHasher::default();
    key.write_u64(0x6861_7264_7265_7472);
    key.write_u8(u8::from(turnless));
    key.write_u8(u8::from(cx.overload_lifted));
    if facts.model_fingerprint == ModelFingerprint::NONE {
        key.write_u8(0);
        key.write_usize(facts.model.len());
        key.write(facts.model.as_bytes());
    } else {
        key.write_u8(1);
        key.write_u64(facts.model_fingerprint.get());
    }
    key.write_u8(facts.phase as u8);
    let projected = cx.places.map(|p| valid_places(candidates.len(), p));
    // Pin candidate order in O(1) via the snapshot's order key so permuted lists with the same
    // worker set cannot collide on slot-indexed retry cursors.
    if let Some(order_key) = pool.order_key {
        key.write_u8(1);
        key.write_u64(order_key);
    } else {
        key.write_u8(0);
        let ordered = match projected {
            Some(places) => MaskDigest::ordered_places(candidates, places),
            None => MaskDigest::ordered_all(candidates),
        };
        key.write_u64(ordered);
    }
    let list_digest = hard
        .list_digest
        .and_then(|kd| kd.for_projection(projected))
        .unwrap_or_else(|| match projected {
            Some(places) => MaskDigest::from_places(candidates, places),
            None => MaskDigest::from_all(candidates),
        });
    key.write_u32(list_digest.count);
    key.write_u64(list_digest.xor);
    key.write_u64(list_digest.sum);
    let mut removed = hard
        .excluded_digest
        .and_then(|kd| kd.for_projection(projected))
        .unwrap_or_else(|| {
            MaskDigest::from_hard_excluded(candidates, projected, &pool.engines, *hard)
        });
    let stalled = if !has_healthy || (cx.stalled.is_empty() && !hard.written_stalled) {
        MaskDigest::EMPTY
    } else if let Some(digest) = hard
        .stalled_digest
        .and_then(|kd| kd.for_projection(projected))
    {
        digest
    } else if let Some(places) = projected {
        MaskDigest::from_admitted_places(candidates, places, cx.stalled, *hard)
    } else {
        MaskDigest::from_admitted(candidates, cx.stalled, *hard)
    };
    removed.add_digest(stalled);
    key.write_u32(removed.count);
    key.write_u64(removed.xor);
    key.write_u64(removed.sum);
    let tests_tried = tests.map_or_else(
        || {
            profile
                .filters
                .iter()
                .any(|f| (f.as_ref() as &dyn Any).is::<NotTried>())
        },
        RowTests::tests_tried,
    );
    let (mut excl_count, mut excl_xor, mut excl_sum) = (0usize, 0u64, 0u64);
    if tests_tried {
        for &id in cx.excluded {
            let mixed = id.0.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(27);
            excl_count += 1;
            excl_xor ^= mixed;
            excl_sum = excl_sum.wrapping_add(mixed);
        }
    }
    key.write_usize(excl_count);
    key.write_u64(excl_xor);
    key.write_u64(excl_sum);
    if tests.is_none() {
        hash_request_filter_asks(&profile.filters, facts, cx.overload_lifted, &mut key);
    }
    key.finish()
}

/// Bounded draw for hard-excluded catalog `RoundRobin` pickers, skipping excluded and veto-masked
/// slots before probing live worker state while sharing one cursor with [`run_whole_hard_turns`].
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "shared retry cursor, key, candidates, optional places, exclusions, veto mask, soft-excluded ids, probe callback, and kept buffer"
)]
fn draw_turns_hard(
    turns: &RoundRobin,
    retry_key: u64,
    candidates: &[Candidate],
    places: Option<&[u32]>,
    hard: &HardExclusions<'_>,
    masked_cx: Option<&Constraints<'_>>,
    excluded_ids: &[WorkerId],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
) -> bool {
    use super::view::contains_sorted_u32;

    let places = places.map(|p| valid_places(candidates.len(), p));
    let total = places.map_or(candidates.len(), <[u32]>::len);
    if total == 0 {
        return false;
    }
    let row_at = |slot: usize| places.map_or(slot, |p| p[slot] as usize);
    let probes = (DRAW_BOUND as usize).min(total.saturating_sub(1));
    let mut picked = None;
    let mut contended = false;
    for _ in 0..2 {
        let cur = turns.peek(retry_key);
        let start = (cur as usize) % total;
        let mut step = 0usize;
        let mut misses = 0usize;
        let mut candidate = None;
        while step < total && misses <= probes {
            let slot = (start + step) % total;
            let at = row_at(slot);
            let Some(row) = candidates.get(at) else {
                step += 1;
                misses += 1;
                continue;
            };
            count_hard_candidate_read();
            if hard.admits(row.position, row.engine)
                && masked_cx.is_none_or(|cx| !cx.masks(row.position))
                && keep(row)
            {
                candidate = Some((slot, at, step + 1));
                break;
            }
            let skip = if !hard.engines.is_empty() && contains_sorted_u32(hard.engines, row.engine)
            {
                hard.contiguous_engine_run_from(places, row.engine, slot as u32)
                    .clamp(1, total - step)
            } else {
                1
            };
            step += skip;
            misses += 1;
        }
        let Some((slot, row, advance)) = candidate else {
            return false;
        };
        if turns.commit_step(retry_key, cur, advance as u64) {
            picked = Some((slot, row));
            break;
        }
        contended = true;
    }
    // Under heavy contention on a healthy pool, reserve a slot atomically instead of scanning.
    if picked.is_none() && contended {
        for _ in 0..=probes {
            let slot = turns.advance_to(retry_key, |cur| {
                let start = (cur as usize) % total;
                let mut step = 0usize;
                let mut misses = 0usize;
                while step < total && misses <= probes {
                    let slot = (start + step) % total;
                    let at = row_at(slot);
                    let Some(row) = candidates.get(at) else {
                        step += 1;
                        misses += 1;
                        continue;
                    };
                    count_hard_candidate_read();
                    if hard.admits(row.position, row.engine)
                        && masked_cx.is_none_or(|cx| !cx.masks(row.position))
                        && !excluded_ids.contains(&row.id)
                    {
                        return (Some(slot), (step + 1) as u64);
                    }
                    let skip = if !hard.engines.is_empty()
                        && contains_sorted_u32(hard.engines, row.engine)
                    {
                        hard.contiguous_engine_run_from(places, row.engine, slot as u32)
                            .clamp(1, total - step)
                    } else {
                        1
                    };
                    step += skip;
                    misses += 1;
                }
                (None, step.max(1) as u64)
            });
            let Some(slot) = slot else {
                break;
            };
            let at = row_at(slot);
            count_hard_candidate_read();
            if keep(&candidates[at]) {
                picked = Some((slot, at));
                break;
            }
        }
    }
    let Some((pick_slot, pick_row)) = picked else {
        return false;
    };
    kept.push(pick_row as u32);
    let mut refused = 0;
    let mut step = 1usize;
    while step < total {
        if kept.len() == MAX_TARGETS || refused == DRAW_BOUND {
            break;
        }
        let slot = (pick_slot + step) % total;
        let at = row_at(slot);
        let mut skip = 1usize;
        if let Some(row) = candidates.get(at) {
            count_hard_candidate_read();
            if keep(row) {
                kept.push(at as u32);
            } else {
                refused += 1;
                if !hard.engines.is_empty() && contains_sorted_u32(hard.engines, row.engine) {
                    skip = hard
                        .contiguous_engine_run_from(places, row.engine, slot as u32)
                        .clamp(1, total - step);
                }
            }
        }
        step += skip;
    }
    true
}

fn draw_kept_places(
    draw: &mut Draw,
    candidates: &[Candidate],
    places: &[u32],
    except: Option<usize>,
    keep: &mut dyn FnMut(&Candidate) -> bool,
    refused: &mut u32,
) -> Option<usize> {
    let rows = places.len() - usize::from(except.is_some());
    if rows == 0 {
        return None;
    }
    while *refused < DRAW_BOUND {
        let mut slot = draw.below(rows);
        if except.is_some_and(|taken| slot >= taken) {
            slot += 1;
        }
        if let Some(row) = candidates.get(places[slot] as usize) {
            count_hard_candidate_read();
            if keep(row) {
                return Some(slot);
            }
        }
        *refused += 1;
    }
    None
}

#[cold]
#[inline(never)]
fn draw_places_hard(
    picker_name: &str,
    candidates: &[Candidate],
    places: &[u32],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
    draw: &mut Draw,
) -> bool {
    let places = valid_places(candidates.len(), places);
    if places.is_empty() {
        return false;
    }
    if picker_name == PICKS_IN_ORDER {
        let mut refused = 0u32;
        for &place in places {
            if kept.len() == MAX_TARGETS || refused == DRAW_BOUND {
                break;
            }
            if let Some(row) = candidates.get(place as usize) {
                count_hard_candidate_read();
                if keep(row) {
                    kept.push(place);
                } else {
                    refused += 1;
                }
            }
        }
        return !kept.is_empty();
    }
    if picker_name == "random" {
        let Some(pick_slot) = draw_kept_places(draw, candidates, places, None, keep, &mut 0) else {
            return false;
        };
        kept.push(places[pick_slot]);
        let mut drawn = [pick_slot; MAX_TARGETS];
        for len in 1..MAX_TARGETS.min(places.len()) {
            let mut slot = draw.below(places.len() - len);
            for &taken in &drawn[..len] {
                if slot >= taken {
                    slot += 1;
                }
            }
            let at = drawn[..len].partition_point(|&taken| taken < slot);
            drawn.copy_within(at..len, at + 1);
            drawn[at] = slot;
            if let Some(row) = candidates.get(places[slot] as usize) {
                count_hard_candidate_read();
                if keep(row) {
                    kept.push(places[slot]);
                }
            }
        }
        return true;
    }
    if DRAWS_TWO.contains(&picker_name) {
        if places.len() < 2 {
            return false;
        }
        // Advance `draw` directly so any refusal leaves an independent stream for fallback.
        let mut refused = if places.len() < DRAW_FROM {
            use crate::policies::power_of_two::SMALL_POOL_BOUND;

            DRAW_BOUND - SMALL_POOL_BOUND
        } else {
            0
        };
        let Some(first) = draw_kept_places(draw, candidates, places, None, keep, &mut refused)
        else {
            return false;
        };
        let Some(second) =
            draw_kept_places(draw, candidates, places, Some(first), keep, &mut refused)
        else {
            return false;
        };
        kept.extend([places[first], places[second]]);
        return true;
    }
    false
}

struct HardDraw<'e> {
    drew: bool,
    retry_turns: Option<(&'e RoundRobin, u64)>,
}

#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "keeps hard-exclusion draw setup and cursor dispatch out of `run_drawn`'s hot frame"
)]
fn draw_with_hard<'e>(
    engine: &'e Engine,
    at: usize,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    hard: &HardExclusions<'_>,
    buf: &mut Buffers,
    draw: &mut Draw,
) -> HardDraw<'e> {
    let (profile, rows) = (&engine.profiles[at], engine.row_tests[at]);
    let candidates = set.candidates;
    let eff_tests = rows.map(|t| if set.healthy { t.with_healthy() } else { t });
    let profile_has_healthy = rows.map_or_else(
        || {
            u16::try_from(at)
                .ok()
                .is_some_and(|i| engine.unfolded_has_healthy(i))
        },
        RowTests::has_healthy,
    );
    let has_healthy = set.healthy || profile_has_healthy;
    let masked_cx = (has_healthy && !cx.stalled.is_empty()).then_some(cx);
    let has_rows = cx.places.map_or(!candidates.is_empty(), |p| {
        !valid_places(candidates.len(), p).is_empty()
    });
    let retry_turns = has_rows
        .then(|| {
            let turns = engine.hard_retry_turns(at)?;
            let key = hard_retry_turn_key(
                buf.turnless,
                profile,
                facts,
                pool,
                candidates,
                cx,
                has_healthy,
                eff_tests,
                hard,
            );
            Some((turns, key))
        })
        .flatten();
    let excluded_ids = if eff_tests.map_or_else(
        || {
            profile
                .filters
                .iter()
                .any(|f| (f.as_ref() as &dyn Any).is::<NotTried>())
        },
        RowTests::tests_tried,
    ) {
        cx.excluded
    } else {
        &[]
    };
    let mut draw_by = |ask: &mut dyn FnMut(&Candidate) -> bool| {
        if engine.set_turns[at] {
            retry_turns.is_some_and(|(turns, key)| {
                draw_turns_hard(
                    turns,
                    key,
                    candidates,
                    cx.places,
                    hard,
                    masked_cx,
                    excluded_ids,
                    ask,
                    &mut buf.kept,
                )
            })
        } else if profile.picker.takes_turns() {
            false
        } else if let Some(places) = cx.places {
            draw_places_hard(
                profile.picker.name(),
                candidates,
                places,
                ask,
                &mut buf.kept,
                draw,
            )
        } else {
            buf.draw_first(&*profile.picker, facts, pool, candidates, ask, draw)
        }
    };
    let drew = match eff_tests {
        Some(tests) => draw_by(&mut |c| {
            cx.admits_place(c.position, c.engine)
                && tests.keeps(facts, c, cx)
                && !(tests.masked(cx) && cx.masks(c.position))
        }),
        None => draw_by(&mut |c| {
            cx.admits_place(c.position, c.engine)
                && (!set.healthy || profile_has_healthy || Healthy.keep(facts, c, cx))
                && profile.filters.iter().all(|f| f.keep(facts, c, cx))
        }),
    };
    HardDraw { drew, retry_turns }
}

#[cold]
#[inline(never)]
fn empty_open_stage(candidates: &[Candidate], cx: &Constraints<'_>) -> &'static str {
    if cx
        .hard_excluded
        .is_some_and(|h| !h.places.is_empty() || !h.engines.is_empty())
        && !candidates.is_empty()
        && cx
            .places
            .is_none_or(|p| !valid_places(candidates.len(), p).is_empty())
    {
        NotTried.name()
    } else {
        NO_STAGE
    }
}

/// The seed's stream is continued, never restarted: a pass that read the refused draws' values
/// again would skew the picker's law.
#[inline(never)]
fn run_drawn(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    if cx.hard_excluded.is_some() {
        return run_drawn_hard(engine, index, facts, pool, set, cx, buf);
    }
    run_drawn_inner::<false>(engine, index, facts, pool, set, cx, buf)
}

#[cold]
#[inline(never)]
fn run_drawn_hard(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    run_drawn_inner::<true>(engine, index, facts, pool, set, cx, buf)
}

#[inline(always)]
fn run_drawn_inner<const HARD: bool>(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    let at = usize::from(index);
    let (profile, rows) = (&engine.profiles[at], engine.row_tests[at]);
    let candidates = set.candidates;
    if !HARD
        && cx.places.is_none()
        && draws_four_alike(engine, at, profile, facts, candidates.len())
    {
        return run_drawn_four_alike(index, profile, facts, pool, candidates, buf);
    }
    buf.reserve_empty(candidates.len());
    buf.reserve_exclusions(rows, facts.tried, cx.excluded);
    let mut draw = Draw::new(facts.seed);
    let (drew, retry_turns) = if HARD {
        if let Some(hard) = cx.hard_excluded {
            let out = draw_with_hard(engine, at, facts, pool, set, cx, hard, buf, &mut draw);
            (out.drew, out.retry_turns)
        } else {
            (false, None)
        }
    } else {
        let mut draw_by = |ask: &mut dyn FnMut(&Candidate) -> bool| {
            buf.draw_first(&*profile.picker, facts, pool, candidates, ask, &mut draw)
        };
        let drew = match rows {
            _ if cx.places.is_some() => false,
            Some(tests) if tests.masked(cx) => {
                draw_by(&mut |c| tests.keeps(facts, c, cx) && !cx.masks(c.position))
            }
            Some(tests) => draw_by(&mut |c| tests.keeps(facts, c, cx)),
            None => draw_by(&mut |c| profile.filters.iter().all(|f| f.keep(facts, c, cx))),
        };
        (drew, None)
    };
    debug_assert!(
        facts.named.is_none_or(|named| {
            let cap = engine.profile_needs[at].sample as usize;
            cap == 0 || named.holders.len().max(named.warming.len()) <= cap
        }),
        "each list of rows named stands at or under the profile's sample"
    );
    debug_assert!(
        facts.named.is_none_or(|named| !named.asks_again()),
        "no host asks this draw to be asked again"
    );
    // A picker that read no value of the stream left the seed as it was.
    let resumed;
    let after = if draw.state() == facts.seed {
        facts
    } else {
        resumed = RequestFacts {
            seed: draw.state(),
            ..*facts
        };
        &resumed
    };
    if drew {
        let mut targets = Targets::new();
        match after.named {
            Some(named) if profile.picker.joined_by_named() => {
                let mut keep = |c: &Candidate| {
                    (!HARD || cx.admits_place(c.position, c.engine))
                        && profile.filters.iter().all(|f| f.keep(facts, c, cx))
                };
                order_joined::<false>(
                    engine.planned_at(index),
                    after,
                    named,
                    candidates,
                    &mut keep,
                    buf,
                    &mut targets,
                );
            }
            _ => {
                let band = buf.combine(engine.planned_at(index), after, candidates);
                profile.picker.order_drawn(
                    after,
                    candidates,
                    &buf.kept,
                    buf.scores(),
                    band,
                    &mut targets,
                );
            }
        }
        if !targets.is_empty() {
            let trace = trace_drawn(index, facts, pool, candidates, &buf.kept, buf.traced());
            return Decision::Pick(Pick {
                targets,
                trace,
                session_verdict: SessionVerdict::None,
            });
        }
    }
    let mut decision = if HARD {
        match retry_turns {
            Some((turns, key)) => {
                run_whole_hard_turns(engine, turns, index, after, pool, set, cx, buf, key, &[])
            }
            None => run_whole_behind_draw(engine, index, after, pool, set, cx, buf),
        }
    } else {
        run_whole_behind_draw(engine, index, after, pool, set, cx, buf)
    };
    match &mut decision {
        Decision::Pick(pick) => pick.trace.seed = facts.seed,
        Decision::Shed(shed) => shed.trace.seed = facts.seed,
        Decision::Queue(queue) => queue.trace.seed = facts.seed,
    }
    decision
}

/// The name is read only for an engine whose builder says a catalog made its pickers: a picker
/// built in code may answer any name.
const TURNS_ITS_SET: &str = "round-robin";

const PICKS_IN_ORDER: &str = "passthrough";

const DRAWS_ONE: [&str; 2] = ["best", "random"];

const PICKS_BY_NO_SCORE: [&str; 3] = ["passthrough", "random", "round-robin"];

const ONLY_SCORES: &str = "least-cost";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnPicker {
    Turns,
    InOrder,
    Draws,
}

impl OwnPicker {
    fn named(name: &str) -> Option<Self> {
        match name {
            TURNS_ITS_SET => Some(Self::Turns),
            PICKS_IN_ORDER => Some(Self::InOrder),
            _ if DRAWS_ONE.contains(&name) => Some(Self::Draws),
            _ => None,
        }
    }
}

impl Engine {
    pub(crate) fn made_by_a_catalog(&mut self) {
        let mut any_turns = false;
        let tables = self.own_pickers.iter_mut().zip(self.set_turns.iter_mut());
        for ((own, turns), profile) in tables.zip(&self.profiles) {
            *own = OwnPicker::named(profile.picker.name());
            *turns = *own == Some(OwnPicker::Turns);
            any_turns |= *turns;
        }
        if any_turns {
            use crate::stages::filters::filters_represented_by_retry_key;

            if self.hard_retry_turns.is_empty() {
                self.hard_retry_turns = vec![None; self.profiles.len()].into_boxed_slice();
            }
            for ((retry, &turns), profile) in self
                .hard_retry_turns
                .iter_mut()
                .zip(&self.set_turns)
                .zip(&self.profiles)
            {
                if turns && filters_represented_by_retry_key(&profile.filters) {
                    retry.get_or_insert_with(|| Arc::new(OnceLock::new()));
                } else {
                    *retry = None;
                }
            }
        }
        #[cfg(feature = "in-process")]
        {
            self.turns_a_set = self.set_turns.contains(&true);
            self.every_retry_turns = !self.profiles.is_empty()
                && (0..self.profiles.len()).all(|at| self.turns_at_rest(at));
            for (in_order, profile) in self.picks_in_order.iter_mut().zip(&self.profiles) {
                *in_order = profile.picker.name() == PICKS_IN_ORDER;
            }
        }
    }

    pub(crate) fn leave_unasked(&mut self, sent_of: &[SentOf]) {
        let only_scores = |stage: &WeightedScorer| {
            let scorer = &stage.scorer;
            scorer.name() == ONLY_SCORES
                && !scorer.needs().signal_cells
                && !scorer.hears().intersects(EventSet::LEASE)
                && !scorer.refuses_by_reports()
                && scorer.scope().is_none()
                && !scorer.owns()
        };
        let profiles = self.profiles.iter().zip(sent_of);
        for (unasked, (profile, sent)) in self.unasked.iter_mut().zip(profiles) {
            *unasked = PICKS_BY_NO_SCORE.contains(&profile.picker.name())
                && sent.credit().is_none()
                && profile.scorers.iter().all(only_scores);
        }
    }

    #[inline]
    pub(crate) fn scorers_unasked(&self, position: u16) -> bool {
        let unasked = self.unasked.get(usize::from(position));
        unasked.is_some_and(|unasked| *unasked)
    }

    #[inline]
    pub(crate) fn own_picker(&self, position: u16) -> Option<OwnPicker> {
        let own = self.own_pickers.get(usize::from(position));
        own.copied().flatten()
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn picks_in_order(&self, position: u16) -> bool {
        self.picks_in_order
            .get(usize::from(position))
            .is_some_and(|in_order| *in_order)
    }

    #[cold]
    #[inline(never)]
    fn hard_retry_turns(&self, at: usize) -> Option<&RoundRobin> {
        self.hard_retry_turns
            .get(at)?
            .as_deref()
            .map(|cell| cell.get_or_init(RoundRobin::new))
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn turns_a_set(&self) -> bool {
        self.turns_a_set
    }
}

#[cfg(feature = "in-process")]
const DRAWS_BY_ITS_TEST: [&str; 6] = [
    "power-of-two",
    "power-of-two-count-first",
    "best",
    "random",
    "passthrough",
    "round-robin",
];

#[cfg(feature = "in-process")]
const PICKS_BY_NO_COUNT: [&str; 3] = ["passthrough", "random", "round-robin"];

#[cfg(feature = "in-process")]
const SCORES_BY_NO_COUNT: &str = "consistent-hash";

#[cfg(feature = "in-process")]
const SCORES_BY_ITS_BOOK: &str = "bucket";

const PICKS_THE_BEST_SCORE: &str = "best";

const DRAWS_TWO: [&str; 2] = ["power-of-two", "power-of-two-count-first"];

#[cfg(feature = "in-process")]
const DRAWS_ITS_PASS: [&str; 2] = ["passthrough", "random"];

#[cfg(feature = "in-process")]
fn draws_its_pass(profile: &Profile, from: usize) -> bool {
    from != usize::MAX && DRAWS_ITS_PASS.contains(&profile.picker.name())
}

#[cfg(feature = "in-process")]
pub(crate) type DrawnSide<'a> = (
    &'a [Candidate],
    &'a mut [Candidate],
    &'a mut dyn FnMut(&Candidate, &mut Candidate),
);

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrawnPair {
    No,
    Two,
    ItsPass,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy)]
pub(crate) struct PairDrawn<const PASS: bool> {
    profiles: [u16; 2],
}

#[cfg(feature = "in-process")]
pub(super) const WRITTEN_PAIR_FROM: usize = 8;

#[cfg(feature = "in-process")]
const _: () = assert!(2 <= WRITTEN_PAIR_FROM && WRITTEN_PAIR_FROM <= DRAW_FROM);

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Drawn {
    index: u16,
    vetoed: AllVetoed,
    claims: bool,
}

#[cfg(feature = "in-process")]
impl Drawn {
    pub(crate) const fn claims(self) -> bool {
        self.claims
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ShadowDrawn {
    live: Drawn,
    shadow: Drawn,
}

#[cfg(feature = "in-process")]
impl ShadowDrawn {
    pub(crate) const fn live(self) -> Drawn {
        self.live
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) enum RetryDraw {
    Turns(Drawn),
    Draws(Option<Drawn>),
}

/// Every veto set and an impossible count, so a stage that read an unwritten row would refuse it.
#[cfg(all(debug_assertions, feature = "in-process"))]
fn unwritten(fixed: &Candidate) -> Candidate {
    let mut row = *fixed;
    row.health.healthy = false;
    row.health.breaker_open = true;
    row.health.stalled = true;
    row.health.draining = true;
    row.health.overloaded = true;
    row.in_flight = u32::MAX;
    row
}

#[cfg(feature = "in-process")]
#[inline(always)]
fn mark_row_fresh(written: &mut Vec<u32>, pos: u32) -> bool {
    if written.contains(&pos) {
        return false;
    }
    written.push(pos);
    true
}

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn mark_first_refusal(written: &mut Vec<u32>, last_kept: u32, pos: u32) {
    debug_assert!(
        written.is_empty(),
        "`before_soft` holds another use's contents before the first refusal"
    );
    if last_kept != u32::MAX && last_kept != pos {
        written.push(last_kept);
    }
    written.push(pos);
}

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn write_once_marked(
    written: &mut Vec<u32>,
    fixed: &Candidate,
    row: &mut Candidate,
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
) {
    if mark_row_fresh(written, fixed.position) {
        write(fixed, row);
    }
}

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn mark_kept_rows(written: &mut Vec<u32>, kept: &[u32]) {
    if written.is_empty() {
        written.extend_from_slice(kept);
        return;
    }
    for &pos in kept {
        let _ = mark_row_fresh(written, pos);
    }
}

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn write_named_marked(
    named: AffinityRows<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    buf: &mut Buffers,
) {
    mark_kept_rows(&mut buf.before_soft, &buf.kept);
    let holders = named.holders.iter().map(|holder| holder.row);
    for place in holders.chain(named.warming.iter().copied()) {
        let at = place as usize;
        let (Some(fixed), Some(row)) = (fixed.get(at), rows.get_mut(at)) else {
            continue;
        };
        if mark_row_fresh(&mut buf.before_soft, place) {
            write(fixed, row);
        }
    }
}

#[cfg(feature = "in-process")]
#[inline(always)]
fn write_named_plain(
    named: AffinityRows<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    buf: &Buffers,
) {
    use std::cmp::Ordering;

    for holder in named.holders {
        let place = holder.row;
        let at = place as usize;
        let (Some(fixed), Some(row)) = (fixed.get(at), rows.get_mut(at)) else {
            continue;
        };
        if !buf.keeps(place) {
            write(fixed, row);
        }
    }
    if !named.warming.is_empty() {
        let mut holders = named.holders;
        for &place in named.warming {
            let mut held = false;
            while let Some((first, rest)) = holders.split_first() {
                match first.row.cmp(&place) {
                    Ordering::Less => holders = rest,
                    Ordering::Equal => {
                        holders = rest;
                        held = true;
                        break;
                    }
                    Ordering::Greater => break,
                }
            }
            if held {
                continue;
            }
            let at = place as usize;
            let (Some(fixed), Some(row)) = (fixed.get(at), rows.get_mut(at)) else {
                continue;
            };
            if !buf.keeps(place) {
                write(fixed, row);
            }
        }
    }
}

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn write_unmarked(
    written: &mut [u32],
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    skip_cx: Option<&Constraints<'_>>,
) -> bool {
    debug_assert_eq!(fixed.len(), rows.len());
    debug_assert!(
        written.iter().all(|&pos| (pos as usize) < fixed.len()),
        "`before_soft` holds an out-of-range row index"
    );
    written.sort_unstable();
    let len = fixed.len().min(rows.len());
    let (fixed, rows) = (&fixed[..len], &mut rows[..len]);
    let mut reported = true;
    let mut write_range = |rows: &mut [Candidate], fixed: &[Candidate], reported: &mut bool| {
        for (row, src) in rows.iter_mut().zip(fixed) {
            if skip_cx.is_some_and(|cx| !cx.admits_place(src.position, src.engine)) {
                row.id = src.id;
                row.position = src.position;
                row.engine = src.engine;
                continue;
            }
            write(src, row);
            *reported &= row.load.is_some();
        }
    };
    let mut start = 0usize;
    for &skip in written.iter() {
        let at = skip as usize;
        if at < start {
            continue;
        }
        if at >= len {
            break;
        }
        write_range(&mut rows[start..at], &fixed[start..at], &mut reported);
        reported &= rows[at].load.is_some();
        start = at + 1;
    }
    write_range(&mut rows[start..], &fixed[start..], &mut reported);
    reported
}

#[cfg(all(debug_assertions, feature = "in-process"))]
thread_local! {
    /// The shadow runs over the rows live just wrote, so resetting unasked rows to [`unwritten`]
    /// would wipe live's rows.
    static KEEP_DRAWN_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(test, feature = "in-process"))]
thread_local! {
    pub(crate) static DRAWN_FALLBACK_SCANS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(feature = "in-process")]
#[expect(
    clippy::too_many_arguments,
    reason = "the draw's inputs and the host's two halves of a row: the fixed rows, the buffer and the write"
)]
#[inline(never)]
fn run_drawn_written<const AGAIN: bool, const IMPLICIT_HEALTHY: bool>(
    engine: &Engine,
    index: u16,
    vetoed: AllVetoed,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    on_fallback: &mut dyn FnMut(),
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    defer_turns_for: &[u32],
) -> Decision {
    if cx.hard_excluded.is_some() {
        return run_drawn_written_hard::<AGAIN, IMPLICIT_HEALTHY>(
            engine,
            index,
            vetoed,
            facts,
            pool,
            fixed,
            rows,
            write,
            on_fallback,
            cx,
            buf,
            defer_turns_for,
        );
    }
    run_drawn_written_inner::<AGAIN, IMPLICIT_HEALTHY, false>(
        engine,
        index,
        vetoed,
        facts,
        pool,
        fixed,
        rows,
        write,
        on_fallback,
        cx,
        buf,
        &[],
    )
}

#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "cold out-of-line specialization isolating hard-exclusion retry code from the hot draw frame"
)]
fn run_drawn_written_hard<const AGAIN: bool, const IMPLICIT_HEALTHY: bool>(
    engine: &Engine,
    index: u16,
    vetoed: AllVetoed,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    on_fallback: &mut dyn FnMut(),
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    defer_turns_for: &[u32],
) -> Decision {
    run_drawn_written_inner::<AGAIN, IMPLICIT_HEALTHY, true>(
        engine,
        index,
        vetoed,
        facts,
        pool,
        fixed,
        rows,
        write,
        on_fallback,
        cx,
        buf,
        defer_turns_for,
    )
}

#[cfg(feature = "in-process")]
#[expect(
    clippy::too_many_arguments,
    reason = "shared body monomorphized by `HARD` so the unexcluded draw path has zero extra frame state"
)]
#[inline(always)]
fn run_drawn_written_inner<const AGAIN: bool, const IMPLICIT_HEALTHY: bool, const HARD: bool>(
    engine: &Engine,
    index: u16,
    vetoed: AllVetoed,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    on_fallback: &mut dyn FnMut(),
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    defer_turns_for: &[u32],
) -> Decision {
    let at = usize::from(index);
    let (profile, raw_tests) = (&engine.profiles[at], engine.row_tests[at]);
    let tests = raw_tests.map(|t| {
        if IMPLICIT_HEALTHY {
            t.with_healthy()
        } else {
            t
        }
    });
    debug_assert_eq!(fixed.len(), rows.len(), "one buffer row a fixed row");
    debug_assert_named(facts, fixed);
    if !IMPLICIT_HEALTHY && !HARD && draws_four_alike(engine, at, profile, facts, fixed.len()) {
        debug_assert!(
            cx.places.is_none(),
            "a request held to places is asked no draw over rows written when asked"
        );
        return run_drawn_written_four_alike(index, profile, facts, pool, fixed, rows, write, buf);
    }
    #[cfg(debug_assertions)]
    let keep_drawn_rows = KEEP_DRAWN_ROWS.with(|keep| keep.replace(false));
    let left = if AGAIN {
        buf.draw_left(profile, facts, fixed)
    } else {
        None
    };
    if left.is_none() {
        #[cfg(debug_assertions)]
        if !keep_drawn_rows {
            for (row, fixed) in rows.iter_mut().zip(fixed) {
                *row = unwritten(fixed);
            }
        }
        buf.reserve_empty(fixed.len());
        buf.reserve_exclusions(tests, facts.tried, cx.excluded);
        buf.before_soft.clear();
    }
    let masked = !cx.stalled.is_empty()
        && (IMPLICIT_HEALTHY
            || match raw_tests {
                Some(t) => t.has_healthy(),
                None => engine.unfolded_has_healthy(index),
            });
    let retry_turns = if HARD {
        cx.hard_excluded
            .filter(|_| {
                cx.places.map_or(!fixed.is_empty(), |p| {
                    !valid_places(fixed.len(), p).is_empty()
                })
            })
            .and_then(|hard| {
                let turns = engine.hard_retry_turns(at)?;
                let has_healthy = IMPLICIT_HEALTHY || engine.has_healthy(index);
                let key = hard_retry_turn_key(
                    buf.turnless,
                    profile,
                    facts,
                    pool,
                    fixed,
                    cx,
                    has_healthy,
                    tests,
                    hard,
                );
                Some((turns, key))
            })
    } else {
        None
    };
    let mut draw = Draw::new(facts.seed);
    let hard = HARD && cx.has_hard_exclusions();
    debug_assert!(
        cx.places.is_none() || hard,
        "a request held to places is asked no draw over rows written when asked without hard exclusions"
    );
    let drew = if let Some(left) = left {
        draw = Draw::new(left.state);
        left.drew
    } else {
        let (written, kept) = (&mut buf.before_soft, &mut buf.kept);
        let picker = &*profile.picker;
        let asked = tests.map(|tests| tests.asked(facts, cx));
        match asked {
            Some(asked) if asked == RowTests::none() && !masked && !hard && fixed.len() >= 2 => {
                let rows_ref = &mut *rows;
                let write_ref = &mut *write;
                let mut ask = move |fixed: &Candidate| {
                    let Some(row) = rows_ref.get_mut(fixed.position as usize) else {
                        return false;
                    };
                    write_ref(fixed, row);
                    true
                };
                picker.draw_first(facts, pool, fixed, &mut ask, kept, &mut draw)
            }
            Some(asked) if !masked && !hard && !asked.tests_tried() => {
                let rows_ref = &mut *rows;
                let write_ref = &mut *write;
                let written_ref = &mut *written;
                let mut marked = false;
                // Holds the one accepted row `power_of_two` keeps outside `kept` until its second draw lands.
                let mut last_kept = u32::MAX;
                let mut ask = move |fixed: &Candidate| {
                    let pos = fixed.position;
                    let Some(row) = rows_ref.get_mut(pos as usize) else {
                        return false;
                    };
                    if marked {
                        write_once_marked(written_ref, fixed, row, write_ref);
                    } else {
                        write_ref(fixed, row);
                    }
                    if asked.keeps_row(row) {
                        last_kept = pos;
                        true
                    } else {
                        if !marked {
                            marked = true;
                            mark_first_refusal(written_ref, last_kept, pos);
                        }
                        false
                    }
                };
                picker.draw_first(facts, pool, fixed, &mut ask, kept, &mut draw)
            }
            _ => {
                let rows_ref = &mut *rows;
                let write_ref = &mut *write;
                let written_ref = &mut *written;
                let lacks_healthy = IMPLICIT_HEALTHY && !engine.unfolded_has_healthy(index);
                let mut marked = false;
                let mut last_kept = u32::MAX;
                let mut ask = move |fixed: &Candidate| {
                    let pos = fixed.position;
                    if hard && !cx.admits_place(pos, fixed.engine) {
                        if !marked {
                            marked = true;
                            if last_kept != u32::MAX {
                                written_ref.push(last_kept);
                            }
                        }
                        return false;
                    }
                    let Some(row) = rows_ref.get_mut(pos as usize) else {
                        return false;
                    };
                    if marked {
                        write_once_marked(written_ref, fixed, row, write_ref);
                    } else {
                        write_ref(fixed, row);
                    }
                    let row = &*row;
                    let ok = match asked {
                        Some(tests) => {
                            tests.keeps(facts, row, cx) && !(masked && cx.masks(row.position))
                        }
                        None => {
                            (!lacks_healthy || Healthy.keep(facts, row, cx))
                                && profile.filters.iter().all(|f| f.keep(facts, row, cx))
                        }
                    };
                    if ok {
                        last_kept = pos;
                        true
                    } else {
                        if !marked {
                            marked = true;
                            mark_first_refusal(written_ref, last_kept, pos);
                        }
                        false
                    }
                };
                if HARD {
                    match cx.hard_excluded {
                        Some(hard) if engine.set_turns[at] => {
                            let excluded_ids = if asked.map_or_else(
                                || {
                                    profile
                                        .filters
                                        .iter()
                                        .any(|f| (f.as_ref() as &dyn Any).is::<NotTried>())
                                },
                                RowTests::tests_tried,
                            ) {
                                cx.excluded
                            } else {
                                &[]
                            };
                            retry_turns.is_some_and(|(turns, key)| {
                                draw_turns_hard(
                                    turns,
                                    key,
                                    fixed,
                                    cx.places,
                                    hard,
                                    masked.then_some(cx),
                                    excluded_ids,
                                    &mut ask,
                                    kept,
                                )
                            })
                        }
                        Some(_) if engine.takes_turns[at] => false,
                        Some(_) if cx.places.is_some() => cx.places.is_some_and(|places| {
                            draw_places_hard(
                                picker.name(),
                                fixed,
                                places,
                                &mut ask,
                                kept,
                                &mut draw,
                            )
                        }),
                        _ => picker.draw_first(facts, pool, fixed, &mut ask, kept, &mut draw),
                    }
                } else {
                    picker.draw_first(facts, pool, fixed, &mut ask, kept, &mut draw)
                }
            }
        }
    };
    debug_assert!(
        facts.named.is_none_or(|named| {
            let cap = engine.profile_needs[at].sample as usize;
            cap == 0 || named.holders.len().max(named.warming.len()) <= cap
        }),
        "each list of rows named stands at or under the profile's sample"
    );
    let resumed;
    let after = if draw.state() == facts.seed {
        facts
    } else {
        resumed = RequestFacts {
            seed: draw.state(),
            ..*facts
        };
        &resumed
    };
    if drew {
        let mut targets = Targets::new();
        match after.named {
            Some(named) if profile.picker.joined_by_named() => {
                if !buf.before_soft.is_empty() || (AGAIN && named.asks_again()) {
                    write_named_marked(named, fixed, rows, write, buf);
                } else {
                    write_named_plain(named, fixed, rows, write, buf);
                }
                let mut keep = |c: &Candidate| {
                    (!HARD || cx.admits_place(c.position, c.engine))
                        && profile.filters.iter().all(|f| f.keep(facts, c, cx))
                };
                order_joined::<AGAIN>(
                    engine.planned_at(index),
                    after,
                    named,
                    rows,
                    &mut keep,
                    buf,
                    &mut targets,
                );
            }
            Some(named) if AGAIN && named.asks_again() => {
                buf.leave(DrawOf::of(profile, facts, fixed), draw.state(), drew);
                return Decision::again();
            }
            _ => {
                let band = buf.combine(engine.planned_at(index), after, rows);
                profile.picker.order_drawn(
                    after,
                    rows,
                    &buf.kept,
                    buf.scores(),
                    band,
                    &mut targets,
                );
            }
        }
        if !targets.is_empty() {
            let trace = trace_drawn(index, facts, pool, rows, &buf.kept, buf.traced());
            return Decision::Pick(Pick {
                targets,
                trace,
                session_verdict: SessionVerdict::None,
            });
        }
    }
    if AGAIN {
        if let Some(named) = &after.named {
            let (written, kept) = (&mut buf.before_soft, &buf.kept);
            let mut passes = |place: u32| {
                let at = place as usize;
                let (Some(fixed), Some(row)) = (fixed.get(at), rows.get_mut(at)) else {
                    return false;
                };
                if hard && !cx.admits_place(place, fixed.engine) {
                    return false;
                }
                if mark_row_fresh(written, place) {
                    write(fixed, row);
                }
                let row = &*row;
                profile.filters.iter().all(|f| f.keep(facts, row, cx))
            };
            let joined = profile.picker.joined_by_named();
            let passes: Option<&mut dyn FnMut(u32) -> bool> = joined.then_some(&mut passes);
            if let Some(again) = again_behind_draw(index, named, drew, kept, passes) {
                buf.leave(DrawOf::of(profile, facts, fixed), draw.state(), drew);
                return again;
            }
        }
    }
    #[cfg(test)]
    DRAWN_FALLBACK_SCANS.with(|scans| scans.set(scans.get() + 1));
    on_fallback();
    let skip_cx = (hard && !engine.reads_for(facts.model, facts.phase).1).then_some(cx);
    let reported = if let Some(places) = cx.places.filter(|_| skip_cx.is_some()) {
        mark_kept_rows(&mut buf.before_soft, &buf.kept);
        buf.before_soft.sort_unstable();
        let mut reported = true;
        for &place in places {
            let at = place as usize;
            let (Some(src), Some(row)) = (fixed.get(at), rows.get_mut(at)) else {
                continue;
            };
            if !cx.admits_place(src.position, src.engine) {
                row.id = src.id;
                row.position = src.position;
                row.engine = src.engine;
                continue;
            }
            if buf.before_soft.binary_search(&place).is_err() {
                write(src, row);
            }
            reported &= row.load.is_some();
        }
        buf.before_soft.clear();
        reported
    } else if buf.before_soft.is_empty() && buf.kept.is_empty() {
        let mut reported = true;
        for (row, fixed) in rows.iter_mut().zip(fixed) {
            if skip_cx.is_some_and(|cx| !cx.admits_place(fixed.position, fixed.engine)) {
                row.id = fixed.id;
                row.position = fixed.position;
                row.engine = fixed.engine;
                continue;
            }
            write(fixed, row);
            reported &= row.load.is_some();
        }
        reported
    } else {
        mark_kept_rows(&mut buf.before_soft, &buf.kept);
        let reported = write_unmarked(&mut buf.before_soft, fixed, rows, write, skip_cx);
        buf.before_soft.clear();
        reported
    };
    buf.fallback_reported = reported;
    let pool = &PoolFacts { reported, ..*pool };
    let set = Set {
        candidates: rows,
        class: None,
        partnered: None,
        fold: None,
        encode: false,
        healthy: IMPLICIT_HEALTHY && !engine.has_healthy(index),
        vetoed,
    };
    let mut decision = match retry_turns {
        Some((turns, key)) => run_whole_hard_turns(
            engine,
            turns,
            index,
            after,
            pool,
            set,
            cx,
            buf,
            key,
            defer_turns_for,
        ),
        None => run_whole_behind_draw(engine, index, after, pool, set, cx, buf),
    };
    match &mut decision {
        Decision::Pick(pick) => pick.trace.seed = facts.seed,
        Decision::Shed(shed) => shed.trace.seed = facts.seed,
        Decision::Queue(queue) => queue.trace.seed = facts.seed,
    }
    decision
}

#[cfg(feature = "in-process")]
#[inline(never)]
fn pick_drawn_written(
    engine: &Engine,
    index: u16,
    facts: &mut RequestFacts<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    mut write: impl FnMut(&Candidate, &mut Candidate),
    buf: &mut Buffers,
) -> Option<Target> {
    use std::cmp::Ordering;

    use crate::{
        policies::power_of_two::{score_order, SMALL_POOL_BOUND},
        stages::pickers::draw_kept,
    };

    const _: () = assert!(SMALL_POOL_BOUND == 1);

    let at = usize::from(index);
    let (profile, tests) = (&engine.profiles[at], engine.row_tests[at]);
    debug_assert_eq!(fixed.len(), rows.len(), "one buffer row a fixed row");
    debug_assert_eq!(
        profile.picker.name(),
        "power-of-two",
        "place_drawn serves power-of-two alone"
    );
    #[cfg(debug_assertions)]
    for (row, fixed) in rows.iter_mut().zip(fixed) {
        *row = unwritten(fixed);
    }
    let saved_seed = facts.seed;
    let (mut draw, cx) = (Draw::new(saved_seed), &Constraints::default());
    let mut ask = |f: &Candidate| {
        rows.get_mut(f.position as usize).is_some_and(|r| {
            write(f, r);
            tests.map_or_else(
                || profile.filters.iter().all(|s| s.keep(facts, r, cx)),
                |t| t.keeps(facts, r, cx),
            )
        })
    };
    let small = fixed.len() < DRAW_FROM;
    let mut refused = if small {
        DRAW_BOUND - SMALL_POOL_BOUND
    } else {
        0
    };
    let a = draw_kept(&mut draw, fixed, None, &mut ask, &mut refused)?;
    let b = draw_kept(&mut draw, fixed, Some(a), &mut ask, &mut refused)?;
    if !small {
        facts.seed = draw.state();
    }
    let (kept, plan) = ([a as u32, b as u32], engine.planned_at(index));
    let (scores, band) = match plan.scorers.as_slice() {
        [only] if plan.sole_unit() => {
            let mut out = [0.0f32; 2];
            let sb = only.scorer.score(facts, rows, &kept, &mut out);
            debug_assert!(bandless(only, sb));
            let c = |v: f32| 0.0 + v.clamp(0.0, 1.0);
            ([c(out[0]), c(out[1])], TieBand(c(sb.0)))
        }
        _ => {
            buf.reserve_empty(2);
            buf.kept.extend(kept);
            let band = buf.combine(plan, facts, rows);
            ([buf.scores()[0], buf.scores()[1]], band)
        }
    };
    // Only the scorers read the advanced seed; the caller gets `facts` back unchanged.
    facts.seed = saved_seed;
    let picked = match score_order(&scores, band, 0, 1) {
        Ordering::Less => a,
        Ordering::Greater => b,
        Ordering::Equal => {
            // A one-refusal small draw used two values, matching `Draw::new(saved_seed).skip(2)`.
            let tie = if small {
                draw.below(2)
            } else {
                draw.skip(2).below(2)
            };
            [a.min(b), a.max(b)][tie]
        }
    };
    Some(target_of(&rows[picked]))
}

#[cfg(feature = "in-process")]
#[expect(
    clippy::too_many_arguments,
    reason = "the draw's inputs and the host's two halves of a row: the fixed rows, the buffer and the write"
)]
#[inline(never)]
fn pick_drawn_admitted(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate) -> bool,
    buf: &mut Buffers,
) -> Option<Target> {
    let at = usize::from(index);
    let (profile, tests) = (&engine.profiles[at], engine.row_tests[at]);
    debug_assert_eq!(fixed.len(), rows.len(), "one buffer row a fixed row");
    debug_assert!(
        fixed.len() >= DRAW_FROM && DRAWS_TWO.contains(&profile.picker.name()),
        "a draw of two, made again behind a refused row"
    );
    #[cfg(debug_assertions)]
    for (row, fixed) in rows.iter_mut().zip(fixed) {
        *row = unwritten(fixed);
    }
    buf.reserve_empty(fixed.len());
    let mut draw = Draw::new(facts.seed);
    let cx = &Constraints::default();
    let drew = {
        let mut ask = |fixed: &Candidate| {
            let Some(row) = rows.get_mut(fixed.position as usize) else {
                return false;
            };
            if !write(fixed, row) {
                return false;
            }
            let row = &*row;
            match tests {
                Some(tests) => tests.keeps(facts, row, cx),
                None => profile.filters.iter().all(|f| f.keep(facts, row, cx)),
            }
        };
        buf.draw_first(&*profile.picker, facts, pool, fixed, &mut ask, &mut draw)
    };
    if !drew {
        return None;
    }
    let resumed;
    let after = if draw.state() == facts.seed {
        facts
    } else {
        resumed = RequestFacts {
            seed: draw.state(),
            ..*facts
        };
        &resumed
    };
    let band = buf.combine(engine.planned_at(index), after, rows);
    let mut targets = Targets::new();
    profile
        .picker
        .order_drawn(after, rows, &buf.kept, buf.scores(), band, &mut targets);
    targets.as_slice().first().copied()
}

/// The pick is drawn, tested and ordered in `room`; read it only on success.
#[cfg(feature = "in-process")]
#[expect(
    clippy::too_many_arguments,
    reason = "the draw's inputs, the side, its refused places, scratch and both outputs"
)]
#[inline(never)]
fn run_side_drawn_written<'r, const PASS: bool, const ONE: bool>(
    engine: &Engine,
    (index, tests_gate): (u16, bool),
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    (fixed, rows, write): DrawnSide<'_>,
    refused_places: Option<(&dyn RefusedPlaces, usize)>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    room: &'r mut Decision,
    fallback: &mut PairFallback,
) -> Option<&'r mut Pick> {
    let at = usize::from(index);
    let (profile, tests) = (&engine.profiles[at], engine.row_tests[at]?);
    debug_assert_eq!(fixed.len(), rows.len(), "one buffer row a fixed row");
    #[cfg(debug_assertions)]
    for (row, fixed) in rows.iter_mut().zip(fixed) {
        *row = unwritten(fixed);
    }
    if places::stated(cx) {
        return None;
    }
    buf.reserve_empty(fixed.len());
    buf.reserve_exclusions(Some(tests), facts.tried, cx.excluded);
    let masked = tests.masked(cx);
    let (mut retried, mut gate_refused) = (false, false);
    let mut ask = |fixed: &Candidate| {
        let kept = rows.get_mut(fixed.position as usize).is_some_and(|row| {
            write(fixed, row);
            if tests.keeps(facts, row, cx) && !(masked && cx.masks(row.position)) {
                return true;
            }
            let admitted = match facts.phase {
                Phase::Prefill => row.has_capacity,
                Phase::Decode => row.has_room,
                Phase::Single | Phase::Encode => true,
            };
            gate_refused |= tests_gate && !admitted;
            false
        });
        retried |= !kept;
        kept
    };
    let mut draw = Draw::new(facts.seed);
    let picker = &*profile.picker;
    let drew = if ONE {
        let mut held = false;
        let mut first = |fixed: &Candidate| {
            held = held || ask(fixed);
            held
        };
        buf.draw_first(picker, facts, pool, fixed, &mut first, &mut draw)
    } else if let Some((set, open)) = refused_places {
        let retries = picker.draw_first_open(fixed, &mut ask, &mut buf.kept, &mut draw, set, open);
        retried |= retries != Some(0);
        retries.is_some()
    } else {
        buf.draw_first(picker, facts, pool, fixed, &mut ask, &mut draw)
    };
    if retried {
        fallback.retry(gate_refused);
    }
    if !drew || (PASS && retried) {
        return None;
    }
    if ONE {
        buf.keep_front(1);
    }
    // Any retry can spend the value the pass would use for a tie.
    let resumed;
    let order = if retried {
        resumed = RequestFacts {
            seed: draw.state(),
            ..*facts
        };
        &resumed
    } else {
        facts
    };
    let band = buf.combine(engine.planned_at(index), order, rows);
    *room = Decision::Pick(Pick {
        targets: Targets::new(),
        trace: Trace::default(),
        session_verdict: SessionVerdict::None,
    });
    let Decision::Pick(pick) = room else {
        return None;
    };
    profile.picker.order_drawn(
        order,
        rows,
        &buf.kept,
        buf.scores(),
        band,
        &mut pick.targets,
    );
    if pick.targets.is_empty() {
        return None;
    }
    pick.trace = if PASS {
        let first = fixed.iter().take(TRACE_TOP).map(|row| (row.id, 0.0));
        trace_ordered(index, facts, pool, first)
    } else {
        trace_drawn(index, facts, pool, rows, &buf.kept, buf.traced())
    };
    let narrowed = refused_places.is_some_and(|(_, open)| (1..fixed.len()).contains(&open));
    pick.trace.survivors = if retried || narrowed {
        Survivors::NOT_COUNTED
    } else {
        Survivors::counted(fixed.len() as u32)
    };
    Some(pick)
}

#[inline(never)]
fn run_encode(
    profile: Planned<'_>,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    let set = Set {
        encode: true,
        ..set
    };
    run_single(profile, index, facts, pool, set, cx, buf)
}

/// How a binding places a request: by one profile, as a prefill and decode pair, or as encode,
/// prefill and decode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Plan {
    #[default]
    Single,
    PdPair,
    Epd {
        encode: u16,
    },
}

impl Plan {
    #[cfg(feature = "in-process")]
    pub(crate) const fn pairs(self, phase: Phase) -> bool {
        match self {
            Self::Single => false,
            Self::PdPair => matches!(phase, Phase::Prefill | Phase::Decode),
            Self::Epd { .. } => !matches!(phase, Phase::Single),
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn places(self, phase: Phase) -> bool {
        self.pairs(phase) || matches!((self, phase), (Self::Single, Phase::Single))
    }
}

fn profile_index(binding: &Binding, phase: Phase) -> Option<u16> {
    match (binding.plan, phase) {
        (Plan::Single, _) | (Plan::PdPair | Plan::Epd { .. }, Phase::Prefill) => {
            Some(binding.profile)
        }
        (Plan::PdPair | Plan::Epd { .. }, Phase::Decode) => {
            Some(binding.decode_profile.unwrap_or(binding.profile))
        }
        (Plan::Epd { encode }, Phase::Encode) => Some(encode),
        (Plan::PdPair, Phase::Single | Phase::Encode) | (Plan::Epd { .. }, Phase::Single) => None,
    }
}

fn holders_index(entry: &Entry, phase: Phase) -> Option<u16> {
    match entry.binding.plan {
        Plan::Single => Some(entry.holders_by),
        Plan::PdPair | Plan::Epd { .. } => profile_index(&entry.binding, phase),
    }
}

fn live_sides(binding: &Binding) -> [u16; 2] {
    let prefill = binding.profile;
    [prefill, binding.decode_profile.unwrap_or(prefill)]
}

fn held_to<'l>(lives: &'l [u16; 2], side: PairSide, facts: &RequestFacts<'_>) -> &'l [u16] {
    match facts.decode_ring_positions {
        Some(_) => std::slice::from_ref(&lives[side.index()]),
        None => lives,
    }
}

fn paired(entry: &Entry) -> Option<&Entry> {
    matches!(entry.binding.plan, Plan::PdPair | Plan::Epd { .. }).then_some(entry)
}

fn shadow_index(binding: &Binding, phase: Phase) -> Option<u16> {
    match (binding.plan, phase) {
        (Plan::Single, _) | (Plan::PdPair | Plan::Epd { .. }, Phase::Prefill) => binding.shadow,
        (Plan::PdPair | Plan::Epd { .. }, Phase::Decode) => binding.decode_shadow,
        (Plan::PdPair | Plan::Epd { .. }, Phase::Single | Phase::Encode) => None,
    }
}

/// A binding: which profile (or plan of profiles) a request resolves to.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Binding {
    pub model: String,
    pub plan: Plan,
    pub profile: u16,
    pub decode_profile: Option<u16>,
    pub shadow: Option<u16>,
    pub decode_shadow: Option<u16>,
    pub sessions: Option<SessionRule>,
}

impl Binding {
    /// The binding of the models `model` names to the profile at `profile`, as a document's binding
    /// that states those two and nothing else: the `single` plan, no shadow and no session rule.
    #[must_use]
    pub fn of(model: String, profile: u16) -> Self {
        Self {
            model,
            plan: Plan::Single,
            profile,
            decode_profile: None,
            shadow: None,
            decode_shadow: None,
            sessions: None,
        }
    }

    fn single_shadow(&self) -> Option<u16> {
        (self.plan == Plan::Single).then_some(self.shadow).flatten()
    }

    fn covers(&self, phase: Phase) -> bool {
        profile_index(self, phase).is_some()
    }

    fn pattern(&self) -> Pattern<'_> {
        match (self.model.strip_prefix('*'), self.model.strip_suffix('*')) {
            _ if self.model == "*" => Pattern::Any,
            (Some(suffix), _) => Pattern::Suffix(suffix),
            (_, Some(prefix)) => Pattern::Prefix(prefix),
            _ => Pattern::Exact(&self.model),
        }
    }

    fn shares_a_model(&self, other: &Self) -> bool {
        use Pattern::{Any, Exact, Prefix, Suffix};
        match (self.pattern(), other.pattern()) {
            (Any, _) | (_, Any) | (Prefix(_), Suffix(_)) | (Suffix(_), Prefix(_)) => true,
            (Prefix(a), Prefix(b)) => a.starts_with(b) || b.starts_with(a),
            (Suffix(a), Suffix(b)) => a.ends_with(b) || b.ends_with(a),
            (Exact(a), Exact(b)) => a == b,
            (Exact(id), Prefix(prefix)) | (Prefix(prefix), Exact(id)) => id.starts_with(prefix),
            (Exact(id), Suffix(suffix)) | (Suffix(suffix), Exact(id)) => id.ends_with(suffix),
        }
    }

    fn names_every_model_of(&self, other: &Self) -> bool {
        use Pattern::{Any, Exact, Prefix, Suffix};
        match (self.pattern(), other.pattern()) {
            (Any, _) => true,
            (Prefix(wider), Prefix(prefix)) => prefix.starts_with(wider),
            (Suffix(wider), Suffix(suffix)) => suffix.ends_with(wider),
            (Prefix(wider), Exact(id)) => id.starts_with(wider),
            (Suffix(wider), Exact(id)) => id.ends_with(wider),
            (Exact(own), Exact(id)) => own == id,
            (Exact(_), Any | Prefix(_) | Suffix(_))
            | (Prefix(_), Any | Suffix(_))
            | (Suffix(_), Any | Prefix(_)) => false,
        }
    }
}

enum Pattern<'a> {
    Any,
    Suffix(&'a str),
    Prefix(&'a str),
    Exact(&'a str),
}

impl Pattern<'_> {
    fn glob(&self) -> Glob {
        match *self {
            Self::Any => Glob::Any,
            Self::Suffix(suffix) => Glob::Suffix(suffix.into()),
            Self::Prefix(prefix) => Glob::Prefix(prefix.into()),
            Self::Exact(_) => Glob::Exact,
        }
    }
}

#[derive(Debug)]
enum Glob {
    Any,
    Suffix(Box<str>),
    Prefix(Box<str>),
    Exact,
}

impl Glob {
    #[inline(always)]
    fn covers(&self, pattern: &str, model: &str) -> bool {
        match self {
            Self::Any => true,
            Self::Suffix(suffix) => model.ends_with(&**suffix),
            Self::Prefix(prefix) => model.starts_with(&**prefix),
            Self::Exact => pattern == model,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NamedBy {
    pub(crate) cap: u32,
    pub(crate) rule: Option<WarmUpRule>,
    pub(crate) sent: bool,
    pub(crate) sent_alone: bool,
    pub(crate) tree_alone: bool,
    pub(crate) sizes_sends: bool,
    pub(crate) accounting: u32,
    held: Held,
}

impl NamedBy {
    fn sent_prefixes(&self) -> Option<(bool, u32)> {
        self.sent.then_some((self.sent_alone, self.accounting))
    }

    fn names_as(&self, other: &Self) -> bool {
        let fills = self.cap != u32::MAX;
        (self.cap, self.rule) == (other.cap, other.rule)
            && (self.sent, self.sent_alone) == (other.sent, other.sent_alone)
            && self.tree_alone == other.tree_alone
            && self.accounting == other.accounting
            && (!fills || self.held.same_test(other.held))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Held {
    Unasked,
    Folded(RowTests),
    Called,
}

impl Held {
    /// Not `==` (what `Engine::read_as` asks): two `Called` are never one test, as per-call filters
    /// are not known to refuse the same rows.
    fn same_test(self, other: Self) -> bool {
        match (self, other) {
            (Self::Unasked, Self::Unasked) => true,
            (Self::Folded(own), Self::Folded(others)) => own == others,
            _ => false,
        }
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillHolders {
    Unstated,
    Stated,
    Unnamed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShadowRows {
    Same,
    Unnamed,
    Own,
    Apart,
    Sides,
    SameShown,
    UnnamedShown,
}

impl ShadowRows {
    #[cfg(feature = "in-process")]
    pub(crate) const fn shown(self) -> bool {
        matches!(self, Self::SameShown | Self::UnnamedShown)
    }

    #[cfg(feature = "in-process")]
    pub(crate) const fn plain(self) -> Self {
        match self {
            Self::SameShown => Self::Same,
            Self::UnnamedShown => Self::Unnamed,
            word => word,
        }
    }

    const fn shown_where(self, shown: bool) -> Self {
        match self {
            Self::Same if shown => Self::SameShown,
            Self::Unnamed if shown => Self::UnnamedShown,
            word => word,
        }
    }

    fn of(
        binding: &Binding,
        named_by: &[NamedBy],
        needs: &[Needs],
        beside: impl FnOnce() -> bool,
    ) -> Self {
        let Some(shadow) = binding.single_shadow().map(usize::from) else {
            return Self::Apart;
        };
        let live = usize::from(binding.profile);
        let (Some(live), Some(by)) = (named_by.get(live), named_by.get(shadow)) else {
            return Self::Apart;
        };
        let column = needs.get(shadow).is_some_and(|needs| needs.affinity);
        match (live.cap, by.cap) {
            (0, 0) if by.sent && (live.sent, live.sent_alone) != (true, by.sent_alone) => {
                Self::Apart
            }
            (0, 0) => Self::Same,
            (_, 0) if !column => Self::Unnamed,
            (_, 0) => Self::Apart,
            _ if live.names_as(by) => Self::Same,
            (live_cap, _) => {
                let left = live_cap == 0;
                let ruled = live.rule == by.rule || (left && live.rule.is_none());
                let recorded = if left && !live.sent {
                    !(by.sent && beside())
                } else {
                    (live.sent, live.sent_alone) == (by.sent, by.sent_alone)
                };
                if ruled && recorded {
                    Self::Own
                } else {
                    Self::Apart
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideShadow {
    None,
    Plain(u16),
    Shown(u16),
}

impl SideShadow {
    const fn index(self) -> Option<u16> {
        match self {
            Self::None => None,
            Self::Plain(index) | Self::Shown(index) => Some(index),
        }
    }

    #[inline(always)]
    const fn of<const SHOWN: bool>(self) -> Option<u16> {
        match (self, SHOWN) {
            (Self::Plain(index), false) | (Self::Shown(index), true) => Some(index),
            (Self::None, _) | (Self::Plain(_), true) | (Self::Shown(_), false) => None,
        }
    }
}

fn side_shadows(binding: &Binding, live: &[bool], marks: &[Marks]) -> [SideShadow; 2] {
    if !matches!(binding.plan, Plan::PdPair | Plan::Epd { .. }) {
        return [SideShadow::None; 2];
    }
    [binding.shadow, binding.decode_shadow].map(|shadow| {
        let free = shadow.filter(|&index| live.get(usize::from(index)) == Some(&false));
        let scoped = |index: u16| {
            marks
                .get(usize::from(index))
                .is_some_and(|own| own.scoped())
        };
        match free {
            None => SideShadow::None,
            Some(index) if scoped(index) => SideShadow::Shown(index),
            Some(index) => SideShadow::Plain(index),
        }
    })
}

fn side_reads_another_column(
    live: u16,
    second: u16,
    named_by: &[NamedBy],
    needs: &[Needs],
) -> bool {
    let carried = |index: u16| {
        let by = named_by.get(usize::from(index))?;
        Some((by.rule, by.sent.then_some(by.sent_alone)))
    };
    let column = needs
        .get(usize::from(second))
        .is_some_and(|needs| needs.affinity);
    column && carried(live) != carried(second)
}

fn live_reader_beside(bindings: &[Binding], at: usize, named_by: &[NamedBy]) -> bool {
    let Some(own) = bindings.get(at) else {
        return false;
    };
    let sent = |other: &Binding, phase: Phase| {
        profile_index(other, phase)
            .and_then(|index| named_by.get(usize::from(index)))
            .is_some_and(|by| by.sent)
    };
    let reads = |other: &Binding, phase: Phase| other.covers(phase) && sent(other, phase);
    let side = |other: &Binding| {
        matches!(other.plan, Plan::PdPair | Plan::Epd { .. })
            && other.covers(Phase::Prefill)
            && sent(other, Phase::Decode)
    };
    bindings.iter().enumerate().any(|(other_at, other)| {
        if other_at == at || !own.shares_a_model(other) {
            return false;
        }
        if other_at < at {
            let takes = PHASES
                .iter()
                .all(|&phase| !own.covers(phase) || other.covers(phase));
            !takes && (side(other) || PHASES.iter().any(|&phase| reads(other, phase)))
        } else {
            let left = |&phase: &Phase| !own.covers(phase) && reads(other, phase);
            (!own.covers(Phase::Prefill) && side(other)) || PHASES.iter().any(left)
        }
    })
}

/// The engine: validated profiles and the ordered bindings over them, and the session table the
/// bindings' sessions rules read.
#[derive(Debug)]
pub struct Engine {
    profiles: Vec<Arc<Profile>>,
    #[cfg(feature = "in-process")]
    born: Vec<u64>,
    bindings: Vec<Entry>,
    by_model: Option<Box<ByModel>>,
    every_model: u8,
    shadow_rules: Box<[(Option<Assignment>, AllVetoed)]>,
    shadow_rows: Box<[ShadowRows]>,
    shadow_sides: Box<[[SideShadow; 2]]>,
    side_apart: Box<[[bool; 2]]>,
    generation: u64,
    needs: Needs,
    phase_needs: [Needs; PHASES.len()],
    keyed: [bool; PHASES.len()],
    sessions: Arc<SessionTable>,
    assignment: AssignmentStages,
    marks: Vec<Marks>,
    #[cfg(feature = "in-process")]
    rule_overrides: bool,
    #[cfg(feature = "in-process")]
    prefills_read_holders: bool,
    #[cfg(feature = "in-process")]
    every_prefill_reads_holders: bool,
    head_places: Vec<HeadPlaces>,
    #[cfg(feature = "in-process")]
    shadow_rings: bool,
    profile_needs: Vec<Needs>,
    named_by: Vec<NamedBy>,
    /// Per profile, its match threshold if it reads affinity, else `-1.0`. Empty if none reads it.
    #[cfg(feature = "in-process")]
    selection_thresholds: Arc<[f32]>,
    rows_word: Vec<u16>,
    most_rows: u16,
    row_tests: Vec<Option<RowTests>>,
    own_pickers: Box<[Option<OwnPicker>]>,
    unasked: Box<[bool]>,
    #[cfg(feature = "in-process")]
    held_masks: Vec<u64>,
    set_turns: Box<[bool]>,
    hard_retry_turns: Box<[Option<Arc<OnceLock<RoundRobin>>>]>,
    #[cfg(feature = "in-process")]
    turns_a_set: bool,
    #[cfg(feature = "in-process")]
    every_retry_turns: bool,
    #[cfg(feature = "in-process")]
    picks_in_order: Box<[bool]>,
    #[cfg(feature = "in-process")]
    takes_turns: Box<[bool]>,
    #[cfg(feature = "in-process")]
    some_take_turns: bool,
    #[cfg(feature = "in-process")]
    sides_by_rows: Box<[[bool; 2]]>,
    #[cfg(feature = "in-process")]
    some_hold_a_pair: bool,
    #[cfg(feature = "in-process")]
    orders_by_rows: Box<[bool]>,
    #[cfg(feature = "in-process")]
    some_hold_ahead: bool,
    #[cfg(feature = "in-process")]
    names_any: bool,
    reads_no_request: Box<[bool]>,
    orders: Vec<Order>,
    #[cfg(feature = "in-process")]
    written_from: Box<[usize]>,
    #[cfg(feature = "in-process")]
    written_least: usize,
    #[cfg(feature = "in-process")]
    pairs_drawn: bool,
    #[cfg(feature = "in-process")]
    pairs_drawn_in: [bool; 2],
    #[cfg(feature = "in-process")]
    rows_stand: bool,
    #[cfg(feature = "in-process")]
    reads_no_count: Box<[bool]>,
    #[cfg(feature = "in-process")]
    by_binding: ByBinding,
    #[cfg(feature = "in-process")]
    some_stand: [bool; 2],
    seat_flags: u8,
    canary_places_apart: bool,
    explain_sample: u32,
    #[cfg(feature = "follower")]
    host_holds: bool,
    #[cfg(feature = "in-process")]
    asks_ring_by_request: bool,
    keepers: Vec<StagePlace>,
    takers: Takers,
    pub(crate) sent_credits: Vec<Arc<DispatchCredit>>,
    one_whole_count: bool,
    tells: Tells,
    #[cfg(feature = "in-process")]
    admitted: Option<Arc<admission::Admitted>>,
    #[cfg(feature = "in-process")]
    tenant_bands: Option<Arc<TenantBands>>,
    #[cfg(feature = "in-process")]
    sent_of: Vec<SentOf>,
    #[cfg(feature = "in-process")]
    sent_born: Vec<u64>,
    #[cfg(feature = "in-process")]
    sent_under: Vec<SentSettings>,
    #[cfg(feature = "in-process")]
    sent_counts_ended: Vec<bool>,
    #[cfg(feature = "in-process")]
    heard_since: Vec<(StagePlace, u64)>,
    #[cfg(feature = "in-process")]
    stage_table: Option<u64>,
    #[cfg(feature = "in-process")]
    front_rows: RowWords,
    hears: EventSet,
    stages_hear: EventSet,
    plans: Vec<StagePlan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StagePlace {
    Scorer { profile: usize, stage: usize },
    Picker { profile: usize },
}

impl StagePlace {
    fn keepers(profiles: &[Profile]) -> Vec<Self> {
        let mut keepers = Vec::new();
        for (at, profile) in profiles.iter().enumerate() {
            for (stage, weighted) in profile.scorers.iter().enumerate() {
                if weighted.scorer.keeps_loads() {
                    keepers.push(Self::Scorer { profile: at, stage });
                }
            }
            if profile.picker.keeps_loads() {
                keepers.push(Self::Picker { profile: at });
            }
        }
        keepers
    }

    #[inline(always)]
    fn stage(self, profiles: &[Arc<Profile>]) -> &dyn Lifecycle {
        match self {
            Self::Scorer { profile, stage } => &*profiles[profile].scorers[stage].scorer,
            Self::Picker { profile } => &*profiles[profile].picker,
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn profile(self) -> usize {
        let (Self::Scorer { profile, .. } | Self::Picker { profile }) = self;
        profile
    }

    #[cfg(feature = "in-process")]
    fn within(self) -> Option<usize> {
        match self {
            Self::Scorer { stage, .. } => Some(stage),
            Self::Picker { .. } => None,
        }
    }

    #[cfg(feature = "in-process")]
    fn in_profile(self, profile: usize) -> Self {
        match self {
            Self::Scorer { stage, .. } => Self::Scorer { profile, stage },
            Self::Picker { .. } => Self::Picker { profile },
        }
    }

    #[cfg(feature = "in-process")]
    fn lasting_parts(profiles: &[Arc<Profile>]) -> Vec<(Self, &'static str)> {
        let mut parts = Vec::new();
        for (at, profile) in profiles.iter().enumerate() {
            for (stage, weighted) in profile.scorers.iter().enumerate() {
                if weighted.scorer.lasting_part().is_some() {
                    let place = Self::Scorer { profile: at, stage };
                    parts.push((place, weighted.scorer.name()));
                }
            }
            if profile.picker.lasting_part().is_some() {
                let place = Self::Picker { profile: at };
                parts.push((place, profile.picker.name()));
            }
        }
        parts
    }
}

#[derive(Debug, Default)]
struct Takers {
    issued: Vec<StagePlace>,
    dispatched: Vec<StagePlace>,
    completed: Vec<StagePlace>,
    released: Vec<StagePlace>,
}

impl Takers {
    fn list(&mut self, place: StagePlace, hears: EventSet) {
        let lists = [
            (EventKind::Issued, &mut self.issued),
            (EventKind::Dispatched, &mut self.dispatched),
            (EventKind::Completed, &mut self.completed),
            (EventKind::Released, &mut self.released),
        ];
        for (kind, list) in lists {
            if hears.contains(kind) {
                list.push(place);
            }
        }
    }

    #[inline(always)]
    fn of(&self, kind: EventKind) -> &[StagePlace] {
        match kind {
            EventKind::Issued => &self.issued,
            EventKind::Dispatched => &self.dispatched,
            EventKind::Completed => &self.completed,
            EventKind::Released => &self.released,
            EventKind::Membership | EventKind::Signal => &[],
        }
    }

    #[cfg(feature = "in-process")]
    fn every(&self) -> [&[StagePlace]; 4] {
        let Self {
            issued,
            dispatched,
            completed,
            released,
        } = self;
        [issued, dispatched, completed, released]
    }
}

pub(crate) const SAMPLES_DECISIONS: u8 = 2;
pub(crate) const SHADOWS: u8 = 4;
pub(crate) const CANARIES: u8 = 8;
pub(crate) const LABELS: u8 = 16;
pub(crate) const PAIR_CANARIES: u8 = 32;
pub(crate) const ADMISSIONS: u8 = 64;
pub(crate) const ESTIMATES: u8 = 128;
#[cfg(feature = "in-process")]
pub(crate) const PUTS_OUT: u8 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Tells {
    Whole = 0,
    Holding = 1,
    #[cfg(feature = "in-process")]
    Ended = 2,
    #[cfg(feature = "in-process")]
    EndedHolding = 3,
    #[cfg(feature = "in-process")]
    LoadLimits = 4,
    #[cfg(feature = "in-process")]
    LoadLimitsHolding = 5,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Order {
    ranks: u8,
    alike: u8,
    fronts: u8,
    room: f32,
}

impl Order {
    const MOST: usize = 8;
    const LEAST: f32 = 1e-4;

    fn of(profile: &Profile) -> Self {
        let stages = &profile.scorers;
        let mut order = Self::default();
        let sound = stages
            .iter()
            .all(|stage| stage.weight > 0.0 && stage.weight.is_finite());
        if !sound {
            return order;
        }
        let total: f32 = stages.iter().map(|stage| stage.weight).sum();
        let mut room = f32::INFINITY;
        for (i, stage) in stages.iter().enumerate().take(Self::MOST) {
            match stage.scorer.spread() {
                ScoreSpread::Alike => order.alike |= 1 << i,
                ScoreSpread::Levels(step) => {
                    let behind: f32 = stages[i + 1..]
                        .iter()
                        .filter(|later| later.scorer.spread() != ScoreSpread::Alike)
                        .map(|later| later.weight)
                        .sum();
                    let over = (stage.weight * step - behind) / total;
                    if over.is_nan() || over < Self::LEAST {
                        break;
                    }
                    room = room.min(over / 2.0);
                    let alone = stages[i + 1..].iter().all(|later| {
                        later.scorer.spread() == ScoreSpread::Alike || later.scorer.front_wise()
                    });
                    if alone {
                        order.fronts |= 1 << i;
                    }
                }
                ScoreSpread::Any => break,
            }
            order.ranks = i as u8 + 1;
        }
        let plain = stages[usize::from(order.ranks)..]
            .iter()
            .filter(|later| later.scorer.spread() != ScoreSpread::Alike)
            .count();
        if plain > 1 {
            order.fronts = 0;
        }
        order.room = if room.is_finite() { room } else { 0.0 };
        order
    }

    const fn ranks(self, i: usize) -> bool {
        i < self.ranks as usize
    }

    const fn gains(self) -> bool {
        self.fronts != 0 || self.alike != 0
    }

    const fn fronts(self, i: usize) -> bool {
        self.ranks(i) && self.fronts & (1 << i) != 0
    }

    const fn alike(self, i: usize) -> bool {
        self.ranks(i) && self.alike & (1 << i) != 0
    }
}

pub(crate) type RingProfiles = (Option<usize>, Option<usize>);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum HeadPlaces {
    #[default]
    Unread,
    Rule(u32, Box<[u32]>),
    Apart,
}

impl HeadPlaces {
    fn of(profile: &Profile) -> Self {
        let mut found = Self::Unread;
        for stage in &profile.scorers {
            let stated = match stage.scorer.places_by_heads() {
                Some(rule) => Self::Rule(rule.depth, rule.boundaries.into()),
                None if stage.scorer.needs().ring => return Self::Apart,
                None => continue,
            };
            if found != Self::Unread && found != stated {
                return Self::Apart;
            }
            found = stated;
        }
        found
    }

    fn with<'a>(&'a self, other: Option<&'a Self>) -> Option<HeadRule<'a>> {
        let one = match (self, other) {
            (one, None | Some(Self::Unread)) => one,
            (Self::Unread, Some(one)) => one,
            (own, Some(other)) if own == other => own,
            _ => return None,
        };
        match one {
            Self::Rule(depth, boundaries) => Some(HeadRule {
                depth: *depth,
                boundaries,
            }),
            Self::Unread | Self::Apart => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Marks(u32);

impl Marks {
    const SCOPED: u32 = 1;
    const BY_ASSIGNMENT: u32 = 1 << 1;
    const DRAWS_FIRST: u32 = 1 << 2;
    const JOINED: u32 = 1 << 3;
    const RANKED: u32 = 1 << 4;
    const KEYED: u32 = 1 << 5;
    const KEYED_SCOPE: u32 = 1 << 6;
    const ENGINES: u32 = 1 << 7;
    const OWNS: u32 = 1 << 8;
    const BY_REPORTS: u32 = 1 << 9;
    const KEY_PLACE: u32 = 1 << 10;
    const OTHER_PLACE: u32 = 1 << 11;
    const TURNS: u32 = 1 << 12;
    const WEIGHS: u32 = 1 << 13;
    const RING_FILTER: u32 = 1 << 14;
    const EVERY_HOLDER: u32 = 1 << 15;
    const SESSION_AFFINITY: u32 = 1 << 16;

    fn of(profile: &Profile, order: Order) -> Self {
        let scoped = if profile.scoped() { Self::SCOPED } else { 0 };
        let by_assignment = if profile.picker.by_assignment() {
            Self::BY_ASSIGNMENT
        } else {
            0
        };
        let drawing = draws_first(profile);
        let every_holder = if drawing && profile.weighs_every_holder() {
            Self::EVERY_HOLDER
        } else {
            0
        };
        let draws_first = if drawing && every_holder == 0 {
            Self::DRAWS_FIRST
        } else {
            0
        };
        let joined = if draws_first != 0
            && profile.picker.joined_by_named()
            && (profile.needs().affinity || !profile.picker.draws_without_named())
        {
            Self::JOINED
        } else {
            0
        };
        let draws_always = draws_first != 0 && joined == 0;
        // A profile that draws for every request holds no rank mark: decisions find its draw by
        // `ahead() == DRAWS_FIRST`.
        let front = profile.picker.front_wise() && !draws_always;
        let ranked = if (scoped | by_assignment) == 0 && order.gains() && front {
            Self::RANKED
        } else {
            0
        };
        let engines = if draws_first != 0 && profile.picker.unit() == DrawUnit::Engine {
            Self::ENGINES
        } else {
            0
        };
        let alone = match &profile.scorers[..] {
            [stage] => stage.weight > 0.0 && stage.sole_share().is_finite() && stage.scorer.owns(),
            _ => false,
        };
        let row_wise = profile.filters.iter().all(|f| f.row_wise());
        let takes_best = profile.picker.takes_best();
        let owns = if (scoped | by_assignment) == 0 && alone && row_wise && takes_best {
            Self::OWNS
        } else {
            0
        };
        let by_reports = if profile.refuses_by_reports() {
            Self::BY_REPORTS
        } else {
            0
        };
        let key_place = if profile.places_by_key_text() {
            Self::KEY_PLACE
        } else {
            0
        };
        let by_other_text = |stage: &WeightedScorer| {
            stage.scorer.needs().ring && !stage.scorer.places_by_key_text()
        };
        let other_place = if profile.scorers.iter().any(by_other_text) {
            Self::OTHER_PLACE
        } else {
            0
        };
        let turns = if draws_always && profile.picker.takes_turns() {
            Self::TURNS
        } else {
            0
        };
        let weighing = |stage: &WeightedScorer| stage.scorer.balances_load_against_affinity();
        let own = profile.filters.iter().any(|f| vetoed::is_limits(&**f));
        let weighs = if !own && profile.scorers.iter().any(weighing) {
            Self::WEIGHS
        } else {
            0
        };
        let ring_filter = if profile.filters.iter().any(|filter| filter.needs().ring) {
            Self::RING_FILTER
        } else {
            0
        };
        let session_affinity = if by_assignment == 0
            && profile
                .scorers
                .iter()
                .any(|stage| stage.scorer.reads_session_pins())
        {
            Self::SESSION_AFFINITY
        } else {
            0
        };
        let for_hosts = by_reports | key_place | other_place;
        let draws = draws_first | joined | every_holder | turns;
        let for_pairs = weighs | ring_filter;
        Self(
            scoped
                | by_assignment
                | draws
                | ranked
                | engines
                | owns
                | for_hosts
                | for_pairs
                | session_affinity,
        )
    }

    const fn turns(self) -> bool {
        self.0 & Self::TURNS != 0
    }

    const fn draws_plainly(self) -> bool {
        let asked = Self::DRAWS_FIRST | Self::JOINED | Self::SCOPED | Self::BY_ASSIGNMENT;
        self.0 & asked == Self::DRAWS_FIRST
    }

    const fn weighs(self) -> bool {
        self.0 & Self::WEIGHS != 0
    }

    const fn ring_filter(self) -> bool {
        self.0 & Self::RING_FILTER != 0
    }

    const fn session_affinity(self) -> bool {
        self.0 & Self::SESSION_AFFINITY != 0
    }

    const fn asks_nothing_first(self) -> bool {
        self.0 & (Self::SCOPED | Self::BY_ASSIGNMENT | Self::KEYED | Self::SESSION_AFFINITY) == 0
    }

    const fn scoped(self) -> bool {
        self.0 & (Self::SCOPED | Self::KEYED_SCOPE) != 0
    }

    const fn with_scope_of(self, other: Self) -> Self {
        if other.scoped() {
            Self(self.0 | Self::SCOPED)
        } else {
            self
        }
    }

    const fn opens_or_assigns(self) -> bool {
        self.0 & (Self::SCOPED | Self::KEYED_SCOPE | Self::BY_ASSIGNMENT) != 0
    }

    const fn by_reports(self) -> bool {
        self.0 & Self::BY_REPORTS != 0
    }

    const fn with_reports_of(self, second: Self) -> Self {
        Self(self.0 | (second.0 & Self::BY_REPORTS))
    }

    const fn key_place(self) -> bool {
        self.0 & Self::KEY_PLACE != 0
    }

    const fn other_place(self) -> bool {
        self.0 & Self::OTHER_PLACE != 0
    }

    const fn ring_apart(self, live: Self) -> bool {
        let form = Self::KEY_PLACE | Self::OTHER_PLACE;
        let (own, live) = (self.0 & form, live.0 & form);
        own != 0 && live != 0 && own != live
    }

    const fn opens_first(self) -> bool {
        self.0 & (Self::SCOPED | Self::SESSION_AFFINITY) == Self::SCOPED
    }

    const fn ahead(self) -> u32 {
        self.0 & (Self::DRAWS_FIRST | Self::JOINED | Self::EVERY_HOLDER | Self::RANKED)
    }

    const fn ranked(self) -> bool {
        self.0 & Self::RANKED != 0
    }

    const fn engines(self) -> bool {
        self.0 & Self::ENGINES != 0
    }

    const fn owns(self) -> bool {
        self.0 & Self::OWNS != 0
    }

    const fn first(self) -> u32 {
        let draws = Self::DRAWS_FIRST | Self::JOINED | Self::EVERY_HOLDER;
        self.0 & (draws | Self::RANKED | Self::ENGINES | Self::OWNS)
    }

    const fn by_assignment(self) -> bool {
        self.0 & Self::BY_ASSIGNMENT != 0
    }

    const fn keyed_scope(self) -> bool {
        self.0 & Self::KEYED_SCOPE != 0
    }

    const fn keyed(self) -> bool {
        self.0 & Self::KEYED != 0
    }

    const fn with_key(self) -> Self {
        if self.by_assignment() || self.session_affinity() {
            return self;
        }
        let scope = if self.0 & Self::SCOPED != 0 {
            Self::KEYED_SCOPE
        } else {
            0
        };
        Self((self.0 & !Self::SCOPED) | Self::KEYED | scope)
    }
}

#[cfg(feature = "in-process")]
const PLACES_BY_ITS_RULE: &str = "manual";

const fn placed_by(assignment: Assignment, by_assignment: bool) -> Assignment {
    match assignment {
        Assignment::Delegate if by_assignment => Assignment::MinLoad,
        other => other,
    }
}

const WALKED_ID_BINDINGS: usize = 3;

/// The table's keys are the document's alone: a request's id is looked up and never put in, so the
/// unkeyed hash is not chosen by any request.
#[derive(Debug)]
struct ByModel {
    ids: FxHashMap<Box<str>, Range<usize>>,
    places: Box<[usize]>,
    patterns: Box<[usize]>,
    asked: Box<[RequestMatch]>,
    walk: fn(&Self, &[Entry], &RequestFacts<'_>, Phase) -> Option<usize>,
    decode_rings: Box<[Option<u16>]>,
    #[cfg(feature = "in-process")]
    decode_by_first: bool,
    #[cfg(feature = "in-process")]
    canary_decode_by_request: bool,
    #[cfg(feature = "in-process")]
    bands: Option<Arc<TenantBands>>,
}

impl ByModel {
    fn of(bindings: &[Entry]) -> Option<Box<Self>> {
        let names_an_id = |entry: &&Entry| matches!(entry.glob, Glob::Exact);
        let past = bindings.iter().filter(names_an_id).nth(WALKED_ID_BINDINGS);
        past.map(|_| Box::new(Self::over(bindings)))
    }

    fn over(bindings: &[Entry]) -> Self {
        let places = bindings.iter().enumerate();
        let (ids, patterns): (Vec<_>, Vec<_>) =
            places.partition(|(_, entry)| matches!(entry.glob, Glob::Exact));
        // The sort keeps the document's order of the bindings of one id.
        let ids = ids.into_iter();
        let ids = ids.map(|(at, entry)| (entry.binding.model.as_str(), at));
        let mut ids: Vec<(&str, usize)> = ids.collect();
        ids.sort_by_key(|&(id, _)| id);
        let mut by_id = FxHashMap::default();
        let mut from = 0;
        for of_one in ids.chunk_by(|(a, _), (b, _)| a == b) {
            by_id.insert(of_one[0].0.into(), from..from + of_one.len());
            from += of_one.len();
        }
        Self {
            ids: by_id,
            places: ids.iter().map(|&(_, at)| at).collect(),
            patterns: patterns.into_iter().map(|(at, _)| at).collect(),
            asked: Box::default(),
            walk: Self::walked::<false>,
            decode_rings: Box::default(),
            #[cfg(feature = "in-process")]
            decode_by_first: false,
            #[cfg(feature = "in-process")]
            canary_decode_by_request: false,
            #[cfg(feature = "in-process")]
            bands: None,
        }
    }

    fn find(&self, bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
        self.find_or(bindings, model, phase, || {
            self.unasked(bindings, model, phase)
        })
    }

    #[inline(always)]
    fn find_or(
        &self,
        bindings: &[Entry],
        model: &str,
        phase: Phase,
        miss: impl FnOnce() -> Option<usize>,
    ) -> Option<usize> {
        let own = self.ids.get(model);
        let mut own = own.map_or(&[][..], |of_id| &self.places[of_id.clone()]);
        let mut patterns = &self.patterns[..];
        loop {
            let (at, named) = match (own.split_first(), patterns.split_first()) {
                (Some((&id, rest)), pattern) if pattern.is_none_or(|(&next, _)| id < next) => {
                    own = rest;
                    (id, true)
                }
                (_, Some((&pattern, rest))) => {
                    patterns = rest;
                    (pattern, false)
                }
                (_, None) => return miss(),
            };
            let entry = &bindings[at];
            let matches = if named {
                entry.covers(phase)
            } else {
                entry.takes(model, phase)
            };
            if matches {
                return Some(at);
            }
        }
    }

    #[inline(never)]
    fn entry<'a>(&self, bindings: &'a [Entry], model: &str, phase: Phase) -> Option<&'a Entry> {
        let at = self.find(bindings, model, phase)?;
        bindings.get(at)
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ByBinding {
    None,
    Pairs,
    Asked,
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldAhead {
    No,
    Yes(bool),
    ByRequest,
}

#[cfg(feature = "in-process")]
fn rest_under(
    reads_no_count: &[bool],
    profiles: impl IntoIterator<Item = usize>,
    placings: impl IntoIterator<Item = Assignment>,
) -> bool {
    let reads_none = |at: usize| reads_no_count.get(at).is_some_and(|&word| word);
    let by_no_count = |placing| matches!(placing, Assignment::Delegate | Assignment::Random);
    profiles.into_iter().all(reads_none) && placings.into_iter().all(by_no_count)
}

/// A binding as the engine holds it: the binding as the spec declared it,
/// which is what [`Engine::binding`] answers, and beside it what the build
/// derived from it for the engine's own decisions.
#[derive(Debug)]
struct Entry {
    binding: Binding,
    holders_by: u16,
    sides: Option<u32>,
    glob: Glob,
    covered: u8,
    placing: Assignment,
    vetoed: AllVetoed,
    sides_placed: bool,
    #[cfg(feature = "in-process")]
    pair_drawn: DrawnPair,
    override_allowed: bool,
    labels: u64,
    #[cfg(feature = "in-process")]
    stands: [bool; 2],
    canary: Option<Canary>,
}

const PAIR_SIDES: [Phase; 2] = [Phase::Decode, Phase::Encode];

const PHASES: [Phase; 4] = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];

pub(crate) const fn slot(phase: Phase) -> usize {
    match phase {
        Phase::Single => 0,
        Phase::Prefill => 1,
        Phase::Decode => 2,
        Phase::Encode => 3,
    }
}

// `PHASES` and `slot` agree on every phase's slot, or the crate does not build.
const _: () = {
    let mut i = 0;
    while i < PHASES.len() {
        assert!(
            slot(PHASES[i]) == i,
            "PHASES and slot disagree on a phase's slot"
        );
        i += 1;
    }
};

impl Entry {
    #[inline(always)]
    fn takes(&self, model: &str, phase: Phase) -> bool {
        let named = if matches!(self.glob, Glob::Exact) {
            self.binding.model == model
        } else {
            self.glob.covers(&self.binding.model, model)
        };
        named && self.covers(phase)
    }

    #[inline(always)]
    fn covers(&self, phase: Phase) -> bool {
        self.covered & (1 << slot(phase)) != 0
    }
}

fn session_needs(binding: &Binding, phase: Phase) -> Needs {
    let item = phase == Phase::Encode && matches!(binding.plan, Plan::Epd { .. });
    binding
        .sessions
        .as_ref()
        .filter(|_| !item)
        .map_or_else(Needs::default, |rule| Needs {
            headers: true,
            active_sessions: rule.assignment == Assignment::MinGroup,
            session_in_flight: rule.inflight_cap > 0,
            ..Needs::default()
        })
}

fn shortest_sweep(bindings: &[Binding]) -> u64 {
    bindings
        .iter()
        .filter_map(|b| b.sessions.as_ref())
        .map(|rule| rule.sweep_micros)
        .filter(|sweep| *sweep > 0)
        .min()
        .unwrap_or(0)
}

/// Four shards a core where a binding has a sessions rule, since every keyed decision takes its
/// key's shard's mutex.
fn session_shards(bindings: &[Binding]) -> usize {
    if bindings.iter().any(|binding| binding.sessions.is_some()) {
        sticky_sessions::shards_for_this_host()
    } else {
        1
    }
}

fn absence(bindings: &[Binding]) -> u64 {
    let stated = sticky_sessions::ABSENT_WORKER_PIN_TTL_MICROS;
    let rules = bindings.iter().filter_map(|b| b.sessions.as_ref());
    let longest = rules.map(|rule| rule.ttl_micros.unwrap_or(stated));
    longest.max().unwrap_or(stated)
}

#[derive(Debug, Default)]
struct AssignmentStages {
    random: Random,
    least_requests: LeastRequests,
    fewest_sessions: FewestSessions,
    best: Best,
}

fn carries_a_column(facts: &RequestFacts<'_>) -> bool {
    !facts.affinity.is_empty() || facts.named.is_some()
}

type Counted<'a> = (&'a [Candidate], &'a [u32]);

#[cold]
#[inline(never)]
fn named_row(
    kept: &mut Vec<u32>,
    places: &[u32],
    number: u32,
    counted: Option<Counted<'_>>,
) -> bool {
    let named = match counted {
        None => kept.get(number as usize).copied(),
        Some((candidates, classes)) => {
            debug_assert!(
                kept.iter().all(|at| places.binary_search(at).is_ok()),
                "a side's place is not among the places its number counts"
            );
            let of_class = |at: &u32| {
                let row = candidates.get(*at as usize);
                row.is_some_and(|row| classed(classes, row.pair_class))
            };
            let reached = places.iter().copied().filter(of_class).nth(number as usize);
            reached.filter(|at| kept.binary_search(at).is_ok())
        }
    };
    kept.clear();
    kept.extend(named);
    named.is_some()
}

const fn counts_no_place(decode_cx: &Constraints<'_>) -> bool {
    decode_cx.target_worker.is_some() && decode_cx.places.is_none()
}

#[cold]
#[inline(never)]
fn number_not_counted(bare: Trace, profile: u16) -> Decision {
    let trace = Trace { profile, ..bare };
    shed(ShedReason::PolicyDeclined, TARGET_WORKER, trace)
}

#[cold]
#[inline(never)]
fn target_missed(decision: Decision) -> Decision {
    match decision {
        Decision::Shed(Shed {
            reason: ShedReason::NoEndpoints | ShedReason::Saturated,
            trace,
            ..
        }) => shed(ShedReason::NoEndpoints, TARGET_WORKER, trace),
        other => other,
    }
}

#[cold]
#[inline(never)]
fn rows_not_written(bare: Trace, profile: u16) -> Decision {
    let trace = Trace { profile, ..bare };
    shed(ShedReason::PolicyDeclined, WRITTEN_ROWS, trace)
}

/// An empty column is taken as nothing held; one of any other length than the pool was filled for
/// another pool and must be refused.
fn column_fits<T>(column: &[T], pool: &[Candidate]) -> bool {
    column.is_empty() || column.len() == pool.len()
}

fn debug_assert_named(facts: &RequestFacts<'_>, pool: &[Candidate]) {
    let under = |row: u32| (row as usize) < pool.len();
    debug_assert!(
        facts.named.is_none_or(|named| {
            facts.affinity.is_empty()
                && named.mean_in_flight.is_none()
                && named.holders.is_sorted_by(|a, b| a.row < b.row)
                && named.holders.last().is_none_or(|holder| under(holder.row))
                && named.warming.is_sorted_by(|a, b| a < b)
                && named.warming.last().is_none_or(|&row| under(row))
        }),
        "rows named in the column's place stand ascending and under the pool's size, beside an empty column and no mean in flight"
    );
}

fn debug_assert_indexed(pool: &[Candidate]) {
    debug_assert!(
        pool.iter()
            .zip(0u32..)
            .all(|(row, index)| row.position == index),
        "a row's position is its index in the pool the decision was given"
    );
}

fn debug_assert_cells(cells: Option<&SignalCells>, pool: &[Candidate]) {
    debug_assert!(
        cells.is_none_or(|cells| cells.fits(pool.len())),
        "the signal cells are those of the rows the decision was given"
    );
}

pub(crate) struct RowTest<'a> {
    tests: Option<RowTests>,
    masked: bool,
    planned: Planned<'a>,
    facts: &'a RequestFacts<'a>,
    cx: &'a Constraints<'a>,
}

impl RowTest<'_> {
    #[inline(always)]
    pub(crate) fn keeps(&self, row: &Candidate) -> bool {
        match self.tests {
            Some(tests) => {
                tests.keeps(self.facts, row, self.cx)
                    && !(self.masked && self.cx.masks(row.position))
            }
            None => self.each(row),
        }
    }

    #[inline(always)]
    pub(crate) fn keeps_pin(&self, row: &Candidate) -> bool {
        match self.tests {
            Some(tests) => {
                tests.with_healthy().keeps(self.facts, row, self.cx) && !self.cx.masks(row.position)
            }
            None => Healthy.keep(self.facts, row, self.cx) && self.each(row),
        }
    }

    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(
            dead_code,
            reason = "The engine in process alone asks a holder's test before it names the holder."
        )
    )]
    pub(crate) fn keeps_hard(&self, row: &Candidate) -> bool {
        match self.tests {
            Some(tests) => {
                tests.hard().keeps(self.facts, row, self.cx)
                    && !(self.masked && self.cx.masks(row.position))
            }
            None => {
                let mut hard = self.planned.hard_filters();
                hard.all(|filter| filter.keep(self.facts, row, self.cx))
            }
        }
    }

    #[inline(never)]
    fn each(&self, row: &Candidate) -> bool {
        let mut filters = self.planned.filters.iter();
        filters.all(|filter| filter.keep(self.facts, row, self.cx))
    }
}

impl Engine {
    /// An engine holds at most 65,535 profiles: the position past them marks no profile; stage
    /// names are not checked here. `needs` carries what no stage declares (a sessions rule's key
    /// counts, the view's headers); a stage built in code keeps off the stock stages' names, which
    /// the engine reads as its own.
    pub fn new(
        profiles: Vec<Profile>,
        bindings: Vec<Binding>,
        generation: u64,
        needs: Needs,
    ) -> Self {
        debug_assert!(
            profiles.len() <= usize::from(Trace::NO_PROFILE),
            "the position past 65,535 profiles is the mark of no profile"
        );
        let profile_needs: Vec<Needs> = profiles.iter().map(Profile::needs).collect();
        let needs = profile_needs.iter().fold(needs, |all, &own| all.or(own));
        let orders: Vec<Order> = profiles.iter().map(Order::of).collect();
        let marks: Vec<Marks> = profiles
            .iter()
            .zip(&orders)
            .map(|(profile, &order)| Marks::of(profile, order))
            .collect();
        let fed = Needs {
            loads: true,
            ..Needs::default()
        };
        let unread = |((profile, marks), needs): ((&Profile, &Marks), &Needs)| {
            let reads = |stage: &WeightedScorer| stage.scorer.reads_request();
            let read = profile.picker.reads_request() || profile.scorers.iter().any(reads);
            marks.draws_plainly() && !read && needs.within(fed)
        };
        let reads_no_request: Box<[bool]> = profiles
            .iter()
            .zip(&marks)
            .zip(&profile_needs)
            .map(unread)
            .collect();
        let mut phase_needs = [Needs::default(); PHASES.len()];
        let mut keyed = [false; PHASES.len()];
        #[cfg(feature = "in-process")]
        let (mut a_prefill, mut every_prefill, mut prefills_read) = (false, false, true);
        for phase in PHASES {
            for binding in bindings.iter().filter(|b| b.covers(phase)) {
                let index = profile_index(binding, phase).map(usize::from);
                #[cfg(feature = "in-process")]
                if phase == Phase::Prefill {
                    let own = index.and_then(|i| profile_needs.get(i));
                    a_prefill = true;
                    every_prefill = binding.model == "*";
                    prefills_read &= own.is_some_and(|needs| needs.affinity);
                }
                if let Some(&own) = index.and_then(|i| profile_needs.get(i)) {
                    let shadow = shadow_index(binding, phase)
                        .and_then(|i| profile_needs.get(usize::from(i)))
                        .copied()
                        .unwrap_or_default();
                    let walks = own.ring
                        && index
                            .and_then(|i| marks.get(i))
                            .is_some_and(|marks| marks.owns());
                    keyed[slot(phase)] |=
                        binding.plan == Plan::Single && (binding.sessions.is_some() || walks);
                    phase_needs[slot(phase)] = phase_needs[slot(phase)]
                        .or(own)
                        .or(shadow)
                        .or(session_needs(binding, phase));
                }
                if binding.model == "*" {
                    break;
                }
            }
        }
        #[cfg(feature = "in-process")]
        let prefills_read_holders = a_prefill && prefills_read;
        #[cfg(feature = "in-process")]
        let every_prefill_reads_holders = prefills_read_holders && every_prefill;
        for binding in bindings.iter().filter(|b| b.covers(Phase::Prefill)) {
            if matches!(binding.plan, Plan::PdPair | Plan::Epd { .. }) {
                for side in PAIR_SIDES {
                    if let Some(&own) =
                        profile_index(binding, side).and_then(|i| profile_needs.get(usize::from(i)))
                    {
                        let shadow = shadow_index(binding, side)
                            .and_then(|i| profile_needs.get(usize::from(i)))
                            .copied()
                            .unwrap_or_default();
                        let needs = &mut phase_needs[slot(side)];
                        *needs = needs.or(own).or(shadow);
                    }
                }
            }
            if binding.model == "*" {
                break;
            }
        }
        let sessions = SessionTable::new(shortest_sweep(&bindings))
            .with_absence(absence(&bindings))
            .with_shards(session_shards(&bindings));
        let sessions = Arc::new(sessions);
        let head_places: Vec<HeadPlaces> = profiles.iter().map(HeadPlaces::of).collect();
        #[cfg(feature = "in-process")]
        let pairs_alone = profiles.iter().all(|profile| {
            draws_first(profile)
                && DRAWS_TWO.contains(&profile.picker.name())
                && RowTests::of(&profile.filters).is_some()
        });
        #[cfg(feature = "in-process")]
        let written_from: Box<[usize]> = profiles
            .iter()
            .enumerate()
            .map(|(at, profile)| {
                let name = profile.picker.name();
                if !draws_first(profile) || !DRAWS_BY_ITS_TEST.contains(&name) {
                    usize::MAX
                } else if pairs_alone && DRAWS_TWO.contains(&name) {
                    WRITTEN_PAIR_FROM
                } else if marks[at].ahead() == Marks::DRAWS_FIRST
                    && profile.picker.draws_without_named()
                    && profile_needs[at].sample > 0
                {
                    let above = (profile_needs[at].sample as usize)
                        .saturating_mul(2)
                        .saturating_add(1);
                    DRAW_FROM.max(above)
                } else {
                    DRAW_FROM
                }
            })
            .collect();
        #[cfg(feature = "in-process")]
        let written_least = written_from.iter().copied().min().unwrap_or(usize::MAX);
        let row_tests: Vec<Option<RowTests>> = profiles
            .iter()
            .map(|profile| RowTests::of(&profile.filters))
            .collect();
        let own_pickers: Box<[Option<OwnPicker>]> = profiles.iter().map(|_| None).collect();
        let set_turns: Box<[bool]> = profiles.iter().map(|_| false).collect();
        let unasked = set_turns.clone();
        #[cfg(feature = "in-process")]
        let picks_in_order = set_turns.clone();
        #[cfg(feature = "in-process")]
        let takes_turns: Box<[bool]> = profiles
            .iter()
            .map(|profile| profile.picker.takes_turns())
            .collect();
        #[cfg(feature = "in-process")]
        let some_take_turns = takes_turns.contains(&true);
        #[cfg(feature = "in-process")]
        let orders_by_rows: Box<[bool]> = profiles
            .iter()
            .map(|profile| {
                let by_rows =
                    |stage: &WeightedScorer| stage.scorer.orders_by_its_rows_at(Phase::Single);
                profile.scorers.iter().any(by_rows)
            })
            .collect();
        #[cfg(feature = "in-process")]
        let some_hold_ahead = some_take_turns || orders_by_rows.contains(&true);
        #[cfg(feature = "in-process")]
        let sides_by_rows: Box<[[bool; 2]]> = profiles
            .iter()
            .map(|profile| {
                let draws_two = DRAWS_TWO.contains(&profile.picker.name());
                [Phase::Prefill, Phase::Decode].map(|side| {
                    let by_rows = |stage: &WeightedScorer| stage.scorer.orders_by_its_rows_at(side);
                    !draws_two && profile.scorers.iter().any(by_rows)
                })
            })
            .collect();
        #[cfg(feature = "in-process")]
        let some_hold_a_pair =
            some_take_turns || sides_by_rows.iter().any(|sides| sides.contains(&true));
        #[cfg(feature = "in-process")]
        let by_rule = |profile: &Profile| {
            profile.picker.by_assignment() && profile.picker.name() == PLACES_BY_ITS_RULE
        };
        #[cfg(feature = "in-process")]
        let ruled = profiles
            .iter()
            .any(|profile| profile.picker.by_assignment());
        #[cfg(feature = "in-process")]
        let encodes = |at: usize| {
            bindings.iter().any(|binding| match binding.plan {
                Plan::Epd { encode } => usize::from(encode) == at,
                Plan::Single | Plan::PdPair => false,
            })
        };
        #[cfg(feature = "in-process")]
        let reads_no_count: Box<[bool]> = profiles
            .iter()
            .zip(&row_tests)
            .enumerate()
            .map(|(at, (profile, tests))| {
                let picker = profile.picker.name();
                let by_no_count = match &*profile.scorers {
                    [] => by_rule(profile) || PICKS_BY_NO_COUNT.contains(&picker),
                    [one] => {
                        let reads_none = match one.scorer.name() {
                            SCORES_BY_NO_COUNT => one.scorer.owns(),
                            SCORES_BY_ITS_BOOK => true,
                            _ => false,
                        };
                        reads_none && picker == PICKS_THE_BEST_SCORE && !encodes(at)
                    }
                    _ => false,
                };
                tests.is_some() && by_no_count
            })
            .collect();
        #[cfg(feature = "in-process")]
        let rows_stand = {
            let placings = bindings.iter().map(|binding| {
                let declared = binding
                    .sessions
                    .as_ref()
                    .map_or(Assignment::Delegate, |rule| rule.assignment);
                placed_by(declared, ruled)
            });
            rest_under(&reads_no_count, 0..profiles.len(), placings)
        };
        #[cfg(feature = "in-process")]
        let its_pass_under: Vec<bool> = profiles
            .iter()
            .zip(&written_from[..])
            .map(|(profile, &from)| draws_its_pass(profile, from))
            .collect();
        let named_by: Vec<NamedBy> = profiles
            .iter()
            .zip(&row_tests)
            .map(|(profile, &folded)| profile.named_by(folded))
            .collect();
        #[cfg(feature = "in-process")]
        let selection_thresholds: Arc<[f32]> = if profile_needs.iter().any(|own| own.affinity) {
            profiles
                .iter()
                .zip(&profile_needs)
                .map(|(profile, needs)| {
                    if needs.affinity {
                        profile
                            .scorers
                            .iter()
                            .find_map(|stage| stage.scorer.match_threshold())
                            .unwrap_or(DEFAULT_THRESHOLD)
                    } else {
                        -1.0
                    }
                })
                .collect()
        } else {
            Arc::default()
        };
        let keepers = StagePlace::keepers(&profiles);
        let own = if bindings.iter().any(|binding| binding.sessions.is_some()) {
            EventSet::NONE
                .with(EventKind::Dispatched)
                .with(EventKind::Released)
        } else {
            EventSet::NONE
        };
        let mut takers = Takers::default();
        let mut stages_hear = EventSet::NONE;
        for (at, profile) in profiles.iter().enumerate() {
            let picker = profile.picker.hears();
            for (stage, weighted) in profile.scorers.iter().enumerate() {
                let hears = weighted.scorer.hears();
                stages_hear = stages_hear.union(hears);
                takers.list(StagePlace::Scorer { profile: at, stage }, hears);
            }
            stages_hear = stages_hear.union(picker);
            takers.list(StagePlace::Picker { profile: at }, picker);
        }
        let hears = stages_hear.union(own);
        let shadows = bindings
            .iter()
            .any(|binding| binding.shadow.is_some() || binding.decode_shadow.is_some());
        let mut shadow_rules = Vec::new();
        let mut shadow_rows = Vec::new();
        let mut shadow_sides = Vec::new();
        let mut side_apart = Vec::new();
        let mut live = Vec::new();
        if shadows {
            shadow_rules.reserve_exact(bindings.len());
            live.resize(profiles.len(), false);
            for binding in &bindings {
                for phase in PHASES {
                    if let Some(used) =
                        profile_index(binding, phase).and_then(|i| live.get_mut(usize::from(i)))
                    {
                        *used = true;
                    }
                }
            }
            let sides = bindings.iter();
            shadow_sides = sides
                .map(|binding| side_shadows(binding, &live, &marks))
                .collect();
            let apart = |(binding, sides): (&Binding, &[SideShadow; 2])| {
                let lives = live_sides(binding);
                PairSide::BOTH.map(|side| {
                    sides[side.index()].index().is_some_and(|shadow| {
                        let own = lives[side.index()];
                        side_reads_another_column(own, shadow, &named_by, &profile_needs)
                    })
                })
            };
            side_apart = bindings.iter().zip(&shadow_sides).map(apart).collect();
            let rows = bindings.iter().enumerate().map(|(at, binding)| {
                if shadow_sides[at] != [SideShadow::None; 2] {
                    return ShadowRows::Sides;
                }
                let beside = || live_reader_beside(&bindings, at, &named_by);
                let word = ShadowRows::of(binding, &named_by, &profile_needs, beside);
                let shadow = binding.single_shadow().map(usize::from);
                let shown = shadow.and_then(|shadow| marks.get(shadow));
                word.shown_where(shown.is_some_and(|marks| marks.scoped()))
            });
            shadow_rows = rows.collect();
        }
        #[cfg(feature = "in-process")]
        let mut pairs_drawn_in = [false; 2];
        #[cfg(feature = "in-process")]
        let mut some_stand = [false; 2];
        #[cfg(feature = "in-process")]
        let mut every_pair = true;
        #[cfg(feature = "in-process")]
        let rule_overrides = bindings.iter().any(|binding| binding.sessions.is_some())
            && marks.iter().any(|marks| !marks.by_assignment());
        let bindings = bindings
            .into_iter()
            .enumerate()
            .map(|(place, binding)| {
                let by_assignment = binding.plan == Plan::Single
                    && marks
                        .get(usize::from(binding.profile))
                        .is_some_and(|marks| marks.by_assignment());
                let declared = binding
                    .sessions
                    .map_or(Assignment::Delegate, |rule| rule.assignment);
                if shadows {
                    let placing = binding.single_shadow().and_then(|i| {
                        let i = usize::from(i);
                        let marks = marks.get(i)?;
                        (!live[i]).then(|| placed_by(declared, marks.by_assignment()))
                    });
                    shadow_rules.push((placing, AllVetoed::default()));
                }
                let assigned = |profile: u16| {
                    marks
                        .get(usize::from(profile))
                        .is_some_and(|marks| marks.by_assignment())
                };
                let sides_placed = binding.sessions.is_some()
                    || assigned(binding.profile)
                    || binding.decode_profile.is_some_and(assigned);
                debug_assert!(
                    binding.sessions.is_none_or(|rule| {
                        let decode = binding.decode_profile.unwrap_or(binding.profile);
                        (rule.sides.covers(false) || !assigned(binding.profile))
                            && (rule.sides.covers(true) || !assigned(decode))
                    }),
                    "a picker that places by the sessions rule on a side the rule's sides leave out"
                );
                #[cfg(feature = "in-process")]
                let stands = {
                    let sides = [Some(binding.profile), binding.decode_profile];
                    let shadows = [binding.shadow, binding.decode_shadow];
                    let pair = sides.into_iter().chain(shadows).flatten();
                    let encode = match binding.plan {
                        Plan::Epd { encode } => Some(encode),
                        Plan::Single | Plan::PdPair => None,
                    };
                    [None, encode].map(|encode| {
                        let run = pair.clone().chain(encode);
                        let placing = placed_by(declared, run.clone().any(assigned));
                        rest_under(&reads_no_count, run.map(usize::from), [placing])
                    })
                };
                #[cfg(feature = "in-process")]
                let pair_drawn = {
                    let sides = [
                        binding.profile,
                        binding.decode_profile.unwrap_or(binding.profile),
                    ];
                    let by_its_draw = |index: u16| {
                        let at = usize::from(index);
                        row_tests.get(at).is_some_and(Option::is_some)
                            && marks.get(at).is_some_and(|marks| {
                                marks.asks_nothing_first()
                                    && marks.ahead() == Marks::DRAWS_FIRST
                                    && !marks.by_assignment()
                            })
                    };
                    let two = |index: u16| {
                        let profile = profiles.get(usize::from(index));
                        profile.is_some_and(|profile| DRAWS_TWO.contains(&profile.picker.name()))
                    };
                    let its_pass =
                        |index: u16| its_pass_under.get(usize::from(index)) == Some(&true);
                    let pairs = matches!(binding.plan, Plan::PdPair | Plan::Epd { .. });
                    if !pairs || !sides.into_iter().all(by_its_draw) {
                        DrawnPair::No
                    } else if sides.into_iter().all(two) {
                        DrawnPair::Two
                    } else if stands[0] && sides.into_iter().all(its_pass) {
                        DrawnPair::ItsPass
                    } else {
                        DrawnPair::No
                    }
                };
                #[cfg(feature = "in-process")]
                {
                    match pair_drawn {
                        DrawnPair::No => {}
                        DrawnPair::Two => pairs_drawn_in[0] = true,
                        DrawnPair::ItsPass => pairs_drawn_in[1] = true,
                    }
                    if matches!(binding.plan, Plan::PdPair | Plan::Epd { .. }) {
                        some_stand = [some_stand[0] | stands[0], some_stand[1] | stands[1]];
                        every_pair &= stands[0];
                    }
                }
                let shadowed = shadow_rows.get(place) == Some(&ShadowRows::Sides);
                Entry {
                    holders_by: binding.profile,
                    sides: u32::try_from(place).ok().filter(|_| shadowed),
                    glob: binding.pattern().glob(),
                    covered: PHASES.iter().fold(0, |bits, &phase| {
                        bits | (u8::from(binding.covers(phase)) << slot(phase))
                    }),
                    placing: placed_by(declared, by_assignment),
                    vetoed: AllVetoed::default(),
                    sides_placed,
                    #[cfg(feature = "in-process")]
                    pair_drawn,
                    override_allowed: false,
                    labels: 0,
                    #[cfg(feature = "in-process")]
                    stands,
                    canary: None,
                    binding,
                }
            })
            .collect::<Vec<Entry>>();
        let by_model = ByModel::of(&bindings);
        let of_every_model = |first: &&Entry| matches!(first.glob, Glob::Any);
        let first = bindings.first().filter(of_every_model);
        let every_model = first.map_or(0, |first| first.covered);
        #[cfg(feature = "in-process")]
        let shadow_rings = bindings.iter().any(|entry| {
            let shadow = entry.binding.single_shadow().map(usize::from);
            let needs = shadow.and_then(|shadow| profile_needs.get(shadow));
            needs.is_some_and(|needs| needs.ring)
        });
        let plans = profiles.iter().map(StagePlan::of).collect();
        #[cfg(feature = "in-process")]
        let window = (profiles.iter().flat_map(|p| &p.filters)).any(|f| reads_running_window(&**f));
        Self {
            #[cfg(feature = "in-process")]
            born: vec![generation; profiles.len()],
            profiles: profiles.into_iter().map(Arc::new).collect(),
            plans,
            bindings,
            by_model,
            every_model,
            shadow_rules: shadow_rules.into_boxed_slice(),
            shadow_rows: shadow_rows.into_boxed_slice(),
            shadow_sides: shadow_sides.into_boxed_slice(),
            side_apart: side_apart.into_boxed_slice(),
            generation,
            needs,
            phase_needs,
            keyed,
            sessions,
            assignment: AssignmentStages::default(),
            marks,
            #[cfg(feature = "in-process")]
            rule_overrides,
            #[cfg(feature = "in-process")]
            prefills_read_holders,
            #[cfg(feature = "in-process")]
            every_prefill_reads_holders,
            head_places,
            #[cfg(feature = "in-process")]
            shadow_rings,
            rows_word: profile_needs
                .iter()
                .map(|own| own.affinity.into())
                .collect(),
            most_rows: u16::from(profile_needs.iter().any(|own| own.affinity)),
            profile_needs,
            named_by,
            #[cfg(feature = "in-process")]
            selection_thresholds,
            row_tests,
            own_pickers,
            unasked,
            #[cfg(feature = "in-process")]
            held_masks: Vec::new(),
            hard_retry_turns: Box::default(),
            set_turns,
            #[cfg(feature = "in-process")]
            turns_a_set: false,
            #[cfg(feature = "in-process")]
            every_retry_turns: false,
            #[cfg(feature = "in-process")]
            picks_in_order,
            #[cfg(feature = "in-process")]
            takes_turns,
            #[cfg(feature = "in-process")]
            some_take_turns,
            #[cfg(feature = "in-process")]
            sides_by_rows,
            #[cfg(feature = "in-process")]
            some_hold_a_pair,
            #[cfg(feature = "in-process")]
            orders_by_rows,
            #[cfg(feature = "in-process")]
            some_hold_ahead,
            #[cfg(feature = "in-process")]
            names_any: false,
            reads_no_request,
            orders,
            #[cfg(feature = "in-process")]
            written_from,
            #[cfg(feature = "in-process")]
            written_least,
            #[cfg(feature = "in-process")]
            pairs_drawn: pairs_drawn_in[0] || pairs_drawn_in[1],
            #[cfg(feature = "in-process")]
            pairs_drawn_in,
            #[cfg(feature = "in-process")]
            rows_stand,
            #[cfg(feature = "in-process")]
            reads_no_count,
            #[cfg(feature = "in-process")]
            by_binding: match (rows_stand, some_stand) {
                (true, _) | (false, [false, false]) => ByBinding::None,
                (false, _) if every_pair => ByBinding::Pairs,
                (false, _) => ByBinding::Asked,
            },
            #[cfg(feature = "in-process")]
            some_stand: if rows_stand { [false; 2] } else { some_stand },
            seat_flags: u8::from(shadows) * SHADOWS,
            canary_places_apart: false,
            explain_sample: 0,
            #[cfg(feature = "follower")]
            host_holds: false,
            #[cfg(feature = "in-process")]
            asks_ring_by_request: false,
            keepers,
            takers,
            sent_credits: Vec::new(),
            one_whole_count: false,
            tells: Tells::Whole,
            #[cfg(feature = "in-process")]
            admitted: None,
            #[cfg(feature = "in-process")]
            tenant_bands: None,
            #[cfg(feature = "in-process")]
            sent_of: Vec::new(),
            #[cfg(feature = "in-process")]
            sent_born: Vec::new(),
            #[cfg(feature = "in-process")]
            sent_under: Vec::new(),
            #[cfg(feature = "in-process")]
            sent_counts_ended: Vec::new(),
            #[cfg(feature = "in-process")]
            heard_since: Vec::new(),
            #[cfg(feature = "in-process")]
            stage_table: None,
            #[cfg(feature = "in-process")]
            front_rows: RowWords::said(needs.active_sessions, true, window),
            hears,
            stages_hear,
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Called under the store's workers and load locks before this engine takes a decision or a
    /// dispatch: what this engine's counts held until then is let go.
    pub fn succeed(&self, standing: &Engine) {
        self.succeed_counts(standing);
        #[cfg(feature = "in-process")]
        if let (Some(own), Some(stood)) = (&self.admitted, &standing.admitted) {
            own.succeed(stood);
        }
        #[cfg(feature = "in-process")]
        self.succeed_untold(standing);
    }

    pub(crate) fn succeed_counts(&self, standing: &Engine) {
        let prior = &standing.sent_credits;
        #[cfg(feature = "in-process")]
        let mut told = vec![None; prior.len()];
        for credit in &self.sent_credits {
            let same = |count: &Arc<DispatchCredit>, at: &usize| Arc::ptr_eq(count, &prior[*at]);
            let kept = |at: &usize| same(credit, at);
            let held = |at: &usize| self.sent_credits.iter().any(|count| same(count, at));
            let under = |at: &usize| standing.sent_settings(*at) == credit.settings && !held(at);
            let stood = (0..prior.len()).find(kept);
            let stood = stood.or_else(|| (0..prior.len()).find(under));
            let stood = stood.map(|at| &prior[at]);
            #[cfg(feature = "in-process")]
            let mut since = stood.map(|stood| stood.ends_since());
            match stood {
                Some(stood) if Arc::ptr_eq(credit, stood) => {}
                Some(stood) => credit.succeed(stood),
                #[cfg(feature = "in-process")]
                None => since = self.copy_before(standing, credit, &mut told),
                #[cfg(not(feature = "in-process"))]
                None => credit.copy_fullest(prior),
            }
            #[cfg(feature = "in-process")]
            self.ends_behind(standing, credit, since);
        }
    }

    #[cfg(feature = "in-process")]
    fn copy_before<'a>(
        &'a self,
        standing: &'a Engine,
        credit: &'a Arc<DispatchCredit>,
        told: &mut [Option<&'a Arc<DispatchCredit>>],
    ) -> Option<u64> {
        let prior = &standing.sent_credits;
        let free = |count: &DispatchCredit| count.takes_ends() && !count.credits_remainder();
        let whole = |at: &usize| free(credit) && free(&prior[*at]) && standing.ends_sends();
        let Some(at) = self.read_before(standing, credit).filter(whole) else {
            credit.copy_fullest(prior);
            return None;
        };
        let whole = told[at].replace(credit).unwrap_or(&prior[at]);
        whole.copy_told(credit, self.generation);
        Some(whole.ends_since())
    }

    #[cfg(feature = "in-process")]
    fn read_before(&self, standing: &Engine, count: &Arc<DispatchCredit>) -> Option<usize> {
        let (own, before) = (self.admitted.as_ref()?, standing.admitted.as_ref()?);
        let read = own.read_before(before, count)?;
        let rows = |stood: &Arc<DispatchCredit>| std::ptr::eq(stood.credits(), read.credits());
        standing.sent_credits.iter().position(rows)
    }

    fn sent_settings(&self, at: usize) -> SentSettings {
        #[cfg(feature = "in-process")]
        if let Some(under) = self.sent_under.get(at) {
            return *under;
        }
        self.sent_credits[at].settings
    }

    #[cfg(feature = "in-process")]
    fn sent_counts_ended_at(&self, at: usize) -> bool {
        self.sent_counts_ended
            .get(at)
            .copied()
            .unwrap_or_else(|| self.sent_credits[at].counts_ended())
    }

    #[cfg(feature = "in-process")]
    fn ends_behind(&self, standing: &Engine, credit: &DispatchCredit, stood: Option<u64>) {
        if !self.ends_sends() {
            return;
        }
        credit.ends_behind(stood.filter(|_| standing.ends_sends()), self.generation);
    }

    /// Its caller calls it before this engine takes a decision or a word: what a replaced object
    /// held until then is let go.
    #[cfg(feature = "in-process")]
    pub(crate) fn keep_from(&mut self, standing: &Engine, same: impl Fn(&str) -> bool, ids: bool) {
        if self.stage_table.is_none() {
            return;
        }
        let tables = self.stage_table == standing.stage_table;
        let said = |of: &Profile| {
            let filters = of.filters.iter();
            let filters = filters.map(|f| (f.name(), f.needs(), EventSet::NONE, [false; 2]));
            let scorers = of.scorers.iter().map(|w| &w.scorer).map(|s| {
                let calls = [s.keeps_loads(), s.needs_lifecycle()];
                (s.name(), s.needs(), s.hears(), calls)
            });
            let picker = &of.picker;
            let calls = [picker.keeps_loads(), picker.needs_lifecycle()];
            let picker = (picker.name(), picker.needs(), picker.hears(), calls);
            filters.chain(scorers).chain([picker]).collect::<Vec<_>>()
        };
        let forwarded = |of: &Profile| {
            let mut filters = Vec::new();
            for (i, flt) in of.filters.iter().enumerate() {
                flt.plugins_of(&mut |id, _| filters.push((i, id)));
            }
            let scorers = of
                .scorers
                .iter()
                .map(|w| forwarding_graph(&*w.scorer))
                .collect::<Vec<_>>();
            let picker = forwarding_graph(&*of.picker);
            (filters, scorers, picker)
        };
        let check_ids = ids && self.stage_table != Some(0);
        let mut places = HashMap::with_capacity(standing.profiles.len());
        for (at, stood) in standing.profiles.iter().enumerate() {
            places.entry(stood.name.as_str()).or_insert(at);
        }
        let twin = |(at, built): (usize, &Arc<Profile>)| {
            let stood = *places.get(built.name.as_str())?;
            let like = tables
                && same(&built.name)
                && said(built) == said(&standing.profiles[stood])
                && (!check_ids || forwarded(built) == forwarded(&standing.profiles[stood]))
                && self.read_as(at, standing, stood);
            like.then_some(stood)
        };
        let profiles = self.profiles.iter().enumerate();
        let mut kept: Vec<Option<usize>> = profiles.map(twin).collect();
        let (takes, gives) = self.lines_first(standing, &mut kept);
        debug_assert_eq!(self.sent_of.len(), self.profiles.len());
        let read = |of: &Self, at: usize| of.sent_of.get(at).and_then(|sent| sent.credit());
        self.sent_born = vec![self.generation; self.sent_credits.len()];
        let own = self.sent_credits.iter().map(|count| count.settings);
        self.sent_under = own.collect();
        self.sent_counts_ended = self
            .sent_credits
            .iter()
            .map(|count| count.counts_ended())
            .collect();
        let mut lone = Vec::new();
        let mut left: Vec<usize> = (0..standing.sent_credits.len()).collect();
        for count in 0..self.sent_credits.len() {
            let mut readers = (0..self.profiles.len()).filter(|&at| read(self, at) == Some(count));
            let settings = self.sent_under[count];
            let under = |at: &usize| standing.sent_settings(*at) == settings;
            let stood = readers.find_map(|at| read(standing, kept[at]?));
            let stood = stood.or_else(|| (0..standing.sent_credits.len()).find(under));
            let stood = takes[count].or_else(|| stood.filter(|_| !gives[count]));
            let Some(stood) = stood else {
                lone.push(count);
                continue;
            };
            let same = |twin| read(standing, twin) == Some(stood);
            debug_assert!(readers.all(|at| kept[at].is_none_or(same)));
            left.retain(|&at| at != stood);
            self.go_on(count, standing, stood);
        }
        self.keep_left(standing, &lone, &left);
        self.count_sends();
        if !tables {
            return;
        }
        self.heard_since = self.carried_hearing(standing, &kept);
        for (at, stood) in kept.into_iter().enumerate() {
            let Some(stood) = stood else { continue };
            self.profiles[at] = Arc::clone(&standing.profiles[stood]);
            self.born[at] = standing.born[stood];
            if let Some(Some(existing)) = standing.hard_retry_turns.get(stood) {
                if self.hard_retry_turns.is_empty() {
                    self.hard_retry_turns = vec![None; self.profiles.len()].into_boxed_slice();
                }
                self.hard_retry_turns[at] = Some(Arc::clone(existing));
            }
        }
    }

    #[cfg(feature = "in-process")]
    fn lines_first(
        &self,
        standing: &Engine,
        kept: &mut [Option<usize>],
    ) -> (Vec<Option<usize>>, Vec<bool>) {
        let counts = self.sent_credits.len();
        let (mut takes, mut gives) = (vec![None; counts], vec![false; counts]);
        let (Some(admitted), true) = (self.admitted.as_ref(), standing.ends_sends()) else {
            return (takes, gives);
        };
        let free = |count: &DispatchCredit| count.takes_ends() && !count.credits_remainder();
        let read = |of: &Self, at: usize| of.sent_of.get(at).and_then(|sent| sent.credit());
        let places = 0..self.profiles.len();
        let reads = |at: usize, count: usize| read(self, at) == Some(count);
        let readers = |count| places.clone().filter(move |&at| reads(at, count));
        let finds = |count: usize, kept: &[Option<usize>]| {
            let own = self.sent_credits[count].settings;
            let read_under = |at: &usize| standing.sent_settings(*at) == own;
            let stood = readers(count).find_map(|at| read(standing, kept[at]?));
            stood.or_else(|| (0..standing.sent_credits.len()).find(read_under))
        };
        let load_limited = |count: &usize| admitted.reads(&self.sent_credits[*count]);
        for load_limit in 0..counts {
            let own = &self.sent_credits[load_limit];
            if !free(own) || !load_limited(&load_limit) || finds(load_limit, kept).is_some() {
                continue;
            }
            let stood = self.read_before(standing, own);
            let whole = |at: &usize| free(&standing.sent_credits[*at]);
            let Some(stood) = stood.filter(|at| whole(at) && !takes.contains(&Some(*at))) else {
                continue;
            };
            let other = (0..counts).find(|&count| finds(count, kept) == Some(stood));
            if other.is_some_and(|count| load_limited(&count)) {
                continue;
            }
            takes[load_limit] = Some(stood);
            let Some(other) = other else { continue };
            gives[other] = true;
            for at in readers(other) {
                kept[at] = None;
            }
        }
        (takes, gives)
    }

    #[cfg(feature = "in-process")]
    fn go_on(&mut self, count: usize, standing: &Engine, stood: usize) {
        let leader = &standing.sent_credits[stood];
        self.sent_credits[count].follow(leader);
        let born = standing.sent_born.get(stood).copied();
        self.sent_born[count] = born.unwrap_or(standing.generation);
        self.sent_credits[count] = Arc::clone(leader);
    }

    #[cfg(feature = "in-process")]
    fn keep_left(&mut self, standing: &Engine, lone: &[usize], left: &[usize]) {
        let (Some(admitted), true) = (self.admitted.clone(), standing.ends_sends()) else {
            return;
        };
        let free = |count: &DispatchCredit| count.takes_ends() && !count.credits_remainder();
        let left = left.iter().filter(|&&at| free(&standing.sent_credits[at]));
        let own = lone.iter().filter(|&&at| {
            let count = &self.sent_credits[at];
            free(count) && admitted.reads(count)
        });
        let pairs: Vec<(usize, usize)> = own.zip(left).map(|(&own, &left)| (own, left)).collect();
        for (count, stood) in pairs {
            self.go_on(count, standing, stood);
        }
    }

    #[cfg(feature = "in-process")]
    fn carried_hearing(&self, standing: &Engine, kept: &[Option<usize>]) -> Vec<(StagePlace, u64)> {
        let mut carried = Vec::new();
        for (at, stood) in kept.iter().enumerate() {
            let held = standing.heard_since.iter();
            let held = held.filter(|(place, _)| Some(place.profile()) == *stood);
            carried.extend(held.map(|&(place, since)| (place.in_profile(at), since)));
        }
        let since = |place: StagePlace| {
            let held = standing.heard_since.iter().find(|(at, _)| *at == place);
            held.map_or_else(|| standing.born[place.profile()], |&(_, since)| since)
        };
        let mut let_go = StagePlace::lasting_parts(&standing.profiles);
        let_go.retain(|(place, _)| !kept.contains(&Some(place.profile())));
        for (place, name) in StagePlace::lasting_parts(&self.profiles) {
            if kept[place.profile()].is_some() {
                continue;
            }
            let stood = let_go.iter().position(|(_, stood)| *stood == name);
            if let Some(stood) = stood {
                carried.push((place, since(let_go.remove(stood).0)));
            }
        }
        carried
    }

    #[cfg(feature = "in-process")]
    fn heard_on(&self, place: StagePlace, below: u64) -> Option<&dyn Lifecycle> {
        let (_, since) = self.heard_since.iter().find(|(at, _)| *at == place)?;
        if *since < below {
            place.stage(&self.profiles).lasting_part()
        } else {
            None
        }
    }

    #[cfg(feature = "in-process")]
    fn read_as(&self, at: usize, standing: &Self, stood: usize) -> bool {
        let asked = |of: &Self, at: usize| of.sent_of.get(at).is_some_and(|s| s.credit().is_some());
        let threshold =
            |of: &Self, at: usize| of.selection_thresholds.get(at).copied().unwrap_or(-1.0);
        let listed = || {
            let mut lists = self.listed(at).zip(standing.listed(stood));
            lists.all(|(here, there)| here.eq(there))
        };
        self.marks[at] == standing.marks[stood]
            && self.takes_turns[at] == standing.takes_turns[stood]
            && self.sides_by_rows[at] == standing.sides_by_rows[stood]
            && self.orders_by_rows[at] == standing.orders_by_rows[stood]
            && self.reads_no_request[at] == standing.reads_no_request[stood]
            && self.orders[at] == standing.orders[stood]
            && self.named_by[at] == standing.named_by[stood]
            && threshold(self, at).to_bits() == threshold(standing, stood).to_bits()
            && self.row_tests[at] == standing.row_tests[stood]
            && self.plans[at].same_as(&standing.plans[stood])
            && self.head_places[at] == standing.head_places[stood]
            && asked(self, at) == asked(standing, stood)
            && listed()
    }

    #[cfg(feature = "in-process")]
    fn listed(
        &self,
        at: usize,
    ) -> impl Iterator<Item = impl Iterator<Item = Option<usize>> + '_> + '_ {
        let lists = std::iter::once(self.keepers.as_slice()).chain(self.takers.every());
        lists.map(move |list| {
            let from = list.partition_point(|place| place.profile() < at);
            let upto = list.partition_point(|place| place.profile() <= at);
            list[from..upto].iter().map(|place| place.within())
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn hearing(&self, made: impl Fn(u64) -> bool) -> Engine {
        let mut hearing = Engine::new(Vec::new(), Vec::new(), self.generation, Needs::default());
        let stood = (0..self.profiles.len()).filter(|&at| made(self.born[at]));
        let stood: Vec<usize> = stood.collect();
        let object = |at: &usize| Arc::clone(&self.profiles[*at]);
        hearing.profiles = stood.iter().map(object).collect();
        hearing.born = stood.iter().map(|&at| self.born[at]).collect();
        hearing.keepers = self
            .keepers
            .iter()
            .filter_map(|&place| {
                let pos = stood.iter().position(|&at| at == place.profile())?;
                Some(place.in_profile(pos))
            })
            .collect();
        let born = |at: usize| self.sent_born.get(at).copied().unwrap_or(self.generation);
        let counts = (0..self.sent_credits.len()).filter(|&at| made(born(at)));
        let count = |at| Arc::clone(&self.sent_credits[at]);
        hearing.sent_credits = counts.map(count).collect();
        hearing.count_sends();
        hearing.sessions = Arc::clone(&self.sessions);
        hearing
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn stood_by(&self, generation: u64) -> Stood<'_> {
        Stood {
            engine: self,
            below: Some(generation.saturating_add(1).min(self.generation)),
        }
    }

    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn stands(&self) -> Stood<'_> {
        Stood {
            engine: self,
            below: None,
        }
    }

    /// The session table: the pins of the keys it holds, each placed by a sessions rule.
    pub fn sessions(&self) -> &SessionTable {
        &self.sessions
    }

    /// Its host calls this before the engine takes a decision: a pin the replaced table held would
    /// be lost (debug-checked).
    #[cfg(feature = "in-process")]
    pub(crate) fn share_sessions(&mut self, table: Arc<SessionTable>) {
        debug_assert!(
            self.sessions.is_empty(),
            "the engine placed a key ahead of the hand-over of its session table"
        );
        table.set_times(self.sessions.sweep_micros(), self.sessions.absence_micros());
        self.sessions = table;
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn share_sent_credits(&mut self, whole: &Self) {
        self.sent_credits.clone_from(&whole.sent_credits);
        self.sent_of.clone_from(&whole.sent_of);
        self.sent_born.clone_from(&whole.sent_born);
        self.sent_under.clone_from(&whole.sent_under);
        self.sent_counts_ended.clone_from(&whole.sent_counts_ended);
        self.count_sends();
    }

    /// A host says it only for a registration that is the same worker: its role, its models and its
    /// wires.
    pub fn pins_follow(&self, old: WorkerId, new: WorkerId) {
        self.sessions.rename_worker(old, new);
    }

    /// Drops the session pins on `workers`, which left membership and do not return as themselves,
    /// ahead of the absence's time and in one walk of the table.
    pub fn pins_forget(&self, workers: &[WorkerId]) {
        self.sessions.forget_workers(workers);
    }

    /// The longest sessions-rule TTL in microseconds of the decision clock; a rule with none, or no
    /// rule, counts four hours.
    pub fn pins_absence_micros(&self) -> u64 {
        self.sessions.absence_micros()
    }

    /// What the host must feed before any request exists: every profile's needs and those the build
    /// was handed, such as a sessions rule's key counts and the view's headers.
    pub fn needs(&self) -> Needs {
        self.needs
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn rows_stand_under(
        &self,
        facts: &RequestFacts<'_>,
        encode: impl FnOnce() -> bool,
    ) -> bool {
        self.rows_stand_by(|| self.pair_entry_of(facts), encode)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_rows_stand(&self, facts: &RequestFacts<'_>) -> bool {
        self.rows_stand_by(|| self.pair_entry_of(facts), || false)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn reads_report_age(&self) -> bool {
        self.front_rows.aged()
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn front_rows(&self) -> RowWords {
        self.front_rows
    }

    /// Called behind each write of the needs, so the byte a front loads never lags them.
    #[cfg(feature = "in-process")]
    fn rows_said(&mut self, aged: bool) {
        let window = self.front_rows.window();
        self.front_rows = RowWords::said(self.needs.active_sessions, aged, window);
    }

    #[cfg(feature = "in-process")]
    #[inline]
    fn rows_stand_by<'e>(
        &'e self,
        entry: impl FnOnce() -> Option<&'e Entry>,
        encode: impl FnOnce() -> bool,
    ) -> bool {
        let quiet = || !self.needs.session_in_flight && !self.needs.active_sessions;
        if self.rows_stand {
            return quiet();
        }
        let pairs = match self.by_binding {
            ByBinding::None => return false,
            ByBinding::Pairs => true,
            ByBinding::Asked => false,
        };
        if !quiet() {
            return false;
        }
        let encode = encode();
        (pairs && !encode) || self.binding_stands(entry, usize::from(encode))
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    fn binding_stands<'e>(&'e self, entry: impl FnOnce() -> Option<&'e Entry>, at: usize) -> bool {
        self.some_stand[at] && entry().is_some_and(|entry| entry.stands[at])
    }

    /// What a decision of `phase` for `model` may read: the needs of each profile and sessions rule
    /// that may decide it, shadow and canary included, and nothing where no binding matches.
    pub fn needs_for(&self, model: &str, phase: Phase) -> Needs {
        self.reads_as::<false>(model, phase).0
    }

    /// By one lookup, [`Self::needs_for`], whether a profile that may decide it holds a scope
    /// ([`Profile::scoped`]), shadow included, and whether one refuses by reports.
    pub fn reads_for(&self, model: &str, phase: Phase) -> (Needs, bool, bool) {
        self.reads_as::<true>(model, phase)
    }
}

#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HardRetryNeeds {
    /// Selected profile uses a catalog `round-robin` picker (needs retry turn/projection keys).
    pub(crate) turn_key: bool,
    /// Selected profile is catalog `round-robin` with `Healthy` filtering (needs `stalled_digest`).
    pub(crate) stalled_digest: bool,
}

#[cfg(feature = "in-process")]
impl HardRetryNeeds {
    #[inline]
    const fn or(self, other: Self) -> Self {
        Self {
            turn_key: self.turn_key || other.turn_key,
            stalled_digest: self.stalled_digest || other.stalled_digest,
        }
    }
}

impl Engine {
    #[cfg(feature = "in-process")]
    fn profile_hard_retry_needs(&self, at: usize, implicit_healthy: bool) -> HardRetryNeeds {
        let turn_key = self.hard_retry_turns.get(at).is_some_and(Option::is_some);
        let stalled_digest = turn_key
            && (implicit_healthy
                || u16::try_from(at)
                    .ok()
                    .is_some_and(|index| self.has_healthy(index)));
        HardRetryNeeds {
            turn_key,
            stalled_digest,
        }
    }

    #[cfg(feature = "in-process")]
    fn entry_own_hard_retry_needs(&self, entry: &Entry, phase: Phase) -> HardRetryNeeds {
        let implicit_healthy = entry
            .binding
            .sessions
            .as_ref()
            .is_some_and(|rule| rule.sides.covers(phase == Phase::Decode));
        let main = profile_index(&entry.binding, phase)
            .map(|i| self.profile_hard_retry_needs(usize::from(i), implicit_healthy))
            .unwrap_or_default();
        let shadow = shadow_index(&entry.binding, phase)
            .map(|i| self.profile_hard_retry_needs(usize::from(i), implicit_healthy))
            .unwrap_or_default();
        main.or(shadow)
    }

    #[cfg(feature = "in-process")]
    fn entry_hard_retry_needs(
        &self,
        entry: &Entry,
        phase: Phase,
        facts: &RequestFacts<'_>,
    ) -> HardRetryNeeds {
        if let Some(canary) = entry.canary.as_ref() {
            if canary.takes(facts) {
                let implicit_healthy = entry
                    .binding
                    .sessions
                    .as_ref()
                    .is_some_and(|rule| rule.sides.covers(phase == Phase::Decode));
                return self.profile_hard_retry_needs(canary.at(), implicit_healthy);
            }
        }
        self.entry_own_hard_retry_needs(entry, phase)
    }

    /// Whether the profile selected on this post-override engine for `(model, phase)` is a catalog
    /// `round-robin` picker (needing retry turn/projection keys) and whether it applies `Healthy`
    /// filtering (needing `stalled_digest`). Evaluates `facts` and `estimate` only when ambiguous.
    #[cfg(feature = "in-process")]
    pub(crate) fn hard_retry_needs_for<'a>(
        &self,
        model: &str,
        phase: Phase,
        facts: impl FnOnce() -> RequestFacts<'a>,
        estimate: impl FnOnce(&RequestFacts<'a>) -> u32,
    ) -> HardRetryNeeds {
        if !self.turns_a_set {
            return HardRetryNeeds::default();
        }
        if phase != Phase::Single {
            let has_sessions = self.bindings.iter().any(|e| e.binding.sessions.is_some());
            return (0..self.set_turns.len()).fold(HardRetryNeeds::default(), |acc, at| {
                acc.or(self.profile_hard_retry_needs(at, has_sessions))
            });
        }
        match self.binding_position(model, phase) {
            Some(at) => {
                let Some(entry) = self.bindings.get(at as usize) else {
                    return HardRetryNeeds::default();
                };
                let own = self.entry_own_hard_retry_needs(entry, phase);
                let Some(canary) = entry.canary.as_ref() else {
                    return own;
                };
                let implicit_healthy = entry
                    .binding
                    .sessions
                    .as_ref()
                    .is_some_and(|rule| rule.sides.covers(phase == Phase::Decode));
                let canary_needs = self.profile_hard_retry_needs(canary.at(), implicit_healthy);
                if own == canary_needs {
                    return own;
                }
                let req = facts();
                if canary.takes(&req) {
                    canary_needs
                } else {
                    own
                }
            }
            None if self.matches_requests() => {
                let mut req = facts();
                if self.matches_by_estimate() {
                    let size = req.prompt_size();
                    let mut first: Option<HardRetryNeeds> = None;
                    let mut differs = false;
                    let mut any_gate = false;
                    let mut last_uncond = false;
                    for at in self.estimate_takers(&req, phase) {
                        let gated = self.binding_has_uncached_gate(at, size);
                        any_gate |= gated;
                        last_uncond = !gated;
                        let needs = self
                            .bindings
                            .get(at)
                            .map(|e| self.entry_hard_retry_needs(e, phase, &req))
                            .unwrap_or_default();
                        match first {
                            None => first = Some(needs),
                            Some(prev) if prev != needs => differs = true,
                            Some(_) => {}
                        }
                    }
                    let none = HardRetryNeeds::default();
                    if !last_uncond && first.is_some_and(|prev| prev != none) {
                        differs = true;
                    }
                    if !differs {
                        return first.unwrap_or_default();
                    }
                    if any_gate {
                        req.held_tokens = estimate(&req);
                    }
                }
                self.binding_position_of(&req, phase)
                    .and_then(|at| self.bindings.get(at as usize))
                    .map(|entry| self.entry_hard_retry_needs(entry, phase, &req))
                    .unwrap_or_default()
            }
            None => HardRetryNeeds::default(),
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn needs_hard_retry_digest_for<'a>(
        &self,
        model: &str,
        phase: Phase,
        facts: impl FnOnce() -> RequestFacts<'a>,
        estimate: impl FnOnce(&RequestFacts<'a>) -> u32,
    ) -> bool {
        self.hard_retry_needs_for(model, phase, facts, estimate)
            .stalled_digest
    }

    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn refuses_by_reports(&self, model: &str, phase: Phase) -> bool {
        self.reads_as::<false>(model, phase).2
    }

    #[inline(always)]
    fn reads_as<const SHADOWED: bool>(&self, model: &str, phase: Phase) -> (Needs, bool, bool) {
        let (own, marks) = self
            .resolve(model, phase)
            .map(|(entry, index, _)| {
                let needs = self.profile_needs[usize::from(index)]
                    .or(self.shadow_needs(&entry.binding, phase))
                    .or(session_needs(&entry.binding, phase));
                let marks = self.marks[usize::from(index)];
                let marks = if SHADOWED {
                    self.with_shadow_scope(&entry.binding, phase, marks)
                } else {
                    marks
                };
                let reads = self.with_canary_reads(entry.canary.as_ref(), phase, (needs, marks));
                if entry.override_allowed {
                    self.with_every_profile(reads)
                } else {
                    reads
                }
            })
            .unwrap_or_else(|| self.asked_reads(model, phase, SHADOWED));
        match phase {
            Phase::Decode | Phase::Encode => {
                let (needs, pair) = self.pair_side::<SHADOWED>(model, phase);
                (
                    own.or(needs),
                    marks.scoped() || pair.scoped(),
                    marks.by_reports() || pair.by_reports(),
                )
            }
            Phase::Single | Phase::Prefill => (own, marks.scoped(), marks.by_reports()),
        }
    }

    #[cfg_attr(
        not(any(feature = "in-process", test)),
        expect(
            dead_code,
            reason = "the one reader is the engine over worker lists, built under `in-process`"
        )
    )]
    pub(crate) fn seat_flags(&self) -> u8 {
        self.seat_flags
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn fronts_by_rank(&self) -> bool {
        self.marks
            .iter()
            .zip(&self.orders)
            .any(|(marks, order)| marks.ranked() && order.fronts != 0)
    }

    #[cfg_attr(
        not(feature = "in-process"),
        expect(
            dead_code,
            reason = "the one reader is the engine over worker lists, built under `in-process`"
        )
    )]
    pub(crate) fn hears_beside_table(&self) -> EventSet {
        self.with_counts(self.stages_hear)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn owes_sends_alone(&self) -> bool {
        self.owes_sends_unadmitted() && !self.ends_sends()
    }

    /// No limit here reads an end: a later push's `sent.` limit trusts them. A document where
    /// draws of two alone place ends none and starts such a limit from zero, unless a shadow or a
    /// charge of tokens keeps its leases.
    #[cfg(feature = "in-process")]
    fn ends_sends_under_reports(&self) -> bool {
        let plain = |of: &Binding| of.plan == Plan::Single && of.shadow.is_none();
        let drawn = |profile: &Arc<Profile>| DRAWS_TWO.contains(&profile.picker.name());
        let drawn_alone = self.bindings.iter().all(|entry| plain(&entry.binding))
            && self.profiles.iter().all(drawn);
        let unleased = self.owes_sends_unadmitted() && !self.trues_up();
        self.seat_flags & ADMISSIONS != 0 && !(drawn_alone && unleased)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn owes_sends_unadmitted(&self) -> bool {
        (!self.sent_credits.is_empty() || self.admitted_reads_sends())
            && !self.hears.intersects(EventSet::LEASE)
            && self.explain_sample == 0
    }

    #[cfg_attr(
        not(feature = "in-process"),
        expect(
            clippy::unused_self,
            reason = "reads admission state under `in-process`"
        )
    )]
    fn admitted_reads_sends(&self) -> bool {
        #[cfg(feature = "in-process")]
        {
            self.admitted.as_ref().is_some_and(|on| on.reads_sends())
        }
        #[cfg(not(feature = "in-process"))]
        {
            false
        }
    }

    #[cfg(feature = "in-process")]
    fn admitted_reads_in_flight(&self) -> bool {
        self.admitted
            .as_ref()
            .is_some_and(|on| on.reads_in_flight())
    }

    #[cfg_attr(
        not(feature = "in-process"),
        expect(
            clippy::unused_self,
            reason = "reads dispatch routing under `in-process`"
        )
    )]
    #[inline(always)]
    pub(super) const fn tells_load_limits(&self) -> bool {
        #[cfg(feature = "in-process")]
        {
            matches!(self.tells, Tells::LoadLimits | Tells::LoadLimitsHolding)
        }
        #[cfg(not(feature = "in-process"))]
        {
            false
        }
    }

    #[cfg(feature = "in-process")]
    fn trues_up(&self) -> bool {
        self.admitted.as_ref().is_some_and(|on| on.trues_up())
    }

    /// False where admission reads in-flight counts: a sibling admission may join the worker before
    /// the placement takes its `WorkerLoadGuard`, whose take and drop must still reach its latch.
    #[cfg(feature = "in-process")]
    pub(crate) fn sends_serve_load_limits(&self) -> bool {
        self.owes_sends_unadmitted()
            && self.seat_flags & ADMISSIONS != 0
            && self.sent_of.iter().all(|sent| sent.credit().is_none())
            && !self.admitted_reads_in_flight()
    }

    /// Called where the list of tallies is set: at the build, at a keep and for the engine that
    /// hears on.
    pub(crate) fn count_sends(&mut self) {
        let credits = |count: &Arc<DispatchCredit>| count.credits_remainder();
        let holding = self.sent_credits.iter().any(credits);
        #[cfg(feature = "in-process")]
        {
            let load_limits = self.admitted_reads_sends();
            let ends = self.ends_sends_under_reports();
            self.tells = match (load_limits, ends, holding) {
                (true, _, true) => Tells::LoadLimitsHolding,
                (true, _, false) => Tells::LoadLimits,
                (false, true, true) => Tells::EndedHolding,
                (false, true, false) => Tells::Ended,
                (false, false, true) => Tells::Holding,
                (false, false, false) => Tells::Whole,
            };
            self.one_whole_count =
                self.sent_credits.len() == 1 && !holding && !ends && !load_limits;
        }
        #[cfg(not(feature = "in-process"))]
        {
            self.tells = if holding {
                Tells::Holding
            } else {
                Tells::Whole
            };
            self.one_whole_count = self.sent_credits.len() == 1 && !holding;
        }
    }

    fn with_sends(&self, hears: EventSet) -> EventSet {
        let hears = self.with_counts(hears);
        #[cfg(feature = "in-process")]
        if self.trues_up() {
            return hears.with(EventKind::Completed).with(EventKind::Released);
        }
        hears
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn hears_untrued(&self) -> EventSet {
        self.with_counts(self.hears)
    }

    fn with_counts(&self, hears: EventSet) -> EventSet {
        if self.sent_credits.is_empty() && !self.admitted_reads_sends() {
            return hears;
        }
        let hears = hears.with(EventKind::Dispatched);
        #[cfg(feature = "in-process")]
        if let Some(admitted) = &self.admitted {
            let hears = if self.ends_sends() {
                hears.with(EventKind::Completed)
            } else {
                hears
            };
            if admitted.holds() {
                return hears.with(EventKind::Released);
            }
            return hears;
        }
        hears
    }

    #[cfg(feature = "follower")]
    pub(crate) fn host_holds_requests(&mut self) {
        self.host_holds = true;
    }

    #[cfg(feature = "follower")]
    pub(crate) fn host_holds(&self) -> bool {
        self.host_holds
    }

    pub(crate) fn set_explain_sample(&mut self, sample: u32) {
        self.explain_sample = sample;
        self.seat_flags =
            (self.seat_flags & !SAMPLES_DECISIONS) | (u8::from(sample != 0) * SAMPLES_DECISIONS);
    }

    /// The document's `explain.sample`, zero where it states none: under zero no decision is kept
    /// to be read later.
    pub fn explain_sample(&self) -> u32 {
        self.explain_sample
    }

    /// The sample of the profile that decides a request of `phase` for `model` ([`Needs::sample`]);
    /// `0` where it never draws, no binding matches or the first asks a fact of the request.
    pub fn sample_for(&self, model: &str, phase: Phase) -> u32 {
        self.resolve(model, phase).map_or(0, |(_, index, _)| {
            self.profile_needs[usize::from(index)].sample
        })
    }

    /// Whether a scorer of the profile that decides `phase` for `model`, or at a pair's prefill of
    /// its decode profile, places by the routing value's own text ([`Scorer::places_by_key_text`]).
    #[must_use]
    pub fn states_key_place(&self, model: &str, phase: Phase) -> bool {
        self.key_place_of(self.ring_profiles(model, phase))
    }

    #[cfg(any(feature = "follower", feature = "controller"))]
    pub(crate) fn ring_profiles_of<'f>(
        &self,
        model: &str,
        phase: Phase,
        matched: impl FnOnce() -> RequestFacts<'f>,
    ) -> RingProfiles {
        let asked = move || self.asked_ring_of(&matched(), phase);
        self.ring_profiles_by(model, phase, asked)
    }

    pub(crate) fn ring_profiles(&self, model: &str, phase: Phase) -> RingProfiles {
        let Some((entry, own, _)) = self.resolve(model, phase) else {
            return self.asked_ring(model, phase);
        };
        let decode = (phase == Phase::Prefill)
            .then(|| paired(entry))
            .flatten()
            .and_then(|pair| profile_index(&pair.binding, Phase::Decode));
        (Some(usize::from(own)), decode.map(usize::from))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn ring_profiles_by(
        &self,
        model: &str,
        phase: Phase,
        asked: impl FnOnce() -> Option<usize>,
    ) -> RingProfiles {
        let Some((entry, own, _)) = self.resolve(model, phase) else {
            if self.asks_ring_by_request {
                return (asked(), None);
            }
            return self.asked_ring(model, phase);
        };
        let decode = (phase == Phase::Prefill)
            .then(|| paired(entry))
            .flatten()
            .and_then(|pair| profile_index(&pair.binding, Phase::Decode));
        (Some(usize::from(own)), decode.map(usize::from))
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn names_a_shadow_on_a_ring(&self) -> bool {
        self.shadow_rings
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn shadow_ring_profile(
        &self,
        at: u32,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
    ) -> Option<u16> {
        let binding = self.binding_at(at)?;
        let shadow = binding.single_shadow()?;
        let reads = |profile: u16| Some(self.profile_needs.get(usize::from(profile))?.ring);
        if !reads(shadow)? {
            return None;
        }
        let live = profile_index(binding, facts.phase)?;
        let placed = !candidates.is_empty() && column_fits(facts.affinity, candidates);
        (placed && !reads(live)?).then_some(shadow)
    }

    fn side_ring_profile(&self, at: u32, side: PairSide) -> Option<u16> {
        let sides = self.shadow_sides.get(at as usize)?;
        let shadow = sides[side.index()].index()?;
        let lives = live_sides(&self.bindings.get(at as usize)?.binding);
        let reads = |profile: u16| Some(self.profile_needs.get(usize::from(profile))?.ring);
        let alone = reads(shadow)? && !reads(lives[0])? && !reads(lives[1])?;
        alone.then_some(shadow)
    }

    pub(crate) fn key_place_of(&self, (own, decode): RingProfiles) -> bool {
        let marks = |at: Option<usize>| {
            let marks = at.and_then(|at| self.marks.get(at));
            marks.copied().unwrap_or_default()
        };
        let (own, decode) = (marks(own), marks(decode));
        (own.key_place() || decode.key_place()) && !(own.other_place() || decode.other_place())
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn names_worker_on(&self, model: &str) -> [bool; 2] {
        self.plain_sides(self.ring_profiles(model, Phase::Prefill))
    }

    #[cfg(feature = "in-process")]
    fn plain_sides(&self, (prefill, decode): RingProfiles) -> [bool; 2] {
        [decode.is_some() && self.plain(prefill), self.plain(decode)]
    }

    #[cfg(feature = "in-process")]
    fn plain(&self, at: Option<usize>) -> bool {
        let marks = at.and_then(|at| self.marks.get(at));
        marks.is_some_and(|marks| marks.key_place())
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn names_worker_alone_at(&self, at: u32, phase: Phase) -> NumberHolds<'_> {
        let Some(entry) = self.bindings.get(at as usize) else {
            return NumberHolds::No;
        };
        let Some(own) = profile_index(&entry.binding, phase) else {
            return NumberHolds::No;
        };
        if self.plain(Some(usize::from(own))) {
            return NumberHolds::Every;
        }
        let ring = |canary: &&Canary| {
            let profile = match phase {
                Phase::Single | Phase::Prefill => Some(canary.profile),
                Phase::Decode => Some(canary.sides()[1]),
                Phase::Encode => canary.encode,
            };
            self.plain(profile.map(usize::from))
        };
        match entry.canary.as_ref().filter(ring) {
            Some(canary) if canary.told_by_request() => NumberHolds::Taken(canary),
            Some(_) => NumberHolds::Every,
            None => NumberHolds::No,
        }
    }

    #[cfg(feature = "in-process")]
    fn prefill_at(&self, at: u32) -> Option<(&Entry, u16)> {
        let entry = self.bindings.get(at as usize)?;
        Some((entry, profile_index(&entry.binding, Phase::Prefill)?))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn names_worker_at(&self, at: u32) -> [bool; 2] {
        let Some((entry, prefill)) = self.prefill_at(at) else {
            return [false; 2];
        };
        let pair = paired(entry);
        let decode = pair.and_then(|pair| profile_index(&pair.binding, Phase::Decode));
        self.plain_sides((Some(usize::from(prefill)), decode.map(usize::from)))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn steers_all_vetoed_at(&self, at: u32) -> bool {
        let entry = self.prefill_at(at);
        entry.is_some_and(|(entry, _)| entry.vetoed == AllVetoed::Steer)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn lifts_prefills_at(&self, at: u32) -> bool {
        let entry = self.prefill_at(at);
        entry.is_some_and(|(entry, index)| entry.vetoed == AllVetoed::Steer && self.weighs(index))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn steers_all_vetoed(&self, model: &str) -> bool {
        let entry = self.resolve(model, Phase::Prefill);
        entry.is_some_and(|(entry, _, _)| entry.vetoed == AllVetoed::Steer)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn lifts_prefills(&self, model: &str) -> bool {
        let entry = self.resolve(model, Phase::Prefill);
        entry
            .is_some_and(|(entry, index, _)| entry.vetoed == AllVetoed::Steer && self.weighs(index))
    }

    pub(crate) fn head_rule_of(&self, (own, decode): RingProfiles) -> Option<HeadRule<'_>> {
        let own = self.head_places.get(own?)?;
        own.with(decode.and_then(|at| self.head_places.get(at)))
    }

    pub(crate) fn placed_by_a_lent_ring(&self, at: usize) -> bool {
        let by_one_rule = matches!(self.head_places.get(at), Some(HeadPlaces::Rule(..)));
        let shadowed = |entry: &Entry| {
            let shadows = [entry.binding.shadow, entry.binding.decode_shadow];
            shadows
                .into_iter()
                .flatten()
                .any(|shadow| usize::from(shadow) == at)
        };
        by_one_rule && !self.bindings.iter().any(shadowed)
    }

    /// The head rule ([`Scorer::places_by_heads`]) of a scorer of the profile that decides `phase`
    /// for `model`, or at a pair's prefill of its decode profile; `None` where none states one.
    #[must_use]
    pub fn states_head_places(&self, model: &str, phase: Phase) -> Option<HeadRule<'_>> {
        self.head_rule_of(self.ring_profiles(model, phase))
    }

    fn pair_side<const SHADOWED: bool>(&self, model: &str, side: Phase) -> (Needs, Marks) {
        match self.entry(model, Phase::Prefill) {
            Some(entry) => self
                .pair_side_of::<SHADOWED>(entry, side)
                .unwrap_or_default(),
            None => self.asked_pair_side::<SHADOWED>(model, side),
        }
    }

    #[inline(always)]
    fn pair_side_of<const SHADOWED: bool>(
        &self,
        entry: &Entry,
        side: Phase,
    ) -> Option<(Needs, Marks)> {
        let entry = paired(entry)?;
        let binding = &entry.binding;
        let index = usize::from(profile_index(binding, side)?);
        let needs = self.profile_needs.get(index).copied().unwrap_or_default();
        let marks = self.marks.get(index).copied().unwrap_or_default();
        let marks = if SHADOWED {
            self.with_shadow_scope(binding, side, marks)
        } else {
            marks
        };
        let reads = (needs.or(self.shadow_needs(binding, side)), marks);
        let reads = self.with_canary_reads(entry.canary.as_ref(), side, reads);
        if entry.override_allowed && side == Phase::Decode {
            Some(self.with_every_profile(reads))
        } else {
            Some(reads)
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    fn pair_binding(&self, model: &str) -> Option<&Binding> {
        self.pair_entry(model).map(|entry| &entry.binding)
    }

    #[cfg(any(test, feature = "in-process"))]
    fn pair_entry(&self, model: &str) -> Option<&Entry> {
        self.entry(model, Phase::Prefill).and_then(paired)
    }

    #[inline(always)]
    fn pair_entry_of(&self, facts: &RequestFacts<'_>) -> Option<&Entry> {
        self.prefill_entry_of(facts).and_then(paired)
    }

    fn pair_first_taker(&self, model: &str) -> Option<&Entry> {
        self.first_taker(model, Phase::Prefill).and_then(paired)
    }

    #[cfg(feature = "in-process")]
    fn pair_takers<'a>(&'a self, model: &'a str) -> impl Iterator<Item = &'a Entry> {
        let one = self.pair_entry(model);
        let asked = one.is_none().then(|| self.takers(model, Phase::Prefill));
        let asked = asked.into_iter().flatten();
        let asked = asked.filter_map(|(entry, _)| paired(entry));
        one.into_iter().chain(asked)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn decode_profile_of(&self, model: &str) -> Option<u16> {
        let binding = &self.first_decoder::<false>(model)?.binding;
        Some(binding.decode_profile.unwrap_or(binding.profile))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn decode_profile_by(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        let binding = &self.asked_decode_binding(facts)?.binding;
        Some(binding.decode_profile.unwrap_or(binding.profile))
    }

    /// What any decision of `phase` may read, over every binding that covers the phase.
    pub fn needs_for_phase(&self, phase: Phase) -> Needs {
        self.phase_needs[slot(phase)]
    }

    /// Whether any reachable [`Phase::Prefill`] binding reads prompt-sized send counts or bookings on prefill workers.
    pub fn sizes_prefill_sends(&self) -> bool {
        let sizes = |i: u16| matches!(self.named_by.get(usize::from(i)), Some(b) if b.sizes_sends);
        for (at, e) in (0_u32..)
            .zip(&self.bindings)
            .filter(|(_, e)| e.binding.covers(Phase::Prefill))
        {
            if sizes(e.binding.profile)
                || shadow_index(&e.binding, Phase::Prefill).is_some_and(sizes)
                || e.canary.as_ref().is_some_and(|c| sizes(c.profile))
                || (e.override_allowed && self.named_by.iter().any(|b| b.sizes_sends))
            {
                return true;
            }
            #[cfg(feature = "in-process")]
            if matches!(&self.admitted, Some(a) if a.sizes_prefill_sends_at(at)) {
                return true;
            }
            if e.binding.model == "*" && !self.asks_at(at) {
                break;
            }
        }
        false
    }

    /// What a host must feed, as rows: one for each model glob the bindings write and each phase
    /// with something to feed, in the bindings' order.
    pub fn needs_rows(&self) -> Vec<(&str, Phase, Needs)> {
        let (every, _) = self.every_profile();
        let mut rows: Vec<(&str, Phase, Needs)> = Vec::new();
        let mut held: HashMap<(&str, Phase), usize> = HashMap::new();
        for (at, entry) in (0..).zip(&self.bindings) {
            let binding = &entry.binding;
            let covers = |phase| binding.covers(phase);
            let own = |phase| {
                profile_index(binding, phase)
                    .and_then(|index| self.profile_needs.get(usize::from(index)))
                    .copied()
            };
            let pairs = matches!(binding.plan, Plan::PdPair | Plan::Epd { .. });
            for phase in PHASES {
                let mut needs = Needs::default();
                if let Some(own) = own(phase).filter(|_| covers(phase)) {
                    needs = own
                        .or(self.shadow_needs(binding, phase))
                        .or(session_needs(binding, phase))
                        .or(self.asked_needs_at(at, phase));
                    if entry.override_allowed {
                        needs = needs.or(every);
                    }
                    needs = self.with_canary_needs(entry.canary.as_ref(), needs);
                }
                if PAIR_SIDES.contains(&phase) && pairs && covers(Phase::Prefill) {
                    needs = needs
                        .or(own(phase).unwrap_or_default())
                        .or(self.shadow_needs(binding, phase));
                    needs = self.with_canary_needs(entry.canary.as_ref(), needs);
                }
                if needs == Needs::default() {
                    continue;
                }
                let key = (binding.model.as_str(), phase);
                if let Some(&row) = held.get(&key) {
                    rows[row].2 = rows[row].2.or(needs);
                } else {
                    held.insert(key, rows.len());
                    rows.push((key.0, phase, needs));
                }
            }
        }
        rows
    }

    fn shadow_needs(&self, binding: &Binding, phase: Phase) -> Needs {
        shadow_index(binding, phase)
            .and_then(|index| self.profile_needs.get(usize::from(index)))
            .copied()
            .unwrap_or_default()
    }

    fn with_shadow_scope(&self, binding: &Binding, phase: Phase, marks: Marks) -> Marks {
        let shadow = shadow_index(binding, phase);
        let shadow = shadow.and_then(|index| self.marks.get(usize::from(index)));
        shadow.map_or(marks, |own| marks.with_scope_of(*own))
    }

    /// `None` also where the model's first binding asks a fact of the request: its requests find
    /// their bindings one by one.
    pub fn binding(&self, model: &str, phase: Phase) -> Option<&Binding> {
        self.entry(model, phase).map(|entry| &entry.binding)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn placed_by_rule(&self, position: u16) -> bool {
        let marks = self.marks.get(usize::from(position));
        marks.is_some_and(|marks| marks.by_assignment())
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn a_rule_overrides(&self) -> bool {
        self.rule_overrides
    }

    /// The first binding that matches, beside what the build derived from
    /// it: the engine's own lookup. By the table where the engine holds
    /// one ([`ByModel`]), and by a walk of the bindings where it holds
    /// none: the two answer alike for every model and phase. Under a
    /// document the engine walks ([`WALKED_ID_BINDINGS`]) it is one test
    /// and the walk: the table's lookup stands out of line
    /// ([`ByModel::entry`]).
    fn entry(&self, model: &str, phase: Phase) -> Option<&Entry> {
        match &self.by_model {
            Some(by_model) => by_model.entry(&self.bindings, model, phase),
            None => self.walk(model, phase).map(|(_, entry)| entry),
        }
    }

    pub(crate) fn binding_position(&self, model: &str, phase: Phase) -> Option<u32> {
        let at = match &self.by_model {
            Some(by_model) => by_model.find(&self.bindings, model, phase),
            None => self.walked(model, phase),
        };
        at.and_then(|at| u32::try_from(at).ok())
    }

    #[inline(always)]
    fn walked(&self, model: &str, phase: Phase) -> Option<usize> {
        self.walk(model, phase).map(|(at, _)| at)
    }

    #[inline(always)]
    fn walk(&self, model: &str, phase: Phase) -> Option<(usize, &Entry)> {
        if self.every_model & (1 << slot(phase)) != 0 {
            return self.bindings.first().map(|first| (0, first));
        }
        for (at, entry) in self.bindings.iter().enumerate() {
            if entry.takes(model, phase) {
                return Some((at, entry));
            }
        }
        None
    }

    pub(crate) fn binding_at(&self, at: u32) -> Option<&Binding> {
        self.bindings.get(at as usize).map(|entry| &entry.binding)
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "no host names a shadow rows of its own until the engine over worker lists does"
        )
    )]
    pub(crate) fn shadow_cap_at(&self, at: u32) -> u32 {
        self.bindings
            .get(at as usize)
            .and_then(|entry| entry.binding.shadow)
            .and_then(|shadow| self.named_by.get(usize::from(shadow)))
            .map_or(0, |by| by.cap)
    }

    #[cfg_attr(
        not(feature = "controller"),
        expect(
            dead_code,
            reason = "the served controller names a decode call's sampled record by it"
        )
    )]
    pub(crate) fn pair_position_of(&self, facts: &RequestFacts<'_>) -> Option<u32> {
        let at = self.binding_position_of(facts, Phase::Prefill)?;
        let pairs = matches!(self.binding_at(at)?.plan, Plan::PdPair | Plan::Epd { .. });
        pairs.then_some(at)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn pairs(&self, model: &str, phase: Phase) -> bool {
        self.first_taker(model, phase)
            .is_some_and(|entry| entry.binding.plan.pairs(phase))
    }

    pub(crate) fn shadow_at(&self, at: u32) -> Option<(u32, ShadowRows)> {
        let rows = *self.shadow_rows.get(at as usize)?;
        if rows != ShadowRows::Sides {
            let &(placing, _) = self.shadow_rules.get(at as usize)?;
            placing?;
        }
        Some((at, rows))
    }

    pub(crate) fn shadow_for(&self, model: &str, phase: Phase) -> Option<(u32, ShadowRows)> {
        self.shadow_at(self.binding_position(model, phase)?)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn list_word_at(
        &self,
        at: Option<u32>,
        model: &str,
        phase: Phase,
    ) -> Option<(u32, ShadowRows)> {
        match at {
            Some(at) => self.shadow_at(at),
            None => self.asked_word(model, phase),
        }
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn shadow_held_alike(&self, at: u32) -> bool {
        let Some(entry) = self.bindings.get(at as usize) else {
            return false;
        };
        let Some(shadow) = entry.binding.single_shadow().map(usize::from) else {
            return false;
        };
        let live = usize::from(entry.binding.profile);
        let held = |at: usize| self.named_by.get(at).map(|by| by.held);
        let keyed = |at: usize| self.marks.get(at).map(|marks| marks.keyed());
        let (Some(own), Some(others)) = (held(live), held(shadow)) else {
            return false;
        };
        own.same_test(others) && keyed(live) == keyed(shadow)
    }

    /// `None` also where the model's first binding asks a fact of the request ([`Self::binding`]).
    pub fn profile_for(&self, model: &str, phase: Phase) -> Option<(u16, &Profile)> {
        self.resolve(model, phase)
            .map(|(_, index, profile)| (index, profile))
    }

    /// The warm-up ruling of the profile deciding `phase` for `model`; `None` where it holds no
    /// warm-up stage, two of them rule by different numbers, or no binding matches.
    pub fn warm_up_rule_for(&self, model: &str, phase: Phase) -> Option<WarmUpRule> {
        let (_, index, _) = self.holders(model, phase)?;
        self.named_by[usize::from(index)].rule
    }

    /// The ruling a host reads a pool's warming rows by for `phase` and `model`:
    /// [`Self::warm_up_rule_for`], else that of a shadow profile with named rows of its own.
    pub fn pool_rule_for(&self, model: &str, phase: Phase) -> Option<WarmUpRule> {
        self.warm_up_rule_for(model, phase).or_else(|| {
            let (at, rows) = self.shadow_for(model, phase)?;
            if rows != ShadowRows::Own {
                return None;
            }
            let shadow = self.bindings.get(at as usize)?.binding.shadow?;
            self.named_by.get(usize::from(shadow))?.rule
        })
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn reads_sent_for(&self, model: &str, phase: Phase) -> bool {
        self.needs.sent_prefixes
            && self
                .holders(model, phase)
                .is_some_and(|(_, index, _)| self.named_by[usize::from(index)].sent)
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn reads_sent_alone_for(&self, model: &str, phase: Phase) -> bool {
        self.holders(model, phase)
            .is_some_and(|(_, index, _)| self.named_by[usize::from(index)].sent_alone)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn reads_tree_alone_for(&self, model: &str, phase: Phase) -> bool {
        self.holders(model, phase)
            .is_some_and(|(_, index, _)| self.named_by[usize::from(index)].tree_alone)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn pairs_behind_singles(&self) -> Vec<(usize, usize)> {
        let pairs = |entry: &Entry| entry.binding.plan != Plan::Single;
        let Some(last_pair) = self.bindings.iter().rposition(pairs) else {
            return Vec::new();
        };
        let binding = |at: usize| &self.bindings[at].binding;
        let mut singles = Vec::new();
        let mut unasking = Vec::new();
        let mut behind = Vec::new();
        for (place, entry) in (0_u32..).zip(&self.bindings[..=last_pair]) {
            let at = place as usize;
            let own = &entry.binding;
            let first_taker = |unasking: &[usize]| {
                let mut ahead = unasking.iter().copied();
                ahead.find(|&taker| binding(taker).names_every_model_of(own))
            };
            if own.plan == Plan::Single {
                if first_taker(&unasking).is_none() {
                    singles.push(at);
                }
            } else if !singles.is_empty() {
                let taker = first_taker(&unasking);
                let up_to_taker = |single: &&usize| taker.is_none_or(|taker| **single <= taker);
                let shares = |single: &&usize| binding(**single).shares_a_model(own);
                if let Some(&single) = singles.iter().take_while(up_to_taker).find(shares) {
                    behind.push((at, single));
                }
            }
            if !self.asks_at(place) {
                unasking.push(at);
            }
        }
        behind
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn side_named_by(&self, model: &str, side: Phase) -> Option<(bool, u32)> {
        let index = match self.pair_binding(model) {
            Some(binding) => profile_index(binding, side)?,
            None => self.asked_side(model, side)?,
        };
        self.named_by.get(usize::from(index))?.sent_prefixes()
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn side_reads_sent(&self, model: &str, side: Phase) -> bool {
        self.side_named_by(model, side).is_some()
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn pool_record_for(&self, model: &str, phase: Phase) -> Option<bool> {
        if self.reads_sent_for(model, phase) {
            return Some(self.reads_sent_alone_for(model, phase));
        }
        if phase == Phase::Decode && self.side_reads_sent(model, phase) {
            return Some(false);
        }
        let (at, rows) = self.shadow_for(model, phase)?;
        if rows != ShadowRows::Own {
            return None;
        }
        let shadow = self.bindings.get(at as usize)?.binding.shadow?;
        let by = self.named_by.get(usize::from(shadow))?;
        by.sent.then_some(by.sent_alone)
    }

    pub(crate) fn accounts_within(&mut self, at: usize, within: u32) {
        let named = self.named_by.get_mut(at);
        debug_assert!(named.is_some(), "profile {at} is not built");
        if let Some(named) = named {
            named.accounting = within;
        }
    }

    pub(crate) fn rows_apart(&mut self, sets: &[u16]) {
        for (word, &set) in self.rows_word.iter_mut().zip(sets) {
            if set != 0 {
                *word = set + 1;
                self.most_rows = self.most_rows.max(set + 1);
            }
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn rows_named_by(&self, rows: u16) -> Option<&NamedBy> {
        let at = self.rows_word.iter().position(|&word| word == rows)?;
        self.named_by.get(at)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn most_rows(&self) -> u16 {
        self.most_rows
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn accounting_for(&self, model: &str, phase: Phase) -> u32 {
        self.holders(model, phase).map_or(0, |(_, index, _)| {
            self.named_by[usize::from(index)].accounting
        })
    }

    /// The profile's sample; `u32::MAX` names every holder and `0` names no row, the decision then
    /// handed the column where its needs declare it.
    pub fn affinity_rows_cap(&self, model: &str, phase: Phase) -> u32 {
        self.holders(model, phase)
            .map_or(0, |(_, index, _)| self.named_by[usize::from(index)].cap)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn affinity_rows_join(&self, model: &str, phase: Phase, rows: usize) -> bool {
        self.holders(model, phase)
            .is_some_and(|(_, index, profile)| {
                let from = self.written_from.get(usize::from(index));
                profile.picker.joined_by_named() && from.is_some_and(|&from| rows >= from)
            })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn profile_reads_affinity(&self, model: &str, phase: Phase) -> bool {
        self.holders(model, phase)
            .is_some_and(|(_, index, _)| self.profile_needs[usize::from(index)].affinity)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn profile_affinity_mask(&self) -> (u64, bool) {
        let all = self.profile_needs.iter().all(|n| n.affinity);
        let mask = self
            .profile_needs
            .iter()
            .enumerate()
            .take(64)
            .fold(0u64, |m, (i, n)| m | (u64::from(n.affinity) << i));
        (mask, all)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn selection_thresholds(&self) -> Arc<[f32]> {
        Arc::clone(&self.selection_thresholds)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn prefill_holders(&self, facts: &RequestFacts<'_>) -> PrefillHolders {
        if !self.needs_for_phase(Phase::Prefill).affinity {
            PrefillHolders::Unnamed
        } else if self.matches_requests() {
            self.asked_prefill_holders(facts)
        } else if self.states_prefill(facts.model) {
            PrefillHolders::Stated
        } else {
            PrefillHolders::Unstated
        }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn states_prefill(&self, model: &str) -> bool {
        self.prefills_read_holders || self.profile_reads_affinity(model, Phase::Prefill)
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn encode_states_prefill(&self, model: &str) -> bool {
        self.states_prefill(model)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn reads_holders_at_prefill(&self, model: &str) -> bool {
        self.every_prefill_reads_holders || self.profile_reads_affinity(model, Phase::Prefill)
    }

    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn prefills_read_holders(&self) -> bool {
        self.prefills_read_holders
    }

    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn every_prefill_reads_holders(&self) -> bool {
        self.every_prefill_reads_holders
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn credits_a_remainder(&self) -> bool {
        self.sent_credits
            .iter()
            .any(|count| count.credits_remainder())
    }

    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn names_by_request(&self, model: &str, phase: Phase) -> bool {
        self.resolve(model, phase).is_none() && self.asked_holders(model, phase).is_some()
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn turns_for(&self, model: &str, phase: Phase) -> HeldAhead {
        if !self.some_hold_ahead {
            return HeldAhead::No;
        }
        match self.resolve(model, phase) {
            Some((entry, index, _)) => {
                let held = self.holds_ahead_of(entry, index, phase);
                held.map_or(HeldAhead::No, HeldAhead::Yes)
            }
            None if self.matches_requests() => HeldAhead::ByRequest,
            None => HeldAhead::No,
        }
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn turns_by(&self, facts: &RequestFacts<'_>) -> Option<bool> {
        if !self.some_hold_ahead {
            return None;
        }
        let (entry, index, _) = self.resolve_of(facts, facts.phase)?;
        self.holds_ahead_of(entry, index, facts.phase)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn holds_ahead_of(&self, entry: &Entry, index: u16, phase: Phase) -> Option<bool> {
        let own = self.holds_ahead_at(index);
        let Some(canary) = entry.canary.as_ref() else {
            return own;
        };
        let next = match phase {
            Phase::Single | Phase::Prefill => canary.profile,
            Phase::Decode => canary.sides()[1],
            Phase::Encode => canary.encode.unwrap_or(index),
        };
        if usize::from(next) >= self.takes_turns.len() {
            return own;
        }
        match (own, self.holds_ahead_at(next)) {
            (None, None) => None,
            (own, next) => Some(own == Some(true) && next == Some(true)),
        }
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn holds_ahead_at(&self, index: u16) -> Option<bool> {
        let at = usize::from(index);
        if self.takes_turns[at] {
            return Some(self.set_turns[at]);
        }
        self.orders_by_rows[at].then_some(false)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn held_by_rows(&self, profile: AloneProfile) -> bool {
        let at = usize::from(profile.0);
        !self.takes_turns[at] && self.orders_by_rows[at]
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn some_hold_a_pair(&self) -> bool {
        self.some_hold_a_pair
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) const fn some_take_turns(&self) -> bool {
        self.some_take_turns
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn some_hold_ahead(&self) -> bool {
        self.some_hold_ahead
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_turns_for(&self, model: &str) -> bool {
        self.some_take_turns
            && match self.pair_entry(model) {
                Some(entry) => self.turns_a_side(entry),
                None => self.asked_pair_turns(model),
            }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    fn turns_a_side(&self, entry: &Entry) -> bool {
        let turns = |index: u16| self.takes_turns.get(usize::from(index)) == Some(&true);
        let next = || entry.canary.as_ref().map(Canary::sides);
        live_sides(&entry.binding).into_iter().any(turns)
            || next().is_some_and(|sides| sides.into_iter().any(turns))
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn asked_pair_turns(&self, model: &str) -> bool {
        let mut takers = self.pair_takers(model);
        takers.any(|entry| self.turns_a_side(entry))
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_held_for(&self, model: &str) -> bool {
        self.some_hold_a_pair
            && match self.pair_entry(model) {
                Some(entry) => self.turns_a_side(entry) || self.orders_a_side(entry),
                None => self.asked_pair_holds(model),
            }
    }

    #[cfg(feature = "in-process")]
    #[inline]
    fn orders_a_side(&self, entry: &Entry) -> bool {
        let by_rows = |sides: [u16; 2]| {
            let side = |(at, index): (usize, u16)| {
                let rows = self.sides_by_rows.get(usize::from(index));
                rows.is_some_and(|rows| rows[at])
            };
            sides.into_iter().enumerate().any(side)
        };
        let next = || entry.canary.as_ref().map(Canary::sides);
        by_rows(live_sides(&entry.binding)) || next().is_some_and(by_rows)
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn asked_pair_holds(&self, model: &str) -> bool {
        let mut takers = self.pair_takers(model);
        takers.any(|entry| self.turns_a_side(entry) || self.orders_a_side(entry))
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn pair_sides_turn_a_set(&self, model: &str) -> [bool; 2] {
        let turns = |index: u16| self.set_turns.get(usize::from(index)) == Some(&true);
        let said = self.pair_takers(model).map(|entry| {
            let own = live_sides(&entry.binding).map(turns);
            entry.canary.as_ref().map_or(own, |canary| {
                let next = canary.sides().map(turns);
                [own[0] && next[0], own[1] && next[1]]
            })
        });
        let every = said.reduce(|every, one| [every[0] && one[0], every[1] && one[1]]);
        every.unwrap_or([false; 2])
    }

    #[cfg_attr(
        not(any(test, feature = "in-process")),
        expect(
            dead_code,
            reason = "The engine in process alone asks a holder's test before it names the holder."
        )
    )]
    pub(crate) fn keeps_for<'a>(
        &'a self,
        by_request: bool,
        model: &str,
        phase: Phase,
        facts: &'a RequestFacts<'a>,
        cx: &'a Constraints<'a>,
    ) -> Option<RowTest<'a>> {
        if by_request && self.most_rows > 1 {
            return self.keeps_at(self.resolve_of(facts, phase)?.1, facts, cx);
        }
        let (_, index, _) = self.holders(model, phase)?;
        self.keeps_at(index, facts, cx)
    }

    fn keeps_at<'a>(
        &'a self,
        index: u16,
        facts: &'a RequestFacts<'a>,
        cx: &'a Constraints<'a>,
    ) -> Option<RowTest<'a>> {
        if self.marks.get(usize::from(index))?.keyed() {
            return None;
        }
        self.row_test_at(index, facts, cx)
    }

    fn row_test_at<'a>(
        &'a self,
        index: u16,
        facts: &'a RequestFacts<'a>,
        cx: &'a Constraints<'a>,
    ) -> Option<RowTest<'a>> {
        let at = usize::from(index);
        let planned = self.planned(index)?;
        let tests = match self.named_by.get(at)?.held {
            Held::Unasked => return None,
            Held::Folded(tests) => Some(tests),
            Held::Called => None,
        };
        Some(RowTest {
            tests: tests.map(|tests| tests.asked(facts, cx)),
            masked: tests.is_some_and(|tests| tests.masked(cx)),
            planned,
            facts,
            cx,
        })
    }

    fn resolve(&self, model: &str, phase: Phase) -> Option<(&Entry, u16, &Profile)> {
        let entry = self.entry(model, phase)?;
        let index = profile_index(&entry.binding, phase)?;
        let profile = self.profiles.get(usize::from(index))?;
        Some((entry, index, profile))
    }

    #[inline]
    fn holders(&self, model: &str, phase: Phase) -> Option<(&Entry, u16, &Profile)> {
        let of_its_binding = || {
            let entry = self.entry(model, phase)?;
            let index = holders_index(entry, phase)?;
            let profile: &Profile = self.profiles.get(usize::from(index))?;
            Some((entry, index, profile))
        };
        of_its_binding().or_else(|| self.asked_holders(model, phase))
    }

    /// Decides a request by one profile over `candidates`, under the `single` plan or for an encode
    /// item of the `epd` plan; a `single` binding's sessions rule places a keyed request first.
    /// In-crate callers carrying `cx.hard_excluded` enter through `decide_hard` instead.
    pub fn decide(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        debug_assert!(
            !cx.has_hard_exclusions(),
            "in-crate callers with hard_excluded must enter through decide_hard"
        );
        self.decide_as::<false, OWN, false>(facts, pool, candidates, cx, scratch)
    }

    /// Same as [`Self::decide`] when `cx.hard_excluded` may be populated.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn decide_hard(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false, OWN, true>(facts, pool, candidates, cx, scratch)
    }

    /// A host that shadows a request decides it through this entry, each time it decides it.
    pub fn decide_keeping(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        scratch.sessions_found.forget();
        self.decide_as::<true, OWN, true>(facts, pool, candidates, cx, scratch)
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn asks_standing(&self, rows: usize) -> bool {
        (self.written_least..DRAW_FROM).contains(&rows)
    }

    #[inline(never)]
    fn within_sample(&self, at: usize, facts: &RequestFacts<'_>) -> bool {
        let sample = self.profile_needs[at].sample as usize;
        let named = facts.named.as_ref();
        named.is_some_and(|named| named.holders.len().max(named.warming.len()) <= sample)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn drawn_for(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<Drawn> {
        self.drawn_as::<false>(facts, pool, rows)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn drawn_or_again(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<Drawn> {
        self.drawn_as::<false>(facts, pool, rows)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn asks_a_retry(&self, rows: usize) -> bool {
        !self.asks_standing(rows) && rows >= self.written_least
    }

    #[cfg(feature = "in-process")]
    fn turns_at_rest(&self, at: usize) -> bool {
        self.set_turns[at]
            && self.profiles[at].scorers.is_empty()
            && self.row_tests[at].is_some_and(|tests| {
                tests.tests_tried() && tests.health_or(RowTests::held_by_a_pass(Phase::Single))
            })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn retries_alone(&self, position: u16) -> Option<bool> {
        let at = usize::from(position);
        let own = self.own_picker(position)?;
        if own == OwnPicker::Turns || !self.profiles.get(at)?.scorers.is_empty() {
            return None;
        }
        let tests = (*self.row_tests.get(at)?)?;
        tests
            .health_or(RowTests::held_by_a_pass(Phase::Single))
            .then(|| tests.tests_tried())
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn some_retry_alone(&self) -> bool {
        (0..self.profiles.len())
            .filter_map(|at| u16::try_from(at).ok())
            .any(|at| self.retries_alone(at).is_some())
    }

    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn every_retry_turns(&self) -> bool {
        self.every_retry_turns
    }

    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    pub(crate) fn drawn_retried(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> RetryDraw {
        let Some(drawn) = self.drawn_as::<false>(facts, pool, usize::MAX) else {
            return RetryDraw::Draws(None);
        };
        let at = usize::from(drawn.index);
        if !drawn.claims && self.set_turns[at] {
            return RetryDraw::Turns(drawn);
        }
        let sized = rows >= self.written_from.get(at).copied().unwrap_or(usize::MAX);
        RetryDraw::Draws(sized.then_some(drawn))
    }

    /// Call only over a list that rests: it reads no worker state, veto, exclusion or places.
    #[cfg(feature = "in-process")]
    pub(crate) fn decide_turned(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        unread: bool,
    ) -> Option<Decision> {
        turn_at_rest(self, drawn.index, facts, pool, fixed, unread)
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn drawn_as<const ASKED: bool>(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<Drawn> {
        if rows < self.written_least || !facts.affinity.is_empty() {
            return None;
        }
        let (entry, index, _) = self.resolve_lent(facts)?;
        let at = usize::from(index);
        if rows < self.written_from.get(at).copied().unwrap_or(usize::MAX) {
            return None;
        }
        let marks = self.marks[at];
        let binding = &entry.binding;
        let keyed = binding.sessions.is_some()
            && binding.plan == Plan::Single
            && !facts.session_key.is_none();
        let encode = matches!(
            (binding.plan, facts.phase),
            (Plan::Epd { .. }, Phase::Encode)
        );
        if !marks.asks_nothing_first() || encode {
            return None;
        }
        if marks.first() & (Marks::ENGINES | Marks::OWNS) != 0 && !pool.engines.is_empty() {
            return None;
        }
        let ahead = marks.ahead();
        let draws = ahead == Marks::DRAWS_FIRST
            || (facts.named.is_some() && ahead & Marks::JOINED != 0)
            || (ahead & Marks::EVERY_HOLDER != 0 && self.within_sample(at, facts));
        if !draws {
            return None;
        }
        if keyed
            && !(marks.turns()
                && entry.placing == Assignment::Delegate
                && self.row_tests[at].is_some())
        {
            return None;
        }
        if ASKED
            && entry
                .canary
                .as_ref()
                .is_some_and(|canary| canary.takes(facts))
        {
            return None;
        }
        Some(Drawn {
            index,
            vetoed: entry.vetoed,
            claims: keyed,
        })
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn folds(&self, drawn: Drawn) -> bool {
        self.row_tests[usize::from(drawn.index)].is_some()
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn draws_size(&self, drawn: Drawn, rows: usize) -> bool {
        rows >= self
            .written_from
            .get(usize::from(drawn.index))
            .copied()
            .unwrap_or(usize::MAX)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn can_draw_hard_places(
        &self,
        drawn: Drawn,
        pool_len: usize,
        cx: &Constraints<'_>,
    ) -> bool {
        let at = usize::from(drawn.index);
        let Some(places) = cx
            .places
            .map(|p| valid_places(pool_len, p))
            .filter(|p| !p.is_empty())
        else {
            return false;
        };
        if self.set_turns[at] {
            return true;
        }
        let name = self.profiles[at].picker.name();
        name == "random"
            || name == PICKS_IN_ORDER
            || (places.len() >= 2 && DRAWS_TWO.contains(&name))
    }

    #[cfg(all(test, feature = "in-process"))]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs, and the host's two halves of a row: the fixed rows, the buffer and the write"
    )]
    pub(crate) fn decide_drawn<const AGAIN: bool>(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_drawn_with::<AGAIN>(
            drawn,
            facts,
            pool,
            fixed,
            rows,
            write,
            &mut || {},
            cx,
            scratch,
        )
    }

    /// The host asks it of no request held to places; it asks `decide` for those, as a debug build
    /// asserts.
    #[cfg(feature = "in-process")]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs, and the host's two halves of a row: the fixed rows, the buffer and the write"
    )]
    pub(crate) fn decide_drawn_with<const AGAIN: bool>(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        on_fallback: &mut dyn FnMut(),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_drawn_inner::<AGAIN>(
            drawn,
            facts,
            pool,
            fixed,
            rows,
            write,
            on_fallback,
            cx,
            scratch,
            &[],
        )
    }

    #[cfg(feature = "in-process")]
    #[expect(
        clippy::too_many_arguments,
        reason = "shared drawn decision body carrying optional soft-excluded pin positions"
    )]
    fn decide_drawn_inner<const AGAIN: bool>(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        on_fallback: &mut dyn FnMut(),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
        defer_turns_for: &[u32],
    ) -> Decision {
        #[cfg(debug_assertions)]
        {
            scratch.kept_last = false;
        }
        scratch.single.reset_exclusions();
        let run = if drawn.claims {
            run_drawn_written::<AGAIN, true>
        } else {
            run_drawn_written::<AGAIN, false>
        };
        run(
            self,
            drawn.index,
            drawn.vetoed,
            facts,
            pool,
            fixed,
            rows,
            write,
            on_fallback,
            cx,
            &mut scratch.single,
            defer_turns_for,
        )
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn pick_drawn(
        &self,
        profile: AloneProfile,
        facts: &mut RequestFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: impl FnMut(&Candidate, &mut Candidate),
        scratch: &mut Scratch,
    ) -> Option<Target> {
        pick_drawn_written(
            self,
            profile.0,
            facts,
            fixed,
            rows,
            write,
            &mut scratch.single,
        )
    }

    #[cfg(feature = "in-process")]
    #[expect(
        clippy::too_many_arguments,
        reason = "one pick's inputs, and the host's two halves of a row: the fixed rows, the buffer and the write"
    )]
    pub(crate) fn pick_drawn_admitted(
        &self,
        profile: AloneProfile,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate) -> bool,
        scratch: &mut Scratch,
    ) -> Option<Target> {
        pick_drawn_admitted(
            self,
            profile.0,
            facts,
            pool,
            fixed,
            rows,
            write,
            &mut scratch.single,
        )
    }

    #[cfg(all(test, feature = "in-process"))]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs, and the host's two halves of a row, as decide_drawn takes them"
    )]
    pub(crate) fn decide_claimed(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        self.decide_claimed_with(
            drawn,
            facts,
            pool,
            fixed,
            rows,
            write,
            &mut || {},
            cx,
            scratch,
        )
    }

    #[cfg(feature = "in-process")]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "one decision's inputs, and the host's two halves of a row, as decide_drawn_with takes them"
    )]
    pub(crate) fn decide_claimed_with(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        on_fallback: &mut dyn FnMut(),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        use std::sync::atomic::Ordering;

        let (word, tests) = (
            pool.word?,
            self.row_tests[usize::from(drawn.index)]?.with_healthy(),
        );
        if facts.attempt != 0 || !facts.tried.is_empty() || places::stated(cx) {
            return None;
        }
        let (entry, ..) = self.resolve_of(facts, facts.phase)?;
        let rule = entry.binding.sessions.as_ref()?;
        let key = facts.session();
        let free = [WorkerId(0); 2];
        if self.sessions.pins_at(key, facts.now_micros) != free {
            return None;
        }
        let keeps = |row: &Candidate| {
            tests.keeps(facts, row, cx) && !(tests.masked(cx) && cx.masks(row.position))
        };
        let place = word.load(Ordering::Relaxed) as usize % fixed.len().max(1);
        let (head, row) = (fixed.get(place)?, rows.get_mut(place)?);
        write(head, row);
        let turned = *row;
        if !keeps(&turned) {
            return None;
        }
        let pins = self.sessions.lookup(key, facts.now_micros, rule);
        if pins != free {
            return None;
        }
        let mut once = |fixed: &Candidate, row: &mut Candidate| {
            if fixed.position == head.position {
                *row = turned;
            } else {
                write(fixed, row);
            }
        };
        let mut decision = self.decide_drawn_with::<false>(
            drawn,
            facts,
            pool,
            fixed,
            rows,
            &mut once,
            on_fallback,
            cx,
            scratch,
        );
        let Decision::Pick(pick) = &mut decision else {
            if rule.ttl_micros.is_none() {
                self.sessions.unplaced(key, pins, facts.now_micros);
            }
            return Some(decision);
        };
        let first = pick.targets.first().map(|target| target.id);
        let (Some(first), LiftedVeto::None) = (first, pick.trace.lifted) else {
            return Some(decision);
        };
        pick.session_verdict = SessionVerdict::Pinned;
        match self
            .sessions
            .claim(key, pins, first, facts.now_micros, rule)
        {
            Claim::Made(id) => pick.session_verdict = SessionVerdict::Claimed(id),
            Claim::NoRoom => pick.session_verdict = SessionVerdict::None,
            Claim::Standing(owner, _) => {
                let single = &scratch.single;
                let stands = if pick.trace.drew_first() {
                    let of_owner = fixed.iter().filter(|head| head.id == owner);
                    of_owner
                        .filter_map(|head| {
                            let row = rows.get_mut(head.position as usize)?;
                            if !single.keeps(head.position) {
                                once(head, row);
                            }
                            Some(*row)
                        })
                        .find(keeps)
                } else {
                    single.first_kept(|row| {
                        let row = rows[row as usize];
                        (row.id == owner).then_some(row)
                    })
                };
                if let Some(row) = stands {
                    if Self::at_cap(rule, &row) {
                        return None;
                    }
                    if owner != first {
                        pick.targets.lead(Target {
                            position: row.position,
                            id: row.id,
                            dp_rank: row.dp_rank,
                            pair: None,
                        });
                    }
                    Self::drop_alternates_at_cap(rule, rows, &mut pick.targets);
                }
            }
        }
        Some(decision)
    }

    /// O(1) session-aware hard-exclusion draw preserving implicit `Healthy`, gateway stall masks,
    /// live pin reuse, cap bailout, and replacement claiming without scanning the whole pool.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors decide_claimed_with plus the unique worker-id index for O(1) pin lookup"
    )]
    pub(crate) fn decide_claimed_hard_with<const AGAIN: bool>(
        &self,
        drawn: Drawn,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        places: &FxHashMap<WorkerId, u32>,
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        on_fallback: &mut dyn FnMut(),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> HardClaimOutcome {
        use super::view::contains_sorted_u32;

        let Some(hard) = cx.hard_excluded else {
            return HardClaimOutcome::ScanPool;
        };
        let at = usize::from(drawn.index);
        let Some(tests) = self.row_tests[at].map(RowTests::with_healthy) else {
            return HardClaimOutcome::ScanPool;
        };
        if self.marks[at].session_affinity() {
            return HardClaimOutcome::ScanPool;
        }
        if cx.places.is_some() && !self.can_draw_hard_places(drawn, fixed.len(), cx) {
            return HardClaimOutcome::ScanPool;
        }
        let Some((entry, ..)) = self.resolve_lent(facts) else {
            return HardClaimOutcome::ScanPool;
        };
        let Some(rule) = entry.binding.sessions.as_ref() else {
            return HardClaimOutcome::ScanPool;
        };
        let key = facts.session();
        let allowed_places = cx.places.map(|p| valid_places(fixed.len(), p));
        let row_admitted = |head: &Candidate| {
            allowed_places.is_none_or(|p| contains_sorted_u32(p, head.position))
                && hard.admits(head.position, head.engine)
        };
        let row_kept = |row: &Candidate| {
            row_admitted(row) && tests.keeps(facts, row, cx) && !cx.masks(row.position)
        };
        let pinned_pick = |c: Candidate, survivors: Survivors| {
            let mut targets = Targets::new();
            targets.push(Target {
                position: c.position,
                id: c.id,
                dp_rank: c.dp_rank,
                pair: None,
            });
            targets.by_rule(rule.rule_placed);
            let mut trace = Trace {
                profile: drawn.index,
                survivors,
                seed: facts.seed,
                generation: pool.generation,
                ..Trace::default()
            };
            trace.top[0] = (c.id, 1.0);
            trace.top_len = 1;
            Decision::Pick(Pick {
                targets,
                trace,
                session_verdict: SessionVerdict::Pinned,
            })
        };

        let peek_pins = self.sessions.pins_at(key, facts.now_micros);
        let mut cached_pins: [Option<(u32, Candidate)>; 2] = [None; 2];
        let mut cached_len = 0usize;
        let mut eligible_pin: Option<Candidate> = None;
        for pin in peek_pins {
            if pin == WorkerId(0) {
                continue;
            }
            let Some(&pos) = places.get(&pin) else {
                continue;
            };
            let Some(head) = fixed.get(pos as usize) else {
                continue;
            };
            if !row_admitted(head) || cx.masks(pos) {
                continue;
            }
            let Some(row) = rows.get_mut(pos as usize) else {
                return HardClaimOutcome::ScanPool;
            };
            write(head, row);
            let saved = *row;
            if cached_len < cached_pins.len() {
                cached_pins[cached_len] = Some((pos, saved));
                cached_len += 1;
            }
            if row_kept(&saved) {
                if Self::at_cap(rule, &saved) {
                    return HardClaimOutcome::ScanPool;
                }
                eligible_pin = Some(saved);
                break;
            }
        }
        if let Some(c) = eligible_pin {
            let pins = self.sessions.lookup(key, facts.now_micros, rule);
            if pins != peek_pins {
                if rule.ttl_micros.is_none() && pins == [WorkerId(0); 2] {
                    self.sessions.unplaced(key, pins, facts.now_micros);
                }
                return HardClaimOutcome::ScanPool;
            }
            return HardClaimOutcome::Decided(pinned_pick(c, Survivors::NOT_COUNTED));
        }
        let mut defer_pins = [0u32; 2];
        let mut defer_len = 0usize;
        for (pos, _) in cached_pins[..cached_len].iter().flatten() {
            defer_pins[defer_len] = *pos;
            defer_len += 1;
        }

        let mut once = |head: &Candidate, row: &mut Candidate| {
            if let Some((_, saved)) = cached_pins[..cached_len]
                .iter()
                .flatten()
                .find(|(p, _)| *p == head.position)
            {
                *row = *saved;
            } else {
                write(head, row);
            }
        };
        let mut decision = self.decide_drawn_inner::<AGAIN>(
            drawn,
            facts,
            pool,
            fixed,
            rows,
            &mut once,
            on_fallback,
            cx,
            scratch,
            &defer_pins[..defer_len],
        );
        let Decision::Pick(pick) = &mut decision else {
            return HardClaimOutcome::Decided(decision);
        };
        if pick.trace.lifted != LiftedVeto::None {
            return HardClaimOutcome::ReuseRows {
                reported: scratch.single.fallback_reported,
            };
        }
        let drew_first = pick.trace.drew_first();
        // `run_whole_hard_turns` preserves ascending `buf.kept`, while custom pickers may permute
        // it in `narrow`; resolve via `places` and `keeps_row` before reading live rows.
        let kept_sorted = self.set_turns[at];
        let kept_by_id = |buf: &Buffers, rows: &[Candidate], id: WorkerId| -> Option<Candidate> {
            let &pos = places.get(&id)?;
            buf.keeps_row(pos, rows.len(), kept_sorted)
                .then(|| rows.get(pos as usize).copied())
                .flatten()
        };
        if !drew_first {
            let restored_pin = peek_pins
                .iter()
                .filter(|p| **p != WorkerId(0))
                .find_map(|&p| kept_by_id(&scratch.single, rows, p));
            if let Some(c) = restored_pin {
                if Self::at_cap(rule, &c) {
                    return HardClaimOutcome::ReuseRows {
                        reported: scratch.single.fallback_reported,
                    };
                }
                let pins = self.sessions.lookup(key, facts.now_micros, rule);
                if pins != peek_pins {
                    if rule.ttl_micros.is_none() && pins == [WorkerId(0); 2] {
                        self.sessions.unplaced(key, pins, facts.now_micros);
                    }
                    return HardClaimOutcome::ReuseRows {
                        reported: scratch.single.fallback_reported,
                    };
                }
                return HardClaimOutcome::Decided(pinned_pick(c, scratch.single.survivors()));
            }
        }
        let bail = if drew_first {
            HardClaimOutcome::ScanPool
        } else {
            HardClaimOutcome::ReuseRows {
                reported: scratch.single.fallback_reported,
            }
        };
        let Some(&first_target) = pick.targets.first() else {
            return bail;
        };
        let pins = self.sessions.lookup(key, facts.now_micros, rule);
        if pins != peek_pins {
            if rule.ttl_micros.is_none() && pins == [WorkerId(0); 2] {
                self.sessions.unplaced(key, pins, facts.now_micros);
            }
            return bail;
        }
        let first = first_target.id;
        pick.session_verdict = SessionVerdict::Pinned;
        match self
            .sessions
            .claim(key, pins, first, facts.now_micros, rule)
        {
            Claim::Made(id) => pick.session_verdict = SessionVerdict::Claimed(id),
            Claim::NoRoom => pick.session_verdict = SessionVerdict::None,
            Claim::Standing(owner, _) => {
                let stands = if drew_first {
                    places.get(&owner).and_then(|&pos| {
                        let head = fixed.get(pos as usize)?;
                        if !row_admitted(head) {
                            return None;
                        }
                        let row = rows.get_mut(pos as usize)?;
                        if !scratch.single.keeps(pos) {
                            once(head, row);
                        }
                        let saved = *row;
                        row_kept(&saved).then_some(saved)
                    })
                } else {
                    kept_by_id(&scratch.single, rows, owner)
                };
                if let Some(saved) = stands {
                    if Self::at_cap(rule, &saved) {
                        return bail;
                    }
                    if owner != first {
                        pick.targets.lead(Target {
                            position: saved.position,
                            id: saved.id,
                            dp_rank: saved.dp_rank,
                            pair: None,
                        });
                    }
                    Self::drop_alternates_at_cap(rule, rows, &mut pick.targets);
                }
            }
        }
        HardClaimOutcome::Decided(decision)
    }

    /// Mirrors `drawn_as` and the draw arms of `decide_as` and `shadow_as`: they change together. A
    /// rotation profile declines a retry, which keeps the whole-write path.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn profile_draws(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
        unnamed: bool,
        hard: bool,
    ) -> bool {
        let at = usize::from(index);
        if rows < self.written_from.get(at).copied().unwrap_or(usize::MAX) {
            return false;
        }
        let marks = self.marks[at];
        if !marks.asks_nothing_first()
            || (marks.first() & (Marks::ENGINES | Marks::OWNS) != 0 && !pool.engines.is_empty())
            || ((facts.attempt != 0 || !facts.tried.is_empty())
                && (marks.turns() || self.set_turns[at])
                && !(hard && self.set_turns[at]))
        {
            return false;
        }
        let ahead = marks.ahead();
        ahead == Marks::DRAWS_FIRST
            || (!unnamed && facts.named.is_some() && ahead & Marks::JOINED != 0)
            || (!unnamed && ahead & Marks::EVERY_HOLDER != 0 && self.within_sample(at, facts))
    }

    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn drawn_for_shadow(
        &self,
        binding: u32,
        unnamed: bool,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<ShadowDrawn> {
        if rows < DRAW_FROM || !facts.affinity.is_empty() {
            return None;
        }
        let (entry, live_index, _) = self.resolve_lent(facts)?;
        let at = binding as usize;
        let (shadow_entry, &(placing, shadow_vetoed)) =
            self.bindings.get(at).zip(self.shadow_rules.get(at))?;
        if !std::ptr::eq(entry, shadow_entry) {
            return None;
        }
        placing?;
        let shadow_index = entry.binding.shadow?;
        let b = &entry.binding;
        if (b.sessions.is_some() && !facts.session_key.is_none())
            || matches!((b.plan, facts.phase), (Plan::Epd { .. }, Phase::Encode))
            || !self.profile_draws(live_index, facts, pool, rows, false, false)
            || !self.profile_draws(shadow_index, facts, pool, rows, unnamed, false)
        {
            return None;
        }
        Some(ShadowDrawn {
            live: Drawn {
                index: live_index,
                vetoed: entry.vetoed,
                claims: false,
            },
            shadow: Drawn {
                index: shadow_index,
                vetoed: shadow_vetoed,
                claims: false,
            },
        })
    }

    #[cfg(feature = "in-process")]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "one shadow draw's inputs, as decide_drawn_with takes them"
    )]
    pub(crate) fn shadow_drawn(
        &self,
        drawn: ShadowDrawn,
        all_written: bool,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        on_fallback: &mut dyn FnMut(),
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let unlent = self.unlent(
            drawn.shadow.index,
            std::slice::from_ref(&drawn.live.index),
            facts,
        );
        let facts = unlent.as_ref().unwrap_or(facts);
        if all_written {
            let pool = &PoolFacts {
                word: None,
                reported: scratch.single.fallback_reported,
                ..*pool
            };
            let set = Set {
                candidates: rows,
                class: None,
                partnered: None,
                fold: None,
                encode: false,
                healthy: false,
                vetoed: drawn.shadow.vetoed,
            };
            return run_drawn(
                self,
                drawn.shadow.index,
                facts,
                pool,
                set,
                cx,
                &mut scratch.single,
            );
        }
        let pool = &PoolFacts {
            word: None,
            ..*pool
        };
        #[cfg(debug_assertions)]
        KEEP_DRAWN_ROWS.with(|keep| keep.set(true));
        run_drawn_written::<false, false>(
            self,
            drawn.shadow.index,
            drawn.shadow.vetoed,
            facts,
            pool,
            fixed,
            rows,
            write,
            on_fallback,
            cx,
            &mut scratch.single,
            &[],
        )
    }

    #[inline(always)]
    fn decide_as<const KEEPS: bool, const CANARY: u8, const HARD: bool>(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        #[cfg(debug_assertions)]
        {
            scratch.kept_last = KEEPS;
        }
        scratch.single.reset_exclusions();
        let bare = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        debug_assert_indexed(candidates);
        debug_assert_cells(facts.signal_cells, candidates);
        debug_assert_named(facts, candidates);
        if !column_fits(facts.affinity, candidates) {
            return shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, bare);
        }
        let found = if KEEPS && CANARY == ASKED {
            self.resolve_placed_of(facts, facts.phase)
        } else {
            let found = self.resolve_lent(facts);
            found.map(|(entry, index, profile)| (None, entry, index, profile))
        };
        let Some((at, entry, index, profile)) = found else {
            return shed(ShedReason::PolicyDeclined, BINDING, bare);
        };
        binding_labels::debug_assert_held(entry.labels, candidates, cx);
        let Entry {
            binding,
            holders_by: _,
            sides: _,
            glob: _,
            covered: _,
            placing,
            vetoed,
            sides_placed: _,
            #[cfg(feature = "in-process")]
                pair_drawn: _,
            override_allowed: _,
            labels: _,
            #[cfg(feature = "in-process")]
                stands: _,
            canary,
        } = entry;
        let second = match CANARY {
            OWN => None,
            TAKEN => canary.as_ref(),
            _ => {
                let taken = canary.as_ref().filter(|canary| canary.takes(facts));
                #[cfg(feature = "in-process")]
                if taken.is_some() {
                    scratch.first_alone(false);
                }
                if KEEPS && taken.is_none() {
                    scratch.found = at;
                }
                taken
            }
        };
        let second = second.and_then(|canary| Some((canary, self.profiles.get(canary.at())?)));
        let unnamed;
        let (index, profile, placing, facts) = match second {
            Some((canary, profile)) if canary.unnamed => {
                let named = None;
                unnamed = RequestFacts { named, ..*facts };
                (canary.profile, &**profile, &canary.placing, &unnamed)
            }
            Some((canary, profile)) => (canary.profile, &**profile, &canary.placing, facts),
            None => (index, profile, placing, facts),
        };
        let set = Set {
            candidates,
            class: None,
            partnered: None,
            fold: None,
            encode: false,
            healthy: false,
            vetoed: *vetoed,
        };
        let marks = self.marks[usize::from(index)];
        let placed = || {
            marks.by_assignment()
                && binding.plan == Plan::Single
                && (binding.sessions.is_none() || facts.session_key.is_none())
        };
        let unwritten = || !cx.stalled.is_empty();
        let _opened = if marks.asks_nothing_first() {
            None
        } else if marks.opens_first() {
            if unwritten() {
                return rows_not_written(bare, index);
            }
            let opened = profile.open(facts, candidates, pool);
            if placed() {
                return self
                    .assign::<true>(profile, index, *placing, facts, pool, set, cx, scratch);
            }
            Some(opened)
        } else if marks.by_assignment() {
            if placed() {
                return self
                    .assign::<true>(profile, index, *placing, facts, pool, set, cx, scratch);
            }
            None
        } else if marks.session_affinity() {
            if !facts.session_key.is_none() {
                return self.decide_with_session_affinity::<KEEPS>(
                    binding, index, profile, *placing, facts, pool, set, cx, scratch,
                );
            }
            if marks.scoped() && unwritten() {
                return rows_not_written(bare, index);
            }
            marks
                .scoped()
                .then(|| profile.open(facts, candidates, pool))
        } else {
            if marks.keyed_scope() && unwritten() {
                return rows_not_written(bare, index);
            }
            let opened = marks
                .keyed_scope()
                .then(|| profile.open(facts, candidates, pool));
            if vetoed::keeps_its_key(binding, *placing, *vetoed, facts)
                && vetoed::regular(candidates, cx)
            {
                let rule = binding.sessions.as_ref();
                return self.keep::<KEEPS>(profile, index, rule, facts, pool, set, cx, scratch);
            }
            opened
        };
        if let Some(rule) = binding.sessions {
            if binding.plan == Plan::Single && !facts.session_key.is_none() {
                return self.decide_session::<false, KEEPS>(
                    profile, index, &rule, *placing, facts, pool, set, cx, scratch,
                );
            }
        }
        let buf = &mut scratch.single;
        if matches!(
            (binding.plan, facts.phase),
            (Plan::Epd { .. }, Phase::Encode)
        ) {
            return run_encode(self.planned_at(index), index, facts, pool, set, cx, buf);
        }
        let first = marks.first();
        if first != 0 {
            if first & (Marks::ENGINES | Marks::OWNS) != 0 && !pool.engines.is_empty() {
                if marks.engines() {
                    return run_engines(self, index, facts, pool, set, cx, buf);
                }
                if marks.owns() && facts.ring_key() != 0 {
                    let owned = run_owned(self, index, facts, pool, candidates, cx, buf);
                    if let Some(decision) = owned {
                        return decision;
                    }
                }
            }
            let ahead = marks.ahead();
            if ahead != 0 && candidates.len() >= DRAW_FROM {
                if ahead == Marks::DRAWS_FIRST {
                    let sample = self.profile_needs[usize::from(index)].sample as usize;
                    if candidates.len() > sample.saturating_mul(2) {
                        return run_drawn(self, index, facts, pool, set, cx, buf);
                    }
                }
                if facts.named.is_some() && ahead & Marks::JOINED != 0 {
                    return run_drawn(self, index, facts, pool, set, cx, buf);
                }
                if ahead & Marks::EVERY_HOLDER != 0 && self.within_sample(usize::from(index), facts)
                {
                    return run_drawn(self, index, facts, pool, set, cx, buf);
                }
                if marks.ranked() && pool.reported {
                    return run_ranked(self, index, facts, pool, set, cx, buf);
                }
            }
            if marks.turns() && pool.word.is_some() {
                return run_drawn(self, index, facts, pool, set, cx, buf);
            }
        }
        run_whole_for_caller::<HARD>(self, index, facts, pool, set, cx, buf)
    }

    /// Make the live decision through [`Self::decide_keeping`] and hand this call its scratch
    /// before the scratch decides again; a debug build stops where the scratch holds this request's
    /// reading behind a plain decision.
    pub fn shadow(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        self.shadow_as::<false, false>(facts, pool, candidates, cx, scratch)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn shadow_kept(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        self.shadow_as::<false, true>(facts, pool, candidates, cx, scratch)
    }

    #[cfg(feature = "in-process")]
    pub(crate) fn shadow_found(&self, scratch: &Scratch) -> Option<(u32, ShadowRows)> {
        self.shadow_at(scratch.found?)
    }

    #[inline(always)]
    fn shadow_as<const OPEN: bool, const FOUND: bool>(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        let (model, phase) = (facts.model, facts.phase);
        if !OPEN {
            scratch.single.reset_exclusions();
        }
        let binding_and_rules = |at: usize| self.bindings.get(at).zip(self.shadow_rules.get(at));
        let (entry, &(placing, vetoed)) = match &self.by_model {
            _ if FOUND => binding_and_rules(scratch.found? as usize)?,
            Some(by_model) => binding_and_rules(by_model.find(&self.bindings, model, phase)?)?,
            None => {
                let mut bound = self.bindings.iter().zip(&self.shadow_rules);
                bound.find(|(entry, _)| entry.takes(model, phase))?
            }
        };
        let placing = placing?;
        let index = entry.binding.shadow?;
        let profile = &self.profiles[usize::from(index)];
        let marks = self.marks[usize::from(index)];
        debug_assert_indexed(candidates);
        debug_assert_cells(facts.signal_cells, candidates);
        debug_assert_named(facts, candidates);
        if !column_fits(facts.affinity, candidates) {
            let trace = Trace {
                seed: facts.seed,
                generation: pool.generation,
                ..Trace::default()
            };
            return Some(shed(ShedReason::PolicyDeclined, AFFINITY_COLUMN, trace));
        }
        let live = profile_index(&entry.binding, facts.phase);
        let unlent = self.unlent(index, live.as_slice(), facts);
        let facts = unlent.as_ref().unwrap_or(facts);
        let pool = &PoolFacts {
            word: None,
            ..*pool
        };
        let set = Set {
            candidates,
            class: None,
            partnered: None,
            fold: None,
            encode: false,
            healthy: false,
            vetoed,
        };
        let binding = &entry.binding;
        let keyed = !facts.session_key.is_none();
        let rule = binding.sessions.as_ref().filter(|_| keyed);
        if marks.opens_or_assigns() {
            if !OPEN && marks.scoped() {
                return self.shadow_shown::<FOUND>(index, facts, pool, candidates, cx, scratch);
            }
            if (!OPEN || marks.by_assignment()) && rule.is_none() {
                return Some(
                    self.assign::<true>(profile, index, placing, facts, pool, set, cx, scratch),
                );
            }
        }
        if marks.keyed()
            && vetoed::keeps_its_key(binding, placing, vetoed, facts)
            && vetoed::regular(candidates, cx)
        {
            return Some(match rule {
                Some(rule) => self.decide_with_session::<true, false, false, false>(
                    profile,
                    index,
                    rule,
                    placing,
                    facts,
                    pool,
                    set,
                    pool.places,
                    cx,
                    None,
                    scratch,
                ),
                None => self.keep::<false>(profile, index, None, facts, pool, set, cx, scratch),
            });
        }
        if let Some(rule) = rule {
            return Some(self.decide_with_session::<false, false, false, false>(
                profile,
                index,
                rule,
                placing,
                facts,
                pool,
                set,
                pool.places,
                cx,
                None,
                scratch,
            ));
        }
        if marks.session_affinity() && keyed {
            return Some(self.shadow_session_affinity(index, facts, pool, set, cx, scratch));
        }
        let buf = &mut scratch.single;
        if !pool.engines.is_empty() {
            if marks.engines() {
                return Some(run_engines(self, index, facts, pool, set, cx, buf));
            }
            if marks.owns() && facts.ring_key() != 0 {
                if let Some(decision) = run_owned(self, index, facts, pool, candidates, cx, buf) {
                    return Some(decision);
                }
            }
        }
        let ahead = marks.ahead();
        if ahead != 0 && candidates.len() >= DRAW_FROM {
            let sample = self.profile_needs[usize::from(index)].sample as usize;
            if (ahead == Marks::DRAWS_FIRST && candidates.len() > sample.saturating_mul(2))
                || (facts.named.is_some() && ahead & Marks::JOINED != 0)
                || (ahead & Marks::EVERY_HOLDER != 0
                    && self.within_sample(usize::from(index), facts))
            {
                return Some(run_drawn(self, index, facts, pool, set, cx, buf));
            }
            if marks.ranked() && pool.reported {
                return Some(run_ranked(self, index, facts, pool, set, cx, buf));
            }
        }
        Some(run_whole_for_caller::<true>(
            self, index, facts, pool, set, cx, buf,
        ))
    }

    #[cold]
    #[inline(never)]
    fn shadow_shown<const FOUND: bool>(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Option<Decision> {
        let bare = Trace {
            seed: facts.seed,
            generation: pool.generation,
            ..Trace::default()
        };
        if !cx.stalled.is_empty() {
            return Some(rows_not_written(bare, index));
        }
        let Some(left) = self.left_past_frames(index, facts) else {
            let trace = Trace {
                profile: index,
                ..bare
            };
            return Some(shed(ShedReason::PolicyDeclined, SHADOW_FRAMES, trace));
        };
        let facts = &RequestFacts {
            budget_micros: left,
            ..*facts
        };
        // The mark is made first, so it drops last: it stands while the
        // scopes close, on an unwinding path too.
        let _run = ShadowRun::enter();
        let _opened = self.profiles[usize::from(index)].open(facts, candidates, pool);
        self.shadow_as::<true, FOUND>(facts, pool, candidates, cx, scratch)
    }

    fn left_past_frames(&self, shadow: u16, facts: &RequestFacts<'_>) -> Option<u32> {
        let profile = self.profiles.get(usize::from(shadow))?;
        let frames = profile
            .scopes()
            .map(|scope| u64::from(scope.frame_micros()));
        let floor = u32::try_from(SHADOW_FLOOR.as_micros()).unwrap_or(u32::MAX);
        let left = facts.budget_micros.checked_sub(floor)?;
        (u64::from(left) >= frames.sum::<u64>()).then_some(left)
    }

    #[inline(always)]
    fn side_scope<'e, const SHOWN: bool>(
        &'e self,
        shadow: u16,
        facts: &mut RequestFacts<'_>,
        rows: &[Candidate],
        pool: &PoolFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Option<Option<ShadowScope<'e>>> {
        if !SHOWN {
            return Some(None);
        }
        self.open_side_shadow(shadow, facts, rows, pool, cx)
            .map(Some)
    }

    #[cold]
    #[inline(never)]
    fn open_side_shadow<'e>(
        &'e self,
        shadow: u16,
        facts: &mut RequestFacts<'_>,
        rows: &[Candidate],
        pool: &PoolFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Option<ShadowScope<'e>> {
        if !cx.stalled.is_empty() {
            return None;
        }
        facts.budget_micros = self.left_past_frames(shadow, facts)?;
        let profile = self.profiles.get(usize::from(shadow))?;
        // The mark is made first: it stands while an open that unwinds closes the scopes it opened.
        let run = ShadowRun::enter();
        let opened = profile.open(facts, rows, pool);
        Some(ShadowScope {
            _opened: opened,
            _run: run,
        })
    }

    fn unlent<'a>(
        &self,
        shadow: u16,
        lives: &[u16],
        facts: &RequestFacts<'a>,
    ) -> Option<RequestFacts<'a>> {
        facts.ring?;
        let marks = |at: u16| self.marks.get(usize::from(at)).copied().unwrap_or_default();
        let reads = |at: u16| {
            let places = self.head_places.get(usize::from(at));
            places.filter(|places| **places != HeadPlaces::Unread)
        };
        let apart = |&live: &u16| {
            let rules = (reads(shadow), reads(live));
            let heads = matches!(rules, (Some(own), Some(live)) if own != live);
            marks(shadow).ring_apart(marks(live)) || heads
        };
        lives.iter().any(apart).then_some(RequestFacts {
            ring: None,
            ring_positions: &[],
            decode_ring_positions: None,
            ..*facts
        })
    }

    #[cold]
    #[inline(never)]
    fn arm_live_pins(
        &self,
        facts: &RequestFacts<'_>,
        keep: bool,
        scratch: &mut Scratch,
    ) -> SessionPinsGuard {
        let key = facts.session();
        let pins = self.sessions.pins_at(key, facts.now_micros);
        if keep {
            scratch.sessions_found.record(key.get(), facts, pins);
            #[cfg(debug_assertions)]
            {
                scratch.kept_last = true;
            }
        }
        SessionPinsGuard::enter(facts, pins)
    }

    #[cold]
    #[inline(never)]
    fn arm_shadow_pins(&self, facts: &RequestFacts<'_>, scratch: &Scratch) -> SessionPinsGuard {
        let key = facts.session();
        let found = scratch.sessions_found;
        let pins = if found.is_of(key.get(), facts) {
            #[cfg(debug_assertions)]
            debug_assert!(
                scratch.kept_last,
                "the shadow takes a reading behind a plain decision"
            );
            found.pins
        } else {
            self.sessions.pins_at(key, facts.now_micros)
        };
        SessionPinsGuard::enter(facts, pins)
    }

    #[cold]
    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the single decision's resolved binding and inputs, out of line from decide_as"
    )]
    fn decide_with_session_affinity<const KEEPS: bool>(
        &self,
        binding: &Binding,
        index: u16,
        profile: &Profile,
        placing: Assignment,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // Handed an outer decision's record, this one reads none of its pins.
        let _unarmed = SessionPinsGuard::enter(facts, [WorkerId(0); 2]);
        let marks = self.marks[usize::from(index)];
        if marks.scoped() && !cx.stalled.is_empty() {
            let bare = Trace {
                seed: facts.seed,
                generation: pool.generation,
                ..Trace::default()
            };
            return rows_not_written(bare, index);
        }
        let _opened = marks
            .scoped()
            .then(|| profile.open(facts, set.candidates, pool));
        if let Some(rule) = binding.sessions {
            if binding.plan == Plan::Single {
                return self.decide_session::<false, KEEPS>(
                    profile, index, &rule, placing, facts, pool, set, cx, scratch,
                );
            }
        }
        if matches!(
            (binding.plan, facts.phase),
            (Plan::Epd { .. }, Phase::Encode)
        ) {
            let planned = self.planned_at(index);
            return run_encode(planned, index, facts, pool, set, cx, &mut scratch.single);
        }
        let _pins = self.arm_live_pins(facts, KEEPS, scratch);
        self.run_session_affinity(index, facts, pool, set, cx, &mut scratch.single)
    }

    #[cold]
    #[inline(never)]
    fn shadow_session_affinity(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        let _pins = self.arm_shadow_pins(facts, scratch);
        self.run_session_affinity(index, facts, pool, set, cx, &mut scratch.single)
    }

    fn run_session_affinity(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        buf: &mut Buffers,
    ) -> Decision {
        if self.marks[usize::from(index)].ranked()
            && set.candidates.len() >= DRAW_FROM
            && pool.reported
        {
            return run_ranked(self, index, facts, pool, set, cx, buf);
        }
        run_whole_for_caller::<true>(self, index, facts, pool, set, cx, buf)
    }

    #[inline(always)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    fn decide_session<const KEPT: bool, const KEEPS: bool>(
        &self,
        profile: &Profile,
        index: u16,
        rule: &SessionRule,
        placing: Assignment,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_with_session::<KEPT, true, true, KEEPS>(
            profile,
            index,
            rule,
            placing,
            facts,
            pool,
            set,
            pool.places,
            cx,
            None,
            scratch,
        )
    }

    #[inline(always)]
    fn has_healthy(&self, index: u16) -> bool {
        match self.row_tests[usize::from(index)] {
            Some(tests) => tests.has_healthy(),
            None => self.unfolded_has_healthy(index),
        }
    }

    #[cold]
    #[inline(never)]
    fn unfolded_has_healthy(&self, index: u16) -> bool {
        self.profiles[usize::from(index)]
            .filters
            .iter()
            .any(|f| (f.as_ref() as &dyn Any).is::<Healthy>())
    }

    #[cold]
    #[inline(never)]
    fn lacks_healthy(&self, index: u16) -> bool {
        !self.has_healthy(index)
    }

    #[inline(always)]
    pub(super) fn session_needs_healthy(
        &self,
        binding: &Binding,
        index: u16,
        decode: bool,
        facts: &RequestFacts<'_>,
    ) -> bool {
        !facts.session_key.is_none()
            && binding
                .sessions
                .as_ref()
                .is_some_and(|rule| rule.sides.covers(decode))
            && self.lacks_healthy(index)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    fn decide_with_session<
        const KEPT: bool,
        const WRITE_SESSIONS: bool,
        const MOVES: bool,
        const KEEPS: bool,
    >(
        &self,
        profile: &Profile,
        index: u16,
        rule: &SessionRule,
        placing: Assignment,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        places: Option<&FxHashMap<WorkerId, u32>>,
        cx: &Constraints<'_>,
        counted_full: Option<&mut bool>,
        scratch: &mut Scratch,
    ) -> Decision {
        let candidates = set.candidates;
        let folded = self.row_tests[usize::from(index)];
        let healthy = !self.has_healthy(index);
        let set = Set {
            fold: folded.map(RowTests::with_healthy),
            healthy,
            ..set
        };
        let buf = &mut scratch.single;
        let mut all_vetoed = false;
        let planned = self.planned_at(index);
        if KEPT {
            let shedding = set.shedding();
            all_vetoed = !fold_survivors(facts, shedding, cx, buf)
                && filter(planned, facts, cx, buf, shedding).is_some();
        } else if !fold_survivors(facts, set, cx, buf) {
            if let Some(answer) = single_survivors(planned, index, facts, pool, set, cx, buf) {
                return answer;
            }
        }
        let key = facts.session();
        let found = scratch.sessions_found;
        let handed = !WRITE_SESSIONS && found.is_of(key.get(), facts);
        #[cfg(debug_assertions)]
        debug_assert!(
            !handed || scratch.kept_last,
            "the shadow takes a reading behind a plain decision"
        );
        let pins = if WRITE_SESSIONS {
            match counted_full {
                Some(counted) => self
                    .sessions
                    .lookup_once(key, facts.now_micros, rule, counted),
                None => self.sessions.lookup(key, facts.now_micros, rule),
            }
        } else if handed {
            found.pins
        } else {
            self.sessions.pins_at(key, facts.now_micros)
        };
        if WRITE_SESSIONS && KEEPS {
            scratch.sessions_found.record(key.get(), facts, pins);
        }
        let owner = pins
            .iter()
            .filter(|p| **p != WorkerId(0))
            .find_map(|p| buf.kept_id(candidates, places, *p, true));
        if let Some(i) = owner {
            let c = &candidates[i as usize];
            if Self::at_cap(rule, c) {
                let _pins = self.marks[usize::from(index)]
                    .session_affinity()
                    .then(|| SessionPinsGuard::enter(facts, pins));
                if let Some(respilled) = self.respill::<true>(
                    profile, index, rule, placing, facts, pool, set, cx, buf, c.id,
                ) {
                    return self.moved::<WRITE_SESSIONS, MOVES>(key, facts, respilled);
                }
            }
            let mut targets = Targets::new();
            targets.push(Target {
                position: c.position,
                id: c.id,
                dp_rank: c.dp_rank,
                pair: None,
            });
            targets.by_rule(rule.rule_placed);
            let mut trace = Trace {
                profile: index,
                survivors: buf.survivors(),
                seed: facts.seed,
                generation: pool.generation,
                ..Trace::default()
            };
            trace.top[0] = (c.id, 1.0);
            trace.top_len = 1;
            return Decision::Pick(Pick {
                targets,
                trace,
                session_verdict: SessionVerdict::Pinned,
            });
        }
        if KEPT {
            if let Some(shed) = vetoed::lifted(planned, index, facts, pool, set, cx, buf) {
                if WRITE_SESSIONS && rule.ttl_micros.is_none() {
                    self.sessions.unplaced(key, pins, facts.now_micros);
                }
                return shed;
            }
        }
        let session_affinity = self.marks[usize::from(index)].session_affinity();
        let _pins = session_affinity.then(|| SessionPinsGuard::enter(facts, pins));
        let mut decision = self.place::<true>(profile, index, placing, facts, pool, set, cx, buf);
        if let Decision::Pick(pick) = &mut decision {
            if placing != Assignment::Delegate {
                pick.targets.by_rule(rule.rule_placed);
            }
            if WRITE_SESSIONS {
                pick.session_verdict = SessionVerdict::Pinned;
            }
            if all_vetoed {
                pick.trace.lifted = LiftedVeto::Overload;
            }
            // The key is claimed at the decision, so concurrent requests agree on the first claim
            // where its worker survives this decision.
            if let Some(&first_target) = pick.targets.first() {
                let first = first_target.id;
                if KEPT && pins.contains(&first) {
                    pick.session_verdict = SessionVerdict::Pinned;
                    Self::drop_alternates_at_cap(rule, candidates, &mut pick.targets);
                    let capped = rule.inflight_cap != 0
                        && candidates
                            .get(first_target.position as usize)
                            .is_some_and(|c| c.id == first && Self::at_cap(rule, c));
                    if capped {
                        if let Some(handed) = self.hand_on::<KEPT>(
                            profile, index, rule, placing, facts, pool, set, cx, buf, all_vetoed,
                            first,
                        ) {
                            return self.moved::<WRITE_SESSIONS, MOVES>(key, facts, handed);
                        }
                    }
                    return decision;
                }
                let claim = if WRITE_SESSIONS {
                    self.sessions
                        .claim(key, pins, first, facts.now_micros, rule)
                } else if handed && found.stood {
                    match Claim::standing(&found.standing, &pins, first) {
                        Some(owner) => Claim::Standing(owner, found.standing),
                        None => return decision,
                    }
                } else {
                    return decision;
                };
                match claim {
                    Claim::Made(id) => pick.session_verdict = SessionVerdict::Claimed(id),
                    Claim::NoRoom => pick.session_verdict = SessionVerdict::None,
                    Claim::Standing(owner, held) => {
                        if WRITE_SESSIONS && KEEPS {
                            scratch.sessions_found.standing = held;
                            scratch.sessions_found.stood = true;
                        }
                        // `place` under `Delegate` invokes `Picker::narrow`, which may permute `buf.kept`.
                        let sorted = placing != Assignment::Delegate;
                        if let Some(i) = buf.kept_id(candidates, places, owner, sorted) {
                            let c = &candidates[i as usize];
                            if owner != first {
                                #[cfg(feature = "in-process")]
                                if WRITE_SESSIONS {
                                    buf.turned = None;
                                }
                                pick.targets.lead(Target {
                                    position: c.position,
                                    id: c.id,
                                    dp_rank: c.dp_rank,
                                    pair: None,
                                });
                            }
                            Self::drop_alternates_at_cap(rule, candidates, &mut pick.targets);
                            if Self::at_cap(rule, c) {
                                let _standing_pins =
                                    session_affinity.then(|| SessionPinsGuard::enter(facts, held));
                                if let Some(handed) = self.hand_on::<KEPT>(
                                    profile, index, rule, placing, facts, pool, set, cx, buf,
                                    all_vetoed, owner,
                                ) {
                                    return self.moved::<WRITE_SESSIONS, MOVES>(key, facts, handed);
                                }
                            }
                        }
                    }
                }
            }
        } else if WRITE_SESSIONS && rule.ttl_micros.is_none() {
            self.sessions.unplaced(key, pins, facts.now_micros);
        }
        decision
    }

    /// The move is written at the decision, ahead of the dispatch, so the key's next request,
    /// decided before that dispatch, follows it.
    #[inline]
    fn moved<const WRITE_SESSIONS: bool, const MOVES: bool>(
        &self,
        key: Session,
        facts: &RequestFacts<'_>,
        handed: Decision,
    ) -> Decision {
        if WRITE_SESSIONS && MOVES {
            if let Decision::Pick(pick) = &handed {
                if pick.session_verdict == SessionVerdict::Respill {
                    if let Some(first) = pick.targets.first() {
                        self.sessions.respilled(key, first.id, facts.now_micros);
                    }
                }
            }
        }
        handed
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    fn assign<const WHOLE: bool>(
        &self,
        profile: &Profile,
        index: u16,
        assignment: Assignment,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        debug_assert!(!WHOLE || set.plain(), "a side's set is not the whole pool");
        let buf = &mut scratch.single;
        let candidates = set.candidates;
        let fold = self.row_tests[usize::from(index)];
        let folded = if WHOLE {
            fold.and_then(|tests| leads(tests, facts, candidates, cx, buf))
                .is_some_and(|tests| {
                    buf.reserve(candidates.len());
                    buf.keep_folded(tests, facts, candidates, cx)
                })
        } else {
            fold.is_some() && fold_side(facts, set.folded(fold), cx, buf)
        };
        if !folded {
            let profile = self.planned_at(index);
            if let Some(answer) = single_survivors(profile, index, facts, pool, set, cx, buf) {
                return answer;
            }
        }
        self.place::<true>(profile, index, assignment, facts, pool, set, cx, buf)
    }

    /// A cap of zero is none.
    fn at_cap(rule: &SessionRule, pin: &Candidate) -> bool {
        rule.inflight_cap != 0 && pin.session_in_flight >= rule.inflight_cap
    }

    fn drop_alternates_at_cap(rule: &SessionRule, candidates: &[Candidate], targets: &mut Targets) {
        if rule.inflight_cap == 0 || targets.len() < 2 {
            return;
        }
        let placed = *targets;
        targets.clear();
        for (nth, target) in placed.iter().enumerate() {
            let capped = nth > 0
                && candidates
                    .get(target.position as usize)
                    .is_some_and(|c| c.id == target.id && Self::at_cap(rule, c));
            if !capped {
                targets.push(*target);
            }
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the placement's inputs, as place takes them"
    )]
    fn respill<const KEEP: bool>(
        &self,
        profile: &Profile,
        index: u16,
        rule: &SessionRule,
        placing: Assignment,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        buf: &mut Buffers,
        pin: WorkerId,
    ) -> Option<Decision> {
        if buf.is_empty() {
            return None;
        }
        let candidates = set.candidates;
        let mut decision = self.place::<KEEP>(profile, index, placing, facts, pool, set, cx, buf);
        if let Decision::Pick(pick) = &mut decision {
            if placing != Assignment::Delegate {
                pick.targets.by_rule(rule.rule_placed);
            }
            let taken = pick.targets.first().copied();
            let under_the_cap = |target: Target| {
                candidates
                    .get(target.position as usize)
                    .is_some_and(|c| c.id == target.id && !Self::at_cap(rule, c))
            };
            pick.session_verdict = match taken {
                Some(target) if target.id == pin => SessionVerdict::Pinned,
                Some(target) if under_the_cap(target) => SessionVerdict::Respill,
                _ => SessionVerdict::None,
            };
            match pick.session_verdict {
                SessionVerdict::Respill => {
                    Self::drop_alternates_at_cap(rule, candidates, &mut pick.targets);
                }
                SessionVerdict::Pinned => {
                    let placed = pick.targets;
                    pick.targets.clear();
                    if let Some(first) = placed.first() {
                        pick.targets.push(*first);
                    }
                }
                _ => {}
            }
        }
        Some(decision)
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    fn hand_on<const KEPT: bool>(
        &self,
        profile: &Profile,
        index: u16,
        rule: &SessionRule,
        placing: Assignment,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        buf: &mut Buffers,
        all_vetoed: bool,
        pin: WorkerId,
    ) -> Option<Decision> {
        if !KEPT {
            return self.respill::<false>(
                profile, index, rule, placing, facts, pool, set, cx, buf, pin,
            );
        }
        let planned = self.planned_at(index);
        let shedding = set.shedding();
        if !all_vetoed
            && (fold_survivors(facts, shedding, cx, buf)
                || filter(planned, facts, cx, buf, shedding).is_none())
        {
            if let Some(respilled) = self.respill::<false>(
                profile, index, rule, placing, facts, pool, set, cx, buf, pin,
            ) {
                return Some(respilled);
            }
        }
        if vetoed::lifted(planned, index, facts, pool, set, cx, buf).is_none() {
            if let Some(mut respilled) = self.respill::<false>(
                profile, index, rule, placing, facts, pool, set, cx, buf, pin,
            ) {
                if let Decision::Pick(pick) = &mut respilled {
                    pick.trace.lifted = LiftedVeto::Overload;
                }
                return Some(respilled);
            }
        }
        None
    }

    fn pool_turn(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        buf: &mut Buffers,
    ) -> Option<Decision> {
        let (at, candidates) = (usize::from(index), set.candidates);
        #[cfg(feature = "in-process")]
        if buf.turnless && self.set_turns[at] {
            return None;
        }
        let sized = candidates.len() >= DRAW_FROM || pool.word.is_some();
        if !(set.plain() && sized && self.marks[at].turns() && !places::stated(cx)) {
            return None;
        }
        let (profile, tests) = (self.planned_at(index), self.row_tests[at]);
        let passes = |row: &Candidate| match tests {
            Some(tests) => tests.keeps(facts, row, cx),
            None => profile.filters.iter().all(|f| f.keep(facts, row, cx)),
        };
        let mut draw = Draw::new(facts.seed);
        let picker = &profile.picker;
        let drew = buf.draw_turn(&**picker, facts, pool, candidates, passes, &mut draw);
        // The stages behind a draw that keeps nobody are handed the request's own seed too.
        debug_assert_eq!(draw.state(), facts.seed, "a turn reads no drawn value");
        if !drew {
            return None;
        }
        let mut targets = Targets::new();
        let band = buf.combine_drawn(profile, facts, candidates);
        picker.order_drawn(
            facts,
            candidates,
            buf.drawn(),
            buf.scores(),
            band,
            &mut targets,
        );
        if targets.is_empty() {
            return None;
        }
        let mut trace = trace_drawn(index, facts, pool, candidates, buf.drawn(), buf.traced());
        trace.survivors = buf.survivors();
        Some(Decision::Pick(Pick {
            targets,
            trace,
            session_verdict: SessionVerdict::None,
        }))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    fn place<const KEEP: bool>(
        &self,
        profile: &Profile,
        index: u16,
        assignment: Assignment,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        buf: &mut Buffers,
    ) -> Decision {
        let candidates = set.candidates;
        let mut targets = Targets::new();
        let picker: &dyn Picker = match assignment {
            Assignment::Delegate => {
                #[cfg(feature = "in-process")]
                let turnless = buf.turnless && self.set_turns[usize::from(index)];
                #[cfg(feature = "in-process")]
                if KEEP && !turnless && !cx.excluded.is_empty() {
                    if let Some(at) = buf.kept_turn {
                        let p = self.planned_at(index);
                        if let Some(pick) = buf.keep_place::<true>(
                            p,
                            index,
                            facts,
                            pool,
                            candidates,
                            at,
                            LiftedVeto::None,
                        ) {
                            return pick;
                        }
                    } else if buf.partners != 0 {
                        let p = self.planned_at(index);
                        let prefill = facts.phase == Phase::Prefill;
                        if let Some(pick) = pair::kept_turn(prefill, index, p, cx, buf.partners)
                            .and_then(|at| {
                                if prefill {
                                    buf.keep_place::<true>(
                                        p,
                                        index,
                                        facts,
                                        pool,
                                        candidates,
                                        at,
                                        LiftedVeto::None,
                                    )
                                } else {
                                    buf.keep_place::<false>(
                                        p,
                                        index,
                                        facts,
                                        pool,
                                        candidates,
                                        at,
                                        LiftedVeto::None,
                                    )
                                }
                            })
                        {
                            buf.turned = Some(index);
                            return pick;
                        }
                    }
                }
                if let Some(turned) = self.pool_turn(index, facts, pool, set, cx, buf) {
                    #[cfg(feature = "in-process")]
                    if buf.partners != 0 {
                        buf.turned = Some(index);
                    }
                    return turned;
                }
                let p = self.planned_at(index);
                #[cfg(feature = "in-process")]
                if turnless {
                    score_and_pick::<true>(p, facts, candidates, buf, &mut targets);
                } else {
                    score_and_pick::<false>(p, facts, candidates, buf, &mut targets);
                    if buf.partners != 0 && !targets.is_empty() {
                        buf.turned = Some(index);
                    }
                }
                #[cfg(not(feature = "in-process"))]
                score_and_pick::<false>(p, facts, candidates, buf, &mut targets);
                profile.picker.as_ref()
            }
            Assignment::Random => {
                buf.score_alike();
                let picker: &dyn Picker = &self.assignment.random;
                picker.pick(
                    facts,
                    candidates,
                    &buf.kept,
                    buf.scores(),
                    TieBand::NORMALIZED,
                    &mut targets,
                );
                picker
            }
            Assignment::MinLoad | Assignment::MinGroup => {
                buf.score_alike();
                let scorer: &dyn Scorer = if assignment == Assignment::MinLoad {
                    &self.assignment.least_requests
                } else {
                    &self.assignment.fewest_sessions
                };
                let band = buf.score_by(scorer, facts, candidates);
                let picker: &dyn Picker = &self.assignment.best;
                picker.pick(
                    facts,
                    candidates,
                    &buf.kept,
                    buf.scores(),
                    band,
                    &mut targets,
                );
                picker
            }
        };
        let trace = trace_of(index, facts, pool, candidates, &buf.kept, buf.traced());
        if targets.is_empty() {
            return shed(ShedReason::PolicyDeclined, picker.name(), trace);
        }
        Decision::Pick(Pick {
            targets,
            trace,
            session_verdict: SessionVerdict::None,
        })
    }

    #[inline(always)]
    fn places_side(
        &self,
        entry: &Entry,
        index: u16,
        side: PairSide,
        facts: &RequestFacts<'_>,
    ) -> bool {
        let covers = |rule: &SessionRule| rule.sides.covers(side == PairSide::Decode);
        entry.sides_placed
            && ((entry.binding.sessions.as_ref().is_some_and(covers)
                && !facts.session_key.is_none())
                || self.marks[usize::from(index)].by_assignment())
    }

    #[inline(always)]
    fn places_shadow(&self, binding: &Binding, index: u16, facts: &RequestFacts<'_>) -> bool {
        (binding.sessions.is_some() && !facts.session_key.is_none())
            || self.marks[usize::from(index)].by_assignment()
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    fn placed_side<const DECODE: bool, const SHADOW: bool>(
        &self,
        binding: &Binding,
        index: u16,
        profile: &Profile,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        places: Option<&FxHashMap<WorkerId, u32>>,
        cx: &Constraints<'_>,
        keeps: bool,
        counted_full: Option<&mut bool>,
        scratch: &mut Scratch,
    ) -> Decision {
        let declared = binding
            .sessions
            .as_ref()
            .map_or(Assignment::Delegate, |rule| rule.assignment);
        let placing = placed_by(declared, self.marks[usize::from(index)].by_assignment());
        struct Restore<'a>(&'a mut Scratch, bool, bool);
        impl Drop for Restore<'_> {
            fn drop(&mut self) {
                #[cfg(feature = "in-process")]
                {
                    self.0.single.partners = 0;
                    self.0.decode.partners = 0;
                    self.0.single.kept_turn = None;
                    self.0.decode.kept_turn = None;
                }
                if self.2 {
                    std::mem::swap(&mut self.0.sessions_found, &mut self.0.decode_found);
                }
                if self.1 {
                    std::mem::swap(&mut self.0.single, &mut self.0.decode);
                }
            }
        }
        let reads = DECODE && (SHADOW || keeps);
        if DECODE {
            std::mem::swap(&mut scratch.single, &mut scratch.decode);
        }
        if reads {
            std::mem::swap(&mut scratch.sessions_found, &mut scratch.decode_found);
        }
        let guard = Restore(scratch, DECODE, reads);
        let scratch = &mut *guard.0;
        match &binding.sessions {
            Some(rule) if !facts.session_key.is_none() => {
                if SHADOW {
                    self.decide_with_session::<false, false, false, false>(
                        profile, index, rule, placing, facts, pool, set, places, cx, None, scratch,
                    )
                } else if keeps {
                    #[cfg(debug_assertions)]
                    {
                        scratch.kept_last = true;
                    }
                    scratch.sessions_found.forget();
                    self.decide_with_session::<false, true, DECODE, true>(
                        profile,
                        index,
                        rule,
                        placing,
                        facts,
                        pool,
                        set,
                        places,
                        cx,
                        counted_full,
                        scratch,
                    )
                } else {
                    self.decide_with_session::<false, true, DECODE, false>(
                        profile,
                        index,
                        rule,
                        placing,
                        facts,
                        pool,
                        set,
                        places,
                        cx,
                        counted_full,
                        scratch,
                    )
                }
            }
            _ => self.assign::<false>(profile, index, placing, facts, pool, set, cx, scratch),
        }
    }

    #[inline(never)]
    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    fn placed_prefill<const SHADOW: bool>(
        &self,
        (firsts, keeps): (bool, bool),
        binding: &Binding,
        (index, profile): (u16, &Profile),
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        (prefills, prefill_places): (&[Candidate], Option<&FxHashMap<WorkerId, u32>>),
        cx: &Constraints<'_>,
        counted_full: Option<&mut bool>,
        scratch: &mut Scratch,
    ) -> Decision {
        let shown = if firsts {
            &mut scratch.firsts
        } else {
            &mut scratch.classes
        };
        let classes = std::mem::take(shown);
        #[cfg(feature = "in-process")]
        if !SHADOW && self.takes_turns[usize::from(index)] {
            scratch.single.partners = pair::prefill_set_key(&classes, cx.places, prefills.len());
        }
        let set = Set::side(prefills, None, Some(&classes));
        let decision = self.placed_side::<false, SHADOW>(
            binding,
            index,
            profile,
            facts,
            pool,
            set,
            prefill_places,
            cx,
            keeps,
            counted_full,
            scratch,
        );
        if firsts {
            scratch.firsts = classes;
        } else {
            scratch.classes = classes;
        }
        decision
    }
}

#[cfg(test)]
thread_local! {
    static KEPT_WHERE_TESTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn take_kept_where_tested() -> usize {
    KEPT_WHERE_TESTED.with(|count| count.replace(0))
}

#[cfg(test)]
#[path = "../../tests/unit/engine/framework/tests/mod.rs"]
mod tests;
