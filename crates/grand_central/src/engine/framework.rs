//! The framework (design 3.5 and 5.6): profiles of filters, weighted scorers
//! and one picker; plans that sequence profiles; the engine that resolves a
//! request to its binding and decides. A scorer or picker allocates nothing
//! per decision: scratch lives in the per-thread [`Scratch`] the host keeps.
//!
//! Its child modules:
//! - `alone`: which places of a document one pick of a picker decides.
//! - `builder`: what a document's build gathers for the engine it makes.
//! - `encode`: the encode side of a pair decision under the `epd` plan.
//! - `encode_classes`: which encoders hand an encoded item to which prefills.
//! - `engines`: the engine as a pick's unit.
//! - `issuing`: the words an engine hears, and how it tells them to its stages.
//! - `keyed`: a keyed decision over rows read one at a time.
//! - `pair`: a pair's decision: how the engine places a request on a prefill and a decode.
//! - `pair_classes`: the pair classes of two lists of workers.
//! - `pair_pools`: a pair's two pools and the table of the classes that pair.
//! - `places`: a request held to places of its pool.
//! - `profiles`: the engine's profiles, as the engine answers for them.
//! - `request_match`: a binding that asks more of a request than its model and its phase.
//! - `vetoed`: what a decision does when the overload veto leaves it no worker.

use std::{
    any::Any,
    collections::HashMap,
    fmt::Debug,
    ops::{Deref, Range},
    sync::{atomic::AtomicU64, Arc},
};

use rustc_hash::FxHashMap;

#[cfg(feature = "in-process")]
use super::{
    decision::PairFallback,
    demands::Demands,
    records::{PoolRecords, RowWords},
    RefusedPlaces,
};
#[cfg(feature = "in-process")]
use crate::policies::cache_aware::DEFAULT_THRESHOLD;
// `Membership` is named only by doc links of this module.
#[cfg(doc)]
use crate::tracking::lease::Membership;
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
            mean_in_flight, AffinityRows, Candidate, Constraints, LoadReportCutoff, Phase,
            PoolFacts, RequestFacts, Session, WorkerId,
        },
        warm_up::WarmUpRule,
    },
    load::signals::SignalCells,
    policies::{
        consistent_hashing::LentRing, prefix_hash::HeadRule, random::Random,
        round_robin::RoundRobin,
    },
    stages::{
        filters::{NotTried, RowTests},
        lifecycle::Lifecycle,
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
#[cfg(feature = "in-process")]
pub(crate) use pair::{prefill_row, FollowsBy};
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

/// Drops candidates before scoring. A `soft` filter steps aside when it would
/// leave nothing: the engines a retry already tried step aside while another
/// candidate remains, and a pool with nothing else is used whole.
///
/// `Any`: the engine's build knows its own filters by their type, and a
/// decision that draws first asks a profile made of them alone about a row
/// in one test, with no call a filter.
pub trait Filter: Any + Send + Sync + Debug {
    /// The filter's one name for its whole life. The registry asks it of a
    /// factory that takes no parameter, once, and the validator of each
    /// filter it takes from a factory. The engine asks it at a shed, of
    /// the filter that left a request no row, where an apply compares a
    /// new profile with the standing one, and where it names the stages
    /// of a decision it explains.
    fn name(&self) -> &'static str;

    fn keep(&self, facts: &RequestFacts<'_>, candidate: &Candidate, cx: &Constraints<'_>) -> bool;

    /// Whether the filter steps aside where it would leave nothing. Fixed for
    /// the filter's life: the engine reads it once, at its build
    /// ([`Engine::new`]), and no decision asks it.
    fn soft(&self) -> bool {
        false
    }

    /// Whether a decision that draws first ([`Picker::draw_first`]) may ask
    /// this filter about the rows it drew alone, with no pass over the
    /// rest: [`Filter::keep`] of one row is the filter's whole word on it.
    /// A row-wise filter reads each row alone and is promised no order of
    /// the rows it is asked about: they come ascending where the pool is
    /// read whole, and in the draw's order behind a draw. The default is
    /// no, and a profile that holds such a filter runs its whole pass: a
    /// plugin's filter is shown the whole view.
    ///
    /// A row-wise filter that holds no decision scope may be asked about a
    /// row once more behind its decision: a pair's prefill shadow asks the
    /// live decode profile's hard filters so. Its word on a row must not
    /// turn on how often it is asked.
    fn row_wise(&self) -> bool {
        false
    }

    /// What the host must feed for this filter to mean anything. A filter
    /// that reads the affinity column ([`RequestFacts::affinity`]) declares
    /// [`Needs::affinity`]; one that does not may be handed an empty
    /// column, which reads as nothing held. So with the request's block
    /// hashes: a stage that reads them declares [`Needs::token_hashes`] or
    /// [`Needs::text_hashes`], and one that declares neither may be handed
    /// none.
    ///
    /// A filter that reads the ring its request lends
    /// ([`RequestFacts::ring`]) declares [`Needs::ring`], and a live
    /// profile one of whose scorers places by the ring shows it the ring
    /// and the request's place on it. A pair side's shadow that reads a
    /// ring where neither live side does is lent that ring. Where one of
    /// its filters declares the need, every stage of the shadow's own run
    /// is shown what its lender answers: the ring and the shadow's place
    /// on it, or the facts as they stand where it answers none. So are
    /// the hard filters a prefill's shadow asks once more at its admission
    /// limit's test, and those a side's shadow asks in the steps of the
    /// pair's default that it follows. Where no filter declares it, the
    /// scoring half alone is: the filters are shown no ring and no place.
    ///
    /// Asked only while the stage's generation is built, perhaps more than
    /// once there. The answer stands for that generation: no decision and
    /// no membership write asks.
    fn needs(&self) -> Needs {
        Needs::default()
    }

    /// The per-decision scope this stage reads, if it holds one.
    fn scope(&self) -> Option<&dyn DecisionScope> {
        None
    }

    /// Whether this stage may refuse a request by what its gateways
    /// report of leases: a count of requests in flight it is shown
    /// ([`RequestFacts::in_flight`]), or what it keeps of the leases'
    /// events ([`Lifecycle`]). Either may be late on a lull where another
    /// deciding thread's leases write it. A stage that places by it
    /// places elsewhere; one that refuses by it would turn away a request
    /// its host admits. So a host that applies its gateways' reports late
    /// applies them first for a decision under such a stage
    /// ([`Engine::reads_for`]). On a served controller that costs the
    /// decision one more take of its own file's turn. With several
    /// deciders it also costs a read of each other decider's word, and
    /// that decider's turn where it keeps a watch.
    ///
    /// A stage that says nothing is taken as one that may, so nothing a
    /// host or a plugin writes turns away what its host admits by a
    /// late report. A host's own stage that only places, or that
    /// refuses by nothing a report writes, says `false` and leaves that
    /// price. Each built-in stage of this crate says so. A plugin's
    /// stage cannot say it yet: its wrapper keeps the default. The
    /// answer is read once, where the engine is built ([`Engine::new`]):
    /// it is the stage's for the engine's whole life.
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

/// The band within which scores tie: rows whose combined score is within it
/// of the best remaining score are one tie, drawn from uniformly by the
/// decision's seed. A scorer returns the band of the values it wrote, on
/// their `0.0..=1.0` scale, so a scorer whose natural band is not the
/// normalized one (a least-load scorer ties within a microsecond of expected
/// wait, which is a narrow band on a spread pool and a wide one on a
/// near-equal pool) publishes its own; a profile's band is the weighted sum
/// of its scorers' bands.
#[derive(Clone, Copy, Debug, PartialEq)]
#[expect(clippy::exhaustive_structs, reason = "its one value is the record")]
pub struct TieBand(pub f32);

impl TieBand {
    /// The band of a scorer whose written values are exact in their own
    /// right: equal is a tie, a rounding difference is not.
    pub const NORMALIZED: Self = Self(1e-6);
}

/// How the values a scorer writes for the rows of one decision lie
/// ([`Scorer::spread`]). Further spreads add their cases: a stage names
/// the one it writes, and a `match` outside this crate keeps an arm for
/// the rest.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum ScoreSpread {
    /// Anywhere in `0.0..=1.0`.
    Any,
    /// On levels in `0.0..=1.0` at least this far apart: two rows read one
    /// value, or two that differ by this much or more.
    Levels(f32),
    /// One value for every row, 1.0: the stage orders nothing and widens no
    /// tie, so the band it returns is none, `TieBand(0.0)`. Among its
    /// leading ranks a decision by rank does not ask such a stage: its
    /// share stands in every row's sum unasked. Past them it is asked like
    /// any stage and a band it returned would be read: a debug build checks
    /// it at every ask.
    Alike,
}

/// What a rank's answer left in front, said beside its scores
/// ([`Scorer::score_front`]). Further words add their cases: a stage
/// names the one it says, and a `match` outside this crate keeps an arm
/// for the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ScoreFront {
    /// Nothing is said of the scores.
    Unsaid,
    /// Every row was written the ceiling, 1.0: the stage parts nothing.
    Alike,
    /// This many rows were written the ceiling, and every other row a level
    /// under it.
    At(u32),
    /// The stage does not answer for these rows alone, as where it scores
    /// a row against what the others score: its answer stands only where
    /// they are every row the decision compares, so it must be asked
    /// whole. Nothing is said of the scores, and the stage need not have
    /// written them.
    Whole,
}

impl ScoreFront {
    /// The word a stage's scores read as under its spread, in one pass over
    /// them. Under levels: [`ScoreFront::Alike`] where every row stands at the
    /// ceiling, [`ScoreFront::At`] where some do and every other row stands a
    /// whole level or more under it, and nothing of any other scores. A
    /// stage that orders nothing reads alike, and one that promises no
    /// levels says nothing.
    #[must_use]
    pub fn of(spread: ScoreSpread, stage: &[f32]) -> Self {
        let step = match spread {
            ScoreSpread::Levels(step) => step,
            ScoreSpread::Alike => return Self::Alike,
            ScoreSpread::Any => return Self::Unsaid,
        };
        // Two counts and no way out early: the pass stays free of branches
        // on the rows.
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

/// Scores the set the profile's picker compares: every survivor of the
/// filters, unless the picker narrows them ([`Picker::narrow`]). `out[i]` is
/// the score of `kept[i]`, normalized to `0.0..=1.0` with higher better; a
/// scorer normalizes against the rows it is handed, writes in place and
/// allocates nothing. The narrowing bounds those rows and nothing else: a
/// scorer that by its own rule reads the pool's facts, or a level it keeps
/// for the fleet, still does. A plugin scorer's guest is one such: its
/// interface builds it with every candidate of the decision and asks one
/// score a candidate, and the host reads the scores of the rows handed, so
/// what the guest takes from a candidate outside them is the guest's own.
/// The returned [`TieBand`] is the band of the written values.
pub trait Scorer: Lifecycle + Debug {
    /// The scorer's one name for its whole life. The registry asks it of a
    /// factory that takes no parameter, once, and the validator of each
    /// scorer it takes from a factory. The engine asks it where an apply
    /// compares a new profile with the standing one, and where it names
    /// the stages of a decision it explains.
    fn name(&self) -> &'static str;

    fn score(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        out: &mut [f32],
    ) -> TieBand;

    /// Whether the scorer orders the rows of a request at `phase`. The
    /// default is yes. A scorer that says no for a phase promises two
    /// things of every request of that phase. It writes one value for
    /// every row it is handed, so it puts no row ahead of another. And its
    /// [`Self::score`] writes nothing the stage reads later. The engine may
    /// then leave it unasked at that phase: a single request's place whose
    /// scorers all say no is decided as a place of no scorer is
    /// ([`Engine::place_for`]). The words of a lease are no part of the
    /// promise: the stage hears each lease the engine issues, as before.
    /// The engine asks this where it finds what decides a place, and at no
    /// request. By what a scorer orders is another word's to say
    /// ([`Self::orders_by_its_rows`]), read of a scorer that orders a
    /// single request's rows, a prefill's or a decode's.
    fn orders_at(&self, phase: Phase) -> bool {
        let _ = phase;
        true
    }

    /// Whether the scorer may be handed the rows a picker drew first
    /// ([`Picker::draw_first`]), where no pass over the pool ran before it.
    /// A row-wise scorer reads each row alone and is promised no order of
    /// the rows it is handed: they stand ascending where the pool is read
    /// whole, and in the draw's order behind a draw. The default is no,
    /// and a profile that holds such a scorer runs its whole pass: a
    /// plugin's scorer is shown the whole view.
    fn row_wise(&self) -> bool {
        false
    }

    /// Whether the scorer weighs every holder of a request: every row that
    /// holds a leading part of it, as a host names them in the affinity
    /// column's place ([`AffinityRows::holders`]). The default is no. A
    /// profile that draws first then caps each list of rows named at its
    /// sample ([`Engine::affinity_rows_cap`]), and behind a draw its
    /// scorers are handed the rows drawn and the holders under that cap.
    ///
    /// A yes adds one thing to a row-wise scorer ([`Self::row_wise`]): every
    /// holder the filters keep stands among the rows it is handed, so a
    /// figure it takes over the holders is taken over each. Its profile
    /// keeps its sample and both of its lists are named whole. A request
    /// named no more rows than the sample, in each list, is decided behind
    /// the draw: the scorer is handed the rows drawn and every holder the
    /// filters keep. A request named more is decided as under a scorer
    /// that is not row-wise, with no draw ahead of it: a holder costs more
    /// behind a draw than in the whole pass, so a request most workers
    /// hold reads the pool. A scorer that says no to `row_wise` runs its
    /// whole pass whatever it says here.
    ///
    /// Such a profile draws only under a picker the rows named join
    /// ([`Picker::joined_by_named`]): under any other picker nothing hands
    /// the scorer a holder the draw did not land on, and the profile runs
    /// its whole pass. The engine asks where it is built, and at no
    /// request.
    fn weighs_every_holder(&self) -> bool {
        false
    }

    /// Whether the scorer may be asked of the rows a rank put in front
    /// ([`Self::spread`]) and no other. It orders them as it would among
    /// every row, reading of the rows behind them what it needs, or says
    /// that it must be asked whole ([`Self::score_front`],
    /// [`ScoreFront::Whole`]). The promise is the order and not the values: a
    /// scorer that spreads its values over the rows asked writes a front's
    /// rows further apart, and two of them that a sum over every row
    /// rounds together are ordered there, where the whole pass draws among
    /// them. A draw's rows are scored among themselves
    /// ([`Self::row_wise`]) and a front's are not: a scorer whose order of
    /// two rows turns on which rows it is asked of says no. A front may be
    /// one row: a caller that reads a decision's first target and no other
    /// is answered by the rows in front, however few. Where one row stands
    /// in front for such a caller, a scorer that answers yes is asked of no
    /// row: it says no tie band of that decision, nor that it must be asked
    /// whole. So a yes promises that an ask left out turns none of the
    /// scorer's later answers: what its [`Self::score`] writes, a later ask
    /// writes again before it reads, or it writes nothing. The default is
    /// no, and behind a rank such a stage is asked of every row.
    fn front_wise(&self) -> bool {
        false
    }

    /// Whether the order the scorer gives two rows can turn on a third:
    /// it sets a row against a figure it takes over every row it is
    /// handed, their mean, their least or their median. The default is
    /// no: the answer of a scorer that reads each row by itself. A scorer
    /// that spreads its values between the ends of the rows it is handed
    /// keeps the order of every two rows, and no more: the ties it writes
    /// and its share of a profile's sum move with those ends.
    ///
    /// A yes asks one thing of the call that places a request in a
    /// host's own process. A single request that states a route's rule
    /// is decided among the workers the rule takes: the scorer is handed
    /// no other row, so its figure counts no worker the request cannot
    /// be sent to. That call asks the rule of every worker of its list
    /// ahead of the first decision, as under a picker that takes turns
    /// ([`Picker::takes_turns`]), but for the draw named below. It holds
    /// no request that names its worker, as under that picker. A request
    /// of a model whose first binding asks a fact of the request is held
    /// by the word of the profile of the binding that decides it. A
    /// binding's canary decides the requests it takes, so the word of a
    /// scorer of the canary's profile holds the binding's request as one
    /// of its own profile's does. Where
    /// the rule refuses a
    /// worker and takes another, every decision of the call is made
    /// among the workers it takes. Where it takes none, the request is
    /// shed ahead of a decision, under the rule's name. A request whose
    /// demands no worker of the list meets is the exception: its first
    /// decision refuses it by its own word. A router that narrows its
    /// candidates by the rule ahead of its policy places the request so.
    ///
    /// Under a profile whose scorers all say no and whose picker keeps
    /// no order, the rule is asked of a decision's targets. The scorers
    /// are then handed every row the filters keep, the workers the rule
    /// refuses among them.
    ///
    /// The word holds where the scorer orders a request's rows
    /// ([`Self::orders_by_its_rows_at`], by default where [`Self::orders_at`]
    /// holds): a single request's, or a prefill's or a
    /// decode's in a profile that may decide that side of a pair or an
    /// encode request. Such a pair's rule is asked of both lists ahead of
    /// its first decision, and each list is decided among the workers the
    /// rule takes. Under the crate's own pickers that draw two rows a pair
    /// is not held so: the scorers are handed the two rows drawn. A
    /// request that states no rule is decided as before, whatever is said
    /// here. A scorer may say yes here and to [`Self::row_wise`]: behind a
    /// draw its figure is taken over the rows drawn. Under a picker that
    /// draws two rows, a first attempt that states no demand and no budget
    /// is drawn among the workers its rule takes, where the document draws
    /// each single place over a list of sixteen rows or more: the draw asks
    /// the rule of the rows it lands on, and of no other. The engine reads
    /// the word of every profile's scorers once at its build through
    /// [`Self::orders_by_its_rows_at`], bound or not, so a scorer must
    /// answer the same for its life.
    fn orders_by_its_rows(&self) -> bool {
        false
    }

    /// Whether this scorer orders `phase`'s rows by a figure over them: the word the
    /// build reads, once, for each phase it may hold. Defaults to
    /// [`Self::orders_by_its_rows`] when [`Self::orders_at`] holds. An adapter whose
    /// `orders_at` answers for another stage than the one that orders by its rows
    /// overrides it, as a plugin's scorer does for its fallback.
    fn orders_by_its_rows_at(&self, phase: Phase) -> bool {
        self.orders_by_its_rows() && self.orders_at(phase)
    }

    /// Whether this scorer places a keyed request by itself
    /// ([`Self::own`]); the default is no. The engine reads it once per
    /// profile when it is built, and asks such a scorer first where it is
    /// the profile's one scorer.
    fn owns(&self) -> bool {
        false
    }

    /// The rows of a request this scorer places by itself, with no pool
    /// read whole, over a pool whose host lists its engines
    /// ([`PoolFacts::engines`]): it finds the request's rows by its own
    /// rule, asks `keep`, every filter of the profile, about each row it
    /// reads, and leaves in `kept` the rows it hands out, the pick first
    /// and its alternates after it, each one kept by `keep` and none
    /// twice. The rows it hands out are the ones the profile's run would,
    /// in its order: only the rows read differ. On `false` nothing is
    /// decided, what `kept` holds is dropped and the profile's run
    /// decides: the scorer places nothing by itself, the request or the
    /// pool gives it nothing to go by, or its rule ran out. It reads no
    /// value of the seed's stream.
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

    /// [`Self::own`] for a host that reads a row when it is asked about
    /// one, and writes none ahead of the decision. The scorer finds the
    /// request's workers by its own rule and learns from `place_of` where
    /// each stands in the pool, which holds `rows` rows: `None` for a
    /// worker that is no row of it, and for every worker of a pool where
    /// two rows carry one id ([`PoolRows::place_of`]), which so names no
    /// row. It asks `keep`, every filter of the profile, about each place
    /// once, and of as many places as its rule goes through: the hook
    /// bounds no walk. Returns how many rows it hands out: the places
    /// `keep` kept, in the order it was asked, the pick first and its
    /// alternates behind it. They are the rows the profile's run over the
    /// whole pool hands out, in its order. `0` where it places nothing by
    /// itself or its rule ran out: the profile's run decides. It reads no
    /// value of the seed's stream. The default places nothing.
    ///
    /// The engine reaches this hook through the one held to its most
    /// ([`Self::own_by_place_most`]), which as provided is this one: a
    /// scorer written before that bound keeps working, and a scorer writes
    /// one of the two. A scorer that states this hook by the other writes
    /// the other too: as provided, each would ask the other without end.
    fn own_by_place(
        &self,
        _facts: &RequestFacts<'_>,
        _rows: usize,
        _place_of: &dyn Fn(WorkerId) -> Option<u32>,
        _keep: &mut dyn FnMut(u32) -> bool,
    ) -> usize {
        0
    }

    /// [`Self::own_by_place`] held to the most rows it hands out: the
    /// engine asks this hook alone, and a scorer writes one of the two.
    /// `most` is one or more and [`MAX_TARGETS`] at the most: one for a
    /// caller that reads the first row handed out and no other, and
    /// [`MAX_TARGETS`] for every other. Returns how many rows it hands
    /// out, `most` at the most: the places `keep` kept, in the order it
    /// was asked, the pick first and its alternates behind it. It asks
    /// about no place behind the one that makes them `most`. They are the
    /// first rows the profile's run over the whole pool hands out, in its
    /// order.
    ///
    /// As provided it is [`Self::own_by_place`], which bounds no walk: a
    /// scorer written before the bound keeps working, and decides as it
    /// did. Where `most` is one and its rule names more, the engine reads
    /// the first row it keeps and counts each row behind it as kept,
    /// unread. A scorer that ends its walk at `most` writes this hook, and
    /// states the other by it at [`MAX_TARGETS`].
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

    /// How this scorer's values lie ([`ScoreSpread`]), asked once when the
    /// engine is built. A scorer that writes levels is a rank where its weight
    /// outweighs every stage behind it: a plain decision then asks those stages
    /// of the rows at its ceiling alone, where they fill the decision's targets
    /// and are at most half of the rows it was asked of, where each of those
    /// stages orders nothing or answers for a front alone
    /// ([`Self::front_wise`]), and where at most one of them that is no rank
    /// orders the rows. For a caller that reads the decision's first target
    /// and no other, one row at the ceiling is such a front, and the rows in
    /// front are the decision's targets. A stage that cannot promise its
    /// levels says nothing, the default.
    fn spread(&self) -> ScoreSpread {
        ScoreSpread::Any
    }

    /// As [`Self::score`], with what the answer left in front ([`ScoreFront`]),
    /// over three lists: the pool, the kept rows, which are the rows
    /// [`Self::score`] is handed, and the rows asked, a part of the kept
    /// rows in their order. `out[i]` is the score of `asked[i]`: a stage
    /// may read a kept row it is not asked of, and writes the rows asked
    /// alone. A plain decision asks it of a stage that is a rank
    /// ([`Self::spread`]), of every kept row: the two lists are one there,
    /// and it reads nothing of the scores where every row stands alike. It
    /// asks it too of a stage behind a rank, of the rows the rank put in
    /// front, which says there that it must be asked whole
    /// ([`ScoreFront::Whole`]) where it does not answer for them alone. A
    /// scorer that says its front has one body behind both entries, so a
    /// row scores alike by either. It says the word from what that body
    /// knows, or reads it off the scores ([`ScoreFront::of`]). A debug build
    /// checks the word against the scores. The default scores the rows
    /// asked and says nothing.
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

    /// Whether this scorer says what a pick's first target holds of its
    /// request ([`Self::said`]); the default is no. No entry of the engine
    /// reads it: an entry states a pick's overlap itself, from the rows the
    /// decision was given ([`Pick::overlap`]).
    fn states_overlap(&self) -> bool {
        false
    }

    /// What `row` holds of the request ([`Overlap`]), asked behind the
    /// decision that picked the row, on the thread that made it, and once
    /// a decision: a stage may spend what its pass judged by on the first
    /// call, so a second row asked of the same decision may read no margin
    /// held. The default says nothing.
    ///
    /// No entry of the engine asks it: an entry states a pick's overlap
    /// itself, from the rows the decision was given ([`Pick::overlap`]),
    /// and not by this word.
    fn said(&self, _facts: &RequestFacts<'_>, _candidates: &[Candidate], _row: u32) -> Overlap {
        Overlap::default()
    }

    /// What the host must feed for this scorer to mean anything. A scorer
    /// that reads the affinity column ([`RequestFacts::affinity`]) declares
    /// [`Needs::affinity`]; one that does not may be handed an empty
    /// column, which reads as nothing held. So with the request's block
    /// hashes: a stage that reads them declares [`Needs::token_hashes`] or
    /// [`Needs::text_hashes`], and one that declares neither may be handed
    /// none.
    ///
    /// Asked only while the stage's generation is built, perhaps more than
    /// once there. The answer stands for that generation: no decision and
    /// no membership write asks.
    fn needs(&self) -> Needs {
        Needs::default()
    }

    /// Whether the scorer reads a fact of the request it scores for
    /// beside the request's seed ([`RequestFacts::seed`]) and the
    /// decision's instant ([`RequestFacts::now_micros`]): yes by default.
    /// A scorer that reads the rows it is handed and nothing else of the
    /// request answers no. [`RequestFacts::in_flight`] reads a row.
    ///
    /// Where every scorer and the picker of a profile answer no
    /// ([`Picker::reads_request`]), the engine of a gateway's own process
    /// decides a plain request of that profile's place with no request
    /// made (`Engine::alone_for`). The stages are then handed facts that
    /// state the request's model, its phase, its seed, the instant, its
    /// budget and the sizes of its prompt, and every other fact at its
    /// default: a stage that answers no and reads another fact reads that
    /// default.
    ///
    /// Asked where an engine is built, as [`Self::needs`] is: no decision
    /// asks.
    fn reads_request(&self) -> bool {
        true
    }

    /// Whether the scorer weighs load against affinity by a gate of its
    /// own: it places a request by who holds its prefix, and its gate
    /// bounds where it sends the request by the workers' load. The default
    /// is no.
    ///
    /// Under a binding that steers, a pair's prefill profile with such a
    /// scorer runs with the overload veto lifted
    /// ([`Constraints::overload_lifted`]). The veto would move a request
    /// off its holder each time that worker crosses a threshold, and the
    /// gate already answers a worker loaded too far. What a stage is fed
    /// says nothing of a gate: one that reads the affinity column
    /// ([`Self::needs`]) and answers no here keeps the veto for its
    /// profile.
    ///
    /// Asked where an engine is built, as [`Self::needs`] is: no decision
    /// asks.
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

    /// Whether the stage places a request at the place its caller states
    /// for the routing value's own text on a ring the caller lends
    /// ([`RequestFacts::ring`]): the hash ring that is keyed by no prefix.
    /// What makes a request for its caller states that place under such a
    /// stage ([`Engine::states_key_place`]): another form of the ring is
    /// asked for another text, and says which
    /// ([`Self::places_by_heads`]). A stage that reads a ring
    /// ([`Scorer::needs`]) and answers `false` here is taken for such a
    /// form.
    fn places_by_key_text(&self) -> bool {
        false
    }

    /// How the stage cuts a request into the heads it places it by on a
    /// ring its caller lends ([`RequestFacts::ring`]): the prefix form of
    /// the hash ring, which reads where a head stands
    /// ([`crate::policies::consistent_hashing::LentRing::head_position`])
    /// and never where the routing value's own text does. What makes a
    /// request for its caller states a place for each head under such a
    /// stage ([`Engine::states_head_places`]). `None` from every other
    /// stage. The answer stands for the stage's generation, as
    /// [`Self::needs`] does: it is asked at most once where an engine is
    /// built, and no decision asks.
    fn places_by_heads(&self) -> Option<HeadRule<'_>> {
        None
    }

    /// The warm-up ruling this stage applies, where it applies one: what a
    /// host that names a pool's warming rows enters
    /// ([`WarmUpRule::list_warming_rows`]). No other stage holds one.
    fn warm_up_rule(&self) -> Option<WarmUpRule> {
        None
    }

    fn match_threshold(&self) -> Option<f32> {
        None
    }

    /// Whether this scorer reads the active decision's session-table pins. The engine asks once
    /// at build and arms them for the record it hands the scorer: a wrapper hands that record on.
    fn reads_session_pins(&self) -> bool {
        false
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
    /// How many survivors, from the front, the picker compares.
    pub compared: usize,
    /// How many survivors behind those follow the pick as alternates.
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

    /// The first `compared` survivors are compared, and the next
    /// `alternates` follow the pick as alternates.
    #[must_use]
    pub const fn new(compared: usize, alternates: usize) -> Self {
        Self {
            compared,
            alternates,
        }
    }
}

/// The most rows a decision that draws its one or two picks first
/// ([`Picker::draw_first`]) may see refused before it stops drawing: the
/// bound those pickers count against. Such a draw asks the filters about no
/// more rows than the targets it hands out and these, and a decision about
/// no more than those and the whole pass's. A picker that draws a sample
/// counts none: its own draws, twice the sample, bound what it asks.
pub const DRAW_BOUND: u32 = 8;

/// The smallest pool at which a decision draws first for speed, set by
/// run. A draw pays more than the whole pass for each row it asks about, so
/// a small pool is read whole where the two place a request by one rule
/// (the last two paragraphs name the pickers whose draw is asked under it). With
/// every row ready the draw reads faster than the pass from eight rows on,
/// and with one row in seventeen not ready from sixteen, for every built-in
/// that draws: sixteen is the first size the `draw` bench reads at which it
/// wins on both. Rows refused do not move
/// this size, and under twice this size they can cost more than the draw
/// gains: with every second row refused, a pool under 32 rows can pay more
/// than its whole pass: under a picker that draws two rows, and under
/// `round_robin` too in a whole decision with its view's build. The bench's
/// cells `power_of_two/half/16` and `power_of_two/half/32` hold that shape
/// and where it ends.
///
/// A picker that takes turns ([`Picker::takes_turns`]) is asked to draw
/// under this size too, over a pool that lends its own word
/// ([`PoolFacts::word`]): its draw takes the list's own turn, which the
/// whole pass does not, so there the size is no matter of speed.
///
/// A picker that draws two rows is asked under this size too, from eight
/// rows, by a host that writes a row's record when the decision asks about
/// the row (`WRITTEN_PAIR_FROM`): there a draw saves the records it does
/// not write, and it is asked only where its pick of a seed is the pass's.
pub const DRAW_FROM: usize = 16;

/// The pool size from which a profile whose leading stages are ranks is
/// decided by rank ([`Scorer::spread`]); a smaller pool is asked whole. Rows
/// stand in front where four fill the targets and are at most half, so in a
/// small pool a front spares the stages behind few rows, four at eight rows,
/// while a decision with no row in front pays for the ranks' reading: at
/// eight rows 67 instructions, and 1.04 to 1.09 of the whole pass by time.
/// The size is the draw's ([`DRAW_FROM`]): a decision reads one floor for
/// both.
///
/// The engine's own call is asked by rank under this size too on its first
/// ask, where it reads the decision's first target and no other: one row in
/// front is then a front, and spares the stages behind every other row.
pub(crate) const RANK_FROM: usize = DRAW_FROM;

// A decision compares the pool's size with one floor for the draw and the
// ranks.
const _: () = assert!(RANK_FROM == DRAW_FROM);

/// What a picker draws ([`Picker::unit`]). Further units add their cases:
/// a picker names its own, and a `match` outside this crate keeps an arm
/// for the rest.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum DrawUnit {
    /// A row: a worker, or one rank of a data-parallel worker.
    #[default]
    Row,
    /// An engine: a worker, or the ranks of a data-parallel worker
    /// together. Over a pool whose host lists its engines
    /// ([`PoolFacts::engines`]) the picker's draw is over them, and the
    /// decision reads the rows of the engine it takes and of no other.
    /// Over any other pool the picker draws rows.
    Engine,
}

/// Turns the survivors into ordered targets, in two steps the engine runs
/// around the scorers: `narrow` names the set the picker compares, the
/// scorers are handed that set alone, and `pick` orders it. `scores[i]`
/// belongs to `kept[i]` and `band` is the profile's tie band; the picker
/// pushes its pick first and its alternates after it, and allocates nothing.
pub trait Picker: Lifecycle + Debug {
    /// The picker's one name for its whole life. The registry asks it of a
    /// factory that takes no parameter, once, and the validator of each
    /// picker it takes from a factory. The engine asks it where it is
    /// built, to tell the crate's own pickers, and at a shed: a request
    /// the picker gave no target is declined under it. It asks it too
    /// where an apply compares a new profile with the standing one, and
    /// where it names the stages of a decision it explains.
    fn name(&self) -> &'static str;

    /// Names the set the picker compares, before the scorers run: it moves
    /// that set to the front of `kept` and says how many survivors behind it
    /// follow the pick as alternates. It permutes `kept` and writes no other
    /// value. A survivor the picker passed over is handed to no scorer, so
    /// it moves no input of a built-in's estimate. The affinity stages
    /// read the rows a host named fastest where the compared set stands
    /// ascending: a row asked behind the one before it costs a search.
    /// The default compares every survivor.
    fn narrow(
        &self,
        _facts: &RequestFacts<'_>,
        _candidates: &[Candidate],
        kept: &mut [u32],
    ) -> Shortlist {
        Shortlist::all(kept.len())
    }

    /// Orders the rows it is handed. The engine hands the set `narrow` left
    /// and no other survivor. A caller that scored every survivor may hand
    /// them all, as a plugin picker does to its fallback: the picker's whole
    /// rule then runs here, and a picker that compares a part takes that
    /// part itself, by the draws its narrowing would have made. The scores
    /// on that path are the pool's: every survivor was scored, so the part
    /// is compared by scores a worker outside it has moved. A profile that
    /// wants the estimate made over the part names the narrowing picker as
    /// its picker.
    fn pick(
        &self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        kept: &[u32],
        scores: &[f32],
        band: TieBand,
        out: &mut Targets,
    );

    /// Whether the picker draws first ([`Picker::draw_first`]); the default
    /// is no. The engine reads it once per profile when it is built, and
    /// asks such a picker to draw over a pool of [`DRAW_FROM`] rows or more,
    /// and over a smaller one where its draw is a turn
    /// ([`Picker::takes_turns`]) or a pick of two before the records of the
    /// pool are written ([`DRAW_FROM`]'s last paragraph).
    fn draws_first(&self) -> bool {
        false
    }

    /// The unit the picker draws ([`DrawUnit`]); a row by default. The engine
    /// reads it once per profile when it is built. A picker that says the
    /// engine draws first ([`Picker::draws_first`]) and compares two rows:
    /// it is handed the two rows that stand for the engines drawn, through
    /// [`Picker::order_drawn`], and the engine of the first target it
    /// pushes is the one taken.
    fn unit(&self) -> DrawUnit {
        DrawUnit::Row
    }

    /// Finds the rows the picker hands out without the survivors' list: it
    /// draws rows of `candidates` by its own rule and asks `keep`, every
    /// filter of the profile, about each. On `true`, `kept` holds the rows
    /// it hands out, each one kept by `keep` and none twice: the scorers are
    /// handed them and [`Picker::order_drawn`] orders them. On `false`
    /// nothing is decided, what `kept` holds is dropped and the whole pass
    /// runs: the picker does not draw first, its rule leaves this request to
    /// the pass, as a rotation leaves a retry, or its bound ran out before it
    /// held its pick ([`DRAW_BOUND`] refused rows, a smaller bound of the
    /// picker's own, or a sample's draws). A
    /// draw that keeps nobody says
    /// nothing of the pool: the pass alone sheds. `draw` is the seed's stream: the
    /// picker takes its values from it and from nowhere else, and whatever
    /// follows the draw reads the stream past them, or as it came where the
    /// picker drew from a copy to hand out the whole pass's own pick.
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

    /// [`Picker::draw_first`] by rank among `open` places, or by position if the view cannot narrow them.
    /// Return the number of retries, including lost ranks, or `None` to run the pass.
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

    /// Orders the rows [`Picker::draw_first`] left in `kept`; `scores[i]`
    /// belongs to `kept[i]`. The default is [`Picker::pick`] over them. A
    /// picker whose `pick` would draw or turn again hands them out as it
    /// drew them.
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

    /// Whether the rows a host named in the affinity column's place
    /// ([`AffinityRows`]) join the rows this picker draws first: the
    /// engine keeps, behind the rows drawn, each named row every filter
    /// keeps, and hands the stages the drawn rows' mean in flight, so a
    /// named row does not move the mean it is judged against. The engine
    /// asks such a picker to draw for a request that names rows in the
    /// column's place, and for no other unless the picker also opts in via
    /// [`Picker::draws_without_named`] and no stage declares
    /// [`Needs::affinity`]. Under a scorer that weighs every
    /// holder ([`Scorer::weighs_every_holder`]) it asks only where neither
    /// list of those rows is longer than the profile's sample. The default
    /// is no: what the picker drew is all it compares.
    fn joined_by_named(&self) -> bool {
        false
    }

    /// Whether a picker the rows named join ([`Picker::joined_by_named`])
    /// draws for every request when no stage of its profile declares
    /// [`Needs::affinity`]. The default is no: a joined picker draws only
    /// for a request that names rows.
    fn draws_without_named(&self) -> bool {
        false
    }

    /// Whether the picker takes its targets from the best of the rows it is
    /// handed and reads no row behind them. A profile's ranks may then hand
    /// it the rows they put in front alone, with the sums every stage gave
    /// them: each row behind lies under every row in front by more than
    /// the tie band. One row in front for a caller that reads the
    /// decision's first target and no other is that target, and is handed
    /// to no picker. The default is no: a picker may read
    /// every score, so its profile asks every row every stage. The engine
    /// reads it once per profile when it is built.
    fn front_wise(&self) -> bool {
        false
    }

    /// Whether the picker compares every row it is handed and takes its
    /// targets from the best scores among them, in their order: it narrows
    /// to no set of its own and draws between equal scores alone. A
    /// profile whose one scorer places a request by itself
    /// ([`Scorer::own`]) may then hand out that scorer's rows, the ones
    /// this picker would take. The default is no: a picker that narrows,
    /// samples or draws does not follow a scorer's order.
    fn takes_best(&self) -> bool {
        false
    }

    /// What the host must feed for this picker to mean anything. A picker
    /// that reads the affinity column ([`RequestFacts::affinity`]) declares
    /// [`Needs::affinity`]; one that does not may be handed an empty
    /// column, which reads as nothing held. So with the request's block
    /// hashes: a stage that reads them declares [`Needs::token_hashes`] or
    /// [`Needs::text_hashes`], and one that declares neither may be handed
    /// none.
    ///
    /// Asked only while the stage's generation is built, perhaps more than
    /// once there. The answer stands for that generation: no decision and
    /// no membership write asks.
    fn needs(&self) -> Needs {
        Needs::default()
    }

    /// As [`Scorer::reads_request`], for a picker: whether it reads a fact
    /// of the request it picks for beside the request's seed and the
    /// decision's instant. Yes by default.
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

    /// Whether the picker leaves the placement to its binding's sessions
    /// assignment (the `manual` picker): the engine reads it once per
    /// profile when it is built, and places such a profile's requests
    /// through the assignment's stage without asking the picker.
    fn by_assignment(&self) -> bool {
        false
    }

    /// Whether the picker places a request over a pool's workers by itself
    /// ([`Picker::pick_alone`]): its own rule is its whole pick, and it
    /// reads no row, no score and no count. A caller that keeps a worker's
    /// health on the worker and holds every other rule of a placement
    /// itself asks such a picker for one pick and nothing else of a
    /// decision ([`Engine::place_for`]). The default is no. The engine reads
    /// it where such a caller asks for a place's profile, and at a pair's
    /// decode decided again under a scorer: of the call's decode profile
    /// ([`Engine::decide_decode`]), and of the decode's shadow profile asked
    /// beside that call. It reads it at no other decision.
    fn picks_alone(&self) -> bool {
        false
    }

    /// Whether each pick takes the next turn of an order the picker keeps,
    /// as a rotation's does: a second pick for one request spends a turn
    /// that serves no request. Such a picker's draw ([`Picker::draw_first`])
    /// must read no value of the seed's stream: the engine hands it the
    /// request's own seed and asserts in a debug build that none was read.
    /// The default is no. The engine reads it at a pair's decode decided
    /// again, handed the decode of the pair's first decision: of the call's
    /// decode profile ([`Engine::decide_decode`]), and of the decode's
    /// shadow profile asked beside that call. It reads it once at its build
    /// too, for a profile that draws for every request. The row such a
    /// picker's draw lands on is its rule's answer, so the draw is asked at
    /// every pool size over a pool that lends its own word
    /// ([`PoolFacts::word`]), and a session a sessions rule leaves to the
    /// profile ([`Assignment::Delegate`]) takes the pool's turn.
    ///
    /// The engine reads it of every profile's picker once more at its
    /// build, bound or not. The call that places a request in a host's
    /// own process holds a single request by that reading, and a pair or
    /// an encode request by the reading of its binding's two pickers. So a
    /// picker must answer the same for its life: one that answers another
    /// behind the build is not heard there.
    ///
    /// Under such a picker that call asks a single request's rule of
    /// every worker of its list ahead of the first decision, unless the
    /// request names its worker. Where the rule refuses a worker and
    /// takes another, the request's turn goes among the workers the rule
    /// takes, and the request takes no turn of the whole pool. Under the
    /// crate's own rotation a first attempt that states no demand is then
    /// one pick among those workers. Under a host's own picker the whole
    /// decision decides it, as it decides a retry. So it does, under
    /// either, for a model whose first binding asks a fact of the request:
    /// the call finds such a request's binding by the request's own facts
    /// and holds it by the reading of that binding's picker. A binding's
    /// canary decides the requests it takes, so a single request is held
    /// where its binding's picker takes turns, or the canary's: the whole
    /// decision decides it, unless both are the crate's own rotation.
    ///
    /// A pair, and an encode request, is held where a picker that may
    /// decide a side of its pair takes turns: one decision of a pair turns
    /// both lists. The call asks its rule of every prefill and then of every
    /// decode ahead of the first decision, unless the request names its
    /// worker. A list of which the rule refuses a worker and takes
    /// another is decided whole among the workers it takes: the crate's
    /// own rotation turns them by a rotation of their own, and a host's
    /// own picker is asked for its pick among those workers alone. A
    /// list of which it refuses none takes the turn a request with no
    /// rule takes. Where the rule takes no worker of a list, or no
    /// prefill that pairs with a decode, the call holds nothing: its
    /// first decision is made over the lists whole. That decision takes
    /// no turn of a list. The crate's own rotation turns such requests
    /// by a rotation of their own there. A host's own picker is asked for
    /// its pick over the workers its stages keep, and never for its draw:
    /// the turn that pick takes is the picker's to say. A decision behind
    /// the first is made among the rule's workers, as any held request's.
    fn takes_turns(&self) -> bool {
        false
    }

    /// One pick over `pool` by the picker's own rule alone
    /// ([`Picker::picks_alone`]). `keep` asks the caller's test of the
    /// worker at a position of the pool: one read of that worker. `Some`
    /// is the position picked, which `keep` kept. `None` where the rule
    /// kept no worker. A rule that did not ask every worker, as a rotation
    /// whose one turn lands on a refused worker, leaves the pool to its
    /// caller, which reads it whole and asks [`Picker::pick_among`] of the
    /// workers that pass. A rule that asked every worker settles it
    /// ([`Picker::asks_every_worker`]). The default picks nobody.
    ///
    /// A picker that takes turns ([`Picker::takes_turns`]) steps the
    /// pool's word once in this pick, where the pool holds a worker. Where
    /// neither the pick nor the caller's pass keeps a worker, a caller that
    /// runs a whole decision behind the pick steps the word back by one
    /// first, under a profile that draws the pool's turn in its whole
    /// decisions ([`Picker::draw_first`]). The draw behind it takes the
    /// request's one turn where it steps the word: a request that draw
    /// leaves ahead of the word takes no turn of the pool. A caller that
    /// runs no decision behind the pick keeps the turn.
    ///
    /// The pool handed may be a part of a list: the workers a binding's
    /// labels leave of it, in the list's order, with the list's own word.
    /// The engine asks so of the crate's own pickers that step no word of
    /// a list, by the word of the builder that made them, and of no other
    /// picker. The crate's own rotation is never asked it over such a
    /// part: its turn there is its pick among a set
    /// ([`Picker::pick_among`]). A host's own picker is asked it over a
    /// whole pool alone.
    fn pick_alone(
        &self,
        pool: &PoolWord<'_>,
        keep: &mut dyn FnMut(usize) -> bool,
    ) -> Option<usize> {
        let _ = (pool, keep);
        None
    }

    /// Whether [`Picker::pick_alone`] asks `keep` of every worker of the
    /// pool before it picks nobody, as a scan in the pool's order does and
    /// a rotation's one turn does not. Its `None` then says that no
    /// worker of the pool passes, and the caller does not read the pool a
    /// second time to learn it. The default is no.
    fn asks_every_worker(&self) -> bool {
        false
    }

    /// The pick among the `passed` workers a whole pass left, as a place in
    /// their list, which stands in the pool's order. `set` names the set
    /// of them: a picker that keeps a rotation a set turns that set's own.
    /// Asked with one worker or more. The default takes the first.
    ///
    /// `set` is a name and nothing else: one word for one set of workers,
    /// call after call, and nothing of a worker is read out of it. Over a
    /// list the engine keeps records of, which is every list its host
    /// lends, it is made of the rows of the workers that passed: each
    /// one's id and DP rank, in the list's order. The crate's own rotation
    /// names the rows a whole decision kept the same way, so one set of
    /// workers turns one rotation on both roads, and a worker registered
    /// again at its address keeps its set's name. Over a caller's own
    /// list the engine keeps no record, and the name is made of the
    /// workers' handles: such a list keeps names of its own.
    ///
    /// The pass is a pool's, behind a pick that left the pool open
    /// ([`Picker::pick_alone`]). For the crate's own rotation it is also
    /// the pass over the workers a request's rule takes, where the call
    /// held the request to them ([`Picker::takes_turns`]). A host's own
    /// picker is not asked there: its whole decision decides such a
    /// request.
    fn pick_among(&self, set: u64, passed: usize) -> usize {
        let _ = (set, passed);
        0
    }
}

/// A pool as a picker that places over its workers by itself is handed it
/// ([`Picker::pick_alone`]): its size and its own word.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct PoolWord<'a> {
    /// How many workers the pool holds, in an order that stands for as long
    /// as the pool does.
    pub rows: usize,
    /// The pool's own word, kept by the caller beside the pool for as long
    /// as the pool stands, for the picker that places over it: a rotation
    /// counts its turns in it, so the pool's rotation is found with the
    /// pool and no table is looked up. It starts at a position the caller
    /// drew.
    pub word: &'a AtomicU64,
}

impl<'a> PoolWord<'a> {
    /// A pool's size and its own word. It takes every field whose silence
    /// would change an answer with no word, and neither of these has a neutral
    /// value: a later field with a true neutral value joins by assignment. A
    /// program that implements [`Picker::pick_alone`] builds one to call its
    /// picker. It checks nothing. Code outside this crate starts here: the
    /// record gains fields, so no literal of it builds there.
    #[must_use]
    pub const fn of(rows: usize, word: &'a AtomicU64) -> Self {
        Self { rows, word }
    }
}

/// Per-decision state a stage set keeps across the stages of one profile
/// (a plugin's `decision` resource over the view): the engine opens it once
/// before the profile's first stage of a decision reads it and closes it
/// after the last, on every path out, so a stage set used by several stages
/// of one profile, or asked row by row, reads one state. The unwinding path
/// is one of them: when a scope panics at its open, the engine closes the
/// scopes whose open returned, and neither that scope nor any after it.
/// So a `close` always follows an `open` that returned, and an `open`
/// that stops half-way undoes what it did itself. Its twin is the
/// implementer's: a `close` that stops half-way leaves its scope closed,
/// so it forgets what it holds open before a step that may not return. A
/// `close` that panics keeps no other scope open: the engine runs every
/// close it owes, each under a catch, and the first panic of the decision
/// is the one the host sees. A built-in stage holds none; the profile's flag
/// ([`Profile::scoped`]) is read once in the engine, so a profile without
/// one pays nothing per decision.
pub trait DecisionScope: Send + Sync + Debug {
    fn open(&self, facts: &RequestFacts<'_>, candidates: &[Candidate], pool: &PoolFacts<'_>);

    fn close(&self);

    /// The longest a decision waits for one answer behind this scope, in
    /// microseconds: a plugin's own frame. `0`, the default, where it
    /// waits for none. A shadow profile is asked only of a request that
    /// has the frames of its scopes left, one a stage that holds one,
    /// beside the floor of every shadow ([`Engine::shadow`]), a pair's
    /// side by its own shadow profile's: a shadow's answer is only
    /// counted, and the request keeps its budget for the answer that
    /// serves it.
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
    /// A scorer with its weight: the record's two fields, so nothing is left
    /// for a caller to assign today. Code outside this crate starts here:
    /// the record gains fields, so no literal of it builds there. The
    /// scorer's name is not checked here ([`Engine::new`]).
    #[must_use]
    pub fn of(scorer: Box<dyn Scorer>, weight: f32) -> Self {
        Self { scorer, weight }
    }

    /// The stage's share of the weights of a profile whose one scorer it
    /// is, as the whole pass folds it into a score ([`combine`]): the
    /// weight times its own inverse. A weight's share of itself need not
    /// be one, and under a weight too small to invert it is not finite.
    /// What places a request in front of the whole pass writes its scores
    /// by this share, and only where it is finite.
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
    /// A profile of one picker, with no filter and no scorer: a caller
    /// assigns the two lists over it. Code outside this crate starts here:
    /// the record gains fields, so no literal of it builds there. The
    /// stages' names are not checked here ([`Engine::new`]).
    #[must_use]
    pub fn of(name: String, picker: Box<dyn Picker>) -> Self {
        Self {
            name,
            filters: Vec::new(),
            scorers: Vec::new(),
            picker,
        }
    }

    /// What this profile's stages read from the host beyond the facts every
    /// view carries: every stage of every kind, so a stage that reads the
    /// affinity column as a filter or as the picker counts as one that
    /// scores does, and a host that fills the column where
    /// [`Needs::affinity`] is declared leaves it empty only where nothing
    /// reads it. The engine's summary ([`Engine::needs`]) adds the view's
    /// own list of headers.
    pub fn needs(&self) -> Needs {
        let filters = self.filters.iter().map(|f| f.needs());
        let scorers = self.scorers.iter().map(|w| w.scorer.needs());
        let needs = filters.chain(scorers).fold(self.picker.needs(), Needs::or);
        // A sample is the need of a profile that may draw. Under a stage
        // that is not row-wise the pool is read whole, and lists capped at
        // the sample would hide holders from that pass.
        Needs {
            sample: if draws_first(self) { needs.sample } else { 0 },
            ..needs
        }
    }

    /// The rulings of this profile's warm-up stages ([`Scorer::warm_up_rule`]),
    /// in the stages' order.
    fn warm_rules(&self) -> impl Iterator<Item = WarmUpRule> + '_ {
        let stages = self.scorers.iter();
        stages.filter_map(|stage| stage.scorer.warm_up_rule())
    }

    /// Whether a scorer of this profile weighs every holder of a request
    /// ([`Scorer::weighs_every_holder`]).
    fn weighs_every_holder(&self) -> bool {
        let mut scorers = self.scorers.iter();
        scorers.any(|stage| stage.scorer.weighs_every_holder())
    }

    /// The cap of each list of rows a host names in the affinity column's
    /// place for a decision of this profile ([`Engine::affinity_rows_cap`]).
    /// The first of these that holds says it: `0` where it is named no
    /// row, as where it takes no sample and shows its rows to a plugin;
    /// [`u32::MAX`] where it takes no sample, or a scorer of it weighs
    /// every holder beside one; else its sample.
    fn named_cap(&self) -> u32 {
        let needs = self.needs();
        let mut rules = self.warm_rules();
        let first = rules.next();
        let one = first.is_none_or(|first| rules.all(|rule| rule == first));
        if !(needs.affinity && one) {
            return 0;
        }
        match needs.sample {
            // A profile that shows its rows to a plugin takes no sample.
            0 if self.scoped() => 0,
            0 => u32::MAX,
            // The sample stands, and the lists are named whole beside it.
            _ if self.weighs_every_holder() => u32::MAX,
            sample => sample,
        }
    }

    /// Whether the filters may be asked of a row ahead of its naming
    /// ([`Engine::keeps_for`]), where `folded` says the engine holds every
    /// one of them as one test. Each answers row by row, and where they are
    /// asked by a call no stage holds a scope the call would run ahead of.
    /// None declares what the door writes behind the test, the naming's
    /// column or the key's counts: ahead of them no row holds either, and
    /// such a filter would refuse the holders it keeps once they are
    /// written. Asked once, at the engine's build.
    fn asked_by_row(&self, folded: bool) -> bool {
        let behind = |needs: Needs| needs.affinity || needs.session_in_flight;
        let later = self.filters.iter().any(|filter| behind(filter.needs()));
        let called = || !self.scoped() && self.filters.iter().all(|filter| filter.row_wise());
        !later && (folded || called())
    }

    /// Whether a scorer of this profile reads sent prefixes and no cache
    /// events (`Engine::reads_sent_alone_for`): asked of its scorers at
    /// the engine's build.
    ///
    /// The cache events meant are a request's holders, which a scorer
    /// reads from the index where it declares token hashes beside the
    /// events. One scorer that reads them there has the index name a
    /// single request of token ids alone where the model's index holds a
    /// block, and keeps the index's holders first for every other
    /// request, whatever another reads. A scorer that reads the events for
    /// a row's warm-up reads no holder and turns nothing here.
    fn reads_sent_alone(&self) -> bool {
        let needs = || self.scorers.iter().map(|stage| stage.scorer.needs());
        needs().any(|needs| needs.sent_prefixes)
            && !needs().any(|needs| needs.events && needs.token_hashes)
    }

    /// Whether this profile reads a request's holders in a tree alone
    /// (`Engine::reads_tree_alone_for`): its scorers read sent prefixes
    /// alone ([`Self::reads_sent_alone`]), and neither a filter of it nor
    /// its picker reads a request's holders from the cache events. Any
    /// stage can turn it, a scorer, a filter or the picker: it is asked
    /// once, at the engine's build.
    ///
    /// It is a word of its own beside that one. The record of sent
    /// prefixes speaks by the scorers' word. This one is read where a
    /// host names the profile its rows under a tree index: no stage reads
    /// the index's holders, so the index is not asked for them.
    fn reads_tree_alone(&self) -> bool {
        let holders = |needs: Needs| needs.events && needs.token_hashes;
        self.reads_sent_alone()
            && !self.filters.iter().any(|filter| holders(filter.needs()))
            && !holders(self.picker.needs())
    }

    /// What a host names this profile's rows by ([`NamedBy`]), asked of
    /// its stages once at the engine's build. `folded` holds its filters
    /// as one test, where the engine holds every one of them itself.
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
            // The validator says a profile's accounting time behind the
            // build ([`Engine::accounts_within`]): no stage is asked it.
            accounting: 0,
            held,
        }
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

    /// Whether any stage may refuse a request by a report of leases
    /// ([`Filter::refuses_by_reports`]).
    fn refuses_by_reports(&self) -> bool {
        self.filters.iter().any(|f| f.refuses_by_reports())
            || self.scorers.iter().any(|w| w.scorer.refuses_by_reports())
            || self.picker.refuses_by_reports()
    }

    /// Whether a scorer of this profile places a request by the routing
    /// value's own text on a ring ([`Scorer::places_by_key_text`]): the
    /// hash ring keyed by no prefix. The spec's target source holds a
    /// request to the worker it names under such a profile alone. The
    /// engine keeps the word as a mark of the profile, and the validator
    /// asks it ahead of the engine's build.
    pub(crate) fn places_by_key_text(&self) -> bool {
        let mut scorers = self.scorers.iter();
        scorers.any(|stage| stage.scorer.places_by_key_text())
    }

    /// Opens every stage's scope over the view; the guard closes them. Out
    /// of line, so a profile without a scope keeps the engine's decision path
    /// as it was.
    #[cold]
    #[inline(never)]
    fn open<'a>(
        &'a self,
        facts: &RequestFacts<'_>,
        candidates: &[Candidate],
        pool: &PoolFacts<'_>,
    ) -> Opened<'a> {
        // While the scopes open, a guard of this function's own counts each
        // scope whose open returned: if an open unwinds, those are closed,
        // and neither the scope that panicked nor any after it.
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

/// The open scopes of one profile for one decision, closed on drop.
struct Opened<'a>(&'a Profile);

impl Drop for Opened<'_> {
    fn drop(&mut self) {
        close_scopes(self.0);
    }
}

thread_local! {
    /// Whether the thread is inside a shadow profile's run that opened
    /// scopes ([`ShadowRun`]).
    static SHADOW_RUN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A thread's mark, for as long as the value lives, that the run on it is
/// a shadow profile's whose scopes the engine opened: a single's
/// ([`Engine::shadow`]) or a pair's side's ([`Engine::open_side_shadow`]).
/// The request waits behind that run and behind the close of its scopes,
/// for an answer that is only counted. The budget a scope's open is handed
/// bounds the scope's calls. A stage kind that does more at a close than
/// forget the decision asks here, and keeps that inside what is left too.
/// The mark is the thread's, as a decision is: one is opened and closed on
/// one thread, and the mark stands from ahead of the opens until every
/// scope is closed.
pub(crate) struct ShadowRun {
    /// The mark as this run found it: a run inside another leaves it set.
    was: bool,
}

impl ShadowRun {
    /// Marks the calling thread until the value drops.
    fn enter() -> Self {
        Self {
            was: SHADOW_RUN.replace(true),
        }
    }

    /// Whether the calling thread is inside such a run.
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
    /// The session-table pins armed on this thread and the address of the request record they name.
    static ACTIVE_SESSION_PINS: std::cell::Cell<(usize, SessionPins)> =
        const { std::cell::Cell::new((0, [WorkerId(0); 2])) };
}

/// Arms `pins` for the record `facts` on the deciding thread until dropped.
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

/// The open scopes of a pair side's shadow profile for that side's run,
/// with the thread's mark of the run ([`Engine::open_side_shadow`]). The
/// fields drop in their order: the scopes close first, and the mark
/// stands until they are closed.
struct ShadowScope<'a> {
    _opened: Opened<'a>,
    _run: ShadowRun,
}

/// Closes every scope of the profile, each under a catch, so a close that
/// panics keeps no scope after it open. The first panic of the decision is
/// the one the host sees. Where one is already unwinding (a stage's, the
/// open of a pair's other side, or a close of that side's), a close's panic
/// stops here: let out, it would end the process. Where none is, the first
/// close's panic goes on once every scope is closed. A pair's decode side
/// closes first: where a close of each side panics, the decode side's goes
/// on and the prefill side's stops inside it. A payload that stops here is
/// released.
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

/// The scopes of one profile whose open returned while a decision opens
/// them: the first `returned` in the profile's order. Its drop closes those,
/// which is what the unwinding of a later scope's open runs; once every open
/// returned the count is cleared and `Opened` holds the scopes.
struct Opening<'a> {
    profile: &'a Profile,
    returned: usize,
}

impl Drop for Opening<'_> {
    fn drop(&mut self) {
        for scope in self.profile.scopes().take(self.returned) {
            // A close here runs inside the unwinding of a later scope's
            // open: a close that panics stops there, the rest are still
            // closed, and the open's panic is the one that reaches the host.
            contained(|| scope.close());
        }
    }
}

/// Runs `f` where a panic of it is to stop: on a path that is already
/// unwinding, where a second panic let out would end the process, and
/// behind a caught panic its caller resumes, where one let out would take
/// that panic's place. A panic of `f` stops here, and its payload is
/// released.
pub(crate) fn contained(f: impl FnOnce()) {
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        release(payload);
    }
}

/// The payloads [`release`] frees in a row: the caught one, then the
/// payload each drop before it raised. Two free a payload whose drop
/// panics once; the bound is what ends a drop that always raises another.
const RELEASE_DEPTH: usize = 4;

/// Frees a caught payload the engine does not resume. A payload's own
/// destructor can panic, and a panic let out here would end the process or
/// take the first panic's place: the drop runs under a catch of its own.
/// The payload of a drop that panicked is freed the same way, down to
/// [`RELEASE_DEPTH`] payloads in a row. Only the one past that depth is
/// forgotten, since its drop could panic in turn.
#[cold]
#[inline(never)]
pub(crate) fn release(payload: Box<dyn Any + Send>) {
    let mut next = Some(payload);
    for _ in 0..RELEASE_DEPTH {
        let Some(payload) = next.take() else { return };
        next = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload))).err();
    }
    std::mem::forget(next);
}

/// Per-decision scratch the framework owns; kept by the host per thread so a
/// decision allocates nothing after the first.
#[derive(Debug, Default)]
pub struct Scratch {
    single: Buffers,
    decode: Buffers,
    /// The prefill classes with a partner the decode profile keeps, sorted;
    /// once the prefill pool sheds, the decode classes its routable prefills
    /// pair with.
    classes: Vec<u32>,
    /// The decode classes of a pair table, a bit a class: the ones with a
    /// decode the decode profile keeps, then the ones the routable prefills
    /// pair with.
    marks: ClassBits,
    /// The prefill classes with an open first partner, sorted
    /// ([`FirstPartners`]). Where the pair is made among them they stand in
    /// `classes`, and this holds every class with a partner.
    firsts: Vec<u32>,
    /// Whether the last pair decision's decode side read first partners
    /// ([`FirstPartners`]): a pair made among them at its first decision,
    /// or a decode decided again among its held prefill's. The entry that
    /// chooses the partners writes it ([`Engine::decide_pair`],
    /// [`Engine::decide_decode`]), and the decode's shadow reads the same
    /// partners by it ([`Engine::shadow_side`],
    /// [`Engine::shadow_decode_later`]). It is what the decision chose and
    /// is never worked out of its pick: a pick the all-vetoed rule made
    /// past a doubt can name a first partner where every partner was read.
    among_first: bool,
    /// The encode side of an encode-pair decision, boxed: the entry moves
    /// one pointer out of the scratch while the pair entry holds the rest.
    encode: Option<Box<encode::EncodeScratch>>,
    /// What the last decision made through the keeping entry read of its
    /// session key, kept for the request's shadow ([`SessionsFound`]). A
    /// pair's prefill side that its rule places keeps its own here, where
    /// its binding names a shadow for the side ([`Engine::placed_side`]).
    sessions_found: SessionsFound,
    /// What the decode side of a pair read of its session key, kept for
    /// the side's shadow as the prefill side's is kept above: a reading
    /// of its own, since each side decides under a session of its own and
    /// the decode is decided behind the prefill. It stands in the place
    /// above for the decode's run and for its shadow's.
    decode_found: SessionsFound,
    /// The place of the binding the last decision made through the keeping
    /// entry by a request found, where that binding's own profile decided
    /// (`Engine::decide_keeping_by_request`). It is kept for the
    /// request's shadow, which reads its binding there and looks none up
    /// (`Engine::shadow_kept`). `None` where the binding's canary took
    /// the request and where no binding took it. That entry forgets the
    /// place before it first and writes it at each decision, and the
    /// shadow behind that entry reads it.
    ///
    /// A pair's decision keeps here the place of the binding it runs
    /// under, where that binding names a shadow for a side of its pair: a
    /// first decision's and a decode's decided again
    /// ([`Engine::decide_pair`], [`Engine::decode_again`]). Each writes it
    /// at its one lookup, whatever the binding's canary answers, and
    /// writes none for a binding that names no such shadow and for a
    /// request that no binding takes. So one read says whether a pair's
    /// side shadows may be due (`Scratch::sides_shadowed`). They read
    /// their binding there, right behind a decision that a profile made,
    /// and look none up (`Engine::shadow_found`).
    found: Option<u32>,
    /// Whether the keeping entry made the last decision with this scratch.
    /// Only a debug build keeps it, for the shadow's stop on a mix of the
    /// two entries ([`Engine::shadow`]).
    #[cfg(debug_assertions)]
    kept_last: bool,
    /// The list the last pair's decision or encode decision made with
    /// this scratch shed its request over, where it says one
    /// ([`Self::shed_over`]).
    shed_over: Option<ShedOver>,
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
    /// An encode request's encoders ([`Engine::decide_encode_pair`]): the
    /// overload veto left none of them open, and the shed is saturated.
    /// Or the places their host states for them hold the request off
    /// every encoder that takes it: that shed has no endpoint, under the
    /// places' name. A side of the pair that its own places hold off is
    /// shed under that name too: the prefills' side with no word, and the
    /// decodes' with its own ([`Self::Decodes`]). So a call that holds
    /// the pair to places tells the encoders' shed by this word.
    Encoders,
    /// A pair's prefills: of the prefills at the request's places that
    /// pair with a decode of the pool none stands as it is, its limit
    /// aside, and they are wholly over their thresholds. A prefill that
    /// pairs with no decode is no part of that list: the gateway's own
    /// selection holds no such prefill ([`vetoed::paired`]).
    Prefills,
    /// A pair's decodes, beside a prefill that pairs with a decode of the
    /// pool and stands: the whole decode list at the request's places is
    /// wholly over its thresholds, a decode that pairs with no prefill
    /// too.
    ///
    /// Or, of an encode decision ([`Engine::decide_encode_pair`]), the
    /// decodes its encode pass admits, where the places stated for the
    /// decode's side hold the request off every one of them: that shed
    /// has no endpoint, under the places' name, and names no side. A call
    /// that lent the decision the decodes its request's number counts
    /// reads the word there, and no other call does: every other reader
    /// asks it behind a shed as saturated alone. The pass's refusal of
    /// the prefills' places says no word.
    Decodes,
}

/// What a live decision under a sessions rule learned of its key, step
/// by step: the key's pins at its read, and the pins the table held
/// where its claim was not taken. Each is what the table held, never
/// an answer worked out of the live decision's own pick. The decision's
/// commit moves the pins, so its shadow asks for neither again: it takes
/// each at the step the live decision took it, against its own pins and
/// its own pick ([`Engine::shadow`]). The keeping entry writes it
/// ([`Engine::decide_keeping`]), and forgets the one before it first: the
/// scratch holds a reading of its last keeping decision alone. A side of
/// a pair that its rule places writes one of its own, where its binding
/// names a shadow for the side ([`Engine::placed_side`]).
#[derive(Clone, Copy, Debug, Default)]
struct SessionsFound {
    /// The request the reading is of: its key, its clock and its seed. A
    /// key of `0` is no reading: a present key is never `0`.
    key: u64,
    now_micros: u64,
    seed: u64,
    /// The key's pins as the table held them at the decision's read.
    pins: [WorkerId; 2],
    /// The decision's claim was not taken, and `standing` holds the
    /// table's answer. The read clears it, so no answer of an earlier
    /// reading is taken for this one's.
    stood: bool,
    /// The pins the table held where the decision's claim was not taken.
    standing: [WorkerId; 2],
}

impl SessionsFound {
    /// Whether the reading is of this request.
    fn is_of(&self, key: u64, facts: &RequestFacts<'_>) -> bool {
        self.key == key && self.now_micros == facts.now_micros && self.seed == facts.seed
    }

    /// Saves the key's pins read for `facts`.
    fn record(&mut self, key: u64, facts: &RequestFacts<'_>, pins: SessionPins) {
        self.key = key;
        self.now_micros = facts.now_micros;
        self.seed = facts.seed;
        self.pins = pins;
        self.stood = false;
    }

    /// Hold no reading.
    fn forget(&mut self) {
        self.key = 0;
    }
}

/// The buffers of one profile run: the survivors, the combined scores of the
/// set the picker compares, one scorer's stage and the survivors a soft
/// filter restores when it would leave nothing. A decision by rank lends
/// two of them more ([`Buffers::combine_ranked`]). A pair decision keeps the
/// prefill's apart from the decode side's, so the prefill's survivors stay
/// for the next prefill target.
#[derive(Debug, Default)]
struct Buffers {
    kept: Vec<u32>,
    scores: Vec<f32>,
    stage: Vec<f32>,
    /// Survivors saved before a soft filter runs, pair classes, and in
    /// `run_drawn_written` the row indices already written from the draw
    /// through fallback (including across the two asks of a `DrawLeft`).
    before_soft: Vec<u32>,
    /// The rows as they read with no doubt, for a pass that lifts the
    /// liveness veto over rows that carry one: the all-vetoed rule's
    /// ([`vetoed::emptied`]) and the pair default's ([`vetoed::paired`]).
    /// The first such pass sizes it, and no other decision writes it: one
    /// operation writes the rows, lends them and puts the buffer back
    /// ([`Self::with_undoubted`]).
    undoubted: Vec<Candidate>,
    /// The veto lifted for the rows a pass kept: the mark of its pick's
    /// trace ([`vetoed::steered`]). The all-vetoed rule writes it where it
    /// keeps rows ([`vetoed::emptied`]), and a pair's default writes its
    /// tier on both sides' buffers ([`vetoed::paired`]). No other pass
    /// clears it, so a decision that reads it clears it first: a keyed
    /// request's ([`Engine::keep`]), and a pair's for the prefill's buffer
    /// ([`Engine::decide_pair`]). There the pair's default alone writes it
    /// again. Each side's shadow reads on the prefill's buffer whether the
    /// default made the pair, and in which tier. The prefill's shadow
    /// leaves that mark as it found it ([`Engine::shadow_side`]).
    lifted: LiftedVeto,
    /// The pool size every buffer holds room for ([`Buffers::reserve`]).
    room: usize,
    /// Whether nobody reads the best rows of a trace made with these
    /// buffers: the word a front states to the scratch.
    unread: bool,
    /// Whether the caller of a decision made with these buffers reads its
    /// first target and no other: the word a front states to the scratch
    /// (`Scratch::first_alone`).
    first_alone: bool,
    /// What a front said of the rows it wrote whole, for the decisions it
    /// asks over them with these buffers (`Scratch::whole`).
    whole: WholeRows,
    /// Whether a pick made with these buffers for a pair's own side that
    /// its stages decide takes no turn of the rows it kept
    /// ([`stages_turnless`]): the word a front states to the scratch
    /// (`Scratch::turnless`).
    turnless: bool,
    /// The places a decode's number counts where they are more than the
    /// side may take, for the decision whose constraints say so
    /// ([`Constraints::counted`]): the word the door of a pair or of an
    /// encode request states to the scratch (`Scratch::count_among`,
    /// `Scratch::count_meeting`). No other decision reads them.
    counted: Vec<u32>,
    /// The draw behind which a decision made with these buffers answered a
    /// host that it asks to be asked again ([`run_drawn_written`]): that
    /// host's next ask takes the draw up where it stopped. `None` but
    /// between those two asks.
    #[cfg(feature = "in-process")]
    left: Option<DrawLeft>,
    /// Whether every row carried a load report in the last [`run_drawn_written`] fallback.
    #[cfg(feature = "in-process")]
    fallback_reported: bool,
    /// Reusable per-decision `NotTried` exclusion tables, reset at each
    /// top-level `Engine` decision entry while keeping capacity.
    exclusions: Exclusions,
}

/// A draw that made no decision for a host that asks to be asked again
/// ([`run_drawn_written`]), as its buffers keep it for that host's next
/// ask: whose draw it is, the seed's stream behind its last value, and
/// whether it kept rows. The rows it kept stand in the buffers, and the
/// records it wrote stand in the host's rows. Any decision made with
/// either in between writes over them, so the draw stands only until the
/// next borrow of the thread's buffers ([`Buffers::leave`]).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
struct DrawLeft {
    of: DrawOf,
    state: u64,
    drew: bool,
}

/// Whose draw a [`DrawLeft`] is: the request by its seed and its decision's
/// instant, and the profile and the list's fixed rows by their places. A
/// host asks its two asks within one call, of one engine and over one
/// list, so the ask behind an answer states all of it as its draw did. A
/// draw that another request left is taken up by no ask ([`taken_up`]).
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
    /// The draw of `facts` under `profile` over a list's `fixed` rows.
    fn of(profile: &Arc<Profile>, facts: &RequestFacts<'_>, fixed: &[Candidate]) -> Self {
        Self {
            seed: facts.seed,
            instant: facts.now_micros,
            profile: Arc::as_ptr(profile).addr(),
            list: (fixed.as_ptr().addr(), fixed.len()),
        }
    }
}

/// What a front that wrote a list's every row says of them to the scratch
/// (`Scratch::whole`) ahead of the decisions it asks over them: the key
/// its list made once, which a pass would read every row to make. A whole
/// pass reads the word for the very rows it was said of and for no other
/// ([`Self::of`]). The default says nothing of any rows.
#[derive(Clone, Copy, Debug, Default)]
struct WholeRows {
    /// Where the rows stand and how many they are.
    at: usize,
    len: usize,
    /// The key of the rows in their order, as the crate's own rotation
    /// keys the rows a pass kept: the list makes it once.
    key: u64,
}

impl WholeRows {
    /// What a draw left with the buffers says in this word's place
    /// ([`Buffers::leave`]): a count no slice has, so no pass reads it for
    /// its rows ([`Self::of`]). The next borrow of the thread's buffers
    /// takes it back as it takes any word ([`Self::take_back`]): it stands
    /// until that borrow and no longer.
    #[cfg(feature = "in-process")]
    const LEFT: Self = Self {
        at: 0,
        len: usize::MAX,
        key: 0,
    };

    /// Whether the word is a draw's ([`Self::LEFT`]), and no borrow of the
    /// thread's buffers came behind it.
    #[cfg(feature = "in-process")]
    fn is_left(&self) -> bool {
        self.len == usize::MAX
    }

    /// The word of `rows` as their front wrote them, with the list's `key`.
    #[cfg(feature = "in-process")]
    fn said(rows: &[Candidate], key: u64) -> Self {
        Self {
            at: rows.as_ptr().addr(),
            len: rows.len(),
            key,
        }
    }

    /// Takes the word back by its count alone: a word of no rows is read
    /// for no slice ([`Self::of`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn take_back(&mut self) {
        self.len = 0;
    }

    /// The word, where it was said of `candidates`: the very slice, by its
    /// place and its count. The word outlives the decisions it was said
    /// for: it stands until the next borrow of the thread's buffers, which
    /// takes it back before it hands out the scratch
    /// (`Scratch::no_whole`, `Scratch::no_whole_sides`). So a pass reads
    /// only a word its own front said on the borrow the pass runs on,
    /// behind the write of the rows it names, and that front holds those
    /// rows shared until its
    /// decisions are answered: a slice at the word's place and of its
    /// count is those very rows, as they were written. The count is
    /// compared first: a word of no rows, which is every word under a
    /// document without the rotation, ends there.
    #[inline(always)]
    fn of(self, candidates: &[Candidate]) -> Option<Self> {
        (self.len == candidates.len() && self.len != 0 && self.at == candidates.as_ptr().addr())
            .then_some(self)
    }
}

impl Buffers {
    /// The scores a trace reads its best rows from: none where nobody
    /// reads them, so no pass over the scores runs for them.
    #[inline(always)]
    fn traced(&self) -> &[f32] {
        if self.unread {
            &[]
        } else {
            &self.scores
        }
    }

    /// The scores as the last scoring left them, a score a row in the
    /// order of the rows it scored.
    #[inline(always)]
    fn scores(&self) -> &[f32] {
        &self.scores
    }

    /// Takes the word of whether nobody reads the best rows of a trace
    /// made with these buffers, as the scratch states it
    /// ([`Scratch::unread`]). [`Buffers::traced`] reads it.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn set_unread(&mut self, unread: bool) {
        self.unread = unread;
    }

    /// Takes what a front says of the rows it wrote whole, `rows` and their
    /// list's `key`, for the decisions it asks over them with these buffers
    /// ([`Scratch::whole`]). [`Self::whole_of`] reads the word.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn say_whole(&mut self, rows: &[Candidate], key: u64) {
        self.whole = WholeRows::said(rows, key);
    }

    /// Takes the word of whole rows back ([`Scratch::no_whole`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn no_whole(&mut self) {
        self.whole.take_back();
    }

    /// Keeps a draw that made no decision for the next ask of the host it
    /// answered ([`DrawLeft`]): whose it is, the seed's stream at `state`
    /// and whether it `drew` rows. It says so in the place of the word of
    /// whole rows ([`WholeRows::LEFT`]), which every borrow of the thread's
    /// buffers takes back. So the ask on the next borrow finds the word and
    /// its draw, and an ask that another borrow came ahead of finds neither
    /// ([`Scratch::keep_left`]). Out of line: the draw's other roads hold
    /// none of it.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn leave(&mut self, of: DrawOf, state: u64, drew: bool) {
        self.left = Some(DrawLeft { of, state, drew });
        self.whole = WholeRows::LEFT;
    }

    /// Drops the draw left with these buffers ([`DrawLeft`]), where one
    /// stands ([`Scratch::forget_draw`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn forget_draw(&mut self) {
        self.left = None;
    }

    /// Drops the draw left with these buffers unless the thread's last
    /// borrow left it: the word that [`Self::leave`] says in the place of
    /// the word of whole rows then still stands ([`Scratch::keep_left`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn keep_left(&mut self) {
        if !self.whole.is_left() {
            self.left = None;
        }
    }

    /// The draw that the last ask of a host left in these buffers
    /// ([`DrawLeft`]), for this ask to take up: `None` where none stands,
    /// which is every decision but the ask behind an answer to ask again.
    /// Whatever stands is taken out of the buffers here, so no later
    /// decision finds it. One read and one write of the buffers on that
    /// road, and the rest out of line.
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

    /// The word a front said of the rows it wrote whole, where it was said
    /// of `candidates` ([`WholeRows::of`]).
    #[inline(always)]
    fn whole_of(&self, candidates: &[Candidate]) -> Option<WholeRows> {
        self.whole.of(candidates)
    }

    /// Takes the places a decode's number counts, as the scratch states
    /// them ([`Scratch::count_among`]): `places` stand as they are stated,
    /// and the list held before leaves. [`Self::name_row`] reads them.
    #[cfg(any(test, feature = "in-process"))]
    fn count_among(&mut self, places: &[u32]) {
        self.counted.clear();
        self.counted.extend_from_slice(places);
    }

    /// Takes the places a decode's number counts as those of `places`
    /// whose worker meets `demands`, judged by the decodes' own `records`
    /// ([`Scratch::count_meeting`]): the list is written where it stands,
    /// and the list held before leaves. The demand's own answer is not
    /// asked for here.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn count_meeting(&mut self, records: &PoolRecords, demands: Demands, places: &[u32]) {
        let _ = records.meeting(demands, Some(places), &mut self.counted);
    }

    /// Holds the places a decode's number counts to the decodes that take
    /// images ([`Scratch::hold_counted_to_vision`]), by the encode pass's
    /// own cut ([`encode::hold_to_vision`]).
    #[inline(always)]
    fn hold_counted_to_vision(&mut self, decodes: &[Candidate]) {
        encode::hold_to_vision(&mut self.counted, decodes);
    }

    /// Whether no row is kept.
    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.kept.is_empty()
    }

    /// Whether every row of a pool of `rows` is kept.
    #[inline(always)]
    fn kept_all(&self, rows: usize) -> bool {
        self.kept.len() == rows
    }

    /// [`turn_whole`] for a pair's side, whose targets stand in the room its
    /// run lends ([`score_side`]): `set` is the list's key. Out of line, so
    /// each side's run holds one call of it and no second copy of
    /// [`score_and`].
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

    /// Whether `row` is kept.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn keeps(&self, row: u32) -> bool {
        self.kept.contains(&row)
    }

    /// How many rows are kept, as a trace counts its survivors.
    #[inline(always)]
    fn survivors(&self) -> Survivors {
        Survivors::counted(self.kept.len() as u32)
    }

    /// The first row kept that `test` answers for, in the rows' order.
    #[inline(always)]
    fn kept_where(&self, mut test: impl FnMut(u32) -> bool) -> Option<u32> {
        self.kept.iter().copied().find(|&row| {
            #[cfg(test)]
            KEPT_WHERE_TESTED.with(|count| count.set(count.get() + 1));
            test(row)
        })
    }

    /// Whether `row` is kept among a pool of `rows`: O(1) when empty or
    /// full, otherwise binary search over strictly ascending `self.kept`
    /// when `sorted`, or a slice scan after a narrowing picker may have
    /// permuted it.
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

    /// First kept row with `id`: resolves in O(1) through `places` when it
    /// indexes `candidates` (membership is O(1) when empty or full, binary
    /// search when `sorted`, or a slice scan after a narrowing picker), and
    /// falls back to [`Self::kept_where`] otherwise.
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

    /// What `of` makes of the first row kept that it makes something of,
    /// in the rows' order.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn first_kept<T>(&self, mut of: impl FnMut(u32) -> Option<T>) -> Option<T> {
        self.kept.iter().find_map(|&row| of(row))
    }

    /// The least of what `of` makes of the rows kept, over the rows it
    /// makes something of.
    #[inline(always)]
    fn least_kept<T: Ord>(&self, mut of: impl FnMut(u32) -> Option<T>) -> Option<T> {
        self.kept.iter().filter_map(|&row| of(row)).min()
    }

    /// Whether `test` answers for a row kept.
    #[inline(always)]
    fn any_kept(&self, mut test: impl FnMut(u32) -> bool) -> bool {
        self.kept.iter().any(|&row| test(row))
    }

    /// Whether `test` answers for every row kept.
    #[inline(always)]
    fn all_kept(&self, mut test: impl FnMut(u32) -> bool) -> bool {
        self.kept.iter().all(|&row| test(row))
    }

    /// The rows kept as a turn reads them from the first row `first`
    /// answers for: that row with the rows behind it, then the rows ahead
    /// of it. `None` where it answers for no row kept.
    #[inline(always)]
    fn turned_at(
        &self,
        mut first: impl FnMut(u32) -> bool,
    ) -> Option<impl Iterator<Item = u32> + '_> {
        let at = self.kept.iter().position(|&row| first(row))?;
        let (before, from) = self.kept.split_at(at);
        Some(from.iter().chain(before).copied())
    }

    /// The first `rows` rows kept alone: the rows behind them leave.
    #[inline(always)]
    fn keep_front(&mut self, rows: usize) {
        self.kept.truncate(rows);
    }

    /// The scorer's own pass over a pool, into the rows kept
    /// ([`Scorer::own`]): what the pass answers comes back. Its caller
    /// emptied the list first ([`Self::reserve_empty`]).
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

    /// The picker's narrowing of the rows kept, which it writes anew
    /// ([`Picker::narrow`]): how many rows lead as the set it compares and
    /// how many follow them as alternates, each no more than the rows left.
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

    /// The set a picker compares: the first `compared` rows kept
    /// ([`Self::narrow`]).
    #[inline(always)]
    fn compared(&self, compared: usize) -> &[u32] {
        &self.kept[..compared]
    }

    /// The rows a picker passed over: `alternates` rows behind the first
    /// `compared` ([`Self::narrow`]).
    #[inline(always)]
    fn alternates(&self, compared: usize, alternates: usize) -> &[u32] {
        &self.kept[compared..compared + alternates]
    }

    /// No veto lifted for the rows kept: a decision that reads the mark
    /// clears it first.
    #[inline(always)]
    fn no_lift(&mut self) {
        self.lifted = LiftedVeto::None;
    }

    /// The overload veto lifted for the rows a pass kept.
    #[inline(always)]
    fn lift_overload(&mut self) {
        self.lifted = LiftedVeto::Overload;
    }

    /// The liveness veto lifted for the rows a pass kept.
    #[inline(always)]
    fn lift_liveness(&mut self) {
        self.lifted = LiftedVeto::Liveness;
    }

    /// The rows of `read` that `stands` answers for, as the rows kept of a
    /// pass that lifts `lifted`: reserves room for `read`, opens with the
    /// places the request is held to ([`Self::open`]), and leaves the mark
    /// with the rows.
    #[inline(always)]
    fn keep_lifted(
        &mut self,
        lifted: LiftedVeto,
        read: &[Candidate],
        cx: &Constraints<'_>,
        mut stands: impl FnMut(&Candidate) -> bool,
    ) {
        self.reserve_empty(read.len());
        self.open(read.len(), cx);
        self.retain(|at| stands(&read[at as usize]));
        self.lifted = lifted;
    }

    /// No row kept. A pass empties the list ahead of each set it writes
    /// into it: [`Self::open`], [`Self::keep_rows`] and
    /// [`Self::keep_among`] write behind the rows that stand and empty
    /// nothing. The filter pass opens its set one of three ways behind
    /// this one call ([`filter`]). Emptied inside each of those operations
    /// instead, the pass compiled to other code: a decision of the bench's
    /// `encode_round_robin` cell ran 18 instructions more over its six
    /// passes.
    #[inline(always)]
    fn keep_none(&mut self) {
        self.kept.clear();
    }

    /// The set a decision opens with, behind the rows kept: every row of a
    /// pool of `rows`, or the places the request is held to and no other
    /// row ([`places::open`]). A pass empties the list ahead of it
    /// ([`Self::keep_none`]).
    #[inline(always)]
    fn open(&mut self, rows: usize, cx: &Constraints<'_>) {
        places::open(&mut self.kept, rows, cx);
    }

    /// `rows` behind the rows kept, in the order they come. A pass empties
    /// the list ahead of it ([`Self::keep_none`]).
    #[inline(always)]
    fn keep_rows(&mut self, rows: impl IntoIterator<Item = u32>) {
        self.kept.extend(rows);
    }

    /// Those of `rows` that `keep` keeps, behind the rows kept and in
    /// their order, a row at a time. A pass empties the list ahead of it
    /// ([`Self::keep_none`]).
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

    /// [`keep_folded`], lent the rows kept, which it writes anew: what it
    /// answers comes back.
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

    /// [`keep_held`], lent the rows kept, which it writes anew: what it
    /// answers comes back.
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

    /// [`keep_side_folded`], lent the rows kept, which it writes anew: what
    /// it answers comes back.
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

    /// [`keep_side_held`], lent the rows kept, which it writes anew: what it
    /// answers comes back.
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

    /// [`Self::reserve`], and no row kept: for a pass that writes the rows
    /// kept itself. A picker's draw is one ([`Self::draw_first`]),
    /// [`engines::run_owned`] and [`Self::keep_lifted`] others.
    #[inline(always)]
    fn reserve_empty(&mut self, rows: usize) {
        self.reserve(rows);
        self.kept.clear();
    }

    /// The picker's draw, into the rows kept ([`Picker::draw_first`]): what
    /// the draw answers comes back. Its caller emptied the list first
    /// ([`Self::reserve_empty`]).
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

    /// The picker's draw for a pool's turn, among the rows kept
    /// ([`Picker::draw_first`]): what the draw answers comes back. The rows
    /// it draws stand where a soft filter's rows stood ([`Self::drawn`]),
    /// which nothing reads behind the filters, and the rows kept stay as
    /// they are. `passes` is the draw's own test of a row; the draw takes
    /// a row that passes it and is one of the rows kept. The rows kept name
    /// a row once, so as many as the rows is every row.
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

    /// The rows a pool's turn drew ([`Self::draw_turn`]).
    #[inline(always)]
    fn drawn(&self) -> &[u32] {
        &self.before_soft
    }

    /// The rows a host named join the rows kept, which a picker drew
    /// ([`join_named`]): the drawn rows' mean in flight comes back.
    #[inline(always)]
    fn join_named(
        &mut self,
        facts: &RequestFacts<'_>,
        named: &AffinityRows<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        cutoff: LoadReportCutoff,
    ) -> (f32, bool) {
        join_named(facts, named, candidates, keep, &mut self.kept, cutoff)
    }

    /// [`Self::join_named`] for a host that may ask to be asked again
    /// ([`join_or_none`]): none where the draw makes no decision.
    #[inline(always)]
    fn join_or_none(
        &mut self,
        facts: &RequestFacts<'_>,
        named: &AffinityRows<'_>,
        candidates: &[Candidate],
        keep: &mut dyn FnMut(&Candidate) -> bool,
        cutoff: LoadReportCutoff,
    ) -> Option<(f32, bool)> {
        join_or_none(facts, named, candidates, keep, &mut self.kept, cutoff)
    }

    /// The rows kept that `keep` keeps, by their numbers: the others leave.
    #[inline(always)]
    fn retain(&mut self, mut keep: impl FnMut(u32) -> bool) {
        self.kept.retain(|&row| keep(row));
    }

    /// One filter's pass over the rows kept ([`Filter::retain`]).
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

    /// A soft filter's pass over the rows kept: where it would leave none,
    /// the rows stand as they stood before it. They are copied to the
    /// backup ahead of the pass and copied back, not swapped: a swap would
    /// hand the rows kept the backup's smaller buffer, and the next
    /// decision would grow it again.
    ///
    /// `soft` is the profile's holder of the filter, and the two words of
    /// its pointer to the filter are read behind the backup's copy. Handed
    /// in as that pointer, they were read ahead of the copy and held across
    /// it: a decision of the bench's `round_robin_on_runtime` cell, whose
    /// pass asks one soft filter, ran nine instructions more.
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

    /// The one row `number` reaches among the rows kept, left as the set's
    /// one row ([`named_row`]): `false`, and no row, where it reaches none.
    /// `counted` says that the number counts the places these buffers keep
    /// for the count, which are more than the rows kept, and lends what
    /// reads the rows at them ([`Counted`]).
    #[inline(always)]
    fn name_row(&mut self, number: u32, counted: Option<Counted<'_>>) -> bool {
        named_row(&mut self.kept, &self.counted, number, counted)
    }

    /// The combined scores of the rows kept, a pass's survivors or the rows
    /// a draw kept: a score a row in their order ([`combine`], lent the
    /// scores and the stage's buffer). The profile's tie band comes back.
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

    /// [`Self::combine`] over the leading `compared` survivors alone: the
    /// set the profile's picker compares, which is every survivor unless
    /// the picker narrowed them ([`Picker::narrow`]). The scores are that
    /// set's, and a survivor behind it has none. Its caller bounds
    /// `compared` by the survivors' count.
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

    /// [`Self::combine`] over the rows a turn drew ([`Engine::pool_turn`]):
    /// they stand in the soft filter's backup, and the survivors stay as
    /// the pass left them. The scores are the drawn rows', a score a row.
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

    /// The scores of the leading `compared` survivors where the profile's
    /// leading stages are ranks ([`combine_ranked`], which says what each
    /// row's score holds); its caller bounds `compared` by the survivors'
    /// count. It returns what that returns: the tie band, and how many
    /// rows stand in front. [`Self::front`] hands those rows out with
    /// their sums. A decision by rank lends two of the buffers more: the
    /// soft filter's backup holds the list of the rows in front, which
    /// this scoring grows and never clears, and the stage's buffer holds
    /// their sums behind a stage's scores of them while they are asked.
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

    /// The fewest rows a rank puts in front of a decision made with these
    /// buffers: as many as fill a decision's targets, and one where the
    /// decision's caller reads its first target and no other
    /// (`Scratch::first_alone`). The rows in front are that caller's
    /// targets, however few.
    #[inline(always)]
    const fn least_front(&self) -> usize {
        if self.first_alone {
            1
        } else {
            MAX_TARGETS
        }
    }

    /// The `few` rows a decision by rank left in front, and their sums in
    /// the same order: what the picker compares where rows stand in front
    /// ([`Self::combine_ranked`], which says how many). The list in the
    /// soft filter's backup names the rows, then each one's place among the
    /// rows compared. The sums are read from the scores at those places
    /// into the stage's buffer.
    #[inline(always)]
    fn front(&mut self, few: usize) -> (&[u32], &[f32]) {
        let (asked, places) = self.before_soft.split_at(few);
        self.stage.clear();
        self.stage
            .extend(places.iter().take(few).map(|&at| self.scores[at as usize]));
        (asked, &self.stage)
    }

    /// The one row a decision by rank left in front, where it left one
    /// ([`Self::combine_ranked`], which says how many): the first of the
    /// list in the soft filter's backup. No sum is read for it: one row is
    /// handed to no picker.
    #[inline(always)]
    fn one_in_front(&self) -> u32 {
        self.before_soft[0]
    }

    /// A score of zero for every row kept: the scores of a pick under no
    /// scorer, and the ground one scorer writes over ([`Self::score_by`]).
    #[inline(always)]
    fn score_alike(&mut self) {
        self.scores.clear();
        self.scores.resize(self.kept.len(), 0.0);
    }

    /// A score for every row kept, sized and not cleared: each stands as an
    /// earlier scoring left it, or at zero where the list grew. For a
    /// scorer that writes every score it is handed ([`Self::score_by`]), so
    /// that no decision reads a score as this left it.
    #[inline(always)]
    fn size_scores(&mut self) {
        self.scores.resize(self.kept.len(), 0.0);
    }

    /// One scorer's scores of the rows kept, written over the scores as
    /// they stand; the scorer's tie band comes back. Its caller sized the
    /// scores to those rows first: by [`Self::score_alike`], or by
    /// [`Self::size_scores`] where the scorer writes every score it is
    /// handed.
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

    /// Room in every buffer for the whole pass over a pool of `rows`. A
    /// decision that draws first writes a few rows and asks for the room
    /// all the same: the pass it widens to may be many decisions away, and
    /// it allocates nothing the thread's first decision did not. Every staged
    /// pass asks for it at [`filter`], a lifted pair fallback at
    /// [`Self::keep_lifted`], a folded pass behind its lead ([`run_whole`],
    /// [`Engine::assign`], [`fold_survivors`], [`vetoed::emptied`]), and a
    /// pair's side ahead of its rows ([`fold_side`]). A decision by rank asks
    /// for no more than the
    /// whole pass: what it keeps of the rows in front stands in these
    /// buffers ([`combine_few`]).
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

    /// States the places a decode's number counts in the pair's decision
    /// made with this scratch next, where they are more than the side may
    /// take: `places`, ascending, each once, with every place of the side
    /// among them. The decision's constraints then say that the number
    /// counts them ([`Constraints::counted`]), and no decision whose
    /// constraints do not say so reads them. The decode side's buffers
    /// take the list: every pass that names a decode by its number runs
    /// on them. Where a side its rule or its picker's assignment places
    /// is run over the single plan's buffers, the decode side's are
    /// swapped in for the run, and the list goes with them. The doors of
    /// a pair and of an encode request whose binding lists labels state
    /// it, for a request that names its decode by a number, and so pay
    /// one copy of the list there. An encode request whose demand cuts
    /// its decodes writes the list in place instead
    /// (`Self::count_meeting`).
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn count_among(&mut self, places: &[u32]) {
        self.decode.count_among(places);
    }

    /// States the places a decode's number counts ([`Self::count_among`])
    /// as those of `places` whose worker meets `demands`, judged by the
    /// decodes' own `records`: the list is made where it stands, and its
    /// writer pays no copy. An encode request's door states it so, of the
    /// places its host lent, under a demand that cuts its decodes. The
    /// places stand ascending, each once, as `places` states them, with
    /// every place of the side among them.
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

    /// Holds the places a decode's number counts (`Self::count_among`,
    /// `Self::count_meeting`) to the `decodes` that take images, where
    /// the list stands. The encode pass holds it so to the decodes it
    /// admits, as it holds the side's own places: the number counts no
    /// decode that the pass turns away. What stays keeps its order.
    #[inline(always)]
    pub(crate) fn hold_counted_to_vision(&mut self, decodes: &[Candidate]) {
        self.decode.hold_counted_to_vision(decodes);
    }

    /// States whether nobody reads the best rows of a trace made with this
    /// scratch from here on: a single decision or a pair's first decision
    /// kept behind a placement, which hands out no trace, under a document
    /// none of whose stages takes its issue and that keeps no sample, and
    /// the shadow profile decided behind it. A pair's trace is its prefill
    /// side's, which runs on the buffers this word is stated to. A trace
    /// that reads its best rows of the scores then names none
    /// ([`Trace::top_len`] is `0`) and is whole in every other field; a
    /// decision that names its rows without that read names them as
    /// before. The word stands until it is stated again.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn unread(&mut self, unread: bool) {
        self.single.set_unread(unread);
    }

    /// States whether the caller of a single decision made with this
    /// scratch from here on reads the decision's first target and no
    /// other: the engine's own call on its first ask, which sends to that
    /// target or decides again, of a request that states no rule of its
    /// route, where nobody reads the decision's best rows
    /// ([`Self::unread`]) and its document names no shadow. A whole pass
    /// then asks its stages by rank where the profile's ranks may put rows
    /// in front, and a front holds one row or more
    /// ([`Buffers::least_front`]). The word stands until it is stated
    /// again, and the borrow of a thread's buffers takes it back where it
    /// begins.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn first_alone(&mut self, first_alone: bool) {
        self.single.first_alone = first_alone;
    }

    /// Drops the draw that an answer to ask again left with this scratch
    /// ([`DrawLeft`]), where one stands. A decision that answers so ahead
    /// of every draw states it: the ask behind its answer then takes up no
    /// draw of an earlier request.
    #[cfg(feature = "in-process")]
    pub(crate) fn forget_draw(&mut self) {
        self.single.forget_draw();
    }

    /// Drops the draw left with this scratch ([`DrawLeft`]) unless the
    /// thread's last borrow left it: the word that a draw leaves in the
    /// place of [`Self::whole`]'s then still stands ([`Buffers::leave`]).
    /// Any borrow in between took that word back, and the decision made on
    /// it wrote the rows the draw kept or the records the draw wrote. The
    /// thread's buffers state this ahead of the borrow of an ask behind an
    /// answer, so that ask takes up a draw only as it was left.
    #[cfg(feature = "in-process")]
    pub(crate) fn keep_left(&mut self) {
        self.single.keep_left();
    }

    /// States what a front wrote of the rows it hands this scratch's
    /// decisions from here on ([`WholeRows`]): a single request's `rows`,
    /// written whole, and the `key` their list made of them once. The word
    /// stands until it is stated again, and the borrow of a thread's
    /// buffers takes it back where it begins ([`Self::no_whole`]), as it
    /// does [`Self::unread`]'s. Nothing takes it back behind the front's
    /// decisions: between two borrows it stands unread, as the scratch a
    /// front states it to is the calling thread's, which that borrow alone
    /// hands out.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn whole(&mut self, rows: &[Candidate], key: u64) {
        self.single.say_whole(rows, key);
    }

    /// [`Self::whole`] for a pair's prefill side, whose run takes these
    /// buffers ([`run_pair_side`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn whole_prefills(&mut self, rows: &[Candidate], key: u64) {
        self.single.say_whole(rows, key);
    }

    /// [`Self::whole`] for a pair's decode side ([`run_profile_joined`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn whole_decodes(&mut self, rows: &[Candidate], key: u64) {
        self.decode.say_whole(rows, key);
    }

    /// States, a side of a pair, whether a pick made with this scratch
    /// from here on for a pair's own side takes no turn of the rows it
    /// kept, where the side's stages decide it ([`stages_turnless`]): the
    /// prefill side's word, then the decode side's. A front states it of
    /// a side whose picker is the crate's own rotation
    /// ([`Engine::pair_sides_turn_a_set`]), for the first decision of a
    /// request it knows nobody takes, and states every place of that
    /// side's list beside it. The fold's pass over a side held to places
    /// says no under the word ([`fold_side_held`]), so the stages decide
    /// such a side. A side held to no place, which its fold decides,
    /// reads no word.
    ///
    /// The word stands until it is stated again. The decision it is
    /// stated for takes it back where it gives the thread's buffers back,
    /// ahead of its issue, and the front that states it does so behind a
    /// decision that panics.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn turnless(&mut self, sides: [bool; 2]) {
        self.single.turnless = sides[0];
        self.decode.turnless = sides[1];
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

    /// Takes back the word of [`Self::whole`] by its count alone: a word
    /// of no rows is read for no slice ([`WholeRows::of`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn no_whole(&mut self) {
        self.single.no_whole();
    }

    /// [`Self::no_whole`] and the word of a pair's decode side
    /// ([`Self::whole_decodes`]): the borrows that run a pair's sides. A
    /// single request's borrow states no decode word.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn no_whole_sides(&mut self) {
        self.single.no_whole();
        self.decode.no_whole();
    }

    /// The list the last pair's decision or encode decision made with
    /// this scratch shed its request over, where it says one
    /// ([`ShedOver`]). Each such decision takes the word back where it
    /// begins and writes it where it makes such a shed, so the word is
    /// that decision's alone: `None` behind its every other answer. An
    /// encode decision's word of the pair's two lists is its pair's
    /// decision's, but one: its own pass says the decodes where it
    /// refuses the places stated for them ([`ShedOver::Decodes`]). A
    /// caller reads the word behind a decision's shed as
    /// saturated, behind an encode decision's shed under the places'
    /// name, and behind nothing else: a request that is answered ahead
    /// of both decisions leaves the word of the one before.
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

/// A set of class numbers, a pair table's decode classes or a pool's encode
/// classes: one bit a number.
#[derive(Debug, Default)]
struct ClassBits {
    words: Vec<u64>,
}

impl ClassBits {
    /// Empties the set and sizes it for the class numbers below `width`.
    fn reset(&mut self, width: usize) {
        self.words.clear();
        self.words.resize(width.div_ceil(64), 0);
    }

    /// Adds `class` and says whether the set holds it. A number the set was
    /// not sized for is left out: what it means is each caller's to say.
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

    /// The set's words, for a pass that reads the set once a row: bound
    /// ahead of the pass, no row loads their place or their count again.
    fn words(&self) -> &[u64] {
        &self.words
    }

    /// [`Self::has`] over the words a pass bound by [`Self::words`].
    fn has_in(words: &[u64], class: u32) -> bool {
        words
            .get(class as usize / 64)
            .is_some_and(|word| word >> (class % 64) & 1 == 1)
    }

    /// The classes of the set, ascending.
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

/// Combined scores of the rows in `kept`, written into `scores`; the
/// profile's tie band comes back. A profile's one stage, where its share
/// is the whole sum, writes into `scores` itself, and its values and band
/// are brought to the sum's own terms where they stand. Inlined into its
/// callers: three operations of the buffers, which lend it their lists
/// ([`Buffers::combine`], [`Buffers::combine_compared`] and
/// [`Buffers::combine_drawn`]) and are inlined into the functions that
/// call them, and the cases that hand it lists of their own.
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

/// The scorers and the picker over the survivors in `buf.kept`: the one place
/// a profile's estimate is made. The picker names the set it compares, the
/// scorers are handed that set alone, the picker orders it, and the
/// survivors it passed over follow as alternates while targets are left.
/// Alternates follow a pick and never stand in for one: a picker that pushes
/// no target has declined, and no survivor it passed over is appended. On
/// return the compared set leads `buf.kept` and the buffers hold its scores
/// ([`Buffers::scores`]). Speculative pairs rotate a separate set, even
/// when a veto was lifted, so they never spend a live turn.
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

/// [`score_and_pick`] with its pick step handed in: `pick` is given the
/// compared set, its scores and the profile's band, and pushes the targets
/// the picker's `pick` would. Inlined into each of its callers, so the
/// pass of a profile's own `pick` holds no test of the other
/// ([`turn_by_key`]).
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
    // A full list keeps what it has: the walk is bounded by the list's size.
    for &i in buf
        .alternates(compared, alternates)
        .iter()
        .take(MAX_TARGETS)
    {
        targets.push(target_of(&candidates[i as usize]));
    }
}

/// Whether a stage's band is one its spread allows: a stage that says it
/// orders nothing returns none ([`ScoreSpread::Alike`]). Read in debug builds
/// at every ask of a stage: a leading one that orders nothing is not asked
/// by rank, and one behind a stage that orders the rows is.
fn bandless(weighted: &WeightedScorer, band: TieBand) -> bool {
    weighted.scorer.spread() != ScoreSpread::Alike || band.0 == 0.0
}

/// Whether a rank's scores are what it said of them ([`ScoreFront`]): at the
/// ceiling in the count it named, and every other row a step of its spread
/// under it. Read in debug builds, where a stage that says a wrong word
/// fails its author's case; a build without the check trusts the word.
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

/// The combined scores of a profile whose leading stages are ranks
/// ([`Order`]), for the rows in `kept`, written into `scores`. The
/// profile's tie band comes back, and how many rows stand in front: zero
/// where every row was asked every stage.
///
/// A rank that leaves every row at its ceiling adds its share to what each
/// row holds, and a leading stage that orders nothing is not asked. A rank
/// parts the rows where some stand at its ceiling and some under it. The rows
/// at the ceiling stand in front where they fill a decision's targets, are at
/// most half of the rows asked, and the build let the rank put rows in
/// front ([`Order`]): the stages behind are asked of them alone
/// ([`combine_few`]), and a row left behind keeps the sum the ranks gave
/// it. That sum lies under every row in front by more than the later
/// stages add, so the targets come from the rows in front. A stage asked
/// of them alone orders them as it would among every row, or says that it
/// must be asked whole ([`ScoreFront::Whole`]), so their order is the weighted
/// sum's over every row wherever that sum tells them apart. It does not
/// everywhere: a stage that spreads its values over the rows it is handed
/// writes a front's rows further apart, and two of them whose values among
/// every row meet in one `f32` sum stand apart here. The whole pass draws
/// among such rows, and the front orders them by the stage's own rule.
/// Where a stage must be asked whole, where the tie band is wider than the
/// ranks' room, and anywhere else, every row is asked on from the rank
/// that parted them, and the scores are the weighted sum's to the bit: a
/// row's sum is taken in the stages' order either way.
///
/// `least` is the fewest rows a front holds ([`Buffers::least_front`]): as
/// many as fill a decision's targets, or one for a caller that reads the
/// decision's first target and no other. For that caller a rank that says
/// nothing of its rows, as the warm-up slice says nothing of rows a host
/// named, has its word read off its scores ([`ScoreFront::of`]). One row
/// in front is the decision where the ranks' own tie band lies inside
/// their room: no stage behind its rank is asked of it, and it holds the
/// sum the ranks gave it.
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
    // Room for the list of the rows a rank may put in front, their
    // candidates and their places: at most the rows. Callers reserve
    // `before_soft` for the pool in `filter` or the fold path; this guard
    // keeps `combine_ranked` self-contained. A front's sums stand in the
    // stage's buffer (`combine_few`).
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
    // What every row holds while all are tied.
    let mut held = 0.0f32;
    // The leading ranks, while every row is tied. `Alike` stands for no
    // rank having parted the rows.
    let mut front = ScoreFront::Alike;
    let mut i = 0;
    while i < ranks {
        let weighted = &stages[i];
        let share = shares[i];
        i += 1;
        if order.alike(i - 1) {
            // Not asked: every row holds its share.
            held += share;
            continue;
        }
        stage.clear();
        stage.resize(rows, 0.0);
        // A rank is asked of every row: one list twice.
        let (mut stage_band, mut said) = weighted
            .scorer
            .score_front(facts, candidates, kept, kept, stage);
        if said == ScoreFront::Whole {
            // It was handed every row: its plain answer is its word. A row
            // that answer leaves unwritten reads nothing, as in the zeroed
            // buffer the whole pass hands: not a score the front ask wrote.
            stage.fill(0.0);
            stage_band = weighted.scorer.score(facts, candidates, kept, stage);
            said = ScoreFront::Unsaid;
        }
        if said == ScoreFront::Unsaid && least < MAX_TARGETS {
            // The word of a rank that says none of these rows, read off
            // its scores: one row at its ceiling answers such a caller.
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
        // The rows part here: each holds its own sum from now on.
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
            // The list keeps its length from one decision to the next and
            // is filled only as it grows: every entry read of it was
            // written for this decision first. It is sliced to the front, a
            // half for the candidates and a half for their places: the walk
            // below stops at that count.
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
            // A scorer that counted wrong puts nobody in front.
            if next == n {
                if n == 1 && band <= order.room {
                    // One row in front, which only a caller that reads the
                    // first target alone is handed: the decision. Nothing
                    // a stage says of one row orders it, so none is asked.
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
    // Every row is asked on, as a profile without ranks asks: no row stood
    // in front, or the rows in front could not decide alone.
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

/// The stages from `from` on, asked of the `few` rows in front alone: `tied`
/// holds their candidates, then their places among the rows. A later rank
/// puts fewer in front where they still fill the targets ([`fewer`]) and no
/// stage has parted them since they stood in front. The profile's tie band
/// comes back, and how many rows stand in front at the
/// end: their sums are written among the rows' then. A row a later rank
/// left behind keeps the sum it first stood in front with: what the leading
/// stages gave it through the rank that parted the rows, the share of a
/// stage that orders nothing among them, unasked. Until then
/// each row in front holds its sum in the stage's buffer, behind the scores
/// a stage writes of those rows: room the rank's own ask took. A stage
/// asked here is shown `kept` beside the rows in front, the rows the ranks
/// were asked of: it may read them, and scores the rows in front alone.
///
/// No stage of this build is asked here as a rank: its ranks say nothing of
/// a front alone, and `least-load`, which answers for one, is no rank. A
/// later rank that leaves fewer in front is a host's, and so are the rows
/// it must find level ([`fewer`]).
///
/// `None` where the rows in front cannot decide alone, the rows' sums left
/// as the ranks wrote them: a stage said it must be asked whole
/// ([`ScoreFront::Whole`]), or the tie band is wider than the ranks' room
/// ([`Order`]) and reaches a row behind. Out of line: a decision that puts
/// nobody in front carries none of this.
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
    // What each row in front holds, kept in the stage's buffer behind the
    // room a stage's scores of those rows take, until the rows in front
    // have decided. The buffer held a score for every row when the rank
    // was asked, and the rows in front are at most half of them: nothing
    // is sized here, whatever the thread's first decision of this size was.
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
    // Whether every row in front holds one sum: a rank puts fewer in front
    // only of rows no stage has parted since they stood there.
    let mut level = true;
    let (stages, shares) = (&profile.scorers[from..], &profile.shares()[from..]);
    for (off, (weighted, &share)) in stages.iter().zip(shares).enumerate() {
        let i = from + off;
        if order.alike(i) {
            // Not asked: every row in front holds its share.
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
        // Checked ahead of the way out: a band beside `ScoreFront::Whole` is
        // not read, and is none all the same.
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
                // The rows it left in front stand at its ceiling. Where it
                // left them all it parted them, unless all stand there.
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

/// The rows in front after a rank asked of `few` of them wrote `stage`: the
/// ones at its ceiling, listed in place of the `few` with what each holds
/// (`sums`), where they fill a decision's targets and are at most half of
/// them; else the `few` stay.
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

/// The single plan's whole pass for a profile whose leading stages are
/// ranks ([`Order`]): the filter half as [`run_single`] runs it, then the
/// scoring half with the stages asked by rank ([`rank_survivors`]). A keyed
/// request under a sessions rule never comes here: it is the rule's, in
/// [`Engine::decide`]. Nor does an encode item, whose pass is its own
/// ([`run_encode`]), nor a request the profile's picker draws for.
///
/// Out of line, so a decision of a profile without ranks keeps the engine's
/// decision path as it was.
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
    // The profile is read here, by the index, as a draw reads its profile
    // and its fold.
    let profile = engine.planned_at(index);
    let candidates = set.candidates;
    if let Some(emptied_by) = filter(profile, facts, cx, buf, set) {
        return single_emptied(
            profile, index, facts, pool, candidates, emptied_by, buf, None,
        );
    }
    rank_survivors(engine, index, facts, pool, candidates, buf)
}

/// The scoring half of a decision by rank, over the survivors its filter
/// half left in `buf.kept`: the stages asked by rank ([`combine_ranked`]),
/// the picker, then the trace. Where rows stand in front they are the
/// targets, and the picker compares them alone: four or more of them, or
/// one or more for a caller that reads the decision's first target and no
/// other ([`Buffers::least_front`]). One row in front is that caller's one
/// target, and is handed to no picker. The whole pass asks it for that
/// caller under the ranks' floor too ([`run_whole_first`]).
///
/// Out of line: the whole pass of any other decision holds nothing of
/// this.
#[inline(never)]
fn rank_survivors(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    buf: &mut Buffers,
) -> Decision {
    // The profile and its ranks are read here, by the index.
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
        // One row in front is the decision: no picker orders one row.
        let row = buf.one_in_front();
        targets.push(target_of(&candidates[row as usize]));
    } else {
        // The rows in front are the targets: the picker compares them
        // alone, by the sums the stages asked of them gave.
        let (asked, sums) = buf.front(few);
        profile
            .picker
            .pick(facts, candidates, asked, sums, band, &mut targets);
    }
    let trace = trace_of(index, facts, pool, candidates, &buf.kept, buf.traced());
    if targets.is_empty() {
        return shed(ShedReason::PolicyDeclined, profile.picker.name(), trace);
    }
    // A full list keeps what it has: the walk is bounded by the list's size.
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

/// Whether `class` is one of the sorted `classes`. Class 0 is outside any
/// pairing, whatever a list names.
fn classed(classes: &[u32], class: u32) -> bool {
    class != 0 && classes.binary_search(&class).is_ok()
}

/// The class of a list of one class, the usual list: a pass over the rows
/// compares each row's class with it and searches no list, as a decision
/// by number always did. A list of class 0 alone names no class.
fn only(classes: &[u32]) -> Option<u32> {
    match classes {
        [one] if *one != 0 => Some(*one),
        _ => None,
    }
}

/// The filters over `candidates`, stage by stage in profile order, each one
/// pass over the survivors so far: the classes a chosen prefill pairs with,
/// the partnered test, the `epd` plan's compatibility and vision rules, the
/// hard filters, then each soft filter as long as it leaves something.
/// Returns the name of the stage that emptied the pool, if one did (design
/// 5.5: a shed names it): a pool with no candidate was emptied by no stage,
/// a prefill whose classes hold no decode by the partners.
///
/// A set opens with the places the request is held to, where its host holds
/// it to any, and with no other row ([`places`]): what a class or a filter
/// then keeps is among them, under any profile. A single request's set
/// held to places is asked the fold a whole pass or a sessions rule's run
/// handed with it first, of the rows at the places ([`open_held`]): where
/// that keeps a row, the rows kept are the rows the stages leave, and no
/// stage is asked. A pair's
/// decode side that states a number beside its places opens with the one
/// row the number reaches among those its classes keep
/// ([`Constraints::target_worker`]), here and so in every pass that asks
/// this half again: `target-worker` where it reaches none. Where its host
/// counts the number over more places than the side's
/// ([`Constraints::counted`]), the number counts the rows at those that
/// the classes keep, and reaches a row only where it is one of the side's.
///
/// A pool a hard filter empties is put to the set's all-vetoed rule before
/// its stage is returned ([`vetoed::emptied`]). Where the rule steers, the
/// rows it kept stay in `buf.kept` behind the stage's name, and the plan's
/// home for an emptied pool tells the two by them ([`single_emptied`]): no
/// caller holds anything for the rule past this call.
fn filter(
    profile: Planned<'_>,
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: Set<'_>,
) -> Option<&'static str> {
    let Set {
        candidates,
        class,
        partnered,
        encode,
        ..
    } = set;
    // Reserve every buffer up front: an intact pass skips `before_soft`
    // copies, and fewer survivors later may batch more `stage` columns.
    buf.reserve(candidates.len());
    buf.reserve_exclusions(set.fold, facts.tried, cx.excluded);
    // Once, ahead of the three ways the set opens ([`Buffers::keep_none`]).
    buf.keep_none();
    let mut intact = false;
    match class {
        // A side held to places opens with those of them its classes keep:
        // a class opens no row outside them.
        Some(classes) if places::stated(cx) => {
            buf.open(candidates.len(), cx);
            buf.retain(|i| classed(classes, candidates[i as usize].pair_class));
            if buf.is_empty() {
                return Some(PARTNERS);
            }
            // The decode a pair's request names: the row its number reaches
            // among these, and the side's one row. A number past them
            // leaves no row, and none for the all-vetoed rule to steer to.
            // So does a number that reaches a place its host counts and the
            // side may not take ([`Constraints::counted`]).
            if let Some(number) = cx.target_worker {
                let counted = cx.counted.then_some((candidates, classes));
                if !buf.name_row(number, counted) {
                    return Some(TARGET_WORKER);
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
                return Some(PARTNERS);
            }
        }
        // A single request held to places opens out of line: by the fold a
        // whole pass or a sessions rule's run handed with the set, where one
        // came. Where that keeps a row, the rows kept are the rows the stages
        // leave, and none is asked ([`open_held`]).
        None if places::stated(cx) => {
            if open_held(facts, cx, buf, &set) {
                return None;
            }
        }
        // Every row: the places were asked by the arm above, once.
        None => {
            buf.keep_rows(0..candidates.len() as u32);
            intact = true;
        }
    }
    if buf.is_empty() {
        return Some(NO_STAGE);
    }
    if let Some(p) = partnered {
        intact = false;
        match only(p) {
            Some(one) => buf.retain(|i| candidates[i as usize].pair_class == one),
            None => buf.retain(|i| classed(p, candidates[i as usize].pair_class)),
        }
        if buf.is_empty() {
            return Some(PARTNERED);
        }
    }
    if encode {
        intact = false;
        buf.retain(|i| candidates[i as usize].ec_compatible);
        if buf.is_empty() {
            return Some(EC_COMPATIBLE);
        }
        buf.retain(|i| vision_fits(facts, &candidates[i as usize]));
        if buf.is_empty() {
            return Some(VISION);
        }
    }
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

/// The single plan's opening for a request a sessions rule pins or places:
/// the profile's filters over the set's whole pool, the survivors left in
/// `buf.kept`. `Some` answers a pass left with nobody: the shed, or the
/// engine's pick among rows the all-vetoed rule kept ([`vetoed::steered`]).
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

/// Runs `set`'s folded filter pass into `buf.kept` where one applies
/// ([`leads`] + [`keep_folded`] on a plain pool, [`fold_side`] on a pair
/// side). Returns `true` when at least one row survived; otherwise the
/// caller falls back to the staged pass (which handles `places`-held plain
/// pools through [`open_held`]).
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

/// What the single plan decides over a pool its filter half emptied: the
/// shed that names the stage, or the pick under `profile` among the rows
/// the all-vetoed rule kept in `buf.kept` ([`vetoed::steered`]). A plain
/// request ([`run_single`]), a side of a pair ([`run_side`]) and a request
/// of a sessions rule that kept no row ([`single_survivors`]) end here.
///
/// Cold and out of line, its arguments in the order the shed takes them: a
/// pass that keeps a row sets up nothing for this call.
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

/// The trace of a decision that counted its pool: `kept` holds every
/// survivor of the filters, and `scores` the scores of the set compared.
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

/// [`trace_of`] behind a draw. The rows stand in the draw's order, so
/// their best are read as a draw's ([`top_drawn`]); and a draw reads a
/// part of the pool, so its survivors are not counted.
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

/// The trace of a decision behind a draw that handed its rows out in an
/// order of its own: `best` names them best first, each with its score,
/// and the trace keeps the first of them. No survivor is counted, as
/// [`trace_drawn`] counts none, and no pass reads the scores again.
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

/// The trace of a decision over the rows `kept` and their `scores`: a
/// pool read whole, or the rows of a draw (`DRAWN`). One body, the read
/// of the best scores chosen where it is entered.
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

/// The `K` best of `scores` in descending order, each with its place in
/// the scan, into the first slots of `top`; the answer is how many there
/// are, and a slot past them is left as it was. A row enters when it
/// beats the lowest row kept, and moves above a kept row only when
/// strictly better, so equal scores keep the scan's order (the earlier
/// row ahead).
///
/// This is the read of a pool read whole. Its rows come in the host's
/// order decision after decision: a row that beats nobody kept is passed
/// over by one test, which a processor predicts.
///
/// The read has two parts, over one walk of the rows. The first fills the
/// slots, a slot a row, and answers there where the list ends among
/// them. Behind it the lowest kept score is held beside the slots, so
/// the test of a row that beats nobody reads no slot. One loop over
/// every row asked at each row whether the slots were full, and loaded
/// that score from them.
///
/// The slots are the caller's, not an array handed back: by count, the
/// array by value cost a whole pass a copy a decision in the ranked push
/// and four instructions a row in the trace.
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

/// [`top_pass`] behind a draw: the same answer at another cost. The rows
/// come in the draw's order and no test of a score is predicted, so each
/// row is placed by its key ([`top_keyed`]), the same work whatever it
/// scores. Three lists are read as the pass reads them: one under
/// [`KEYED_FROM`] rows, one that holds a score without an order, and one
/// past the keys' places.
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

/// From how many rows a draw's best scores are read by keys. A shorter
/// list holds few tests to mispredict, and the pass's form reads it in
/// fewer instructions: by count the four rows another picker draws cost
/// 92 more a decision by keys. Keys were measured over lists of sixteen
/// rows and more.
const KEYED_FROM: usize = 16;

/// How many bits of a key name a row's place: a list of up to
/// `1 << PLACE_BITS` rows is read by keys.
const PLACE_BITS: u32 = 20;

/// [`top_drawn`] over scores that order. Each row is one key: its score's
/// bits in the scores' order, above its place counted from the end, so the
/// greater key is the better score and, between equal scores, the earlier
/// row. The best `K` keys are kept by a maximum and a minimum a slot, the
/// same work whatever a row scores. A key is a whole number
/// under 2^52 and exact as an `f64`: a processor takes the greater of two
/// such numbers by one instruction, and of two integers by a conditional
/// move, which a compiler turns back into a branch inside a loop.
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

/// The reason a shed carries, read from the stage that emptied the pool: the
/// overload filter empties a pool only when every row it saw was over the
/// thresholds with the veto in force, so that stage alone means saturation.
fn reason_of(emptied_by: &str) -> ShedReason {
    if emptied_by == "not-overloaded" {
        ShedReason::Saturated
    } else {
        ShedReason::NoEndpoints
    }
}

/// A pool to decide over: narrowed to the rows of the classes a chosen
/// prefill's class pairs with when the decision is a pair's decode side
/// (`class`: those classes, sorted), or to the rows whose class is in the
/// sorted partnered list when it is the prefill side.
#[derive(Clone, Copy)]
struct Set<'a> {
    candidates: &'a [Candidate],
    class: Option<&'a [u32]>,
    partnered: Option<&'a [u32]>,
    /// The profile's filters as one test of a row, where the pass's caller
    /// holds the engine's fold of them. A whole pass hands it to its stages
    /// ([`run_whole`]): the set of a request held to places opens by it
    /// ([`open_held`]), and the all-vetoed rule's pass with the overload
    /// veto lifted asks it about a set that is the whole pool
    /// ([`vetoed::emptied`]). A pair's side is handed it too
    /// ([`Self::folded`]) where its profile runs it ([`run_side`]) or an
    /// assignment places it ([`Engine::assign`]), and a sessions rule's run
    /// hands it to every set it decides ([`Engine::decide_with_session`]);
    /// a side's own pass asks it ([`fold_side`], through [`fold_survivors`]
    /// for a sessions rule): the all-vetoed rule's passes over a side are
    /// staged. `None` from every other caller.
    fold: Option<RowTests>,
    /// The `epd` plan's filters apply: the pool is the encode pool and the
    /// rows' compatibility and vision bits are read.
    encode: bool,
    /// What the binding says of a pool a soft veto empties ([`AllVetoed`]):
    /// the filter half puts such a pool to the rule by this word
    /// ([`vetoed::emptied`]).
    vetoed: AllVetoed,
}

impl<'a> Set<'a> {
    /// Whether the set holds the single plan's whole pool: no class
    /// narrows it and no rule of the `epd` plan reads its rows, so the
    /// profile's filters alone decide which rows stand. The fold's pass
    /// over a whole pool is asked about such a set alone ([`keep_folded`]):
    /// by a whole pass ([`run_whole`]), by the pass of a request an
    /// assignment places ([`Engine::assign`]), by a sessions rule's folded
    /// pass ([`fold_survivors`]), by the all-vetoed rule's pass with the
    /// overload veto lifted (inside [`vetoed::emptied`]), and by the pass
    /// behind a draw over a pool's engines ([`engines::run_engines`]). A
    /// pair's side has a pass of its own ([`fold_side`]).
    const fn plain(&self) -> bool {
        self.class.is_none() && self.partnered.is_none() && !self.encode
    }

    /// One side of a pair: `candidates` narrowed by the classes a chosen
    /// prefill pairs with or by the partnered list. A side is put to no rule
    /// ([`AllVetoed::Unasked`]) until its caller says its binding's word
    /// ([`Self::ruled`]), as a live decode side and its shadow do. A prefill
    /// side says none, nor does its shadow, a pass that only names a shed's
    /// stage or an encode item's: a pool a veto empties there is shed.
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
            vetoed: AllVetoed::Unasked,
        }
    }

    /// The same rows put to no rule ([`AllVetoed::Unasked`]): a pass over
    /// them sheds a pool a veto empties, whatever the binding says. The
    /// rule's own passes run over such a set, and so does each pass of a
    /// kept key that reads the overload veto as it stands
    /// ([`Engine::keep`]).
    const fn shedding(self) -> Self {
        Self {
            vetoed: AllVetoed::Unasked,
            ..self
        }
    }

    /// The same rows put to their binding's all-vetoed rule by its word
    /// (`vetoed`): a pair's live decode side, and that side's shadow. Where
    /// a soft veto leaves such a side nobody, the rule steers it or sheds it
    /// as it does the single plan's pool ([`vetoed::emptied`]), over the
    /// side's own rows.
    const fn ruled(self, vetoed: AllVetoed) -> Self {
        Self { vetoed, ..self }
    }

    /// The same rows with their profile's fold: `fold` is the engine's own
    /// of that profile's filters, and none where the profile folds into
    /// nothing ([`RowTests::of`]). Its callers: a side of a pair's first
    /// decision that its profile runs, the decode of a pair decided again
    /// so, the pass of a side an assignment places ([`Engine::assign`]),
    /// and a sessions rule's run over any set it decides
    /// ([`Engine::decide_with_session`]). The fold's pass is asked ahead of
    /// the stages, through [`fold_side`] on a pair's side (and
    /// [`fold_survivors`] for a sessions rule).
    const fn folded(self, fold: Option<RowTests>) -> Self {
        Self { fold, ..self }
    }
}

/// The `epd` plan's vision rule: a request that holds pixels, an image or
/// a video ([`MediaCounts::holds_pixels`]), takes an encoder with a vision
/// encoder; a request that holds none takes any.
///
/// [`MediaCounts::holds_pixels`]: crate::engine::view::MediaCounts::holds_pixels
fn vision_fits(facts: &RequestFacts<'_>, c: &Candidate) -> bool {
    !facts.media.holds_pixels() || c.vision
}

/// The scoring half of a profile's run, over the survivors its filter half
/// left in `buf.kept`: the scorers and the picker ([`score_and_pick`]), then
/// the trace. A picker that pushes no target declined. A pair's decode
/// decided again hands `first`, the decode its first decision named: where
/// that decode is a survivor it leads the targets and the picker is not
/// asked ([`keep_first`]), while the profile's scorers still read the
/// survivors. Inlined: each of its callers is one profile's run, as it was
/// before the halves had names, and one that hands no `first` holds no
/// test of it.
///
/// A side's run answers nothing and writes its caller's room
/// ([`score_side`]): this half is a pool's own pass's and a shadow's.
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
    // The trace counts every survivor of the filters; its top rows are of
    // the compared set, which leads the survivors and alone holds scores.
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

/// The picker's turn of the scoring half, into `targets`: the scorers and
/// the picker ([`score_and_pick`]), or the decode a pair's first decision
/// named where it is a survivor ([`keep_first`]). Both forms of the half
/// take it ([`score_survivors`], [`score_side`]).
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
        // A kept decode spares the picker's turn alone: the scorers read
        // the survivors as ahead of a pick, and the trace holds their scores.
        buf.combine(profile, facts, candidates);
    }
}

/// [`score_survivors`] for a side's run ([`run_side`]), into the room its
/// caller lends: the pick is made where the decision stands, its targets
/// pushed there and its trace written there. A pick made beside its
/// decision and moved in had its targets copied.
///
/// `TOP` says whether a pick's trace is the side's own. A pair's decode
/// side says no ([`run_profile_joined`]): its pick stands under the
/// prefill side's trace, which the pair writes over the pick's
/// ([`Engine::decide_pair_into`]). Of the pick's own trace the pair keeps
/// the mark of a lifted veto alone, and this half lifts none. So the run
/// writes no trace and no pass over the scores runs for one: the pick
/// holds the trace it was made with, which names no profile. A shed is
/// traced whatever the word: a side's shed is the pair's own answer.
///
/// `turns` says the profile's picker is the crate's own rotation
/// ([`TURNS_ITS_SET`]). With no `first`, where its front said the key of
/// these very rows ([`WholeRows`]) and every row passed, the turn is taken
/// by that key.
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
    // The room holds the pick just written, and the picker pushes there.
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
    // The trace counts every survivor of the filters; its top rows are of
    // the compared set, which leads the survivors and alone holds scores.
    if pick.targets.is_empty() {
        let trace = trace_of(index, facts, pool, candidates, &buf.kept, buf.traced());
        *room = shed(ShedReason::PolicyDeclined, profile.picker.name(), trace);
        return;
    }
    if TOP {
        // In line: the trace's fields are written where the pick stands.
        // Answered by a call, the trace was copied into the pick.
        pick.trace = trace_by::<false>(index, facts, pool, candidates, &buf.kept, buf.traced());
    }
}

/// The pick [`score_and`] hands the rows it kept of `candidates`, where
/// `set` is their list's key: with every row kept, the rotation's turn is
/// taken by that key, with no read of the rows. A picker that narrowed the
/// rows is asked for its `pick` as ever. Both whole forms take it
/// ([`turn_whole`], [`Buffers::score_turned`]).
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

/// The scoring half of a whole pass that kept every row of a list under
/// the crate's own rotation ([`TURNS_ITS_SET`]), where the front that wrote
/// those very rows said the list's key ([`WholeRows`]): what
/// [`score_survivors`] answers with no `first`, with the rotation's turn
/// taken by `set`, that key. The rotation's `pick` takes the turn of the
/// same set by the same key, which it makes by reading every row kept
/// ([`push_turn`] hands out the rows for both); the list made it once. A
/// picker that narrowed the rows is asked for its `pick` as ever.
///
/// Out of line, and with the end of [`score_survivors`] written again:
/// the pass of any other profile holds one test of the scratch's word and
/// nothing of this ([`run_whole`]). By count, that end shared as one
/// function that takes the targets cost every whole pass a copy of them,
/// 30 instructions.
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

/// How many rows of workers tried a retry's turn at rest names
/// ([`turn_at_rest`]). A retry that tried more is the whole pass's.
#[cfg(feature = "in-process")]
const TRIED_ROWS: usize = 8;

/// The whole pass's answer to a retry over a list at rest, under the
/// crate's own rotation ([`TURNS_ITS_SET`]): no row is written and no
/// worker is read. `fixed` are the list's rows with no live value, in the
/// list's order. Its caller says the list rests
/// ([`Engine::decide_turned`]): every worker of it publishes its routing
/// state available, and the host states no veto, no exclusion and no
/// places beside the rows.
///
/// Every row then passes the tests of a row's health. A profile of those
/// tests and the test of the workers tried keeps every row but the rows of
/// those workers, and the pass takes the turn of that set by the key of
/// the rows it kept ([`RoundRobin::set_key`]). Here one fold over the
/// fixed rows makes that key, and the turn is the picker's own
/// ([`Picker::pick_among`]): the same rotation, stepped once. The targets
/// are the row at the turn and the rows kept behind it ([`push_turn`]).
/// The trace counts the set and names its first rows at a score of zero,
/// as the pass's does under no scorer, and names none for a caller that
/// reads none (`unread`).
///
/// `None` where the pass alone answers. That is a profile that holds a
/// scorer or a test of another kind, and one that lists no test of the
/// workers tried: its pass keeps those workers. It is a list every worker
/// of which was tried: the test of the workers tried is a soft filter's,
/// and steps aside there. It is also a retry that tried more rows than
/// [`TRIED_ROWS`].
///
/// Cold and out of line: a first attempt holds nothing of it.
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
    // The rows of the workers tried, by place and ascending, and the key
    // of every other row in the list's order.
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
    // The row at a place among the rows kept: each row tried at or ahead
    // of it moves it one place on.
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

/// One profile over one side of a pair: the filter half of its run, then
/// the scoring half. The pair plans run their sides through here; the single
/// plan runs the same two halves from its own opening ([`run_single`]).
/// The filter half asks one pass of the profile's fold first, where the
/// side's set carries it ([`fold_side`]). The stages run one by one where
/// that pass is not asked, and where it keeps no row ([`filter`]).
/// A side its filters emptied ends where the single plan's pool does
/// ([`single_emptied`]): in the all-vetoed rule's pick where the side's set
/// carries its binding's word ([`Set::ruled`]) and the rule kept rows, else
/// in the shed that names the stage. The decision is written into `room`
/// ([`run_side`]).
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

/// The stage word of a room that no road has written yet ([`undecided`]).
/// No stage of the crate bears it, and no decision is refused under it:
/// it is no name of the engine's own refusals.
pub(crate) const UNWRITTEN: &str = "unwritten";

/// What a decision's room holds ahead of the road that writes it: a shed
/// under the word of such a room ([`UNWRITTEN`]). A side's run
/// ([`run_side`]) and a pair's decision ([`Engine::decide_pair_into`])
/// write the rooms their callers lend, so a room holds a value first.
/// Each road writes its room whole, and nobody reads this value
/// ([`written`]).
#[inline(always)]
pub(crate) fn undecided() -> Decision {
    shed(ShedReason::PolicyDeclined, UNWRITTEN, Trace::default())
}

/// Whether a road wrote `decision` into its room: it is not the value the
/// room was made with ([`undecided`]), compared whole. A road that returns
/// ahead of its write compiles, and that first value reads as a shed. So
/// a debug build asks this where a decision is read out of the room it
/// was made in, and a release build runs nothing for it. A host's stage
/// may bear the room's word: its shed names the profile it ran under,
/// which the room's first value does not.
pub(crate) fn written(decision: &Decision) -> bool {
    *decision != undecided()
}

/// What a debug build says of a decision read out of a room that no road
/// wrote ([`written`]).
pub(crate) const UNWRITTEN_ROOM: &str = "a road of the decision returned ahead of its room's write";

/// [`run_profile`] for a side of a pair's own first decision. Where the
/// stages run, they are asked by the function that reads the front's word
/// that the decision's picks take no turn of a list ([`filter_side`],
/// `Scratch::turnless`), and a name they answer goes to that side's own
/// home ([`side_emptied`]). The prefill side runs this one, and the decode
/// side the one that names no best row ([`run_profile_joined`]). The run
/// over an encode request's encoders and a decode decided again are
/// [`run_profile`]'s and [`run_side`]'s own, and read no word.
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
    run_side::<true, true>(profile, index, facts, pool, set, cx, buf, None, turns, room);
}

/// [`run_pair_side`] for the decode side of a pair's first decision. A pick
/// of that side is joined under the prefill side's trace, which the pair
/// keeps whole: of the decode's own it keeps the mark of a lifted veto
/// alone ([`Engine::decide_pair`]). So the side's pick names no best row
/// ([`score_side`], [`side_emptied`]). Its shed is the pair's answer
/// and names them. The room is the pair's own, where the pick becomes
/// the pair's.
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
    room: &mut Decision,
) {
    run_side::<true, false>(profile, index, facts, pool, set, cx, buf, None, turns, room);
}

/// The body of [`run_profile`], which hands no `first`. A pair's decode
/// decided again enters here with the decode its first decision named,
/// where its profile keeps such a decode ([`keeps_its_first`],
/// [`Engine::decide_decode`]): the scoring half keeps that decode where
/// it is a survivor ([`score_survivors`]). That call's shadow hands the
/// decode to its own run the same way ([`run_side_lent`],
/// [`Engine::shadow_decode_later`]).
/// Inlined into each: a run that hands no `first` holds no test of one.
///
/// The filter half asks the profile's fold first, where the side's set
/// carries one: one pass of that test over the side's list, each row
/// asked for its class too ([`fold_side`]). The stages run where that
/// pass is not asked about the side, and where it keeps no row
/// ([`filter`]).
///
/// `OF_A_PAIR` says whose run it is. The instances a pair's own sides run
/// ([`run_pair_side`], [`run_profile_joined`]) ask the stages and the home
/// of a name by such a side's two functions ([`filter_side`],
/// [`side_emptied`]). Each takes the arguments of the function it stands
/// for, so such a run holds the calls of any other and is the same to the
/// instruction. By count, a test of the word in the run itself, or one
/// call more beside it, cost every side's run one to four instructions, a
/// side its fold decides among them.
///
/// `TOP` is the scoring half's word of a pick's best rows
/// ([`score_side`]): a decode decided again says yes, as its trace is
/// its answer's. A pair's side hands the word to its home for a name
/// ([`side_emptied`]), which writes that half's end again.
///
/// The decision is written into `room`, which the caller lends, whatever
/// the room held: the run's caller reads it where it was written.
/// Answered as a value, a side's pick was made beside its decision and
/// its targets were copied in: 30 instructions a side, counted with
/// Callgrind.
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
    // A set that carries no fold pays this one test of it: the fold's half
    // stands out of line.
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

/// The word that names a member no list holds, folded behind a set's rows
/// where a pick takes no turn of them ([`stages_turnless`]): the crate's
/// own rotation then turns the same rows by a rotation of such picks' own
/// ([`RoundRobin::key_with`]).
const TURNLESS_NAME: u64 = 0x6e6f_5f74_7572_6e00;

/// [`filter`] for a side of a pair's own decision ([`run_pair_side`]): the
/// stages, behind one read of the front's word that the decision's picks
/// take no turn of a list (`Scratch::turnless`). Under no word the
/// stages are a jump away. Under the word they stand with the word's
/// pick, out of line ([`stages_turnless`]). Its arguments are the stages'
/// own, and it is never built into its caller. A side held to no place
/// that its fold decides reads nothing. A side held to places reads the
/// word once in its fold's pass ([`fold_side_held`]), and a side its
/// stages decide pays this one read.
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

/// A speculative pair states every place and uses the built-in rotation.
/// Its fold yields to the stages ([`fold_side_held`]). A lifted pass makes
/// its own pick later. Otherwise the targets wait in [`TURNLESS_PICK`]
/// for [`side_emptied`], with the picker's name as the stage of a decline.
/// Read the name first so no host code runs between the write and the read.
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
    /// The targets of a pick made under the front's word
    /// ([`stages_turnless`]), on their way to the side's home for a name
    /// ([`side_emptied`]): the two calls stand one behind the other in a
    /// side's run, on one thread, and nothing waits here between two runs.
    /// They wait in no field of the buffers: by count, such a field moved
    /// the buffers' other fields, and the fold's loop then ran two
    /// instructions more a row.
    static TURNLESS_PICK: std::cell::Cell<Option<Targets>> =
        const { std::cell::Cell::new(None) };
}

/// [`single_emptied`] for a side of a pair's own decision
/// ([`run_pair_side`]): the home of a name its stages answered. Where the
/// pick of a side under the front's word waits in the thread's cell
/// ([`stages_turnless`]), the decision is that pick's, written here by
/// value as [`turn_whole`] writes a single request's: `emptied_by` is
/// then the picker's name. Any other name is the emptied side's.
///
/// `TOP` is the word of the side's scoring half ([`score_side`]). With
/// it this end names the pick's best rows, as that half does. Without
/// it that half writes no trace for its pick, and this end still writes
/// one, which counts the side's rows and names no best row. Nobody reads
/// the difference: the pair writes the prefill side's trace over a
/// joined pick's ([`run_profile_joined`]). A shed names its best rows
/// whatever the word. The decision is written into the run's room
/// ([`run_side`]).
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

/// The filter half of a pass over a pair's side by the profile's fold:
/// whether the fold's one pass kept rows of the side, which then stand in
/// `buf.kept`. Three passes ask it: the run of a side by its profile
/// ([`run_side`]), the pass of a side an assignment places
/// ([`Engine::assign`]), and a sessions rule's folded pass over a non-plain
/// set ([`fold_survivors`], from [`Engine::decide_with_session`]). Where it
/// says no, its caller asks the stages: the fold is not asked about the
/// side ([`side_fold`]), or its pass kept no row ([`keep_side_folded`]).
///
/// A side its host holds to places has its pass out of line
/// ([`fold_side_held`]). A side held to none is asked the one test of
/// the places it was asked, and holds nothing more of that pass.
///
/// Out of line: each caller holds one call of it, and a pass whose
/// profile folds into nothing holds nothing more of the fold.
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
    // The fold's pass asks for every buffer's room, as the whole pass's
    // does: no pass of another kind behind it grows a list.
    buf.reserve(set.candidates.len());
    buf.keep_side_folded(tests, facts, set.candidates, classes, cx)
}

/// [`fold_side`] for a side its host holds to places: every buffer's
/// room, as the whole side's pass asks it, and the fold's one pass over
/// the rows at the places ([`keep_side_held`]).
///
/// A side under the front's word that its pick takes no turn of a list
/// (`Scratch::turnless`) is not this pass's. It says no at once, and
/// the stages decide the side: they read the word ([`filter_side`]). Such
/// a front states every place of the side's list, so the side always
/// comes here.
///
/// Out of line: a side held to no places holds nothing of it.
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

/// What a side's run asks of its profile's fold ([`side_fold`]).
enum SideFold<'a> {
    /// Nothing: the stages are asked at once.
    Stages,
    /// The fold as the decision asks it ([`RowTests::asked`]), over the
    /// side's whole list, with the classes the side is narrowed to.
    Whole(RowTests, &'a [u32]),
    /// The same, over the rows at the places the side's host holds it
    /// to ([`places`]).
    Held(RowTests, &'a [u32]),
}

/// What a side's run asks of the profile's fold about its rows: the fold
/// as the decision asks it ([`RowTests::asked`]) with the classes the
/// side is narrowed to, or nothing where the stages are asked at once.
///
/// Nothing for a set that carries no fold ([`Set::folded`]), and for one
/// that does not name its classes once: by the classes a chosen prefill
/// pairs with, or by the partnered list. So for a set under the `epd`
/// plan's rules. A side its host holds to places is asked its fold over
/// the rows at them ([`places`], [`keep_side_held`]). One that names its
/// decode by number beside them is the stages'
/// ([`Constraints::target_worker`]): the staged pass counts the number
/// among the rows it opens with, and keeps the one row it reaches. No row
/// is read here: each pass leads itself ([`keep_side_folded`]).
///
/// The places are tested once, here, where the test stood: a side held
/// to none goes on as it did.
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
        if cx.target_worker.is_some() {
            return SideFold::Stages;
        }
        return SideFold::Held(tests.asked(facts, cx), classes);
    }
    SideFold::Whole(tests.asked(facts, cx), classes)
}

/// Whether a folded pass should index `facts.tried` or `cx.excluded` in
/// [`IdSets`] instead of scanning that slice per candidate.
#[inline(always)]
fn uses_tried_index(tests: RowTests, facts: &RequestFacts<'_>, cx: &Constraints<'_>) -> bool {
    tests.tests_tried() && needs_index(facts.tried, cx.excluded)
}

/// The filter half of a pass over one side of a pair by the profile's one
/// test of a row: the rows of `classes` that every filter keeps are left
/// in `kept`, in the list's order. Says whether it kept one, and leaves
/// `kept` empty where it says no. The fold's half of a side's pass asks it
/// ([`fold_side`]).
///
/// Where it kept a row, these are the rows the staged pass leaves
/// ([`filter`]). That pass keeps the rows of the side's classes first, in
/// the list's order, and each stage then drops the rows its own `keep`
/// refuses. A row of the classes that every filter keeps outlives every
/// stage, so no stage empties the side and no soft filter steps aside.
/// Where it kept none, the pass says nothing of the side, and its caller
/// asks the stages: the staged pass alone names the stage that emptied a
/// side, lets a soft filter step aside and asks the all-vetoed rule.
///
/// The pass leads itself, where a whole pass asks its lead first
/// ([`leads`]): it ends with a no once [`FOLD_LEAD`] rows of the side's
/// classes were refused and no row is kept ([`side_pass`]). So a side
/// whose every row is refused is put to the stages after those rows, and
/// the count is read only at a row refused while none is kept: a side
/// whose first row of its classes is kept never reads it. The rows of
/// other classes are passed over, each for one test of its class: a list
/// that holds one class after another leads each class by its own rows.
///
/// `tests` is the set as the decision asks it ([`RowTests::asked`]), and
/// no side its host holds to places comes here ([`side_fold`]): it has a
/// pass of its own, over the rows at them ([`keep_side_held`]). The usual
/// side, a list of one class under no standing veto of its host, is the
/// one loop here: each row's class is compared with the list's, as the
/// staged pass compares it ([`only`]). Every other side is passed out of
/// line ([`keep_side_unusual`]).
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

/// [`keep_side_folded`] over a side that is not the usual one: under a
/// standing veto of its host, or narrowed by a list that is not of one
/// class. Such a list is searched for each row's class, as the staged
/// pass searches it ([`classed`]). The host's mask is asked as the whole
/// pass's fold asks it ([`keep_folded`]): about a row the tests keep, by
/// the row's place in the side's list, and a mask as long as the list is
/// taken to name every row of it: the pass then asks no row and keeps
/// none. A row the mask names is neither kept nor counted as refused.
/// Its caller emptied `kept`.
///
/// Out of line: the usual side's loop holds nothing of these.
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

/// [`keep_side_folded`] over a side its host holds to places: the one
/// pass over the rows at them and over no other row ([`places::held`]),
/// in the order their host states them. A place past the list's end names
/// no row. The lead is counted among the rows at the places: the pass
/// ends with a no once [`FOLD_LEAD`] of them that the side's classes keep
/// were refused and none is kept. The host's mask is asked as over a
/// whole side ([`keep_side_unusual`]): by a row's place in the list,
/// never by its turn among the places, and a mask as long as the list is
/// taken to name every row of it.
///
/// Where it kept a row, these are the rows the staged pass leaves: that
/// pass opens with the places, keeps the rows of the side's classes, and
/// each stage then drops the rows its own `keep` refuses ([`filter`]). A
/// row at the places that every filter keeps outlives every stage, so no
/// stage empties the side and no soft filter steps aside. Where it kept
/// none, `kept` is left empty and its caller asks the stages.
///
/// The usual side is the one loop here, as over a whole side
/// ([`keep_side_folded`]): a list of one class under no standing veto of
/// its host, each row's class compared with the list's and the mask not
/// asked. Every other side is passed out of line
/// ([`keep_side_held_unusual`]).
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

/// [`keep_side_held`] over a side that is not the usual one: under a
/// standing veto of its host, or narrowed by a list that is not of one
/// class, as [`keep_side_unusual`] is for a whole side. Its caller
/// emptied `kept`.
///
/// Out of line: the usual side's loop holds nothing of these.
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

/// One pass of a side's fold over `candidates`, the rows it keeps pushed
/// to `kept` in the list's order: a row is asked `of_class`, then the
/// tests, then the host's mask where `masked` says a veto stands. Says
/// whether a row is kept; its caller emptied `kept`. Every row of the
/// list is passed, each with its place in it ([`side_pass_over`]).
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

/// [`side_pass`] over `rows`, each with its place in the side's list:
/// every row of the list, or the rows at the places the side is held to
/// ([`places::held`]). The rows kept are pushed to `kept` by their
/// places, in the order they come, and the host's mask is asked at a
/// row's place. The rows at a single request's places are passed so too,
/// with no class to ask ([`keep_held`]).
///
/// The pass is two loops. The first is the side's lead: it walks to the
/// first row kept, and ends the pass with a no once [`FOLD_LEAD`] rows
/// that `of_class` keeps were refused by the tests, or the rows end. The
/// second keeps the rows behind that one and counts nothing. By count,
/// written as one loop that reads the count at each refused row, a pair of
/// the bench's `pair_round_robin` cell read 138 instructions more over 8
/// rows a side and 1,260 more over 64.
///
/// `HELD` says the rows are those at the places a list is held to
/// ([`places::held`]), and no other rows come under it. Over more than
/// [`ROOM_PAYS`] places, the rows behind the first one kept are then
/// written into room the list is given once, for the places stated less
/// that one ([`places::count`]). No row asks the list to grow, so the loop
/// holds no call and keeps its registers. A debug build refuses rows that
/// could outnumber the room.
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
    // A list held to few places pushes its rows too: the room's one call
    // would cost them more than it spares ([`ROOM_PAYS`]).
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
    // The first row kept is one of the places stated, and the rows behind
    // it are the rest of them: room for the places less one holds every
    // row that can come, and a row that found none would end the pass.
    let first = kept.len();
    kept.resize(first + places::count(cx).saturating_sub(1), 0);
    // The room is read once, as a slice: the loop then holds its start
    // and its length, and reads neither again behind a row it wrote.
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

/// `facts` with the ring and the places a lender answered, where it
/// answered any. A shadow's run ([`run_side_lent`]), the admission
/// limit's test behind it and the steps of the pair's default that a
/// side's shadow follows (`shadow_side`) all state the request through
/// this, so each judges on the facts the run shows its filters.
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

/// [`run_side`] for a pair side's shadow, which may be stated a place of
/// its own on the ring its request lends ([`Engine::side_ring_profile`]).
/// Under a profile none of whose filters declares the ring need
/// ([`Filter::needs`]), `lent` is asked between the two halves, behind the
/// filter half. A set the filters emptied ends where every side's does
/// ([`single_emptied`]): a shed asks nothing, as no stage would read the
/// place, and the all-vetoed rule's pick is scored on it. The filter half reads
/// `facts` as they stand, with no ring and no place, and the scoring half
/// reads them with the ring and the places `lent` answers, where it
/// answers any. Under a profile with such a filter (`ahead`), `lent` is
/// asked ahead of the filter half and both halves read what it answers,
/// as the stages of a live profile do, or `facts` as they stand where it
/// answers none: the lender is then asked for a set the filters may
/// empty. Out of line: a shadow's run alone enters here.
#[expect(
    clippy::too_many_arguments,
    reason = "a side's run, beside what its shadow is lent"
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
    if let Some(emptied_by) = emptied {
        return single_emptied(
            profile, index, facts, pool, candidates, emptied_by, buf, first,
        );
    }
    score_survivors(profile, index, facts, pool, candidates, buf, first)
}

/// Whether a decode decided again under `profile` keeps the decode its
/// pair's first decision named, where the call is handed one: its picker
/// takes turns, under no scorer or one the picker does not read. The live
/// call asks it of its decode profile ([`Engine::decide_decode`]), and
/// that call's shadow of its own ([`Engine::shadow_decode_later`]).
#[inline]
fn keeps_its_first(profile: Planned<'_>) -> bool {
    profile.picker.takes_turns() && (profile.scorers.is_empty() || profile.picker.picks_alone())
}

/// The targets of a pair's decode decided again where `first`, the worker
/// and the rank of the decode the pair's first decision named, is one of
/// the survivors in `buf.kept`: that decode, then the survivors behind it
/// in their order, wrapping, to the count a pick names. They are the
/// alternates a rotation's pick at that decode hands, and the scores are a
/// pick's under no scorer. `false` where `first` is none of the survivors,
/// with nothing written: the picker then picks among them.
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

/// The staged pass of the single plan over `set` (an `epd` plan's encode
/// item among its sets, its rules in `set`): the filter half of the
/// profile's run, a stage at a time, then the scoring half; a pool the
/// filters emptied ends in the plan's one home for it ([`single_emptied`]).
/// The filter half has put such a pool to the binding's all-vetoed rule by
/// then, so the pass holds nothing for the rule. Its callers: the whole
/// pass where the fold keeps no row ([`run_whole`]), an encode item, the
/// draw over a pool's engines, and the walk under a lifted veto. Inlined
/// into each.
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

/// The whole pass at the decision's own door, and the one a draw widens to
/// ([`run_drawn`]). The profile and its fold are read here, by the index,
/// as a draw reads them. Where the build folded the profile's filters into
/// one test of a row ([`RowTests::of`]) and the set is the plan's whole
/// pool ([`Set::plain`]), the filter half is one pass of that test
/// ([`keep_folded`]). Where that pass keeps no row, or the profile holds a
/// filter the engine does not fold, the stages run one by one
/// ([`run_single`]). An encode item's set is not the whole pool's: its own
/// rules stand ahead of the profile's, stage by stage. A pair's side is
/// not the whole pool's either, and comes through another door: its own
/// run asks the fold beside the side's classes ([`run_side`]).
///
/// The fold is asked about the pool only where the request is held to no
/// places and one of the pool's first rows passes it ([`leads`]): a pool
/// whose every row is refused is put to the stages at once, which alone
/// say what refused it, and so is a request held to places. The stages
/// take the fold with their set. The set of a request held to places
/// opens by it, over the rows at them ([`open_held`]). Where the overload
/// veto empties the pool of a request held to none, the all-vetoed rule's
/// pass with that veto lifted asks it ([`vetoed::emptied`]).
///
/// A caller that reads the decision's first target and no other
/// (`Scratch::first_alone`) has a door of its own ([`run_whole_first`]),
/// and the pass's callers ask the scratch's word between the two
/// ([`run_whole_for_caller`]): this door holds nothing of that caller. Both
/// doors run one body ([`whole_pass`]).
///
/// Out of line: the decision's entry holds nothing of the pass. By count,
/// inlined there the pass read 27 instructions fewer over 8 rows, and a
/// decision of any other kind 7 to 9 more.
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

/// The whole pass by the door its caller's word names: [`run_whole_first`]
/// for a caller that reads the decision's first target and no other
/// (`Scratch::first_alone`), and [`run_whole`] for any other. The word is
/// asked first: no front states it for a decision anybody reads further,
/// which pays that one test.
///
/// In line where the decision's entry asks the pass: by count, with the
/// word asked inside the plain door a whole decision of any other caller
/// read 12 instructions more over 8 rows, and 3 with it asked here. A
/// draw that widens to the pass asks through a call
/// ([`run_whole_behind_draw`]).
#[inline(always)]
fn run_whole_for_caller(
    engine: &Engine,
    index: u16,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    set: Set<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    if buf.first_alone {
        return run_whole_first(engine, index, facts, pool, set, cx, buf);
    }
    run_whole(engine, index, facts, pool, set, cx, buf)
}

/// [`run_whole_for_caller`] as a call, for a draw that widens to the whole
/// pass ([`run_drawn`]): the draw's own answer runs none of it. By count,
/// with the word asked in line there a decision its draw answers read 4
/// instructions more.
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
    run_whole_for_caller(engine, index, facts, pool, set, cx, buf)
}

/// The whole pass of a caller that reads the decision's first target and
/// no other (`Scratch::first_alone`). It is answered by rank at any pool
/// size, where the profile's ranks may put rows in front and every row
/// holds a report ([`reports_stand`]), as the ranked pass asks from its
/// floor up ([`RANK_FROM`]): the scoring half asks the stages by rank
/// behind either filter half ([`rank_survivors`]), and one row in front is
/// its answer. Under any other profile, and over a pool with a row that
/// holds no report, its pass is the plain one.
///
/// Out of line: by count, with these conditions asked inside the plain
/// door, a whole decision of any other caller read 21 instructions more
/// over 8 rows.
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
    let by_rank = engine.marks[at].ranked()
        && engine.orders[at].fronts != 0
        && reports_stand(engine, facts, pool, set.candidates, cx);
    whole_pass(engine, index, facts, pool, set, cx, buf, by_rank)
}

/// The body of the whole pass, for its two doors ([`run_whole`],
/// [`run_whole_first`]). `by_rank` says that the scoring half asks the
/// stages by rank ([`rank_survivors`], [`run_ranked`]). Inlined into each
/// door: the plain one states `false`, and holds nothing of a decision by
/// rank.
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
    let (profile, rows) = (|| engine.planned_at(index), engine.row_tests[at]);
    // The stages take the fold with their set. Written in place and
    // first: by count, a copy of the set made for the stages behind the
    // fold's pass cost a pool put to them 17 instructions.
    set.fold = rows;
    let candidates = set.candidates;
    let led = match rows {
        Some(tests) if set.plain() => leads(tests, facts, candidates, cx, buf),
        _ => None,
    };
    if let Some(tests) = led {
        // The fold's pass asks for every buffer's room, as a draw does:
        // no pass of another kind behind it grows a list.
        buf.reserve(candidates.len());
        if buf.keep_folded(tests, facts, candidates, cx) {
            // The front that wrote these very rows whole said the list's
            // key ([`WholeRows`]): where the fold kept every row and the
            // profile's picker is the crate's own rotation, the pass
            // turns the set by it. The word is asked first: no front
            // states one under a document without the rotation, whose
            // pass pays that one test.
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

/// The rows at a pool's front that settle whether the fold is asked about
/// the pool ([`leads`]). By count, a pool of 8 rows that sheds read 177
/// instructions more than the stages alone where the fold ran its whole
/// pass first and kept nobody, and reads 95 more where four rows settle
/// it, at any size; the check costs a pool that keeps a row 38. With every
/// second row refused, fifteen pools of sixteen keep the fold. The fold's
/// pass over a pair's side ends by the same count: so many rows of the
/// side's classes refused, and none kept ([`side_pass`]).
const FOLD_LEAD: usize = 4;

/// The most places a list is held to whose fold's pass still pushes each
/// row it keeps, as over a whole list ([`side_pass_over`]). Over more
/// places the pass takes its room once. The room is one call, with its
/// fill, and a row written into it spares a part of a push: the call pays
/// only where some rows follow it.
const ROOM_PAYS: usize = 8;

/// The fold's lead: `tests`, a profile's fold, as the decision asks it
/// ([`RowTests::asked`]) where the fold's pass is asked about the pool
/// ([`keep_folded`]), and none where the stages are asked at once.
///
/// A request its host holds to places is the stages' ([`places`]): the
/// staged pass opens its set with them, and the fold's pass would keep
/// rows outside them. The places are asked first, so the lead reads no
/// row of such a request: its staged pass opens by the fold over the rows
/// at the places ([`open_held`]). Then one of the pool's first
/// [`FOLD_LEAD`] rows must pass the fold. The fold's pass is a bet that
/// the pool holds a row every filter keeps, and a pass that keeps nobody
/// is paid for twice: the stages run behind it. The host's mask is not
/// asked here: a front row it names only sends the pool to the fold's
/// pass, which asks it.
#[inline(always)]
fn leads(
    tests: RowTests,
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Option<RowTests> {
    if places::stated(cx) {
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

/// The filter half of a pass over the single plan's whole pool by the
/// profile's one test of a row, where the build folded its filters into one
/// ([`RowTests::of`]). Five passes ask it: a plain request's whole pass
/// ([`run_whole`]), the pass of a request its binding's assignment places
/// ([`Engine::assign`]), a sessions rule's folded pass ([`fold_survivors`]),
/// the all-vetoed rule's pass with the overload veto
/// lifted (inside [`vetoed::emptied`]), and the pass behind a draw over a
/// pool's engines that kept a row ([`engines::run_engines`]). The rows the
/// pass keeps are left in `kept`, in the pool's order. Says whether it
/// kept one.
///
/// Where it did, these are the rows the staged pass leaves ([`filter`]).
/// A row every filter keeps outlives every stage, so no stage empties the
/// pool and no soft filter steps aside, and each stage drops the rows its
/// own `keep` refuses. Where it kept none, the pass says nothing of the
/// pool, and its caller asks the stages: the staged pass alone names the
/// stage that emptied a pool, lets a soft filter step aside and asks the
/// all-vetoed rule.
///
/// `tests` is the set as the decision asks it: which tests the request's
/// own facts leave out is settled once, ahead of the pass
/// ([`RowTests::asked`]). No request its host holds to places comes here
/// ([`places`]): the staged pass opens its set with them, and the fold's
/// lead sends such a request there ([`leads`]).
///
/// The host's mask is asked about a row only where a veto stands, by the
/// row's place ahead of the fold's own tests. A mask as long as the pool is
/// taken to name every row of it ([`Constraints::stalled`]: the pool's
/// places, in order): the pass then asks no row and keeps none. A host that
/// holds every worker back would else pay the pass whole, stepping the mask
/// cursor across every row, and the stages behind it.
///
/// Out of line: the loop holds its own registers. By count, inlined into
/// the decision it read 72 instructions more over a pool of 8 rows.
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

/// [`keep_folded`] with indexed exclusions prepared once on `buf`.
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

/// [`keep_folded`] for a request its host holds to places: the one pass
/// over the rows at them and over no other row ([`places::held`]), in the
/// order their host states them. A place past the pool's end names no row.
/// The opening of such a request's staged pass asks it ([`open_held`]).
///
/// The pass leads itself, where a pass over the pool asks its lead first
/// ([`leads`]): it ends with a no once [`FOLD_LEAD`] of the rows at the
/// places were refused and none is kept ([`side_pass_over`]). The host's
/// mask is asked as over the pool: by a row's place in it, never by its
/// turn among the places, and a mask as long as the pool is taken to name
/// every row of it.
///
/// Where it kept a row, these are the rows the stages leave: their set
/// opens with the places, and each stage then drops the rows its own
/// `keep` refuses ([`filter`]). A row at the places that every filter
/// keeps outlives every stage, so no stage empties the set and no soft
/// filter steps aside. Where it kept none, `kept` is left empty and its
/// caller opens the stages' set: they alone name the stage that emptied a
/// set, let a soft filter step aside and ask the all-vetoed rule.
///
/// Out of line: a request held to no places runs none of it.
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

/// [`keep_held`] under a standing host veto or indexed exclusions.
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

/// The opening of a single request's set where its host holds the request
/// to places ([`filter`]): the rows the stages are to read, or the rows
/// they would leave. `true` says the second, and no stage is asked.
///
/// Where a whole pass or a sessions rule's run
/// ([`Engine::decide_with_session`]) handed its fold with the set
/// ([`Set::fold`]) and the set is the plan's whole pool ([`Set::plain`]),
/// the fold is asked of the rows at the places in one pass ([`keep_held`]).
/// Where that pass keeps a row, the rows kept are the rows the stages
/// leave, in their order. Where it keeps none, or no fold came with the
/// set, the set opens with the places and the stages run ([`places::open`]).
/// The all-vetoed rule's own passes over such a request open the same way:
/// their sets hold the fold too ([`vetoed::emptied`]). The pass of a
/// request an assignment places is handed none, and stays staged.
///
/// Cold and out of line: a set opened over every row keeps the code it
/// had, as it does beside the places' own opening ([`places::open`]). The
/// set is lent, not handed: by count, a set handed whole was copied ahead
/// of the whole pass's lead, and a request held to no places read 3
/// instructions more.
#[cold]
#[inline(never)]
fn open_held(
    facts: &RequestFacts<'_>,
    cx: &Constraints<'_>,
    buf: &mut Buffers,
    set: &Set<'_>,
) -> bool {
    if let Some(tests) = set.fold {
        if set.plain() && buf.keep_held(tests.asked(facts, cx), facts, set.candidates, cx) {
            return true;
        }
    }
    buf.open(set.candidates.len(), cx);
    false
}

/// Whether a profile's single-plan decision may draw first ([`run_drawn`]):
/// its picker draws first and every other stage answers row by row, or the
/// profile is unfiltered, scorerless `best` whose draw matches `push_alike`
/// seed for seed. A scorer that weighs every holder
/// ([`Scorer::weighs_every_holder`]) is handed them behind a draw the rows
/// named join ([`Picker::joined_by_named`]) and behind no other: under any
/// other picker its profile does not draw.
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

/// The rows a host named join the rows a picker drew
/// ([`Picker::joined_by_named`]): each named row every filter keeps is
/// pushed behind the draw, none twice, the holders before the warming rows.
/// Returns the mean in flight of the rows drawn, which the spill gate reads
/// in place of the mean of the rows handed. A named row past the pool names
/// no candidate and is passed over.
/// Local-count mean and presence of a verified idle peer, over the same already drawn rows.
#[inline(always)]
fn drawn_spill_load(
    facts: &RequestFacts<'_>,
    candidates: &[Candidate],
    kept: &[u32],
    cutoff: LoadReportCutoff,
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
        idle |= !idle && local == 0 && cutoff.load(row).is_some_and(|load| load.queue_idle());
    }
    (sum as f32 / kept.len().max(1) as f32, idle)
}

fn join_named(
    facts: &RequestFacts<'_>,
    named: &AffinityRows<'_>,
    candidates: &[Candidate],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
    cutoff: LoadReportCutoff,
) -> (f32, bool) {
    let loads = drawn_spill_load(facts, candidates, kept, cutoff, !named.holders.is_empty());
    let holders = named.holders.iter().map(|holder| holder.row);
    for row in holders.chain(named.warming.iter().copied()) {
        if !kept.contains(&row) && candidates.get(row as usize).is_some_and(&mut *keep) {
            kept.push(row);
        }
    }
    loads
}

/// [`join_named`] for a host that may ask to be asked again
/// ([`AffinityRows::asks_again`]): the same rows join, in the same order.
/// `None` where the host does ask and no holder it named stands among the
/// rows kept: the draw kept none, and the filters refused each one asked
/// here. Nothing has joined then, the rows kept are the rows drawn, and no
/// warming row is asked.
///
/// The holders join first, by [`join_named`]'s own test of a row, and the
/// host's word is read where the rows kept did not grow: a join that keeps
/// a holder pays one compare for it.
fn join_or_none(
    facts: &RequestFacts<'_>,
    named: &AffinityRows<'_>,
    candidates: &[Candidate],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    kept: &mut Vec<u32>,
    cutoff: LoadReportCutoff,
) -> Option<(f32, bool)> {
    let loads = drawn_spill_load(facts, candidates, kept, cutoff, !named.holders.is_empty());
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

/// Whether a row of `kept` is a holder `named` names: the draw itself kept
/// one, so the join pushed none ([`join_or_none`]). Out of line: asked only
/// where no holder joined a full naming.
#[cold]
#[inline(never)]
fn draws_a_holder(named: &AffinityRows<'_>, kept: &[u32]) -> bool {
    named
        .holders
        .iter()
        .any(|holder| kept.contains(&holder.row))
}

/// What a draw of the profile at `index` that handed out no target answers
/// a host that asks to be asked again ([`AffinityRows::asks_again`]), ahead
/// of the whole pass: `None` for every other host, and the pass decides.
///
/// The pass would decide by a full naming none of whose holders is known
/// to pass. Behind a draw that kept rows (`drew`) and a join of the rows
/// named, a holder among `kept` passed: the pass decides. With none there
/// the filters refused each holder, and the answer names the profile
/// ([`Decision::again_under`]).
///
/// A draw that kept nobody asked about no holder. Its filters are asked
/// here of each holder named, up to the first that passes (`passes`, which
/// writes the holder's record first): the pass decides behind one that
/// does, and the answer names the profile where none does. So the host
/// asks its own test of no holder behind either draw. `passes` is `None`
/// under a picker that the rows named do not join: no filter is asked, and
/// the answer says so ([`Decision::again`]).
///
/// Cold and out of line: a draw that hands out a target never comes here.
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

/// [`Buffers::draw_left`] where a draw stood: it is handed on to the ask that
/// follows its answer ([`AffinityRows::asked_again`]), where it is this
/// request's own under `profile` over the list of `fixed` ([`DrawOf`]). Any
/// other draw is dropped: its host never asked again.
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

/// The picker's order of a draw the rows a host named join
/// ([`Picker::joined_by_named`]): the named rows join the rows drawn
/// ([`join_named`]) and the stages are handed the drawn rows' mean in
/// flight. Out of line: a draw nothing joins keeps the code it had.
///
/// `AGAIN` is the word of a draw whose host may ask to be asked again
/// ([`AffinityRows::asks_again`]). The rows then join by
/// [`join_or_none`], and where it answers none no stage is asked and no
/// target handed out: the filters kept no holder of a full naming. The
/// word is a parameter of the type, so the order of any other draw is the
/// code it was.
#[expect(
    clippy::too_many_arguments,
    reason = "the draw's inputs and buffers plus the cutoff shared with the scorers"
)]
#[inline(never)]
fn order_joined<const AGAIN: bool>(
    profile: Planned<'_>,
    after: &RequestFacts<'_>,
    named: AffinityRows<'_>,
    candidates: &[Candidate],
    keep: &mut dyn FnMut(&Candidate) -> bool,
    buf: &mut Buffers,
    out: &mut Targets,
    cutoff: LoadReportCutoff,
) {
    let (mean, drawn_idle_peer) = if AGAIN {
        let Some(loads) = buf.join_or_none(after, &named, candidates, keep, cutoff) else {
            return;
        };
        loads
    } else {
        buf.join_named(after, &named, candidates, keep, cutoff)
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

/// The crate's own sampled picker, by name. Over an unfiltered, scorerless
/// pool above twice its sample (with a sample of at least [`MAX_TARGETS`]),
/// [`draws_four_alike`] stands in for `SampledBest`'s own draw; engines built
/// in code are read by the same name ([`Engine::new`]).
const SAMPLED_BEST: &str = "best";

/// Whether `profile` is unfiltered, scorerless sampled `best` with a sample of
/// at least [`MAX_TARGETS`] over a pool above twice its sample: every row
/// passes and ties at zero, so drawing [`MAX_TARGETS`] rows matches
/// `push_alike` seed for seed.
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

/// A single-plan decision by a picker that draws first
/// ([`Picker::draw_first`]), in front of the plan's opening. The picker
/// draws rows and every filter of the profile is asked about each through
/// the filter's own `keep`, hard and soft alike. A row every filter keeps is
/// a row the whole pass keeps, so every target handed out is one the pass
/// could have handed out; the scorers are handed the rows drawn and the
/// picker orders them. Where the picker takes them
/// ([`Picker::joined_by_named`]), the rows a host named join the rows drawn
/// before the scorers run ([`order_joined`]). A draw that keeps nobody says
/// nothing of the pool: the decision widens to the whole pass
/// ([`run_whole`]), whose stages alone shed, name a stage and ask the
/// all-vetoed rule. Nothing is drawn for a request its host holds to places
/// ([`places`]): the whole pass decides it.
///
/// Where the build folded the profile's filters into one test of a row
/// (`row_tests`), a row is asked about in that one test, and about the host's
/// mask only where a veto stands. A profile with a filter of a host's is
/// asked a call a filter.
///
/// Whatever follows the draw reads the seed's stream past the values the
/// draw read. The stream is continued, never restarted: a pass behind
/// refused draws that read those values again would decide by the values
/// that refused them, and skew the picker's law on that path. One draw
/// reads a copy of the stream instead: a pick of two over a pool under
/// [`DRAW_FROM`] rows, which is asked only where every row is expected
/// kept and gives up at its first refused row. There the draw's pick of a
/// seed is the pass's own, so the pass behind it decides as if nothing had
/// been drawn and no seed's pick moves. Where a row is refused under it,
/// that draw pays the skew: the pass behind it reads again the value that
/// refused it. Of 8 rows with rows 5 and 7 refused, a first value that
/// lands on either sends the pass's first draw to kept place 1, 3 or 5,
/// and never to 0, 2 or 4. It is paid only between a list's answer that
/// every row stands and the row's write, and each pick is still a kept
/// row. A pair's side that picks of two draws so at every size
/// (`run_side_drawn_written`); from [`DRAW_FROM`] rows it pays the skew
/// only behind draws that give up. The trace
/// keeps the request's seed, from which the whole decision replays.
///
/// Out of line, so a decision that draws nothing keeps the engine's decision
/// path as it was.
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
    // The profile and its fold are read here, by the index: the call takes
    // the engine where a staged pass takes the profile, and no argument more.
    let at = usize::from(index);
    let (profile, rows) = (&engine.profiles[at], engine.row_tests[at]);
    let candidates = set.candidates;
    if !places::stated(cx) && draws_four_alike(engine, at, profile, facts, candidates.len()) {
        return run_drawn_four_alike(index, profile, facts, pool, candidates, buf);
    }
    buf.reserve_empty(candidates.len());
    buf.reserve_exclusions(rows, facts.tried, cx.excluded);
    let mut draw = Draw::new(facts.seed);
    let mut draw_by = |ask: &mut dyn FnMut(&Candidate) -> bool| {
        buf.draw_first(&*profile.picker, facts, pool, candidates, ask, &mut draw)
    };
    let drew = match rows {
        // A request held to places is the whole pass's, which opens its
        // set with them: nothing is drawn, and the pass below decides.
        _ if places::stated(cx) => false,
        Some(tests) if tests.masked(cx) => {
            draw_by(&mut |c| tests.keeps(facts, c, cx) && !cx.masks(c.position))
        }
        Some(tests) => draw_by(&mut |c| tests.keeps(facts, c, cx)),
        None => draw_by(&mut |c| profile.filters.iter().all(|f| f.keep(facts, c, cx))),
    };
    // The host caps both lists at the profile's sample: past it a decision
    // reads dearer, never wrong, so a debug build alone asserts it. A
    // profile named without a cap under a scorer that weighs every holder
    // is asked this draw within its sample alone
    // ([`Engine::within_sample`]).
    debug_assert!(
        facts.named.is_none_or(|named| {
            let cap = engine.profile_needs[at].sample as usize;
            cap == 0 || named.holders.len().max(named.warming.len()) <= cap
        }),
        "each list of rows named stands at or under the profile's sample"
    );
    // A host that asks to be asked again asks the draw over rows written
    // when asked ([`run_drawn_written`]), and is answered ahead of every
    // other road: this draw holds no test of its word.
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
            // The rows the host named join the rows drawn where the picker
            // takes them: out of line, so a draw nothing joins keeps the
            // code it had.
            Some(named) if profile.picker.joined_by_named() => {
                // The rows named are few: each is asked a call a filter,
                // which answers as the folded test does.
                let mut keep = |c: &Candidate| profile.filters.iter().all(|f| f.keep(facts, c, cx));
                order_joined::<false>(
                    engine.planned_at(index),
                    after,
                    named,
                    candidates,
                    &mut keep,
                    buf,
                    &mut targets,
                    engine
                        .max_report_age_ms
                        .map_or(LoadReportCutoff::ANY_AGE, |ms| {
                            LoadReportCutoff::new(after.now_micros, ms)
                        }),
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
    let mut decision = run_whole_behind_draw(engine, index, after, pool, set, cx, buf);
    match &mut decision {
        Decision::Pick(pick) => pick.trace.seed = facts.seed,
        Decision::Shed(shed) => shed.trace.seed = facts.seed,
        Decision::Queue(queue) => queue.trace.seed = facts.seed,
    }
    decision
}

/// The crate's own picker that keys a rotation by the rows a whole pass
/// kept, by name: its `pick` takes the turn of the set of those rows
/// ([`Picker::pick_among`]) and hands out the row at the turn and the rows
/// kept behind it. In an engine built from a document a host's stage takes
/// no built-in's name and states its own at every build
/// ([`StageRegistry`](crate::stages::StageRegistry)), so there a picker
/// that answers one name for its life ([`Picker::name`]) and bears this
/// name is the crate's. An engine built in code
/// holds whatever picker its host handed it, and no word a picker says of
/// itself tells that its turn among a set is the turn its `pick` takes: so
/// the name is read only for an engine whose builder says a catalog made
/// its pickers ([`Engine::made_by_a_catalog`]).
const TURNS_ITS_SET: &str = "round-robin";

/// The crate's own picker that picks in a list's order, by name: its pick
/// over a pool is the first worker of the pool's order that its caller's
/// test keeps ([`Picker::pick_alone`]), and its whole decision names the
/// first rows its filters keep, in that order. So the next worker of the
/// order that a test keeps is the one its next decision would name, with
/// the workers ahead left out. No word a picker says of itself tells as
/// much: one that asks every worker ([`Picker::asks_every_worker`]) may ask
/// them in another order. The name is read as the rotation's is
/// ([`TURNS_ITS_SET`]): only for an engine whose builder says a catalog
/// made its pickers ([`Engine::made_by_a_catalog`]).
const PICKS_IN_ORDER: &str = "passthrough";

/// The crate's own pickers whose pick over a pool is one uniform draw over
/// the workers its caller's test keeps ([`Picker::pick_alone`]), by name.
/// `random` draws so at every place. `best` draws so where no stage of its
/// profile orders a place's rows: every row ties there, and its pick is
/// the draw between them. The draw reads a pool's size and no word of the
/// pool. The names are read as the rotation's is ([`TURNS_ITS_SET`]): only
/// for an engine whose builder says a catalog made its pickers
/// ([`Engine::made_by_a_catalog`]).
const DRAWS_ONE: [&str; 2] = ["best", "random"];

/// The crate's own pickers, by name, that read no score: the rotation
/// takes its turn, `random` draws, and `passthrough` takes the first row
/// its test keeps, whatever a scorer wrote of a row. So a scorer beside
/// one of them moves no pick. `best` is not listed: it takes the best
/// score, and draws only among scores that tie. The names are read as the
/// rotation's is ([`TURNS_ITS_SET`]): only for an engine whose builder
/// says a catalog made its pickers ([`Engine::made_by_a_catalog`]).
const PICKS_BY_NO_SCORE: [&str; 3] = ["passthrough", "random", "round-robin"];

/// The crate's own scorer, by name, that only scores: `least-cost` as a
/// document's build makes it where no term of it names a send or a
/// signal. That type's own doc says what puts it here. Under a picker
/// that reads no score ([`PICKS_BY_NO_SCORE`]) nothing reads what such a
/// scorer writes, so the engine leaves it unasked at a single request's
/// place ([`Engine::leave_unasked`]). The name does not tell the type: a
/// build makes another under it for a term that names a send, and a third
/// for one that names a signal. The one reader of this list tells them
/// apart: the type that reads sends by what the builder says of the
/// profile, and the type that reads a signal by the scorer's own word of
/// the signal cells ([`Needs::signal_cells`]). The name is read as the
/// pickers' are: only for an engine a catalog made.
const ONLY_SCORES: &str = "least-cost";

/// Which of the crate's own pickers a profile's picker is, of the three
/// kinds that pick among a part of a list as among a list: one kind at the
/// most. The builder that made the pickers says it
/// ([`Engine::made_by_a_catalog`]), and [`Self::named`] is the one reader
/// of a picker's name for it. So no two tables of names can say two kinds
/// of one profile. The call that places a request picks by it among the
/// workers that carry a binding's labels, where nothing but the labels
/// stands between a place and one pick (`Engine::labelled_for`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OwnPicker {
    /// The rotation ([`TURNS_ITS_SET`]): its pick among a set of workers
    /// is the next turn of that set's own rotation
    /// ([`Picker::pick_among`]), which a whole decision that kept the same
    /// rows turns too.
    Turns,
    /// The one that picks in a list's order ([`PICKS_IN_ORDER`]): its pick
    /// over a part of a list is the part's first worker that its caller's
    /// test keeps ([`Picker::pick_alone`]), the one a whole decision held
    /// to the part names.
    InOrder,
    /// One that draws ([`DRAWS_ONE`]): its pick over a part of a list is a
    /// uniform draw over the part's workers that its caller's test keeps
    /// ([`Picker::pick_alone`]), as a whole decision held to the part
    /// draws among the rows it keeps.
    Draws,
}

impl OwnPicker {
    /// The kind of the crate's own picker of `name`, and none for any
    /// other name. Asked of a picker a catalog made, and of no other: a
    /// host's own picker may answer any name
    /// ([`Engine::made_by_a_catalog`]).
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
    /// States that a catalog made this engine's every picker, as the
    /// document road does: a picker of the rotation's name is then the
    /// crate's own ([`TURNS_ITS_SET`]), and a whole pass that kept every
    /// row of a list its front wrote whole turns the set by the key the
    /// list made once ([`turn_whole`]). So is a picker of the name that
    /// picks in a list's order ([`PICKS_IN_ORDER`]), and one of a name
    /// that draws ([`DRAWS_ONE`]). Each profile's kind is read once, by
    /// the one reader of a picker's name ([`OwnPicker::named`]), and the
    /// rotation's table says its kind again. The order's table is filled
    /// by its own line, of the one name. An engine built in code states
    /// nothing: its picker of any of those names is asked for its `pick`,
    /// as ever.
    pub(crate) fn made_by_a_catalog(&mut self) {
        let tables = self.own_pickers.iter_mut().zip(self.set_turns.iter_mut());
        for ((own, turns), profile) in tables.zip(&self.profiles) {
            *own = OwnPicker::named(profile.picker.name());
            *turns = *own == Some(OwnPicker::Turns);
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

    /// Says which profiles' scorers are left unasked at a single request's
    /// place, as the document road does behind its build ([`Self::built`]).
    /// Such a profile's picker is one of the crate's own that read no
    /// score ([`PICKS_BY_NO_SCORE`]), and each of its scorers is the
    /// crate's own that only scores ([`ONLY_SCORES`]). The scorer's name
    /// stands for three types, and two of them do more than score.
    /// `sent_of` says, beside each profile, the count of sends a stage of
    /// it asked its build for: the build makes the type that reads sends
    /// where a term names one. A profile any stage of which asked for
    /// that count is asked whole. The type that reads a signal says that
    /// it reads the signal cells ([`Needs::signal_cells`]). The gate asks
    /// each scorer the four words that put the listed type on its list
    /// too: it hears no word of a lease, refuses no row by a report,
    /// states no scope and owns no request. So a type that a later build
    /// makes under that name is asked whole until it says all four. A
    /// profile of no scorer is said the same word, and nothing reads it
    /// there: no scorer of it can stand in the way.
    ///
    /// The one reader of the two lists, asked once a build. An engine
    /// built in code is not asked: a stage of any name there may be its
    /// host's own.
    pub(crate) fn leave_unasked(&mut self, sent_of: &[Option<usize>]) {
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
                && sent.is_none()
                && profile.scorers.iter().all(only_scores);
        }
    }

    /// Whether the scorers of the profile at `position` are left unasked
    /// at a single request's place ([`Self::leave_unasked`]): one pick
    /// decides such a place as it decides a place of no scorer
    /// ([`Self::place_for`]). No for a position past this document's
    /// profiles, and for every profile of an engine built in code.
    #[inline]
    pub(crate) fn scorers_unasked(&self, position: u16) -> bool {
        let unasked = self.unasked.get(usize::from(position));
        unasked.is_some_and(|unasked| *unasked)
    }

    /// Which of the crate's own pickers that pick among a part of a list
    /// the picker of the profile at `position` is, by its builder's word
    /// ([`Self::made_by_a_catalog`]): the one word a labelled place reads.
    /// None for a position past this document's profiles, and for every
    /// profile of an engine built in code.
    #[inline]
    pub(crate) fn own_picker(&self, position: u16) -> Option<OwnPicker> {
        let own = self.own_pickers.get(usize::from(position));
        own.copied().flatten()
    }

    /// Whether the picker of the profile at `position` is the crate's own
    /// that picks in a list's order ([`PICKS_IN_ORDER`]), by its builder's
    /// word ([`Self::made_by_a_catalog`]). No for a position past this
    /// document's profiles. The call that places a request asks it behind
    /// a pick its route's rule refused: under such a picker the rule is
    /// asked on of the list in its order. A retry's one pick asks it too,
    /// where the retry states a rule and names a worker it tried: that
    /// walk leaves no worker out, so such a pick keeps each worker tried
    /// ahead of it (`PoolMembers::pick_retry`).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn picks_in_order(&self, position: u16) -> bool {
        self.picks_in_order
            .get(usize::from(position))
            .is_some_and(|in_order| *in_order)
    }

    /// Whether a profile's picker is the crate's own rotation by its
    /// builder's word ([`Self::made_by_a_catalog`]): a front that wrote a
    /// list's rows whole says them to the scratch under such a document,
    /// and under no other ([`Scratch::whole`]).
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(crate) fn turns_a_set(&self) -> bool {
        self.turns_a_set
    }
}

/// The crate's own pickers that draw first, by name. Each one's draw reads
/// a row of the pool through the test it is handed and in no other way: it
/// reads the pool's size, draws places, and asks the test about the row at
/// each. So its draw may be asked over rows whose records are not written
/// yet ([`run_drawn_written`]). In an engine built from a document a host's
/// stage takes no built-in's name and states its own at every build
/// ([`StageRegistry`](crate::stages::StageRegistry)). So there a picker
/// that answers one name for its life ([`Picker::name`]) and bears one of
/// these names is the crate's, and a host's own picker that draws first is
/// handed every record written. An engine built in code is read by the
/// same names, and nothing holds its pickers off them ([`Engine::new`]).
#[cfg(feature = "in-process")]
const DRAWS_BY_ITS_TEST: [&str; 6] = [
    "power-of-two",
    "power-of-two-count-first",
    "best",
    "random",
    "passthrough",
    "round-robin",
];

/// The crate's own pickers, by name, that read no count a worker object
/// alone holds: neither a row's requests in flight nor a count of its
/// sessions. A profile of the engine's own filters, no scorer and one of
/// these reads a row's fixed half, its report and its vetoes, and nothing
/// else of it ([`Engine::rows_stand_under`]). `passthrough` takes the first rows
/// its test keeps, in the host's order, and reads no count of one. A
/// picker of one of these names is the crate's where one of
/// [`DRAWS_BY_ITS_TEST`] is, under that list's bound.
#[cfg(feature = "in-process")]
const PICKS_BY_NO_COUNT: [&str; 3] = ["passthrough", "random", "round-robin"];

/// The crate's own scorer, by name, that reads no count a worker object
/// alone holds where it places a keyed request by itself
/// ([`Scorer::owns`]): the hash ring with no load bound. It orders the rows
/// by the ring's walk from the request's key and reads a row's id, and it
/// ranks no row for a request with no key. The ring bounded by load reads
/// every survivor's requests in flight, and says that it owns no pool. On
/// an encode side the ring's profile reads a count whatever its scorer
/// says: the encode pass holds a key to the encoders under a load bound of
/// its own where an encoder takes a prepared input. A scorer of this name
/// is the crate's, as a picker of [`PICKS_BY_NO_COUNT`] is.
#[cfg(feature = "in-process")]
const SCORES_BY_NO_COUNT: &str = "consistent-hash";

/// The crate's own scorer, by name, that reads no count a worker object
/// holds, whatever the request: `bucket`. It leads a prefill by the size
/// of its prompt over its own book of the tokens it booked, and of a row
/// it reads the id and the place. At every other phase it scores the rows
/// alike. The scorer has no word to ask, as the ring has
/// [`Scorer::owns`]: its own case scores rows that state counts as rows
/// that state none. A scorer of this name is the crate's, as the ring's
/// is.
#[cfg(feature = "in-process")]
const SCORES_BY_ITS_BOOK: &str = "bucket";

/// The crate's own picker, by name, that takes the best score and draws
/// among equal ones: it reads the scores it is handed and nothing of a
/// row. A profile of the engine's own filters, the one scorer of
/// [`SCORES_BY_NO_COUNT`] or of [`SCORES_BY_ITS_BOOK`] and this picker
/// reads no count where no binding runs it as its encode side
/// ([`Engine::rows_stand_under`]).
const PICKS_THE_BEST_SCORE: &str = "best";

/// The crate's own pickers that draw two rows and compare them, by name.
/// Such a picker's draw and its whole pass place a request by one rule at
/// every pool size: two distinct uniform rows among the rows every filter
/// keeps, the better one leading and the other the alternate. With every
/// row kept the two draw the same two rows of a seed, and the better leads
/// in both. Two that tie are ordered by the request's own seed in a pool
/// under [`DRAW_FROM`] rows, by the draw as by the pass: there a seed's pick
/// is one pick, whichever of the two made it. From that size on, where the
/// pass decides only behind a draw that gave up, the draw orders two that
/// tie by a later value of its stream. With a row refused the pass draws
/// among the survivors and the draw among every row, so the two no longer
/// hand out one pick of a seed: under [`DRAW_FROM`] rows the draw gives the
/// pool to the pass at its first refused row and leaves the stream as it
/// came, and from that size on it draws again, as a draw over rows handed
/// written does. No other picker of [`DRAWS_BY_ITS_TEST`] is
/// listed: under
/// [`DRAW_FROM`] rows a sample's draw compares fewer rows than its pass, a
/// draw of one row hands out fewer alternates behind refused rows, and a
/// turn's draw is asked there by its own rule.
#[cfg(feature = "in-process")]
const DRAWS_TWO: [&str; 2] = ["power-of-two", "power-of-two-count-first"];

/// The crate's own pickers, by name, whose draw hands out its whole pass's
/// targets row for row where no row is refused, and that read no count of
/// a row ([`PICKS_BY_NO_COUNT`]). `random` draws over every row the draws
/// its pass makes of the seed over the rows it keeps, and `passthrough`
/// takes the first rows in the host's order. Behind a refused row such a
/// draw hands out fewer alternates than its pass, so it is asked of a
/// pair's side only where no row can be refused: over two lists that
/// stand, of a request that states nothing beside them
/// ([`Engine::pair_drawn_for`]). There its records are written at rest,
/// the rows the draw names and no other, from [`WRITTEN_PAIR_FROM`] rows
/// on. `round-robin` is not listed: a turn's draw is asked by its own
/// rule. A picker of one of these names is the crate's where one of
/// [`DRAWS_BY_ITS_TEST`] is, under that list's bound: an engine built in
/// code is read by the same names.
///
/// Only under a binding whose own pair may rest ([`Entry::stands`]): each
/// side's profile then reads no count. It holds no scorer: the pass of
/// such a picker compares every row, and with a scorer its trace would
/// name the best of rows a draw never scores. And only in a decision
/// whose records do rest: over lists that stand a row the draw names is
/// written with no veto, and no test refuses it.
#[cfg(feature = "in-process")]
const DRAWS_ITS_PASS: [&str; 2] = ["passthrough", "random"];

/// Whether the draw of a pair's side under `profile` is its whole pass's
/// where the profile reads no count: a picker of [`DRAWS_ITS_PASS`] that
/// draws for the profile. `from` is the profile's floor of a draw over
/// records not yet written ([`Engine::written_from`]): no floor
/// (`usize::MAX`) says that its draw is never asked so. Such a pass
/// compares every row and scores none: every row ties, and its trace
/// names its list's first rows as its best ([`Trace::top`]). A pick of
/// two's pass compares the two rows it drew, and its trace names those.
/// A binding asks such a side by its draw only where its own pair may
/// rest ([`Entry::pair_drawn`]): that word says of both sides' profiles
/// that they read no count. Read once when the engine is built.
#[cfg(feature = "in-process")]
fn draws_its_pass(profile: &Profile, from: usize) -> bool {
    from != usize::MAX && DRAWS_ITS_PASS.contains(&profile.picker.name())
}

/// Fixed rows, their buffer and a writer that stamps the host's gate answer at each drawn place.
#[cfg(feature = "in-process")]
pub(crate) type DrawnSide<'a> = (
    &'a [Candidate],
    &'a mut [Candidate],
    &'a mut dyn FnMut(&Candidate, &mut Candidate),
);

/// How a binding's pair is asked by its draws ([`Entry::pair_drawn`]): the
/// binding's one byte, read once a decision.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrawnPair {
    /// By no draw: the whole pass decides it.
    No,
    /// Each side picks of two: asked over records read whole.
    Two,
    /// Each side's draw is its whole pass's ([`draws_its_pass`]), and
    /// the binding's own pair may rest ([`Entry::stands`]): asked in a
    /// decision whose records rest.
    ItsPass,
}

/// What [`Engine::pair_drawn_for`] answers: the pair's two profiles, for
/// one kind of pair. `PASS` is a pair each side's draw of which is its
/// whole pass's ([`draws_its_pass`]), asked in a decision whose
/// records rest. The other kind picks of two, and is asked over records
/// read whole. Both sides are of one kind: such a draw is asked under a
/// binding whose own pair may rest, and a pick of two reads a count. The
/// kind is the type's, so a decision of one kind runs no answer for the
/// other ([`Engine::decide_pair_drawn`]).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy)]
pub(crate) struct PairDrawn<const PASS: bool> {
    profiles: [u16; 2],
}

/// The smallest pool over which a picker that draws two rows
/// ([`DRAWS_TWO`]) is asked to draw before the pool's records are written
/// ([`Engine::drawn_for`]), in a document whose every profile draws first
/// under such a picker and keeps a row by the engine's one folded test of
/// it (`RowTests`). Beside a profile of any other kind a single request's
/// draw keeps [`DRAW_FROM`]: the least floor would have that profile's request
/// resolved twice over a small pool, and a filter the engine does not fold
/// may refuse a row by a fact no word of the list says. A pool whose host
/// lists its engines is not meant under `power-of-two`, which decides a
/// pair over them at any size; `power-of-two-count-first` names no unit
/// and draws that pool's rows from [`DRAW_FROM`] on. A host that
/// writes a row's record when the decision asks about the row pays the
/// whole pass one write a row beside the pass's own reading, and the draw
/// the rows it lands on: so its draw wins under [`DRAW_FROM`] rows, where a
/// draw over rows handed written does not. Eight is the size
/// [`DRAW_FROM`]'s run names for a pool with every row ready. A pool of
/// fewer rows is written whole and read by the pass. Under
/// [`DRAW_FROM`] rows the host of the records asks the draw only where it
/// expects every row kept: of a request that names no worker tried or
/// excluded, carries no session key, is held to no places and stands under
/// no veto of its host,
/// over a list whose every worker publishes its routing state available
/// (`PoolRecords::stands`) and that holds no engine's ranks
/// (`PoolRecords::has_ranks`). Every other decision there is written whole
/// and read by the pass: no refused row costs a draw, and the pick of a
/// seed is the pass's in each. What it costs: a worker whose state moves
/// behind the list's answer may still refuse a row to the draw, which
/// gives up at that row, and the whole pass runs behind the rows it asked
/// about.
///
/// Each side of a prefill and decode pair is asked by its draw from this
/// size in any document ([`Engine::pair_drawn_for`]): under a pick of
/// two, and under a picker whose draw is its pass's ([`DRAWS_ITS_PASS`]).
/// Neither reason that keeps a single request's draw at [`DRAW_FROM`]
/// beside a profile of another kind is the pair's. Its question resolves
/// its own binding once, at every size, and that binding's byte holds
/// each side to the folded test ([`Entry::pair_drawn`]).
#[cfg(feature = "in-process")]
pub(super) const WRITTEN_PAIR_FROM: usize = 8;

// The written floor of a pair's draw stands under the floor of a draw over
// rows handed written, and holds the two rows it draws.
#[cfg(feature = "in-process")]
const _: () = assert!(2 <= WRITTEN_PAIR_FROM && WRITTEN_PAIR_FROM <= DRAW_FROM);

/// A plain single decision that is a draw's, as [`Engine::drawn_for`] found
/// it: the profile that draws and its binding's word for a pool the
/// overload veto empties.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Drawn {
    index: u16,
    vetoed: AllVetoed,
    /// Whether the draw places a keyed request under a sessions rule and
    /// claims its worker for the key ([`Engine::decide_claimed`]).
    claims: bool,
}

#[cfg(feature = "in-process")]
impl Drawn {
    /// Whether the draw is a keyed request's under a sessions rule: its
    /// host asks [`Engine::decide_claimed`], which claims behind the draw.
    pub(crate) const fn claims(self) -> bool {
        self.claims
    }
}

/// Live and shadow draw descriptors found by [`Engine::drawn_for_shadow`].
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

/// What the draw of a retry is, as [`Engine::drawn_retried`] found it.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug)]
pub(crate) enum RetryDraw {
    /// A draw that claims nothing, under a profile that takes the crate's
    /// own rotation's turns ([`TURNS_ITS_SET`]). It keeps nobody for a
    /// retry, so it is asked of none: the set of the workers the retry is
    /// left takes its turn ([`Engine::decide_turned`]) or every record is
    /// written at once.
    Turns(Drawn),
    /// Every other retry: the draw [`Engine::drawn_for`] finds for it over
    /// the pool's rows, or none.
    Draws(Option<Drawn>),
}

/// A record no decision wrote, as a debug build leaves every row before a
/// draw over unwritten rows: its fixed half, every veto set and a count no
/// worker holds. A stage that read it would refuse the row or cost it past
/// every written one, and the cases that hold such a draw to the whole
/// write's pick would part.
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

/// Records `pos` in `written` if absent and reports whether it was fresh.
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

/// Writes every row whose position is absent from `written` and reports whether every row carries
/// a load report. Out of line so the draw hot path and the fallback loop each keep their
/// registers.
#[cfg(feature = "in-process")]
#[cold]
#[inline(never)]
fn write_unmarked(
    written: &mut [u32],
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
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
    let mut start = 0usize;
    for &skip in written.iter() {
        let at = skip as usize;
        if at < start {
            continue;
        }
        if at >= len {
            break;
        }
        for (row, src) in rows[start..at].iter_mut().zip(&fixed[start..at]) {
            write(src, row);
            reported &= row.load.is_some();
        }
        reported &= rows[at].load.is_some();
        start = at + 1;
    }
    for (row, src) in rows[start..].iter_mut().zip(&fixed[start..]) {
        write(src, row);
        reported &= row.load.is_some();
    }
    reported
}

#[cfg(all(debug_assertions, feature = "in-process"))]
thread_local! {
    /// Set by [`Engine::shadow_drawn`] right before its [`run_drawn_written`] call and consumed by
    /// that call: the shadow runs over the rows live just wrote and skips rows already stamped for
    /// the decision, so resetting unasked rows to [`unwritten`] would wipe live's rows.
    static KEEP_DRAWN_ROWS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(all(test, feature = "in-process"))]
thread_local! {
    /// Counts full-pool fallback scans executed by [`run_drawn_written`].
    pub(crate) static DRAWN_FALLBACK_SCANS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// [`run_drawn`] for a host that keeps the fixed half of its rows and
/// writes a row's record when the decision asks about the row: the picker
/// draws over `fixed`, the rows as they stand with no live value, and a
/// row a draw lands on is written into `rows` at its own place (`write`,
/// handed the fixed row and the place, writes the whole record there)
/// before the profile's filters are asked about it; after a refusal, a
/// row drawn again keeps its earlier record without calling `write` again.
/// The scorers and the picker's order
/// then read `rows` at the places the draw kept, and nowhere else: the
/// profile draws first, so each of its filters and scorers answers row by
/// row ([`draws_first`]), and its picker is one whose draw reads a row
/// through its test alone ([`DRAWS_BY_ITS_TEST`]). The rows a host named
/// are written before they join the rows drawn. A draw that keeps nobody
/// widens to the whole pass as [`run_drawn`]'s does, calling `write` only
/// for rows not already written during the draw (or by the first ask of
/// `AGAIN`).
///
/// The decision is the one [`run_drawn`] makes over the same rows written
/// whole: the same draws of the seed's stream, the same test of each row
/// drawn, the same scores of the rows kept. A row the draw did not ask
/// about holds whatever an earlier decision of the thread left in `rows`;
/// a debug build overwrites it first ([`unwritten`]), except when
/// [`Engine::shadow_drawn`] keeps live's rows ([`KEEP_DRAWN_ROWS`]).
///
/// The host hands it no request held to places ([`Engine::decide_drawn`]):
/// the whole pass opens its set with them, so no draw answers such a
/// request, and a draw that stepped aside here wrote every row one by one
/// on its way to the pass. A debug build asserts it.
///
/// `AGAIN` is the word of a host that may ask to be asked again
/// ([`AffinityRows::asks_again`]), a parameter of the type: under `false`
/// the draw runs the statements it ran. The compiler lays that instance's
/// registers otherwise than it laid the one function's: the write of each
/// row named costs 5 instructions more, counted with Callgrind. A draw
/// that is named no row pays nothing for it. Under `true` a draw that
/// hands out no target answers such a host ahead of the whole pass and of
/// its writes ([`again_behind_draw`]): the join kept no holder of a full
/// naming ([`join_or_none`]), or the draw kept nobody. The host's table
/// says that word only for a profile whose picker the rows named join. A
/// request of another profile that shares the table may meet a picker
/// they do not join, with the word said: it is answered behind its draw,
/// ahead of the stages.
///
/// The draw behind such an answer is kept with the buffers
/// ([`DrawLeft`]), and the host's next ask takes it up
/// ([`AffinityRows::asked_again`]): the rows kept, the records written and
/// the seed's stream stand as the draw left them. So no value is drawn
/// twice and no picker draws once more, and the decision is the one a host
/// that asked its test first is given by one ask. Any other ask drops a
/// draw that it finds ([`Buffers::draw_left`]).
///
/// The draw stands only until the next borrow of the thread's buffers
/// ([`Buffers::leave`]). A decision made on the thread between the two
/// asks, as by a filter the host's own test asks, writes the rows kept and
/// the records: the ask behind it then finds no draw
/// ([`Scratch::keep_left`]) and draws for itself, by the same seed.
///
/// In a gateway's own process alone: no other host keeps its rows in two
/// halves.
#[cfg(feature = "in-process")]
#[expect(
    clippy::too_many_arguments,
    reason = "the draw's inputs and the host's two halves of a row: the fixed rows, the buffer and the write"
)]
#[inline(never)]
fn run_drawn_written<const AGAIN: bool>(
    engine: &Engine,
    index: u16,
    vetoed: AllVetoed,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    cx: &Constraints<'_>,
    buf: &mut Buffers,
) -> Decision {
    let at = usize::from(index);
    let (profile, tests) = (&engine.profiles[at], engine.row_tests[at]);
    debug_assert_eq!(fixed.len(), rows.len(), "one buffer row a fixed row");
    if draws_four_alike(engine, at, profile, facts, fixed.len()) {
        debug_assert!(
            !places::stated(cx),
            "a request held to places is asked no draw over rows written when asked"
        );
        return run_drawn_written_four_alike(index, profile, facts, pool, fixed, rows, write, buf);
    }
    // A host that was answered to ask again asks here once more, and takes
    // its draw up as it was left: the rows kept, the records written and
    // the seed's stream behind it. No value is drawn a second time, and
    // nothing the draw left is reset.
    //
    // Every other draw runs the statements below in the order they had
    // before this word. The order is counted: with the seed's stream
    // opened ahead of the reserve, a draw paid 2 instructions more for
    // each row named, counted with Callgrind.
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
    let mut draw = Draw::new(facts.seed);
    let masked = tests.is_some_and(|tests| tests.masked(cx));
    // A request held to places is the whole pass's, which opens its set
    // with them: the host asks this draw of none ([`Engine::decide_drawn`]).
    // The host's own test of the places is the one such a decision pays.
    debug_assert!(
        !places::stated(cx),
        "a request held to places is asked no draw over rows written when asked"
    );
    let drew = if let Some(left) = left {
        draw = Draw::new(left.state);
        left.drew
    } else {
        let (written, kept) = (&mut buf.before_soft, &mut buf.kept);
        let picker = &*profile.picker;
        let asked = tests.map(|tests| tests.asked(facts, cx));
        match asked {
            Some(asked) if asked == RowTests::none() && !masked && fixed.len() >= 2 => {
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
            Some(asked) if !masked && !asked.tests_tried() => {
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
                let mut marked = false;
                // Holds `power_of_two`'s one held-back accepted row until its second draw lands.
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
                    let row = &*row;
                    let ok = match asked {
                        Some(tests) => {
                            tests.keeps(facts, row, cx) && !(masked && cx.masks(row.position))
                        }
                        None => profile.filters.iter().all(|f| f.keep(facts, row, cx)),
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
                picker.draw_first(facts, pool, fixed, &mut ask, kept, &mut draw)
            }
        }
    };
    // The host caps both lists at the profile's sample, as it does for a
    // draw over written rows: a debug build alone asserts it.
    debug_assert!(
        facts.named.is_none_or(|named| {
            let cap = engine.profile_needs[at].sample as usize;
            cap == 0 || named.holders.len().max(named.warming.len()) <= cap
        }),
        "each list of rows named stands at or under the profile's sample"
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
                // The rows named are few: each is written before the join
                // asks about it, but a row the draw kept, which is written.
                if !buf.before_soft.is_empty() || (AGAIN && named.asks_again()) {
                    mark_kept_rows(&mut buf.before_soft, &buf.kept);
                }
                let holders = named.holders.iter().map(|holder| holder.row);
                for place in holders.chain(named.warming.iter().copied()) {
                    let at = place as usize;
                    let (Some(fixed), Some(row)) = (fixed.get(at), rows.get_mut(at)) else {
                        continue;
                    };
                    if buf.before_soft.is_empty() {
                        if buf.keeps(place) {
                            continue;
                        }
                    } else if !mark_row_fresh(&mut buf.before_soft, place) {
                        continue;
                    }
                    write(fixed, row);
                }
                let mut keep = |c: &Candidate| profile.filters.iter().all(|f| f.keep(facts, c, cx));
                order_joined::<AGAIN>(
                    engine.planned_at(index),
                    after,
                    named,
                    rows,
                    &mut keep,
                    buf,
                    &mut targets,
                    engine
                        .max_report_age_ms
                        .map_or(LoadReportCutoff::ANY_AGE, |ms| {
                            LoadReportCutoff::new(after.now_micros, ms)
                        }),
                );
            }
            // No row named joins this picker's draw, so no filter is asked
            // about a holder here: a host that asks to be asked again is
            // answered ahead of the stages, and its next ask takes the
            // draw up.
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
    // The draw handed out no target. A host that asks to be asked again is
    // answered ahead of the pass and of its writes, but where the filters
    // keep a holder it named: the word is the form's, and no other holds
    // this. Its next ask takes the draw up, so the pass behind it reads
    // the stream where this draw left it.
    if AGAIN {
        if let Some(named) = &after.named {
            let (written, kept) = (&mut buf.before_soft, &buf.kept);
            // The filters' word on the holder at a place, its record
            // written first: asked behind a draw that kept nobody, under a
            // picker that the rows named join.
            let mut passes = |place: u32| {
                let at = place as usize;
                let (Some(fixed), Some(row)) = (fixed.get(at), rows.get_mut(at)) else {
                    return false;
                };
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
    // The draw says nothing of the pool: the whole pass reads every row,
    // and the pool's facts say of the rows written what a host that wrote
    // them first says ([`PoolFacts::reported`]).
    #[cfg(test)]
    DRAWN_FALLBACK_SCANS.with(|scans| scans.set(scans.get() + 1));
    let reported = if buf.before_soft.is_empty() && buf.kept.is_empty() {
        let mut reported = true;
        for (row, fixed) in rows.iter_mut().zip(fixed) {
            write(fixed, row);
            reported &= row.load.is_some();
        }
        reported
    } else {
        mark_kept_rows(&mut buf.before_soft, &buf.kept);
        let reported = write_unmarked(&mut buf.before_soft, fixed, rows, write);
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
        vetoed,
    };
    let mut decision = run_whole_behind_draw(engine, index, after, pool, set, cx, buf);
    match &mut decision {
        Decision::Pick(pick) => pick.trace.seed = facts.seed,
        Decision::Shed(shed) => shed.trace.seed = facts.seed,
        Decision::Queue(queue) => queue.trace.seed = facts.seed,
    }
    decision
}

/// The first target of [`run_drawn_written`]'s pick, and nothing else of
/// its decision: the rows the seed's stream draws over `fixed`, each
/// written at its place (`write`) and put to the profile's tests, then the
/// scores of the rows kept and the picker's order of them. `None` where
/// the draw keeps nobody or its order names none: the whole decision
/// answers then, by the same seed. For a plain request that states no
/// constraint, of a profile no row of which a host names.
///
/// The draw is [`run_drawn_written`]'s, written a second time here: one
/// body in line at both read 2 instructions more on every decision that
/// is a draw's, and 7 more on this pick, counted with Callgrind. A case
/// holds the two to one target at each seed.
#[cfg(feature = "in-process")]
#[expect(
    clippy::too_many_arguments,
    reason = "the draw's inputs and the host's two halves of a row: the fixed rows, the buffer and the write"
)]
#[inline(never)]
fn pick_drawn_written(
    engine: &Engine,
    index: u16,
    facts: &mut RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    fixed: &[Candidate],
    rows: &mut [Candidate],
    write: &mut dyn FnMut(&Candidate, &mut Candidate),
    buf: &mut Buffers,
    targets: &mut Targets,
) -> Option<Target> {
    let at = usize::from(index);
    let (profile, tests) = (&engine.profiles[at], engine.row_tests[at]);
    debug_assert_eq!(fixed.len(), rows.len(), "one buffer row a fixed row");
    #[cfg(debug_assertions)]
    for (row, fixed) in rows.iter_mut().zip(fixed) {
        *row = unwritten(fixed);
    }
    buf.reserve_empty(fixed.len());
    let saved_seed = facts.seed;
    let mut draw = Draw::new(saved_seed);
    let cx = &Constraints::default();
    let drew = {
        let mut ask = |fixed: &Candidate| {
            let Some(row) = rows.get_mut(fixed.position as usize) else {
                return false;
            };
            write(fixed, row);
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
    facts.seed = draw.state();
    let band = buf.combine(engine.planned_at(index), facts, rows);
    targets.clear();
    profile
        .picker
        .order_drawn(facts, rows, &buf.kept, buf.scores(), band, targets);
    // Restore the entry seed so a `None` fallback starts from it.
    facts.seed = saved_seed;
    targets.as_slice().first().copied()
}

/// [`pick_drawn_written`] for a plain request that states a rule of its
/// host's, under a picker that draws two rows ([`DRAWS_TWO`]) over a pool
/// of [`DRAW_FROM`] rows or more: the first target of the draw made among
/// the workers the rule takes. The writer of a row answers for the host
/// (`write`): it asks the rule of the row's worker ahead of the record's
/// write, and a row it refuses is written no record and is kept by no
/// test. A draw is made again while its row is refused, by the rule as by
/// a test. So the two rows held are two distinct uniform rows among those
/// the rule takes and every test keeps, as the whole pass draws them
/// among the rule's workers, and the scores are of those two rows alone.
/// The host is asked of the rows the draws land on and of no other.
///
/// `None` where the draws hold no two rows before their bound of refused
/// rows ([`DRAW_BOUND`]), as under a rule that takes few workers. The
/// host then asks its rule of the list, and a decision among the workers
/// it takes answers, under a seed of its own: nothing this draw read of
/// the stream reaches it.
///
/// The body is [`pick_drawn_written`]'s, written again with the writer's
/// answer: that pick holds no test of it.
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
        // The row a draw lands on: its writer asks the host of the place
        // first, and writes the record of a place the host admits.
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
    let band = buf.combine(engine.planned_at(index), after, rows);
    let mut targets = Targets::new();
    profile
        .picker
        .order_drawn(after, rows, &buf.kept, buf.scores(), band, &mut targets);
    targets.as_slice().first().copied()
}

/// Draw, test and order one side in `room` to avoid copying targets. Read it only on success.
/// A lost rank can retry at any size. A refused row can retry from [`DRAW_FROM`] rows.
///
/// Specialize by side so a pick of two pays no test for the other kinds.
/// Under `PASS` the draw has the whole pass's trace and would lose alternates
/// on a refusal, so it gives up. For a `ONE` prefill [`Targets::pair_under`]
/// takes only the first target. Accept later rows without writing or testing
/// them and drop them before any read.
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
    // A request held to places is the whole pass's.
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
    // The room holds the pick just written, and the picker pushes there.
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
    // The trace is the whole pass's. A pick of two's pass compares the
    // rows it drew. A profile whose draw is its pass's scores no row and
    // its pass reads them all: the best are the list's first, each at
    // the score of a row no scorer scored.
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

/// The whole pass of an encode item of the `epd` plan: the plan's rules
/// filter the encode pool before the profile's ([`filter`]). Out of line,
/// so the decision's entry builds one set for every other request and the
/// flag is this call's alone.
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

/// The plan: the sequence of profiles a request runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Plan {
    /// One profile over one pool.
    #[default]
    Single,
    /// The prefill profile over the open prefills, then the decode profile
    /// over the chosen prefill's partners.
    PdPair,
    /// The pair as under `PdPair`, then the encode profile named here over
    /// the open encoders of the chosen prefill's class that take the
    /// request's media, once per encode item or once for the items taken
    /// as one. A request with items that no encoder is open to is refused
    /// ahead of the pair. The pair of a request with items is picked among
    /// the prefills whose class holds an open encoder that takes its media.
    /// A decode without the vision a request asks of it is no candidate of
    /// the pair either. The binding's `profile` is the prefill side and
    /// `decode_profile` the decode side. The encode side rides the plan,
    /// so a binding keeps the pair's two fields.
    Epd {
        /// The encode profile, by position.
        encode: u16,
    },
}

impl Plan {
    /// Whether `phase` is one of the sides this plan decides together, at
    /// the pair's prefill. A request of any other phase stands alone: one
    /// profile over the one list of its phase.
    #[cfg(feature = "in-process")]
    pub(crate) const fn pairs(self, phase: Phase) -> bool {
        match self {
            Self::Single => false,
            Self::PdPair => matches!(phase, Phase::Prefill | Phase::Decode),
            Self::Epd { .. } => !matches!(phase, Phase::Single),
        }
    }

    /// Whether this plan has a side for the request a host's route makes
    /// at `phase`: a single request under the single plan, a side of a
    /// pair under a pair's ([`Self::pairs`]), an encode request under
    /// `epd`. A lone request of a pair's phase, which a plan of one profile
    /// decides, is no such request.
    #[cfg(feature = "in-process")]
    pub(crate) const fn places(self, phase: Phase) -> bool {
        self.pairs(phase) || matches!((self, phase), (Self::Single, Phase::Single))
    }
}

/// The profile a binding resolves a phase to, by position; `None` when the
/// binding's plan has no profile for the phase: a single or an encode
/// request under the pair plan, a single request under `epd`. A request of
/// such a phase passes over the binding ([`Binding::covers`]), so no
/// lookup by a phase hands it one. A pair decision under a binding of the
/// single plan is another thing: that binding takes the pair's prefill as
/// a request that stands alone, and the pair is declined.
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

/// The profile a binding's place is asked its holders by at a phase
/// ([`Engine::holders`]). Under the single plan it is the word the build
/// wrote of the binding ([`Entry::holders_by`]): the binding's own profile,
/// or its canary's where that one alone reads who holds a prompt. A pair's
/// table uses the side's own profile ([`profile_index`]) even when a
/// canary decides the request.
fn holders_index(entry: &Entry, phase: Phase) -> Option<u16> {
    match entry.binding.plan {
        Plan::Single => Some(entry.holders_by),
        Plan::PdPair | Plan::Epd { .. } => profile_index(&entry.binding, phase),
    }
}

/// The live profiles of a pair binding's two sides, by position, the
/// prefill's first. A binding that names no decode profile runs its one
/// profile on both sides.
fn live_sides(binding: &Binding) -> [u16; 2] {
    let prefill = binding.profile;
    [prefill, binding.decode_profile.unwrap_or(prefill)]
}

/// The live profiles the shadow of `side` is held against for the ring its
/// request lends ([`Engine::unlent`]): both of `lives` where one list of
/// places is both sides', and the side's own where each side is stated
/// its own ([`RequestFacts::decode_ring_positions`]), whose list was
/// stated by that side's word.
fn held_to<'l>(lives: &'l [u16; 2], side: PairSide, facts: &RequestFacts<'_>) -> &'l [u16] {
    match facts.decode_ring_positions {
        Some(_) => std::slice::from_ref(&lives[side.index()]),
        None => lives,
    }
}

/// `entry` where its binding's plan pairs (`pd-pair` or `epd`): what makes
/// a model's prefill entry its pair entry (`Engine::pair_entry`).
fn paired(entry: &Entry) -> Option<&Entry> {
    matches!(entry.binding.plan, Plan::PdPair | Plan::Epd { .. }).then_some(entry)
}

/// The shadow profile a binding names for `phase`, by position: a
/// single's for each phase, a pair's a side. `None` for a pair's encode
/// side, which names none.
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
    /// A model glob: `*`, `prefix*`, `*suffix` or an exact id.
    pub model: String,
    /// The sides one decision of the binding fills. A request of a phase
    /// that the plan has no profile for passes over the binding.
    pub plan: Plan,
    /// The profile for a single decision, and the prefill side of a pair.
    pub profile: u16,
    /// The decode profile of the `pd-pair` plan; `None` under `single`.
    pub decode_profile: Option<u16>,
    /// The shadow of `profile`, by position.
    pub shadow: Option<u16>,
    /// The shadow of `decode_profile`, by position.
    pub decode_shadow: Option<u16>,
    /// Sticky sessions: a keyed request stays on the worker its key was
    /// placed on (design 3.1 and 6), under the `single` plan and on each side
    /// of a pair the rule covers, by the side's own session. A document states
    /// the rule: code outside this crate builds none ([`SessionRule`]), so
    /// a binding it makes leaves this `None`, or takes the rule of a
    /// document's binding ([`Engine::binding`]).
    pub sessions: Option<SessionRule>,
}

impl Binding {
    /// The binding of the models `model` names to the profile at `profile`,
    /// as a document's binding that states those two and nothing else: the
    /// `single` plan, no shadow and no session rule. A caller assigns the
    /// rest over it. Code outside this crate starts here: the record gains
    /// fields, so no literal of it builds there.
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

    /// Whether the binding's plan has a profile for a request of `phase`
    /// ([`profile_index`]). The one profile of the `single` plan decides a
    /// request of any phase that stands alone. A plan of several sides has
    /// one for each of its sides' phases. A request of any other phase
    /// passes over the binding: a single request over a pair's, and a
    /// request of the encode phase over a `pd-pair` binding.
    ///
    /// The build and the validator ask it, once a document. A request's
    /// lookup asks the byte that the engine keeps of it ([`Entry::covers`]).
    fn covers(&self, phase: Phase) -> bool {
        profile_index(self, phase).is_some()
    }

    /// The model pattern, as its stars read.
    fn pattern(&self) -> Pattern<'_> {
        match (self.model.strip_prefix('*'), self.model.strip_suffix('*')) {
            _ if self.model == "*" => Pattern::Any,
            (Some(suffix), _) => Pattern::Suffix(suffix),
            (_, Some(prefix)) => Pattern::Prefix(prefix),
            _ => Pattern::Exact(&self.model),
        }
    }

    /// Whether one model id matches this binding's pattern and `other`'s:
    /// each of the two can be the first to match a pool of that model.
    fn shares_a_model(&self, other: &Self) -> bool {
        use Pattern::{Any, Exact, Prefix, Suffix};
        match (self.pattern(), other.pattern()) {
            // Every id, and the id that starts with the one's prefix and
            // ends with the other's suffix.
            (Any, _) | (_, Any) | (Prefix(_), Suffix(_)) | (Suffix(_), Prefix(_)) => true,
            (Prefix(a), Prefix(b)) => a.starts_with(b) || b.starts_with(a),
            (Suffix(a), Suffix(b)) => a.ends_with(b) || b.ends_with(a),
            (Exact(a), Exact(b)) => a == b,
            (Exact(id), Prefix(prefix)) | (Prefix(prefix), Exact(id)) => id.starts_with(prefix),
            (Exact(id), Suffix(suffix)) | (Suffix(suffix), Exact(id)) => id.ends_with(suffix),
        }
    }

    /// Whether this binding's pattern matches every model id `other`'s
    /// matches. Where it does, stands ahead and asks nothing of a request,
    /// this binding takes every request `other` would, in each phase it
    /// covers.
    fn names_every_model_of(&self, other: &Self) -> bool {
        use Pattern::{Any, Exact, Prefix, Suffix};
        match (self.pattern(), other.pattern()) {
            (Any, _) => true,
            (Prefix(wider), Prefix(prefix)) => prefix.starts_with(wider),
            (Suffix(wider), Suffix(suffix)) => suffix.ends_with(wider),
            (Prefix(wider), Exact(id)) => id.starts_with(wider),
            (Suffix(wider), Exact(id)) => id.ends_with(wider),
            (Exact(own), Exact(id)) => own == id,
            // An id names one model, and a prefix names ids no suffix does.
            (Exact(_), Any | Prefix(_) | Suffix(_))
            | (Prefix(_), Any | Suffix(_))
            | (Suffix(_), Any | Prefix(_)) => false,
        }
    }
}

/// A binding's model pattern: every id, the ids that end with a suffix,
/// the ids that start with a prefix, or one id.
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

/// What a binding's model pattern asks of a model id ([`Pattern`]), with
/// the text a suffix or a prefix compares. The engine reads it once when
/// it is built ([`Entry`]), so the lookup of a request's binding reads no
/// pattern's stars.
#[derive(Debug)]
enum Glob {
    Any,
    Suffix(Box<str>),
    Prefix(Box<str>),
    /// One id: the pattern's own text, which the binding holds.
    Exact,
}

impl Glob {
    /// Whether `pattern`, which asks this, covers `model`.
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

/// What a host names a profile's rows by, where it names them in the
/// affinity column's place: the cap of each list
/// ([`Engine::affinity_rows_cap`]), the one ruling of the warming rows
/// ([`Engine::warm_up_rule_for`]), and the record of sent prefixes, whether
/// the profile's pool keeps it (`Engine::reads_sent_for`) and whether
/// its holders are named ahead of the index's
/// (`Engine::reads_sent_alone_for`). Under a tree index the index names
/// nothing to a profile that reads its holders in a tree alone
/// (`Engine::reads_tree_alone_for`). A naming that
/// fills its cap is held to a test of the profile's own too
/// ([`Engine::keeps_for`]). Every input of a naming that is a profile's
/// own stands here: two profiles are named the same rows where
/// [`Self::names_as`] says so. `==` asks another thing, whether two
/// builds made one value: what a keep asks (`Engine::read_as`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NamedBy {
    /// The cap of each list: `0` where the profile is named no row.
    pub(crate) cap: u32,
    /// The one ruling its warm-up stages rule by: `None` where it holds
    /// no such stage, and where two of them rule by different numbers.
    pub(crate) rule: Option<WarmUpRule>,
    /// Whether its pool keeps the record of sent prefixes for it: a stage
    /// of it reads them, in the rows it is named or in the column it is
    /// handed whole.
    pub(crate) sent: bool,
    /// Whether it reads a request's holders from the record of sent
    /// prefixes alone: a scorer of it reads the record and none reads the
    /// holders from the index.
    pub(crate) sent_alone: bool,
    /// Whether it reads a request's holders in a tree alone: its scorers
    /// read sent prefixes alone, and no filter of it nor its picker reads
    /// the holders from the index. Read under a tree index, where the
    /// index then names it nothing.
    pub(crate) tree_alone: bool,
    /// Its accounting time in milliseconds, the longest any prefix stage
    /// of it writes above zero: `0` where none does. Under it the record
    /// of sent prefixes speaks for every worker of a list whose model's
    /// index holds a block, while a placement is inside the time
    /// (`Engine::accounting_for`).
    pub(crate) accounting: u32,
    /// The test a naming that fills its cap is held to: the profile's
    /// filters, asked of a row ahead of its naming.
    held: Held,
}

impl NamedBy {
    fn sent_prefixes(&self) -> Option<(bool, u32)> {
        self.sent.then_some((self.sent_alone, self.accounting))
    }

    /// Whether a profile named by `other` is named the rows this one is:
    /// by one cap, one ruling and one reading of the record. A naming
    /// that fills its cap is held to its profile's own test of a row. So
    /// under a cap that can fill, the two are held to one test too. A
    /// host that holds a naming to that test under any cap asks whether
    /// the two are held alike itself (`Engine::shadow_held_alike`).
    ///
    /// The two read their holders in a tree alone alike too. That word
    /// turns a naming under a tree index alone, and this test knows no
    /// model's kind of index: under a hash index it tells apart two
    /// profiles that are named the same rows there.
    fn names_as(&self, other: &Self) -> bool {
        let fills = self.cap != u32::MAX;
        (self.cap, self.rule) == (other.cap, other.rule)
            && (self.sent, self.sent_alone) == (other.sent, other.sent_alone)
            && self.tree_alone == other.tree_alone
            && self.accounting == other.accounting
            && (!fills || self.held.same_test(other.held))
    }
}

/// What a naming that fills its cap is held to: the test its profile's
/// standing pass asks of a row ([`Engine::keeps_for`]), as far as one
/// profile's can be told from another's. The key's mark is no part of
/// it: the mark is set behind the build, and the test reads it where it
/// is made. `==` asks whether two builds made one value, what a keep
/// asks (`Engine::read_as`): whether two namings are held to one test is
/// [`Self::same_test`].
#[derive(Clone, Copy, Debug, PartialEq)]
enum Held {
    /// To no test: the pass alone can say which rows stay
    /// ([`Profile::asked_by_row`]), and the naming stands as it is made.
    Unasked,
    /// To the profile's filters as the one test the build folded them
    /// into: two profiles of one set refuse the same rows.
    Folded(RowTests),
    /// To the profile's filters by a call each: no two such profiles are
    /// known to refuse the same rows.
    Called,
}

impl Held {
    /// Whether a naming held to `other` is held to the same test.
    fn same_test(self, other: Self) -> bool {
        match (self, other) {
            (Self::Unasked, Self::Unasked) => true,
            (Self::Folded(own), Self::Folded(others)) => own == others,
            _ => false,
        }
    }
}

/// Whether a request's prefill side looks up who holds its prompt, and states the overlap.
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillHolders {
    /// Look up, state nothing: a shadow may need the column the live pick does not state.
    Unstated,
    /// Look up and state the overlap.
    Stated,
    /// No lookup, and no send recorded.
    Unnamed,
}

/// How a binding's shadow reads the rows its live decision was handed
/// ([`Engine::shadow_for`]). A host names rows for the live profile by
/// what that profile says it is named by ([`NamedBy`]). They are the
/// shadow profile's own rows where the two say one value. Where the two
/// differ by the cap alone, or by the test a full cap is held to, or the
/// live profile is named no row, a host names the shadow's rows again
/// ([`Self::Own`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ShadowRows {
    /// As the live decision read them: the shadow profile would be handed
    /// the same.
    Same,
    /// Less the rows named for the live profile: the shadow profile reads
    /// no column, and would be named none.
    Unnamed,
    /// By rows the host names again for it, under the shadow profile's
    /// own cap ([`Engine::shadow_cap_at`]) and its own test of a row: that
    /// profile names by another cap than the live one, a cap the two
    /// share can fill and they hold it to different tests, or the live
    /// one is named no row.
    /// A pool keeps one ruling of its warming rows and one record of
    /// sent prefixes, and both are the shadow profile's own there
    /// ([`Engine::pool_rule_for`], `Engine::pool_record_for`). The
    /// word carries no cap: every decision of a shadowed generation
    /// reads the word, and only one that names such rows reads the cap.
    Own,
    /// Not at all: the shadow profile would be named rows of another
    /// warm-up ruling or another record than the pool keeps, or handed a
    /// column the live decision was not. So too where the pool would
    /// keep the record for the shadow alone while a live profile reads
    /// the record of the same model ([`live_reader_beside`]): a model
    /// keeps one record under one bound. A pair's decode side is such a
    /// reader in its decode pool.
    Apart,
    /// A side at a time: the binding is a pair's, and a side that names
    /// a shadow is decided once more by it ([`Engine::shadow_side`]). A
    /// pair's sides read their pools' columns and are named no rows.
    Sides,
    /// As [`Self::Same`], under a shadow profile that shows its rows to a
    /// plugin. Its decision waits for the plugin's answer, so its host
    /// states what the request has left behind the live decision
    /// ([`Engine::shadow`]). The word is the build's, and the last of the
    /// type: a decision under a shadow that shows no row reads no mark
    /// for it.
    SameShown,
    /// As [`Self::Unnamed`], under a shadow profile that shows its rows
    /// to a plugin ([`Self::SameShown`]).
    UnnamedShown,
}

impl ShadowRows {
    /// Whether the word is of a shadow profile that shows its rows to a
    /// plugin ([`Self::SameShown`], [`Self::UnnamedShown`]).
    #[cfg(feature = "in-process")]
    pub(crate) const fn shown(self) -> bool {
        matches!(self, Self::SameShown | Self::UnnamedShown)
    }

    /// The word of the same rows under a shadow profile that shows them to
    /// no plugin: what a shadow that shows its rows is asked under
    /// ([`Self::shown_where`] turned back).
    #[cfg(feature = "in-process")]
    pub(crate) const fn plain(self) -> Self {
        match self {
            Self::SameShown => Self::Same,
            Self::UnnamedShown => Self::Unnamed,
            word => word,
        }
    }

    /// This word where the shadow profile shows its rows to a plugin, as
    /// `shown` says: [`Self::SameShown`] and [`Self::UnnamedShown`] in the
    /// place of the two words a shadow is asked under. Every other word
    /// stands: that shadow is not asked.
    const fn shown_where(self, shown: bool) -> Self {
        match self {
            Self::Same if shown => Self::SameShown,
            Self::Unnamed if shown => Self::UnnamedShown,
            word => word,
        }
    }

    /// How the shadow of `binding` reads its live decision's rows, by what
    /// each of the two profiles is named by and whether the shadow's reads
    /// the column at all. `beside` says whether a live profile reads the
    /// record of sent prefixes for a model the binding decides
    /// ([`live_reader_beside`]). It is asked where the pool would keep
    /// the record for the shadow alone.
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
            // A shadow that reads the record in the column it is handed
            // whole reads it as the pool keeps it, for the live profile.
            // The pool of a live profile that reads none keeps none. The
            // column of one that reads the record by another source is
            // filled by that source: the record's count stands for other
            // rows there.
            (0, 0) if by.sent && (live.sent, live.sent_alone) != (true, by.sent_alone) => {
                Self::Apart
            }
            // Neither is named a row: both read the view as it is handed.
            (0, 0) => Self::Same,
            // The live profile alone is named rows. A shadow that reads
            // no column decides without them, as it would live.
            (_, 0) if !column => Self::Unnamed,
            (_, 0) => Self::Apart,
            // One value names the same rows: a cap that can fill is
            // held to one test of a row by both.
            _ if live.names_as(by) => Self::Same,
            // The shadow profile is named rows of its own. The pool's
            // warming rows are of one ruling and its record of one
            // profile: the live one's. A live profile that is named no
            // row and reads no record leaves the record to the shadow
            // there, and the ruling too where that profile rules by
            // none. The record is the model's, though, under one bound:
            // entries kept for a shadow never stand under the bound a
            // live profile's stand under, where they would move which
            // of those the record keeps.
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

/// The shadow profile of one side of a pair's binding, by position, where
/// the build finds it free to run beside the live one ([`side_shadows`]).
/// One that shows its rows to a plugin is told apart at the build: it
/// runs under a scope of its own and is asked by its own word
/// ([`Engine::shadow_side_as`]), so the run of a side that holds no scope
/// tests nothing for it, and never runs such a profile shut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SideShadow {
    /// The side names no shadow that is free to run.
    None,
    /// A shadow profile whose stages hold no scope.
    Plain(u16),
    /// A shadow profile that shows its rows to a plugin.
    Shown(u16),
}

impl SideShadow {
    /// The shadow profile's position, of either kind.
    const fn index(self) -> Option<u16> {
        match self {
            Self::None => None,
            Self::Plain(index) | Self::Shown(index) => Some(index),
        }
    }

    /// The shadow profile's position where it is of the kind `SHOWN`
    /// names: one that shows its rows, or one that holds no scope.
    #[inline(always)]
    const fn of<const SHOWN: bool>(self) -> Option<u16> {
        match (self, SHOWN) {
            (Self::Plain(index), false) | (Self::Shown(index), true) => Some(index),
            (Self::None, _) | (Self::Plain(_), true) | (Self::Shown(_), false) => None,
        }
    }
}

/// The shadow profile of each side of a pair's binding, the prefill's
/// then the decode's, where the build finds it free to run beside the
/// live one: no binding decides by it live, as a single's shadow
/// ([`Engine::shadow_for`]). One that shows its rows to a plugin is said
/// so ([`SideShadow::Shown`]): it runs under a scope of its own
/// ([`Engine::open_side_shadow`]). None for a binding of one profile.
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

/// Whether a shadow or canary needs a different column from the live side.
/// Each side has one warmup rule and one way to read sent prefixes.
/// A profile that reads no holders needs neither. A canary's accounting
/// time is compared apart ([`Engine::decides_a_pairs_share`]).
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

/// Whether a live profile reads the record of sent prefixes for a model
/// the binding at `at` decides a pool of, by another binding of
/// `bindings`. A model keeps one record under one bound, and each of its
/// pools that keeps the record writes there
/// (`Engine::pool_record_for`): a pool that kept it for a shadow alone
/// would write under the bound that live profile's entries stand under.
///
/// The answer is of the document, by the bindings' patterns, plans
/// and order: no membership is asked. It is one word for the binding, so
/// it says yes for each of its models where it is so for one. It reads
/// two bindings at a time, so it says yes too where a third takes the
/// pools those two would share. A profile counts as a reader where its
/// pool keeps the record for it (`Engine::reads_sent_for`).
///
/// A pair's decode profile counts wherever the pair is found by its
/// prefill. The decode pool keeps the record where that profile reads it.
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
    // A pair is found by its prefill. Its decode side reads the decode pool.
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
            // The other binding is found first. Where it covers each
            // phase this one covers, it takes every pool of a model the
            // two share, and this one decides none of that model.
            let takes = PHASES
                .iter()
                .all(|&phase| !own.covers(phase) || other.covers(phase));
            !takes && (side(other) || PHASES.iter().any(|&phase| reads(other, phase)))
        } else {
            // This binding is found first: the other decides a pool of
            // a model of its own only in a phase this one leaves.
            let left = |&phase: &Phase| !own.covers(phase) && reads(other, phase);
            (!own.covers(Phase::Prefill) && side(other)) || PHASES.iter().any(left)
        }
    })
}

/// The engine: validated profiles and the ordered bindings over them, and the
/// session table the bindings' sessions rules read.
#[derive(Debug)]
pub struct Engine {
    /// Each profile behind a counted reference: the engine of a later
    /// spec keeps a profile's object where nothing it was built from
    /// changed (`Engine::keep_from`), and the two engines then run one
    /// set of stages.
    profiles: Vec<Arc<Profile>>,
    /// Beside each profile, the generation whose build made its object:
    /// this engine's own, or an earlier one's for a profile it kept.
    #[cfg(feature = "in-process")]
    born: Vec<u64>,
    /// The bindings in the spec's order, each beside what the build derived
    /// from it ([`Entry`]).
    bindings: Vec<Entry>,
    /// The bindings' places by the models their patterns ask for
    /// ([`ByModel`]), where more of the document's bindings name an id
    /// than a walk is asked to pass ([`WALKED_ID_BINDINGS`]): the
    /// engine's lookup of a request's binding then reads it
    /// ([`Self::entry`], [`Self::binding_position`], a shadow's run).
    by_model: Option<Box<ByModel>>,
    /// The phases at which the document's first binding takes every
    /// request, whatever its model: its pattern is `*`, and its plan has a
    /// profile for the phase ([`Entry::covers`]), a bit each by the
    /// phase's slot. Zero where the first binding names a model, and under
    /// a document of no binding. A walk tests this byte first
    /// ([`Self::walk`]): where the phase's bit stands, no binding is
    /// passed and no model's text is read.
    every_model: u8,
    /// Each binding's single shadow assignment and the overload rule its
    /// shadows would use if promoted. Empty when no binding names a shadow.
    shadow_rules: Box<[(Option<Assignment>, AllVetoed)]>,
    /// How each binding's shadow reads the rows its live decision was
    /// handed ([`ShadowRows`]), in the same order and as empty.
    shadow_rows: Box<[ShadowRows]>,
    /// Each side's shadow profile beside each pair's binding, the
    /// prefill's then the decode's ([`side_shadows`]), in the same order
    /// and as empty. One that shows its rows to a plugin is said so
    /// ([`SideShadow::Shown`]).
    shadow_sides: Box<[[SideShadow; 2]]>,
    /// Per pair's binding and side, whether the side's shadow profile is
    /// named and not asked ([`side_reads_another_column`]), in the same
    /// order and as empty.
    side_apart: Box<[[bool; 2]]>,
    generation: u64,
    needs: Needs,
    /// The needs of every binding that covers a phase, its profile's stages
    /// and its sessions rule, folded per phase ([`Self::needs_for_phase`]),
    /// indexed by [`slot`].
    phase_needs: [Needs; PHASES.len()],
    /// Per phase, whether a binding that covers it under the single plan
    /// pins a key, or has a profile whose one scorer places a keyed
    /// request by itself on a ring: the phases whose requests the keyed
    /// decision over rows read one at a time answers
    /// ([`Self::decide_keyed`]), indexed by [`slot`]. Every other phase's
    /// request is turned away there by this one read.
    keyed: [bool; PHASES.len()],
    /// The session table this engine's decisions read and write: its own,
    /// made with it, or the one its host keeps across documents
    /// (`Self::share_sessions`).
    sessions: Arc<SessionTable>,
    assignment: AssignmentStages,
    /// Per profile, what its stages ask of a decision beyond the profile's
    /// own run ([`Marks`]).
    marks: Vec<Marks>,
    /// Whether a sessions rule of some binding can stand over a picker that
    /// picks by itself ([`Self::a_rule_overrides`]): said once at the build.
    #[cfg(feature = "in-process")]
    rule_overrides: bool,
    /// Whether every binding that can be a model's first binding of the
    /// prefill phase reads who holds a prompt by its own profile
    /// ([`Self::states_prefill`]): said once at the build, over the bindings
    /// up to the first that names every model. It is a word of a model's
    /// lookup and of no request: under a document that states a request
    /// field, a binding behind that one can decide a request, and the word
    /// says nothing of it.
    #[cfg(feature = "in-process")]
    prefills_read_holders: bool,
    /// [`Self::prefills_read_holders`] where the walk that says it ends at
    /// a binding that names every model. Every model then has a first
    /// binding of the prefill phase, so the model's lookup answers yes for
    /// every model, and this word answers as that lookup for every model
    /// ([`Self::reads_holders_at_prefill`]). The looser word answers yes for
    /// a model that no binding names: a pass that states a holding has no
    /// pick for such a request, and a road that goes on to ask its lists
    /// by the answer asks by this word.
    #[cfg(feature = "in-process")]
    every_prefill_reads_holders: bool,
    /// Per profile, how its scorers place a request by its heads on a lent
    /// ring ([`HeadPlaces`]).
    head_places: Vec<HeadPlaces>,
    /// Whether a single binding names a shadow profile that reads a ring
    /// ([`Self::names_a_shadow_on_a_ring`]).
    #[cfg(feature = "in-process")]
    shadow_rings: bool,
    /// Per profile, what its stages ask of a host ([`Profile::needs`]),
    /// asked of them once at the build: a decision reads its answer here.
    profile_needs: Vec<Needs>,
    /// Per profile, what a host names the rows of its decisions by
    /// ([`NamedBy`]), said once at the build: the cap
    /// ([`Self::affinity_rows_cap`]), the warm-up ruling
    /// ([`Self::warm_up_rule_for`]), the record of sent prefixes
    /// (`Self::reads_sent_for`, `Self::reads_sent_alone_for`) and
    /// the test a full cap is held to ([`Self::keeps_for`]).
    named_by: Vec<NamedBy>,
    /// Per profile, its match threshold if it reads affinity, else `-1.0`. Empty if none reads it.
    #[cfg(feature = "in-process")]
    selection_thresholds: Arc<[f32]>,
    /// Per profile, the rows a request it decides is named its holders
    /// from, under a document that matches by a fact of the request
    /// ([`Self::names_holders`]): `0` where the profile reads no holder,
    /// `1` for the table a host keeps of a list by its model
    /// ([`Self::holders`]), and above it a set of rows of the profile's
    /// own ([`Self::rows_apart`]).
    rows_word: Vec<u16>,
    /// The highest word of [`Self::rows_word`]: 2 and above where a
    /// profile reads rows of its own.
    most_rows: u16,
    /// Per profile, its filters as one test of a row, where the engine
    /// holds every one itself ([`RowTests::of`]). A decision that draws
    /// first asks it about a row in place of a call a filter, a whole
    /// pass keeps the rows of the single plan's pool by it
    /// ([`keep_folded`]), and a pair's side the rows of its classes
    /// ([`keep_side_folded`]).
    row_tests: Vec<Option<RowTests>>,
    /// Per profile, which of the crate's own pickers that pick among a
    /// part of a list its picker is ([`OwnPicker`]), by the word of the
    /// builder that made the pickers ([`Self::made_by_a_catalog`]): one
    /// kind at the most. A labelled place reads this one word
    /// ([`Self::own_picker`]). No profile's is in an engine built in code.
    own_pickers: Box<[Option<OwnPicker>]>,
    /// Per profile, whether its scorers are left unasked at a single
    /// request's place ([`Self::scorers_unasked`]): its picker reads no
    /// score and each of its scorers only scores, by the word of the
    /// builder that made the stages ([`Self::leave_unasked`]). No
    /// profile's are in an engine built in code.
    unasked: Box<[bool]>,
    /// Each mask a binding is held to ([`Self::hold_to_labels`]), once and
    /// ascending, kept as the validator holds each binding. A list reads
    /// the order of its cuts here ([`Self::label_masks`]), and a labelled
    /// place its mask's place by one search ([`Self::mask_place`]).
    #[cfg(feature = "in-process")]
    held_masks: Vec<u64>,
    /// Per profile, whether its picker is the crate's own rotation
    /// ([`TURNS_ITS_SET`]), by the word of the builder that made the
    /// pickers ([`Self::made_by_a_catalog`]): a whole pass that kept every
    /// row of a list turns the set by the key the list made once
    /// ([`turn_whole`]). No profile's is in an engine built in code.
    set_turns: Box<[bool]>,
    /// Whether any profile's is ([`Self::turns_a_set`]).
    #[cfg(feature = "in-process")]
    turns_a_set: bool,
    /// Whether every profile answers a retry over a list at rest by its
    /// set's turn ([`Self::every_retry_turns`]), by the same builder's
    /// word. No engine built in code says so.
    #[cfg(feature = "in-process")]
    every_retry_turns: bool,
    /// Per profile, whether its picker is the crate's own that picks in a
    /// list's order ([`PICKS_IN_ORDER`]), by the same builder's word
    /// ([`Self::picks_in_order`]). No profile's is in an engine built in
    /// code.
    #[cfg(feature = "in-process")]
    picks_in_order: Box<[bool]>,
    /// Per profile, whether its picker takes turns
    /// ([`Picker::takes_turns`]), as the build read it of that picker. A
    /// request is answered from this table, and its picker is not asked
    /// again ([`Self::turns_for`]). A profile kept from the engine before
    /// is one whose word there was the same ([`Self::read_as`]).
    #[cfg(feature = "in-process")]
    takes_turns: Box<[bool]>,
    /// Whether any profile's picker does. Under a document where none does,
    /// a pair or an encode request that states a route's rule has no
    /// binding looked up for this question ([`Self::pair_turns_for`]).
    #[cfg(feature = "in-process")]
    some_take_turns: bool,
    /// Per profile, whether a scorer orders a prefill's rows, then a
    /// decode's, by a figure over them ([`Scorer::orders_by_its_rows_at`]),
    /// under a picker that draws no two rows ([`DRAWS_TWO`])
    /// ([`Self::pair_held_for`], [`Self::read_as`]).
    #[cfg(feature = "in-process")]
    sides_by_rows: Box<[[bool; 2]]>,
    /// Whether any profile holds a pair that states a route's rule: its
    /// picker takes turns, or it holds a side by its rows.
    #[cfg(feature = "in-process")]
    some_hold_a_pair: bool,
    /// Per profile, whether one of its scorers orders a single request's
    /// rows by a figure it takes over them
    /// ([`Scorer::orders_by_its_rows_at`]), as the build read it of those
    /// scorers. A request is answered from this table, beside the picker's,
    /// and no scorer is asked again ([`Self::turns_for`]). A profile kept
    /// from the engine before is one whose word there was the same
    /// ([`Self::read_as`]).
    #[cfg(feature = "in-process")]
    orders_by_rows: Box<[bool]>,
    /// Whether any profile holds a single request that states a route's
    /// rule ahead of its first decision: its picker takes turns, or one
    /// of its scorers orders by its rows. Under a document where none
    /// does, such a request has no profile looked up for this question
    /// ([`Self::turns_for`]).
    #[cfg(feature = "in-process")]
    some_hold_ahead: bool,
    /// Whether a binding lets a request name its profile
    /// ([`Self::allow_override`]). Under a document where none does, a
    /// request that names a profile has no binding looked up for the name
    /// ([`Self::names_any`]).
    #[cfg(feature = "in-process")]
    names_any: bool,
    /// Per profile, whether no stage of it reads a fact of a request
    /// beside its seed and the decision's instant: every scorer and the
    /// picker say so ([`Scorer::reads_request`], [`Picker::reads_request`]),
    /// the profile draws for every request, holds no scope and leaves no
    /// placement to an assignment, and its needs are within the workers'
    /// load reports. No run of the engine reads it: what decides a request
    /// ahead of its making does, by its one lookup (`Engine::alone_for`).
    /// It is a table beside the marks, whose sixteen are taken. A profile
    /// kept from the engine before is one whose word there was the same
    /// (`Self::read_as`).
    reads_no_request: Box<[bool]>,
    /// Per profile, which of its leading stages are ranks ([`Order`]). A
    /// decision reads it where the profile's mark says so, and no other
    /// decision does.
    orders: Vec<Order>,
    /// Per profile, the smallest pool over which its draw may be asked
    /// before a row's record is written ([`Engine::drawn_for`]), and
    /// `usize::MAX` for a profile whose draw is never asked so. A profile
    /// is asked where it draws first and its picker is one of the crate's
    /// own, whose draw reads a row through the test it is handed and in no
    /// other way ([`DRAWS_BY_ITS_TEST`]): from [`WRITTEN_PAIR_FROM`] rows
    /// under a picker that draws two rows ([`DRAWS_TWO`]) where every
    /// profile of the document draws first under such a picker and keeps a
    /// row by the one folded test, from `DRAW_FROM.max(2 * sample + 1)`
    /// for a non-affinity sampled picker that draws without named rows
    /// ([`Picker::draws_without_named`]), and from [`DRAW_FROM`] in every
    /// other case. It stands per profile for the one compare that tells
    /// [`Engine::drawn_for`] both whether a profile is asked and from what
    /// size.
    #[cfg(feature = "in-process")]
    written_from: Box<[usize]>,
    /// The least of [`Self::written_from`]: a smaller pool is no draw's
    /// under any profile, and is told so at one compare, before its
    /// request's binding is resolved.
    #[cfg(feature = "in-process")]
    written_least: usize,
    /// Whether some binding's pair may be asked by its draw
    /// ([`Entry::pair_drawn`]): a document with no such binding is told so
    /// at one load, before a pair's decision asks anything of its request.
    #[cfg(feature = "in-process")]
    pairs_drawn: bool,
    /// [`Self::pairs_drawn`] of each kind of decision: first of one that
    /// reads its records whole, where a pick of two's pair is asked, then
    /// of one whose records rest, where a pair whose draws are their
    /// passes' is. A pair's decision of a kind no binding draws in is
    /// told so before it asks anything of its request
    /// ([`Engine::pairs_drawn_over`]).
    #[cfg(feature = "in-process")]
    pairs_drawn_in: [bool; 2],
    /// Whether no stage of any profile and no sessions rule's assignment
    /// reads a count a worker object alone holds
    /// ([`Self::rows_stand_under`]): the document stands whole. Read at the
    /// build, with the bindings' own encode sides. A canary's encode
    /// profile that rests on no encode side takes the word away behind it
    /// ([`Self::decides_a_pairs_share`]).
    #[cfg(feature = "in-process")]
    rows_stand: bool,
    /// Each profile's own word of that count ([`rest_under`]), by
    /// position. Kept behind the build for a pair binding's canary, whose
    /// side profiles join their binding's word where the validator names
    /// them ([`Self::decides_a_pairs_share`]).
    #[cfg(feature = "in-process")]
    reads_no_count: Box<[bool]>,
    /// What answers a decision behind a document that does not stand
    /// whole ([`Self::rows_stand_under`]), in one byte: nothing, every
    /// pair's own rest, or the binding of the request's model.
    #[cfg(feature = "in-process")]
    by_binding: ByBinding,
    /// Whether some pair binding's own word of its rows is yes
    /// ([`Entry::stands`]) under a document that does not stand whole: a
    /// pair's word first, then the word of a request the encode side lays
    /// its pass for. Read behind the byte, where a binding answers: a
    /// word no binding stands for is answered with no lookup.
    #[cfg(feature = "in-process")]
    some_stand: [bool; 2],
    /// What the door needs of a seat, zero on the plain path.
    seat_flags: u8,
    explain_sample: u32,
    /// Whether the document's host holds requests
    /// ([`Self::host_holds_requests`]).
    #[cfg(feature = "follower")]
    host_holds: bool,
    /// Whether the engine was told that the profiles of two bindings one
    /// model's requests can take read a hash ring by two rules
    /// ([`Self::rings_by_request`]). What answers for a request's place
    /// on a lent ring is then asked of the request's own binding
    /// ([`Self::asked_ring_of`]). A question of the model alone is still
    /// answered by the model's first such profile
    /// ([`Self::asked_ring`]). The word stands on the engine, and not
    /// with the other words of a document that matches requests: what
    /// makes a request reads it on the miss of the model's lookup
    /// ([`Self::ring_profiles_by`]), in one test and no load ahead of it.
    #[cfg(feature = "in-process")]
    asks_ring_by_request: bool,
    /// The age limit of load reports a decision by rank checks a report
    /// by: the limit its document's build started under
    /// ([`Engine::built`]), and none for an engine made in code.
    max_report_age_ms: Option<u64>,
    /// The stages that keep a number of the reports
    /// ([`Lifecycle::keeps_loads`]), each by its place: listed once at the
    /// build, so a publication asks no stage whether it keeps them.
    keepers: Vec<StagePlace>,
    /// The stages that take each word of a lease, each by its place.
    takers: Takers,
    /// One tally for each two send settings a profile's stages read
    /// under: a later engine's tally under the same two shares its
    /// entries, and one under two that no tally here has takes a copy of
    /// the sends that stand ([`Engine::succeed`]).
    pub(crate) sent_credits: Vec<Arc<DispatchCredit>>,
    /// The engine holds one tally, and it counts every send whole: a
    /// dispatch tells it in line ([`Self::dispatched_held`]). Said where
    /// the tallies are set ([`Self::count_sends`]); until then, and under
    /// any other list, a dispatch tells the tallies out of line, which is
    /// right for every list.
    one_whole_count: bool,
    /// How a send told out of line reaches the tallies ([`Tells`]), said
    /// where [`Self::one_whole_count`] is: a dispatch told out of line
    /// reads it in the place of a walk of the tallies, and so does a send
    /// that no lease states (`Engine::credit_sent`).
    tells: Tells,
    /// The admissions of the document that are on, with what the engine
    /// keeps of their load limits and of their rate limits
    /// ([`Self::admit`]): none under a document that turns none on.
    #[cfg(feature = "in-process")]
    admitted: Option<Arc<admission::Admitted>>,
    /// The document's table of priorities, with each tenant's own priority
    /// and cap ([`Self::bound_tenants`]): none under a document that
    /// neither states a priority nor reads one. The walk of the bindings
    /// holds it too ([`ByModel::walked`]).
    #[cfg(feature = "in-process")]
    tenant_bands: Option<Arc<TenantBands>>,
    /// Beside each profile, the place in `sent_credits` of the tally its
    /// stages read, where one asked for it at the build.
    #[cfg(feature = "in-process")]
    sent_of: Vec<Option<usize>>,
    /// Beside each tally, the generation whose build made its object.
    /// Empty until the engine keeps one ([`Engine::keep_from`]): every
    /// tally is its own.
    #[cfg(feature = "in-process")]
    sent_born: Vec<u64>,
    /// Beside each tally, the settings this engine's document reads it
    /// under: those of the count its build made, which follows the tally
    /// where the engine goes on with a standing one. Empty until the
    /// engine keeps one ([`Engine::keep_from`]): every tally is read
    /// under its own.
    #[cfg(feature = "in-process")]
    sent_under: Vec<SentSettings>,
    /// The stages that hear on in the place of a stage an earlier
    /// generation's build made ([`Lifecycle::lasting_part`]), each by its
    /// place, beside the generation that hearing began under. Empty until
    /// the engine carries one ([`Engine::keep_from`]).
    #[cfg(feature = "in-process")]
    heard_since: Vec<(StagePlace, u64)>,
    /// The number of the stage table a spec's build made the stages over
    /// (`StageRegistry::own`): none for an engine made in code.
    #[cfg(feature = "in-process")]
    stage_table: Option<u64>,
    /// The two words a front's own decision keeps of a row, made ready
    /// (`RowWords`): whether a stage reads a worker's count of session
    /// keys, as the needs say, and whether a row is stamped the age of its
    /// report (`LoadRow::report_age_ms`).
    ///
    /// No row is stamped where nothing a decision of the document runs
    /// can read that age: the stage table that made the stages is the
    /// stock one, whose number is zero (`StageRegistry::own`). A table
    /// takes another number with each stage a host adds and with each
    /// plugin it is handed: a plugin's view shows the age, and a stage of
    /// a host's own reads its row whole. The stock stages read the
    /// sample's instant. Said where a document's build makes the engine
    /// ([`Engine::built`]): one made in code says nothing, and its rows
    /// are stamped the age as ever ([`Self::reads_report_age`]). Said
    /// again behind each write of the needs ([`Self::rows_said`]).
    #[cfg(feature = "in-process")]
    front_rows: RowWords,
    /// The kinds of event the document takes, but for its counts of sends
    /// ([`Lifecycle::hears`] adds those): each stage's answer, asked once at
    /// the build, with the engine's own. A request's word may go to a
    /// stage of any profile that takes it ([`Takers`]), so the answer is
    /// the document's.
    hears: EventSet,
    /// The stages' answers alone, as [`Self::hears`] folds them, without
    /// the engine's own ([`Self::hears_beside_table`]).
    stages_hear: EventSet,
    /// Per profile, precomputed hard/soft filter partition and scorer weight shares.
    plans: Vec<StagePlan>,
}

/// A stage by its place in the engine. The engine lists by it the stages
/// that keep a number of the reports ([`Lifecycle::keeps_loads`]) and the
/// stages that take each word of a lease ([`Takers`]). A place names any
/// scorer a profile holds, and its picker: a list leaves out none of them
/// for where it stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StagePlace {
    /// The scorer at `stage` of the profile at `profile`.
    Scorer { profile: usize, stage: usize },
    /// The picker of the profile at `profile`.
    Picker { profile: usize },
}

impl StagePlace {
    /// The stages of `profiles` that say they keep the reports, by their
    /// places: in the profiles' order, a profile's scorers ahead of its
    /// picker.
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

    /// The stage at this place of `profiles`, the list the place was read
    /// of.
    #[inline(always)]
    fn stage(self, profiles: &[Arc<Profile>]) -> &dyn Lifecycle {
        match self {
            Self::Scorer { profile, stage } => &*profiles[profile].scorers[stage].scorer,
            Self::Picker { profile } => &*profiles[profile].picker,
        }
    }

    /// The place of the profile the stage is of.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn profile(self) -> usize {
        let (Self::Scorer { profile, .. } | Self::Picker { profile }) = self;
        profile
    }

    /// The stage's place in its profile: a scorer's among the scorers,
    /// and none for the picker.
    #[cfg(feature = "in-process")]
    fn within(self) -> Option<usize> {
        match self {
            Self::Scorer { stage, .. } => Some(stage),
            Self::Picker { .. } => None,
        }
    }

    /// This place in the profile at `profile`.
    #[cfg(feature = "in-process")]
    fn in_profile(self, profile: usize) -> Self {
        match self {
            Self::Scorer { stage, .. } => Self::Scorer { profile, stage },
            Self::Picker { .. } => Self::Picker { profile },
        }
    }

    /// The stages of `profiles` that hear for something that outlives
    /// them ([`Lifecycle::lasting_part`]), by their places and their names: in
    /// the profiles' order, a profile's scorers ahead of its picker.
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

/// The stages that take each word of a lease ([`Lifecycle::hears`]), by
/// their places and in the engine's order. They are listed once, at the
/// build. A word told to the stages walks its list and no other stage: a
/// document of many profiles pays such a word by the stages that take it,
/// and not by the profiles it holds.
#[derive(Debug, Default)]
struct Takers {
    issued: Vec<StagePlace>,
    dispatched: Vec<StagePlace>,
    completed: Vec<StagePlace>,
    released: Vec<StagePlace>,
}

impl Takers {
    /// Lists the stage at `place` under each word of a lease in `hears`,
    /// the stage's own answer.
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

    /// The stages listed under the word `kind`, by their places and in
    /// the engine's order. A change of membership and a signal are no
    /// words of a lease: no stage is listed under either.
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

    /// Every word's list, each once: what two builds are compared by
    /// ([`Engine::listed`]). The order of the answer is no part of it. The
    /// pattern names each field of the record: where the compare is built,
    /// under the `in-process` feature, a list added to the record does not
    /// build until the pattern names it.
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

/// The generation samples decisions at the seat where they were made.
pub(crate) const SAMPLES_DECISIONS: u8 = 2;
/// A binding of the generation names a shadow.
pub(crate) const SHADOWS: u8 = 4;
/// A binding of the generation names a canary ([`Engine::decides_a_share`]).
pub(crate) const CANARIES: u8 = 8;
/// A binding of the generation holds its workers to labels
/// ([`Engine::hold_to_labels`]).
pub(crate) const LABELS: u8 = 16;
/// A pair binding of the generation names a canary
/// ([`Engine::decides_a_pairs_share`]): a host's placing call reads the word
/// by one test before it asks a pair what its canary answered.
pub(crate) const PAIR_CANARIES: u8 = 32;
/// A binding of the generation names an admission that is on and states a
/// load limit (`Engine::admit`).
pub(crate) const ADMISSIONS: u8 = 64;
/// A binding of the generation matches by a request's estimated uncached
/// tokens ([`Engine::match_requests`]): the engine's own placing call takes
/// the estimate of each request it makes under the generation.
pub(crate) const ESTIMATES: u8 = 128;
/// An admission of the generation may put a placed request out: a queue
/// of its scheduler states the right ([`Engine::admit`]). A controller reads
/// the word where it decides a frame, beside [`ESTIMATES`] and by the same
/// test. The admissions set it, so it stands with their feature.
#[cfg(feature = "in-process")]
pub(crate) const PUTS_OUT: u8 = 1;

/// How a send told out of line reaches the tallies of sends
/// (`Engine::tells`): one byte of two bits, the first for a tally that
/// credits a send's remainder and the second for an admission's load limits. A
/// document of neither and a document of the first alone each take a
/// road that holds no instruction of the load limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Tells {
    /// Each tally takes the send whole.
    Whole = 0,
    /// One of the tallies credits a send's remainder: the holding the
    /// send's decision states is read once, and each tally takes the
    /// send by it.
    Holding = 1,
    /// The load limits of an admission take the send behind the tallies, which
    /// take it whole.
    #[cfg(feature = "in-process")]
    LoadLimits = 2,
    /// The load limits of an admission take the send behind the tallies, which
    /// take it by the holding its decision states.
    #[cfg(feature = "in-process")]
    LoadLimitsHolding = 3,
}

/// Which of a profile's leading stages are ranks, read once when the engine
/// is built: a stage that writes levels ([`ScoreSpread::Levels`]) and whose
/// weight outweighs every stage behind it, or a stage that orders nothing
/// ([`ScoreSpread::Alike`]). A rank leaves two rows tied, or apart by more than
/// every later stage can add, so the stages behind it are asked of the rows
/// it left tied ([`combine_ranked`]).
///
/// A rank is a stage here. An engine's data-parallel rank is a candidate
/// row ([`Candidate::dp_rank`]), and no stage or plan of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Order {
    /// How many leading stages are ranks; none, and the profile's score is
    /// the weighted sum of every stage over every row.
    ranks: u8,
    /// The ranks that order nothing, a bit a stage.
    alike: u8,
    /// The ranks that may put rows in front, a bit a stage: one that writes
    /// levels where every stage behind it orders nothing or answers for a
    /// front alone ([`Scorer::front_wise`]), so each may be asked of those
    /// rows alone.
    fronts: u8,
    /// The widest tie band under which the rows a rank put in front stay
    /// apart from the rows behind them: half the least a rank's step
    /// outweighs the stages behind it by, as a share of the profile's
    /// weights. A decision whose band is wider asks every row every stage.
    room: f32,
}

impl Order {
    /// The most leading stages read as ranks: each has a bit in `alike`.
    const MOST: usize = 8;
    /// The least share of the profile's weights a rank's step outweighs the
    /// stages behind it by. Under it the rounding of two rows' sums could
    /// meet, and the stage is read as no rank.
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
                    // The most the stages behind can add between two rows.
                    let behind: f32 = stages[i + 1..]
                        .iter()
                        .filter(|later| later.scorer.spread() != ScoreSpread::Alike)
                        .map(|later| later.weight)
                        .sum();
                    // By how much its step outweighs them, of the whole.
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
        // Two stages behind the ranks that each order the rows: asked of the
        // rows in front alone, each would be weighed against the other anew,
        // so no rank of the profile puts rows in front.
        let plain = stages[usize::from(order.ranks)..]
            .iter()
            .filter(|later| later.scorer.spread() != ScoreSpread::Alike)
            .count();
        if plain > 1 {
            order.fronts = 0;
        }
        // A profile whose ranks all order nothing puts no row in front.
        order.room = if room.is_finite() { room } else { 0.0 };
        order
    }

    /// Whether stage `i` is a rank.
    const fn ranks(self, i: usize) -> bool {
        i < self.ranks as usize
    }

    /// Whether a decision by rank has anything to leave unasked: a rank
    /// that may put rows in front, or one that orders nothing.
    const fn gains(self) -> bool {
        self.fronts != 0 || self.alike != 0
    }

    /// Whether stage `i` is a rank that may put rows in front. A stage past
    /// the ranks is none, whatever its index: the bits are the ranks' alone.
    const fn fronts(self, i: usize) -> bool {
        self.ranks(i) && self.fronts & (1 << i) != 0
    }

    /// Whether stage `i` is a rank that orders nothing.
    const fn alike(self, i: usize) -> bool {
        self.ranks(i) && self.alike & (1 << i) != 0
    }
}

/// The positions of the two profiles a request is placed by on a lent
/// ring ([`Engine::ring_profiles`]): the one that decides it and a pair's
/// decode profile, each where there is one. For a model whose first
/// binding asks a fact of the request the first is the model's one
/// profile that reads a ring, a pair's decode profile where that side
/// alone names it, and the second is none.
pub(crate) type RingProfiles = (Option<usize>, Option<usize>);

/// How a profile's scorers place a request by its heads on a lent ring
/// ([`Scorer::places_by_heads`]), asked of them once when the engine is
/// built. What makes a request reads the answer here and asks no stage
/// ([`Engine::states_head_places`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum HeadPlaces {
    /// No scorer of the profile reads a ring.
    #[default]
    Unread,
    /// Every scorer of the profile that reads a ring places by heads cut
    /// by this one rule: its depth, and the view's boundaries.
    Rule(u32, Box<[u32]>),
    /// A scorer reads a ring by another place than a head's, or two
    /// scorers name two rules: no one list of heads' places is the
    /// profile's.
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

    /// The one rule of this profile and of `other`, a pair's second side
    /// where the request has one: a side that reads no ring holds nothing
    /// back, and two rules are none.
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

/// What a profile's stages ask of a decision beyond the profile's own run,
/// read once when the engine is built. A decision reads the word in one
/// compare, so a profile that asks nothing pays for no mark.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Marks(u32);

impl Marks {
    /// A stage holds a [`DecisionScope`] to open.
    const SCOPED: u32 = 1;
    /// The picker leaves the placement to the binding's sessions assignment
    /// ([`Picker::by_assignment`]).
    const BY_ASSIGNMENT: u32 = 1 << 1;
    /// The picker draws first and every other stage answers row by row
    /// ([`draws_first`]): a pool of [`DRAW_FROM`] rows or more is decided by
    /// the rows drawn. It asks nothing before the profile's run.
    const DRAWS_FIRST: u32 = 1 << 2;
    /// The rows a host named join the rows the picker draws
    /// ([`Picker::joined_by_named`]) when a stage reads affinity or the
    /// picker does not opt into unnamed draws
    /// ([`Picker::draws_without_named`]): such a profile draws for a
    /// request that names rows in the column's place, and for no other.
    /// Set only beside [`Self::DRAWS_FIRST`].
    const JOINED: u32 = 1 << 3;
    /// The profile's leading stages are ranks ([`Order`]) and nothing else
    /// is asked before its run: a plain decision over a pool of
    /// [`RANK_FROM`] rows or more, each said to hold a report
    /// ([`PoolFacts::reported`]), asks its stages by rank ([`run_ranked`]).
    /// On a profile that draws for a request that names rows
    /// ([`Self::JOINED`]) that request is the draw's, and every other is
    /// the ranks'. Never set on a profile that draws for every request:
    /// the draw is asked first there.
    const RANKED: u32 = 1 << 4;
    /// The plain ring alone places a keyed request by its session key:
    /// under a binding that steers, such a request keeps its key's worker
    /// over the overload veto ([`Engine::keep`]), where the kept key's test
    /// passes it ([`vetoed::keeps_its_key`]). The validator sets it for
    /// that one shape of profile, no stage does ([`Self::with_key`]).
    const KEYED: u32 = 1 << 5;
    /// The scope of a profile under the key's mark: its [`Self::SCOPED`]
    /// word stands here. A decision's opening then asks the scope's and the
    /// assignment's marks as it does without a key, and the key's arm opens
    /// the scope.
    const KEYED_SCOPE: u32 = 1 << 6;
    /// The picker's unit is the engine ([`Picker::unit`]): a pool whose host
    /// lists its engines ([`PoolFacts::engines`]) is decided over them
    /// ([`run_engines`]), at any size. Set only beside
    /// [`Self::DRAWS_FIRST`]: the rows such a decision reads are handed to
    /// the stages as a draw's.
    const ENGINES: u32 = 1 << 7;
    /// The profile's one scorer places a request by itself
    /// ([`Scorer::own`]) and has a weight above zero whose share of itself
    /// is finite ([`WeightedScorer::sole_share`]), every filter answers
    /// row by row and the picker takes the best scores of every row
    /// ([`Picker::takes_best`]): a picker that narrows first does not
    /// follow the scorer's order, a weight that orders nothing leaves the
    /// rows to the picker's draw, a weight too small to invert gives the
    /// whole pass no score to order by, and the profile runs. Under the
    /// mark a request that carries a session key, over a pool whose host
    /// lists its engines, is the scorer's to place ([`run_owned`]).
    const OWNS: u32 = 1 << 8;
    /// A stage may refuse a request by a report of leases
    /// ([`Filter::refuses_by_reports`]). The engine's run reads nothing of
    /// it: the decision's host does, by its one lookup
    /// ([`Engine::reads_for`]).
    const BY_REPORTS: u32 = 1 << 9;
    /// A scorer places a request at the place stated for its routing
    /// value's own text on a lent ring ([`Scorer::places_by_key_text`]).
    /// The engine's run reads nothing of it: what makes the request does,
    /// by its one lookup ([`Engine::states_key_place`]).
    const KEY_PLACE: u32 = 1 << 10;
    /// A scorer reads a ring ([`Needs::ring`](crate::document::spec::Needs::ring))
    /// and places by another text than the routing value's own: the place
    /// stated for that text is not its place. Read by the same lookup.
    const OTHER_PLACE: u32 = 1 << 11;
    /// The profile draws for every request and its picker keeps an order
    /// it takes turns of ([`Picker::takes_turns`]). The row its draw lands
    /// on is its rule's answer, where another picker's draw is a faster
    /// way to the whole pass's: so the draw is asked under the draw's
    /// floor too, over a pool that lends its own word
    /// ([`PoolFacts::word`]), and of a session its rule leaves to the
    /// profile ([`Engine::pool_turn`]). One read tells a decision so,
    /// where the picker's own answer is a call.
    const TURNS: u32 = 1 << 12;
    /// A scorer weighs load against affinity by a gate of its own
    /// ([`Scorer::balances_load_against_affinity`]). A pair's decision
    /// reads it for its prefill profile ([`Engine::weighs`]). No single
    /// decision does: each of its masked reads names other marks.
    const WEIGHS: u32 = 1 << 13;
    /// A filter declares the ring need ([`Filter::needs`]). The run of a
    /// pair side's shadow that is lent a ring reads it: it asks its
    /// lender ahead of such a profile's filter half ([`run_side_lent`]).
    /// No other decision reads it.
    const RING_FILTER: u32 = 1 << 14;
    /// The profile draws ([`draws_first`]) under a scorer that weighs
    /// every holder of a request ([`Scorer::weighs_every_holder`]): its
    /// lists are named whole, and it draws for a request that names rows,
    /// no more of them in either list than its sample
    /// ([`Engine::within_sample`]), and for no other. It stands in the
    /// place of [`Self::DRAWS_FIRST`] and [`Self::JOINED`], never beside
    /// either: whatever reads those two alone reads such a profile as one
    /// that does not draw.
    const EVERY_HOLDER: u32 = 1 << 15;
    /// A scorer reads the active decision's session-table pins
    /// ([`Scorer::reads_session_pins`]). Never set beside
    /// [`Self::BY_ASSIGNMENT`], whose picker does not score.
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
        // The picker says it itself: a name can be answered by a host's
        // picker that reads every score. A profile that draws for every
        // request holds no rank mark: the draw is asked first there, and a
        // decision knows the profile by one compare of its marks.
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
            // The share, not the weight: a weight without end has none,
            // and neither has one too small to invert.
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
        let weighs = if profile.scorers.iter().any(weighing) {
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
        // The three marks no run of the engine reads.
        let for_hosts = by_reports | key_place | other_place;
        // What says when the profile draws, and how.
        let draws = draws_first | joined | every_holder | turns;
        // The two marks a pair's decision alone reads.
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

    /// A profile whose requests take their list's own turn first.
    const fn turns(self) -> bool {
        self.0 & Self::TURNS != 0
    }

    /// A profile that draws for every request, holds no scope and leaves no
    /// placement to an assignment: the draw's mark alone of the four.
    const fn draws_plainly(self) -> bool {
        let asked = Self::DRAWS_FIRST | Self::JOINED | Self::SCOPED | Self::BY_ASSIGNMENT;
        self.0 & asked == Self::DRAWS_FIRST
    }

    /// A scorer that weighs load against affinity by a gate of its own.
    const fn weighs(self) -> bool {
        self.0 & Self::WEIGHS != 0
    }

    /// A filter that declares the ring need.
    const fn ring_filter(self) -> bool {
        self.0 & Self::RING_FILTER != 0
    }

    /// A scorer that reads the active decision's session-table pins.
    const fn session_affinity(self) -> bool {
        self.0 & Self::SESSION_AFFINITY != 0
    }

    /// Whether no stage asks anything before the profile's run: no scope
    /// to open, no assignment that places, no key that lifts the veto, and
    /// no `session-affinity` scorer.
    const fn asks_nothing_first(self) -> bool {
        self.0 & (Self::SCOPED | Self::BY_ASSIGNMENT | Self::KEYED | Self::SESSION_AFFINITY) == 0
    }

    /// A scope to open, under the key's mark or under none.
    const fn scoped(self) -> bool {
        self.0 & (Self::SCOPED | Self::KEYED_SCOPE) != 0
    }

    /// These marks, with a scope to open where `other` holds one: the word
    /// of a place a second profile may decide for
    /// ([`Engine::with_canary_reads`]).
    const fn with_scope_of(self, other: Self) -> Self {
        if other.scoped() {
            Self(self.0 | Self::SCOPED)
        } else {
            self
        }
    }

    /// A scope to open or an assignment that places: what a shadow's entry
    /// asks ahead of its run, in the one compare that asked for the
    /// assignment alone ([`Engine::shadow`]).
    const fn opens_or_assigns(self) -> bool {
        self.0 & (Self::SCOPED | Self::KEYED_SCOPE | Self::BY_ASSIGNMENT) != 0
    }

    /// A stage that may refuse by a report of leases.
    const fn by_reports(self) -> bool {
        self.0 & Self::BY_REPORTS != 0
    }

    /// These marks with [`Self::by_reports`] of `second`, the marks of a
    /// second profile that may decide in this one's place: a binding's
    /// canary. No other mark of it is taken.
    const fn with_reports_of(self, second: Self) -> Self {
        Self(self.0 | (second.0 & Self::BY_REPORTS))
    }

    /// A scorer that places by the place stated for a key's own text.
    const fn key_place(self) -> bool {
        self.0 & Self::KEY_PLACE != 0
    }

    /// A ring scorer that places by another text than the key's own.
    const fn other_place(self) -> bool {
        self.0 & Self::OTHER_PLACE != 0
    }

    /// Whether a profile of these marks reads a lent ring by another kind
    /// of place than a profile of `live`'s: one of the two places by the
    /// routing value's own text and the other reads the ring by another
    /// text. The place a request states is the live profile's kind, so it
    /// is no place of such a profile. A profile that reads no ring is
    /// apart from none.
    const fn ring_apart(self, live: Self) -> bool {
        let form = Self::KEY_PLACE | Self::OTHER_PLACE;
        let (own, live) = (self.0 & form, live.0 & form);
        own != 0 && live != 0 && own != live
    }

    /// A scope to open with neither the key's mark nor `session-affinity`.
    const fn opens_first(self) -> bool {
        self.0 & (Self::SCOPED | Self::SESSION_AFFINITY) == Self::SCOPED
    }

    /// What may stand ahead of the profile's whole pass in a plain
    /// decision, its marks in one masked read: the draw's three and the
    /// ranks' ([`Self::RANKED`]). Of the draw's, [`Self::DRAWS_FIRST`]
    /// stands alone where the profile draws for every request, and beside
    /// [`Self::JOINED`] where it draws for a request that names rows.
    /// [`Self::EVERY_HOLDER`] stands beside neither, where the profile
    /// draws for such a request within its sample. A
    /// decision asks once, so a profile that neither draws nor ranks pays
    /// the one compare it paid before the third mark, and one that draws
    /// for every request reads `DRAWS_FIRST` alone: it holds no rank mark.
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

    /// What a plain decision asks of the marks in front of the profile's
    /// whole pass, in one masked read: what may stand ahead of it
    /// ([`Self::ahead`]), whether the picker's unit is the engine and
    /// whether the scorer places a request by itself. A profile that asks
    /// none of it pays the one compare it paid for the draw and the ranks.
    const fn first(self) -> u32 {
        let draws = Self::DRAWS_FIRST | Self::JOINED | Self::EVERY_HOLDER;
        self.0 & (draws | Self::RANKED | Self::ENGINES | Self::OWNS)
    }

    const fn by_assignment(self) -> bool {
        self.0 & Self::BY_ASSIGNMENT != 0
    }

    /// The scope the key's arm opens.
    const fn keyed_scope(self) -> bool {
        self.0 & Self::KEYED_SCOPE != 0
    }

    const fn keyed(self) -> bool {
        self.0 & Self::KEYED != 0
    }

    /// The marks of a profile the plain ring alone places by the session key.
    /// A picker that leaves the placement to its rule asks no stage where a
    /// key goes, so its marks stand as they are.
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

/// The crate's own picker that leaves a placement to its binding's sessions
/// rule ([`Picker::by_assignment`]), by name. A profile of the engine's own
/// filters, no scorer and this picker reads of a row what the assignment
/// that places its request reads ([`placed_by`]), and nothing else of it
/// ([`Engine::rows_stand_under`]). A picker of this name is read as the crate's,
/// as the stock stages' names are ([`Engine::new`]).
#[cfg(feature = "in-process")]
const PLACES_BY_ITS_RULE: &str = "manual";

/// The assignment that places a request: a profile whose picker leaves the
/// placement to the rule has no stages to delegate to, and reads the fewest
/// requests in flight under `delegate`.
const fn placed_by(assignment: Assignment, by_assignment: bool) -> Assignment {
    match assignment {
        Assignment::Delegate if by_assignment => Assignment::MinLoad,
        other => other,
    }
}

/// A document with this many bindings that name an id, or fewer, holds
/// no table of its bindings ([`ByModel`]): a request's binding is found
/// by a walk of them ([`Engine::entry`], [`Engine::walked`],
/// [`Engine::shadow`]). A table costs each lookup a question of it, and
/// lets the lookup pass the bindings that name another id: so few leave
/// little to pass. A pattern's binding is read under a table as on a
/// walk, so a document of patterns alone holds none.
const WALKED_ID_BINDINGS: usize = 3;

/// The places of an engine's bindings by the models their patterns ask
/// for ([`Glob`]): the bindings of one id under that id, and the others,
/// a prefix's, a suffix's and every id's, in the document's order. A
/// request's binding is found by it with no read of a binding that names
/// another id ([`Self::find`]). It is made once, at the engine's build.
///
/// The table's keys are the document's alone: a request's id is looked up
/// and never put in. The table's hash is not a keyed one, and no request
/// chooses a key of it.
#[derive(Debug)]
struct ByModel {
    /// By an id, where the places of its bindings stand in `places`.
    ids: FxHashMap<Box<str>, Range<usize>>,
    /// The places of the bindings whose pattern is one id
    /// ([`Glob::Exact`]): an id's together, in the document's order.
    places: Box<[usize]>,
    /// The places of the other bindings, in the document's order: each
    /// one's pattern is a prefix, a suffix or every id.
    patterns: Box<[usize]>,
    /// What each binding asks of a request beside its model and its phase,
    /// in the document's order, under a document that states such a field
    /// ([`Engine::match_requests`]): the table then holds no place, and a
    /// lookup's miss asks the bindings by this list. Empty under every
    /// other document.
    asked: Box<[RequestMatch]>,
    /// The walk of `asked` that answers a miss for a request
    /// ([`Self::taker`]): the one that asks a request's estimated uncached
    /// tokens where a binding asks them, and the one that reads neither of
    /// the estimate's two facts under every other document
    /// ([`Self::walked`]). Chosen once, where the table is made: a miss
    /// calls through this word, as it called the walk by name, and tests
    /// nothing.
    walk: fn(&Self, &[Entry], &RequestFacts<'_>, Phase) -> Option<usize>,
    /// The decode profile of each pair binding where that profile reads
    /// a ring, in the document's order, under a document that states a
    /// request field ([`Engine::match_requests`]): `None` at every other
    /// binding's place. Empty where no pair's decode profile reads a
    /// ring. What answers for a model's place on a lent ring
    /// ([`Engine::asked_ring`]) reads a pair's decode profile by this
    /// list, one test a binding. Under any other such document its walk
    /// asks each binding's own profile alone, behind one test of the
    /// list's length.
    decode_rings: Box<[Option<u16>]>,
    /// Whether a miss answers the question of a model's decode profile by
    /// the first binding that names the model ([`Self::first_decoding`]):
    /// under a document that states a request field, until the engine is
    /// told that two pair bindings name a decode profile each for one
    /// request ([`Engine::decode_by_request`]). That miss tests this one
    /// word where another question's miss tests the list
    /// ([`Self::first_named`]).
    #[cfg(feature = "in-process")]
    decode_by_first: bool,
    /// Whether the engine was told that two pair bindings name a decode
    /// profile each for one request's pair that a canary took
    /// ([`Engine::canary_decode_by_request`]): the question of that
    /// profile is then answered for a model as a question of the model
    /// alone is ([`Engine::canary_decode`]).
    #[cfg(feature = "in-process")]
    canary_decode_by_request: bool,
    /// Each tenant's cap, under a document that asks a request field
    /// ([`Engine::match_requests`]) and states a priority or reads one
    /// ([`Engine::bound_tenants`]): a binding's match reads a request's
    /// band as cut to it ([`Self::walked`]). `None` under every other
    /// document.
    #[cfg(feature = "in-process")]
    bands: Option<Arc<TenantBands>>,
}

impl ByModel {
    /// The table of `bindings`, where more of them name an id than a walk
    /// is asked to pass ([`WALKED_ID_BINDINGS`]). The count reads the
    /// bindings up to the first that names an id past that number, and no
    /// further.
    fn of(bindings: &[Entry]) -> Option<Box<Self>> {
        let names_an_id = |entry: &&Entry| matches!(entry.glob, Glob::Exact);
        let past = bindings.iter().filter(names_an_id).nth(WALKED_ID_BINDINGS);
        past.map(|_| Box::new(Self::over(bindings)))
    }

    /// The table of `bindings`, whatever their count.
    fn over(bindings: &[Entry]) -> Self {
        let places = bindings.iter().enumerate();
        let (ids, patterns): (Vec<_>, Vec<_>) =
            places.partition(|(_, entry)| matches!(entry.glob, Glob::Exact));
        // An id's bindings together, in the document's order: the sort
        // keeps the order of the bindings of one id.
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

    /// The place of the first of `bindings` that matches a request of
    /// `model` at `phase`, in the document's order: `bindings` are the
    /// ones this table was made over. No binding of another id can match.
    /// So the bindings read are the ones that name `model` whole and the
    /// patterns', by turns in the document's order, up to the first that
    /// matches: each is a binding the walk reads too, in the walk's order.
    ///
    /// Where the table holds no binding that matches, the answer is a
    /// miss's ([`Self::unasked`]): `None` under a document whose table
    /// holds every binding.
    fn find(&self, bindings: &[Entry], model: &str, phase: Phase) -> Option<usize> {
        self.find_or(bindings, model, phase, || {
            self.unasked(bindings, model, phase)
        })
    }

    /// [`Self::find`] with the answer of a miss stated by its caller: a
    /// question asked of a model alone and a request's are answered apart
    /// where the document states a request field. `miss` is called where
    /// the table holds no binding that matches, and nowhere else.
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
            // The next place in the document's order: the id's own next
            // binding where it stands ahead of the next pattern's.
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
            // The id matches the model. Ask whether the plan has a
            // profile for this phase.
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

    /// The binding [`Self::find`] answers the place of. It stands out of
    /// line: the engine's lookup under a document it walks then holds the
    /// walk alone ([`Engine::entry`]).
    #[inline(never)]
    fn entry<'a>(&self, bindings: &'a [Entry], model: &str, phase: Phase) -> Option<&'a Entry> {
        let at = self.find(bindings, model, phase)?;
        bindings.get(at)
    }
}

/// What answers, behind a document that does not stand whole, a decision
/// that asks whether its rows may be written with no read of a worker
/// object ([`Engine::rows_stand_under`]).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ByBinding {
    /// Nothing does: no pair binding of the document stands. Also where
    /// the document stands whole, and its own word answers.
    None,
    /// Every pair binding of the document stands for a pair: a pair
    /// rests with no lookup, whichever binding it resolves to, and a pair
    /// no pair binding takes is declined ahead of every stage. A request
    /// the encode side lays its pass for asks its binding.
    Pairs,
    /// The pair bindings of the document differ: the binding of the
    /// request's model answers ([`Entry::stands`]).
    Asked,
}

/// What a model answers for the hold of its single requests that state a
/// route's rule ([`Engine::turns_for`]).
#[cfg(feature = "in-process")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HeldAhead {
    /// No such request is held: no profile that may decide the model's
    /// requests holds one, or no binding takes them.
    No,
    /// Each is held to the workers its rule takes, with whether every
    /// profile that may decide it picks by the crate's own rotation.
    Yes(bool),
    /// The request answers: no one binding takes the model's every
    /// request, under a document that asks a request a fact
    /// ([`Engine::turns_by`]).
    ByRequest,
}

/// Whether rows read by these profiles and placed by these assignments may
/// be written with no read of a worker object: each profile's own word
/// (`reads_no_count`, by position: the engine's own filters, and no scorer
/// under a picker that reads no count, or one scorer that reads none, the
/// hash ring with no load bound or `bucket`, under the picker of the best
/// score on no encode side) and no assignment that places by one
/// ([`placed_by`]). The one predicate of rest, asked in two scopes: of
/// every profile and every binding's placing for the document's word, and
/// of a binding's own profiles and its own placing for the binding's
/// ([`Engine::rows_stand_under`]).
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
    /// The profile a binding of the single plan is asked its place's
    /// holders by ([`Engine::holders`]), by position: the binding's own, or
    /// its canary's where that profile alone reads who holds a prompt
    /// (`Canary::holds_alone`). Written when the engine is built, so the
    /// question reads one word of the binding and asks nothing of a canary.
    /// No pair's side is asked by it.
    holders_by: u16,
    /// The binding's place in this generation, where it names a shadow
    /// for a side of its pair ([`ShadowRows::Sides`]), and none for every
    /// other binding. Written once when the engine is built. A pair's
    /// decision keeps it for its sides' shadows ([`Scratch::found`]), so
    /// that one read of the scratch says whether any is due
    /// (`Scratch::sides_shadowed`): no other decision reads it.
    sides: Option<u32>,
    /// What the binding's model pattern asks ([`Binding::pattern`]), read
    /// once when the engine is built.
    glob: Glob,
    /// The phases the binding's plan has a profile for
    /// ([`Binding::covers`]), a bit each by the phase's slot ([`slot`]).
    /// Written once when the engine is built: a lookup's cover test is
    /// one load and one test of this byte ([`Self::covers`]).
    covered: u8,
    /// The assignment that places a request of the binding ([`placed_by`]):
    /// the rule's own, or `delegate` where no rule stands, as the binding's
    /// profile reads it under the single plan. Written once when the engine
    /// is built, so no decision asks and the binding keeps the rule as
    /// declared.
    placing: Assignment,
    /// What a decision of the binding does when the overload veto leaves it
    /// no worker ([`AllVetoed`]): the document's word, or the default. A
    /// decision copies it into its set ([`Set`]), and the filter half reads
    /// it where a hard filter left nobody and nowhere else.
    vetoed: AllVetoed,
    /// Whether a side of the binding's pair may be placed by its sessions
    /// rule or by the assignment a picker leaves the placement to
    /// ([`Engine::places_side`]): a rule stands, or a side's picker is such
    /// a picker. Written once when the engine is built, and read by a
    /// pair's decision alone. A pair under no rule whose pickers pick
    /// tests this one byte a decision and runs its two profiles as it did.
    sides_placed: bool,
    /// How each side of the binding's pair may be asked by its draw
    /// ([`Engine::pair_drawn_for`]): by none, unless the plan pairs and each
    /// side's profile draws first, asks nothing ahead of its draw and keeps
    /// a row by the engine's one folded test of it. Then each is a pick of
    /// two, or each is a picker whose draw is its pass's
    /// ([`draws_its_pass`]) under a binding whose own pair may rest
    /// ([`Self::stands`]): the byte says which, and so the kind of decision
    /// the pair is asked in. Written once when the engine is built: a
    /// pair's decision reads this one byte and then asks of its request
    /// and its two lists alone.
    #[cfg(feature = "in-process")]
    pair_drawn: DrawnPair,
    /// Whether a request of the binding may name the profile that decides
    /// it ([`Engine::allow_override`]). What the engine says a decision
    /// of the binding reads then holds every profile's needs.
    override_allowed: bool,
    /// The label selectors the binding holds its workers to, a bit each
    /// ([`Engine::hold_to_labels`]): zero where it lists none. No decision
    /// narrows by it: the host of a labelled binding's request holds the
    /// request to the rows that meet it, ahead of every entry, and a
    /// debug build checks that it did.
    labels: u64,
    /// Whether the rows of a decision under the binding may be written
    /// with no read of a worker object ([`Engine::rows_stand_under`]): the
    /// predicate of rest ([`rest_under`]) over everything such a decision
    /// can run. First of a pair's decision: the binding's profile and its
    /// decode profile, the shadow each names, and the assignment that
    /// places its sides, by the binding's own rule and its own pickers.
    /// Then of a request the encode side lays its pass for: the `epd`
    /// plan's encode profile too.
    /// A plugin's stage and a host's own are taken as reading a count, by
    /// the profile's word. The rule's cap of a key's requests is the
    /// document's need, and holds every binding
    /// ([`Engine::rows_stand_under`]).
    ///
    /// A canary's profile decides a share of the requests of a binding of
    /// the single plan ([`Engine::decides_a_share`]), whose word no
    /// decision asks. A pair's canary names a profile a side, and each
    /// joins this word where the validator names it
    /// ([`Engine::decides_a_pairs_share`]): the one it names for an encode
    /// side joins the second word alone, by the encode side's rule. A
    /// request that
    /// names its own profile ([`Engine::allow_override`]) asks this word
    /// of no binding of this engine: the binding's words say nothing of a
    /// profile it does not name. Such a request, a pair's among them, is
    /// decided under the document held for that name. That document's
    /// binding names the profile, on both sides of a pair, and its own
    /// engine holds that binding's words: this one
    /// ([`Engine::rows_stand`]) and the word of a pair's draws
    /// ([`Engine::pair_drawn_for`]).
    ///
    /// Written once when the engine is built. A binding of the single
    /// plan holds the word of its one profile and its shadow, which no
    /// decision asks: a single request's rows are written by its own
    /// road.
    #[cfg(feature = "in-process")]
    stands: [bool; 2],
    /// The binding's canary, where its document names one this build
    /// decides ([`Engine::decides_a_share`]). No decision of the binding's
    /// own profile reads it.
    canary: Option<Canary>,
}

/// The sides of a pair that run under the pair's binding whatever binding
/// covers their phase first: the decode side of every pair, and the encode
/// side of an `epd` pair. The prefill side is the lookup's own.
const PAIR_SIDES: [Phase; 2] = [Phase::Decode, Phase::Encode];

/// Every phase, in the order [`Engine::phase_needs`] keeps them.
const PHASES: [Phase; 4] = [Phase::Single, Phase::Prefill, Phase::Decode, Phase::Encode];

/// A phase's slot in [`Engine::phase_needs`] (and in a plugin's open
/// decisions, one per side of a pair): total, so no read falls back to
/// another phase's; [`PHASES`] lists the phases in this order.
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
    /// Whether a request of `model` in `phase` resolves to the binding,
    /// where no binding in front of it matches: its pattern covers the
    /// model, and its plan has a profile for the phase.
    #[inline(always)]
    fn takes(&self, model: &str, phase: Phase) -> bool {
        // One id is the commonest pattern: asked first, by a plain branch.
        let named = if matches!(self.glob, Glob::Exact) {
            self.binding.model == model
        } else {
            self.glob.covers(&self.binding.model, model)
        };
        named && self.covers(phase)
    }

    /// Whether the binding's plan has a profile for a request of `phase`
    /// ([`Binding::covers`]), by the byte that the build kept: one load
    /// and one test.
    #[inline(always)]
    fn covers(&self, phase: Phase) -> bool {
        self.covered & (1 << slot(phase)) != 0
    }
}

/// What a binding's sessions rule reads for a decision of `phase` beyond
/// its profile's stages: the key under the view's headers, and the per-key
/// counts its assignment and cap compare. It is the validator's summary,
/// per binding. Nothing for the encode side of the `epd` plan: there a rule
/// places the pair's two sides and no item, which goes by its side's
/// policy. A single binding's rule places a request of every phase,
/// an encode request among them.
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

/// The shortest sweep interval among the bindings' sessions rules, the
/// session table's cadence; `0` when no rule sweeps.
fn shortest_sweep(bindings: &[Binding]) -> u64 {
    bindings
        .iter()
        .filter_map(|b| b.sessions.as_ref())
        .map(|rule| rule.sweep_micros)
        .filter(|sweep| *sweep > 0)
        .min()
        .unwrap_or(0)
}

/// The shards of the session table of an engine of `bindings`
/// ([`SessionTable::with_shards`]): four a core of the host where a binding
/// has a sessions rule, since every keyed decision takes its key's shard's
/// mutex, and one where no rule looks a key up.
fn session_shards(bindings: &[Binding]) -> usize {
    if bindings.iter().any(|binding| binding.sessions.is_some()) {
        sticky_sessions::shards_for_this_host()
    } else {
        1
    }
}

/// How long a worker that left keeps its pins in the session table
/// ([`SessionTable::left`]): the longest TTL among the bindings' sessions
/// rules, a rule with none counting as [`ABSENT_WORKER_PIN_TTL_MICROS`], which
/// is the time too where no binding has a rule.
///
/// [`ABSENT_WORKER_PIN_TTL_MICROS`]: crate::engine::sticky_sessions::ABSENT_WORKER_PIN_TTL_MICROS
fn absence(bindings: &[Binding]) -> u64 {
    let stated = sticky_sessions::ABSENT_WORKER_PIN_TTL_MICROS;
    let rules = bindings.iter().filter_map(|b| b.sessions.as_ref());
    let longest = rules.map(|rule| rule.ttl_micros.unwrap_or(stated));
    longest.max().unwrap_or(stated)
}

/// The stages a sessions rule places a key by when its binding's profile does
/// not decide (every assignment but `delegate`).
#[derive(Debug, Default)]
struct AssignmentStages {
    random: Random,
    least_requests: LeastRequests,
    fewest_sessions: FewestSessions,
    best: Best,
}

/// Whether the request carries a column of its own or names rows. A pair
/// reads neither: its columns ride its two pools ([`PairPools`]), and
/// either on the request names neither pool.
fn carries_a_column(facts: &RequestFacts<'_>) -> bool {
    !facts.affinity.is_empty() || facts.named.is_some()
}

/// What reads the rows a decode's number counts where its host counts it
/// over more places than the side may take ([`Constraints::counted`]): the
/// side's list, and the classes its chosen prefill pairs with. The places
/// themselves stand in the pass's buffers (`Scratch::count_among`).
type Counted<'a> = (&'a [Candidate], &'a [u32]);

/// The one row `number` reaches among `kept`, left as the set's one row:
/// `false`, and no row, where it reaches none. Under `counted` the number
/// counts the rows at `places`, the counted places, that the side's
/// classes keep, in the list's order, and reaches a row only where it is
/// one of `kept`, which ascend: a place the side may not take names no
/// row. Under no such word `places` are not read: they are those of an
/// earlier decision. Cold and out of line: a side that states no number
/// runs one test of the word.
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
            // The door that says the word wrote the places for this
            // decision, with every place of the side among them.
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

/// Whether a pair's decode side states a number beside no places
/// ([`Constraints::target_worker`]): the number counts the places a host
/// states, so such a decision is declined under `target-worker`.
const fn counts_no_place(decode_cx: &Constraints<'_>) -> bool {
    decode_cx.target_worker.is_some() && decode_cx.places.is_none()
}

/// The decline of a decision whose decode side states a number beside no
/// places ([`counts_no_place`]), under `profile`. The decode's entry
/// names the profile it resolved. The pair's entry declines ahead of its
/// binding's lookup and names none: it hands on the profile of its bare
/// trace ([`Trace::profile`]). Cold and out of line, as
/// [`rows_not_written`] is: an entry's path past the refusal keeps its
/// weight.
#[cold]
#[inline(never)]
fn number_not_counted(bare: Trace, profile: u16) -> Decision {
    let trace = Trace { profile, ..bare };
    shed(ShedReason::PolicyDeclined, TARGET_WORKER, trace)
}

/// What a pair answers where its request names its decode by a number
/// ([`Constraints::target_worker`]) and the decode side's run named no
/// worker. Its shed for want of that worker, with no endpoint or for a
/// worker over its thresholds, takes the target's name: the request has
/// the one decode. Any other answer stands as it is. Cold and out of
/// line: a decode side that picks runs none of it.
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

/// The decline of a decision whose rows were not written for the plugin
/// they are shown to, under the profile that declines. Cold and out of
/// line: an entry's path past the refusal keeps its weight, and the passes
/// it calls stay inlined. Built in place, the refusal cost a pair decision
/// under no mask 26 instructions.
#[cold]
#[inline(never)]
fn rows_not_written(bare: Trace, profile: u16) -> Decision {
    let trace = Trace { profile, ..bare };
    shed(ShedReason::PolicyDeclined, WRITTEN_ROWS, trace)
}

/// Whether a column its host hands stands for `pool`: empty, or one entry a
/// candidate, in the candidates' order. Asked once where a decision takes
/// its inputs and never at a read. A column of any other length was filled
/// for another pool: nothing held is a real answer of an affinity column (a
/// cold worker), and nothing stated is one of what an encoder states for a
/// demand, so reading such a column as zeros would turn a host's mistake
/// into a routing change no case sees.
///
/// An empty column is of another kind and is taken, under a profile that
/// declared the need as under one that did not: it is the host's word that
/// it holds nothing for any candidate. The engine checks the column's shape,
/// never its presence.
fn column_fits<T>(column: &[T], pool: &[Candidate]) -> bool {
    column.is_empty() || column.len() == pool.len()
}

/// A debug build asserts that the rows a host named in the column's place
/// ([`AffinityRows`]) stand for `pool`, once where a
/// decision takes its inputs: both lists ascending and under the pool's
/// size, beside an empty column, and no mean in flight, which is the
/// engine's to set behind a draw. A list out of order hides a holder from
/// the stages' search, a column beside the rows is read in their place,
/// and a mean the host wrote is read for the mean of the rows wherever
/// the pool is read whole. A release build does not check what the host
/// derived: the test would ride every decision, a keyed one among them.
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

/// A debug build asserts that every row's `position` is its index in `pool`,
/// once where a decision takes its inputs. A row is found by where it stands
/// in the pool the decision was given, and the readers that still take a
/// row's position for its index (the plugin's filter adapter, the pair
/// plan's lookup of a chosen prefill and its row-by-row filter passes) would
/// answer for another row. The assertion leaves with the last of those
/// readers.
fn debug_assert_indexed(pool: &[Candidate]) {
    debug_assert!(
        pool.iter()
            .zip(0u32..)
            .all(|(row, index)| row.position == index),
        "a row's position is its index in the pool the decision was given"
    );
}

/// A debug build's check of the signal cells a decision was handed: the
/// cells of the pool's rows, the document's signals a row. A release build
/// tests nothing before the stages run, so a decision that reads no signal
/// pays nothing for the cells: a read outside them answers no value.
fn debug_assert_cells(cells: Option<&SignalCells>, pool: &[Candidate]) {
    debug_assert!(
        cells.is_none_or(|cells| cells.fits(pool.len())),
        "the signal cells are those of the rows the decision was given"
    );
}

/// The test the standing pass of one decision's profile asks of a row
/// ([`Engine::keeps_for`]): the profile's filters, the request's facts and
/// the host's constraints, held for the decision's time.
pub(crate) struct RowTest<'a> {
    /// The filters as one test, as this decision asks them; `None` where
    /// the build did not fold them.
    tests: Option<RowTests>,
    /// A veto of the host stands, and the folded health test asks its mask.
    masked: bool,
    planned: Planned<'a>,
    facts: &'a RequestFacts<'a>,
    cx: &'a Constraints<'a>,
}

impl RowTest<'_> {
    /// Whether every filter of the profile keeps `row`: such a row the
    /// pass keeps. A row a soft filter alone refuses the pass keeps too,
    /// where that filter steps aside ([`Self::keeps_hard`]). In its
    /// caller's loop: the folded test is a few bits of the row.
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

    /// Whether the profile's hard filters keep `row`: [`Self::keeps`] less
    /// the soft filters. The staged pass lets a soft filter step aside
    /// where it would leave no row ([`filter`]), and that filter then drops
    /// none. So a row the hard filters keep stays where every soft filter
    /// that refuses it steps aside. Whether one steps aside is a word on
    /// every row the pass is run over: none does where one of those rows
    /// passes [`Self::keeps`].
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

    /// The test a call a filter, for a profile the build did not fold.
    /// Out of line: a folded profile's loop holds none of it.
    #[inline(never)]
    fn each(&self, row: &Candidate) -> bool {
        let mut filters = self.planned.filters.iter();
        filters.all(|filter| filter.keep(self.facts, row, self.cx))
    }
}

impl Engine {
    /// The engine of `profiles` under `bindings`. `needs` is what no stage
    /// declares: a sessions rule's counts and the view's list of headers.
    /// Every profile's stages are folded in here, so the summary
    /// ([`Self::needs`]) holds a stage's needs however the engine was built.
    /// A binding built in code can shadow with a separate profile without
    /// a decision scope under the single plan. An engine holds at most
    /// 65,535 profiles: the position past them marks a decision made ahead
    /// of every profile ([`Trace::NO_PROFILE`]).
    ///
    /// The stages are taken as handed: no name is checked here. A host that
    /// builds its engine in code keeps its stages off the names the engine
    /// refuses under ([`refuses_under`](crate::engine::refuses_under)) and
    /// off the stock stages' names, which the engine reads as its own. A
    /// document's validation holds what a stage answers at its build to
    /// both.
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
        // Each profile's needs, asked of its stages once: the summary and
        // the phase answers below fold them.
        let profile_needs: Vec<Needs> = profiles.iter().map(Profile::needs).collect();
        let needs = profile_needs.iter().fold(needs, |all, &own| all.or(own));
        let orders: Vec<Order> = profiles.iter().map(Order::of).collect();
        let marks: Vec<Marks> = profiles
            .iter()
            .zip(&orders)
            .map(|(profile, &order)| Marks::of(profile, order))
            .collect();
        // The stages say it themselves: a name can be answered by a
        // host's stage that reads a request. A filter is held by the test
        // of a place's filters, where the table is read.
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
        // Per phase, the bindings that cover it in the spec's order; a
        // binding behind a catch-all model glob decides no request of the
        // phase and adds nothing (the gateway's own document binds every
        // model's pair phases before its catch-all for the regular ones).
        let mut phase_needs = [Needs::default(); PHASES.len()];
        let mut keyed = [false; PHASES.len()];
        // Whether this walk meets a binding of the prefill phase, and
        // whether each one it meets reads who holds a prompt by its own
        // profile ([`Self::states_prefill`]). The walk ends at the first
        // binding that names every model, so a model's first binding of
        // the phase is one of them, whatever fact of a request a binding
        // asks beside its model. Under a document that states a request
        // field a binding behind that one can decide a request: the word
        // says nothing of it. It stands for the model's lookup alone,
        // which under it answers by the model's first binding. Where the
        // walk ends at a binding that names every model, every model has
        // such a binding, and the word answers as the lookup for every
        // model (`every_prefill_reads_holders`).
        #[cfg(feature = "in-process")]
        let (mut a_prefill, mut every_prefill, mut prefills_read) = (false, false, true);
        for phase in PHASES {
            for binding in bindings.iter().filter(|b| b.covers(phase)) {
                let index = profile_index(binding, phase).map(usize::from);
                #[cfg(feature = "in-process")]
                if phase == Phase::Prefill {
                    let own = index.and_then(|i| profile_needs.get(i));
                    a_prefill = true;
                    // Left true where the walk's last binding of the phase
                    // names every model.
                    every_prefill = binding.model == "*";
                    prefills_read &= own.is_some_and(|needs| needs.affinity);
                }
                if let Some(&own) = index.and_then(|i| profile_needs.get(i)) {
                    let shadow = shadow_index(binding, phase)
                        .and_then(|i| profile_needs.get(usize::from(i)))
                        .copied()
                        .unwrap_or_default();
                    // A rule that pins a key, or a profile whose one scorer
                    // places a keyed request by itself on a ring: what a
                    // keyed decision answers for. A ring stage that reads
                    // the pool whole, as under a bounded-load rule, leaves
                    // its phase to the one test.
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
        // A pair's decode side, and an `epd` pair's encode side, are decided
        // by the binding the prefill lookup resolves to
        // ([`Self::decide_pair`], [`Self::decide_encode_pair`]), not by the
        // first binding that covers the side's phase: each side's slot also
        // carries that side's profile of every pair binding a prefill
        // lookup can reach. A `pd-pair` binding names no encode side.
        for binding in bindings.iter().filter(|b| b.covers(Phase::Prefill)) {
            if matches!(binding.plan, Plan::PdPair | Plan::Epd { .. }) {
                for side in PAIR_SIDES {
                    if let Some(&own) =
                        profile_index(binding, side).and_then(|i| profile_needs.get(usize::from(i)))
                    {
                        // The side's shadow reads what its profile needs,
                        // beside the live one. An encode side names none.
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
        // A single request's draw of two rows is asked under `DRAW_FROM`
        // rows only in a document whose every profile draws two: beside
        // another profile the least floor would resolve that profile's
        // request twice over a small pool, once to be told its own floor
        // and once in the whole pass. And only where every profile keeps
        // a row by the folded test: a filter the engine does not fold may
        // refuse a row of a list that stands, and behind a refused row
        // the draw is not the pass's pick. A prefill and decode pair
        // keeps one floor in any document (`WRITTEN_PAIR_FROM`): its
        // question resolves its own binding, whose byte holds that test.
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
        // No profile's until the builder that made the pickers says whose
        // they are ([`Self::made_by_a_catalog`]): a picker handed in here
        // may be a host's, whatever name it answers.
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
        // A scorer that orders no single request's rows holds none by a
        // figure over them, whatever it says of its order.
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
        // A side of a pair is read by its own phase: a scorer that orders
        // no prefill's rows holds no pair by a figure over them. Nor does
        // one under a picker that draws two rows: the scorers are handed
        // the two rows drawn and no other, and holding such a pair would
        // ask the rule of every worker where its draws ask it of the pick.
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
        // A sessions rule that places a new key by a count scores the rows
        // itself, beside every profile ([`Self::place`]). The `manual`
        // picker leaves its placement to the rule, and reads what the
        // assignment that places its request reads ([`placed_by`]): no
        // count under a random one, the requests in flight under
        // `delegate` and under no rule. One such profile holds every
        // binding of its document to that reading: a picker of any name
        // that says it places by the assignment, a host's own too.
        #[cfg(feature = "in-process")]
        let by_rule = |profile: &Profile| {
            profile.picker.by_assignment() && profile.picker.name() == PLACES_BY_ITS_RULE
        };
        #[cfg(feature = "in-process")]
        let ruled = profiles
            .iter()
            .any(|profile| profile.picker.by_assignment());
        // Each profile's own word: the engine's filters, and no scorer
        // under a picker that reads no count or leaves its placement to
        // the rule, or one scorer that reads no count under the picker
        // that takes the best score: the hash ring with no load bound, or
        // `bucket`. The ring orders the rows by their ids. `bucket` leads
        // a prefill by its own book of booked tokens and reads a row's id
        // and place. That picker draws among equal scores. None reads a
        // count. Not so where a binding runs the ring's profile as its
        // encode side: an encode request's pass holds a key to the
        // encoders under a load bound of its own where an encoder takes a
        // prepared input, and that bound reads their requests in flight.
        // The word says no for a `bucket` profile on an encode side too:
        // a profile of one scorer rests on a pair's sides and under a
        // single request alone. The document stands whole where every
        // profile says yes. A binding answers for the profiles its own
        // decision runs, below. A canary's encode profile is named behind
        // this build and held to the encode side's rule there
        // ([`Self::decides_a_pairs_share`]).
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
        // A pair's side under a profile whose draw is its pass's, by its
        // picker's own word. A binding asks it so where its own pair may
        // rest, below: such a draw is asked in a decision whose records
        // rest alone, where it writes its rows at rest.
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
        // The engine's own: the session table follows a dispatch, and at a
        // release takes back the claim of a decision its commit refused or
        // of a late decision, where a binding names a sessions rule. At an
        // issue the engine does nothing but tell its stages: the record of
        // dispatched prefixes is its host's to write, where the host decides.
        let own = if bindings.iter().any(|binding| binding.sessions.is_some()) {
            EventSet::NONE
                .with(EventKind::Dispatched)
                .with(EventKind::Released)
        } else {
            EventSet::NONE
        };
        // Each scorer and picker is asked once what it takes, a profile's
        // picker ahead of its scorers. Its answer is in the document's,
        // and lists it under each word of a lease it names: a profile's
        // scorers ahead of its picker, the order the words are told in.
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
            // A binding's word is of the whole list: whether a live
            // profile reads the record beside it. A pair's binding has
            // the word of its sides.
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
                // A shadow profile that shows its rows to a plugin is
                // asked under a word of its own: its host reads the word
                // it reads for every shadow, and no mark beside it.
                let shadow = binding.single_shadow().map(usize::from);
                let shown = shadow.and_then(|shadow| marks.get(shadow));
                word.shown_where(shown.is_some_and(|marks| marks.scoped()))
            });
            shadow_rows = rows.collect();
        }
        // A picker that leaves the placement to its rule has no stages to
        // delegate to: the assignment that places is written beside each
        // binding here, once, so no decision asks. The binding itself keeps
        // the rule as the spec declared it.
        #[cfg(feature = "in-process")]
        let mut pairs_drawn_in = [false; 2];
        #[cfg(feature = "in-process")]
        let mut some_stand = [false; 2];
        #[cfg(feature = "in-process")]
        let mut every_pair = true;
        // A sessions rule is an override where it stands over a picker that
        // picks by itself. One word for the document: some binding states a
        // rule, and some profile's picker does not leave its placement to
        // one, whichever binding or canary runs that profile.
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
                    // Bindings built in code must keep the same isolation
                    // as bindings built from a document. A single's shadow
                    // may show its rows to a plugin: its scope is opened
                    // for its run ([`Self::shadow`]).
                    let placing = binding.single_shadow().and_then(|i| {
                        let i = usize::from(i);
                        let marks = marks.get(i)?;
                        (!live[i]).then(|| placed_by(declared, marks.by_assignment()))
                    });
                    shadow_rules.push((placing, AllVetoed::default()));
                }
                // A side of a pair is placed by the rule, or by the
                // assignment where its picker leaves the placement to one.
                let assigned = |profile: u16| {
                    marks
                        .get(usize::from(profile))
                        .is_some_and(|marks| marks.by_assignment())
                };
                let sides_placed = binding.sessions.is_some()
                    || assigned(binding.profile)
                    || binding.decode_profile.is_some_and(assigned);
                // A side its rule leaves out is its profile's alone, and a
                // picker that leaves the placement to the rule has no
                // stages to place it by. A document's check refuses that
                // binding. One built in code stops a debug build here.
                debug_assert!(
                    binding.sessions.is_none_or(|rule| {
                        let decode = binding.decode_profile.unwrap_or(binding.profile);
                        (rule.sides.covers(false) || !assigned(binding.profile))
                            && (rule.sides.covers(true) || !assigned(decode))
                    }),
                    "a picker that places by the sessions rule on a side the rule's sides leave out"
                );
                // The binding's own word of its rows: the profiles a
                // decision of its pair runs, live and shadow, read no
                // count, and its sides are placed by none. A side placed
                // by an assignment reads what the assignment reads
                // ([`placed_by`]), by the side's own picker.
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
                // Each side of a pair may be asked by its draw where its
                // profile draws first, asks nothing ahead of the draw and
                // folds its filters into one test: under a pick of two, or
                // under a picker whose draw is its pass's where the
                // binding's own pair may rest. That word reads no count on
                // either side, so no binding mixes the two kinds.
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
                    // A pair's decision and an encode request's alone ask
                    // a binding its word: one of the single plan answers
                    // neither.
                    if matches!(binding.plan, Plan::PdPair | Plan::Epd { .. }) {
                        some_stand = [some_stand[0] | stands[0], some_stand[1] | stands[1]];
                        every_pair &= stands[0];
                    }
                }
                // The rows' word of this binding was written above: a pair
                // binding that names a side's shadow is kept its place.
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
            // Under a document that stands whole every binding does: no
            // decision asks one. Nor under one no binding of which stands.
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
            explain_sample: 0,
            #[cfg(feature = "follower")]
            host_holds: false,
            #[cfg(feature = "in-process")]
            asks_ring_by_request: false,
            max_report_age_ms: None,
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
            heard_since: Vec::new(),
            #[cfg(feature = "in-process")]
            stage_table: None,
            #[cfg(feature = "in-process")]
            front_rows: RowWords::said(needs.active_sessions, true),
            hears,
            stages_hear,
        }
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Takes over what the standing engine's counts of sends hold. A
    /// count takes the rows' entries of the standing count under the same
    /// two settings, whichever profiles read that one, and the two
    /// engines share those entries from here on: a decision still running
    /// under the standing engine reads the sends a later one counts. A
    /// count under two settings that no standing count has shares none: a
    /// standing count has let go what its own settings ended. It takes a
    /// copy of the sends that stand, of each rank those of the standing
    /// count that holds the most there, each at its instant and its size
    /// and a folded send in its fold, and its own reads let go what its
    /// own settings end. The engine records a send in every count, and a
    /// count lets go by time: a send at its own instant, a folded one
    /// with its fold. The fullest is the count that holds the most at its
    /// own read, and no more is said of it: it can lack a send another
    /// count still holds. One an earlier copy missed, one a rank with
    /// 49,152 folded sends let go, or one it let go where a count under
    /// other settings keeps it, alone or in a fold. A count starts empty
    /// where no count stands.
    ///
    /// Three limits stand for a count that takes a copy. A send every
    /// standing count has let go is gone for it too, though its own
    /// settings would count it still. It shares no entry with the
    /// standing engine: a decision still running there reads none of the
    /// sends the later engine counts in it. And a send told to the
    /// standing engine behind the copy's read of its rank is in no copy.
    /// A thread that read the standing engine ahead of the swap may tell
    /// it one: neither
    /// [`MemoryStore::apply`](crate::store::MemoryStore::apply) nor the
    /// apply of an engine in its host's process holds a lock that a word
    /// of a lease takes. The standing counts' rows of a rank are read one
    /// after another, so a send told between two of those reads is in the
    /// copy only where the longest read holds it. A count lacks a send
    /// its copy missed for that send's life: where that count holds the
    /// most at a later call, the copy made there lacks the send too,
    /// though another standing count holds it.
    ///
    /// [`MemoryStore::apply`](crate::store::MemoryStore::apply) has it
    /// called under its workers lock and its load lock, where the
    /// generation is put in place of the standing one and before the
    /// store shows it: a copy takes as long as the sends it copies, and a
    /// taker of either lock waits for it. A host with a store of its own
    /// calls it where it swaps engines, before this engine takes a
    /// decision or a dispatch: what this engine's counts held until then
    /// is let go. A rank a standing count first hears of behind this call
    /// is entered in the standing count alone. A copy reads every
    /// standing count's row of a rank and takes the longest read. It
    /// holds one standing row's locks at a time, for the read of its
    /// sends: a send to that row and a release from it wait meanwhile.
    ///
    /// The apply of an engine in its host's process keeps first
    /// (`Engine::keep_from`): a count under the settings of a standing
    /// count is that count itself, and takes nothing over here. So is a
    /// load limit's count that went on with a standing count under another
    /// report delay. A count of this engine under that standing count's
    /// settings shares none of its rows then, and takes a copy. A count
    /// that takes a copy there takes it once more as the apply's last step,
    /// under a document whose admission states a load limit: what the
    /// standing engine was told between the two is in the copy then, and
    /// the rate limits above stand for a word told behind that step. One
    /// copy is taken once: a load limit's count takes a copy of the count
    /// its load limit read where a second load limit's count holds that
    /// one, with its ended sends. That count hands the copy each word the
    /// standing engine tells it from the copy's read on, a rank's first
    /// send too (`DispatchCredit::copy_told`).
    pub fn succeed(&self, standing: &Engine) {
        self.succeed_counts(standing);
        #[cfg(feature = "in-process")]
        if let (Some(own), Some(stood)) = (&self.admitted, &standing.admitted) {
            own.succeed(stood);
        }
        // The admissions' own counts, where the standing engine holds
        // no admission too: each takes its ends from here.
        #[cfg(feature = "in-process")]
        self.succeed_untold(standing);
    }

    /// The counts' part of [`Self::succeed`]: each count of this engine
    /// takes over what the standing counts hold, by that call's rule,
    /// and then its ends (`Self::ends_behind`). A push runs it twice:
    /// where that call stands, and once more as its last step
    /// (`Engine::succeed_again`). A second run reads the standing
    /// counts as they stand then: a map is taken again, a copy is made
    /// again, and what this engine's count held between the two is let
    /// go. A copy that is told on is laid once (`Self::copy_before`).
    /// A count this engine kept takes nothing over at either run:
    /// behind a keep, each count that goes on with a standing one
    /// (`Engine::keep_from`).
    pub(crate) fn succeed_counts(&self, standing: &Engine) {
        let prior = &standing.sent_credits;
        // Beside each standing count, the count that took a copy of it
        // last at this run and is told its later words.
        #[cfg(feature = "in-process")]
        let mut told = vec![None; prior.len()];
        for credit in &self.sent_credits {
            // A count this engine kept is the standing one itself, under
            // whatever settings either document reads it. Any other is
            // its build's own, and finds the standing count that is read
            // under its settings.
            let same = |count: &Arc<DispatchCredit>, at: &usize| Arc::ptr_eq(count, &prior[*at]);
            let kept = |at: &usize| same(credit, at);
            // A standing count that this engine goes on with in another
            // place is read there under another delay: this count shares
            // none of its rows, and takes a copy.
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

    /// What a count of this engine that finds no standing count takes
    /// over ([`Self::succeed_counts`]), and the generation it takes
    /// ends on from where it takes them on.
    ///
    /// A load limit's count whose load limit read a standing count under no
    /// time limit that counts each send whole takes a copy of that one, and
    /// is told each word that the standing engine tells it from here on
    /// ([`DispatchCredit::copy_told`]). That count stays with a second load
    /// limit, whose settings stand or which went on with it
    /// ([`Self::lines_first`], [`Self::keep_left`]). So of two load limits
    /// on one count, the load limit whose delay changed reads on, and
    /// misses no word of a thread that still speaks to the standing engine.
    /// `told` names beside each standing count the count that took such a
    /// copy last at this run: the next takes its copy of that one, which
    /// holds the same, and the standing count hands each word on to both.
    ///
    /// Any other count takes a copy of what the standing counts hold
    /// ([`DispatchCredit::copy_fullest`]), and carries no end.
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

    /// The place of the standing count that the load limit of `count` read:
    /// that of the standing document's load limit under the same admission's
    /// name, on the same pool (`Admitted::read_before`). The count that
    /// load limit holds itself, or the one it follows. `None` for a count
    /// that no load limit reads, and for a load limit the standing document did
    /// not state.
    #[cfg(feature = "in-process")]
    fn read_before(&self, standing: &Engine, count: &Arc<DispatchCredit>) -> Option<usize> {
        let (own, before) = (self.admitted.as_ref()?, standing.admitted.as_ref()?);
        let read = own.read_before(before, count)?;
        let rows = |stood: &Arc<DispatchCredit>| std::ptr::eq(stood.credits(), read.credits());
        standing.sent_credits.iter().position(rows)
    }

    /// The two settings this engine's document reads the tally at `at`
    /// under: the tally's own, or those of the count that follows it
    /// where the engine went on with a standing tally
    /// (`Engine::keep_from`).
    fn sent_settings(&self, at: usize) -> SentSettings {
        #[cfg(feature = "in-process")]
        if let Some(under) = self.sent_under.get(at) {
            return *under;
        }
        self.sent_credits[at].settings
    }

    /// What `credit`, a count of this engine, takes of ends behind a
    /// take-over ([`Self::succeed_counts`]), under a document that
    /// states a load limit, each time the counts take over. `stood`
    /// is the generation the standing count under its two settings took
    /// ends from, where one handed it its rows, or the count that hands
    /// it each later word.
    ///
    /// The count's rows hold the end of each of their sends where they are
    /// the rows of the standing count under the same settings, and the
    /// standing engine told that count each end, under a document that
    /// stated a load limit too. Such a count takes ends on as the count
    /// before it did ([`DispatchCredit::ends_behind`]). So does a load
    /// limit's count that took a copy of the count its load limit read: the
    /// copy holds that count's ended sends, and is handed each later word
    /// ([`Self::copy_before`]).
    ///
    /// Any other count reads each send it holds as ended, and takes the
    /// ends of this engine's own leases and of later ones
    /// ([`DispatchCredit::ends_from`]): under a document that turns the
    /// first load limit on, where no count stood, and behind any other copy.
    /// Such a copy's rows are its own, and a word told to the standing
    /// engine behind the copy's read reaches none of them. So it keeps
    /// no send of an older lease for a load limit to read, and no end of one
    /// can be missed: its load limit starts with no send at the push.
    #[cfg(feature = "in-process")]
    fn ends_behind(&self, standing: &Engine, credit: &DispatchCredit, stood: Option<u64>) {
        if !self.ends_sends() {
            return;
        }
        credit.ends_behind(stood.filter(|_| standing.ends_sends()), self.generation);
    }

    /// Keeps the standing engine's profile objects where nothing they were
    /// built from changed: a profile of the same name for which `same`
    /// holds, asked by that name, and whose stages say of themselves what
    /// the standing ones say. Such a profile's stages keep what they hold,
    /// and a decision under either engine runs the one set of them. What a
    /// stage says of itself is its name, in the stages' order, its needs,
    /// the words it takes, whether it keeps load reports and whether it
    /// needs the lifecycle's calls, and what the build read of the profile
    /// ([`Self::read_as`]). The spec's validation and this engine's tables
    /// were folded from the stages built for it: a profile whose factory
    /// built it a stage that says otherwise, under the same name and text,
    /// is built new. A count of sends stands where the standing engine
    /// holds one under its settings, whether a profile that reads it is
    /// kept or not: this engine goes on with the standing count, and the
    /// count its build made follows that one ([`DispatchCredit::follow`]).
    /// So a reader built new and a reader kept read one set of entries, a
    /// rank that either engine first hears of behind this call stands once,
    /// and the end of a send finds the row that counted it, whichever
    /// engine was told the send. A load limit's count of whole sends that
    /// finds none goes on under another report delay: with the standing
    /// count its load limit read, where the push leaves that one behind or
    /// the count that would go on with it is read by no load limit
    /// ([`Self::lines_first`]), else with a standing count left behind
    /// ([`Self::keep_left`]). A load limit's count whose load limit read a
    /// count that a second load limit's count holds takes a copy of it, and
    /// is told each later word ([`Self::copy_before`]). A count that gives
    /// its standing count up so is this engine's own, and a profile that
    /// reads it is built new, whatever it was built from. Any other count
    /// under settings that no standing count is read under is this engine's
    /// own too. A count of this engine's own takes a copy of what the
    /// standing counts hold ([`Self::succeed`]). A profile kept keeps the
    /// generation its object was made under ([`Engine::stood_by`]).
    ///
    /// A stage of a profile that is not kept holds nothing of an earlier
    /// lease, and is told no word of one. What such a stage hears for may
    /// outlive it, as a plugin does its stage ([`Lifecycle::lasting_part`]):
    /// the stage of the same name this engine's build made in a profile
    /// built anew then hears on in the standing one's place, by the part
    /// it answers there ([`Self::carried_hearing`]). A standing stage of
    /// that kind no such stage follows is heard for no more.
    ///
    /// No stage is kept across two stage tables that may build another
    /// stage under one name: the stock table's number, or one table of a
    /// host's own that took no stage between the two builds, is the same
    /// under both. The counts of sends go on across two tables: no stage
    /// builds a count. Its caller calls it before this engine takes a
    /// decision or a word: what a replaced object held until then is let
    /// go.
    #[cfg(feature = "in-process")]
    pub(crate) fn keep_from(&mut self, standing: &Engine, same: impl Fn(&str) -> bool) {
        if self.stage_table.is_none() {
            return;
        }
        // No stage is kept across two stage tables: the counts of sends
        // go on across them, as no stage builds a count.
        let tables = self.stage_table == standing.stage_table;
        // What a stage says of itself to a validation and to a making: its
        // name, its needs, the words it takes, and whether it keeps load
        // reports and needs the lifecycle's calls.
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
        // The standing profiles' places by their names, read once: each
        // profile finds its twin at one lookup. The walk of the counts
        // below reads the profiles for each count's readers.
        let mut places = HashMap::with_capacity(standing.profiles.len());
        for (at, stood) in standing.profiles.iter().enumerate() {
            places.entry(stood.name.as_str()).or_insert(at);
        }
        // Beside each profile, the place of the standing one it keeps.
        let twin = |(at, built): (usize, &Arc<Profile>)| {
            let stood = *places.get(built.name.as_str())?;
            let like = tables
                && same(&built.name)
                && said(built) == said(&standing.profiles[stood])
                && self.read_as(at, standing, stood);
            like.then_some(stood)
        };
        let profiles = self.profiles.iter().enumerate();
        let mut kept: Vec<Option<usize>> = profiles.map(twin).collect();
        // A load limit's count first: the standing count its load limit
        // read stays with it, and the readers kept of the count that gives
        // it up are built anew.
        let (takes, gives) = self.lines_first(standing, &mut kept);
        // A count's readers, by their places. Where one of them is kept,
        // the engine goes on with the standing count that reader holds, and
        // the count the build made follows it: a reader built new reads
        // and writes the standing count's entries through its own. A
        // count none of whose readers is kept goes on with the standing
        // count under its settings the same way.
        debug_assert_eq!(self.sent_of.len(), self.profiles.len());
        let read = |of: &Self, at: usize| of.sent_of.get(at).copied().flatten();
        self.sent_born = vec![self.generation; self.sent_credits.len()];
        let own = self.sent_credits.iter().map(|count| count.settings);
        self.sent_under = own.collect();
        // The counts of this engine that find no standing count, and the
        // standing counts that none of this engine goes on with.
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
            // One pair of settings, one standing count: the other readers
            // kept hold the same one.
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
        }
    }

    /// A load limit's count first, ahead of the walk of a keep's counts
    /// ([`Self::keep_from`]). A push changes the report delay of a count
    /// that a load limit reads, and another count of this engine keeps the
    /// settings before: by the walk that count would go on with the
    /// standing count, and the load limit's would take a copy.
    /// Where no load limit reads the other count, the standing count
    /// stays with the load limit. The answer says so beside each count of
    /// this engine: the standing count a load limit's count takes, and
    /// whether a count gives the standing one up. A count that gives it
    /// up is this engine's own and takes a copy
    /// ([`Self::succeed_counts`]): a stage reads it whole. Its readers
    /// kept hold the standing count, which the load limit reads under its own
    /// delay from here on, so `kept` loses each: the profile is built
    /// anew over the count its build made.
    ///
    /// The load limit's count and the standing one count each send whole
    /// under no time limit, as [`Self::keep_left`] asks of a pair. The
    /// standing count is the one the load limit read: that of the standing
    /// document's load limit under the same admission's name, on the same
    /// pool ([`Self::read_before`]). No profile's name is asked: the count
    /// a load limit reads here counts each send whole, and no profile reads
    /// it where the load limit's own profile credits a send's remainder.
    /// The count of a load limit's own term credits one too, and takes no
    /// part in this walk. A load limit that the standing document did not
    /// state read none, and takes none here. A count that a load limit
    /// reads gives nothing up: of two load limits on one count, the load
    /// limit whose delay changed takes a copy, and is told each later word
    /// ([`Self::copy_before`]). Where the push leaves the count the load
    /// limit read behind, no count gives it up: the load limit's count
    /// takes it all the same, ahead of the first count left
    /// ([`Self::keep_left`]).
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
        let read = |of: &Self, at: usize| of.sent_of.get(at).copied().flatten();
        let places = 0..self.profiles.len();
        let reads = |at: usize, count: usize| read(self, at) == Some(count);
        let readers = |count| places.clone().filter(move |&at| reads(at, count));
        // The standing count the walk finds for a count: a kept
        // reader's, else the one read under the count's settings.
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
            // One count goes on with one: a second load limit's count that
            // read the same standing count takes a copy.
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

    /// This engine goes on with the standing tally at `stood` in the
    /// place of its own at `count`, which follows that one from here on
    /// ([`DispatchCredit::follow`]). The tally keeps the generation its
    /// object was made under.
    #[cfg(feature = "in-process")]
    fn go_on(&mut self, count: usize, standing: &Engine, stood: usize) {
        let leader = &standing.sent_credits[stood];
        self.sent_credits[count].follow(leader);
        let born = standing.sent_born.get(stood).copied();
        self.sent_born[count] = born.unwrap_or(standing.generation);
        self.sent_credits[count] = Arc::clone(leader);
    }

    /// The second walk of a keep's counts ([`Self::keep_from`]), where
    /// this engine's document states a load limit and takes the place of one
    /// that stated a load limit. `lone` are the places of its counts that
    /// the walk before left with no standing count, and `left` those
    /// of the standing counts that none of its counts goes on with. A
    /// count of `lone` that a load limit reads goes on with a count of
    /// `left`, the first with the first, where both count each send
    /// whole under no time limit:
    /// the two differ in the report delay alone, which a read applies.
    /// So the count built reads the standing rows by its own delay, and
    /// its load limit reads each earlier send there until that send ends, as
    /// the load limit before read it. One count goes on with one: two counts
    /// of a document share no rows under two delays, as a read under
    /// the shorter lets go what the longer keeps.
    ///
    /// A count under a time limit took no end, so a push that lifts the
    /// limit leaves nothing to go on with: its count takes a copy and reads
    /// it as ended ([`Self::succeed_counts`]). So does a load limit's count
    /// that finds none here where the standing document did not state its
    /// load limit. Where a second load limit's count holds the count its
    /// load limit read, the load limit's count takes a copy of that one and
    /// is told each later word ([`Self::copy_before`]): where another load
    /// limit's count keeps the settings before ([`Self::lines_first`]), and
    /// the second of two where one count is left. A document held beside
    /// its generation's whole one, for a profile a request names, keeps
    /// from that one too. Its load limits are that one's from its next step
    /// on ([`Self::share_admitted`]), and the engine in force alone is told
    /// a send: a count it goes on with here keeps no reader of its own.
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

    /// The stages this engine's build made that hear on in the place of a
    /// standing one, each beside the generation that hearing began under:
    /// what [`Self::keep_from`] carries, where `kept` names beside each
    /// profile the standing one it keeps. A standing stage that hears for
    /// something that outlives it ([`Lifecycle::lasting_part`]) and whose
    /// profile is let go hands its hearing to the first stage of its name
    /// that does so too in a profile built anew: one for one, each list in
    /// its engine's order. The hearing began where the standing stage's
    /// own was carried from, else under the generation its profile's
    /// object was made. A stage carried to in a profile kept is carried
    /// on.
    ///
    /// The same name is the same stage on one ground alone: both builds
    /// read one stage table that took no stage between them, which is
    /// where [`Self::keep_from`] calls this and no other caller does. The
    /// pairing one for one leans on a second ground: of the stages of one
    /// build that hear for one thing, one answers a part, as a plugin's
    /// binder gives its lifecycle to one stage of a build. Where a host
    /// has two stages of a name answer a part, each standing one is
    /// followed by one built anew at most, in the engine's order.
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

    /// The part that hears on of the stage at `place`, one built since the
    /// generations below `below`, where its hearing was carried from one
    /// of them ([`Self::keep_from`]).
    #[cfg(feature = "in-process")]
    fn heard_on(&self, place: StagePlace, below: u64) -> Option<&dyn Lifecycle> {
        let (_, since) = self.heard_since.iter().find(|(at, _)| *at == place)?;
        if *since < below {
            place.stage(&self.profiles).lasting_part()
        } else {
            None
        }
    }

    /// Whether the build read of the stages of the profile at `at` what
    /// `standing` holds of its profile at `stood`: each table an engine
    /// folds from a profile's stages at its making and reads in their
    /// place, and whether a stage asked its build for the profile's count
    /// of sends. The lists of the stages that keep reports and that take
    /// each word are such tables ([`Self::listed`]): a stage kept is told
    /// as the build that made it listed it, and not as its twin of the
    /// later build answered. Whether a profile's picker takes turns is
    /// such a table: a standing picker whose word of its turns is another
    /// than its twin's of the later build is not kept, so the table says
    /// the picker in force. Three tables are not compared. The profile's
    /// needs are its stages' own, which its caller compares stage by
    /// stage, less a sample the marks rule. Whether its draw may be asked
    /// first is read of the marks and the picker's name. Whether a whole
    /// pass turns its set is read of the picker's name, in an engine a
    /// document's build made, and no other engine keeps a profile. A table
    /// added to the making is added here.
    ///
    /// Whether a profile's stages read a request is such a table, compared
    /// as the picker's turns are: a standing stage whose word of it
    /// ([`Scorer::reads_request`], [`Picker::reads_request`]) is another
    /// than its twin's of the later build is not kept. So is whether one
    /// of its scorers orders a single request's rows by a figure over
    /// them ([`Scorer::orders_by_its_rows_at`]), and whether one orders a
    /// side of a pair so.
    #[cfg(feature = "in-process")]
    fn read_as(&self, at: usize, standing: &Self, stood: usize) -> bool {
        let asked = |of: &Self, at: usize| of.sent_of.get(at).is_some_and(Option::is_some);
        let threshold =
            |of: &Self, at: usize| of.selection_thresholds.get(at).copied().unwrap_or(-1.0);
        // Asked last: the two engines' lists are searched only where the
        // profile's other tables agree.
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

    /// What the build listed of the profile at `at`: of the list of the
    /// stages that keep reports and of each word's list, the profile's
    /// stages by their places in it. Each list is in the engine's order,
    /// so a profile's stages stand together in it. Two engines answer
    /// their lists in one order, and no more is asked of that order.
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

    /// An engine of no binding that holds this engine's profiles and
    /// counts of sends whose objects were made under a generation `made`
    /// passes, over the same session table. It decides nothing: a word
    /// that is not for every stage of this engine is told to it. The
    /// workers that stand at an apply are told as joined to the stages
    /// built new. An older request's words take no engine of this kind:
    /// they are told by the generation of their lease ([`Self::stood_by`]).
    ///
    /// It is made with no profile and then handed four things of this
    /// engine: the profile objects, the generations they were made
    /// under, the counts of sends and the session table. Every other
    /// table of it is an empty engine's and says nothing of these
    /// profiles: a word that reads one is not for it, as a load report's
    /// telling reads its keepers and a lease's word the stages that take
    /// it.
    #[cfg(feature = "in-process")]
    pub(crate) fn hearing(&self, made: impl Fn(u64) -> bool) -> Engine {
        let mut hearing = Engine::new(Vec::new(), Vec::new(), self.generation, Needs::default());
        let stood = (0..self.profiles.len()).filter(|&at| made(self.born[at]));
        let stood: Vec<usize> = stood.collect();
        let object = |at: &usize| Arc::clone(&self.profiles[*at]);
        hearing.profiles = stood.iter().map(object).collect();
        hearing.born = stood.iter().map(|&at| self.born[at]).collect();
        let born = |at: usize| self.sent_born.get(at).copied().unwrap_or(self.generation);
        let counts = (0..self.sent_credits.len()).filter(|&at| made(born(at)));
        let count = |at| Arc::clone(&self.sent_credits[at]);
        hearing.sent_credits = counts.map(count).collect();
        hearing.count_sends();
        hearing.sessions = Arc::clone(&self.sessions);
        hearing
    }

    /// What this engine kept of the stages that stood by `generation`, an
    /// earlier one than its own: its session table, and each profile whose
    /// object was made under that generation or an earlier one. A word of
    /// a lease issued under that generation is told to it: a stage built
    /// since never heard the lease's issue, and hears no word of it. One
    /// part of a stage built since is told too: the part that hears on in
    /// the place of a stage that stood by that generation
    /// ([`Self::keep_from`]).
    ///
    /// It is written for an earlier generation alone. Asked the engine's
    /// own generation or one above it, it answers every stage the engine
    /// kept, and of a stage its own build made no more than the part that
    /// hears on.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn stood_by(&self, generation: u64) -> Stood<'_> {
        Stood {
            engine: self,
            below: Some(generation.saturating_add(1).min(self.generation)),
        }
    }

    /// This engine whole, as a hearer of a lease's words that is named as
    /// [`Self::stood_by`] names one: its session table and every profile.
    /// A host that tells leases of any generation off a file of its own
    /// names the hearers of each in the one type.
    #[cfg(feature = "controller")]
    #[inline]
    pub(crate) fn stands(&self) -> Stood<'_> {
        Stood {
            engine: self,
            below: None,
        }
    }

    /// The session table: the pins of the keys it holds, each placed by a
    /// sessions rule.
    pub fn sessions(&self) -> &SessionTable {
        &self.sessions
    }

    /// This engine reads and writes `table` from here on: the table a host
    /// keeps for its life, where it keeps one engine object and gives it
    /// documents. The table takes this document's two times
    /// ([`SessionTable::set_times`]) and keeps its keys, its shards and the
    /// workers it holds as absent. The table this engine was made with is
    /// let go, and a pin it held would go with it: its host calls this
    /// before the engine takes a decision, which a debug build checks.
    #[cfg(feature = "in-process")]
    pub(crate) fn share_sessions(&mut self, table: Arc<SessionTable>) {
        debug_assert!(
            self.sessions.is_empty(),
            "the engine placed a key ahead of the hand-over of its session table"
        );
        table.set_times(self.sessions.sweep_micros(), self.sessions.absence_micros());
        self.sessions = table;
    }

    /// A worker that left membership stands again as `new`: its key was
    /// registered again, and a registration makes a new id. The session
    /// pins of `old` are `new`'s from here, so a key's recovery rules over
    /// them as over two routable pins. A host says it behind the join's
    /// own word ([`Membership::Added`], or [`Membership::Replaced`] where
    /// the row never left), for a registration that is the same worker:
    /// its role, its models and its wires.
    pub fn pins_follow(&self, old: WorkerId, new: WorkerId) {
        self.sessions.rename_worker(old, new);
    }

    /// Workers that left membership do not return as themselves: their
    /// session pins leave now, ahead of the absence's time, in one walk of
    /// the table for them all. A key one of them owned keeps its failover
    /// as its owner, and one with no pin left is placed afresh.
    pub fn pins_forget(&self, workers: &[WorkerId]) {
        self.sessions.forget_workers(workers);
    }

    /// How long a worker that left membership keeps its session pins, in
    /// microseconds of the decision clock: the longest TTL among the
    /// bindings' sessions rules, four hours where a rule has none.
    pub fn pins_absence_micros(&self) -> u64 {
        self.sessions.absence_micros()
    }

    /// What the host must feed before any request exists: every profile's
    /// stages and the view's own list of headers.
    pub fn needs(&self) -> Needs {
        self.needs
    }

    /// Whether the rows of a decision under the pair binding the request
    /// of `facts` takes ([`Self::pair_entry_of`]) may be written with no
    /// read of a worker object where every worker of its lists is
    /// available: a pair's two lists, or with `encode` the three of a
    /// request the encode side lays its pass for
    /// ([`EncodeItems::lays_a_pass`]). No stage of a profile the decision
    /// runs, live or shadow, and no sessions rule reads a row's requests
    /// in flight or a count of its sessions. Each such profile holds the
    /// engine's own filters alone, and either no scorer under a picker
    /// that reads no count ([`PICKS_BY_NO_COUNT`]), or one scorer that
    /// reads none under the picker that takes the best score
    /// ([`PICKS_THE_BEST_SCORE`]): the hash ring with no load bound
    /// ([`SCORES_BY_NO_COUNT`]) or `bucket` ([`SCORES_BY_ITS_BOOK`]). A
    /// plugin's stage and a host's own are taken as reading a count, and
    /// the ring bounded by load reads one. So does the ring's profile on
    /// an encode side, by the encode pass's own load bound over the
    /// encoders of a prepared input, and a `bucket` profile on an encode
    /// side is held to a read with it. An encode side is a binding's own
    /// or the one its canary names. The binding's rule places no
    /// new key on the worker with the fewest requests or the fewest keys,
    /// and no rule of the document caps a key's requests. A profile whose
    /// picker leaves the placement to its binding's rule
    /// ([`PLACES_BY_ITS_RULE`]) reads no count where that rule assigns at
    /// random: under `delegate` and under no rule its request is placed by
    /// the fewest requests in flight ([`placed_by`]). The engine's own
    /// rule for an emptied pool reads the count too, and never over rows
    /// none of which carries a veto.
    ///
    /// A document every profile and binding of which says so stands
    /// whole, and answers by its own word. Under any other the binding
    /// answers ([`Entry::stands`]): a profile the decision does not run
    /// reads none of its rows, so a scorer on a pair's encode side or
    /// under another binding costs the pair no read. The binding is
    /// looked up only where the pair bindings of a document differ in
    /// their word ([`ByBinding::Asked`]), or for a request the encode
    /// side lays its pass for where every pair stands
    /// ([`ByBinding::Pairs`]), and `encode` is asked only there. A
    /// document that stands whole answers by the word it answered by, and
    /// one no binding of which stands by one byte more. A count of a
    /// session's requests stays the document's need: where a stage of any
    /// profile reads one, no decision rests.
    ///
    /// An encode request's decision asks it, by the binding that decision
    /// runs under: its request's own, as its pair's first decision's is.
    /// So where a request's facts choose among a model's pair bindings, a
    /// request under a binding whose profiles read no count rests beside
    /// one whose profiles read it.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn rows_stand_under(
        &self,
        facts: &RequestFacts<'_>,
        encode: impl FnOnce() -> bool,
    ) -> bool {
        self.rows_stand_by(|| self.pair_entry_of(facts), encode)
    }

    /// [`Self::rows_stand_under`] for a pair's decision of `facts`, by the
    /// binding that decision runs under: its request's own
    /// ([`Self::pair_entry_of`]), at a pair's first decision and at a
    /// decode decided after its prefill. Where one binding takes the
    /// model's every request, it is that binding. Where a document's pair
    /// bindings differ in their word, a request none of them takes does
    /// not rest.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_rows_stand(&self, facts: &RequestFacts<'_>) -> bool {
        self.rows_stand_by(|| self.pair_entry_of(facts), || false)
    }

    /// Whether a front's own decision of the document stamps the age of
    /// each row's report (`Live::of_front`): yes unless nothing it runs
    /// can read one, which a document's build says of the stock stage
    /// table ([`Engine::built`]). An engine made in code answers yes.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn reads_report_age(&self) -> bool {
        self.front_rows.aged()
    }

    /// The two words a front's own decision keeps of a row, as the engine
    /// holds them ready: one load where its reads are made
    /// (`Live::of_front`), in the place of the load of the needs' word.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn front_rows(&self) -> RowWords {
        self.front_rows
    }

    /// Says a front's two words on a row again: the needs' word of a count
    /// of session keys as it stands now, and a row stamped the age of its
    /// report where `aged`. Called behind each write of the needs, so the
    /// byte a front loads never lags them.
    #[cfg(feature = "in-process")]
    fn rows_said(&mut self, aged: bool) {
        self.front_rows = RowWords::said(self.needs.active_sessions, aged);
    }

    /// [`Self::rows_stand_under`] by the lookup of the decision's pair
    /// binding (`entry`), which is asked only where the document's pair
    /// bindings differ in their word.
    #[cfg(feature = "in-process")]
    #[inline]
    fn rows_stand_by<'e>(
        &'e self,
        entry: impl FnOnce() -> Option<&'e Entry>,
        encode: impl FnOnce() -> bool,
    ) -> bool {
        let quiet = || !self.needs.session_in_flight && !self.needs.active_sessions;
        // The document's own word first, by the test it was read by
        // before a binding had one.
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

    /// The word of the pair binding `entry` finds for
    /// [`Self::rows_stand_under`]: a pair's at 0, and at 1 the word of a
    /// request the encode side lays its pass for. Out of line: a document
    /// that stands whole, and one no binding of which stands, never come
    /// here.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    fn binding_stands<'e>(&'e self, entry: impl FnOnce() -> Option<&'e Entry>, at: usize) -> bool {
        self.some_stand[at] && entry().is_some_and(|entry| entry.stands[at])
    }

    /// What a decision of `phase` for `model` reads: the needs of the stages
    /// of its live and shadow profiles, of its binding's canary profile and
    /// of the binding's sessions rule,
    /// nothing when no binding matches. The decode answer also carries the
    /// needs of the pair's decode profile where the prefill lookup names a
    /// pair ([`Self::decide_pair`]), and the encode answer those of the
    /// pair's encode profile where that lookup names an `epd` pair
    /// ([`Self::decide_encode_pair`]): both sides run under the pair's
    /// binding, whatever binding covers their phase first. The host reads
    /// it at registration to choose the worker's stream.
    ///
    /// Where the model's first binding asks a fact of the request, its
    /// requests can take more than one binding: the answer is the union
    /// over those bindings, with what each field they state reads of a
    /// request. The pair bindings among them may name a decode profile
    /// each, and under `epd` an encode profile each: the decode answer
    /// and the encode answer then carry the needs of every one's. A
    /// pair's decision runs the decode profile of its request's own
    /// binding, and an encode request's pass its encode profile: each
    /// reads no more than that profile reads.
    ///
    /// Under a binding that says `override: allowed` the answer holds every
    /// profile's needs: a request of the binding reads what the profile it
    /// names reads.
    pub fn needs_for(&self, model: &str, phase: Phase) -> Needs {
        self.reads_as::<false>(model, phase).0
    }

    /// [`Self::needs_for`], and whether the profile that decision resolves
    /// to shows its rows to a plugin ([`Profile::scoped`]), by one lookup.
    /// A host hands such a decision rows written for it: a plugin's view
    /// carries each row's bits and ages as the row's own fields, and
    /// [`Self::decide`] declines such a profile over rows that carry a mask
    /// beside them ([`Constraints::stalled`]). So does [`Self::decide_pair`]
    /// beside a side that shows its rows: for a decode decision of a model
    /// that also pairs, the word carries the pair's decode side too, as the
    /// needs do, and for an encode decision the encode side of its `epd`
    /// pair. Where a request's facts choose among the model's pair
    /// bindings, it carries the decode side of each: the word is true
    /// where one of their decode profiles shows its rows, and a host then
    /// writes its rows for every decode decision of the model. It carries
    /// the binding's canary profile too: a request of the
    /// binding may be that profile's. A pair's canary holds a profile a
    /// side: the prefill side's word carries its prefill profile, and the
    /// decode side's word its profile of either side. The encode side's
    /// word carries its prefill profile and the one it names for the
    /// encode side. And it carries the
    /// shadow profile the binding names for the phase, a single's or a
    /// side's of a pair: a shadow reads the rows its live decision read.
    /// Written rows are the safe side.
    ///
    /// The last word says whether that profile holds a stage that may
    /// refuse a request by a report of leases
    /// ([`Filter::refuses_by_reports`]): a host that applies its gateways'
    /// reports late applies them first for such a decision. It carries a
    /// pair's side as the second word does. A profile kept its
    /// word when the engine was built, so a decision under no such stage
    /// reads nothing more for it. Under a binding that names a canary the
    /// word is true where it is true of the binding's own profile or of
    /// the canary's: a decision of the binding may be either's, so such a
    /// host applies its reports first for every request of the binding.
    ///
    /// Under a binding that says `override: allowed` each word is true
    /// where it is true of any profile of the document.
    pub fn reads_for(&self, model: &str, phase: Phase) -> (Needs, bool, bool) {
        self.reads_as::<true>(model, phase)
    }

    /// The last word of [`Self::reads_for`] alone, for a host that reads
    /// no other of the three: a decision a controller serves asks it of
    /// every request. It is that word's body with the shadow's word off:
    /// a shadow's scope moves the second word and no other
    /// ([`Marks::with_scope_of`]), so the two answer alike, and this one
    /// reads no mark of a shadow.
    #[cfg(any(test, feature = "controller"))]
    pub(crate) fn refuses_by_reports(&self, model: &str, phase: Phase) -> bool {
        self.reads_as::<false>(model, phase).2
    }

    /// The body of [`Self::reads_for`]. `SHADOWED` says its second word
    /// carries the shadow profile a binding names for the phase
    /// ([`Self::with_shadow_scope`]), and a pair's side with its shadow
    /// ([`Self::pair_side`]). The word is a parameter of the type: the
    /// needs alone are asked on a decision's own road
    /// ([`Self::needs_for`]), and read no mark of a shadow there.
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

    /// Whether a profile of this generation decides by rank and may put
    /// rows in front ([`Order`]). A host whose call reads a decision's
    /// first target alone asks it once, where it takes the document, and
    /// states that caller's word ([`Scratch::first_alone`]) under such a
    /// generation alone: under any other no decision reads the word.
    #[cfg(feature = "in-process")]
    pub(crate) fn fronts_by_rank(&self) -> bool {
        self.marks
            .iter()
            .zip(&self.orders)
            .any(|(marks, order)| marks.ranked() && order.fronts != 0)
    }

    /// The words the document takes of a pick its session table has no
    /// word for ([`SessionVerdict::None`]: [`Self::dispatched_table`]
    /// passes it by): a stage's, and a count of sends at a dispatch. They
    /// stand as under the same document with no limit of tokens
    /// (`Self::hears_untrued`).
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

    /// Whether a count of sends is all that takes a word of a lease under
    /// the document, and the document keeps no sample: a count stands, no
    /// stage and no part of the engine's own (its session table, its
    /// record of dispatched prefixes) takes an issue, a dispatch, an end or
    /// a release, and no decision is kept to be read later
    /// ([`Self::explain_sample`]). A count reads of a single request's
    /// lease its dispatch alone, and of that dispatch the rank, the instant
    /// and the size. So under such a document a single request that is
    /// decided with none made is issued no lease: its placement owes its
    /// send, and counts it by [`Self::sent`]. A single request the
    /// engine's own call made is issued none either. A pair keeps its
    /// lease: a count takes its decode where that side's issue is told
    /// ([`Self::decode_issued`]).
    ///
    /// A count that credits a send's remainder reads one thing more of a
    /// dispatch: what its decision states the worker holds
    /// ([`Self::dispatched_held`]). Such a send loses nothing under no
    /// lease. A placement that owes its send states that share too,
    /// beside the rank, the instant and the size, by the test a lease's
    /// dispatch reads it by, and the count takes the send less it
    /// ([`Self::sent`]). The count in force at the send may be a later
    /// document's, and one that credits. A decision with no request made
    /// states no holding.
    ///
    /// The word stands under a limit of tokens too ([`Self::trues_up`]).
    /// A request that such a limit charged keeps its lease all the same,
    /// by the word of its own charge: that lease's end trues the limit up.
    #[cfg(feature = "in-process")]
    pub(crate) fn owes_sends_alone(&self) -> bool {
        self.owes_sends_unadmitted() && self.seat_flags & ADMISSIONS == 0
    }

    /// [`Self::owes_sends_alone`] but for the load limits of an admission:
    /// whether a count of sends, with those load limits where a binding
    /// turns an admission on, is all that takes a word of a lease under the
    /// document, which keeps no sample. The load limits take two things of
    /// a lease: its dispatch, by its worker and its size, and the end of
    /// what a request they judged booked ([`Self::credit_admitted`]). A
    /// single request whose binding names no admission books nothing, and
    /// neither does one whose admission states limits alone. So the place
    /// one pick decides for it holds no lease where the engine's own call
    /// asked: its placement owes its send, and that send is counted to each
    /// tally and then to the load limits by its worker, as a dispatch is
    /// ([`Self::sent`]). A request that call decides with none made holds
    /// no lease either, by the same send: the binding of such a place names
    /// no admission. A request that call made keeps its lease beside an
    /// admission, as a request whose admission states a load limit does.
    /// Where the counts serve the load limits alone, the place one pick
    /// decides owes its send only over a list that shares a worker with a
    /// pool of a load limit ([`Self::sends_serve_load_limits`]).
    ///
    /// The word stands under a limit of tokens too ([`Self::trues_up`]):
    /// no limit charges a request whose binding names no admission, so no
    /// end trues it up and its place needs no lease for one.
    #[cfg(feature = "in-process")]
    pub(crate) fn owes_sends_unadmitted(&self) -> bool {
        (!self.sent_credits.is_empty() || self.admitted_reads_sends())
            && !self.hears.intersects(EventSet::LEASE)
            && self.explain_sample == 0
    }

    /// Whether an active admission has a load limit that reads sends (such as
    /// `sent.requests`, `sent.tokens`, `sent.uncached_tokens`, or
    /// `sent.in_flight`). Report-only load limits do not track sends.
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

    /// Whether an active admission has a load limit that reads `sent.in_flight`.
    #[cfg(feature = "in-process")]
    fn admitted_reads_in_flight(&self) -> bool {
        self.admitted
            .as_ref()
            .is_some_and(|on| on.reads_in_flight())
    }

    /// Whether a dispatch reaches an admission's send-reading load limits.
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

    /// Whether an admission of the document that is on states a limit of
    /// tokens ([`admission::Admitted::trues_up`]): the limit trues a
    /// request up at its lease's end.
    #[cfg(feature = "in-process")]
    fn trues_up(&self) -> bool {
        self.admitted.as_ref().is_some_and(|on| on.trues_up())
    }

    /// Whether the document's counts of sends serve an admission's load
    /// limits alone: [`Self::owes_sends_unadmitted`] holds, an admission is
    /// on, and no stage of any profile reads a count (`sent_of` names none
    /// beside a profile: the live profiles, a canary's, a shadow's and one
    /// that a request names are each a profile). A count then stands for a
    /// load limit's `sent.` term and for nothing else, and a load limit
    /// reads it over its pools' workers alone. So a send over a list that
    /// shares no worker with a pool of a load limit is read by nothing, and
    /// the place one pick decides owes none over such a list
    /// ([`admission::Admitted::lists_one`]). A decision made with no
    /// request built owes its send over every list, as it did: of the
    /// crate's own stages only one that reads a count decides so.
    ///
    /// No limit reads a count of sends, so the answer is the same under a
    /// limit of tokens ([`Self::trues_up`]).
    ///
    /// A stage that scores by a count reads it over every worker of its
    /// own lists, at every decision: under a document that writes one,
    /// every place owes its send, as the word above says. An engine made
    /// in code holds no admission, and answers no.
    ///
    /// A send that was counted nowhere is read by no later reader. A
    /// worker that enters a pool of a load limit is read without the sends such
    /// places put on it, and so is every worker by a stage that a pushed
    /// document brings ([`Self::succeed`] takes over what the standing
    /// counts hold). Each is short by those sends until a report of the
    /// worker sampled behind them states them, or until `sent_ttl_ms` lets a
    /// counted send go where the profile bound to a load limit sets one.
    /// Under `sent.in_flight`, an unleased single placement must preserve its
    /// engine notification target even when no admission pool has listed its
    /// worker yet: a sibling admission may join the worker before the
    /// placement acquires its `WorkerLoadGuard`, and acquiring or dropping
    /// that guard must still update the sibling's latch.
    #[cfg(feature = "in-process")]
    pub(crate) fn sends_serve_load_limits(&self) -> bool {
        self.owes_sends_unadmitted()
            && self.seat_flags & ADMISSIONS != 0
            && self.sent_of.iter().all(Option::is_none)
            && !self.admitted_reads_in_flight()
    }

    /// Says how a dispatch tells the tallies of sends as they stand
    /// ([`Self::dispatched_held`]): in line where the engine holds one
    /// tally that counts every send whole. Called where the list is set:
    /// at the build, at a keep and for the engine that hears on.
    pub(crate) fn count_sends(&mut self) {
        let credits = |count: &Arc<DispatchCredit>| count.credits_remainder();
        let holding = self.sent_credits.iter().any(credits);
        // An admission's load limits take each send behind the tallies, out of
        // line with them and on a road of their own.
        let load_limits = self.admitted_reads_sends();
        self.tells = match (load_limits, holding) {
            (false, false) => Tells::Whole,
            (false, true) => Tells::Holding,
            #[cfg(feature = "in-process")]
            (true, false) => Tells::LoadLimits,
            #[cfg(feature = "in-process")]
            (true, true) => Tells::LoadLimitsHolding,
            // No build without the engine over worker lists turns an
            // admission on.
            #[cfg(not(feature = "in-process"))]
            (true, holding) => {
                if holding {
                    Tells::Holding
                } else {
                    Tells::Whole
                }
            }
        };
        self.one_whole_count = self.sent_credits.len() == 1 && !holding && !load_limits;
    }

    /// `hears` with the dispatch a count of sends takes. A count takes a
    /// pair's decode at its issue too, under the lease that dispatch holds
    /// the pair to (`Engine::decode_issued`). Under an admission that
    /// states a load limit a request's end is taken too, in either mode: a send
    /// leaves the count its load limits read where its request ends
    /// (`Engine::send_ended`). Under an admission that holds requests a
    /// release is taken too: a request given up ahead of its send books
    /// its part no more (`admission::Admitted::unbook`).
    ///
    /// Under an admission that states a limit of tokens a lease's end and
    /// its release are taken, whatever counts the sends. The end trues the
    /// request up (`admission::Admitted::settled`), and the release ends
    /// what the limits kept of its charge
    /// (`admission::Admitted::given_up`).
    fn with_sends(&self, hears: EventSet) -> EventSet {
        let hears = self.with_counts(hears);
        #[cfg(feature = "in-process")]
        if self.trues_up() {
            return hears.with(EventKind::Completed).with(EventKind::Released);
        }
        hears
    }

    /// What the engine hears ([`Lifecycle::hears`]) but for a limit's
    /// true-up: the words as under the same document with no limit of
    /// tokens. The engine over worker lists reads its roads by them: a
    /// limit of tokens charges the requests of its own admission's
    /// bindings alone, and a request that it charged keeps its lease by
    /// the word of that charge, whatever these say. So a request that no
    /// such limit charges is placed and leased as under a document that
    /// states none.
    #[cfg(feature = "in-process")]
    pub(crate) fn hears_untrued(&self) -> EventSet {
        self.with_counts(self.hears)
    }

    /// [`Self::with_sends`] but for a rate limit's true-up: `hears` with what
    /// the counts of sends and a hold's load limits take.
    fn with_counts(&self, hears: EventSet) -> EventSet {
        if self.sent_credits.is_empty() && !self.admitted_reads_sends() {
            return hears;
        }
        let hears = hears.with(EventKind::Dispatched);
        #[cfg(feature = "in-process")]
        if let Some(admitted) = &self.admitted {
            let hears = if admitted.has_load_limits() {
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

    /// The document's host said that it holds requests
    /// ([`StageRegistry::holding_requests`](crate::stages::StageRegistry::holding_requests)).
    /// The call such a host makes under a controller reads the word: a
    /// ticket its controller issues is kept for that host alone.
    #[cfg(feature = "follower")]
    pub(crate) fn host_holds_requests(&mut self) {
        self.host_holds = true;
    }

    /// Whether the document's host holds requests.
    #[cfg(feature = "follower")]
    pub(crate) fn host_holds(&self) -> bool {
        self.host_holds
    }

    pub(crate) fn set_explain_sample(&mut self, sample: u32) {
        self.explain_sample = sample;
        self.seat_flags =
            (self.seat_flags & !SAMPLES_DECISIONS) | (u8::from(sample != 0) * SAMPLES_DECISIONS);
    }

    /// The document's `explain.sample`, zero where it states none: under
    /// zero no decision is kept to be read later. A host that answers a
    /// kept decision reads here whether the document keeps any.
    pub fn explain_sample(&self) -> u32 {
        self.explain_sample
    }

    /// The sample of the profile that decides a request of `phase` for
    /// `model` ([`Needs::sample`]), `0` where that profile never draws and
    /// where no binding matches. A host that names a decision's rows takes
    /// its cap from [`Self::affinity_rows_cap`], not from here: a profile that
    /// keeps its column has a sample too, one that takes none is named
    /// without a cap, and so is one that keeps its sample under a scorer
    /// that weighs every holder ([`Scorer::weighs_every_holder`]).
    /// [`Self::needs_for`] answers for a worker's stream, where the larger
    /// of two needs is the safe one: for a decode decision of a model that
    /// also pairs it carries the pair's decode side, whose sample may be
    /// the larger. A cap's safe side is the smaller.
    pub fn sample_for(&self, model: &str, phase: Phase) -> u32 {
        self.resolve(model, phase).map_or(0, |(_, index, _)| {
            self.profile_needs[usize::from(index)].sample
        })
    }

    /// Whether what makes a request of `phase` for `model` states where
    /// the routing value's own text stands on a ring its caller lends: a
    /// scorer of the profile that decides it places by that
    /// ([`Scorer::places_by_key_text`]), or, for a pair asked at its
    /// prefill, a scorer of its decode profile does. And no scorer of
    /// either reads a ring by another text: the answer is one place for
    /// a pair's two sides, and a side of another ring form would take
    /// that place for its own. A pair whose sides read the ring by two
    /// words is answered `false`, and what makes its request states each
    /// side its own places, by that side's profile alone
    /// ([`RequestFacts::decode_ring_positions`]). `false` where no
    /// binding matches. Only a
    /// request that lends a ring pays for the answer: one lookup of its
    /// binding, which names a pair's decode profile too. A decode asked
    /// again uses the decode lookup, as [`Self::sample_for`] does.
    /// A caller that writes a request's facts itself asks it
    /// before it takes the place with the request's keys
    /// ([`KeySources::derive_keys`](crate::document::KeySources::derive_keys)).
    /// For a model whose first binding asks a fact of the request the
    /// answer is the model's: that of the first profile that reads a ring
    /// among the bindings its requests can take. Under a host that states
    /// a request's places by this answer, the validator holds the
    /// profiles those requests can be decided or asked by to read the ring
    /// alike, so the answer is each one's. Where they place by the routing
    /// value's text, every request of the model is stated its own key's
    /// place, and a request that a profile with no ring decides reads
    /// none. Under a host whose requests state the deciding profile's
    /// places, two bindings of the model may read the ring by two rules:
    /// the answer here stays the model's first profile's, and what makes
    /// that host's requests asks by the request. A caller that states a
    /// place by this answer there states it by the first profile's word,
    /// whichever binding takes the request: a controller reads a frame's
    /// places by the word of the profile that decides it, its own
    /// binding's or the one it names.
    #[must_use]
    pub fn states_key_place(&self, model: &str, phase: Phase) -> bool {
        self.key_place_of(self.ring_profiles(model, phase))
    }

    /// [`Self::ring_profiles`] for one request, whose match facts
    /// `matched` states: the profiles the request is placed by on a lent
    /// ring. They are the model's under every document but one whose
    /// bindings read a ring by two rules for one model, where the
    /// request's own binding answers ([`Self::ring_profiles_by`]). Both
    /// ends of a frame ask it, and read both words off the one answer
    /// ([`Self::key_place_of`], [`Self::head_rule_of`]): a gateway that
    /// states a list of places, and the controller that lends its ring
    /// beside that list. No other build holds it. `matched` is called
    /// under that one document alone.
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

    /// The profiles a request of `phase` for `model` is placed by on a
    /// ring its caller lends: the one that decides it and, for a pair
    /// asked at its prefill, its decode profile. One lookup of its
    /// binding: a prefill's own entry is its model's pair entry where
    /// the plan pairs (`Self::pair_entry`), and the decode profile is
    /// read off it. What makes a request looks them up once and asks
    /// both of [`Self::key_place_of`] and [`Self::head_rule_of`].
    ///
    /// Where the model's first binding asks a fact of the request, no one
    /// binding answers, and the answer is the model's: the first profile
    /// that reads a ring among the bindings its requests can take, on a
    /// side of a pair too ([`Self::asked_ring`]). Under a host that states
    /// a request's places by this answer, the validator holds the
    /// profiles one model's requests can be decided or asked by to read a
    /// ring alike: by a request's heads cut under one rule, or by its
    /// routing value's text. So a request of the model that another
    /// profile decides is stated its places by the same word. It reads
    /// them where its profile reads a ring, and none where it does not:
    /// the profile named here is not said to decide the request. What
    /// makes a host's requests asks by the request
    /// (`Self::ring_profiles_by`, in a build with the engine over worker
    /// lists).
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

    /// [`Self::ring_profiles`] for what asks by the request: what makes a
    /// host's requests, and the two ends of a frame. A model one binding
    /// takes whole is answered by that binding, as there. Where the
    /// model's first binding asks a fact of the request, the answer is the
    /// model's under every document but one whose bindings read a ring by
    /// two rules for one model ([`Self::rings_by_request`]). Under that
    /// one `asked` answers: the caller states what a binding's match reads
    /// of its request and asks the request's own binding
    /// ([`Self::asked_ring_of`]). No decode profile stands beside that
    /// answer, as none stands beside the model's.
    ///
    /// A request of any other document pays one test of that word, on the
    /// lookup's miss alone, and no find of its binding ahead of its
    /// making. The lookup and what follows it are [`Self::ring_profiles`]'s
    /// line for line, and that function is left as it stood. Two other
    /// shapes were counted with Callgrind, for a request one binding
    /// takes whole under the prefix form. One body of the lookup built
    /// into both callers cost ten instructions. The miss answered as the
    /// two profiles whole cost seventeen: the profiles were copied
    /// through the frame of what makes a request. So `asked` answers one
    /// profile's index, which comes back in registers, and the model's
    /// answer stays the one call that writes the two profiles where the
    /// caller keeps them.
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

    /// Whether a single binding of the document names a shadow profile
    /// that reads a ring, said once where the engine is built. Under any
    /// other document no shadow is stated a place of its own:
    /// [`Self::shadow_ring_profile`] answers `None` for every binding. A
    /// shadow's run asks this one word ahead of that lookup, so a shadow
    /// of such a document looks up no binding to learn it.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn names_a_shadow_on_a_ring(&self) -> bool {
        self.shadow_rings
    }

    /// The shadow profile of the single binding at `at` that is stated a
    /// place of its own on a lent ring, for the request of `facts` over
    /// `candidates`: one that reads a ring where no stage of the profile
    /// that decides the request does, whatever its kind. That request
    /// states no place when it is made, so the shadow's is asked inside
    /// the shadow's own run
    /// ([`RequestMaker::shadow_ring`](crate::engine::decision_engine::RequestMaker::shadow_ring)),
    /// and the shadow walks the lent ring by the place it would be
    /// stated live. `None` under every other binding: beside a profile
    /// that reads the ring, a shadow reads that profile's place
    /// ([`Self::shadow`]). And `None` where [`Self::shadow`] sheds ahead
    /// of its profile, over no row or an affinity column that does not
    /// fit them: nothing is asked for a place no row takes.
    ///
    /// A shadow's run asks the engine's word first
    /// ([`Self::names_a_shadow_on_a_ring`]), and looks a binding up here
    /// under a document that names such a shadow alone.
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

    /// The shadow profile of `side` of the pair binding at `at` that is
    /// stated a place of its own on a lent ring: one that reads a ring
    /// where neither live side of the pair does. Such a pair's request
    /// states no place when it is made, so the side's shadow is asked for
    /// its own inside its run, as a single binding's is
    /// (`Self::shadow_ring_profile`). A side's run asks behind its
    /// filter half where no filter of its profile declares the ring need
    /// ([`run_side_lent`]): a shadow that says none ahead of its profile
    /// ([`Self::shadow_side`]) and, there, one whose set the filters
    /// emptied are asked nothing. A run put to its side's sessions rule or
    /// assignment asks ahead. `None` under every other binding: beside
    /// a live side that reads the ring, a side's shadow reads the place
    /// the two live sides state, or none ([`Self::unlent`]). Each side's
    /// shadow is asked by its own word: two that cut a request by two
    /// rules are each stated the places of their own heads.
    fn side_ring_profile(&self, at: u32, side: PairSide) -> Option<u16> {
        let sides = self.shadow_sides.get(at as usize)?;
        let shadow = sides[side.index()].index()?;
        let lives = live_sides(&self.bindings.get(at as usize)?.binding);
        let reads = |profile: u16| Some(self.profile_needs.get(usize::from(profile))?.ring);
        let alone = reads(shadow)? && !reads(lives[0])? && !reads(lives[1])?;
        alone.then_some(shadow)
    }

    /// [`Self::states_key_place`] by the two profiles of
    /// [`Self::ring_profiles`].
    pub(crate) fn key_place_of(&self, (own, decode): RingProfiles) -> bool {
        let marks = |at: Option<usize>| {
            let marks = at.and_then(|at| self.marks.get(at));
            marks.copied().unwrap_or_default()
        };
        let (own, decode) = (marks(own), marks(decode));
        (own.key_place() || decode.key_place()) && !(own.other_place() || decode.other_place())
    }

    /// Which sides of `model`'s pair the spec's target source holds to
    /// the worker a request names, the prefill's and then the decode's.
    /// A side reads the number where its profile holds a scorer that
    /// places by the routing value's own text on a ring
    /// ([`Scorer::places_by_key_text`]): the hash ring keyed by no prefix.
    /// Neither side where no such profile stands beside the source, and
    /// where the model's prefill resolves to no pair's binding. One lookup
    /// of the binding ([`Self::ring_profiles`]), asked by a pair's call
    /// under a document that names a target source.
    #[cfg(feature = "in-process")]
    pub(crate) fn names_worker_on(&self, model: &str) -> [bool; 2] {
        self.plain_sides(self.ring_profiles(model, Phase::Prefill))
    }

    /// [`Self::names_worker_on`] of the two profiles of a pair's binding:
    /// which of them is the hash ring keyed by no prefix.
    #[cfg(feature = "in-process")]
    fn plain_sides(&self, (prefill, decode): RingProfiles) -> [bool; 2] {
        // A binding that pairs names a decode profile: no other has sides.
        [decode.is_some() && self.plain(prefill), self.plain(decode)]
    }

    /// Whether the profile at `at` is the hash ring keyed by no prefix: it
    /// holds a scorer that places by the routing value's own text
    /// ([`Scorer::places_by_key_text`]). `false` for no profile.
    #[cfg(feature = "in-process")]
    fn plain(&self, at: Option<usize>) -> bool {
        let marks = at.and_then(|at| self.marks.get(at));
        marks.is_some_and(|marks| marks.key_place())
    }

    /// Which requests that the binding at `at` decides alone at `phase`
    /// the spec's target source holds to the worker each names: a single
    /// request, and a frame decided over one list. The number holds a
    /// request under the hash ring keyed by no prefix, as it holds a side
    /// of a pair ([`Self::names_worker_on`]): that is the policy that
    /// reads the header in a gateway. Under any other profile the request
    /// carries the header for nothing, and the profile's pick stands. No
    /// request where the binding's plan has no side for the phase.
    ///
    /// The binding's own profile answers for every request of the
    /// binding, as a pair's side does. Where it is that ring, a request
    /// that the binding's canary takes is decided over the one worker it
    /// names, as a canary decides over what the binding's own profile is
    /// handed.
    ///
    /// Where the canary's profile alone is that ring, the number holds the
    /// requests the canary takes and no other ([`NumberHolds::Taken`]):
    /// each request says by its tenant or by a header whether the canary
    /// takes it ([`Canary::told_by_request`]), and its caller asks the
    /// canary ahead of the request's decision. A canary by a share draws
    /// inside the decision, behind the number's read. So under such a
    /// canary the number holds every request of the binding: the decision
    /// picks the one worker the request names, whichever profile decides
    /// it.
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
        // The canary whose profile at the phase is that ring.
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

    /// [`Self::resolve`] at a pair's prefill for a request that found its
    /// own binding by what a binding's match reads of it
    /// ([`Self::binding_position_of`]): the binding at `at` in this
    /// generation, with its prefill profile. A pair's call that names its
    /// worker asks it what it asks a model's one binding, where the model's
    /// first binding asks a fact of the request and no one binding answers
    /// for the model.
    #[cfg(feature = "in-process")]
    fn prefill_at(&self, at: u32) -> Option<(&Entry, u16)> {
        let entry = self.bindings.get(at as usize)?;
        Some((entry, profile_index(&entry.binding, Phase::Prefill)?))
    }

    /// [`Self::names_worker_on`] for a request whose own binding stands
    /// at `at` ([`Self::prefill_at`]): that binding's two profiles answer,
    /// as they answer for a model the binding takes whole
    /// ([`Self::ring_profiles`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn names_worker_at(&self, at: u32) -> [bool; 2] {
        let Some((entry, prefill)) = self.prefill_at(at) else {
            return [false; 2];
        };
        let pair = paired(entry);
        let decode = pair.and_then(|pair| profile_index(&pair.binding, Phase::Decode));
        self.plain_sides((Some(usize::from(prefill)), decode.map(usize::from)))
    }

    /// [`Self::steers_all_vetoed`] for a request whose own binding stands
    /// at `at` ([`Self::prefill_at`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn steers_all_vetoed_at(&self, at: u32) -> bool {
        let entry = self.prefill_at(at);
        entry.is_some_and(|(entry, _)| entry.vetoed == AllVetoed::Steer)
    }

    /// [`Self::lifts_prefills`] for a request whose own binding stands at
    /// `at` ([`Self::prefill_at`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn lifts_prefills_at(&self, at: u32) -> bool {
        let entry = self.prefill_at(at);
        entry.is_some_and(|(entry, index)| entry.vetoed == AllVetoed::Steer && self.weighs(index))
    }

    /// Whether the binding of `model`'s pair steers a pool the overload
    /// veto empties ([`AllVetoed::Steer`]) and does not shed it: `false`
    /// where the model's prefill resolves to no binding. One lookup of the
    /// binding, asked off every decision that places: by the call of a pair
    /// that names its worker where no decode can be sent to.
    #[cfg(feature = "in-process")]
    pub(crate) fn steers_all_vetoed(&self, model: &str) -> bool {
        let entry = self.resolve(model, Phase::Prefill);
        entry.is_some_and(|(entry, _, _)| entry.vetoed == AllVetoed::Steer)
    }

    /// Whether the prefill profile of `model`'s pair places among the
    /// prefills over their thresholds too: its binding steers a pool the
    /// overload veto empties, and the profile weighs load against affinity
    /// by a gate of its own ([`Self::weighing_lift`]). `false` where the
    /// model's prefill resolves to no binding. One lookup of the binding,
    /// asked by the call of a pair that names its decode alone where no
    /// available prefill has a partner to count.
    #[cfg(feature = "in-process")]
    pub(crate) fn lifts_prefills(&self, model: &str) -> bool {
        let entry = self.resolve(model, Phase::Prefill);
        entry
            .is_some_and(|(entry, index, _)| entry.vetoed == AllVetoed::Steer && self.weighs(index))
    }

    /// [`Self::states_head_places`] by the two profiles of
    /// [`Self::ring_profiles`].
    pub(crate) fn head_rule_of(&self, (own, decode): RingProfiles) -> Option<HeadRule<'_>> {
        let own = self.head_places.get(own?)?;
        own.with(decode.and_then(|at| self.head_places.get(at)))
    }

    /// Whether a ring a request's caller lends places every request the
    /// profile at `at` decides: each scorer of the profile that reads a
    /// ring places by a request's heads, cut by one rule
    /// ([`HeadPlaces::Rule`]), and no binding runs the profile as a
    /// shadow. A request under any other profile may be stated no place.
    /// A profile of two rules is stated none, and so is one with a scorer
    /// that reads the ring by another place than a head's
    /// ([`Self::head_rule_of`]). A shadow is lent the ring by its live
    /// profile's word, and none beside a live profile that reads the ring
    /// by another place. A ring of the prefix form then keys the request
    /// by its own block hashes. This word compares no two profiles: it
    /// answers `false` for every shadow, one at its live profile's own
    /// depth too.
    ///
    /// The document's check asks this word over a catalog that lends its
    /// ring
    /// ([`StageRegistry::lending_rings`](crate::stages::StageRegistry::lending_rings)):
    /// it holds the prefix depths of every other profile to the view's
    /// blocks.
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

    /// How what makes a request of `phase` for `model` cuts it into the
    /// heads whose places it states on a ring its caller lends: the rule
    /// of a scorer of the profile that decides the request
    /// ([`Scorer::places_by_heads`]), or, for a pair asked at its prefill,
    /// of a scorer of its decode profile. [`Self::states_key_place`]
    /// answers for the plain ring by the same two profiles, and this is
    /// its mirror: every scorer of either that places by heads names the
    /// one rule, and no scorer of either reads a ring by another text. The
    /// answer is one list of places for a pair's two sides, so a side
    /// that reads no ring holds nothing back, and a pair of two depths or
    /// of two ring forms has no such list. `None` then, where each side
    /// is stated its own places
    /// ([`RequestFacts::decode_ring_positions`]), and where no binding
    /// matches. The scorers answered when the engine was built,
    /// and no stage is asked here. Only a request that lends a ring to a
    /// profile with no place for its key's text pays for the answer: one
    /// lookup of its binding, which names a pair's decode profile too.
    ///
    /// For a model whose first binding asks a fact of the request the rule
    /// is the model's: that of the first profile that reads a ring among
    /// the bindings its requests can take. Under a host that states a
    /// request's places by this answer, the validator holds every other
    /// profile those requests can be decided or asked by to the same rule.
    /// Every request of the model is stated its heads' places by that
    /// rule, and a request that a profile with no ring decides reads none
    /// of them. Under a host whose requests state the deciding profile's
    /// places, two bindings of the model may cut by two rules: the answer
    /// here stays the model's first profile's.
    #[must_use]
    pub fn states_head_places(&self, model: &str, phase: Phase) -> Option<HeadRule<'_>> {
        self.head_rule_of(self.ring_profiles(model, phase))
    }

    /// What `model`'s pair binding (`Self::pair_binding`) holds for
    /// `side`, one of [`PAIR_SIDES`]: the needs of that side's profile with
    /// its shadow's, and the profile's marks. Nothing where the model has
    /// no pair binding, and for the encode side of a `pd-pair` binding,
    /// which names none. One lookup of the binding answers both. Under
    /// `SHADOWED` the marks hold a scope to open where the side's shadow
    /// holds one ([`Self::with_shadow_scope`]).
    ///
    /// Where a request's facts choose among a model's pair bindings, no
    /// one binding answers for the model: the answer is the union over
    /// the pair bindings its requests can take
    /// ([`Self::asked_pair_side`]). Those bindings may name a decode
    /// profile each, and under `epd` an encode profile each. A pair's
    /// decision runs the profile of its request's own binding
    /// ([`Self::pair_entry_of`]), an encode request's pass too, and a
    /// host that asks ahead of a request is told what any of them reads.
    /// A decision whose own profile reads less is handed more than it
    /// reads: a decode worker's events, a prompt's overlap, the signal
    /// cells and the rows of vetoes are made for the union. Bindings that
    /// name one profile for a side answer for it as one binding does.
    ///
    /// Under a pair binding that says `override: allowed` the decode side
    /// holds every profile's needs and marks: a pair that names its
    /// profile is decided by it on that side. The encode side stays the
    /// binding's own.
    ///
    /// Under a pair binding that names a canary the side holds the reads of
    /// the canary's profiles too ([`Self::with_canary_reads`]): a pair the
    /// canary takes is decided by them.
    fn pair_side<const SHADOWED: bool>(&self, model: &str, side: Phase) -> (Needs, Marks) {
        match self.entry(model, Phase::Prefill) {
            Some(entry) => self
                .pair_side_of::<SHADOWED>(entry, side)
                .unwrap_or_default(),
            None => self.asked_pair_side::<SHADOWED>(model, side),
        }
    }

    /// [`Self::pair_side`] of one binding: what `entry` holds for `side`
    /// where its plan pairs. `None` where it does not, and for a side its
    /// plan names no profile for.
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

    /// The pair binding of `model` where one binding takes the model's
    /// every request: the binding its prefill lookup resolves to, where
    /// that binding's plan pairs (`pd-pair` or `epd`). Both sides of a pair
    /// decision run under it then ([`Self::decide_pair`]).
    #[cfg(any(test, feature = "in-process"))]
    fn pair_binding(&self, model: &str) -> Option<&Binding> {
        self.pair_entry(model).map(|entry| &entry.binding)
    }

    /// [`Self::pair_binding`] as the engine holds it: the binding beside
    /// its word for a pool a soft veto empties, which a pair's decode side
    /// is put to the all-vetoed rule by. Its prefill side is put to none.
    #[cfg(any(test, feature = "in-process"))]
    fn pair_entry(&self, model: &str) -> Option<&Entry> {
        self.entry(model, Phase::Prefill).and_then(paired)
    }

    /// `Self::pair_entry` by a request: the binding its prefill lookup
    /// resolves to by the request's own facts ([`Self::entry_of`]), where
    /// that binding's plan pairs. Each of a pair's decisions runs under it:
    /// the first one, and a decode decided after its prefill. Under a
    /// document that states no request field it is `Self::pair_entry` of
    /// the request's model. A pass that found the binding ahead of the
    /// labels' road lends it, and the lookup then runs nothing
    /// ([`Self::prefill_entry_of`]).
    #[inline(always)]
    fn pair_entry_of(&self, facts: &RequestFacts<'_>) -> Option<&Entry> {
        self.prefill_entry_of(facts).and_then(paired)
    }

    /// The pair binding that answers for `model` whatever a request of it
    /// states: the first binding its prefill lookup can take
    /// ([`Self::first_taker`]), where that binding's plan pairs. It answers
    /// for what a model's pair bindings state alike: the plan and the word
    /// for a pool the overload veto empties. Their decode profiles may
    /// differ under either plan, and their encode profiles under `epd`: no
    /// question of either is asked of it ahead of a request
    /// ([`Self::pair_side`]). Their labels may differ under either plan
    /// too: a pair's decision and an encode request's pass are held to
    /// those of the request's own binding. A decode decided after its
    /// prefill finds its request's own binding first
    /// ([`Self::pair_entry_of`]), and runs under this one where none of the
    /// model's pair bindings takes that request: its decode profile and its
    /// labels may then be others than the ones its first decision ran
    /// under.
    fn pair_first_taker(&self, model: &str) -> Option<&Entry> {
        self.first_taker(model, Phase::Prefill).and_then(paired)
    }

    /// Every pair binding a request of `model` can take: its one pair
    /// binding where one takes the model's every request
    /// ([`Self::pair_entry`]), and else each binding its requests can take
    /// whose plan pairs ([`Self::takers`]). It answers a question of a
    /// model alone that their prefill profiles answer apart, and that a
    /// call asks ahead of a request's facts: the answer then holds for
    /// whichever of them the request takes. None where no pair binding
    /// names the model.
    #[cfg(feature = "in-process")]
    fn pair_takers<'a>(&'a self, model: &'a str) -> impl Iterator<Item = &'a Entry> {
        let one = self.pair_entry(model);
        let asked = one.is_none().then(|| self.takers(model, Phase::Prefill));
        let asked = asked.into_iter().flatten();
        let asked = asked.filter_map(|(entry, _)| paired(entry));
        one.into_iter().chain(asked)
    }

    /// The profile that picked the decode side of a pair of `model`, by
    /// position: the decode profile of the first binding the model's
    /// prefill lookup can take ([`Self::first_taker`]), and that binding's
    /// one profile where it names no other. `None` where no binding names
    /// the model. A host asks it behind a pair's pick, to name the profile
    /// of the decode side.
    ///
    /// Where a request's facts choose among the model's pair bindings, the
    /// first of them answers where those name one decode profile: under a
    /// document no two pair bindings of which name one each for one
    /// request. Under any other document such a model is answered `None`,
    /// under either plan ([`Self::decode_by_request`]),
    /// and the pair's request says which binding decided it
    /// ([`Self::decode_profile_by`]). The lookup is this question's own
    /// ([`Self::first_decoder`]): it finds a binding as every question of
    /// a model does, and only its miss reads the document's word.
    #[cfg(feature = "in-process")]
    pub(crate) fn decode_profile_of(&self, model: &str) -> Option<u16> {
        let binding = &self.first_decoder::<false>(model)?.binding;
        Some(binding.decode_profile.unwrap_or(binding.profile))
    }

    /// [`Self::decode_profile_of`] by a pair's request, where no one
    /// binding answers for its model: the decode profile of the binding
    /// the request of `facts` takes at its prefill, which decided the
    /// pair ([`Self::asked_decode_binding`]). `None` where no binding
    /// names the model.
    #[cfg(feature = "in-process")]
    pub(crate) fn decode_profile_by(&self, facts: &RequestFacts<'_>) -> Option<u16> {
        let binding = &self.asked_decode_binding(facts)?.binding;
        Some(binding.decode_profile.unwrap_or(binding.profile))
    }

    /// What some decision of `phase` may read, over every binding that
    /// covers the phase: the host's answer to "does any regular placement
    /// read the request text" and its kin, read at apply. A single decision
    /// over a host's worker lists skips its list's affinity table on this
    /// answer alone, so it never says less than [`Self::needs_for`] says of
    /// a request of the phase. A binding that says `override: allowed`
    /// counts here with every profile's needs, for each phase it covers.
    pub fn needs_for_phase(&self, phase: Phase) -> Needs {
        self.phase_needs[slot(phase)]
    }

    /// What a host must feed, as rows: one for each model glob the bindings
    /// write and each phase with something to feed, in the bindings' order.
    /// A row is an obligation and not the
    /// lookup: a host that feeds, for a model and a phase, every row whose
    /// glob matches the model feeds what any decision of that model and
    /// phase reads ([`Self::needs_for`]), and copies neither the bindings'
    /// order nor the pair's rule. The union feeds over where an earlier
    /// binding with fewer needs shadows a later one.
    ///
    /// A binding's row is its live, shadow and canary stages, its sessions
    /// rule and the fact of a request its `match` reads, for each phase it
    /// covers. A pair's decode profile is a decode row of the
    /// pair binding's glob, whichever binding a decode lookup resolves to,
    /// and an `epd` pair's encode profile an encode row of it the same way.
    /// Two bindings of one glob write one row a phase. A binding that says
    /// `override: allowed` writes every profile's needs in its rows.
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
                    // With the fact of a request the binding's `match`
                    // reads, where it states one.
                    needs = own
                        .or(self.shadow_needs(binding, phase))
                        .or(session_needs(binding, phase))
                        .or(self.asked_needs_at(at));
                    if entry.override_allowed {
                        needs = needs.or(every);
                    }
                    needs = self.with_canary_needs(entry.canary.as_ref(), needs);
                }
                // The decode side of every pair this binding's prefill
                // lookup starts, and the encode side of an `epd` pair, each
                // with that side's shadow, and with the binding's canary:
                // a pair it takes is decided by its profiles on that side.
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

    /// The needs of the shadow profile `binding` names for `phase`
    /// ([`shadow_index`]), nothing where it names none.
    fn shadow_needs(&self, binding: &Binding, phase: Phase) -> Needs {
        shadow_index(binding, phase)
            .and_then(|index| self.profile_needs.get(usize::from(index)))
            .copied()
            .unwrap_or_default()
    }

    /// `marks` with a scope to open where the shadow profile `binding`
    /// names for `phase` holds one ([`shadow_index`],
    /// [`Marks::with_scope_of`]): a single's, or a side's of a pair. The
    /// shadow reads the rows its live decision read, so a host writes them
    /// for the two.
    fn with_shadow_scope(&self, binding: &Binding, phase: Phase, marks: Marks) -> Marks {
        let shadow = shadow_index(binding, phase);
        let shadow = shadow.and_then(|index| self.marks.get(usize::from(index)));
        shadow.map_or(marks, |own| marks.with_scope_of(*own))
    }

    /// The first binding that matches, as the spec orders them, and as the
    /// spec declared it: a sessions rule reads back with the assignment the
    /// document names, whichever assignment the engine places by.
    ///
    /// `None` too for a model whose first binding asks a fact of the
    /// request beside its model and its phase: no one binding takes the
    /// model's every request, and a request's own binding is found where
    /// the request is decided.
    pub fn binding(&self, model: &str, phase: Phase) -> Option<&Binding> {
        self.entry(model, phase).map(|entry| &entry.binding)
    }

    /// Whether the picker of the profile at `position` leaves the placement
    /// to its binding's sessions rule ([`Picker::by_assignment`]): the mark
    /// the engine kept of the profile where it was built, read at no
    /// decision. `false` where the engine holds no profile there.
    #[cfg(feature = "in-process")]
    pub(crate) fn placed_by_rule(&self, position: u16) -> bool {
        let marks = self.marks.get(usize::from(position));
        marks.is_some_and(|marks| marks.by_assignment())
    }

    /// Whether a sessions rule of this engine can stand over a picker that
    /// picks by itself, as an override of it: some binding names a rule,
    /// and some profile's picker does not leave its placement to one
    /// ([`Self::placed_by_rule`]). One word of the build for the whole
    /// document, whichever binding or canary runs such a profile. `false`
    /// says that no decision of this engine is a rule's override of a
    /// picker.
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

    /// The position of the first matching binding in this generation: by
    /// the table where the engine holds one ([`ByModel::find`]), and by a
    /// walk of the bindings where it holds none ([`Self::walked`]).
    pub(crate) fn binding_position(&self, model: &str, phase: Phase) -> Option<u32> {
        let at = match &self.by_model {
            Some(by_model) => by_model.find(&self.bindings, model, phase),
            None => self.walked(model, phase),
        };
        at.and_then(|at| u32::try_from(at).ok())
    }

    /// The place of the first binding that matches a request of `model`
    /// at `phase`, by a walk of the bindings in the document's order
    /// ([`Self::walk`]).
    #[inline(always)]
    fn walked(&self, model: &str, phase: Phase) -> Option<usize> {
        self.walk(model, phase).map(|(at, _)| at)
    }

    /// The first binding that matches a request of `model` at `phase`,
    /// with its place, under a document that the engine walks: none of its
    /// bindings asks a fact of the request.
    ///
    /// One test stands ahead of the walk. Where the document's first
    /// binding is of every model and its plan has a profile for the phase
    /// ([`Self::every_model`]), that binding is the answer: no binding is
    /// passed and no model's text is read.
    ///
    /// The walk is a plain loop, read inside each caller: the model and
    /// the phase stay in registers there. A walk that stands apart as a
    /// function of its own costs a spec of several bindings a call at
    /// each lookup, and one that is handed its state through its caller's
    /// memory costs more.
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

    /// The cap of each list of rows a host names again for the shadow of
    /// the binding at `at` ([`ShadowRows::Own`]): the shadow profile's
    /// own, as [`Self::affinity_rows_cap`] says a live profile's. `0` where the
    /// binding names no shadow. A host asks it where it names such rows,
    /// and for no other decision.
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

    /// The position of the pair binding a decode decided after its prefill
    /// is kept under ([`Self::decide_decode`]): the binding the call's
    /// request resolves to at the prefill phase by its own facts
    /// ([`Self::binding_position_of`]), whatever phase the call states. The
    /// call runs under that binding too ([`Self::decode_again`]). It is the
    /// binding the pair's first decision ran under where the call states
    /// again what that request stated to a binding's match, and a pair's
    /// two records then name one binding. A host names that call's
    /// sampled record by this position.
    /// `None` where the prefill lookup finds no pair: the call then runs
    /// under the first binding its model's requests can take, where that
    /// one pairs ([`Self::pair_first_taker`]), and its record names no
    /// binding.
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

    /// Whether a request of `model` at `phase` is a side of a pair: the
    /// first binding that matches, by the phase's own lookup, states a plan
    /// that decides the phase with its pair ([`Plan::pairs`]). Any other
    /// request stands alone, and one that no binding matches does too: one
    /// profile decides it over the one list of its phase. Where a request's
    /// facts choose among the model's bindings, the first of them answers
    /// ([`Self::first_taker`]). They state one plan.
    #[cfg(feature = "in-process")]
    pub(crate) fn pairs(&self, model: &str, phase: Phase) -> bool {
        self.first_taker(model, phase)
            .is_some_and(|entry| entry.binding.plan.pairs(phase))
    }

    /// The shadow word of the binding at `at`, where its shadow is asked
    /// ([`Self::shadow`], and [`Self::shadow_side`] for a pair's): the
    /// binding's position in this generation, and how that shadow reads
    /// the rows a host handed the live decision ([`ShadowRows`]). `None`
    /// where the binding names no shadow: one read says so, and a host
    /// orders such a request as it does under a generation that shadows
    /// nowhere.
    pub(crate) fn shadow_at(&self, at: u32) -> Option<(u32, ShadowRows)> {
        let rows = *self.shadow_rows.get(at as usize)?;
        // A single's placing stands where the build found the shadow
        // profile free to run beside the live one. A pair's word says
        // the same of a side of it.
        if rows != ShadowRows::Sides {
            let &(placing, _) = self.shadow_rules.get(at as usize)?;
            placing?;
        }
        Some((at, rows))
    }

    /// [`Self::shadow_at`] for the binding a request of `phase` for
    /// `model` resolves to.
    pub(crate) fn shadow_for(&self, model: &str, phase: Phase) -> Option<(u32, ShadowRows)> {
        self.shadow_at(self.binding_position(model, phase)?)
    }

    /// The word a host keeps of a list's model in its shadow word's place,
    /// where its own lookup of the model's binding found `at`
    /// ([`Self::binding_position`]): that binding's shadow word
    /// ([`Self::shadow_at`]), and for a model whose requests are named
    /// their holders by the request ([`Self::names_by_request`]) the word
    /// that says so ([`Self::BY_REQUEST`]). A model one of whose bindings
    /// names a canary beside a request field has a word of its own
    /// ([`Self::SECOND_BY_REQUEST`]), and so has one whose binding names a
    /// single's shadow there ([`Self::SHADOW_BY_REQUEST`]). No one binding
    /// takes such a model's every request, so the lookup of the model
    /// alone misses, and the word is found on that miss: a model one
    /// binding takes whole pays nothing for it.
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

    /// Whether the single shadow of the binding at `at` is known to be
    /// held to the test of a row its live profile is held to
    /// ([`Self::keeps_for`]): the two profiles' tests are one as far as
    /// the build can tell ([`Held::same_test`]), and both stand under the
    /// key's mark or neither does. Two profiles whose filters are asked
    /// by a call each are told apart, two of one rule too
    /// ([`Held::Called`]). The shadow's word ([`ShadowRows::of`]) compares
    /// the two tests under a cap that can fill alone, where a naming is
    /// held to its profile's test. A host that holds a naming to that
    /// test under any cap asks this beside the word. `false` where the
    /// binding names no single shadow.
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

    /// The profile a request resolves to for its phase. `None` when no
    /// binding matches the model with a profile for that phase.
    /// `None` too for a model whose first binding asks a fact of the
    /// request: its requests resolve to more than one profile
    /// ([`Self::binding`]).
    pub fn profile_for(&self, model: &str, phase: Phase) -> Option<(u16, &Profile)> {
        self.resolve(model, phase)
            .map(|(_, index, profile)| (index, profile))
    }

    /// The warm-up ruling a decision of `phase` for `model` applies: the one
    /// its profile's warm-up stages rule by, `None` where that profile holds
    /// no such stage, where two of them rule by different numbers, or no
    /// binding matches. A host that names a pool's warming rows enters it
    /// ([`WarmUpRule::list_warming_rows`]): it names a pool by one ruling, and
    /// a profile that applies two is named no rows
    /// ([`Self::affinity_rows_cap`]). When a request chooses the binding,
    /// the first profile that reads holders supplies the rule for this table.
    ///
    /// Under a binding of one profile whose canary profile alone reads who
    /// holds a prompt, the ruling is the canary profile's: the pool's one
    /// table is read by that profile's words
    /// ([`Self::affinity_rows_cap`]).
    pub fn warm_up_rule_for(&self, model: &str, phase: Phase) -> Option<WarmUpRule> {
        let (_, index, _) = self.holders(model, phase)?;
        self.named_by[usize::from(index)].rule
    }

    /// The ruling a host reads a pool's warming rows by, for the decisions
    /// of `phase` for `model`: the live profile's
    /// ([`Self::warm_up_rule_for`]) and, where that profile rules by none and
    /// its binding's shadow is named rows of its own, the shadow
    /// profile's. A live profile that rules by none reads no warming row,
    /// so the rows it is handed do not move. Under a binding whose canary
    /// profile alone reads who holds a prompt it is that profile's ruling,
    /// by the first word: the binding of such a canary names no shadow.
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

    /// Whether the profile that answers for the holders of `model`
    /// ([`Self::holders`]) reads sent prefixes: a stage of it reads them,
    /// in the rows its decisions are named ([`Self::affinity_rows_cap`])
    /// or, where it is named no row, in the column it is handed whole.
    /// The answer is of what the build kept: the in-process engine asks
    /// it as it reads a pool's table, and no stage is asked again. Under
    /// a tree index a table that is handed its column whole asks its host
    /// for the place's token tree by this word: a request decided inside
    /// that tree reads its sent prefixes there, and no record.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn reads_sent_for(&self, model: &str, phase: Phase) -> bool {
        self.needs.sent_prefixes
            && self
                .holders(model, phase)
                .is_some_and(|(_, index, _)| self.named_by[usize::from(index)].sent)
    }

    /// Whether that profile reads a request's holders from the record of
    /// sent prefixes alone: a scorer of it reads the record, as the prefix
    /// stage does under the source that reads the record alone, and no
    /// prefix stage reads the index. A host names the record's holders
    /// ahead of the index's then, and the engine over worker lists reads
    /// and writes its record for every worker of that profile's list,
    /// whatever the index holds for the worker. One prefix stage that
    /// reads cache events
    /// keeps the index's holders first, whatever another reads: under a
    /// cap it would lose them. For a single request of token ids under a
    /// model whose index holds a block they are the only holders named,
    /// but where its host lends a placement map under a hash index: that
    /// map then names it alone. A stage that reads cache events for a
    /// row's warm-up reads no holder and turns nothing here. The engine
    /// over worker lists reads the record so for a column, and for a
    /// decision that is named its rows under a hash index where no
    /// placement map is lent for it: under a tree index such a decision
    /// reads no record, and asks [`Self::reads_tree_alone_for`].
    /// Kept at the build, as [`Self::reads_sent_for`] is.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn reads_sent_alone_for(&self, model: &str, phase: Phase) -> bool {
        self.holders(model, phase)
            .is_some_and(|(_, index, _)| self.named_by[usize::from(index)].sent_alone)
    }

    /// Whether that profile reads a request's holders in a tree alone: its
    /// scorers read sent prefixes alone ([`Self::reads_sent_alone_for`]),
    /// and no stage of it reads a request's holders from the cache events,
    /// be it a scorer, a filter or the picker. The engine over worker
    /// lists reads the word where it names the profile its rows under a
    /// tree index. The index names such a request no holder then, and the
    /// request's token tree is asked for beside an index. One stage that
    /// reads the index's holders keeps the lookup, whatever another reads.
    /// Kept at the build, as [`Self::reads_sent_for`] is.
    #[cfg(feature = "in-process")]
    pub(crate) fn reads_tree_alone_for(&self, model: &str, phase: Phase) -> bool {
        self.holders(model, phase)
            .is_some_and(|(_, index, _)| self.named_by[usize::from(index)].tree_alone)
    }

    /// Each binding of `pd-pair` or `epd` behind a `single` binding that can be the first to match
    /// a pair of a model the two share: its place, and the place of the first such `single`
    /// binding. A pair is found by its prefill, which a `single` binding takes as a single
    /// request's, so the pair is declined there; an encode request is found the same way
    /// ([`Self::binds_epd`]). The engine warns of each (`InProcess::warn_of_start`).
    ///
    /// A `single` binding is not named where a binding ahead of it asks nothing of a request and
    /// names every model of it, or of the pair's binding ([`Binding::names_every_model_of`]): that
    /// binding takes those prefills first. No request is read, so a `single` binding that asks
    /// more of a request than its model is named though it takes fewer pairs.
    ///
    /// The walk ends at the last pair's binding and finds each binding's first taker once: it
    /// costs the square of the bindings' count at most, and one step a binding where every pair's
    /// binding comes first or none is written.
    #[cfg(feature = "in-process")]
    pub(crate) fn pairs_behind_singles(&self) -> Vec<(usize, usize)> {
        let pairs = |entry: &Entry| entry.binding.plan != Plan::Single;
        let Some(last_pair) = self.bindings.iter().rposition(pairs) else {
            return Vec::new();
        };
        let binding = |at: usize| &self.bindings[at].binding;
        // The `single` bindings passed that no binding ahead of them shields, and the bindings
        // passed that ask nothing of a request: each of the second kind takes every prefill of
        // the models it names.
        let mut singles = Vec::new();
        let mut unasking = Vec::new();
        let mut behind = Vec::new();
        for (place, entry) in (0_u32..).zip(&self.bindings[..=last_pair]) {
            let at = place as usize;
            let own = &entry.binding;
            // The first binding passed that takes each prefill of this binding's models.
            let first_taker = |unasking: &[usize]| {
                let mut ahead = unasking.iter().copied();
                ahead.find(|&taker| binding(taker).names_every_model_of(own))
            };
            if own.plan == Plan::Single {
                if first_taker(&unasking).is_none() {
                    singles.push(at);
                }
            } else if !singles.is_empty() {
                // A `single` binding behind this binding's taker is not reached by its pairs.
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

    /// For a side that reads sends, whether it reads them alone and the accounting time in ms.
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

    /// The record of sent prefixes a host keeps for a pool, for the
    /// decisions of `phase` for `model`: `None` where it keeps none, and
    /// whether the reader of a single decision over the pool reads sent
    /// prefixes alone. The record's holders are named ahead of the
    /// index's then, where a decision reads the record, and the record
    /// speaks to that decision for every worker of the pool. It
    /// is the live profile's word ([`Self::reads_sent_for`],
    /// [`Self::reads_sent_alone_for`]) and, where that profile is named
    /// no row and its binding's shadow is named rows of its own, the
    /// shadow profile's. A live profile that is named no row and reads
    /// no sent prefix reads nothing of the record its pool keeps there.
    /// A document that names no such shadow keeps none there. A shadow
    /// is named no such rows where a live profile reads the record of
    /// the same model ([`live_reader_beside`]): the entries kept for a
    /// shadow share a bound with no live reader's.
    ///
    /// The decode pool checks the live profile, then the pair's decode side, then the shadow.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn pool_record_for(&self, model: &str, phase: Phase) -> Option<bool> {
        if self.reads_sent_for(model, phase) {
            return Some(self.reads_sent_alone_for(model, phase));
        }
        if phase == Phase::Decode && self.side_reads_sent(model, phase) {
            return Some(false);
        }
        // The shadow's rows are its own with another record than the
        // live profile's only where that profile is named no row
        // ([`ShadowRows::of`]).
        let (at, rows) = self.shadow_for(model, phase)?;
        if rows != ShadowRows::Own {
            return None;
        }
        let shadow = self.bindings.get(at as usize)?.binding.shadow?;
        let by = self.named_by.get(usize::from(shadow))?;
        by.sent.then_some(by.sent_alone)
    }

    /// Says the accounting time of the profile at `at`, in the spec's
    /// order: `within` milliseconds, the longest any `prefix-affinity`
    /// stage of it writes above zero. The validator calls it behind the
    /// build, as it sets a profile's marks: the time is the document's
    /// word, and no stage is asked it. An engine built by hand says none.
    /// The index is the validator's own: one the engine does not hold is
    /// a bug, and a debug build refuses it.
    pub(crate) fn accounts_within(&mut self, at: usize, within: u32) {
        let named = self.named_by.get_mut(at);
        debug_assert!(named.is_some(), "profile {at} is not built");
        if let Some(named) = named {
            named.accounting = within;
        }
    }

    /// Says which profiles read who holds a prompt by rows of their own,
    /// under a document that matches by a fact of the request: `sets`
    /// holds, by a profile's place, zero or the number of the profile's
    /// set, from one. The profiles of a set are named alike, and a host
    /// keeps a table of holders for each set beside the one it keeps of a
    /// list by its model. The validator calls it behind the build, over a
    /// catalog that says its host reads holders by the profile
    /// (`StageRegistry::reading_holders_by_profile`). An engine it is not
    /// called on names each profile's rows from the list's one table.
    pub(crate) fn rows_apart(&mut self, sets: &[u16]) {
        for (word, &set) in self.rows_word.iter_mut().zip(sets) {
            if set != 0 {
                *word = set + 1;
                self.most_rows = self.most_rows.max(set + 1);
            }
        }
    }

    /// The words a host names the later set of rows `rows` by
    /// ([`Self::rows_apart`]): those of the set's first profile, as every
    /// profile of a set is named alike. `None` where no profile reads
    /// such a set.
    #[cfg(feature = "in-process")]
    pub(crate) fn rows_named_by(&self, rows: u16) -> Option<&NamedBy> {
        let at = self.rows_word.iter().position(|&word| word == rows)?;
        self.named_by.get(at)
    }

    /// The highest word of rows a profile of the document has: 2 and
    /// above where a profile reads rows of its own ([`Self::rows_apart`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn most_rows(&self) -> u16 {
        self.most_rows
    }

    /// The accounting time, in milliseconds, of the profile that answers
    /// for the holders of `model` at `phase` ([`Self::holders`]): `0`
    /// where it writes none, and where no binding matches. Under a time
    /// the engine over worker lists reads and writes its record of sent
    /// prefixes for every worker of a list whose model's index holds a
    /// block, and reads a placement while it is inside the time: what the
    /// router decided and the engines have not yet reported. It is the
    /// classic policy's `selection_accounting_ttl_ms`. The pool's table
    /// reads the word once, beside the record's
    /// ([`Self::pool_record_for`]), and of the same profile: where the
    /// model's first binding asks a fact of the request, the first of its
    /// bindings whose profile reads who holds a prompt, and under a canary
    /// that alone reads who holds a prompt, the canary's. A binding's
    /// shadow reads under no time.
    #[cfg(feature = "in-process")]
    pub(crate) fn accounting_for(&self, model: &str, phase: Phase) -> u32 {
        self.holders(model, phase).map_or(0, |(_, index, _)| {
            self.named_by[usize::from(index)].accounting
        })
    }

    /// The cap of each list of rows a host names in the affinity column's
    /// place for a decision of `phase` for `model`, where the profile that
    /// decision resolves to reads the column by its own stages and its
    /// warm-up stages rule by one ruling: that profile's sample
    /// ([`Self::sample_for`]), and [`u32::MAX`] where it takes none or a
    /// scorer of it weighs every holder
    /// ([`Scorer::weighs_every_holder`]). A sample caps how many rows are
    /// named and decides nothing else: a profile that takes none reads
    /// every row, so it is named every holder and every warming row. So
    /// is a profile that keeps its sample under such a scorer: both lists
    /// join its draw where neither is longer than the sample, and past it
    /// the request is read whole. `0` otherwise, where the profile
    /// shows its rows to a plugin, whose stage reads the column whole, and
    /// where no binding matches: such a decision is named no row and
    /// handed the column where its needs declare it. The profile answers
    /// for itself here: [`Self::needs_for`] is merged over a pair's two
    /// phases and a binding's sessions rule, and says where to ask. The cap
    /// is the profile's own, said once at the build: a decision reads it.
    ///
    /// When a request chooses the binding, the first profile that reads holders
    /// supplies the cap. Only `single` profiles can have separate tables.
    ///
    /// Under a binding of one profile whose canary profile alone reads who
    /// holds a prompt, the cap is the canary profile's, as every word a
    /// host reads the list's table of holders by is. The binding's own
    /// profile reads no row there, so the one table is the canary
    /// profile's, and a request is named rows where the canary decides
    /// it. [`Self::decide`] asks no canary: a host that decides by it
    /// names no row at such a place.
    pub fn affinity_rows_cap(&self, model: &str, phase: Phase) -> u32 {
        self.holders(model, phase)
            .map_or(0, |(_, index, _)| self.named_by[usize::from(index)].cap)
    }

    /// Whether the rows a host names for a decision of `phase` for `model`
    /// join a draw of the profile whose cap [`Self::affinity_rows_cap`]
    /// answers, over a list of `rows` rows: the picker takes them
    /// ([`Picker::joined_by_named`]), and a list of that size is the
    /// profile's to draw from ([`Self::drawn_for`] reads the same floor).
    /// The join asks that profile's filters about each holder named, so a
    /// host whose naming may hide a holder behind refused ones can leave
    /// that question to the draw ([`AffinityRows::asks_again`]). Under any
    /// other picker no filter is asked about a row named, and a smaller
    /// list is written whole and asked no draw: the host asks the pass's
    /// test itself ([`Self::keeps_for`]). `false` where no binding matches.
    #[cfg(feature = "in-process")]
    pub(crate) fn affinity_rows_join(&self, model: &str, phase: Phase, rows: usize) -> bool {
        self.holders(model, phase)
            .is_some_and(|(_, index, profile)| {
                let from = self.written_from.get(usize::from(index));
                profile.picker.joined_by_named() && from.is_some_and(|&from| rows >= from)
            })
    }

    /// The model's first holder profile may differ from the request's own profile.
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

    /// Whether `facts`' prefill side looks up holders, by the profile that decides it.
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

    /// [`Self::states_prefill`] out of line, for the encode pass. That pass
    /// is one large function: with the lookup's body inlined in it, its
    /// placing call ran two more instructions a worker in a loop over its
    /// rows, by the count. A call leaves the pass no larger than it stood.
    #[cfg(feature = "in-process")]
    #[inline(never)]
    pub(crate) fn encode_states_prefill(&self, model: &str) -> bool {
        self.states_prefill(model)
    }

    /// Whether the profile of `model` reads who holds a prompt at the
    /// prefill phase, for a road that goes on to ask its lists by the
    /// answer: [`Self::profile_reads_affinity`], behind a word of the
    /// document that answers as it for every model. That word is said
    /// where every binding of the phase up to the first that names every
    /// model reads by its own profile, and one does name every model: no
    /// model is then left without a binding, and the lookup answers yes
    /// for each. [`Self::states_prefill`] stands on the looser word, which
    /// answers yes for a model that no binding names too.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn reads_holders_at_prefill(&self, model: &str) -> bool {
        self.every_prefill_reads_holders || self.profile_reads_affinity(model, Phase::Prefill)
    }

    /// The document's word that [`Self::states_prefill`] stands on, for the
    /// cases that pin where the build says it.
    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn prefills_read_holders(&self) -> bool {
        self.prefills_read_holders
    }

    /// The document's word that [`Self::reads_holders_at_prefill`] stands
    /// on, for the cases that pin where the build says it.
    #[cfg(all(test, feature = "in-process"))]
    pub(crate) fn every_prefill_reads_holders(&self) -> bool {
        self.every_prefill_reads_holders
    }

    /// Whether a count of sends of this engine credits a send's remainder
    /// ([`DispatchCredit::credits_remainder`]): the test a dispatch asks
    /// before it reads a holding ([`Self::dispatched_held`]). `false` for
    /// a document none of whose profiles both writes the credit and reads
    /// a count: such a profile builds none, whatever it writes. A single
    /// request decided inside a lent placement map states its pick's head
    /// by this word ([`OverlapSource::Map`]), and by no other. Every count
    /// is told every dispatch, whichever profile reads it: a binding's
    /// own, its canary's, its shadow's or another binding's. So the head
    /// is stated wherever a count would read it, as a tree's match is, and
    /// a count that credits no remainder books the send whole.
    ///
    /// [`OverlapSource::Map`]: super::decision::OverlapSource::Map
    #[cfg(feature = "in-process")]
    pub(crate) fn credits_a_remainder(&self) -> bool {
        self.sent_credits
            .iter()
            .any(|count| count.credits_remainder())
    }

    /// Whether the requests of `model` at `phase` are named their holders
    /// by the request ([`Self::names_holders`]): no one binding takes the
    /// model's every request, and a binding its requests can take names
    /// a profile that reads who holds a prompt ([`Self::holders`]). A
    /// host keeps that word of the model for a list
    /// ([`Self::list_word_at`]), and asks each request of it its own.
    #[cfg(any(test, feature = "in-process"))]
    pub(crate) fn names_by_request(&self, model: &str, phase: Phase) -> bool {
        self.resolve(model, phase).is_none() && self.asked_holders(model, phase).is_some()
    }

    /// Whether a single request of `model` that states a route's rule is
    /// held to the workers the rule takes ahead of its first decision at
    /// `phase`: the word of the profile the model's one binding names for
    /// the phase, and of its canary's ([`Self::holds_ahead_of`]). A
    /// profile holds such a request where its picker takes turns
    /// ([`Picker::takes_turns`]): the picker's own word, as the build read
    /// it. [`HeldAhead::Yes`] then says whether that picker is the crate's
    /// own rotation, by the word of the builder that made the engine's
    /// pickers ([`Self::made_by_a_catalog`]): the mark a whole pass reads
    /// before it turns a set by its key. The rotation's pick among a set
    /// of workers ([`Picker::pick_among`]) turns that set's own rotation,
    /// as its whole decision's pick does, and no word a host's own picker
    /// says of itself tells as much of it.
    ///
    /// A profile holds one too, with no rotation, where its picker keeps
    /// no order and one of its scorers orders a single request's rows by a
    /// figure it takes over them ([`Scorer::orders_by_its_rows_at`]), as the
    /// build read it: either word holds a single request that states a
    /// route's rule to the workers the rule takes.
    ///
    /// No stage is asked here, so no stage's fault reaches a request by
    /// this question. Where no one binding answers for the model, under a
    /// document that asks a request a fact ([`Self::matches_requests`]),
    /// the answer is [`HeldAhead::ByRequest`]: the model's first binding
    /// may ask one ([`Self::binding`]), its requests then resolve to more
    /// than one profile, and no fact of a request is made here to find its
    /// own. Such a request is asked by its own facts ([`Self::turns_by`]).
    /// A model one binding of which takes its every request answers here
    /// whatever the document asks of another, so its request pays no
    /// second lookup. Under any other document a model no binding takes
    /// is answered [`HeldAhead::No`]. The call that places a request asks
    /// it of a single request that states a route's rule, once, ahead of
    /// that request's first decision. Under a document none of whose
    /// profiles holds such a request the answer is one read of the
    /// build's mark, and this question looks no binding up.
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

    /// [`Self::turns_for`] by a request: the same word for the binding
    /// the request of `facts` resolves to, at the facts' own phase
    /// ([`Self::resolve_of`]), with whether every profile that may decide
    /// the request picks by the crate's own rotation. It answers a request
    /// of a model whose first binding asks a fact of the request, where
    /// the model's own question answers [`HeldAhead::ByRequest`]: such a
    /// request is held to the workers its route's rule takes by the word
    /// of its own binding's profile, and of that binding's canary's, as a
    /// request of any other model is by its model's.
    ///
    /// `facts` are what a binding's match reads, stated with no request
    /// made. The call that places the request states them as its own, the
    /// ones its decision's making states behind them, so the hold and the
    /// decision find one binding. `None` where no binding takes the facts,
    /// and where no profile that may decide the request holds one. No
    /// stage is asked here either.
    #[cfg(feature = "in-process")]
    pub(crate) fn turns_by(&self, facts: &RequestFacts<'_>) -> Option<bool> {
        if !self.some_hold_ahead {
            return None;
        }
        let (entry, index, _) = self.resolve_of(facts, facts.phase)?;
        self.holds_ahead_of(entry, index, facts.phase)
    }

    /// What holds a single request that `entry`'s binding takes at
    /// `phase`, where the binding's own profile stands at `index`:
    /// [`Self::holds_ahead_at`] of that profile, and of the profile its
    /// canary names for the phase. A request the canary takes is decided by
    /// the canary's profile ([`Canary::takes`]). A share is drawn by the
    /// request's key or its seed, which no hold states. A canary by tenants
    /// or by a header could be asked of the facts a request's own hold
    /// states, and is not: it holds as a share does. So the request is held
    /// where either profile holds one, as a pair is by each profile that
    /// may decide a side of it ([`Self::pair_held_for`]): where the other
    /// then decides it, it is decided among its rule's workers, and it pays
    /// the rule's pass ahead. The rotation is said where both pick by it. A
    /// canary whose profile the engine does not hold decides no request
    /// ([`Self::place`]), and is not read. Built into its two callers.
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

    /// What [`Self::turns_for`] answers for the profile at `index`, by the
    /// two words the build read of it: whether its picker takes turns,
    /// with whether that picker is the crate's own rotation, or whether
    /// one of its scorers orders a single request's rows. Built into its
    /// callers.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    fn holds_ahead_at(&self, index: u16) -> Option<bool> {
        let at = usize::from(index);
        if self.takes_turns[at] {
            return Some(self.set_turns[at]);
        }
        self.orders_by_rows[at].then_some(false)
    }

    /// Whether the profile `profile` names holds a single request that
    /// states a route's rule by a scorer's word: what [`Self::turns_for`]
    /// answers yes with no rotation by, for a model whose every request
    /// resolves to that profile. Its picker takes no turns, and one of its scorers
    /// orders a single request's rows by a figure it takes over them
    /// ([`Scorer::orders_by_its_rows_at`]). Two reads of the build's tables
    /// and no binding looked up, for a caller that holds the profile of a
    /// list's bare word already ([`Self::alone_for`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn held_by_rows(&self, profile: AloneProfile) -> bool {
        let at = usize::from(profile.0);
        !self.takes_turns[at] && self.orders_by_rows[at]
    }

    /// Whether any profile holds a pair that states a route's rule, bound
    /// or not: the build's mark, one read. Under a document where none
    /// does, the call that places a pair or an encode request opens no
    /// hold for a route's rule ([`Self::pair_held_for`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn some_hold_a_pair(&self) -> bool {
        self.some_hold_a_pair
    }

    /// Whether any profile holds a single request that states a route's
    /// rule ahead of its first decision, bound or not: its picker takes
    /// turns, or one of its scorers orders a single request's rows by a
    /// figure over them. The build's mark, one read. Under a document
    /// where none does, [`Self::turns_for`] answers `None` for every model,
    /// and the call that places a single request opens no hold for a
    /// route's rule.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) const fn some_hold_ahead(&self) -> bool {
        self.some_hold_ahead
    }

    /// Whether a picker that may decide a side of a pair of `model` takes
    /// turns ([`Picker::takes_turns`]), each by the build's reading, as
    /// [`Self::turns_for`] reads one: the prefill profile's or the decode
    /// profile's of a pair binding the model's requests can take
    /// ([`Self::pair_takers`]), or of that binding's canary
    /// ([`Canary::sides`]). `false` where no pair binding matches. One
    /// decision of a pair turns both of its lists, so either side's word
    /// holds the two. The call that places a request asks it of a pair and
    /// of an encode request that state a route's rule and name no worker,
    /// once, ahead of the first decision. Under a document none of whose
    /// pickers takes turns it looks no binding up.
    ///
    /// The call asks ahead of its request's facts, so the answer is one
    /// for the model. A pair its binding's canary takes is decided by the
    /// canary's profiles. Where a request's facts choose among a model's
    /// pair bindings, a pair is decided by the profiles of the binding it
    /// takes. So a call is held where any of those pickers takes turns. A
    /// request that is then decided under pickers that keep no order is
    /// decided among its rule's workers all the same, as the gateway's own
    /// selection narrows a list ahead of its policy: it pays the rule's
    /// pass ahead. A single request of a model whose first binding asks a
    /// fact of the request is asked by its own facts instead, and is held
    /// by the profile of the binding that decides it ([`Self::turns_by`]).
    ///
    /// A model's one pair binding whose own picker takes turns answers as
    /// it did, by the same reads: its canary is read behind them, and the
    /// bindings a request's facts choose among out of line.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_turns_for(&self, model: &str) -> bool {
        self.some_take_turns
            && match self.pair_entry(model) {
                Some(entry) => self.turns_a_side(entry),
                None => self.asked_pair_turns(model),
            }
    }

    /// Whether a picker that may decide a side of a pair under `entry`'s
    /// binding takes turns: one of its own two profiles', or one of its
    /// canary's ([`Self::pair_turns_for`]).
    #[cfg(feature = "in-process")]
    #[inline]
    fn turns_a_side(&self, entry: &Entry) -> bool {
        let turns = |index: u16| self.takes_turns.get(usize::from(index)) == Some(&true);
        let next = || entry.canary.as_ref().map(Canary::sides);
        live_sides(&entry.binding).into_iter().any(turns)
            || next().is_some_and(|sides| sides.into_iter().any(turns))
    }

    /// [`Self::pair_turns_for`] where no one binding takes the model's
    /// every request: whether any pair binding its requests can take holds
    /// such a picker ([`Self::pair_takers`]). Out of line: a model with
    /// one pair binding walks nothing.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn asked_pair_turns(&self, model: &str) -> bool {
        let mut takers = self.pair_takers(model);
        takers.any(|entry| self.turns_a_side(entry))
    }

    /// Whether a pair of `model` that states a route's rule is held to its
    /// rule's workers ahead of its first decision: a picker that may decide
    /// a side of it takes turns ([`Self::pair_turns_for`]), or a scorer
    /// orders that side by its rows ([`Self::sides_by_rows`]).
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn pair_held_for(&self, model: &str) -> bool {
        self.some_hold_a_pair
            && match self.pair_entry(model) {
                Some(entry) => self.turns_a_side(entry) || self.orders_a_side(entry),
                None => self.asked_pair_holds(model),
            }
    }

    /// Whether a scorer of a profile that may decide a side of a pair under
    /// `entry`'s binding, or its canary's, orders that side by its rows.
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

    /// [`Self::pair_held_for`] where no one binding takes the model's
    /// every request ([`Self::pair_takers`]). Out of line: a model with
    /// one pair binding walks nothing.
    #[cfg(feature = "in-process")]
    #[cold]
    #[inline(never)]
    fn asked_pair_holds(&self, model: &str) -> bool {
        let mut takers = self.pair_takers(model);
        takers.any(|entry| self.turns_a_side(entry) || self.orders_a_side(entry))
    }

    /// Whether the picker of each side of a pair of `model` is the crate's
    /// own rotation, by the word of the builder that made the engine's
    /// pickers ([`Self::made_by_a_catalog`]): the prefill side's, then the
    /// decode side's, as [`Self::turns_for`] reads one. Neither where no
    /// pair binding matches. The call that places a request asks it for a
    /// pair or an encode request nobody can take, ahead of the first
    /// decision of that call: the sides it then says take no turn of a
    /// list ([`Scratch::turnless`]). No word a host's own picker says of
    /// itself tells how it turns, so its side is not said.
    ///
    /// A side is said where every profile that may decide it is the
    /// rotation's. Under a binding that names a canary, that is the
    /// canary's profile of the side too ([`Canary::sides`]): a pair the
    /// canary takes is decided by the canary's profiles. Where a request's
    /// facts choose among a model's pair bindings, it is that side's
    /// profile of each of them ([`Self::pair_takers`]). The word is said
    /// ahead of the decision that finds the request's binding and asks its
    /// canary.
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
        // One binding that does not turn a side's set unsays that side.
        let every = said.reduce(|every, one| [every[0] && one[0], every[1] && one[1]]);
        every.unwrap_or([false; 2])
    }

    /// The test the standing pass of the decision's profile asks of a row
    /// ([`RowTest::keeps`]),
    /// for a host to ask of a holder before it names it. It is the test a
    /// draw asks ([`run_drawn`]): the profile's filters as one test where
    /// the build folded them, with the host's mask where a veto stands, and
    /// a call a filter otherwise.
    ///
    /// `None` where the pass alone can say which rows stay: a filter of the
    /// profile does not answer row by row ([`Filter::row_wise`]), a filter
    /// declares what the door writes behind the test (the naming's column,
    /// the key's counts), a stage holds a decision's scope
    /// ([`DecisionScope`]) while the filters are asked by a call, which
    /// would run ahead of the scope's opening, or the profile stands under
    /// the key's mark, where a keyed request's pass runs with the overload
    /// veto lifted ([`Engine::places_by_key`]). The mark alone decides: the
    /// function reads nothing of the request's key. The profile's own part
    /// is said once at the build ([`Profile::asked_by_row`]). `None` too
    /// where no binding matches.
    ///
    /// A row the test keeps is a row the pass keeps. A row it refuses the
    /// pass keeps all the same where a soft filter alone refuses it and
    /// steps aside, which no test of one row says. So a host that would
    /// pass a holder over for the test's refusal asks the hard filters of
    /// it too ([`RowTest::keeps_hard`]).
    ///
    /// The engine in process asks it of the holders a lent placement map
    /// names, and for a naming that fills its cap, ahead of the decision.
    ///
    /// With `by_request`, under a document whose profiles read rows of
    /// their own ([`Self::rows_apart`]), the profile is the one the request
    /// of `facts` resolves to: its holders are named from that profile's
    /// rows. A caller says it as a constant, where its requests are named
    /// their holders by the request: one that says `false` holds no test of
    /// the document.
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

    /// The test the standing pass of the profile at `index` asks of a
    /// row ([`Self::keeps_for`]).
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

    /// The test the profile at `index` asks of one row under `cx`, whatever
    /// the key's mark says: [`Self::keeps_at`] for a caller that reads the
    /// overload veto as its own pass does, lifted in `cx` for a kept key
    /// ([`Self::decide_keyed`]). `None` where the pass alone can say which
    /// rows stay ([`Profile::asked_by_row`]).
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
            // The set as this decision asks it, narrowed once as the
            // draw narrows it.
            tests: tests.map(|tests| tests.asked(facts, cx)),
            masked: tests.is_some_and(|tests| tests.masked(cx)),
            planned,
            facts,
            cx,
        })
    }

    /// The binding a request resolves to, with its profile for the phase,
    /// by the engine's lookup ([`Self::entry`]). `None` when no binding
    /// matches the model with a profile for that phase.
    fn resolve(&self, model: &str, phase: Phase) -> Option<(&Entry, u16, &Profile)> {
        let entry = self.entry(model, phase)?;
        let index = profile_index(&entry.binding, phase)?;
        let profile = self.profiles.get(usize::from(index))?;
        Some((entry, index, profile))
    }

    /// The place a question of a model's holders answers for: the binding
    /// that takes the model's every request ([`Self::resolve`]). Where the
    /// model's first binding asks a fact of the request, it is the first
    /// of the model's bindings whose profile reads who holds a prompt
    /// ([`Self::asked_holders`]): a host keeps one table of holders a list,
    /// and reads it by that profile's cap, record and ruling. Each such
    /// profile of the model's bindings is named alike
    /// ([`BesideAPair::second_holders`]), or reads a table of its own
    /// ([`Self::rows_apart`]). A request of such a model is named
    /// its holders where its own profile reads them
    /// ([`Self::names_holders`]).
    ///
    /// A third place: under a binding whose canary alone reads who holds a
    /// prompt (`Canary::holds_alone`), the answer is the canary's
    /// profile, by the word the build wrote of the binding
    /// ([`holders_index`]). The binding's own profile reads no holder
    /// there, so the list's one table is read by the canary profile's cap,
    /// record and ruling, and a request the canary leaves is named none.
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

    /// One profile over `candidates`: the `single` plan, or one encode item
    /// of the `epd` plan (the request's phase is `Encode` and the plan's
    /// compatibility and vision rules filter the pool before the profile);
    /// under a `single` binding's sessions rule a keyed request goes to its
    /// pinned worker first, and a profile whose picker leaves the placement
    /// to that rule is placed by its assignment. Every other request of a
    /// profile whose picker draws first ([`Picker::draw_first`]) is decided
    /// by the rows it draws where the pool is large enough, and by the whole
    /// pass under that size or when the draw keeps nobody. A picker that
    /// takes turns ([`Picker::takes_turns`]) draws under that size too, over
    /// a pool that lends its own word ([`PoolFacts::word`]). A picker the rows
    /// named join ([`Picker::joined_by_named`]) draws on a request that names
    /// rows, and on every request when it opts in via
    /// [`Picker::draws_without_named`] and no stage reads affinity. A
    /// pass the overload veto leaves nobody is
    /// put to the binding's all-vetoed rule: the profile places the request
    /// among those workers, or it is shed where the binding says so. A pool the
    /// liveness doubt leaves nobody is put to the rule's second tier under
    /// either word: the request goes to a doubted worker, and where the
    /// binding sheds to one under its thresholds alone. A shed stands where
    /// the pool stays empty with those vetoes lifted. Where the binding
    /// steers, a keyed request of a profile that places by the session key is
    /// decided with the overload veto lifted, so the key keeps its worker;
    /// under a sessions rule with an in-flight cap, only where the host holds
    /// the key's counts ([`RequestFacts::session_counted`]). The request's
    /// affinity column is empty or holds one entry a candidate; any other is
    /// refused, as a decline under the stage name `affinity-column`. Rows
    /// named in the column's place ([`AffinityRows`]) are read as the host
    /// derived them: a debug build asserts that they stand for the pool. A
    /// profile that shows its rows to a plugin is declined over rows that
    /// carry a mask beside them, under the stage name `written-rows`
    /// ([`Self::reads_for`]).
    pub fn decide(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        self.decide_as::<false, OWN>(facts, pool, candidates, cx, scratch)
    }

    /// [`Self::decide`] for a request whose shadow will be asked
    /// ([`Self::shadow`]). It makes the same decision. Under a sessions
    /// rule it also keeps in the scratch what it learned of the request's
    /// key: the key's pins, and the pins the table held at a claim it
    /// lost. The shadow takes each where this decision took it, since the
    /// commit between the two moves the pins. A decision
    /// that answers before it reads its key keeps none, and leaves none
    /// of an earlier decision.
    /// A host that shadows a request decides it through this entry, each
    /// time it decides it.
    pub fn decide_keeping(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // No reading yet: one an earlier decision left is no word of this
        // request, which may answer before it reads its key.
        scratch.sessions_found.forget();
        self.decide_as::<true, OWN>(facts, pool, candidates, cx, scratch)
    }

    /// Whether a draw over a pool of `rows` rows is asked only where its
    /// host expects every row kept (a list that stands, under a request
    /// that names no row refused): a pool under the floor of every
    /// profile's draw
    /// ([`DRAW_FROM`]) and at or over the least a draw is asked from
    /// before the records are written ([`WRITTEN_PAIR_FROM`], where every
    /// profile of the document draws two rows; no size in any other
    /// document). The host of the records asks its list first and
    /// [`Self::drawn_for`] behind it: two compares say so, and no binding
    /// is resolved for a list that does not stand.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn asks_standing(&self, rows: usize) -> bool {
        (self.written_least..DRAW_FROM).contains(&rows)
    }

    /// Whether the rows `facts` names join a draw of the profile at `at`,
    /// whose scorer weighs every holder ([`Marks::EVERY_HOLDER`]). Its
    /// lists are named whole, and they join where neither is longer than
    /// the profile's sample: a request named more is no draw's, and
    /// neither is one that names none. Out of line: a decision of a
    /// profile without the mark keeps the code it had.
    #[inline(never)]
    fn within_sample(&self, at: usize, facts: &RequestFacts<'_>) -> bool {
        let sample = self.profile_needs[at].sample as usize;
        let named = facts.named.as_ref();
        named.is_some_and(|named| named.holders.len().max(named.warming.len()) <= sample)
    }

    /// The draw a plain single decision of `facts` is, over a pool of
    /// `rows` rows whose host writes a row's record when the decision asks
    /// about the row ([`Self::decide_drawn`]). `None` where
    /// [`Self::decide`] would not decide these facts by its draw at once,
    /// or the profile's draw may not be asked before the records
    /// ([`DRAWS_BY_ITS_TEST`]): that host writes every row and asks
    /// [`Self::decide`]. One draw is asked where [`Self::decide`] reads
    /// the pool whole: a picker that draws two rows ([`DRAWS_TWO`]) draws
    /// over a pool of [`WRITTEN_PAIR_FROM`] rows or more in a document
    /// whose every profile draws so, by the rule its whole pass places the
    /// request by.
    ///
    /// The conditions are the ones [`Self::decide`] comes to its draw
    /// under, in its order: the binding the request resolves to; no column
    /// of affinity facts, which is one entry a written row; no scope to
    /// open, no assignment that places and no key that lifts a veto; no
    /// sessions rule over a keyed request, but one that leaves a key with
    /// no pin to a profile that takes turns and whose filters are one test
    /// of a row: that draw claims ([`Drawn::claims`]), and its host asks
    /// [`Self::decide_claimed`]; no encode item; no list of the
    /// pool's engines for a profile that decides over them; a pool at or
    /// above the profile's floor ([`DRAW_FROM`], [`WRITTEN_PAIR_FROM`] under
    /// a picker that draws two rows beside no other kind of profile, or
    /// `DRAW_FROM.max(2 * sample + 1)` for a non-affinity sampled picker
    /// that draws without named rows); and a
    /// profile that draws for every
    /// request, or for this one, which names rows, within the sample where
    /// a scorer weighs every holder ([`Self::within_sample`]). A smaller
    /// pool is written whole, also where [`Self::decide`] then draws over
    /// it for a picker that takes turns. `pool` is read for its list of
    /// engines alone.
    ///
    /// A pool under [`DRAW_FROM`] rows is asked about only where its host
    /// expects every row kept ([`Self::asks_standing`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn drawn_for(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
    ) -> Option<Drawn> {
        self.drawn_as::<false>(facts, pool, rows)
    }

    /// [`Self::drawn_for`] for the decision of a host that may ask to be
    /// asked again ([`AffinityRows::asks_again`]): the same question, in
    /// line there. It is a second entry so that [`Self::drawn_for`] keeps
    /// the one caller it had, which runs it in line: called from both
    /// decisions it was built once out of line, 20 to 43 instructions a
    /// decision more on every road, counted with Callgrind.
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

    /// Whether [`Self::drawn_for`] is asked of a retry over a pool of
    /// `rows` rows: the two tests of the size its host and that question
    /// read ahead of the request's binding. A retry names a worker tried,
    /// so under the floor of every profile's draw ([`DRAW_FROM`]) it is
    /// asked no draw: its records are written whole and no binding is
    /// resolved for a draw.
    #[cfg(feature = "in-process")]
    pub(crate) fn asks_a_retry(&self, rows: usize) -> bool {
        !self.asks_standing(rows) && rows >= self.written_least
    }

    /// Whether a retry of the profile at `at` over a list at rest is its
    /// set's turn ([`turn_at_rest`]): the profile takes the crate's own
    /// rotation's turns ([`TURNS_ITS_SET`]), holds no scorer, and its
    /// filters fold into tests of a row's health and of the workers tried.
    /// The test of the workers tried must be among them
    /// ([`RowTests::tests_tried`]): the turn leaves those workers, and a
    /// profile that does not list that filter keeps them, so its retry is
    /// the whole pass's.
    #[cfg(feature = "in-process")]
    fn turns_at_rest(&self, at: usize) -> bool {
        self.set_turns[at]
            && self.profiles[at].scorers.is_empty()
            && self.row_tests[at].is_some_and(|tests| {
                tests.tests_tried() && tests.health_or(RowTests::held_by_a_pass(Phase::Single))
            })
    }

    /// Whether a retry of the profile at `position` is one pick of its picker over a pool
    /// ([`Picker::pick_alone`]): `Some(true)` where the profile lists the filter of the workers
    /// tried ([`RowTests::tests_tried`]), so the pick leaves them, and `Some(false)` where it keeps
    /// them. The whole pass keeps the same workers, and the picker picks among them by its rule
    /// alone ([`OwnPicker`]).
    ///
    /// `None` where the whole pass alone answers the retry: under the crate's own rotation, whose
    /// retry turns the set it is left ([`Self::turns_at_rest`]), under a host's own picker, under
    /// a scorer or a filter that is no test of a row's health, and for every profile of an engine
    /// built in code ([`Self::made_by_a_catalog`]).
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

    /// Whether a profile of the document answers a retry by one pick
    /// ([`Self::retries_alone`]). A walk of the profiles: the document in
    /// force keeps the answer, and no request asks it.
    #[cfg(feature = "in-process")]
    pub(crate) fn some_retry_alone(&self) -> bool {
        (0..self.profiles.len())
            .filter_map(|at| u16::try_from(at).ok())
            .any(|at| self.retries_alone(at).is_some())
    }

    /// Whether every profile of the document answers a retry over a list
    /// at rest by its set's turn ([`Self::turns_at_rest`]), by the word of
    /// the builder that made the pickers ([`Self::made_by_a_catalog`]).
    /// The engine's decision of a single request in its host's process
    /// decides a retry by the records' own form for one under such a
    /// document alone, so a retry under a profile of another kind runs
    /// the code it ran. Under the draw's floor the host of the records
    /// asks [`Self::drawn_retried`] under such a document alone too: there
    /// a retry's binding is resolved for the turn, and under any other
    /// document it is resolved once, by the whole pass, as before.
    #[cfg(feature = "in-process")]
    #[inline]
    pub(crate) fn every_retry_turns(&self) -> bool {
        self.every_retry_turns
    }

    /// The draw of a retry of `facts` over a pool of `rows` rows, for the
    /// host of the records: what [`Self::drawn_for`] finds for these
    /// facts, resolved once with the pool's size left out.
    ///
    /// A draw that claims nothing under a profile that takes the crate's
    /// own rotation's turns ([`TURNS_ITS_SET`]) keeps nobody for a retry
    /// at any size of its pool: a retry takes no turn of the pool, and the
    /// whole pass turns the set of the workers it is left. So that draw is
    /// asked of no retry ([`RetryDraw::Turns`]). Its host asks the set's
    /// turn where its list rests ([`Self::decide_turned`]), and else
    /// writes every record at once and asks [`Self::decide`]. The size is
    /// left out because that pass is the same one under the draw's floor
    /// and past it.
    ///
    /// Every other retry is answered as [`Self::drawn_for`] answers it
    /// over `rows` rows ([`RetryDraw::Draws`]): the profile's own floor is
    /// read here, behind the binding. The host reads the floor of every
    /// profile first ([`Self::asks_a_retry`]).
    ///
    /// Cold and out of line, and the one place a retry's draw is found:
    /// [`Self::drawn_for`] keeps the one caller it had, and a first
    /// attempt runs it in line there.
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

    /// [`Self::decide`] for a retry the crate's own rotation's draw leaves
    /// ([`Self::drawn_retried`] said so of these facts: `drawn`), over a
    /// list its host says rests: every worker of the list publishes its
    /// routing state available, and the host states no veto, no exclusion
    /// and no places beside the rows. `fixed` are the pool's rows with no
    /// live value, in the pool's order. `unread` says that the decision's
    /// caller reads no best row of its trace.
    ///
    /// The decision is the one [`Self::decide`] makes over the same rows
    /// written whole, target for target and in its trace, and the set of
    /// the workers the retry is left takes the same one turn
    /// ([`turn_at_rest`]). No record is written and no worker is read.
    /// `None` where the whole pass alone answers: the host then writes
    /// every record and asks [`Self::decide`].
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

    /// The body of [`Self::drawn_for`], and of [`Self::drawn_by_request`]
    /// under `ASKED`: there the canary of the binding this lookup finds is
    /// asked of the request, last, and a request it takes is no draw. The
    /// form is a parameter of the type, so [`Self::drawn_for`] holds no
    /// test of it.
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
        // Under a rule that leaves a key with no pin to the profile, the
        // whole decision places such a key by the list's own turn behind
        // its pass ([`Self::pool_turn`]): that turn is this draw. Held to
        // a profile whose filters fold into one test of a row, which says
        // of a row what the pass says of it. The key is asked about last:
        // a request with none pays the tests it paid before.
        if keyed
            && !(marks.turns()
                && entry.placing == Assignment::Delegate
                && self.row_tests[at].is_some())
        {
            return None;
        }
        // The draw is the binding's own profile's: a request its canary
        // takes is decided by the canary's profile, over every record.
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

    /// Whether the filters of the profile `drawn` draws for fold into the
    /// engine's one test of a row ([`RowTests::of`]): each is a filter of
    /// the crate, known by its type. The host of the records asks it of a
    /// request held to places, before it writes the records at the places
    /// alone.
    ///
    /// Every pass of [`Self::decide`] over such a request opens its set
    /// with the places, and its two looks at the list read the rows at the
    /// places and no other ([`places::rows`]). The rule for a list a hard
    /// filter leaves nobody of asks whether a row is over its thresholds
    /// and whether one is doubted ([`vetoed::emptied`]). A decision is
    /// taken by rank where every report is current ([`reports_stand`]). So
    /// neither look reads a row at no place. A filter of a host is handed
    /// the whole list and may read any row of it: under a profile that
    /// holds one, every record is written.
    #[cfg(feature = "in-process")]
    pub(crate) fn folds(&self, drawn: Drawn) -> bool {
        self.row_tests[usize::from(drawn.index)].is_some()
    }

    /// [`Self::decide`] for a decision that is a draw's ([`Self::drawn_for`],
    /// [`Self::drawn_for_canary`], or [`Self::drawn_for_shadow`] said so of
    /// these facts and this pool), by a host that keeps the fixed half of its
    /// rows and writes a row's record when the decision asks about the row.
    ///
    /// `fixed` are the pool's rows with no live value, in the pool's order,
    /// and `rows` is the host's buffer of as many rows. `write` is handed a
    /// fixed row and the buffer's row at its place, and writes the whole
    /// record there: it is called for each row the draw asks about (skipping
    /// repeat draws after a refusal), for each undrawn row the request names,
    /// and for each remaining unwritten row where the draw keeps nobody and
    /// the whole pass decides, so rows already written during the draw are
    /// not reread on fallback. The decision is the one
    /// [`Self::decide`] makes over the same rows written whole, from
    /// [`DRAW_FROM`] rows on. Under that size [`Self::decide`] reads such
    /// a pool whole and this is its picker's draw ([`DRAWS_TWO`]): the
    /// same rule and, with every row kept, the same two rows; behind it
    /// the trace counts no survivors, as behind every draw. No lock and no
    /// allocation beyond the stages' own.
    ///
    /// The host asks it of no request held to places
    /// ([`Constraints::places`]). The whole pass opens its set with the
    /// places, so no draw answers such a request: the host asks
    /// [`Self::decide`], as it does where [`Self::drawn_for`] says no
    /// draw. That question reads no constraint, so the host asks this
    /// one of its own. A debug build asserts it, and
    /// [`Self::decide_claimed`] leaves such a request before it comes
    /// here. Under a profile that draw is found for, every stage reads a
    /// row alone, and [`Self::decide`] opens its set with the places. Its
    /// looks at the list read the rows at the places alone. So where the
    /// profile's filters fold into one test of a row ([`Self::folds`]),
    /// its host may write the records at the places alone.
    ///
    /// `AGAIN` is the word of a host that may ask to be asked again
    /// ([`AffinityRows::asks_again`]). Under it a draw that keeps no
    /// holder of a full naming makes no decision, and neither does the
    /// pass behind a draw that kept nobody: the answer is a pick of no
    /// target ([`Decision::again_under`], [`Decision::again`]). The word
    /// is a parameter of the type: under `false` the decision is the code
    /// it was, and no naming handed it asks.
    #[cfg(feature = "in-process")]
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
        // The plain entry decides: a debug build keeps it for the shadow's
        // stop on a mix of the two.
        #[cfg(debug_assertions)]
        {
            scratch.kept_last = false;
        }
        scratch.single.reset_exclusions();
        // The draw's two words go apart, a register each: the three
        // fields of a `Drawn` are handed as one packed word.
        run_drawn_written::<AGAIN>(
            self,
            drawn.index,
            drawn.vetoed,
            facts,
            pool,
            fixed,
            rows,
            write,
            cx,
            &mut scratch.single,
        )
    }

    /// The first target of [`Self::decide_drawn`]'s pick under `profile`,
    /// for a plain request that states no constraint, and nothing else of
    /// that decision ([`pick_drawn_written`]). `None` where the draw names
    /// no pick: [`Self::decide_drawn`] answers then, by the same seed.
    #[cfg(feature = "in-process")]
    #[expect(
        clippy::too_many_arguments,
        reason = "one pick's inputs, and the host's two halves of a row: the fixed rows, the buffer and the write"
    )]
    pub(crate) fn pick_drawn(
        &self,
        profile: AloneProfile,
        facts: &mut RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        fixed: &[Candidate],
        rows: &mut [Candidate],
        write: &mut dyn FnMut(&Candidate, &mut Candidate),
        scratch: &mut Scratch,
        targets: &mut Targets,
    ) -> Option<Target> {
        pick_drawn_written(
            self,
            profile.0,
            facts,
            pool,
            fixed,
            rows,
            write,
            &mut scratch.single,
            targets,
        )
    }

    /// [`Self::pick_drawn`] for a plain request that states a rule of its
    /// host's: the first target of the profile's draw of two, made among
    /// the workers the rule takes ([`pick_drawn_admitted`]). `write`
    /// answers whether the host admits the row's place, and writes the
    /// record of a place it admits. The host asks it over a list of
    /// [`DRAW_FROM`] rows or more, of a profile whose picker draws two
    /// rows: there a draw is made again behind a refused row. `None` where
    /// the draws hold no two rows: the host asks its rule of the list, and
    /// a decision among the workers it takes answers.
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

    /// [`Self::decide_drawn`] for a draw that claims ([`Drawn::claims`]): a
    /// keyed request under a sessions rule that leaves a key with no pin to
    /// a profile that takes turns. The steps are the whole decision's, in
    /// its order ([`Self::decide`]), with the row the list's word points at
    /// in the place of the pass over the pool: that row is read with
    /// nothing added to the word, and where the profile's filters keep it
    /// the pool is not emptied; the key is read, which starts its idle
    /// time; the draw takes the list's turn; and the worker the draw leads
    /// with is claimed for the key. A claim another request took first is
    /// settled as the whole decision settles it: its worker leads where
    /// the filters keep its row, and no alternate at the rule's cap stands
    /// behind it.
    ///
    /// `None` where the whole decision answers by another way, with no
    /// turn taken and nothing written that it does not write again at the
    /// same instant: a pool that lends no word, a retry, a request held to
    /// places, a key that holds a pin, and a turn whose row is refused,
    /// which says nothing of the pool. The host asks it over rows that each
    /// carry an id of their own: behind a standing claim the rule's cap is
    /// asked of the rows the draw kept. `None` too, behind the draw, where
    /// the standing claim's worker is at the rule's cap: the whole decision
    /// hands the key on by one more placement. The host then writes every
    /// row and asks [`Self::decide`].
    ///
    /// Out of line: a draw that claims nothing holds one test and none of
    /// this.
    #[cfg(feature = "in-process")]
    #[inline(never)]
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
        use std::sync::atomic::Ordering;

        let (word, tests) = (pool.word?, self.row_tests[usize::from(drawn.index)]?);
        if facts.attempt != 0 || !facts.tried.is_empty() || places::stated(cx) {
            return None;
        }
        let (entry, ..) = self.resolve_of(facts, facts.phase)?;
        let rule = entry.binding.sessions.as_ref()?;
        let key = facts.session();
        let free = [WorkerId(0); 2];
        // A pin that is down, at its cap or moved is the whole decision's.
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
        // The whole decision reads the key behind a pass that kept a row.
        let pins = self.sessions.lookup(key, facts.now_micros, rule);
        if pins != free {
            return None;
        }
        // One read a row: the draw is handed the record read above.
        let mut once = |fixed: &Candidate, row: &mut Candidate| {
            if fixed.position == head.position {
                *row = turned;
            } else {
                write(fixed, row);
            }
        };
        let mut decision =
            self.decide_drawn::<false>(drawn, facts, pool, fixed, rows, &mut once, cx, scratch);
        // A shed and the all-vetoed rule's pick claim nothing. A shed names
        // no worker: under a rule without a TTL the key it read gives its
        // room back. The engine hands a host that keeps [`Engine::new`]'s
        // word no draw that claims and sheds, so such a host reaches this
        // give-back by none.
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
            // A full table records nothing of the key: the pick says no
            // verdict, and its commit passes the table by.
            Claim::NoRoom => pick.session_verdict = SessionVerdict::None,
            Claim::Standing(owner, _) => {
                // The first row of the standing worker the pass kept, in
                // the pool's order. Behind a draw that widened the rows
                // kept are every survivor. Behind a draw they are the rows
                // drawn: each row of the worker is found by its id, read
                // where the draw did not keep it, and asked the draw's
                // test.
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

    /// Whether profile `index` draws first over `rows`, mirroring [`Self::drawn_as`] and the draw
    /// arms of `decide_as` and `shadow_as`. When `unnamed` is true, the request is treated as
    /// naming no rows (`JOINED` and `EVERY_HOLDER` are excluded). Rotation profiles decline
    /// retries so they keep the whole-write path and its cached `say_whole` key.
    #[cfg(feature = "in-process")]
    #[inline(always)]
    pub(super) fn profile_draws(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        rows: usize,
        unnamed: bool,
    ) -> bool {
        let at = usize::from(index);
        if rows < self.written_from.get(at).copied().unwrap_or(usize::MAX) {
            return false;
        }
        let marks = self.marks[at];
        if !marks.asks_nothing_first()
            || (marks.first() & (Marks::ENGINES | Marks::OWNS) != 0 && !pool.engines.is_empty())
            || ((facts.attempt != 0 || !facts.tried.is_empty())
                && (marks.turns() || self.set_turns[at]))
        {
            return false;
        }
        let ahead = marks.ahead();
        ahead == Marks::DRAWS_FIRST
            || (!unnamed && facts.named.is_some() && ahead & Marks::JOINED != 0)
            || (!unnamed && ahead & Marks::EVERY_HOLDER != 0 && self.within_sample(at, facts))
    }

    /// Both draws for `binding` when both live and shadow draw first from [`DRAW_FROM`] rows up.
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
            || !self.profile_draws(live_index, facts, pool, rows, false)
            || !self.profile_draws(shadow_index, facts, pool, rows, unnamed)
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

    /// Runs the shadow half of a [`ShadowDrawn`] over live's `rows`, with no pool word. When
    /// `all_written` is true (live fell back and populated every row), reuses `rows` and the saved
    /// `reported` flag via [`run_drawn`] instead of rescanning the candidate list.
    #[cfg(feature = "in-process")]
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "one shadow draw's inputs, as decide_drawn takes them"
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
        run_drawn_written::<false>(
            self,
            drawn.shadow.index,
            drawn.shadow.vetoed,
            facts,
            pool,
            fixed,
            rows,
            write,
            cx,
            &mut scratch.single,
        )
    }

    /// The body of the entries. `KEEPS` is the keeping entry's form.
    /// `CANARY` says what the entry reads of its binding's canary. Under
    /// [`OWN`] nothing: the binding's own profile decides. Under [`TAKEN`]
    /// the decision runs under the canary's profile and its placing, in
    /// the place of the binding's own (`Self::decide_by_canary`). Under
    /// [`canary::ASKED`] it does so where the canary takes the request, asked here
    /// of the binding this lookup found (`Self::decide_by_request`). Each
    /// is a parameter of the type, so no entry tests it. Always inlined:
    /// each entry is this body.
    #[inline(always)]
    fn decide_as<const KEEPS: bool, const CANARY: u8>(
        &self,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        candidates: &[Candidate],
        cx: &Constraints<'_>,
        scratch: &mut Scratch,
    ) -> Decision {
        // Which entry decides: a debug build keeps it for the shadow's
        // stop on a mix of the two.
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
        // The keeping entry by a request asks its one lookup for the place
        // of the binding too, and keeps it below for the request's shadow.
        // Every other entry takes the binding the labels' road lent these
        // very facts, and else runs the lookup it ran.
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
        // The canary's entry decides by the canary's profile, placed by
        // the canary's own assignment: every other word is the binding's.
        // A canary profile that reads no affinity column decides less the
        // rows named for the binding's own, which would turn its pick to a
        // draw.
        let second = match CANARY {
            OWN => None,
            TAKEN => canary.as_ref(),
            _ => {
                let taken = canary.as_ref().filter(|canary| canary.takes(facts));
                // A canary's decision is named up to four targets. The
                // word of a caller that reads the first alone was stated
                // ahead of this ask, for the binding's own profile: it is
                // taken back where the canary takes the request.
                #[cfg(feature = "in-process")]
                if taken.is_some() {
                    scratch.first_alone(false);
                }
                // A request its canary leaves is the binding's own
                // profile's: the keeping entry keeps the binding's place,
                // and the request's shadow reads its binding there.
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
        // The single plan's rows, under the binding's word for a pool the
        // overload veto empties: every path below filters this set.
        let set = Set {
            candidates,
            class: None,
            partnered: None,
            fold: None,
            encode: false,
            vetoed: *vetoed,
        };
        let marks = self.marks[usize::from(index)];
        // A picker that leaves the placement to its rule is not asked: the
        // rule's pin takes a keyed request first, below, and the binding's
        // placing assignment places every other, under a rule or under none.
        let placed = || {
            marks.by_assignment()
                && binding.plan == Plan::Single
                && (binding.sessions.is_none() || facts.session_key.is_none())
        };
        // A plugin is shown each row as a record of the row's own fields:
        // its host hands rows written for the decision
        // ([`Self::reads_for`]). A mask beside the rows says they are not,
        // and the arm that would open the scope declines.
        let unwritten = || !cx.stalled.is_empty();
        // One arm a mark, the scope's and the assignment's first: a profile
        // under those two alone meets no test for the key.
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
            // The key's mark: a keyed request keeps its key's worker over
            // the overload veto, where the binding steers.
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
                // The lifted run stands in for the rule's overload tier. A
                // pool it leaves nobody is put to the liveness tier, by the
                // binding's own set.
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
        // An encode item's rules are the whole pass's own: it never draws.
        if matches!(
            (binding.plan, facts.phase),
            (Plan::Epd { .. }, Phase::Encode)
        ) {
            return run_encode(self.planned_at(index), index, facts, pool, set, cx, buf);
        }
        // What may stand ahead of the whole pass is asked of the marks
        // once: the unit's runs, a draw or the ranks.
        let first = marks.first();
        if first != 0 {
            // Over a pool whose host lists its engines, at any pool size:
            // a picker whose unit is the engine decides by its draw over
            // them, and a scorer that places a keyed request by itself is
            // asked first. Where none is listed, or the scorer places
            // nothing, the paths below decide.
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
            // A draw or the ranks over a pool of `DRAW_FROM` rows or more:
            // the ranks' floor is the draw's. A turn's draw under the floor
            // is asked behind them.
            let ahead = marks.ahead();
            if ahead != 0 && candidates.len() >= DRAW_FROM {
                // A profile that draws for every request is the draw's at one
                // compare, the one it paid before the ranks: it holds no rank
                // mark, so its marks read `DRAWS_FIRST` alone ([`Marks::of`]).
                // Skip `run_drawn` at or under `2 * sample` where a sampled
                // picker cannot draw.
                if ahead == Marks::DRAWS_FIRST {
                    let sample = self.profile_needs[usize::from(index)].sample as usize;
                    if candidates.len() > sample.saturating_mul(2) {
                        return run_drawn(self, index, facts, pool, set, cx, buf);
                    }
                }
                // A picker the rows named join draws for a request that names
                // rows. The request is asked first: one that names none skips
                // the mark.
                if facts.named.is_some() && ahead & Marks::JOINED != 0 {
                    return run_drawn(self, index, facts, pool, set, cx, buf);
                }
                // Under a scorer that weighs every holder the lists are named
                // whole, and the draw is asked within the sample: a request
                // named more is decided below, as it is under a profile that
                // takes no sample.
                if ahead & Marks::EVERY_HOLDER != 0 && self.within_sample(usize::from(index), facts)
                {
                    return run_drawn(self, index, facts, pool, set, cx, buf);
                }
                // A profile whose leading stages are ranks is asked by rank
                // where the draw left the decision and the host says that every
                // row of the pool holds a report ([`PoolFacts::reported`]). The
                // load stage costs a row without one from its reporting peers,
                // so of one in front it would say that it must be asked whole,
                // after the ranks were read: a pool not said to hold none is
                // asked whole at once. A configured age limit can make a
                // reported row use that same path.
                if marks.ranked() && reports_stand(self, facts, pool, candidates, cx) {
                    return run_ranked(self, index, facts, pool, set, cx, buf);
                }
            }
            // Under the floor a draw is asked of one kind of profile: one
            // whose picker takes turns, over a pool that lends its own
            // word. Its draw is the list's own turn, which the whole pass
            // does not take: it is the same decision at every pool size.
            // From the floor up such a profile's draw was asked above.
            if marks.turns() && pool.word.is_some() {
                return run_drawn(self, index, facts, pool, set, cx, buf);
            }
        }
        run_whole_for_caller(self, index, facts, pool, set, cx, buf)
    }

    /// Make the binding's decision with its shadow profile on the same
    /// rows. The run only updates the shadow's stages and scratch. It
    /// claims and renews no session pin, and it is lent no word of the pool
    /// ([`PoolFacts::word`]): the live decision alone turns the list's
    /// rotation. It is lent the ring its request lends
    /// ([`RequestFacts::ring`]) only where it reads a ring by the live
    /// profile's kind of place: the place stated is the live profile's, so
    /// a shadow that reads a ring by another text places on its own ring.
    ///
    /// Make the request's live decision through [`Self::decide_keeping`]
    /// and hand this call its scratch, before the scratch decides again.
    /// Under a sessions rule that decision keeps there what it learned of
    /// the key: the key's pins, and the pins the table held at a claim it
    /// lost.
    /// The shadow of the same request (the same key, clock and seed) asks
    /// for neither again: it takes each where the live decision took
    /// it, and reads it against its own pins and its own pick. A claim's
    /// answer is never replayed: where no pin came in, that answer is the
    /// live pick, and a shadow of another profile keeps its own. So it
    /// decides by the sessions as the live decision found them, whether
    /// or not that decision is committed first: a commit moves the pins.
    /// With no keeping decision of the request on this scratch (behind
    /// [`Self::decide`] alone, or with another scratch), the shadow reads
    /// the pins as they stand.
    ///
    /// A host that shadows a request decides it through the keeping
    /// entry, each time it decides it. Behind a plain decision the
    /// scratch can still hold an earlier keeping decision's reading of
    /// the request. The shadow would start from it, and a debug build
    /// stops there.
    ///
    /// A shadow profile that shows its rows to a plugin has its scope
    /// opened for its run. It declines over rows that carry a mask beside
    /// them ([`Constraints::stalled`]), as [`Self::decide`] declines its
    /// profile: a host writes the mask into the rows it hands the two
    /// decisions ([`Self::reads_for`]). And it is asked only of a request
    /// that has the plugins' frames left beside a millisecond
    /// ([`DecisionScope::frame_micros`]), by the budget of `facts`: what
    /// the request has left when this call is made, which a host that asks
    /// behind a live decision's own plugin states again. A request with
    /// less is declined under the stage word `shadow-frames`, and no
    /// plugin is asked for it.
    ///
    /// Returns `None` where the phase resolves to no shadow. When the live
    /// and shadow profiles need different sets of named affinity rows,
    /// supply the affinity column.
    ///
    /// The binding is the one the request's model and phase resolve to.
    /// Under a document a binding of which matches by a fact of the
    /// request, no one binding answers for a model whose first binding asks
    /// such a fact, and this call answers `None` for it. The engine over
    /// worker lists asks the shadow of the binding its live decision found
    /// for the request there.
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

    /// [`Self::shadow`] for a request whose live decision found its binding
    /// by the request and kept the place
    /// ([`Self::decide_keeping_by_request`]): the shadow of the binding at
    /// that place decides, and no binding is looked up again. `None` where
    /// that decision kept no place ([`Self::shadow_found`]).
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

    /// The shadow word of the binding the last keeping decision by a
    /// request found with `scratch` ([`Self::decide_keeping_by_request`]),
    /// as [`Self::shadow_at`] says it. `None` where that binding names no
    /// shadow, where its canary took the request, and where no binding took
    /// it: a shadow's answer is held against the binding's own profile's,
    /// so a request the canary decides asks none.
    ///
    /// Behind a pair's decision that a profile made it is the word of the
    /// binding that decision ran under ([`Self::decide_pair`],
    /// [`Self::decode_again`]): the pair's sides ask their shadows of it.
    /// The decision's own lookup found the binding, by the request where a
    /// binding of the document asks a fact of one, and no call beside it
    /// finds the binding again. The decision keeps a place only for a
    /// binding that names a side's shadow, so a host tests that word first
    /// and comes here behind it ([`Scratch::sides_shadowed`]). A pair's
    /// canary is asked apart ([`Self::pair_canary_takes`]).
    #[cfg(feature = "in-process")]
    pub(crate) fn shadow_found(&self, scratch: &Scratch) -> Option<(u32, ShadowRows)> {
        self.shadow_at(scratch.found?)
    }

    /// [`Self::shadow`]. `OPEN` is the run of a shadow profile that shows
    /// its rows to a plugin, under its open scope ([`Self::shadow_shown`]):
    /// the same decision, with no scope left to open. `FOUND` is the run
    /// behind a live decision that kept the place of the request's binding
    /// (`Self::shadow_kept`): the binding is read at that place.
    ///
    /// In line in its callers. A shadow profile that shows its rows to no
    /// plugin runs the code it ran, and each answer is written where its
    /// caller reads it: an answer handed back through one more function is
    /// copied once more.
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
        // Reuse the binding the live decision kept. Otherwise look up the
        // binding and its shadow rules together, by table or by a walk.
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
        // The place a request states on a lent ring is the live profile's:
        // a shadow apart from it is lent none ([`Self::unlent`]).
        let live = profile_index(&entry.binding, facts.phase);
        let unlent = self.unlent(index, live.as_slice(), facts);
        let facts = unlent.as_ref().unwrap_or(facts);
        // The pool's own word counts the live decision's turns alone: a
        // shadow is lent none, and its picker turns a rotation of its own.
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
            vetoed,
        };
        let binding = &entry.binding;
        let keyed = !facts.session_key.is_none();
        let rule = binding.sessions.as_ref().filter(|_| keyed);
        // One compare tells a scope to open or an assignment that places:
        // a profile that holds neither pays what it paid for the one.
        if marks.opens_or_assigns() {
            // A profile that shows its rows to a plugin decides out of
            // line, and comes back here under its open scope.
            if !OPEN && marks.scoped() {
                return self.shadow_shown::<FOUND>(index, facts, pool, candidates, cx, scratch);
            }
            // Under no scope the compare told an assignment that places.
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
            // The binding's own set, as the live decision hands it: a pool
            // the lifted run leaves nobody is put to the liveness tier.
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
            if marks.ranked() && reports_stand(self, facts, pool, candidates, cx) {
                return Some(run_ranked(self, index, facts, pool, set, cx, buf));
            }
        }
        Some(run_whole_for_caller(self, index, facts, pool, set, cx, buf))
    }

    /// [`Self::shadow`] under a shadow profile that shows its rows to a
    /// plugin: the profile's scope is opened for its run, as a live
    /// profile's is opened for its own, and closed on every path out.
    ///
    /// Two requests are declined ahead of the open, and the scope is not
    /// asked. Rows that carry a mask beside them were not written for the
    /// plugin ([`Constraints::stalled`]), as [`Self::decide`] declines its
    /// profile over them. And a request that has not the plugins' frames
    /// left is left to its live answer ([`Self::left_past_frames`]): a
    /// host counts that shadow as one it did not ask
    /// ([`ShadowKind::of`](crate::engine::decision::ShadowKind::of)).
    ///
    /// The scope opens under what the request has left less the floor of
    /// every shadow ([`SHADOW_FLOOR`]), and the profile runs under it
    /// ([`Self::shadow_as`]). A plugin's own budget is seeded at its open
    /// and drawn by every call of the decision, so the shadow's last
    /// answer comes inside the budget this call was handed.
    ///
    /// The request waits behind the scope's close too. So the run is
    /// marked on its thread from ahead of the open until the scope is
    /// closed ([`ShadowRun`]): a plugin kind that would make an instance
    /// again at a close makes it there only inside what the budget still
    /// holds.
    ///
    /// Cold and out of line: a shadow profile that shows its rows to no
    /// plugin holds none of it. `FOUND` is its caller's ([`Self::shadow_as`]).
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

    /// What the request of `facts` has left for the plugins of the shadow
    /// profile at `shadow`: its budget less a millisecond, the floor of
    /// every shadow ([`SHADOW_FLOOR`]). `None` where that does not hold one
    /// frame for each scope the profile opens, one a plugin stage
    /// ([`DecisionScope::frame_micros`]): a request waits for a shadow's
    /// plugin as it waits for a live one's, and a shadow's answer is only
    /// counted.
    ///
    /// The budget is read as a stage reads it, the time left
    /// ([`RequestFacts::budget_micros`]): zero is none left, and a host
    /// that states none shows the widest value, which holds every frame.
    /// It is what the request has left when its shadow is asked. A live
    /// decision that waited on a plugin of its own spent a part of the
    /// budget its request came with, and a host that asks behind one
    /// states the rest (`records::with_shadow`).
    fn left_past_frames(&self, shadow: u16, facts: &RequestFacts<'_>) -> Option<u32> {
        let profile = self.profiles.get(usize::from(shadow))?;
        let frames = profile
            .scopes()
            .map(|scope| u64::from(scope.frame_micros()));
        let floor = u32::try_from(SHADOW_FLOOR.as_micros()).unwrap_or(u32::MAX);
        let left = facts.budget_micros.checked_sub(floor)?;
        (u64::from(left) >= frames.sum::<u64>()).then_some(left)
    }

    /// The open scope of a pair side's shadow profile at `shadow` for its
    /// run over `rows`, the side's whole list, under `SHOWN`: the run of a
    /// profile that shows its rows to a plugin
    /// ([`Self::open_side_shadow`]). `None` where such a side is not
    /// asked. The run of a profile that holds no scope opens nothing and
    /// leaves `facts` as they stand. The word is a parameter of the type,
    /// so that run holds no test of it and no guard.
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

    /// The scope of a pair side's shadow profile that shows its rows to a
    /// plugin, opened for the side's run as a single's shadow's is
    /// ([`Self::shadow_shown`]): one scope over `rows`, the side's whole
    /// list, as the live pair opens one a side ([`Self::decide_pair`]).
    /// It opens under what the request has left less the floor of every
    /// shadow, and `facts` state that budget from here on, for the side's
    /// runs.
    ///
    /// `None` ahead of the open, and the scope is not asked: over rows
    /// that carry a mask beside them ([`Constraints::stalled`]), which
    /// were not written for the plugin, and for a request that has not
    /// the plugins' frames left ([`Self::left_past_frames`]). A host
    /// counts that side as one it did not ask.
    ///
    /// The value answered closes the scope where it drops, on every path
    /// out of the side's run, inside the thread's mark of a shadow's run
    /// ([`ShadowScope`]).
    ///
    /// Cold and out of line: a side's shadow that shows its rows to no
    /// plugin holds none of it.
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
        // The mark is made first: it stands while an open that unwinds
        // closes the scopes it opened.
        let run = ShadowRun::enter();
        let opened = profile.open(facts, rows, pool);
        Some(ShadowScope {
            _opened: opened,
            _run: run,
        })
    }

    /// `facts` with no ring lent and no place stated, a pair's decode
    /// side's own among them, where the shadow profile at `shadow`
    /// reads a lent ring by another place than one of the live profiles at
    /// `lives` states on it. The two read a ring by different kinds of
    /// place ([`Marks::ring_apart`]), or both place by heads and cut a
    /// request by different rules ([`HeadPlaces`]). The place a request
    /// states is its live profiles', so it is no place of such a shadow,
    /// which places on its own ring. A profile that reads no ring is apart
    /// from none, and a live profile that reads none states no place: its
    /// shadow under a single binding is stated one of its own inside its
    /// run (`Self::shadow_ring_profile`), and so is a side's shadow
    /// under a pair neither side of which reads a ring
    /// ([`Self::side_ring_profile`]).
    ///
    /// `None` where the facts stand: the request lends no ring, or the
    /// shadow is apart from no live profile.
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

    /// Reads the live decision's pins once, saves them (misses too) under `keep`, and arms them.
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

    /// Arms a shadow decision's session pins from the live decision's saved
    /// snapshot when it matches `facts`, otherwise from the session table.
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

    /// [`Self::decide_as`] for a keyed profile that weighs `session-affinity`.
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

    /// Runs an unruled, keyed shadow profile that weighs `session-affinity`.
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
            && reports_stand(self, facts, pool, set.candidates, cx)
        {
            return run_ranked(self, index, facts, pool, set, cx, buf);
        }
        run_whole_for_caller(self, index, facts, pool, set, cx, buf)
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

    /// A keyed decision under a sessions rule (design 6 and the host's
    /// keyed path before it): the profile's filters narrow the pool; the
    /// key's preferred pin, or its failover when the preferred one is
    /// unroutable, is the decision while it is under the in-flight cap; a pin
    /// at the cap puts the request to the stages again over every candidate,
    /// and moves only to another worker under the cap; a key with no
    /// routable pin is placed by the stages. The stages are the profile's own
    /// under `delegate`, else the assignment's, and `placing` names which:
    /// the binding's placing assignment, not the rule's declared one. The
    /// pin is written by the dispatch (`on_dispatched`). Two writes come
    /// ahead of it here, the live decision's alone: a key with no routable
    /// pin claims the worker it is placed on, and a pin at the cap moves to
    /// the worker a respill takes ([`Self::moved`]).
    ///
    /// `KEPT` is the form of a profile that places by the session key, under
    /// a binding that steers ([`Engine::keep`]): the pin's test reads the
    /// overload veto as it stands, and a key no pin takes is placed by the
    /// profile with the veto lifted. Where the pass with the veto standing
    /// kept nobody, that placement says the lifted veto in its trace
    /// ([`LiftedVeto::Overload`]). A placement that lands on one of the key's
    /// pins again follows that pin under the rule's in-flight cap
    /// ([`Self::respill`]): nothing is claimed, and a key handed on reads
    /// the veto as it stands before the lifted pass's survivors. Handed on
    /// to a survivor of the lifted pass alone, it says the lifted veto too.
    ///
    /// With `WRITE_SESSIONS` off the decision is a shadow's: it writes no
    /// pin. It starts from what the live decision of the same request
    /// read of the key, where the scratch holds that reading
    /// ([`SessionsFound`]). Where it does not, the shadow reads the table's
    /// pins as they stand.
    ///
    /// With `MOVES` off a pin at the cap is not moved here. The decision is
    /// a pair's prefill side's: it is made ahead of its pair, and the
    /// pair's decision moves the pin where the pair forms
    /// ([`Self::decide_pair`]). A shadow's form states it off as well.
    ///
    /// `KEEPS` is the form of the keeping entry
    /// ([`Engine::decide_keeping`]). Its live decision keeps that reading
    /// in the scratch, since its commit moves the pins and the shadow is
    /// asked behind it. The plain entry's keeps none, and a shadow keeps
    /// none. A pair's side that its rule places keeps it where its
    /// binding names a shadow for the side ([`Self::placed_side`]).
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
        let set = set.folded(self.row_tests[usize::from(index)]);
        let buf = &mut scratch.single;
        // Whether the veto as it stands left the pool nobody: the form of a
        // kept key reads it, for the mark of its lifted placement.
        let mut all_vetoed = false;
        let planned = self.planned_at(index);
        if KEPT {
            // A pass that keeps nobody leaves no pin standing, and the
            // lifted pass answers below: this pass is put to no rule.
            let shedding = set.shedding();
            all_vetoed = !fold_survivors(facts, shedding, cx, buf)
                && filter(planned, facts, cx, buf, shedding).is_some();
        } else if !fold_survivors(facts, set, cx, buf) {
            if let Some(answer) = single_survivors(planned, index, facts, pool, set, cx, buf) {
                return answer;
            }
        }
        let key = facts.session();
        // A shadow starts from what the live decision of the same request
        // read of the key, where the scratch is that decision's.
        let found = scratch.sessions_found;
        let handed = !WRITE_SESSIONS && found.is_of(key.get(), facts);
        // A host that shadows a request decides it through the keeping
        // entry. Behind a plain decision the scratch can still hold an
        // earlier keeping decision's reading of the same request.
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
            // What the table gave at the read: the shadow starts from it.
            // The table's answer to a claim that is not taken is kept
            // where this decision takes it, and the shadow takes it at
            // the same step.
            scratch.sessions_found.record(key.get(), facts, pins);
        }
        // The first pin the filters kept, by the pins' order.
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
                // At the cap: the stages place the request again, over every
                // candidate the filters kept.
                if let Some(respilled) = self.respill(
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
            // The rule's pin placed the request: no stage was asked.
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
            // No pin stands under the veto: the profile places the key with
            // the veto lifted, and the claim's lead below reads that pass's
            // survivors.
            if let Some(shed) = vetoed::lifted(planned, index, facts, pool, set, cx, buf) {
                // A shed names no worker, and the all-vetoed rule's pick
                // pins no key ([`vetoed::steered`]): its dispatch writes
                // nothing. Either way the key gives its room back under
                // a rule without a TTL.
                if WRITE_SESSIONS && rule.ttl_micros.is_none() {
                    self.sessions.unplaced(key, pins, facts.now_micros);
                }
                return shed;
            }
        }
        let session_affinity = self.marks[usize::from(index)].session_affinity();
        let _pins = session_affinity.then(|| SessionPinsGuard::enter(facts, pins));
        let mut decision = self.place(profile, index, placing, facts, pool, set, cx, buf);
        if let Decision::Pick(pick) = &mut decision {
            // Under any assignment but `delegate` the rule's own stage
            // placed the key: no stage of the profile was asked.
            if placing != Assignment::Delegate {
                pick.targets.by_rule(rule.rule_placed);
            }
            if WRITE_SESSIONS {
                pick.session_verdict = SessionVerdict::Pinned;
            }
            if all_vetoed {
                // The lifted pass alone kept a worker: the placement stands
                // by the lift and says so, as the all-vetoed rule's pick does.
                pick.trace.lifted = LiftedVeto::Overload;
            }
            // No routable pin (a fresh key, or every pin down): the key is
            // claimed at the decision, so concurrent requests agree on the
            // first claim when its worker is among this decision's survivors.
            if let Some(&first_target) = pick.targets.first() {
                let first = first_target.id;
                // A kept key the lifted pass put back on one of its pins is
                // no claim: the pin stands as it was read. The table
                // answers the same for a pin its decision read: this test
                // spares its lock, and a shadow reads no table. The plain
                // form never names a pin here, and carries no test for one.
                if KEPT && pins.contains(&first) {
                    pick.session_verdict = SessionVerdict::Pinned;
                    // A dispatch on an alternate writes that worker among
                    // the key's pins: none at the rule's cap stands behind
                    // the pin.
                    Self::drop_alternates_at_cap(rule, candidates, &mut pick.targets);
                    // The followed pin is put to the rule's cap as the pin
                    // read first is: the lift is of the overload veto alone.
                    // A rule with no cap asks no lookup for the pin's row.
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
                    // The live decision's claim was not taken: its shadow
                    // reads the pins the table held there against its own
                    // pins and its own pick, as the table does. Where no
                    // pin came in, the table's answer was the live pick:
                    // no pin for the shadow to follow, and it keeps its
                    // own. Where the pins stood as read, the live pick
                    // was a pin already under the id that stands for its
                    // worker. A shadow asks no id that stands: it keeps
                    // its own pick there too, put to no cap. Where the
                    // live claim took a rename's step for the key first,
                    // the pin it renamed reads as the newcomer.
                    match Claim::standing(&found.standing, &pins, first) {
                        Some(owner) => Claim::Standing(owner, found.standing),
                        None => return decision,
                    }
                } else {
                    return decision;
                };
                match claim {
                    Claim::Made(id) => pick.session_verdict = SessionVerdict::Claimed(id),
                    // A full table records nothing of the key: the
                    // placement stands as the profile made it, with no
                    // verdict, and its commit passes the table by.
                    Claim::NoRoom => pick.session_verdict = SessionVerdict::None,
                    // The table took no claim of this decision's: another
                    // request's stands, the pins moved under the
                    // decision, or its worker is a pin of the key already,
                    // under the id that stands or under one a rename's
                    // walk had yet to reach. The worker it names is a
                    // pin of the key where it is among the survivors: the
                    // rule's cap holds for it as for the pin read first,
                    // and it leads where the placement stood elsewhere.
                    Claim::Standing(owner, held) => {
                        if WRITE_SESSIONS && KEEPS {
                            // The pins the table held, kept for the shadow.
                            scratch.sessions_found.standing = held;
                            scratch.sessions_found.stood = true;
                        }
                        // `place` under `Delegate` invokes `Picker::narrow`, which may permute `buf.kept`.
                        let sorted = placing != Assignment::Delegate;
                        if let Some(i) = buf.kept_id(candidates, places, owner, sorted) {
                            let c = &candidates[i as usize];
                            if owner != first {
                                pick.targets.lead(Target {
                                    position: c.position,
                                    id: c.id,
                                    dp_rank: c.dp_rank,
                                    pair: None,
                                });
                            }
                            // The alternates behind the claimed worker, as
                            // behind a followed pin: none at the rule's cap.
                            // Read here, ahead of the hand-on's own passes
                            // over the buffers.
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
            // The placement names no worker: the key gives its room back.
            self.sessions.unplaced(key, pins, facts.now_micros);
        }
        decision
    }

    /// A respill's move, written where the request is decided: the worker a
    /// pin at its cap hands the key on to leads the key's pins from this
    /// decision on ([`SessionTable::respilled`]), ahead of the request's
    /// dispatch. A gateway's sticky map moves a pin where it selects the
    /// worker, so the key's next request, decided ahead of that dispatch,
    /// follows the move there too. The live decision's alone: with
    /// `WRITE_SESSIONS` off the decision is a shadow's and writes no pin.
    /// With `MOVES` off it is a pair's prefill side's, and writes none
    /// either: a prefill whose partners leave no decode is passed over and
    /// takes no request, so the pair's decision writes the move on the
    /// prefill the pair forms on ([`Self::decide_pair`]).
    /// A placement on the pin again, and one on another worker at the cap,
    /// move no pin ([`Self::respill`]). `key` is the key the decision
    /// looked up in `facts`, and the move is told under that request's
    /// instant.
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

    /// A request of a profile whose picker leaves the placement to the
    /// binding's sessions rule, with no key to pin or no rule to pin it by:
    /// the profile's filters narrow the pool and the assignment's stage
    /// places the request, as it places a keyed request with no routable
    /// pin. Nothing is pinned. Out of line, so a profile with a picker of
    /// its own keeps the engine's decision path as it was.
    ///
    /// `WHOLE` says the set is the single plan's whole pool
    /// ([`Set::plain`]), as the plan's own entries hand it. The filter half
    /// is then asked as the whole pass asks it ([`run_whole`]): where the
    /// build folded the profile's filters into one test of a row, it is
    /// one pass of that test ([`keep_folded`]), asked where the lead says
    /// so ([`leads`]). The stages run one by one where the lead does not
    /// ask that pass, where the pass keeps no row, and where the profile
    /// holds a filter the engine does not fold ([`single_survivors`]). They
    /// are handed no fold ([`Set::fold`]): where the overload veto empties
    /// the pool, the all-vetoed rule's pass with that veto lifted is staged
    /// too. The rows left for the assignment's stage are the same either
    /// way, in the pool's order. Without `WHOLE` the set is a side's of a
    /// pair ([`Self::placed_side`]), and the fold's pass is the side's
    /// ([`fold_side`]): one pass of the test, each row asked for the
    /// side's classes too. The stages run where that pass is not asked
    /// about the side and where it keeps no row, handed the set as it
    /// came.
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
                    // The fold's pass asks for the buffers' room first, as
                    // the whole pass's does.
                    buf.reserve(candidates.len());
                    buf.keep_folded(tests, facts, candidates, cx)
                })
        } else {
            // A side's fold, asked as the side's own run asks it
            // ([`run_side`]).
            fold.is_some() && fold_side(facts, set.folded(fold), cx, buf)
        };
        if !folded {
            let profile = self.planned_at(index);
            if let Some(answer) = single_survivors(profile, index, facts, pool, set, cx, buf) {
                return answer;
            }
        }
        self.place(profile, index, assignment, facts, pool, set, cx, buf)
    }

    /// Whether a pin carries its rule's in-flight cap of the key's requests,
    /// by the count its row carries ([`Candidate::session_in_flight`]). A
    /// cap of zero is none.
    fn at_cap(rule: &SessionRule, pin: &Candidate) -> bool {
        rule.inflight_cap != 0 && pin.session_in_flight >= rule.inflight_cap
    }

    /// Drops the targets behind the first that carry the rule's cap of the
    /// key's requests. A commit writes the worker it lands on among the
    /// key's pins by the decision's verdict, and the cap bounds where a pin
    /// may go: an alternate at the cap is not offered. The first target
    /// stays, the worker the decision follows or places. A rule with no cap
    /// asks no walk.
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

    /// A pin at its rule's in-flight cap ([`Self::at_cap`]) puts the request
    /// to the stages again, over every survivor: the cap bounds where a pin
    /// may move, not where a request may go. A placement on `pin` again is
    /// the pin taken ([`SessionVerdict::Pinned`]), and the decision names no
    /// other target: at the cap a pin moves by a respill alone. One on
    /// another worker under the cap is marked [`SessionVerdict::Respill`].
    /// The live decision fronts that worker at once ([`Self::moved`]), and
    /// a pair's prefill side where its pair forms ([`Self::decide_pair`]).
    /// Its commit fronts the worker it lands on, whichever of its targets:
    /// a respill's alternates are the workers under the cap alone. One on
    /// another worker at the cap carries no verdict: its commit moves no
    /// pin. `None` where no survivor stands. A pin the decision follows
    /// asks in its form's order ([`Self::hand_on`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "the placement's inputs, as place takes them"
    )]
    fn respill(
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
        let mut decision = self.place(profile, index, placing, facts, pool, set, cx, buf);
        if let Decision::Pick(pick) = &mut decision {
            // As a key with no pin: the rule's own stage placed it.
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
            // A commit moves the pins by the decision's verdict, whichever of
            // its targets it lands on. So a respill names the workers under
            // the cap alone, and the pin taken again is the decision's one
            // target: at the cap a pin moves by a respill alone. A placement
            // with no verdict keeps its alternates: its commit moves no pin.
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

    /// A pin the decision follows hands the key on at its rule's cap, in the
    /// order of the decision's form: the pin a kept key's lifted pass lands
    /// on, and another request's claim that either form answers with. The
    /// plain form asks its survivors ([`Self::respill`]). The kept form
    /// reads the veto as it stands first, as the pin read first does, and
    /// the lifted pass's survivors after: a placement of theirs says the
    /// lift in its trace. `None` where neither holds a worker: the key stays
    /// on `pin`, the pin followed. Out of line: the hand-on is off a
    /// decision's common path.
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
            return self.respill(
                profile, index, rule, placing, facts, pool, set, cx, buf, pin,
            );
        }
        let planned = self.planned_at(index);
        // The veto as it stands: that pass's survivors decide. The pass is
        // put to no rule.
        let shedding = set.shedding();
        if !all_vetoed
            && (fold_survivors(facts, shedding, cx, buf)
                || filter(planned, facts, cx, buf, shedding).is_none())
        {
            if let Some(respilled) = self.respill(
                profile, index, rule, placing, facts, pool, set, cx, buf, pin,
            ) {
                return Some(respilled);
            }
        }
        // It keeps nobody: the lifted pass's survivors decide, and the trace
        // says the lift.
        if vetoed::lifted(planned, index, facts, pool, set, cx, buf).is_none() {
            if let Some(mut respilled) = self.respill(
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

    /// The pool's own turn for a request a sessions rule leaves to the
    /// profile, where the profile's picker takes turns
    /// ([`Picker::takes_turns`]): the draw a request with no session value
    /// is decided by ([`run_drawn`]), each row asked that draw's own test,
    /// every filter of the profile, hard and soft alike, and taken where it
    /// is one of the survivors in `buf.kept` too. A new session and a
    /// session at its cap so take the next turn of the rotation such a
    /// request turns, and none of the survivors' own. The draw is asked
    /// where that request's is: from the draw's floor up ([`DRAW_FROM`]),
    /// and under it over a pool that lends its own word
    /// ([`PoolFacts::word`]). `None` where the
    /// profile's plain request is not the draw's, or the draw keeps nobody:
    /// the stages decide ([`score_and_pick`]), as the whole pass does behind
    /// that draw. So where a soft filter refuses every row, both kinds of
    /// request are refused at the draw and fall to the survivors' one
    /// rotation. `None` too over a set narrowed to a side of a pair
    /// ([`Set::plain`]), whose request with no session value never draws:
    /// its sessions rotate through the survivors, as that request does.
    ///
    /// The rows drawn stand where a soft filter's rows stood
    /// ([`Buffers::drawn`]), which nothing reads behind the filters: the
    /// rows kept stay the survivors, which the callers read.
    /// A picker that takes turns draws by its rotation and reads no value of
    /// the seed's stream, so the stages are handed the request's own seed.
    /// The profile is read here, by the index, as [`run_drawn`] reads it.
    fn pool_turn(
        &self,
        index: u16,
        facts: &RequestFacts<'_>,
        pool: &PoolFacts<'_>,
        set: Set<'_>,
        cx: &Constraints<'_>,
        buf: &mut Buffers,
    ) -> Option<Decision> {
        // The plain path's own test of a turn: the single plan's whole
        // pool, of a profile that draws for every request and takes turns,
        // over `DRAW_FROM` rows or more or over a pool that lends its own
        // word, and a request its host holds to no places. A side of a
        // pair takes no turn of a list: its request with no session value
        // never draws, so its new session rotates through the survivors
        // too. The set says which it is. A request's phase does not: a
        // binding of the single plan decides a request of any phase.
        let (at, candidates) = (usize::from(index), set.candidates);
        let sized = candidates.len() >= DRAW_FROM || pool.word.is_some();
        if !(set.plain() && sized && self.marks[at].turns() && !places::stated(cx)) {
            return None;
        }
        let (profile, tests) = (self.planned_at(index), self.row_tests[at]);
        // A row the draw takes passes two tests, and neither says the other.
        // The draw's own, as a request with no session value is asked it:
        // the profile's fold where the build made one, else a call a
        // filter. Where the pass put back the rows a soft filter refused
        // together, or a kept session's pass ran again with the overload
        // veto lifted, every survivor fails it: the draw keeps none, as
        // that request's does, and the stages place over the survivors.
        // And the row is one of the survivors. A filter may read what
        // another decision moves, so a row the pass refused can pass the
        // first test here, and the session's cap is read of the survivors
        // alone ([`Self::respill`]). The host's mask, which that request's
        // draw asks beside a fold that holds the health filter, is not
        // asked again beside the fold: that filter asked it in the pass,
        // under these constraints, and no row it kept is under the mask.
        // The buffers ask the second test, and clear the rows drawn first
        // ([`Buffers::draw_turn`]).
        let passes = |row: &Candidate| match tests {
            Some(tests) => tests.keeps(facts, row, cx),
            None => profile.filters.iter().all(|f| f.keep(facts, row, cx)),
        };
        let mut draw = Draw::new(facts.seed);
        let picker = &profile.picker;
        let drew = buf.draw_turn(&**picker, facts, pool, candidates, passes, &mut draw);
        // Asked on both arms: the stages behind a draw that keeps nobody are
        // handed the request's own seed too.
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
        // The pass ran before the draw: its survivors are counted.
        let mut trace = trace_drawn(index, facts, pool, candidates, buf.drawn(), buf.traced());
        trace.survivors = buf.survivors();
        Some(Decision::Pick(Pick {
            targets,
            trace,
            session_verdict: SessionVerdict::None,
        }))
    }

    /// The stages of an assignment over the survivors in `buf.kept`: the
    /// profile's own scorers and picker under `delegate`, else the
    /// assignment's stage over the same survivors. Under `delegate` a
    /// picker that takes turns is asked for the pool's turn first
    /// ([`Self::pool_turn`]). The assignment is the
    /// one that places ([`placed_by`]): every caller hands the binding's
    /// placing assignment, which the engine's build wrote for a binding
    /// under a rule and for one under none. Who placed the pick
    /// ([`Targets::by_rule`]) is its caller's word: a rule's, for its key
    /// alone.
    #[expect(
        clippy::too_many_arguments,
        reason = "the profile run's inputs, as run_profile takes them"
    )]
    fn place(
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
            // The profile's own stages, through the profile run's one home.
            Assignment::Delegate => {
                if let Some(turned) = self.pool_turn(index, facts, pool, set, cx, buf) {
                    return turned;
                }
                let p = self.planned_at(index);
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

    /// Whether a side of a pair is placed by its binding's sessions rule or
    /// by the assignment its own picker leaves the placement to, and not by
    /// the side's profile alone ([`Self::placed_side`]): a request with a
    /// session key under a rule that covers the side
    /// ([`SessionRule::sides`]), and every request of such a picker. The
    /// entry's byte is asked first ([`Entry::sides_placed`]): a pair under
    /// no rule, each side's picker its own, runs its two profiles as it
    /// did, behind that one test. A side the rule does not cover is its
    /// profile's: the rule's run alone reads a pin, claims one or leaves a
    /// verdict for a dispatch to write by. A document's check keeps a
    /// picker that leaves the placement to the rule on a side it covers.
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

    /// Whether the shadow profile at `index` is placed as its live side
    /// was, beside a side its binding's rule or its picker's assignment
    /// placed ([`Self::places_side`]): under the rule for a request with a
    /// session key, as the live side's own run is, and by the assignment
    /// where the shadow's own picker leaves the placement to it. A shadow
    /// with a picker of its own beside a side the assignment alone placed
    /// runs its profile, as beside any other side.
    #[inline(always)]
    fn places_shadow(&self, binding: &Binding, index: u16, facts: &RequestFacts<'_>) -> bool {
        (binding.sessions.is_some() && !facts.session_key.is_none())
            || self.marks[usize::from(index)].by_assignment()
    }

    /// One side of a pair that its binding's rule or its picker's
    /// assignment places ([`Self::places_side`]), as the single plan places
    /// such a request: under the rule a request with a session key goes to
    /// its key's pin first, by the side's own session
    /// ([`Self::decide_with_session`]), and every other is placed by the
    /// assignment ([`Self::assign`]). Both run over the single plan's
    /// buffers: with `DECODE` the decode side's are swapped in for the run,
    /// so the prefill's stay as its run left them. A key's pin is tested
    /// with the overload veto as it stands: the form of a kept key
    /// ([`Self::keep`]) is the single plan's alone.
    ///
    /// A decode side's pin at the cap moves where the side is decided
    /// ([`Self::moved`]): a decode's pick forms the pair. A prefill side's
    /// does not: the prefill it places first may be passed over, and the
    /// pair's decision moves the pin where the pair forms.
    ///
    /// `keeps` says that the binding names a shadow for the side. The
    /// rule's live run then keeps what it read of the key, as the keeping
    /// entry does for a single request ([`SessionsFound`]), and forgets
    /// the reading before it first. So the reading that stands is the
    /// last run's, the one the pair was formed by, and none where that
    /// run ended ahead of its read. The decode side's reading is kept
    /// apart from the prefill's ([`Scratch::decode_found`]), and the two
    /// change places for a decode's run, as the buffers do.
    ///
    /// With `SHADOW` the run is the side's shadow's
    /// ([`Engine::shadow_side`], [`Engine::shadow_decode_later`]):
    /// `profile` is the shadow profile, and it is put to the rule or to
    /// the assignment as the single plan's shadow is ([`Self::shadow`]).
    /// The rule's run writes no pin and moves none, and it starts from
    /// what the live side kept of the key.
    ///
    /// Out of line: a pair under no rule holds nothing of it.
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
        // The assignment that places, as the build writes it for a binding
        // of the single plan ([`placed_by`]): by the side's own picker.
        let declared = binding
            .sessions
            .as_ref()
            .map_or(Assignment::Delegate, |rule| rule.assignment);
        let placing = placed_by(declared, self.marks[usize::from(index)].by_assignment());
        // The decode side's reading of its key stands in the single plan's
        // place for the run, where the run keeps one or starts from one.
        let reads = DECODE && (SHADOW || keeps);
        if DECODE {
            std::mem::swap(&mut scratch.single, &mut scratch.decode);
        }
        if reads {
            std::mem::swap(&mut scratch.sessions_found, &mut scratch.decode_found);
        }
        let decision = match &binding.sessions {
            Some(rule) if !facts.session_key.is_none() => {
                if SHADOW {
                    self.decide_with_session::<false, false, false, false>(
                        profile, index, rule, placing, facts, pool, set, places, cx, None, scratch,
                    )
                } else if keeps {
                    // A debug build holds a shadow to a reading that its
                    // live decision kept ([`Scratch::kept_last`]).
                    #[cfg(debug_assertions)]
                    {
                        scratch.kept_last = true;
                    }
                    // The reading before this run's is forgotten first, as
                    // the keeping entry forgets it: a run that ends ahead
                    // of its read keeps none.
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
        };
        if reads {
            std::mem::swap(&mut scratch.sessions_found, &mut scratch.decode_found);
        }
        if DECODE {
            std::mem::swap(&mut scratch.single, &mut scratch.decode);
        }
        decision
    }

    /// The prefill side of a pair by its rule or its picker's assignment
    /// ([`Self::placed_side`]), over the prefills of the classes it is
    /// shown: the first partners' where `firsts`, else every open
    /// partner's. The rule's run takes the whole scratch, so the classes
    /// its set reads are lent for the run and stand in the scratch again
    /// behind it. The profile and its place are the side's that decides
    /// this pair: the binding's own, or its canary's. `firsts` names the
    /// classes by where they stand in the scratch: behind the pair's
    /// decision the classes its prefill was shown stand in the other
    /// place, and the side's shadow names them so. `keeps` and `SHADOW`
    /// are the side's ([`Self::placed_side`]).
    ///
    /// Out of line: a pair whose prefill side its profile runs holds the
    /// test of it at each run and the two runs of its profile, as it did.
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

/// Whether a profile's ranks may be asked ahead of its load stage over
/// `pool`: the host says that every row holds a report
/// ([`PoolFacts::reported`]), and a current one where the engine holds an
/// age limit. The load stage costs a row without one from its reporting
/// peers: of such a row in front it would say that it must be asked whole,
/// after the ranks were read. One test for the ranked pass from its floor
/// up ([`run_ranked`]) and for the whole pass of a caller that reads the
/// first target alone ([`run_whole_first`]).
///
/// The age is read of the rows the request may take ([`places::rows`]):
/// the pass by rank opens its set with the places a request is held to,
/// and reads no row at no place. So an old report there sends no such
/// request to the whole pass.
#[inline(always)]
fn reports_stand(
    engine: &Engine,
    facts: &RequestFacts<'_>,
    pool: &PoolFacts<'_>,
    candidates: &[Candidate],
    cx: &Constraints<'_>,
) -> bool {
    pool.reported
        && engine
            .max_report_age_ms
            .is_none_or(|max_age| all_reports_current(candidates, cx, facts.now_micros, max_age))
}

#[inline(never)]
fn all_reports_current(
    candidates: &[Candidate],
    cx: &Constraints<'_>,
    now_micros: u64,
    max_age_ms: u64,
) -> bool {
    let cutoff = LoadReportCutoff::new(now_micros, max_age_ms);
    places::rows(candidates, cx).all(|row| cutoff.load(row).is_some())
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
