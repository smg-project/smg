//! The decision engine: the stages run over one request's candidate workers,
//! what a decision reads (the view) and what it returns, and the engine
//! itself: the validated profiles and the ordered bindings over them.
//! Behind the `in-process` feature, `InProcess` is the engine in a
//! gateway's own process: it gives the gateway's own placement its pick
//! over the gateway's worker objects, read in place.
//!
//! [`PromptHashes`] are the block hashes of a request's prompt, made under
//! its [`HashSeeds`]. A caller writes them into the request facts of the
//! view.
//!
//! The session table that a `sessions` rule reads lives in this folder too.
//! So does the warm-up ruling: a stage applies it, and a host names a pool's
//! warming rows by it. The encode class rule ([`EncodeClasses`]) lives
//! under `framework`: a host derives by it which encoders hand to which
//! prefills of the lists it lends.

pub(crate) mod affinity_feed;
pub(crate) mod decision;
pub(crate) mod decision_engine;
pub(crate) mod decision_slot;
pub(crate) mod demands;
pub(crate) mod explain;
pub(crate) mod framework;
#[cfg(feature = "in-process")]
pub(crate) mod in_process;
#[cfg(feature = "in-process")]
pub(crate) mod lease_events;
pub(crate) mod masks;
pub(crate) mod prefix_pass;
pub(crate) mod prompt_hashes;
#[cfg(feature = "in-process")]
pub(crate) mod records;
pub(crate) mod selection;
pub(crate) mod sticky_sessions;
pub(crate) mod view;
pub(crate) mod warm_up;

pub use decision::{
    refuses_under, Decision, DecodePlacing, LiftedVeto, LimitAmount, Overlap, OverlapSource, Pair,
    PairSide, Pick, PlacedBy, Queue, ShadowKind, Shed, ShedReason, Survivors, Target, Targets,
    Trace, ADMISSION, ADMISSION_CLOSED, ADMISSION_LIMIT, ADMISSION_PREEMPTED, BINDING, MAX_TARGETS,
    PROFILE_OVERRIDE, TARGET_WORKER, TRACE_TOP,
};
pub use decision_engine::{
    AlonePick, DecideOutcome, Decided, Decides, DecisionEngine, DecisionRefused, DecodeRefused,
    HeldDecision, HeldDecode, Leased, Plain, Request, RequestMaker,
};
#[cfg(feature = "in-process")]
pub use decision_engine::{TextKey, TokenKey};
pub use decision_slot::{DecisionSlot, DecisionSlotGuard};
pub use demands::{DemandFacts, Demands, References, UnmetDemand};
pub use explain::{
    shadow::{ShadowCount, ShadowSide, SHADOW_ROWS},
    DecisionNames, DecisionRecord,
};
#[cfg(feature = "in-process")]
pub use framework::admission::{AdmissionCount, AdmissionLoadLimitUse, AdmissionResult};
pub use framework::{
    encode_classes::{hands_to, EncodeClasses, EncodeMember},
    pair_classes::PartnerClasses,
    AloneProfile, Binding, DecisionScope, DrawUnit, EncodeItems, EncodePlaced, EncodePool,
    EncoderFacts, Engine, Filter, FirstPartners, FirstPartnersError, InTheWay, NotAlone, PairPools,
    PairTable, PairTableError, Picker, Place, Plan, PoolRows, PoolWord, Profile, ScoreFront,
    ScoreSpread, Scorer, Scratch, Shortlist, TieBand, WeightedScorer, DRAW_BOUND, DRAW_FROM,
};
#[cfg(feature = "in-process")]
pub use in_process::encode::EncodeLists;
#[cfg(feature = "in-process")]
pub use in_process::lent_trees::{EngineCaches, LentTree, LentTrees, TreeHost, TreeWord};
#[cfg(feature = "in-process")]
pub use in_process::lists::{wire_number, LentList, ListCell, ModelLists, PublishedList};
#[cfg(feature = "in-process")]
pub use in_process::membership::Members;
#[cfg(feature = "in-process")]
pub use in_process::overlap::{self, Affinity, CacheIndex, CacheIndexes, PoolAffinity};
#[cfg(feature = "in-process")]
pub use in_process::pair::{prefills_full, PairAdmission, PairLists};
#[cfg(feature = "in-process")]
pub use in_process::place::Asked;
#[cfg(feature = "follower")]
pub use in_process::place::DecodeAsked;
#[cfg(feature = "in-process")]
pub use in_process::policy_labels::{PolicyLabelHost, PolicyLabels};
#[cfg(feature = "in-process")]
pub use in_process::put_out::Preemptible;
#[cfg(feature = "in-process")]
pub use in_process::refusal::RefusalBlock;
#[cfg(feature = "in-process")]
pub(crate) use in_process::refusal::Refusals;
#[cfg(feature = "in-process")]
pub use in_process::request::issued::IssuedSession;
#[cfg(feature = "in-process")]
pub use in_process::request::RuleCell;
#[cfg(feature = "in-process")]
pub use in_process::request::{HeaderRead, PlaceRequest, Prompt, PromptEntry, Ticket, WorkerRule};
#[cfg(feature = "in-process")]
pub use in_process::request_hold::RequestHold;
#[cfg(feature = "in-process")]
pub use in_process::start::WorkerData;
#[cfg(feature = "in-process")]
pub use in_process::unplaced::{Declined, GivenUp, Refusal, Turn, Unplaced};
#[cfg(feature = "follower")]
pub use in_process::{ByHost, WithoutController};
#[cfg(feature = "in-process")]
pub use in_process::{
    InProcess, LendsLists, SpecHandle, WorkerLists, POLICY_FAULTS_HELP, POLICY_FAULTS_TOTAL,
    POLICY_FAULT_KINDS,
};
pub use prompt_hashes::{HashSeeds, PromptHashes};
#[cfg(feature = "in-process")]
pub use records::{decide, worker_id, worker_rank, DecisionClock, Live, PoolRecords};
#[cfg(feature = "in-process")]
pub use selection::take_selection;
pub use selection::{CacheAwareBranch, SelectionClass, SelectionOutcome};
pub use sticky_sessions::{
    DecodeVerdict, SessionExpiry, SessionPins, SessionRule, SessionSides, SessionTable,
    SessionVerdict,
};
pub use view::{
    fingerprint, key_of_session, permille, AffinityFacts, AffinityHolder, AffinityRows, Candidate,
    Constraints, Engines, FixedFacts, HashKind, Header, Health, Identity, LoadRow, MediaCounts,
    ModelFingerprint, OverloadRegime, Phase, PoolFacts, RequestFacts, Role, Session,
    SessionCountedUnder, SignalSource, TreeMatch, WireModes, WorkerId, ZoneCapacity,
    TEXT_BYTES_PER_TOKEN,
};
pub use warm_up::{WarmUpRule, WarmUpState};

/// A read-only view of refusal data in one ordered worker list.
/// The count and rank lookup take bounded time regardless of list size.
pub trait RefusedPlaces: std::fmt::Debug {
    /// The size of the list behind this view.
    fn list_size(&self) -> usize;

    /// How many places the view marks refused. A concurrent update can make this a hint.
    fn refused_count(&self) -> usize;

    /// Look up an open rank in list order, skipping `except`.
    /// If that rank is gone, return the number of open ranks observed, at most `rank`.
    fn open_at(&self, except: Option<usize>, rank: usize) -> Result<usize, usize>;
}

#[cfg(feature = "in-process")]
impl dyn RefusedPlaces + '_ {
    pub(crate) fn with_open_count(&self, places: usize) -> Option<(&Self, usize)> {
        if places != self.list_size() {
            return None;
        }
        Some((self, places.saturating_sub(self.refused_count())))
    }
}

#[cfg(test)]
#[path = "../../tests/unit/engine/refused_places.rs"]
pub(crate) mod refused_places;
