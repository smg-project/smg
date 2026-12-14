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
pub(crate) mod prefix_pass;
pub(crate) mod prompt_hashes;
#[cfg(feature = "in-process")]
pub(crate) mod records;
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
pub use refused_places::RefusedPlaces;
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

mod refused_places {
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    const BLOCK_BITS: u32 = 9;
    const BLOCK: usize = 1 << BLOCK_BITS;

    /// Refused positions in one host list. Updates outside that list return false.
    /// Relaxed reads can miss an open place or draw a refused one, so draws still check the gate.
    #[derive(Debug)]
    pub struct RefusedPlaces {
        words: Box<[AtomicU64]>,
        places: u32,
        count: AtomicU32,
    }

    impl RefusedPlaces {
        /// Starts open. Panics if the list is too long for its `u32` count.
        #[must_use]
        pub fn new(places: usize) -> Self {
            assert!(u32::try_from(places).is_ok(), "place count exceeds u32");
            let words = places.div_ceil(64) + places.saturating_sub(1) / BLOCK;
            Self {
                words: (0..words).map(|_| AtomicU64::new(0)).collect(),
                places: places as u32,
                count: AtomicU32::new(0),
            }
        }

        /// Returns whether `place` changed from open to refused.
        pub fn refuse(&self, place: usize) -> bool {
            self.set(place, true)
        }

        /// Returns whether `place` changed from refused to open.
        pub fn open(&self, place: usize) -> bool {
            self.set(place, false)
        }

        fn set(&self, place: usize, refused: bool) -> bool {
            if place >= self.places as usize {
                return false;
            }
            let (word, bit) = (&self.words[place / 64], 1 << (place % 64));
            let previous = if refused {
                word.fetch_or(bit, Ordering::Relaxed)
            } else {
                word.fetch_and(!bit, Ordering::Relaxed)
            };
            if (previous & bit != 0) == refused {
                return false;
            }
            let delta = if refused { 1 } else { u64::MAX };
            if self.places as usize > BLOCK {
                let counts = &self.words[(self.places as usize).div_ceil(64)..];
                let mut block = place / BLOCK;
                // Fenwick counts for complete 512-place blocks follow the bit words.
                while let Some(count) = counts.get(block) {
                    count.fetch_add(delta, Ordering::Relaxed);
                    block |= block + 1;
                }
            }
            self.count.fetch_add(delta as u32, Ordering::Relaxed);
            true
        }

        /// A sampling hint. Concurrent updates can make it disagree with the bits.
        #[cfg(any(test, feature = "in-process"))]
        #[must_use]
        pub(crate) fn count(&self) -> u32 {
            self.count.load(Ordering::Relaxed)
        }

        /// A hint can narrow a draw only when it leaves a usable range of ranks.
        #[cfg(feature = "in-process")]
        pub(crate) fn with_open_count(&self, places: usize) -> Option<(&Self, usize)> {
            let refused = self.count() as usize;
            (places == self.places as usize && (1..places).contains(&refused))
                .then(|| (self, places - refused))
        }

        /// The open place of rank `rank` in list order, leaving out `except`.
        pub(crate) fn open_at(&self, except: Option<usize>, mut rank: usize) -> Option<usize> {
            let places = self.places as usize;
            let (bits, counts) = self.words.split_at(places.div_ceil(64));
            let mut first = 0;
            if !counts.is_empty() {
                let skip = except.filter(|&p| {
                    p < places && bits[p / 64].load(Ordering::Relaxed) & (1 << (p % 64)) == 0
                });
                // Resolve the high 23 bits of a u32 position, then inspect at most eight words.
                for bit in (BLOCK_BITS..u32::BITS).rev() {
                    let width = 1 << bit;
                    let middle = first + width;
                    if let Some(count) = counts.get(middle / BLOCK - 1) {
                        let omitted = skip.is_some_and(|p| (first..middle).contains(&p));
                        let refused = count.load(Ordering::Relaxed) as usize;
                        let open = (width - usize::from(omitted)).saturating_sub(refused);
                        if rank >= open {
                            rank -= open;
                            first = middle;
                        }
                    }
                }
            }
            for (offset, word) in bits[first / 64..].iter().take(BLOCK / 64).enumerate() {
                let start = first + offset * 64;
                let mut open = !word.load(Ordering::Relaxed);
                if places - start < 64 {
                    open &= (1 << (places - start)) - 1;
                }
                if let Some(except) = except.filter(|&at| at / 64 == start / 64) {
                    open &= !(1 << (except % 64));
                }
                let here = open.count_ones() as usize;
                if rank < here {
                    return Some(start + nth_set_bit(open, rank as u32));
                }
                rank -= here;
            }
            None
        }
    }

    fn nth_set_bit(mut word: u64, mut rank: u32) -> usize {
        let mut at = 0;
        for width in [32, 16, 8, 4, 2, 1] {
            let low = (word & ((1 << width) - 1)).count_ones();
            if rank >= low {
                rank -= low;
                word >>= width;
                at += width;
            }
        }
        at
    }
}
