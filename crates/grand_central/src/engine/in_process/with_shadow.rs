//! A single request's decision under a binding that names a shadow profile.
//!
//! A binding may name a shadow: a second profile that decides each request
//! of the binding after the live one. Beside a canary it decides only the
//! requests the canary leaves ([`super::by_canary`]). Its decision is
//! counted, by the binding's position and by how it compares with the live
//! decision ([`Shadowed::kind`]), and no request is ever sent by it.
//!
//! **The path.** A single request of a binding that names a shadow comes
//! here for its whole decision ([`decide`]), less one its binding's canary
//! decides. Its list keeps the document's word of the binding. So a
//! request of a binding that names no shadow is decided as it is under any
//! other document, behind one read of that word.
//!
//! A shadow profile runs inside the whole decision, over the records the
//! live decision read and before that decision is returned
//! ([`records::with_shadow`]). So no request of a binding with a shadow is
//! answered by one pick of its picker or by its key's rows: each takes the
//! whole decision.
//!
//! **Beside a match by a fact of the request.** No one binding takes every
//! request of a model whose first binding asks such a fact. Its list keeps
//! one word for the model in a shadow's place
//! ([`Engine::SHADOW_BY_REQUEST`]), and each request's own binding says
//! its shadow where the request is decided ([`decide`]). The engine finds
//! that binding once, for the live decision. Its canary and its shadow read
//! that one find: the shadow profile runs at the place the live decision
//! kept ([`Engine::shadow_kept`]). A document's check refuses a shadow
//! profile that reads who holds a prompt there, so such a shadow is named
//! no rows. A profile that reads a ring may be a binding's shadow there:
//! it is lent the ring and stated its own place inside its run, as under
//! one binding ([`RequestMaker::shadow_ring`]).
//!
//! **Inside a lent placement map.** A head of the map stands by the live
//! profile's test of the rows named for it, whatever the profile's sample
//! ([`single::decide`]). A shadow profile held to another test could be
//! named another head, and no caller names a shadow rows of its own. So
//! for a request that reaches a boundary of the map a shadow that reads
//! the live rows runs only where the engine can tell the two profiles are
//! held to one test ([`Engine::shadow_held_alike`]). Any other such
//! shadow is not run, and its decision is counted as skipped. Rows a
//! request's host named itself came by no such test: a shadow reads
//! them as its word says.
//!
//! **What a shadow leaves untouched.** The answer is the live profile's,
//! and the one lease issued is that answer's: the stages hear its events
//! and none of a shadow's. A shadow claims and renews no session pin,
//! writes nothing to the record of sent prefixes, which keeps the live
//! pick, and reads no worker a second time. A shadow profile that panics
//! is caught where it ran: the live answer is returned as decided, and the
//! panic is counted with the engine's faults.
//!
//! **The counts.** A shadow decision is counted in the tables of its
//! document ([`ShadowCounts`](crate::engine::explain::shadow::ShadowCounts)): a
//! single request's in one, and each side of a pair's in its own
//! ([`count`], [`ShadowSide`]). It is counted behind the issue of its
//! live decision: a pick's lease is issued first, and a live shed, which
//! issues none, counts its shadow too.
//!
//! The entry that issues a lease counts by itself ([`issued`]): a stage
//! that panics at that issue is held, so the decision stands and its
//! shadow is counted. The entry that issues none answers what the shadow
//! said, and its caller counts it behind its own filing
//! ([`Loaded::count_shadow`]): a decision whose filing fails counts none.
//! A host reads every count in one call ([`InProcess::shadow_counts`]).
//!
//! **A pair.** A pair's binding names its shadows by side. Its first
//! decision asks them where its entry lends room for what they say
//! (`pair::side_shadows::side_shadows`), and counts them here.

use std::{
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot};

use super::{
    place::Made,
    single::{self, Stepped, WholeDecision},
    InProcess, Loaded, PoolMembers,
};
use crate::engine::{
    decision::Decision,
    decision_engine::{DecideOutcome, Request, RequestMaker},
    explain::shadow::{Shadow, ShadowCount, ShadowSide, Shadowed, ShadowsRead},
    framework::{Engine, ShadowRows},
    records,
    view::{Constraints, RequestFacts},
};

/// The whole decision of a request whose binding names a shadow: the live
/// profile, then the shadow profile ([`records::with_shadow::decide`]). The
/// shadow's outcome is written into `outcome`, for the caller that counts
/// it.
struct WithShadow<'a> {
    /// The binding's position, how its shadow profile reads the affinity
    /// rows of the live decision ([`Engine::shadow_for`]), and what the
    /// request lends that profile alone ([`RequestMaker::shadow_ring`]).
    binding: (u32, ShadowRows, records::with_shadow::Lends<'a>),
    /// Whether the request came with rows its host named for it: the
    /// engine's lookup then names none, and no head of a lent placement
    /// map is put to the live profile's test.
    host_named: bool,
    outcome: &'a mut Shadow,
}

impl WholeDecision for WithShadow<'_> {
    fn decide(
        &mut self,
        engine: &Engine,
        records: &records::PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        // Inside a lent placement map a head stands by the live profile's
        // test of the rows named for it, under any cap. A shadow profile
        // not known to be held to that test is owed rows named by its
        // own, which no caller builds: it is not run, and its decision is
        // counted as skipped. The head is the one the engine's own lookup
        // named: rows the request's host named came by no such test. One
        // that shows those rows to a plugin reads them by the same word
        // and is held to the same: its scope is not opened.
        let (at, rows, lends) = self.binding;
        let named = if self.host_named { None } else { facts.named };
        let head = named.and_then(|named| named.tree);
        let rows = match rows {
            ShadowRows::Same | ShadowRows::SameShown
                if head.is_some_and(|head| head.counted) && !engine.shadow_held_alike(at) =>
            {
                ShadowRows::Own
            }
            rows => rows,
        };
        let binding = (at, rows, lends);
        let (decided, outcome) =
            records::with_shadow::decide(engine, records, workers, live, facts, cx, binding);
        *self.outcome = outcome;
        decided
    }
}

/// The whole decision of a request whose model's requests ask their
/// binding's shadow by the request ([`Engine::SHADOW_BY_REQUEST`]): under a
/// document a binding of which matches by a fact of the request, one of
/// the model's bindings names a shadow. The engine finds the request's
/// binding once, where it decides: that binding's canary takes the request
/// there or leaves it, and the shadow of a binding whose own profile
/// decided runs behind it, read at the place the decision kept
/// ([`records::with_shadow::decide_by_request`]). The shadow's outcome is
/// written into `outcome`, for the caller that counts it.
///
/// No key's rows answer ahead: they would say the binding's own profile's
/// word of a request its canary may take, and a request of a binding with
/// a shadow takes the whole decision.
struct ShadowByRequest<'a> {
    /// The rows the request is named its holders from, by its own word
    /// ([`Engine::names_holders`]), as under the model's two other words.
    rows: u16,
    /// What the request lends a shadow profile alone
    /// ([`RequestMaker::shadow_ring`]).
    lends: records::with_shadow::Lends<'a>,
    outcome: &'a mut Shadow,
}

impl WholeDecision for ShadowByRequest<'_> {
    const KEYED: bool = false;
    const BY_REQUEST: bool = true;

    #[inline(always)]
    fn rows(&self) -> u16 {
        self.rows
    }

    fn decide(
        &mut self,
        engine: &Engine,
        records: &records::PoolRecords,
        workers: &[Arc<dyn Worker>],
        live: &records::Live<'_>,
        facts: &mut RequestFacts<'_>,
        cx: &Constraints<'_>,
    ) -> Decision {
        let lends = self.lends;
        let (decided, outcome) = records::with_shadow::decide_by_request(
            engine, records, workers, live, facts, cx, lends,
        );
        *self.outcome = outcome;
        decided
    }
}

/// What the decision of a made single request leaves beside itself, for
/// the step that issues it ([`issued`]). The pass that places the request
/// tests for it once, behind the decision, and a decision that leaves
/// nothing is issued by the pass itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Beside {
    /// What the binding's shadow said: it is counted behind the issue.
    Shadow(Shadowed),
    /// A limit of tokens charged the request, and the word of the charge
    /// is kept: its pick keeps its lease whatever the document hears of
    /// one, and the end of that lease trues the limit up. Beside it stands
    /// what the binding's shadow said, where one was due.
    Kept(Option<Shadowed>),
}

impl Beside {
    /// What the binding's shadow said, where one was due.
    pub(super) const fn shadow(self) -> Option<Shadowed> {
        match self {
            Self::Shadow(said) => Some(said),
            Self::Kept(said) => said,
        }
    }

    /// Says in `said` that a limit of tokens charged the request, beside
    /// what its shadow said there.
    pub(super) fn keep(said: &mut Option<Self>) {
        *said = Some(Self::Kept(said.and_then(Self::shadow)));
    }
}

/// The issue of one single request's decision that left `said` beside
/// itself ([`Beside`]). A decision beside which its binding's shadow said
/// a word is issued as any is ([`single::issued`]). The pick of one whose
/// request a limit of tokens charged is issued a lease whatever the
/// document hears of one ([`single::issued_kept`]). The shadow's word is
/// counted behind the issue ([`count`]). A stage that panics at the issue
/// is held there: the decision stands and its shadow is counted.
///
/// Out of line: the path of a decision that leaves nothing holds no part
/// of this one.
#[inline(never)]
pub(super) fn issued(
    own: Loaded<'_, '_>,
    decision: Decision,
    request: &Request<'_>,
    now: Instant,
    said: Beside,
) -> DecideOutcome {
    let decided = match said {
        Beside::Shadow(_) => single::issued(own, decision, request, now),
        Beside::Kept(_) => single::issued_kept(own, decision, request, now),
    };
    if let Some(said) = said.shadow() {
        count(own, said, ShadowSide::Single);
    }
    decided
}

impl Loaded<'_, '_> {
    /// Counts what a binding's shadow said beside a decision of the entry
    /// that issues no lease ([`Self::decide_without_lease`]). It is that
    /// entry's caller's one call, made once its own filing of the
    /// decision's lease stands, as the leasing entry counts behind its own
    /// issue ([`issued`]). A shed files no lease, and its shadow is counted
    /// all the same, as the leasing entry counts a live shed's. A caller
    /// whose filing fails calls nothing, so that decision's shadow counts
    /// none. A decision that had no shadow counts nothing.
    ///
    /// The word is counted under the document this value holds. Its caller
    /// asks it of the value its decision ran under: a word is counted in
    /// the tables of the document whose binding said it, also where
    /// another document was put in force behind the decision.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread calls it")
    )]
    pub(crate) fn count_shadow(self, said: Option<Shadowed>) {
        if let Some(said) = said {
            count(self, said, ShadowSide::Single);
        }
    }

    /// The counts of the shadow decisions made under the document this
    /// value holds ([`InProcess::shadow_counts`]), for a host that shows
    /// each count as a series that only rises. It tells `each` every count
    /// with what the count grew by since `last` read it, and `last` keeps
    /// each count as read now.
    ///
    /// A count read under another document than `last`'s grew by itself
    /// whole. A document put in force later starts its counts at zero, and
    /// a series set to such a count would stand still until the new count
    /// passed the old one. What the document before it counted behind its
    /// last read is told to nobody.
    ///
    /// The call takes no lock and allocates nothing, and it is no entry of
    /// the engine: the calling thread keeps no document. A store's scrape
    /// asks it of the store's newest world, whose document is the one in
    /// force on the store's engine. `last` is that host's, held under the
    /// lock of its scrape, so two scrapes at once add a growth once.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's scrape calls it")
    )]
    pub(crate) fn shadow_growth(self, last: &mut ShadowsRead, each: impl FnMut(ShadowCount, u64)) {
        self.document.shadow_growth(last, each);
    }
}

impl InProcess {
    /// Tells `each` every count of the shadow decisions made under the
    /// document in force, and answers that document's number, which no
    /// other applied document of the process has. A host that adds up what
    /// a count grew by between two reads takes a count under another
    /// number whole.
    ///
    /// The counts are of each binding that names a shadow, by where its
    /// plan asks one ([`ShadowSide`]) and by each kind, a count of zero
    /// too. A binding of one profile counts beside its single requests. A
    /// pair's binding counts beside each side that names a shadow, and
    /// its decode side beside a decode decided again as well, in a count
    /// of its own.
    ///
    /// A row is told once, in the order of the rows: the bindings from the
    /// last row on share it
    /// ([`SHADOW_ROWS`](crate::engine::explain::shadow::SHADOW_ROWS)). A shadow
    /// that panicked is in no count here: it is one of the engine's faults
    /// ([`DecisionEngine::faults`](crate::engine::DecisionEngine::faults)).
    ///
    /// The document is read once, so every count told is of the number
    /// answered. The call takes no lock and allocates nothing: a count is
    /// one read of its cell, and a document no shadow was counted under
    /// yet reads as zeros.
    pub fn shadow_counts(&self, each: impl FnMut(ShadowCount)) -> u64 {
        self.in_force().shadow_counts(each)
    }
}

/// The live decision of one single request, and what its binding's shadow
/// said beside it where one was due: the whole decision followed by the
/// shadow profile's ([`WithShadow`]). `binding` is the document's word of
/// the request's binding ([`Engine::shadow_for`]), as its list keeps it.
/// `maker` is the request's own, handed on for its entry in a tree or a
/// placement map its host lends ([`single::decide`]): the live answer is
/// the one the binding would give with no shadow.
///
/// The answer is the live decision's. A request refused ahead of the whole
/// decision has no shadow decision: no profile decided it. Nothing is
/// issued here, and no shadow decision is counted. A shadow's panic is
/// counted here, with the engine's faults, whatever becomes of the lease
/// after it.
///
/// A list keeps one more word in a shadow's place: that of a model whose
/// requests are named their holders by the request
/// ([`Engine::BY_REQUEST`]), under a document a binding of which matches
/// by a fact of the request. Such a model names no shadow. Such a request
/// is decided here alone, by its own word ([`single::ByRequest`]): named
/// its holders from the rows the profile that decides it reads
/// ([`Engine::names_holders`]), the list's own table or a later set's,
/// and by the whole pass with nothing kept of its prompt where that
/// profile reads none. A request of any other model never asks.
///
/// A second such word stands for a model one of whose bindings names a
/// canary ([`Engine::SECOND_BY_REQUEST`]): its request is decided here
/// alone too, and the canary of the binding the engine finds takes it
/// there or leaves it ([`single::SecondByRequest`]).
///
/// A third stands for a model one of whose bindings names a shadow
/// ([`Engine::SHADOW_BY_REQUEST`]). Its request is decided as under the
/// second word, by a decision that keeps the place of the binding it
/// finds. Where that binding's own profile decided and the binding names
/// a shadow, the shadow profile decides behind it ([`by_request`]): the
/// answer is the one the binding would give with no shadow, and the word
/// is counted by that binding's position.
///
/// `stepped` is the road's word of a step ([`Stepped`]): each form stated
/// here runs behind it, and a request the step answers has no shadow
/// decision, as one refused ahead of the whole decision has none.
///
/// Out of line, as [`issued`] is.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the whole decision takes, the binding's shadow and the road's word of a step"
)]
pub(super) fn decide<S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    binding: (u32, ShadowRows),
    stepped: S,
) -> (Decision, Option<Shadowed>) {
    let spec = &own.document.spec;
    // One test tells the three words of a model whose requests ask by the
    // request from a binding's position: a shadowed request pays what it
    // paid under the one word.
    if binding.0 >= Engine::SHADOW_BY_REQUEST.0 {
        let engine = spec.engine();
        // Each word returns its own decision: one value of them all would
        // be copied into the answer.
        if binding.0 == Engine::BY_REQUEST.0 {
            // The word says a binding of the phase reads holders: the
            // request's own profile is all that is asked.
            let own_rows = engine.reads_holders_itself(&request.facts);
            let whole = stepped.whole(single::ByRequest(own_rows));
            let decision = single::decide(own, request, members, maker, late, loads, now, whole);
            return (decision, None);
        }
        let rows = engine.names_holders(&request.facts);
        if binding.0 == Engine::SHADOW_BY_REQUEST.0 {
            return by_request(
                own, request, members, maker, late, loads, now, rows, stepped,
            );
        }
        let whole = stepped.whole(single::SecondByRequest(rows));
        let decision = single::decide(own, request, members, maker, late, loads, now, whole);
        return (decision, None);
    }
    let mut outcome = Shadow::NotDue;
    let lends = |shadow| maker.shadow_ring(spec, shadow);
    let whole = stepped.whole(WithShadow {
        binding: (binding.0, binding.1, &lends),
        host_named: request.facts.named.is_some(),
        outcome: &mut outcome,
    });
    let decision = single::decide(own, request, members, maker, late, loads, now, whole);
    (decision, said_by(own, outcome))
}

/// What a shadow's `outcome` leaves its caller to count: the word it said,
/// and none where no shadow was due. A shadow that panicked says none
/// either, and is counted here with the engine's faults.
#[inline(always)]
fn said_by(own: Loaded<'_, '_>, outcome: Shadow) -> Option<Shadowed> {
    match outcome {
        Shadow::Said(said) => Some(said),
        Shadow::NotDue => None,
        Shadow::Faulted => {
            own.held.decisions.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

/// [`decide`] for a request of a model whose requests ask their binding's
/// shadow by the request ([`Engine::SHADOW_BY_REQUEST`]). `rows` says
/// the rows the request is named its holders from, by its own word.
///
/// The live decision is the one the request is given under the model's
/// second word: its binding is found by the request where it is decided,
/// and that binding's canary takes it there or leaves it. Behind a
/// decision of the binding's own profile, the binding's shadow profile
/// decides over the same records ([`ShadowByRequest`]), and its word is
/// counted by that binding's position.
///
/// Out of line: a request of a model that keeps another word holds no
/// part of it.
#[inline(never)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the whole decision takes, the request's own word of its holders and the road's word of a step"
)]
fn by_request<S: Stepped>(
    own: Loaded<'_, '_>,
    request: &mut Request<'_>,
    members: &PoolMembers,
    maker: &(impl RequestMaker + ?Sized),
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
    rows: u16,
    stepped: S,
) -> (Decision, Option<Shadowed>) {
    let spec = &own.document.spec;
    let mut outcome = Shadow::NotDue;
    let lends = |shadow| maker.shadow_ring(spec, shadow);
    let whole = stepped.whole(ShadowByRequest {
        rows,
        lends: &lends,
        outcome: &mut outcome,
    });
    let decision = single::decide(own, request, members, maker, late, loads, now, whole);
    (decision, said_by(own, outcome))
}

/// Counts what a shadow said, for its binding, in the table of the place
/// it was asked: beside a single request, or beside a side of a pair. The
/// count is the document's own, which allocates its tables at the first.
pub(super) fn count(own: Loaded<'_, '_>, said: Shadowed, asked: ShadowSide) {
    own.document.count_shadow(said, asked);
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/with_shadow/tests.rs"]
pub(super) mod tests;
