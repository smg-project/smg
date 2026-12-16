//! A single request's decision under a binding that names a shadow: a second profile that
//! decides each request of the binding after the live one (beside a canary, only the requests the
//! canary leaves, [`super::by_canary`]). Its decision is counted by the binding's position and by
//! how it compares with the live one ([`Shadowed::kind`]); no request is ever sent by it.
//!
//! - A request of a binding that names no shadow is decided as under any other document, behind
//!   one read of its list's word. One whose binding names a shadow, less one its canary decides,
//!   takes the whole decision ([`decide`]), never one pick of its picker or its key's rows: the
//!   shadow runs over the records the live decision read, before that decision is returned.
//! - The answer and the one lease issued are the live profile's; stages hear none of a shadow's
//!   events. A shadow claims and renews no session pin, writes nothing to the record of sent
//!   prefixes and reads no worker a second time. A shadow's panic is caught where it ran: the live
//!   answer is returned as decided and the panic counted with the engine's faults.
//! - A lent placement map's head stands by the live profile's test, and no caller names a shadow
//!   rows of its own. So at a map boundary a shadow that reads the live rows runs only where both
//!   profiles are known held to one test ([`Engine::shadow_held_alike`]); otherwise it is not run
//!   and counted as skipped. Rows the request's host named are read as the shadow's word says.
//! - Under [`Engine::SHADOW_BY_REQUEST`] the engine finds the request's binding once; its canary
//!   and its shadow read that find, and the shadow runs at the place the live decision kept
//!   ([`Engine::shadow_kept`]). A document's check refuses there a shadow that reads who holds a
//!   prompt; a ring-reading shadow is lent the ring ([`RequestMaker::shadow_ring`]).
//! - A shadow is counted behind the issue of its live decision, a live shed's too: by [`issued`]
//!   for the entry that issues a lease, and by the caller of the entry that issues none once its
//!   filing stands ([`Loaded::count_shadow`]). A pair's sides, asked in
//!   `pair::side_shadows::side_shadows`, are counted here too, each in its own table ([`count`]).

use std::{
    sync::{atomic::Ordering, Arc},
    time::Instant,
};

use smg_worker::{identity::basic::Worker, load::state::LoadSnapshot};

use super::{
    made::Made,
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
    /// The binding's position, how its shadow reads the live rows ([`Engine::shadow_for`]), and
    /// what the request lends that shadow alone ([`RequestMaker::shadow_ring`]).
    binding: (u32, ShadowRows, records::with_shadow::Lends<'a>),
    /// Whether the request came with rows its host named: the engine's lookup then names none,
    /// and no head of a lent placement map is put to the live profile's test.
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
        // A lent map's head the engine's own lookup named stands by the live profile's test
        // under any cap: a shadow that reads or shows those rows and is not known held to that
        // test is owed rows no caller builds, so it is not run and is counted as skipped.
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

/// The whole decision of a request under [`Engine::SHADOW_BY_REQUEST`]: the engine finds the
/// request's binding once, its canary takes the request or leaves it, and where the binding's own
/// profile decided, its shadow runs behind it at the place the decision kept
/// ([`records::with_shadow::decide_by_request`]). The shadow's outcome goes to `outcome`.
///
/// No key's rows answer ahead: they would say the binding's own profile's word of a request its
/// canary may take, and a request of a binding with a shadow takes the whole decision.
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
    /// A limit of tokens charged the request: its pick keeps its lease whatever the document
    /// hears of one, and the lease's end trues the limit up. Holds the shadow's word, if due.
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
    /// Counts what a binding's shadow said beside a decision of the entry that issues no lease
    /// ([`Self::decide_without_lease`]). That entry's caller makes this one call once its own
    /// filing of the decision's lease stands, a shed (which files none) included. A caller whose
    /// filing fails calls nothing, so that shadow counts none. `None` counts nothing.
    ///
    /// Call it on the value the decision ran under: a word is counted in the tables of the
    /// document whose binding said it, also where another document was put in force since.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's deciding thread calls it")
    )]
    pub(crate) fn count_shadow(self, said: Option<Shadowed>) {
        if let Some(said) = said {
            count(self, said, ShadowSide::Single);
        }
    }

    /// Tells `each` every shadow count under this value's document ([`InProcess::shadow_counts`])
    /// with what it grew by since `last` read it, and keeps each count in `last`, for a host that
    /// shows each count as a series that only rises.
    ///
    /// A count read under another document than `last`'s grew by itself whole: a later document
    /// starts at zero, and a series set to it would stand still until it passed the old count.
    /// What the earlier document counted after its last read is told to nobody.
    ///
    /// Takes no lock, allocates nothing, and is no entry of the engine. A store's scrape holds
    /// `last` under the lock of its scrape, so two scrapes at once add a growth once.
    #[cfg_attr(
        not(any(test, feature = "controller")),
        expect(dead_code, reason = "a controller's scrape calls it")
    )]
    pub(crate) fn shadow_growth(self, last: &mut ShadowsRead, each: impl FnMut(ShadowCount, u64)) {
        self.document.shadow_growth(last, each);
    }
}

impl InProcess {
    /// Tells `each` every shadow count under the document in force and returns that document's
    /// number, which no other applied document of the process has: a host that sums growth
    /// between reads takes a count under another number whole. The document is read once, so
    /// every count is of that number. Takes no lock and allocates nothing.
    ///
    /// One count per binding that names a shadow, per side its plan asks one at ([`ShadowSide`])
    /// and per kind, zeros too; a pair's decode side counts a decode decided again apart. Rows
    /// are told once, in order; bindings from the last row of
    /// [`SHADOW_ROWS`](crate::engine::explain::shadow::SHADOW_ROWS) on share it. A shadow that
    /// panicked is in no count here: it is one of the engine's
    /// [`faults`](crate::engine::DecisionEngine::faults).
    pub fn shadow_counts(&self, each: impl FnMut(ShadowCount)) -> u64 {
        self.in_force().shadow_counts(each)
    }
}

/// The live decision of one single request and, where one was due, what its binding's shadow
/// said ([`WithShadow`]). `binding` is the list's word of the request's binding
/// ([`Engine::shadow_for`]); `maker` is handed on to [`single::decide`]. The answer is the one
/// the binding would give with no shadow. Nothing is issued and no shadow decision is counted
/// here, but a shadow's panic is counted with the engine's faults, whatever becomes of the lease.
/// A request refused ahead of the whole decision, or answered by the step (`stepped`), has no
/// shadow decision.
///
/// The three by-request words ([`Engine::BY_REQUEST`], [`Engine::SECOND_BY_REQUEST`],
/// [`Engine::SHADOW_BY_REQUEST`]) are decided here alone, each by its own whole decision
/// ([`single::ByRequest`], [`single::SecondByRequest`], [`by_request`]); only the third can
/// answer a shadow's word. A request of any other model never asks. Out of line, as [`issued`] is.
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

/// [`decide`] under [`Engine::SHADOW_BY_REQUEST`]; `rows` is where the request is named its holders
/// from, by its own word. The live decision is the one under the model's second word (binding found
/// by the request, its canary takes it or leaves it). Behind a decision of the binding's own
/// profile its shadow decides over the same records ([`ShadowByRequest`]), and its word is counted
/// by that binding's position. Out of line: a request under another word holds none of it.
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
