//! The admission step of the engine over worker lists: a request is charged in its admission's
//! limits and judged against its load limits, once, at its call's first decision. A host that
//! decides over rows of its own (`Engine::decide`, `Engine::decide_pair`) has no request judged,
//! and a request under a document that turns no admission on is neither charged nor judged.
//!
//! - [`charge`] runs first. A request that a limit in `enforce` has no room for charges no limit,
//!   neither its judge nor its hold is asked, and its decision is a shed under the limits' name.
//! - [`judge`] then judges it. An admission that keeps a booking has its answer from
//!   [`super::hold`]; one under `count-only` at the whole `share` is judged and counted here.
//! - Under a document that states a limit of tokens, [`charge_keeping`] answers the word of the
//!   charge, which the end of the request's lease settles ([`Admitted::settled`]). Where a limit
//!   states the budget of a part of the input, a made single request of a host's own process may
//!   owe its charge inside its decision, by an estimate of the cached part of its body
//!   ([`charge_looking`], [`charge_owed`]).
//! - A list finds its model's load limits at its first ask ([`PoolMembers::load_limits`]), which
//!   enters its workers in the pool ([`Admitted::staffed_with_refused`]). A request of another model over the
//!   same list is not judged: a gateway's list is one model's.
//! - The load limits are restated at each load snapshot ([`InProcess::admitted_loads`]), each send
//!   ([`Engine::admit`]) and each upkeep ([`InProcess::admitted_swept`]). Under a host that feeds
//!   no snapshot, a load limit that reads a report soon reads closed for the bands it holds.
//!
//! [`Admitted::staffed_with_refused`]: crate::engine::framework::admission::Admitted::staffed_with_refused
//! [`Admitted::settled`]: crate::engine::framework::admission::Admitted::settled
//! [`Engine::admit`]: crate::engine::Engine::admit

use std::{
    num::NonZeroU32,
    sync::{
        atomic::Ordering::{Acquire, Relaxed, Release},
        Arc,
    },
    time::Instant,
};

use smg_worker::load::state::LoadSnapshot;

use super::{
    document::InForce,
    hold,
    made::{first_ask, Made},
    pair::PairLists,
    request::PlaceRequest,
    tickets::{Rooms, TRUED_UP},
    Asker, InProcess, Loaded, PoolMembers,
};
use crate::{
    engine::{
        decision::{Decision, LimitAmount, Shed, ShedReason, Trace, ADMISSION_LIMIT},
        framework::{
            admission::{
                AdmissionCount, AdmissionLoadLimitUse, Admitted, ListRefused, LoadLimits, Verdicts,
                DECODES, ENCODERS, FIRST,
            },
            limits::{self, Charged, Held, Limit, NoRoom},
            ADMISSIONS,
        },
        view::{Phase, RequestFacts, WireModes},
        HeldDecision,
    },
    tracking::lease::{Said, Side},
};

/// A list's word of its model's admission ([`PoolMembers::load_limits`]): the
/// model's load limits, the list's per-level refusal bitmap where every place
/// joins, and whether every binding a request of the model can take names the
/// admission. `None` where no binding of the model names one that is on.
pub(super) type LoadLimitsWord = Option<(Arc<LoadLimits>, Option<Arc<ListRefused>>, bool)>;

/// Has `members`, the encoders' list of a request of `model` that lends three lists and states no
/// item, asked its word of the model's admission, once a list ([`PoolMembers::load_limits`]). The
/// pair's road, which decides such a request, asks the pair's two lists alone. So a load limit that
/// reads the encoders' pool counts the list's workers from the first request that lends the list,
/// whichever road that request takes. Each worker is read its report of the snapshot the engine
/// keeps at hand, under the phase of a pair's first decision. A list that was asked reads its cell
/// here, and no report and no clock.
#[cold]
#[inline(never)]
pub(super) fn encoders_asked(own: Loaded<'_, '_>, members: &PoolMembers, model: &str) {
    let word = members.load_limits.get(LoadLimits::ENCODERS);
    if word.is_some_and(|word| word.get().is_some()) {
        return;
    }
    let newest = own.document.reads_loads.then(|| own.loads.newest());
    let read = super::task::LoadsRead::Kept(newest);
    let place = (model, Phase::Prefill);
    encoders_asked_over(own, members, place, read.snapshot(), Instant::now());
}

/// [`encoders_asked`] at an entry that holds the snapshot its request
/// reads: a request with an item that its encode lists leave to its pair
/// ([`super::encode`]). Each worker of the list is read its report of
/// `loads`, under the model and the phase of `place`, as the lists of a
/// request's judge are ([`Loaded::holding_limits`]).
#[cold]
#[inline(never)]
pub(super) fn encoders_asked_over(
    own: Loaded<'_, '_>,
    members: &PoolMembers,
    place: (&str, Phase),
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) {
    let loads = loads.map(|loads| &**loads);
    let _word = members.load_limits(own, place, LoadLimits::ENCODERS, loads, now);
}

impl PoolMembers {
    /// Whether a pool that a load limit counts ever took one of this list's
    /// workers
    /// ([`Admitted::lists_one`](crate::engine::framework::admission::Admitted::lists_one)):
    /// whether a send over the list can move a load limit. Asked under a
    /// document whose counts of sends serve load limits alone
    /// ([`FirstAsk::sends_serve_load_limits`](super::first_ask::FirstAsk::sends_serve_load_limits)),
    /// where a place over a list that answers no owes no send.
    ///
    /// The answer is kept on the list. A yes stands for as long as the list does: until its host's
    /// next list, a list that names a worker that left the admissions' set owes a send no load
    /// limit reads. A no holds while the number of the set it was read under stands
    /// ([`Self::listed_since`]).
    #[inline]
    pub(super) fn listed(&self, own: Loaded<'_, '_>) -> bool {
        let word = self.listed.load(Relaxed);
        word & 1 != 0 || self.listed_since(own, word)
    }

    /// The word of a list that was never asked ([`Self::listed`]): a no
    /// under a number that the set of no admission reaches.
    pub(super) const LISTED_UNASKED: u64 = u64::MAX << 1;

    /// [`Self::listed`] for a list whose kept answer `word` is a no: the no stands where the number
    /// of the admissions' set is the one it was read under. A list whose number moved, and one that
    /// was never asked, is read again ([`Self::listed_anew`]). A document with no admission answers
    /// yes: the place owes its send.
    #[inline]
    fn listed_since(&self, own: Loaded<'_, '_>, word: u64) -> bool {
        let Some(admitted) = own.document.spec.engine().admitted() else {
            return true;
        };
        let born = admitted.listed_born();
        word >> 1 != born && self.listed_anew(own, born)
    }

    /// [`Self::listed`] where the admissions' set moved behind the list's kept no, or the list was
    /// never asked: the list's ids are asked of the set, and the answer is kept, a no under `born`,
    /// the number read ahead of the set. A set that moves between the two reads is read again at
    /// the list's next ask: a no never stands under a number later than its set's.
    #[cold]
    #[inline(never)]
    fn listed_anew(&self, own: Loaded<'_, '_>, born: u64) -> bool {
        let spec = &own.document.spec;
        let Some(admitted) = spec.engine().admitted() else {
            return true;
        };
        let listed = admitted.lists_one(self.records(spec, &own.clock).ids());
        let word = born << 1 | u64::from(listed);
        self.listed.store(word, Relaxed);
        listed
    }

    /// The load limits of the admission that the bindings of `model` at `phase` name, where it is
    /// on, and whether each of those bindings names it
    /// ([`Engine::admission_for`](crate::engine::Engine::admission_for)). Found once a list and a
    /// pool, for the model of its first ask ([`Self::load_limits_found`]); a request of another
    /// model reads `None`.
    fn load_limits(
        &self,
        own: Loaded<'_, '_>,
        (model, phase): (&str, Phase),
        pool: usize,
        loads: Option<&LoadSnapshot>,
        now: Instant,
    ) -> Option<(&Arc<LoadLimits>, bool)> {
        let mut reopened = false;
        let mut find = || {
            let (found, woke) = self.load_limits_found(own, (model, phase), pool, loads, now);
            reopened = woke;
            // What an encode request reads off its prefills' list. An empty list may return before
            // the lookup, so its answer is not kept.
            if !self.workers.is_empty() {
                self.keep_encoders_load_limit(&found);
            }
            found
        };
        let (named, word) = self
            .load_limits
            .get(pool)?
            .get_or_init(|| (model.into(), find()));
        if reopened {
            own.object.tickets.reported(own.document, now);
        }
        let (load_limits, _, every) = word.as_ref().filter(|_| **named == *model)?;
        Some((load_limits, *every))
    }

    #[cfg(test)]
    pub(super) fn refused_single(&self, limits: &Arc<LoadLimits>) -> Option<&ListRefused> {
        let (_, Some((kept, refused, _))) = self.load_limits[0].get()? else {
            return None;
        };
        Arc::ptr_eq(kept, limits)
            .then_some(refused.as_deref())
            .flatten()
    }

    /// A list's first ask of its load limits in the pool `pool` ([`Self::load_limits`]): enters the
    /// list's workers in that pool, each read the newer of its report of `loads` and of the latest
    /// publication, so the request that asks first is judged over the pool it reads. Where the
    /// bindings hold their workers to labels, the workers entered are the list's own cut for the
    /// labels. Kept out of the first ask's closure, which cost a judge 2 or 3 instructions more
    /// (Callgrind).
    fn load_limits_found(
        &self,
        own: Loaded<'_, '_>,
        (model, phase): (&str, Phase),
        pool: usize,
        loads: Option<&LoadSnapshot>,
        now: Instant,
    ) -> (LoadLimitsWord, bool) {
        let spec = &own.document.spec;
        let engine = spec.engine();
        let Some(admitted) = engine.admitted() else {
            return (None, false);
        };
        let Some((admission, every, labels)) = engine.admission_for(model, phase) else {
            return (None, false);
        };
        // An empty pool has no verdicts. Only a scheduler needs its membership.
        if self.workers.is_empty() && !admitted.schedules(admission) {
            return (None, false);
        }
        let Some(load_limits) = admitted.load_limits(admission, model) else {
            return (None, false);
        };
        let records = self.records(spec, &own.clock);
        let cut = records.carrying(labels);
        let list = (&self.workers, records.ids(), (labels != 0).then_some(cut));
        let (reopened, refused) =
            admitted.staffed_with_refused(&load_limits, pool, list, loads, &own.clock, now);
        (Some((load_limits, refused, every)), reopened)
    }

    /// Whether an encode request over this list, its prefills', may read
    /// a load limit of the encoders: the list was not asked yet, or its model's
    /// load limits read the encoders' pool. Such a request has its encoders'
    /// list asked its word. Where the answer is no, no load limit the request
    /// reads counts an encoder, and that list is not asked: the request
    /// pays this one byte.
    ///
    /// The byte is of the list's first model, as the list's load limits are
    /// ([`Self::load_limits`]): a gateway's list is one model's. A request of
    /// another model over the list reads no load limits off it, and reads the
    /// first model's byte.
    pub(super) fn may_gate_encoders(&self) -> bool {
        self.encoders_load_limit.load(Relaxed) != NOT_LOAD_LIMITED
    }

    /// Whether load limits that read the tokens left to prefill may hold a
    /// request over this list in the pool `pool`: the list was not asked
    /// there yet, or the load limits its first ask found read them
    /// ([`LoadLimits::sized`]). It reads the word that ask kept
    /// ([`Self::load_limits`]) and asks nothing: no worker is entered. A
    /// request of another model reads no load limits off the list, so a no
    /// of the first model's is a no for it too.
    pub(super) fn may_size(&self, pool: usize) -> bool {
        let Some((_, word)) = self.load_limits.get(pool).and_then(|kept| kept.get()) else {
            return true;
        };
        word.as_ref()
            .is_some_and(|(load_limits, _, _)| load_limits.sized())
    }

    /// Keeps, for [`Self::may_gate_encoders`], whether the load limits `found`
    /// at a first ask of the list read the encoders' pool. A yes stands
    /// for good, since one list may stand in two pools and be asked first
    /// in each. A no is kept where no ask kept anything yet. Out of line
    /// and cold: a list's first ask in a pool alone runs it.
    #[cold]
    #[inline(never)]
    fn keep_encoders_load_limit(&self, found: &LoadLimitsWord) {
        let load_limited = found
            .as_ref()
            .is_some_and(|(load_limits, _, _)| load_limits.reads_encoders());
        if load_limited {
            self.encoders_load_limit.store(LOAD_LIMITED, Relaxed);
        } else {
            let _first = self.encoders_load_limit.compare_exchange(
                UNASKED,
                NOT_LOAD_LIMITED,
                Relaxed,
                Relaxed,
            );
        }
    }
}

/// A list's word of the encoders' load limit ahead of its first ask
/// ([`PoolMembers::may_gate_encoders`]): a request over the list has its encoders' list asked.
pub(super) const UNASKED: u8 = 0;
/// The word a first ask keeps: the load limits of the list's first model read
/// the encoders' pool.
const LOAD_LIMITED: u8 = 1;
/// The other word: the list's first model has no load limits, or none of them
/// reads the encoders' pool.
const NOT_LOAD_LIMITED: u8 = 2;

/// Judges the request `facts` state against its admission's load limits, ahead of its decision;
/// each caller asks it at its call's first ask alone. `pools` are its plan's lists: a single
/// request's one, a pair's prefills and decodes, or an encode request's three, encoders last.
///
/// An admission that keeps no booking (`count-only` at the whole `share`) has its request judged
/// and counted here by the booking's own rule ([`hold::step`]), with nothing booked: requests that
/// arrive together are each judged against the same room. The answer is then `None`, as for a
/// request no admission holds ([`Loaded::holding_limits`]). A request that keeps a booking or a
/// single request sized by tokens left to prefill returns its limits for the booking step.
/// `late` carries the local request, including whether its controller left it unjudged.
#[cold]
#[inline(never)]
pub(super) fn judge<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: &[&'m PoolMembers; N],
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<&'m Arc<LoadLimits>> {
    let load_limits = own.holding_limits(facts, pools, loads, now)?;
    // A single request sized by the tokens left to prefill is judged on the hold's road by its
    // estimate; a pair or an encode request so sized does not ask here. One that does (a binding
    // of another plan, an entry a deciding thread asks) is counted at its whole prompt.
    if load_limits.hold().keeps() || (N == 1 && load_limits.sized()) {
        return Some(load_limits);
    }
    let booked_on = road::<N>();
    // The step of an admission that keeps no booking books none: its answer is counted, and the
    // request goes on. It reads no ticket, and it is handed no asker's word.
    drop(hold::step(
        own,
        load_limits,
        facts,
        booked_on,
        late,
        None,
        now,
        false,
    ));
    None
}

/// The pools of the road of a request that lends `N` lists, as the
/// admission's step reads them ([`hold::step`]). One list is a single
/// request's pool, and two are a pair's sides. A third is the encoders':
/// their pool is of the request's road, and the step books no part on a
/// load limit of theirs.
const fn road<const N: usize>() -> u8 {
    match N {
        1 => FIRST,
        2 => FIRST | DECODES,
        _ => FIRST | DECODES | ENCODERS,
    }
}

impl<'d> Loaded<'_, 'd> {
    #[inline]
    pub(super) fn holding_limits<'m>(
        self,
        facts: &RequestFacts<'_>,
        pools: &[&'m PoolMembers],
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
    ) -> Option<&'m Arc<LoadLimits>> {
        let (_, limits) = self.worker_limits(facts, pools, loads, now)?;
        limits.holds(facts.priority).then_some(limits)
    }

    #[inline]
    pub(super) fn worker_verdicts<'m>(
        self,
        facts: &RequestFacts<'_>,
        pools: &[&'m PoolMembers],
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
    ) -> Option<Verdicts<'m>> {
        let spec = &self.document.spec;
        if spec.engine().seat_flags() & ADMISSIONS == 0
            || !pools.first()?.admits_ahead(spec, facts.model, facts.phase)
        {
            return None;
        }
        let (admitted, limits) = self.worker_limits(facts, pools, loads, now)?;
        let reserved = facts.attempt == 0 && self.reserved(limits.number());
        let band = (!reserved).then_some(facts.priority);
        Some(admitted.verdicts(limits, band))
    }

    /// All pools join the decision's admission before the queue checks the band.
    fn worker_limits<'m>(
        self,
        facts: &RequestFacts<'_>,
        pools: &[&'m PoolMembers],
        loads: Option<&Arc<LoadSnapshot>>,
        now: Instant,
    ) -> Option<(&'d Arc<Admitted>, &'m Arc<LoadLimits>)> {
        let engine = self.document.spec.engine();
        let admitted = engine.admitted()?;
        let loads = loads.map(|loads| &**loads);
        let place = (facts.model, facts.phase);
        // Every list is asked: a list's first ask enters its workers.
        let mut found = None;
        for (pool, members) in pools.iter().enumerate() {
            if pool == LoadLimits::ENCODERS && !pools[0].may_gate_encoders() {
                break;
            }
            let word = members.load_limits(self, place, pool, loads, now);
            found = found.or(word);
        }
        let (limits, every) = found?;
        if !every {
            // The request's own binding says whether the admission holds it.
            let at = engine.binding_position_of(facts, facts.phase)?;
            admitted.of_binding(at)?;
        }
        if admitted.refresh(&self.clock, now) {
            self.object.tickets.reported(self.document, now);
        }
        if limits.needs_unobservable_recheck()
            && (admitted.recheck_unobservable_in_flight(limits) | admitted.takes_owed())
        {
            self.object.tickets.reported(self.document, now);
        }
        Some((admitted, limits))
    }
}

/// A pair's charge and judge ahead of its first decision ([`super::pair::decided`]), under a
/// document that turns an admission on ([`PairBeside`](super::document::PairBeside)). At the
/// call's first ask alone ([`first_ask`]), the pair is charged where the document's admissions
/// state a limit ([`charge`]) and then judged over its two lists ([`judge`]): so a pair is charged
/// once by whichever call decides it. One whose admission keeps a booking is the hold's, behind
/// this call ([`super::hold::pair`]). The answer is the load limits of a pair that takes its step
/// inside its decision ([`hold::pair_inside`]), which is charged here and not judged; `None` for
/// every other pair. A pair dialed on a wire `wires` does not state is declined by its decision,
/// neither charged nor judged; an entry whose decision declines nobody hands no wire. An entry
/// handed no call's request asks [`pair_unleased`]; under a document with a limit of tokens the
/// leasing entry asks [`pair_keeping`] instead, and a controller's entry [`pair_unleased_keeping`].
///
/// # Errors
///
/// The shed of a pair that a limit in `enforce` refuses ([`charge`]): the
/// pair is not judged, and its entry answers the shed in the place of its
/// decision.
#[inline(always)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the pair's decision, and a boxed one would allocate at each refused pair"
)]
pub(super) fn pair<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    lists: &PairLists<'m>,
    wires: WireModes,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Result<Option<&'m Arc<LoadLimits>>, Decision> {
    if first_ask(late) {
        // The body's load limits are the hold's to ask, behind this call.
        let Some(sides) = pair_sides(own, lists, wires) else {
            return Ok(None);
        };
        // The limits come first, as in the body of an entry that issues no
        // lease ([`judged`]). The refusal is read behind its own test, so a
        // pair that goes on copies no decision here.
        if let Some(refused) = charged_first(own, facts, late, None, now) {
            return Err(refused);
        }
        let Some(sized) = hold::pair_inside(own, facts, sides, late, loads, now) else {
            let _judged = judge(own, facts, &sides, late, loads, now);
            return Ok(None);
        };
        // The step inside the pair's decision judges it, under either kind
        // of admission: its judge is not asked here.
        return Ok(Some(sized));
    }
    Ok(None)
}

/// [`pair`] under a document that states a limit of tokens, for the entry that issues its pair a
/// lease ([`super::pair::decided`]). The limits' step that keeps the word of the charge
/// ([`charge_keeping`]) is asked at each ask of the pair, so a decision that a placing call makes
/// again takes the word made again; the judge is asked at the first ask alone, as in [`pair`]. The
/// answer is the word, and [`pair`]'s own answer. A word that names a limit sends the pair by the
/// road that keeps it behind the pair's issue ([`super::hold::keep_pair_charged`]); a word of none
/// leaves the pair to the roads of any other document. A pair that the decision declines for its
/// wires is neither charged nor judged, and its word is none.
///
/// # Errors
///
/// The shed of a pair that a limit in `enforce` refuses: the pair is not
/// judged, and its road answers the shed in the place of its decision.
#[inline(always)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the pair's decision, and a boxed one would allocate at each refused pair"
)]
pub(super) fn pair_keeping<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    lists: &PairLists<'m>,
    wires: WireModes,
    late: Option<&Made<'_, '_>>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Result<(Charged, Option<&'m Arc<LoadLimits>>), Decision> {
    let Some(sides) = pair_sides(own, lists, wires) else {
        return Ok((Charged::NONE, None));
    };
    let (stated, pools) = (super::made::body_tokens(late), FIRST | DECODES);
    // A pair that its entry leases is a host's own: no asker's word.
    let word = charge_keeping(own, facts, stated, pools, late, None, now)?;
    let Some(sized) = hold::pair_inside(own, facts, sides, late, loads, now) else {
        if first_ask(late) {
            let _judged = judge(own, facts, &sides, late, loads, now);
        }
        return Ok((word, None));
    };
    // A pair that takes its step inside its decision is judged there, under
    // either kind of admission ([`pair`]).
    Ok((word, Some(sized)))
}

/// The limits' step: charges the request `facts` state once in each limit of the admission its own
/// binding names, by one request and `body_tokens` tokens, at `now`. A limit that does not enforce
/// judges alone, and one with no room takes nothing. The limits that enforce answer together
/// ([`limits::judge`]): a request that one of them has no room for charges no limit, and its
/// decision is the shed this step answers ([`limited`]); neither its judge nor its hold is asked.
/// `None` for a request that goes on. A rate limit counts a request of every band, whatever its
/// load limits answer.
///
/// `body_tokens` is the size the host or a controller's asker states of the body; a limit of tokens
/// charges that alone, so zero charges no token whatever the prompt holds. `pools` are the pools
/// its plan books, which a ticket bears; the step reads `asker`'s ticket and gateway ([`Asker`]).
///
/// # Invariants
///
/// - Skipped, and tested by no caller: a retry, a decision a placing call makes again and an ask
///   its host states as made again ([`first_ask`]): each was charged at its first ask, if at all.
/// - Skipped too: a ticket's turn ([`Tickets::turned_for`]) and a controller's ask on its own
///   ticket ([`Tickets::own_for`](super::tickets::Tickets::own_for)): charged when it was taken.
/// - Any other ticket is a new arrival: on the engine's own call, a request whose ticket still
///   waits under its admission is charged once more, and the hold answers that ticket again.
/// - The hold takes the ticket behind this read, so a request that hands its ticket back ahead of
///   its turn may be charged twice, where the turn comes between.
/// - Two requests that hand one turned ticket back at once both pass here uncharged.
///
/// [`Tickets::turned_for`]: super::tickets::Tickets::turned_for
#[cold]
#[inline(never)]
pub(super) fn charge(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Option<Decision> {
    let told = |amount| would_refuse(requested(late), asker, amount);
    charge_telling(own, facts, body_tokens, pools, late, asker, now, told)
}

/// [`charge`] for a host's own request ahead of a making, at a place that
/// a pick or a draw decides: no call's request stands for the step to
/// read, and no asker's word. The request is charged the size it states
/// of its body, on the pool of its one list. A rate limit under
/// `count-only` that has no room for it says so in the request's own cell
/// ([`PlaceRequest::would_refuse_kept`]).
///
/// Out of line and cold, as [`charge`] is.
#[cold]
#[inline(never)]
pub(super) fn charge_unmade(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    request: &PlaceRequest<'_>,
    now: Instant,
) -> Option<Decision> {
    let told = |amount| would_refuse(Some(request), None, amount);
    charge_telling(
        own,
        facts,
        request.body_tokens,
        FIRST,
        None,
        None,
        now,
        told,
    )
}

/// The request of a host's own placing call, where the step is handed
/// the request as that call made it (`late`): the one whose cell the
/// limits' teller writes ([`would_refuse`]).
#[inline(always)]
fn requested<'m, 'a>(late: Option<&'m Made<'_, 'a>>) -> Option<&'m PlaceRequest<'a>> {
    late.map(|made| made.request)
}

/// Tells that a rate limit under `count-only` had no room for `amount`, and the request goes on:
/// for an ask that a controller decides (`asker`) the word waits with the deciding thread
/// ([`hold::would_refuse_unfiled`]); for a host's own request (`request`) it is written in the cell
/// the request lends ([`PlaceRequest::would_refuse_kept`]); with neither, nobody is told. A limit
/// calls it with its lock free again; it allocates nothing.
#[cold]
#[inline(never)]
fn would_refuse(request: Option<&PlaceRequest<'_>>, asker: Option<&Asker>, amount: LimitAmount) {
    match (asker, request) {
        (Some(_), _) => hold::would_refuse_unfiled(amount),
        (None, Some(request)) => request.would_refuse(amount),
        (None, None) => {}
    }
}

/// The body of [`charge`], in line at its two entries. `told` is told the
/// amount that a rate limit under `count-only` had no room for, where the
/// request goes on ([`limits::judge`]).
#[inline(always)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the limits' step reads of a request, and who is told of a limit that lacks"
)]
fn charge_telling(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
    told: impl Fn(LimitAmount),
) -> Option<Decision> {
    if facts.attempt != 0 || !first_ask(late) {
        return None;
    }
    let engine = own.document.spec.engine();
    let admitted = engine.admitted()?;
    let at = engine.binding_position_of(facts, facts.phase)?;
    let (list, enforces, named) = admitted.limited_of(at)?;
    // The request's own ticket: it was charged when it took the ticket,
    // under the admission its document named then. Any other ticket
    // leaves its request a new arrival.
    let (tickets, model) = (&own.tickets, facts.model);
    let charged = match asker {
        // A controller's word of the ask: the ticket its gateway states,
        // at its turn and while it still waits, as the hold answers it.
        Some(asker) => asker
            .ticket
            .is_some_and(|id| tickets.own_for(id, asker.gateway, named, model, pools)),
        // The engine's own call: the turn of the ticket it carried.
        None => {
            let carried = late.and_then(Made::ticket);
            carried.is_some_and(|ticket| tickets.turned_for(ticket.id, model, pools))
        }
    };
    if charged {
        return None;
    }
    let (tenant, now_micros) = (facts.tenant.hash, own.clock.micros(now));
    hold::would_refuse_begins(asker);
    let no_room = limits::judge(list, enforces, tenant, body_tokens, now_micros, told)?;
    Some(limited_at(own, facts, no_room, late, at))
}

/// [`charge`] under a document that states a limit of tokens, answering for a request that goes on
/// the word of its charge ([`Charged`]): the limits of tokens that took its part, which its lease's
/// end trues up. Its caller keeps the word behind the request's decision, where that picks a worker
/// ([`super::hold::charged`]). The word is none where no limit of tokens took the request's part.
/// An admission that states no limit of tokens keeps no word ([`Admitted::kept_of`]): its request
/// is judged as [`charge`] judges it, and its word is none, made again too.
///
/// It is asked at each ask of a request, where [`charge`] is asked at the first alone. `asker` is
/// what a controller says of the ask ([`Asker`]), read as [`charge`] reads it; a controller's
/// entry hands no call's request, so each of its asks is a first ask but for a retry.
///
/// # Invariants
///
/// - A retry that names no worker it tried followed a refusal, and a request handed on behind a
///   pick its call gave up ([`Made::passed`]) was charged by its controller: neither takes a word.
/// - Any other request that [`charge`] skips charges nothing and takes the word made again
///   ([`Charged::again`]), so it is trued up at the end of whichever of its decisions is sent.
/// - It gives back where the limits in force charged the request: a later decision of a first
///   attempt whose request arrived with its call ([`Made::arrived`]), or a ticket of this document.
/// - Any other word made again takes alone: its end gives nothing back, and takes what the request
///   used beyond its size.
/// - Where this engine charged the first attempt of a retry handed on behind a given-up pick, with
///   no answer in time then, that charge stands as it is.
///
/// # Errors
///
/// The shed of a request that a limit in `enforce` refuses.
///
/// [`Admitted::kept_of`]: crate::engine::framework::admission::Admitted::kept_of
#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_keeping(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Result<Charged, Decision> {
    let engine = own.document.spec.engine();
    let listed = engine.admitted().and_then(|admitted| {
        let at = engine.binding_position_of(facts, facts.phase)?;
        let (list, enforces, place) = admitted.kept_of(at)?;
        Some((admitted, at, list, enforces, place))
    });
    let Some(listed) = listed else {
        return Ok(Charged::NONE);
    };
    charge_at(own, listed, facts, body_tokens, pools, late, asker, now)
}

/// What the limits' step that keeps the word of a charge looks up of a
/// request's admission ([`Admitted::kept_of`]): the admissions in force,
/// the place of the request's binding, the admission's limits, whether one
/// of them enforces, and its place among the admissions that state a
/// limit, where it states a limit of tokens.
type Listed<'d> = (&'d Arc<Admitted>, u32, &'d [Limit], bool, Option<usize>);

/// The body of [`charge_keeping`] behind its lookup, `listed`. In line at
/// its two callers, each with a lookup of its own: the step of a document
/// that takes no estimate runs as it did, and the step of one that takes
/// them charges a request that owes none here ([`charge_looking`]).
#[inline(always)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "what the limits' step reads of a request, and what its caller looked up"
)]
fn charge_at(
    own: Loaded<'_, '_>,
    (admitted, at, list, enforces, place): Listed<'_>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Result<Charged, Decision> {
    let tenant = facts.tenant.hash;
    // The word made again: none under an admission that states no limit
    // of tokens.
    let again = |gives| {
        let word = |place| Charged::again(list, place, tenant, body_tokens, gives);
        place.map_or(Charged::NONE, word)
    };
    if facts.attempt != 0 || !first_ask(late) {
        // A request handed on behind a pick its call gave up was charged by its controller, and a
        // retry that names no worker it tried was never charged: neither takes a word. Here the
        // word gives back only at a first attempt whose request arrived with its call.
        if late.is_some_and(Made::passed) {
            return Ok(Charged::NONE);
        }
        let placed = facts.attempt == 0 || !facts.tried.is_empty();
        let gives = facts.attempt == 0 && late.is_some_and(Made::arrived);
        return Ok(if placed { again(gives) } else { Charged::NONE });
    }
    // The request's own ticket: its request was charged when it took the
    // ticket, by the limits of the document that issued it. Any other
    // ticket leaves its request a new arrival.
    let issued = match asker {
        // A controller's word of the ask: the ticket its gateway states,
        // at its turn and while it still waits, as the hold answers it.
        Some(asker) => asker.ticket.and_then(|id| {
            let (.., named) = admitted.limited_of(at)?;
            let (tickets, model) = (&own.tickets, facts.model);
            let (under, filed_under) = tickets.own_under(id, asker.gateway, named, model, pools)?;
            // No refund under a later term: a copy may have replaced the counters that charged it.
            Some((under, filed_under == asker.minted_under))
        }),
        // The engine's own call: the turn of the ticket it carried.
        None => {
            let carried = late.and_then(Made::ticket);
            let under =
                carried.and_then(|ticket| own.tickets.turned_under(ticket.id, facts.model, pools));
            under.map(|under| (under, true))
        }
    };
    if let Some((under, this_term)) = issued {
        let again = |gives| again(gives && this_term);
        return Ok(turned(under, Rooms::number(own.document), again));
    }
    let now_micros = own.clock.micros(now);
    // A limit under `count-only` that lacks says so: to the request's host,
    // or to the thread that decides the request for a controller.
    hold::would_refuse_begins(asker);
    let told = |amount| would_refuse(requested(late), asker, amount);
    let no_room = match place {
        Some(place) => match limits::judge_marking(list, tenant, body_tokens, now_micros, told) {
            Ok(charged) => return Ok(Charged::first(list, place, charged, tenant, body_tokens)),
            Err(no_room) => no_room,
        },
        // No limit of the admission counts a token: the judge that keeps
        // no word, handed the list's word of a limit that enforces.
        None => match limits::judge(list, enforces, tenant, body_tokens, now_micros, told) {
            None => return Ok(Charged::NONE),
            Some(no_room) => no_room,
        },
    };
    Err(limited_at(own, facts, no_room, late, at))
}

/// The word of a ticket's turn. The ticket states `under`, the number of
/// the document whose limits charged its request, and `again` makes the
/// word again: it gives back where that document is `in_force`, and takes
/// alone under any other. The ticket of a put-back whose charge
/// a good end trued up first states no document ([`TRUED_UP`]). Its turn
/// takes the word of none: the end of the second run settles nothing, so
/// the request is charged what the run that was trued up used, whichever
/// of its host's two words came first.
///
/// The turn's first decision takes the ticket up. A later decision of
/// that call, behind a pick it gave up, is handed no word of the ticket:
/// it takes the word of any later decision ([`charge_at`]), and its end
/// takes what the run used beyond the request's size.
fn turned(under: u64, in_force: u64, again: impl FnOnce(bool) -> Charged) -> Charged {
    if under == TRUED_UP {
        return Charged::NONE;
    }
    again(under == in_force)
}

/// What the limits' step answers a request under a document that takes
/// estimates ([`charge_looking`]).
pub(super) enum Looked<'d> {
    /// The word of the request's charge, as [`charge_keeping`] answers it:
    /// the request was charged here, or before.
    Kept(Charged),
    /// The request passed the look. Its charge is owed inside its
    /// decision, where its estimate is to be had ([`charge_owed`]).
    Owed(Owed<'d>),
}

/// The charge that a request owes inside its decision ([`Looked::Owed`]):
/// the limits of its admission and their admission's place among those of
/// the document that state a limit, the request's tenant, the size of its
/// body, and the instant of its decision on the engine's clock.
#[derive(Clone, Copy)]
pub(super) struct Owed<'d> {
    /// The place of the request's binding in the document: what a refusal
    /// of the charge names its `refusal` block by.
    at: u32,
    list: &'d [Limit],
    place: usize,
    tenant: u64,
    body_tokens: u32,
    now_micros: u64,
}

impl Owed<'_> {
    /// The size of the request's body, as its host states it: what the
    /// estimate of its cached part is a share of.
    pub(super) const fn body_tokens(&self) -> u32 {
        self.body_tokens
    }
}

/// [`charge_keeping`] for a made single request of a host's own process, under a document one of
/// whose limits states the budget of a part of the input
/// ([`InForce::limits_estimate`](super::document::InForce::limits_estimate)). A new arrival that
/// passes the look owes its charge inside its decision ([`Looked::Owed`]), where the cached part of
/// its body is estimated, if its admission's limits state a part of the input
/// ([`Admitted::estimates_at`]), its body states its size and its own profile reads the workers
/// that hold a prompt ([`Engine::profile_reads_affinity`]). Every other request is charged here as
/// [`charge_keeping`] charges it. A request charged before owes nothing and takes the word made
/// again; those tests stand ahead of the look, so a request is charged once whatever its estimate.
///
/// # Invariants
///
/// - [`limits::look_ahead`] can settle a refusal but cannot charge the request. A refund before
///   [`charge_owed`] still leaves both parts subject to their limits.
/// - A ticket's turn takes the cached part its ticket kept of the first charge
///   ([`Tickets::turned_charged`]) to correct the cached and uncached charges at the end. It
///   takes that part whatever its profile reads: a spec pushed since the charge may have turned
///   the profile to one that names no holder, and the part still stands in the cached budget.
/// - A retry and a later ask take [`charge_keeping`]'s word, with no estimate: the first word ended
///   untrued ahead of it, moving its estimated part to the uncached budget ([`Admitted::untrued`]).
///
/// # Errors
///
/// The shed of a request that a limit in `enforce` refuses here.
///
/// [`Admitted::estimates_at`]: crate::engine::framework::admission::Admitted::estimates_at
/// [`Admitted::untrued`]: crate::engine::framework::admission::Admitted::untrued
/// [`Engine::profile_reads_affinity`]: crate::engine::Engine::profile_reads_affinity
/// [`Tickets::turned_charged`]: super::tickets::Tickets::turned_charged
#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_looking<'d>(
    own: Loaded<'_, 'd>,
    facts: &RequestFacts<'_>,
    body_tokens: u32,
    pools: u8,
    late: Option<&Made<'_, '_>>,
    now: Instant,
) -> Result<Looked<'d>, Decision> {
    let engine = own.document.spec.engine();
    let listed = engine.admitted().and_then(|admitted| {
        let at = engine.binding_position_of(facts, facts.phase)?;
        let (list, enforces, place) = admitted.kept_of(at)?;
        Some((admitted, at, list, enforces, place))
    });
    let Some(listed) = listed else {
        return Ok(Looked::Kept(Charged::NONE));
    };
    let (admitted, at, list, enforces, place) = listed;
    // A list that takes an estimate states a limit of tokens, so it has a
    // place among the lists that state one.
    let estimated = place.filter(|&place| admitted.estimates_at(place));
    let reads = || engine.profile_reads_affinity(facts.model, facts.phase);
    // A retry and a call's later ask owe no charge: each takes the word that [`charge_at`] makes
    // it. A request with no ticket that states no size, or whose profile names no holder, is
    // tested for its first ask once, by [`charge_at`].
    let first = || facts.attempt == 0 && first_ask(late);
    let sized = estimated.filter(|_| body_tokens != 0);
    let tenant = facts.tenant.hash;
    // The ticket's own turn: its request was charged when it took the
    // ticket, which kept the part that was charged as cached. The part is
    // read ahead of the profile's word: a spec pushed since may have turned
    // the profile, and the part still stands in the cached budget.
    let turn = sized.zip(late.and_then(Made::ticket)).filter(|_| first());
    let turn = turn.and_then(|(place, ticket)| {
        let (under, cached) = own.tickets.turned_charged(ticket.id, facts.model, pools)?;
        let again = |gives| Charged::again(list, place, tenant, body_tokens, gives);
        Some(turned(under, Rooms::number(own.document), again).holding(cached))
    });
    if let Some(word) = turn {
        return Ok(Looked::Kept(word));
    }
    let Some(place) = sized.filter(|_| reads() && first()) else {
        // No estimate is owed or to be had: the request is charged here,
        // as a host's own request is under any document.
        let word = charge_at(own, listed, facts, body_tokens, pools, late, None, now);
        return word.map(Looked::Kept);
    };
    let now_micros = own.clock.micros(now);
    if enforces {
        if let Some(no_room) = limits::look_ahead(list, tenant, body_tokens, now_micros) {
            return Err(limited_at(own, facts, no_room, late, at));
        }
    }
    Ok(Looked::Owed(Owed {
        at,
        list,
        place,
        tenant,
        body_tokens,
        now_micros,
    }))
}

/// The charge that a request owes inside its decision ([`Looked::Owed`]), made where the decision
/// is handed the rows its binding's profile named. `cached` is the part of the request's body that
/// its deepest holder holds, by the engine's estimate: nothing where the decision reached no
/// naming, so that the whole body is charged as uncached. Each limit is charged that part in its
/// cached budget and the rest of the body in its uncached one ([`limits::judge_estimated`]), and
/// every other amount as ever. It is the request's one charge, and its real test: a request that
/// passed the look may still be refused here, where another request took the room since. The word
/// keeps the estimate ([`Charged::holding`]) to correct the cached and uncached charges at the end.
///
/// # Errors
///
/// The shed of a request that a limit in `enforce` refuses, as
/// [`charge_keeping`] answers it.
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the request's decision, and a boxed one would allocate at each refused request"
)]
pub(super) fn charge_owed(
    own: Loaded<'_, '_>,
    owed: &Owed<'_>,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
    cached: u32,
) -> Result<Charged, Decision> {
    let held = Held::of(owed.body_tokens, cached);
    // A host's own request: no asker's word stands for it.
    let told = |amount| would_refuse(requested(late), None, amount);
    match limits::judge_estimated(owed.list, owed.tenant, held, owed.now_micros, told) {
        Ok(charged) => {
            let (list, tokens) = (owed.list, owed.body_tokens);
            let word = Charged::first(list, owed.place, charged, owed.tenant, tokens);
            Ok(word.holding(held.cached()))
        }
        Err(no_room) => Err(limited_at(own, facts, no_room, late, owed.at)),
    }
}

/// The shed of a request that a limit in `enforce` refuses: the reason of a flow limit under the
/// limits' name, with what `no_room` says of the refusal: its retry hint (the seconds until every
/// limit that refused has room, zero where no retry helps) and the first amount that had no room.
/// It names no side, and no host may hold the request. Its trace bears the request's `seed` and
/// the `generation` in force.
fn limited(no_room: NoRoom, seed: u64, generation: u64) -> Decision {
    Decision::Shed(Shed {
        reason: ShedReason::FlowLimit,
        emptied_by: ADMISSION_LIMIT,
        retry_after_secs: no_room.retry_after_secs,
        wait_allowed: false,
        amount: no_room.amount,
        side: None,
        trace: Trace {
            seed,
            generation,
            ..Trace::default()
        },
    })
}

/// [`limited`] for the request of `facts` under the document `own` reads, whose binding stands at
/// `at` of that document. A placing call's typed refusal has no field for the amount, so for a
/// placing call's request (`late`) the amount is also written in the cell that request lends
/// ([`Made::refused_for`]), where the limit's `refusal` block for the binding at `at` is named.
fn limited_at(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    no_room: NoRoom,
    late: Option<&Made<'_, '_>>,
    at: u32,
) -> Decision {
    if let Some(made) = late {
        made.refused_for(own, at, no_room.amount);
    }
    limited(no_room, facts.seed, own.document.spec.generation())
}

/// [`pair`] at an entry that is handed no call's request and issues no lease whose word would end a
/// booking: the lists' own decision ([`PairLists::decide`]) and the one a deciding thread asks. Its
/// pair is charged and judged at each first decision ([`unleased`]), and no end trues the charge
/// up. A pair whose admission keeps a booking under `count-only` takes the step here
/// ([`hold::step`]) and its booking ends at once: it is counted against the room that the kept
/// bookings leave. A pair whose admission holds requests is the hold's, at the entries that ask it,
/// and is not judged here; nor is a pair that the lists' own decision sizes by its prefills' column
/// ([`PairLists::decide_over`]). The answer is the shed of a pair that a limit in `enforce`
/// refuses; such a pair is not judged, and takes no step here. `asker` is what a controller says of
/// the ask ([`Asker`]): the limits' step charges the size its frame states, and reads its ticket
/// and its gateway ([`charge`]). The lists' own decision hands none.
#[cold]
#[inline(never)]
pub(super) fn pair_unleased(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    lists: &PairLists<'_>,
    wires: WireModes,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<Decision> {
    // An entry here is handed no call's request.
    let sides = pair_sides(own, lists, wires)?;
    unleased(own, facts, &sides, None, asker, loads, now)
}

/// [`pair_unleased`] under a document that states a limit of tokens, for a pair that a controller
/// decides. The pair is charged by the step that keeps the word of its charge ([`charge_keeping`]),
/// by its asker's word, and is judged behind it as there: the judge, and the step of an admission
/// that keeps a booking under `count-only`. The word is the answer. Its entry leaves it with the
/// deciding thread behind the pair's decision, under no seed ([`hold::Unfiled`]), and the
/// controller keeps it under the lease that it files: the end of the pair's decode trues the
/// limits up by it. A pair that the decision declines for its wires is neither charged nor judged,
/// and its word is none.
///
/// # Errors
///
/// The shed of a pair that a limit in `enforce` refuses: the pair is not
/// judged, and its entry answers the shed in the place of its decision.
#[cold]
#[inline(never)]
#[expect(
    clippy::result_large_err,
    reason = "matched where it is returned: the refusal is the pair's decision, and a boxed one would allocate at each refused pair"
)]
pub(super) fn pair_unleased_keeping(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    lists: &PairLists<'_>,
    wires: WireModes,
    asker: &Asker,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Result<Charged, Decision> {
    let Some(sides) = pair_sides(own, lists, wires) else {
        return Ok(Charged::NONE);
    };
    let stated = asker.body_tokens;
    let word = charge_keeping(own, facts, stated, FIRST | DECODES, None, Some(asker), now)?;
    // Judged as the road that keeps no word judges ([`unleased`]): the
    // booking of a step under `count-only` ends at once. A controller's
    // pair is handed no call's request.
    let load_limits = judge(own, facts, &sides, None, loads, now);
    if let Some(load_limits) = load_limits.filter(|load_limits| !load_limits.hold().enforce) {
        drop(hold::step(
            own,
            load_limits,
            facts,
            road::<2>(),
            None,
            None,
            now,
            true,
        ));
    }
    Ok(word)
}

/// A pair's two lists as its judges read them, the prefills' first.
/// `None` for a pair that its decision declines for its `wires`: its
/// lists are dialed on a wire the request does not state.
#[inline(always)]
fn pair_sides<'m>(
    own: Loaded<'_, '_>,
    lists: &PairLists<'m>,
    wires: WireModes,
) -> Option<[&'m PoolMembers; 2]> {
    let sides = [own.members_of(lists.prefill), own.members_of(lists.decode)];
    let dialed = sides[0].wires().union(sides[1].wires());
    (wires.is_empty() || wires.contains(dialed)).then_some(sides)
}

/// The charge ([`charged_first`]) and then the judge ([`judge`]) of a request over `pools`, ahead
/// of its decision ([`unleased`], [`leased`]). A request that a limit in `enforce` refuses is not
/// judged, and the answer is its shed; otherwise the answer is the judge's.
#[inline(always)]
fn judged<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: &[&'m PoolMembers; N],
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> (Option<Decision>, Option<&'m Arc<LoadLimits>>) {
    let refused = charged_first(own, facts, late, asker, now);
    if refused.is_some() {
        return (refused, None);
    }
    (None, judge(own, facts, pools, late, loads, now))
}

/// The limits' half of [`judged`]: the shed of a request that a rate limit
/// in `enforce` refuses, and `None` for one that goes on. A pair's judge at
/// the entry that leases it asks it by itself ([`pair`]): a pair that is
/// judged inside its decision is charged there and not judged. So does
/// the lists' own decision of such a pair ([`PairLists::decide_over`]).
#[inline(always)]
pub(super) fn charged_first(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> Option<Decision> {
    if !own.document.charges {
        return None;
    }
    let own_size = || super::made::body_tokens(late);
    let stated = asker.map_or_else(own_size, |asker| asker.body_tokens);
    let on = FIRST | DECODES;
    charge(own, facts, stated, on, late, asker, now)
}

/// The ask of a request at an entry that issues no lease whose word would end a booking, over
/// `pools`: a pair's two lists ([`pair_unleased`]) or an encode request's three
/// ([`super::encode`]). The request is charged and judged ([`judged`]). One whose admission keeps a
/// booking under `count-only` then takes the step on its road's pools ([`hold::step`], [`road`]),
/// and its booking ends at once: it is counted against the room that the kept bookings leave, and
/// no part of it stays booked. Load limits under `enforce` take no step here.
///
/// `asker` is what a controller says of the ask ([`Asker`]): the limits' step charges the size its
/// frame states, and reads its ticket and its gateway ([`charge`]). The hold's step is handed no
/// asker's word: under `count-only` it takes no ticket back. The answer is the shed of a request
/// that a limit in `enforce` refuses; such a request is not judged, and takes no step.
#[inline(always)]
pub(super) fn unleased<const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: &[&PoolMembers; N],
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<Decision> {
    let (refused, load_limits) = judged(own, facts, pools, late, asker, loads, now);
    if let Some(load_limits) = load_limits.filter(|load_limits| !load_limits.hold().enforce) {
        // The booking ends at this value's drop.
        let road = road::<N>();
        drop(hold::step(
            own,
            load_limits,
            facts,
            road,
            late,
            None,
            now,
            true,
        ));
    }
    refused
}

/// [`unleased`]'s twin at an entry whose pick takes a lease, over `pools`: an encode request's
/// three lists, or its pair's two where it carries no item ([`super::encode`]). The request is
/// charged and judged ([`judged`]); one whose admission keeps a booking then takes the step by its
/// own road ([`hold::step`], [`road`]), in either mode, and a ticket or a refusal is its answer. A
/// part that books is handed back: a host's own process keeps it under the pair's lease
/// ([`hold::Booking::keep_pair`]), a controller's entry under the request's seed until its thread
/// files that lease ([`hold::Booking::keep_unfiled`]). A request whose road holds the encoders'
/// pool passes the step with nothing booked where that pool holds no worker at all.
///
/// The hold is for a request whose own binding states the plan `epd` (`Engine::binds_epd`, looked
/// up only for a request whose admission keeps a booking). A request of another plan's binding is
/// declined behind this ask, no hold takes it, and it is asked as [`unleased`] asks it.
#[inline(always)]
pub(super) fn leased<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: &[&'m PoolMembers; N],
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> hold::Step<'m> {
    let (refused, load_limits) = judged(own, facts, pools, late, asker, loads, now);
    if let Some(refused) = refused {
        return hold::Step::Answer(refused);
    }
    stepped::<N>(own, facts, load_limits, late, asker, now)
}

/// [`leased`] for a request that the limits charged ahead of this ask, by
/// the step that keeps the word of a charge ([`charge_keeping`]): an encode
/// request under a document that states a limit of tokens
/// ([`super::encode`]), at the entry that leases its pair and at a
/// controller's. The request is judged ([`judge`]) and takes its step as
/// there, and no limit is asked again: it is charged once. The entry that
/// leases is a host's own, and hands no asker's word. A controller's hands
/// what it says of the ask (`asker`), and the step reads it as there.
#[inline(always)]
pub(super) fn leased_charged<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: &[&'m PoolMembers; N],
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> hold::Step<'m> {
    let load_limits = judge(own, facts, pools, late, loads, now);
    stepped::<N>(own, facts, load_limits, late, asker, now)
}

/// The step of a request of `N` lists behind its judge, whose answer is
/// `load_limits` ([`leased`], [`leased_charged`]): one body for both, in
/// line at each.
#[inline(always)]
fn stepped<'m, const N: usize>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    load_limits: Option<&'m Arc<LoadLimits>>,
    late: Option<&Made<'_, '_>>,
    asker: Option<&Asker>,
    now: Instant,
) -> hold::Step<'m> {
    // The judge's answer is the load limits of an admission that keeps a
    // booking: a request of an `epd` binding then takes the pair's step.
    let epd = || own.document.spec.engine().binds_epd(facts);
    match load_limits {
        Some(load_limits) if epd() => {
            hold::step(own, load_limits, facts, road::<N>(), late, asker, now, true)
        }
        // Any other is declined behind this ask: no hold takes it, and a
        // booking under `count-only` ends at this value's drop.
        Some(load_limits) if !load_limits.hold().enforce => {
            let road = road::<N>();
            drop(hold::step(
                own,
                load_limits,
                facts,
                road,
                late,
                None,
                now,
                true,
            ));
            hold::Step::Go
        }
        _ => hold::Step::Go,
    }
}

impl InProcess {
    /// Tells `each` every count of the requests the document's admissions judged: for each
    /// admission that is on, each band its range can hold (the contract's four by number, every
    /// other as one) by each answer, a count of zero too. It takes no lock and allocates nothing,
    /// and under a document that turns no admission on it tells nothing.
    ///
    /// A count is its admission's, by name. It never goes down while that name stands in the
    /// document in force, whatever document is applied; a name that leaves a document and comes
    /// back later starts at zero. So a host that adds up growth between two reads takes a count
    /// below its last read whole, as a counter that started again. A request judged under the
    /// standing document while a later one is applied is counted too. In a host under a
    /// controller, a request decided under a load limit that reads a load report is counted in no
    /// answer: that host hears no report, and the request goes on with no ticket.
    pub fn admission_counts(&self, each: impl FnMut(AdmissionCount<'_>)) {
        if let Some(admitted) = self.in_force().spec.engine().admitted() {
            admitted.counts(each);
        }
    }

    /// Tells `each` every load limit of the document's admissions as
    /// it stands, for each model whose requests were asked so far: what
    /// its workers hold, what they can hold and how many of them the load limit
    /// counts. A load limit of a document that is no longer in force is told no
    /// more. Neither is one that reads a load report, in a host under a
    /// controller: that host hears none, so the load limit counts nothing
    /// there.
    ///
    /// It takes the lock the load limits are restated under, for one read of
    /// each load limit: `each` must not ask the engine a decision.
    pub fn admission_load_limits(&self, each: impl FnMut(AdmissionLoadLimitUse<'_>)) {
        if let Some(admitted) = self.in_force().spec.engine().admitted() {
            admitted.uses(each);
        }
    }

    /// A load snapshot was published: each worker whose report is new in
    /// `loads` has its part restated in the load limits that count it, and no
    /// other worker has. The engine's own task calls it at each snapshot
    /// it takes of its host's channel. A host that runs no such task
    /// calls it at each snapshot it reads itself ([`Self::reported`]),
    /// and one that does neither feeds its load limits no report. A snapshot
    /// told twice restates nothing the second time.
    ///
    /// A report may open room: each order of tickets is woken behind it,
    /// on the load limits as the report left them.
    pub(crate) fn admitted_loads(&self, loads: &Arc<LoadSnapshot>, now: Instant) {
        let document = self.in_force();
        if let Some(admitted) = document.spec.engine().admitted() {
            admitted.reported(loads, &self.clock, now);
            self.tickets.reported(&*document, now);
        }
    }

    /// The load limits' part of the upkeep at `now`: every worker's part is
    /// restated, so a worker whose report grew stale, one that turned not
    /// ready and one that no standing list names are counted no more.
    /// The limits' part follows it: each limit drops the counters that
    /// have filled again, and says once why it passed a request uncounted.
    ///
    /// Ahead of the two, the amounts of the admissions that follow the
    /// count of hosts are stated anew where that count moved since
    /// ([`Self::set_hosts`]): the tickets' pass behind this one reads
    /// the room as the turn left it.
    pub(super) fn admitted_swept(&self, now: Instant) {
        let document = self.in_force();
        self.follow_hosts(&document, now);
        if let Some(admitted) = document.spec.engine().admitted() {
            admitted.swept(&self.clock, now);
        }
    }

    /// Tells the engine how many hosts decide alone under one spec, the caller among them: the
    /// count that an admission's `share: auto` divides by. A host that says the word on its catalog
    /// ([`StageRegistry::stating_hosts`](crate::stages::StageRegistry::stating_hosts)) calls it
    /// once ahead of its first request and at each change of the count, from any thread. A host
    /// that does not say the word is one host alone, and `auto` is the whole there.
    ///
    /// The call is one store; no request reads the count. The engine's task states the amounts of
    /// the document in force anew at its next upkeep
    /// ([`DecisionEngine::sweep`](crate::engine::DecisionEngine::sweep)): an `auto` part is 1 over
    /// the count, of a load limit's room and of a rate limit's budget alike. A scrape reads the
    /// count stated last (`smg_policy_hosts`, [`Self::render_series`]).
    ///
    /// # Invariants
    ///
    /// - A larger part opens room at once. Under a smaller one nothing placed is taken back: the
    ///   host places nothing more on a load limit until its own side has fallen.
    /// - A rate limit's counters keep what was spent and are settled at that upkeep; a counter over
    ///   its new bucket refuses until the refill has paid.
    /// - Until the upkeep behind a first count, `auto` reads as a share of 0
    ///   ([`Self::awaits_hosts`]): an `auto` rate limit keeps each request out, retry hint 1 s.
    /// - Meanwhile a load limit of such an admission passes one request where its room holds it.
    /// - A count stated before the task's first poll holds from the first request ([`Self::run`]);
    ///   a document put in force after the call stands at it from its start ([`Self::apply`]).
    pub fn set_hosts(&self, hosts: NonZeroU32) {
        self.hosts.store(hosts.get(), Release);
    }

    /// Whether the engine reads a `share: auto` as a share of 0 for want of a count: an admission
    /// of the document in force that a binding names has a `share` of `auto`, written or left out,
    /// in a host that says it states the count of hosts
    /// ([`StageRegistry::stating_hosts`](crate::stages::StageRegistry::stating_hosts)), and the
    /// amounts of that document stand at no count of hosts yet. The gateway can pass one
    /// request under its auto load limits while it waits.
    ///
    /// A count that the host states ([`Self::set_hosts`]) is put in force at the engine's next
    /// upkeep, so the answer turns `false` at that pass, a second behind the first count at the
    /// most, and not at the call. A host asks it ahead of its first request, as a gateway's
    /// readiness does: a host that turns ready on `false` sends no request into the wait. It takes
    /// no lock.
    #[must_use]
    pub fn awaits_hosts(&self) -> bool {
        let document = self.in_force();
        let admitted = document.spec.engine().admitted();
        admitted.is_some_and(|admitted| admitted.awaits_hosts())
    }

    /// States the amounts of `document`'s admissions that follow the
    /// count of hosts anew, where the count stated last is not the one
    /// they stand at ([`Admitted::turn`]). A document none of whose
    /// admissions follows it pays one test.
    pub(super) fn follow_hosts(&self, document: &InForce, now: Instant) {
        if let Some(admitted) = document.spec.engine().admitted() {
            admitted.share_first(&self.first);
            admitted.turn(|| self.hosts.load(Acquire), &self.clock, now);
        }
    }

    /// The count of hosts as the engine's host stated it last, and zero
    /// while it stated none: the one row of `smg_policy_hosts`.
    pub(super) fn hosts_stated(&self) -> u32 {
        self.hosts.load(Relaxed)
    }

    /// Wakes the orders of tickets where a call of `document` owes it: a
    /// turn ended at a pick or was given up, or a part came off a worker
    /// that has room again, while a ticket waited. One test of the
    /// admissions' word, in line behind each such call
    /// ([`Admitted::takes_owed`]): under a document whose orders are owed
    /// nothing it is all a request pays.
    ///
    /// [`Admitted::takes_owed`]: crate::engine::framework::admission::Admitted::takes_owed
    #[inline(always)]
    pub(super) fn wake_owed(&self, document: &InForce) {
        let admitted = document.spec.engine().admitted();
        if admitted.is_some_and(|admitted| admitted.takes_owed()) {
            self.woken(document);
        }
    }

    /// A release, a prefill ending before decode, or a dispatch that revises a
    /// booking can give a worker room. Wake the next ticket in that same call.
    #[inline(always)]
    pub(super) fn told_in_line(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        let sends = document.spec.engine();
        self.told_of(sends, sends, held, said);
        let frees = match said {
            Said::Released(..) => true,
            Said::Completed(ended) => ended.side == Side::Prefill,
            Said::Dispatched(..) => sends.admitted().is_some_and(|admitted| admitted.holds()),
        };
        if frees {
            self.wake_owed(document);
        }
    }

    /// The wake that [`Self::wake_owed`] owes, out of line: each order of
    /// tickets is woken on the load limits as they stand, at the instant
    /// of the clock that the upkeep's pass and a report's telling read.
    /// So a ticket's wait is one length for the three: under a host whose
    /// clock stands still, a wake behind a release reads the age that the
    /// next pass reads.
    #[cold]
    #[inline(never)]
    fn woken(&self, document: &InForce) {
        let now = tokio::time::Instant::now().into_std();
        self.tickets.reported(document, now);
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/engine/in_process/admitted/tests.rs"]
mod tests;
