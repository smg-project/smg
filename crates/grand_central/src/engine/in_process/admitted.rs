//! The admission step of the engine over worker lists: where a request is
//! judged against its admission's load limits, and where the load limits are
//! told what they are restated by.
//!
//! **The judge.** A request whose binding names an admission that is on
//! comes to its whole decision, and is judged ahead of it ([`judge`]): a
//! single request on the road of a request that is asked a word ahead
//! ([`signals::decide`](super::signals::decide)), a pair at its first
//! decision. Every decision of the engine over worker lists passes
//! there. A host that decides over rows of its own, by `Engine::decide`
//! or `Engine::decide_pair`, has no request judged. This build runs an
//! admission in an SMG gateway, in the standalone service and in a host
//! that links the library. An admission that
//! keeps a booking, under `enforce` or under `count-only` at a `share`
//! under 1 or one that follows the count of hosts, has its answer from
//! the step that holds requests
//! ([`super::hold`]). At an entry that issues no lease a pair under
//! `count-only` takes that step in its judge, and its booking ends there
//! ([`pair_unleased`]). Under `count-only` at the whole share the judge runs
//! that step's judgment here: it counts the answer and places the
//! request at once. A document that turns no admission on runs none of
//! it: a single request's whole decision holds no instruction of an
//! admission, and neither does the body of a pair's. The entry of the
//! engine's own call for a pair reads the one byte for its shadows and
//! for the judge. A pair's entry that issues no lease reads it for the
//! judge alone: one test.
//!
//! **The charge.** Under a document whose admissions state a limit a
//! request is charged ahead of its judge and of its hold ([`charge`]):
//! once, at its first decision, in each limit of its own binding's
//! admission. A single request is charged on the road of a request
//! asked a word ahead, and a pair in its judge's one call, which every
//! entry of a pair makes ahead of its decision ([`pair`]). A rate limit
//! counts every band, and an admission with no load limit judges nothing
//! more. A request that a limit in `enforce` has no room for is refused
//! there: it charges no limit, neither its judge nor its hold is asked,
//! and its decision is a shed under the limits' name. Where one pick
//! decides a place but for such an admission, the placing call charges a
//! plain request by the same step and picks its place with no request
//! made ([`place`](super::place)). One byte of the
//! document says whether an admission states a limit
//! ([`InForce::charges`](super::document::InForce::charges)): a request
//! under an admission of a document that states none tests that byte,
//! and runs no other instruction of a limit.
//!
//! **The true-up.** Under a document that states a limit of tokens the
//! limits' step keeps the word of a request's charge ([`charge_keeping`]),
//! behind the request's decision ([`super::hold::charged`]), and the end
//! of its lease takes it: each limit of tokens that charged the request
//! settles by the counts that end states ([`Admitted::settled`]). A
//! request that such a limit charged keeps its lease by that word,
//! whatever the document hears of a lease: a made single request's pick,
//! which says so beside its decision
//! ([`Beside::Kept`](super::with_shadow::Beside::Kept)), and a pair's,
//! whose judge keeps the word ([`pair_keeping`]). An encode request is
//! charged by that step at the entry that leases its pair
//! ([`super::encode`]), and that lease keeps the word as a pair's own
//! does. Every other request of the document is placed and
//! leased as under no limit of tokens. Its binding names no admission, or
//! one whose limits count no token: where one pick or one draw decides
//! that place, the placing call charges by the step of any document
//! ([`charge`]). A place whose admission states a limit of tokens is
//! decided by no pick and no draw ahead of a making: its request is made.
//! Each word of a lease is told on a road of its own, behind the door out
//! of line ([`InProcess::told_settling`]). A made single request takes its
//! road by one byte of the document
//! ([`InForce::settles`](super::document::InForce::settles)), tested in
//! its admission's arm ([`signals::decide`](super::signals::decide)): at a
//! call's first ask behind the word that a limit stands, at a later ask
//! behind the word that an admission is on. A pair tests the byte at two
//! places: atop the admission's arm of the entry that leases it, ahead of
//! the judge's call ([`pair`]), and where the decode call of a pair behind
//! a lease told apart issues its side. An encode request tests it once,
//! atop the admission's arm of the entry that leases its pair. So a
//! document that states no limit
//! of tokens runs the functions it ran, and that one test at each of
//! those places. A request of a document that turns no admission on
//! reaches none of them.
//!
//! **Under a controller.** A single request that a controller decides
//! takes the single request's road too, with its asker's word
//! ([`signals::decide`](super::signals::decide)): the limits' step keeps
//! the word of its charge under no key. The word waits with the thread
//! that decides the request, and that thread's filing keeps it under the
//! lease that it files. No request's word waits under a seed. The file
//! tells that lease's words by its number, and the lease's good end
//! settles the limits there
//! ([`Admitted::settled_under`](crate::engine::framework::admission::Admitted::settled_under)).
//! A pair that a controller decides keeps its word the same way: its
//! entry's judge is the step that keeps it ([`pair_unleased_keeping`]),
//! behind the byte that says an admission is on, and the good end of the
//! pair's decode settles the limits. An encode request that a controller
//! decides keeps its word so too. Its entry tests the byte that says a
//! limit of tokens stands, once, and charges the request by the step that
//! keeps the word, by its asker's word ([`super::encode`]). The word waits
//! with the deciding thread, the filing of the pair's lease keeps it, and
//! the good end of that pair's decode settles the limits.
//!
//! **The estimate.** Under a document one of whose limits states the
//! budget of an input kind, a made single request of a host's own process
//! may owe its charge inside its decision ([`charge_looking`]). There the
//! engine estimates the part of its body that a worker holds, and the
//! limits charge that part to their cached budgets and the rest to their
//! uncached ones ([`charge_owed`]). The hold's step follows behind that
//! charge ([`super::hold::single_estimated`]). One more byte of the
//! document says that a limit states such a kind
//! ([`InForce::limits_estimate`](super::document::InForce::limits_estimate)),
//! tested once on the road that keeps the word of a charge. A pair, an
//! encode request, a request whose profile names no holders and every ask
//! that a controller decides are charged their whole body as uncached, as
//! under any other document.
//!
//! **A list's word.** The load limits of an admission and a model are one
//! value of the document's engine, which outlives every list. A list keeps
//! a pointer to it, found once a list for the model of its first ask
//! ([`PoolMembers::load_limits`]), so a request reaches its model's latch
//! with no lookup. That first ask enters the list's workers in the pool of
//! its side ([`Admitted::staffed`]): each of them, or the list's cut for
//! the labels that the admission's bindings hold their workers to. A
//! request of another model over the same list is not judged: a gateway's
//! list is one model's.
//!
//! **The encoders' list.** A load limit of the plan `epd` may read the
//! encoders' pool. Under a document that writes such a load limit, a
//! request that lends three lists has the third asked its word too, once a
//! list, with an item or with none, where the load limits of its own model
//! may read that pool. Its prefills' list says so in one byte
//! ([`PoolMembers::may_gate_encoders`]), which is of the list's first
//! model, as the list's load limits are. An encode request's ask hands the
//! judge its three lists, and the placing call asks the third ahead of the
//! pair's road for three lists with no item ([`encoders_asked`]). A request
//! with an item that its encode lists leave to its pair has the third asked
//! at that entry ([`encoders_asked_over`]). So has an encode request with
//! no item at an entry of its own: it is judged over its pair's two lists,
//! as by the placing call. A host's own maker that lends a pair's two lists
//! asks no encoders' list. Under a document that writes no such load limit
//! no list of the encoders is asked
//! ([`InForce::load_limits_encoders`](super::document::InForce::load_limits_encoders)).
//!
//! **What restates the load limits.** Each load snapshot the engine's task
//! takes of its host's channel ([`InProcess::admitted_loads`]), each send,
//! by its dispatch's word ([`Engine::admit`]), and the upkeep, once a
//! second ([`InProcess::admitted_swept`]). A host that runs no task of the
//! engine tells it each snapshot itself ([`InProcess::reported`]): the
//! standalone service does, at each publication of its load monitor. Under
//! a host that does neither, a load limit that reads a report takes none
//! behind its list's first ask, and its gate soon reads closed for the
//! bands it holds.
//!
//! [`Admitted::staffed`]: crate::engine::framework::admission::Admitted::staffed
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
    tickets::Rooms,
    Asker, InProcess, Loaded, PoolMembers,
};
use crate::{
    engine::{
        decision::{Decision, LimitAmount, Shed, ShedReason, Trace, ADMISSION_LIMIT},
        framework::{
            admission::{
                AdmissionCount, AdmissionLoadLimitUse, Admitted, LoadLimits, DECODES, ENCODERS,
                FIRST,
            },
            limits::{self, Charged, Held, Limit, Look, NoRoom},
        },
        view::{Phase, RequestFacts, WireModes},
        HeldDecision,
    },
    tracking::lease::{Said, Side},
};

/// A list's word of its model's admission ([`PoolMembers::load_limits`]): the
/// model's load limits, and whether every binding a request of the model can
/// take names the admission. `None` where no binding of the model names
/// one that is on.
pub(super) type LoadLimitsWord = Option<(Arc<LoadLimits>, bool)>;

/// Has `members`, the encoders' list of a request of `model` that lends
/// three lists and states no item, asked its word of the model's admission,
/// once a list ([`PoolMembers::load_limits`]). The pair's road, which
/// decides such a request, asks the pair's two lists alone. So a load limit
/// that reads the encoders' pool counts the list's workers from the first
/// request that lends the list, whichever road that request takes. Each
/// worker is read its report of the snapshot the engine keeps at hand,
/// which the placing call's requests read. The list is asked by the phase
/// of a pair's first decision, as the pair's road asks its own two.
///
/// A list that was asked reads its cell here, and no report and no clock.
/// Out of line and cold: a document that turns no admission on runs none
/// of it.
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
/// request's judge are ([`held_by`]).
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
    /// The answer is kept on the list. A yes stands for as long as the list
    /// does, at one load of the list's word: a place that owes its send
    /// reads no more of the question. A worker that leaves the admissions'
    /// set leaves its host's next list, and until then the list that names
    /// it owes a send no load limit reads, as every such place did. A no is
    /// kept beside the number of the admissions' set it was read under, and
    /// holds while that number stands ([`Self::listed_since`]).
    #[inline]
    pub(super) fn listed(&self, own: Loaded<'_, '_>) -> bool {
        let word = self.listed.load(Relaxed);
        word & 1 != 0 || self.listed_since(own, word)
    }

    /// The word of a list that was never asked ([`Self::listed`]): a no
    /// under a number that the set of no admission reaches.
    pub(super) const LISTED_UNASKED: u64 = u64::MAX << 1;

    /// [`Self::listed`] for a list whose kept answer `word` is a no: the
    /// no stands where the number of the admissions' set is the one it was
    /// read under, at one load of that number. A list whose number moved,
    /// and one that was never asked, is read again, out of line
    /// ([`Self::listed_anew`]). A document with no admission answers yes:
    /// the place owes its send, as it did.
    #[inline]
    fn listed_since(&self, own: Loaded<'_, '_>, word: u64) -> bool {
        let Some(admitted) = own.document.spec.engine().admitted() else {
            return true;
        };
        let born = admitted.listed_born();
        word >> 1 != born && self.listed_anew(own, born)
    }

    /// [`Self::listed`] where the admissions' set moved behind the list's
    /// kept no, or the list was never asked: the list's ids are asked of
    /// the set, and the answer is kept, a no under `born`, the number read
    /// ahead of the set. A set that moves between the two reads is read
    /// again at the list's next ask: a no never stands under a number later
    /// than its set's.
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

    /// The load limits of the admission that the bindings of `model` at
    /// `phase` name, where it is on, and whether each of those bindings
    /// names it
    /// ([`Engine::admission_for`](crate::engine::Engine::admission_for)).
    /// Found once a list and a pool, for the model of its first ask, as
    /// [`Self::alone`] is. That ask enters the list's workers in the load
    /// limits' pool `pool`, each read its report of `loads`, so the request
    /// that asks first is judged over the pool it reads. Where those
    /// bindings hold their workers to labels, the workers entered are the
    /// list's own cut for the labels.
    fn load_limits(
        &self,
        own: Loaded<'_, '_>,
        (model, phase): (&str, Phase),
        pool: usize,
        loads: Option<&LoadSnapshot>,
        now: Instant,
    ) -> Option<(&Arc<LoadLimits>, bool)> {
        let find = || {
            let found = self.load_limits_found(own, (model, phase), pool, loads, now);
            // What an encode request reads off its prefills' list.
            self.keep_encoders_load_limit(&found);
            found
        };
        let (named, word) = self
            .load_limits
            .get(pool)?
            .get_or_init(|| (model.into(), find()));
        let (load_limits, every) = word.as_ref().filter(|_| **named == *model)?;
        Some((load_limits, *every))
    }

    /// A list's first ask of its load limits in the pool `pool`
    /// ([`Self::load_limits`]): the load limits of the admission that the
    /// bindings of `model` at `phase` name, with the list's workers entered
    /// in that pool. A function of its own, so that the ask's own road
    /// builds nothing more for the byte the first ask keeps
    /// ([`Self::keep_encoders_load_limit`]): with that call in the first
    /// ask's closure, a judge paid 2 or 3 instructions more, counted with
    /// Callgrind.
    fn load_limits_found(
        &self,
        own: Loaded<'_, '_>,
        (model, phase): (&str, Phase),
        pool: usize,
        loads: Option<&LoadSnapshot>,
        now: Instant,
    ) -> LoadLimitsWord {
        let spec = &own.document.spec;
        let engine = spec.engine();
        let admitted = engine.admitted()?;
        let (admission, every, labels) = engine.admission_for(model, phase)?;
        let load_limits = admitted.load_limits(admission, model)?;
        let records = self.records(spec, &own.clock);
        // Under bindings that hold their workers to labels the pool is
        // the list's own cut for their mask.
        let cut = records.carrying(labels);
        let list = (&self.workers, records.ids(), (labels != 0).then_some(cut));
        admitted.staffed(&load_limits, pool, list, loads, &own.clock, now);
        Some((load_limits, every))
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
            .is_some_and(|(load_limits, _)| load_limits.sized())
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
            .is_some_and(|(load_limits, _)| load_limits.reads_encoders());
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
/// ([`PoolMembers::may_gate_encoders`]): nothing was found yet, and a
/// request over the list has its encoders' list asked.
pub(super) const UNASKED: u8 = 0;
/// The word a first ask keeps: the load limits of the list's first model read
/// the encoders' pool.
const LOAD_LIMITED: u8 = 1;
/// The other word: the list's first model has no load limits, or none of them
/// reads the encoders' pool.
const NOT_LOAD_LIMITED: u8 = 2;

/// Judges the request `facts` state against its admission's load limits, ahead
/// of its decision: `pools` are the lists of its plan's pools, a single
/// request's one, a pair's prefills and decodes, or an encode request's
/// three with its encoders last. One step judges every
/// request an admission holds ([`hold::step`]). An admission that keeps
/// no booking, one under `count-only` at the whole `share`, has its request
/// judged and counted here, by the booking's own rule with nothing
/// booked: requests that arrive together are each judged against the
/// same room. One that keeps a booking is not judged here: the
/// answer is its load limits, for the road that keeps the booking behind the
/// decision ([`super::hold`]) or ends it where no lease is issued
/// ([`pair_unleased`]), or where no lease's word ends one yet: an encode
/// request's ask ([`super::encode`]). `None` for every other request: no
/// admission holds it ([`held_by`]), it is not its call's first decision,
/// or it was judged here.
///
/// `late` is the request as the engine's own call made it. The step reads
/// one word of it here: whether the call that asks a controller handed
/// the request on with no answer. Such a request is counted under no load
/// limit that reads a report ([`hold::step`]).
///
/// A request of a band that is not held pays its lists' words and one
/// compare of its band. Out of line and cold: a document that turns no
/// admission on runs none of it, and the decision it stands in keeps its
/// own registers on the road that does not call it.
///
/// Built once for each count of lists: a single request's one, a pair's
/// two and an encode request's three. As one function over a list of any
/// length it walked a
/// single request's one list by a loop's count: 57 instructions a single
/// request of an admission that is on, counted with Callgrind.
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
    let load_limits = held_by(own, facts, pools, loads, now)?;
    // Load limits that read the tokens left to prefill size a single
    // request by its estimate, which its decision's naming makes: the
    // hold's road judges it there, under an admission that keeps no booking
    // too. A pair that is sized by its prefills' column is judged there
    // as well, under either kind of admission: its ask does not come here
    // ([`pair`], [`pair_keeping`], [`PairLists::decide_over`]). Neither does
    // that of an encode request that is sized so ([`super::encode`]). Any
    // other request of more lists has no estimate. A binding of another
    // plan that covers its phase asks it of such load limits all the same,
    // ahead of its decline, and the step counts it at its whole prompt. So
    // does an entry that a deciding thread asks.
    if load_limits.hold().keeps() || (N == 1 && load_limits.sized()) {
        return Some(load_limits);
    }
    let booked_on = road::<N>();
    // The step of an admission that keeps no booking books none: its
    // answer is counted, and the request goes on to its decision. Each
    // caller asks the judge at its call's first ask alone, and such a
    // step reads no ticket: under `count-only` it takes none back, and
    // it is handed no asker's word.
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

/// The load limits of the admission that holds the request `facts` state, over
/// `pools`, the lists of its plan's pools. `None` for a request no
/// admission holds: its model's bindings name none that is on, its band
/// is outside the admission's, or its own binding names none.
///
/// In line at its two callers, the judge and a pair's step under an
/// admission that keeps a booking ([`super::hold::pair`]): the judge runs
/// as it did with these load limits its own.
#[inline(always)]
pub(super) fn held_by<'m>(
    own: Loaded<'_, '_>,
    facts: &RequestFacts<'_>,
    pools: &[&'m PoolMembers],
    loads: Option<&Arc<LoadSnapshot>>,
    now: Instant,
) -> Option<&'m Arc<LoadLimits>> {
    let loads = loads.map(|loads| &**loads);
    let place = (facts.model, facts.phase);
    // Every list is asked: a list's first ask enters its workers. The
    // walk is a loop of this function's own. As an iterator's fold it was
    // one function for both callers, out of line: 37 instructions a
    // request of an admission that is on, counted with Callgrind.
    let mut found = None;
    for (pool, members) in pools.iter().enumerate() {
        let word = members.load_limits(own, place, pool, loads, now);
        found = found.or(word);
    }
    let (load_limits, every) = found?;
    if !load_limits.holds(facts.priority) {
        return None;
    }
    if !every {
        // The request's own binding says whether the admission holds it.
        let engine = own.document.spec.engine();
        let at = engine.binding_position_of(facts, facts.phase)?;
        engine.admitted()?.of_binding(at)?;
    }
    Some(load_limits)
}

/// A pair's judge behind the entry of its first decision, under a
/// document that turns an admission on
/// ([`PairBeside`](super::document::PairBeside)): the pair is judged over
/// its two lists ([`judge`]), which counts one whose admission keeps no
/// booking, and is then decided as any pair is, by its draws where its
/// binding's pair draws. One whose admission keeps a booking is the
/// hold's, behind this call ([`super::hold::pair`]).
/// `late` is the pair's request as the engine's own call made it. A call
/// that decides again decides the same request: it is judged at the
/// call's first ask alone ([`first_ask`]). An entry that is handed no
/// call's request judges its pair by a road of its own
/// ([`pair_unleased`]).
///
/// Under a document whose admissions state a limit the pair is charged
/// first ([`charge`]) and then judged, as in the body of the judge of an
/// entry that issues no lease ([`judged`]). Every entry of a pair runs
/// the two ahead of its decision, and the entry that holds pairs ahead
/// of its hold too: so a pair is charged once by whichever call decides
/// it, the lists' own call and the call that takes no lease among them,
/// whatever band the document holds.
///
/// The answer of a pair that goes on is the load limits under which it
/// takes its step inside its decision ([`hold::pair_inside`]), and `None`
/// for every other pair: its entry sends the first by a road of its own
/// ([`super::pair::decided`]). Such a pair is charged here and not judged,
/// under either kind of admission: the step inside its decision judges
/// and counts it by its estimate. A pair of a document none of whose load
/// limits reads the tokens left to prefill pays one test of the
/// document's word for it, in line.
///
/// `wires` are the wires the request states, where the entry's decision
/// declines a request for them: one whose lists are dialed on a wire it
/// does not state is declined ahead of every test of that decision, and
/// is neither charged nor judged here. An entry whose decision declines
/// nobody so hands no wire.
///
/// Under a document that states a limit of tokens the entry that issues
/// its pair a lease does not ask here ([`super::pair::decided`]): it
/// charges and judges the pair by the step that keeps the word of the
/// charge ([`pair_keeping`]), and keeps the word of a pair that such a
/// limit charged behind the pair's issue. An entry that issues no lease
/// judges by the road that keeps no word under such a document too
/// ([`pair_unleased`]), and no end trues its pair's charge up. A pair that
/// a controller decides is the one such pair that keeps its word
/// ([`pair_unleased_keeping`]): its host files the lease.
///
/// In line at its one caller, the step that judges a pair ahead of its
/// entry's decision ([`super::pair::decided`]). That step stands out of
/// line and cold: a pair of a document that turns no admission on runs
/// none of it.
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

/// [`pair`] under a document that states a limit of tokens, for the entry
/// that issues its pair a lease ([`super::pair::decided`]): the pair is
/// charged by the step that keeps the word of its charge
/// ([`charge_keeping`]) and is judged behind it, as there, and the word
/// is the answer. A word that names a limit sends the pair by the road
/// that keeps it behind the pair's issue
/// ([`super::hold::keep_pair_charged`]). A word of none leaves the pair
/// to the roads of any other document: no limit of tokens charged it. A
/// pair that the decision declines for its wires is neither charged nor
/// judged, and its word is none. The second word of the answer is
/// [`pair`]'s own: the load limits under which the pair takes its step
/// inside its decision.
///
/// The limits' step is asked at each ask of the pair, where [`pair`] asks
/// it at the first alone: a decision that a placing call makes again
/// takes the word made again. The judge is asked at the first ask alone.
///
/// In line at its one caller, as [`pair`] is: a document that states no
/// limit of tokens calls it nowhere.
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

/// The limits' step: charges the request `facts` state once in each limit
/// of the admission its own binding names, by one request and
/// `body_tokens` tokens, at `now` on the engine's clock. Each limit that
/// does not enforce judges alone, and one with no room takes nothing. The
/// limits that enforce answer together ([`limits::judge`]): a request
/// that one of them has no room for charges no limit, and is refused
/// here. Its decision is the shed this step answers ([`limited`]), with
/// its retry hint and the first amount with no room, and neither its
/// judge nor its hold is asked. `None` for a request that goes on. A
/// rate limit counts a request of every band, whatever its load limits answer.
///
/// The admission's list says in one word whether a limit of it enforces
/// ([`Admitted::limited_of`]), and the judge is handed that word. Under a
/// list where none does it skips the walk of the limits that enforce: the
/// request is charged limit by limit.
///
/// `body_tokens` is the size that the request's host states of its body,
/// and a limit of tokens charges that word alone: the placing call's own
/// ([`body_tokens`](super::made::body_tokens)), or the one a controller's
/// asker states ([`Asker`]). Zero states none: the request is charged one
/// request and no token, whatever its prompt holds.
///
/// It stands ahead of the judge and of the hold, at a request's first
/// ask: a single request's ([`super::signals::decide`]), a pair's ahead
/// of its judge at every entry of a pair ([`pair`], [`judged`]), and an
/// encode request's in the ask every entry of its
/// lists makes ([`super::encode`]). `late` is the request as the engine's
/// own call made it, and `pools` are the pools its plan books, a single
/// request's one or a pair's two: a ticket bears them. `asker` is what a
/// controller says of the ask ([`Asker`]). Its roads hand no call's
/// request, and the step reads the asker's ticket and its gateway in that
/// place.
///
/// What it skips is said here, once, and no caller tests it. A retry: its
/// first attempt was charged. A decision that a placing call makes again
/// ([`first_ask`]): the request was charged at the call's first. An ask
/// that its host states as made again, by the same test: the request
/// was charged at its first ask. A ticket's turn ([`Made::ticket`]): the
/// request was charged when it took its ticket. The turn is the one the
/// file of tickets passes a request on
/// ([`Tickets::turned_for`](super::tickets::Tickets::turned_for)): the
/// ticket stands turned, and it is of the request's model and its pools,
/// whichever admission the document in force names for it. A request that
/// hands back any other ticket is judged and charged as a new arrival.
/// The hold takes it for one too, but for a ticket that still waits under
/// the request's admission, which the hold answers again: that request is
/// charged once more. The file is read here and the hold takes the ticket
/// behind: a host that hands a ticket back ahead of its turn may have
/// that request charged twice, where the turn comes between the two, and
/// two requests that hand one turned ticket back at once both pass here
/// uncharged.
///
/// An ask that a controller decides states its ticket by the asker's
/// word, and is skipped where that ticket is the request's own
/// ([`Tickets::own_for`](super::tickets::Tickets::own_for)): its gateway
/// holds it, it is of the request's model and its pools, and it stands
/// turned or still waits under the request's admission. A gateway asks
/// its controller again for a held request, while its ticket waits and at
/// its turn, and the hold answers each of those asks by the ticket: none
/// of them charges the request again.
///
/// A pair's decode reaches no call of it: the decode asked again is
/// decided behind the first decision its guard lends, and is judged
/// nowhere. A request whose binding names no admission that states a
/// limit pays its match and no counter.
///
/// It keeps no word of the charge. Under a document that states a limit
/// of tokens the step that keeps the word charges a made single request,
/// a pair that its entry leases, a pair that a controller decides and an
/// encode request at the entry that leases its pair or at a controller's
/// ([`charge_keeping`]). This step charges every other request there: one
/// of a place that a pick or a draw decides ahead of a making, whose
/// admission counts no token, and every other one at an entry that issues
/// no lease.
///
/// Out of line and cold, as the judge is: a document that states no limit
/// calls it nowhere.
///
/// [`Admitted::limited_of`]: crate::engine::framework::admission::Admitted::limited_of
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

/// The limits' one teller: a rate limit under `count-only` had no room
/// for `amount`, and the request goes on. The word goes to the one that
/// reads the request's decision, by one rule
/// ([`would_refuse_into`](super::request::would_refuse_into)):
///
/// - **An ask that a controller decides** (`asker`): the word waits with
///   the deciding thread ([`hold::would_refuse_unfiled`]), whose answer
///   states it to the request's gateway.
/// - **A host's own request** (`request`): the word is written in the
///   cell that the request lends for it
///   ([`PlaceRequest::would_refuse_kept`]).
///
/// It writes nothing else. A host's own process hands no asker's word, so
/// it never writes the thread's cell, and a request that neither stands
/// for tells nobody.
///
/// A limit calls it with its lock free again, behind the charge of a
/// request that it has no room for. It allocates nothing: it reads one
/// cell and stores one amount at the most.
///
/// Out of line: a request that each limit has room for calls it nowhere,
/// and its step runs as it did before the word.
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

/// The limits' step under a document that states a limit of tokens: what
/// [`charge`] does, and the word of the charge for a request that goes on
/// ([`Charged`]): the limits of tokens that took its part, which its
/// lease's end trues up. Its caller keeps the word behind the request's
/// decision, where that picks a worker ([`super::hold::charged`]). The
/// word is none where no limit of tokens took the request's part.
///
/// It is asked at each ask of a request, a single's and a pair's first
/// decision and an encode request's at the entry that leases its pair or
/// at a controller's, where [`charge`] is asked at the first alone.
///
/// **The word made again.** A retry, a decision that a placing call makes
/// again and a ticket's turn charge nothing, as ever. Each was charged at
/// a decision that hands this one no word, so it takes the word made
/// again ([`Charged::again`]): every limit of tokens of its admission, and
/// the size it states now. So a request is trued up at the end of
/// whichever of its decisions is sent. A retry takes it where it names a
/// worker it tried: that attempt was placed, so it was charged. A retry
/// that names none follows a refusal, and takes no word. Neither does a
/// request that the call that asks a controller hands on behind a pick
/// it gave up ([`Made::passed`]), at a retry too: its controller charged
/// that request, and no limit of this engine's trues it up. Where this
/// engine charged such a retry's first attempt, with no answer in time
/// then, that charge stands as it is.
///
/// **What a word made again gives back.** Its end gives back where the
/// engine knows that the limits in force charged the request. A later
/// decision of a call stands under the document of the call's first ask,
/// which charged a request that arrived with that call
/// ([`Made::arrived`]). A ticket's turn stands under the document that
/// issued its ticket where that one is in force
/// ([`Tickets::turned_under`]). A retry states no word of its first
/// attempt, and neither does an ask that its host states as made again.
/// A ticket that waited across a pushed document was charged by another
/// one's limits, and a call that began at a ticket's turn finds the ticket
/// on file no more where it decides again. A limit may have begun to
/// count tokens since each of those first decisions, so each takes the
/// word that takes alone: its end gives nothing back, and takes what the
/// request used beyond its size ([`Charged::again`]).
///
/// A word that gives back may still name a limit that took nothing at
/// the first decision. A table that has passed a tenant uncounted past
/// its bound gives such a word nothing back, in that tenant's shard: so
/// no request is given tokens that another one of its tenant took. One
/// road is left, bounded by one request's own estimate and by a counter
/// that holds its amount at the most: a limit that does not enforce and
/// had no room.
///
/// **An admission that states no limit of tokens.** No limit charges its
/// request a token, so the step keeps no word of it
/// ([`Admitted::kept_of`]). The request is skipped as above and judged by
/// the judge that keeps no word, as [`charge`] judges it
/// ([`limits::judge`]), and its word is none, made again too. So its
/// caller takes it by the road of a document that states no limit of
/// tokens.
///
/// **An ask that a controller decides.** `asker` is what a controller
/// says of the ask ([`Asker`]), and a host's own request hands none. The
/// ask states its ticket by the asker's word, as [`charge`] reads it. A
/// ticket that is the request's own charged its request when it was taken
/// ([`Tickets::own_under`]): its ask takes the word made again, which
/// gives back under the document that issued the ticket. A controller's
/// entry hands no call's request, so each of its asks is a first ask but
/// for a retry.
///
/// Out of line: a document that states no limit of tokens calls it
/// nowhere.
///
/// # Errors
///
/// The shed of a request that a limit in `enforce` refuses.
///
/// [`Tickets::turned_under`]: super::tickets::Tickets::turned_under
/// [`Admitted::kept_of`]: crate::engine::framework::admission::Admitted::kept_of
/// [`Tickets::own_under`]: super::tickets::Tickets::own_under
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
        // A retry that names no worker it tried follows a refusal: that
        // request was never charged. A first attempt's own call asks again
        // under the document of its first ask, which charged a request
        // that arrived with that call: the word gives back. A retry takes
        // alone, and so does a request that another call asked first: one
        // that states a ticket, or an ask made again. A request that the
        // asked call hands on behind a pick it gave up was charged by its
        // controller: it takes no word, at a retry too.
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
            tickets.own_under(id, asker.gateway, named, model, pools)
        }),
        // The engine's own call: the turn of the ticket it carried.
        None => {
            let carried = late.and_then(Made::ticket);
            carried.and_then(|ticket| own.tickets.turned_under(ticket.id, facts.model, pools))
        }
    };
    if let Some(under) = issued {
        return Ok(again(under == Rooms::number(own.document)));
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

/// [`charge_keeping`] under a document one of whose limits states the
/// budget of an input kind
/// ([`InForce::limits_estimate`](super::document::InForce::limits_estimate)),
/// for a made single request of a host's own process. Where the request's
/// list takes an estimate and its decision can make one, the charge is
/// owed inside that decision ([`Looked::Owed`]): there the cached part of
/// its body is estimated. Every other request is charged here, as
/// [`charge_keeping`] charges it.
///
/// **Who owes.** A new arrival whose admission's limits state an input
/// kind ([`Admitted::estimates_at`]), whose body states its size, and
/// whose own profile reads the workers that hold a prompt
/// ([`Engine::profile_reads_affinity`]): its decision names them. A
/// request that was charged before owes nothing and takes the word made
/// again: a retry, a later ask of its call and a ticket's turn. Those
/// tests stand ahead of the look, so a request is charged once whatever
/// its estimate.
///
/// **The look.** An estimate costs the naming of the prompt. So the
/// limits that enforce are looked at first ([`limits::look_ahead`]).
/// Where an amount that needs no estimate keeps the request out, it takes
/// none and is judged here as with no estimate, its whole body as
/// uncached: that judge counts the refusal, and its shed names the amount
/// and the hint as ever. A list where no limit enforces refuses nobody,
/// and is not looked at.
///
/// A limit that awaits its first count of hosts keeps every request out,
/// whatever it asks, and the look says so ([`Look::Awaits`]): it tells
/// nothing of an estimate there. Such a request takes its estimate, and
/// its refusal reads what it truly asks of each input kind. Judged with
/// its whole body as uncached, a prompt that a worker holds would be told
/// that no retry helps wherever that body is over the uncached amount,
/// though it passes once a count stands.
///
/// **The word made again.** A ticket's turn takes the cached part that its
/// ticket kept of the request's first charge
/// ([`Tickets::turned_charged`]): its end corrects each input budget by
/// what was charged. A retry and a later ask of a call are handed no word
/// of the first ask's estimate, and take the word that [`charge_keeping`]
/// makes them, by its one rule: none for a request that the asked call
/// hands on behind a pick it gave up. The estimate stands in the first
/// word alone. That word ends untrued ahead of such an ask, by an end
/// that failed or a release, and its estimated part moves to the uncached
/// budget there ([`Admitted::untrued`]): the word made again settles
/// against a whole body charged as uncached, as under any list.
///
/// Out of line: a document whose limits state no input kind calls it
/// nowhere.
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
    // A retry and a call's later ask owe no charge: each takes the word
    // that any list makes it, by that list's one rule ([`charge_at`]). An
    // estimate stands in the first word alone: where that word ended
    // untrued, its part went back to the uncached budget. The size and the
    // profile are tested ahead of the first ask: a request that states no
    // size, or whose profile names no holder, is tested for its first ask
    // once, by the rule it is handed to.
    let first = || facts.attempt == 0 && first_ask(late);
    let Some(place) = estimated.filter(|_| body_tokens != 0 && reads() && first()) else {
        // No estimate is owed or to be had: the request is charged here,
        // as a host's own request is under any document.
        let word = charge_at(own, listed, facts, body_tokens, pools, late, None, now);
        return word.map(Looked::Kept);
    };
    let tenant = facts.tenant.hash;
    let again = |gives| Charged::again(list, place, tenant, body_tokens, gives);
    if let Some(ticket) = late.and_then(Made::ticket) {
        // The ticket's own turn: its request was charged when it took the
        // ticket, which kept the part that was charged as cached.
        let issued = own.tickets.turned_charged(ticket.id, facts.model, pools);
        if let Some((under, cached)) = issued {
            let word = again(under == Rooms::number(own.document));
            return Ok(Looked::Kept(word.holding(cached)));
        }
    }
    let now_micros = own.clock.micros(now);
    let look = || limits::look_ahead(list, tenant, body_tokens, now_micros);
    if enforces && look() == Look::KeptOut {
        // An amount that needs no estimate keeps the request out: it is
        // judged as with no estimate, and that judge counts it.
        // A host's own request: no asker's word stands for it.
        let told = |amount| would_refuse(requested(late), None, amount);
        return match limits::judge_marking(list, tenant, body_tokens, now_micros, told) {
            Ok(charged) => {
                let word = Charged::first(list, place, charged, tenant, body_tokens);
                Ok(Looked::Kept(word))
            }
            Err(no_room) => Err(limited_at(own, facts, no_room, late, at)),
        };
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

/// The charge that a request owes inside its decision ([`Looked::Owed`]),
/// made where the decision is handed the rows its binding's profile
/// named. `cached` is the part of the request's body that its deepest
/// holder holds, by the engine's estimate: nothing where the decision
/// reached no naming, so that the whole body is charged as uncached. Each
/// limit is charged that part in its cached budget and the rest of the
/// body in its uncached one ([`limits::judge_estimated`]), and every
/// other amount as ever.
///
/// It is the request's one charge, and its real test: a request that
/// passed the look may still be refused here, where another request took
/// the room since. The word keeps the part that was charged as cached
/// ([`Charged::holding`]), and the request's end corrects each input
/// budget by it.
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

/// The shed of a request that a limit in `enforce` refuses: the reason of
/// a flow limit under the limits' name, with what `no_room` says of the
/// refusal. That is its retry hint, the seconds until every limit that
/// refused has room, and zero where no retry helps; and the first amount
/// that had no room. It names no side, and no host may hold the request.
/// Its trace bears the request's `seed` and the `generation` in force.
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

/// [`limited`] for the request of `facts` under the document `own` reads,
/// whose binding stands at `at` of that document.
///
/// A placing call's typed refusal has no field for the amount. So where
/// the request is a placing call's (`late`), the amount is written in the
/// cell that request lends too, for its host to read beside that refusal
/// ([`Made::refused_for`]). The limit's `refusal` block is named there, by
/// that amount, for the binding at `at`: the place the step found the
/// admission's limits by, so the block costs no second lookup.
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

/// [`pair`] at an entry that is handed no call's request and issues no
/// lease: the lists' own decision ([`PairLists::decide`]) and the one a
/// deciding thread asks. No call says there that it decides again, so
/// its pair is judged at each first decision. The entry issues no lease
/// whose word would end a booking. A controller asks a hold behind it
/// ([`hold::pair`]), and its engine keeps a booking under `enforce`
/// alone: each of its holds is built at the whole share. So a pair
/// whose admission keeps a booking under `count-only` takes the step here
/// ([`hold::step`]) and its booking ends at once: the pair is counted
/// against the room that the kept bookings leave, and no part of it
/// stays booked. A pair whose admission holds requests is the hold's, at
/// the entries that ask it, and is not judged here. A pair that the
/// lists' own decision sizes by its prefills' column is not asked here
/// either: that decision charges it and takes its step inside itself
/// ([`PairLists::decide_over`]).
///
/// The answer is [`pair`]'s: the shed of a pair that a limit in `enforce`
/// refuses. Such a pair is not judged, and takes no step here.
///
/// `asker` is what a controller says of the ask ([`Asker`]): the limits'
/// step charges the size its frame states, and reads its ticket and its
/// gateway ([`charge`]). The lists' own decision hands none.
///
/// Out of line and cold, as [`pair`] is.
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

/// [`pair_unleased`] under a document that states a limit of tokens, for a
/// pair that a controller decides. The pair is charged by the step that
/// keeps the word of its charge ([`charge_keeping`]), by its asker's word,
/// and is judged behind it as there: the judge, and the step of an
/// admission that keeps a booking under `count-only`. The word is the
/// answer. Its entry leaves it with the deciding thread behind the pair's
/// decision, under no seed ([`hold::Unfiled`]), and the
/// controller keeps it under the lease that it files: the end of the
/// pair's decode trues the limits up by it.
///
/// A pair that the decision declines for its wires is neither charged nor
/// judged, and its word is none.
///
/// Out of line and cold: a document that states no limit of tokens calls
/// it nowhere.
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

/// The body of the asks that stand ahead of a decision over more lists
/// than one, in line at each: a pair's judge at an entry that issues no
/// lease ([`pair_unleased`]), over its two lists, and an encode request's
/// ask, over its three ([`unleased`]). The judge of a pair at the entry
/// that leases it runs the same two steps itself ([`pair`]): it reads a
/// refusal behind its own test. The request is charged in its
/// admission's limits ([`charge`]) and then judged over `pools`
/// ([`judge`]). The limits come first: this body stands ahead of the
/// request's decision and of its hold, and a request that a limit in
/// `enforce` refuses leaves it with its shed, not judged. `late` is the
/// request as the engine's own call made it, and `asker` what a
/// controller says of the ask where one decides the request ([`Asker`]):
/// the limits' step reads the ticket of the ask off it, and the size a
/// limit of tokens charges is the asker's word there, the placing call's
/// own elsewhere. The answer is that shed, where a rate limit refuses, and the
/// judge's own: the load limits of an admission that keeps a booking.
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

/// The ask of a request at an entry that issues no lease whose word would
/// end a booking, over `pools`: a pair's two lists ([`pair_unleased`]) or
/// an encode request's three ([`super::encode`]). One body for both, in
/// line at each. The request is charged and judged ([`judged`]). One
/// whose admission keeps a booking under `count-only` then takes the step
/// ([`hold::step`]), and its booking ends at once: it is counted against
/// the room that the kept bookings leave, and no part of it stays booked.
/// Load limits under `enforce` take no step here.
///
/// `asker` is what a controller says of the ask ([`Asker`]): the limits'
/// step charges the size its frame states, and reads its ticket and its
/// gateway ([`charge`]). A pair's entry hands it. An encode request's ask
/// under a controller does not come here: it takes the step by the
/// asker's word ([`leased`]). The step is handed no asker's word: under
/// `count-only` it takes no ticket back. It reads the pools of the
/// request's own road ([`road`]).
///
/// The answer is the shed of a request that a limit in `enforce` refuses.
/// Such a request is not judged, and takes no step.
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

/// [`unleased`]'s twin at an entry whose pick takes a lease, over `pools`:
/// an encode request's three lists, or its pair's two where it carries no
/// item ([`super::encode`]). A host's own process issues that lease at the
/// entry. A controller files it behind the entry's answer. The request is
/// charged and judged ([`judged`]). One whose admission keeps a booking
/// then takes the step by its own road ([`hold::step`], [`road`]), in
/// either mode. A ticket or a refusal is its answer, as a pair's is. A
/// part that books is handed back. A host's own process keeps it under
/// the pair's lease, behind the issue ([`hold::Booking::keep_pair`]). A
/// controller's entry keeps it under the request's seed, until its thread
/// files that lease ([`hold::Booking::keep_unfiled`]).
///
/// An ask states who asks in one of two ways. `late` is the request as
/// the engine's own call made it, and names the ticket its host hands
/// back with it. `asker` is what a controller says of the ask
/// ([`Asker`]): the ticket its gateway hands back, the word a new ticket
/// is minted under, and whether that gateway holds requests. A request
/// whose road holds the encoders' pool passes the step with nothing
/// booked where that pool holds no worker at all: its decision sheds it
/// with no endpoint.
///
/// The hold is for a request that its decision can place: one whose own
/// binding states the plan `epd` (`Engine::binds_epd`). A request of a
/// binding of another plan is declined behind this ask, under the
/// binding's name, and no hold takes it. It is asked as [`unleased`] asks
/// it: under `count-only` its booking ends at once, and load limits under
/// `enforce` take no step. The binding is looked up for a request whose
/// admission keeps a booking, and for no other.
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
    /// Tells `each` every count of the requests the document's admissions
    /// judged: for each admission that is on, each band its range can
    /// hold (the contract's four by number, every other as one) by each
    /// answer, a count of zero too.
    ///
    /// A count is its admission's, by the admission's name. It never goes
    /// down while that name stands in the document in force, whatever
    /// document is applied: a later document that keeps the name goes on
    /// from the count. A name that leaves a document and comes back in a
    /// later one starts at zero. So a host that adds up what a count grew
    /// by between two reads takes a count that reads under its last read
    /// whole, as a counter that started again. A request judged under the
    /// standing document while a later one is applied is counted too: the
    /// two documents' engines count into the same cells.
    ///
    /// In a host under a controller a request that the engine decides
    /// under a load limit that reads a load report is counted in no
    /// answer. That host hears no report, and the request goes on with no
    /// ticket.
    ///
    /// The call takes no lock and allocates nothing. Under a document
    /// that turns no admission on it tells nothing.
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
    pub(crate) fn admitted_loads(&self, loads: &LoadSnapshot, now: Instant) {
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

    /// Tells the engine how many hosts decide alone under one spec, the
    /// caller among them: the count that an admission's `share: auto`
    /// divides by. A host that says the word on its catalog
    /// ([`StageRegistry::stating_hosts`](crate::stages::StageRegistry::stating_hosts))
    /// calls it once ahead of its first request, and again at each
    /// change of the count, from any thread.
    ///
    /// The call is one store. The engine's own task states the amounts
    /// of the document in force anew at its next upkeep
    /// ([`DecisionEngine::sweep`](crate::engine::DecisionEngine::sweep)),
    /// as a pushed spec's amounts apply: the part of each admission whose
    /// `share` is `auto` is 1 over the count, of each worker's room under
    /// a load limit and of a rate limit's budget alike. A rate limit's
    /// counters keep what was spent and are settled at that instant. A
    /// larger part opens room at once. Under a smaller one nothing placed
    /// is taken back: the host places nothing more on a worker until its
    /// own side there has fallen, and a counter over its new bucket
    /// refuses until the refill has paid. No request reads the count: a
    /// request's road
    /// reads the amounts as the upkeep left them. So a count stated
    /// ahead of the task's first poll stands for the first request, as
    /// a registry handed ahead of the spawn does ([`Self::run`]).
    ///
    /// The count is the engine's, and no document's: a document put in
    /// force behind the call stands at it from its first request on
    /// ([`Self::apply`]). Until the upkeep behind a first count the
    /// engine reads `auto` as a share of 0 ([`Self::awaits_hosts`]): a
    /// rate limit of such an admission keeps each request out with a
    /// retry hint of one second, and under a load limit of one no worker
    /// has room. A document none of whose admissions has
    /// a `share` of `auto` reads no count. Neither does a host that does
    /// not say the word: it is one host alone, and `auto` is the whole
    /// there.
    ///
    /// A scrape reads the count stated last (`smg_policy_hosts`,
    /// [`Self::render_series`]).
    pub fn set_hosts(&self, hosts: NonZeroU32) {
        self.hosts.store(hosts.get(), Release);
    }

    /// Whether the engine reads a `share: auto` as a share of 0 for
    /// want of a count: an admission of the document in force that a
    /// binding names has a `share` of `auto`, written or left out, in a
    /// host that says it states the count of hosts
    /// ([`StageRegistry::stating_hosts`](crate::stages::StageRegistry::stating_hosts)),
    /// and the amounts of that document stand at no count of hosts yet. A
    /// count that the host states ([`Self::set_hosts`]) is put in force
    /// at the engine's next upkeep, so the answer turns `false` at that
    /// pass, a second behind the first count at the most, and not at
    /// the call. A document put in force later stands at the count
    /// from its start ([`Self::apply`]). It is `false` under a document
    /// none of whose live admissions has such a share, whatever was
    /// stated, and in a host that does not say the word: that host is
    /// one host alone.
    ///
    /// Such an admission hands out nothing of its part meanwhile. A
    /// host asks it ahead of its first request, as a gateway's
    /// readiness does: a host that turns ready on `false` sends no
    /// request into the wait. It takes no lock.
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

    /// Tells a word of `document`'s own lease in line, then the wake it may owe: a release and a
    /// prefill's end, which takes an unsent decode's part, can take a part off a worker.
    #[inline(always)]
    pub(super) fn told_in_line(&self, document: &InForce, held: &HeldDecision<'_>, said: Said) {
        let sends = document.spec.engine();
        self.told_of(sends, sends, held, said);
        let frees = match said {
            Said::Released(..) => true,
            Said::Completed(ended) => ended.side == Side::Prefill,
            Said::Dispatched(..) => false,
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
